"""work/0017 P2 and P3: a composite row key for `split_rows_hash`, and `peek` / `view`
reading a large table without loading it whole."""

from __future__ import annotations

import json

import numpy as np
import polars as pl
import pytest
from typer.testing import CliRunner

from mlpipe import views
from mlpipe.cli import app
from mlpipe.steps.cvplan import CVConfig, build_plan
from mlpipe.steps.groupcv import GroupKFoldConfig, build_group_plan
from mlpipe.steps.identity import id_columns, key_hash, sequence_hash

# --------------------------------------------------------------------------- P2


def _panel() -> pl.DataFrame:
    return pl.DataFrame({
        "ticker": ["A", "B", "A", "B", "A", "B", "A", "B"],
        "date": ["d1", "d1", "d2", "d2", "d3", "d3", "d4", "d4"],
        "era": ["e1", "e1", "e2", "e2", "e3", "e3", "e4", "e4"],
    })


def test_work0017_single_id_column_hash_is_unchanged():
    df = _panel()
    assert key_hash(df["ticker"]) == sequence_hash(df["ticker"])
    assert key_hash(df.select("ticker")) == sequence_hash(df["ticker"])
    assert id_columns(None) == [] and id_columns("a") == ["a"] and id_columns(["a", "b"]) == ["a", "b"]


def test_work0017_composite_key_tells_rows_apart_that_one_column_cannot():
    df = _panel()
    swapped = df.with_columns(pl.Series("ticker", ["B", "A", *df["ticker"].to_list()[2:]]))
    both = key_hash(df.select("ticker", "date"))
    # the same dates in the same order, two tickers swapped: only the pair sees it
    assert sequence_hash(df["date"]) == sequence_hash(swapped["date"])
    assert both != key_hash(swapped.select("ticker", "date"))
    # order of the key columns matters; values cannot run into each other
    assert both != key_hash(df.select("date", "ticker"))
    a = pl.DataFrame({"x": ["ab", "c"], "y": ["c", "d"]})
    b = pl.DataFrame({"x": ["a", "c"], "y": ["bc", "d"]})
    assert key_hash(a) != key_hash(b)


def test_work0017_split_steps_take_a_composite_id_and_keep_plan_hash():
    df = _panel()
    one = build_group_plan(df["era"], df.height, GroupKFoldConfig(n_folds=2, group_column="era",
                                                                 id_column="date"), df.select("date"))
    two = build_group_plan(df["era"], df.height,
                           GroupKFoldConfig(n_folds=2, group_column="era", id_column=["ticker", "date"]),
                           df.select("ticker", "date"))
    assert one.plan_hash == two.plan_hash  # identity moves no row between folds
    assert one.meta["split_rows_hash"] != two.meta["split_rows_hash"]
    assert two.meta["split_rows_hash"] == key_hash(df.select("ticker", "date"))

    era_one = build_plan(df["era"], CVConfig(n_folds=2, purge_eras=0, embargo_eras=0))
    era_two = build_plan(df["era"], CVConfig(n_folds=2, purge_eras=0, embargo_eras=0,
                                             id_column=["ticker", "date"]), df.select("ticker", "date"))
    assert era_one.plan_hash == era_two.plan_hash
    assert era_two.meta["split_rows_hash"] == key_hash(df.select("ticker", "date"))

    for bad in ([], ["date", "date"]):
        with pytest.raises(ValueError):
            GroupKFoldConfig(id_column=bad)
        with pytest.raises(ValueError):
            CVConfig(id_column=bad)


HOST = '''
import numpy as np
import polars as pl
from mlpipe import kinds
from mlpipe.core.interfaces import Step, StepResult
from mlpipe.steps.groupcv import GroupKFoldStep


class Make(Step):
    name = "make"
    inputs = []
    outputs = ["feature_table", "wide_table", "long_preds"]

    def run(self, ctx):
        n = 4000
        rng = np.random.default_rng(0)
        y = rng.normal(size=n)
        table = pl.DataFrame({"ticker": [f"T{i % 40}" for i in range(n)],
                              "date": [i // 40 for i in range(n)], "feature_x": rng.normal(size=n)})
        wide = pl.DataFrame({f"c{i:03d}": np.arange(30, dtype=np.int64) + i for i in range(60)})
        preds = pl.DataFrame({"prediction": y + rng.normal(scale=0.5, size=n), "target": y})
        return StepResult(outputs={
            "feature_table": ctx.put(table, "feature_table", kind=kinds.TABLE),
            "wide_table": ctx.put(wide, "wide_table", kind=kinds.TABLE),
            "long_preds": ctx.put(preds, "long_preds", kind=kinds.PREDICTIONS),
        })


def build_steps():
    return [Make(), GroupKFoldStep()]


DEFAULT_CONFIG = {"cvplan": {"n_folds": 4, "group_column": "date", "id_column": ["ticker", "date"]}}
'''


@pytest.fixture
def host(tmp_path, monkeypatch):
    (tmp_path / "host0017.py").write_text(HOST)
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    result = runner.invoke(app, ["run", "--pipeline", "host0017", "--tag", "h", "--json"])
    assert result.exit_code == 0, result.output
    return runner, tmp_path


def test_work0017_composite_id_through_the_cli(host):
    runner, _ = host
    shown = runner.invoke(app, ["show", "--pipeline", "host0017", "--run", "h", "--json"])
    assert shown.exit_code == 0, shown.output
    cvplan = next(r for r in json.loads(shown.stdout) if r["step"] == "cvplan")
    assert cvplan["meta"]["cv"]["id_column"] == ["ticker", "date"]
    assert len(cvplan["meta"]["split_rows_hash"]) == 64


# --------------------------------------------------------------------------- P3


def test_work0017_peek_scans_a_table_and_selects_columns(host, monkeypatch):
    runner, _ = host
    import mlpipe.core.store as store_mod

    def refuse(self, content_hash):  # a table must be scanned, never loaded whole
        raise AssertionError("peek loaded an artifact whole")

    monkeypatch.setattr(store_mod.LocalCasStore, "load", refuse)
    wide = runner.invoke(app, ["peek", "--pipeline", "host0017", "--key", "wide_table", "--rows", "3"])
    assert wide.exit_code == 0, wide.output
    assert "30 rows x 60 columns" in wide.output and "first 40 columns shown, 20 more" in wide.output
    picked = runner.invoke(app, ["peek", "--pipeline", "host0017", "--key", "wide_table",
                                 "--columns", "c059,c000", "--rows", "2", "--json"])
    assert json.loads(picked.output) == [{"c059": 59, "c000": 0}, {"c059": 60, "c000": 1}]
    bad = runner.invoke(app, ["peek", "--pipeline", "host0017", "--key", "wide_table", "--columns", "nope"])
    assert bad.exit_code != 0 and "no column" in bad.output


def test_work0017_view_thins_a_large_table_and_says_so(host, monkeypatch):
    runner, root = host
    whole = root / "whole.html"
    assert runner.invoke(app, ["view", "--pipeline", "host0017", "--key", "long_preds",
                               "--out", str(whole)]).exit_code == 0
    assert "Large artifact" not in whole.read_text()

    monkeypatch.setattr(views, "MAX_ROWS_READ", 1000)
    thin = root / "thin.html"
    result = runner.invoke(app, ["view", "--pipeline", "host0017", "--key", "long_preds", "--out", str(thin)])
    assert result.exit_code == 0, result.output
    assert "1 row in 4 read (1,000 of 4,000)" in thin.read_text()


def test_work0017_read_for_view_keeps_small_tables_whole(tmp_path):
    path = tmp_path / "t.parquet"
    pl.DataFrame({"a": np.arange(10)}).write_parquet(path)
    df, note = views.read_for_view(path)
    assert df.height == 10 and note == ""
    df, note = views.read_for_view(path, max_rows=4)
    assert df["a"].to_list() == [0, 3, 6, 9] and "1 row in 3 read (4 of 10)" in note


def test_work0017_series_view_pools_a_panel_instead_of_zigzagging():
    single = pl.DataFrame({"t": [0, 1, 2], "x": [1.0, 2.0, 3.0]})
    ((heading, fig),) = views.series_view({"run": single})
    assert heading == "Series" and list(fig.data[0].y) == [1.0, 2.0, 3.0]
    panel = pl.DataFrame({"t": [0, 0, 1, 1], "ticker": ["a", "b", "a", "b"], "x": [1.0, 3.0, 5.0, 7.0]})
    ((heading, fig),) = views.series_view({"run": panel})
    assert "mean over the rows at each order value" in heading
    assert list(fig.data[0].x) == [0, 1] and list(fig.data[0].y) == [2.0, 6.0]
