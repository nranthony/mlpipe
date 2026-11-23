"""work/0016: what the series/graph/latent work changed on the viewing surface:
the `records` kind and view, series drawn one output key at a time, an empty
importance table drawing nothing, and within-run comparison of arms that have no
split (unsupervised)."""

from __future__ import annotations

import json

import polars as pl
from typer.testing import CliRunner

from mlpipe import kinds
from mlpipe.cli import app
from mlpipe.views import PER_KEY, VIEWS, importance_view, records_view

UNSUPERVISED = '''
import polars as pl
from mlpipe import kinds
from mlpipe.core.interfaces import Step, StepResult


class Make(Step):
    name = "make"
    inputs = []
    outputs = ["series_a", "series_b", "ranking"]

    def run(self, ctx):
        t = list(range(20))
        return StepResult(outputs={
            "series_a": ctx.put(pl.DataFrame({"t": t, "x": [float(i) for i in t]}), "series_a", kind=kinds.SERIES),
            "series_b": ctx.put(pl.DataFrame({"t": t, "y": [float(-i) for i in t]}), "series_b", kind=kinds.SERIES),
            "ranking": ctx.put(pl.DataFrame({"t": [3, 7], "score": [2.5, 1.0]}), "ranking", kind=kinds.RECORDS),
        })


class Measure(Step):
    inputs = ["series_a"]
    outputs = []

    def __init__(self, name, value):
        self.name = name
        self.value = value

    def run(self, ctx):
        ctx.log_metric("ari", self.value)
        return StepResult(outputs={})


def build_steps():
    return [Make(), Measure("measure_one", 0.9), Measure("measure_two", 0.4)]
'''


def test_work0016_records_view_shows_the_top_rows():
    assert kinds.RECORDS in kinds.KNOWN and VIEWS[kinds.RECORDS] is records_view
    big = pl.DataFrame({"t": list(range(80)), "score": [float(i) for i in range(80)]})
    ((heading, fig),) = records_view({"run": big})
    assert "first 50 of 80 rows" in heading
    assert list(fig.data[0].header.values) == ["t", "score"]
    assert len(fig.data[0].cells.values[0]) == 50


def test_work0016_importance_view_draws_nothing_for_an_empty_table():
    empty = pl.DataFrame(schema={"model": pl.Utf8, "feature": pl.Utf8, "gain": pl.Float64})
    assert importance_view({"gru": empty}) == []


def test_work0016_unsupervised_arms_are_shown_but_never_ranked(tmp_path, monkeypatch):
    (tmp_path / "unsup0016.py").write_text(UNSUPERVISED)
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    run = runner.invoke(app, ["run", "--pipeline", "unsup0016", "--tag", "u"])
    assert run.exit_code == 0, run.output

    compared = runner.invoke(app, ["compare", "--pipeline", "unsup0016", "--runs", "u", "--json"])
    assert compared.exit_code == 0, compared.output
    result = json.loads(compared.output)
    assert result["mode"] == "arms"
    assert result["metrics"] == {"measure_one": {"ari": 0.9}, "measure_two": {"ari": 0.4}}
    assert result["verdict"]["status"] == "not comparable" and "best" not in result

    # two series outputs of one run: a figure each (PER_KEY), and the ranking is drawn
    assert kinds.SERIES in PER_KEY
    out = tmp_path / "page.html"
    viewed = runner.invoke(app, ["view", "--pipeline", "unsup0016", "--runs", "u", "--out", str(out)])
    assert viewed.exit_code == 0, viewed.output
    assert "3 figures, 0 not drawn" in viewed.output
    page = out.read_text()
    assert "series_a: Series" in page and "series_b: Series" in page and "ranking: Table" in page
