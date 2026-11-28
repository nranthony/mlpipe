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


# --------------------------------------------------------------------------- review fixes

HOST = '''
import numpy as np
import polars as pl
from mlpipe import kinds
from mlpipe.core.interfaces import Step, StepResult
from mlpipe.steps.associate import AssociateStep
from mlpipe.steps.series import WaveletStep


class Make(Step):
    name = "make"
    inputs = []
    outputs = ["series_table", "labelled_series"]

    def run(self, ctx):
        rng = np.random.default_rng(0)
        a, b = rng.normal(size=200), rng.normal(size=200)
        table = pl.DataFrame({"t": np.arange(200), "feature_a": a, "feature_a2": a + 0.01 * b,
                              "feature_b": b, "y": a + b})
        text = table.with_columns(pl.col("t").cast(pl.Utf8))
        return StepResult(outputs={
            "series_table": ctx.put(table, "series_table", kind=kinds.SERIES),
            "labelled_series": ctx.put(text, "labelled_series", kind=kinds.SERIES),
        })


def build_steps(config):
    steps = [Make(), AssociateStep()]
    if (config.get("pipeline") or {}).get("text_order"):
        steps.append(WaveletStep(levels=2).bound(keys={"series_table": "labelled_series"}))
    return steps


DEFAULT_CONFIG = {"associate": {"k": 2}}
'''


def test_work0016_associate_defaults_to_feature_columns_and_peek_prints_them(tmp_path, monkeypatch):
    (tmp_path / "host0016.py").write_text(HOST)
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    assert runner.invoke(app, ["run", "--pipeline", "host0016", "--tag", "h"]).exit_code == 0
    peeked = runner.invoke(app, ["peek", "--pipeline", "host0016", "--run", "h",
                                 "--key", "item_clusters", "--json"])
    assert peeked.exit_code == 0, peeked.output
    rows = {r["item"]: r["cluster"] for r in json.loads(peeked.output)}
    assert set(rows) == {"feature_a", "feature_a2", "feature_b"}  # `y` is not an item
    assert rows["feature_a"] == rows["feature_a2"] != rows["feature_b"]
    text = runner.invoke(app, ["peek", "--pipeline", "host0016", "--key", "association"])
    assert "3 rows x 4 columns" in text.output and "kind=matrix" in text.output
    missing = runner.invoke(app, ["peek", "--pipeline", "host0016", "--key", "nope"])
    assert missing.exit_code != 0 and "item_clusters" in missing.output


def test_work0016_wavelet_refuses_an_order_column_that_is_not_numeric(tmp_path, monkeypatch):
    (tmp_path / "host0016.py").write_text(HOST)
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(app, ["run", "--pipeline", "host0016", "--set", "pipeline.text_order=true"])
    assert result.exit_code != 0
    assert "not numeric" in (result.output + str(result.exception))


def test_work0016_mingru_keeps_the_variation_of_a_channel_with_a_large_offset():
    import numpy as np

    from mlpipe.backends.mingru_backend import MinGRUBackend
    from mlpipe.backends.sequence import to_array, window_columns

    rng = np.random.default_rng(0)
    cols = window_columns(["feature_x"], 4)
    X = pl.DataFrame(1e7 + 0.3 * rng.normal(size=(300, 4)), schema=cols)
    assert to_array(X)[0].dtype == np.float64
    backend = MinGRUBackend()
    backend.fit(X, X[cols[-1]].to_numpy(), {"epochs": 1, "hidden": 4, "layers": 1})
    standardised = backend._array(X, "test")
    # rounded to float32 first, 1e7 + 0.3 * noise collapses to a handful of values
    assert len(np.unique(standardised)) > 1000
    assert abs(float(standardised.std()) - 1.0) < 0.05


def test_work0016_torch_fits_leave_the_global_rng_alone():
    import numpy as np
    import torch

    from mlpipe.backends.mingru_backend import MinGRUBackend
    from mlpipe.backends.sequence import window_columns

    cols = window_columns(["feature_x"], 3)
    X = pl.DataFrame(np.random.default_rng(1).normal(size=(40, 3)), schema=cols)
    torch.manual_seed(123)
    expected = torch.rand(3)
    torch.manual_seed(123)
    MinGRUBackend().fit(X, X[cols[-1]].to_numpy(), {"epochs": 1, "hidden": 4, "layers": 1})
    assert torch.equal(torch.rand(3), expected)


def test_work0016_saliency_in_time_is_a_mean_over_covering_windows():
    import numpy as np

    from mlpipe.steps.latent import attribute_in_time

    ends = np.arange(10.0, 30.0)
    times, value = attribute_in_time(ends, np.ones_like(ends), np.ones((len(ends), 5)))
    assert times[0] == 6.0 and times[-1] == 29.0
    assert np.allclose(value, 1.0)  # a sum would ramp 1, 2, ..., 5, ..., 2, 1 at the edges


def test_work0016_spectral_embedding_refuses_a_disconnected_graph():
    import numpy as np
    import pytest
    import scipy.sparse as sp

    from mlpipe.steps.graph import laplacian_eigenmaps

    clique = np.ones((6, 6)) - np.eye(6)
    two = sp.csr_matrix(np.block([[clique, np.zeros((6, 6))], [np.zeros((6, 6)), clique]]))
    with pytest.raises(ValueError, match="2 disconnected components"):
        laplacian_eigenmaps(two, 2)
    ring = sp.csr_matrix(np.roll(np.eye(12), 1, axis=1) + np.roll(np.eye(12), -1, axis=1))
    assert laplacian_eigenmaps(ring, 2).shape == (12, 2)
