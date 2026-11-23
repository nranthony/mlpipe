"""work/0016 A1 — AssociateStep: cluster the columns of a series table, or a
precomputed similarity matrix."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from mlpipe import kinds
from mlpipe.core.pipeline import Pipeline
from mlpipe.core.store import LocalCasStore
from mlpipe.steps.associate import AssociateConfig, AssociateStep, similarity


def _run(tmp_path, step, seeds: dict, config: dict | None = None):
    store = LocalCasStore(tmp_path / "store")
    seeded = [store.save(obj, key, ext="parquet") for key, obj in seeds.items()]
    result = Pipeline([step], store, tmp_path / "manifests", config or {}).run(seeds=seeded)
    return result, store


def _load(result, store, key):
    return store.load(result["artifacts"][key].content_hash)


def _series(n=300, seed=0) -> pl.DataFrame:
    """Three hidden drivers; items a* follow driver 0, b* driver 1 (one of them
    negated and monotonically warped), c* driver 2."""
    rng = np.random.default_rng(seed)
    kernel = np.ones(10) / 10  # smooth, stationary drivers (random walks correlate by chance)
    d = np.stack([np.convolve(rng.normal(size=n + 9), kernel, "valid") for _ in range(3)], axis=1)
    d = (d / d.std(axis=0))[::-1]  # stored newest first: the step sorts by `t`
    noise = lambda: rng.normal(scale=0.4, size=n)
    return pl.DataFrame({
        "t": np.arange(n)[::-1].copy(),
        "a1": d[:, 0] + noise(), "a2": 2 * d[:, 0] + noise(),
        "b1": d[:, 1] + noise(), "b2": -np.exp(d[:, 1]) + 0.01 * noise(),
        "c1": d[:, 2] + noise(), "c2": d[:, 2] + noise(), "c3": d[:, 2] + noise(),
    })


def test_work0016_associate_recovers_the_drivers(tmp_path):
    result, store = _run(tmp_path, AssociateStep(), {"series_table": _series()}, {"associate": {"k": 3}})
    clusters = _load(result, store, "item_clusters")
    assert clusters.columns == ["item", "cluster"] and clusters["cluster"].dtype == pl.Int32
    label = dict(zip(clusters["item"].to_list(), clusters["cluster"].to_list(), strict=True))
    assert label == {"a1": 0, "a2": 0, "b1": 1, "b2": 1, "c1": 2, "c2": 2, "c3": 2}
    assoc = _load(result, store, "association")
    assert assoc.columns == ["item", "a1", "a2", "b1", "b2", "c1", "c2", "c3"]
    s = assoc.drop("item").to_numpy()
    assert np.allclose(s, s.T) and np.allclose(np.diag(s), 1.0) and s.min() >= 0
    assert s[2, 3] > 0.9  # b2 = -exp(b1 / 10): |Spearman| sees through sign and warp
    m = result["manifests"][0]
    assert m["kinds"] == {"association": kinds.MATRIX, "item_clusters": kinds.ASSIGNMENTS}
    assert m["meta"]["associate"]["clusters"] == 3 and m["metrics"]["n_clusters"] == 3


def test_work0016_associate_threshold_pearson_and_signed(tmp_path):
    df = _series()
    result, store = _run(tmp_path / "thr", AssociateStep(), {"series_table": df},
                         {"associate": {"threshold": 0.3}})
    assert _load(result, store, "item_clusters")["cluster"].n_unique() == 3
    # signed: b2 moves against b1, so it no longer joins it
    s = similarity(df.select("b1", "b2").to_numpy(), "spearman", absolute=False)
    assert s[0, 1] == 0.0
    p = similarity(df.select("a1", "a2").to_numpy(), "pearson", absolute=True)
    assert p[0, 1] == pytest.approx(abs(np.corrcoef(df["a1"], df["a2"])[0, 1]))
    result, store = _run(tmp_path / "cols", AssociateStep(), {"series_table": df},
                         {"associate": {"k": 1, "columns": ["a1", "c1"]}})
    assert _load(result, store, "item_clusters")["cluster"].to_list() == [0, 0]


def test_work0016_associate_refusals(tmp_path):
    df = _series(50)
    with pytest.raises(ValueError, match="not both"):
        AssociateConfig(k=2, threshold=0.5)
    with pytest.raises(ValueError, match="cannot form 9"):
        _run(tmp_path / "k", AssociateStep(), {"series_table": df}, {"associate": {"k": 9}})
    with pytest.raises(ValueError, match="constant"):
        _run(tmp_path / "c", AssociateStep(), {"series_table": df.with_columns(pl.lit(1.0).alias("a1"))})
    with pytest.raises(ValueError, match="not usable"):
        _run(tmp_path / "m", AssociateStep(), {"series_table": df}, {"associate": {"columns": ["zz"]}})
    holes = df.with_columns(pl.when(pl.col("t") > 1).then(None).otherwise(pl.col("a1")).alias("a1"))
    with pytest.raises(ValueError, match="complete rows"):
        _run(tmp_path / "n", AssociateStep(), {"series_table": holes})


def _matrix(items, s) -> pl.DataFrame:
    return pl.DataFrame({"item": items}).hstack(pl.from_numpy(np.asarray(s, dtype=float), schema=items))


def test_work0016_associate_precomputed_similarity(tmp_path):
    step = AssociateStep(precomputed=True)
    assert step.inputs == ["similarity"] and AssociateStep().inputs == ["series_table"]
    assert step.params()["precomputed"] is True  # in the signature
    s = [[1.0, 0.9, 0.1, 0.0], [0.9, 1.0, 0.2, 0.1], [0.1, 0.2, 1.0, 0.8], [0.0, 0.1, 0.8, 1.0]]
    items = ["w", "x", "y", "z"]
    result, store = _run(tmp_path / "ok", step, {"similarity": _matrix(items, s)}, {"associate": {"k": 2}})
    assert _load(result, store, "item_clusters")["cluster"].to_list() == [0, 0, 1, 1]
    assert _load(result, store, "association").equals(_matrix(items, s))
    assert result["manifests"][0]["meta"]["associate"]["method"] is None
    # a strict distance cut leaves every item alone
    result, store = _run(tmp_path / "thr", step, {"similarity": _matrix(items, s)},
                         {"associate": {"threshold": 0.05}})
    assert _load(result, store, "item_clusters")["cluster"].to_list() == [0, 1, 2, 3]

    bad = {
        "not symmetric": [[1.0, 0.9], [0.8, 1.0]],
        "diagonal": [[0.9, 0.5], [0.5, 1.0]],
        r"in \[0, 1\]": [[1.0, 1.5], [1.5, 1.0]],
        "NaN": [[1.0, np.nan], [np.nan, 1.0]],
    }
    for i, (match, m) in enumerate(bad.items()):
        with pytest.raises(ValueError, match=match):
            _run(tmp_path / f"bad{i}", step, {"similarity": _matrix(["p", "q"], m)})
    with pytest.raises(ValueError, match="named and ordered"):
        _run(tmp_path / "names", step,
             {"similarity": _matrix(["p", "q"], np.eye(2)).rename({"q": "r"})})
    with pytest.raises(ValueError, match="Utf8 `item`"):
        _run(tmp_path / "first", step, {"similarity": _matrix(["p", "q"], np.eye(2)).drop("item")})


def test_work0016_associate_signature_differs_by_mode(tmp_path):
    from mlpipe.core.signature import step_signature

    a, b = AssociateStep(), AssociateStep(precomputed=True)
    assert a.params() != b.params()
    assert step_signature(a, {}, {}) != step_signature(b, {}, {})
