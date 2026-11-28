"""work/0016 series slice: lag-column layout (S1), the causal wavelet bank and the
window table (S2), the minGRU backend (S3), the latent step (S4) and the
`demo-series` pipeline (S5). Toy data only; every run's data lives under tmp_path."""

from __future__ import annotations

import json
import pickle

import numpy as np
import polars as pl
import pytest
from typer.testing import CliRunner

from mlpipe import kinds
from mlpipe.backends.sequence import lag_column, layout, to_array, window_columns
from mlpipe.cli import app
from mlpipe.core.manifest import ManifestLog
from mlpipe.core.pipeline import Pipeline
from mlpipe.core.store import LocalCasStore
from mlpipe.steps import demo_series
from mlpipe.steps.latent import LatentStep, attribute_in_time, robust_z
from mlpipe.steps.series import (
    WaveletStep,
    WindowConfig,
    WindowStep,
    atrous,
    window_rows,
)

# --------------------------------------------------------------------------- helpers


def _run(tmp_path, steps, seeds: dict, config: dict | None = None):
    store = LocalCasStore(tmp_path / "store")
    seeded = [store.save(obj, key, ext=ext) for key, (obj, ext) in seeds.items()]
    result = Pipeline(steps, store, tmp_path / "manifests", config or {}).run(seeds=seeded)
    return result, store


def _load(result, store, key):
    return store.load(result["artifacts"][key].content_hash)


def _series(n: int = 300, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    return pl.DataFrame({"t": t, "feature_a": np.sin(t / 5) + rng.normal(scale=0.1, size=n),
                         "feature_b": rng.normal(size=n), "label": t % 3,
                         "y": np.cos(t / 5)})


def _windows(n: int, seq_len: int, channels: int, seed: int = 0) -> tuple[pl.DataFrame, np.ndarray]:
    """Random windows; y depends only on channel 0 (its last three lags)."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, seq_len, channels))
    y = x[:, -1, 0] + 0.5 * x[:, -2, 0] - 0.5 * x[:, -3, 0]
    names = window_columns([f"feature_c{i}" for i in range(channels)], seq_len)
    return pl.DataFrame(x.reshape(n, -1), schema=names), y


# --------------------------------------------------------------------------- S1 sequence layout


def test_work0016_lag_columns_and_layout_roundtrip():
    assert lag_column("feature_x", 3) == "feature_x__t-3"
    cols = window_columns(["feature_a", "feature_b"], 3)
    assert cols == ["feature_a__t-2", "feature_b__t-2", "feature_a__t-1", "feature_b__t-1",
                    "feature_a__t-0", "feature_b__t-0"]
    assert layout(cols) == (["feature_a", "feature_b"], 3)
    df = pl.DataFrame(np.arange(12, dtype=float).reshape(2, 6), schema=cols)
    arr, channels = to_array(df)
    assert arr.shape == (2, 3, 2) and channels == ["feature_a", "feature_b"]
    assert arr[0, 0].tolist() == [0.0, 1.0]  # oldest first
    assert arr[0, -1].tolist() == [4.0, 5.0]  # the window's end


def test_work0016_layout_refuses_other_columns_gaps_and_order():
    with pytest.raises(ValueError, match="not a lag column"):
        layout(["feature_a__t-0", "feature_b"])
    with pytest.raises(ValueError, match="incomplete"):
        layout(["feature_a__t-1", "feature_b__t-1", "feature_a__t-0"])
    with pytest.raises(ValueError, match="out of order"):
        layout(["feature_a__t-0", "feature_a__t-1"])
    with pytest.raises(ValueError, match="lag"):
        lag_column("x", -1)


# --------------------------------------------------------------------------- S2 wavelet


def test_work0016_haar_bands_sum_back_to_the_signal():
    x = np.random.default_rng(0).normal(size=(200, 2))
    details, approx, start = atrous(x, 3)
    assert start == 7  # (2 - 1) * (2^3 - 1)
    assert np.isnan(approx[:start]).all() and np.isfinite(approx[start:]).all()
    total = approx + sum(details)
    np.testing.assert_allclose(total[start:], x[start:], atol=1e-12)


def test_work0016_wavelet_is_causal():
    rng = np.random.default_rng(1)
    x = rng.normal(size=120)
    cut = 60
    y = x.copy()
    y[cut + 1:] = rng.normal(size=len(x) - cut - 1)  # change everything after t = cut
    for a, b in zip([*atrous(x, 3)[0], atrous(x, 3)[1]], [*atrous(y, 3)[0], atrous(y, 3)[1]],
                    strict=True):
        np.testing.assert_array_equal(a[: cut + 1], b[: cut + 1])
        assert not np.allclose(a[cut + 1:], b[cut + 1:], equal_nan=True)


def test_work0016_other_wavelets_name_the_extra_when_pywavelets_is_missing():
    try:
        import pywt  # noqa: F401
    except ImportError:
        with pytest.raises(ImportError, match=r"mlpipe\[wavelet\]"):
            atrous(np.zeros(50), 2, "db2")
    else:
        pytest.skip("PyWavelets is installed; the missing-extra error cannot be seen")


def test_work0016_pywavelets_filter_is_causal_and_sums_back():
    pytest.importorskip("pywt")
    rng = np.random.default_rng(2)
    x = rng.normal(size=200)
    details, approx, start = atrous(x, 2, "db2")
    assert start == 3 * 3  # (4 - 1) * (2^2 - 1)
    np.testing.assert_allclose((approx + sum(details))[start:], x[start:], atol=1e-10)
    y = x.copy()
    y[101:] = 0.0
    np.testing.assert_array_equal(atrous(y, 2, "db2")[1][:101], approx[:101])


def test_work0016_pywavelets_filter_puts_its_weight_on_recent_samples():
    pytest.importorskip("pywt")
    from mlpipe.steps.series import lowpass

    for name in ("db2", "db4", "sym5", "coif2"):
        h = lowpass(name)
        lag = np.arange(len(h))
        assert abs(h.sum() - 1.0) < 1e-12
        assert (h**2 * lag).sum() <= (h[::-1] ** 2 * lag).sum(), name
    # a slow ramp through a causal low-pass comes out late; db4 by under two samples a level
    ramp = np.arange(400.0)
    _, approx, start = atrous(ramp, 1, "db4")
    assert 0.0 < (ramp - approx)[start:].mean() < 2.0


def test_work0016_wavelet_step_bands_share_rows_or_keep_their_resolution(tmp_path):
    df = _series(200)
    for decimate in (False, True):
        root = tmp_path / str(decimate)
        result, store = _run(root, [WaveletStep(levels=3)], {"series_table": (df, "parquet")},
                             {"wavelet": {"decimate": decimate}})
        bands = {k: _load(result, store, f"band_{k}") for k in ("d1", "d2", "d3", "a3")}
        for every, band in zip((2, 4, 8, 8) if decimate else (1, 1, 1, 1), bands.values(), strict=True):
            assert band.columns == df.columns  # order column first, every column carried
            assert band["label"].to_list() == df["label"].to_list()[7::every]
        if not decimate:
            assert {b["t"].to_list()[0] for b in bands.values()} == {7}
            assert len({b.height for b in bands.values()}) == 1
            assert bands["d1"]["t"].to_list() == bands["a3"]["t"].to_list()
            total = sum(b.select("feature_a", "feature_b").to_numpy() for b in bands.values())
            np.testing.assert_allclose(total, df.select("feature_a", "feature_b").to_numpy()[7:],
                                       atol=1e-12)
            assert bands["d1"]["y"].to_list() == df["y"].to_list()[7:]  # target untouched
        else:
            assert [bands[k]["t"].to_list()[:2] for k in ("d1", "d2", "d3", "a3")] == [
                [7, 9], [7, 11], [7, 15], [7, 15]]
        energy = _load(result, store, "wavelet_energy")
        assert energy["band"].to_list() == ["d1", "d2", "d3", "a3"]
        np.testing.assert_allclose(energy.select("feature_a", "feature_b").sum().to_numpy(), 1.0)
        kinds_of = result["manifests"][0]["kinds"]
        assert kinds_of["band_d1"] == kinds.SERIES and kinds_of["wavelet_energy"] == kinds.MATRIX


# --------------------------------------------------------------------------- S2 windows


def test_work0016_window_rows_never_straddle_a_block_and_align_by_warmup():
    t = np.arange(100.0)
    cfg = WindowConfig(seq_len=5, horizon=2, block_size=50, origin=0.0, warmup=12)
    ends, blocks, step = window_rows(t, cfg)
    assert step == 1.0
    assert ends.min() == 12 and 47 in ends and 48 not in ends  # 47 + 2 = 49: last in block 0
    assert set(ends) & set(range(48, 62)) == set()  # block 1: warm-up to 62
    assert (blocks == ends // 50).all()
    # a table trimmed at the start (a wavelet band, 7 rows) ends its windows at the
    # same times, because the warm-up covers the trimming plus a window (7 + 4 <= 12)
    trimmed, _, _ = window_rows(t[7:], cfg)
    np.testing.assert_array_equal(t[7:][trimmed], t[ends])
    # without enough warm-up it does not
    short = cfg.model_copy(update={"warmup": 0})
    assert len(window_rows(t[7:], short)[0]) != len(window_rows(t, short)[0])


def test_work0016_window_step_layout_values_and_validation_blocks(tmp_path):
    df = _series(300)
    cfg = {"window": {"target": "y", "seq_len": 4, "horizon": 1, "block_size": 50,
                      "validation_fraction": 0.3, "carry": ["label"]}}
    result, store = _run(tmp_path, [WindowStep()], {"series_table": (df, "parquet")}, cfg)
    train, valid = _load(result, store, "feature_table"), _load(result, store, "feature_validation")
    names = window_columns(["feature_a", "feature_b"], 4)
    assert train.columns == ["t", "block", "step", *names, "label", "y"]
    row = train.row(0, named=True)
    end = row["t"]
    for k in range(4):
        assert row[lag_column("feature_a", k)] == df["feature_a"][end - k]
    assert row["y"] == df["y"][end + 1] and row["label"] == df["label"][end]
    assert sorted(set(valid["block"])) == [4, 5] and max(train["block"]) == 3  # ceil(0.3 * 6)
    assert set(train["t"]).isdisjoint(valid["t"])


def test_work0016_window_step_refusals(tmp_path):
    df = _series(100)
    irregular = df.filter(pl.col("t") != 10)
    with pytest.raises(ValueError, match="regular grid"):
        _run(tmp_path / "a", [WindowStep()], {"series_table": (irregular, "parquet")},
             {"window": {"target": "y", "seq_len": 3, "block_size": 50}})
    with pytest.raises(ValueError, match="no window"):
        _run(tmp_path / "b", [WindowStep()], {"series_table": (df, "parquet")},
             {"window": {"target": "y", "seq_len": 30, "block_size": 20}})


# --------------------------------------------------------------------------- S3 minGRU


def test_work0016_mingru_parallel_and_sequential_forms_agree():
    torch = pytest.importorskip("torch")
    from mlpipe.backends.mingru_backend import build_net, net_states

    torch.manual_seed(0)
    net = build_net(3, 8, 2)
    x = torch.randn(5, 12, 3)
    with torch.no_grad():
        par = net_states(net, x, "parallel")
        seq = net_states(net, x, "sequential")
    for a, b in zip(par, seq, strict=True):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)


def test_work0016_mingru_fits_predicts_and_pickles():
    pytest.importorskip("torch")
    from mlpipe.backends.mingru_backend import MinGRUBackend

    X, y = _windows(400, 6, 2)
    params = {"hidden": 8, "layers": 2, "epochs": 30, "batch_size": 128, "lr": 1e-2,
              "device": "cpu", "threads": 1}
    model = MinGRUBackend()
    model.fit(X[:300], y[:300], params, eval_set=(X[300:], y[300:]))
    pred = model.predict(X[300:])
    assert pred.shape == (100,) and np.corrcoef(pred, y[300:])[0, 1] > 0.8
    assert set(model.history()) == {"train_mse", "valid_mse"} and len(model.history()["train_mse"]) == 30
    assert model.feature_importance() is None
    assert model.embed(X[:7]).shape == (7, 8) and model.latent(X[:7], 0).shape == (7, 8)
    assert model.saliency(X[:7]).shape == (7, 6)
    clone = pickle.loads(pickle.dumps(model))
    np.testing.assert_allclose(clone.predict(X[300:]), pred, rtol=1e-6)
    parallel = pickle.loads(pickle.dumps(model))
    parallel._params = {**parallel._params, "scan": "parallel"}
    np.testing.assert_allclose(parallel.predict(X[300:]), pred, atol=1e-5)


def test_work0016_mingru_refusals():
    pytest.importorskip("torch")
    from mlpipe.backends.mingru_backend import MinGRUBackend

    X, y = _windows(50, 4, 2)
    with pytest.raises(ValueError, match="null/NaN"):
        MinGRUBackend().fit(X.with_columns(pl.lit(None, dtype=pl.Float64).alias(X.columns[0])), y,
                            {"epochs": 1, "device": "cpu"})
    with pytest.raises(MemoryError, match="VRAM"):
        MinGRUBackend().fit(X, y, {"hidden": 4096, "batch_size": 100000, "device": "cpu"})
    with pytest.raises(ValueError, match="unknown params"):
        MinGRUBackend().fit(X, y, {"hiden": 8})
    with pytest.raises(ValueError, match="not a lag column"):
        MinGRUBackend().fit(X.rename({X.columns[0]: "feature_x"}), y, {"epochs": 1})
    model = MinGRUBackend()
    model.fit(X, y, {"epochs": 1, "hidden": 4, "device": "cpu"})
    other, _ = _windows(5, 3, 2)
    with pytest.raises(ValueError, match="fitted on"):
        model.predict(other)


def test_work0016_mingru_saliency_is_zero_for_an_ignored_channel():
    torch = pytest.importorskip("torch")
    from mlpipe.backends.mingru_backend import MinGRUBackend

    X, y = _windows(600, 6, 2, seed=3)  # y reads channel 0 only
    model = MinGRUBackend()
    model.fit(X, y, {"hidden": 8, "layers": 1, "epochs": 40, "batch_size": 128, "lr": 1e-2,
                     "device": "cpu", "threads": 1})
    by_channel = model.saliency(X[:200], by_channel=True)
    assert by_channel.shape == (200, 6, 2)
    share = by_channel[..., 1].sum() / by_channel.sum()
    assert share < 0.1, share  # trained: the ignored channel carries little attribution
    np.testing.assert_allclose(model.saliency(X[:200]), by_channel.sum(axis=-1), rtol=1e-5)
    # constructed: a channel no weight reads gets exactly zero saliency
    with torch.no_grad():
        for gate in ("z", "h"):
            model._net["layers"][0][gate].weight[:, 1] = 0.0
    assert np.abs(model.saliency(X[:50], by_channel=True)[..., 1]).max() == 0.0


# --------------------------------------------------------------------------- S4 latent


class PredictOnly:
    """A backend with only the ModelBackend port."""

    def predict(self, X):
        return np.zeros(X.height)


def test_work0016_robust_z_and_attribution_in_time():
    z = robust_z(np.array([1.0, 1.0, 2.0, 1.0, 10.0, np.nan]))
    assert np.argmax(np.nan_to_num(z, nan=-1)) == 4 and np.isnan(z[-1])
    times, value = attribute_in_time(np.array([5.0, 6.0]), np.array([1.0, 1.0]),
                                     np.array([[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]]))
    assert times.tolist() == [3.0, 4.0, 5.0, 6.0]
    # each lag relative to its mean over the windows (5.5, 11, 16.5), then the mean
    # over the windows covering each time
    rel = np.array([[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]]) / np.array([5.5, 11.0, 16.5])
    assert np.allclose(value, [rel[0, 0], (rel[0, 1] + rel[1, 0]) / 2,
                               (rel[0, 2] + rel[1, 1]) / 2, rel[1, 2]])


def test_work0016_latent_step_outputs_and_needs_the_capability(tmp_path):
    pytest.importorskip("torch")
    from mlpipe.backends.mingru_backend import MinGRUBackend

    df = _series(200)
    cfg = {"window": {"target": "y", "seq_len": 5, "block_size": 100, "validation_fraction": 0.5}}
    result, store = _run(tmp_path / "w", [WindowStep()], {"series_table": (df, "parquet")}, cfg)
    train, valid = _load(result, store, "feature_table"), _load(result, store, "feature_validation")
    feats = [c for c in train.columns if c.startswith("feature_")]
    model = MinGRUBackend()
    model.fit(train.select(feats), train["y"].to_numpy(),
              {"hidden": 6, "epochs": 3, "device": "cpu", "threads": 1})
    result, store = _run(tmp_path / "l", [LatentStep()],
                         {"model": ({"full": model}, "joblib"), "feature_validation": (valid, "parquet")},
                         {"latent": {"top": 3, "components": 2}})
    latent = _load(result, store, "latent")
    assert latent.columns == ["t", "block", "step", "y", *(f"e{i}" for i in range(6))]
    timeline = _load(result, store, "latent_timeline")
    assert timeline.columns == ["t", "pc1", "pc2", "speed", "prediction", "y"]
    assert timeline["speed"].null_count() == 1  # the first window has no predecessor
    sal = _load(result, store, "saliency_timeline")
    assert sal["t"].min() == valid["t"].min() - 4 and sal["t"].max() == valid["t"].max()
    lags = _load(result, store, "saliency_lags")
    assert lags["feature"].to_list() == ["t-4", "t-3", "t-2", "t-1", "t-0"]
    moments = _load(result, store, "key_moments")
    assert moments.columns == ["t", "source", "score", "rank"]
    assert moments.group_by("source").len().sort("source").rows() == [("saliency", 3), ("speed", 3)]
    assert result["manifests"][0]["kinds"] == {
        "latent": kinds.EMBEDDING, "latent_timeline": kinds.SERIES,
        "saliency_timeline": kinds.SERIES, "saliency_lags": kinds.ATTRIBUTION,
        "key_moments": kinds.RECORDS}

    with pytest.raises(TypeError, match="latent"):
        _run(tmp_path / "n", [LatentStep()],
             {"model": ({"full": PredictOnly()}, "joblib"), "feature_validation": (valid, "parquet")})


# --------------------------------------------------------------------------- S5 demo-series


def _invoke(root, *args):
    return CliRunner().invoke(app, [*args, "--store-dir", str(root / "store"),
                                    "--manifests-dir", str(root / "manifests")])


def _latest(root) -> list[dict]:
    entries = ManifestLog(root / "manifests").entries()
    return [m for m in entries if m["run_id"] == entries[-1]["run_id"]]


@pytest.fixture(scope="module")
def series_run(tmp_path_factory):
    pytest.importorskip("torch")
    root = tmp_path_factory.mktemp("series")
    first = _invoke(root, "run", "--pipeline", "demo-series", "--tag", "base")
    assert first.exit_code == 0, first.output
    return root, _latest(root)


def test_work0016_demo_series_runs_then_caches(series_run):
    root, first = series_run
    assert [m["step"] for m in first] == [
        "make", "wavelet",
        *(f"{s}_{b}" for b in ("raw", "d1", "a3") for s in ("window", "cvplan", "train", "score", "latent")),
        "blend", "score_blend"]
    assert {m["status"] for m in first} == {"success"}
    second = _invoke(root, "run", "--pipeline", "demo-series")
    assert second.exit_code == 0, second.output
    assert {m["status"] for m in _latest(root)} == {"cached"}


def test_work0016_demo_series_arms_are_comparable(series_run):
    root, _ = series_run
    result = CliRunner().invoke(app, ["compare", "--pipeline", "demo-series", "--runs", "base", "--json",
                                      "--manifests-dir", str(root / "manifests")])
    assert result.exit_code == 0, result.output
    c = json.loads(result.output)
    assert c["mode"] == "arms"
    assert [r["run_id"] for r in c["runs"]] == ["score_raw", "score_d1", "score_a3", "score_blend"]
    assert c["verdict"]["status"] == "comparable", c["verdict"]
    assert len({(h["plan_hash"], h["rows_hash"]) for h in c["hashes"].values()}) == 1
    assert c["metrics"]["score_raw"]["corr"] > 0.7  # the raw arm learns the forecast


def test_work0016_demo_series_key_moments_find_the_injected_events(series_run):
    """Acceptance 1: the events inside the validation blocks (the rows LatentStep
    reads) are the raw arm's top three key moments by latent speed. Saliency (per lag,
    relative, averaged over covering windows) is the weaker signal here: it ranks two
    of the three in its top five, and the test says so rather than asking for three."""
    root, first = series_run
    store = LocalCasStore(root / "store")
    out = {k: h for m in first for k, h in m["outputs"].items()}
    valid = store.load(out["feature_validation_raw"])
    events = [e for e in demo_series.EVENTS if valid["t"].min() <= e <= valid["t"].max()]
    assert len(events) == 3
    moments = store.load(out["key_moments_raw"])
    for source, rank, needed in (("speed", 3, 3), ("saliency", 5, 2)):
        top = moments.filter((pl.col("source") == source) & (pl.col("rank") <= rank))["t"].to_numpy()
        found = [e for e in events if np.abs(top - e).min() <= 2]
        assert len(found) >= needed, (source, top.tolist())


def test_work0016_demo_series_decimated_bands_are_not_comparable(series_run):
    root, _ = series_run
    result = _invoke(root, "run", "--pipeline", "demo-series", "--tag", "dec",
                     "--set", "wavelet.decimate=true")
    assert result.exit_code == 0, result.output
    steps = [m["step"] for m in _latest(root)]
    assert "blend" not in steps and "score_blend" not in steps
    result = CliRunner().invoke(app, ["compare", "--pipeline", "demo-series", "--runs", "dec", "--json",
                                      "--manifests-dir", str(root / "manifests")])
    c = json.loads(result.output)
    assert c["verdict"]["status"] == "not comparable", c["verdict"]
    assert "best" not in c or not c["best"]
    assert c["metrics"]["score_d1"]["n_rows"] < c["metrics"]["score_raw"]["n_rows"]


def test_work0016_demo_series_view_draws_every_series_kind(series_run, tmp_path):
    root, _ = series_run
    page = tmp_path / "view.html"
    result = _invoke(root, "view", "--pipeline", "demo-series", "--runs", "base", "--out", str(page))
    assert result.exit_code == 0, result.output
    html = page.read_text()
    for heading in ("Series", "Matrix", "Embedding PCA: latent_raw", "Attribution", "Metrics"):
        assert heading in html
    # only kinds that have no view are left undrawn (model, split, table)
    assert "3 not drawn" in result.output


def test_work0016_demo_series_bands_are_validated():
    with pytest.raises(ValueError, match="pipeline.bands"):
        demo_series.build_steps({"pipeline": {"bands": ["raw", "d9"]}})
    steps = [s.name for s in demo_series.build_steps({"pipeline": {"bands": ["raw"]}})]
    assert steps == ["make", "window_raw", "cvplan_raw", "train_raw", "score_raw", "latent_raw"]
