"""work/0017 P1: panel (per-entity) series in WaveletStep, WindowStep and LatentStep.

The plan's acceptance items: (a) without `entity_column` nothing changes; (b) per
entity, a panel of interleaved, shuffled entities gives exactly the rows the
single-series step gives for that entity alone; (c) changing one entity changes no
other entity's outputs; (d) an absent date removes exactly what reads it and nothing
is filled; (e) narrow dtypes stay narrow; (f) a panel end to end through the CLI.
Toy data only; every run's data lives under tmp_path."""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal
from typer.testing import CliRunner

from mlpipe.backends.sequence import lag_column
from mlpipe.cli import app
from mlpipe.core.manifest import ManifestLog
from mlpipe.core.pipeline import Pipeline
from mlpipe.core.store import LocalCasStore
from mlpipe.steps.latent import LatentStep, attribute_in_time, attribute_per_entity
from mlpipe.steps.series import WaveletStep, WindowStep

# --------------------------------------------------------------------------- helpers

# entity -> (first t, rows): different lengths and start dates; "e" starts the step
# after "d" ends, so a run or a filter that crossed from one entity to the next (they
# are adjacent once sorted) would read d's last rows into e's first coefficients
SPANS = {"a": (0, 300), "b": (37, 223), "c": (5, 395), "d": (120, 61), "e": (181, 80)}
BANDS = ("band_d1", "band_d2", "band_d3", "band_a3")
CHANNELS = ("feature_a", "feature_b")
WINDOW = {"target": "y", "seq_len": 4, "horizon": 2, "block_size": 50.0, "origin": 0.0,
          "warmup": 6.0, "validation_fraction": 0.3, "carry": ["label"]}


def _run(root, steps, seeds: dict, config: dict | None = None):
    store = LocalCasStore(root / "store")
    seeded = [store.save(obj, key, ext=ext) for key, (obj, ext) in seeds.items()]
    result = Pipeline(steps, store, root / "manifests", config or {}).run(seeds=seeded)
    return result, store


def _load(result, store, key):
    return store.load(result["artifacts"][key].content_hash)


def _meta(result, step: str) -> dict:
    return next(m for m in result["manifests"] if m["step"] == step)["meta"][step]


def _panel(spans: dict = SPANS, seed: int = 0) -> pl.DataFrame:
    """Entities on very different levels (a value read across entities shows), the
    entity column not second, rows interleaved and shuffled."""
    rng = np.random.default_rng(seed)
    frames = []
    for k, (name, (start, n)) in enumerate(spans.items()):
        t = start + np.arange(n)
        level = 100.0 * (k + 1)
        frames.append(pl.DataFrame({
            "t": t, "feature_a": level + 10 * np.sin(t / 5 + k) + rng.normal(size=n),
            "entity": [name] * n, "feature_b": (k + 1) * rng.normal(size=n), "label": t % 3,
            "y": level + np.cos(t / 5 + k),
        }))
    return pl.concat(frames).sample(fraction=1.0, shuffle=True, seed=seed + 1)


def _alone(df: pl.DataFrame, name: str) -> pl.DataFrame:
    """One entity as a single series (the entity column dropped)."""
    return df.filter(pl.col("entity") == name).drop("entity")


def _of(table: pl.DataFrame, name: str) -> pl.DataFrame:
    return table.filter(pl.col("entity") == name).drop("entity").sort("t")


def _windows(root, df, cfg) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    result, store = _run(root, [WindowStep()], {"series_table": (df, "parquet")}, {"window": cfg})
    return _load(result, store, "feature_table"), _load(result, store, "feature_validation"), result


def _all_windows(root, df, cfg) -> pl.DataFrame:
    train, valid, _ = _windows(root, df, cfg)
    return pl.concat([train, valid])


def _bands(root, df, cfg, levels: int = 3) -> tuple[dict[str, pl.DataFrame], dict]:
    result, store = _run(root, [WaveletStep(levels=levels)], {"series_table": (df, "parquet")},
                         {"wavelet": cfg})
    return {k: _load(result, store, k) for k in result["artifacts"] if k.startswith("band_")}, result


def _check_reads(windows: pl.DataFrame, source: pl.DataFrame, seq_len: int, horizon: int) -> None:
    """Every lag value is the source's value of that entity at exactly t - k, and the
    target its value at t + horizon: nothing filled, nothing read across entities."""
    src = source.select("entity", "t", *CHANNELS, "y")
    for k in range(seq_len):
        lagged = windows.select("entity", (pl.col("t") - k).alias("t"),
                                *(pl.col(lag_column(c, k)).alias(c) for c in CHANNELS))
        joined = lagged.join(src, on=["entity", "t"], how="left", suffix="_src")
        for c in CHANNELS:
            assert joined[f"{c}_src"].null_count() == 0, (c, k)
            assert (joined[c] == joined[f"{c}_src"]).all(), (c, k)
    target = windows.select("entity", (pl.col("t") + horizon).alias("t"), "y").join(
        src, on=["entity", "t"], how="left", suffix="_src")
    assert target["y_src"].null_count() == 0 and (target["y"] == target["y_src"]).all()


# --------------------------------------------------------------------------- (a) unchanged without it


def test_work0017_no_entity_column_is_the_single_series_path(tmp_path):
    df = _alone(_panel(), "a").with_columns(pl.col("feature_b").mul(20).round().cast(pl.Int8))
    seeds = {"series_table": (df, "parquet")}
    window = {k: v for k, v in WINDOW.items() if k != "origin"}
    for step, key, cfg in ((WaveletStep(levels=3), "wavelet", {"decimate": True}),
                           (WindowStep(), "window", window)):
        plain, _ = _run(tmp_path / f"{key}_plain", [step], seeds, {key: cfg})
        none, _ = _run(tmp_path / f"{key}_none", [step], seeds, {key: {**cfg, "entity_column": None}})
        hashes = [{k: a.content_hash for k, a in r["artifacts"].items()} for r in (plain, none)]
        assert hashes[0] == hashes[1]
    train, _, _ = _windows(tmp_path / "w", df, window)
    assert train[lag_column("feature_b", 0)].dtype == pl.Float64  # the single path: Float64, as today


def test_work0017_one_entity_panel_is_the_single_series(tmp_path):
    """With one entity and the default origin (the smallest order value), the panel is
    the single series plus its entity column."""
    df = _panel({"a": (3, 240)})
    window = {k: v for k, v in WINDOW.items() if k != "origin"}
    panel, _, _ = _windows(tmp_path / "p", df, {**window, "entity_column": "entity"})
    alone, _, _ = _windows(tmp_path / "s", _alone(df, "a"), window)
    assert_frame_equal(_of(panel, "a"), alone, check_exact=True)
    bands, _ = _bands(tmp_path / "pb", df, {"entity_column": "entity"})
    single, _ = _bands(tmp_path / "sb", _alone(df, "a"), {})
    for key in BANDS:
        assert_frame_equal(_of(bands[key], "a"), single[key], check_exact=True)


# --------------------------------------------------------------------------- (b) per entity = alone


@pytest.mark.parametrize(("stride", "horizon"), [(1, 2), (3, 0)])
def test_work0017_panel_windows_equal_each_entity_alone(tmp_path, stride, horizon):
    df = _panel()
    cfg = {**WINDOW, "stride": stride, "horizon": horizon}
    train, valid, result = _windows(tmp_path / "panel", df, {**cfg, "entity_column": "entity"})
    assert train.columns[:4] == ["t", "entity", "block", "step"]
    both = pl.concat([train, valid])
    for name in SPANS:
        alone = _all_windows(tmp_path / name, _alone(df, name), cfg).sort("t")
        assert alone.height > 0
        assert_frame_equal(_of(both, name), alone, check_exact=True)
    _check_reads(both, df, cfg["seq_len"], horizon)
    # blocks are in time, shared: the validation tables are the panel's last blocks
    blocks = sorted(set(both["block"]))
    assert sorted(set(valid["block"])) == blocks[-math.ceil(0.3 * len(blocks)):]
    assert max(train["block"]) < min(valid["block"])
    # "d" ends at t = 180, before the validation blocks: it contributes none there
    assert "d" in set(train["entity"]) and "d" not in set(valid["entity"])
    meta = _meta(result, "window")
    assert meta["entities"] == meta["entities_with_windows"] == len(SPANS)
    assert meta["gaps"] == 0 and meta["gap_dropped_windows"] == 0


@pytest.mark.parametrize("wavelet", ["haar", "db2"])
def test_work0017_panel_bands_equal_each_entity_alone(tmp_path, wavelet):
    if wavelet != "haar":
        pytest.importorskip("pywt")
    df = _panel()
    bands, result = _bands(tmp_path / "panel", df,
                           {"decimate": False, "wavelet": wavelet, "entity_column": "entity"})
    assert bands["band_d1"].columns == ["t", "entity", "feature_a", "feature_b", "label", "y"]
    for name in SPANS:
        alone, _ = _bands(tmp_path / name, _alone(df, name), {"decimate": False, "wavelet": wavelet})
        for key in BANDS:
            assert_frame_equal(_of(bands[key], name), alone[key], check_exact=True)
    meta = _meta(result, "wavelet")
    start = meta["trimmed_rows"]
    assert meta["warmup_dropped_rows"] == start * len(SPANS) and meta["gap_dropped_rows"] == 0
    energy = _load(*_run(tmp_path / "e", [WaveletStep(levels=3)], {"series_table": (df, "parquet")},
                         {"wavelet": {"entity_column": "entity"}}), "wavelet_energy")
    np.testing.assert_allclose(energy.select(*CHANNELS).sum().to_numpy(), 1.0)


def test_work0017_panel_band_windows_equal_each_entity_alone(tmp_path):
    """wavelet -> window on a band, as a host builds it: per entity, the same rows."""
    df = _panel()

    def arm(root, frame, entity):
        extra = {"entity_column": "entity"} if entity else {}
        steps = [WaveletStep(levels=3), WindowStep().bound(keys={"series_table": "band_a3"})]
        result, store = _run(root, steps, {"series_table": (frame, "parquet")}, {
            "wavelet": {"decimate": False, **extra}, "window": {**WINDOW, "warmup": 12.0, **extra}})
        return pl.concat([_load(result, store, "feature_table"), _load(result, store, "feature_validation")])

    panel = arm(tmp_path / "panel", df, True)
    for name in SPANS:
        assert_frame_equal(_of(panel, name), arm(tmp_path / name, _alone(df, name), False).sort("t"),
                           check_exact=True)


def test_work0017_decimated_panel_bands_stay_on_one_grid(tmp_path):
    """Entities whose start is on the grid of the coarsest band (a multiple of 8 steps
    from the first) decimate exactly as they do alone; every entity's rows, aligned or
    not, sit on the panel's grid, so entities stay aligned."""
    aligned = {"a": (0, 200), "b": (16, 150), "c": (40, 230)}
    df = pl.concat([_panel(aligned), _panel({"e": (3, 120)}, seed=5)])
    bands, _ = _bands(tmp_path / "panel", df, {"decimate": True, "entity_column": "entity"})
    for name in aligned:
        alone, _ = _bands(tmp_path / name, _alone(df, name), {"decimate": True})
        for key in BANDS:
            assert_frame_equal(_of(bands[key], name), alone[key], check_exact=True)
    for key, every in zip(BANDS, (2, 4, 8, 8), strict=True):
        assert ((bands[key]["t"] - 7) % every == 0).all(), key  # 7: the Haar warm-up
        assert set(bands[key]["entity"]) == {"a", "b", "c", "e"}


# --------------------------------------------------------------------------- (c) entities independent


def test_work0017_changing_one_entity_changes_no_other(tmp_path):
    df = _panel()
    changed = df.with_columns(
        pl.when(pl.col("entity") == "b").then(pl.col(c) * -3 + 7).otherwise(pl.col(c)).alias(c)
        for c in (*CHANNELS, "y"))
    cfg = {**WINDOW, "entity_column": "entity"}
    windows = [_all_windows(tmp_path / f"w{i}", frame, cfg) for i, frame in enumerate((df, changed))]
    bands = [_bands(tmp_path / f"b{i}", frame, {"decimate": False, "entity_column": "entity"})[0]
             for i, frame in enumerate((df, changed))]
    for name in SPANS:
        pairs = [(windows[0], windows[1]), *((bands[0][k], bands[1][k]) for k in BANDS)]
        for before, after in pairs:
            if name == "b":
                assert not _of(before, name).equals(_of(after, name))
            else:
                assert_frame_equal(_of(before, name), _of(after, name), check_exact=True)


# --------------------------------------------------------------------------- (d) gaps are real time


def _reads_window(end: int, seq_len: int, horizon: int) -> set[int]:
    return {*range(end - seq_len + 1, end + 1), end + horizon}


def test_work0017_an_absent_date_removes_exactly_what_reads_it(tmp_path):
    df = _panel()
    absent = {"a": {170}, "c": set(range(250, 260))}  # one date; ten dates in a row
    holed = df.filter(~pl.any_horizontal(
        (pl.col("entity") == name) & pl.col("t").is_in(sorted(ts)) for name, ts in absent.items()))
    cfg = {**WINDOW, "entity_column": "entity"}
    full = _all_windows(tmp_path / "full", df, cfg)
    train, valid, result = _windows(tmp_path / "holed", holed, cfg)
    gap = pl.concat([train, valid])
    dropped = 0
    for name in SPANS:
        ts = absent.get(name, set())
        expected = _of(full, name).filter(pl.Series([
            not (_reads_window(e, cfg["seq_len"], cfg["horizon"]) & ts) for e in _of(full, name)["t"]]))
        if ts:
            removed = _of(full, name).height - expected.height
            assert removed >= 5, removed  # not vacuous
            dropped += removed - len(set(_of(full, name)["t"]) & ts)  # ends at an absent date
            assert not set(_of(gap, name)["t"]) & ts  # nothing at an absent date
        assert_frame_equal(_of(gap, name), expected, check_exact=True)
    _check_reads(gap, holed, cfg["seq_len"], cfg["horizon"])
    # windows resume once seq_len rows follow the gap: c's first after 250..259 ends at 263
    assert 263 in set(_of(gap, "c")["t"]) and 262 not in set(_of(gap, "c")["t"])
    meta = _meta(result, "window")
    assert meta["gaps"] == 2 and meta["gap_dropped_windows"] == dropped

    start = 7  # Haar, 3 levels: a coefficient at t reads t - 7 .. t
    full_bands, _ = _bands(tmp_path / "bfull", df, {"decimate": False, "entity_column": "entity"})
    gap_bands, result = _bands(tmp_path / "bholed", holed, {"decimate": False, "entity_column": "entity"})
    for key in BANDS:
        for name in SPANS:
            ts = absent.get(name, set())
            expected = _of(full_bands[key], name).filter(pl.Series([
                not (set(range(t - start, t + 1)) & ts) for t in _of(full_bands[key], name)["t"]]))
            assert_frame_equal(_of(gap_bands[key], name), expected, check_exact=True)
    meta = _meta(result, "wavelet")
    assert meta["gaps"] == 2 and meta["gap_dropped_rows"] == 2 * start  # 171..177 and 260..266


# --------------------------------------------------------------------------- (e) narrow dtypes


def test_work0017_narrow_channels_keep_their_dtype(tmp_path):
    df = _panel().with_columns(
        pl.col("feature_b").mul(20).round().clip(-127, 127).cast(pl.Int8),
        pl.col("feature_a").cast(pl.Float32),
        (pl.col("label") * 1000).cast(pl.Int64).alias("feature_c"))
    cfg = {**WINDOW, "entity_column": "entity", "columns": ["feature_a", "feature_b", "feature_c"]}
    train, valid, _ = _windows(tmp_path / "w", df, cfg)
    for k in range(cfg["seq_len"]):
        assert train[lag_column("feature_b", k)].dtype == pl.Int8
        assert valid[lag_column("feature_a", k)].dtype == pl.Float32
        assert train[lag_column("feature_c", k)].dtype == pl.Float64
    _check_reads(train.with_columns(pl.col(lag_column(c, k)).cast(pl.Float64) for c in CHANNELS
                                    for k in range(cfg["seq_len"])),
                 df.with_columns(pl.col(*CHANNELS).cast(pl.Float64)), cfg["seq_len"], cfg["horizon"])

    # a band of Int8 or Float32 is Float32 (it holds them exactly, and the filter's fractions)
    bands, _ = _bands(tmp_path / "b", df, {"decimate": False, "entity_column": "entity"})
    assert bands["band_d1"]["feature_b"].dtype == pl.Float32
    assert bands["band_d1"]["feature_a"].dtype == pl.Float32
    single, _ = _bands(tmp_path / "s", _alone(df, "c"), {"decimate": False})
    for key in BANDS:
        assert_frame_equal(_of(bands[key], "c"),
                           single[key].with_columns(pl.col(*CHANNELS).cast(pl.Float32)), check_exact=True)
    # a window over a Float32 band keeps Float32 lags
    on_band, _, _ = _windows(tmp_path / "wb", bands["band_a3"], {**cfg, "columns": list(CHANNELS)})
    assert on_band[lag_column("feature_b", 0)].dtype == pl.Float32


# --------------------------------------------------------------------------- refusals


@pytest.mark.parametrize("key", ["wavelet", "window"])
def test_work0017_panel_refusals(tmp_path, key):
    df = _panel()
    step = WaveletStep(levels=2) if key == "wavelet" else WindowStep()
    base = {"entity_column": "entity",
            **({"target": "y", "seq_len": 3, "block_size": 50.0} if key == "window" else {})}
    stretched = pl.when(pl.col("entity") == "b").then(pl.col("t") * 1.5).otherwise(pl.col("t"))
    cases = [
        (pl.concat([df, df.head(1)]), {}, r"not unique on \('entity', 't'\)"),
        (df.with_columns(pl.col("t").cast(pl.Utf8)), {}, "not numeric"),
        (df.with_columns(stretched.alias("t")), {}, r"not whole multiples of the step 1\.0 \(the smallest spacing"),
        # review finding 1: an entity half a step off the shared grid
        (df.with_columns(pl.when(pl.col("entity") == "b").then(pl.col("t") + 0.5)
                         .otherwise(pl.col("t")).alias("t")), {}, r"off the\s+panel's grid"),
        # review finding 2: a non-finite order value
        (df.with_columns(pl.when((pl.col("entity") == "a") & (pl.col("t") == 3))
                         .then(float("-inf")).otherwise(pl.col("t").cast(pl.Float64)).alias("t")),
         {}, "null, NaN or infinite"),
        (df, {"entity_column": "ticker"}, "no entity column 'ticker'"),
        (df.with_columns(pl.when(pl.col("t") == 40).then(None).otherwise(pl.col("entity")).alias("entity")),
         {}, "entity column 'entity' has 3 null"),
        (df, {"entity_column": "t"}, "are both 't'"),
        (df.with_columns(pl.col("feature_a").cast(pl.Utf8)), {}, r"\['feature_a'\] are not numeric"),
    ]
    for i, (frame, extra, match) in enumerate(cases):
        with pytest.raises(ValueError, match=match):
            _run(tmp_path / str(i), [step], {"series_table": (frame, "parquet")}, {key: {**base, **extra}})


def _weekly_with_one_daily_entity() -> pl.DataFrame:
    df = _panel()
    weekly = df.filter(pl.col("entity") != "d").with_columns(pl.col("t") * 7)
    return pl.concat([weekly, df.filter(pl.col("entity") == "d")])  # "d" keeps daily rows


@pytest.mark.parametrize("key", ["wavelet", "window"])
def test_work0017_one_dense_entity_cannot_set_the_step_for_all(tmp_path, key):
    """Review finding 4: inferred from the smallest spacing, one daily entity made the
    step 1 and every weekly entity silently produced nothing."""
    df = _weekly_with_one_daily_entity()
    step = WaveletStep(levels=2) if key == "wavelet" else WindowStep()
    base = {"entity_column": "entity",
            **({"target": "y", "seq_len": 3, "block_size": 350.0} if key == "window" else {})}
    with pytest.raises(ValueError, match=r"only \d+ of \d+ spacings\s+equal it"):
        _run(tmp_path / "inferred", [step], {"series_table": (df, "parquet")}, {key: base})
    # with the step stated, the stray entity's rows are named
    with pytest.raises(ValueError, match=rf"not whole multiples of the step 7\.0 \({key}\.step\).*entity='d'"):
        _run(tmp_path / "stated", [step], {"series_table": (df, "parquet")}, {key: {**base, "step": 7.0}})


def test_work0017_a_stated_step_equals_the_inferred_one(tmp_path):
    weekly = _panel().with_columns(pl.col("t") * 7)
    cfg = {**WINDOW, "entity_column": "entity", "block_size": 350.0}
    inferred = _all_windows(tmp_path / "i", weekly, cfg)
    stated = _all_windows(tmp_path / "s", weekly, {**cfg, "step": 7.0})
    assert inferred.height > 0
    assert_frame_equal(inferred, stated, check_exact=True)


def test_work0017_a_gap_between_window_end_and_target_does_not_remove_the_window(tmp_path):
    """Review finding 5, decided: the target is the entity's row exactly `horizon` steps
    after the window's end. A date absent strictly between them is read by nobody, so
    the window stays. (If the target is a row-to-row change, the host must build it so
    that it is still right across an absent date.)"""
    df = _panel({"a": (0, 60)}).filter(pl.col("t") != 11)
    cfg = {"target": "y", "seq_len": 3, "horizon": 3, "block_size": 100.0, "origin": 0.0,
           "validation_fraction": 0.0, "entity_column": "entity"}
    ends = set(_all_windows(tmp_path / "w", df, cfg)["t"].to_list())
    assert {9, 10} <= ends          # windows 7..9 and 8..10: targets at 12 and 13 exist
    assert not ({8, 11, 12, 13} & ends)  # target at 11 is absent; 11 absent; 12 and 13 would read 11


# --------------------------------------------------------------------------- latent on a panel


def test_work0017_saliency_attribution_keeps_entities_apart():
    ends = np.array([5.0, 6.0, 5.0, 6.0])
    sal = np.array([[1.0, 2.0, 3.0], [10.0, 20.0, 30.0], [1.0, 2.0, 3.0], [10.0, 20.0, 30.0]])
    code = np.array([0, 0, 1, 1])
    groups, times, value = attribute_per_entity(code, ends, np.ones(4), sal)
    assert groups.tolist() == [0, 0, 0, 0, 1, 1, 1, 1]
    assert times.tolist() == [3.0, 4.0, 5.0, 6.0] * 2
    one_t, one_v = attribute_in_time(ends[:2], np.ones(2), sal[:2])
    np.testing.assert_array_equal(times[:4], one_t)
    np.testing.assert_allclose(value[:4], one_v)  # same relative scale: the lag means are equal
    np.testing.assert_array_equal(value[:4], value[4:])


def test_work0017_latent_keeps_entities_apart(tmp_path):
    pytest.importorskip("torch")
    from mlpipe.backends.mingru_backend import MinGRUBackend

    df = _panel()
    cfg = {**WINDOW, "entity_column": "entity", "validation_fraction": 0.5}
    train, valid, _ = _windows(tmp_path / "w", df, cfg)
    feats = [c for c in train.columns if c.startswith("feature_")]
    model = MinGRUBackend()
    model.fit(train.select(feats), train["y"].to_numpy(),
              {"hidden": 6, "layers": 1, "epochs": 2, "device": "cpu", "threads": 1})

    def latent(root, table, entity):
        result, store = _run(root, [LatentStep()],
                             {"model": ({"full": model}, "joblib"), "feature_validation": (table, "parquet")},
                             {"latent": {"top": 3, "components": 2, "target": "y",
                                         **({"entity_column": "entity"} if entity else {})}})
        return {k: _load(result, store, k) for k in ("latent", "latent_timeline", "saliency_timeline",
                                                     "key_moments")}

    # review finding 3: a panel's window table without the entity column set
    with pytest.raises(ValueError, match="set `entity_column`"):
        latent(tmp_path / "noentity", valid, False)

    out = latent(tmp_path / "l", valid.sample(fraction=1.0, shuffle=True, seed=3), True)
    timeline = out["latent_timeline"]
    assert timeline.columns == ["t", "entity", "pc1", "pc2", "speed", "prediction", "y"]
    assert out["latent"].columns[:2] == ["t", "entity"]
    assert out["saliency_timeline"].columns == ["t", "entity", "saliency"]
    assert out["key_moments"].columns == ["t", "entity", "source", "score", "rank"]
    for (name,), part in timeline.group_by("entity"):
        # null at the entity's first window and after every break of more than one step
        breaks = int((part["t"].diff().drop_nulls() != 1).sum())
        assert part["speed"].null_count() == 1 + breaks, name
        sal = out["saliency_timeline"].filter(pl.col("entity") == name)
        covered = {t - k for t in part["t"] for k in range(cfg["seq_len"])}
        assert set(sal["t"].cast(pl.Int64)) == covered, name  # only this entity's own windows' times

    # one entity: the panel's outputs are the single-series step's plus the entity column
    c_only = valid.filter(pl.col("entity") == "c")
    as_panel = latent(tmp_path / "pc", c_only, True)
    alone = latent(tmp_path / "sc", c_only.drop("entity"), False)
    for key in ("latent_timeline", "saliency_timeline", "key_moments"):
        assert_frame_equal(as_panel[key].drop("entity"), alone[key], check_exact=True)

    # one run of consecutive windows labelled as two entities, x then y: y's first
    # window has no predecessor, and x's saliency never lands on y's times or back
    ts = c_only["t"].to_list()
    cut = next(t for t in ts[len(ts) // 2:] if t - 1 in set(ts))  # windows adjacent across it
    split = c_only.with_columns(pl.when(pl.col("t") < cut).then(pl.lit("x")).otherwise(pl.lit("y"))
                                .alias("entity"))
    two = latent(tmp_path / "split", split, True)
    speed = two["latent_timeline"].filter(pl.col("t") == cut)["speed"]
    assert speed.null_count() == 1
    assert alone["latent_timeline"].filter(pl.col("t") == cut)["speed"].null_count() == 0
    sal = two["saliency_timeline"]
    assert sal.filter(pl.col("entity") == "x")["t"].max() == cut - 1
    assert sal.filter(pl.col("entity") == "y")["t"].min() == cut - (cfg["seq_len"] - 1)


# --------------------------------------------------------------------------- (f) end to end


PANEL_HOST = '''
import numpy as np
import polars as pl

from mlpipe.core.interfaces import Step, StepResult
from mlpipe.steps.groupcv import GroupKFoldStep
from mlpipe.steps.latent import LatentStep
from mlpipe.steps.score import ScoreStep
from mlpipe.steps.series import WaveletStep, WindowStep
from mlpipe.steps.train import TrainStep


class MakePanel(Step):
    name = "make"
    inputs = []
    outputs = ["series_table"]

    def run(self, ctx):
        rng = np.random.default_rng(0)
        frames = []
        for k, (start, n) in enumerate([(0, 240), (30, 200), (10, 230)]):
            t = np.arange(start, start + n)
            x = 40 * np.sin(t[:, None] / 6 + k + np.arange(3)) + rng.normal(scale=8, size=(n, 3))
            frames.append(pl.DataFrame({
                "ticker": [f"s{k}"] * n, "t": t,
                **{f"feature_c{i}": np.clip(np.round(x[:, i]), -127, 127).astype(np.int8)
                   for i in range(3)},
                "y": np.sin((t + 1) / 6 + k)}))
        df = pl.concat(frames).sample(fraction=1.0, shuffle=True, seed=1)
        df = df.filter((pl.col("ticker") != "s1") | (pl.col("t") != 100))  # an absent date
        return StepResult(outputs={"series_table": ctx.put(df, "series_table")})


def build_steps(config):
    return [MakePanel(), WaveletStep(levels=2), WindowStep(), GroupKFoldStep(), TrainStep(),
            ScoreStep().bound(keys={"predictions": "oof_preds"}), LatentStep()]


DEFAULT_CONFIG = {
    "wavelet": {"entity_column": "ticker", "decimate": False},
    "window": {"entity_column": "ticker", "target": "y", "seq_len": 8, "horizon": 1,
               "block_size": 40.0, "origin": 0.0, "validation_fraction": 0.25},
    "cvplan": {"n_folds": 3, "group_column": "block", "id_column": ["ticker", "t"]},
    "train": {"target": "y", "model": {"kind": "mingru", "params": {
        "hidden": 8, "layers": 1, "epochs": 2, "batch_size": 128, "seed": 0, "device": "cpu",
        "threads": 1}}},
    "score": {"task": "regression"},
    "latent": {"entity_column": "ticker", "target": "y", "components": 2, "top": 5},
}
'''


def _invoke(root, *args):
    return CliRunner().invoke(app, [*args, "--store-dir", str(root / "store"),
                                    "--manifests-dir", str(root / "manifests")])


def _latest(root) -> list[dict]:
    entries = ManifestLog(root / "manifests").entries()
    return [m for m in entries if m["run_id"] == entries[-1]["run_id"]]


def test_work0017_panel_runs_end_to_end_through_the_cli_then_caches(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    (tmp_path / "panel0017.py").write_text(PANEL_HOST)
    monkeypatch.chdir(tmp_path)
    first = _invoke(tmp_path, "run", "--pipeline", "panel0017", "--tag", "p")
    assert first.exit_code == 0, first.output + repr(first.exception)
    entries = _latest(tmp_path)
    assert [m["step"] for m in entries] == ["make", "wavelet", "window", "cvplan", "train", "score",
                                            "latent"]
    assert {m["status"] for m in entries} == {"success"}
    second = _invoke(tmp_path, "run", "--pipeline", "panel0017")
    assert second.exit_code == 0, second.output
    assert {m["status"] for m in _latest(tmp_path)} == {"cached"}

    store = LocalCasStore(tmp_path / "store")
    out = {k: h for m in entries for k, h in m["outputs"].items()}
    meta = {m["step"]: m["meta"] for m in entries}
    table = store.load(out["feature_table"])
    assert table.columns[:4] == ["t", "ticker", "block", "step"]
    assert table[lag_column("feature_c0", 7)].dtype == pl.Int8
    assert meta["window"]["window"]["entities"] == 3 and meta["window"]["window"]["gaps"] == 1
    assert meta["window"]["window"]["gap_dropped_windows"] == 8  # s1: ends 101..107 and 99
    assert meta["wavelet"]["wavelet"]["gap_dropped_rows"] == 3  # s1: 101..103
    assert store.load(out["band_a2"]).columns[:2] == ["t", "ticker"]
    assert meta["score"]["plan_hash"] and meta["score"]["rows_hash"]
    assert store.load(out["latent_timeline"]).columns[:2] == ["t", "ticker"]
    assert store.load(out["key_moments"]).columns == ["t", "ticker", "source", "score", "rank"]
