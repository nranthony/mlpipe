"""shrec on its own benchmark measurements, which come with the true driver
(`/workspace/shrec/benchmarks/data`: ecg, eco, fluid, gene, lorenz, monkey).

Two questions, picked by `pipeline.task`:

`reconstruct` (default). Claim: from a set of response series alone, shrec's consensus
recurrence driver tracks the true driver better than the two obvious summaries of the
same series. Controls: `pca` (first principal component) and `mean` (cross-series mean of
the standardised series). Metric: |Spearman| with the true driver (the sign of a
reconstructed driver is arbitrary).

    load ─ series_table ─┬─ reconstruct_shrec ─ agreement_shrec
                         ├─ reconstruct_pca ─── agreement_pca
                         └─ reconstruct_mean ── agreement_mean

`group`. Claim: when series from several systems are mixed, grouping them by the
similarity of their recurrence graphs recovers which system each came from. Control:
the `raw` arm (|Spearman| of the series themselves). It reuses the arms of
`experiments.shrec_drivers`; the systems are truncated to a common length.

    PYTHONPATH=/workspace/shrec/src mlpipe run --pipeline experiments.shrec_benchmarks \\
        --set load.dataset=ecg
    ... --set pipeline.task=group --set 'load.datasets=["ecg","fluid","monkey"]'

Unsupervised: no target and no split, so `compare` shows the arms side by side and
names no best. Every file's sha256 is pinned below; an edited file refuses to load.
The data is read-only input from the shrec repo; nothing here writes to it.
"""

from __future__ import annotations

import hashlib
import warnings
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl
from pydantic import Field

from experiments.shrec_drivers import (
    ARMS,
    AgreementStep,
    ConsensusStep,
    DriverStep,
    ShrecConfig,
    _associate,
    abs_spearman,
    manifold,
    matrix,
    selected,
    thinned,
    zscore,
)
from mlpipe import kinds
from mlpipe.compose import branch
from mlpipe.core.config import StrictConfig
from mlpipe.core.interfaces import Step, StepResult

METHODS = ("shrec", "pca", "mean")

# file -> sha256, as found 2026-11-28. `monkey` and `fluid` ship a validation copy that
# is byte-identical to (monkey) or shares the driver of (fluid) the training file.
SHA256 = {
    "ecg_data.npy": "68c033735d72aad486ce26aabb077c942a052e47175e433fa1a8f483323f216f",
    "ecg_driver.npy": "aabbde6a7ae1452acc16489008585146fe19a304bec3aa54f32bb9d475838d49",
    "ecg_data_val.npy": "aad0cb458a57628117e1ad9a2a2785e9ca2eabc62e502f05973c04defd4d0f10",
    "ecg_driver_val.npy": "3fa873b7902de9516cf11d6709320a9d54bc90c780730f1f8864eea99e7ce3d3",
    "eco_data.npy": "110af05b6f113eb0063ada8965de0f580db364e7fed411d9e0392f7f7e25ff72",
    "eco_driver.npy": "61beb83a847e45621b2dbeb703bd9f7cd91f0926833fadc71e2c3ddcb2b576fe",
    "eco_data_val.npy": "23add1725a0c5ef37fa77e6f4d7cdccc2535b74ac4b431733a1a221e52dc8523",
    "eco_driver_val.npy": "a31420df52a98898e21fefec40e749dbdd8e5262313740212c67da508670fb13",
    "fluid_data.npy": "3203ae332c7add6b85670b7c228df220cd51c2ab4c1bbd10370b1916a9abf41f",
    "fluid_driver.npy": "c1b8807b407a123b66e981d5e27e1578218643a7ed11539c15ad5d56005fe86e",
    "fluid_data_val.npy": "b2c2d90f848837554c9e090003a4fa743bf615a79605c8873307efe1e2f9b3c9",
    "fluid_driver_val.npy": "c1b8807b407a123b66e981d5e27e1578218643a7ed11539c15ad5d56005fe86e",
    "gene_data.npy": "5aab7049c72f096c87260efc5824da3f14d2c1c0ff522e19d6abd15cfdc097fe",
    "gene_driver.npy": "bbd04849d4da2227c6e78a4c3ef7b7fa82fc464bec00d75877df36e7fd80f183",
    "gene_data_val.npy": "66dff2219c6200402b452bc4f6690b083ef29f6e94f2d8029470fa26082961b8",
    "gene_driver_val.npy": "5ecb5032ace2e8ffd4b4b09ea1bca591df6177858e70f29b7453b14bf46f919c",
    "lorenz_data.npy": "b6b89e7af1ffef92114090200a0d6420b24ebc29b2c99d2dcc2f913620218b28",
    "lorenz_driver.npy": "c34458a3384dab64c90492929434d8bc4f42bcd4e4b9c430fa2822d7f61af506",
    "monkey_data.npy": "bf97ba02965ea9dbf784536b14b6bd6a53c6fe7fdff16d6d63700b252fc8557c",
    "monkey_driver.npy": "0038fdd33eef38bef55e0af38e927775cc21c30777346b319ad227de166e6acd",
}
DATASETS = ("ecg", "eco", "fluid", "gene", "lorenz", "monkey")
Dataset = Literal["ecg", "eco", "fluid", "gene", "lorenz", "monkey"]


# --------------------------------------------------------------------------- load


class LoadConfig(StrictConfig):
    data_dir: str = "/workspace/shrec/benchmarks/data"
    dataset: Dataset = "ecg"           # task `reconstruct`
    datasets: list[Dataset] = ["ecg", "fluid", "monkey"]  # task `group`
    split: Literal["train", "val"] = "train"
    max_series: int | None = Field(None, ge=2)  # evenly spaced columns; None: all
    max_rows: int | None = Field(None, ge=50)   # the leading rows; None: all
    per_dataset: int = Field(8, ge=2)           # task `group`: series taken from each


def read_array(cfg: LoadConfig, dataset: str, what: str) -> np.ndarray:
    """One pinned benchmark array: (rows, series) for `data`, (rows,) for `driver`."""
    name = f"{dataset}_{what}{'_val' if cfg.split == 'val' else ''}.npy"
    if name not in SHA256:
        raise ValueError(f"shrec benchmarks: no pinned file {name} (dataset {dataset!r} has no "
                         f"{cfg.split!r} split)")
    path = Path(cfg.data_dir) / name
    if not path.is_file():
        raise FileNotFoundError(f"shrec benchmarks: {path} not found; set load.data_dir")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SHA256[name]:
        raise ValueError(f"{path}: sha256 {digest} is not the pinned {SHA256[name]}; the file "
                         "changed. Check it, then update SHA256 in this module")
    try:
        loaded = np.load(path, allow_pickle=False)
    except ValueError:
        # some of these files (eco) were saved as a pickled array. Unpickling runs code
        # from the file, so it happens only here, after the bytes matched the pinned hash.
        loaded = np.load(path, allow_pickle=True)
    arr = np.asarray(loaded, dtype=np.float64)
    if what == "driver":
        arr = arr.reshape(len(arr), -1)[:, 0]
    if not np.isfinite(arr).all():
        raise ValueError(f"{path}: non-finite values")
    return arr


def varying(x: np.ndarray) -> np.ndarray:
    """Columns that are not constant: a constant series has no dynamics to recur
    (lorenz ships some), and standardising it would divide by zero."""
    return np.flatnonzero(x.std(axis=0) > 0)


def pick(n: int, k: int | None) -> np.ndarray:
    return np.arange(n) if k is None or k >= n else np.unique(np.linspace(0, n - 1, k).round().astype(int))


class LoadBenchmark(Step):
    """One benchmark system: its response series and its true driver."""

    name = "load"
    inputs: list[str] = []
    outputs = ["series_table", "driver_truth"]
    config_model = LoadConfig

    def run(self, ctx):
        cfg = LoadConfig.model_validate(ctx.config.get(self.name, {}))
        x, z = read_array(cfg, cfg.dataset, "data"), read_array(cfg, cfg.dataset, "driver")
        rows = len(x) if cfg.max_rows is None else min(cfg.max_rows, len(x))
        live = varying(x[:rows])
        cols = live[pick(len(live), cfg.max_series)]
        t = pl.Series("t", np.arange(rows, dtype=np.int64))
        ctx.log_meta("benchmark", {"dataset": cfg.dataset, "split": cfg.split, "rows": rows,
                                   "series": len(cols), "of_series": x.shape[1],
                                   "constant_series_dropped": x.shape[1] - len(live)})
        return StepResult(outputs={
            "series_table": ctx.put(
                pl.DataFrame([t, *(pl.Series(f"feature_r{j:03d}", x[:rows, j]) for j in cols)]),
                "series_table", kind=kinds.SERIES),
            "driver_truth": ctx.put(pl.DataFrame([t, pl.Series("driver_0", z[:rows])]),
                                    "driver_truth", kind=kinds.SERIES),
        })


class LoadMixed(Step):
    """Series from several benchmark systems in one table, truncated to the shortest,
    with the system each came from as the truth (in shuffled column order)."""

    name = "load"
    inputs: list[str] = []
    outputs = ["series_table", "driver_truth", "response_truth"]
    config_model = LoadConfig

    def run(self, ctx):
        cfg = LoadConfig.model_validate(ctx.config.get(self.name, {}))
        if len(set(cfg.datasets)) != len(cfg.datasets) or len(cfg.datasets) < 2:
            raise ValueError(f"load.datasets needs two or more distinct systems, got {cfg.datasets}")
        data = {d: (read_array(cfg, d, "data"), read_array(cfg, d, "driver")) for d in cfg.datasets}
        rows = min(len(x) for x, _ in data.values())
        rows = rows if cfg.max_rows is None else min(rows, cfg.max_rows)
        series, truth = [], []
        for g, (d, (x, _)) in enumerate(data.items()):
            live = varying(x[:rows])
            for j in live[pick(len(live), cfg.per_dataset)]:
                series.append((f"feature_{d}{j:03d}", x[:rows, j]))
                truth.append(g)
        order = np.random.default_rng(0).permutation(len(series))  # position says nothing
        t = pl.Series("t", np.arange(rows, dtype=np.int64))
        ctx.log_meta("benchmark", {"datasets": cfg.datasets, "split": cfg.split, "rows": rows,
                                   "series": len(series)})
        return StepResult(outputs={
            "series_table": ctx.put(pl.DataFrame([t, *(pl.Series(*series[i]) for i in order)]),
                                    "series_table", kind=kinds.SERIES),
            "driver_truth": ctx.put(
                pl.DataFrame([t, *(pl.Series(f"driver_{g}", z[:rows])
                                   for g, (_, z) in enumerate(data.values()))]),
                "driver_truth", kind=kinds.SERIES),
            "response_truth": ctx.put(
                pl.DataFrame({"item": [series[i][0] for i in order],
                              "cluster": np.array([truth[i] for i in order], dtype=np.int32)}),
                "response_truth", kind=kinds.ASSIGNMENTS),
        })


# --------------------------------------------------------------------------- reconstruct


class ReconstructConfig(ShrecConfig):
    # shrec: the first non-trivial Laplacian eigenvectors; pca: the leading principal
    # components. The first is the method's answer; the rest are reported so one can
    # see when the driver sits in a later component.
    components: int = Field(3, ge=1, le=10)


class ReconstructStep(Step):
    """One driver from all the response series: shrec's consensus recurrence driver,
    or a control (`pca`: first principal component; `mean`: mean of the standardised
    series). Every method sees the same thinned, standardised series."""

    name = "reconstruct"
    inputs = ["series_table"]
    outputs = ["driver"]
    config_model = ReconstructConfig
    code_roots = ("shrec.",)

    def __init__(self, method: str = "shrec") -> None:
        if method not in METHODS:
            raise ValueError(f"ReconstructStep: method must be one of {METHODS}, got {method!r}")
        self.method = method

    def run(self, ctx):
        cfg = ReconstructConfig.model_validate(ctx.config.get(self.name, {}))
        source = ctx.get("series_table")
        df = thinned(source, cfg)
        x = matrix(df, selected(df, cfg))
        if self.method == "shrec":
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                driver = manifold(cfg, n_components=cfg.components).fit(x).labels_
            ctx.log_meta("warnings", sorted({str(w.message)[:160] for w in caught}))
        elif self.method == "pca":
            driver = np.linalg.svd(x, full_matrices=False)[0][:, : cfg.components]
        else:
            driver = x.mean(axis=1)
        driver = np.asarray(driver, dtype=np.float64).reshape(df.height, -1)
        ctx.log_meta("reconstruct", {"method": self.method, "points": df.height, "series": x.shape[1],
                                    "components": driver.shape[1],
                                    "thinned_from": source.height if source.height != df.height else None})
        return StepResult(outputs={
            "driver": ctx.put(
                pl.DataFrame([df[cfg.order_column],
                              *(pl.Series(f"driver_{j + 1}", zscore(driver[:, j]))
                                for j in range(driver.shape[1]))]),
                "driver", kind=kinds.SERIES),
        })


class AgreementConfig(StrictConfig):
    # also report the best |Spearman| over shifts of up to this many rows either way
    # (shrec's own benchmark scripts score with a sliding shift). 0: off.
    max_lag: int = Field(0, ge=0)


def lagged_rho(a: np.ndarray, b: np.ndarray, max_lag: int) -> tuple[float, int]:
    """(best |Spearman|, the shift that gives it): a[t + lag] against b[t]."""
    best = (-1.0, 0)
    for lag in range(-max_lag, max_lag + 1):
        x, y = (a[lag:], b[: len(b) - lag]) if lag >= 0 else (a[:lag], b[-lag:])
        if len(x) > 2:
            best = max(best, (abs_spearman(x, y), lag))
    return best


class DriverAgreement(Step):
    """|Spearman| and |Pearson| of a reconstructed driver with the true one, at zero
    shift; with `max_lag`, also the best |Spearman| over shifts (an upper bound picked
    with the truth in hand: every arm gets the same allowance, but it is not a score a
    method could achieve blind)."""

    name = "agreement"
    inputs = ["driver", "driver_truth"]
    outputs = ["agreement"]
    config_model = AgreementConfig

    def run(self, ctx):
        found, truth = ctx.get("driver"), ctx.get("driver_truth")
        both = found.join(truth, on=found.columns[0], how="inner")
        a, b = both["driver_1"].to_numpy(), both[truth.columns[1]].to_numpy()
        cfg = AgreementConfig.model_validate(ctx.config.get(self.name, {}))
        metrics = {"driver_rho": abs_spearman(a, b),
                   "driver_pearson": float(abs(np.corrcoef(a, b)[0, 1])),
                   "n": float(both.height)}
        # the best of the reported components, chosen with the truth in hand: not a score
        # the method earns, a sign of where the driver sits
        each = [abs_spearman(both[c].to_numpy(), b) for c in found.columns[1:]]
        metrics |= {"driver_rho_best_component": float(max(each)),
                    "best_component": float(int(np.argmax(each)) + 1)}
        if cfg.max_lag:
            best, lag = lagged_rho(a, b, cfg.max_lag)
            metrics |= {"driver_rho_lagged": best, "best_lag": float(lag)}
        for name, value in metrics.items():
            ctx.log_metric(name, value)
        return StepResult(outputs={
            "agreement": ctx.put({"metrics": metrics}, "agreement", ext="json", kind=kinds.METRICS),
        })


# --------------------------------------------------------------------------- pipeline


class Structure(StrictConfig):
    task: Literal["reconstruct", "group"] = "reconstruct"
    methods: list[Literal["shrec", "pca", "mean"]] = Field(default_factory=lambda: list(METHODS))
    arms: list[Literal["recurrence", "drivers", "raw"]] = Field(default_factory=lambda: list(ARMS))


PIPELINE_CONFIG = Structure


def build_steps(config: dict) -> list[Step]:
    cfg = Structure.model_validate(config.get("pipeline") or {})
    if cfg.task == "reconstruct":
        if not cfg.methods or len(set(cfg.methods)) != len(cfg.methods):
            raise ValueError(f"pipeline.methods must be distinct names from {list(METHODS)}")
        steps: list[Step] = [LoadBenchmark()]
        for m in cfg.methods:
            steps += branch([ReconstructStep(m), DriverAgreement()], m)
        return steps
    if not cfg.arms or len(set(cfg.arms)) != len(cfg.arms):
        raise ValueError(f"pipeline.arms must be distinct names from {list(ARMS)}")
    steps = [LoadMixed()]
    if {"recurrence", "drivers"} & set(cfg.arms):
        steps.append(DriverStep())
    for arm in cfg.arms:
        steps += branch([_associate(arm), ConsensusStep(), AgreementStep()], arm)
    return steps


DEFAULT_CONFIG: dict = {
    "pipeline": Structure().model_dump(),
    "load": LoadConfig().model_dump(),
    **{f"reconstruct_{m}": {} for m in METHODS},
    **{f"agreement_{m}": {"max_lag": 0} for m in METHODS},
    "drivers": {},
    **{f"associate_{a}": {"k": 3} for a in ARMS},
    **{f"consensus_{a}": {} for a in ARMS},
}
