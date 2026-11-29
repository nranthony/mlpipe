"""Which input series share a hidden dynamic driver? (work/0016, X1)

Claim: series forced by the same unobserved driver recur at the same times, so
grouping series by the similarity of their shrec recurrence graphs recovers the driver
groups better than correlating the raw series. Control: the `raw` arm (|Spearman| of
the series themselves). Metric: adjusted Rand index against the known groups, which
only the synthetic data has; on real series read the association matrix and the
cluster drivers instead.

    make ─ series_table ─┬─ drivers (shrec per series) ─┬─ recurrence_similarity ─ associate_recurrence
                         │                              └─ drivers ─────────────── associate_drivers
                         └────────────────────────────────────────────────────────  associate_raw
    each arm: associate_<arm> → consensus_<arm> (shrec over a cluster's members) → agreement_<arm>

Needs shrec importable (Gilpin, PRX 15, 011005; the sibling repo). Until it is installed
in this environment, run with its source on the path:

    PYTHONPATH=/workspace/shrec/src mlpipe run --pipeline experiments.shrec_drivers

Everything here is unsupervised and transductive: no target, no split, so `compare`
reports the arms' numbers but has no row identity to call them comparable. They are
computed on the same series by construction (one `make`, one `drivers`).

A dense T x T recurrence matrix per series is O(T^2): `max_points` thins series longer
than that evenly before shrec sees them, which changes what recurs (see ShrecConfig).
"""

from __future__ import annotations

import warnings
from typing import Literal

import numpy as np
import polars as pl
from pydantic import Field

from mlpipe import kinds
from mlpipe.compose import branch
from mlpipe.core.config import StrictConfig
from mlpipe.core.interfaces import Step, StepResult
from mlpipe.steps.associate import AssociateStep

ARMS = ("recurrence", "drivers", "raw")


# --------------------------------------------------------------------------- data


class MakeConfig(StrictConfig):
    seed: int = 0
    length: int = Field(600, ge=100)
    drivers: int = Field(3, ge=2, le=6)
    per_driver: int = Field(4, ge=2)
    coupling: float = 0.4
    noise: float = 0.03


def responses(cfg: MakeConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Chaotic logistic maps, each forced by one of a few smooth hidden drivers and
    observed through noise (the construction in shrec's quickstart, with several
    drivers). Returns (responses T x N, drivers T x K, driver index per response)."""
    rng = np.random.default_rng(cfg.seed)
    t = np.arange(cfg.length)
    periods = rng.permutation(np.array([90.0, 37.0, 61.0, 23.0, 131.0, 47.0]))[: cfg.drivers]
    z = np.stack([0.5 + 0.4 * np.sin(2 * np.pi * t / p + rng.uniform(0, 2 * np.pi))
                  for p in periods], axis=1)
    cols, truth = [], []
    for d in range(cfg.drivers):
        for _ in range(cfg.per_driver):
            r, x = rng.uniform(3.7, 3.9), np.empty(cfg.length)
            x[0] = rng.uniform(0.1, 0.9)
            for i in range(cfg.length - 1):
                x[i + 1] = np.clip(r * x[i] * (1 - x[i]) + cfg.coupling * z[i, d], 0.0, 1.0)
            cols.append(x + cfg.noise * rng.standard_normal(cfg.length))
            truth.append(d)
    order = rng.permutation(len(cols))  # so column position says nothing about the group
    return np.stack(cols, axis=1)[:, order], z, np.array(truth)[order]


class MakeResponses(Step):
    name = "make"
    inputs: list[str] = []
    outputs = ["series_table", "driver_truth", "response_truth"]
    config_model = MakeConfig

    def run(self, ctx):
        cfg = MakeConfig.model_validate(ctx.config.get(self.name, {}))
        x, z, truth = responses(cfg)
        t = pl.Series("t", np.arange(cfg.length, dtype=np.int64))
        names = [f"feature_r{j:02d}" for j in range(x.shape[1])]
        return StepResult(outputs={
            "series_table": ctx.put(pl.DataFrame([t, *(pl.Series(n, x[:, j]) for j, n in enumerate(names))]),
                                    "series_table", kind=kinds.SERIES),
            "driver_truth": ctx.put(pl.DataFrame([t, *(pl.Series(f"driver_{d}", z[:, d])
                                                       for d in range(z.shape[1]))]),
                                    "driver_truth", kind=kinds.SERIES),
            "response_truth": ctx.put(pl.DataFrame({"item": names, "cluster": truth.astype(np.int32)}),
                                      "response_truth", kind=kinds.ASSIGNMENTS),
        })


# --------------------------------------------------------------------------- shrec


class ShrecConfig(StrictConfig):
    order_column: str = "t"
    columns: list[str] | None = None  # None: every `feature_*` column
    d_embed: int = Field(3, ge=1)        # delay-embedding dimension
    k: int = Field(10, ge=2)             # neighbours in the fuzzy simplicial set
    time_exclude: int = Field(0, ge=0)   # mask recurrences within +-n steps of the diagonal
    normalize_laplacian: bool = False
    # A T x T matrix per series, so very long series are thinned evenly above this. Thinning
    # is not neutral: on shrec's ECG benchmark, halving 3,000 points took the default
    # driver's agreement with the truth from 0.58 to 0.03. Prefer fewer series or rows.
    max_points: int = Field(6000, ge=50)


def selected(df: pl.DataFrame, cfg: ShrecConfig) -> list[str]:
    cols = cfg.columns if cfg.columns is not None else [c for c in df.columns if c.startswith("feature_")]
    missing = [c for c in cols if c not in df.columns]
    if missing or not cols:
        raise ValueError(f"shrec: no such series columns {missing}" if missing else
                         "shrec: the table has no `feature_*` columns; name them in `columns`")
    return cols


def thinned(df: pl.DataFrame, cfg: ShrecConfig) -> pl.DataFrame:
    """Sorted by the order column, every n-th row once past `max_points`. Both shrec
    steps thin the same way, so their outputs share a time axis."""
    df = df.sort(cfg.order_column)
    return df.gather_every(-(-df.height // cfg.max_points)) if df.height > cfg.max_points else df


def matrix(df: pl.DataFrame, cols: list[str]) -> np.ndarray:
    x = df.select(cols).cast(pl.Float64).to_numpy()
    if not np.isfinite(x).all():
        raise ValueError("shrec: nulls/NaN in the series; fill or drop them upstream")
    std = x.std(axis=0)
    if (std == 0).any():
        raise ValueError(f"shrec: constant series {[c for c, s in zip(cols, std, strict=True) if s == 0]}")
    return (x - x.mean(axis=0)) / std


def manifold(cfg: ShrecConfig, **kwargs):
    try:
        from shrec import RecurrenceManifold
    except ImportError as exc:
        raise ImportError(
            "this experiment needs shrec (the sibling repo). Install it into this "
            "environment (work/0016 dependencies), or run with "
            "PYTHONPATH=/workspace/shrec/src"
        ) from exc
    # standardised here, not by shrec: its standardize path rejects a single series
    return RecurrenceManifold(d_embed=cfg.d_embed, k=cfg.k, time_exclude=cfg.time_exclude,
                              normalize_laplacian=cfg.normalize_laplacian, standardize=False,
                              **kwargs)


def zscore(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).ravel()
    return (v - v.mean()) / (v.std() or 1.0)


class DriverStep(Step):
    """shrec on each selected series alone: its reconstructed driver (the Fiedler
    vector of its recurrence graph; the sign is arbitrary) and the pairwise Pearson
    correlation between the series' recurrence graphs, clipped at 0."""

    name = "drivers"
    inputs = ["series_table"]
    outputs = ["drivers", "recurrence_similarity"]
    config_model = ShrecConfig
    code_roots = ("shrec.",)

    def run(self, ctx):
        cfg = ShrecConfig.model_validate(ctx.config.get(self.name, {}))
        df = thinned(ctx.get("series_table"), cfg)
        cols = selected(df, cfg)
        x = matrix(df, cols)
        upper = np.triu_indices(df.height, 1)
        drivers, graphs, warned = [], [], 0
        for j in range(len(cols)):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                model = manifold(cfg, store_adjacency_matrix=True).fit(x[:, [j]])
            warned += bool(caught)
            drivers.append(zscore(model.labels_))
            graphs.append(np.asarray(model.adjacency_matrix)[upper].astype(np.float32))
        similarity = np.clip(np.corrcoef(np.stack(graphs)), 0.0, 1.0)
        np.fill_diagonal(similarity, 1.0)
        ctx.log_meta("shrec", {"series": len(cols), "points": df.height, "warned_series": warned})
        return StepResult(outputs={
            "drivers": ctx.put(
                pl.DataFrame([df[cfg.order_column], *(pl.Series(c, d) for c, d in zip(cols, drivers, strict=True))]),
                "drivers", kind=kinds.SERIES),
            "recurrence_similarity": ctx.put(
                pl.DataFrame([pl.Series("item", cols),
                              *(pl.Series(c, similarity[:, j]) for j, c in enumerate(cols))]),
                "recurrence_similarity", kind=kinds.MATRIX),
        })


class ConsensusStep(Step):
    """One driver per cluster: shrec over all of a cluster's member series together
    (the method's intended use; a consensus needs several responses). A cluster of one
    series gets that series' own driver."""

    name = "consensus"
    inputs = ["series_table", "item_clusters"]
    outputs = ["cluster_drivers"]
    config_model = ShrecConfig
    code_roots = ("shrec.",)

    def run(self, ctx):
        cfg = ShrecConfig.model_validate(ctx.config.get(self.name, {}))
        df = thinned(ctx.get("series_table"), cfg)
        clusters = ctx.get("item_clusters")
        out = [df[cfg.order_column]]
        for label in sorted(clusters["cluster"].unique().to_list()):
            members = clusters.filter(pl.col("cluster") == label)["item"].to_list()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = manifold(cfg).fit(matrix(df, members))
            out.append(pl.Series(f"driver_c{label}", zscore(model.labels_)))
        return StepResult(outputs={
            "cluster_drivers": ctx.put(pl.DataFrame(out), "cluster_drivers", kind=kinds.SERIES),
        })


# --------------------------------------------------------------------------- truth


def adjusted_rand(a: np.ndarray, b: np.ndarray) -> float:
    from sklearn.metrics import adjusted_rand_score

    return float(adjusted_rand_score(a, b))


def abs_spearman(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import spearmanr

    return float(abs(spearmanr(a, b).correlation))


class AgreementStep(Step):
    """Against the synthetic truth: the adjusted Rand index of the grouping, and for
    each cluster driver its |Spearman| with the true driver it is matched to, one to
    one (so two clusters recovering the same driver do not both count)."""

    name = "agreement"
    inputs = ["item_clusters", "response_truth", "cluster_drivers", "driver_truth"]
    outputs = ["agreement"]

    def run(self, ctx):
        found = ctx.get("item_clusters").rename({"cluster": "found"})
        both = ctx.get("response_truth").join(found, on="item", how="inner")
        ari = adjusted_rand(both["cluster"].to_numpy(), both["found"].to_numpy())
        drivers, truth = ctx.get("cluster_drivers"), ctx.get("driver_truth")
        joined = drivers.join(truth, on=drivers.columns[0], how="inner")
        from scipy.optimize import linear_sum_assignment

        rho = np.array([[abs_spearman(joined[c].to_numpy(), joined[z].to_numpy())
                         for z in truth.columns[1:]] for c in drivers.columns[1:]])
        best = rho[linear_sum_assignment(-rho)]
        metrics = {"ari": ari, "driver_rho_mean": float(np.mean(best)),
                   "driver_rho_min": float(np.min(best)), "n_clusters": float(len(best))}
        for name, value in metrics.items():
            ctx.log_metric(name, value)
        return StepResult(outputs={
            "agreement": ctx.put({"metrics": metrics}, "agreement", ext="json", kind=kinds.METRICS),
        })


# --------------------------------------------------------------------------- pipeline


class Structure(StrictConfig):
    arms: list[Literal["recurrence", "drivers", "raw"]] = Field(default_factory=lambda: list(ARMS))


PIPELINE_CONFIG = Structure


def _associate(arm: str) -> Step:
    if arm == "recurrence":
        return AssociateStep(precomputed=True).bound(keys={"similarity": "recurrence_similarity"})
    if arm == "drivers":
        return AssociateStep().bound(keys={"series_table": "drivers"})
    return AssociateStep()


def build_steps(config: dict) -> list[Step]:
    arms = Structure.model_validate(config.get("pipeline") or {}).arms
    if len(set(arms)) != len(arms) or not arms:
        raise ValueError(f"pipeline.arms must be distinct names from {list(ARMS)}, got {arms}")
    steps: list[Step] = [MakeResponses()]
    if {"recurrence", "drivers"} & set(arms):
        steps.append(DriverStep())
    for arm in arms:
        steps += branch([_associate(arm), ConsensusStep(), AgreementStep()], arm)
    return steps


def _arm(k: int) -> dict:
    return {f"associate_{a}": {"k": k} for a in ARMS} | {f"consensus_{a}": {} for a in ARMS}


DEFAULT_CONFIG: dict = {
    "pipeline": {"arms": list(ARMS)},
    "make": MakeConfig().model_dump(),
    "drivers": {},
    **_arm(3),
}
