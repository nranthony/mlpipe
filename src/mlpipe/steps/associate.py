"""Cluster the COLUMNS of a series table by how alike they move (work/0016 A1).

Generic: any set of series (sensors, assets, reconstructed drivers). The input
`series_table` has the order column first, then one numeric column per item.
`association` is the item x item similarity (MATRIX: `item`, then one column per
item), by default |Spearman|: the sign is ignored because a reconstructed driver's
sign is arbitrary (`absolute=false` keeps it, and a negative similarity is then
treated as no similarity at all). `item_clusters` (ASSIGNMENTS: `item`, `cluster`)
comes from hierarchical clustering on the distance 1 - similarity (average
linkage by default), cut into `k` clusters or at a distance `threshold`.
Cluster labels are numbered by the first item in table order, so they are stable.

`AssociateStep(precomputed=True)` reads a `similarity` MATRIX instead (first
column `item`, then one column per item in the same order; square, symmetric,
values in [0, 1], diagonal 1) and clusters it the same way; `method`, `absolute`,
`order_column` and `columns` do not apply then.

Rows with a null or NaN in any of the chosen columns are dropped before the
similarity is measured (every pair then sees the same rows).
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import polars as pl
from pydantic import Field, model_validator

from mlpipe import kinds
from mlpipe.core.config import StrictConfig
from mlpipe.core.interfaces import Step, StepResult

TOLERANCE = 1e-9


class AssociateConfig(StrictConfig):
    method: Literal["spearman", "pearson"] = "spearman"
    absolute: bool = True  # |correlation|: a series and its negation are one item
    order_column: str | None = None  # None: the first column
    # None: every `feature_*` column (a target or label column is not an item); a table
    # with none of those: every numeric column after the order column
    columns: list[str] | None = None
    linkage: Literal["average", "complete", "single"] = "average"
    k: int | None = Field(None, ge=1)  # number of clusters ...
    threshold: float | None = Field(None, ge=0.0)  # ... or a cut on 1 - similarity

    @model_validator(mode="after")
    def _one_cut(self):
        if self.k is not None and self.threshold is not None:
            raise ValueError("associate: set k or threshold, not both (clear the other with "
                             "`--set <step>.k=null`)")
        return self

    def cut(self) -> tuple[str, float]:
        if self.k is not None:
            return "maxclust", float(self.k)
        return "distance", 0.5 if self.threshold is None else self.threshold


def similarity(values: np.ndarray, method: str, absolute: bool) -> np.ndarray:
    """(items x items) correlation of the columns of `values` (rows x items)."""
    if method == "spearman":
        from scipy.stats import rankdata

        values = rankdata(values, axis=0)
    constant = np.flatnonzero(values.std(axis=0) == 0)
    if len(constant):
        raise ValueError(f"associate: column(s) {constant.tolist()} are constant; a correlation "
                         "with a constant series is undefined")
    s = np.corrcoef(values, rowvar=False)
    s = np.abs(s) if absolute else np.clip(s, 0.0, None)
    s = np.clip((s + s.T) / 2, 0.0, 1.0)
    np.fill_diagonal(s, 1.0)
    return s


def cluster_items(s: np.ndarray, linkage: str, criterion: str, t: float) -> np.ndarray:
    """Labels 0.. numbered by first appearance; one item is cluster 0."""
    n = len(s)
    if criterion == "maxclust" and t > n:
        raise ValueError(f"associate: {n} items cannot form {int(t)} clusters")
    if n == 1:
        return np.zeros(1, dtype=np.int32)
    from scipy.cluster.hierarchy import fcluster
    from scipy.cluster.hierarchy import linkage as hlinkage
    from scipy.spatial.distance import squareform

    z = hlinkage(squareform(1.0 - s, checks=False), method=linkage)
    raw = fcluster(z, t=t, criterion=criterion)
    order = {c: i for i, c in enumerate(dict.fromkeys(raw.tolist()))}
    return np.array([order[c] for c in raw], dtype=np.int32)


def read_similarity(df: pl.DataFrame) -> tuple[list[str], np.ndarray]:
    if not df.width or df.columns[0] != "item" or df["item"].dtype != pl.Utf8:
        raise ValueError(f"associate: a similarity matrix starts with a Utf8 `item` column; "
                         f"got {df.columns[:5]}")
    items = df["item"].to_list()
    if df.columns[1:] != items:
        raise ValueError("associate: a similarity matrix has one column per item, named and "
                         f"ordered as the `item` column; items {items[:5]}, columns {df.columns[1:6]}")
    s = df.select(items).cast(pl.Float64).to_numpy()
    if not np.isfinite(s).all():
        raise ValueError("associate: the similarity matrix has null/NaN/inf values")
    if not np.allclose(s, s.T, atol=TOLERANCE, rtol=0):
        raise ValueError("associate: the similarity matrix is not symmetric")
    if s.min() < -TOLERANCE or s.max() > 1 + TOLERANCE:
        raise ValueError(f"associate: similarities must be in [0, 1]; got {s.min():.4g}..{s.max():.4g}")
    if not np.allclose(np.diag(s), 1.0, atol=TOLERANCE, rtol=0):
        raise ValueError("associate: the similarity matrix's diagonal must be 1")
    return items, np.clip(s, 0.0, 1.0)


class AssociateStep(Step):
    name = "associate"
    inputs = ["series_table"]
    outputs = ["association", "item_clusters"]
    config_model = AssociateConfig

    def __init__(self, precomputed: bool = False) -> None:
        self.precomputed = precomputed  # public: enters the signature
        self.inputs = ["similarity"] if precomputed else ["series_table"]

    def _from_series(self, df: pl.DataFrame, cfg: AssociateConfig) -> tuple[list[str], np.ndarray, int]:
        order = cfg.order_column or df.columns[0]
        if order not in df.columns:
            raise ValueError(f"associate: no order column {order!r} in {df.columns[:12]}")
        numeric = [c for c in df.columns if c != order and df[c].dtype.is_numeric()]
        named = [c for c in numeric if c.startswith("feature_")]
        items = cfg.columns if cfg.columns is not None else (named or numeric)
        missing = [c for c in items if c not in df.columns]
        if missing or not items:
            raise ValueError(f"associate: columns {missing or items} not usable; the table has "
                             f"{df.columns[:12]}")
        values = df.sort(order).select(items).cast(pl.Float64).to_numpy()
        values = values[np.isfinite(values).all(axis=1)]
        if len(values) < 3:
            raise ValueError(f"associate: {len(values)} complete rows; a correlation needs at least 3")
        return items, similarity(values, cfg.method, cfg.absolute), len(values)

    def run(self, ctx):
        cfg = AssociateConfig.model_validate(ctx.config.get(self.name, {}))
        if self.precomputed:
            items, s = read_similarity(ctx.get("similarity"))
            rows = None
        else:
            items, s, rows = self._from_series(ctx.get("series_table"), cfg)
        criterion, t = cfg.cut()
        labels = cluster_items(s, cfg.linkage, criterion, t)
        association = pl.DataFrame({"item": items}).hstack(
            pl.from_numpy(s, schema={c: pl.Float64 for c in items}))
        clusters = pl.DataFrame({"item": items, "cluster": pl.Series(labels, dtype=pl.Int32)})
        ctx.log_meta("associate", {
            "items": len(items), "rows": rows, "precomputed": self.precomputed,
            "method": None if self.precomputed else cfg.method, "linkage": cfg.linkage,
            "cut": {criterion: t}, "clusters": int(labels.max()) + 1,
        })
        ctx.log_metric("n_clusters", int(labels.max()) + 1)
        return StepResult(outputs={
            "association": ctx.put(association, "association", kind=kinds.MATRIX),
            "item_clusters": ctx.put(clusters, "item_clusters", kind=kinds.ASSIGNMENTS),
        })
