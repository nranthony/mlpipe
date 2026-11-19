"""Cluster membership as a feature (C13): k-means on the train table's `feature_`
columns, its label appended to both tables as `feature_cluster`.

Fitted on the TRAIN table only, like every fitted transform (steps/features.py):
the validation rows are assigned to the train centroids and never move them.
Within cross-validation the clusterer has still seen every train row, fold
validation rows included. That is unsupervised (no target), so it leaks no
label, but it is not a per-fold fit.

The label is an arbitrary integer: a tree model can split on it, but its order
means nothing. The scaler (on by default) standardises with train statistics,
so no feature dominates the distance by its units; it travels inside the
fitted clusterer.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from pydantic import Field
from sklearn.cluster import KMeans
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mlpipe import kinds
from mlpipe.core.config import StrictConfig
from mlpipe.core.interfaces import Step, StepResult

CLUSTER_COLUMN = "feature_cluster"


class ClusterConfig(StrictConfig):
    k: int = Field(4, ge=2)
    seed: int = 0
    scale: bool = True  # standardise with train statistics before k-means
    n_init: int = Field(10, ge=1)  # explicit: sklearn's default has changed across versions
    # carried into `cluster_assignments` before `cluster`, e.g. a row or group key
    id_columns: list[str] = []


def feature_matrix(df: pl.DataFrame, feats: list[str], label: str) -> np.ndarray:
    """k-means has no notion of a missing value, and imputing one here would move
    the centroids by a choice nobody configured: refuse instead."""
    m = df.select(feats).cast(pl.Float64).to_numpy()
    bad = [f for f, n in zip(feats, np.isnan(m).sum(axis=0), strict=True) if n]
    if bad:
        raise ValueError(f"cluster: {label} has nulls/NaN in {bad}; impute or drop them "
                         "upstream (k-means cannot place a missing value)")
    return m


def fit_clusterer(X: np.ndarray, cfg: ClusterConfig):
    kmeans = KMeans(n_clusters=cfg.k, n_init=cfg.n_init, random_state=cfg.seed)
    model = make_pipeline(StandardScaler(), kmeans) if cfg.scale else kmeans
    return model.fit(X)


class ClusterStep(Step):
    name = "cluster"
    inputs = ["feature_table", "feature_validation"]
    outputs = ["clustered_table", "clustered_validation", "cluster_assignments",
               "fitted_clusterer"]
    config_model = ClusterConfig

    def run(self, ctx):
        cfg = ClusterConfig.model_validate(ctx.config.get(self.name, {}))
        train = ctx.get("feature_table")
        validation = ctx.get("feature_validation")
        feats = [c for c in train.columns if c.startswith("feature_")]
        if CLUSTER_COLUMN in feats:
            raise ValueError(f"cluster: the table already has {CLUSTER_COLUMN!r}; "
                             "bind this step's outputs to other keys or drop it upstream")
        missing = [c for c in cfg.id_columns if c not in train.columns]
        if missing:
            raise ValueError(f"cluster: id_columns {missing} are not in the train table")
        if train.height < cfg.k:
            raise ValueError(f"cluster: {train.height} train rows cannot form {cfg.k} clusters")

        X = feature_matrix(train, feats, "the train table")
        model = fit_clusterer(X, cfg)
        labels = {
            "clustered_table": model.predict(X),
            "clustered_validation": model.predict(
                feature_matrix(validation, feats, "the validation table")),
        }
        outs = {
            key: ctx.put(df.with_columns(pl.Series(CLUSTER_COLUMN, labels[key], dtype=pl.Int32)),
                         key, kind=kinds.TABLE)
            for key, df in (("clustered_table", train), ("clustered_validation", validation))
        }
        assignments = train.select(cfg.id_columns).with_columns(
            pl.Series("cluster", labels["clustered_table"], dtype=pl.Int32))
        outs["cluster_assignments"] = ctx.put(assignments, "cluster_assignments",
                                              kind=kinds.ASSIGNMENTS)
        outs["fitted_clusterer"] = ctx.put(model, "fitted_clusterer", ext="joblib", kind=kinds.MODEL)
        sizes = np.bincount(labels["clustered_table"], minlength=cfg.k)
        ctx.log_meta("cluster", {"k": cfg.k, "scale": cfg.scale, "n_features": len(feats),
                                 "train_sizes": sizes.tolist()})
        return StepResult(outputs=outs)
