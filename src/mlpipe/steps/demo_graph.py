"""A graph pipeline (work/0016 G3): one table of nodes, a fuzzy (UMAP) graph
over their features, and arms that model the target with or without the graph.

Synthetic nodes fall in communities. Each feature is the node's community mean
plus noise larger than the signal, so one row says little, but the kNN graph over
all the features finds the communities, and the target (the community's level
plus a smooth within-community trend) is smooth over that graph. One fold plan;
`pipeline.arms` picks from

    tabular      LightGBM on the features (the control)
    spectral     SpectralEmbed (Laplacian eigenmaps) -> LightGBM
    sage         GraphSAGE (message passing) on the features
    sage_nofeat  GraphSAGE on a learned vector per node (the graph alone)
    cheb         ChebNet (spectral filter) on the features
    cheb_nofeat  ChebNet on a learned vector per node

Every arm's OOF predictions are scored by ScoreStep against the one plan, so
`mlpipe compare --runs <run>` lines all of them up as comparable arms.

    mlpipe run --pipeline demo-graph
    mlpipe run --pipeline demo-graph --set 'pipeline.arms=["tabular","sage"]'
    mlpipe compare --pipeline demo-graph --runs <run or tag>

The graph and spectral steps are transductive (every node's features, no label):
these models cannot be served to new rows.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl
from pydantic import Field

from mlpipe.compose import branch
from mlpipe.core.config import StrictConfig
from mlpipe.core.interfaces import Step, StepResult
from mlpipe.steps.graph import GraphStep, SpectralEmbedStep
from mlpipe.steps.graph_train import GraphTrainStep
from mlpipe.steps.groupcv import GroupKFoldStep
from mlpipe.steps.score import ScoreStep
from mlpipe.steps.train import TrainStep

ARMS = ("tabular", "spectral", "sage", "sage_nofeat", "cheb", "cheb_nofeat")


class PipelineConfig(StrictConfig):
    arms: list[str] = Field(default_factory=lambda: list(ARMS))


PIPELINE_CONFIG = PipelineConfig


class MakeNodesConfig(StrictConfig):
    seed: int = 0
    nodes: int = Field(240, ge=10)
    communities: int = Field(6, ge=2)
    features: int = Field(48, ge=1)
    signal: float = 0.7  # spread of the community means, per feature
    noise: float = 1.0  # per-feature noise
    target_noise: float = 0.2


def make_nodes(cfg: MakeNodesConfig) -> pl.DataFrame:
    rng = np.random.default_rng(cfg.seed)
    community = rng.integers(0, cfg.communities, cfg.nodes)
    means = rng.normal(scale=cfg.signal, size=(cfg.communities, cfg.features))
    trend = rng.normal(size=cfg.features) / np.sqrt(cfg.features)  # a smooth within-community axis
    position = rng.normal(size=cfg.nodes)
    x = means[community] + 0.5 * position[:, None] * trend + rng.normal(scale=cfg.noise,
                                                                          size=(cfg.nodes, cfg.features))
    level = rng.normal(size=cfg.communities)
    y = level[community] + 0.3 * position + rng.normal(scale=cfg.target_noise, size=cfg.nodes)
    return pl.DataFrame({
        "node_id": [f"n{i:04d}" for i in range(cfg.nodes)],
        "community": [f"c{c}" for c in community],
        **{f"feature_{j:02d}": x[:, j] for j in range(cfg.features)},
        "target": y,
    })


class MakeNodes(Step):
    name = "make"
    inputs: list[str] = []
    outputs = ["feature_table"]
    config_model = MakeNodesConfig

    def run(self, ctx):
        cfg = MakeNodesConfig.model_validate(ctx.config.get(self.name, {}))
        return StepResult(outputs={"feature_table": ctx.put(make_nodes(cfg), "feature_table")})


def _lightgbm() -> dict[str, Any]:
    return {"model": {"kind": "lightgbm",
                      "params": {"n_estimators": 60, "num_leaves": 8, "min_child_samples": 5,
                                 "learning_rate": 0.05, "n_jobs": 1}},
            "target": "target"}


def _graph_model(kind: str, node_features: bool) -> dict[str, Any]:
    return {"model": {"kind": kind,
                      "params": {"hidden": 16, "layers": 2, "epochs": 150, "lr": 0.01,
                                 "dropout": 0.5, "weight_decay": 0.01, "seed": 0,
                                 "device": "cpu", "threads": 1,
                                 "node_features": node_features}},
            "target": "target"}


SCORE = {"task": "regression"}

# Small on purpose: tests run it end to end several times.
DEFAULT_CONFIG: dict[str, Any] = {
    "pipeline": PipelineConfig().model_dump(),
    "make": MakeNodesConfig().model_dump(),
    "graph": {"method": "fuzzy", "k": 10, "id_columns": ["node_id", "community"]},
    "cvplan": {"n_folds": 4, "seed": 0, "id_column": "node_id"},
    "train_tabular": _lightgbm(),
    "score_tabular": dict(SCORE),
    "spectral_spectral": {"components": 8, "keep_features": False},
    "train_spectral": _lightgbm(),
    "score_spectral": dict(SCORE),
    "graph_train_sage": _graph_model("graph_sage", True),
    "score_sage": dict(SCORE),
    "graph_train_sage_nofeat": _graph_model("graph_sage", False),
    "score_sage_nofeat": dict(SCORE),
    "graph_train_cheb": _graph_model("graph_cheb", True),
    "score_cheb": dict(SCORE),
    "graph_train_cheb_nofeat": _graph_model("graph_cheb", False),
    "score_cheb_nofeat": dict(SCORE),
}


def _score() -> Step:
    return ScoreStep().bound(keys={"predictions": "oof_preds"})


def _arm_steps(label: str) -> list[Step]:
    if label == "tabular":
        return branch([TrainStep(), _score()], label)
    if label == "spectral":
        return branch([SpectralEmbedStep(),
                       TrainStep().bound(keys={"feature_table": "spectral_table"}),
                       _score()], label)
    return branch([GraphTrainStep(), _score()], label)


def arms(config: dict) -> list[str]:
    chosen = PipelineConfig.model_validate(config.get("pipeline") or {}).arms
    unknown = [a for a in chosen if a not in ARMS]
    if not chosen or unknown or len(set(chosen)) != len(chosen):
        raise ValueError(f"pipeline.arms must be distinct names from {list(ARMS)}, got {chosen}")
    return chosen


def build_steps(config: dict) -> list[Step]:
    steps: list[Step] = [MakeNodes(), GraphStep(), GroupKFoldStep()]
    for label in arms(config):
        steps += _arm_steps(label)
    return steps
