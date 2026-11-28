"""Branches, a blend and generic scores in one pipeline (C13): the acceptance
vehicle for ADR-0011's `bound()`/`branch()` and the generic steps.

demo-tabular's synthetic customers feed one fold plan, then up to two branches:

    plain      train_plain -> score_plain
    clustered  cluster_clustered -> train_clustered -> score_clustered,
               explain_clustered (attributions of the clustered model)

and, with both, `blend` over the two OOF tables and `score_blend`. Every score
reads the same `fold_plan`, so all three cite one plan_hash and rows_hash and
are comparable. `pipeline.branches` picks the branches; each branch's steps
read their own config subtree (`train_plain`, `train_clustered`, ...), so
changing one branch re-runs only that branch and the blend.

    mlpipe run --pipeline demo-branches
    mlpipe run --pipeline demo-branches --set train_plain.model.params.num_leaves=4

    mlpipe run --pipeline demo-branches --set 'pipeline.branches=["plain"]'

A one-branch run leaves the other branch's and the blend's subtrees unused; they
are accepted because DEFAULT_CONFIG names them (the CLI's spare-step rule).
"""

from __future__ import annotations

from typing import Any

from pydantic import Field

from mlpipe.compose import branch
from mlpipe.core.config import StrictConfig
from mlpipe.core.interfaces import Step
from mlpipe.steps.blend import BlendStep
from mlpipe.steps.cluster import ClusterStep
from mlpipe.steps.demo_tabular import MakeCustomers
from mlpipe.steps.explain import ExplainStep
from mlpipe.steps.features import FeatureStep
from mlpipe.steps.groupcv import GroupKFoldStep
from mlpipe.steps.score import ScoreStep
from mlpipe.steps.train import TrainStep

BRANCHES = ("plain", "clustered")


class PipelineConfig(StrictConfig):
    """The top-level `pipeline` dict (structure parameters, ADR-0011). The CLI
    validates it against a module's `PIPELINE_CONFIG`, so a typo is an error."""

    branches: list[str] = Field(default_factory=lambda: list(BRANCHES))


PIPELINE_CONFIG = PipelineConfig

def _train() -> dict[str, Any]:  # a fresh dict per branch: no shared (aliased) subtree
    return {
        "model": {
            "kind": "lightgbm",
            "params": {"n_estimators": 30, "num_leaves": 8, "min_child_samples": 5, "n_jobs": 1},
        },
        "target": "spend",
    }

# Small on purpose: tests run it end to end several times.
DEFAULT_CONFIG: dict[str, Any] = {
    "pipeline": PipelineConfig().model_dump(),
    "make": {"seed": 0, "customers": 60, "validation_customers": 20},
    "features": {"transformer": {"kind": "passthrough"}},
    "cvplan": {"n_folds": 3, "group_column": "customer_id"},
    "train_plain": _train(),
    "score_plain": {"task": "regression"},
    "cluster_clustered": {"k": 4, "seed": 0, "id_columns": ["customer_id"]},
    "train_clustered": _train(),
    "score_clustered": {"task": "regression"},
    "explain_clustered": {"max_rows": 500, "seed": 0},
    "blend": {"weights": None},
    "score_blend": {"task": "regression"},
}


def _oof_score() -> Step:
    # ScoreStep reads `predictions`; here that is the branch's train output
    return ScoreStep().bound(keys={"predictions": "oof_preds"})


def _branch_steps(label: str) -> list[Step]:
    if label == "plain":
        return branch([TrainStep(), _oof_score()], label)
    # The clustered model was trained on `feature_cluster`, so every step that
    # predicts with it must read the clustered tables, not the shared ones.
    return branch([
        ClusterStep(),
        TrainStep().bound(keys={"feature_table": "clustered_table"}),
        _oof_score(),
        ExplainStep().bound(keys={"feature_validation": "clustered_validation"}),
    ], label)


def branches(config: dict) -> list[str]:
    chosen = PipelineConfig.model_validate(config.get("pipeline") or {}).branches
    unknown = [b for b in chosen if b not in BRANCHES]
    if not chosen or unknown or len(set(chosen)) != len(chosen):
        raise ValueError(f"pipeline.branches must be distinct names from {list(BRANCHES)}, "
                         f"got {chosen}")
    return chosen


def build_steps(config: dict) -> list[Step]:
    labels = branches(config)
    steps: list[Step] = [MakeCustomers(), FeatureStep(), GroupKFoldStep()]
    for label in labels:
        steps += _branch_steps(label)
    if len(labels) > 1:  # a blend of one source is that source
        steps += [
            BlendStep(sources=[f"oof_preds_{label}" for label in labels]),
            ScoreStep().bound(name="score_blend",
                              keys={"predictions": "blend_preds", "score_report": "score_report_blend"}),
        ]
    return steps
