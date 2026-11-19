"""Per-feature attributions of a trained model on a table (C13): the mean and
the mean absolute value of each feature's contribution, from the backend's
optional `contributions(X)` (rows x features + bias; TreeSHAP for LightGBM).

Contributions are in the model's raw-score space (log-odds for a binary
LightGBM), where they are additive. The bias column is not a feature and is
left out. Large tables are sampled deterministically (`max_rows`, `seed`).
"""

from __future__ import annotations

import numpy as np
import polars as pl
from pydantic import Field

from mlpipe import kinds
from mlpipe.core.config import StrictConfig
from mlpipe.core.interfaces import Step, StepResult
from mlpipe.steps.sampling import model_with, sample_rows


class ExplainConfig(StrictConfig):
    max_rows: int = Field(5000, ge=1)
    seed: int = 0


def attribution_frame(contrib: np.ndarray, feats: list[str]) -> pl.DataFrame:
    if contrib.shape != (contrib.shape[0], len(feats) + 1):
        raise ValueError(f"contributions has shape {contrib.shape}; expected rows x "
                         f"{len(feats) + 1} ({len(feats)} features + bias)")
    per_feature = contrib[:, :-1].astype(np.float64)  # last column: the bias
    return pl.DataFrame({
        "feature": feats,
        "mean_abs": np.abs(per_feature).mean(axis=0),
        "mean": per_feature.mean(axis=0),
    })


class ExplainStep(Step):
    name = "explain"
    inputs = ["model", "feature_validation"]
    outputs = ["attributions"]
    config_model = ExplainConfig

    def run(self, ctx):
        cfg = ExplainConfig.model_validate(ctx.config.get(self.name, {}))
        model = model_with(ctx.get("model"), "contributions", self.name)
        df = sample_rows(ctx.get("feature_validation"), cfg.max_rows, cfg.seed)
        feats = [c for c in df.columns if c.startswith("feature_")]
        frame = attribution_frame(np.asarray(model.contributions(df.select(feats))), feats)
        ctx.log_meta("explain", {"rows": df.height, "n_features": len(feats)})
        return StepResult(outputs={
            "attributions": ctx.put(frame, "attributions", kind=kinds.ATTRIBUTION),
        })
