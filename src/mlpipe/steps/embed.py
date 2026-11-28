"""A trained model's learned representation of a table's rows (C13), from the
backend's optional `embed(X)` (the torch MLP's last hidden layer). The output
keeps the table's non-feature columns (ids, targets, labels) first so a view
can colour points by any of them. Large tables are sampled deterministically.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from pydantic import Field

from mlpipe import kinds
from mlpipe.core.config import StrictConfig
from mlpipe.core.interfaces import Step, StepResult
from mlpipe.steps.sampling import model_with, sample_rows


class EmbedConfig(StrictConfig):
    max_rows: int = Field(5000, ge=1)
    seed: int = 0


class EmbedStep(Step):
    name = "embed"
    inputs = ["model", "feature_validation"]
    outputs = ["embeddings"]
    config_model = EmbedConfig

    def run(self, ctx):
        cfg = EmbedConfig.model_validate(ctx.config.get(self.name, {}))
        model = model_with(ctx.get("model"), "embed", self.name)
        df = sample_rows(ctx.get("feature_validation"), cfg.max_rows, cfg.seed)
        feats = [c for c in df.columns if c.startswith("feature_")]
        vectors = np.asarray(model.embed(df.select(feats)), dtype=np.float32)
        if vectors.ndim != 2 or len(vectors) != df.height:
            raise ValueError(f"embed returned shape {vectors.shape} for {df.height} rows")
        frame = df.drop(feats).hstack(
            pl.from_numpy(vectors, schema={f"e{i}": pl.Float32 for i in range(vectors.shape[1])}))
        ctx.log_meta("embed", {"rows": df.height, "dim": vectors.shape[1]})
        return StepResult(outputs={
            "embeddings": ctx.put(frame, "embeddings", kind=kinds.EMBEDDING),
        })
