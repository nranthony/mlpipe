"""Blend several `predictions` tables (kinds.PREDICTIONS) row by row into one:
the weighted mean of their `prediction` columns (C13).

    BlendStep(sources=["oof_preds_a", "oof_preds_b"])

The sources are constructor state, so they are in the signature (`params()`)
and become the step's declared inputs. Weights are normalised to sum to one, so
a blend of probabilities stays a probability.

A blend is meaningful only when every source scores the same rows in the same
order, so sources whose row count, id columns or target differ are refused. A
row any weighted source left unscored (NaN) is unscored in the blend: it was not
predicted out of fold by every member. A source with weight 0 takes no part.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from pydantic import field_validator

from mlpipe import kinds
from mlpipe.core.config import StrictConfig
from mlpipe.core.interfaces import Step, StepResult
from mlpipe.steps.score import target_column


class BlendConfig(StrictConfig):
    weights: list[float] | None = None  # one per source, in order; None: equal

    @field_validator("weights")
    @classmethod
    def _usable(cls, weights: list[float] | None) -> list[float] | None:
        if weights is not None and (any(w < 0 for w in weights) or sum(weights) <= 0):
            raise ValueError(f"weights must be non-negative with a positive sum, got {weights}")
        return weights


def same_values(a: pl.Series, b: pl.Series) -> bool:
    """Equal element-wise, a missing value (null or NaN) matching only another."""
    if a.len() != b.len():
        return False
    if a.dtype.is_float() and b.dtype.is_float():
        x, y = a.cast(pl.Float64).to_numpy(), b.cast(pl.Float64).to_numpy()
        return bool(np.array_equal(x, y, equal_nan=True))
    return a.equals(b, check_names=False, check_dtypes=False)


def blend(frames: list[pl.DataFrame], names: list[str], weights: list[float] | None) -> pl.DataFrame:
    """The first source's id columns and target, with the weighted-mean prediction."""
    if weights is not None and len(weights) != len(frames):
        raise ValueError(f"{len(weights)} weights for {len(frames)} sources {names}")
    first = frames[0]
    ids = first.columns[: first.columns.index("prediction")]
    target = target_column(first)
    for name, frame in zip(names[1:], frames[1:], strict=True):
        if frame.height != first.height:
            raise ValueError(f"blend: {name} has {frame.height} rows, {names[0]} has {first.height}")
        if target_column(frame) != target or (
            target and not same_values(frame[target], first[target])
        ):
            raise ValueError(f"blend: {name}'s target column differs from {names[0]}'s "
                             "(not the same rows in the same order)")
        for col in ids:
            if col in frame.columns and not same_values(frame[col], first[col]):
                raise ValueError(f"blend: {name}'s {col!r} differs from {names[0]}'s")

    w = np.asarray(weights if weights is not None else [1.0] * len(frames), dtype=np.float64)
    stacked = np.stack([f["prediction"].cast(pl.Float64).to_numpy() for f in frames])
    # A zero-weight source takes no part (0 * NaN would still be NaN); a NaN in
    # any source that does stays NaN.
    used = w > 0
    pred = (w[used, None] * stacked[used]).sum(axis=0) / w[used].sum()
    return pl.DataFrame([
        *(first[c] for c in ids),
        pl.Series("prediction", pred),
        *([first[target]] if target else []),
    ])


class BlendStep(Step):
    name = "blend"
    inputs: list[str] = []
    outputs = ["blend_preds"]
    config_model = BlendConfig

    def __init__(self, sources: list[str]) -> None:
        if len(sources) < 2 or len(set(sources)) != len(sources):
            raise ValueError(f"BlendStep needs two or more distinct sources, got {sources}")
        self.sources = list(sources)
        self.inputs = list(sources)

    def run(self, ctx):
        cfg = BlendConfig.model_validate(ctx.config.get(self.name, {}))
        frames = [ctx.get(key) for key in self.sources]
        out = blend(frames, self.sources, cfg.weights)
        ctx.log_meta("blend", {"sources": self.sources, "weights": cfg.weights})
        return StepResult(outputs={
            "blend_preds": ctx.put(out, "blend_preds", kind=kinds.PREDICTIONS),
        })
