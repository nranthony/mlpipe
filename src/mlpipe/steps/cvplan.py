"""Cycle 5 — split / CV plan (DESIGN.md block 5).

Era-aware, purged, embargoed CV. The FoldPlan is an artifact with its own
plan_hash over (era list, cv config) — model comparisons must cite the same
plan hash, and assert_same_plan() is the guard that enforces it.

Era/purge/embargo are this step's semantics: the FoldPlan it emits is generic
(era column as `group_column`, purge/embargo in `meta`). The plan hash is
computed from CVConfig as before, so it did not change with that refactor.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from pydantic import Field, field_validator

from mlpipe import kinds
from mlpipe.core.config import StrictConfig
from mlpipe.core.interfaces import FoldPlan, Step, StepResult
from mlpipe.core.signature import canonical_json, sha256_bytes
from mlpipe.steps.groupcv import IDENTITY_KEYS
from mlpipe.steps.identity import id_columns, key_hash


class CVConfig(StrictConfig):
    n_folds: int = Field(4, ge=2)
    purge_eras: int = 4    # eras dropped from train on both sides of the valid block
    embargo_eras: int = 4  # extra eras dropped after the valid block (target overlap)
    era_column: str = "era"
    # per-row key for `split_rows_hash` (ADR-0013); without it the era sequence stands in.
    # Not in plan_hash: it moves no row between folds. A list is a composite key
    # (e.g. ["numerai_ticker", "date"]) when no one column is unique.
    id_column: str | list[str] | None = None

    @field_validator("id_column")
    @classmethod
    def _named(cls, v):
        if isinstance(v, list) and (not v or len(set(v)) != len(v)):
            raise ValueError("id_column as a list needs one or more distinct column names")
        return v


def era_order(values: list) -> list:
    """Eras in time order, whatever order the rows arrive in: folds must be
    contiguous in time or purging is silently wrong. ISO dates and zero-padded
    ids sort as strings; `(len, str)` also puts unpadded ids in order ("2" < "10")."""
    if all(isinstance(v, str) for v in values):
        return sorted(values, key=lambda v: (len(v), v))
    return sorted(values)


def build_plan(eras: pl.Series, cfg: CVConfig,
               ids: pl.Series | pl.DataFrame | None = None) -> FoldPlan:
    """`ids` (the `id_column`'s values) names the rows for `split_rows_hash`; without
    them the era sequence does. Empty folds are reported by `check_folds`."""
    unique = era_order(eras.unique().to_list())
    order = {era: i for i, era in enumerate(unique)}
    era_idx = eras.replace_strict(order, return_dtype=pl.Int32).to_numpy()

    blocks = np.array_split(np.arange(len(unique)), cfg.n_folds)
    folds = []
    for block in blocks:
        if not len(block):  # fewer eras than folds: an empty side check_folds names
            folds.append((np.array([], dtype=np.int32), np.array([], dtype=np.int32)))
            continue
        lo, hi = block[0], block[-1]
        valid = np.flatnonzero((era_idx >= lo) & (era_idx <= hi)).astype(np.int32)
        train_mask = (era_idx < lo - cfg.purge_eras) | (
            era_idx > hi + cfg.purge_eras + cfg.embargo_eras
        )
        folds.append((np.flatnonzero(train_mask).astype(np.int32), valid))

    # id_column is left out so the pinned era formula (and the hash the recorded
    # baseline cites) is unchanged whether or not one is configured
    plan_hash = sha256_bytes(
        canonical_json({"eras": unique, "cv": cfg.model_dump(exclude=IDENTITY_KEYS)}).encode()
    )
    return FoldPlan(
        folds=folds,
        plan_hash=plan_hash,
        group_column=cfg.era_column,
        meta={"purge_eras": cfg.purge_eras, "embargo_eras": cfg.embargo_eras,
              "n_rows": eras.len(),
              "split_rows_hash": key_hash(ids if ids is not None else eras)},
    )


def check_folds(plan: FoldPlan, cfg: CVConfig) -> None:
    """Fail at plan time on a fold with no train or no validation rows: purge and
    embargo can swallow a fold's whole train side, and training would then fail
    late or (for a backend that tolerates no rows) score nonsense. Kept out of
    build_plan so its hash stays computable for any config (a test pins one)."""
    for i, (train, valid) in enumerate(plan.folds):
        empty = [side for side, idx in (("train", train), ("validation", valid)) if not len(idx)]
        if empty:
            raise ValueError(
                f"fold {i} of {cfg.n_folds} has an empty {' and '.join(empty)} side "
                f"(purge_eras={cfg.purge_eras}, embargo_eras={cfg.embargo_eras}): use "
                "fewer folds, a smaller purge/embargo, or more eras"
            )


def assert_same_plan(manifest_a: dict, manifest_b: dict) -> str:
    """Comparisons are only valid on identical fold plans — fail loud otherwise."""
    a = manifest_a.get("meta", {}).get("plan_hash")
    b = manifest_b.get("meta", {}).get("plan_hash")
    if not a or a != b:
        raise ValueError(
            f"comparison invalid: fold-plan hashes differ or are missing ({a} vs {b})"
        )
    return a


class CVPlanStep(Step):
    name = "cvplan"
    inputs = ["feature_table"]
    outputs = ["fold_plan"]
    config_model = CVConfig

    def run(self, ctx):
        cfg = CVConfig.model_validate(ctx.config.get(self.name, {}))
        lf = ctx.get_lazy("feature_table")
        eras = lf.select(cfg.era_column).collect()[cfg.era_column]
        ids = lf.select(id_columns(cfg.id_column)).collect() if cfg.id_column else None
        plan = build_plan(eras, cfg, ids)
        check_folds(plan, cfg)
        art = ctx.put(plan, "fold_plan", ext="joblib", kind=kinds.SPLIT)
        ctx.log_meta("plan_hash", plan.plan_hash)
        ctx.log_meta("split_rows_hash", plan.meta["split_rows_hash"])
        ctx.log_meta("cv", {"n_eras": eras.n_unique(), **cfg.model_dump()})
        return StepResult(outputs={"fold_plan": art})
