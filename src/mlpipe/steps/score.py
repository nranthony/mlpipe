"""Score any `predictions` table (kinds.PREDICTIONS) against the fold plan that
made it: a model's OOF rows, a blend, or a host model's output. It needs no
model, so everything that emits the predictions shape can be scored and
compared the same way (C13).

The plan is an input for its identity only: `plan_hash` and `rows_hash` travel
in the report, so two scores are comparable exactly when both match (ADR-0013).
Rows with a NaN prediction are rows no fold validated (a purged plan) and are
dropped, as everywhere else in `tabular_metrics`.

    branch([TrainStep(), ScoreStep().bound(keys={"predictions": "oof_preds"})], "a")
"""

from __future__ import annotations

from typing import Literal

import polars as pl

from mlpipe import kinds
from mlpipe.core.config import StrictConfig
from mlpipe.core.interfaces import Step, StepResult
from mlpipe.steps.tabular_metrics import TASKS


class ScoreConfig(StrictConfig):
    task: Literal["regression", "binary"] = "regression"
    target: str | None = None  # None: the column directly after `prediction`


def target_column(preds: pl.DataFrame) -> str | None:
    """The predictions shape puts the target directly after `prediction`."""
    if "prediction" not in preds.columns:
        raise ValueError(f"not a predictions table (no `prediction` column): {preds.columns}")
    after = preds.columns[preds.columns.index("prediction") + 1:]
    return after[0] if after else None


def check_plan_fits(plan, n_rows: int) -> None:
    """A plan whose indices run past the table describes some other table: its
    hashes would vouch for rows this score never saw."""
    top = max((int(va.max()) for _, va in plan.folds if len(va)), default=-1)
    if top >= n_rows:
        raise ValueError(f"fold plan indexes row {top} but the predictions table has "
                         f"{n_rows} rows: it is not this table's plan")


class ScoreStep(Step):
    name = "score"
    inputs = ["predictions", "fold_plan"]
    outputs = ["score_report"]
    config_model = ScoreConfig

    def run(self, ctx):
        cfg = ScoreConfig.model_validate(ctx.config.get(self.name, {}))
        preds = ctx.get("predictions")
        plan = ctx.get("fold_plan")
        target = cfg.target or target_column(preds)
        if target is None or target not in preds.columns:
            raise ValueError(f"score {self.name!r}: no target column {target!r} in "
                             f"{preds.columns}; set {self.name}.target")
        check_plan_fits(plan, preds.height)

        metrics = TASKS[cfg.task](preds[target].to_numpy(), preds["prediction"].to_numpy())
        for name, value in metrics.items():
            ctx.log_metric(name, float(value))
        report = {
            "metrics": metrics,
            "plan_hash": plan.plan_hash,
            "rows_hash": plan.meta.get("rows_hash"),  # .get: plans pickled before it
            "task": cfg.task,
            "target": target,
        }
        ctx.log_meta("plan_hash", plan.plan_hash)
        ctx.log_meta("rows_hash", report["rows_hash"])
        return StepResult(outputs={
            "score_report": ctx.put(report, "score_report", ext="json", kind=kinds.METRICS),
        })
