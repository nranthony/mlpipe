"""Train a node model over a graph (work/0016 G2): TrainStep's counterpart for
backends with the `fit_graph` capability (`graph_sage`, `graph_cheb`).

Per fold the backend sees the WHOLE graph and every node's features, but only the
fold's train labels; the fold's validation nodes are predicted from the fitted
model and become the OOF rows. `oof_preds` has TrainStep's PREDICTIONS shape
(the plan's group column if any, `prediction`, the target), and the step logs
`plan_hash` / `split_rows_hash` as train does, so ScoreStep, BlendStep,
`mlpipe compare` and the views take it unchanged.

TRANSDUCTIVE: the model predicts the nodes of the graph it was fitted on. The
`model` artifact cannot score new rows, so `predict` and `register` cannot serve
it (the backend's `predict` says so). `node_embeddings` is the all-nodes fit's
last hidden layer, next to the table's non-feature columns.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl
from pydantic import Field, field_validator

from mlpipe import kinds as artifact_kinds
from mlpipe.backends.registry import kinds, module_for, resolve
from mlpipe.core.config import StrictConfig
from mlpipe.core.interfaces import Step, StepResult
from mlpipe.core.signature import module_code_hash
from mlpipe.steps.guards import check_predictions
from mlpipe.steps.train import HISTORY_SCHEMA, history_rows, pearson


class GraphModelConfig(StrictConfig):
    kind: str = "graph_sage"
    params: dict[str, Any] = {}

    @field_validator("kind")
    @classmethod
    def _graph_capable(cls, kind: str) -> str:
        if kind not in kinds():
            raise ValueError(f"unknown model kind {kind!r}; registered: {sorted(kinds())}")
        if not callable(getattr(resolve(kind), "fit_graph", None)):
            # ValueError: pydantic turns only that into a validation error
            raise ValueError(  # noqa: TRY004
                f"model kind {kind!r} has no `fit_graph` capability; graph_train "
                "needs a node model (e.g. graph_sage, graph_cheb). A row model "
                "trains with TrainStep")
        return kind


class GraphTrainConfig(StrictConfig):
    model: GraphModelConfig = Field(default_factory=GraphModelConfig)
    target: str = "target"


class GraphTrainStep(Step):
    name = "graph_train"
    inputs = ["feature_table", "fold_plan", "graph_edges"]
    outputs = ["model", "oof_preds", "train_history", "node_embeddings"]
    config_model = GraphTrainConfig

    def code_deps(self, cfg):
        return [module_for(GraphTrainConfig.model_validate(cfg or {}).model.kind)]

    def run(self, ctx):
        cfg = GraphTrainConfig.model_validate(ctx.config.get(self.name, {}))
        df = ctx.get("feature_table")
        plan = ctx.get("fold_plan")
        edges = ctx.get("graph_edges")
        if cfg.target not in df.columns:
            raise ValueError(f"{self.name}: no target column {cfg.target!r} in {df.columns[:12]}")
        feats = [c for c in df.columns if c.startswith("feature_")]
        X = df.select(feats)
        y = df[cfg.target].cast(pl.Float64).to_numpy()
        params = cfg.model.params

        backend_cls = resolve(cfg.model.kind)
        oof = np.full(df.height, np.nan, dtype=np.float32)
        fold_backends, history = [], []
        for i, (tr, va) in enumerate(plan.folds):
            backend = backend_cls()
            backend.fit_graph(X, y, edges, tr, params, eval_idx=va)
            pred = backend.predict_graph()[va]
            check_predictions(pred, f"{self.name} fold {i} ({cfg.model.kind})")
            oof[va] = pred
            for name, values in backend.history().items():
                ctx.log_curve(f"fold{i}_{name}", values)
            history += history_rows(i, backend.history())
            fold_backends.append(backend)
            ctx.log_metric(f"fold{i}_corr", pearson(oof[va], y[va]))

        full = backend_cls()
        full.fit_graph(X, y, edges, np.arange(df.height), params)
        vectors = np.asarray(full.embed_graph(), dtype=np.float32)
        embeddings = df.drop(feats).hstack(
            pl.from_numpy(vectors, schema={f"e{i}": pl.Float32 for i in range(vectors.shape[1])}))

        backend_module = module_for(cfg.model.kind)
        outs = {
            "model": ctx.put(
                {"full": full, "fold_models": fold_backends,
                 "backend_code": module_code_hash(backend_module),
                 "backend_module": backend_module, "transductive": True},
                "model", ext="joblib", kind=artifact_kinds.MODEL,
            ),
            # TrainStep's PREDICTIONS shape: group column, prediction, target
            "oof_preds": ctx.put(
                pl.DataFrame([
                    *([df[plan.group_column]] if plan.group_column else []),
                    pl.Series("prediction", oof),
                    pl.Series(cfg.target, df[cfg.target].to_numpy()),
                ]),
                "oof_preds", kind=artifact_kinds.PREDICTIONS,
            ),
            "train_history": ctx.put(pl.DataFrame(history, schema=HISTORY_SCHEMA), "train_history",
                                     kind=artifact_kinds.CURVES),
            "node_embeddings": ctx.put(embeddings, "node_embeddings", kind=artifact_kinds.EMBEDDING),
        }
        ctx.log_meta("plan_hash", plan.plan_hash)
        ctx.log_meta("split_rows_hash", plan.meta.get("split_rows_hash", plan.meta.get("rows_hash")))
        ctx.log_meta("model", cfg.model.model_dump())
        ctx.log_meta("graph", {"nodes": df.height, "edges": edges.height,
                               "node_features": bool(params.get("node_features", True))})
        return StepResult(outputs=outs)
