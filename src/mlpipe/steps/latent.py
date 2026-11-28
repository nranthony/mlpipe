"""Inside a sequence model (work/0016): its latent states and saliency over a
window table, laid out in time, and the moments where either stands out.

Needs a backend with `latent(X, layer)` (rows x hidden: the state at each
window's end) and `saliency(X, signed, by_channel)` (gradient x input per lag),
e.g. `mingru`. Every output uses an existing kind, so `mlpipe view` draws it:

- `latent` (EMBEDDING): the window table's non-feature columns, then e0, e1, ...
- `latent_timeline` (SERIES): order, pc1..pcK (principal components of the
  states), `speed` = ||h_t - h_prev|| between consecutive windows (null where the
  previous window is not one step earlier, e.g. across a block gap), `prediction`,
  and the target.
- `saliency_timeline` (SERIES): order, `saliency`: each window's |gradient x
  input| at lag k, relative to that lag's mean, is attributed to the absolute time
  t - k * step and averaged over
  the windows that contain that time.
- `saliency_lags` (ATTRIBUTION): feature `t-k`, mean |saliency| and mean signed
  gradient x input per lag.
- `key_moments` (TABLE): the `top` times by robust z-score ((x - median) /
  (1.4826 * MAD)) of speed and of saliency, one block of rows per `source`.

The rows are the window table's, in order; `max_rows` keeps the first rows
(a contiguous stretch, so speed stays meaningful).

A panel's window table (work/0017, `entity_column`): rows in (entity, order) order,
`speed` is the distance to the same entity's window one step earlier (null
otherwise), `latent_timeline` and `key_moments` carry the entity column after the
order, and `saliency_timeline` is attributed per (entity, time). Without it, as above.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from pydantic import Field

from mlpipe import kinds
from mlpipe.core.config import StrictConfig
from mlpipe.core.interfaces import Step, StepResult
from mlpipe.steps.sampling import model_with


class LatentConfig(StrictConfig):
    order_column: str = "t"
    target: str | None = None  # None: the window table's last column (WindowStep's layout)
    layer: int = -1
    components: int = Field(3, ge=1)
    max_rows: int | None = Field(None, ge=2)
    top: int = Field(20, ge=1)
    entity_column: str | None = None  # a panel's window table (WindowStep's entity_column)


def robust_z(x: np.ndarray) -> np.ndarray:
    """(x - median) / (1.4826 * MAD), NaN kept; a zero MAD falls back to the std."""
    finite = x[np.isfinite(x)]
    if len(finite) == 0:
        return np.full_like(x, np.nan)
    med = np.median(finite)
    scale = 1.4826 * np.median(np.abs(finite - med)) or float(finite.std()) or 1.0
    return (x - med) / scale


def principal_components(h: np.ndarray, k: int) -> np.ndarray:
    centred = h - h.mean(axis=0)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    pcs = centred @ vt[:k].T
    if pcs.shape[1] < k:  # fewer state dimensions than components asked for
        pcs = np.hstack([pcs, np.zeros((len(h), k - pcs.shape[1]))])
    return pcs


def attribute_in_time(ends: np.ndarray, step: np.ndarray, sal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(times, mean saliency): sal[i, j] (j = 0 the oldest of L lags) lands on
    ends[i] - (L - 1 - j) * step[i], averaged over the windows that cover that time.
    Each lag is first divided by its own mean over the windows, so the value says
    "more than usual for that position in the window" (1 = typical). Without that, and
    with a sum instead of a mean, a time near the start or end of a run of windows
    would rank low or high only because fewer windows, at other lags, cover it."""
    lags = np.arange(sal.shape[1] - 1, -1, -1)
    times = (ends[:, None] - lags[None, :] * step[:, None]).ravel()
    keys = np.round(times, 9)
    uniq, inverse = np.unique(keys, return_inverse=True)
    typical = sal.mean(axis=0, keepdims=True)
    relative = sal / np.where(typical > 0, typical, 1.0)
    summed = np.bincount(inverse, weights=relative.ravel(), minlength=len(uniq))
    return uniq, summed / np.bincount(inverse, minlength=len(uniq))


def top_moments(order: np.ndarray, score: np.ndarray, source: str, top: int) -> list[dict]:
    keep = np.flatnonzero(np.isfinite(score))
    best = keep[np.argsort(-score[keep], kind="stable")[:top]]
    return [{"order": float(order[i]), "source": source, "score": float(score[i]), "rank": r + 1}
            for r, i in enumerate(best)]


def entity_codes(entity: pl.Series) -> tuple[np.ndarray, pl.Series]:
    """(entity number of each row, each number's entity) of a column sorted by entity."""
    starts = entity.ne_missing(entity.shift(1))
    return np.cumsum(starts.to_numpy(), dtype=np.int64) - 1, entity.filter(starts)


def attribute_per_entity(code: np.ndarray, ends: np.ndarray, step: np.ndarray,
                         sal: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`attribute_in_time` kept apart per entity: (entity numbers, times, mean saliency),
    sorted by (entity, time); a window's saliency lands only on its own entity's times."""
    lags = np.arange(sal.shape[1] - 1, -1, -1)
    keys = np.round((ends[:, None] - lags[None, :] * step[:, None]).ravel(), 9)
    groups = np.repeat(code, sal.shape[1])
    by = np.lexsort((keys, groups))
    k, g = keys[by], groups[by]
    new = np.ones(len(by), dtype=bool)
    new[1:] = (k[1:] != k[:-1]) | (g[1:] != g[:-1])
    inverse = np.empty(len(by), dtype=np.int64)
    inverse[by] = np.cumsum(new) - 1
    typical = sal.mean(axis=0, keepdims=True)
    relative = sal / np.where(typical > 0, typical, 1.0)
    summed = np.bincount(inverse, weights=relative.ravel())
    return g[new], k[new], summed / np.bincount(inverse)


def moments_frame(order: str, entity: pl.Series, times: np.ndarray, score: np.ndarray,
                  source: str, top: int) -> pl.DataFrame:
    """`top_moments` with each moment's entity, as a frame: order, entity, source, score, rank."""
    keep = np.flatnonzero(np.isfinite(score))
    best = keep[np.argsort(-score[keep], kind="stable")[:top]]
    return pl.DataFrame([
        pl.Series(order, times[best].astype(np.float64)), entity.gather(best),
        pl.Series("source", [source] * len(best), dtype=pl.Utf8),
        pl.Series("score", score[best].astype(np.float64)),
        pl.Series("rank", np.arange(1, len(best) + 1), dtype=pl.Int64),
    ])


class LatentStep(Step):
    name = "latent"
    inputs = ["model", "feature_validation"]
    outputs = ["latent", "latent_timeline", "saliency_timeline", "saliency_lags", "key_moments"]
    config_model = LatentConfig

    def run(self, ctx):
        cfg = LatentConfig.model_validate(ctx.config.get(self.name, {}))
        stored = ctx.get("model")
        model_with(stored, "latent", self.name)  # says which capability is missing
        model = model_with(stored, "saliency", self.name)
        df = ctx.get("feature_validation")
        order, entity = cfg.order_column, cfg.entity_column
        if order not in df.columns or "step" not in df.columns:
            raise ValueError(f"latent: needs a window table with {order!r} and `step` columns "
                             f"(WindowStep's layout), got {df.columns[:6]}...")
        if entity is not None and entity not in df.columns:
            raise ValueError(f"latent: no entity column {entity!r} in the window table "
                             f"{df.columns[:6]}...; set window.entity_column too")
        if entity is None and df[order].n_unique() != df.height:
            raise ValueError(
                f"latent: {order!r} repeats, so this is a panel's window table (several "
                "entities per time): set `entity_column`, or speed and saliency would be "
                "computed across entities")
        df = df.sort(order) if entity is None else df.sort(entity, order)
        if cfg.max_rows is not None:
            df = df.head(cfg.max_rows)
        if df.height < 2:
            raise ValueError(f"latent: {df.height} window row(s); needs two or more")
        target = cfg.target or df.columns[-1]
        if target not in df.columns or target.startswith("feature_"):
            raise ValueError(f"latent: no target column {target!r}; set {self.name}.target")
        feats = [c for c in df.columns if c.startswith("feature_")]
        X = df.select(feats)

        h = np.asarray(model.latent(X, cfg.layer), dtype=np.float64)
        if h.ndim != 2 or len(h) != df.height:
            raise ValueError(f"latent returned shape {h.shape} for {df.height} rows")
        pred = np.asarray(model.predict(X), dtype=np.float64)
        signed = np.asarray(model.saliency(X, signed=True), dtype=np.float64)
        sal = np.asarray(model.saliency(X), dtype=np.float64)
        if sal.shape != signed.shape or sal.ndim != 2 or len(sal) != df.height:
            raise ValueError(f"saliency returned shape {sal.shape} for {df.height} rows")

        ends = df[order].cast(pl.Float64).to_numpy()
        step = df["step"].cast(pl.Float64).to_numpy()
        speed = np.full(df.height, np.nan)
        adjacent = np.isclose(np.diff(ends), step[1:])
        if entity is not None:  # the previous window must be the same entity's
            code, entities = entity_codes(df[entity])
            adjacent &= code[1:] == code[:-1]
        speed[1:][adjacent] = np.linalg.norm(np.diff(h, axis=0), axis=1)[adjacent]

        latent = df.drop(feats).hstack(pl.from_numpy(
            h.astype(np.float32), schema={f"e{i}": pl.Float32 for i in range(h.shape[1])}))
        pcs = principal_components(h, cfg.components)
        timeline = pl.DataFrame([
            df[order],
            *([df[entity]] if entity is not None else []),
            *(pl.Series(f"pc{i + 1}", pcs[:, i]) for i in range(cfg.components)),
            pl.Series("speed", speed).fill_nan(None),
            pl.Series("prediction", pred),
            df[target],
        ])
        if entity is None:
            times, summed = attribute_in_time(ends, step, sal)
            sal_timeline = pl.DataFrame({order: times, "saliency": summed})
        else:
            groups, times, summed = attribute_per_entity(code, ends, step, sal)
            sal_timeline = pl.DataFrame([pl.Series(order, times), entities.gather(groups),
                                         pl.Series("saliency", summed)])
        lags = sal.shape[1]
        sal_lags = pl.DataFrame({
            "feature": [f"t-{k}" for k in range(lags - 1, -1, -1)],
            "mean_abs": sal.mean(axis=0),
            "mean": signed.mean(axis=0),
        })
        if entity is None:
            moments = pl.DataFrame(
                top_moments(ends, robust_z(speed), "speed", cfg.top)
                + top_moments(times, robust_z(summed), "saliency", cfg.top),
                schema={"order": pl.Float64, "source": pl.Utf8, "score": pl.Float64, "rank": pl.Int64},
            ).rename({"order": order})
        else:
            moments = pl.concat([
                moments_frame(order, df[entity], ends, robust_z(speed), "speed", cfg.top),
                moments_frame(order, entities.gather(groups), times, robust_z(summed), "saliency",
                              cfg.top),
            ])

        ctx.log_meta("latent", {"rows": df.height, "hidden": h.shape[1], "layer": cfg.layer,
                                "lags": lags, "target": target,
                                **({"entity_column": entity, "entities": entities.len()}
                                   if entity is not None else {})})
        return StepResult(outputs={
            "latent": ctx.put(latent, "latent", kind=kinds.EMBEDDING),
            "latent_timeline": ctx.put(timeline, "latent_timeline", kind=kinds.SERIES),
            "saliency_timeline": ctx.put(sal_timeline, "saliency_timeline", kind=kinds.SERIES),
            "saliency_lags": ctx.put(sal_lags, "saliency_lags", kind=kinds.ATTRIBUTION),
            "key_moments": ctx.put(moments, "key_moments", kind=kinds.RECORDS),
        })
