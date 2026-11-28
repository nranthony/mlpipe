"""Wavelet bands -> a minGRU per band -> the model's latent space (work/0016): the
builtin `demo-series`, and the acceptance vehicle for the series steps.

A synthetic multichannel series: a slow and a fast hidden driver, observed
channels that mix both with noise, a target to forecast one step ahead, and a few
injected events (a sharp, decaying transient in every channel and in the target) at
times recorded in the `event` column, the ground truth for the latent view.

    make -> wavelet (Haar, 3 levels, causal)
    per arm in pipeline.bands (raw, d1, d2, d3, a3):
        window_<arm> -> cvplan_<arm> (blocks) -> train_<arm> (mingru)
                     -> score_<arm> -> latent_<arm>
    with two or more arms on undecimated bands: blend -> score_blend

The default bands are undecimated and every arm's windows end at the same times
(`window_*.origin` and `warmup` align them past the wavelet's warm-up), so all
scores share one plan_hash and rows_hash: `mlpipe compare --runs <run>` says
"comparable". With `--set wavelet.decimate=true` each band keeps its own
resolution, the arms score different rows, the verdict is "not comparable" (the
correct answer), and no blend is built (it would refuse rows that differ).

    mlpipe run --pipeline demo-series
    mlpipe run --pipeline demo-series --set 'pipeline.bands=["raw","d2"]'
    mlpipe run --pipeline demo-series --set wavelet.decimate=true

Small and CPU-only on purpose: tests run it end to end.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl
from pydantic import Field

from mlpipe.compose import branch
from mlpipe.core.config import StrictConfig
from mlpipe.core.interfaces import Step, StepResult
from mlpipe.steps.blend import BlendStep
from mlpipe.steps.groupcv import GroupKFoldStep
from mlpipe.steps.latent import LatentStep
from mlpipe.steps.score import ScoreStep
from mlpipe.steps.series import WaveletConfig, WaveletStep, WindowStep
from mlpipe.steps.train import TrainStep

LEVELS = 3
BANDS = ("raw", *(f"d{j}" for j in range(1, LEVELS + 1)), f"a{LEVELS}")
EVENTS = [180, 430, 610, 870, 1090, 1260, 1380, 1520]  # three in the validation blocks


class PipelineConfig(StrictConfig):
    """The top-level `pipeline` dict (ADR-0011): which arms to build."""

    bands: list[str] = Field(default_factory=lambda: ["raw", "d1", f"a{LEVELS}"])


PIPELINE_CONFIG = PipelineConfig


class MakeConfig(StrictConfig):
    seed: int = 0
    rows: int = Field(1600, ge=100)
    channels: int = Field(4, ge=1)
    noise: float = Field(0.3, ge=0)
    events: list[int] = Field(default_factory=lambda: list(EVENTS))
    event_size: float = 4.0
    event_decay: float = Field(3.0, gt=0)  # rows for the transient to fall by 1/e


def make_series(cfg: MakeConfig) -> pl.DataFrame:
    rng = np.random.default_rng(cfg.seed)
    t = np.arange(cfg.rows)
    slow = np.sin(2 * np.pi * t / 160) + 0.5 * np.sin(2 * np.pi * t / 370 + 1.0)
    fast = np.sin(2 * np.pi * t / 7) * (1 + 0.3 * np.sin(2 * np.pi * t / 90))
    transient = np.zeros(cfg.rows)
    event = np.zeros(cfg.rows, dtype=np.int8)
    for tau in cfg.events:
        if not 0 <= tau < cfg.rows:
            raise ValueError(f"make: event at {tau} is outside 0..{cfg.rows - 1}")
        event[tau] = 1
        after = t >= tau
        transient[after] += cfg.event_size * np.exp(-(t[after] - tau) / cfg.event_decay)
    slow_w = rng.uniform(0.5, 1.5, size=cfg.channels)
    fast_w = rng.uniform(-1.0, 1.0, size=cfg.channels)
    columns: dict[str, Any] = {"t": t}
    for c in range(cfg.channels):
        columns[f"feature_x{c}"] = (slow_w[c] * slow + fast_w[c] * fast + transient
                                    + rng.normal(scale=cfg.noise, size=cfg.rows))
    columns["event"] = event
    columns["y"] = slow + 0.5 * fast + transient + rng.normal(scale=0.1, size=cfg.rows)
    return pl.DataFrame(columns)


class MakeSeries(Step):
    name = "make"
    inputs: list[str] = []
    outputs = ["series_table"]
    config_model = MakeConfig

    def run(self, ctx):
        cfg = MakeConfig.model_validate(ctx.config.get(self.name, {}))
        df = make_series(cfg)
        ctx.log_meta("events", cfg.events)
        return StepResult(outputs={"series_table": ctx.put(df, "series_table")})


def _window() -> dict[str, Any]:  # a fresh dict per arm: no shared (aliased) subtree
    return {
        "order_column": "t", "target": "y", "horizon": 1, "seq_len": 16,
        # blocks of 200 rows anchored at t=0; the first window of a block ends 24
        # rows in, past the Haar warm-up (7 rows) plus a window (15): arms align
        "block_size": 200.0, "origin": 0.0, "warmup": 24.0,
        "validation_fraction": 0.2, "carry": ["event"],
    }


def _train() -> dict[str, Any]:
    return {
        "model": {"kind": "mingru", "params": {
            "hidden": 16, "layers": 2, "epochs": 20, "batch_size": 256, "lr": 1e-2,
            "seed": 0, "device": "cpu", "threads": 1}},
        "target": "y",
    }


DEFAULT_CONFIG: dict[str, Any] = {
    "pipeline": PipelineConfig().model_dump(),
    "make": MakeConfig().model_dump(),
    "wavelet": {"order_column": "t", "wavelet": "haar", "decimate": False},
    **{k: v for band in BANDS for k, v in {
        f"window_{band}": _window(),
        f"cvplan_{band}": {"n_folds": 3, "group_column": "block", "id_column": "t"},
        f"train_{band}": _train(),
        f"score_{band}": {"task": "regression"},
        f"latent_{band}": {"order_column": "t", "target": "y", "components": 3, "top": 10},
    }.items()},
    "blend": {"weights": None},
    "score_blend": {"task": "regression"},
}


def bands(config: dict) -> list[str]:
    chosen = PipelineConfig.model_validate(config.get("pipeline") or {}).bands
    unknown = [b for b in chosen if b not in BANDS]
    if not chosen or unknown or len(set(chosen)) != len(chosen):
        raise ValueError(f"pipeline.bands must be distinct names from {list(BANDS)}, got {chosen}")
    return chosen


def _arm(band: str) -> list[Step]:
    window = WindowStep() if band == "raw" else WindowStep().bound(keys={"series_table": f"band_{band}"})
    return branch([
        window,
        GroupKFoldStep(),
        TrainStep(),
        ScoreStep().bound(keys={"predictions": "oof_preds"}),
        LatentStep(),
    ], band)


def build_steps(config: dict) -> list[Step]:
    labels = bands(config)
    steps: list[Step] = [MakeSeries()]
    if any(b != "raw" for b in labels):
        steps.append(WaveletStep(levels=LEVELS))
    for label in labels:
        steps += _arm(label)
    decimated = WaveletConfig.model_validate(config.get("wavelet") or {}).decimate
    if len(labels) > 1 and not (decimated and any(b != "raw" for b in labels)):
        steps += [
            BlendStep(sources=[f"oof_preds_{label}" for label in labels]),
            # every arm's plan is built over the same blocks and rows (that is what
            # makes them comparable), so the blend is scored on the first arm's
            ScoreStep().bound(name="score_blend",
                              keys={"predictions": "blend_preds", "fold_plan": f"fold_plan_{labels[0]}",
                                    "score_report": "score_report_blend"}),
        ]
    return steps
