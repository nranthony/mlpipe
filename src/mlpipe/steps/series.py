"""Series steps (work/0016): a causal wavelet filter bank and the window table a
sequence model trains on.

WaveletStep splits each `feature_*` channel of an ordered series into bands with a
trailing (a trous, undecimated) filter bank:

    a_0 = x,   a_j[t] = sum_m h[m] * a_{j-1}[t - m * 2^(j-1)],   d_j = a_{j-1} - a_j

for j = 1..L. Every coefficient at time t reads samples <= t only, so a forecasting
target cannot leak into a band through padding or a centred filter. The bands sum
back to the signal exactly: x = a_L + d_1 + ... + d_L. `h` is the wavelet's
decomposition low-pass filter normalised to sum 1 (Haar: [1/2, 1/2], built in);
the detail is the difference of successive approximations, which for Haar is the
Haar high-pass and for any other filter keeps the sum-back property. Other wavelets
read `dec_lo` from PyWavelets, imported only when asked for.

The first (len(h) - 1) * (2^L - 1) rows have no complete history; every band is
trimmed to that common start, so undecimated bands hold identical rows (and so do
the window tables built from them). `decimate` keeps every 2^j-th row of band j
(2^L for the approximation), the band's own resolution: the bands then hold
different rows, and scores built on them are not comparable (that is correct).

WindowStep turns an ordered series into one row per window (`backends/sequence.py`
names the lag columns). Windows never straddle a block (`block_size`, in units of
the order column), and neither does the target row, so GroupKFoldStep on `block`
keeps every train window's rows and targets away from its validation fold. That
holds for the rows WindowStep reads; if the series was filtered upstream, each value
already looks back further (a wavelet band: `valid_start` rows), so set `warmup` to
at least that look-back plus (seq_len - 1) steps or the first windows of a block
depend on the previous block's tail (demo-series does). The
last blocks (`validation_fraction` of them, at least one) are `feature_validation`.
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl
from pydantic import Field

from mlpipe import kinds
from mlpipe.backends.sequence import window_columns
from mlpipe.core.config import StrictConfig
from mlpipe.core.interfaces import Step, StepResult

EXTRA = "mlpipe[wavelet]"  # PyWavelets, proposed in ADR-0014


def lowpass(wavelet: str) -> np.ndarray:
    """The decomposition low-pass filter, normalised to sum 1, in convolution order
    (h[0] weighs the current sample, h[m] the sample m dilated steps back)."""
    if wavelet == "haar":
        return np.array([0.5, 0.5])
    try:
        import pywt
    except ImportError:
        raise ImportError(f"wavelet {wavelet!r} reads its filter from PyWavelets, which is not "
                          f"installed: install the `{EXTRA}` extra (ADR-0014), or use "
                          "wavelet='haar' (built in)") from None
    try:
        h = np.asarray(pywt.Wavelet(wavelet).dec_lo, dtype=np.float64)
    except ValueError as exc:
        raise ValueError(f"unknown wavelet {wavelet!r}: {exc}") from None
    if abs(h.sum()) < 1e-12:
        raise ValueError(f"wavelet {wavelet!r}: its low-pass filter sums to zero")
    h = h / h.sum()
    # Either orientation is the same low-pass magnitude response; as a trailing filter
    # the one with its weight on the most recent samples lags the signal least (db4 as
    # published puts its weight 5-6 samples back, and that lag doubles per level).
    lag = np.arange(len(h))
    return h if (h**2 * lag).sum() <= (h[::-1] ** 2 * lag).sum() else h[::-1].copy()


def valid_start(levels: int, filter_len: int) -> int:
    """Rows without a complete history at the coarsest level."""
    return (filter_len - 1) * (2**levels - 1)


def atrous(x: np.ndarray, levels: int, wavelet: str = "haar") -> tuple[list[np.ndarray], np.ndarray, int]:
    """(details d_1..d_L, approximation a_L, valid start) of x (rows x channels or
    rows). Causal; rows before the valid start are NaN."""
    if levels < 1:
        raise ValueError(f"levels must be >= 1, got {levels}")
    h = lowpass(wavelet)
    approx = np.asarray(x, dtype=np.float64)
    details = []
    for j in range(1, levels + 1):
        d = 2 ** (j - 1)
        nxt = h[0] * approx
        for m in range(1, len(h)):
            shifted = np.full_like(approx, np.nan)
            if m * d < len(approx):
                shifted[m * d:] = approx[: len(approx) - m * d]
            nxt = nxt + h[m] * shifted
        details.append(approx - nxt)
        approx = nxt
    return details, approx, valid_start(levels, len(h))


def ordered(df: pl.DataFrame, order: str, step: str) -> pl.DataFrame:
    if order not in df.columns:
        raise ValueError(f"{step}: no order column {order!r} in {df.columns}")
    df = df.sort(order)
    if df[order].n_unique() != df.height:
        raise ValueError(f"{step}: order column {order!r} has repeated values")
    return df


def channels_of(df: pl.DataFrame, columns: list[str] | None, step: str) -> list[str]:
    chosen = columns if columns is not None else [c for c in df.columns if c.startswith("feature_")]
    missing = [c for c in chosen if c not in df.columns]
    if missing:
        raise ValueError(f"{step}: columns {missing} are not in the series table")
    if not chosen:
        raise ValueError(f"{step}: no columns to transform (none named feature_*)")
    m = df.select(chosen).cast(pl.Float64).to_numpy()
    bad = [c for c, ok in zip(chosen, np.isfinite(m).all(axis=0), strict=True) if not ok]
    if bad:
        raise ValueError(f"{step}: null/NaN values in {bad}; fill them upstream")
    return chosen


# ------------------------------------------------------------------ wavelet


class WaveletConfig(StrictConfig):
    order_column: str = "t"
    columns: list[str] | None = None  # None: every feature_* column
    wavelet: str = "haar"  # any other name reads its filter from PyWavelets
    decimate: bool = True  # keep every 2^j-th row of band j


class WaveletStep(Step):
    name = "wavelet"
    inputs = ["series_table"]
    outputs: list[str] = []
    config_model = WaveletConfig

    def __init__(self, levels: int = 3) -> None:
        if levels < 1:
            raise ValueError(f"WaveletStep needs levels >= 1, got {levels}")
        self.levels = levels
        self.outputs = [*(f"band_d{j}" for j in range(1, levels + 1)), f"band_a{levels}",
                        "wavelet_energy"]

    def run(self, ctx):
        cfg = WaveletConfig.model_validate(ctx.config.get(self.name, {}))
        df = ordered(ctx.get("series_table"), cfg.order_column, self.name)
        cols = channels_of(df, cfg.columns, self.name)
        if not df[cfg.order_column].dtype.is_numeric():
            raise ValueError(f"wavelet: order column {cfg.order_column!r} is "
                             f"{df[cfg.order_column].dtype}, not numeric: the filter needs rows in "
                             "time order on a regular grid")
        # the filter treats successive rows as one step apart: a gap would be read as none
        regular_step(df[cfg.order_column].cast(pl.Float64).to_numpy(), cfg.order_column, self.name)
        details, approx, start = atrous(df.select(cols).cast(pl.Float64).to_numpy(), self.levels,
                                        cfg.wavelet)
        if df.height - start < 2:
            raise ValueError(f"wavelet: {df.height} rows leave {df.height - start} after the "
                             f"{start}-row warm-up of {self.levels} levels")
        names = [*(f"d{j}" for j in range(1, self.levels + 1)), f"a{self.levels}"]
        bands = [*details, approx]
        layout = [cfg.order_column, *(c for c in df.columns if c != cfg.order_column)]
        trimmed = df[start:]
        outs, rows = {}, {}
        for j, (name, band) in enumerate(zip(names, bands, strict=True)):
            table = trimmed.with_columns(
                pl.Series(c, band[start:, i]) for i, c in enumerate(cols)).select(layout)
            if cfg.decimate:
                every = 2 ** min(j + 1, self.levels)
                table = table.gather_every(every)
            rows[name] = table.height
            outs[f"band_{name}"] = ctx.put(table, f"band_{name}", kind=kinds.SERIES)

        variance = np.array([b[start:].var(axis=0) for b in bands])  # bands x channels
        total = variance.sum(axis=0)
        share = variance / np.where(total > 0, total, 1.0)
        energy = pl.DataFrame({"band": names, **{c: share[:, i] for i, c in enumerate(cols)}})
        outs["wavelet_energy"] = ctx.put(energy, "wavelet_energy", kind=kinds.MATRIX)
        ctx.log_meta("wavelet", {"wavelet": cfg.wavelet, "levels": self.levels, "columns": cols,
                                 "trimmed_rows": start, "decimate": cfg.decimate, "rows": rows})
        return StepResult(outputs=outs)


# ------------------------------------------------------------------ windows


class WindowConfig(StrictConfig):
    order_column: str = "t"
    columns: list[str] | None = None  # None: every feature_* column
    target: str = "target"
    horizon: int = Field(1, ge=0)  # the target is read `horizon` rows after the window's end
    seq_len: int = Field(16, ge=1)
    stride: int = Field(1, ge=1)  # keep window ends on every stride-th point of the grid
    # in units of the order column, anchored at `origin` (None: the first order value)
    block_size: float = Field(200.0, gt=0)
    origin: float | None = None
    # the first window of a block ends at least `warmup` order units after the block's
    # start: arms of different seq_len or warm-up trimming end their windows alike
    warmup: float = Field(0.0, ge=0)
    validation_fraction: float = Field(0.2, ge=0, lt=1)  # of the blocks, the last ones
    carry: list[str] = []  # columns copied from each window's end row (labels, events)


def regular_step(t: np.ndarray, order: str, who: str = "window") -> float:
    if len(t) < 2:
        raise ValueError(f"{who}: a series needs two or more rows")
    diffs = np.diff(t)
    step = float(diffs[0])
    if step <= 0 or not np.allclose(diffs, step, rtol=1e-9, atol=1e-9 * abs(step)):
        raise ValueError(f"{who}: order column {order!r} is not a regular grid "
                         f"(spacings {np.unique(diffs)[:5]}); resample it upstream")
    return step


def window_rows(t: np.ndarray, cfg: WindowConfig) -> tuple[np.ndarray, np.ndarray, float]:
    """(window end row indices, their block ids, step) of a series ordered by `t`."""
    step = regular_step(t, cfg.order_column)
    origin = float(t[0]) if cfg.origin is None else cfg.origin
    eps = 1e-9 * step
    block = np.floor((t - origin) / cfg.block_size + 1e-9).astype(np.int64)
    block_start = origin + block * cfg.block_size
    grid = np.rint((t - origin) / step).astype(np.int64)
    n, first, h = len(t), cfg.seq_len - 1, cfg.horizon
    i = np.arange(n)
    ok = (i - first >= 0) & (i + h < n)
    i_ok = i[ok]
    ok[i_ok] = (block[i_ok - first] == block[i_ok]) & (block[i_ok + h] == block[i_ok])
    ok &= t - block_start >= cfg.warmup - eps
    ok &= grid % cfg.stride == 0
    ends = np.flatnonzero(ok)
    return ends, block[ends], step


class WindowStep(Step):
    name = "window"
    inputs = ["series_table"]
    outputs = ["feature_table", "feature_validation"]
    config_model = WindowConfig

    def run(self, ctx):
        cfg = WindowConfig.model_validate(ctx.config.get(self.name, {}))
        df = ordered(ctx.get("series_table"), cfg.order_column, self.name)
        cols = channels_of(df, cfg.columns, self.name)
        missing = [c for c in [cfg.target, *cfg.carry] if c not in df.columns]
        if missing:
            raise ValueError(f"window: columns {missing} are not in the series table")
        if cfg.target in cols:
            raise ValueError(f"window: target {cfg.target!r} is also a window channel")
        t = df[cfg.order_column].cast(pl.Float64).to_numpy()
        ends, blocks, step = window_rows(t, cfg)
        if len(ends) == 0:
            raise ValueError(f"window: no window of {cfg.seq_len} rows (+{cfg.horizon} horizon) "
                             f"fits a block of {cfg.block_size} after a warm-up of {cfg.warmup}")

        values = df.select(cols).cast(pl.Float64).to_numpy()
        idx = ends[:, None] - np.arange(cfg.seq_len - 1, -1, -1)[None, :]  # oldest first
        lagged = values[idx].reshape(len(ends), cfg.seq_len * len(cols))
        names = window_columns(cols, cfg.seq_len)
        table = pl.DataFrame([
            df[cfg.order_column].gather(ends),
            pl.Series("block", blocks, dtype=pl.Int64),
            pl.Series("step", np.full(len(ends), step)),
            *(pl.Series(c, lagged[:, k]) for k, c in enumerate(names)),
            *(df[c].gather(ends) for c in cfg.carry),
            pl.Series(cfg.target, df[cfg.target].gather(ends + cfg.horizon)),
        ])

        unique = np.unique(blocks)
        n_val = math.ceil(cfg.validation_fraction * len(unique)) if cfg.validation_fraction else 0
        if len(unique) - n_val < 1:
            raise ValueError(f"window: {len(unique)} block(s) leave none to train on after "
                             f"validation_fraction={cfg.validation_fraction}")
        is_val = np.isin(blocks, unique[len(unique) - n_val:])
        train, validation = table.filter(pl.Series(~is_val)), table.filter(pl.Series(is_val))
        ctx.log_meta("window", {"channels": cols, "seq_len": cfg.seq_len, "step": step,
                                "rows": train.height, "validation_rows": validation.height,
                                "blocks": len(unique), "validation_blocks": n_val})
        return StepResult(outputs={
            "feature_table": ctx.put(train, "feature_table", kind=kinds.TABLE),
            "feature_validation": ctx.put(validation, "feature_validation", kind=kinds.TABLE),
        })
