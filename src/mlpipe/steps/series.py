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
depend on the previous block's tail (demo-series does). And if the target column is
itself a forward-looking label (a return over the next H steps, as Numerai's targets
are), add H: a group k-fold on `block` has no purge or embargo of its own, and without
that margin labels on either side of a block boundary overlap in time. The
last blocks (`validation_fraction` of them, at least one) are `feature_validation`.

Panels (work/0017): with `entity_column` set, the table holds one series per entity
(a stock, a sensor), unique on (entity, order). Rows are sorted by (entity, order),
every output carries the entity column directly after the order column, and no
filter or window reads another entity's rows. Gaps are real time: the step is the
smallest spacing within any entity (every spacing must be a whole multiple of it),
nothing is filled, a coefficient exists only where every sample its filter reads is
present at the exact lagged times (the warm-up restarts after a gap), and a window
only where its `seq_len` rows sit on consecutive steps and its entity has a row exactly
`horizon` steps after its end (the target; an absent date in between is read by
neither). Blocks, `stride` and `decimate` use one time grid for the whole panel, so
entities stay aligned and the validation blocks are the last ones for every entity:
blocks and stride are anchored at `origin` (None: the smallest order value of the
table), decimation at the smallest order value plus the warm-up (so a complete entity
that starts there keeps the rows it keeps alone). Lag columns keep a channel's dtype when it is
narrower than Float64 (Int8 stays Int8); a band is Float32 for a source that Float32
holds exactly (Float32, 8/16-bit integers), else Float64. Without `entity_column`,
everything above the panel section runs exactly as before.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
import polars as pl
from pydantic import Field

from mlpipe import kinds
from mlpipe.backends.sequence import lag_column, window_columns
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


# ------------------------------------------------------------------ panels

# a panel's lag columns keep these dtypes (narrower than Float64); others become Float64
NARROW = (pl.Int8, pl.Int16, pl.Int32, pl.UInt8, pl.UInt16, pl.UInt32, pl.Float32)
# a Haar band of one of these is Float32: Haar's fractions are powers of two, so the
# band is exact. Any other filter's are not: its bands are Float64.
EXACT_IN_FLOAT32 = (pl.Int8, pl.Int16, pl.UInt8, pl.UInt16, pl.Float32)


def lag_dtype(dtype: pl.DataType) -> pl.DataType:
    return dtype if dtype in NARROW else pl.Float64


def band_dtype(dtype: pl.DataType, wavelet: str = "haar") -> type:
    return np.float32 if wavelet == "haar" and dtype in EXACT_IN_FLOAT32 else np.float64


def panel_channels(df: pl.DataFrame, columns: list[str] | None, reserved: tuple[str, ...],
                   who: str) -> list[str]:
    """`channels_of` for a panel, without its float64 copy of every channel."""
    chosen = columns if columns is not None else [c for c in df.columns if c.startswith("feature_")]
    missing = [c for c in chosen if c not in df.columns]
    if missing:
        raise ValueError(f"{who}: columns {missing} are not in the series table")
    if not chosen:
        raise ValueError(f"{who}: no columns to transform (none named feature_*)")
    clash = [c for c in chosen if c in reserved]
    if clash:
        raise ValueError(f"{who}: {clash} is the order or entity column, not a channel")
    text = [c for c in chosen if not (df[c].dtype.is_numeric() or df[c].dtype == pl.Boolean)]
    if text:
        raise ValueError(f"{who}: columns {text} are not numeric")
    bad = [c for c in chosen if df[c].null_count()
           or (df[c].dtype.is_float() and not df[c].is_finite().all())]
    if bad:
        raise ValueError(f"{who}: null/NaN values in {bad}; fill them upstream")
    return chosen


class Panel(NamedTuple):
    """A panel sorted by (entity, order), and the per-row arrays its paths index by."""

    df: pl.DataFrame
    t: np.ndarray  # order values (float64)
    code: np.ndarray  # each row's entity number: 0, 1, ... in sorted order
    first: np.ndarray  # each entity's first row
    last: np.ndarray  # and its last
    step: float  # the smallest spacing within an entity
    grid: np.ndarray  # steps from the smallest order value (int64)
    run: np.ndarray  # rows on consecutive steps of the entity ending at this one (1: a run's first)
    gaps: int  # spacings within an entity longer than one step


def panel_rows(df: pl.DataFrame, order: str, entity: str, keep: list[str] | None, who: str,
               step: float | None = None) -> Panel:
    """Sort a panel by (entity, order) and find its runs of consecutive steps; `keep`
    names the columns to keep besides those two (None: all). `step` is the configured
    spacing; None infers the smallest spacing within an entity. Refuses a missing or
    null entity, an order that is not numeric and finite, repeated (entity, order)
    rows, a spacing that is not a whole multiple of the step, an entity off the shared
    grid, and an inferred step that most spacings are not (one dense entity would
    otherwise set it for all, and every other entity would silently yield nothing)."""
    for col, what in ((order, "order"), (entity, "entity")):
        if col not in df.columns:
            raise ValueError(f"{who}: no {what} column {col!r} in {df.columns}")
    if entity == order:
        raise ValueError(f"{who}: entity_column and order_column are both {order!r}")
    if not df[order].dtype.is_numeric():
        raise ValueError(f"{who}: order column {order!r} is {df[order].dtype}, not numeric: a "
                         "panel's gaps are counted in steps of the order column")
    if df[entity].null_count():
        raise ValueError(f"{who}: entity column {entity!r} has {df[entity].null_count()} null "
                         "value(s); every row needs its entity")
    if df[order].null_count() or (df[order].dtype.is_float() and not df[order].is_finite().all()):
        raise ValueError(f"{who}: order column {order!r} has null, NaN or infinite values")
    if keep is not None:
        df = df.select(list(dict.fromkeys([entity, order, *keep])))
    df = df.sort(entity, order)
    ent = df[entity]
    starts = ent.ne_missing(ent.shift(1)).to_numpy()  # an entity's first row
    n = len(starts)
    idx = np.int32 if n < 2**31 else np.int64
    code = np.cumsum(starts, dtype=idx) - 1
    first = np.flatnonzero(starts)
    last = np.append(first[1:], n) - 1
    t = df[order].cast(pl.Float64).to_numpy()
    within = ~starts[1:]  # row i + 1 continues row i's entity
    d = np.diff(t)
    repeats = np.flatnonzero(within & (d == 0))
    if len(repeats):
        r = int(repeats[0]) + 1
        raise ValueError(f"{who}: rows are not unique on ({entity!r}, {order!r}): {len(repeats)} "
                         f"repeat(s), e.g. {entity}={ent[r]!r} at {order}={df[order][r]!r}")
    spacing = d[within]
    if len(spacing) == 0:
        raise ValueError(f"{who}: no entity has two or more rows; a series needs two or more")
    inferred = step is None
    step = float(spacing.min()) if inferred else float(step)
    where = np.flatnonzero(within)  # spacing k lies between rows where[k] and where[k] + 1
    off = np.abs(spacing - np.rint(spacing / step) * step) > 1e-9 * np.maximum(spacing, step)
    off |= spacing < step * (1 - 1e-9)
    if off.any():
        r = int(where[np.flatnonzero(off)[0]]) + 1
        raise ValueError(
            f"{who}: order column {order!r} has {int(off.sum())} spacing(s) that are not whole "
            f"multiples of the step {step} ("
            + ("the smallest spacing within an entity" if inferred else f"{who}.step")
            + f"), e.g. {spacing[off][0]} before {entity}={ent[r]!r} at {order}={df[order][r]!r}; "
            "resample it upstream or drop those rows")
    one_step = np.abs(spacing - step) <= 1e-9 * step
    if inferred and one_step.sum() * 2 < len(spacing):
        r = int(where[np.flatnonzero(one_step)[0]]) + 1
        raise ValueError(
            f"{who}: the smallest spacing within an entity is {step} ({entity}={ent[r]!r} at "
            f"{order}={df[order][r]!r}), but only {int(one_step.sum())} of {len(spacing)} spacings "
            f"equal it. If that is the panel's real step, set `{who}.step: {step}`; if the panel "
            "is coarser (weekly, with one stray pair of close rows), set its step explicitly "
            "and the stray rows will be named")
    del d, spacing, off, one_step, where
    t0 = float(t.min())
    grid = np.rint((t - t0) / step).astype(np.int64)
    # every entity sits on one grid: an entity half a step off would round onto its
    # neighbours' steps and be given targets at the wrong horizon
    stray = np.abs((t - t0) / step - grid) > 1e-6
    if stray.any():
        r = int(np.flatnonzero(stray)[0])
        raise ValueError(
            f"{who}: {int(stray.sum())} row(s) of {len(np.unique(code[stray]))} entit(ies) are off the "
            f"panel's grid (multiples of {step} from {order}={t0}), e.g. {entity}={ent[r]!r} at "
            f"{order}={df[order][r]!r}; align every entity to one grid upstream")
    del stray
    consecutive = within & (np.diff(grid) == 1)
    gaps = int(within.sum() - consecutive.sum())
    run_start = np.flatnonzero(np.concatenate(([True], ~consecutive))).astype(idx)
    run = np.arange(n, dtype=idx) - np.repeat(run_start, np.diff(np.append(run_start, n)))
    run += 1
    return Panel(df, t, code, first, last, step, grid, run, gaps)


# ------------------------------------------------------------------ wavelet


class WaveletConfig(StrictConfig):
    order_column: str = "t"
    columns: list[str] | None = None  # None: every feature_* column
    wavelet: str = "haar"  # any other name reads its filter from PyWavelets
    decimate: bool = True  # keep every 2^j-th row of band j
    # a panel: one series per value of this column (None: the table is one series)
    entity_column: str | None = None
    # a panel's spacing in order units (7 for weekly dates counted in days). None: the
    # smallest spacing within an entity, refused when most spacings are larger.
    step: float | None = Field(None, gt=0)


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
        if cfg.entity_column is not None:
            return self._panel(ctx, cfg)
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

    def _panel(self, ctx, cfg: WaveletConfig) -> StepResult:
        """One bank per entity (module docstring, Panels), run as one pass per channel
        over the sorted table. A row keeps its coefficients only when its run of
        consecutive steps covers everything the filter reads (`start` steps back), so
        the rows of another entity or across a gap, read where the pass crosses one, only
        ever reach rows that are dropped."""
        order, entity = cfg.order_column, cfg.entity_column
        source = ctx.get("series_table")
        cols = panel_channels(source, cfg.columns, (order, entity), self.name)
        p = panel_rows(source, order, entity, None, self.name, cfg.step)
        layout = [order, entity, *(c for c in source.columns if c not in (order, entity))]
        dtypes = {c: band_dtype(source[c].dtype, cfg.wavelet) for c in cols}
        del source
        start = valid_start(self.levels, len(lowpass(cfg.wavelet)))
        valid = np.flatnonzero(p.run > start)  # the whole look-back is present
        if len(valid) < 2:
            raise ValueError(f"wavelet: {len(valid)} of {p.df.height} rows follow the {start} "
                             f"consecutive steps the {self.levels}-level warm-up reads")
        names = [*(f"d{j}" for j in range(1, self.levels + 1)), f"a{self.levels}"]
        kept = {}  # rows each band keeps: decimation on the panel's one grid
        for j, name in enumerate(names):
            every = 2 ** min(j + 1, self.levels) if cfg.decimate else 1
            kept[name] = valid if every == 1 else valid[(p.grid[valid] - start) % every == 0]

        code = p.code[valid]
        count = np.maximum(np.bincount(code), 1)
        variance = np.zeros((len(names), len(cols)))  # within each entity, pooled
        values: dict[str, dict[str, np.ndarray]] = {name: {} for name in names}
        for i, c in enumerate(cols):
            details, approx, _ = atrous(p.df[c].cast(pl.Float64).to_numpy(), self.levels, cfg.wavelet)
            for j, (name, band) in enumerate(zip(names, [*details, approx], strict=True)):
                v = band[valid]
                variance[j, i] = np.mean((v - (np.bincount(code, weights=v) / count)[code]) ** 2)
                values[name][c] = band[kept[name]].astype(dtypes[c], copy=False)
            del details, approx, band, v

        carried = p.df.select([c for c in p.df.columns if c not in cols])
        outs, rows = {}, {}
        for name in names:
            table = carried[kept[name]].with_columns(
                pl.Series(c, values[name].pop(c)) for c in cols).select(layout)
            rows[name] = table.height
            outs[f"band_{name}"] = ctx.put(table, f"band_{name}", kind=kinds.SERIES)
            del table

        total = variance.sum(axis=0)
        share = variance / np.where(total > 0, total, 1.0)
        energy = pl.DataFrame({"band": names, **{c: share[:, i] for i, c in enumerate(cols)}})
        outs["wavelet_energy"] = ctx.put(energy, "wavelet_energy", kind=kinds.MATRIX)
        since = p.grid - p.grid[p.first[p.code]]  # steps since the entity's first row
        warmup = int((since < start).sum())
        ctx.log_meta("wavelet", {
            "wavelet": cfg.wavelet, "levels": self.levels, "columns": cols, "trimmed_rows": start,
            "decimate": cfg.decimate, "rows": rows, "entity_column": entity, "step": p.step,
            "entities": len(p.first), "entities_with_rows": int((np.bincount(code) > 0).sum()),
            "gaps": p.gaps, "warmup_dropped_rows": warmup,
            # rows an entity with no absent dates would have kept
            "gap_dropped_rows": int(p.df.height - len(valid) - warmup)})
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
    # a panel: one series per value of this column (None: the table is one series);
    # `origin` None is then the smallest order value of the whole table
    entity_column: str | None = None
    # a panel's spacing in order units (7 for weekly dates counted in days). None: the
    # smallest spacing within an entity, refused when most spacings are larger.
    step: float | None = Field(None, gt=0)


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


def panel_window_rows(p: Panel, cfg: WindowConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """(window end rows, their target rows, their block ids, windows a gap removed) of a
    panel: the rules of `window_rows` within each entity, on one time grid. A window's
    `seq_len` rows sit on consecutive steps of its entity and its target row is that
    entity's row exactly `horizon` steps after the end (an absent date in between is
    read by neither). "A gap removed" counts the rows that would end a window if their
    entity had no absent dates."""
    t, step, n = p.t, p.step, len(p.t)
    first, h = cfg.seq_len - 1, cfg.horizon
    origin = float(t.min()) if cfg.origin is None else cfg.origin
    eps = 1e-9 * step

    def block_of(x: np.ndarray) -> np.ndarray:
        return np.floor((x - origin) / cfg.block_size + 1e-9).astype(np.int64)

    block = block_of(t)
    timely = t - (origin + block * cfg.block_size) >= cfg.warmup - eps  # past the block's warm-up
    timely &= np.rint((t - origin) / step).astype(np.int64) % cfg.stride == 0
    ends = np.flatnonzero(timely & (p.run >= cfg.seq_len))  # seq_len consecutive rows end here
    # the target: the row keyed (entity, end's step + h); the keys ascend in the sorted
    # panel and an entity's keys + h never reach the next entity's
    span = int(p.grid.max()) + h + 1
    if span * len(p.first) >= 2**62:
        raise ValueError(f"window: {len(p.first)} entities x {span} steps overflows the row key; "
                         "the step is too fine for the order column's range (set window.step)")
    key = p.code.astype(np.int64) * span + p.grid
    want = key[ends] + h
    targets = np.minimum(np.searchsorted(key, want), n - 1)
    found = key[targets] == want
    del key, want
    ends, targets = ends[found], targets[found]
    inside = (block[ends - first] == block[ends]) & (block[targets] == block[ends])
    ends, targets = ends[inside], targets[inside]

    whole = timely & (p.grid - p.grid[p.first[p.code]] >= first)
    whole &= p.grid[p.last[p.code]] - p.grid >= h
    whole &= (block_of(t - first * step) == block) & (block_of(t + h * step) == block)
    whole[ends] = False
    return ends, targets, block[ends], int(whole.sum())


class WindowStep(Step):
    name = "window"
    inputs = ["series_table"]
    outputs = ["feature_table", "feature_validation"]
    config_model = WindowConfig

    def run(self, ctx):
        cfg = WindowConfig.model_validate(ctx.config.get(self.name, {}))
        if cfg.entity_column is not None:
            return self._panel(ctx, cfg)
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

    def _panel(self, ctx, cfg: WindowConfig) -> StepResult:
        """Windows within each entity (module docstring, Panels). Each output column is
        gathered straight from its channel at the window ends, in the channel's own
        narrow dtype: no rows x seq_len x channels block is built, and the train and
        validation tables are built (and stored) one after the other."""
        order, entity = cfg.order_column, cfg.entity_column
        source = ctx.get("series_table")
        cols = panel_channels(source, cfg.columns, (order, entity), self.name)
        missing = [c for c in [cfg.target, *cfg.carry] if c not in source.columns]
        if missing:
            raise ValueError(f"window: columns {missing} are not in the series table")
        if cfg.target in cols:
            raise ValueError(f"window: target {cfg.target!r} is also a window channel")
        clash = [c for c in [cfg.target, *cfg.carry] if c in (order, entity)]
        if clash:
            raise ValueError(f"window: {clash} is the order or entity column, which every "
                             "window row carries already")
        dtypes = {c: lag_dtype(source[c].dtype) for c in cols}
        p = panel_rows(source, order, entity, [*cols, *cfg.carry, cfg.target], self.name, cfg.step)
        del source
        ends, targets, blocks, gap_dropped = panel_window_rows(p, cfg)
        if len(ends) == 0:
            raise ValueError(f"window: no window of {cfg.seq_len} rows (+{cfg.horizon} horizon) "
                             f"on consecutive steps of one entity fits a block of {cfg.block_size} "
                             f"after a warm-up of {cfg.warmup}")
        unique = np.unique(blocks)
        n_val = math.ceil(cfg.validation_fraction * len(unique)) if cfg.validation_fraction else 0
        if len(unique) - n_val < 1:
            raise ValueError(f"window: {len(unique)} block(s) leave none to train on after "
                             f"validation_fraction={cfg.validation_fraction}")
        is_val = np.isin(blocks, unique[len(unique) - n_val:])
        channel = {c: p.df[c].cast(dtypes[c]).to_numpy() for c in cols}

        def table(sel: np.ndarray, target: np.ndarray, block: np.ndarray) -> pl.DataFrame:
            out = [p.df[order].gather(sel), p.df[entity].gather(sel),
                   pl.Series("block", block, dtype=pl.Int64),
                   pl.Series("step", np.full(len(sel), p.step))]
            for k in range(cfg.seq_len - 1, -1, -1):  # window_columns' order: oldest first
                at = sel - k
                out += [pl.Series(lag_column(c, k), channel[c][at]) for c in cols]
            out += [p.df[c].gather(sel) for c in cfg.carry]
            out.append(pl.Series(cfg.target, p.df[cfg.target].gather(target)))
            return pl.DataFrame(out)

        outs, rows = {}, {}
        for key, part in (("feature_table", ~is_val), ("feature_validation", is_val)):
            frame = table(ends[part], targets[part], blocks[part])
            rows[key] = frame.height
            outs[key] = ctx.put(frame, key, kind=kinds.TABLE)
            del frame
        ctx.log_meta("window", {
            "channels": cols, "seq_len": cfg.seq_len, "step": p.step, "rows": rows["feature_table"],
            "validation_rows": rows["feature_validation"], "blocks": len(unique),
            "validation_blocks": n_val, "entity_column": entity, "entities": len(p.first),
            "entities_with_windows": len(np.unique(p.code[ends])), "gaps": p.gaps,
            "gap_dropped_windows": gap_dropped})
        return StepResult(outputs=outs)
