"""Sequences carried as rows (work/0016): one window per row, its lags as columns.

The ModelBackend port is row-tabular (`fit(X: DataFrame, ...)`), so a sequence
model reads its windows from lag columns named `<channel>__t-<k>`: the value of
`<channel>` k steps before the window's end. A window table's feature columns are
time-major, oldest first:

    for k = seq_len-1 ... 0:  for each channel:  lag_column(channel, k)

`layout` recovers (channels, seq_len) from the column names and refuses anything
else, so a sequence backend cannot silently read a scrambled or partial grid.
No torch here: steps (steps/series.py) and backends both use it.
"""

from __future__ import annotations

import re

import numpy as np
import polars as pl

LAG = re.compile(r"^(?P<channel>.+)__t-(?P<k>\d+)$")


def lag_column(name: str, k: int) -> str:
    """The column holding `name` k steps before the window's end (k = 0: the end)."""
    if k < 0:
        raise ValueError(f"a lag is non-negative, got {k}")
    return f"{name}__t-{k}"


def window_columns(channels: list[str], seq_len: int) -> list[str]:
    """The canonical column order: time-major, oldest first."""
    return [lag_column(c, k) for k in range(seq_len - 1, -1, -1) for c in channels]


def layout(columns: list[str]) -> tuple[list[str], int]:
    """(channels in column order, seq_len) of a window table's feature columns.

    Raises ValueError for a column not named `<channel>__t-<k>`, an incomplete
    grid (a channel missing a lag) or a grid out of the canonical order."""
    columns = list(columns)
    if not columns:
        raise ValueError("a window table needs lag columns `<channel>__t-<k>`; got none")
    parsed = []
    for c in columns:
        m = LAG.match(c)
        if m is None:
            raise ValueError(f"column {c!r} is not a lag column `<channel>__t-<k>`")
        parsed.append((m["channel"], int(m["k"])))
    channels = list(dict.fromkeys(ch for ch, _ in parsed))
    lags = {k for _, k in parsed}
    seq_len = max(lags) + 1
    expected = window_columns(channels, seq_len)
    if len(columns) != len(expected) or set(columns) != set(expected):
        missing = sorted(set(expected) - set(columns))
        raise ValueError(f"incomplete window grid: {len(channels)} channel(s) x {seq_len} lags "
                         f"needs {len(expected)} columns, got {len(columns)}; missing e.g. {missing[:5]}")
    if columns != expected:
        raise ValueError("window columns are out of order: expected time-major, oldest first "
                         f"({expected[:3]}...), got ({columns[:3]}...)")
    return channels, seq_len


def to_array(X: pl.DataFrame) -> tuple[np.ndarray, list[str]]:
    """(rows x seq_len x channels float64 array, channels); index 0 on the time axis
    is the oldest lag. float64 on purpose: a channel with a large offset (a price, a
    counter) loses its variation if it is rounded to float32 before it is centred."""
    channels, seq_len = layout(X.columns)
    flat = X.cast(pl.Float64).to_numpy()
    return np.ascontiguousarray(flat.reshape(X.height, seq_len, len(channels))), channels
