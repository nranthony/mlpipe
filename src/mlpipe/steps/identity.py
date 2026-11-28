"""Row identity (ADR-0013): which rows a split indexes and which rows a score saw.

Three hashes, all over row-order value sequences:

- `split_rows_hash` (a split step's, in `FoldPlan.meta`): the id, group or era
  sequence the folds index.
- `rows_hash` (a scoring step's): `scored_rows_hash` over the plan's
  `split_rows_hash` and every column of the scored predictions table except
  `prediction`. The target is among them, so regenerated or re-sampled rows move
  it even when the ids repeat; a feature column added upstream never reaches a
  predictions table, so it does not.
- `holdout_hash` (an evaluate step's): the holdout's target (and group or era)
  sequence, which no fold plan covers.

Kept out of `guards.py` and `train.py` so neither serving's nor training's code
closure takes this module in.
"""

from __future__ import annotations

import hashlib

import numpy as np
import polars as pl

from mlpipe.core.signature import canonical_json, sha256_bytes

# Rows per slice: bounds memory at Numerai scale (millions of rows) to one slice's
# text, never the whole column as Python objects.
CHUNK = 1 << 20


def sequence_hash(values: pl.Series) -> str:
    """sha256 of a row-order value sequence, the same in any process.

    Each value is its text (`cast(Utf8)`, so Int32 and Int64 keys hash alike and a
    NaN is "NaN"); the sequence is the int64 byte length of every value (-1 for a
    null) hashed apart from the concatenated UTF-8 text, so no separator can
    collide and the result does not depend on the slicing."""
    text = values.cast(pl.Utf8)
    lengths, data = hashlib.sha256(), hashlib.sha256()
    for start in range(0, max(text.len(), 1), CHUNK):
        part = text.slice(start, CHUNK)
        n = part.str.len_bytes().cast(pl.Int64).fill_null(-1).to_numpy()
        lengths.update(np.ascontiguousarray(n, dtype="<i8").tobytes())
        data.update(part.fill_null("").str.join("").item().encode())
    return sha256_bytes(lengths.digest() + data.digest())


def key_hash(key: pl.Series | pl.DataFrame) -> str:
    """`split_rows_hash` of a row key. One column: its `sequence_hash`, as it has
    always been. Several columns (a composite key such as ticker + date): the hash
    of the columns' sequence hashes in the order given. Each column is hashed on its
    own, so values cannot run into each other, and equal hashes mean equal row
    tuples in the same row order. Column names are not part of it."""
    if isinstance(key, pl.Series):
        return sequence_hash(key)
    if key.width == 1:
        return sequence_hash(key.to_series())
    return sha256_bytes(canonical_json(
        {"composite": [sequence_hash(key[c]) for c in key.columns]}).encode())


def id_columns(id_column: str | list[str] | None) -> list[str]:
    """The configured row key as a list of column names (empty: none set)."""
    if id_column is None:
        return []
    return [id_column] if isinstance(id_column, str) else list(id_column)


def plan_rows(plan) -> int | None:
    """Rows the plan was built over: recorded since `n_rows` was added to the
    meta; for an older plan, None (only an upper bound is known)."""
    return plan.meta.get("n_rows")


def split_rows_hash(plan) -> str | None:
    """The plan's key-sequence hash; plans pickled before the rename called it
    `rows_hash`, and older ones have neither (row identity unverified)."""
    return plan.meta.get("split_rows_hash", plan.meta.get("rows_hash"))


def check_plan_fits(plan, n_rows: int, what: str = "the predictions table") -> None:
    """A plan built over another row count describes some other table: its hashes
    would vouch for rows this score never saw."""
    expected = plan_rows(plan)
    if expected is not None and expected != n_rows:
        raise ValueError(f"fold plan was built over {expected} rows but {what} has "
                         f"{n_rows}: it is not this table's plan")
    top = max((int(idx.max()) for fold in plan.folds for idx in fold if len(idx)), default=-1)
    if top >= n_rows:
        raise ValueError(f"fold plan indexes row {top} but {what} has "
                         f"{n_rows} rows: it is not this table's plan")


def columns_hash(table: pl.DataFrame, columns: list[str]) -> str:
    """sha256 over named value sequences; column order does not matter."""
    return sha256_bytes(canonical_json(
        {c: sequence_hash(table[c]) for c in sorted(set(columns))}).encode())


def scored_rows_hash(plan, table: pl.DataFrame) -> str:
    """The `rows_hash` a score cites: the plan's split identity plus every value
    the score saw except the predictions themselves. Refuses a table the plan was
    not built over."""
    check_plan_fits(plan, table.height)
    columns = [c for c in table.columns if c != "prediction"]
    return sha256_bytes(canonical_json({
        "split_rows_hash": split_rows_hash(plan),
        "columns": columns_hash(table, columns),
    }).encode())


def holdout_hash(table: pl.DataFrame, target: str, group: str | None = None) -> str:
    """The holdout rows an evaluate step scored the full model on: its target
    sequence plus its group or era sequence when there is one."""
    return columns_hash(table, [target, *([group] if group and group in table.columns else [])])
