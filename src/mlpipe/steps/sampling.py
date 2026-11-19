"""Deterministic row sampling shared by the inspection steps (explain, embed).
Its own module, so an edit to one of those steps does not re-run the other."""

from __future__ import annotations

import numpy as np
import polars as pl


def sample_rows(df: pl.DataFrame, max_rows: int, seed: int) -> pl.DataFrame:
    """At most `max_rows` rows, chosen by `seed` and kept in table order; the
    whole table when it already fits."""
    if df.height <= max_rows:
        return df
    keep = np.sort(np.random.default_rng(seed).choice(df.height, size=max_rows, replace=False))
    return df[keep]


def model_with(stored: dict, capability: str, step: str):
    """The full-data model from a train `model` artifact, if its backend offers
    `capability`; else an error naming the backend, not an AttributeError."""
    model = stored["full"]
    if not callable(getattr(model, capability, None)):
        backend = stored.get("backend_module") or type(model).__module__
        raise TypeError(f"{step}: backend {type(model).__name__} ({backend}) has no "
                        f"`{capability}(X)`; use a backend that provides it")
    return model
