"""Checks shared by the steps that call a model's `predict` (train, evaluate,
predict). Kept in its own module so serving's code closure does not take in the
train step: an edit there must not re-run `mlpipe predict`."""

from __future__ import annotations

import numpy as np


def check_predictions(pred, where: str) -> None:
    """Raise if a backend returned NaN for rows it was asked to predict. A purged
    plan legitimately leaves rows no fold validates (their OOF stays NaN and the
    metrics drop them); a NaN from the backend itself would be dropped the same
    way and silently shrink the scored set, so it is an error here."""
    n_nan = int(np.isnan(np.asarray(pred, dtype=np.float64)).sum())
    if n_nan:
        raise ValueError(
            f"{where}: the backend returned NaN for {n_nan} of {len(pred)} rows it was "
            "asked to predict. Likely cause: nulls/NaN in feature columns the backend "
            "cannot handle, or an unscaled input that overflowed (try "
            "features.transformer.kind=standard_scaler)"
        )
