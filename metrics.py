"""Forecast errors in weekly visits per reporting department."""

import numpy as np


def score(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if actual.ndim != 1 or actual.size == 0 or actual.shape != predicted.shape:
        raise ValueError("Supply one prediction per observation.")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Missing or infinite observation or prediction.")

    error = predicted - actual
    return {
        "mae": np.abs(error).mean(),
        "rmse": np.sqrt((error ** 2).mean()),
        "bias": error.mean(),  # Positive means overprediction.
    }
