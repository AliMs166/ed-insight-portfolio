"""Symmetric 80% empirical prediction intervals."""

from math import ceil

import numpy as np

COVERAGE = 0.80
WINDOW = 26


def margin(errors):
    """Use rank 22 for 26 errors. Python positions start at zero."""
    ordered = np.sort(np.abs(np.asarray(errors, dtype=float)))
    rank = ceil((len(ordered) + 1) * COVERAGE)
    if rank > len(ordered) or not np.isfinite(ordered).all():
        raise ValueError("Need enough finite errors for the requested rank.")
    return ordered[rank - 1]


def interval_score(actual, lower, upper):
    """Width plus ten times the distance outside an 80% interval."""
    miss = np.maximum(0, np.maximum(lower - actual, actual - upper))
    penalty = round(2 / (1 - COVERAGE), 10)
    return upper - lower + penalty * miss
