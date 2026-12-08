"""Split conformal prediction: a margin from held-out errors, so prediction ± margin covers the
truth for about 90% of new engines (if they resemble the calibration engines)."""

import math

import numpy as np


def margin(abs_residuals, alpha: float = 0.1) -> float:
    """The ceil((n+1)(1-alpha))-th smallest absolute error; inf if there are too few errors."""
    r = np.sort(np.asarray(abs_residuals, dtype=float))
    rank = math.ceil(round((len(r) + 1) * (1 - alpha), 9))
    return float(r[rank - 1]) if rank <= len(r) else math.inf


def coverage(y, lower, upper) -> float:
    y = np.asarray(y, dtype=float)
    return float(np.mean((y >= np.asarray(lower)) & (y <= np.asarray(upper))))
