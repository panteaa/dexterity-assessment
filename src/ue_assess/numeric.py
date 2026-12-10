"""Small numeric helpers shared across the package."""

from __future__ import annotations

import warnings
from contextlib import contextmanager

import numpy as np


@contextmanager
def missing_is_fine():
    """Let NumPy return NaN for "no data" without complaining about it.

    Missing values are ordinary here: a joint no camera saw, a pixel with no depth
    reading. They are carried as NaN, and the NaN-aware functions (``nanmean``,
    ``nanmedian``, ...) correctly return NaN for an all-NaN slice but warn each
    time. Inside this block they stay quiet, as do comparisons and divisions
    involving NaN.
    """
    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        yield
