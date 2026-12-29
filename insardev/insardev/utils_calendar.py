# ----------------------------------------------------------------------------
# insardev
#
# This file is part of the InSARdev project: https://github.com/AlexeyPechnikov/InSARdev
#
# Copyright (c) 2026, Alexey Pechnikov
#
# See the LICENSE file in the insardev directory for license terms.
# Professional use requires an active per-seat subscription at: https://pechnikov.dev/membership
# ----------------------------------------------------------------------------
"""The time axes of the phase model, in years: from the epoch of a stack (the velocity term) and on the calendar (the annual and the acceleration)."""
import numpy as np


def model_time(days, t0):
    """
    Years from the epoch t0 on a day count: the time axis of the velocity term, (days - t0) / 365.25.

    Parameters
    ----------
    days : np.ndarray
        Float64 days of the observations (a numpy datetime64[D] read as float).
    t0 : float
        The epoch in the same days: the stack's zero-baseline (master) date, found on the predicted stack.

    Returns
    -------
    np.ndarray
        Float64 years.

    Examples
    --------
    >>> t = model_time(np.array([0.0, 365.25]), 0.0)
    """
    return ((days - t0) / 365.25).astype(np.float64)


def calendar_years(days):
    """
    Calendar years of a day count: (days since 1970-01-01) / 365.25, the time axis of the annual term.

    The one calendar time of the fit and of predict(): the annual columns of the pair fit and the annual term of
    predict_dates() and predict_pairs() are built on it, so they are exact inverses and a fitted seasonal phase
    means the same on every stack, whatever date the stack starts on. A phase phi peaks phi / (2 pi) of a year
    after 1 January, to within a day. The velocity term keeps its own time (the years from the stack's origin
    date, or t_rep - t_ref of a pair); this one carries no origin.

    Parameters
    ----------
    days : np.ndarray
        Days since 1970-01-01 (a numpy datetime64[D] read as float64).

    Returns
    -------
    np.ndarray
        Float64 years.

    Examples
    --------
    >>> cal = calendar_years(np.array([0.0, 365.25]))
    """
    return np.asarray(days, dtype=np.float64) / 365.25
