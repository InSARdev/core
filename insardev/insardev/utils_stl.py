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
"""
Static utility functions for Seasonal-Trend decomposition using LOESS (STL).

These functions contain the core algorithms for STL decomposition
applied to InSAR time series data.
"""
from functools import lru_cache

import numpy as np


def stl_resample(ts, dt, dt_periodic):
    """
    Interpolate series linearly from their own finite dates to the periodic dates.

    Every periodic date is computed from the nearest finite date before it and the nearest one after it, so a
    date without data is the same as a date that the axis lacks. A periodic date before the first or after the
    last finite date of a series is NaN, and so is a series with fewer than two finite dates.

    Parameters
    ----------
    ts : numpy.ndarray
        Input series with dimensions (date, pixel).
    dt : numpy.ndarray
        Original dates as int64 nanoseconds (see stl_periodic).
    dt_periodic : numpy.ndarray
        Periodic dates as int64 nanoseconds (see stl_periodic).

    Returns
    -------
    numpy.ndarray
        float64 array with dimensions (periodic date, pixel); the finite values of a series are contiguous.

    Examples
    --------
    >>> ts_periodic = stl_resample(ts, dt, dt_periodic)
    """
    dt = np.asarray(dt)
    n_dates = len(dt)
    ts = np.asarray(ts, dtype=np.float64)
    finite = np.isfinite(ts)
    index = np.arange(n_dates)[:, None]
    # per date, the last finite date up to it (-1: none) and the first finite date from it (n_dates: none)
    previous = np.maximum.accumulate(np.where(finite, index, -1), axis=0)
    following = np.minimum.accumulate(np.where(finite, index, n_dates)[::-1], axis=0)[::-1]
    i0 = previous[np.searchsorted(dt, dt_periodic, side='right') - 1]
    i1 = following[np.searchsorted(dt, dt_periodic, side='left')]
    del previous, following
    valid = (i0 >= 0) & (i1 < n_dates) & (finite.sum(axis=0) >= 2)
    i0[~valid] = 0
    i1[~valid] = 0
    # a periodic date that is a finite date has i0 == i1 and keeps its value
    step = np.maximum(dt[i1] - dt[i0], 1)
    weight = (dt_periodic[:, None] - dt[i0]) / step
    y0 = np.take_along_axis(ts, i0, axis=0)
    y1 = np.take_along_axis(ts, i1, axis=0)
    return np.where(valid, y0 + weight * (y1 - y0), np.nan)


@lru_cache(maxsize=64)
def stl_operator(n_dates, periods=52):
    """
    Build the matrix of the non-robust STL of a series of n_dates periodic dates.

    Without the robust weights STL is a sequence of LOESS fits with fixed weights, so it is linear in the series:
    its results for the unit vectors are the columns of its matrix. The matrix depends only on the two
    parameters, and the last ones are kept for the next tiles and blocks. Every tile asks for all the span
    lengths of its series in turn, so the cache helps only when it holds all of them.

    Parameters
    ----------
    n_dates : int
        Number of periodic dates of the series.
    periods : int, optional
        Number of periods for seasonal decomposition (default 52).

    Returns
    -------
    numpy.ndarray
        Read-only float64 array with dimensions (component, date, input date): trend, seasonal and residual.

    Examples
    --------
    >>> trend, seasonal, residual = stl_operator(len(ts), periods=52) @ ts
    """
    from statsmodels.tsa.seasonal import STL

    operator = np.empty((3, n_dates, n_dates))
    for i, unit in enumerate(np.eye(n_dates)):
        res = STL(unit, period=periods).fit()
        operator[:, :, i] = res.trend, res.seasonal, res.resid
    operator.flags.writeable = False
    return operator


def stl_linear(ts, dt, dt_periodic, periods=52):
    """
    Decompose series by the non-robust STL, each over the periodic dates inside its own finite span.

    The series are resampled by stl_resample() and multiplied by the stl_operator() of their span; the
    seasonal phase starts with the span, so the operator depends on its length only.

    Parameters
    ----------
    ts : numpy.ndarray
        Input series with dimensions (date, pixel).
    dt : numpy.ndarray
        Original dates as int64 nanoseconds (see stl_periodic).
    dt_periodic : numpy.ndarray
        Periodic dates as int64 nanoseconds (see stl_periodic).
    periods : int, optional
        Number of periods for seasonal decomposition (default 52).

    Returns
    -------
    numpy.ndarray
        float64 array with dimensions (component, periodic date, pixel), NaN outside the span of a series.

    Examples
    --------
    >>> trend, seasonal, residual = stl_linear(ts, dt, dt_periodic, periods=52)
    """
    ts = stl_resample(ts, dt, dt_periodic)
    valid = ~np.isnan(ts)
    sizes = valid.sum(axis=0)
    starts = valid.argmax(axis=0)
    result = np.full((3, *ts.shape), np.nan)
    for size, start in np.unique(np.stack([sizes, starts]), axis=1).T.tolist():
        if size == 0:
            continue
        pixels = np.flatnonzero((sizes == size) & (starts == start))
        span = slice(start, start + size)
        result[:, span, pixels] = stl_operator(size, periods) @ ts[span, pixels]
    return result


def stl1d(ts, dt, dt_periodic, periods=52, robust=False):
    """
    Perform Seasonal-Trend decomposition using LOESS (STL) on the input time series data.

    The function performs the following steps:
    1. Interpolate the time series to the periodic time values from its finite dates (see stl_resample).
    2. Perform STL decomposition over the periodic time values inside the finite span of the series.
    3. Return the trend, seasonal, and residual components, NaN outside that span.

    Parameters
    ----------
    ts : numpy.ndarray
        Input time series data.
    dt : numpy.ndarray
        Corresponding time values for the input time series data.
    dt_periodic : numpy.ndarray
        Periodic time values for interpolation.
    periods : int
        Number of periods for seasonal decomposition.
    robust : bool, optional
        Whether to use a robust fitting procedure for the STL decomposition (default is False).

    Returns
    -------
    numpy.ndarray
        Trend component of the decomposed time series.
    numpy.ndarray
        Seasonal component of the decomposed time series.
    numpy.ndarray
        Residual component of the decomposed time series.
    """
    from statsmodels.tsa.seasonal import STL

    ts = stl_resample(np.asarray(ts)[:, None], dt, dt_periodic)[:, 0]
    result = np.full((3, dt_periodic.size), np.nan)
    valid = ~np.isnan(ts)
    if valid.any():
        res = STL(ts[valid], period=periods, robust=robust).fit()
        result[:, valid] = res.trend, res.seasonal, res.resid

    return result[0], result[1], result[2]


def stl_block(data_block, dt, dt_periodic, periods=52, robust=False, *, budget_bytes):
    """
    Decompose each pixel of a (date, y, x) block, tile by tile: by stl_linear, or by stl1d when robust.

    A tile holds as many pixels as fit in budget_bytes (at least 256 pixels).

    Parameters
    ----------
    data_block : numpy.ndarray
        Input block with dimensions (date, y, x).
    dt : numpy.ndarray
        Original dates as int64 nanoseconds (see stl_periodic).
    dt_periodic : numpy.ndarray
        Periodic dates as int64 nanoseconds (see stl_periodic).
    periods : int, optional
        Number of periods for seasonal decomposition (default 52).
    robust : bool, optional
        Whether to use a robust fitting procedure (default False).
    budget_bytes : int
        Memory budget of one tile in bytes.

    Returns
    -------
    numpy.ndarray
        float32 array with dimensions (component, date, y, x): trend, seasonal and residual.
    """
    import math
    n_dates_out = len(dt_periodic)
    ny, nx = data_block.shape[1], data_block.shape[2]
    n_dates_in_local = data_block.shape[0]
    result = np.empty((3, n_dates_out, ny, nx), dtype=np.float32)
    vec_stl = np.vectorize(
        lambda ts: stl1d(ts, dt, dt_periodic, periods, robust),
        signature='(n)->(m),(m),(m)'
    )
    # the float64 series, indices and components of stl_resample and stl_linear
    per_pixel_bytes = (4 * n_dates_in_local + 8 * n_dates_out) * 8
    max_sub_pixels = max(256, budget_bytes // max(1, per_pixel_bytes))
    sub_side = int(math.sqrt(max_sub_pixels))
    sub_h = min(sub_side, ny)
    sub_w = min(sub_side, nx)
    for ty0 in range(0, ny, sub_h):
        ty1 = min(ty0 + sub_h, ny)
        for tx0 in range(0, nx, sub_w):
            tx1 = min(tx0 + sub_w, nx)
            tile = data_block[:, ty0:ty1, tx0:tx1]
            if robust:
                block = np.asarray(vec_stl(tile.transpose(1, 2, 0))).transpose(0, 3, 1, 2)
            else:
                block = stl_linear(tile.reshape(n_dates_in_local, -1), dt, dt_periodic, periods)
                block = block.reshape(3, n_dates_out, *tile.shape[1:])
            del tile
            result[:, :, ty0:ty1, tx0:tx1] = block
            del block
    del vec_stl
    return result


def stl_periodic(dates, freq='W'):
    """
    Compute periodic time values for STL decomposition.

    Parameters
    ----------
    dates : array-like
        Input dates for the time series.
    freq : str, optional
        Frequency string for unifying date intervals (default is 'W' for weekly).

    Returns
    -------
    dt : numpy.ndarray
        Original dates as int64 nanoseconds.
    dt_periodic : numpy.ndarray
        Periodic time values as int64 nanoseconds.
    """
    import pandas as pd
    import xarray as xr

    # convert coordinate to valid dates
    dates = pd.to_datetime(dates)
    # original dates
    dt = dates.astype(np.int64)
    # Unify date intervals; using weekly intervals should be suitable for a mix of 6 and 12 days intervals
    dates_weekly = pd.date_range(dates[0], dates[-1], freq=freq)
    dt_weekly = xr.DataArray(dates_weekly, dims=['date'])
    dt_periodic = dt_weekly.astype(np.int64)
    return (dt, dt_periodic.values)
