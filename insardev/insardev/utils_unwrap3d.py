# ----------------------------------------------------------------------------
# insardev
#
# This file is part of the InSARdev project: https://github.com/AlexeyPechnikov/InSARdev
#
# Copyright (c) 2025, Alexey Pechnikov
#
# See the LICENSE file in the insardev directory for license terms.
# Professional use requires an active per-seat subscription at: https://pechnikov.dev/membership
# ----------------------------------------------------------------------------
"""
Static utility functions for 3D per-date phase unwrapping.

Unwraps the per-date stack directly from the complex scenes: the pair
ambiguities are not free (k_ij = n_i - n_j), so every triplet closes by
construction and no network inversion follows.
"""
import numpy as np
import numba as nb
from .utils_circular import wrap_phase, wrap_phase_scalar
from .utils_dask import get_dask_chunk_size_mb
from .utils_fit1d import _block_series, _blocks_of, fit1d_adjacency


def wrap(data_pairs):
    """Wrap phase to [-pi, pi] range."""
    import xarray as xr

    if isinstance(data_pairs, xr.DataArray):
        return xr.DataArray(wrap_phase(data_pairs.data), data_pairs.coords)\
            .rename(data_pairs.name)
    return wrap_phase(data_pairs)



@nb.njit(nogil=True, cache=True)
def _unwrap3d_rate(tyr, series, ok, duration_yr, quantile):
    """The rate of an unwrapped series with one constant per group of dates.

    A group ends where the next valid date is more than `duration_yr` later. Each
    group is centred on its own mean, so the unknown cycles between the groups do
    not enter the rate.

    Parameters
    ----------
    tyr : np.ndarray
        (n_dates,) float64 increasing times in years.
    series : np.ndarray
        (n_dates,) float64 phases in radians, unwrapped inside each group.
    ok : np.ndarray
        (n_dates,) bool, the dates used.
    duration_yr : float
        The longest interval inside a group, in years.
    quantile : np.ndarray
        (n_dates + 1,) float64, the number of standard errors in the margin by the
        degrees of freedom of the fit.

    Returns
    -------
    tuple
        The rate and its margin of error in radians per year. The rate is NaN when
        no group has two dates; the margin is infinite when the fit has no degree
        of freedom (the dates less the rate and one constant per group).

    Examples
    --------
    >>> t = np.array([0., .1, .2, 1., 1.1, 1.2])
    >>> _unwrap3d_rate(t, 5 * t + 9 * (t > .5), np.ones(6, np.bool_), 0.25, np.full(7, 3.))
    """
    sxx = 0.0; sxy = 0.0; syy = 0.0
    tm = 0.0; ym = 0.0; n = 0
    dof = -1
    prev = -1
    for d in range(tyr.shape[0]):
        if not ok[d]:
            continue
        if prev < 0 or tyr[d] - tyr[prev] > duration_yr:
            tm = 0.0; ym = 0.0; n = 0
        else:
            dof += 1
        n += 1
        dt = tyr[d] - tm; dy = series[d] - ym
        tm += dt / n; ym += dy / n
        sxx += dt * (tyr[d] - tm)
        sxy += dt * (series[d] - ym)
        syy += dy * (series[d] - ym)
        prev = d
    if sxx <= 1e-12:
        return np.nan, np.inf
    rate = sxy / sxx
    if dof < 1:
        return rate, np.inf
    return rate, quantile[dof] * np.sqrt(max(syy - rate * sxy, 0.0) / dof / sxx)


@nb.njit(nogil=True, cache=True)
def _unwrap3d_dates_kernel(phi, ok, i1, i2, wgt, aptr, apair, tyr, max_iter,
                           search, duration_yr, quantile, short_yr, n_short,
                           min_disagree, min_dates, n_trend):
    """Temporal unwrapping on the DATES: one integer per date, not per pair.

    Single-look pair phase is exactly phi_i - phi_j, so the pair ambiguities
    are not free -- k_ij = n_i - n_j. The network has n_dates unknowns rather
    than n_pairs, and every triplet closes BY CONSTRUCTION: there is nothing
    to verify and no pixel to reject for failing to close.

    The wrapped data alone cannot fix n (every n satisfies every pair
    exactly), so the integers come from smoothness: nearby dates differ
    little. Minimise sum_ij w_ij |(phi_i - phi_j) + 2*pi*(n_i - n_j)| by
    coordinate descent from the lag-1 branch.

    A date that cannot be reconciled with its neighbours is DROPPED (left NaN)
    and the chain bridges it with the longer interval to the next good date,
    instead of carrying its error into every later date.

    Dates further apart than `duration` share no pair. The trend fit gives each
    such group of dates its own constant, and the cycle across the gap comes from
    the fitted rate; the dates after a gap are NaN when the rate is not known
    well enough to tell the cycle.
    """
    n_dates, n_pix = phi.shape
    out = np.full((n_dates, n_pix), np.nan, dtype=np.float32)
    n_pairs = i1.shape[0]
    # Serial on purpose: dask parallelises across blocks, and every other numba
    # kernel here is serial for the same reason. A parallel=True kernel called
    # from a multi-threaded dask worker trips numba's workqueue layer --
    # "not threadsafe ... concurrent access has been detected" -- and takes the
    # whole worker down, surfacing only as KilledWorker.
    for px in range(n_pix):
        okp = np.empty(n_dates, dtype=nb.boolean)
        phid = np.empty(n_dates, dtype=np.float64)
        rate = np.empty(n_pairs, dtype=np.float64)
        nok = 0
        for d in range(n_dates):
            okp[d] = ok[d, px]
            if okp[d]:
                nok += 1
        if nok < min_dates:
            continue
        nn = np.zeros(n_dates, dtype=np.float64)
        Phi = np.zeros(n_dates, dtype=np.float64)
        pred = np.zeros(n_short, dtype=np.float64)
        # Remove the trend BEFORE unwrapping. The smoothness objective prefers
        # small |dPhi|, so a genuinely fast pixel gets wrapped down to a
        # slower solution entirely. Demodulating
        # by an estimated rate leaves a small residual, which is where that
        # objective is actually valid; the rate is added back at the end.
        #
        # Seed the rate from the SHORTEST intervals only. Acquisitions are not
        # evenly spaced -- winter gaps reach 90-120 d -- and a wrapped increment
        # over dt resolves rates only below lambda/(4 dt): 422 mm/yr at 12 d but
        # 42 mm/yr at 120 d. Averaging over all consecutive gaps therefore feeds
        # aliased rates into the median exactly where motion is fast enough to
        # care about. So take dtmin from the pixel's own valid dates and keep
        # only band pairs at that sampling minimum, which share the widest
        # unambiguous range the acquisition plan allows; widen only if that
        # leaves too few samples for a median.
        dtmin = 1e30
        for d in range(n_dates - 1):
            if ok[d, px] and ok[d + 1, px]:
                dt = tyr[d + 1] - tyr[d]
                if dt > 1e-9 and dt < dtmin:
                    dtmin = dt
        nd1 = 0
        if dtmin < 1e29:
            for wid in range(4):
                if wid == 0:
                    dtcut = 1.5 * dtmin
                elif wid == 1:
                    dtcut = 2.5 * dtmin
                elif wid == 2:
                    dtcut = 4.0 * dtmin
                else:
                    dtcut = 1e30
                nd1 = 0
                for pp in range(n_pairs):
                    aa = i1[pp]; bb = i2[pp]
                    if not (ok[aa, px] and ok[bb, px]):
                        continue
                    dt = tyr[bb] - tyr[aa]
                    if dt > 1e-9 and dt <= dtcut:
                        dif = phi[bb, px] - phi[aa, px]
                        dif = wrap_phase_scalar(dif)
                        rate[nd1] = dif / dt
                        nd1 += 1
                if nd1 >= 3:
                    break
        vhat = 0.0
        if nd1 >= 3:
            for a in range(nd1):
                for b in range(a + 1, nd1):
                    if rate[b] < rate[a]:
                        tmpv = rate[a]; rate[a] = rate[b]; rate[b] = tmpv
            vhat = rate[nd1 // 2]
        dv = 0.0
        margin = np.inf
        for _tr in range(n_trend):
            for d in range(n_dates):
                phid[d] = phi[d, px] - vhat * tyr[d]
                phid[d] = wrap_phase_scalar(phid[d])
            # at most one date can be dropped per attempt, and dropping stops
            # at min_dates, so that bound IS the iteration bound -- no separate
            # max_drop knob to disagree with it
            for _att in range(nok - min_dates + 1):
                # lag-1 branch across the CURRENTLY good dates
                prev = -1
                run = 0.0
                for d in range(n_dates):
                    if not okp[d]:
                        continue
                    if prev < 0:
                        run = phid[d]
                        nn[d] = 0.0
                    else:
                        dif = phid[d] - phid[prev]
                        dif = wrap_phase_scalar(dif)
                        run = run + dif
                        nn[d] = np.rint((run - phid[d]) / (2 * np.pi))
                        run = phid[d] + 2 * np.pi * nn[d]
                    prev = d
                # coordinate descent on the integers
                for _it in range(max_iter):
                    changed = False
                    for d in range(n_dates):
                        if not okp[d]:
                            continue
                        best = 1e300
                        bn = nn[d]
                        # the present integer first, then +-1, +-2: a date
                        # moves only to a strictly lower cost, so one without
                        # a partner (every candidate costs 0) keeps its integer
                        for ic in range(2 * search + 1):
                            c = (ic + 1) // 2 if ic % 2 else -(ic // 2)
                            cand = nn[d] + c
                            acc = 0.0
                            for k in range(aptr[d], aptr[d + 1]):
                                p = apair[k]
                                a = i1[p]; b = i2[p]
                                if not (okp[a] and okp[b]):
                                    continue
                                na = cand if a == d else nn[a]
                                nb2 = cand if b == d else nn[b]
                                r = (phid[a] - phid[b]) + 2 * np.pi * (na - nb2)
                                acc += wgt[p] * abs(r)
                            if acc < best - 1e-12:
                                best = acc; bn = cand
                        if bn != nn[d]:
                            nn[d] = bn; changed = True
                    if not changed:
                        break
                for d in range(n_dates):
                    Phi[d] = phid[d] + 2 * np.pi * nn[d]
                # Which date is unrecoverable? Ask its SHORTEST intervals, which
                # make no assumption about the trajectory: each near partner p
                # independently predicts d's integer from the wrapped difference,
                #     n_d^(p) = round((Phi_p + wrap(phi_d - phi_p) - phi_d)/2pi)
                # and that prediction is right whenever the motion over that
                # interval stays inside a half cycle. A date its neighbours agree
                # on is recoverable; one they disagree on is not, however smooth
                # or unsmooth the ground actually is.
                worst = -1
                worstbad = min_disagree - 1
                for d in range(n_dates):
                    if not okp[d]:
                        continue
                    nc = 0
                    for q in range(n_dates):
                        if q == d or (not okp[q]) or nc >= n_short:
                            continue
                        if abs(tyr[q] - tyr[d]) > short_yr:
                            continue
                        dif = phid[d] - phid[q]
                        dif = wrap_phase_scalar(dif)
                        pred[nc] = np.rint((Phi[q] + dif - phid[d]) / (2 * np.pi))
                        nc += 1
                    if nc < 3:
                        continue
                    # majority vote among the predictions
                    bestcnt = 0
                    for a in range(nc):
                        cnt = 0
                        for b in range(nc):
                            if pred[b] == pred[a]:
                                cnt += 1
                        if cnt > bestcnt:
                            bestcnt = cnt
                    nbad = nc - bestcnt
                    if nbad > worstbad:
                        worstbad = nbad; worst = d
                if worst < 0:
                    break
                if nok <= min_dates:
                    break
                okp[worst] = False
                nok -= 1
            # Re-estimate the trend from the unwrapped series and solve again.
            # The seed rate is a median over lag-1 increments only, so it carries
            # the noise of a single 12-day difference; once the series is
            # unwrapped the slope can be fit over the whole span, which is far
            # tighter. Converges in 2-3 passes. No pair joins two groups of
            # dates further apart than `duration`, so the cycle between them is
            # not known yet: each group has its own constant in the fit, and a
            # wrong cycle cannot tilt the rate. vhat is only overwritten when
            # another pass follows, so the emitted phid/nn/vhat always agree.
            dv, margin = _unwrap3d_rate(tyr, Phi, okp, duration_yr, quantile)
            if _tr == n_trend - 1 or not np.abs(dv) >= 1e-3:
                break
            vhat += dv
        # The cycle across a gap no pair crosses comes from the fitted rate: the
        # one that brings the step between the two dates beside the gap nearest
        # to rate * gap. It is known only while the rate error over the gap is
        # well under half a cycle (`margin` holds three standard errors); else
        # the dates after the gap are NaN.
        shift = 0.0
        prev = -1
        for d in range(n_dates):
            if not okp[d]:
                continue
            if prev >= 0 and tyr[d] - tyr[prev] > duration_yr:
                gap = tyr[d] - tyr[prev]
                if margin * gap >= np.pi:
                    for q in range(d, n_dates):
                        if okp[q]:
                            okp[q] = False
                            nok -= 1
                    break
                shift += np.rint((Phi[d] - Phi[prev] - dv * gap) / (2 * np.pi))
            nn[d] -= shift
            prev = d
        if nok < min_dates:
            continue
        # Reject rather than alias. Wrapped phase constrains the rate only
        # modulo 2*pi/dt_min, so every solution has siblings at +-that spacing
        # that fit the observations EXACTLY -- no residual, closure or coherence
        # test can separate them, because they are not worse fits, they are
        # equally perfect ones. The only way a solution is knowable is if all
        # its siblings are implausible, and what makes them implausible is the
        # acquisition plan, not an opinion: dt_min fixes the resolvable range
        # at +-pi/dt_min, and a rate outside it is not something this sampling
        # can represent at all. So the gate is symmetric and needs no user
        # prior -- keep the solution when it lands inside the pixel's own
        # range, emit NaN when it does not. dt_min is taken over the SURVIVING
        # dates, since dropping an acquisition widens a gap and can shrink the
        # resolvable range.
        dtf = 1e30
        prevd = -1
        for d in range(n_dates):
            if okp[d]:
                if prevd >= 0:
                    dt = tyr[d] - tyr[prevd]
                    if dt > 1e-9 and dt < dtf:
                        dtf = dt
                prevd = d
        if dtf > 1e29:
            continue
        spac = 2 * np.pi / dtf
        if np.abs(vhat) >= 0.5 * spac:
            continue
        # Reference the series to its first surviving date, so it starts at 0.
        # Without this the emitted value is the ABSOLUTE per-date phase, whose
        # d=0 term is -phi_0 -- an arbitrary per-pixel constant anywhere in
        # [-pi, pi], i.e. +-13.9 mm at C-band. lstsq_to_dates(cumsum=True)
        # builds a cumulative series from zero, and this is the same series;
        # velocities are unaffected by the constant but the displacement curves
        # are not, so they must agree here too.
        base = 0.0
        for d in range(n_dates):
            if okp[d]:
                base = phid[d] + 2 * np.pi * nn[d] + vhat * tyr[d]
                break
        for d in range(n_dates):
            if okp[d]:
                out[d, px] = -(phid[d] + 2 * np.pi * nn[d] + vhat * tyr[d] - base)
    return out


def unwrap3d_dates_array(scenes, date_values, duration=90.0, max_iter=40,
                         search=2, short_days=40.0, n_short=6,
                         min_disagree=2, min_dates=3, n_trend=3):
    """Unwrapped per-date phase straight from the complex scenes.

    Replaces pairs() -> interferogram() -> unwrap2d() -> lstsq(): the dates are
    the unknowns, so no interferograms are formed and no network inversion is
    needed. min_dates is the floor on surviving dates per pixel: closure is
    structural here, so a resolved triplet is already usable and the default
    is 3 -- there is no statistical sample-size argument for a larger floor. Requires closure-exact input (single-look scenes with per-date
    corrections only), which is what fit1d_network() + predict() produce.
    """
    blocks = _blocks_of(scenes)
    n_dates = sum(b.shape[0] for b in blocks)
    ny, nx = blocks[0].shape[1:]

    from scipy.special import ndtr, stdtrit

    def _as_ns(v):
        v = np.asarray(v)
        if v.dtype.kind == 'M':
            return v.astype('datetime64[ns]').astype(np.int64)
        return v.astype(np.int64)
    tyr = (_as_ns(date_values) / (86400e9 * 365.25)).astype(np.float64)
    tyr = tyr - tyr[0]
    i1, i2 = np.triu_indices(n_dates, k=1)
    band = (tyr[i2] - tyr[i1]) <= float(duration) / 365.25
    i1, i2 = np.ascontiguousarray(i1[band]), np.ascontiguousarray(i2[band])
    wgt = 1.0 / np.maximum(tyr[i2] - tyr[i1], 1e-6)

    # the later date of a pair goes first: the pairs of a date then come in the
    # order of the pair list
    aptr, apair = fit1d_adjacency(np.stack([i2, i1], axis=1), n_dates)

    # three standard errors, by the degrees of freedom of the trend fit: the error
    # of a fit to few dates is itself uncertain (Student's distribution)
    quantile = stdtrit(np.maximum(np.arange(n_dates + 1), 1), ndtr(3.0))

    # The pixels are independent and go in batches of a quarter of the chunk
    # size (8 bytes per date and pixel, complex64), each taken from the date
    # blocks where they lie: the task holds its input, the float32 result and
    # the arrays of one batch.
    n_pix = ny * nx
    out = np.empty((n_dates, n_pix), dtype=np.float32)
    step = max(1, int(get_dask_chunk_size_mb() * 2**20 // 4 // (n_dates * 8)))
    for start in range(0, n_pix, step):
        cols = slice(start, min(start + step, n_pix))
        series = _block_series(blocks, cols, dtype=np.complex64)
        ok = np.abs(series) > 0
        with np.errstate(invalid='ignore', divide='ignore'):
            phi = np.where(ok, np.angle(series), 0.0).astype(np.float64)
        out[:, cols] = _unwrap3d_dates_kernel(
            phi, ok, i1, i2, wgt, aptr, apair, tyr, int(max_iter), int(search),
            float(duration) / 365.25, quantile, float(short_days) / 365.25, int(n_short), int(min_disagree),
            int(min_dates), int(n_trend))
    return out.reshape(n_dates, ny, nx)
