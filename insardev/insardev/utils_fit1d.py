# ----------------------------------------------------------------------------
# insardev
#
# This file is part of the InSARdev project: https://github.com/AlexeyPechnikov/InSARdev
#
# Copyright (c) 2025, Alexey Pechnikov
#
# See the LICENSE file in the insardev directory for license terms.
# Professional use requires an active per-seat subscription at: https://patreon.com/pechnikov
# ----------------------------------------------------------------------------
import numba as _numba
import numpy as np
import threading as _threading
import collections.abc as _abc
import time
import warnings
from .BatchCore import BatchCore
from . import utils_xarray
from .utils_calendar import calendar_years
from .utils_circular import wrap_phase
from .utils_dask import graph_check, keep_after
from .utils_sweep import _TileSource, _sweep_check, _tile_close, _tile_limit, _tile_read, _tile_window

# pixels a tile: the loops over a tile's pixels are innermost, so the compiler vectorises them
_TILE = 64
# L1-IRLS: iterations and the residual floor of the weights 1 / |r|; the floor of the check's scales too (radians)
_N_IRLS = 5
_EPS_IRLS = 0.1
# the check of the pairs no loop locates: the L1-IRLS solves of its reference series
_N_CHECK = 3


@_numba.njit(nogil=True, cache=True)
def _fit1d_band_solve(B, b, x, n, bw):
    """The banded Cholesky of the first n rows of B in place (B[i, m] holds L[i, i - m], band bw) and the solve of
    L L' x = b. False when a pivot is not positive. n and bw are int64 (a jitted caller passes typed int64 values, never an
    int literal)."""
    for i in range(n):
        for m in range(min(i, bw), -1, -1):
            c_ = i - m
            acc = B[i, m]
            lo = i - bw if i - bw > c_ - bw else c_ - bw
            if lo < 0:
                lo = 0
            for q in range(lo, c_):
                acc -= B[i, i - q] * B[c_, c_ - q]
            if m == 0:
                if not acc > 0.0:
                    return False
                B[i, 0] = np.sqrt(acc)
            else:
                B[i, m] = acc / B[c_, 0]
    for i in range(n):
        acc = b[i]
        lo = i - bw if i - bw > 0 else 0
        for q in range(lo, i):
            acc -= B[i, i - q] * x[q]
        x[i] = acc / B[i, 0]
    for i in range(n - 1, -1, -1):
        acc = x[i]
        hi = i + bw if i + bw < n - 1 else n - 1
        for q in range(i + 1, hi + 1):
            acc -= B[q, q - i] * x[q]
        x[i] = acc / B[i, 0]
    return True


@_numba.njit(nogil=True, cache=True)
def _fit1d_median(buf, n):
    """The median of the first n values of buf (n int64; a jitted caller passes a typed int64, never an int literal)."""
    v = np.sort(buf[:n])
    return 0.5 * (v[(n - 1) // 2] + v[n // 2])


@_numba.njit(nogil=True, cache=True)
def _fit1d_groups(w0, ref, rep, n_p, n_d, k, parent, used, pin, root):
    """The groups of connected dates of the pairs of positive w0 (union-find into parent; used, pin and root per date).
    Returns the number of groups, -1 when the pairs are no more than k."""
    neff = 0
    for p in range(n_p):
        if w0[p] > 0.0:
            neff += 1
    if neff <= k:
        return -1
    for d in range(n_d):
        parent[d] = d
        used[d] = False
    for p in range(n_p):
        if w0[p] > 0.0:
            a_ = ref[p]
            c_ = rep[p]
            used[a_] = True
            used[c_] = True
            while parent[a_] != a_:
                a_ = parent[a_]
            while parent[c_] != c_:
                c_ = parent[c_]
            if a_ != c_:
                if a_ < c_:
                    parent[c_] = a_
                else:
                    parent[a_] = c_
    ng = 0
    for d in range(n_d):
        r_ = d
        while parent[r_] != r_:
            r_ = parent[r_]
        root[d] = r_
        # the first date of a group is its root (the smallest index); a date no used pair touches is fixed too
        pin[d] = (not used[d]) or r_ == d
        if used[d] and r_ == d:
            ng += 1
    return ng


@_numba.njit(nogil=True, cache=True)
def _fit1d_dates_solve(yv, wv, ref, rep, n_p, n_d, bw, pin, B, b, x):
    """The per-date series x of the pairs yv of positive weight wv: one weighted least-squares solve, the dates of pin fixed at
    0. False when a pivot is not positive."""
    for d in range(n_d):
        b[d] = 0.0
        for m in range(bw + 1):
            B[d, m] = 0.0
    for p in range(n_p):
        w = wv[p]
        if w > 0.0:
            a_ = ref[p]
            c_ = rep[p]
            lo = a_ if a_ < c_ else c_
            hi = c_ if a_ < c_ else a_
            B[a_, 0] += w
            B[c_, 0] += w
            B[hi, hi - lo] -= w
            b[c_] += w * yv[p]
            b[a_] -= w * yv[p]
    for d in range(n_d):
        if pin[d]:
            b[d] = 0.0
            B[d, 0] = 1.0
            for m in range(1, bw + 1):
                B[d, m] = 0.0
                if d + m < n_d:
                    B[d + m, m] = 0.0
    return _fit1d_band_solve(B, b, x, n_d, bw)


@_numba.njit(nogil=True, cache=True)
def _fit1d_series(yv, w0, ref, rep, n_p, n_d, bw, pin, B, b, x, wv):
    """Step 1 of _fit1d_lane(): the per-date series x by _N_IRLS L1-IRLS solves. False when a pivot is not positive."""
    # step 1: the per-date series, L1-IRLS
    for it in range(_N_IRLS):
        for p in range(n_p):
            if it == 0 or not w0[p] > 0.0:
                wv[p] = w0[p]
            else:
                ar = abs(yv[p] - (x[rep[p]] - x[ref[p]]))
                wv[p] = w0[p] / (ar if ar > _EPS_IRLS else _EPS_IRLS)
        if not _fit1d_dates_solve(yv, wv, ref, rep, n_p, n_d, bw, pin, B, b, x):
            return False
    return True


@_numba.njit(nogil=True, cache=True)
def _fit1d_model(x, used, root, ng, n_d, k, Gs, hc, use_prior, lam_scale, gsum, xsum, cnt, M, L, rhs, z, th, gc):
    """Step 2 of _fit1d_lane(): the model over the dates of the series x, each group centred. False when refused."""
    # step 2: the model over the dates, each group centred on its own means
    for d in range(n_d):
        cnt[d] = 0.0
        xsum[d] = 0.0
        for q in range(k):
            gsum[d, q] = 0.0
    n_used = 0
    for d in range(n_d):
        if used[d]:
            r_ = root[d]
            cnt[r_] += 1.0
            xsum[r_] += x[d]
            for q in range(k):
                gsum[r_, q] += Gs[d, q]
            n_used += 1
    for a in range(k):
        rhs[a] = 0.0
        for c in range(k):
            M[a, c] = 0.0
    for d in range(n_d):
        if used[d]:
            r_ = root[d]
            xc = x[d] - xsum[r_] / cnt[r_]
            for q in range(k):
                gc[q] = Gs[d, q] - gsum[r_, q] / cnt[r_]
            for a in range(k):
                rhs[a] += gc[a] * xc
                for c in range(a + 1):
                    M[a, c] += gc[a] * gc[c]
    dof = n_used - ng - k
    if dof < 1:
        dof = 1
    lam = 0.0
    for pas in range(2 if use_prior else 1):
        for a in range(k):
            for c in range(a + 1):
                acc = M[a, c]
                if a == hc and c == hc:
                    acc += lam
                for q in range(c):
                    acc -= L[a, q] * L[c, q]
                if a == c:
                    if not acc > 0.0:
                        return False
                    L[a, a] = np.sqrt(acc)
                else:
                    L[a, c] = acc / L[c, c]
        for a in range(k):
            acc = rhs[a]
            for q in range(a):
                acc -= L[a, q] * z[q]
            z[a] = acc / L[a, a]
        for a in range(k - 1, -1, -1):
            acc = z[a]
            for q in range(a + 1, k):
                acc -= L[q, a] * th[q]
            th[a] = acc / L[a, a]
        if use_prior and pas == 0:
            s2 = 0.0
            for d in range(n_d):
                if used[d]:
                    r_ = root[d]
                    rd = x[d] - xsum[r_] / cnt[r_]
                    for q in range(k):
                        rd -= (Gs[d, q] - gsum[r_, q] / cnt[r_]) * th[q]
                    s2 += rd * rd
            lam = s2 / dof * lam_scale
    for a in range(k):
        if not np.isfinite(th[a]):
            return False
    return True


@_numba.njit(nogil=True, cache=True)
def _fit1d_lane(yv, w0, ref, rep, n_p, n_d, bw, k, Gs, hc, use_prior, lam_scale, parent, used, pin, root, B, b, x, wv,
                gsum, xsum, cnt, M, L, rhs, z, th, gc):
    """
    The estimator of one pixel on its pairs of positive weight w0 (their count must exceed k). The groups of dates (the
    connected parts of the network, union-find: root, used), step 1 the per-date series x (the weighted least squares of
    the pairs on their dates with _N_IRLS L1-IRLS solves, weights w0 / max(|r|, _EPS_IRLS), a banded Cholesky of the
    network Laplacian in date order, the first date of every group fixed at 0), step 2 the model th over the dates (every
    date weighted equally, each group centred on its own means, the height column shrunk by sigma^2 * lam_scale when
    use_prior). False: refused (too few pairs, or a pivot that is not positive).
    """
    ng = _fit1d_groups(w0, ref, rep, n_p, n_d, k, parent, used, pin, root)
    if ng < 0:
        return False
    if not _fit1d_series(yv, w0, ref, rep, n_p, n_d, bw, pin, B, b, x, wv):
        return False
    return _fit1d_model(x, used, root, ng, n_d, k, Gs, hc, use_prior, lam_scale, gsum, xsum, cnt, M, L, rhs, z, th, gc)


@_numba.njit(nogil=True, cache=True)
def _fit1d_slots(n_p):
    """The size of the label table of _fit1d_unlocated(): the power of two of at least twice the pairs n_p."""
    n = 1
    while n < 2 * n_p:
        n *= 2
    return n


@_numba.njit(nogil=True, cache=True)
def _fit1d_unlocated(n_d, n_p, ref, rep, w0, aptr, apair, isbr, cls, order, up, acc, lab, slot):
    """
    The pairs of positive weight w0 whose cycle the loops cannot locate. isbr[p]: a bridge (in no closed loop: nothing
    checks it). cls[p]: the class of a pair in a cut of two pairs (removing one other pair makes it a bridge: the two share
    all their loops, so a loop's closure shows a cycle on one of them but cannot say which), the smallest pair index of the
    class, -1 for every other pair. Two pairs of the same two dates count as two pairs.

    One pass over the network: every pair outside a spanning forest closes one loop with the forest and gets its own 64-bit
    label; a pair of the forest gets the XOR of the labels of the loops through it, summed from the leaves to the root. A
    pair in no loop has the label 0, and two pairs have the same label where the same loops go through both. The labels
    are the splitmix64 numbers of the pair indices, the same on every call: nonzero and all different, and two
    different sets of loops share an XOR with a probability of 2^-64. aptr, apair: the pairs of every date
    (fit1d_adjacency()). Scratch: order (n_d,) the dates from the roots outwards, up (n_d,) the forest pair of a date towards
    its root, acc (n_d,) and lab (n_p,) uint64, slot (a power of two above n_p) the hash table of the labels.
    """
    for p in range(n_p):
        isbr[p] = False
        cls[p] = -1
        lab[p] = 0
    for d in range(n_d):
        up[d] = -2
        acc[d] = 0
    n = 0
    h = 0
    for s in range(n_d):
        if up[s] != -2:
            continue
        up[s] = -1
        order[n] = s
        n += 1
        while h < n:
            v = order[h]
            h += 1
            for q in range(aptr[v], aptr[v + 1]):
                p = apair[q]
                if w0[p] > 0.0:
                    u = rep[p] if ref[p] == v else ref[p]
                    if up[u] == -2:
                        up[u] = p
                        order[n] = u
                        n += 1
    for p in range(n_p):
        if w0[p] > 0.0 and up[ref[p]] != p and up[rep[p]] != p:
            z = np.uint64(p + 1) * np.uint64(0x9E3779B97F4A7C15)
            z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
            z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
            z = z ^ (z >> np.uint64(31))
            lab[p] = z
            acc[ref[p]] ^= z
            acc[rep[p]] ^= z
    for i in range(n - 1, -1, -1):
        v = order[i]
        p = up[v]
        if p >= 0:
            lab[p] = acc[v]
            acc[rep[p] if ref[p] == v else ref[p]] ^= acc[v]
    # the pairs in index order: the first pair of a label is the class of the others
    for i in range(slot.shape[0]):
        slot[i] = -1
    for p in range(n_p):
        if not w0[p] > 0.0:
            continue
        if lab[p] == 0:
            isbr[p] = True
            continue
        i = np.int64(lab[p] & np.uint64(slot.shape[0] - 1))
        while slot[i] >= 0 and lab[slot[i]] != lab[p]:
            i = (i + 1) % slot.shape[0]
        if slot[i] < 0:
            slot[i] = p
        else:
            cls[p] = slot[i]
            cls[slot[i]] = slot[i]


@_numba.njit(nogil=True, cache=True)
def _fit1d_frame_solve(yh, wv, cref, crep, n_p, m, bw, lrhs, lw, B, b, x):
    """The series x of the m used dates in time order from the pairs (date indices cref, crep, weights wv, 0 = out) and the
    links x[i + 1] - x[i] = lrhs[i] (weights lw), the first date fixed at 0. False when a pivot is not positive. n_p, m and
    bw are int64 (a jitted caller passes typed int64 values, never an int literal)."""
    for d in range(m):
        b[d] = 0.0
        for q in range(bw + 1):
            B[d, q] = 0.0
    for p in range(n_p):
        w = wv[p]
        if w > 0.0:
            a_ = cref[p]
            c_ = crep[p]
            lo = a_ if a_ < c_ else c_
            hi = c_ if a_ < c_ else a_
            B[a_, 0] += w
            B[c_, 0] += w
            B[hi, hi - lo] -= w
            b[c_] += w * yh[p]
            b[a_] -= w * yh[p]
    for e in range(m - 1):
        w = lw[e]
        if w > 0.0:
            B[e, 0] += w
            B[e + 1, 0] += w
            B[e + 1, 1] -= w
            b[e] -= w * lrhs[e]
            b[e + 1] += w * lrhs[e]
    b[0] = 0.0
    B[0, 0] = 1.0
    for q in range(1, bw + 1):
        if q < m:
            B[q, q] = 0.0
    return _fit1d_band_solve(B, b, x, m, bw)


@_numba.njit(nogil=True, cache=True)
def _fit1d_kernel(y, g, has_w, ref, rep, bw, Gs, A, gscale, hc, use_prior, lam_scale, aptr, apair, br_net, cls_net,
                  th_out, rmse_out):
    """
    The estimator of fit1d() per pixel, float64 inside. y (n_p, N) the pair phases (NaN refuses the pixel: all pairs or
    nothing), g (n_p, N) the correlation when has_w (the weight is w0 = min(g, 0.999)^2), ref and rep (n_p,) the pairs'
    date indices in time order, bw the band of the network (the largest rep - ref), Gs (n_d, k) the per-date design scaled
    by gscale (column 0 the rate), A (n_p, k) the pair design (unscaled, for rmse), hc the height column,
    lam_scale = 1 / (dh_prior * gscale[hc])^2, aptr and apair the adjacency of the pair list, br_net and cls_net the
    bridges and the two-pair-cut classes of the whole pair list (_fit1d_unlocated()).

    The pairs a pixel uses are those of positive w0 (n_eff of them, which must exceed k). The model is _fit1d_lane() on
    them. A cycle on a pair inside the loops is absorbed by its L1-IRLS; a cycle on a pair the loops cannot locate is
    checked against the pixel's own motion and the pair is skipped when it does not fit:

    - the pairs checked: the bridges of the pixel's pairs, and the pairs of every two-pair-cut class whose sum of |residual
      against the series| is a half cycle or more (the closure of their loops shows a cycle it cannot place);
    - the reference: the rate and the other columns of the model fitted WITHOUT the checked pairs (the rate of the filled
      stretches; a slip on a checked pair never enters the reference it is judged against), the other columns removed from
      the pairs; the series of the used dates in time order from the unchecked pairs plus a link between every two
      time-neighbouring dates, x[i + 1] - x[i] = the reference rate times their time step, each group and gap included;
      pairs weighted w0 / s_p^2 and links 1 / (2 s_e^2) (s_p = 1.4826 median |residual| sqrt(w0) of the unchecked pairs
      against the series, s_e = 1.4826 median |series - model| about each group's mean, floors _EPS_IRLS, 3 values at
      least), _N_CHECK L1-IRLS solves;
    - a checked pair is used when its residual against that reference is within half a cycle (|r| < pi: the nearest
      whole cycle is zero), else skipped: it gets no weight, and a skipped bridge splits its group into two centred
      groups. The pair is never corrected by whole cycles. With a skipped pair the model is _fit1d_lane() again on the
      pairs kept; that solve refusing refuses the pixel (no more kept pairs than k).
    - when the pairs left out (checked, or skipped) are all bridges, the series is not solved again: removing a bridge only
      splits its group, whose series stays the same up to a constant the centring removes; the groups and the model are
      redone (the same model, to rounding). A pixel with fewer than 4 used dates, or whose reference cannot be
      solved, keeps the model of all its pairs.

    Writes th_out (k, N) unscaled and rmse_out, the w0-weighted RMS of the kept pairs' residual against the model,
    n / (n - k) inflated (n the kept pairs); NaN for a refused pixel.
    """
    n_p, N = y.shape
    n_d, k = Gs.shape
    bwf = bw if bw > 2 else 2
    B = np.zeros((n_d, bwf + 1))
    b = np.zeros(n_d)
    xl = np.zeros(n_d)
    x2 = np.zeros(n_d)
    xf = np.zeros(n_d)
    zd = np.zeros(n_d)
    yv = np.zeros(n_p)
    yh = np.zeros(n_p)
    w0 = np.zeros(n_p)
    wl = np.zeros(n_p)
    wb = np.zeros(n_p)
    wv = np.zeros(n_p)
    parent = np.zeros(n_d, np.int64)
    used = np.zeros(n_d, np.bool_)
    pin = np.zeros(n_d, np.bool_)
    root = np.zeros(n_d, np.int64)
    parent2 = np.zeros(n_d, np.int64)
    used2 = np.zeros(n_d, np.bool_)
    pin2 = np.zeros(n_d, np.bool_)
    root2 = np.zeros(n_d, np.int64)
    gsum = np.zeros((n_d, k))
    xsum = np.zeros(n_d)
    cnt = np.zeros(n_d)
    M = np.zeros((k, k))
    L = np.zeros((k, k))
    rhs = np.zeros(k)
    z = np.zeros(k)
    th = np.zeros(k)
    th2 = np.zeros(k)
    thh = np.zeros(k)
    gc = np.zeros(k)
    order = np.zeros(n_d, np.int64)
    up = np.zeros(n_d, np.int64)
    acc = np.zeros(n_d, np.uint64)
    lab = np.zeros(n_p, np.uint64)
    slot = np.zeros(_fit1d_slots(n_p), np.int64)
    isbr_px = np.zeros(n_p, np.bool_)
    cls_px = np.zeros(n_p, np.int64)
    last_used = np.zeros(n_p, np.bool_)
    have_last = False
    chk = np.zeros(n_p, np.bool_)
    skp = np.zeros(n_p, np.bool_)
    csum = np.zeros(n_p)
    cidx = np.zeros(n_d, np.int64)
    cdate = np.zeros(n_d, np.int64)
    cref = np.zeros(n_p, np.int64)
    crep = np.zeros(n_p, np.int64)
    lrhs = np.zeros(n_d)
    lw = np.zeros(n_d)
    buf = np.zeros(max(n_p, n_d) + 1)
    for j in range(N):
        for q in range(k):
            th_out[q, j] = np.nan
        rmse_out[j] = np.nan
        ok = True
        wsum0 = 0.0
        neff = 0
        for p in range(n_p):
            v = y[p, j]
            if v != v:
                ok = False
                break
            yv[p] = v
            if has_w:
                gv = np.float64(g[p, j])
                if not np.isfinite(gv) or gv < 0.0:
                    gv = 0.0
                elif gv > 0.999:
                    gv = 0.999
                w0[p] = gv * gv
            else:
                w0[p] = 1.0
            wsum0 += w0[p]
            if w0[p] > 0.0:
                neff += 1
        if not ok or not wsum0 > 0.0 or neff <= k:
            continue
        # the bridges and the two-pair-cut classes of the pixel's own pairs (kept while the pairs used repeat)
        isbr = br_net
        cls = cls_net
        if neff != n_p:
            same = have_last
            if same:
                for p in range(n_p):
                    if (w0[p] > 0.0) != last_used[p]:
                        same = False
                        break
            if not same:
                _fit1d_unlocated(n_d, n_p, ref, rep, w0, aptr, apair, isbr_px, cls_px, order, up, acc, lab, slot)
                for p in range(n_p):
                    last_used[p] = w0[p] > 0.0
                have_last = True
            isbr = isbr_px
            cls = cls_px
        if not _fit1d_lane(yv, w0, ref, rep, n_p, n_d, bw, k, Gs, hc, use_prior, lam_scale, parent, used, pin, root, B, b,
                           xl, wv, gsum, xsum, cnt, M, L, rhs, z, th, gc):
            continue
        # the pairs checked: the bridges, and the two-pair-cut classes whose closure is a half cycle or more
        for p in range(n_p):
            chk[p] = isbr[p]
            csum[p] = 0.0
        for p in range(n_p):
            if cls[p] >= 0 and w0[p] > 0.0:
                csum[cls[p]] += abs(yv[p] - (xl[rep[p]] - xl[ref[p]]))
        for p in range(n_p):
            if cls[p] >= 0 and w0[p] > 0.0 and csum[cls[p]] >= np.pi:
                chk[p] = True
        nchk = 0
        for p in range(n_p):
            if w0[p] > 0.0 and chk[p]:
                nchk += 1
        # int64, never an int literal: m, bwc and nq go to _fit1d_frame_solve and _fit1d_median (one signature each)
        m = np.int64(0)
        for d in range(n_d):
            if used[d]:
                cidx[d] = m
                cdate[m] = d
                m += 1
        if nchk > 0 and m >= 4:
            # the reference rate and columns: the model without the checked pairs (the filled stretches)
            for q in range(k):
                thh[q] = th[q]
            for p in range(n_p):
                wl[p] = 0.0 if chk[p] else w0[p]
            allbr = True
            for p in range(n_p):
                if w0[p] > 0.0 and chk[p] and not isbr[p]:
                    allbr = False
            if allbr:
                # bridges only: removing a bridge splits its group, whose series stays the same up to a constant the
                # centring removes, so only the groups and the model are redone
                ng2 = _fit1d_groups(wl, ref, rep, n_p, n_d, k, parent2, used2, pin2, root2)
                if ng2 >= 0 and _fit1d_model(xl, used2, root2, ng2, n_d, k, Gs, hc, use_prior, lam_scale, gsum, xsum, cnt, M, L,
                                             rhs, z, th2, gc):
                    for q in range(k):
                        thh[q] = th2[q]
            elif _fit1d_lane(yv, wl, ref, rep, n_p, n_d, bw, k, Gs, hc, use_prior, lam_scale, parent2, used2, pin2, root2, B,
                             b, x2, wv, gsum, xsum, cnt, M, L, rhs, z, th2, gc):
                for q in range(k):
                    thh[q] = th2[q]
            # the time frame: the used dates in time order, the pairs without the reference's other columns
            bwc = np.int64(2)
            for p in range(n_p):
                if w0[p] > 0.0:
                    cref[p] = cidx[ref[p]]
                    crep[p] = cidx[rep[p]]
                    sp_ = abs(crep[p] - cref[p])
                    if sp_ > bwc:
                        bwc = sp_
                    hh = 0.0
                    for q in range(1, k):
                        hh += (Gs[rep[p], q] - Gs[ref[p], q]) * thh[q]
                    yh[p] = yv[p] - hh
            nq = np.int64(0)
            for p in range(n_p):
                if w0[p] > 0.0 and not chk[p]:
                    buf[nq] = abs(yv[p] - (xl[rep[p]] - xl[ref[p]])) * np.sqrt(w0[p])
                    nq += 1
            s_p = _EPS_IRLS
            if nq >= 3:
                s_p = max(1.4826 * _fit1d_median(buf, nq), _EPS_IRLS)
            for d in range(n_d):
                cnt[d] = 0.0
                xsum[d] = 0.0
            for i in range(m):
                d = cdate[i]
                mod = 0.0
                for q in range(k):
                    mod += Gs[d, q] * th[q]
                zd[i] = xl[d] - mod
                cnt[root[d]] += 1.0
                xsum[root[d]] += zd[i]
            nq = np.int64(0)
            for i in range(m):
                r_ = root[cdate[i]]
                if cnt[r_] >= 2.0:
                    buf[nq] = abs(zd[i] - xsum[r_] / cnt[r_])
                    nq += 1
            s_e = _EPS_IRLS
            if nq >= 3:
                s_e = max(1.4826 * _fit1d_median(buf, nq), _EPS_IRLS)
            for i in range(m - 1):
                lrhs[i] = thh[0] * (Gs[cdate[i + 1], 0] - Gs[cdate[i], 0])
            lwb = 1.0 / (2.0 * s_e * s_e)
            for p in range(n_p):
                wb[p] = w0[p] / (s_p * s_p)
            # the reference series: the unchecked pairs and the links, L1-IRLS
            okf = True
            for it in range(_N_CHECK):
                for p in range(n_p):
                    if not w0[p] > 0.0 or chk[p]:
                        wv[p] = 0.0
                    elif it == 0:
                        wv[p] = wb[p]
                    else:
                        ar = abs(yh[p] - (xf[crep[p]] - xf[cref[p]]))
                        wv[p] = wb[p] / (ar if ar > _EPS_IRLS else _EPS_IRLS)
                for e in range(m - 1):
                    if it == 0:
                        lw[e] = lwb
                    else:
                        ar = abs(xf[e + 1] - xf[e] - lrhs[e])
                        lw[e] = lwb / (ar if ar > _EPS_IRLS else _EPS_IRLS)
                if not _fit1d_frame_solve(yh, wv, cref, crep, n_p, m, bwc, lrhs, lw, B, b, xf):
                    okf = False
                    break
            if okf:
                # a checked pair is used when it fits the reference within half a cycle, else skipped
                nskip = 0
                for p in range(n_p):
                    skp[p] = False
                    if w0[p] > 0.0 and chk[p]:
                        r = yh[p] - (xf[crep[p]] - xf[cref[p]])
                        if not abs(r) < np.pi:
                            skp[p] = True
                            nskip += 1
                if nskip > 0:
                    skbr = True
                    for p in range(n_p):
                        if skp[p]:
                            w0[p] = 0.0
                            if not isbr[p]:
                                skbr = False
                    if skbr:
                        # bridges only skipped: the series stays, the groups and the model are redone (as above)
                        ng3 = _fit1d_groups(w0, ref, rep, n_p, n_d, k, parent, used, pin, root)
                        if ng3 < 0 or not _fit1d_model(xl, used, root, ng3, n_d, k, Gs, hc, use_prior, lam_scale, gsum, xsum,
                                                       cnt, M, L, rhs, z, th, gc):
                            continue
                    elif not _fit1d_lane(yv, w0, ref, rep, n_p, n_d, bw, k, Gs, hc, use_prior, lam_scale, parent, used, pin,
                                         root, B, b, xl, wv, gsum, xsum, cnt, M, L, rhs, z, th, gc):
                        continue
        s = 0.0
        ws = 0.0
        nn = 0
        for p in range(n_p):
            if w0[p] > 0.0:
                r = yv[p]
                for q in range(k):
                    r -= A[p, q] * th[q] / gscale[q]
                s += w0[p] * r * r
                ws += w0[p]
                nn += 1
        if nn <= k:
            continue
        rmse_out[j] = np.sqrt(max(s / max(ws, 1e-12), 0.0) * (nn / (nn - k)))
        for q in range(k):
            th_out[q, j] = th[q] / gscale[q]


def fit1d_adjacency(dates, n_dates):
    """
    The pairs of every date of a pair network: (aptr, apair) int64, the pairs touching date d are apair[aptr[d]:aptr[d+1]].

    Parameters
    ----------
    dates : np.ndarray
        (n_pairs, 2) int64 reference and repeat date indices of the pairs (fit1d_pair_dates()).
    n_dates : int
        The number of dates.

    Returns
    -------
    tuple
        aptr (n_dates + 1,) and apair (2 n_pairs,).

    Examples
    --------
    >>> aptr, apair = fit1d_adjacency(np.array([[0, 1], [1, 2], [0, 2]]), 3)
    """
    dates = np.asarray(dates, np.int64)
    ends = np.concatenate([dates[:, 0], dates[:, 1]])
    pairs = np.concatenate([np.arange(len(dates)), np.arange(len(dates))])
    order = np.argsort(ends, kind='stable')
    aptr = np.zeros(n_dates + 1, np.int64)
    np.add.at(aptr, ends + 1, 1)
    return np.cumsum(aptr), np.ascontiguousarray(pairs[order]).astype(np.int64)


def fit1d_unlocated_pairs(dates, n_dates):
    """
    The pairs of a network whose unwrapping cycle the closed loops cannot locate: the bridges (in no closed loop) and the
    two-pair-cut classes (pairs that share all their loops: a loop's closure shows a cycle on one of them but not which).

    Parameters
    ----------
    dates : np.ndarray
        (n_pairs, 2) int64 reference and repeat date indices of the pairs (fit1d_pair_dates()).
    n_dates : int
        The number of dates.

    Returns
    -------
    tuple
        bridge (n_pairs,) bool and cls (n_pairs,) int64, the class of a pair in a two-pair cut (the smallest pair index of
        the class), -1 for every other pair.

    Examples
    --------
    >>> bridge, cls = fit1d_unlocated_pairs(np.array([[0, 1], [1, 2], [0, 2], [2, 3]]), 4)
    """
    dates = np.asarray(dates, np.int64)
    n_p = dates.shape[0]
    aptr, apair = fit1d_adjacency(dates, n_dates)
    br = np.zeros(n_p, np.bool_)
    cls = np.full(n_p, -1, np.int64)
    _fit1d_unlocated(n_dates, n_p, np.ascontiguousarray(dates[:, 0]), np.ascontiguousarray(dates[:, 1]), np.ones(n_p),
                     aptr, apair, br, cls, np.zeros(n_dates, np.int64), np.zeros(n_dates, np.int64),
                     np.zeros(n_dates, np.uint64), np.zeros(n_p, np.uint64), np.zeros(_fit1d_slots(n_p), np.int64))
    return br, cls


def fit1d_pairs(data, A, dates, G, weight=None, dh_prior=None, dh_col=None):
    """
    The estimator of Batch.fit1d() on per-PAIR unwrapped phase: the model fitted to the per-date series the pairs give, every
    date weighted equally (_fit1d_kernel), so the result is set by the dates, not by which pairs were formed.

    Per pixel, step 1 solves the per-date series from the pairs it uses (those of positive weight, n_eff of them, which must
    exceed k): weighted least squares, the weight the correlation squared bounded at 0.999 (the Cramer-Rao weight
    gamma^2 / (1 - gamma^2) is unbounded and lets one pair decide a low-correlation pixel), with five L1-IRLS iterations
    (weights w0 / max(|r|, 0.1)) that absorb an unwrapping cycle on a pair of a closed loop. Step 2 fits the per-date design G
    to that series with equal weights per date; where the pixel's network splits into groups, each group's dates are
    centred on the group's own means, so every group's date weights sum to zero and the model is a weighted sum of the pair
    differences (no level is fitted). With dh_prior (the height's sigma, radians), a plain solve gives sigma^2 per pixel and
    a second solve shrinks the height column dh_col by lambda = sigma^2 / dh_prior^2.

    A pair whose cycle the loops cannot locate (a bridge of the pixel's pairs, or a pair of a two-pair cut whose loops do
    not close) is checked against the pixel's own motion: the series of the other pairs joined across every gap by the rate
    of the model fitted without the checked pairs. It is used when it fits that reference within half a cycle and skipped
    otherwise (never corrected); a skipped pair leaves the fit, and a skipped bridge splits its group into two centred groups
    (_fit1d_kernel). rmse is the base-weighted RMS of the kept pairs' residual against the model, n / (n - k) inflated. A
    pixel with a NaN pair is refused: all pairs or nothing. Float64 inside, one GIL-free call; the cost per pixel grows with
    n_dates * band^2 (band: the largest date span of a pair, in dates), about three times that for a pixel with a checked
    pair.

    Parameters
    ----------
    data : np.ndarray
        (n_pairs, ...) float32 unwrapped phase; NaN refuses the pixel.
    A : np.ndarray
        (n_pairs, k) pair design (fit1d_pair_design()): the rmse is taken on it.
    dates : np.ndarray
        (n_pairs, 2) int64 reference and repeat date indices of the pairs (fit1d_pair_dates()), in time order.
    G : np.ndarray
        (n_dates, k) per-date design (fit1d_date_design()): the columns whose differences are A's, the rate first.
    weight : np.ndarray or None
        Correlation of data's shape, or None for equal weights.
    dh_prior : float or None
        Sigma of the height prior in the height column's units; None for none.
    dh_col : int or None
        The height column (default: the last).

    Returns
    -------
    tuple
        theta (k, N) float64 and rmse (N,); NaN for a refused pixel.

    Examples
    --------
    >>> theta, rmse = fit1d_pairs(np.zeros((3, 4), np.float32), np.array([[1.0], [1.0], [2.0]]), np.array([[0, 1], [1, 2], [0, 2]]), np.array([[0.0], [1.0], [2.0]]))
    """
    n_p = data.shape[0]
    y = np.ascontiguousarray(np.asarray(data).reshape(n_p, -1), dtype=np.float32)
    N = y.shape[1]
    Am = np.ascontiguousarray(np.asarray(A, np.float64))
    Gm = np.asarray(G, np.float64)
    dates = np.asarray(dates, np.int64)
    k = Am.shape[1]
    if Gm.shape[1] != k:
        raise ValueError(f'fit1d: the per-date design has {Gm.shape[1]} columns, the pair design {k}')
    gscale = np.maximum(np.linalg.norm(Gm - Gm.mean(axis=0), axis=0), 1e-30)
    Gs = np.ascontiguousarray(Gm / gscale)
    hc = k - 1 if dh_col is None else int(dh_col)
    use_prior = bool(dh_prior) and 0 <= hc < k
    lam_scale = 1.0 / (float(dh_prior) ** 2 * gscale[hc] ** 2) if use_prior else 0.0
    has_w = weight is not None
    g = (np.ascontiguousarray(np.asarray(weight).reshape(n_p, -1), dtype=np.float32) if has_w
         else np.empty((0, 0), np.float32))
    if has_w and g.shape != y.shape:
        raise ValueError(f'fit1d: weight block {g.shape} differs from the data block {y.shape}')
    ref = np.ascontiguousarray(dates[:, 0])
    rep = np.ascontiguousarray(dates[:, 1])
    bw = int(np.abs(rep - ref).max()) if n_p else 0
    n_d = Gs.shape[0]
    aptr, apair = fit1d_adjacency(dates, n_d)
    br, cls = fit1d_unlocated_pairs(dates, n_d)
    th = np.empty((k, N))
    rmse = np.empty(N)
    _fit1d_kernel(y, g, has_w, ref, rep, bw, Gs, Am, gscale, hc, use_prior, lam_scale, aptr, apair, br, cls, th, rmse)
    return th, rmse


def acceleration_curve(cal, centre, slope):
    """
    The curve of the acceleration term on calendar years: (cal - centre)^2 - slope * (cal - centre), years^2.

    A model's acceleration a (radians per year^2) adds the phase a / 2 * curve. `centre` and `slope` are the two
    attributes of the model's `acceleration` variable, written by the fit: the mean of the fit's dates in calendar
    years (calendar_years()) and the slope of the least-squares line the fit took out of its parabola, so the curve
    is the fit's own on any date, less one constant. The constant cancels in every difference of two dates.

    Parameters
    ----------
    cal : np.ndarray
        Calendar years of the dates, calendar_years() of the day counts.
    centre : float
        The model's `acceleration` attribute `centre`, calendar years.
    slope : float
        The model's `acceleration` attribute `slope`, years.

    Returns
    -------
    np.ndarray
        Float64, years^2.

    Examples
    --------
    >>> q = acceleration_curve(calendar_years(np.array([19000.0, 19365.25])), 52.5, 0.0)
    """
    tt = np.asarray(cal, dtype=np.float64) - float(centre)
    return tt * tt - float(slope) * tt


def elevation_to_phase(baseline, wavelength, fac):
    """
    Perpendicular baseline to the height-to-phase factor: baseline / ((4 pi / wavelength) / fac).

    Parameters
    ----------
    baseline : np.ndarray
        Perpendicular baseline per observation, metres.
    wavelength : float
        Radar wavelength, metres.
    fac : float or np.ndarray
        Elevation-to-phase scale of the stack, from elevation_phase_approximate().

    Returns
    -------
    np.ndarray
        Height-to-phase factor per observation, radians per metre of height.

    Examples
    --------
    >>> e2p = elevation_to_phase(np.array([100.0, -50.0]), 0.0555, 1.0)
    """
    return baseline / ((4.0 * np.pi / wavelength) / fac)


def _asdask(a):
    """A dask array as it is; a numpy array as one block."""
    import dask.array as da
    return a if isinstance(a, da.Array) else da.asarray(a)


def _unpack(blocks, use_hgt, use_sea, use_acc):
    """The model's blocks of one YX block: vel, then hgt, sea and acc where they are used."""
    vel = blocks[0]
    i = 1
    hgt = sea = acc = None
    if use_hgt:
        hgt = blocks[i]
        i += 1
    if use_sea:
        sea = blocks[i]
        i += 1
    if use_acc:
        acc = blocks[i]
    return vel, hgt, sea, acc


def _predict_dates_block(*blocks, t, e2p, use_hgt, use_sea, t_cal=None, use_acc=False, q=None):
    """All dates of one YX block: the dates looped in numpy inside the one task. The annual term runs on t_cal (t when None),
    the acceleration term on the curve q (acceleration_curve())."""
    vel, hgt, sea, acc = _unpack(blocks, use_hgt, use_sea, use_acc)
    if sea is not None:
        # seasonal is NaN where its fit was not solved; as for height, a NaN contributes nothing instead of poisoning the pixel
        sea = np.nan_to_num(sea)
    out = np.empty((len(t),) + vel.shape, dtype=np.float32)
    for i in range(len(t)):
        phi = vel * float(t[i])
        if acc is not None:
            phi = phi + acc * float(0.5 * q[i])
        if e2p is not None:
            # height is NaN where no baseline was available; a NaN would poison the whole date
            phi = phi - np.nan_to_num(hgt) * float(e2p[i])
        if sea is not None:
            car = np.exp(2j * np.pi * float((t if t_cal is None else t_cal)[i]))
            phi = phi + (sea.real * car.real + sea.imag * car.imag)
        out[i] = phi
    return out


def _predict_pairs_block(*blocks, t_ref, t_rep, e2p, use_hgt, use_sea, cal_ref=None, cal_rep=None, use_acc=False, q_ref=None, q_rep=None):
    """All pairs of one YX block: the pairs looped in numpy inside the one task. The annual terms run on cal_ref, cal_rep (t_ref, t_rep when None),
    the acceleration term on the difference of the curves q_rep - q_ref (acceleration_curve())."""
    vel, hgt, sea, acc = _unpack(blocks, use_hgt, use_sea, use_acc)
    if sea is not None:
        # seasonal is NaN where its fit was not solved; as for height, a NaN contributes nothing instead of poisoning the pixel
        sea = np.nan_to_num(sea)
    out = np.empty((len(t_rep),) + vel.shape, dtype=np.float32)
    for i in range(len(t_rep)):
        # the pair convention, exactly fit1d's columns
        phi = vel * float(t_rep[i] - t_ref[i])
        if acc is not None:
            phi = phi + acc * float(0.5 * (q_rep[i] - q_ref[i]))
        if e2p is not None:
            phi = phi - np.nan_to_num(hgt) * float(e2p[i])
        if sea is not None:
            a_ref = (t_ref if cal_ref is None else cal_ref)[i]
            a_rep = (t_rep if cal_rep is None else cal_rep)[i]
            dcos = float(np.cos(2 * np.pi * a_rep) - np.cos(2 * np.pi * a_ref))
            dsin = float(np.sin(2 * np.pi * a_rep) - np.sin(2 * np.pi * a_ref))
            phi = phi + (sea.real * dcos + sea.imag * dsin)
        out[i] = phi
    return out


def _model_blockwise(kernel, n, vel, hgt, sea, acc, use_hgt, use_sea, **kw):
    """One kernel per YX block of the model, its chunks as they are; the n dates or pairs are one date block."""
    import dask.array as da
    arrays = [_asdask(vel)]
    if use_hgt:
        arrays.append(_asdask(hgt))
    if use_sea:
        arrays.append(_asdask(sea))
    if acc is not None:
        arrays.append(_asdask(acc))
    args = []
    for a in arrays:
        args += [a, 'yx']
    return da.blockwise(kernel, 'zyx', *args, new_axes={'z': n}, dtype=np.float32,
                        use_hgt=use_hgt, use_sea=use_sea, use_acc=acc is not None, **kw)


def predict_dates(vel, hgt, sea, t, e2p, t_cal=None, acc=None, q=None):
    """
    Modelled phase per DATE, one plane per date: vel*t - hgt*e2p + the annual term + acc/2*q.

    The per-date series of predict(), published as master*conj(date) so that it is the same radians
    displacement_los() converts: an SLC phase runs opposite to a pair in velocity and seasonal, and
    identical in height, whose per-date term +height*e2p already differences to -height*e2p per pair.
    The annual term is Re(seasonal*conj(car)) with car = exp(2j*pi*t_cal), on calendar years (calendar_years()).

    Parameters
    ----------
    vel : dask array or np.ndarray
        Velocity per pixel, radians per year, (y, x).
    hgt : dask array or np.ndarray or None
        Height per pixel, metres, (y, x); used only with e2p.
    sea : dask array or np.ndarray or None
        Complex annual term per pixel, (y, x); None when the model has none.
    t : np.ndarray
        Years of each date from the stack's origin date (the zero-baseline date), float64 (n,); the velocity term.
    e2p : np.ndarray or None
        Height-to-phase factor per date (n,); None leaves the height term out.
    t_cal : np.ndarray or None
        Calendar years of each date, calendar_years() of the day counts, float64 (n,); the annual term. None: the annual
        runs on t, right only where t is already calendar years.
    acc : dask array or np.ndarray or None
        Acceleration per pixel, radians per year^2, (y, x); None when the model has none.
    q : np.ndarray or None
        The acceleration's curve per date, acceleration_curve() of the calendar years, float64 (n,); with acc.

    Returns
    -------
    dask array
        Float32 (n, y, x) radians; the model's YX chunks, all dates in one block per YX block.

    Examples
    --------
    >>> planes = predict_dates(vel, hgt, sea, t, e2p)
    >>> planes = predict_dates(vel, hgt, sea, t, e2p, t_cal=calendar_years(np.array([0.0, 365.25])))
    >>> planes = predict_dates(vel, hgt, sea, t, e2p, acc=acc, q=acceleration_curve(calendar_years(np.array([0.0, 365.25])), 0.5, 0.0))
    """
    t = np.asarray(t, dtype=np.float64)
    e2p = None if e2p is None else np.asarray(e2p)
    t_cal = None if t_cal is None else np.asarray(t_cal, dtype=np.float64)
    q = None if acc is None else np.asarray(q, dtype=np.float64)
    return _model_blockwise(_predict_dates_block, len(t), vel, hgt, sea, acc, e2p is not None, sea is not None,
                            t=t, e2p=e2p, t_cal=t_cal, q=q)


def predict_pairs(vel, hgt, sea, t_ref, t_rep, e2p, cal_ref=None, cal_rep=None, acc=None, q_ref=None, q_rep=None):
    """
    Modelled phase per PAIR, one plane per pair: vel*(t_rep - t_ref) - hgt*e2p + the annual difference + acc/2*(q_rep - q_ref).

    The pair convention of fit1d(): the columns of its design, so the prediction subtracts from the
    pairs directly. The annual term is Re(seasonal)*dcos + Im(seasonal)*dsin, with the cosine and sine
    differences of the two epochs on calendar years (calendar_years()).

    Parameters
    ----------
    vel : dask array or np.ndarray
        Velocity per pixel, radians per year, (y, x).
    hgt : dask array or np.ndarray or None
        Height per pixel, metres, (y, x); used only with e2p.
    sea : dask array or np.ndarray or None
        Complex annual term per pixel, (y, x); None when the model has none.
    t_ref : np.ndarray
        Years of each pair's reference date, float64 (n,); the velocity term uses t_rep - t_ref, so no origin enters.
    t_rep : np.ndarray
        Years of each pair's repeat date, float64 (n,).
    e2p : np.ndarray or None
        Height-to-phase factor per pair (n,); None leaves the height term out.
    cal_ref, cal_rep : np.ndarray or None
        Calendar years of each pair's reference and repeat date, calendar_years() of the day counts, float64 (n,); the
        annual term. None: the annual runs on t_ref, t_rep, right only where those are already calendar years.
    acc : dask array or np.ndarray or None
        Acceleration per pixel, radians per year^2, (y, x); None when the model has none.
    q_ref, q_rep : np.ndarray or None
        The acceleration's curve at each pair's reference and repeat date, acceleration_curve() of the calendar years,
        float64 (n,); with acc.

    Returns
    -------
    dask array
        Float32 (n, y, x) radians; the model's YX chunks, all pairs in one block per YX block.

    Examples
    --------
    >>> planes = predict_pairs(vel, hgt, sea, t_ref, t_rep, e2p)
    >>> planes = predict_pairs(vel, hgt, sea, t_ref, t_rep, e2p, cal_ref=calendar_years(np.array([0.0])), cal_rep=calendar_years(np.array([365.25])))
    """
    t_ref = np.asarray(t_ref, dtype=np.float64)
    t_rep = np.asarray(t_rep, dtype=np.float64)
    e2p = None if e2p is None else np.asarray(e2p)
    cal_ref = None if cal_ref is None else np.asarray(cal_ref, dtype=np.float64)
    cal_rep = None if cal_rep is None else np.asarray(cal_rep, dtype=np.float64)
    q_ref = None if acc is None else np.asarray(q_ref, dtype=np.float64)
    q_rep = None if acc is None else np.asarray(q_rep, dtype=np.float64)
    return _model_blockwise(_predict_pairs_block, len(t_rep), vel, hgt, sea, acc, e2p is not None, sea is not None,
                            t_ref=t_ref, t_rep=t_rep, e2p=e2p, cal_ref=cal_ref, cal_rep=cal_rep, q_ref=q_ref, q_rep=q_rep)


def reference_plane(planes, index):
    """
    The series re-referenced to one of its planes: planes - planes[index] (the display choice of predict(ref=...)).

    Parameters
    ----------
    planes : dask array or np.ndarray
        Float32 (n, y, x) radians.
    index : int
        Position of the plane that reads zero.

    Returns
    -------
    dask array or np.ndarray
        The same shape; every difference between planes is unchanged.

    Examples
    --------
    >>> series = reference_plane(planes, 0)
    """
    return planes - planes[index]


def _mix_pairs_block(unw, vel, hgt, acc, e2p):
    """One block of mix_pairs(): the pairs of unw with their height term taken out, e2p the factors of these pairs."""
    out = np.array(unw, dtype=np.result_type(unw, np.float32))
    if e2p is not None:
        # height is NaN where no baseline was available: no term, as in the prediction
        hgt = np.nan_to_num(hgt)
        for i in range(len(e2p)):
            out[i] += hgt * float(e2p[i])
    out[:, np.isnan(vel) if acc is None else np.isnan(vel) | np.isnan(acc)] = np.nan
    return out


def mix_pairs(unw, vel, hgt, acc, e2p):
    """
    Per-pair displacement mixed with the unwrapped residual (Batch.mix()): the pairs with the height term of the model taken out.

    The prediction without the height term plus the residual against the prediction with it. The rate, the annual and the
    acceleration are in both predictions and cancel, so unw + hgt*e2p is left (the height term of predict_pairs() is
    -hgt*e2p) and no prediction is built. NaN where the model holds no solution: a NaN velocity or acceleration; a NaN
    height adds nothing.

    Parameters
    ----------
    unw : dask array or np.ndarray
        Unwrapped pair phase, float32 (n, y, x).
    vel : dask array or np.ndarray
        Velocity per pixel, (y, x).
    hgt : dask array or np.ndarray or None
        Height per pixel, metres, (y, x); used only with e2p.
    acc : dask array or np.ndarray or None
        Acceleration per pixel, (y, x); None when the model has none.
    e2p : np.ndarray or None
        Height-to-phase factor per pair (n,); None returns the phase, NaN where the model holds no solution.

    Returns
    -------
    dask array
        Float32 (n, y, x) radians, no wrap, on the chunks of unw: one task per block of unw. A model on other y/x chunks is
        rechunked to those of unw.

    Examples
    --------
    >>> out = mix_pairs(unw, vel, hgt, None, e2p)
    """
    import dask.array as da
    from dask.base import tokenize
    from dask.highlevelgraph import HighLevelGraph
    unw = _asdask(unw)
    model = [None if a is None else _asdask(a).rechunk(unw.chunks[1:]) for a in (vel, None if e2p is None else hgt, acc)]
    e2p = None if e2p is None else np.asarray(e2p)
    inputs = [unw] + [a for a in model if a is not None]
    name = 'mix-pairs-' + tokenize(*(a.name for a in inputs), e2p)
    # a layer of plain tasks, not da.blockwise(): dask fuses blockwise layers, and the fused task of every pair block would
    # compute the model's block again
    dsk = {}
    z0 = 0
    for z, n in enumerate(unw.chunks[0]):
        fac = None if e2p is None else e2p[z0:z0 + n]
        z0 += n
        for iy in range(unw.numblocks[1]):
            for ix in range(unw.numblocks[2]):
                keys = [None if a is None else (a.name, iy, ix) for a in model]
                dsk[(name, z, iy, ix)] = (_mix_pairs_block, (unw.name, z, iy, ix), *keys, fac)
    graph = HighLevelGraph.from_collections(name, dsk, dependencies=inputs)
    return da.Array(graph, name, chunks=unw.chunks, dtype=np.result_type(unw.dtype, np.float32))


def mix_dates(data, full, disp):
    """
    Per-date displacement mixed with the complex residual: disp - angle(r * conj(mean_date r)), r = data*exp(1j*full).

    The per-pixel constant is divided out by the mean over the dates of the residual r (BatchComplex.mix()).

    Parameters
    ----------
    data : dask array or np.ndarray
        Complex64 (n, y, x) stack.
    full : dask array or np.ndarray
        Model prediction with the height term, float32 (n, y, x), radians.
    disp : dask array or np.ndarray
        Model prediction without the height term, float32 (n, y, x), radians.

    Returns
    -------
    dask array or np.ndarray
        Float32 (n, y, x) radians, wrapped to (-pi, pi] by the residual angle.

    Examples
    --------
    >>> out = mix_dates(data, full, disp)
    """
    import dask.array as da
    lib = da if any(isinstance(a, da.Array) for a in (data, full, disp)) else np
    resid = data * lib.exp(1j * full)
    cmean = lib.nanmean(resid, axis=0)
    return disp - lib.angle(resid * lib.conj(cmean)).astype(np.float32)


# ----------------------------------------------------------------------------------------------------------------------
# fit1d_network(): the PS network and level 1 on the date stack; level 2+ dropped.
# ----------------------------------------------------------------------------------------------------------------------

# The scan runs this much wider than the caller's max_dh/max_dv so that their
# range is entirely interior: a solution at 0.99 * max is found on its merits,
# not pinned against a boundary. Solutions landing in the guard band are
# rejected -- their truth is beyond the range and cannot be recovered.
_GUARD = 1.1


# The refinement after the lattice: `_ZOOM_LEVELS` finer lattices around the
# winner, each `_ZOOM_SUB` times finer than the one before and `_ZOOM_BOX`
# cells wide either side of it. sqrt(2) of a cell, because a winner that is
# one cell off in BOTH parameters -- the diagonal, where a fine step in one
# moves the best value of the other -- must still be inside the box. Two
# levels of five leave a cell twenty-five times finer than the coarse one,
# already far below what the noise on a single arc can resolve.
_ZOOM_SUB = 5


_ZOOM_BOX = 1.4


_ZOOM_LEVELS = 2


# A SEEDED fit -- the caller predicts the arc from the network -- is refined
# inside a fixed PHYSICAL tolerance, metres and mm/yr, not a multiple of the
# caller's lattice step: the prediction's error is set by the network's
# measurements, and a caller refining the grid must not tighten who survives.
_SEED_TOL_H = 8.0


_SEED_TOL_V = 4.0


# THE SMALLEST MATRIX PRODUCT ASKED OF BLAS (`_1d_gemm_rows`), as dates x
# candidates x arcs. Accelerate answers a small product with other kernels
# than a large one, and its last bits differ; a block of too few arcs is padded
# with zero arcs, so an arc's values do not depend on how many arcs shared its
# product, i.e. on the memory budget that cut the batches. The size is above the
# largest product that takes the small kernels; a product of one arc is a
# matrix-vector product and is padded too.
_GEMM_MINSIZE = 2 ** 15


# The most components one solve may return. It is the int8 label's capacity,
# not a preference: past 127 a label folds onto another and two unrelated
# datums read as one.
_MAX_COMPONENTS = 127


# Reweighting passes used to find arcs the network contradicts. The weights
# converge quickly because each pass only has to separate a heavy tail from a
# tight core, not to fit anything.
# A per-node sigma can collapse to zero when a node's few measurements happen
# to land identically, and a zero scale rejects everything else. The floor is
# this fraction of the scene's own scatter -- a scale cannot be finer than the
# measurement is. The SAME fraction on both halves of the solve: the two
# residuals are defined differently, because an arc is one equation in a joint
# system while a partner is a direct estimate, but nothing justifies judging
# them at different resolutions.
# THE FLOOR IS HUBER'S TUNING ON A CALIBRATED SCALE. A robust scale needs a
# lower bound only so a degenerate set cannot drive it to zero, and the MAD is
# already that scale: sigma = 1.4826 * MAD. Huber's constant is 1.345 sigma,
# which is 2 MAD, so the bound is stated in MADs and the constant is the one
# the estimator was designed around rather than a number chosen here.
#
# Set as a small FRACTION of the MAD it did real damage: the IRLS weight is
# `gamma / max(|r|, floor)`, so at a twentieth of a MAD a measurement sitting
# on the running centre outweighed one a MAD away by twenty to one and the
# estimate collapsed onto whichever happened to be nearest. On arcs it rejected
# twice as many as it should, and what it rejected was not outliers.
class _ThreadStats(_abc.MutableMapping):
    """The kernels' stats as PER-THREAD state (`_fit_stats`), so any dask
    shape is a valid one.

    A worker with more than one thread runs several blocks in one PROCESS, and
    a module-level dict is then shared by all of them: whatever the last block
    wrote is what the next one reads. That is a wrong answer whenever the two
    happen to be the same length and a crash when they are not, and neither is
    something a caller can be asked to avoid by choosing a different cluster --
    `threads_per_worker=2` exists so a worker can read while it computes.

    Every mapping operation resolves against the CALLING thread's dict, so the
    existing `_fit_stats[...]` call sites need no change; only the
    whole-dict assignments become `reset()`, since rebinding the attribute
    would swap the proxy out from under the other threads.
    """

    __slots__ = ('_tl',)

    def __init__(self):
        self._tl = _threading.local()

    @property
    def _d(self):
        d = getattr(self._tl, 'd', None)
        if d is None:
            d = {}
            self._tl.d = d
        return d

    def reset(self, mapping=None, **kw):
        d = dict(mapping) if mapping else {}
        d.update(kw)
        self._tl.d = d
        return self

    def __getitem__(self, k):
        return self._d[k]

    def __setitem__(self, k, v):
        self._d[k] = v

    def __delitem__(self, k):
        del self._d[k]

    def __iter__(self):
        return iter(self._d)

    def __len__(self):
        return len(self._d)

    def __repr__(self):
        return f'_ThreadStats({self._d!r})'


# DEBUG NUMBERS ARE REDUCED IN THE BLOCK THAT MADE THEM. A level's report is
# debug output; it never needs the values themselves. Shipping them made the
# node table grow with the ARC COUNT, and that table is handed to every later
# level's every block -- so on a large scene every worker received hundreds of
# megabytes of samples to print six numbers from. What travels now is a fixed
# handful of scalars per key: counts and threshold tallies SUM exactly across
# blocks, extremes take the min/max of the blocks' own, and a percentile is
# reported as the RANGE over the blocks rather than pretending a median of
# medians is the median.
# PER-THREAD FROM THE START, so no call site ever meets a plain dict here.
_fit_stats = _ThreadStats()


_LE12 = (('le', 1.0), ('le', 2.0))


def _lvl_stat(a, thr=()):
    """Per-block scalars for the level report: n, extremes, percentiles and
    exact tallies at the thresholds the report prints."""
    a = np.asarray(a, dtype=np.float64).ravel()
    a = a[np.isfinite(a)]
    if a.size == 0:
        return dict(n=0)
    d = dict(n=int(a.size), min=float(a.min()), max=float(a.max()),
             p50=float(np.median(a)), p90=float(np.percentile(a, 90)),
             p99=float(np.percentile(a, 99)))
    for op, x in thr:
        d[f'{op}{x:g}'] = int((a <= x).sum() if op == 'le'
                              else (a >= x).sum() if op == 'ge'
                              else (a > x).sum())
    if thr:
        # THE BOUND TRAVELS WITH THE TALLY. A count over a threshold means
        # nothing without the threshold, and these are the CALLER's err_dh /
        # err_dv -- the report used to print "over 1 m" whatever the caller
        # had set, flagging half the network as bad against a bound nobody
        # asked for.
        d['_thr'] = [[op, float(x)] for op, x in thr]
    return d


def _1d_consensus(consensus):
    """How many agreeing measurements a value must rest on. An int.

    One argument for both halves of the solve, because it is one question asked
    twice: an arc must agree with the network, a partner must agree with the
    other partners.

    IT USED TO CARRY THE OUTLIER BOUND AND THE PASS COUNT AS WELL, as
    `(n, k, i)`. Neither belonged with it. The bound is now stated in physical
    units by `err_dh`/`err_dv`, where a caller can reason about it -- a robust
    sigma is a property of whatever scatter happens to be present, so a pixel
    whose partners were uniformly wrong widened the bar that judged them and
    passed. The pass count is `iterations`, which already governs the other
    iterative refinement in the same solve.

    A COUNT IS REQUIRED. `None` used to mean "ask for none of it", but the
    network stage has no path without something to judge against: it leaves its
    residuals unset and fails hundreds of lines later, inside a dask block.
    Parsed in ONE place and called from the public method as well, so a bad
    value raises where it was written rather than inside a dask block minutes
    later.
    """
    if consensus is None or isinstance(consensus, bool):
        raise ValueError(
            'consensus must be an integer count of agreeing measurements; '
            f'got {consensus!r}')
    if isinstance(consensus, (tuple, list)):
        raise ValueError(
            'consensus is now a plain count; the outlier bound moved to '
            f'err_dh/err_dv and the pass count to iterations. Got {consensus!r}')
    try:
        ma = int(consensus)
    except (TypeError, ValueError):
        raise ValueError(
            f'consensus must be an integer count; got {consensus!r}') from None
    if ma != consensus or ma < 1:
        raise ValueError(
            f'consensus must be a whole number >= 1; got {consensus!r}')
    return ma


def _1d_windows(window):
    """(wy, wx) or (wy, wx, py, px) -> the DS box and the PS extent, validated.

    Two numbers give the DS box and the PS extent follows as THREE TIMES it,
    which is the layout where the nine patches are all equal: the centre box is
    the DS window and the eight around it are the same size again. Four numbers
    set the two independently, because the range over which the atmosphere is
    common is a property of the site and nothing in the data states it. Where
    coherence is poor a caller wants a SMALLER DS box -- fewer, better
    neighbours -- and a much larger PS extent, so that pixels which the short
    test cannot certify are still reachable at range: (24, 96, 256, 1024) is
    a 192 x 192 m DS box inside a 2048 x 2048 m PS search.

    Both are FULL extents of a box centred on the pixel, like `window`
    everywhere else here, so the PS extent must exceed the DS box on both axes
    -- otherwise the ring between them is empty and there is nowhere to look.
    """
    w = tuple(int(v) for v in window)
    if len(w) == 2:
        w = w + (3 * w[0], 3 * w[1])
    if len(w) != 4:
        raise ValueError(
            f'window takes 2 values (wy, wx) -- the PS extent is then 3x it -- '
            f'or 4 (wy, wx, ps_y, ps_x); got {len(w)}: {window}')
    wy, wx, py, px = w
    if wy < 2 or wx < 2:
        raise ValueError(f'the DS window must be at least 2 pixels per axis, '
                         f'got ({wy}, {wx})')
    if py < wy + 2 or px < wx + 2:
        raise ValueError(
            f'the PS extent ({py}, {px}) must exceed the DS window ({wy}, {wx}) '
            f'by at least 2 pixels on each axis: the PS partners come from the '
            f'ring between them, and this one is empty')
    return wy, wx, py, px


def _1d_arc_product(A, B):
    """The arc `A * conj(B)` from explicit float32 parts, complex64 out.

    numpy's complex multiply takes a different arithmetic path below a few
    hundred columns, so the SAME pair formed in a small batch and in a large
    one differs in its last bits. A continuous refinement never noticed; a
    lattice can answer a near-tie one cell apart on the two, and an arc's
    fit then depended on how many arcs were formed alongside it. Four plain
    float32 products and two sums are the same IEEE operations at any size,
    so the bytes -- and the fit -- are a property of the pair alone.
    """
    out = np.empty(np.broadcast_shapes(A.shape, B.shape), np.complex64)
    ar, ai, br, bi = A.real, A.imag, B.real, B.imag
    np.add(ar * br, ai * bi, out=out.real)
    np.subtract(ai * br, ar * bi, out=out.imag)
    return out


def _1d_lattice_response(hh, tt, step_h, step_v):
    """The least a lattice of steps (step_h, step_v) can read of a peak.

    A peak lies at most half a step from the nearest lattice point in each
    parameter, and the coherence read there is the peak's times the stack's
    response at that offset, |mean_d exp(i (hh_d dh + tt_d dv))| -- lowest on
    a corner of the cell. Both corners are read: height and rate trade against
    each other along one diagonal and not the other. Radians in, as the
    lattice's own steps; a zero `hh` (no baseline) leaves the rate alone.
    """
    hh = np.asarray(hh, dtype=np.float64)
    tt = np.asarray(tt, dtype=np.float64)
    return float(min(abs(np.mean(np.exp(1j * (hh * (step_h / 2.0)
                                              + s * tt * (step_v / 2.0)))))
                     for s in (1.0, -1.0)))


def _1d_arc_fit(arc, ele2phase, t, meter2rad, max_dh=25.0, max_dv=25.0,
                step_dh=8.0, step_dv=2.0, budget=None, max_seasonal=0.0,
                iterations=8, seed_th=None, threshold=None):
    """Joint (height, velocity) fit on many arcs at once, WITHOUT priors.

    arc     : (n_dates, n_arcs) COMPLEX arc, u_i * conj(u_j). Phase never
              leaves the complex plane here: taking np.angle only to feed
              np.exp(1j.) straight back is a round trip that buys nothing and
              invites the wrapping bugs it looks like it is avoiding.
    ele2phase    : (n_dates,)  height-to-phase factor, B_perp / (R sin theta)
    t       : (n_dates,)  time in years from the reference epoch
    meter2rad    : float       4 pi / wavelength
    max_dh  : metres,  half-width of the height search. These are DIFFERENTIAL
              heights between neighbours a few tens of metres apart, so 200 m
              is already generous.
    max_dv  : mm/yr,   half-width of the rate search, likewise differential.
    step_dh : metres,  lattice step. It sets which BASIN is found, not the
              accuracy: the refinement below is continuous and absorbs the
              quantisation over a wide range of steps.
    step_dv : mm/yr,   lattice step in rate.
    iterations : 0 stops at the lattice argmax -- enough to RANK candidates,
              which is what the shortlist stages ask for. Any positive value
              runs the zoom below; the count itself no longer means anything.
    max_seasonal : must be 0. The annual term is not fitted by this kernel and
              a positive bound raises ValueError -- see the end of this note.
    seed_th : (n_arcs, 2) prior solutions in radians. The lattice is skipped
              and the zoom runs around the seed inside a fixed physical
              tolerance -- see UNRESOLVABLE ARCS.
    threshold : the coherence the caller keeps an arc at. Only arcs whose
              LATTICE coherence could still reach it are zoomed: threshold
              times the stack's response half a lattice step off
              (`_1d_lattice_response`), the most a lattice point can under-read
              a peak. The others return their lattice values, which are below
              it, and every arc that can clear it gets the zoom it always got.
              None zooms every arc; a seeded fit has no lattice and zooms
              every arc.

    Two stages, because neither alone is both correct and affordable.

    LATTICE. gamma = |sum_d z_d exp(-i theta.u_d)| / n_valid over a grid, as
    one (arcs x candidates) product. The grid is built as arange(-k, k+1)*step
    so it always CONTAINS ZERO: a grid that misses the origin biases every
    solution by half a cell, and at +-200 m with a 16 m step -- 200/16 = 12.5
    -- that took the largest connected component from 862 nodes to 63.

    REFINEMENT. A ZOOM: finer lattices around the winner, each five times
    finer than the last and 1.4 cells wide either side of it, every level on
    every date and the same objective. The coarse lattice only has to land in
    the right basin -- its cell is a fraction of the main lobe in both
    parameters, which is what the lobe widths above the steps guarantee --
    and the zoom then resolves the peak to a small fraction of a cell, below
    what the noise on one arc can resolve. Nothing iterates, nothing is
    inverted and nothing has to converge: the same input gives the same
    answer on any machine, and a solution can never drift out of the basin
    it was found in, because every box is centred on the last winner.

    WHY NOT A GRID ALONE. A grid argmax is discontinuous in the data: perturb
    every phase slightly and a small fraction of arcs jump a FULL cell while
    the median does not move at all -- the instability is rare, large, and
    invisible in any summary statistic. The zoom makes the answer continuous
    inside a basin: it moves as the data does. Near a tie between two peaks
    -- an under-determined or noisy series -- the winner can still flip, and
    the answer then jumps a whole basin.

    UNRESOLVABLE ARCS RETURN NaN. Two conditions.

      edge   the solution sits outside max_dh/max_dv, i.e. in the guard band
             the scan adds beyond them, so the truth is past the range the
             caller asked for and the peak is a boundary, not a maximum
      seed   a SEEDED fit whose first zoom lands on the tolerance box: the
             arc's own optimum lies beyond what the prediction is trusted
             to, so it is a different solution, not a refined one. A LATTICE
             winner on its box is not gated -- the coarse argmax was a cell
             off, the next level re-centres on the boundary point and the
             answer is unchanged.

    Height and rate are always solved TOGETHER: the perpendicular baseline is
    not a smooth function of time, so they separate only jointly -- chained, a
    planted (+20 m, -12.7 mm/yr) comes back as (+370 m, -0.65).

    Invalid samples are zeros and stay zeros, so they drop out of every sum and
    the normalisation counts only what is actually there. Going through angles
    lost this: np.angle(0) is 0 and np.exp(1j.0) is 1, which silently turned
    every masked date into a perfectly coherent observation.

    Returns (gamma, height_rad, velocity_rad_yr, seasonal_rad), each (n_arcs,).
    Height is radians per unit ele2phase and rate is radians per year: the
    library works in phase throughout and only displacement_los()
    converts to a length. `max_dh`/`max_dv` remain physical, since they
    state what the caller wants bounded.

    `seasonal_rad` is zeros, complex: the model holds no annual term, which
    is a value and not an absence. `max_seasonal > 0` raises ValueError. The
    annual was fitted here once, as one complex amplitude against the yearly
    carrier with its own lattice of sidebands; on the arcs this kernel serves
    it read as noise, and the freedom to fit it cost the rate more than the
    term returned. It comes back when a stack with a real annual signal
    exists to design it against.
    """
    arc = np.asarray(arc)
    if not np.iscomplexobj(arc):
        raise TypeError('arc must be the COMPLEX arc u_i * conj(u_j), '
                        f'got {arc.dtype}; passing np.angle() of it is the '
                        'round trip this signature exists to prevent')
    if not (step_dh > 0 and step_dv > 0 and max_dh > 0 and max_dv > 0):
        raise ValueError('max_dh, max_dv, step_dh, step_dv must all be > 0, '
                         f'got {max_dh}, {max_dv}, {step_dh}, {step_dv}')
    if max_seasonal and max_seasonal > 0:
        raise ValueError(
            f'max_seasonal={max_seasonal}: the annual term is not supported by '
            'the arc kernel; pass max_seasonal=0. It returns when a stack with '
            'a real annual signal exists to design it against.')
    n, m = arc.shape

    # SCAN 10% WIDER than the caller asked for, and reject what lands outside
    # THEIR range. max_dv=100 then means exactly what it says: 99 mm/yr is
    # detected, because it sits inside the scan with headroom either side and
    # is nowhere near the boundary where a peak is the edge rather than a
    # maximum. The guard band is what makes the promise exact, and it stays an
    # implementation detail -- the caller never reasons about it.
    #
    # arange(-k, k+1) * step is symmetric about zero BY CONSTRUCTION, so the
    # no-model solution is always a candidate and no solution is biased by a
    # half cell. See the docstring: getting this wrong is catastrophic and
    # entirely silent.
    # the epsilon is not cosmetic: 1.1 * 200 is 220.00000000000003 in binary
    # floating point, so a bare ceil() adds a whole cell at each end whenever
    # the guard lands exactly on the lattice
    # ele2phase=None means the series carries no usable baseline, so the height
    # term is NOT estimated: its grid collapses to {0} and dh comes back NaN.
    # Passing zeros instead would leave dh free to take any value at no cost,
    # and the reported height would be a random number rather than an absence.
    no_h = ele2phase is None
    # PHASE THROUGHOUT, CONVERTED ONCE AT THE DOOR. `max_dh` and `step_dh` are
    # stated in metres and `max_dv`/`step_dv` in mm/yr because that is what a
    # caller can reason about, but everything inside is radians, as everywhere
    # else in the library. Scaling a bound is exact, so `|dh| > max_dh` and
    # `|dh_rad| > max_dh * meter2rad` are the same gate -- and the constants
    # come out cleaner in phase.
    #
    # The alternative, converting at the RETURN, put a unit boundary in the
    # middle of the function: `dh` meant metres above it and radians below,
    # and a seeded caller handing back a value it had just been given was
    # wrong by meter2rad with nothing to catch it.
    _m2h = float(meter2rad)                     # rad per metre of dh
    _m2v = float(meter2rad) * 1e-3              # rad/yr per mm/yr of dv
    max_dh_r, step_dh_r = float(max_dh) * _m2h, float(step_dh) * _m2h
    max_dv_r, step_dv_r = float(max_dv) * _m2v, float(step_dv) * _m2v
    kh = 0 if no_h else int(np.ceil(_GUARD * max_dh_r / step_dh_r - 1e-9))
    kv = int(np.ceil(_GUARD * max_dv_r / step_dv_r - 1e-9))
    gh = np.arange(-kh, kh + 1) * step_dh_r
    gv = np.arange(-kv, kv + 1) * step_dv_r
    # The origin is the no-model solution. It being a candidate is what makes
    # "the fit is never worse than not fitting" true, and the refinement is
    # monotone FROM the lattice argmax, so losing it costs that guarantee as
    # well as the half cell. When a grid misses zero the network collapses to a
    # fraction of its nodes with no error raised anywhere, which is why this is
    # asserted rather than trusted.
    assert (gh == 0).any() and (gv == 0).any(), (
        f'search grid lost the origin: dh {gh[0]}..{gh[-1]} step {step_dh}, '
        f'dv {gv[0]}..{gv[-1]} step {step_dv}')
    ncand = gh.size * gv.size

    # The (arcs x candidates) product is the peak by a wide margin; the
    # candidate bank and the (dates x arcs) working copies are small beside
    # it. Arcs are independent, so splitting them changes nothing but memory.
    step = max(1, int(_1d_budget_mb(budget) * 1e6 / max(ncand * 8, 1)))
    if m > step:
        gs = np.empty(m, np.float32)
        hs = np.empty(m)
        vs = np.empty(m)
        ss = np.empty(m, np.complex128)
        for s0 in range(0, m, step):
            sl = slice(s0, min(s0 + step, m))
            gs[sl], hs[sl], vs[sl], ss[sl] = _1d_arc_fit(
                arc[:, sl], ele2phase, t, meter2rad, max_dh, max_dv,
                step_dh, step_dv, budget, max_seasonal,
                iterations,
                seed_th=None if seed_th is None else seed_th[sl],
                threshold=threshold)
        return gs, hs, vs, ss

    A = np.abs(arc)
    Z = np.where(A > 0, arc / np.where(A > 0, A, 1.0), 0).astype(np.complex64)
    nv = (A > 0).sum(axis=0)
    del A
    # ONE ORIENTATION PER ARC, CHOSEN BY THE ARC. An arc and its reverse are
    # the same measurement, and a continuous refinement returned exactly
    # negated answers for them; a lattice does not quite: between two
    # candidates the data cannot tell apart it takes the first in the bank's
    # order, and that is not the mirror of the first among the mirrored
    # candidates. So every arc is fitted in the orientation that makes the
    # sum of its imaginary parts non-negative -- a sum the reverse arc
    # negates exactly -- and the answer is negated back. fit(reverse) is
    # then -fit(arc) to the bit, whichever way a tree, a tile or a batch
    # handed the arc over, and no caller has to know.
    _rev = Z.imag.sum(axis=0) < 0
    if _rev.any():
        Z[:, _rev] = np.conj(Z[:, _rev])
    # the model phase is dh_rad * ele2phase_t + dv_rad * t_t, so with the
    # parameters in phase the design columns are the geometry itself
    tt = np.asarray(t, dtype=np.float64)
    hh = (np.zeros_like(tt) if no_h
          else np.asarray(ele2phase, dtype=np.float64))

    # ---- stage 1: lattice, one product ---------------------------------
    P = np.stack(np.meshgrid(gh, gv, indexing='ij'), -1).reshape(-1, 2)
    # ORDERED BY DISTANCE FROM (0, 0), THE ORIGIN FIRST, as fit1d's rate grid
    # is: an argmax returns the FIRST of equal scores, so a tie between
    # candidates that explain an arc equally well resolves to the smallest
    # model rather than to whichever corner the row-major grid happened to
    # start at. Rings of the lattice (Chebyshev distance in steps), then the
    # Manhattan distance inside a ring; stable, so the order is deterministic.
    # Nothing downstream reads the grid's shape -- every use is P[k].
    _ring = np.maximum(np.abs(P[:, 0]) / max(step_dh_r, 1e-30),
                       np.abs(P[:, 1]) / max(step_dv_r, 1e-30))
    _diag = (np.abs(P[:, 0]) / max(step_dh_r, 1e-30)
             + np.abs(P[:, 1]) / max(step_dv_r, 1e-30))
    P = P[np.lexsort((_diag, np.round(_ring, 6)))]
    C = np.exp(-1j * (np.outer(hh, P[:, 0])
                      + np.outer(tt, P[:, 1]))).astype(np.complex64)
    # no division by nv here: it is constant per arc, so it cannot move the
    # argmax, and gamma is computed once at the end from the refined model
    # THE PRODUCT IS BATCHED BY ITS OWN OUTPUT, not by the arcs going in. The
    # callers size their batches so the ARC array fits `budget`, but this
    # allocates (arcs x lattice), which is thousands of times larger -- so the
    # peak here is nothing like what `budget` accounted for, and it is batched
    # down to what `budget` allows.
    # A SEED SKIPS THE LATTICE ENTIRELY. The caller already knows where this
    # arc's optimum is -- from the network, which has solved both ends onto one
    # datum -- so the search that finds the basin has nothing left to find. The
    # refinement below still runs, because the seed is a prediction and the arc
    # is entitled to move within its own cell. What is dropped is the (arcs x
    # candidates) product, which is the whole cost.
    _mb = _1d_budget_mb(budget)
    if seed_th is not None:
        # SEEDED: the caller already knows where this arc's optimum is, because
        # the network has solved both ends onto one datum. The search that
        # finds the basin has nothing left to find, so the (arcs x candidates)
        # product -- the whole cost -- is skipped. The zoom below still runs:
        # a seed is a prediction, and the arc is entitled to move within the
        # tolerance a prediction is trusted to, and no further.
        _S = np.asarray(seed_th, dtype=np.float64).reshape(m, -1)
        TH = np.zeros((m, 2))
        TH[:, 1] = _S[:, -1]
        if not no_h and _S.shape[1] > 1:
            TH[:, 0] = _S[:, 0]
        TH[_rev] = -TH[_rev]          # the seed follows the arc's orientation
        del C
    else:
        _L = C.shape[1]
        _blk = max(1, int(_mb * 1024 * 1024 // max(_L * 8, 1)))
        k = np.empty(m, dtype=np.int64)
        _amax = np.empty(m, dtype=np.float32)    # the lattice coherence
        for _b0 in range(0, m, _blk):
            _sl = slice(_b0, min(_b0 + _blk, m))
            _A = np.abs(_1d_gemm_rows(Z[:, _sl], C))
            k[_sl] = _1d_argmax_first(_A)
            _amax[_sl] = _A[np.arange(_A.shape[0]), k[_sl]]
            del _A
        del C
        # (m, 2) whatever the design: without a baseline the height column
        # is identically zero and the zoom never moves it
        TH = P[k].astype(np.float64)

    # ---- stage 2: zoom ----------------------------------------------------
    # See the module constants: `_ZOOM_LEVELS` lattices around the winner,
    # each `_ZOOM_SUB` times finer, `_ZOOM_BOX` cells either side. Every
    # level divides the winner so far out of the data, so ONE bank of fine
    # offsets serves every arc and the level is a single product, exactly as
    # the coarse stage is.
    seed_edge = np.zeros(m, dtype=bool)
    if iterations <= 0:
        # NO REFINEMENT: the lattice argmax IS the answer. Its value already
        # orders candidates the way the refined one does -- close enough to
        # choose WHICH partners are worth refining; the chosen few are then
        # refined normally. Same code, same model, stopped one stage early.
        R = _1d_rotate(Z, np.outer(hh, TH[:, 0]) + np.outer(tt, TH[:, 1]))
        gam = (np.abs(R.sum(axis=0)) / np.maximum(nv, 1)).astype(np.float32)
        del R
    else:
        if seed_th is None:
            bh, bv = _ZOOM_BOX * step_dh_r, _ZOOM_BOX * step_dv_r
        else:
            bh, bv = _SEED_TOL_H * _m2h, _SEED_TOL_V * _m2v
        _nz = int(round(_ZOOM_BOX * _ZOOM_SUB))   # sub-cells either side
        if threshold is not None and seed_th is None:
            # ONLY THE ARCS THE CALLER CAN KEEP ARE ZOOMED (see `threshold`):
            # below threshold x the lattice's response half a step off, an arc
            # cannot reach the threshold wherever its peak sits in the cell
            gam = (_amax / np.maximum(nv, 1)).astype(np.float32)
            _zs = np.flatnonzero(gam >= threshold * _1d_lattice_response(
                hh, tt, step_dh_r, step_dv_r))
        else:
            gam = np.empty(m, dtype=np.float32)
            _zs = np.arange(m)
        for _lv in range(_ZOOM_LEVELS):
            ch, cv = bh / _nz, bv / _nz            # this level's cell
            # THE GRID IS GLOBAL, NOT THE SEED'S. The box is centred on the
            # nearest point of a lattice with this level's cell anchored at
            # the origin, so two runs that arrive with slightly different
            # seeds -- the network solved from batches in another order --
            # search the same points and return the same answer. A lattice
            # winner already sits on that grid; a predicted seed does not,
            # and moving it by up to half a cell costs nothing the box does
            # not have.
            TH[_zs, 0] = np.round(TH[_zs, 0] / ch) * ch if not no_h else 0.0
            TH[_zs, 1] = np.round(TH[_zs, 1] / cv) * cv
            fh = np.zeros(1) if no_h else np.arange(-_nz, _nz + 1) * ch
            fv = np.arange(-_nz, _nz + 1) * cv
            F = np.stack(np.meshgrid(fh, fv, indexing='ij'), -1).reshape(-1, 2)
            # ORIGIN FIRST, as the coarse lattice: a tie resolves to the
            # smallest move, never to a corner of the box
            _rh = np.abs(F[:, 0]) / max(ch, 1e-30)
            _rv = np.abs(F[:, 1]) / max(cv, 1e-30)
            _o = np.lexsort((_rh + _rv, np.round(np.maximum(_rh, _rv), 6)))
            F = F[_o]
            _ring = np.maximum(_rh, _rv)[_o] >= _nz - 1e-9   # on the box
            Cf = np.exp(-1j * (np.outer(hh, F[:, 0])
                               + np.outer(tt, F[:, 1]))).astype(np.complex64)
            # the product AND the divided-out copy of the block fit the budget
            _blk = max(1, int(_mb * 1024 * 1024
                              // max((Cf.shape[1] + n) * 8, 1)))
            for _b0 in range(0, len(_zs), _blk):
                _sl = _zs[_b0:_b0 + _blk]
                Zr = _1d_rotate(Z[:, _sl], np.outer(hh, TH[_sl, 0])
                                + np.outer(tt, TH[_sl, 1]))
                A_ = np.abs(_1d_gemm_rows(Zr, Cf))
                kf = _1d_argmax_first(A_)
                TH[_sl] += F[kf]
                gam[_sl] = A_[np.arange(len(kf)), kf] / np.maximum(nv[_sl], 1)
                if _lv == 0 and seed_th is not None:
                    seed_edge[_sl] = _ring[kf]
                del Zr, A_
            del Cf
            bh, bv = _ZOOM_BOX * ch, _ZOOM_BOX * cv   # the next box, on this cell

    TH[_rev] = -TH[_rev]              # back to the caller's orientation
    dh = np.full(m, np.nan) if no_h else TH[:, 0]
    dv = TH[:, 1]
    # An arc we cannot resolve returns NaN, never a plausible number: a wrong
    # value that clears the threshold is invisible to everything downstream,
    # while a NaN is simply not an arc. The two conditions are documented
    # above (UNRESOLVABLE ARCS): outside the caller's bounds, or a seeded fit
    # whose first zoom sits on the tolerance box.
    edge = np.abs(dv) > max_dv_r
    if not no_h:
        edge = edge | (np.abs(dh) > max_dh_r)
    bad = (nv < 1) | edge | seed_edge
    gam = np.where(bad, np.nan, gam).astype(np.float32)
    # no annual in the model is a value and not an absence: zero, where NaN
    # would claim it could not be assessed
    seas = np.zeros(m, dtype=np.complex128)
    # RADIANS OUT. The gates above run in the units the ARGUMENTS are stated in
    # -- max_dh in metres, max_dv in mm/yr -- because that is what the caller
    # asked to bound. Everything downstream works in phase, so the conversion
    # happens once, here, and nothing converts again: velocity() returns this
    # value untouched and displacement_los() is the single place a length is
    # produced.
    return (gam,
            np.where(bad, np.nan, dh),                 # rad per unit ele2phase
            np.where(bad, np.nan, dv),                 # rad/yr
            np.where(bad, np.nan, seas))               # rad, complex


def _1d_gemm_rows(Z, C):
    """The rows of Z.T @ C (Z dates x arcs, C dates x candidates) as the rows
    of a large product: a block of fewer arcs than fill `_GEMM_MINSIZE` is
    padded with zero arcs and its rows are returned as a copy, so the padded product
    is not held. An arc's row then does not depend on the other arcs of its
    product: the last batch of a few arcs gives the bits a full batch gives.

    >>> rng = np.random.default_rng(0)
    >>> Z = (rng.standard_normal((91, 300)) + 1j * rng.standard_normal((91, 300))).astype(np.complex64)
    >>> C = (rng.standard_normal((91, 15)) + 1j * rng.standard_normal((91, 15))).astype(np.complex64)
    >>> W = Z.T @ C
    >>> all((_1d_gemm_rows(Z[:, :k], C) == W[:k]).all() for k in (1, 2, 3, 8, 16, 255, 256))
    True
    >>> _1d_gemm_rows(Z[:, :2], C).base is None
    True
    """
    m = Z.shape[1]
    rows = max(4, _GEMM_MINSIZE // (Z.shape[0] * C.shape[1]) + 1)
    if m >= rows:
        return Z.T @ C
    # the zero arcs pad the same orientation (Z.T, date-major), so the
    # product takes the BLAS path an unpadded block of more rows takes
    Zp = np.zeros((Z.shape[0], rows), Z.dtype)
    Zp[:, :m] = Z
    return (Zp.T @ C)[:m].copy()


def _1d_budget_mb(budget):
    """Working-set budget in MB; None reads the dask chunk size.

    The project sizes every transient against `array.chunk-size` so one
    setting governs the whole pipeline on a given machine. A hardcoded default
    -- this returned 1024 MB regardless -- silently ignored that, and on a
    machine configured for small chunks it would allocate eight times what the
    caller asked for.
    """
    if budget is not None:
        return float(budget)
    from .utils_dask import get_dask_chunk_size_mb
    return float(get_dask_chunk_size_mb())


def _1d_arc_batch(Us, Ut, src, tgt, ele2phase, t, meter2rad, max_dh, max_dv,
                  step_dh, step_dv, budget, iterations, seed_th=None,
                  threads=1, threshold=None):
    """Fit every (src, tgt) arc between two phasor sets, in budgeted batches.

    NO DIFFERENTIAL ANNUAL. Both callers attach a pixel to a neighbour tens of
    metres away, and there is no seasonal GRADIENT at that scale: stratified
    and thermal delay vary with elevation and over kilometres, not across a
    courtyard. Fitting one is fitting noise, and two free parameters on a
    marginal arc buy enough coherence to carry the rate a whole sideband away.

    threads : arcs are independent, so slices of them fit concurrently; the
    GEMMs and ufuncs release the GIL. Only a caller that OWNS the host may
    raise it -- the fit1d_network gate does, a per-chunk dask task must not.

    threshold : the caller's arc threshold, for `_1d_arc_fit`: only arcs whose
    lattice coherence could still reach it are refined.
    """
    n = Us.shape[0]
    ga = np.empty(len(src), np.float32)
    dha = np.empty(len(src)); dva = np.empty(len(src))
    dsa = np.empty(len(src), np.complex128)
    _th = max(1, int(threads))
    if _th > 1 and len(src) > _th:
        from concurrent.futures import ThreadPoolExecutor
        _mb = _1d_budget_mb(budget) / _th
        bnd = np.linspace(0, len(src), _th * 4 + 1).astype(np.int64)

        def _slice(i):
            sl = slice(bnd[i], bnd[i + 1])
            ga[sl], dha[sl], dva[sl], dsa[sl] = _1d_arc_batch(
                Us, Ut, src[sl], tgt[sl], ele2phase, t, meter2rad, max_dh,
                max_dv, step_dh, step_dv, _mb, iterations,
                seed_th=None if seed_th is None else seed_th[sl],
                threshold=threshold)
        with ThreadPoolExecutor(_th) as ex:
            list(ex.map(_slice, range(_th * 4)))
        return ga, dha, dva, dsa
    # arcs within ONE set are formed lower column first, as _1d_ps_network
    # forms them, so the same arc has the same bytes whoever enumerated it
    src = np.asarray(src); tgt = np.asarray(tgt)
    if Us is Ut:
        _neg = src > tgt
        src, tgt = np.minimum(src, tgt), np.maximum(src, tgt)
        if seed_th is not None:
            seed_th = np.where(_neg[:, None], -np.asarray(seed_th), seed_th)
    else:
        _neg = np.zeros(len(src), dtype=bool)
    step = max(1, int(_1d_budget_mb(budget) * 1024 * 1024 // max(n * 16, 1)))
    for b0 in range(0, len(src), step):
        sl = slice(b0, min(b0 + step, len(src)))
        arc = _1d_arc_product(Us[:, src[sl]], Ut[:, tgt[sl]])
        ga[sl], dha[sl], dva[sl], dsa[sl] = _1d_arc_fit(
            arc, ele2phase, t, meter2rad, max_dh, max_dv, step_dh, step_dv,
            budget, 0.0, iterations=iterations,
            seed_th=None if seed_th is None else seed_th[sl],
            threshold=threshold)
    if _neg.any():
        dha[_neg] = -dha[_neg]
        dva[_neg] = -dva[_neg]
    return ga, dha, dva, dsa


def _1d_ds_solve(n_ds, ei, ep, e_dv, e_dh, e_g, ps_vel, ps_hgt, err_v,
                 err_h, passes):
    """Rate and height for every DS, each from its own equations.

        DS_i - PS_p = dv_ip     PS FIXED, so this pins the DS to the datum

    Returns (vel, hgt, live) -- the values and, per equation, whether it came
    through the gate.

    ONLY DS-TO-PS ARCS CARRY THE SOLVE, at every level. The PS are the
    certified layer and the datum; a DS value inherits noise, so nothing is
    ever solved against one, and two DS are never tied to each other. Peer
    equations between the DS of one solve were tried and measured inert --
    one per several pixels, no change to the product -- and were removed
    together with the search that produced them. With no coupling the system
    is one weighted fit per pixel, solved in closed form.

    REJECT, RE-SOLVE, RE-CHECK, WITH THE SCALE HELD -- as the node network
    does. Reweighting alone leaves an outlier pulling and its error spread
    over the equations it contradicts; only removal stops that, and the scale
    must not be re-estimated from the survivors or the gate feeds on itself
    and erodes the set instead of settling.

    RATE AND HEIGHT ARE JUDGED TOGETHER, also as the node network does. Both
    are solved every pass and an arc answers for the worse of its two
    residuals, each against its own scale. Judged on the rate alone, an arc
    that is metres out in height -- a facade, a roof edge, two scatterers at
    different elevations inside one window -- passes the gate and its height
    enters the answer unchallenged, so the heights could not be trusted even
    where the rates were sound.

    EACH PIXEL'S GATE READS ONLY ITS OWN EQUATIONS, so the values do not depend
    on which pixels share the call: the gate stops when no arc of the call
    changed or after `passes`, and a pixel whose gate keeps 0 or 1 arcs ends
    with them (NaN values at 0).

    A lone DS whose three arcs disagree keeps none of them:

    >>> v, h, live = _1d_ds_solve(1, np.zeros(3, int), np.zeros(3, int), np.array([0., 2., 1.]), np.array([0., 0., 20.]),
    ...                        np.array([.9, .8, .7]), np.zeros(1), np.zeros(1), .5, 5., 10)
    >>> live.tolist(), bool(np.isnan(v[0]))
    ([False, False, False], True)
    """
    # published per thread for the debug readers; nothing iterates here
    _1d_ds_solve._tl.conv = []
    ei = np.asarray(ei, dtype=np.int64)
    m1 = len(ei)
    if m1 == 0:
        return (np.full(n_ds, np.nan), np.full(n_ds, np.nan),
                np.zeros(0, dtype=bool))
    w0 = np.asarray(e_g, float)
    rhs_v = ps_vel[np.asarray(ep)] + np.asarray(e_dv, float)
    rhs_h = ps_hgt[np.asarray(ep)] + np.asarray(e_dh, float)

    def _both(w_, live):
        """The weighted least-squares value of every pixel from its live
        equations: with one unknown per row the normal equations are
        diagonal, so this is the exact solution, not an iteration."""
        ww = np.where(live, np.maximum(w_, 0.0), 0.0)
        sw = np.bincount(ei, weights=ww, minlength=n_ds)
        d = np.where(sw > 0, sw, np.nan)
        return (np.bincount(ei, weights=ww * rhs_v, minlength=n_ds) / d,
                np.bincount(ei, weights=ww * rhs_h, minlength=n_ds) / d)

    # BOTH RESIDUALS DECIDE, as the node network's gate does. An arc carries a
    # differential rate AND a differential height, and the two fail
    # independently: a facade or a roof edge can be metres out in height while
    # its rate looks ordinary, and judged on the rate alone that arc is kept
    # and its height goes into the answer unchallenged. Each residual is
    # scored against its own scale, since a metre and a millimetre per year
    # are not comparable numbers, and the worse of the two is what the arc is
    # judged by. THE SCALE IS THE BOUND THE CALLER STATED, not one read off
    # the residuals: a set that is uniformly wrong produces a wide robust
    # sigma and passes itself. Same rule as the network and the vote.
    def _z(xv, xh):
        return np.maximum(np.abs(xv[ei] - rhs_v) / err_v,
                          np.abs(xh[ei] - rhs_h) / err_h)

    live = np.ones(m1, dtype=bool)
    w = w0.copy()
    xv, xh = _both(w, live)
    for _ in range(max(1, int(passes))):
        w = w0 / np.maximum(_z(xv, xh), 1.0)
        xv, xh = _both(w, live)
    for _ in range(max(1, int(passes))):
        xv, xh = _both(w, live)
        keep = live & (_z(xv, xh) <= 1.0)
        if keep.sum() == live.sum():
            break
        live = keep
    vel, hgt = _both(w, live)
    return vel, hgt, live


_1d_ds_solve._tl = _threading.local()


def _1d_lap(t0):
    """Seconds since `t0`, and the mark for the next stage.

    Stage timings ride the debug stream because the work runs inside dask
    tasks on other processes, where a profiler attached to the caller sees
    nothing. Returned as a pair so a caller can print one stage and start the
    next from the same instant, leaving no gap between them.
    """
    _t = time.monotonic()
    return _t - t0, _t


def _1d_argmax_first(A, rtol=1e-6):
    """The first column within `rtol` of each row's maximum.

    A plain argmax picks between two candidates that score within the last
    bit of each other by whichever a GEMM of this particular shape rounded
    up, so a result could depend on how the arcs were batched. The banks are
    ordered origin-first, so taking the FIRST candidate inside a tolerance
    that sits above float32 rounding makes the pick a property of the data:
    the smallest model among those the data cannot tell apart, whatever the
    batch. Values inside the tolerance differ by less than any noise on a
    single arc, so nothing of the answer is spent on this.
    """
    mx = A.max(axis=1, keepdims=True)
    return np.argmax(A >= mx * (1.0 - rtol), axis=1)


def _1d_rotate(Z, X):
    """`Z * exp(-i X)` in complex64, without the complex128 detour.

    `np.exp(-1j * X)` evaluates the transcendental in float64 and builds a
    complex128 array at sixteen bytes an element, which is then copied down.
    cos and sin written straight into the halves of a complex64 result skip
    both, and the reduction below is what makes the narrower evaluation safe.
    """
    # REDUCED BEFORE IT IS NARROWED. cos and sin are accurate in float32 only
    # for a small argument, and these phases run to hundreds of radians, where
    # a float32 argument costs three decimal digits. Folding into [-pi, pi] in
    # float64 first keeps the error at the float32 floor whatever the phase.
    x = np.asarray(X, np.float64)
    x = wrap_phase(x).astype(np.float32)
    e = np.empty(x.shape, np.complex64)
    np.cos(x, out=e.real)
    np.sin(x, out=e.imag)
    np.negative(e.imag, out=e.imag)
    e *= Z
    return e


def _1d_shortlist_ds_ps(Us, Ut, base_lab, nsrc, ele2phase, t, meter2rad,
                        max_dh, max_dv, step_dh, step_dv, budget,
                        iterations, min_agreeing, threshold,
                        stats=None, prefix='ds_', debug=False,
                        fix_h=None, fix_v=None, threads=1, pos=None):
    """DS to PS inside the HALF-WINDOW BOX: every arc is fitted, and only each
    candidate's best `_ARC_CAP` leave.

    THE NEIGHBOURHOOD IS THE DS WINDOW CENTRED ON THE CANDIDATE: the nodes
    within `wy // 2` rows and `wx // 2` columns of it, the one rule every
    partner search in the library draws -- the level-2 search, the cascade's
    own exclusion, the node network's box. It is a distance, so it is the
    same for every pixel wherever it sits and whatever the chunking. The
    window LATTICE it replaced -- a candidate took the nodes of its own
    window and the eight around it -- reached one to two windows depending
    on where the pixel sat in its window, and the lattice was cut from the
    block's corner, so the partner set changed with the chunking.

    FITTED IN CANDIDATE RANGES, RANKED AND CUT INSIDE EACH. A range of
    candidates -- as many as `budget` holds arcs for -- is built, fitted,
    ranked by FITTED coherence, and cut to `_ARC_CAP` per candidate before the
    next range exists. Nothing of graph length is ever materialised, and what
    leaves is at most `_ARC_CAP` arcs per candidate.

    NOTHING IS RANKED BEFORE THE FIT. A raw score is a coherence, so it decays
    with the arc's own height at `ele2phase * meter2rad` radians per metre: a
    tall scatterer's true partner scores like noise and ranks last, which is
    exactly where the height is the thing being measured. The ranking here is
    by the coherence the lattice reaches once it has found that height, which
    is the ordering the consensus and the solve use anyway.

    ONE COMPONENT PER CANDIDATE. Components carry their own free datum, so a
    candidate holding partners from two of them measures the offset between
    the datums rather than its own value. The best arc names the component,
    and only that component's arcs are ranked and kept.

    Returns (ksrc, ktgt, ga, dha, dva, dsa, good), aligned, grouped by
    candidate with the best arc first. Every arc that leaves clears
    `threshold` and belongs to its candidate's component, so `good` is True
    throughout; it is returned because the callers' contract names it.
    """
    if pos is None:
        raise ValueError('_1d_shortlist_ds_ps needs `pos` to name the window')
    dy_, dx_, ny_, nx_, _ry, _rx, wy, wx = pos
    dy_, dx_ = np.asarray(dy_, np.int64), np.asarray(dx_, np.int64)
    ny_, nx_ = np.asarray(ny_, np.int64), np.asarray(nx_, np.int64)
    nsrc = int(nsrc)
    hy, hx = max(int(wy) // 2, 1), max(int(wx) // 2, 1)
    # THE NODES ARE SORTED BY ROW ONCE, IN INTEGERS. A candidate's partners
    # are the nodes in the rows within `hy` of it -- a slice of that order
    # found by two searches -- that also lie within `hx` columns. Integer
    # pixel arithmetic throughout, so the box edge is exact: a scaled tree
    # query put the edge at a float comparison and lost the boundary nodes.
    _ord = np.argsort(ny_, kind='stable')
    _ys = ny_[_ord]
    _lo = np.searchsorted(_ys, dy_ - hy, 'left')
    _hi = np.searchsorted(_ys, dy_ + hy, 'right')

    def _partners(c0, c1):
        # the row slabs of candidates c0..c1, then the column test
        _n = _hi[c0:c1] - _lo[c0:c1]
        _src = np.repeat(np.arange(c0, c1, dtype=np.int64), _n)
        _off = np.arange(int(_n.sum()), dtype=np.int64) \
            - np.repeat(np.r_[0, np.cumsum(_n)[:-1]], _n)
        _tgt = _ord[np.repeat(_lo[c0:c1], _n) + _off]
        _in = np.abs(nx_[_tgt] - dx_[_src]) <= hx
        return _src[_in], _tgt[_in]

    # arcs per candidate, counted the same way, so the ranges below are
    # sized by what they will hold
    _cnt = np.zeros(nsrc, np.int64)
    for _c0 in range(0, nsrc, 4096):
        _s, _ = _partners(_c0, min(nsrc, _c0 + 4096))
        _cnt += np.bincount(_s, minlength=nsrc)
    _total = int(_cnt.sum())
    _cap = int(max(_ARC_CAP, int(min_agreeing) if min_agreeing else 0))
    _lb = np.asarray(base_lab, np.int64)
    _multi = len(np.unique(_lb)) > 1
    # A RANGE IS AS MANY CANDIDATES AS `budget` HOLDS ARCS FOR. The range's
    # aligned arrays -- two indices, coherence, height, rate, seasonal, the
    # ranking permutation and its gathers -- are of order a hundred bytes per
    # arc, so this keeps a range's working set at the budget; the fit inside
    # sizes its own transients against the same number.
    _B = max(1, int(_1d_budget_mb(budget) * 1024 * 1024 // 128))
    _cum = np.cumsum(_cnt)
    _thr = float(threshold)
    outs = []
    c0 = 0
    while c0 < nsrc:
        _base = int(_cum[c0 - 1]) if c0 else 0
        c1 = int(np.searchsorted(_cum, _base + _B, 'right'))
        c1 = min(max(c1, c0 + 1), nsrc)
        c_prev, c0 = c0, c1
        if not _cnt[c_prev:c1].sum():
            continue
        ksr, ktr = _partners(c_prev, c1)
        ga_r, dha_r, dva_r, dsa_r = _1d_arc_batch(
            Us, Ut, ksr, ktr, ele2phase, t, meter2rad, max_dh, max_dv,
            step_dh, step_dv, budget, iterations, threads=threads,
            threshold=_thr)
        ga_r = np.asarray(ga_r, np.float32)
        good_r = np.isfinite(ga_r) & (ga_r >= _thr) & np.isfinite(dha_r)
        # best arc first within each candidate; the ones below threshold sort
        # last and are never read again
        _o = np.lexsort((-np.where(good_r, ga_r, -np.inf), ksr))
        ks_o = ksr[_o] - c_prev
        good_o = good_r[_o]
        if _multi:
            _first = np.r_[True, ks_o[1:] != ks_o[:-1]]
            _own = np.full(c1 - c_prev, -1, np.int64)
            _fi = np.flatnonzero(_first & good_o)
            _lbo = _lb[ktr[_o]]
            _own[ks_o[_fi]] = _lbo[_fi]
            good_o &= (_own[ks_o] >= 0) & (_lbo == _own[ks_o])
            del _lbo
        _gi = np.flatnonzero(good_o)
        if not len(_gi):
            continue
        _cg = np.bincount(ks_o[_gi], minlength=c1 - c_prev)
        _rank = (np.arange(len(_gi))
                 - np.repeat(np.r_[0, np.cumsum(_cg)[:-1]], _cg))
        _keep = _o[_gi[_rank < _cap]]
        outs.append((ksr[_keep], ktr[_keep], ga_r[_keep], dha_r[_keep],
                     dva_r[_keep], dsa_r[_keep]))
        del ksr, ktr, ga_r, dha_r, dva_r, dsa_r, _o, ks_o, good_o, good_r
    if outs:
        ksrc, ktgt, ga, dha, dva, dsa = (np.concatenate(z) for z in zip(*outs))
    else:
        ksrc = np.empty(0, np.int64)
        ktgt = np.empty(0, np.int64)
        ga = np.empty(0, np.float32)
        dha = np.empty(0)
        dva = np.empty(0)
        dsa = np.empty(0, np.complex128)
    good = np.ones(len(ksrc), dtype=bool)
    if stats is not None:
        stats[prefix + 'ranked_arcs'] = 0
        stats[prefix + 'searched_arcs'] = _total
        stats[prefix + 'kept_arcs'] = int(len(ksrc))
        stats[prefix + 'provisional'] = int(np.count_nonzero(_cnt))
    return ksrc, ktgt, ga, dha, dva, dsa, good


@_numba.njit(nogil=True, cache=True)
def _1d_votes(src, y, x, cell_y, cell_x, count):
    """The arcs that vote for their pixel: True for the first `count` INDEPENDENT ones of every pixel, bool.

    The arcs of a pixel (`src`) follow each other, the best first; `y` and `x` are the positions of their PS in pixels.
    Two PS closer than the independence cell (`cell_y`, `cell_x`) in both axes are one sample of the ground measured
    twice, and they agree because they are the same measurement: the better arc votes, the other does not. So the voting
    PS of a pixel are pairwise at least a cell apart, wherever the lattice of the cells lies, and a pixel is certified
    when it holds `count` of them (`consensus`).

    A cell of 3 x 5 pixels, three votes asked. The first pixel has four PS: the second lies within a cell of the first,
    the other two are a cell away in one axis. The second pixel's three PS lie in one cell and give one vote:

    >>> y, x = np.array([0, 2, 3, 0, 9, 9, 9]), np.array([0, 4, 0, 5, 1, 2, 3])
    >>> _1d_votes(np.array([0, 0, 0, 0, 4, 4, 4]), y, x, 3, 5, 3).tolist()
    [True, False, True, True, True, False, False]
    """
    out = np.zeros(len(src), np.bool_)
    held = np.empty(count, np.int64)
    n = 0
    for k in range(len(src)):
        if k == 0 or src[k] != src[k - 1]:
            n = 0
        if n == count:
            continue
        for j in held[:n]:
            if abs(y[k] - y[j]) < cell_y and abs(x[k] - x[j]) < cell_x:
                break
        else:
            out[k] = True
            held[n] = k
            n += 1
    return out


def _1d_partner_consensus(src, ga, good, v_abs, nsrc, min_agreeing,
                          err_v, passes, labels=None, stats=None,
                          prefix='ds_', h_abs=None, err_h=None, pos=None):
    """Do a pixel's best `min_agreeing` partners agree? Returns (first, votes, ok).

    ONLY THE BEST `min_agreeing` PARTNERS ENTER, AND NOTHING ELSE DOES. A pixel
    sees tens of candidates spanning every quality from just above `threshold`
    upwards, and a centre taken across that mixture estimates nothing: it
    summarises several populations, so it describes neither the good arcs nor
    the bad. So the partners are CHOSEN first, by arc coherence, which is
    settled before any value is read and so cannot be picked to suit the
    answer.

    THE TEST: EVERY PARTNER WITHIN `err` OF THE MEDIAN OF THEM. Each partner
    is a complete measurement of the pixel -- the partner's own value plus
    the arc -- so `n` partners are `n` measurements of one quantity. The
    median is one of those measurements rather than an average of them, so
    the band is `err` itself, the same bound the solve later holds every
    equation to, with nothing to correct for how much of the centre a
    measurement made itself. For three partners it reads plainly: no two
    consecutive values more than `err` apart -- the chain of steps that the
    height bound is for arcs. A pair that agrees with a third value a little
    further off is refused where three values spread evenly over the same
    range are admitted, and that preference is measured, not assumed: at the
    margin the lone dissenter is the worse sign.

    NO REWEIGHTING. The previous centre started at the median and then
    reweighted the partners by coherence over distance, with a scale read off
    the whole block; with `n` values that decides the closest ones are right
    and judges the rest against them, and it made the effective band depend
    on the block. The median alone keeps the preference without the
    machinery.

    THE VALUE IS THE COHERENCE-WEIGHTED MEAN. The gate certifies; what the
    partners collectively say is their weighted mean, exported as the centre
    as the provisional value. All of them lie
    within `err` of the median, so the mean does too.

    ONE VOTE PER INDEPENDENCE CELL. `pos` is (y, x, cell): the positions of
    the arcs' nodes and the cell, in pixels. Of the nodes closer than one cell
    in both axes only the best arc's holds a slot (`_1d_votes`), so the
    partners are the best `min_agreeing` independent ones.

    UNANIMOUS. Naming WHICH partners have to agree is what makes it a test
    rather than "some few of many", which any unimodal scatter passes on its
    shape alone. Allowing one dissenter is not the mild relaxation it reads
    as: there are only `n` columns, so a pixel holding `n - 1` admissible
    partners fills every column it has and passes, spending the tolerance
    meant for one partner DISAGREEING on one being ABSENT.

    `passes` is accepted for the callers' sake and unused: nothing here
    iterates.
    """
    _ma = None if min_agreeing is None else int(min_agreeing)
    o2 = np.lexsort((-np.where(good, ga, -np.inf), src))
    o2 = o2[good[o2]]
    if pos is not None and _ma is not None:
        _y, _x, _c = pos
        o2 = o2[_1d_votes(src[o2], _y[o2], _x[o2], max(int(_c[0]), 1), max(int(_c[1]), 1), _ma)]
    cnt = np.bincount(src[o2], minlength=nsrc)
    if not len(cnt) or not cnt.max():
        return (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int32),
                np.zeros(nsrc, dtype=bool))
    off = np.r_[0, np.cumsum(cnt)[:-1]]
    col = np.arange(len(o2)) - np.repeat(off, cnt)
    # columns are gamma-descending, so the first `_ma` ARE the best `_ma`; a
    # row with fewer admissible arcs cannot fill them and is rejected for
    # having too few
    if _ma is not None:
        take = col < _ma
        o2, col = o2[take], col[take]
        cnt = np.minimum(cnt, _ma)
    kmax = int(cnt.max())
    row = src[o2]
    V = np.full((nsrc, kmax), np.nan)
    G = np.zeros((nsrc, kmax))
    IDX = np.full((nsrc, kmax), -1, dtype=np.int64)
    V[row, col] = v_abs[o2]
    G[row, col] = ga[o2]
    IDX[row, col] = o2
    fin = np.isfinite(V)
    Gf = np.where(fin, G, 0.0)
    sw = np.maximum(Gf.sum(axis=1), 1e-30)
    # the median of the rows with a partner, NaN for the others: numpy warns on an all-NaN row, and a warning filter
    # belongs to the process, not to the thread
    has = np.flatnonzero(fin.any(axis=1))
    med_v = np.full(nsrc, np.nan)
    med_v[has] = np.nanmedian(V[has], axis=1)
    cen_v = (Gf * np.where(fin, V, 0.0)).sum(axis=1) / sw
    keep = fin & (np.abs(V - med_v[:, None]) <= float(err_v))
    cen_h = None
    if h_abs is not None:
        Hm = np.full((nsrc, kmax), np.nan)
        Hm[row, col] = np.asarray(h_abs)[o2]
        cen_h = (Gf * np.where(fin, Hm, 0.0)).sum(axis=1) / sw
        if err_h is not None:
            med_h = np.full(nsrc, np.nan)
            med_h[has] = np.nanmedian(Hm[has], axis=1)
            keep &= np.abs(Hm - med_h[:, None]) <= float(err_h)
    nkeep = keep.sum(axis=1)
    if _ma is not None:
        ok = keep[:, :_ma].sum(axis=1) == _ma
    else:
        ok = nkeep >= 1
    # rows are gamma-descending, so the first survivor is the best arc of the
    # consistent set
    sel_col = np.argmax(keep, axis=1)
    first = IDX[np.flatnonzero(ok), sel_col[ok]]
    votes = nkeep[ok].astype(np.int32)
    if stats is not None:
        stats[prefix + 'centre_v'] = np.where(nkeep > 0, cen_v, np.nan)
        stats[prefix + 'centre_h'] = (None if cen_h is None
                                      else np.where(nkeep > 0, cen_h, np.nan))
        # THE ARCS THAT VOTED. A pixel's consistency has to be read over the
        # partners its consensus actually rested on, the way the network's
        # closure is read over the arcs its solve rested on.
        _vm = keep & ok[:, None]
        _vi = IDX[_vm]
        stats[prefix + 'vote_arcs'] = _vi[_vi >= 0]
        reach = int(np.count_nonzero(cnt))
        stats[prefix + 'admissible'] = reach
        stats[prefix + 'no_consensus'] = reach - len(first)
        stats[prefix + 'too_few'] = int(
            reach - np.count_nonzero(fin[:, :_ma].sum(axis=1) >= _ma)
            if _ma is not None else 0)
        if labels is not None:
            # THE INVARIANT, CHECKED RATHER THAN ARGUED. The shortlist behind
            # an attached pixel must lie in ONE component: components carry
            # unrelated datums, so a decision taken across two is a numerical
            # error, not a noisier answer. Must read 0 on any scene with any
            # parameters. On `fin`, NOT on `keep` -- a cross-component partner
            # differs by the datum offset, which is what makes it an outlier,
            # so the rejection discards it before `keep` exists.
            _rw = np.flatnonzero(ok)
            _ix2 = IDX[_rw]
            _lb2 = np.where(fin[_rw] & (_ix2 >= 0),
                            labels[np.clip(_ix2, 0, None)].astype(np.int64), -1)
            _hi2 = _lb2.max(axis=1)
            _lo2 = np.where(_lb2 >= 0, _lb2, np.iinfo(np.int64).max).min(axis=1)
            stats[prefix + 'cross_component_votes'] = int(
                np.count_nonzero((_hi2 >= 0) & (_hi2 != _lo2)))
    return first, votes, ok


def _1d_fit_frame(date_values, bperp, geometry, n):
    """The time base and the height-to-phase factors the three stages share.

    Pulled out because the stages run in separate tasks under `union=True` and
    each has to rebuild the same frame; deriving it twice from the same inputs
    is exact, while passing it between tasks would let the two drift.

    The last value, `car`, is exp(2j*pi*t) on the master-relative t and is not used:
    the network fits no annual term. An annual term built from this frame must run
    on calendar_years() of the day counts, not on t, or its phase would depend on
    the stack's start (the pair fit and predict() build it that way).
    """
    t = np.asarray(date_values)
    if t.dtype.kind == 'M':
        t = t.astype('datetime64[D]').astype(np.float64)
    if bperp is None:
        # an all-zero baseline makes the height lattice degenerate: ties
        # resolve to an extreme cell and the edge gate then rejects EVERY
        # arc, which reads as an empty result rather than a missing input
        raise ValueError(
            'fit1d_network() needs a perpendicular baseline per date (the BPR '
            'variable) to separate height from velocity; none was found.')
    B = np.asarray(bperp, dtype=np.float64)
    # zero at the master, where the phase is zero by construction and the
    # height term vanishes with the baseline that carries it
    t = (t - t[int(np.argmin(np.abs(B)))]) / 365.25
    wavelength, r_sin = geometry
    meter2rad = 4.0 * np.pi / wavelength
    ele2phase = B / r_sin
    car = np.exp(2j * np.pi * t)
    return t, ele2phase, meter2rad, car


# THE NETWORK'S LEAST SQUARES ARE A LAPLACIAN SOLVE. Every solve of the
# network is min_x sum_a w_a (x[i_a] - x[j_a] - d_a)^2 over its arcs, and its
# normal equations are the arc graph's weighted Laplacian, L x = G^T W d:
# symmetric, positive semi-definite, one free constant per component. LSQR
# solved the same problem on the arcs themselves, without preconditioning, and
# stopped at its 2000-iteration limit on every solve of the GasteinValley
# burst (70-100 s each, 38 of the run's 40): a node holds from one arc to over
# a thousand, and the unscaled system is conditioned accordingly. Scaled by
# its diagonal (Jacobi) the Laplacian reaches a relative residual of 1e-12 in
# 400-700 conjugate-gradient iterations -- a solution closer to the exact
# least squares than the iteration-limited one by orders of magnitude, in a
# few seconds instead of a minute and a half.
_LAP_BLOCK = 2048


@_numba.njit(nogil=True, cache=True)
def _1d_lap_mv(indptr, indices, data, P, Q, part, b0, b1, blk):
    """Q = L P on the rows of blocks [b0, b1), both columns at once, GIL-free.

    part[b] is block b's P.Q per column, so the caller sums the blocks in
    order and the dot product does not depend on how the blocks were shared
    among threads.
    """
    n = P.shape[0]
    for b in range(b0, b1):
        q0 = 0.0
        q1 = 0.0
        for r in range(b * blk, min(n, (b + 1) * blk)):
            s0 = 0.0
            s1 = 0.0
            for p in range(indptr[r], indptr[r + 1]):
                j = indices[p]
                v = data[p]
                s0 += v * P[j, 0]
                s1 += v * P[j, 1]
            Q[r, 0] = s0
            Q[r, 1] = s1
            q0 += P[r, 0] * s0
            q1 += P[r, 1] * s1
        part[b, 0] = q0
        part[b, 1] = q1


@_numba.njit(nogil=True, cache=True)
def _1d_cg_step(X, R, P, Q, dinv, alpha, part, b0, b1, blk):
    """X += alpha P and R -= alpha Q on blocks [b0, b1); part[b] is block b's
    (R.D^-1 R, R.R) per column."""
    n = X.shape[0]
    a0 = alpha[0]
    a1 = alpha[1]
    for b in range(b0, b1):
        z0 = 0.0
        z1 = 0.0
        e0 = 0.0
        e1 = 0.0
        for r in range(b * blk, min(n, (b + 1) * blk)):
            X[r, 0] += a0 * P[r, 0]
            X[r, 1] += a1 * P[r, 1]
            r0 = R[r, 0] - a0 * Q[r, 0]
            r1 = R[r, 1] - a1 * Q[r, 1]
            R[r, 0] = r0
            R[r, 1] = r1
            d = dinv[r]
            z0 += r0 * r0 * d
            z1 += r1 * r1 * d
            e0 += r0 * r0
            e1 += r1 * r1
        part[b, 0] = z0
        part[b, 1] = z1
        part[b, 2] = e0
        part[b, 3] = e1


@_numba.njit(nogil=True, cache=True)
def _1d_cg_dir(P, R, dinv, beta, b0, b1, blk):
    """P = D^-1 R + beta P on blocks [b0, b1)."""
    n = P.shape[0]
    g0 = beta[0]
    g1 = beta[1]
    for b in range(b0, b1):
        for r in range(b * blk, min(n, (b + 1) * blk)):
            d = dinv[r]
            P[r, 0] = d * R[r, 0] + g0 * P[r, 0]
            P[r, 1] = d * R[r, 1] + g1 * P[r, 1]


def _1d_lap_solve(ai, aj, w, N, D, threads=1, rtol=1e-12, maxiter=20000):
    """x minimising sum_a w_a (x[ai_a] - x[aj_a] - D[a, c])^2, per column c.

    ai, aj : (m,) the arcs' end nodes, indices into the N nodes
    w      : (m,) the arcs' weights, >= 0
    D      : (m, 2) the arcs' measured differences, one column per quantity
    Returns (N, 2). A node without an arc is 0: its row of the Laplacian is
    empty, so the iteration, started at zero, never moves it; within a
    component the answer is free by one constant, which the caller's datum
    removes.

    THE SOLVER. The normal equations L x = B of the weighted graph Laplacian
    L, solved by conjugate gradients preconditioned by its diagonal (Jacobi),
    from x = 0; each column stops when its residual falls to `rtol` of its
    right-hand side's norm, or at `maxiter` with a warning.

    BOTH QUANTITIES ON ONE PASS OVER THE MATRIX. Height and rate share the
    arcs and the weights, so they share the Laplacian: every iteration reads it
    once for the two of them, and each column stops on its own residual.

    THE ANSWER DOES NOT DEPEND ON THE THREAD COUNT. The rows are handed to the
    pool in whole blocks of `_LAP_BLOCK`, every row is summed in its own order,
    and every dot product is summed per block and then over the blocks in
    order, so one thread and sixteen give the same bits.
    """
    from concurrent.futures import ThreadPoolExecutor
    from scipy.sparse import coo_matrix
    ai = np.asarray(ai, np.int64)
    aj = np.asarray(aj, np.int64)
    w = np.asarray(w, np.float64)
    D = np.asarray(D, np.float64).reshape(len(ai), 2)
    deg = np.bincount(ai, w, N) + np.bincount(aj, w, N)
    X = np.zeros((N, 2))
    B = np.empty((N, 2))
    for c in range(2):
        wd = w * D[:, c]
        B[:, c] = np.bincount(ai, wd, N) - np.bincount(aj, wd, N)
    nb = np.sqrt((B * B).sum(axis=0))
    done = nb == 0
    if done.all():
        return X
    _n = np.arange(N)
    L = coo_matrix((np.r_[-w, -w, deg], (np.r_[ai, aj, _n], np.r_[aj, ai, _n])),
                   shape=(N, N)).tocsr()
    L.sort_indices()
    ip = L.indptr.astype(np.int64)
    ix = L.indices.astype(np.int32)
    dt = L.data
    del L
    # JACOBI: the diagonal is each node's summed arc weight, the scale its
    # arc count sets; a node without an arc has no row and stays where it is
    dinv = np.where(deg > 0, 1.0 / np.where(deg > 0, deg, 1.0), 0.0)
    blk = _LAP_BLOCK
    nblk = -(-N // blk)
    # the pool's shares in whole blocks, balanced by the rows' stored entries
    bnnz = ip[np.minimum(np.arange(nblk + 1) * blk, N)]
    th = max(1, min(int(threads), nblk))
    cut = np.unique(np.searchsorted(bnnz, np.linspace(0, bnnz[-1], th + 1)))
    cut[0], cut[-1] = 0, nblk
    spans = [(int(cut[i]), int(cut[i + 1])) for i in range(len(cut) - 1)
             if cut[i + 1] > cut[i]]
    R = B
    P = dinv[:, None] * R
    Q = np.empty((N, 2))
    part1 = np.zeros((nblk, 2))
    part2 = np.zeros((nblk, 4))
    rz = (R * R * dinv[:, None]).sum(axis=0)
    rr = nb * nb
    ex = ThreadPoolExecutor(len(spans)) if len(spans) > 1 else None

    def _run(f, *args):
        if ex is None:
            f(*args, *spans[0], blk)
        else:
            list(ex.map(lambda s: f(*args, *s, blk), spans))

    try:
        for _ in range(int(maxiter)):
            _run(_1d_lap_mv, ip, ix, dt, P, Q, part1)
            pq = part1.sum(axis=0)
            alpha = np.where(done | (pq == 0), 0.0,
                             rz / np.where(pq != 0, pq, 1.0))
            _run(_1d_cg_step, X, R, P, Q, dinv, alpha, part2)
            s = part2.sum(axis=0)
            rz_new, rr = s[:2], s[2:]
            done = done | (np.sqrt(rr) <= rtol * nb)
            if done.all():
                break
            beta = np.where(done | (rz == 0), 0.0,
                            rz_new / np.where(rz != 0, rz, 1.0))
            _run(_1d_cg_dir, P, R, dinv, beta)
            rz = rz_new
    finally:
        if ex is not None:
            ex.shutdown()
    if not done.all():
        warnings.warn(
            f'fit1d_network(): a network solve stopped at {int(maxiter)} iterations, '
            f'relative residual {float(np.max(np.sqrt(rr) / np.where(nb > 0, nb, 1))):.1e} '
            f'(asked {rtol:g}); its answer is the last iterate')
    return X


# HOW MANY ARCS A NODE MAY BRING TO THE NETWORK. Not a quality threshold --
# `threshold` is that -- but a bound on redundancy: beyond this many arcs a
# node is drawing repeatedly from the same neighbourhood, so the rows stop
# carrying independent information while the solve keeps paying for them.
# Applied AFTER the fits, by fitted coherence, so no pair that only fits
# coherent once its model is removed can be lost to a raw ranking; the cap
# only sizes the solve. Thirty-six is the independence cell's own count on
# the reference grid, and with one candidate per 2 x 2 cells it holds the
# solve near the size it had with the coarser winner boxes.
_ARC_CAP = 36


def _1d_arc_cap(ai, aj, gk):
    """The arcs that at least one end takes: the mask of the arcs (ai, aj) among the
    `_ARC_CAP` most coherent (`gk`) of their first end or of their second end, each
    end's list its own; equal coherences rank in the order given.

    >>> gk = np.linspace(0.9, 0.5, _ARC_CAP + 2)
    >>> keep = _1d_arc_cap(np.zeros(_ARC_CAP + 2, int), np.r_[np.ones(_ARC_CAP + 1, int), 2], gk)
    >>> np.flatnonzero(~keep).tolist() == [_ARC_CAP]
    True
    """
    keep = np.zeros(len(ai), dtype=bool)
    for ends in (ai, aj):
        o = np.lexsort((-gk, ends))
        e = ends[o]
        first = np.r_[True, e[1:] != e[:-1]]
        rank = np.arange(len(e))
        rank -= np.maximum.accumulate(np.where(first, rank, 0))
        keep[o[rank < _ARC_CAP]] = True
    return keep


def _1d_ps_network(U, iy, ix, date_values, *, bperp=None, window=(32, 128),
                   threshold=0.5, geometry, budget=None, consensus,
                   iterations=8, max_dh=25.0, max_dv=25.0, step_dh=8.0,
                   step_dv=2.0, max_seasonal=5.0, err_dh=4.0, err_dv=1.0,
                   threads=None, debug=False, arcs=None):
    """The network over the nodes ALONE -- no raster, so no scene in memory.

    Every argument is a node quantity, which is why this stage can be run once
    over nodes gathered from several blocks or several bursts: the arcs are
    fitted between phasor columns and the datum is per component, neither of
    which asks where the pixels were stored.

    Returns the solved node table, or None when no network could be formed.
    """
    from concurrent.futures import ThreadPoolExecutor
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    from .utils_dask import cluster_cores
    _nth = max(1, int(threads) if threads else cluster_cores()[1])
    _ma = _1d_consensus(consensus)
    _ii = max(1, int(iterations))
    Un = np.ascontiguousarray(U, dtype=np.complex64)
    iy = np.asarray(iy)
    ix = np.asarray(ix)
    n = Un.shape[0]
    wy, wx, pey, pex = _1d_windows(window)
    _fit_stats.reset(nodes=0, arcs=0, dropped=0, components=[],
                                 fill_order=[])
    _mark = time.monotonic()
    if n < 2 or len(iy) < 2:
        return None
    t, ele2phase, meter2rad, car = _1d_fit_frame(date_values, bperp,
                                                 geometry, n)
    # THE BOUNDS ARE STATED IN METRES AND MM/YR AND USED IN RADIANS. A metre of
    # height and a mm/yr of rate carry different amounts of phase, so the two
    # are not interchangeable numbers -- they are one statement about how far a
    # measurement may sit from the solve, each in its own unit.
    _err_h = float(err_dh) * meter2rad
    _err_v = float(err_dv) * meter2rad / 1e3
    # ---- the arcs: every pair inside the PS window, IN BATCHES ----------
    # scaled so the window becomes the unit box, then a Chebyshev query is
    # exactly "inside the window" and costs O(N k) rather than O(N^2)
    #
    # NOTHING OF PAIR LENGTH IS EVER HELD. Every pair inside the extent is
    # fitted, but only the few that clear `threshold` are kept, so the pairs
    # arrive a chunk of nodes at a time, each chunk is fitted in batches
    # sized by `budget`, and a batch's survivors are appended before the next
    # batch exists. The pair list the tree would hand back in one piece and
    # the per-pair results -- tens of gigabytes on a dense scene, for a set
    # the threshold and the cap then threw away -- never exist.
    #
    # NOR ARE ALL THE SURVIVORS. On a dense coherent scene most of them clear
    # the threshold and the cap (`_1d_arc_cap`) then drops nearly all, so the
    # cap is applied to the arcs held whenever they have doubled since the
    # last time. An arc it drops there has `_ARC_CAP` better ones at both of
    # its ends, and arcs met later only push it further down: the cap over the
    # arcs left is the cap over all of them.
    hy, hx = max(pey // 2, 1), max(pex // 2, 1)
    _thr = float(threshold)
    # a batch's own arrays -- two indices, coherence, height, rate, seasonal
    # -- are of order sixty bytes per arc; the fit sizes its own transients
    # against the same budget inside
    _B = max(_nth * 4, int(_1d_budget_mb(budget) * 1024 * 1024 // 64))
    _acc = {k: [] for k in ('i', 'j', 'g', 'dh', 'dv', 'ds')}
    _n_fit = _n_good = _held = 0
    _hold = _most = 4 * _B              # the arcs held before the next cap, and the least of it

    def _fit_batch(a_, b_):
        """One batch of arcs, threaded across `_nth` slices."""
        m = len(a_)
        g_ = np.empty(m, np.float32)
        dh_ = np.empty(m)
        dv_ = np.empty(m)
        ds2 = np.empty(m, np.complex128)

        # ONE ORIENTATION PER ARC IN THE NODE TABLE. The tree hands pairs
        # over as (min, max) of ITS indices and a caller as it likes; formed
        # the two ways the same arc differs in its last bits -- the complex
        # product is not symmetric under a swap -- and a lattice fit can
        # answer a near-tie one cell apart on them, where a continuous one
        # converged to the same point. Formed lower column first and negated
        # back, the arc's bytes, and so its fit, are the same whoever
        # enumerated it.
        _lo, _hi, _neg = np.minimum(a_, b_), np.maximum(a_, b_), a_ > b_

        def _run(sel, budget_):
            step = max(1, int(_1d_budget_mb(budget_) * 1024 * 1024
                              // max(n * 16, 1)))
            for b0 in range(0, len(sel), step):
                s_ = sel[b0:min(b0 + step, len(sel))]
                arc = _1d_arc_product(Un[:, _lo[s_]], Un[:, _hi[s_]])
                g_[s_], dh_[s_], dv_[s_], ds2[s_] = _1d_arc_fit(
                    arc, ele2phase, t, meter2rad, max_dh, max_dv, step_dh,
                    step_dv, budget_, max_seasonal, iterations=iterations,
                    threshold=_thr)
                _n = s_[_neg[s_]]
                dh_[_n] = -dh_[_n]
                dv_[_n] = -dv_[_n]
        if _nth > 1 and m > _nth:
            # arcs are independent; slices of them fit concurrently
            from concurrent.futures import ThreadPoolExecutor
            _bnd = np.linspace(0, m, _nth * 4 + 1).astype(np.int64)
            _idx = np.arange(m)
            with ThreadPoolExecutor(_nth) as _ex:
                list(_ex.map(lambda i: _run(
                    _idx[_bnd[i]:_bnd[i + 1]],
                    _1d_budget_mb(budget) / _nth), range(_nth * 4)))
        else:
            _run(np.arange(m), budget)
        return g_, dh_, dv_, ds2

    def _batches(a_, b_):
        nonlocal _n_fit, _n_good, _held, _hold
        for b0 in range(0, len(a_), _B):
            sl = slice(b0, min(b0 + _B, len(a_)))
            g_, dh_, dv_, ds2 = _fit_batch(a_[sl], b_[sl])
            _n_fit += sl.stop - sl.start
            ok = np.isfinite(g_) & (g_ >= _thr)
            if ok.any():
                _acc['i'].append(a_[sl][ok])
                _acc['j'].append(b_[sl][ok])
                _acc['g'].append(g_[ok])
                _acc['dh'].append(dh_[ok])
                _acc['dv'].append(dv_[ok])
                _acc['ds'].append(ds2[ok])
                _m = len(_acc['g'][-1])
                _n_good += _m
                _held += _m
            if _ARC_CAP and _held > _hold:
                _k = _1d_arc_cap(*(np.concatenate(_acc[k]) for k in ('i', 'j', 'g')))
                for k in _acc:
                    # one array at a time: the held arcs never exist twice
                    _acc[k] = [np.concatenate(_acc[k])[_k]]
                _held = len(_acc['g'][0])
                _hold = max(_most, 2 * _held)

    if arcs is None:
        # A CHUNK OF NODES AT A TIME: the chunk's nodes are queried against
        # the whole tree and each pair is taken once, from its lower end. The
        # chunk is sized from the degree the previous one measured, so that
        # its pair records stay near one batch whatever the density.
        # IN THE TREE'S LEAF ORDER, NOT INDEX ORDER. The arcs keep the order
        # they are found in, and the solve below walks its sparse system in
        # that order: chunks of spatial neighbours give it the locality the
        # one-piece tree query gave, chunks of consecutive indices do not,
        # and the robust pass was measured well slower on the same arcs
        # ordered the second way.
        pts = np.c_[iy / hy, ix / hx]
        tree = cKDTree(pts)
        _leaf = np.asarray(tree.indices, dtype=np.int64)
        _rank = np.empty(len(iy), np.int64)
        _rank[_leaf] = np.arange(len(iy))
        _chunk = min(len(iy), 256)
        c0 = 0
        while c0 < len(iy):
            c1 = min(len(iy), c0 + _chunk)
            _sub = _leaf[c0:c1]
            rec = cKDTree(pts[_sub]).sparse_distance_matrix(
                tree, 1.0, p=np.inf, output_type='ndarray')
            gi = _sub[rec['i'].astype(np.int64)]
            gj = rec['j'].astype(np.int64)
            # each pair once: from the chunk's node when the partner is not
            # in an earlier chunk, which the leaf rank decides. LOWER INDEX
            # FIRST, as the one-piece query oriented them: the cap below
            # ranks a node's arcs as their first end and as their second end
            # separately, so the orientation is part of what it keeps.
            m_ = _rank[gj] > _rank[gi]
            a_ = np.minimum(gi, gj)[m_]
            b_ = np.maximum(gi, gj)[m_]
            del rec, gi, gj, m_
            _deg = max(1.0, 2.0 * len(a_) / max(c1 - c0, 1))
            _chunk = int(min(len(iy), max(64, _B // _deg)))
            _batches(a_, b_)
            del a_, b_
            c0 = c1
    else:
        # THE CALLER'S ARCS, as (n_arcs, 2) node indices. An exhaustive
        # candidate search has already met every pair inside
        # the window and knows which ones hold a coherent arc; over its dense
        # node set every pair would be hundreds of millions of fits for arcs
        # the search has already rejected. Nothing below this line changes:
        # the arcs are fitted, capped at _ARC_CAP, weighted, gated and solved
        # exactly as the tree's pairs would be.
        pairs = np.ascontiguousarray(np.asarray(arcs, dtype=np.int64)
                                     .reshape(-1, 2))
        _batches(pairs[:, 0], pairs[:, 1])
        del pairs
    if _n_fit < 3:
        return None
    _lap, _mark = _1d_lap(_mark)
    if debug:
        print(f'DEBUG: arcs     {_n_fit:,} pairs fitted, {_n_good:,} '
              f'>= {_thr}  ({100 * _n_good / max(_n_fit, 1):.1f}%)'
              f'   {_lap:.1f}s', flush=True)
    if _n_good < 3:
        if debug:
            print('DEBUG: fewer than 3 arcs cleared the threshold', flush=True)
        return None
    ai, aj, gk, dh, dv, ds_ = (np.concatenate(_acc.pop(k)) for k in
                               ('i', 'j', 'g', 'dh', 'dv', 'ds'))
    del _acc

    # ---- A NODE'S BEST `_ARC_CAP` ARCS, AND NO MORE ---------------------
    # A node's degree is its PS density times the window's area, so it grows
    # without bound as a scene gets denser while the window stays fixed -- and
    # the least-squares system grows with it. Past some number of arcs a node
    # is not being measured any better: the extra ones are drawn from the same
    # neighbourhood as the ones already kept, so they add rows without adding
    # independent constraint, and the robust pass has to judge every one of
    # them. On a sparse scene the cap is inert; on a dense one it is what keeps
    # the solve proportional to the ground rather than to the density.
    #
    # AN ARC SURVIVES IF EITHER END STILL WANTS IT, which is what makes this
    # safe. Capping each node's own list independently would drop the long
    # arcs that tie distant groups together -- they rank low for both ends
    # because coherence falls with distance -- and the network would fall into
    # pieces, each with its own free datum, which is far worse than any noise
    # the cap removes. Keeping an arc that either end still ranks means a node
    # cannot be isolated by another node's budget, and a long arc survives as
    # long as one of its ends has room for it.
    #
    # Redundancy is still what the screen is made of; only the excess beyond
    # what a node can use is rationed, and the robust pass below decides which
    # of the rest the network believes.
    if _ARC_CAP and len(ai) > 1:
        _cap_keep = _1d_arc_cap(ai, aj, gk)
        if not _cap_keep.all():
            ai, aj = ai[_cap_keep], aj[_cap_keep]
            dh, dv, ds_ = dh[_cap_keep], dv[_cap_keep], ds_[_cap_keep]
            gk = gk[_cap_keep]
        _lap, _mark = _1d_lap(_mark)
    if debug:
        if len(ai) < _n_good:
            print(f'DEBUG: cap      {_n_good - len(ai):,} of '
                  f'{_n_good:,} arcs beyond {_ARC_CAP} per node dropped'
                  f'   {_lap:.1f}s', flush=True)
        print(f'DEBUG:          gamma of the arcs kept p50 {np.median(gk):.3f}  '
              f'p90 {np.percentile(gk, 90):.3f}  max {gk.max():.3f}',
              flush=True)
    # ONE ORDER FOR THE SOLVE. The arcs arrive in whatever order the tree or
    # a caller enumerated them, and the solve below is iterative: its last
    # bits, and with them a knife-edge rejection, follow the row order.
    # Sorted by their ends the same arcs give the same system whoever handed
    # them over, so the network is a function of the arcs alone.
    if len(ai):
        _o = np.lexsort((aj, ai))
        ai, aj, dh, dv, ds_, gk = ai[_o], aj[_o], dh[_o], dv[_o], ds_[_o], gk[_o]
    N = len(iy)
    gtake = gk

    def _incidence(a_, b_, m):
        return coo_matrix((np.tile([1.0, -1.0], m),
                           (np.repeat(np.arange(m), 2), np.c_[a_, b_].ravel())),
                          shape=(m, N)).tocsr()

    def _wsolve2(a_, b_, rhs_a, rhs_b, w):
        """The height and the rate solved at once, on the arcs (a_, b_).

        Every pass of the reweighting and every pass of the gate solves the
        network TWICE, once for each quantity, and the two share the arcs and
        the weights and depend on nothing of each other's -- so they share
        every pass over the Laplacian (`_1d_lap_solve`), on the stage's threads.
        These solves were the great majority of the stage.
        """
        x = _1d_lap_solve(a_, b_, w, N, np.c_[rhs_a, rhs_b], threads=_nth)
        return x[:, 0], x[:, 1]

    def _mad(r):
        return 1.4826 * float(np.median(np.abs(r - np.median(r))))

    # ---- REJECT ARCS THE NETWORK CONTRADICTS ---------------------------
    # An arc's coherence says how well it fits its OWN phase; it does not say
    # whether it agrees with the rest of the network, and the two are close to
    # independent. Plain least squares cannot tell the difference: it has no
    # way to reject one equation, so a contradicted arc is absorbed by
    # spreading its error over every arc that shares a node with it. On a
    # thinly connected node that is the whole solution.
    #
    # IRLS finds them, then they are DROPPED rather than down-weighted, and
    # the survivors are solved exactly. A down-weighted arc still perturbs the
    # answer and still holds its nodes in the component; a dropped one leaves
    # a node unsupported, which is the honest outcome -- that node had no
    # consistent measurement.
    G = _incidence(ai, aj, len(ai))
    w_ = gtake.astype(np.float64)
    r_h = r_v = None
    for _ in range(_ii):
        _xh, _xv = _wsolve2(ai, aj, dh, dv, w_)
        r_h = G @ _xh - dh
        r_v = G @ _xv - dv
        # per NODE, not pooled: judged against its own arcs' scatter
        # ONE ROBUST SCALE FOR THE NETWORK, per pass: the scale of every
        # arc's residual against the current solve. A scale per node was
        # tried, floored at twice the network's and capped at the network's
        # own -- which is the network's own for every node, so it changed
        # nothing and cost a pass over the nodes in Python each iteration.
        s_h, s_v = max(_mad(r_h), 1e-12), max(_mad(r_v), 1e-12)
        z = np.maximum(np.abs(r_h) / s_h, np.abs(r_v) / s_v)
        w_ = gtake / np.maximum(z, 1.0)
    # scale from the ROBUST fit, so the outliers do not set their own bar
    # ---- REJECT, RE-SOLVE, RE-CHECK, UNTIL IT SETTLES -------------------
    # The gate promises that no surviving arc sits further than `err_dh` and
    # `err_dv` from the solution. Rejecting once cannot deliver it:
    # removing arcs MOVES the solution, and an arc validated against the old
    # one may sit well outside the gate of the new one -- measured, a fifth of
    # the arcs were rejected, and 2.4% of the survivors then had a residual
    # more than three times what the gate had seen.
    #
    # So the gate is re-applied to the solution it produced, until the
    # surviving set stops changing. Then the promise is true of the answer
    # that ships rather than of an intermediate nobody receives. It converges
    # in a few passes because each one removes less than the last; the cap is
    # only to bound the work if it ever oscillates between two sets.
    # THE SCALE IS ESTIMATED ONCE AND HELD. It describes the measurement
    # noise, which does not change because arcs were deleted -- only the
    # SOLUTION does. Re-estimating it every pass makes the gate feed on
    # itself: a cleaner set gives a tighter scale, which rejects more, which
    # tightens it again, and the loop erodes the network instead of settling.
    # Measured that way it removed a further 2 000 arcs and 35 nodes and still
    # left arcs at z = 101, because the bar moved under them.

    def _gate(idx):
        """Residual of the solve on `idx`, scored against the HELD scale."""
        a_, b_ = ai[idx], aj[idx]
        G_ = _incidence(a_, b_, len(idx))
        _xh_, _xv_ = _wsolve2(a_, b_, dh[idx], dv[idx], w_[idx])
        rh_ = G_ @ _xh_ - dh[idx]
        rv_ = G_ @ _xv_ - dv[idx]
        # ABSOLUTE, NOT RELATIVE. Scored against a robust sigma an arc could
        # widen the bar that judged it: a node whose arcs were uniformly wrong
        # got a scale to match and kept them all. The bound the caller stated
        # cannot be widened by what it is judging.
        z_ = np.maximum(np.abs(rh_) / _err_h, np.abs(rv_) / _err_v)
        return z_, rv_

    if True:
        keep_arc = np.ones(len(ai), dtype=bool)
        _passes = 0
        # HOW MANY TIMES TO REJECT AND RE-SOLVE. The same count that governs
        # the IRLS reweighting: both are iterative refinements of one solve
        # and there is no reason for a caller to reason about them separately.
        # The loop stops as soon as the surviving set repeats, so this only
        # bounds an oscillation -- how many are actually used depends on
        # `err_dh` and `err_dv`, since a tighter gate removes more per pass and
        # takes longer to settle.
        for _passes in range(1, _ii + 1):
            _idx = np.flatnonzero(keep_arc)
            _z, _rv2 = _gate(_idx)
            _ok = _z <= 1.0
            if _ok.all():
                break                      # the gate holds on its own solution
            _new = np.zeros(len(ai), dtype=bool)
            _new[_idx[_ok]] = True
            if _new.sum() < 3:
                break
            keep_arc = _new
        if debug:
            # evaluated ONCE on the set that actually survived, so the numbers
            # describe the arcs the answer is built from
            _idx = np.flatnonzero(keep_arc)
            _dbg_z, _dbg_rv = _gate(_idx)
            _gate_passes = int(_passes)
    if keep_arc.sum() < 3:
        return None
    rejected = int((~keep_arc).sum())
    _lap, _mark = _1d_lap(_mark)
    if debug:
        print(f'DEBUG: IRLS     {rejected:,} of {len(ai):,} arcs rejected '
              f'beyond {err_dh:g} m / {err_dv:g} mm/yr  '
              f'({100 * rejected / max(len(ai), 1):.1f}%)'
              f'   {_lap:.1f}s', flush=True)
    # how much of each node's own support the rejection took away
    drej = np.bincount(np.r_[ai[~keep_arc], aj[~keep_arc]], minlength=N)

    # ---- THE FLOOR IS A FIXED POINT, NOT ONE PASS ----------------------
    # Dropping a node whose support is too thin takes its arcs with it, and
    # that lowers its PARTNERS' counts -- which can put them under the floor
    # in turn. Testing once leaves nodes standing on support that has since
    # been removed.
    #
    # The worse half is what it does to the COMPONENTS. A candidate below the
    # floor is never reported, but its arcs stay in the graph, so it still
    # BRIDGES: two groups that share no tested path are welded into one
    # component and handed a common datum on the strength of a node the same
    # rule just refused to report. The output then shows plainly disconnected
    # ground carrying the main component's label, which is not a thin answer
    # but a wrong one -- values presented as comparable that rest on no
    # measured connection.
    #
    # So the test is applied until it stops removing anything. That is the
    # k-core of the surviving-arc graph at k = `consensus`, and it is what
    # the single pass was always reaching for.
    _flr = _ma
    # counted BEFORE the floor runs: nodes the robust pass left with no arc at
    # all. Afterwards every removed node has none, so the two stop being
    # different questions and the distinction has to be taken here.
    _iso0 = int((np.bincount(np.r_[ai[keep_arc], aj[keep_arc]],
                             minlength=N) == 0).sum())
    _kalive = np.ones(N, dtype=bool)
    _kpass = 0
    while True:
        _kd = np.bincount(np.r_[ai[keep_arc], aj[keep_arc]], minlength=N)
        _kdrop = _kalive & (_kd < _flr)
        if not _kdrop.any():
            break
        _kalive &= ~_kdrop
        keep_arc = keep_arc & _kalive[ai] & _kalive[aj]
        _kpass += 1
        if keep_arc.sum() < 3:
            break
    if debug and _kpass > 1:
        print(f'DEBUG: floor    {_kpass} passes to reach the fixed point; '
              f'{int((~_kalive).sum())} of {N} candidates under {_flr} arc(s)',
              flush=True)
    if keep_arc.sum() < 3:
        if debug:
            print('DEBUG: fewer than 3 arcs survive the consensus floor',
                  flush=True)
        return None

    if debug:
        # RE-EVALUATED ON THE ARCS THAT SHIP. The gate above ran before the
        # floor removed anything, so its residuals described a larger set than
        # the answer is built from -- and `arc_z` would no longer line up with
        # `arc_dh`, which is the one thing a caller reading them together
        # needs.
        _idx = np.flatnonzero(keep_arc)
        _dbg_z, _dbg_rv = _gate(_idx)

    # THE CLOSURE BELOW IS CIRCULAR IF IT SEES SURVIVORS ONLY. IRLS rejects
    # the arcs that disagree with the solve, so a residual measured over what
    # is left is a property of the selection as much as of the solution. Keep
    # the arcs as they were, and report both.
    _pre = ((ai.copy(), aj.copy(), dh.copy(), dv.copy(), keep_arc.copy())
            if debug else None)
    ai, aj, dh, dv, ds_, gtake = (ai[keep_arc], aj[keep_arc], dh[keep_arc],
                                  dv[keep_arc], ds_[keep_arc], gtake[keep_arc])

    dcount = np.bincount(np.r_[ai, aj], minlength=N)
    # each node's coherence is the mean over the arcs that actually hold it
    _gsum = np.bincount(np.r_[ai, aj], weights=np.r_[gtake, gtake], minlength=N)
    gnode = np.where(dcount > 0, _gsum / np.maximum(dcount, 1), np.nan)
    ncomp, lab = connected_components(
        coo_matrix((np.ones(len(ai)), (ai, aj)), shape=(N, N)), directed=False)
    # CONNECTED IS THE ONLY REQUIREMENT. A node with no surviving arc has no
    # datum -- nothing places it against anything else -- so it cannot be
    # reported. One surviving arc is enough, because of WHAT survival means
    # here: the robust pass has already rejected every arc the network
    # contradicts, so a node holding one arc holds one the network AGREES
    # with. Counting arcs a second time would re-ask a question the rejection
    # already answered.
    #
    # `consensus` SURVIVING ARCS, THE SAME NUMBER THE ATTACHMENT ASKS OF A DS.
    # One question asked twice: an arc must agree with the network, a partner
    # must agree with the other partners. A node reported on fewer than that
    # rests on measurements too few to have been checked against each other.
    #
    # These are SURVIVORS, so the count is what remains after the robust pass
    # rejected every arc the network contradicted -- the agreement is tested
    # there, and this requires enough of it to have been tested at all.
    #
    # It was briefly relaxed to 1, while `degree` capped arcs per node: the cap
    # starved nodes below the count and the ARC BUDGET decided how many PS
    # existed, which is not a property of the data. `degree` is gone and every
    # arc clearing `threshold` now enters, so a node short of survivors is
    # genuinely short of support.
    live = dcount >= _ma
    _lap, _mark = _1d_lap(_mark)
    if debug:
        # NODES LOST BEFORE ANY COMPONENT EXISTS. A node whose every arc was
        # rejected holds no datum and cannot be reported. Counted separately
        # from the component floor below: the two are different losses at
        # different stages, and a single "kept" total hides which is which.
        print(f'DEBUG: solve     {int((~live).sum())} of {len(live)} nodes '
              f'left under {_flr} surviving arc(s)'
              f'  ({_iso0} held none even before the floor)'
              f'   {_lap:.1f}s', flush=True)
    if not live.any():
        return None

    # ---- integrate, one free datum per component -----------------------
    # THE SOLUTION THE GATE VALIDATED IS THE SOLUTION THAT SHIPS. The robust
    # pass rejects arcs whose residual exceeds `err_dh` or `err_dv` --
    # but of ITS OWN solution. Re-solving the survivors under different
    # weights answers a different question, and the guarantee then attaches to
    # a solution nobody receives: measured, 4% of surviving arcs had a
    # residual more than three times larger in the coherence-weighted resolve
    # than in the one the gate approved.
    #
    # So the robust weights are carried through rather than discarded. They
    # already contain the coherence -- `w_ = gtake / max(z, 1)` -- so an arc
    # is weighted by its own quality AND by how far it sits from the
    # consensus, which is strictly more information than coherence alone.
    w_fin = w_[keep_arc]
    hgt, vel = _wsolve2(ai, aj, dh, dv, w_fin)
    anr, ani = _wsolve2(ai, aj, ds_.real, ds_.imag, w_fin)
    for c in np.unique(lab[live]):
        k = live & (lab == c)
        hgt[k] -= np.median(hgt[k])
        vel[k] -= np.median(vel[k])
        # the annual datum is a complex MEAN: a componentwise median does not
        # transform as a complex number, so the gauge it fixes would depend on
        # which epoch t was measured from
        anr[k] -= np.mean(anr[k])
        ani[k] -= np.mean(ani[k])

    sel = np.where(live)[0]
    # ---- model parameters at every node ---------------------------------
    # NO PHASE IS RETURNED. fit1d_network() emits the model only; phase is
    # reconstructed on demand by predict(model), which lets the caller
    # choose what to remove. Assembling n_dates complex planes here and
    # throwing them away cost one plane per date per chunk for nothing.
    # TOPOGRAPHY IS THE ONLY THING REMOVED. The height term is the one part
    # of the fitted model that is not ground motion, so taking it out leaves
    # a DISPLACEMENT series: rate, seasonal and whatever else the scatterer
    # actually did all stay. Removing rate and seasonal as well would leave a
    # residual, which is a different product and the one the atmospheric
    # screen used to be built from.
    #
    # Nothing is interpolated. A node has a measurement and its neighbours do
    # not: pixels without a node stay NaN, which is what they are.

    sy_, sx_ = iy[sel], ix[sel]
    comps = []
    # A COMPONENT MUST BE ABLE TO MEET THE CONSENSUS IT IS JUDGED BY. Each
    # component carries its own free datum, so a small one is not a sparser
    # answer -- it is a separately-datumed one, resting on however few arcs
    # its handful of nodes could form. `consensus` already states how many
    # agreeing measurements a value must rest on before it is reported; a
    # component with fewer nodes than that cannot supply them even in
    # principle. It is the caller's own requirement applied to the network
    # itself, not a second threshold: ask for less and smaller ones qualify.
    _cmin = int(_ma) if _ma is not None else 1
    for c in np.unique(lab[sel]):
        k = np.where(lab[sel] == c)[0]
        if len(k) < _cmin:
            continue
        comps.append((len(k), float(np.median(dcount[sel][k])), k))
    if not comps:
        return None
    # AT MOST _MAX_COMPONENTS, LARGEST FIRST -- past it an int8 label would
    # fold component 128 onto -128 and two unrelated datums would read as one.
    # What is dropped is the smallest, which is also the least trustworthy.
    comps.sort(key=lambda c: -c[0])
    if debug:
        _seen = sorted((int((lab[sel] == c).sum())
                        for c in np.unique(lab[sel])), reverse=True)
        _drop = [z for z in _seen if z < _cmin]
        print(f'DEBUG: network  {len(_seen)} connected component(s); '
              f'{len(_drop)} below the {_cmin}-node consensus floor',
              flush=True)
        # THE FIVE LARGEST, then one line for the rest: a scene solves into
        # one or a few real components and a long tail of two- and three-node
        # fragments, and a screen of those tells nothing the count above did.
        for _n_, _d_, _k_ in comps[:5]:
            print(f'DEBUG:          size {_n_:>6,}   arcs/node {_d_:5.1f}',
                  flush=True)
        if len(comps) > 5:
            _rest = comps[5:]
            print(f'DEBUG:          ... and {len(_rest)} smaller: sizes '
                  f'{_rest[-1][0]:,}-{_rest[0][0]:,}, '
                  f'{sum(c[0] for c in _rest):,} nodes in all', flush=True)
        if _drop:
            # SIZES, not just a count. "3 dropped" hides whether that is six
            # nodes or twenty; the floor is per COMPONENT, so a total far
            # above it can still be made of pieces every one of which is
            # below it.
            print(f'DEBUG:          dropped sizes {_drop}  '
                  f'= {sum(_drop)} nodes, each below {_cmin}', flush=True)
    dropped = max(0, len(comps) - _MAX_COMPONENTS)
    comps = comps[:_MAX_COMPONENTS]
    order_size = sorted(range(len(comps)), key=lambda z: -comps[z][0])
    label_of = {z: r for r, z in enumerate(order_size)}
    order_prio = sorted(range(len(comps)), key=lambda z: (-comps[z][1],
                                                          -comps[z][0]))
    # Each node belongs to exactly one component, so writing them cannot
    # contest a pixel.
    keep = []
    for z in order_prio:
        k = comps[z][2]
        keep.append(k)
    kk = np.concatenate(keep)
    lab_all = np.array([label_of[z] for z in order_prio
                        for _ in range(len(comps[z][2]))], dtype=np.int8)
    k_mm = meter2rad * 1e-3

    _fit_stats.reset(
        nodes=int(len(kk)), arcs=int(len(ai)), dropped=int(dropped),
        arcs_rejected=int(rejected),
        degree_rejected=drej[sel][kk].astype(np.int32),
        components=[dict(label=label_of[z], size=comps[z][0],
                         degree=comps[z][1],
                         iy=sy_[comps[z][2]].copy(), ix=sx_[comps[z][2]].copy())
                    for z in order_prio],
        fill_order=[label_of[z] for z in order_prio],
        # the network solution itself, per node, in physical units -- the
        # datum is per component and already applied, so these are relative
        # to their own component and free by one constant each
        iy=sy_[kk].copy(), ix=sx_[kk].copy(),
        label=lab_all,
        degree=dcount[sel][kk].astype(np.int32),
        # RADIANS, matching `_1d_arc_fit`'s (gamma, height_rad,
        # velocity_rad_yr, seasonal_rad). Converting to mm or metres in here
        # would put a second length convention inside the library, when
        # `displacement_los()` is meant to be the only place one appears.
        height_rad=hgt[sel][kk].astype(np.float32),
        velocity_rad_yr=vel[sel][kk].astype(np.float32),
        seasonal_rad=(anr[sel][kk] + 1j * ani[sel][kk]).astype(np.complex64))

    if debug:
        _dn = dcount[sel][kk]
        _gn = gnode[sel][kk]
        _gn = _gn[np.isfinite(_gn)]
        print(f'DEBUG: solved   {len(kk)} of {len(live)} nodes kept, '
              f'{int(dropped)} component(s) dropped past the int8 label limit'
              f'   {_1d_lap(_mark)[0]:.1f}s', flush=True)
        print(f'DEBUG:          arcs/node p50 {np.median(_dn):.0f}  '
              f'min {_dn.min()}  max {_dn.max()}', flush=True)
        if len(_gn):
            print(f'DEBUG:          node gamma p50 {np.median(_gn):.3f}  '
                  f'p10 {np.percentile(_gn, 10):.3f}', flush=True)
        # DOES THE SOLUTION SATISFY ITS OWN ARCS? The network solve defines the
        # datum every attached pixel inherits, so its self-consistency is the
        # property to report -- not how coherent the arcs were, which is a
        # different question already answered above. Differences, so the free
        # datum cannot enter.
        _rv = np.abs((vel[ai] - vel[aj]) - dv) / meter2rad * 1e3      # mm/yr
        _rh = np.abs((hgt[ai] - hgt[aj]) - dh) / meter2rad            # m

        # PER COMPONENT, NOT POOLED. Each carries its own datum, so its
        # closure is its own property: a small component whose arcs agree is
        # usable on that datum, and pooling would hide it behind a larger one
        # that does not. Arcs belong to a component when BOTH ends do.
        if _pre is not None:
            _pa, _pj, _pdh, _pdv, _pk = _pre
            _prv = np.abs((vel[_pa] - vel[_pj]) - _pdv) / meter2rad * 1e3
            _prh = np.abs((hgt[_pa] - hgt[_pj]) - _pdh) / meter2rad
            _f = np.isfinite(_prv) & np.isfinite(_prh)
            if _f.any():
                print(f'DEBUG:          PS closure over ALL {int(_f.sum()):,} '
                      f'fitted arcs, rejected included -- the unselected view:',
                      flush=True)
                print(f'DEBUG:            per arc   rate p50 '
                      f'{np.median(_prv[_f]):.3f} p90 '
                      f'{np.percentile(_prv[_f], 90):.3f} mm/yr   height p50 '
                      f'{np.median(_prh[_f]):.2f} p90 '
                      f'{np.percentile(_prh[_f], 90):.2f} m', flush=True)
        _gt = np.asarray(gtake, float)
        _gt = _gt[np.isfinite(_gt)]
        if len(_gt):
            # WHAT THE SOLVE ACTUALLY RESTED ON. The cap keeps a node's best
            # arcs, so the solved set sits far above the threshold that let
            # them in, and judging the residual against `threshold` judges a
            # population that was never used.
            print(f'DEBUG:          solved arcs gamma p50 {np.median(_gt):.3f}'
                  f'  p10 {np.percentile(_gt, 10):.3f}'
                  f'  p90 {np.percentile(_gt, 90):.3f}'
                  f'   (threshold was {float(threshold):.2f})', flush=True)
        print(f'DEBUG:          PS closure by component, SURVIVING arcs only '
              f'(selected for agreeing -- optimistic; the 5 largest):',
              flush=True)
        for _z in sorted(order_prio, key=lambda z: -comps[z][0])[:5]:
            _kk2 = comps[_z][2]
            _nodes = sel[_kk2]
            _mask = np.zeros(N, dtype=bool); _mask[_nodes] = True
            _sel_a = _mask[ai] & _mask[aj]
            if not _sel_a.any():
                continue
            _cv, _ch = _rv[_sel_a], _rh[_sel_a]
            # THE TAIL, NOT JUST THE EXTREME. The rejection cuts at a multiple
            # of a robust scale, so the largest survivor is near that bar by
            # construction and says nothing on its own; how many arcs sit out
            # there is the question the bar cannot answer.
            # WHERE THE BAD ARCS ARE. Most arcs close far better than their
            # own coherence implies, so the ones that do not are a separate
            # population rather than the tail of one. If they concentrate on a
            # few nodes the fault is those nodes; if they are spread evenly it
            # is the arc fit.
            _bd = np.isfinite(_ch) & (_ch > err_dh)
            if _bd.any():
                _ea = ai[_sel_a]; _eb = aj[_sel_a]
                _bc = np.bincount(np.r_[_ea[_bd], _eb[_bd]], minlength=N)
                _tc = np.bincount(np.r_[_ea, _eb], minlength=N)
                _bn = _bc[_nodes]; _tn = _tc[_nodes]
                _sv = np.sort(_bn)[::-1]
                _tp = max(1, int(round(0.05 * len(_bn))))
                _fr = np.where(_tn > 0, _bn / np.maximum(_tn, 1), np.nan)
                print(f'DEBUG:             bad arcs (>{err_dh:g} m): '
                      f'{int(_bd.sum()):,}'
                      f' on {int((_bn > 0).sum()):,} of {len(_bn):,} nodes;'
                      f' worst 5% of nodes carry '
                      f'{_sv[:_tp].sum() / max(_sv.sum(), 1):.0%};'
                      f' per-node share p50 {np.nanmedian(_fr):.1%}'
                      f' p90 {np.nanpercentile(_fr, 90):.1%}'
                      f' max {np.nanmax(_fr):.0%}', flush=True)
            _cf = np.isfinite(_ch)
            if _cf.any():
                _hh = _ch[_cf]
                print(f'DEBUG:             height tail  p90 '
                      f'{np.percentile(_hh, 90):.2f}  p99 '
                      f'{np.percentile(_hh, 99):.2f} m   '
                      f'over {err_dh:g} m: {int((_hh > err_dh).sum()):,} '
                      f'({(_hh > err_dh).mean():.1%})   over '
                      f'{2 * err_dh:g} m: {int((_hh > 2 * err_dh).sum()):,} '
                      f'({(_hh > 2 * err_dh).mean():.2%})',
                      flush=True)
            # PER NODE, OVER THIS COMPONENT'S ARCS ONLY -- the same arcs the
            # per-arc figures above describe. Accumulating over every arc
            # would pull in ones reaching outside the component, including
            # nodes below the survival floor that never received a datum, and
            # a node's mean could then exceed the worst arc it averages.
            _acc = np.zeros(N); _cnt2 = np.zeros(N); _acch = np.zeros(N)
            np.add.at(_acc, ai[_sel_a], _cv); np.add.at(_acc, aj[_sel_a], _cv)
            np.add.at(_acch, ai[_sel_a], _ch); np.add.at(_acch, aj[_sel_a], _ch)
            np.add.at(_cnt2, ai[_sel_a], 1.0); np.add.at(_cnt2, aj[_sel_a], 1.0)
            # ONE MASK FOR VALUES AND SUPPORTS: compacting the values
            # while the supports stay in node order pairs each scatter with
            # some other node's support once any node holds no arc
            _fin2 = _cnt2[_nodes] > 0
            _cn = (_acc[_nodes] / np.maximum(_cnt2[_nodes], 1.0))[_fin2]
            _cnh = (_acch[_nodes] / np.maximum(_cnt2[_nodes], 1.0))[_fin2]
            _deg2 = _cnt2[_nodes][_fin2]
            if not len(_cn):
                continue
            # PER ARC and PER NODE are different scales and are labelled as
            # such: a node averages its own arcs, so its worst is always
            # milder than the worst single arc. Printing both unlabelled on
            # one line reads as a contradiction.
            print(f'DEBUG:           label {label_of[_z]}  size {comps[_z][0]:>6,}'
                  f'  arcs {int(_sel_a.sum()):>7,}', flush=True)
            print(f'DEBUG:             per arc   rate p50 {np.median(_cv):.3f}'
                  f' max {_cv.max():.3f} mm/yr'
                  f'   height p50 {np.median(_ch):.2f} max {_ch.max():.2f} m',
                  flush=True)
            print(f'DEBUG:             per node  rate p50 {np.median(_cn):.3f}'
                  f' max {_cn.max():.3f} mm/yr'
                  f'   over {err_dv:g} mm/yr: {int((_cn > err_dv).sum())} '
                  f'of {len(_cn)}',
                  flush=True)
            # THE OUTPUT, NOT THE INPUT. What a caller receives is the node
            # value, and its precision is the arc scatter divided by the
            # support that averaged it -- the arcs are the measurements, the
            # nodes are the answer, and only the second is delivered.
            if len(_cnh) and _deg2.max() > 0:
                _sd = np.sqrt(np.maximum(_deg2, 1.0))
                print(f'DEBUG:             per node  height p50 '
                      f'{np.median(_cnh):.2f} max {_cnh.max():.2f} m'
                      f'   over {err_dh:g} m: '
                      f'{int((_cnh > err_dh).sum()):,} of {len(_cnh):,}',
                      flush=True)
                print(f'DEBUG:             node precision (arc scatter / '
                      f'sqrt support, support p50 {np.median(_deg2):.0f}): '
                      f'rate {np.median(_cn / _sd):.4f} mm/yr   '
                      f'height {np.median(_cnh / _sd):.3f} m',
                      flush=True)

    if debug:
        # THE ARCS THEMSELVES, so the network's self-consistency can be
        # measured on the solve that actually ran rather than on a copy of it.
        # Set AFTER the stats dict is rebuilt above, or they would be wiped.
        # THE ARCS TO A FILE WHEN ASKED. `.stats` is per-thread, so a caller in
        # the main thread cannot read what a dask worker thread wrote; a dump
        # is the only way to get the solved network out for offline analysis.
        _dump = __import__('os').environ.get('INSARDEV_DUMP_ARCS')
        if _dump:
            # ONE FILE PER NETWORK: under union=False every burst solves its
            # own, so the name carries the network's first node
            _dump = f'{_dump}_{int(iy.min())}_{int(ix.min())}'
            np.savez(_dump, ai=ai, aj=aj, dh=dh, dv=dv,
                     g=np.asarray(gtake, dtype=np.float32),
                     z=_dbg_z, resid=_dbg_rv,
                     node_iy=iy, node_ix=ix, node_index=sel[kk],
                     vel=vel[sel][kk], hgt=hgt[sel][kk])
            print(f'DEBUG: dumped {len(ai):,} network arcs to {_dump}', flush=True)
        _fit_stats.update(
            arc_i=ai.copy(), arc_j=aj.copy(),
            arc_dh=dh.copy(), arc_dv=dv.copy(),
            arc_gamma=np.asarray(gtake, dtype=np.float32).copy(),
            # arcs index the FULL node space; these map it to the reported
            # arrays, and to the raster, so an arc can be located
            arc_gate_passes=_gate_passes,
            arc_z=_dbg_z.copy(),
            arc_sigma_v=np.full(len(ai), float(s_v), np.float64),
            arc_resid_irls=_dbg_rv.copy(),
            node_index=sel[kk].copy(),
            node_iy=iy.copy(), node_ix=ix.copy(),
            node_vel=vel.copy(), node_hgt=hgt.copy())

    # THE NETWORK SOLUTION, and nothing raster-shaped: the caller writes these
    # into whichever block holds each node. Full precision -- the attachment
    # reads a node's model to give a DS its datum, so rounding here would
    # round every DS that leans on it.
    return dict(iy=sy_[kk], ix=sx_[kk], label=lab_all,
                U=np.ascontiguousarray(Un[:, sel][:, kk]),
                vel=vel[sel][kk], hgt=hgt[sel][kk], coh=gnode[sel][kk],
                sea=(anr[sel][kk] + 1j * ani[sel][kk]),
                # WHAT THE SOLVE COUNTED, carried with the table. The stats
                # holder is per thread, so under `union=True` -- where the
                # network runs in one process and the attachments in others
                # -- they cannot be read where they were written.
                stats=dict(_fit_stats))


def _1d_ps_attach(scenes, q, nodes, date_values, *, spacing, bperp=None,
                  window=(32, 128), threshold=0.5, cell=(2, 8), geometry,
                  budget=None, level=1, max_dh=25.0, max_dv=25.0,
                  step_dh=8.0, step_dv=2.0, consensus, iterations=8,
                  err_dh=4.0, err_dv=1.0, threads=None, debug=False,
                  out_stats=None):
    """PASS 2, per block: the network written out, and the DS hung off it.

    `nodes` is the solved table from `_1d_ps_network`, with positions in THIS
    block's index space. Under `union=True` those nodes were solved together
    with other blocks' -- so the datum crossing the seam is the point -- but
    the pixels never left their own block.
    """
    from .utils_dask import cluster_cores
    _nth = max(1, int(threads) if threads else cluster_cores()[1])
    _ma = _1d_consensus(consensus)
    _ii = max(1, int(iterations))
    # A VIEW IS ENOUGH: only the shape and fancy indexing are read, so the
    # per-chunk driver's strided owned sub-block costs no copy here
    S = np.asarray(scenes, dtype=np.complex64)
    n, ny, nx = S.shape
    wy, wx, pey, pex = _1d_windows(window)
    lab_out = np.full((ny, nx), -1, dtype=np.int8)
    vel_out = np.full((ny, nx), np.nan, dtype=np.float32)
    hgt_out = np.full((ny, nx), np.nan, dtype=np.float32)
    coh_out = np.full((ny, nx), np.nan, dtype=np.float32)
    sea_out = np.full((ny, nx), np.nan + 1j * np.nan, dtype=np.complex64)
    # THE LEVEL THAT PRODUCED EACH PIXEL: 0 for a PS node, 1 for a DS attached
    # to the network, n for one attached to the level n-1 DS. -1 where nothing
    # was measured. Carried so the ladder can be looked at, not just counted.
    lvl_out = np.full((ny, nx), -1, dtype=np.int8)
    # CLEARED BEFORE THE EARLY RETURN, so a block that solves nothing
    # cannot leave the previous block's DS table visible on this thread.
    _fit_stats.reset(nodes=0, arcs=0, dropped=0,
                                 components=[], fill_order=[])
    if nodes is None or len(np.asarray(nodes['iy'])) == 0:
        return lab_out, vel_out, hgt_out, sea_out, coh_out, lvl_out
    t, ele2phase, meter2rad, car = _1d_fit_frame(date_values, bperp,
                                                 geometry, n)
    # stated in metres and mm/yr, used in radians -- see the network
    _err_h = float(err_dh) * meter2rad
    _err_v = float(err_dv) * meter2rad / 1e3
    iy = np.asarray(nodes['iy'])
    ix = np.asarray(nodes['ix'])
    Un = np.ascontiguousarray(nodes['U'], dtype=np.complex64)
    lab_all = np.asarray(nodes['label'], dtype=np.int8)
    vel = np.asarray(nodes['vel'])
    hgt = np.asarray(nodes['hgt'])
    gnode = np.asarray(nodes['coh'])
    anr = np.asarray(np.real(nodes['sea']))
    ani = np.asarray(np.imag(nodes['sea']))
    # the table arrives already reduced to the kept nodes, so the selections
    # the attachment applies are the identity -- kept so the code below reads
    # the same whether it ran here or in a network solved somewhere else
    sel = np.arange(len(iy))
    kk = np.arange(len(iy))
    # Each node belongs to exactly one component, so writing them cannot
    # contest a pixel.
    # A NODE MAY STAND OUTSIDE THIS BLOCK. Under `union=True` the table is the
    # whole scene's, and a node beyond these bounds by up to half a DS window
    # is still a partner a DS here can reach, but its model belongs to the block that holds its pixel, and only that block
    # writes it. This is the reach a per-block network cannot offer: without
    # it a DS near a chunk edge is judged on the handful of nodes its own
    # chunk happens to contain.
    _own = (iy >= 0) & (iy < ny) & (ix >= 0) & (ix < nx)
    _oy, _ox = iy[_own], ix[_own]
    lab_out[_oy, _ox] = lab_all[_own]
    vel_out[_oy, _ox] = vel[_own].astype(np.float32)           # rad/yr
    lvl_out[_oy, _ox] = np.where(np.isfinite(vel[_own]), 0, -1)  # PS nodes
    hgt_out[_oy, _ox] = hgt[_own].astype(np.float32)           # rad
    coh_out[_oy, _ox] = gnode[_own].astype(np.float32)
    sea_out[_oy, _ox] = (anr[_own] + 1j * ani[_own]).astype(np.complex64)
    if q is None:
        q = np.full((ny, nx), np.nan, dtype=np.float32)
    # THE STATS BELONG TO WHOEVER SOLVED, and are REBUILT here for every
    # block. The holder is per thread, so under `union=True` -- the network
    # in one process, the attachments in others -- they cannot be read where
    # they were written, and a worker thread that fitted a previous block
    # still holds that block's dict. Seeded from the table this block was
    # handed, so what is reported is what this block actually wrote.
    _fit_stats.reset(nodes=0, arcs=0, dropped=0, components=[],
                                 fill_order=[])
    _fit_stats.update(nodes.get('stats') or {})
    _fit_stats['iy'] = iy
    _fit_stats['ix'] = ix
    # ---- attach the DS to the network ----------------------------------
    # THE REACH IS HALF THE DS WINDOW, NOT THE PS EXTENT: the partners of a
    # candidate are the nodes in the DS window centred on it. The PS extent is
    # the reach of the PS test and of the network's arcs only.
    #
    # BEST, not nearest. Where several nodes are in reach the arc coherence says
    # which one actually carries the datum, and distance does not: gamma over a
    # DS window varies far more between partners than with the few tens of
    # metres separating them.
    #
    # A DS that clears the gate is solved against the fixed nodes and takes the
    # component label of its best partner, so it lands on the nodes' datum --
    # that is the whole point of attaching rather than solving it alone. One that does
    # not clear it stays NaN: a DS with no coherent path to the network has no
    # datum, and a value written without one would be a different network's.
    if level >= 1:
        cand_ds = np.isfinite(q) & (q >= float(threshold))
        cand_ds[_oy, _ox] = False                        # nodes are not DS here
        dy_, dx_ = np.where(cand_ds)
        if len(dy_):
            ny_ps, nx_ps = iy[sel][kk], ix[sel][kk]
            # THE PARTNERS ARE THE DS WINDOW CENTRED ON THE CANDIDATE. The DS
            # window is the scale over which the atmosphere is taken to be
            # common, so it is also the scale over which an arc means
            # anything; a candidate takes every node within half a window of
            # it, the one rule every partner search here draws, and fits
            # each one. The set is bounded by the window, so the cost is a
            # property of the window rather than of the scene.
            _fit_stats['ds_candidates'] = int(len(dy_))
            _fit_stats['ds_reached'] = int(len(dy_))
            # unit phasors once for the candidates and once for the nodes,
            # rather than re-slicing the scene inside every batch
            _ad = np.abs(S[:, dy_, dx_])
            Ud_all = np.ascontiguousarray(
                np.where(_ad > 0, S[:, dy_, dx_] / np.where(_ad > 0, _ad, 1),
                         0).astype(np.complex64))
            del _ad
            Ups = np.ascontiguousarray(Un[:, sel][:, kk])
            if len(ny_ps):
                # the DS window names the neighbourhood; the two extent
                # slots are carried for shape and are not a reach any more
                _pos = (dy_, dx_, ny_ps, nx_ps, 0, 0, wy, wx)
                _t_ds = time.monotonic()
                ksrc, ktgt, ga, dha, dva, dsa, good = _1d_shortlist_ds_ps(
                    Ud_all, Ups, lab_all, len(dy_),
                    ele2phase, t, meter2rad, max_dh, max_dv, step_dh, step_dv,
                    budget, iterations, _ma, threshold,
                    stats=_fit_stats, prefix='ds_', debug=debug,
                    # THE PS ARE THE FIXED LAYER: solved onto one datum, so
                    # a partner's value is its own plus what the arc measures.
                    fix_h=hgt[sel][kk], fix_v=vel[sel][kk], threads=_nth,
                    pos=_pos)
                _fit_stats['ds_arcs'] = int(len(ksrc))
                _lap, _t_ds = _1d_lap(_t_ds)
                _fit_stats['ds_fit_s'] = _lap
                # THE PARTNERS ARE MEASUREMENTS, SO THEY ARE JUDGED THE WAY
                # THE ARCS ARE. Each partner gives the DS a complete answer, so
                # several partners are repeated measurements of one quantity --
                # the same situation as a node's arcs, and it gets the same
                # test: every one of the best `min_agreeing` within the stated
                # bound of their median, before the value counts as measured
                # at all. With one an error is invisible
                # and with two it cannot be localised, whether the two are
                # arcs or partners.
                #
                # Where the pixel is a clean scatterer the partners agree and
                # this changes nothing. Where it is a MIXTURE its phase belongs
                # to no single target, the arcs fit different parameters, and
                # the strongest one is as likely to hold the wrong component as
                # the right one.
                #
                # The representative is the best surviving arc, not the fitted
                # centre: height, seasonal and component label still come from
                # one real partner exactly as before -- only WHICH partner
                # changes. A fitted centre would sit between partners and be
                # backed by none of them.
                if debug:
                    # THE WHOLE SHORTLIST, not just the partner that won. A
                    # joint DS solve needs every DS->PS equation, and the star
                    # attachment keeps only one per pixel.
                    _gsl = np.flatnonzero(good)
                    _fit_stats.update(
                        dsarc_src=ksrc[_gsl].copy(),        # index into dy_/dx_
                        dsarc_ds_iy=dy_.copy(), dsarc_ds_ix=dx_.copy(),
                        dsarc_tgt=ktgt[_gsl].copy(),        # index into the nodes
                        dsarc_dv=dva[_gsl].copy(),
                        dsarc_dh=dha[_gsl].copy(),
                        dsarc_gamma=ga[_gsl].copy())
                v_abs = vel[sel][kk][ktgt] + dva
                h_abs = hgt[sel][kk][ktgt] + dha
                # A LOCAL DICT, NOT THE MODULE'S. `stats` is a function
                # attribute shared by every task in the worker PROCESS, and
                # the centres come back out of it to become the DS values --
                # so with more than one thread per worker a block reads the
                # centres of whichever block wrote last. That is a wrong
                # answer when the lengths happen to match and an IndexError
                # when they do not. Results must not travel through global
                # state; only the diagnostics may, and they are merged after.
                _cst = {}
                first, votes, _okds = _1d_partner_consensus(
                    ksrc, ga, good, v_abs, len(dy_), _ma, _err_v, _ii,
                    h_abs=h_abs, err_h=_err_h,
                    labels=(lab_all[ktgt] if debug else None),
                    stats=_cst, prefix='ds_',
                    pos=(ny_ps[ktgt], nx_ps[ktgt], cell))
                _fit_stats.update(_cst)
                _lap, _t_ds = _1d_lap(_t_ds)
                _fit_stats['ds_consensus_s'] = _lap
                if len(first):
                    ds_i, ps_i = ksrc[first], ktgt[first]
                    yy2, xx2 = dy_[ds_i], dx_[ds_i]
                    # THE VALUE IS THE CONSENSUS, NOT ITS BEST WITNESS. The
                    # partners that voted are repeated measurements of this
                    # pixel, and the vote already found which of them agree;
                    # taking the highest-gamma one and dropping the rest
                    # spends the redundancy on the test and keeps none of it
                    # for the answer. The component still comes from the best
                    # partner: a label is named, not averaged.
                    if debug:
                        # THE VOTES ARE PAIRWISE A CELL APART (`_1d_votes`).
                        # The report counts the cells of the lattice behind
                        # them.
                        _va0 = _cst.get('ds_vote_arcs')
                        if _va0 is not None and len(_va0):
                            _vk = np.asarray(_va0, np.int64)
                            _cy0, _cx0 = int(cell[0]), int(cell[1])
                            _pc = (ny_ps[ktgt[_vk]] // max(_cy0, 1)
                                   ).astype(np.int64) * (1 << 20) + \
                                  (nx_ps[ktgt[_vk]] // max(_cx0, 1))
                            _o0 = np.lexsort((_pc, ksrc[_vk]))
                            _ss, _pp = ksrc[_vk][_o0], _pc[_o0]
                            _new = np.r_[True, (_ss[1:] != _ss[:-1]) |
                                         (_pp[1:] != _pp[:-1])]
                            _ncell = np.bincount(_ss[_new], minlength=len(dy_))
                            _nvote = np.bincount(ksrc[_vk], minlength=len(dy_))
                            _hv0 = _nvote > 0
                            _fit_stats['lvl_pcells'] = \
                                _lvl_stat(_ncell[_hv0], _LE12)
                            _fit_stats['lvl_pvotes'] = \
                                _lvl_stat(_nvote[_hv0])
                            # HOW FAR the agreeing partners actually are,
                            # within the reach of half a DS window.
                            _dyp = (ny_ps[ktgt[_vk]] - dy_[ksrc[_vk]]) \
                                * float(spacing[0])
                            _dxp = (nx_ps[ktgt[_vk]] - dx_[ksrc[_vk]]) \
                                * float(spacing[1])
                            _rr = np.sqrt(_dyp**2 + _dxp**2)
                            _sd = np.zeros(len(dy_)); _sn = np.zeros(len(dy_))
                            np.add.at(_sd, ksrc[_vk], _rr)
                            np.add.at(_sn, ksrc[_vk], 1.0)
                            # NO FIXED BOUND. What counts as a far partner
                            # is set by the window and the pixel spacing, not
                            # by a distance measured once on one stack: the
                            # same metres are well inside the reach on one
                            # geometry and past it on another. The percentiles
                            # and the max say it for whatever area this is.
                            _fit_stats['lvl_parcm'] = _lvl_stat(
                                _sd[_hv0] / np.maximum(_sn[_hv0], 1))
                    _cv = _cst.get('ds_centre_v')
                    _ch = _cst.get('ds_centre_h')
                    _si = ksrc[first]
                    h_ds = (hgt[sel][kk][ps_i] + dha[first] if _ch is None
                            else np.asarray(_ch)[_si])
                    lab_ds = lab_all[ps_i]
                    v_ds = (vel[sel][kk][ps_i] + dva[first] if _cv is None
                            else np.asarray(_cv)[_si])
                    if debug:
                        # ---- DS CLOSURE ---------------------------------
                        # Every accepted partner against the value the pixel
                        # adopted. The PS are the fixed layer, so a DS holds
                        # no free datum and each partner is a complete answer
                        # for it -- their spread IS the attachment's
                        # consistency. Unlike the network's, this set is not
                        # selected for agreeing, so it needs no second view.
                        _vad = np.full(len(dy_), np.nan)
                        _had = np.full(len(dy_), np.nan)
                        _vad[ds_i] = v_ds
                        _had[ds_i] = h_ds
                        _va = _cst.get('ds_vote_arcs')
                        _m2 = np.zeros(len(ksrc), dtype=bool)
                        if _va is not None and len(_va):
                            _m2[np.asarray(_va, np.int64)] = True
                        _m2 &= np.isfinite(_vad[ksrc])
                        if _m2.any():
                            _crv = np.abs(
                                (vel[sel][kk][ktgt[_m2]] + dva[_m2])
                                - _vad[ksrc[_m2]]) / meter2rad * 1e3
                            _crh = np.abs(
                                (hgt[sel][kk][ktgt[_m2]] + dha[_m2])
                                - _had[ksrc[_m2]]) / meter2rad
                            # PER PIXEL, the same way the network reports per
                            # node: a DS averages its own partners, so its
                            # worst is milder than the worst single partner and
                            # the two scales must be labelled apart.
                            _na = np.zeros(len(dy_)); _nc = np.zeros(len(dy_))
                            _nb = np.zeros(len(dy_))
                            np.add.at(_na, ksrc[_m2], _crv)
                            np.add.at(_nb, ksrc[_m2], _crh)
                            np.add.at(_nc, ksrc[_m2], 1.0)
                            _hv = _nc > 0
                            _pv2 = _na[_hv] / _nc[_hv]
                            _ph2 = _nb[_hv] / _nc[_hv]
                            # THE SAMPLES, for the level's reducer. The
                            # summaries below describe THIS block; percentiles
                            # do not average, so a level spanning many blocks
                            # has to pool the values themselves.
                            _fit_stats.update(
                                lvl_clo_arc_v=_crv.astype(np.float32),
                                lvl_clo_arc_h=_crh.astype(np.float32),
                                lvl_clo_ds_v=_pv2.astype(np.float32),
                                lvl_clo_ds_h=_ph2.astype(np.float32))
                            _fit_stats.update(
                                ds_clo_n=int(_m2.sum()),
                                ds_clo_rv=float(np.nanmedian(_crv)),
                                ds_clo_rv90=float(np.nanpercentile(_crv, 90)),
                                ds_clo_rh=float(np.nanmedian(_crh)),
                                ds_clo_rh90=float(np.nanpercentile(_crh, 90)),
                                ds_clo_pix=int(_hv.sum()),
                                ds_clo_nv=float(np.median(_pv2)),
                                ds_clo_nvmax=float(_pv2.max()),
                                ds_clo_nh=float(np.median(_ph2)),
                                ds_clo_nhmax=float(_ph2.max()),
                                ds_clo_over1=int((_pv2 > err_dv).sum()),
                                ds_clo_at=float(err_dv))

                    # ---- SOLVE THE DS, EACH FROM ITS OWN ARCS ---------
                    # Each DS has just been validated against `consensus`
                    # PS partners. The attachment's equations are KEPT rather
                    # than reduced to one partner each, and every pixel is
                    # solved from all of them against the FIXED network:
                    #
                    #     DS_i - PS_p = dv_ip     the PS are FIXED
                    #
                    # The PS stay fixed because they are the certified layer
                    # and define the datum: a hundred thousand weak DS solved
                    # WITH a few hundred nodes would outvote the network that
                    # anchors them. Fixing them also leaves the DS system
                    # with no free constant of its own. Nothing ties one DS
                    # to another: a DS value carries noise, not a datum.
                    _att = np.full(len(dy_), -1, dtype=np.int64)
                    _att[ds_i] = np.arange(len(ds_i))
                    _e = np.flatnonzero(good & (_att[ksrc] >= 0))
                    _ei, _ep = _att[ksrc[_e]], ktgt[_e]
                    _st2 = _fit_stats
                    v_ds, h_ds, _lv = _1d_ds_solve(
                        len(ds_i), _ei, _ep, dva[_e], dha[_e], ga[_e],
                        vel[sel][kk], hgt[sel][kk], _err_v, _err_h, _ii)
                    # THE SAME RULE THE NODES GET: enough of a pixel's own
                    # equations must survive the gate. One that keeps too few
                    # was not confirmed by the network, and a value carried by
                    # what is left would be a compromise nothing backs.
                    # the same rule at level 1: `consensus` surviving DS->PS
                    # equations to independent PS, one per cell
                    _el = np.flatnonzero(_lv)
                    _live2 = np.bincount(
                        _ei[_el][_1d_votes(
                            _ei[_el], ny_ps[_ep[_el]], nx_ps[_ep[_el]],
                            max(int(cell[0]), 1), max(int(cell[1]), 1), _ma)],
                        minlength=len(ds_i)) >= _ma
                    if debug:
                        _st2['lvl_passed'] = int(_live2.sum())
                    _st2['ds_unconfirmed'] = int((~_live2).sum())
                    v_ds = np.where(_live2, v_ds, np.nan)
                    h_ds = np.where(_live2, h_ds, np.nan)

                    # THE LABEL IS PART OF THE ANSWER, SO IT IS GATED WITH
                    # IT. `conncomp` says which datum a value belongs to, and a
                    # pixel the joint solve declined to place has no value and
                    # therefore no datum -- writing the partner's label anyway
                    # reports membership of a component the solve refused to
                    # grant, and a caller masking on `conncomp` rather than on
                    # the value would take it.
                    lab_out[yy2, xx2] = np.where(_live2, lab_ds, -1)
                    vel_out[yy2, xx2] = v_ds.astype(np.float32)
                    lvl_out[yy2, xx2] = np.where(_live2, 1, -1)  # DS on the PS
                    hgt_out[yy2, xx2] = h_ds.astype(np.float32)
                    # coherence and seasonal are part of the answer too: a
                    # pixel the solve refused has no measurement, and a finite
                    # gamma or annual on a NaN velocity reads as one
                    coh_out[yy2, xx2] = np.where(
                        _live2, ga[first], np.nan).astype(np.float32)
                    sea_out[yy2, xx2] = np.where(
                        _live2,
                        (anr[sel][kk][ps_i] + dsa[first].real)
                        + 1j * (ani[sel][kk][ps_i] + dsa[first].imag),
                        np.nan + 1j * np.nan).astype(np.complex64)
                    # THE NODE TABLE IS A RESULT, so it also goes somewhere
                    # this CALL owns. Level 2 stands on it, and read back from
                    # a process-global dict a block can inherit the nodes of
                    # whichever block shared its worker.
                    _dsn = dict(
                        ds_attached=int(len(first)),
                        ds_partners=np.bincount(
                            ksrc[good], minlength=len(dy_))[ksrc[first]],
                        ds_gamma=ga[first].copy(),
                        ds_votes=np.asarray(votes, dtype=np.int32),
                        ds_iy=yy2.copy(), ds_ix=xx2.copy(), ds_label=lab_ds,
                        ds_height_rad=h_ds.astype(np.float32),
                        ds_velocity_rad_yr=v_ds.astype(np.float32),
                        # the annual travels with the DS as well: it is fitted
                        # on the attaching arc and made absolute by its
                        # partner's own value, exactly as height and rate are
                        ds_seasonal_rad=((anr[sel][kk][ps_i] + dsa[first].real)
                                         + 1j * (ani[sel][kk][ps_i]
                                                 + dsa[first].imag)
                                         ).astype(np.complex64))
                    _dsn['lvl_cands'] = int(len(dy_))
                    _dsn['lvl_fixed'] = int(len(np.unique(ktgt)))
                    _dsn['lvl_arcs'] = int(len(ksrc))
                    _dsn['lvl_left'] = int(_fit_stats.get(
                        'ds_admissible', 0))
                    _dsn['lvl_attached'] = int(len(first))
                    for _k in ('lvl_clo_arc_v', 'lvl_clo_arc_h',
                               'lvl_clo_ds_v', 'lvl_clo_ds_h',
                               'lvl_passed',
                               'lvl_pcells', 'lvl_pvotes',
                               'lvl_parcm',
                               ):
                        _v = _fit_stats.get(_k)
                        if _v is not None:
                            _dsn[_k] = _v
                    _fit_stats.update(_dsn)
                    if out_stats is not None:
                        out_stats.update(_dsn)
    if debug:
        _s = _fit_stats
        _att = int(_s.get('ds_attached', 0))
        _cnd = int(_s.get('ds_candidates', 0))
        if level < 1:
            print('DEBUG: DS       level=0 -- the PS network only', flush=True)
        elif _cnd:
            print(f'DEBUG: DS       {_cnd:,} candidates, '
                  f'{int(_s.get("ds_reached", 0)):,} reached a node over '
                  f'{int(_s.get("ds_searched_arcs", 0)):,} arcs fitted, '
                  f'{int(_s.get("ds_arcs", 0)):,} kept'
                  f'   fit {_s.get("ds_fit_s", 0.0):.1f}s'
                  f' + consensus {_s.get("ds_consensus_s", 0.0):.1f}s',
                  flush=True)
            # THE BLOCK'S NUMBERS ARE NOT THE LEVEL'S. Level 1 runs once per
            # block, so printing here repeats every line as many times as
            # there are chunks -- unreadable at a few dozen, and still not the
            # answer, since the level's yield is the sum and its error
            # distribution the pooled samples. Recorded for the level's
            # reducer, which prints once when every block has finished.
            _s['lvl_no_consensus'] = int(_s.get('ds_no_consensus', 0))
            _s['lvl_too_few'] = int(_s.get('ds_too_few', 0))
            _s['lvl_multi_comp'] = int(_s.get('ds_multi_component', 0))
            _s['lvl_straddled'] = int(_s.get('ds_shortlist_straddled', 0))
            _s['lvl_cross_votes'] = int(_s.get('ds_cross_component_votes') or 0)
            _g = _s.get('ds_gamma')
            if _g is not None and len(_g):
                _s['lvl_gamma'] = _lvl_stat(_g)
        else:
            print('DEBUG: DS       no candidates cleared the threshold',
                  flush=True)
        # the closure of this level is reported once, by the level's reducer,
        # over the pooled samples of every block -- see `lvl_clo_*` above
        # the total is the LEVEL's, and one block does not know it
        _s['lvl_ps'] = int(len(_s.get('iy', ())))
        # THE CALLER'S DICT IS WHAT TRAVELS. The level report reads the
        # `out_stats` each block handed back, not this thread's holder, so
        # the keys set here reach it only if they are copied across.
        if out_stats is not None:
            out_stats.update({k: v for k, v in _s.items()
                              if k.startswith('lvl_')})
    return lab_out, vel_out, hgt_out, sea_out, coh_out, lvl_out


# PASS 1's BLOCKING (`_cascade_count_max`): how many own rows share one
# product, and how many own pixels a tile is wide. Neither changes a number --
# every pair is the same dot product whatever the blocking -- they set how much
# of each product the window masks out (the span is the tile plus a window) and
# whether it is still in cache when it is counted. Measured on GasteinValley
# chunks: 40 px tiles against the window's 321 px, 64 rows a batch.
_CASCADE_ROWS = 64


_CASCADE_COLS = 40


# the complex values, in bytes, that the threads building the phasor raster hold at a time (`_cascade_phasors`)
_CASCADE_SLABS = 64 * 1024 * 1024


@_numba.njit(nogil=True, cache=True, inline='always')
def _cascade_run(trow, crow, base, a, b, thrb, xi, cr, mr, vb, vbi, oc, om):
    """One run of admissible pairs -- one own pixel, one neighbour row, the
    offsets dx in [a, b] -- into one floor's accumulators.

    A SCORE IS NEVER NEGATIVE, so its float32 bit pattern orders as its value
    does: the threshold test and both maxima run on the int32 bits, read back
    from a buffer the scores are written to once. A float maximum carried
    across the loop kept numba's loop scalar; the integer one vectorizes, and
    the answer is the same bits.
    """
    if a > b:
        return oc, om
    n = b - a + 1
    # SLICED ONCE, INDEXED FROM ZERO: an offset index the compiler cannot prove
    # non-negative carries numba's wraparound branch on every access, and that
    # branch alone kept these loops scalar
    tr = trow[base + a:base + a + n]
    cs = crow[base + a:base + a + n]
    for k in range(n):
        vb[k] = tr[k] * tr[k] + cs[k] * cs[k]
    c1 = cr[xi + a:xi + a + n]
    m1 = mr[xi + a:xi + a + n]
    for k in range(n):
        x = vbi[k]
        h = np.int32(1) if x >= thrb else np.int32(0)
        oc += h
        om = max(om, x)
        c1[k] += h
        m1[k] = max(m1[k], x)
    return oc, om


@_numba.njit(nogil=True, cache=True)
def _cascade_row(out, jlo, jhi, r, w, hx, cy, cx, f2y, f2x, thrb, y, x0,
                 valid, cnt2, mx2, cnte, mxe, oc2, om2, oce, ome, vb, vbi):
    """Neighbour row `y + r` against own rows [jlo, jhi) of a batch, GIL-free.

    `out` holds, per own row, `w` real then `w` imaginary rows of coherent sums
    over the tile's span. Every pair is visited ONCE: the pairs the longer
    floor admits go to (cnt2, mx2), the pairs only the cell floor admits to
    (cnte, mxe), and the cell floor is their sum and their maximum. The masks
    are index ranges, so a masked pair is never read, and the partner credits
    land on the neighbour row's contiguous accumulators. Maxima are int32 bit
    patterns (`_cascade_run`); the own pixel's running totals live in
    (oc2, om2, oce, ome) across the batch's neighbour rows.
    """
    nx = cnt2.shape[1]
    yr = y + r
    cr2, mr2, cre, mre = cnt2[yr], mx2[yr], cnte[yr], mxe[yr]
    for j in range(jlo, jhi):
        dy = r - j
        yo = y + j
        o = (j - jlo) * 2 * w
        for i in range(w):
            xi = x0 + i
            # an invalid pixel's phasors are zero: none of its products counts
            if valid[yo, xi] == 0:
                continue
            # one-sided: the own row only to the right; past the raster the
            # partners are zero padding and change nothing
            lo = 1 if dy == 0 else -hx
            if lo < -xi:
                lo = -xi
            hi = hx
            if hi > nx - 1 - xi:
                hi = nx - 1 - xi
            if lo > hi:
                continue
            trow = out[o + i]
            crow = out[o + w + i]
            base = hx + i
            a2 = oc2[j, i]
            b2 = om2[j, i]
            ae = oce[j, i]
            be = ome[j, i]
            for s in range(2):
                # inside the cell the pixel measures itself: its two flanks
                if dy < cy:
                    a, b = (lo, min(hi, -cx)) if s == 0 else (max(lo, cx), hi)
                else:
                    if s == 1:
                        break
                    a, b = lo, hi
                if a > b:
                    continue
                if dy >= f2y:
                    a2, b2 = _cascade_run(trow, crow, base, a, b, thrb, xi,
                                          cr2, mr2, vb, vbi, a2, b2)
                else:
                    # the longer floor leaves out |dx| < f2x as well: that
                    # middle belongs to the cell floor alone
                    a2, b2 = _cascade_run(trow, crow, base, a, min(b, -f2x),
                                          thrb, xi, cr2, mr2, vb, vbi, a2, b2)
                    ae, be = _cascade_run(trow, crow, base, max(a, 1 - f2x),
                                          min(b, f2x - 1), thrb, xi, cre, mre,
                                          vb, vbi, ae, be)
                    a2, b2 = _cascade_run(trow, crow, base, max(a, f2x), b,
                                          thrb, xi, cr2, mr2, vb, vbi, a2, b2)
            oc2[j, i] = a2
            om2[j, i] = b2
            oce[j, i] = ae
            ome[j, i] = be


def _cascade_phasors(S, hx, threads=1):
    """The unit phasors of one window `S` (dates, y, x) complex64, laid out for the products of `_cascade_count_max`.

    S       : the window.
    hx      : the zero columns on each side of the raster, half a DS window.
    threads : the row slabs built at a time; together they hold about 64 MB of complex values.

    Returns (Xp, valid, cum): `Xp` (y, x + 2 hx, 2 dates) float32, the real then the imaginary parts of a pixel's
    unit series; `valid` (y, x) uint8, 1 where a pixel is finite and nonzero on every date (any other pixel has
    zero phasors); `cum` (y + 1, x + 1) int32, the number of valid pixels above and left of a corner. A range of
    rows of the window is a view of each (`cum` with the row after it).

    >>> S = np.array([[[1, 2j, np.nan]], [[3j, -1, 1]]], np.complex64)
    >>> Xp, valid, cum = _cascade_phasors(S, 1)
    >>> Xp.shape, valid.tolist(), cum[-1].tolist(), Xp[0, 1].tolist()
    ((1, 5, 4), [[1, 1, 0]], [0, 1, 2, 2], [1.0, 0.0, 0.0, 1.0])
    """
    n, ny, nx = S.shape
    Xp = np.zeros((ny, nx + 2 * hx, 2 * n), dtype=np.float32)
    valid = np.zeros((ny, nx), np.uint8)
    slab = max(1, min(ny, int(_CASCADE_SLABS // max(n * nx * 8 * threads, 1))))

    def _slab(y0):
        y1 = min(y0 + slab, ny)
        blk = S[:, y0:y1, :]
        a = np.abs(blk)
        f = np.isfinite(a) & (a > 0)
        o = f.all(axis=0)
        with np.errstate(invalid='ignore', divide='ignore'):
            u = np.where(f, blk / np.where(f, a, 1), 0)
        u *= o[None, :, :]
        Xp[y0:y1, hx:hx + nx, :n] = np.moveaxis(u.real, 0, -1)
        Xp[y0:y1, hx:hx + nx, n:] = np.moveaxis(u.imag, 0, -1)
        valid[y0:y1] = o
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(_slab, range(0, ny, slab)))
    cum = np.zeros((ny + 1, nx + 1), np.int32)
    np.cumsum(np.cumsum(valid, axis=0, dtype=np.int32), axis=1, out=cum[1:, 1:])
    return Xp, valid, cum


def _cascade_count_max(Xp, valid, cum, wy, wx, cell, thr, floor2=None, own=None):
    """Per-pixel coherent-arc COUNT and best-arc coherence, in one sweep.

    `Xp`, `valid`, `cum`: the phasor raster of a window (`_cascade_phasors`), or views of a range of its rows.

    One-sided rectangular products -- every pair in the window formed once
    and credited to both its ends (`_cascade_row`) -- reduced to
    the two numbers the cascade needs: how many admissible arcs clear `thr`,
    and the best coherence reached. Returns (count int32, best float32) for
    the WHOLE array handed in -- the caller slices owned pixels out.

    `floor2` = (fy, fx): a second, longer arc floor scored from the SAME
    products -- pairs closer than it in both axes are left out -- returning
    (count, best, count2, best2). The PS ranking reads the second pair: the
    number of coherent arcs a pixel holds at more than a cell or two away is
    what tells a scatterer from the mixture copies beside it, which share its
    shortest arcs; the GEMM is the cost and it is paid once.

    `own` = (r0, r1, c0, c1): only those pixels are taken as the near end of a
    pair; the rest of the array is data for their products. A pixel's numbers
    are then complete where every pixel within a window above and beside it is
    own -- the caller hands the region its reads need (`_cascade_pass1`). The
    rows below the own ones carry the credits of the pairs that end there.

    ONE PRODUCT PER NEIGHBOUR ROW, FOR A BATCH OF OWN ROWS. A batch of
    `_CASCADE_ROWS` rows of `_CASCADE_COLS` own pixels shares its neighbour
    rows, so each neighbour row is one product against every own row it is in
    reach of, read in place from the phasor raster: no transposed copy of the
    window per tile (it was 29% of the scan), and a product small enough to be
    counted while it is still in cache. The counting visits only the pairs the
    masks admit, once for both floors (`_cascade_row`).

    NOTHING IS COMPUTED WHERE NOTHING IS VALID. A pixel missing any date has
    zero phasors, so its products are zero and change no count and no maximum.
    A batch with no valid own pixel and a neighbour row with none in reach are
    skipped -- over the GasteinValley burst at least 54% of the scan.

    The numbers are the old ones to the bit: every pair is the same dot
    product, and counts and maxima do not depend on the order they are taken
    in. Measured on GasteinValley chunks (91 dates, window 80 x 320 px), one
    thread: 92% valid 160 -> 23 s, 52% valid 152 -> 14 s, 10% valid 146 -> 4 s.
    """
    (ny, nx), K = valid.shape, Xp.shape[2]
    n = K // 2
    cy, cx = int(cell[0]), int(cell[1])
    # without a second floor every admitted pair is the first floor's
    f2y, f2x = (0, 0) if floor2 is None else (int(floor2[0]), int(floor2[1]))
    hy, hx = wy // 2, wx // 2
    cnt2 = np.zeros((ny, nx), np.int32)
    mx2 = np.zeros((ny, nx), np.float32)
    cnte = np.zeros((ny, nx), np.int32)
    mxe = np.zeros((ny, nx), np.float32)
    mx2i, mxei = mx2.view(np.int32), mxe.view(np.int32)
    # the threshold as the smallest float32 at or above it: on float32 scores
    # that is exactly the float64 comparison the scores were always held to
    thr2 = (float(thr) * n) ** 2
    t32 = np.float32(thr2)
    if float(t32) < thr2:
        t32 = np.nextafter(t32, np.float32(np.inf))
    thrb = np.int32(t32.view(np.int32))
    vb = np.empty(2 * hx + 1, np.float32)
    vbi = vb.view(np.int32)
    r0, r1, q0, q1 = (0, ny, 0, nx) if own is None else (int(v) for v in own)
    RB, W = _CASCADE_ROWS, _CASCADE_COLS
    A = np.empty((RB * 2 * W, K), dtype=np.float32)
    acc = np.zeros((4, RB, W), np.int32)
    for y in range(r0, r1, RB):
        rb = min(RB, r1 - y)
        R = min(rb + hy, ny - y)
        for x0 in range(q0, q1, W):
            w = min(W, q1 - x0)
            span = w + 2 * hx
            if (cum[y + rb, x0 + w] - cum[y, x0 + w] - cum[y + rb, x0]
                    + cum[y, x0]) == 0:
                continue
            for j in range(rb):
                A1 = Xp[y + j, hx + x0:hx + x0 + w, :]
                o = j * 2 * w
                A[o:o + w] = A1
                A[o + w:o + 2 * w, :n] = A1[:, n:]
                A[o + w:o + 2 * w, n:] = -A1[:, :n]
            acc[...] = 0
            c0, c1 = max(0, x0 - hx), min(nx, x0 + w + hx)
            for r in range(R):
                yr = y + r
                if (cum[yr + 1, c1] - cum[yr, c1] - cum[yr + 1, c0]
                        + cum[yr, c0]) == 0:
                    continue
                jlo, jhi = max(0, r - hy), min(rb, r + 1)
                out = A[jlo * 2 * w:jhi * 2 * w] @ Xp[yr, x0:x0 + span, :].T
                _cascade_row(out, jlo, jhi, r, w, hx, cy, cx, f2y, f2x, thrb,
                             y, x0, valid, cnt2, mx2i, cnte, mxei,
                             acc[0], acc[1], acc[2], acc[3], vb, vbi)
            sl = (slice(y, y + rb), slice(x0, x0 + w))
            cnt2[sl] += acc[0, :rb, :w]
            np.maximum(mx2i[sl], acc[1, :rb, :w], out=mx2i[sl])
            cnte[sl] += acc[2, :rb, :w]
            np.maximum(mxei[sl], acc[3, :rb, :w], out=mxei[sl])
    cnt = cnt2 + cnte
    mx = np.maximum(mx2i, mxei).view(np.float32)
    best = np.sqrt(mx, out=mx) / n
    if floor2 is None:
        return cnt, best
    return cnt, best, cnt2, np.sqrt(mx2, out=mx2) / n


def _1d_check_window_cell(wy, wx, cell, name='fit1d_network', spacing=None):
    """The DS window must span at least FOUR independence cells per dimension.

    A window is a patch of independent ground samples in which a distributed
    scatterer is looked for, and 4 x 4 cells -- sixteen samples -- is already
    a small one: fewer is not a search for distributed scattering at all, and
    the consensus a DS needs cannot be drawn from a handful of samples. Raised
    here rather than answered with an empty product. The counts are pixels;
    with the grid `spacing` the message speaks in the metres the caller used.
    """
    cy, cx = int(cell[0]), int(cell[1])
    if int(wy) < 4 * cy or int(wx) < 4 * cx:
        if spacing is not None:
            dy, dx = abs(float(spacing[0])), abs(float(spacing[1]))
            size = (f'DS window ({int(wy) * dy:g}, {int(wx) * dx:g}) m must span at least '
                    f'four independence cells per dimension -- cell=({cy * dy:g}, {cx * dx:g}) m '
                    f'needs a DS window of ({4 * cy * dy:g}, {4 * cx * dx:g}) m or larger')
        else:
            size = (f'DS window ({int(wy)}, {int(wx)}) px must span at least four '
                    f'independence cells per dimension -- cell={(cy, cx)} px needs a '
                    f'window of ({4 * cy}, {4 * cx}) px or larger')
        raise ValueError(
            f'{name}(): the {size}. A window of fewer than 4 x 4 cells is too '
            f'small a patch of independent samples to search for a distributed '
            f'scatterer.')


def _1d_ps_lattice(cell):
    """The PS-candidate lattice in pixels: one winner per 2 x 2 independence
    cells. One per cell is every independent sample the raster holds and the
    exhaustive solver's reference; it also quadruples the candidates the
    long-arc test scores and the nodes the network fits, and the network's
    cost is quadratic in its nodes. Two cells a side keeps the best pixel of
    a neighbourhood no larger than four samples -- a persistent scatterer is
    still the best of its own cell and of the three beside it -- for a
    quarter of the candidates. The same lattice must be used wherever the
    winner grid is cut, merged or reached across: this is the one place it
    is defined."""
    return max(2 * int(cell[0]), 1), max(2 * int(cell[1]), 1)


def _cascade_pass1(block, owned, origin, wy, wx, cell, thr, consensus,
                   threads=1, token=None):
    """One chunk of the cascade's dense scan: the DS-candidate rank raster and
    the PS-candidate winners, from a single pass over the chunk's data.

    `block` is the owned region WITH its halo; `owned` = (y0, y1, x0, x1)
    names the region this task answers for, in block-local indices, and
    `origin` = (gy, gx) is the block's [0,0] in FULL-raster coordinates -- the
    winner cells live on the GLOBAL PS lattice (`_1d_ps_lattice(cell)`, two
    independence cells a side), so a region that does not start on a lattice
    line must still cut cells where the raster does. A winner cell is owned by
    its origin, so the scan runs to the first lattice line at or after the
    owned end, and a pixel's count reads the pixels within half a DS window of
    it: the halo is half a window beyond that line, each side. The tiles of
    fit1d_network() end on lattice lines (`_fit1d_scan_step`), so their halo
    is half a window.

    Returns (rank, U, wiy, wix):
      rank : (owned) float32 -- best arc coherence where the pixel holds at
             least `consensus` admissible arcs over `thr`, NaN otherwise.
      U    : (dates, winners) complex64 -- the unit phasors of the winner
             pixels, one column per cell with `wiy` >= 0, in row-major order.
      wiy, wix : (cells_y, cells_x) int32 -- per PS lattice cell whose origin
             is owned, the winner's pixel position in the FULL raster, -1
             where the cell holds no gated pixel.
    """
    S = np.asarray(block, dtype=np.complex64)
    n, ny, nx = S.shape
    y0, y1, x0, x1 = owned
    hy, hx = wy // 2, wx // 2
    # THE PS RANK COUNTS ARCS LONGER THAN TWO CELLS. Measured against the
    # exhaustive search: of the lattice cells that hold a persistent
    # scatterer, the best-coherence pixel was it in 30%, the pixel with the
    # most coherent arcs of length >= 2 x cell in 39% -- the best any
    # in-window statistic reached. The copies of a scatterer in the pixels
    # beside it share its shortest arcs; the count at more than two cells
    # away is where the cleanest copy pulls ahead.
    _floor2 = (2 * int(cell[0]), 2 * int(cell[1]))
    # ONLY WHAT IS READ IS SCANNED. The rank is read over the owned pixels and
    # the winners over the owned lattice span, which runs to the next block's
    # first cell (below); a pixel's count takes as near ends only the pixels
    # within a window above and beside it. Those rows and columns are the scan,
    # and the rest of the halo is data for their products: at a chunk a third
    # of a window wide its columns were a third of the old scan. The numbers
    # read are the same pairs, so the same bits.
    _pl = _1d_ps_lattice(cell)
    _qy1 = min((-(-(origin[0] + y1) // _pl[0]) * _pl[0]) - origin[0], ny)
    _qx1 = min((-(-(origin[1] + x1) // _pl[1]) * _pl[1]) - origin[1], nx)
    _c0, _c1 = max(0, x0 - hx), min(nx, _qx1 + hx)
    _th = max(1, int(threads))
    Xp, valid, cum = _cascade_phasors(S, hx, _th)
    cnt = np.zeros((ny, nx), np.int32)
    best = np.zeros((ny, nx), np.float32)
    cnt2 = np.zeros((ny, nx), np.int32)
    best2 = np.zeros((ny, nx), np.float32)
    # A BAND TAKES ITS OWN ROWS ONLY as the near ends and reads the raster
    # half a window further down, where its pairs end. Its numbers are its
    # own arrays; in the rows two bands share, the counts add up and the
    # best is the larger one, so the cut loses no pair and counts none twice.
    _r0 = max(0, y0 - hy)
    H = max(1, -(-(_qy1 - _r0) // _th))

    def _band(a):
        b = min(a + H, _qy1)
        r = slice(a, min(ny, b + hy))
        return r, _cascade_count_max(Xp[r], valid[r], cum[a:r.stop + 1], wy, wx, cell, thr,
                                     floor2=_floor2, own=(0, b - a, _c0, _c1))
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(_th) as ex:
        for r, (c_, m_, c2_, m2_) in ex.map(_band, range(_r0, _qy1, H)):
            cnt[r] += c_
            np.maximum(best[r], m_, out=best[r])
            cnt2[r] += c2_
            np.maximum(best2[r], m2_, out=best2[r])
    # DS AND PS ARE CHECKED SEPARATELY, NOT DS -> PS. A distributed scatterer
    # is a NEIGHBOURHOOD property -- coherent WITH its surroundings -- so the
    # DS raster keeps the `consensus` gate on how many coherent arcs a pixel
    # holds inside the window. A persistent scatterer only needs to hold ONE
    # coherent arc to reach the long-arc test that actually decides it, so
    # gating PS candidacy at `consensus` too discarded every PS in a sparse
    # area: it had fewer than `consensus` coherent neighbours within the DS
    # window and never reached the test that would have confirmed it.
    #
    # SELF-COHERENCE CANNOT REPLACE THE ARC. Per-pixel lag-1 coherence was
    # measured on the confirmed PS here and read 0.05-0.12, at the noise
    # floor, while their arc coherence was 0.6-0.7: a single pixel's phase
    # carries the atmosphere, the DEM-error on the drifting baseline and the
    # deformation, none of which cancel until two nearby pixels are
    # DIFFERENCED. The arc is what makes a scatterer visible; the count is the
    # only thing relaxed here.
    #   - `rank` (the DS raster) keeps the consensus gate;
    #   - the PS winner grid draws from every pixel holding at least one
    #     coherent arc longer than two cells, ranked by how many it holds.
    rank_full = np.where(cnt >= int(consensus), best, np.nan).astype(np.float32)
    rank = rank_full[y0:y1, x0:x1]
    # PS candidacy: any pixel holding a coherent arc longer than two cells,
    # ranked by HOW MANY it holds, ties by the best of them
    ps_rank_full = np.where(cnt2 >= 1, cnt2.astype(np.float32) + 1e-3 * best2,
                            np.nan).astype(np.float32)

    # winners: the argmax of the SELF-COHERENT rank in every PS lattice cell
    # -- 2 x 2 independence cells, `_1d_ps_lattice` -- on the GLOBAL lattice.
    # The independence cell is the scale below which two pixels are one
    # ground sample measured twice, so the lattice holds at most four
    # independent samples and the long-arc test (`_cascade_ps`, told the
    # lattice as `pcell`) decides which winners are persistent scatterers.
    # The half-window boxes slid by a quarter window that stood here before
    # were a hypothesis about where a PS may be -- the best of a 15 x 60 px
    # neighbourhood -- and lost the PS that was second in its box behind an
    # unrelated brighter one; the cells are disjoint, so no pixel can win
    # twice and no claim is needed.
    pcy, pcx = _1d_ps_lattice(cell)
    gy, gx = origin
    gy0, gx0 = gy + y0, gx + x0
    cy0 = (-(-gy0 // pcy) * pcy) - gy
    cx0 = (-(-gx0 // pcx) * pcx) - gx
    oy = np.arange(cy0, y1, pcy)
    ox = np.arange(cx0, x1, pcx)
    # WHERE THIS BLOCK MAY TAKE WINNERS FROM: its own lattice span, which runs
    # to the NEXT block's first origin -- not to the chunk edge. The two are
    # different when the chunk edge falls between lattice lines, and the
    # difference is exactly the band no cell of either block would search if
    # each stopped at its chunk edge. Bounded this way the blocks TILE the
    # raster: every pixel lies in the span of exactly one block, so no pixel
    # is offered twice and none is skipped, and a winner is never taken from
    # ground another block answers for.
    cy1 = min((-(-(gy + y1) // pcy) * pcy) - gy, ny)
    cx1 = min((-(-(gx + x1) // pcx) * pcx) - gx, nx)
    wiy = np.full((len(oy), len(ox)), -1, dtype=np.int32)
    wix = np.full((len(oy), len(ox)), -1, dtype=np.int32)
    for a, ya in enumerate(oy):
        for b, xa in enumerate(ox):
            yb_, xb_ = min(ya + pcy, cy1), min(xa + pcx, cx1)
            cell_r = ps_rank_full[ya:yb_, xa:xb_]
            if not np.isfinite(cell_r).any():
                continue
            k = np.nanargmax(cell_r)
            dy_, dx_ = divmod(int(k), cell_r.shape[1])
            wiy[a, b] = gy + ya + dy_
            wix[a, b] = gx + xa + dx_
    has = wiy >= 0
    W = S[:, wiy[has] - gy, wix[has] - gx]
    with np.errstate(invalid='ignore', divide='ignore'):
        U = (W / np.abs(W)).astype(np.complex64)
    return rank, U, wiy, wix


def _cascade_ps(U, has, ele2phase, t, meter2rad, wy, wx, py, px,
                thr, consensus, max_dh=25.0, max_dv=25.0, step_dh=8.0,
                step_dv=2.0, iterations=8, threads=1, pcell=None,
                budget=None):
    """PS candidates from the merged winner grid: fitted long arcs only.

    `has` (cells_y, cells_x) bool marks the cells of the grid that hold a
    winner and `U` (dates, winners) complex64 their unit phasors, a column
    per marked cell in row-major order; NaN or infinite series are no candidates.

    The winner grid is the raster one pyramid level up: one candidate per
    `pcell` = (pcy, pcx) pixels, so reach and the short-arc exclusion are
    counted in THOSE cells -- partners closer than the DS window in both axes
    are the short-arc regime and excluded; partners beyond the PS window carry
    no common atmosphere and are not attempted. Partners are ranked raw and
    the best few FITTED -- a long arc only counts fitted.

    `pcell` is the winner lattice `_cascade_pass1` built -- `_1d_ps_lattice`,
    two independence cells a side -- so the reach stays a fixed distance in
    PIXELS whatever the cell;
    the default (wy//2, wx//2) is the lattice of older winner grids.

    Returns per-cell (gamma, dh, dv, arcs): the best fitted long-arc
    coherence, its differentials, and how many fitted long arcs cleared
    `thr`; NaN/0 where the cell has no winner or no coherent long arc.
    """
    pcy, pcx = (max(wy // 2, 1), max(wx // 2, 1)) if pcell is None \
        else (max(int(pcell[0]), 1), max(int(pcell[1]), 1))
    n, (NY, NX) = U.shape[0], has.shape
    idx = np.flatnonzero(has)
    ok = np.isfinite(U).all(axis=0)
    if not ok.all():
        U, idx = U[:, ok], idx[ok]
    gamma = np.full((NY, NX), np.nan, np.float32)
    dh = np.full((NY, NX), np.nan, np.float32)
    dv = np.full((NY, NX), np.nan, np.float32)
    arcs = np.zeros((NY, NX), np.int32)
    if len(idx) < 2:
        return gamma, dh, dv, arcs
    cy_ = np.asarray(idx // NX, np.int64)
    cx_ = np.asarray(idx % NX, np.int64)
    # REACH IN CELLS: beyond the DS window, inside the PS window. The extent is
    # a FULL box centred on the cell, so the reach is HALF of it -- the same
    # rule the node network gets from its Chebyshev query and the attachment
    # from its tiles. Counted from the extent itself, this test reached twice
    # as far as the window it documents, and twice as far as fit1d_network for the
    # same parameter.
    ry = max(1, (py // 2) // pcy)
    rx = max(1, (px // 2) // pcx)
    # THE DS WINDOW IS A FULL BOX TOO, so the short-arc exclusion is HALF of
    # it a side, in cells -- the same boundary every other stage and the
    # brute reference draw. Excluding a full window a side refused twice the
    # ground it meant to.
    ey, ex = max(1, (wy // 2) // pcy), max(1, (wx // 2) // pcx)
    m = len(idx)
    kk = min(int(consensus), m - 1)
    # THE REACH IS APPLIED TO THE OPERAND, NOT THE PRODUCT. Scoring every
    # candidate against every other and masking afterwards computes the arcs
    # the window has already refused -- most of them, since the extent covers a
    # fraction of the lattice -- and then sorts all of it. Tiling the
    # candidates and taking the cells a tile can reach multiplies only what can
    # be kept, and turns the sort into a partition over that much smaller set.
    # The winners sit on a regular lattice in row-major order, so a tile's
    # reachable rows are a contiguous slice and only the columns need a test.
    ty, tx = max(1, ry // 2), max(1, rx // 2)
    # THE TILE IS SIZED BY MEMORY, NOT BY THE REACH. A tile scores its
    # candidates against every candidate within reach, so its working set is
    # |tile| x |reach| x (the complex product, its modulus and the two offset
    # grids). Half the reach as a tile is right when the reach holds a few
    # thousand candidates; with one candidate per independence cell and a PS
    # extent spanning the scene the reach holds every candidate there is, and
    # a half-reach tile of them against all of them is a working set of tens
    # of gigabytes PER THREAD. Bound the tile so that, against the worst-case
    # reach (all `m` candidates), one thread's tile stays inside the budget --
    # the dask chunk size when none is given: the scheduler already holds
    # many chunks at once, so one more working set of that size is nothing
    # the caller has not already allowed for.
    _bytes = _1d_budget_mb(budget) * 1024.0 * 1024.0
    _per = max(1.0, 20.0 * m)                      # bytes per tile candidate
    _dens = max(1e-6, m / float(max(NY * NX, 1)))  # candidates per cell
    _side = int(np.sqrt(max(1.0, _bytes / _per) / _dens))
    ty, tx = max(1, min(ty, _side)), max(1, min(tx, _side))
    # THE TILES ARE INDEPENDENT, so they run on the thread pool: each reads
    # shared arrays and returns its own arc list, and the results are
    # concatenated IN TILE ORDER -- the order the serial loop produced -- so
    # a score tie downstream resolves identically whatever the thread count.
    # The matmuls dominate and release the GIL, which is where the scaling
    # comes from; this stage is one task for the whole scene, and without the
    # pool it held one core of however many the caller granted.
    jobs = []
    for r0 in range(0, NY, ty):
        r1 = min(r0 + ty, NY)
        s0, s1 = np.searchsorted(cy_, r0), np.searchsorted(cy_, r1)
        if s1 <= s0:
            continue
        t0 = np.searchsorted(cy_, max(0, r0 - ry))
        t1 = np.searchsorted(cy_, r1 - 1 + ry, side='right')
        for c0 in range(0, NX, tx):
            jobs.append((s0, s1, t0, t1, c0, min(c0 + tx, NX)))

    def _tile(job):
        s0, s1, t0, t1, c0, c1 = job
        si = s0 + np.flatnonzero((cx_[s0:s1] >= c0) & (cx_[s0:s1] < c1))
        if not len(si):
            return None
        ti = t0 + np.flatnonzero((cx_[t0:t1] >= c0 - rx)
                                 & (cx_[t0:t1] <= c1 - 1 + rx))
        if not len(ti):
            return None
        G = np.abs(U[:, si].conj().T @ U[:, ti]) / n
        ddy = np.abs(cy_[si][:, None].astype(np.int32) - cy_[ti][None, :].astype(np.int32))
        ddx = np.abs(cx_[si][:, None].astype(np.int32) - cx_[ti][None, :].astype(np.int32))
        G[(ddy < ey) & (ddx < ex)] = -1.0      # short-arc regime
        G[(ddy > ry) | (ddx > rx)] = -1.0      # the tile over-reaches a
        #                                        little; the pair test does
        #                                        not
        k_ = min(kk, G.shape[1])
        if k_ < 1:
            return None
        top = (np.argpartition(-G, k_ - 1, axis=1)[:, :k_]
               if k_ < G.shape[1] else np.argsort(-G, axis=1)[:, :k_])
        keep = np.take_along_axis(G, top, 1) > 0
        return (np.repeat(si, k_)[keep.ravel()],
                ti[top.ravel()][keep.ravel()])

    _th = max(1, int(threads))
    if _th > 1 and len(jobs) > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(_th) as _ex:
            outs = list(_ex.map(_tile, jobs))
    else:
        outs = [_tile(j) for j in jobs]
    src_l = [o[0] for o in outs if o is not None]
    tgt_l = [o[1] for o in outs if o is not None]
    src = np.concatenate(src_l) if src_l else np.empty(0, np.int64)
    tgt = np.concatenate(tgt_l) if tgt_l else np.empty(0, np.int64)
    if len(src):
        ga, dha, dva, _ = _1d_arc_batch(
            U, U, src, tgt, ele2phase, t, meter2rad, max_dh, max_dv,
            step_dh, step_dv, _1d_budget_mb(budget), iterations,
            threads=threads, threshold=float(thr))
        good = np.isfinite(ga) & (ga >= float(thr))
        np.add.at(arcs.ravel(), idx[src[good]], 1)
        order = np.lexsort((-np.where(good, ga, -np.inf), src))
        first = order[np.r_[True, np.diff(src[order]) > 0]]
        first = first[good[first]]
        gamma.ravel()[idx[src[first]]] = ga[first]
        dh.ravel()[idx[src[first]]] = dha[first]
        dv.ravel()[idx[src[first]]] = dva[first]
    return gamma, dh, dv, arcs


def _fit1d_scan_for_dask(block, owned, origin, kw, threads):
    """PASS 1: the cascade's dense scan of one window: `block` is a sub tile of
    the scan's sweep with half a DS window on every side, clipped to the burst
    (`_fit1d_scan_step`), `owned` the tile in it and `origin` the window's
    first pixel in scene pixels.

    What leaves is what the plan always specified: the DS-candidate RANK
    RASTER for the owned pixels, and the PS-candidate WINNER GRID -- one
    candidate per cell of the PS lattice (`_1d_ps_lattice`), its unit phasors
    and the pixel it came from.
    The winner grid is the raster one pyramid level up, so the whole scene's
    candidates weigh megabytes and the PS test can be asked ONCE, over all of
    them, instead of once per chunk against whatever that chunk happened to
    contain. The last value is the number of finite owned pixels of every date,
    by which a burst without a candidate names its empty dates
    (`_fit1d_check_coverage`).
    """
    import numpy as np
    # PARTIAL PER-DATE COVERAGE IS NORMAL AND TOLERATED. A pixel valid on some
    # dates and NaN on others is not a broken stack: the burst footprint drifts
    # sub-pixel between acquisitions, so a thin strip along the slanted edge is
    # imaged by only some dates. The pipeline handles it -- `_cascade_ps` only
    # ever uses pixels valid on EVERY date as candidates, so an edge pixel with
    # gaps simply is not a candidate, while the fully covered interior forms
    # the network. An earlier hard check here raised on that edge strip and
    # failed the whole fit; it was wrong. The one fatal case -- a date empty
    # over a WHOLE burst, so no all-dates pixel exists in it -- leaves the burst
    # without a winner, and `_fit1d_check_coverage` raises and names the date
    # from the counts of finite pixels taken here.
    wy, wx, _pey, _pex = kw['window']
    rank, U, wiy, wix = _cascade_pass1(
        block, owned, origin, wy, wx, tuple(kw['cell']),
        float(kw['threshold']), int(kw['min_agreeing']), threads=threads)
    # SCENE PIXELS ALREADY: the origin is handed to the scan in scene
    # coordinates, so the cells are cut on the SCENE lattice and the winner
    # positions come back on it -- one lattice for every burst, which is what
    # lets the level-1 stage lay the parts side by side exactly.
    y0, y1, x0, x1 = owned
    seen = np.array([np.count_nonzero(np.isfinite(d)) for d in block[:, y0:y1, x0:x1]])
    return rank, U, wiy, wix, seen


def _fit1d_check_coverage(parts):
    """Raise where a burst has no PS candidate and some of its dates cover far fewer pixels than its others.

    A candidate is a pixel valid on every date, so one empty date leaves its burst without any. A date is named when it
    covers under half of the pixels of the burst's fullest date.

    Parameters
    ----------
    parts : list
        The winner grids of the scan's sub tiles, `((U, wiy, wix), cell origin, (burst, dates, seen))`: `seen` is the
        number of finite pixels of the tile on each of the burst's `dates`.

    Examples
    --------
    >>> none = np.full((1, 1), -1)
    >>> _fit1d_check_coverage([((None, none, none), (0, 0), ('A', np.array(['2024-01-01', '2024-01-13']), np.array([9, 8])))])
    """
    bursts = {}
    for (_, iy, _), _, (burst, dates, seen) in parts:
        won, total, _ = bursts.get(burst, (False, 0, None))
        bursts[burst] = (won or bool((iy >= 0).any()), total + seen, dates)
    for burst, (won, total, dates) in bursts.items():
        low = np.flatnonzero(total < 0.5 * total.max())
        if not won and len(low):
            named = ', '.join(f'{str(dates[i])[:10]} ({100 * total[i] / total.max():.0f}%)' for i in low[:8])
            more = f' and {len(low) - 8} more' if len(low) > 8 else ''
            raise ValueError(f'fit1d_network(): burst {burst} has no PS candidate: too few pixels on {named}{more}')


def _fit1d_select_ps(parts, kw, threads):
    """The PS test over the candidates in `parts`, on ONE scene lattice.

    Each part is `((U, iy, ix), (cell_y0, cell_x0), (burst, dates, finite
    pixels per date))` (`_cascade_pass1`); the grids of positions are laid
    side by side by cell index and the cells tested TOGETHER, a later part painting over an earlier one where both
    hold a winner. The phasors are copied once, into one matrix with a column
    per cell of the scene that holds a winner. Returns None when no part
    holds a candidate, else a dict:
      g, wiy, wix : the test's coherence per lattice cell and the winner's
          scene pixel (-1 where none);
      U, iy, ix : the CERTIFIED winners' unit phasors and scene pixels, the
          network's input;
      cands, lat : how many candidates were tested and the lattice shape.
    Split out so the SELECTION can be varied -- all candidates together, or
    each chunk's alone -- while the network solve that follows stays the same.
    """
    import numpy as np
    parts = [p for p in parts if p is not None]
    if not parts:
        return None
    _fit1d_check_coverage(parts)
    n = parts[0][0][0].shape[0]
    NY = max(int(p[1][0]) + p[0][1].shape[0] for p in parts)
    NX = max(int(p[1][1]) + p[0][1].shape[1] for p in parts)
    wiy = np.full((NY, NX), -1, np.int32)
    wix = np.full((NY, NX), -1, np.int32)
    of = np.full((NY, NX), -1, np.int32)          # the part a cell's winner comes from
    cells = []
    for k, ((_, iy_, ix_), (cy0, cx0), _) in enumerate(parts):
        take = np.asarray(iy_) >= 0
        r, c = np.nonzero(take)
        r, c = r + int(cy0), c + int(cx0)
        wiy[r, c], wix[r, c], of[r, c] = iy_[take], ix_[take], k
        cells.append((r, c))
    has = wiy >= 0
    column = np.cumsum(has).reshape(has.shape) - 1
    # COLUMN-MAJOR: a winner's series is contiguous, and the products of the
    # PS test keep the memory order their bits were always formed in
    U = np.empty((n, int(np.count_nonzero(has))), np.complex64, order='F')
    for k, ((u, _, _), *_) in enumerate(parts):
        r, c = cells[k]
        own = of[r, c] == k
        U[:, column[r[own], c[own]]] = u[:, own]
    del of, column, cells

    wy, wx, pey, pex = kw['window']
    t, ele2phase, meter2rad, _car = _1d_fit_frame(
        kw['date_values'], kw['bperp'], kw['geometry'], n)
    g, _dh, _dv, _arcs = _cascade_ps(
        U, has, ele2phase, t, meter2rad, wy, wx, pey, pex,
        float(kw['threshold']), int(kw['min_agreeing']),
        max_dh=kw['max_dh'], max_dv=kw['max_dv'], step_dh=kw['step_dh'],
        step_dv=kw['step_dv'], iterations=int(kw['iterations']),
        threads=threads, budget=kw['budget'],
        # the winner grid is built on the PS lattice in _cascade_pass1;
        # reach and the short-arc exclusion count in it
        pcell=_1d_ps_lattice(kw['cell']))
    out = dict(g=np.asarray(g, np.float32), wiy=wiy, wix=wix,
               cands=U.shape[1], lat=(NY, NX))
    sel = np.isfinite(g) & (g >= float(kw['threshold'])) & has
    if not int(sel.sum()):
        out.update(U=np.zeros((n, 0), np.complex64),
                   iy=np.zeros(0, np.int64), ix=np.zeros(0, np.int64))
        return out
    out.update(U=np.ascontiguousarray(U[:, sel[has]]), iy=wiy[sel].astype(np.int64), ix=wix[sel].astype(np.int64))
    return out


def _fit1d_level1_for_dask(parts, kw, threads):
    """THE PS TEST, then the one network over whatever it certified.

    The winner grids are laid on one cell lattice -- the bursts share a ground
    grid, so a chunk's grid sits a whole number of cells from the scene's
    origin -- and the long-arc test runs on the result. A candidate is
    therefore judged against every candidate within the PS extent, not against
    the ones that happen to share its chunk: at this chunking a chunk is a
    fraction of that extent wide, so the chunk-local test was asking a question
    the data in that chunk could not answer.

    THE LATER BURST WINS THE OVERLAP, as everywhere else here.
    """
    import numpy as np
    import time
    _mark = time.monotonic()
    got = _fit1d_select_ps(parts, kw, threads)
    if got is not None and got['U'].shape[1] == 0:
        got = None
    cands = None if got is None else got['cands']
    lat = None if got is None else got['lat']
    # NO NETWORK IS FATAL, AND SAID SO HERE. This stage answers for the WHOLE
    # scene: with no certified PS there is no datum, so every later level has
    # nothing to attach to and every pixel comes back NaN. Returning None let
    # the run continue -- an hour of DS work writing NaN into planes nothing
    # anchors, ending in a model that is empty with no error anywhere. A block
    # holding no nodes is ordinary and still handled below; a SCENE holding
    # none is a stop.
    if got is None:
        raise ValueError(
            'fit1d_network(): the PS test certified no scatterer anywhere in the '
            f'scene{kw.get("tag", "")} at threshold={float(kw["threshold"]):g}. '
            'Nothing can be '
            'attached without a network, so the fit would return an empty '
            'model. Lower `threshold`, widen the PS extent (the second window '
            'value, or window[2:] in the four-value form), or check that the '
            'stack carries coherent scatterers.')
    U, iy, ix = got['U'], got['iy'], got['ix']
    if kw['debug']:
        # LEVEL 0, which is what this stage produces: the PS test and the
        # network solved over what it certified. It is the union driver's
        # FIRST pass, which is all the function's name says -- printing that
        # ordinal as the level labelled the PS network as level 1 and left
        # `level=0` reporting a level it had been asked not to run.
        print(f'DEBUG: level 0{kw.get("tag", "")}  {cands:,} candidates'
              f' on a {lat[0]} x {lat[1]} cell lattice'
              + f' -> {U.shape[1]:,} PS'
              + f'   {time.monotonic() - _mark:.1f}s', flush=True)
    if U.shape[1] < 2:
        raise ValueError(
            f'fit1d_network(): the PS test certified {U.shape[1]} scatterer(s) in the '
            f'whole scene{kw.get("tag", "")} at '
            f'threshold={float(kw["threshold"]):g}; a network '
            'needs at least two. The fit would return an empty model. Lower '
            '`threshold`, widen the PS extent (the second window value, or '
            'window[2:] in the four-value form), or check the stack.')
    return _1d_ps_network(
        U, iy, ix, kw['date_values'], bperp=kw['bperp'], window=kw['window'],
        threshold=float(kw['threshold']), geometry=kw['geometry'],
        budget=kw['budget'], consensus=kw['consensus'],
        iterations=int(kw['iterations']), max_dh=kw['max_dh'],
        max_dv=kw['max_dv'], step_dh=kw['step_dh'], step_dv=kw['step_dv'],
        max_seasonal=kw['max_seasonal'],
        err_dh=kw.get('err_dh', 5.0), err_dv=kw.get('err_dv', 1.0),
        threads=threads, debug=kw['debug'])


def _fit1d_scan_memory(source):
    """The bytes a step of the scan (`_fit1d_scan_step`) takes in its process, from the layout of the sweep `source` alone, for
    `utils_sweep._sweep_check`: {term: bytes}, every term at its largest over the steps, and `need`, the largest sum of one
    step. Every array counts, also one that is freed before the next is made: the process keeps freed blocks.

    chunks   the step's input chunk, whole;
    pieces   the parts of earlier chunks kept for the windows to come;
    windows  the window of one tile, twice in a step of several: the freed one is no room for a larger one;
    tables   what the scan of a window builds (`_cascade_pass1`): the phasor raster, as many bytes a pixel as a complex64
             window and half a DS window wider on each side; the slabs it is built in, three times the complex values of
             `_CASCADE_SLABS`; the counts, 24 bytes a pixel and 32 more in the rows of every band, which reach half a window
             below its own; a band's operand and product;
    out      the rank rasters of a step.

    >>> import dask.array as da
    >>> s = _TileSource([da.zeros((10, 100, 200), chunks=(10, 100, 200), dtype=np.complex64)], (5, 20), (1, 1), (0, 0), 1, {}, 't')
    >>> m = _fit1d_scan_memory(s)
    >>> m['chunks'], m['pieces'], m['windows'], m['out'], m['need'] == sum(m.values()) - m['need']
    (1600000, 0, 1600000, 80000, True)
    """
    arr = source.arrays[0]
    dates, pixel = arr.shape[0], arr.shape[0] * arr.dtype.itemsize
    (hy, hx), threads = source.reach, source.threads
    memory = dict(chunks=0, pieces=0, windows=0, tables=0, out=0, need=0)
    for t in range(source.grid[0] * source.grid[1]):
        c = source.chunk(t)
        y0, y1, x0, x1 = source.box(c)
        now = dict(chunks=pixel * (y1 - y0) * (x1 - x0), pieces=source.replay[source.along], windows=0, tables=0, out=0)
        for tile in source.tiles(c):
            y0, y1, x0, x1 = source.halo(tile)
            wy, wx = y1 - y0, x1 - x0
            window = pixel * wy * wx
            counts = (24 * wy + 32 * (wy + threads * hy)) * wx
            counts += threads * 4 * _CASCADE_ROWS * 2 * _CASCADE_COLS * (2 * dates + _CASCADE_COLS + 2 * hx)
            tables = 8 * dates * wy * (wx + 2 * hx) + 3 * min(_CASCADE_SLABS, window) + counts
            now.update(windows=max(now['windows'], window), tables=max(now['tables'], tables),
                       out=now['out'] + 4 * (tile[1] - tile[0]) * (tile[3] - tile[2]))
        now['windows'] *= min(2, max(1, len(source.tiles(c))))
        now['need'] = sum(now.values())
        memory = {k: max(memory[k], now[k]) for k in memory}
    return memory


def _fit1d_arcs(rank, iy, ix, window):
    """The arcs that the attach fits in a chunk: for every candidate (a pixel of `rank` with a rank) the nodes of the network, at
    the rows `iy` and columns `ix` of the chunk, within half a DS window of it (`_1d_shortlist_ds_ps`).

    >>> _fit1d_arcs(np.array([[1, np.nan, 1, 1]]), np.array([0, 5]), np.array([1, 1]), (3, 3))
    2
    """
    hy, hx = (max(int(w) // 2, 1) for w in window[:2])
    total = np.zeros((rank.shape[0] + 1, rank.shape[1] + 1), np.int64)
    np.cumsum(np.cumsum(np.isfinite(rank), axis=0, dtype=np.int64), axis=1, out=total[1:, 1:])
    iy, ix = np.asarray(iy, np.int64), np.asarray(ix, np.int64)
    y0, y1 = np.clip(iy - hy, 0, rank.shape[0]), np.clip(iy + hy + 1, 0, rank.shape[0])
    x0, x1 = np.clip(ix - hx, 0, rank.shape[1]), np.clip(ix + hx + 1, 0, rank.shape[1])
    return int((total[y1, x1] - total[y0, x1] - total[y1, x0] + total[y0, x0]).sum())


def _fit1d_attach_memory(source, ranks, net):
    """The bytes a step of the attach (`_fit1d_attach_step`) holds in its process, as `_fit1d_scan_memory` gives the scan's.

    chunks   the step's input chunk twice: its blocks, and the one array they are copied to;
    pieces   none: the attach has no reach;
    windows  none beside that array;
    tables   what the bands build beside the array when the blocks are gone: the unit phasors of the chunk's candidates (the
             pixels with a rank in the rank pieces `ranks` of the whole burst) and either the arrays they are formed
             from, together three times the candidates' series, or the arcs of its bands. An arc takes its place in the
             arrays of a batch and three series while it is fitted; a batch is cut to the band's budget, so one band holds at
             most four times its budget while it ranks a batch, and the others, which rank theirs at other times, three times;
    out      the planes of a chunk, as the bands return them and as one array.

    >>> import dask.array as da
    >>> s = _TileSource([da.zeros((10, 100, 200), chunks=(10, 100, 200), dtype=np.complex64)], (0, 0), (1, 1), (0, 0), 1,
    ...                 {'budget': 1, 'window': (10, 20)}, 't')
    >>> m = _fit1d_attach_memory(s, [((0, 100, 0, 200), np.full((100, 200), np.nan, np.float32))], None)
    >>> m['chunks'], m['tables'], m['out'], m['need']
    (3200000, 0, 1920000, 5120000)
    """
    arr = source.arrays[0]
    pixel = arr.shape[0] * arr.dtype.itemsize
    # the bands share the budget's half each (`_fit1d_attach_step`)
    batches = (3 * max(1, source.threads // _ATTACH_THREADS) + 1) * source.kw['budget'] / 2 * 2 ** 20
    iy, ix = (np.zeros(0, np.int64),) * 2 if net is None else (np.asarray(net[k]) - o for k, o in zip(('iy', 'ix'), source.offset))
    memory = dict(chunks=0, pieces=0, windows=0, tables=0, out=0, need=0)
    for t in range(source.grid[0] * source.grid[1]):
        box = source.box(source.chunk(t))
        n = (box[1] - box[0]) * (box[3] - box[2])
        rank = _fit1d_rank(box, ranks)
        series = pixel * int(np.isfinite(rank).sum())
        arcs = min(batches, _fit1d_arcs(rank, iy - box[0], ix - box[2], source.kw['window']) * (128 + 6 * pixel))
        tables = int(max(3 * series, series + arcs))
        now = dict(chunks=2 * pixel * n, tables=tables, out=96 * n, need=pixel * n + max(pixel * n, tables) + 96 * n)
        memory.update({k: max(memory[k], v) for k, v in now.items()})
    return memory


def _fit1d_scan_step(source, t, state, scan):
    """PASS 1 of fit1d_network(), step t of a burst's sweep (`utils_sweep`, the tile reader): (the rank pieces
    [(tile, rank raster)] of the step's sub tiles, their winner grids [((U, wiy, wix), cell origin, (burst, dates,
    finite pixels per date))], the state for step t + 1).

    The step asks the cluster for its chunk ONCE, whole, and scans the pixels whose windows became complete with it:
    the chunk's box moved back by half a DS window (the source's reach) and cut on the PS lattice, in sub tiles whose
    windows hold at most the source's byte bound. `scan` is the scan's stage function (`_fit1d_scan_for_dask`): it
    gets each sub tile's window, the tile in it and the window's origin in scene pixels. A tile ends on a line of the
    PS lattice (or at the burst's end), so the winner cells of a tile are whole cells of the scene's lattice, and a
    tile's grid sits at the cell of its first lattice line. The last tile's window drops the chunk and every piece
    this step used before the scan runs. The first step checks the memory of the whole sweep (`_fit1d_scan_memory`).
    `state` is the state the step before returned (None, another sweep's or an empty one: everything is asked for
    again); the values never depend on it.
    """
    import time
    t0 = time.perf_counter()
    c, blocks, pieces, rec, mine = _tile_read(source, t, state, lambda src, worker: _sweep_check(src, _fit1d_scan_memory(src), worker))
    oy, ox = source.offset
    ly, lx = source.lattice
    tiles = source.tiles(c)
    later = {k: v for k, v in pieces.items() if source.pos(k[1]) > t}
    ranks, wins = [], []
    t1 = time.perf_counter()
    peak = 0
    for n, tile in enumerate(tiles):
        w = source.halo(tile)
        win = _tile_window(source, c, w, blocks, pieces)[0]
        peak = max(peak, win.nbytes)
        if n == len(tiles) - 1:
            blocks = pieces = None
            if mine:
                state.whole.clear()
                state.pieces.clear()
        owned = (tile[0] - w[0], tile[1] - w[0], tile[2] - w[2], tile[3] - w[2])
        rank, U, wiy, wix, seen = scan(win, owned, (oy + w[0], ox + w[2]), source.kw, source.threads)
        win = None
        # the rank as its own array: a view would keep the raster of the whole window
        ranks.append((tile, np.array(rank)))
        wins.append(((U, wiy, wix), (-(-(oy + tile[0]) // ly), -(-(ox + tile[2]) // lx)), (source.kw['burst'], source.kw['date_values'], seen)))
    blocks = pieces = None
    if mine:
        state.whole.clear()
        state.pieces.clear()
    return ranks, wins, _tile_close(source, rec, state, later, len(tiles), peak, t0, t1)


def _fit1d_level1_of_steps(level1, kw, threads, last, *wins):
    """The PS test and the network (`level1`: `_fit1d_level1_for_dask`) over the winner grids of every scan step
    (`wins`: per step the list of `_fit1d_scan_step`, a sub tile each; the bursts in order). `last` is the
    state of the last step, not read: with it the last step has two consumers in every compute, as the others have."""
    return level1([part for step in wins for part in step], kw, threads)


def _fit1d_rank(box, pieces):
    """The rank raster of one chunk (`box` = (y0, y1, x0, x1) in the burst), float32, pasted from the rank pieces
    `pieces` [(tile, raster)] of the scan steps whose regions touch it. Every pixel is written (the count is checked).

    >>> _fit1d_rank((0, 2, 1, 3), [((0, 1, 0, 4), np.ones((1, 4), np.float32)), ((1, 3, 0, 4), np.zeros((2, 4), np.float32))]).tolist()
    [[1.0, 1.0], [0.0, 0.0]]
    """
    out = np.empty((box[1] - box[0], box[3] - box[2]), dtype=np.float32)
    got = 0
    for b, a in pieces:
        ya, yb, xa, xb = max(b[0], box[0]), min(b[1], box[1]), max(b[2], box[2]), min(b[3], box[3])
        if ya >= yb or xa >= xb:
            continue
        out[ya - box[0]:yb - box[0], xa - box[2]:xb - box[2]] = a[ya - b[0]:yb - b[0], xa - b[2]:xb - b[2]]
        got += (yb - ya) * (xb - xa)
    if got != out.shape[0] * out.shape[1]:
        raise RuntimeError(f'fit1d_network(): the rank raster of chunk {box}: {got} of {out.shape[0] * out.shape[1]} pixels pasted')
    return out


# the cores of one band of rows (`_fit1d_attach_step`): the attach of one band gains little from more threads, so the
# cores of a step are shared out among bands
_ATTACH_THREADS = 2


def _fit1d_bands(rank, n):
    """The rows of a chunk in at most `n` bands [(a, b)] that hold about the same number of candidates (the pixels with a rank).

    >>> _fit1d_bands(np.array([[1, np.nan], [np.nan, np.nan], [1, 1], [1, np.nan]]), 2), _fit1d_bands(np.full((3, 2), np.nan), 4)
    ([(0, 3), (3, 4)], [(0, 3)])
    """
    ny = rank.shape[0]
    done = np.cumsum(np.isfinite(rank).sum(axis=1))
    if not ny or not done[-1]:
        return [(0, ny)]
    cuts = np.searchsorted(done, done[-1] * np.arange(1, n) / n) + 1
    edges = sorted({0, ny, *(int(c) for c in cuts if c < ny)})
    return list(zip(edges, edges[1:]))


def _fit1d_attach_step(source, t, state, attach, net, *ranks):
    """PASS 2 of fit1d_network(), step t of a burst's sweep (`utils_sweep`, the tile reader): (the six planes (6, y, x)
    complex64 of the step's chunk, the node tables of its bands, the state for step t + 1).

    The source has no reach and no lattice, so a step's region is its input chunk: the step asks the cluster for the
    chunk ONCE, whole, and `attach` (`_fit1d_attach_for_dask`) writes the network `net` onto it, a band of rows at a
    time per `_ATTACH_THREADS` cores: a pixel is attached on its own, so the bands change no value, and they keep all
    the cores busy where one attach does not. A band works in half the memory budget: with a smaller share its threads
    wait for each other, with the whole budget it is no faster.
    The chunk's rank raster is pasted from the rank pieces `ranks` of the scan steps whose regions touch it
    (`_fit1d_rank`); the first step gets the pieces of every scan step of the burst: with the candidates of every chunk
    it checks the memory of the whole sweep (`_fit1d_attach_memory`). `state` is the state the step before returned
    (None for a burst's first step): it makes the steps one chain, one at a time; no piece travels in it.
    """
    import time
    t0 = time.perf_counter()
    ranks = [piece for step in ranks for piece in step]
    c, blocks, pieces, rec, mine = _tile_read(source, t, state, lambda src, worker: _sweep_check(src, _fit1d_attach_memory(src, ranks, net), worker))
    box = source.box(c)
    oy, ox = source.offset
    later = {k: v for k, v in pieces.items() if source.pos(k[1]) > t}
    t1 = time.perf_counter()
    if blocks is None:
        # a chunk without pixels: its planes and its table are the attach's own for an empty block
        block = np.empty((source.arrays[0].shape[0], box[1] - box[0], box[3] - box[2]), dtype=source.arrays[0].dtype)
    else:
        block = _tile_window(source, c, box, blocks, pieces)[0]
    blocks = pieces = None
    if mine:
        state.whole.clear()
        state.pieces.clear()
    rank = _fit1d_rank(box, ranks)
    bands = _fit1d_bands(rank, max(1, source.threads // _ATTACH_THREADS))
    kw = dict(source.kw, budget=source.kw['budget'] / 2)

    def band(ab):
        a, b = ab
        return attach(block[:, a:b], rank[a:b], net, kw, (oy + box[0] + a, ox + box[2]), max(1, source.threads // len(bands)), emit_nodes=True)
    if len(bands) > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(len(bands)) as ex:
            got = list(ex.map(band, bands))
        out = np.concatenate([g[0] for g in got], axis=1)
    else:
        got = [band(bands[0])]
        out = got[0][0]
    nodes = [g[1] for g in got]
    return out, nodes, _tile_close(source, rec, state, later, 1, block.nbytes, t0, t1)


def _fit1d_part(step, n, source=None):
    """Element `n` of a step's result. `source` is not read: with two inputs the task is no linear chain with its step, so
    no optimizer fuses the two and a step keeps its key in every compute (the next scene of a `union=False` call waits
    for that key, `_TileSource.after`).

    >>> _fit1d_part(('planes', 'nodes', 'state'), 1)
    'nodes'
    """
    return step[n]


def _fit1d_tables(*tables):
    """The node tables of the attach steps, a list per step, as ONE list in the order given (the input of `_fit1d_level_report`).

    >>> _fit1d_tables(['a', 'b'], ['c'])
    ['a', 'b', 'c']
    """
    return [t for step in tables for t in step]


def _fit1d_attach_for_dask(block, part, net, kw, origin, threads,
                           emit_nodes=False):
    """PASS 2 of the union: the shared network written onto this block's grid
    (`block`: a band of rows of an input chunk, `part` its rank raster, `origin`
    its first pixel in scene pixels; `_fit1d_attach_step`).

    The block is read a SECOND time. That is the price of solving one network:
    pass 1 could not keep the pixels -- keeping them is what overloaded the
    host -- so the series come back from the store while the network does not.
    A node's model reaches this block only if the node stands in it; the datum
    it carries is the one the whole scene agreed on.
    """
    import numpy as np
    n, ny, nx = block.shape
    q = part
    # THE NODES WITHIN HALF A DS WINDOW OF THIS BLOCK, in the block's own index
    # space: a candidate's partners are the nodes within half a DS window of
    # it (`_1d_ps_attach`), so no other node is read. Across a burst seam the
    # rule is the same.
    nodes = None
    # the network's heights in this burst's unit; the node table leaves in
    # the network's (`_fit1d_setup`)
    _unit = float(kw.get('height_unit', 1.0))
    if net is not None and len(np.asarray(net['iy'])):
        _iy = np.asarray(net['iy']) - int(origin[0])
        _ix = np.asarray(net['ix']) - int(origin[1])
        _ry = max(int(kw['window'][0]) // 2, 1)
        _rx = max(int(kw['window'][1]) // 2, 1)
        m = ((_iy >= -_ry) & (_iy < ny + _ry)
             & (_ix >= -_rx) & (_ix < nx + _rx))
        if m.any():
            nodes = dict(iy=_iy[m], ix=_ix[m],
                         U=np.ascontiguousarray(net['U'][:, m]),
                         label=np.asarray(net['label'])[m],
                         vel=np.asarray(net['vel'])[m],
                         hgt=np.asarray(net['hgt'])[m] * _unit,
                         coh=np.asarray(net['coh'])[m],
                         sea=np.asarray(net['sea'])[m])
    _own = {}
    l, v, h, sa, cg, lv = _1d_ps_attach(
        block, q, nodes, kw['date_values'], out_stats=_own,
        spacing=kw['spacing'],
        bperp=kw['bperp'], window=kw['window'], threshold=kw['threshold'],
        cell=kw['cell'], geometry=kw['geometry'], budget=kw['budget'],
        level=kw['level'], max_dh=kw['max_dh'], max_dv=kw['max_dv'],
        step_dh=kw['step_dh'], step_dv=kw['step_dv'],
        consensus=kw['consensus'], iterations=kw['iterations'],
        err_dh=kw.get('err_dh', 5.0), err_dv=kw.get('err_dv', 1.0),
        threads=threads, debug=kw['debug'])
    # ONE CONVENTION ACROSS EVERY FIT, whichever driver called this
    v = -v
    sa = -sa
    out = np.concatenate(
        [l[None].astype(np.complex64), v[None].astype(np.complex64),
         h[None].astype(np.complex64), sa[None].astype(np.complex64),
         cg[None].astype(np.complex64), lv[None].astype(np.complex64)],
        axis=0)
    if not emit_nodes:
        return out
    # THE LEVEL-1 NODES, IN SCENE COORDINATES. Level 2 is a separate stage over
    # these; a chunk needs the ones its neighbours own as well as its own, so
    # they leave here in a frame every chunk shares.
    # THIS CALL'S OWN NODES, WITH NO FALLBACK. `stats` outlives the task --
    # dask reuses its worker threads, so the dict still holds whatever the
    # previous block on this thread wrote. Falling back to it when this call
    # produced nothing is not a safe default: the stale coordinates get
    # re-based to THIS block's origin and shipped as this block's level-1
    # nodes, so level 2 attaches to pixels that were never solved, carrying
    # another block's velocities and another datum. An empty table is the
    # correct answer for a block that attached nothing.
    _st = _own
    import numpy as _np
    if int(_st.get('ds_attached', 0)) and 'ds_iy' in _st:
        _nodes = dict(
            iy=_np.asarray(_st['ds_iy'], _np.int64) + int(origin[0]),
            ix=_np.asarray(_st['ds_ix'], _np.int64) + int(origin[1]),
            vel=_np.asarray(_st['ds_velocity_rad_yr'], float),
            hgt=_np.asarray(_st['ds_height_rad'], float) / _unit,
            sea=_np.asarray(_st['ds_seasonal_rad']),
            label=_np.asarray(_st['ds_label']),
            gamma=(_np.asarray(_st['ds_gamma'], float)
                   if _st.get('ds_gamma') is not None else None),
            level=_np.ones(len(_st['ds_iy']), _np.int16))
    else:
        _nodes = dict(iy=_np.zeros(0, _np.int64), ix=_np.zeros(0, _np.int64),
                      vel=_np.zeros(0), hgt=_np.zeros(0),
                      sea=_np.zeros(0, _np.complex64),
                      label=_np.zeros(0, _np.int8), gamma=None)
    _nodes['_stats'] = {k: v for k, v in _st.items() if k.startswith('lvl_')}
    if kw['debug'] and net is not None:
        _nodes['_stats']['lvl_net_total'] = int(len(_np.asarray(net['iy'])))
    return out, _nodes


def _fit1d_level_report(level_id, infos, debug=False, tag=''):
    """ONE REPORT PER LEVEL, not one per band of rows (`_fit1d_attach_step`).

    A chunk's numbers describe a chunk. With dozens of blocks the per-chunk
    lines are unreadable and, worse, unusable: a level's yield is the sum over
    its blocks and its error distribution is the pooled samples, neither of
    which a reader can recover from a scrolling list. The blocks of a level are
    all finished by the time this runs -- that is what the merge barrier is for
    -- so this is the first point where the level can be described at all.

    Returns the level's node tables, so it sits on the path the next level
    already depends on rather than being a side branch that has to be kept
    alive artificially.

    Under union=False every burst is its own scene and calls this with its
    tables and a `tag` naming the burst, so the lines say what they
    describe.
    """
    import numpy as np
    tabs = [i for i in infos if i is not None]
    if not debug:
        return tabs
    st = [t.get('_stats') or {} for t in tabs]
    st = [x for x in st if x]
    if not st:
        return tabs
    tot = lambda k: sum(int(x.get(k, 0)) for x in st)

    # THE BLOCKS ALREADY REDUCED THESE. What arrives per key is a handful of
    # scalars per band (see `_lvl_stat`): counts and threshold tallies add up
    # exactly, extremes are the extreme of the blocks' own, and a percentile
    # is reported as the RANGE across blocks -- a median of medians is not the
    # median, so it is not printed as one.
    def agg(k):
        xs = [x[k] for x in st
              if isinstance(x.get(k), dict) and int(x[k].get('n', 0))]
        if not xs:
            return None
        a = dict(n=sum(int(x['n']) for x in xs),
                 blocks=len(xs),
                 min=min(x['min'] for x in xs),
                 max=max(x['max'] for x in xs),
                 p50lo=min(x['p50'] for x in xs),
                 p50hi=max(x['p50'] for x in xs),
                 p90hi=max(x['p90'] for x in xs),
                 p99hi=max(x['p99'] for x in xs))
        for key in set().union(*(set(x) for x in xs)):
            if key[:2] in ('le', 'ge', 'gt'):
                a[key] = sum(int(x.get(key, 0)) for x in xs)
        a['_thr'] = xs[0].get('_thr') or []
        return a
    def over(a):
        """(count, bound) for the single `gt` tally a key carries."""
        for op, x in a.get('_thr', []):
            if op == 'gt':
                return a.get(f'gt{x:g}', 0), x
        return 0, float('nan')
    pct = lambda a, key: 100.0 * a.get(key, 0) / max(a['n'], 1)
    rng = lambda a: (f"{a['p50lo']:.3g}" if a['p50lo'] == a['p50hi']
                     else f"{a['p50lo']:.3g}..{a['p50hi']:.3g}")

    left, att = tot('lvl_left'), tot('lvl_attached')
    print(f'DEBUG: LEVEL {level_id} over {len(st)} band(s) of rows{tag}: '
          f'{tot("lvl_cands"):,} candidates x {tot("lvl_fixed"):,} fixed nodes '
          f'-> {tot("lvl_arcs"):,} arcs; {left:,} left, {att:,} attached '
          f'({100.0 * att / max(left, 1):.1f}%)', flush=True)
    _no, _few = tot('lvl_no_consensus'), tot('lvl_too_few')
    if _no or _few:
        print(f'DEBUG:   of the {_no:,} not attached: {_few:,} had too few '
              f'partners, {_no - _few:,} had enough and disagreed', flush=True)
        _xc, _sd = tot('lvl_multi_comp'), tot('lvl_straddled')
        _xv = tot('lvl_cross_votes')
        print(f'DEBUG:   {_xc:,} candidates saw more than one component; '
              f'{_sd:,} straddled one, {_xv:,} votes crossed', flush=True)
    # the network's own nodes, stated by every table
    _ps = max((int(x.get('lvl_net_total', 0)) for x in st), default=0)
    if _ps:
        print(f'DEBUG:   {_ps:,} PS + {att:,} DS = {_ps + att:,} measured '
              f'pixels after this level', flush=True)
    _a = agg('lvl_gamma')
    if _a:
        print(f'DEBUG:   attaching arc gamma p50 per band {rng(_a)}',
              flush=True)
    _vet, _sin = tot('lvl_vetted'), tot('lvl_solve_in')
    if _sin:
        print(f'DEBUG:   funnel: consensus vetted {_vet:,} arcs; solve was '
              f'handed {_sin:,} equations', flush=True)
    _pc, _pv = agg('lvl_pcells'), agg('lvl_pvotes')
    if _pc:
        print(f'DEBUG:   partner INDEPENDENCE: votes p50 per band '
              f'{rng(_pv) if _pv else "-"}, but distinct independence cells '
              f'p50 {rng(_pc)}; all partners in ONE cell: '
              f'{pct(_pc, "le1"):.1f}%, in <=2 cells: {pct(_pc, "le2"):.1f}%',
              flush=True)
    _pa2 = agg('lvl_parcm')
    if _pa2:
        print(f'DEBUG:   partner DISTANCE (mean over the voting arcs): p50 '
              f'per band {rng(_pa2)} worst-band p90 {_pa2["p90hi"]:.0f} p99 '
              f'{_pa2["p99hi"]:.0f} min {_pa2["min"]:.0f} max '
              f'{_pa2["max"]:.0f} m', flush=True)
    _oc = agg('lvl_offcentre')
    if _oc:
        _n_oc, _at_oc = over(_oc)
        print(f'DEBUG:   arcs entering the solve, vs the pixel\'s consensus '
              f'centre: p50 per band {rng(_oc)} worst-band p90 '
              f'{_oc["p90hi"]:.3f} p99 {_oc["p99hi"]:.3f} mm/yr; over '
              f'{_at_oc:g} mm/yr (err_dv) {_n_oc:,} of {_oc["n"]:,} '
              f'({100.0 * _n_oc / max(_oc["n"], 1):.1f}%)', flush=True)
    par = agg('lvl_partners')
    if par:
        kk = max((int(x.get('lvl_kk', 0)) for x in st), default=0)
        print(f'DEBUG:   shortlist k={kk}: partners found p50 per band '
              f'{rng(par)} min {int(par["min"])} max {int(par["max"])}',
              flush=True)
    av, ah = agg('lvl_clo_arc_v'), agg('lvl_clo_arc_h')
    dv, dh = agg('lvl_clo_ds_v'), agg('lvl_clo_ds_h')
    if av:
        print(f'DEBUG:   closure over {av["n"]:,} VOTING partners:', flush=True)
        _h = (f'   height p50 {rng(ah)} worst-band p90 {ah["p90hi"]:.2f} m'
              if ah else '')
        print(f'DEBUG:     per arc   rate p50 {rng(av)} worst-band p90 '
              f'{av["p90hi"]:.3f} mm/yr{_h}', flush=True)
    if dv:
        _n_dv, _at_dv = over(dv)
        _h = (f'   height p50 {rng(dh)} max {dh["max"]:.2f} m' if dh else '')
        print(f'DEBUG:     per DS    rate p50 {rng(dv)} max {dv["max"]:.3f} '
              f'mm/yr{_h}   over {_at_dv:g} mm/yr (err_dv): '
              f'{_n_dv:,} of {dv["n"]:,}', flush=True)
    return tabs


def _fit1d_rmse_block(b):
    """
    rmse = sqrt(-2 ln gamma) of one block of the coherence plane, float32.

    gamma is the real part of the complex plane, clipped to [1e-9, 1] before the logarithm: a zero or
    negative coherence gives a finite rmse and gamma = 1 gives 0.

    Parameters
    ----------
    b : np.ndarray
        One block of the complex plane (real part = gamma).

    Returns
    -------
    np.ndarray
        Float32 rmse of the block's shape.

    Examples
    --------
    >>> r = _fit1d_rmse_block(np.array([[1.0, 0.5]], dtype=np.complex64))
    """
    import numpy as np
    g = b.real.astype(np.float32)
    return np.sqrt(np.maximum(-2.0 * np.log(np.clip(g, 1e-9, 1.0)), 0.0)).astype(np.float32)


def _fit1d_network_model(ds, da_xr, both):
    """The six planes of one burst as the model dataset, variables named by
    QUANTITY alone. `both` is (6, y, x) complex64: label, velocity, height,
    seasonal, coherence, level -- the planes every stage writes.

    rmse is sqrt(-2 ln gamma), derived here rather than carried as a seventh
    plane: the two are exact inverses, so shipping both through the graph
    would move the same information twice. The model carries no epoch:
    predict() finds its origin on the stack it predicts.
    """
    import numpy as np
    import xarray as xr
    import dask.array as da
    lb = both[0].real.astype(np.int8)
    vv = both[1].real.astype(np.float32)
    hh_ = both[2].real.astype(np.float32)
    sa_ = both[3].astype(np.complex64)
    cg_ = both[4].real.astype(np.float32)
    lv_ = both[5].real.astype(np.int8)
    # rmse reads the plane, not the coherence output: dask's finalize of a Dataset depends on
    # leaf layers only, so an output consumed by another output loses its keys (dask 2026.8.0)
    rr = da.map_blocks(_fit1d_rmse_block, both[4], dtype=np.float32)
    coords = {k_: v for k_, v in da_xr.coords.items()
              if k_ in ('y', 'x', 'spatial_ref')}
    mvars = {}
    for nm_, arr_ in (('velocity', vv), ('height', hh_),
                      ('seasonal', sa_), ('coherence', cg_),
                      ('rmse', rr), ('conncomp', lb),
                      ('level', lv_)):
        mvars[nm_] = xr.DataArray(arr_, dims=('y', 'x'), coords=coords)
    mds = xr.Dataset(mvars, attrs=ds.attrs)
    if 'spatial_ref' in ds.coords:
        mds = mds.assign_coords(spatial_ref=ds.spatial_ref)
    return mds


def _fit1d_check_dates(dates):
    """Raise where the bursts of one scene cannot be combined date by date.

    The network joins the bursts by the POSITION of a date. So every burst holds the same number of dates, and bursts of
    one path hold the same acquisitions at every position: a pass images them seconds to minutes apart, stamps more
    than an hour apart are two passes. Bursts of different paths have their own days and are not compared.

    Parameters
    ----------
    dates : dict
        The dates of each burst, a datetime64 array.

    Examples
    --------
    >>> days = np.array(['2024-01-01', '2024-01-13'], dtype='datetime64[ns]')
    >>> _fit1d_check_dates({'123_262885_IW2': days, '123_262886_IW2': days + np.timedelta64(3, 's'), '21_44000_IW1': days + np.timedelta64(5, 'D')})
    """
    from .Stack import _burst_path
    counts = {}
    for burst, own in dates.items():
        counts.setdefault(len(own), []).append(str(burst))
    if len(counts) > 1:
        raise ValueError('fit1d_network(): the bursts have different numbers of dates: ' + '; '.join(
            f"{n} in {', '.join(names[:3])}" + (f' and {len(names) - 3} more' if len(names) > 3 else '')
            for n, names in counts.items()))
    first = {}
    for burst, own in dates.items():
        burst0, own0 = first.setdefault(_burst_path(burst), (burst, own))
        apart = np.flatnonzero(np.abs(own - own0) > np.timedelta64(1, 'h'))
        if len(apart):
            i = apart[0]
            raise ValueError(f'fit1d_network(): date {i} is {str(own0[i])[:10]} in burst {burst0} and {str(own[i])[:10]} in burst {burst}')


def _fit1d_setup(self, threshold, window, cell, baseline, level,
                 max_dh, max_dv, step_dh, step_dv, max_seasonal,
                 consensus, err_dh, err_dv, iterations, debug,
                 tag='', ep=None):
    """WHAT EVERY fit1d_network() DRIVER SHARES: the polarisation, the windows,
    the cluster's shape, each burst's frame and the kwargs the stage
    functions take, and the scene lattice the bursts sit on.

    One place, so the union driver and the per-chunk driver cannot read
    the same stack two ways. Returns a dict; `_fit1d_scan` adds the
    pass-1 graph to it. `ep` is `_elevation_phase_approximate()` of a
    stack holding these bursts, computed once by a caller that loops over
    bursts; None computes it here.
    """
    import numpy as np
    import xarray as xr
    import dask as _dask
    import dask.array as da
    from .Batch import Batch
    from .utils_dask import get_dask_chunk_size_mb

    _pols = [v for ds in self.values() for v in ds.data_vars
             if ds[v].dtype.kind == 'c' and 'y' in ds[v].dims]
    if len(set(_pols)) != 1:
        raise ValueError(f"fit1d_network() takes ONE polarisation, this stack "
                         f"carries {sorted(set(_pols))}.")
    pol = sorted(set(_pols))[0]
    # THE INPUT CHUNKS STATE THE SIZE. arcs() takes the same number the
    # same way: a caller who wants the work blocked differently rechunks
    # the stack, and a second knob saying the same thing could only
    # contradict it.
    budget_mb = get_dask_chunk_size_mb()

    # THE CLUSTER STATES THE SHAPE, as the per-burst path reads it: the
    # declared cores first, the process's own count only without them
    from .utils_dask import cluster_cores
    _slots, _cores = cluster_cores()
    # THE SCAN AND THE ATTACH ARE EACH ONE SWEEP of a burst, one step at a time
    # in one process (`utils_sweep`, the tile reader): the kernel of a step
    # takes ALL the cores, whatever the workers
    _threads = max(1, _cores)

    # EARLIEST BURST FIRST, so the later one wins the seam it shares: the one
    # acquisition order of every burst merge, as to_dataset() lays the bursts
    _keys = BatchCore._acquisition_order(self, 'fit1d_network')
    _dss = [self[k] for k in _keys]
    _fit1d_check_dates({k: ds['date'].values for k, ds in zip(_keys, _dss)})

    # EVERY CHUNK ANSWERS TO ITS OWN BURST'S GEOMETRY. Averaging the
    # wavelength, the elevation phase and the baseline across bursts
    # describes no acquisition that ever happened: each is recorded per
    # burst and is exactly known, so a chunk is fitted with the numbers its
    # own burst carries. The network is the one stage that spans bursts,
    # and it takes the EARLIEST burst's frame -- a real geometry rather
    # than a mean of several -- which is also the burst the datum rests on.
    def _scalar(v):
        a = np.asarray(v, dtype=float).ravel()
        return float(a[0]) if a.size == 1 else float(np.mean(a))
    _ep = Batch._elevation_phase_approximate(self) if ep is None else ep

    def _frame(key, ds):
        lam_ = _scalar(ds['radar_wavelength'].values)
        bp_ = (np.asarray(ds[baseline].values, float).ravel()
               if baseline and baseline in ds.data_vars else None)
        yv_ = np.asarray(ds['y'].values, dtype=float)
        xv_ = np.asarray(ds['x'].values, dtype=float)
        return dict(
            burst=str(key), date_values=np.asarray(ds.coords['date'].values),
            spacing=(abs(float(yv_[1] - yv_[0])) if yv_.size > 1 else 1.0,
                     abs(float(xv_[1] - xv_[0])) if xv_.size > 1 else 1.0),
            bperp=bp_,
            geometry=(lam_, (4.0 * np.pi / lam_) / _ep[key]))

    # THE SCENE LATTICE. The bursts are geocoded on one ground grid, so a
    # node's place in the scene is its place in its own burst plus a whole
    # number of pixels -- no resampling, and nothing to interpolate.
    yv0 = np.asarray(_dss[0]['y'].values, dtype=float)
    xv0 = np.asarray(_dss[0]['x'].values, dtype=float)
    dy = float(yv0[1] - yv0[0]) if yv0.size > 1 else 1.0
    dx = float(xv0[1] - xv0[0]) if xv0.size > 1 else 1.0
    spacing = (abs(dy), abs(dx))
    # METRES IN, PIXELS INSIDE. `window` and `cell` are ground distances,
    # so the same call means the same neighbourhood on any posting. They
    # are divided by the scene's spacing ONCE, here, and everything below
    # -- halos, lattices, the dask tasks -- sees pixels only. The pixel
    # validators run after the division, on the counts they were written
    # for.
    wy, wx, pey, pex = utils_xarray.window_meters_to_pixels(window, spacing)
    cell = utils_xarray.meters_to_pixels(cell, spacing, minimum=1,
                                         name='cell')
    wy, wx, pey, pex = _1d_windows((wy, wx, pey, pex))
    _1d_check_window_cell(wy, wx, cell, 'fit1d_network', spacing=spacing)
    _y0s = [float(np.asarray(d['y'].values, dtype=float)[0]) for d in _dss]
    _x0s = [float(np.asarray(d['x'].values, dtype=float)[0]) for d in _dss]
    y_org = max(_y0s) if dy < 0 else min(_y0s)
    x_org = max(_x0s) if dx < 0 else min(_x0s)

    # the cascade gates a DS candidate on how many in-window arcs it
    # holds, which is the same count the rest of the solve answers to
    _ma_ds = _1d_consensus(consensus)
    _common = dict(
        window=(wy, wx, pey, pex), threshold=float(threshold),
        min_agreeing=int(_ma_ds),
        cell=tuple(cell), budget=budget_mb,
        level=int(level), max_dh=float(max_dh), max_dv=float(max_dv),
        step_dh=float(step_dh), step_dv=float(step_dv),
        max_seasonal=float(max_seasonal),
        consensus=int(_ma_ds),
        err_dh=float(err_dh), err_dv=float(err_dv),
        iterations=int(iterations), debug=bool(debug), tag=str(tag))
    _kw_of = {k: dict(_common, **_frame(k, ds))
              for k, ds in zip(_keys, _dss)}
    # THE UNIT OF THE HEIGHTS. The network spans the bursts and answers to the
    # earliest one's ele2phase, so its heights are radians per unit of THAT;
    # every other burst fits and reports in its own. `height_unit` takes a
    # height of the network into the burst's: the least-squares scale of the
    # two factors over the dates (a sub-swath's factor is a scale of its
    # neighbour's: 0.81 and 0.68 of IW1's at IW2 and IW3). It is 1 for the
    # earliest burst: one burst, and each burst of union=False, are unchanged.
    _e = [None if _kw_of[k]['bperp'] is None
          else _kw_of[k]['bperp'] / _kw_of[k]['geometry'][1] for k in _keys]
    for k, e in zip(_keys, _e):
        _kw_of[k]['height_unit'] = (
            1.0 if e is None or _e[0] is None or e is _e[0] or not e @ _e[0] > 0
            else float(e @ _e[0] / (e @ e)))
    # the network spans the bursts; it answers to the earliest one's
    _kw_net = _kw_of[_keys[0]]
    date_values = _kw_net['date_values']
    bp = _kw_net['bperp']
    return dict(pol=pol, keys=_keys, dss=_dss, kw_of=_kw_of, kw_net=_kw_net,
                cores=_cores, threads=_threads,
                tag=str(tag), cell=tuple(cell),
                window=(wy, wx, pey, pex), origin=(y_org, x_org),
                step=(dy, dx), date_values=date_values, bperp=bp,
                budget=budget_mb)


def _fit1d_scan(self, threshold, window, cell, baseline, level,
                max_dh, max_dv, step_dh, step_dv, max_seasonal,
                consensus, err_dh, err_dv, iterations, debug,
                after=None, tag='', ep=None):
    """PASS 1: every burst swept on the scene lattice, each input chunk read ONCE.

    The first half of fit1d_network()'s driver: the graph that sweeps each
    burst's chunks through the tile reader (`utils_sweep`: one step per chunk,
    in sweep order, each taking the state of the one before), scans each
    step's sub tiles for the DS rank raster and the PS-candidate winner grid
    (`_fit1d_scan_step`), and names where each winner grid sits on ONE scene
    lattice. `_fit1d_union` goes on to the PS test, the network and the attach.

    Returns the setup's dict (`_fit1d_setup`) and: `grid` (per key: rows,
    cols, the array, the dataset), `blocks` (one entry per chunk of the
    input's own grid, the model's blocks: (key, rows, columns, row index,
    column index)), `sources` (per key: the scan's `_TileSource`), `rank`
    ((key, chunk of the sweep) -> the key of the step's rank pieces), `wins`
    (the keys of the steps' winner grids, the bursts in order), `last` (the
    last step's state), `token`, `layer` and `name` (the call's graph layer,
    which `_fit1d_union` completes) and `gates` (its dependencies).
    """
    import operator
    import numpy as np
    from dask._task_spec import Task, TaskRef
    from dask.base import tokenize
    _su = _fit1d_setup(self, threshold, window, cell, baseline, level,
                            max_dh, max_dv, step_dh, step_dv, max_seasonal,
                            consensus, err_dh, err_dv, iterations, debug,
                            tag=tag, ep=ep)
    pol, _keys, _dss = _su['pol'], _su['keys'], _su['dss']
    _kw_of = _su['kw_of']
    _cores, _threads = _su['cores'], _su['threads']
    # the PIXEL cell, converted from metres in _fit1d_setup: the block
    # lattice below is scene-pixel arithmetic
    cell = _su['cell']
    wy, wx, _pey, _pex = _su['window']
    y_org, x_org = _su['origin']
    dy, dx = _su['step']

    # ---- PASS 1: the cascade scan, ONE SWEEP over each burst's own chunks ----
    # One step per input chunk, in sweep order, each taking the state of the
    # one before: one step runs at a time, in one process, on all the cores. A
    # step asks the cluster for its chunk ONCE, whole, and scans the pixels
    # whose windows became complete with it.
    #
    # THE REACH IS HALF A DS WINDOW: `_cascade_pass1` counts a pixel from the
    # pixels within half a window of it, in both directions, and reads the
    # rank and the winners of the tile only. The tiles are cut on the PS
    # lattice (`_1d_ps_lattice(cell)`) of the SCENE, so no winner cell is cut
    # and a tile's winner grid is placed by exact integer arithmetic: the
    # scan names the first cell as ceil(scene_origin / lattice), and the merge
    # in _fit1d_select_ps places the grid by THIS cell index.
    _pl = _1d_ps_lattice(cell)
    _reach = (wy // 2, wx // 2)
    _bursts = []
    for key, ds in zip(_keys, _dss):
        da_xr = ds[pol]
        if da_xr.dims[0] != 'date':
            da_xr = da_xr.transpose('date', ...)
        # NOT RECHUNKED HERE: the sweep reads the input's own chunks, each
        # once, and the caller's chunking is the caller's to state
        dsk = da_xr.data
        yv = np.asarray(ds['y'].values, dtype=float)
        xv = np.asarray(ds['x'].values, dtype=float)
        boy = int(round((float(yv[0]) - y_org) / dy)) if yv.size else 0
        box = int(round((float(xv[0]) - x_org) / dx)) if xv.size else 0
        _bursts.append((key, ds, da_xr, dsk, boy, box))
    # THE SCENES OF A union=False CALL RUN ONE AFTER ANOTHER, but a scene does
    # not depend on the ones before it: its first step waits for their tasks
    # (`after`) while the cluster has them to run, so a compute of one scene
    # runs that scene only (`_TileSource.after`). Without a cluster nothing can
    # be asked: there it depends on the last task of the scene before.
    try:
        from distributed import get_client
        get_client()
        _cluster = True
    except (ImportError, ValueError):
        _cluster = False
    _after = tuple(d.key for d in after or ())
    _gates = [] if _cluster else list(after or ())[-1:]
    _tok = tokenize([(d.name, d.chunks, _by, _bx) for _k, _ds, _a, d, _by, _bx in _bursts], [_kw_of[k] for k in _keys],
                    _threads, _cores, _su['budget'], _after, len(_gates))
    _name = f'fit1d_network-{_tok}'
    _limit = _tile_limit(_threads, _su['budget'])
    _layer, _wins, _rank, _sources = {}, [], {}, {}
    _state = None
    for _b, (key, ds, da_xr, dsk, boy, box) in enumerate(_bursts):
        _src = _TileSource([dsk], _reach, _pl, (boy, box), _threads, _kw_of[key], f'{_tok}-scan-{_b}', name='fit1d_network',
                           limit=_limit, label='the scan', after=_after if _state is None and not _gates else ())
        _sources[key] = _src
        # a burst's first step waits for the last state of the burst before:
        # the sweeps run one after another
        _ks = f'{_name}-scan-{_b}-source'
        _layer[_ks] = Task(_ks, keep_after, _src, *([TaskRef(g.key) for g in _gates] if _state is None else [_state]))
        _state = None
        for _t in range(_src.grid[0] * _src.grid[1]):
            # four keys per step: the step (rank pieces, winner grids, state)
            # and each of the three, so the PS test depends on the winners
            # alone and a block's attach on the rank pieces it pastes
            _kt = f'{_name}-scan-{_b}-{_t}'
            _layer[_kt] = Task(_kt, _fit1d_scan_step, TaskRef(_ks), _t, _state, _fit1d_scan_for_dask)
            for _n, _what in enumerate(('rank', 'wins', 'state')):
                _layer[f'{_kt}-{_what}'] = Task(f'{_kt}-{_what}', operator.getitem, TaskRef(_kt), _n)
            _state = TaskRef(f'{_kt}-state')
            _rank[key, _src.chunk(_t)] = f'{_kt}-rank'
            _wins.append(f'{_kt}-wins')

    _blocks = []
    _grid = {}
    for key, ds, da_xr, dsk, boy, box in _bursts:
        _cy, _cx = dsk.chunks[1], dsk.chunks[2]
        _grid[key] = (len(_cy), len(_cx), da_xr, ds)
        for _i in range(len(_cy)):
            for _j in range(len(_cx)):
                _blocks.append((key, int(_cy[_i]), int(_cx[_j]), _i, _j))

    return dict(_su, grid=_grid, blocks=_blocks, sources=_sources, rank=_rank, wins=_wins, last=_state,
                token=_tok, layer=_layer, name=_name, gates=_gates)


def _fit1d_union(self, threshold, window, cell, baseline, level,
                 max_dh, max_dv, step_dh, step_dv, max_seasonal,
                 consensus, err_dh, err_dv, iterations, debug,
                 after=None, tag='', ep=None, union=False):
    """One network over the union of the bursts, returned on the burst grid.

    A node's partners are whatever lies inside the window, and a burst edge
    is not a fact about the ground: solved per burst, a node near the seam
    reaches only half its neighbourhood and the two bursts answer the same
    question from different networks. Merged, the network crosses the seam.

    ONLY THE NODES ARE MERGED, NEVER THE RASTERS. Each block is scanned
    where it is stored and yields a node table -- some thousands of phasor
    columns -- and those tables are all the shared solve ever sees. Merging
    the stacks instead, into one array over the scene, makes every block as
    wide as the scene: the chunking the caller asked for stops applying,
    and the host pays tens of gigabytes to carry a network that weighs
    megabytes.

    Only the SOLVE is unioned. The model comes back on each burst's own
    grid, carrying only that burst's pixels, so nothing downstream sees a
    different geometry than it handed in.

    THE INPUT IS READ TWICE, each chunk once per pass (`utils_sweep`, the tile
    reader): the scan (`_fit1d_scan`) and the attach are each one sweep of a
    burst, a chain of step tasks that run one at a time on all the cores; the
    bursts' sweeps run one after another. `after` is the list a
    `union=False` call hands to each of its scenes: the tasks of the scenes
    before it, which this scene waits for without depending on them, and to
    which it adds its own.
    """
    import numpy as np
    import xarray as xr
    import dask as _dask
    import dask.array as da
    from dask._task_spec import Task, TaskRef
    from dask.delayed import Delayed
    from dask.highlevelgraph import HighLevelGraph
    from .Batch import Batch
    if union:
        from .utils_dask import union_check
        # the grid's own chunks: DataArray.chunksizes reads its coordinates too and raises on a per-date dask
        # coordinate of other chunks; one date chunk of many dates warns once
        any(union_check(_ds[_v].variable.chunksizes.get('date', ()), 'fit1d_network')
            for _ds in self.values() for _v in _ds.data_vars
            if _ds[_v].dtype.kind == 'c' and 'y' in _ds[_v].dims and 'date' in _ds[_v].dims)
    _s = _fit1d_scan(self, threshold, window, cell, baseline, level,
                          max_dh, max_dv, step_dh, step_dv, max_seasonal,
                          consensus, err_dh, err_dv, iterations, debug,
                          after=after, tag=tag, ep=ep)
    _keys, _grid, _blocks = _s['keys'], _s['grid'], _s['blocks']
    _kw_of, _kw_net = _s['kw_of'], _s['kw_net']
    _cores = _s['cores']
    # ---- LEVEL 1: the PS test over the WHOLE scene's candidates ------
    # The winner grids are merged onto one cell lattice and tested
    # together. A chunk here is a fraction of the PS extent wide, so a
    # chunk-local test asks each candidate about partners that mostly do
    # not exist in its chunk; on the merged grid it is asked about all of
    # them. The grid is the raster one pyramid level up, so the scene's
    # whole candidate set is megabytes and this is one in-memory task.
    _layer, _name = _s['layer'], _s['name']
    _kn = f'{_name}-network'
    _layer[_kn] = Task(_kn, _fit1d_level1_of_steps, _fit1d_level1_for_dask, _kw_net, _cores, _s['last'],
                       *[TaskRef(k) for k in _s['wins']])

    # ---- PASS 2: the shared network written onto each burst's grid ----
    # THE SECOND SWEEP of each burst, with no reach and no lattice: a step's
    # region is its input chunk, read once and whole, and its rank raster is
    # pasted from the scan steps whose regions touch the chunk. One step runs
    # at a time, on all the cores: attachment is the fitting-heavy stage.
    # Per step four keys: the step (planes, node table, state) and each of
    # the three, taken with the burst's source as a second input
    # (`_fit1d_part`): a step keeps its key whatever a compute keeps of its
    # results.
    _planes, _nodes, _steps = {}, {}, []
    _state = None
    for _b, key in enumerate(_keys):
        _scan = _s['sources'][key]
        # THE CALLER'S LEVEL, CAPPED AT ONE. This stage IS level 1. Capping
        # instead of hardcoding keeps `level=0` meaning what it documents: the
        # PS network alone, every other pixel NaN.
        _src = _TileSource(_scan.arrays, (0, 0), (1, 1), _scan.offset, _s['threads'],
                           dict(_kw_of[key], level=min(int(level), 1)), f"{_s['token']}-attach-{_b}", name='fit1d_network',
                           label='the attach')
        # a burst's first step waits for the network and for the last step of
        # the burst before
        _ks = f'{_name}-attach-{_b}-source'
        _layer[_ks] = Task(_ks, keep_after, _src, TaskRef(_kn), *([] if _state is None else [_state]))
        _state = None
        for _t in range(_src.grid[0] * _src.grid[1]):
            _c = _src.chunk(_t)
            _kt = f'{_name}-attach-{_b}-{_t}'
            # the first step counts the candidates of every chunk (its memory check)
            _of = _scan.covering(_src.box(_c)) if _t else [_scan.chunk(_i) for _i in range(_scan.grid[0] * _scan.grid[1])]
            _layer[_kt] = Task(_kt, _fit1d_attach_step, TaskRef(_ks), _t, _state, _fit1d_attach_for_dask, TaskRef(_kn),
                               *[TaskRef(_s['rank'][key, _r]) for _r in _of])
            for _n, _what in enumerate(('planes', 'nodes', 'state')):
                _layer[f'{_kt}-{_what}'] = Task(f'{_kt}-{_what}', _fit1d_part, TaskRef(_kt), _n, TaskRef(_ks))
            _state = TaskRef(f'{_kt}-state')
            _planes[key, _c[0], _c[1]] = f'{_kt}-planes'
            _nodes[key, _c[0], _c[1]] = f'{_kt}-nodes'
            _steps.append(_kt)
    # the tables of every block as one key, the blocks in order: they are how
    # the level's numbers reach its report
    _kj = f'{_name}-tables'
    _layer[_kj] = Task(_kj, _fit1d_tables, *[TaskRef(_nodes[key, _i, _j]) for (key, _ny, _nx, _i, _j) in _blocks])
    _graph = HighLevelGraph.from_collections(_name, _layer, dependencies=_s['gates'])
    _cells = {}
    _dly = {}
    for (key, _ny, _nx, _i, _j) in _blocks:
        _dly[(key, _i, _j)] = Delayed(_planes[key, _i, _j], _graph, layer=_name)
        _cells[(key, _i, _j)] = da.from_delayed(
            _dly[(key, _i, _j)], shape=(6, _ny, _nx), dtype=np.complex64)

    # THE LEVEL-1 REPORT, once every block of it has finished. At
    # level=1 nothing consumes the tables, so the report is hung off a
    # plane -- the only way to tell the graph to run it at all.
    _rep1 = _dask.delayed(_fit1d_level_report)(1, Delayed(_kj, _graph, layer=_name), bool(debug),
                                               str(tag))
    _kk0 = next(iter(_cells))
    _ny0, _nx0 = _cells[_kk0].shape[1], _cells[_kk0].shape[2]
    # THE DELAYED, NOT THE ARRAY: a dask array handed to delayed() is
    # finalized under new keys that carry a second copy of its whole
    # upstream graph, so every scan, the network and one attach ran
    # twice per compute
    _cells[_kk0] = da.from_delayed(
        _dask.delayed(keep_after)(_dly[_kk0], _rep1),
        shape=(6, _ny0, _nx0), dtype=np.complex64)
    # THE SCENES OF A union=False CALL RUN ONE AFTER ANOTHER: the next scene
    # waits for the tasks of this one that a compute holds, the network (it
    # waits for the whole scan) and every step of the attach; the last of
    # them is the scene's last task (`_fit1d_scan`: `after`)
    if after is not None:
        after += [Delayed(_k, _graph, layer=_name) for _k in [_kn] + _steps + [_state.key]]

    model_result = {}
    for key in _keys:
        _nr, _nc, da_xr, ds = _grid[key]
        both = da.concatenate(
            [da.concatenate([_cells[(key, i, j)] for j in range(_nc)],
                            axis=2) for i in range(_nr)], axis=1)
        model_result[key] = _fit1d_network_model(ds, da_xr, both)
    graph_check('_fit1d_union', model_result, self)
    return Batch(model_result)


def _warmup_numba_cache():
    """Compile numba kernels once in the main process so dask workers load from cache."""
    _1d_lap_solve(np.array([0, 1]), np.array([1, 2]), np.ones(2), 3,
                  np.ones((2, 2)))
    _cascade_row(np.zeros((2, 3), np.float32), 0, 1, 0, 1, 1, 1, 1, 0, 0,
                 np.int32(1), 0, 0, np.zeros((1, 1), np.uint8),
                 np.zeros((1, 3), np.int32), np.zeros((1, 3), np.int32),
                 np.zeros((1, 3), np.int32), np.zeros((1, 3), np.int32),
                 np.zeros((1, 1), np.int32), np.zeros((1, 1), np.int32),
                 np.zeros((1, 1), np.int32), np.zeros((1, 1), np.int32),
                 np.zeros(3, np.float32), np.zeros(3, np.int32))


_warmup_numba_cache()


# fit1d's per-block screen: the share of a block's pixels, ranked by raw
# resultant, whose fit residuals define the block's common phase per date
# (never fewer than one). A per-date constant is a mild correction that only
# has to be LOCAL; it is not an elevation slope, so a dask block is a fine
# unit for it and no window in metres is needed.
_FIT1D_SCREEN_TOP = 0.01


# ---------------------------------------------------------------------------
# fit1d family: the algorithm of Batch.fit1d, BatchComplex.fit1d and
# BatchComplex.fit1d_network on plain arrays (the methods keep the batch part)
# ---------------------------------------------------------------------------

def pair_time_origin(ref_days, rep_days):
    """Median acquisition day of a pair set, and the pair epochs in years from it: the time of the rate.

    ref_days, rep_days: float64[n] acquisition days of each pair's reference and
    repeat. Returns (t0_day, t_ref, t_rep). The master is not recoverable from
    differences, so the median acquisition is the origin of the rate column
    (t_rep - t_ref, which no origin changes). The annual columns do not use it:
    they run on calendar_years().
    """
    t0_day = float(np.median(np.unique(np.concatenate([ref_days, rep_days]))))
    t_ref = (ref_days - t0_day) / 365.25
    t_rep = (rep_days - t0_day) / 365.25
    return t0_day, t_ref, t_rep


def ele2phase(bp, lam, fac):
    """Height-to-phase factor per pair or date: bp / ((4 pi / lam) / fac).

    bp: perpendicular baseline; lam: radar wavelength; fac: R sin(incidence)
    from elevation_phase(), i.e. elevation_phase() = 4 pi / (lambda R sin(inc)).
    """
    return bp / ((4.0 * np.pi / lam) / fac)


def fit1d_pair_design(e2p, t_ref, t_rep, seasonal, cal_ref=None, cal_rep=None):
    """Design matrix of the pair model, float64[n, k].

    Columns: the rate (t_rep - t_ref), the height (-e2p) when e2p is not None,
    and the annual cos/sin differences when `seasonal` is true. The annual
    columns run on calendar years, cal_ref and cal_rep (calendar_years() of the
    pair days), so the fitted seasonal phase is the phase of the calendar year on
    every stack; None takes t_ref, t_rep, right only where those are calendar
    years. predict_pairs() builds the same columns.
    """
    dt = t_rep - t_ref
    a_ref = t_ref if cal_ref is None else cal_ref
    a_rep = t_rep if cal_rep is None else cal_rep
    cols = [dt]
    has_h = e2p is not None
    if has_h:
        cols.append(-e2p)
    if seasonal:
        cols.append(np.cos(2 * np.pi * a_rep) - np.cos(2 * np.pi * a_ref))
        cols.append(np.sin(2 * np.pi * a_rep) - np.sin(2 * np.pi * a_ref))
    return np.stack(cols, axis=1).astype(np.float64)


def fit1d_date_design(e2p, ref_days, rep_days, t0_day, seasonal):
    """Per-date design of the model, float64[n_dates, k], on the sorted distinct dates of the pairs (fit1d_pair_dates()).

    Columns as fit1d_pair_design()'s, per date: the rate time (days - t0_day) / 365.25, the height -ele2phase of the date, and
    the annual cos and sin on calendar years when `seasonal` is true; a pair's row of the pair design is the difference of its
    repeat and reference rows. The per-date ele2phase is the least-squares solution of the pairs' ele2phase on their dates
    (exact when the pair baselines are differences of per-date ones, as pairs() forms them); its level per group of dates is
    free and drops out of the fit, which centres every group.

    Examples
    --------
    >>> G = fit1d_date_design(np.array([1.0, 2.0]), np.array([0.0, 12.0]), np.array([12.0, 24.0]), 12.0, False)
    """
    ref_days = np.asarray(ref_days, np.float64)
    rep_days = np.asarray(rep_days, np.float64)
    days = np.unique(np.concatenate([ref_days, rep_days]))
    cols = [(days - float(t0_day)) / 365.25]
    if e2p is not None:
        D = fit1d_pair_incidence(fit1d_pair_dates(ref_days, rep_days))
        cols.append(-np.linalg.lstsq(D, np.asarray(e2p, np.float64), rcond=None)[0])
    if seasonal:
        cal = calendar_years(days)
        cols.append(np.cos(2 * np.pi * cal))
        cols.append(np.sin(2 * np.pi * cal))
    return np.stack(cols, axis=1).astype(np.float64)


def fit1d_precision(dates, G, has_h, fit_seasonal, meter2rad):
    """How well the estimator of fit1d() determines each parameter, decided once for all pixels: equal weights, every pair.

    Returns (s_v, s_h, vif, d_v, d_h): sigma of the velocity in mm/yr and of the height in m per radian of noise independent
    per PAIR (s_v, s_h; NaN height without one), the factor by which the annual inflates the rate's pair-noise error (1
    without an annual), and the same two sigmas per radian of noise independent per DATE (d_v, d_h), the noise every pair
    of a date shares (atmosphere). The estimator is linear in the pairs, theta = M y with M = (Gc' Gc)^-1 Gc' L+ D' (D the
    pair-date incidence, L+ the pseudo-inverse of its Laplacian, Gc the per-date design centred on each group of connected
    dates). Pair noise of sigma gives Var(theta) = sigma^2 M M'. Date noise e gives y = D e, so L+ D' y is e less its mean
    per group, which the centred Gc does not see: Var(theta) = sigma^2 (Gc' Gc)^-1. The two factors differ in both
    directions with the network, so neither stands for the other.

    Examples
    --------
    >>> s_v, s_h, vif, d_v, d_h = fit1d_precision(np.array([[0, 1], [1, 2], [0, 2]]), np.array([[0.0], [1.0], [2.0]]), False, False, 100.0)
    """
    dates = np.asarray(dates, np.int64)
    G = np.asarray(G, np.float64)
    D = fit1d_pair_incidence(dates)
    Lp, _ = _network_laplacian_inverse(D)
    # the groups of connected dates: the null space of the Laplacian is one constant per group
    parent = np.arange(G.shape[0])
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for a_, c_ in dates:
        ra, rc = find(a_), find(c_)
        if ra != rc:
            parent[max(ra, rc)] = min(ra, rc)
    roots = np.array([find(d) for d in range(G.shape[0])])

    def sigma(Gk):
        """(per pair, per date) sigma of each parameter per radian of noise"""
        Gc = Gk.copy()
        for r in np.unique(roots):
            m = roots == r
            Gc[m] -= Gc[m].mean(axis=0)
        try:
            M = np.linalg.solve(Gc.T @ Gc, Gc.T @ Lp @ D.T)
            N_inv = np.linalg.inv(Gc.T @ Gc)
        except np.linalg.LinAlgError:
            return np.full(Gk.shape[1], np.inf), np.full(Gk.shape[1], np.inf)
        return (np.sqrt(np.clip(np.einsum('ij,ij->i', M, M), 0, None)),
                np.sqrt(np.clip(np.diag(N_inv), 0, None)))

    sig, sig_d = sigma(G)
    s_v = float(sig[0]) / (meter2rad * 1e-3)
    s_h = (float(sig[1]) / meter2rad) if has_h else float('nan')
    d_v = float(sig_d[0]) / (meter2rad * 1e-3)
    d_h = (float(sig_d[1]) / meter2rad) if has_h else float('nan')
    # what the annual costs the rate: the same design without it
    vif = 1.0
    k0 = 2 if has_h else 1
    if fit_seasonal and G.shape[1] > k0:
        s0, _ = sigma(G[:, :k0])
        vif = float(sig[0]) / max(float(s0[0]), 1e-30)
    return s_v, s_h, vif, d_v, d_h


def fit1d_pair_dates(ref_days, rep_days):
    """The date index of every pair, int64[n_pairs, 2]: its reference and its repeat date among the sorted distinct dates.

    ref_days, rep_days: float64 day counts of the pairs (Batch.fit1d reads them from the ref and rep coordinates).

    Examples
    --------
    >>> dates = fit1d_pair_dates(np.array([0.0, 12.0]), np.array([12.0, 24.0]))
    """
    n = len(ref_days)
    _, inv = np.unique(np.concatenate([np.asarray(ref_days, np.float64), np.asarray(rep_days, np.float64)]),
                       return_inverse=True)
    return np.stack([inv[:n], inv[n:]], axis=1).astype(np.int64)


def fit1d_pair_incidence(dates):
    """The pair-date incidence D, float64[n_pairs, n_dates]: +1 at the repeat date and -1 at the reference date of a pair
    (the sign of the design's dt = t_rep - t_ref). dates: fit1d_pair_dates().

    Examples
    --------
    >>> D = fit1d_pair_incidence(fit1d_pair_dates(np.array([0.0, 12.0]), np.array([12.0, 24.0])))
    """
    n = dates.shape[0]
    D = np.zeros((n, int(dates.max()) + 1))
    rows = np.arange(n)
    D[rows, dates[:, 1]] += 1.0
    D[rows, dates[:, 0]] -= 1.0
    return D


def fit1d_closed_loops(dates):
    """(n_pairs, rank, n_dates) of the pair network: the pairs hold a closed loop when n_pairs exceeds the rank of the
    incidence (a tree, a network of dates - 1 pairs, holds none).

    Examples
    --------
    >>> n_pairs, rank, n_dates = fit1d_closed_loops(fit1d_pair_dates(np.array([0.0, 12.0]), np.array([12.0, 24.0])))
    """
    D = fit1d_pair_incidence(dates)
    return D.shape[0], int(np.linalg.matrix_rank(D)), D.shape[1]


def _network_laplacian_inverse(Du):
    """The pseudo-inverse of the Laplacian L = Du^T Du of the pairs Du (n_pairs, n_dates) and the rank of Du: x = L+ (Du^T y)
    is the per-date least-squares solution of y = Du x (the same residual for any date fixed, the minimum-norm solution
    included). The rank is taken from L, the cut of both is the matrix rank's, n_dates * eps of the largest value."""
    L = Du.T @ Du
    tol = L.shape[0] * np.finfo(np.float64).eps
    rank = int(np.linalg.matrix_rank(L, hermitian=True, rtol=tol))
    return np.linalg.pinv(L, hermitian=True, rtol=tol), rank


@_numba.njit(nogil=True, cache=True)
def _network_coherence_kernel(y, cols, U, ref, rep, Lp, out):
    """The network temporal coherence of the pixels cols of y (n_pairs, N), float64 inside, over tiles of _TILE pixels
    (the loops over a tile's pixels innermost): the pairs U (rows of y) with their reference and repeat date indices
    ref and rep (per row of y), Lp the pseudo-inverse of the network Laplacian (n_dates, n_dates). The residual is taken
    in date space: s = D^T y, x = Lp s, r = y - (x[rep] - x[ref]) on the pairs U, coherence = |sum exp(i r)| / |U|,
    written at out[cols]."""
    nU = U.shape[0]
    nd = Lp.shape[0]
    n = cols.shape[0]
    T = _TILE
    yv = np.zeros((nU, T))
    s = np.zeros((nd, T))
    x = np.zeros((nd, T))
    C = np.zeros(T)
    S = np.zeros(T)
    for t0 in range(0, n, T):
        m = min(T, n - t0)
        for k in range(nU):
            p = U[k]
            for t in range(m):
                yv[k, t] = y[p, cols[t0 + t]]
        for i in range(nd):
            for t in range(m):
                s[i, t] = 0.0
                x[i, t] = 0.0
        for k in range(nU):
            a = rep[U[k]]
            b = ref[U[k]]
            for t in range(m):
                s[a, t] += yv[k, t]
                s[b, t] -= yv[k, t]
        for i in range(nd):
            for j in range(nd):
                l = Lp[i, j]
                if l != 0.0:
                    for t in range(m):
                        x[i, t] += l * s[j, t]
        for t in range(m):
            C[t] = 0.0
            S[t] = 0.0
        for k in range(nU):
            a = rep[U[k]]
            b = ref[U[k]]
            for t in range(m):
                r = yv[k, t] - (x[a, t] - x[b, t])
                C[t] += np.cos(r)
                S[t] += np.sin(r)
        for t in range(m):
            out[cols[t0 + t]] = np.hypot(C[t], S[t]) / nU


@_numba.njit(nogil=True, cache=True)
def _network_coherence_own(y, use, cols, ref, rep, n_d, bw, out):
    """The network temporal coherence of the pixels cols of y (n_pairs, N), each on its own pairs use (n_pairs, N), float64
    inside: the per-date least-squares series of the pairs (_fit1d_dates_solve(), the first date of every group at 0, bw
    the largest date span of a pair), then |sum exp(i r)| / |U| of the residual r of the pairs, written at out[cols]. 1 where
    the pairs close no loop (as many pairs as dates less groups); a pixel without a pair is not written."""
    n_p = y.shape[0]
    yv = np.zeros(n_p)
    wv = np.zeros(n_p)
    B = np.zeros((n_d, bw + 1))
    b = np.zeros(n_d)
    x = np.zeros(n_d)
    parent = np.zeros(n_d, np.int64)
    used = np.zeros(n_d, np.bool_)
    pin = np.zeros(n_d, np.bool_)
    root = np.zeros(n_d, np.int64)
    for c in cols:
        nU = 0
        for p in range(n_p):
            yv[p] = y[p, c]
            wv[p] = 0.0
            if use[p, c]:
                wv[p] = 1.0
                nU += 1
        ng = _fit1d_groups(wv, ref, rep, n_p, n_d, np.int64(0), parent, used, pin, root)
        if ng < 0:
            continue
        if nU == used.sum() - ng:
            out[c] = 1.0
            continue
        if not _fit1d_dates_solve(yv, wv, ref, rep, n_p, n_d, bw, pin, B, b, x):
            continue
        C = 0.0
        S = 0.0
        for p in range(n_p):
            if wv[p] > 0.0:
                r = yv[p] - (x[rep[p]] - x[ref[p]])
                C += np.cos(r)
                S += np.sin(r)
        out[c] = np.hypot(C, S) / nU


def fit1d_network_coherence(y, use, D):
    """The network temporal coherence of the pairs per pixel (MintPy's temporalCoherence, Pepe and Lanari 2006).

    For the pairs U a pixel uses (use True; every pair when use is None) the residual r = y_U - D_U x of the unweighted
    least-squares per-date solution x, and coherence = |sum_U exp(i r)| / |U|. It is 1 where U holds no closed loop (its
    pair count equals the rank of D_U: r is zero). The residual is taken in date space, x = L+ (D_U^T y) with L = D_U^T D_U
    the Laplacian of the network (n_dates x n_dates), not as a projector over the pairs. Float64 inside. The pixels that use
    every pair share one Laplacian inverse and are taken in tiles (about n_dates^2 plus a few n_pairs operations a pixel). A
    pixel with its own set U solves its banded Laplacian (the band: the largest date span of a pair, in dates), one solve of
    the kind the fit makes in each of its iterations; the residual is that of any other least-squares solution.

    Parameters
    ----------
    y : np.ndarray
        (n_pairs, N) float32 unwrapped phase, finite on the pairs used.
    use : np.ndarray or None
        (n_pairs, N) bool, the pairs each pixel uses, or None for all.
    D : np.ndarray
        (n_pairs, n_dates) pair-date incidence, fit1d_pair_incidence().

    Returns
    -------
    np.ndarray
        float64 (N,).

    Examples
    --------
    >>> coh = fit1d_network_coherence(np.zeros((3, 2), np.float32), None, np.array([[-1., 1., 0.], [0., -1., 1.], [-1., 0., 1.]]))
    """
    n_p, N = y.shape
    coh = np.full(N, np.nan)
    rep = np.argmax(D, axis=1).astype(np.int64)
    ref = np.argmin(D, axis=1).astype(np.int64)
    if use is None:
        full = np.ones(N, bool)
    else:
        full = use.all(axis=0)
    if full.any():
        cols = np.flatnonzero(full).astype(np.int64)
        Lp, rank = _network_laplacian_inverse(D)
        if rank == n_p:
            coh[cols] = 1.0
        else:
            _network_coherence_kernel(y, cols, np.arange(n_p, dtype=np.int64), ref, rep, Lp, coh)
    if not full.all():
        _network_coherence_own(y, use, np.flatnonzero(~full).astype(np.int64), ref, rep, D.shape[1],
                               int(np.abs(rep - ref).max()), coh)
    return coh


def fit1d_pairs_planes(b, A, G, wb, has_h, fit_seasonal, max_dh, max_seasonal, meter2rad, threshold, dates):
    """One block of unwrapped pairs fitted per pixel: float32 planes stacked as complex64.

    b: (pair, y, x) unwrapped phase (float32 inside), the phase of the fit and of the coherence: one array, or the list of
    its pair blocks as dask hands them (blockwise(concatenate=False)), which are never joined;
    A: the pair design; G: the per-date design (fit1d_date_design()); wb: per-pair weight in the same form, or None;
    dates: the pairs' date indices, fit1d_pair_dates(). Returns (5, y, x) complex64: velocity, height, seasonal, coherence,
    rmse; the estimator is fit1d_pairs().

    coherence is the NETWORK temporal coherence of the pairs a pixel uses (fit1d_network_coherence()), not a function
    of the fitted model's residual: it does not depend on the temporal shape of the motion. rmse is the reported
    model's residual. max_dh GATES THE PRIOR, NOT THE ANSWER: it sets the shrinkage prior on the
    DEM-error column (sigma_dh = max_dh/3), and a height solving beyond it is NaN.
    max_seasonal=0 leaves the annual out of the design. threshold gates the coherence:
    a pixel below it is refused like one beyond a bound. A pixel refused
    by a bound or the threshold keeps its coherence and rmse; only velocity,
    height and seasonal are NaN. A pixel with no more weighted pairs than
    parameters is NaN in all five planes. A pixel the cycle check of fit1d_pairs() leaves with no more kept pairs than
    parameters keeps its coherence; its velocity, height, seasonal and rmse are NaN.
    """
    from .utils_dask import get_dask_chunk_size_mb
    blocks = _blocks_of(b)
    wblocks = None if wb is None else _blocks_of(wb)
    n_p = sum(x.shape[0] for x in blocks)
    _mh = float(max_dh)
    _ms = float(max_seasonal)
    _dh_prior = meter2rad * _mh / 3.0 if has_h else None
    shp = blocks[0].shape[1:]
    npix = int(np.prod(shp))
    k = A.shape[1]
    D = fit1d_pair_incidence(dates)
    th = np.empty((k, npix))
    rms = np.empty(npix)
    gam = np.full(npix, np.nan)
    # the pixels go in batches of a quarter of the chunk size (4 bytes per pair and pixel, float32), each with all its
    # pairs, taken from the pair blocks where they lie (`_block_series`): the task holds its input and the arrays of a
    # batch, no joined copy of the block. A pixel's values do not depend on its batch (the estimator and the coherence
    # work per pixel)
    step = max(1, int(get_dask_chunk_size_mb() * 2**20 // 4 // (max(n_p, 1) * 4)))
    for j0 in range(0, npix, step):
        sl = slice(j0, min(j0 + step, npix))
        y2 = _block_series(blocks, sl, dtype=np.float32)
        g = None if wblocks is None else _block_series(wblocks, sl)
        th[:, sl], rms[sl] = fit1d_pairs(y2, A, dates, G, weight=g, dh_prior=_dh_prior,
                                        dh_col=(1 if has_h else None))
        # the network coherence on every pixel with a fit to attempt, as fit1d_pairs() counts them: every pair finite and
        # more pairs of positive base weight w0 = min(g, 0.999)^2 than parameters. A pixel the cycle check left with no more
        # kept pairs than parameters keeps it (its velocity, height, seasonal and rmse are NaN); a pixel without a fit to
        # attempt is NaN in every plane. The pairs a pixel uses are those of positive w0, as in the fit
        use = None
        if g is None:
            n_use = np.full(y2.shape[1], y2.shape[0])
        else:
            g2 = np.minimum(g.astype(np.float64), 0.999)
            pos = np.isfinite(g2) & (g2 > 0.0)
            pos[pos] = g2[pos] * g2[pos] > 0.0
            n_use = pos.sum(axis=0)
        solved = np.flatnonzero(np.isfinite(y2).all(axis=0) & (n_use > k))
        if g is not None:
            use = pos[:, solved]
        if solved.size:
            gam[j0 + solved] = fit1d_network_coherence(y2[:, solved], use, D)
    nanp = np.full(shp, np.nan, np.float32)
    vel = th[0].reshape(shp).astype(np.float32)
    hgt = th[1].reshape(shp).astype(np.float32) if has_h else nanp
    if fit_seasonal:
        j = 2 if has_h else 1
        sea = (th[j].reshape(shp)
               + 1j * th[j + 1].reshape(shp)).astype(np.complex64)
    else:
        # zero, not NaN: the model holds no annual, and that is a
        # value rather than an absence -- the same convention fit1d_network
        # uses at max_seasonal=0
        sea = np.zeros(shp, np.complex64)
    rms = rms.reshape(shp).astype(np.float32)
    gam = gam.reshape(shp).astype(np.float32)
    # THE BOUNDS ARE THE GUARANTEE, not a hint: outside them the
    # pixel is NaN, never clipped to the edge and reported as if it
    # had solved there. coherence and rmse are kept -- they say how
    # the refused fit behaved, which is what a caller needs to see.
    bad = ~np.isfinite(vel)
    bad |= gam < threshold
    if has_h:
        bad |= np.abs(hgt) > _mh * meter2rad
    if fit_seasonal:
        bad |= np.abs(sea) > _ms * meter2rad * 1e-3
    vel = np.where(bad, np.nan, vel).astype(np.float32)
    hgt = np.where(bad, np.nan, hgt).astype(np.float32)
    sea = np.where(bad, np.nan + 0j, sea).astype(np.complex64)
    return np.stack([vel.astype(np.complex64),
                     hgt.astype(np.complex64),
                     sea,
                     gam.astype(np.complex64),
                     rms.astype(np.complex64)], axis=0)


def date_baseline(values, n_dates):
    """Per-date perpendicular baseline as float64; a multi-dimensional value is
    reduced by nanmean over its non-date axes."""
    bp = np.asarray(values, dtype=float)
    if bp.ndim > 1:
        bp = np.nanmean(bp.reshape(n_dates, -1), axis=1)
    return bp


def master_time_origin(dates_days, bp):
    """Time origin at the master date: smallest |B_perp| (else the first date).

    dates_days: float64[n] acquisition days; bp: per-date baseline or None.
    Returns (tyr, master_index): the epochs in years from the master, and its index.
    """
    _b = bp if (bp is not None and bp.shape == dates_days.shape) \
        else np.zeros_like(dates_days)
    _master = int(np.argmin(np.abs(_b)))
    tyr = (dates_days - dates_days[_master]) / 365.25
    return tyr, _master


def _blocks_of(block):
    """The date (or pair) blocks of one spatial block as a list of (dates, y, x) arrays: dask hands the list of a
    blockwise(concatenate=False), a direct caller may hand one array.

    >>> [b.shape for b in _blocks_of([np.zeros((2, 3, 4)), np.zeros((1, 3, 4))])], len(_blocks_of(np.zeros((3, 3, 4))))
    ([(2, 3, 4), (1, 3, 4)], 1)
    """
    if isinstance(block, (list, tuple)):
        return [np.asarray(b) for b in block]
    return [np.asarray(block)]


def _block_series(blocks, cols, order='C', dtype=None, rows=False):
    """The series (dates, pixels) of the pixels `cols` of one spatial block held as its date blocks.

    blocks: [(dates, y, x)], the date (or pair) blocks in their order (`_blocks_of`); cols: a slice or an index array
    of the block's pixels in row-major order. Each block is read where it lies and only the picked pixels are copied,
    so a task that works in pixel batches holds its input and one batch, never a joined copy of the block; a range of
    one C-contiguous block of the asked type is a view, no copy at all. `order` is the memory order of a copy and
    `dtype` its type (the blocks' own when None). rows=True lays a range that is not the whole block out as the same
    range of a joined block lies: each date's row apart in memory (one spare element after it), so numpy runs its
    loops row by row, as it does on that view.

    >>> blocks = [np.arange(12.).reshape(2, 2, 3), np.arange(12., 18.).reshape(1, 2, 3)]
    >>> _block_series(blocks, slice(1, 3)).tolist(), _block_series(blocks, np.array([5, 0]), order='F').tolist()
    ([[1.0, 2.0], [7.0, 8.0], [13.0, 14.0]], [[5.0, 0.0], [11.0, 6.0], [17.0, 12.0]])
    >>> _block_series(blocks, slice(1, 3), rows=True).strides, _block_series(blocks[:1], slice(1, 3)).base is not None
    ((24, 8), True)
    >>> view = [np.arange(40.).reshape(2, 4, 5)[:, 1:3, 1:4]]
    >>> _block_series(view, slice(2, 5)).tolist(), _block_series(view, np.array([5, 0])).tolist()
    ([[8.0, 11.0, 12.0], [28.0, 31.0, 32.0]], [[13.0, 6.0], [33.0, 26.0]])
    """
    nx = blocks[0].shape[2]
    npix = blocks[0].shape[1] * nx
    dtype = blocks[0].dtype if dtype is None else np.dtype(dtype)
    if isinstance(cols, slice):
        m = len(range(*cols.indices(npix)))
        if len(blocks) == 1 and order == 'C' and blocks[0].flags.c_contiguous and blocks[0].dtype == dtype:
            return blocks[0].reshape(blocks[0].shape[0], -1)[:, cols]
    else:
        m = len(cols)
    n = sum(b.shape[0] for b in blocks)
    if rows and m < npix:
        out = np.empty((n, m + 1), dtype)[:, :m]
    else:
        out = np.empty((n, m), dtype, order=order)
    # a strided block (a view of a larger array) is not reshaped, that would copy it whole: a range takes its rows of
    # the block, a set of pixels is picked by row and column
    span = cols.indices(npix) if isinstance(cols, slice) else None
    iy = ix = None
    r = 0
    for b in blocks:
        k = b.shape[0]
        if b.flags.c_contiguous:
            out[r:r + k] = b.reshape(k, -1)[:, cols]
        elif span is not None and span[2] == 1:
            y0 = span[0] // nx
            out[r:r + k] = np.ascontiguousarray(b[:, y0:-(-span[1] // nx)]).reshape(k, -1)[:, span[0] - y0 * nx:span[1] - y0 * nx]
        else:
            if iy is None:
                iy, ix = np.divmod(np.arange(npix)[cols], nx)
            out[r:r + k] = b[:, iy, ix]
        r += k
    return out


def normalised_phasors(Z, cols, rot=None):
    """The normalised phasors of the pixels cols of Z (date, pixel), rotated by rot per date.

    A NaN on any date refuses the pixel, a zero date drops out of every sum and
    of n, and an all-zero series is NaN.
    """
    Zc = Z[:, cols]
    A = np.abs(Zc)
    ok = np.isfinite(A) & (A > 0)
    U = np.where(ok, Zc / np.where(ok, A, 1.0), 0)
    if rot is not None:
        U = (U * rot).astype(np.complex64)
    # an index set of pixels (Z[:, cols]) comes out F-contiguous;
    # _1d_arc_fit gets the C-contiguous array it always got
    return np.ascontiguousarray(U), A, ok


def fit1d_dates_block(block, ele2phase, tyr, meter2rad, max_dh, max_dv,
                      step_dh, step_dv, threshold, adaptive):
    """One spatial block of a complex (date, y, x) stack: per-pixel {velocity, height, coherence, rmse}.

    `block` is the (date, y, x) block as one array, or the list of its date
    blocks as dask hands them (blockwise(concatenate=False)); the date blocks
    are never joined. Returns (4, y, x) complex64. The optional block screen
    (`adaptive`) and the fit are as in BatchComplex.fit1d(); a pixel is NaN
    where its FITTED coherence (after its own rate and height) is below
    `threshold`, where it is beyond the bounds, or where it has no more
    non-zero dates than the fit has parameters (that fit is exact).
    """
    _h, _t, _m = ele2phase, tyr, meter2rad
    _mh, _mv, _sh, _sv = float(max_dh), float(max_dv), float(step_dh), float(step_dv)
    _thr, _adaptive = float(threshold), bool(adaptive)
    from .utils_dask import get_dask_chunk_size_mb
    blocks = _blocks_of(block)
    nd = sum(b.shape[0] for b in blocks)
    shape = blocks[0].shape[1:]
    npix = int(np.prod(shape))
    if npix == 0:
        e = np.empty(0, np.complex64).reshape(shape)
        return np.stack([e, e, e, e], axis=0)
    _budget = get_dask_chunk_size_mb()
    # the pixels go in batches of a quarter of the chunk size (8 bytes
    # per date and pixel, complex64), each value as from the whole
    # block (pixels are independent). A batch's series are taken from
    # the date blocks where they lie (`_block_series`, laid out as numpy
    # lays the same pick of a joined block: a range of pixels by rows,
    # a set of pixels by columns): the task holds its input and arrays
    # of a batch, none of the block's size
    _step = max(1, int(_budget * 2**20 // 4 // (nd * 8)))
    _batches = [slice(j, min(j + _step, npix))
                for j in range(0, npix, _step)]

    # resultant length of the normalised phasors, which a constant
    # scatterer phase leaves unchanged: it only ranks the block-screen
    # references, it is not a gate (a moving pixel's raw resultant drops
    # with its rate and height)
    _finite = np.empty(npix, dtype=bool)
    _nok = np.empty(npix, dtype=np.int64)
    _nz = np.empty(npix, dtype=np.int64)
    g0 = np.empty(npix)
    for _b in _batches:
        _U, _A, _ok = normalised_phasors(_block_series(blocks, _b, rows=True), slice(None))
        _finite[_b] = np.isfinite(_A).all(axis=0)
        _nz[_b] = _ok.sum(axis=0)
        _nok[_b] = np.maximum(_nz[_b], 1)
        g0[_b] = np.abs(_U.sum(axis=0)) / _nok[_b]
        del _U, _A, _ok
    _rot = None
    # block screen: fit the top share of the finite pixels by raw
    # resultant (so their own rate and DEM error stay out), average
    # their residual phasors per date and rotate every series by that
    # angle
    _k = max(int(round(_FIT1D_SCREEN_TOP * npix)), 1) if _adaptive else 0
    _ref = np.argsort(np.where(_finite, -g0, np.inf),
                      kind='stable')[:_k]
    _ref = _ref[_finite[_ref]]
    if len(_ref):
        _Ur = normalised_phasors(_block_series(blocks, _ref, order='F'), slice(None))[0]
        _, _hr, _vr = _1d_arc_fit(
            _Ur, _h, _t, _m, max_dh=_mh, max_dv=_mv, step_dh=_sh,
            step_dv=_sv, budget=_budget, max_seasonal=0.0)[:3]
        _fok = np.isfinite(_vr)
        if not _fok.any():
            _finite[:] = False
        else:
            _ph = np.outer(_t, _vr[_fok])
            if _h is not None:
                _ph = _ph + np.outer(_h, _hr[_fok])
            _R = _Ur[:, _fok] * np.exp(-1j * _ph)
            _S = _R.sum(axis=0)
            _R = _R * np.conj(_S / np.maximum(np.abs(_S), 1e-30))
            # a date no reference holds gets angle 0, so it is not
            # rotated
            _c = np.angle(_R.mean(axis=1))
            _rot = np.exp(-1j * _c)[:, None]
    npar = 2 + (0 if _h is None else 1)
    # candidates: more non-zero dates than parameters (at most npar
    # dates fit exactly, coherence 1 by construction)
    sel = np.nonzero(_finite & (_nz > npar))[0]
    vel = np.full(npix, np.nan, np.float64)
    hgt = np.full(npix, np.nan, np.float64)
    gam = np.full(npix, np.nan, np.float32)
    for _a in range(0, len(sel), _step):
        _cols = sel[_a:_a + _step]
        Us = normalised_phasors(_block_series(blocks, _cols, order='F'), slice(None), _rot)[0]
        # NaN beyond either bound; the zoom runs only where the lattice
        # coherence can still reach the threshold; the batching budget
        # is the dask chunk size
        g_, h_, v_ = _1d_arc_fit(
            Us, _h, _t, _m, max_dh=_mh, max_dv=_mv, step_dh=_sh,
            step_dv=_sv, budget=_budget, max_seasonal=0.0,
            threshold=_thr)[:3]
        # gate on the fitted coherence: below the threshold NaN in
        # every output
        _keep = np.isfinite(v_) & (g_ >= _thr)
        g_ = np.where(_keep, g_, np.nan)
        v_ = np.where(_keep, v_, np.nan)
        h_ = np.where(_keep, h_, np.nan)
        if _h is None:
            # no baseline: the height is 0 by model, not unassessed
            h_ = np.where(np.isfinite(v_), 0.0, np.nan)
        vel[_cols] = v_
        hgt[_cols] = h_
        gam[_cols] = g_
        del Us
    # publish the pair sign that displacement_los() converts: a
    # per-date series runs opposite to a pair, so the rate is
    # negated. The height keeps its sign; its per-date +h*e2p_d
    # differences to -h*e2p_p.
    vel = -vel
    # rmse = sqrt(-2 ln gamma * n/(n-p)): n non-zero dates (counted above:
    # a fitted pixel is finite on every date), p parameters spent
    infl = _nok / np.maximum(_nok - npar, 1)
    Rres = np.clip(gam.astype(np.float64), 1e-9, 1.0)
    rms = np.sqrt(np.maximum(-2.0 * np.log(Rres), 0.0) * infl)
    rms = np.where(np.isfinite(gam), rms, np.nan)
    # one complex64 array carries every plane
    return np.stack([vel.reshape(shape).astype(np.complex64),
                     hgt.reshape(shape).astype(np.complex64),
                     gam.reshape(shape).astype(np.complex64),
                     rms.reshape(shape).astype(np.complex64)],
                    axis=0)
