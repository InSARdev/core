"""Residual statistics of the batch classes: time in years, the RMSE of a model and its fused forms."""
import numpy as np


NANOSECONDS_PER_YEAR = np.float64(365.25 * 24 * 60 * 60 * 1e9)


def years_between(start, stop):
    """Time from start to stop in years, float32; both are int64 nanoseconds (arrays or one value)."""
    return ((stop.astype(np.float64) - start.astype(np.float64)) / NANOSECONDS_PER_YEAR).astype(np.float32)


def phase_error(obs, pred):
    """Angle of obs against the model pred: angle(obs * conj(exp(1j * pred)))."""
    return np.angle(obs * np.conj(np.exp(1j * pred)))


def residual_block(obs, sol, *, mode):
    """The residual of one block: 'circular' (the angle of obs against the phase sol), 'wrap' (the difference wrapped to
    [-pi, pi)) or 'plain' (the difference). Float32 for phases."""
    if mode == 'circular':
        return phase_error(obs, sol).astype(np.float32)
    if mode == 'wrap':
        from .utils_circular import wrap_phase
        # NaN is kept out of the wrap: wrap_phase warns on NaN (the finite residuals are wrapped as before)
        d = obs - sol
        ok = ~np.isnan(d)
        return np.where(ok, wrap_phase(np.where(ok, d, 0)), np.nan).astype(d.dtype)
    return obs - sol


def rmse_block(obs, sol, weight=None, *, mode, dt=None, ref=None, rep=None):
    """RMSE of one block over its first axis, pair by pair: obs and weight (p, y, x) against the model of each pair.

    The model is sol[p]; with dt (years per pair) sol is a rate (y, x) and the model sol * dt[p]; with ref and rep (positions of
    the pair's dates) sol is (date, y, x) and the model sol[rep[p]] - sol[ref[p]]. mode: the residual of residual_block(). A pair
    with a NaN residual or a NaN weight is skipped in both sums; a pixel without a valid pair is NaN. Float32 (y, x).
    rmse_block(obs, rate, weight, mode='wrap', dt=dt)"""
    num = np.zeros(obs.shape[1:], dtype=np.float32)
    den = np.zeros(obs.shape[1:], dtype=np.float32)
    for p in range(obs.shape[0]):
        if dt is not None:
            model = sol * dt[p]
        elif ref is not None:
            model = sol[rep[p]] - sol[ref[p]]
        else:
            model = sol[p]
        e2 = residual_block(obs[p], model, mode=mode) ** 2
        w = np.float32(1) if weight is None else weight[p]
        ok = ~(np.isnan(e2) | np.isnan(w))
        num += np.where(ok, w * e2, 0)
        den += np.where(ok, w, 0)
    out = np.full(num.shape, np.nan, dtype=np.float32)
    np.divide(num, den, out=out, where=den != 0)
    return np.sqrt(out)


def _align_yx(named, moved):
    """The dask operands on the chunks of the first dask one (the primary: the observed). A secondary is put on them by
    utils_dask.align_secondary: its (y, x) chunks are rechunked (name appended to `moved`, one WARNING per call in
    BatchCore.rmse); its pair chunks must equal the primary's, else one line RAISES. named: (name, array, dims); an
    operand without the primary's first dim has no pair chunks to compare. None when no operand is dask; numpy operands are
    returned as they are."""
    import dask.array as da
    from .utils_dask import align_secondary
    ref, ref_dims = next(((a, dims) for _, a, dims in named if isinstance(a, da.Array)), (None, None))
    if ref is None:
        return None
    out = []
    for name, a, dims in named:
        if isinstance(a, da.Array):
            a, changed = align_secondary(ref, a, 'rmse', name, check_dates=dims == ref_dims)
            if changed:
                moved.append(name)
        out.append(a)
    return out


def _blocks(a, chunks):
    """A dask operand as it is; a numpy one cut to `chunks` (the chunking of the dask operands)."""
    import dask.array as da
    return a if isinstance(a, da.Array) else da.from_array(a, chunks=chunks)


def rmse_pairs(obs, sol, weight=None, *, mode, dt=None, ref=None, rep=None, moved=None):
    """RMSE of (pair, y, x) operands in ONE blockwise task per (y, x) chunk: the observed, the solution and the weight join
    inside it (rmse_block, which defines the solution's forms: per pair, a rate with dt, per date with ref and rep). The
    secondaries (solution, weight) are put on the observed's chunks (_align_yx: other (y, x) chunks are rechunked, other pair
    chunks RAISE one line; a per-date solution keeps its date chunks). Numpy operands run as one block.
    rmse_pairs(obs, displacement, weight, mode='plain', ref=ref, rep=rep)"""
    import dask.array as da
    import functools
    moved = [] if moved is None else moved
    kernel = functools.partial(rmse_block, mode=mode, dt=dt, ref=ref, rep=rep)
    if dt is not None:
        solution = ('velocity', sol, 'yx')
    else:
        solution = ('solution', sol, 'pyx' if ref is None else 'dyx')
    ops = _align_yx([('observed', obs, 'pyx'), solution, ('weight', weight, 'pyx')], moved)
    if ops is None:
        return kernel(obs, sol, weight)
    yx = next(a.chunks[-2:] for a in ops if isinstance(a, da.Array))
    args = []
    # each operand's pairs join in the task under its own index letter
    for a, letters in zip(ops, ('pyx', 'qyx', 'ryx')):
        if a is not None:
            args += [_blocks(a, tuple((n,) for n in a.shape[:-2]) + yx), letters[-a.ndim:]]
    # the (y, x) chunks are equal (_align_yx), so dask's alignment has nothing to do: align_arrays=False. Its chunk-count
    # warning multiplies the pair chunk counts of the operands (a count, not a rechunk) and would fire on every pair-chunked call
    return da.blockwise(kernel, 'yx', *args,
                        concatenate=True, align_arrays=False, dtype=np.float32, meta=np.empty((0, 0), dtype=np.float32))


def mean_block(weight):
    """Mean over the first axis of one block (NaN skipped, as xarray's mean): (y, x)."""
    dt = np.result_type(weight.dtype, np.float32)
    ok = ~np.isnan(weight)
    num = np.where(ok, weight, 0).sum(0, dtype=dt)
    cnt = ok.sum(0).astype(dt)
    out = np.full(num.shape, np.nan, dtype=dt)
    np.divide(num, cnt, out=out, where=cnt != 0)
    return out


def mean_pairs(weight):
    """Mean over the first axis of a (pair, y, x) array, NaN skipped: (y, x) in ONE blockwise task per (y, x) chunk (mean_block)."""
    import dask.array as da
    if not isinstance(weight, da.Array):
        return mean_block(weight)
    dt = np.result_type(weight.dtype, np.float32)
    return da.blockwise(mean_block, 'yx', weight, 'pyx', concatenate=True, dtype=dt, meta=np.empty((0, 0), dtype=dt))
