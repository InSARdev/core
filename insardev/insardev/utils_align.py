"""
Burst alignment on plain arrays: BatchCore.polyval, residuals, _align_coeffs and align, and Stack.align.

The classes keep the batch part (per-burst dispatch, dask graphs, coordinates, argument checks) and call these functions.
"""
from collections import Counter
import numpy as np
import xarray as xr
from scipy import sparse
from scipy.linalg import eigh
from scipy.sparse.linalg import lsqr
from scipy.sparse.csgraph import connected_components
from .utils_circular import wrap_phase
from .utils_dask import join_blocks

MIN_OVERLAP_PIXELS = 50
MIN_ROW_PIXELS = 10
MIN_VALID_ROWS = 5
MIN_INLIER_SAMPLES = 10
MAD_OUTLIER_THRESHOLD = 2.5
MIN_RAMP_WIDTH = 100  # m, the x range of the row centres a ramp of real phase needs
MIN_RAMP_SHARE = 0.25  # of the burst width: the x extent at a given y a ramp of wrapped phase needs
RAMP_CELLS = 64  # cells per axis of the ramp search
OUTPUT_PRECISION = 3
RAMP_PRECISION = 9


def ramp(x, slope, intercept):
    """slope * x + intercept: one pair's linear polynomial on the coordinate x (array or DataArray)."""
    return slope * x + intercept


def extent(y, x):
    """Burst extent (y min, y max, x min, x max) of its coordinate arrays."""
    return (y.min(), y.max(), x.min(), x.max())


def x_centre(x):
    """Burst x centre: the mean of its x coordinates, as a Python float."""
    return float(np.mean(x))


def extents_overlap(e1, e2):
    """Burst overlap test: the extents e1 and e2 (y min, y max, x min, x max) share a box."""
    y1_min, y1_max, x1_min, x1_max = e1
    y2_min, y2_max, x2_min, x2_max = e2
    y_overlap = not (y1_max < y2_min or y2_max < y1_min)
    x_overlap = not (x1_max < x2_min or x2_max < x1_min)
    return y_overlap and x_overlap


def overlap_pairs(extents):
    """Overlapping burst pairs (i, j), i < j, in burst order, of the extents of the bursts in order."""
    pairs = []
    for i, e1 in enumerate(extents):
        for j in range(i + 1, len(extents)):
            if extents_overlap(e1, extents[j]):
                pairs.append((i, j))
    return pairs


def overlap_window(y1, y2, x1, x2):
    """The common y and x slices of two bursts from their coordinate arrays."""
    return (slice(max(y1.min(), y2.min()), min(y1.max(), y2.max())),
            slice(max(x1.min(), x2.min()), min(x1.max(), x2.max())))


def window_span(coord, lo, hi):
    """The (start, stop) of the monotonic coordinates inside [lo, hi]; (0, 0) when none is.

    >>> window_span(np.array([0., 10., 20., 30.]), 10, 25)
    (1, 3)
    """
    idx = np.nonzero((coord >= lo) & (coord <= hi))[0]
    return (int(idx[0]), int(idx[-1]) + 1) if idx.size else (0, 0)


def overlap_batches(pairs, size):
    """The overlap pairs (a, b) in batches of `size`, as lists of their positions, ordered so that a burst is in few batches: a
    batch starts with the first pair left and takes next the pair that adds the fewest bursts to it, and among these the one whose
    bursts have the fewest pairs left, so a burst is finished before the batches move on.

    >>> overlap_batches([(0, 1), (2, 3), (0, 2), (1, 3)], 2)
    [[0, 2], [1, 3]]
    """
    left, batches = list(range(len(pairs))), []
    count = Counter(burst for pair in pairs for burst in pair)
    while left:
        batch, bursts = [], set()
        while left and len(batch) < size:
            k = min(left, key=lambda k: (len(set(pairs[k]) - bursts), sorted(count[burst] for burst in pairs[k]))) if batch else left[0]
            left.remove(k)
            batch.append(k)
            bursts.update(pairs[k])
            count.subtract(pairs[k])
        batches.append(batch)
    return batches


def overlap_difference(first, second):
    """Phase difference of an overlap, second burst minus first (lazy for dask or xarray arrays)."""
    return second - first


def edge_weight(count):
    """Weight of an overlap measure: the square root of its valid pixel count."""
    return np.sqrt(float(count))


def double_difference(dd_sum, count, min_pixels=MIN_OVERLAP_PIXELS):
    """An overlap's double difference (phase, count) from the sum of its unit phasors and their count; None when the overlap has
    fewer than min_pixels pixels or its phase is not above the noise level.

    The gate is trend2d's own rule at degree 0 (M = 1, one constant per overlap): the coherence |sum| / count must be above
    utils_detrend.trend2d_noise_level(., 0, count), the level that noise reaches with probability 1/1000."""
    from . import utils_detrend
    cnt = int(count)
    if cnt < min_pixels:
        return None
    if not float(np.abs(dd_sum)) / cnt > utils_detrend.trend2d_noise_level(1, 0, cnt):
        return None
    return (float(np.angle(dd_sum)), cnt)


def unit_phasors(z):
    """z / |z| of a complex array: every pixel weighs the same whatever its amplitude; NaN where z is zero or not finite.

    >>> unit_phasors(np.array([3j, 0j]))
    array([ 0. +1.j, nan+nanj])
    """
    mag = np.abs(z)
    out = np.full_like(z, complex(np.nan, np.nan))
    return np.divide(z, mag, out=out, where=np.isfinite(mag) & (mag > 0))


def double_difference_sums(plans, *blocks):
    """The scalars of an overlap's double difference at one repeat date: the sum of its unit phasors and the count of its finite
    non-zero pixels. The amplitude of a double difference is the product of four amplitudes, so a sum weighted by it is the phase
    of a few bright pixels. One task: the windows of burst 1 at the reference and at the repeat date and of burst 2 at both are
    joined from their blocks (utils_dask.window_blocks).

    >>> dd_sum, count = double_difference_sums(plans, *blocks)
    """
    ref_1, rep_1, ref_2, rep_2 = join_blocks(plans, blocks)
    # np.multiply, not the operator: the operator swaps its operands to reuse the memory of a large temporary (the conjugate),
    # and the last bit of a complex product depends on their order, so the rounding would depend on the size of the overlap
    intf1 = np.multiply(ref_1, rep_1.conj())
    intf2 = np.multiply(ref_2, rep_2.conj())
    unit = unit_phasors(np.multiply(intf1, intf2.conj()))
    return np.nansum(unit), np.sum(np.isfinite(unit))


def nearest_cycles(first, second, diffs, weights, groups):
    """The wrapped overlap differences moved by whole cycles so that they agree around the loops of overlaps.

    Every burst gets a phase from all overlaps of its group together: the leading eigenvector of the Hermitian matrix that holds
    weight * exp(i * difference) for each overlap, scaled by the summed weights of its two bursts, is the set of burst phasors that
    agrees best with the differences, so the noise does not add up along a chain of bursts. Each difference then gets the multiple of
    2 pi that is nearest to the difference of its two burst phases.

    Parameters
    ----------
    first, second : burst indices of each overlap
    diffs : second minus first of each overlap, wrapped phase, rad
    weights : positive weight of each overlap
    groups : index arrays of the bursts joined by overlaps, one per connected component

    >>> nearest_cycles([0, 1, 0], [1, 2, 2], [1.2, 1.2, 2.4 - 2 * np.pi], [2, 2, 1], [np.arange(3)])
    array([1.2, 1.2, 2.4])
    """
    diffs = np.asarray(diffs, np.float64)
    n_bursts = sum(len(members) for members in groups)
    links = np.zeros((n_bursts, n_bursts), np.complex128)
    links[second, first] = weights * np.exp(1j * diffs)
    links += links.conj().T
    phase = np.zeros(n_bursts)
    for members in groups:
        if len(members) == 1:
            continue
        H = links[np.ix_(members, members)]
        scale = 1 / np.sqrt(np.abs(H).sum(axis=1))
        # a dense solver: the same phasors in every run; relative to the first burst, as an eigenvector has no phase of its own
        phasors = eigh(scale[:, None] * H * scale, subset_by_index=[len(members) - 1] * 2)[1][:, 0]
        phase[members] = np.angle(phasors * phasors[0].conj())
    misfit = phase[second] - phase[first] - diffs
    return diffs + (misfit - wrap_phase(misfit))


def solve_network(first, second, diffs, weights, n_bursts, circular):
    """Burst values x from the overlap differences x[second] - x[first] = diffs: one weighted least-squares solve, one anchor
    row (first burst = 0, weight 100 * sum of the weights) per connected component. Wrapped differences (circular) get their
    cycles from nearest_cycles() first.

    Returns (x, groups): the value of every burst (float64, n_bursts) and the connected components of the overlap graph, a list
    of burst index arrays (a burst without an overlap is a group of its own, value 0). Each group is anchored on its own, so the
    offsets between groups are not solved.

    >>> x, groups = solve_network([0, 1], [1, 2], [0.5, 0.25], [1, 1], 3, circular=True)
    >>> x.round(6).tolist(), len(groups)
    ([0.0, 0.5, 0.75], 1)
    """
    n_edges = len(diffs)
    A = sparse.lil_matrix((n_edges, n_bursts))
    adjacency = sparse.lil_matrix((n_bursts, n_bursts))
    for r, (i, j) in enumerate(zip(first, second)):
        A[r, i] = -1
        A[r, j] = 1
        adjacency[i, j] = 1
        adjacency[j, i] = 1
    n_comp, labels = connected_components(adjacency.tocsr(), directed=False)
    groups = [np.where(labels == comp)[0] for comp in range(n_comp)]
    if circular and n_edges:
        diffs = nearest_cycles(first, second, diffs, weights, groups)
    anchors = sparse.lil_matrix((n_comp, n_bursts))
    for comp, members in enumerate(groups):
        anchors[comp, members[0]] = 1

    total = np.sum(weights)
    sqrt_W = np.sqrt(np.concatenate([weights, np.full(n_comp, total * 100 if total > 0 else 1e6)]))
    b = np.concatenate([diffs, np.zeros(n_comp)])
    result = lsqr(sparse.diags(sqrt_W) @ sparse.vstack([A, anchors]).tocsr(), sqrt_W * b)
    return result[0], groups


def solve_offsets(rows, n_bursts):
    """Corrections of all bursts of one date from its overlap rows (i, j, dd_phase, count): solve_network() with the weights
    edge_weight(count). Returns its (corrections, groups)."""
    return solve_network([r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows], [edge_weight(r[3]) for r in rows],
                         n_bursts, circular=True)


def date_residual(rows, corr):
    """Residual of one date: (after, before) the correction corr (per burst), the weighted mean |double difference|
    over its overlap rows (i, j, dd_phase, count). None without overlaps."""
    abs_discrepancies = []
    abs_before = []
    weights = []
    for i, j, dd_phase, cnt in rows:
        corrected = -dd_phase - (corr[i] - corr[j])
        corrected = wrap_phase(corrected)
        abs_discrepancies.append(abs(corrected))
        abs_before.append(abs(wrap_phase(-dd_phase)))
        weights.append(float(cnt))
    if not abs_discrepancies:
        return None
    return (float(np.average(abs_discrepancies, weights=weights)),
            float(np.average(abs_before, weights=weights)))


def correction_lines(ids, corrections):
    """Debug lines: the corrections (rad) of every burst that has a non-zero one."""
    lines = []
    for i, bid in enumerate(ids):
        corr = corrections[i, :]
        if np.any(corr != 0):
            lines.append(f'  {bid}: corrections = {[f"{c:.4f}" for c in corr]} rad')
    return lines


def rose_dates(residuals, residuals_before, rep_dates):
    """Dates whose residual rose by the correction, at the precision shown (3 decimals)."""
    return [d for d in rep_dates if round(residuals[d], 3) > round(residuals_before[d], 3)]


def combine_coefficients(ramps, offsets1, offsets2, n_pairs):
    """The 3-step coefficients per burst: [ramp, ramp intercept + offset1 + offset2]; per pair when n_pairs is set."""
    if n_pairs is None:
        return {b: [ramps[b][0], ramps[b][1] + offsets1[b] + offsets2[b]] for b in offsets1}
    return {b: [[ramps[b][p][0], ramps[b][p][1] + offsets1[b][p] + offsets2[b][p]]
                for p in range(n_pairs)] for b in offsets1}


def overlap_residual(diff, circular: bool):
    """One burst overlap's term of residuals(): (|median phase difference|, valid pixel count, median).

    `diff` is the overlap's phase difference, burst 2 minus burst 1; `circular` takes the median around the
    circular mean, see _centred(). None when no pixel is valid. align() takes the same term from the overlaps its solve
    already holds, so its 'residual' is this measure without a second pass over the grids.
    """
    valid = np.asarray(diff).ravel()
    valid = valid[np.isfinite(valid)]
    if len(valid) == 0:
        return None
    centre, valid = _centred(valid, circular)
    median_diff = _maybe_wrap(centre + np.median(valid), circular)
    return np.abs(median_diff), len(valid), median_diff


def residual_mean(terms, n_pairs: int) -> list:
    """residuals() per pair from (pair index, |median|, weight) overlap terms, in overlap order: the weighted
    mean rounded to 3 decimals, NaN for a pair without a valid overlap (nothing was measured)."""
    sums = [0.0] * n_pairs
    weights = [0.0] * n_pairs
    for p, value, weight in terms:
        sums[p] += value * weight
        weights[p] += weight
    return [float('nan') if weights[p] == 0 else round(sums[p] / weights[p], 3) for p in range(n_pairs)]


def residual_report(results, burst_track, n_pairs, discrepancies):
    """Debug output of residuals(): the discrepancy per pair (with its std over the overlaps), and per track of pair 0."""
    per_overlap_discrepancies = {p: [] for p in range(n_pairs)}  # For computing std
    subswath_stats = {}  # {(track, pair_idx): {'sum': float, 'weight': float, 'count': int, 'values': []}}
    for pair_idx, abs_discrepancy, weight, id1, id2, _ in results:
        per_overlap_discrepancies[pair_idx].append(abs_discrepancy)

        # Categorize: same track or cross-track
        track1 = burst_track[id1]
        track2 = burst_track[id2]
        if track1 == track2:
            track_key = track1
        else:
            track_key = f'{track1}-{track2}'

        key = (track_key, pair_idx)
        if key not in subswath_stats:
            subswath_stats[key] = {'sum': 0.0, 'weight': 0.0, 'count': 0, 'values': []}
        subswath_stats[key]['sum'] += abs_discrepancy * weight
        subswath_stats[key]['weight'] += weight
        subswath_stats[key]['count'] += 1
        subswath_stats[key]['values'].append(abs_discrepancy)

    # Compute std for overall discrepancy
    for p in range(n_pairs):
        vals = per_overlap_discrepancies[p]
        if len(vals) > 1:
            std = np.std(vals)
            print(f'Pair {p} discrepancy: {discrepancies[p]:.3f} ± {std:.3f} rad ({len(vals)} overlaps)', flush=True)
        else:
            print(f'Pair {p} discrepancy: {discrepancies[p]:.3f} rad ({len(vals)} overlaps)', flush=True)

    # Print per-track stats (only for pair_idx=0 to avoid clutter)
    print('Per-track discrepancy (pair 0):', flush=True)
    for (track, pair_idx), stats in sorted(subswath_stats.items()):
        if pair_idx == 0 and stats['weight'] > 0:
            track_disc = stats['sum'] / stats['weight']
            vals = stats['values']
            if len(vals) > 1:
                track_std = np.std(vals)
                print(f'  {track}: {track_disc:.3f} ± {track_std:.3f} rad ({stats["count"]} overlaps)', flush=True)
            else:
                print(f'  {track}: {track_disc:.3f} rad ({stats["count"]} overlaps)', flush=True)


def _maybe_wrap(x, circular):
    """Wrap to [-π, π) for circular stats, identity otherwise."""
    if circular:
        return wrap_phase(x)
    return x


def _phase_mean(a):
    """Circular mean of the phases a (finite), rad."""
    return float(np.arctan2(np.mean(np.sin(a)), np.mean(np.cos(a))))


def _centred(diff, circular):
    """(centre, diff - centre) of an overlap's phase differences. Wrapped phase: the centre is the circular mean of all valid
    values and the differences are wrapped around it, which puts the cut of the wrap opposite to the data, so their plain means and
    medians are right at any offset. Real phase: centre 0, the differences as they are."""
    if not circular:
        return 0.0, diff
    valid = np.isfinite(diff)
    centre = _phase_mean(diff[valid])
    about = np.full_like(diff, np.nan)
    about[valid] = wrap_phase(diff[valid] - centre)
    return centre, about


def overlap_ramp(diff, y_coords, x_coords, burst_width):
    """The x slope (rad/m) of a wrapped overlap difference: a plane in y and x, so that a change along y in a tilted overlap is
    not read as an x slope.

    The plane may hold several cycles, where no single centre exists: the start is the peak of the 2-D spectrum of the unit
    phasors, summed in up to RAMP_CELLS cells per axis and padded twofold, so it is within a quarter of a cycle over the overlap
    in each axis. The rest of the ramp then fits in one cycle: it is fitted by least squares on the differences wrapped around
    their circular mean, repeated because the wrapped tails of the noise take a part of each step.

    Parameters
    ----------
    diff : wrapped phase difference (y, x), NaN where not valid
    y_coords, x_coords : regular coordinates of its rows and columns, m
    burst_width : x extent of the narrower of the two bursts, m

    Returns
    -------
    float or None
        None when the overlap is narrower in x at a given y than MIN_RAMP_SHARE of the burst width: in a thin tilted strip, as
        between the bursts of one path, x and y are nearly one coordinate, and its slope would be extrapolated over the burst.
        None also when the spectral peak is not above trend2d's noise level for the searched ramps.

    >>> x = 100.0 * np.arange(80); y = 100.0 * np.arange(60)
    >>> round(overlap_ramp(wrap_phase(2e-3 * x + 1e-3 * y[:, None]), y, x, 20e3), 6)
    0.002
    """
    from . import utils_detrend
    iy, ix = np.nonzero(np.isfinite(diff))
    phase = diff[iy, ix].astype(np.float64)
    n = len(phase)
    y, x = y_coords[iy] - np.mean(y_coords[iy]), x_coords[ix] - np.mean(x_coords[ix])
    syy, sxy, sxx = y @ y, y @ x, x @ x
    # the x extent at a given y: a uniform strip of width w has the variance w^2 / 12 around its axis
    if syy == 0 or 12 * (sxx - sxy * sxy / syy) / n < (MIN_RAMP_SHARE * burst_width)**2:
        return None

    cells = [min(RAMP_CELLS, s) for s in diff.shape]
    cell = (iy * cells[0] // diff.shape[0]) * cells[1] + ix * cells[1] // diff.shape[1]
    grid = (np.bincount(cell, np.cos(phase), cells[0] * cells[1])
            + 1j * np.bincount(cell, np.sin(phase), cells[0] * cells[1])).reshape(cells)
    spectrum = np.abs(np.fft.fft2(grid, [2 * c for c in cells]))
    peak = np.unravel_index(np.argmax(spectrum), spectrum.shape)
    if not spectrum[peak] / n > utils_detrend.trend2d_noise_level(RAMP_CELLS, 2, n):
        return None
    slope_y, slope_x = (2 * np.pi * np.fft.fftfreq(2 * c)[k] * c / s / ((v[-1] - v[0]) / (s - 1))
                        for c, k, s, v in zip(cells, peak, diff.shape, (y_coords, x_coords)))

    for _ in range(20):
        rest = _centred(wrap_phase(phase - slope_y * y - slope_x * x), True)[1]
        ry, rx = y @ rest, x @ rest
        det = syy * sxx - sxy * sxy
        step_y, step_x = (sxx * ry - sxy * rx) / det, (syy * rx - sxy * ry) / det
        slope_y, slope_x = slope_y + step_y, slope_x + step_x
        if abs(step_x) * np.ptp(x) < 1e-4:
            break
    return float(slope_x)


def row_offset(diff_np, y_coords, x_coords, degree, method, circular, burst_width):
    """Offset (and ramp for degree 1) of one overlap from its phase difference diff_np (y by x) and the coordinates of its rows
    and columns: row means around the centre of the overlap (_centred) with outlier rejection, their median or mean weighted by the
    valid pixels. The ramp is overlap_ramp() for wrapped phase and the slope of the row means for real phase, whose rows need
    MIN_ROW_PIXELS and the overlap MIN_VALID_ROWS of them. burst_width is the x extent of the narrower burst. Returns (offset, ramp,
    x centroid, valid pixel count), or None for a too small overlap."""
    if np.count_nonzero(np.isfinite(diff_np)) < MIN_OVERLAP_PIXELS:
        return None

    if diff_np.ndim < 2:
        return None

    centre, about = _centred(diff_np, circular)
    row_ramp = degree == 1 and not circular

    # Row-wise processing
    row_phases = []
    row_x_centroids = []
    row_weights = []

    for y_idx in range(about.shape[0]):
        row = about[y_idx, :]
        valid_mask = np.isfinite(row)
        n_valid = np.sum(valid_mask)
        if n_valid >= (MIN_ROW_PIXELS if row_ramp else 1):
            row_phases.append(np.mean(row[valid_mask]))
            row_x_centroids.append(np.mean(x_coords[valid_mask]))
            row_weights.append(n_valid)

    if row_ramp and len(row_phases) < MIN_VALID_ROWS:
        return None

    a = np.array(row_phases)
    x_row = np.array(row_x_centroids)
    weights = np.array(row_weights)

    # Outlier rejection
    if method == 'median':
        distance = np.abs(a - np.median(a))
        mad = np.median(distance)
        if mad > 0:
            inliers = distance <= MAD_OUTLIER_THRESHOLD * mad
            if np.sum(inliers) >= MIN_INLIER_SAMPLES:
                a = a[inliers]
                x_row = x_row[inliers]
                weights = weights[inliers]

    n_valid = int(np.sum(weights))
    x_centroid = float(np.average(x_row, weights=weights))

    # Compute offset
    if method == 'median':
        sorted_idx = np.argsort(a)
        cumsum = np.cumsum(weights[sorted_idx])
        median_idx = np.searchsorted(cumsum, cumsum[-1] / 2)
        offset = a[sorted_idx[median_idx]]
    else:
        offset = np.average(a, weights=weights)

    # Compute ramp if degree=1
    ramp_val = None
    if degree == 1 and circular:
        ramp_val = overlap_ramp(diff_np, y_coords, x_coords, burst_width)
    elif row_ramp:
        x_centered = x_row - x_centroid
        x_range = np.max(x_row) - np.min(x_row)
        if x_range > MIN_RAMP_WIDTH:
            residuals = a - offset
            Swxx = np.sum(weights * x_centered**2)
            Swxr = np.sum(weights * x_centered * residuals)
            if Swxx > 1e-10:
                ramp_val = Swxr / Swxx

    return (_maybe_wrap(centre + offset, circular), ramp_val, x_centroid, n_valid)


def solve_pair(pairs, ids, id_to_idx, degree, circular, x_centers):
    """Coefficients of one pair from its overlap terms: (id1, id2, offset, weight) for degree 0,
    (id1, id2, offset, ramp, x centroid, weight) for degree 1, solved by solve_network() (the ramps are not wrapped); bursts
    without overlaps get zero. Returns {burst id: float32 offset} for degree 0 and {burst id: [ramp, intercept]} for degree 1."""
    first = [id_to_idx[t[0]] for t in pairs]
    second = [id_to_idx[t[1]] for t in pairs]
    if degree == 0:
        x, _ = solve_network(first, second, [t[2] for t in pairs], [t[3] for t in pairs], len(ids), circular)
        return {bid: np.float32(round(float(_maybe_wrap(x[i], circular)), OUTPUT_PRECISION)) for i, bid in enumerate(ids)}
    x, _ = solve_network(first, second, [t[3] for t in pairs], [t[5] for t in pairs], len(ids), False)
    out = {}
    for i, bid in enumerate(ids):
        ramp_v = np.float32(round(float(x[i]), RAMP_PRECISION))
        out[bid] = [ramp_v, np.float32(round(-ramp_v * x_centers[bid], OUTPUT_PRECISION))]
    return out


def wrapped_residual(terms, degree, circular):
    """Weighted mean |offset| of one pair's overlap terms (degree 0: weight at index 3; degree 1: index 5), rounded
    to 3 decimals; NaN without terms."""
    return residual_mean([(0, abs(_maybe_wrap(t[2], circular)), t[3 if degree == 0 else 5]) for t in terms], 1)[0]


def overlap_differences(coords, boxes, plans, blocks):
    """The phase differences of one overlap, burst 2 minus burst 1, on the common coordinates: one (y, x) DataArray per pair of
    the task's pair chunk. coords holds the (y, x) coordinates of the two bursts, boxes the overlap in the index space of each,
    (y0, y1, x0, x1), plans and blocks its windows (utils_dask.window_blocks), (pair, y, x) or (y, x).

    >>> diffs = list(overlap_differences((coords1, coords2), (box1, box2), (plan1, plan2), blocks))
    """
    first, second = [grid if grid.ndim == 3 else grid[np.newaxis] for grid in join_blocks(plans, blocks)]
    (y1, x1), (y2, x2) = [(y[y0:y1], x[x0:x1]) for (y, x), (y0, y1, x0, x1) in zip(coords, boxes)]
    for d1, d2 in zip(first, second):
        yield overlap_difference(xr.DataArray(d1, dims=['y', 'x'], coords={'y': y1, 'x': x1}),
                                 xr.DataArray(d2, dims=['y', 'x'], coords={'y': y2, 'x': x2}))


def overlap_offsets(coords1, coords2, boxes, plans, degree, method, circular, *blocks):
    """One task of BatchCore._align_coeffs: row_offset() of one overlap for every pair of its pair chunk (see
    overlap_differences), and whether the overlap has a valid pixel at all. Only these scalars leave the task.

    >>> stats = overlap_offsets(coords1, coords2, (box1, box2), (plan1, plan2), 0, 'median', True, *blocks)
    """
    width = min(np.ptp(x) for _, x in (coords1, coords2))
    return [(row_offset(diff.values, diff.coords['y'].values, diff.coords['x'].values, degree, method, circular, width),
             bool(np.isfinite(diff.values).any()))
            for diff in overlap_differences((coords1, coords2), boxes, plans, blocks)]


def overlap_terms(coords1, coords2, boxes, plans, id1, id2, first_pair, circular, solution, *blocks):
    """One task of BatchCore.residuals(): overlap_residual() of one overlap for every pair of its pair chunk, as
    (pair index, |median|, weight, id1, id2, median); a pair without a valid pixel has none. first_pair is the index of
    the chunk's first pair. With the solution of solve_coefficients (degree 0) the difference is taken after its offsets.

    >>> terms = overlap_terms(coords1, coords2, (box1, box2), (plan1, plan2), 'a', 'b', 0, True, None, *blocks)
    """
    terms = []
    for pair_idx, diff in enumerate(overlap_differences((coords1, coords2), boxes, plans, blocks), first_pair):
        values = diff.values
        if solution is not None:
            offsets = solution['pairs'][pair_idx]
            values = values - (offsets[id2] - offsets[id1])
        term = overlap_residual(values, circular)
        if term is not None:
            terms.append((pair_idx, term[0], term[1], id1, id2, term[2]))
    return terms


def join_terms(*terms):
    """The terms of all overlap_terms() tasks as one list, in the order of the tasks.

    >>> join_terms([(0, 0.1, 50)], [(0, 0.2, 70)])
    [(0, 0.1, 50), (0, 0.2, 70)]
    """
    return [term for part in terms for term in part]


def residual_after(n_pairs, has_pair_dim, *terms):
    """The residual of every pair from the overlap_terms() tasks, float32 (pair,), or 0-d without a pair dimension: NaN
    for a pair without a valid overlap, and 0 when no bursts overlap (no task).

    >>> residual_after(1, True, [(0, 0.1, 50, 'a', 'b', 0.1)])
    array([0.1], dtype=float32)
    """
    disc = residual_mean([term[:3] for term in join_terms(*terms)], n_pairs) if terms else [0.0] * n_pairs
    return np.asarray(disc if has_pair_dim else disc[0], dtype=np.float32)


def solve_coefficients(ids, pairs, one_path, n_pairs, has_pair_dim, degree, circular, x_centers, return_residuals, report_small,
                       *stats):
    """The solve of BatchCore._align_coeffs from the scalars of its overlap_offsets() tasks: the per-component solve of every
    pair, and the residuals. one_path tells for every overlap of pairs whether its two bursts are of one path. stats holds the
    results of the tasks, the pair chunks in order within each overlap, and the overlaps in order. report_small: one WARNING line
    names the overlaps left out for too few valid pixels. Returns a dict with the 'offsets', the same per pair as 'pairs', and the
    'residuals' (None unless return_residuals): NaN for a pair without a valid overlap, and 0 when no bursts overlap.

    >>> solution = solve_coefficients(['a', 'b'], [('a', 'b')], [True], 1, True, 0, True, x_centers, False, False,
    ...                               [((0.5, None, 0.0, 400), True)])
    """
    id_to_idx = {bid: i for i, bid in enumerate(ids)}
    rows = iter(stat for part in stats for stat in part)

    _pbp = {p: [] for p in range(n_pairs)}
    measured = False  # whether an overlap gives a ramp
    small = {}  # overlap: the number of pairs with some valid pixels, but fewer than the solve needs
    for k, (id1, id2) in enumerate(pairs):
        for pair_idx in range(n_pairs):
            stat, valid = next(rows)
            if stat is None:
                if valid:
                    small[f'{id1}-{id2}'] = small.get(f'{id1}-{id2}', 0) + 1
                continue
            _off, _rv, _xcent, _nu = stat
            _w = np.sqrt(_nu)
            if degree == 0:
                _pbp[pair_idx].append((id1, id2, _off, _w))
            else:
                measured |= _rv is not None
                if _rv is None and circular and one_path[k]:
                    # one pass has one ramp: where the strip between its bursts cannot show a difference, they share it
                    _rv = 0.0
                if _rv is not None:
                    _pbp[pair_idx].append((id1, id2, _off, _rv, _xcent, _w))

    if degree == 1 and not measured:
        print('NOTE: align(degree=1): no overlap gives a ramp, only offsets are removed.', flush=True)

    rpp = [solve_pair(_pbp[p], ids, id_to_idx, degree, circular, x_centers) for p in range(n_pairs)]

    # Format output
    if n_pairs == 1 and not has_pair_dim:
        offsets = rpp[0]
    else:
        offsets = {bid: [rpp[p][bid] for p in range(n_pairs)] for bid in ids}

    # Residuals (if requested)
    residuals = None
    if return_residuals:
        disc = [wrapped_residual(_pbp[p], degree, circular) if pairs else 0.0 for p in range(n_pairs)]
        residuals = disc[0] if (n_pairs == 1 and not has_pair_dim) else disc

    if small and report_small:
        print(f'WARNING: align(): overlaps with fewer than {MIN_OVERLAP_PIXELS} valid pixels are left out: '
              + ', '.join(f'{k} ({n} of {n_pairs} pairs)' for k, n in small.items()), flush=True)

    return {'offsets': offsets, 'pairs': rpp, 'residuals': residuals}
