# ----------------------------------------------------------------------------
# insardev_pygmtsar
#
# This file is part of the InSARdev project: https://github.com/AlexeyPechnikov/InSARdev
#
# Copyright (c) 2025, Alexey Pechnikov
#
# See the LICENSE file in the insardev_pygmtsar directory for license terms.
# ----------------------------------------------------------------------------
from .Nisar_slc import Nisar_slc
from .PRM import PRM
from insardev_toolkit.utils_pool import loky_pool


# re-centring passes after the first measurement of an accepted xcorr patch
XCORR_RECENTRE_PASSES = 3
# the base xcorr patch spacing per band, in windows: band A every other window, band B touching windows
XCORR_BASE_SPACING = {'A': 2, 'B': 1}
# a crop's constant shift: every XCORR_SUBSET_STEP-th patch on each axis is measured first, the other patches only when the shift
# is not settled: at least XCORR_SETTLED_PATCHES accepted patches and a standard error of at most XCORR_SETTLED_ERROR pixels
XCORR_SUBSET_STEP = 4
XCORR_SETTLED_PATCHES = 50
XCORR_SETTLED_ERROR = 0.01
# the HDF5 chunk cache of an xcorr worker, per SLC file: the patches are processed in column bands narrow enough for
# the decoded chunks of one band's patch rows in flight to fit in it
XCORR_CACHE_BYTES = 64 * 2**20


def _xcorr_pc(patch1, patch2, hann, min_response):
    """The xcorr estimator on one patch pair: cv2.phaseCorrelate of the normalised, Hann-windowed amplitudes.

    Returns (dy, dx, response), the shift of the repeat content (content at u of patch1 is at u + (dy, dx) of patch2),
    or None when fewer than half of the pixels are valid (non-zero) in both patches or the response is not above
    min_response (GMTSAR's SNR=20 at 0.2).
    """
    import numpy as np
    import cv2

    # Check valid data
    valid = (patch1 != 0) & (patch2 != 0)
    if valid.sum() < 0.5 * valid.size:
        return None

    # Normalize amplitudes
    amp1 = np.abs(patch1).astype(np.float32)
    amp2 = np.abs(patch2).astype(np.float32)
    amp1_norm = ((amp1 - amp1.mean()) / (amp1.std() + 1e-10)).astype(np.float32)
    amp2_norm = ((amp2 - amp2.mean()) / (amp2.std() + 1e-10)).astype(np.float32)

    # Phase correlation
    (dx, dy), response = cv2.phaseCorrelate(amp1_norm * hann, amp2_norm * hann)
    if response > min_response:
        return dy, dx, response
    return None


def _xcorr_recentre(patch1, patch2, first, fdc, hann, min_response, passes, bound):
    """Re-centre an accepted patch: each pass shifts the repeat patch (already in memory) by minus the current
    estimate and measures the residual with the same estimator (_xcorr_pc); the shifts accumulate.

    The shift is band-limited (FFT): the azimuth frequencies are placed about the repeat's Doppler centroid fdc (cycles
    per line; the RSLC azimuth spectrum is centred there), the range ones at baseband. The FFT shift is circular: the
    ceil(|shift|) rows / columns wrapped around to the opposite edge are zeroed in both patches.

    Returns ((dy, dx, response), stop): the estimate of the last accepted pass and why the passes stopped early: None
    (all passes done), 'gate' (a pass not accepted by _xcorr_pc) or 'shift' (the estimate beyond `bound` pixels on
    an axis, too large for the patch). A patch that stopped early is skipped by _xcorr_batch.
    """
    import math
    import numpy as np

    dy, dx, response = first
    na, nr = patch2.shape
    fa = np.fft.fftfreq(na)
    fa = fdc + (((fa - fdc) + 0.5) % 1.0) - 0.5
    fr = np.fft.fftfreq(nr)
    spectrum = np.fft.fft2(patch2)
    for _ in range(passes):
        if abs(dy) > bound or abs(dx) > bound:
            return (dy, dx, response), 'shift'
        # content at u moves to u - (dy, dx)
        shifted = np.fft.ifft2(spectrum * np.exp(2j * np.pi * fa * dy).astype(spectrum.dtype)[:, None]
                               * np.exp(2j * np.pi * fr * dx).astype(spectrum.dtype)[None, :])
        reference = patch1.copy()
        # content moved up (dy > 0) wraps into the last rows, moved down into the first ones; columns alike
        ka, kr = math.ceil(abs(dy)), math.ceil(abs(dx))
        rows = slice(na - ka, na) if dy > 0 else slice(0, ka)
        cols = slice(nr - kr, nr) if dx > 0 else slice(0, kr)
        for patch in (reference, shifted):
            patch[rows, :] = 0
            patch[:, cols] = 0
        step = _xcorr_pc(reference, shifted, hann, min_response)
        if step is None:
            return (dy, dx, response), 'gate'
        dy, dx, response = dy + step[0], dx + step[1], step[2]
    return (dy, dx, response), None


def _xcorr_read(ds, cy, cx, half):
    """A patch of an SLC dataset; non-finite pixels are no-data like the zero ones (normal radar data)."""
    import numpy as np
    patch = ds[cy-half:cy+half, cx-half:cx+half]
    if not np.isfinite(patch).all():
        patch = np.where(np.isfinite(patch), patch, 0).astype(patch.dtype)
    return patch


def _xcorr_batch(h5_path1, h5_path2, slc_path, patches, patch_size, min_response=0.2, cache=None,
                 passes=XCORR_RECENTRE_PASSES):
    """Process a batch of xcorr patches - single worker, reuses file handles.

    Each patch dict contains:
    - cy1, cx1: reference patch center (integer)
    - cy2, cx2: secondary patch center (integer, truncated from float)
    - frac_a, frac_r: fractional part lost by truncation (to compensate)
    - fdc: the repeat's Doppler centroid at its patch, cycles per line (the re-centring)

    Every patch accepted by the estimator is re-centred `passes` times (_xcorr_recentre); a re-centring shift is
    bounded by 1/8 of the window: its zeroed wrap-around strip then holds about 1 % of the Hann window's weight. A
    patch whose re-centring stops early (a pass not accepted, or a shift beyond the bound) is skipped, like a patch
    the first measurement rejects.

    Parameters
    ----------
    h5_path1 : str
        Path of the reference scene's HDF5 file; the reference patches are read from it.
    h5_path2 : str
        Path of the repeat scene's HDF5 file; the repeat patches are read from it.
    slc_path : str
        Path of the SLC dataset inside both HDF5 files.
    patches : list of dict
        The xcorr patches of this batch, each a dict as described above.
    patch_size : int
        Edge length of the square correlation window in pixels (the Hann window is patch_size x patch_size).
    min_response : float
        Minimum correlation response threshold. Default 0.2 matches GMTSAR's SNR=20.
    cache : tuple or None
        ((rdcc_nbytes, rdcc_nslots) of the reference file, the same of the repeat file): the HDF5 chunk cache
        (_xcorr_cache); None keeps the h5py default.
    passes : int
        Number of re-centring passes per accepted patch (default XCORR_RECENTRE_PASSES, 3).

    Returns
    -------
    tuple
        (results, stops): the accepted patches as dicts cy1, cx1, dy, dx, response, and the counts of the patches
        skipped because their re-centring stopped early ({'gate': n, 'shift': n}).
    """
    import numpy as np
    from insardev_toolkit.utils_files import h5open

    half = patch_size // 2
    hann = np.outer(np.hanning(patch_size), np.hanning(patch_size)).astype(np.float32)
    bound = patch_size // 8
    open_kw = [{}, {}] if cache is None else [dict(rdcc_nbytes=int(b), rdcc_nslots=int(s), rdcc_w0=0.0)
                                              for b, s in cache]

    results = []
    stops = {'gate': 0, 'shift': 0}
    with h5open(h5_path1, **open_kw[0]) as f1, h5open(h5_path2, **open_kw[1]) as f2:
        ds1 = f1[slc_path]
        ds2 = f2[slc_path]

        for p in patches:
            cy1, cx1 = p['cy1'], p['cx1']
            cy2, cx2 = p['cy2'], p['cx2']
            frac_a = p.get('frac_a', 0.0)
            frac_r = p.get('frac_r', 0.0)

            patch1 = _xcorr_read(ds1, cy1, cx1, half)
            patch2 = _xcorr_read(ds2, cy2, cx2, half)

            first = _xcorr_pc(patch1, patch2, hann, min_response)
            if first is None:
                continue
            (dy, dx, response), stop = _xcorr_recentre(patch1, patch2, first, p['fdc'], hann, min_response,
                                                       passes, bound)
            if stop is not None:
                stops[stop] += 1
                continue
            # Compensate for int() truncation - phaseCorrelate "finds" the
            # sub-pixel that was lost, so subtract it to get TRUE residual
            results.append({'cy1': cy1, 'cx1': cx1, 'dy': dy - frac_a, 'dx': dx - frac_r, 'response': response})

    return results, stops


def _xcorr_spacing(patch_size: int, frequency: str, fraction: float) -> int:
    """The xcorr patch spacing on one axis: the band's base spacing (XCORR_BASE_SPACING windows), 2x denser when the
    file covers at most 1/2 of the frame on that axis and 2x denser again at most 1/4, never closer than half the
    window."""
    if frequency not in XCORR_BASE_SPACING:
        raise ValueError(f'Unknown NISAR frequency band {frequency!r}: expected one of {list(XCORR_BASE_SPACING)}')
    spacing = XCORR_BASE_SPACING[frequency] * patch_size
    if fraction <= 0.5:
        spacing //= 2
    if fraction <= 0.25:
        spacing //= 2
    return max(spacing, patch_size // 2)


def _xcorr_grid(shape: tuple, patch_size: int, frequency: str, fractions: tuple) -> tuple:
    """The xcorr grid (rows, columns) over a file of shape (lines, bins) covering fractions (azimuth, range) of its
    frame: n = (size - window) // spacing + 1 per axis, at least 4."""
    return tuple(max(4, (size - patch_size) // _xcorr_spacing(patch_size, frequency, fraction) + 1)
                 for size, fraction in zip(shape, fractions))


def _next_prime(n: int) -> int:
    """The smallest prime >= n."""
    n = max(2, int(n))
    while any(n % d == 0 for d in range(2, int(n ** 0.5) + 1)):
        n += 1
    return n


def _xcorr_cache(shape: tuple, chunks: tuple, itemsize: int, patch_size: int, band_width: int) -> tuple:
    """(rdcc_nbytes, rdcc_nslots) of the HDF5 chunk cache of one SLC file for xcorr patches processed row by row in
    column bands of band_width pixels: room for the chunk rows one patch row touches (a window of patch_size lines,
    plus 1 line of slack) across the band plus the window and one chunk of misalignment on each side, so every chunk
    is decoded once while a band's patches are processed; and a hash table over every chunk index of the file
    (HDF5 hashes (row << bits) ^ column, a prime above that range never collides)."""
    cr, cc = chunks
    n_rows, n_cols = -(-shape[0] // cr), -(-shape[1] // cc)
    rows = min(n_rows, -(-(patch_size + 1) // cr) + 1)
    cols = min(n_cols, -(-(band_width + patch_size) // cc) + 2)
    nbytes = rows * cols * cr * cc * itemsize
    nslots = _next_prime((n_rows << max(n_cols - 1, 0).bit_length()) + 1)
    return nbytes, nslots


def _xcorr_area_warning(scene: str, start, patch_size: int, found: str) -> str:
    """
    The WARNING of a repeat date that the correlation with the reference date cannot align: too few patches inside both SLCs, or
    too few accepted ones (unrelated patches stay below the least response). The date is processed at the position of its orbit (as with xcorr=None): its
    amplitude is good, its phase has to be checked. No date is dropped, and the other dates are aligned.

    Parameters
    ----------
    scene : str
        The repeat scene.
    start : str or datetime-like
        The repeat scene's startTime (its record's); the text names its date.
    patch_size : int
        Edge length of the square xcorr window in pixels.
    found : str
        How many patches were found.

    Returns
    -------
    str
        One line.

    Examples
    --------
    >>> print(_xcorr_area_warning('ER2_399_2781_IS2_20020121_VV', '2002-01-21 18:36:05', 256, '7 of the 96 patches inside both SLCs are accepted (response > 0.2)'))
    """
    import pandas as pd
    from .utils_satellite import XCORR_MIN_PATCHES
    date = pd.Timestamp(start).strftime('%Y-%m-%d')
    return (f'WARNING: {scene} ({date}): not aligned by the correlation with the reference date (window {patch_size}x{patch_size}): '
            f'{found}, at least {XCORR_MIN_PATCHES} are needed. The date is stored at the position of its orbit: use it for the '
            f'amplitude, and check it before InSAR.')


def _xcorr_rest(batch_results: list, fit: dict | None, debug: bool = False) -> list:
    """
    The batch tasks a repeat date still needs after its first ones (the tasks of _xcorr_tasks): none when its constant shift is
    settled by the subset measured first, or when there is no subset; else those of all the other patches (fit['rest']).

    The shift is settled when at least XCORR_SETTLED_PATCHES patches are accepted and its standard error is at most
    XCORR_SETTLED_ERROR pixels on both axes. The standard error is the standard deviation of the patch offsets over the
    square root of their number; the fit downweights outliers and this scatter does not, so outliers lead to more patches,
    never to fewer.

    Parameters
    ----------
    batch_results : list of tuple
        The (results, stops) of every batch of the subset (_xcorr_batch).
    fit : dict or None
        The fit arguments of _xcorr_tasks; None without the xcorr refinement.
    debug : bool, optional
        Print the accepted count, the standard errors and whether the other patches are measured.

    Returns
    -------
    list
        The joblib.delayed batch tasks to run next; their results follow batch_results in the fit (_xcorr_fit).

    Examples
    --------
    >>> _xcorr_rest([], None)
    []
    """
    import numpy as np

    if fit is None or not fit.get('rest'):
        return []
    offsets = np.array([(r['dy'], r['dx']) for batch, _ in batch_results for r in batch]).reshape(-1, 2)
    n = len(offsets)
    errors = offsets.std(axis=0) / np.sqrt(n) if n else np.full(2, np.inf)
    settled = n >= XCORR_SETTLED_PATCHES and bool((errors <= XCORR_SETTLED_ERROR).all())
    if debug:
        print(f"Xcorr subset: {n} patches accepted, standard error of the shift {errors[0]:.4f} (azimuth) {errors[1]:.4f} (range) "
              f"px: {'settled, the other patches are not measured' if settled else 'not settled, the other patches are measured'}")
    return [] if settled else fit['rest']


def _xcorr_fit(batch_results: list, fit: dict, debug: bool = False) -> dict | None:
    """
    The xcorr correction of a repeat date from the results of its batches (the tasks of _xcorr_tasks, NISAR or stripmap).

    The accepted patches of the batches, in batch order, are fitted by utils_satellite.xcorr_fitoffset over the reference file's
    extent. Fewer accepted patches than the fit needs give None with the WARNING of
    _xcorr_area_warning: the date keeps its geometry. Patches that disagree, a standard error of the fit above
    utils_satellite.XCORR_STDERR_WARNING, print a WARNING with the date; the alignment goes on with the fit.

    Parameters
    ----------
    batch_results : list of tuple
        The (results, stops) of every batch (_xcorr_batch), in the order of the tasks.
    fit : dict
        The fit arguments _xcorr_tasks returns: scene (the repeat scene), start (its startTime), patch_size, nx, ny (the
        reference file's extent), rank, n_patches (the patches inside both SLCs), min_response.
    debug : bool, optional
        Print the accepted and skipped counts and the fit.

    Returns
    -------
    dict or None
        The correction of the geometry offsets: ashift, stretch_a, a_stretch_a, rshift, stretch_r, a_stretch_r
        (the stretches are 0 with rank 1), and stderr and patches of the fit (xcorr_fitoffset). None without
        an alignment.

    Examples
    --------
    >>> _xcorr_fit(batch_results, dict(scene='AL2_129_4450_F4_20150516_HH', start='2015-05-16 03:26:38', patch_size=256,
    ...                                nx=5670, ny=16896, rank=1, n_patches=363, min_response=0.2))
    """
    import pandas as pd
    from .utils_satellite import xcorr_fitoffset, XCORR_MIN_PATCHES, XCORR_STDERR_WARNING

    results = [r for batch, _ in batch_results for r in batch]
    stops = {k: sum(s[k] for _, s in batch_results) for k in ('gate', 'shift')}
    min_response = fit['min_response']
    if debug:
        print(f"Xcorr results: {len(results)} with response > {min_response}; skipped, re-centring stopped: "
              f"{stops['gate']} pass not accepted, {stops['shift']} offset beyond {fit['patch_size'] // 8} px")

    # Use shared fitoffset function with full radar extent for normalization
    corrections = xcorr_fitoffset(results, nx=fit['nx'], ny=fit['ny'], rank=fit['rank'], debug=debug)

    # a date without an alignment keeps its geometry: the warning names the scene, its date, the counts
    if corrections is None:
        if len(results) < XCORR_MIN_PATCHES:
            found = f'{len(results)} of the {fit["n_patches"]} patches inside both SLCs are accepted (response > {min_response})'
        else:
            found = f'the offsets of the {len(results)} accepted patches (response > {min_response}) could not be fitted, not enough of them are valid'
        print(_xcorr_area_warning(fit['scene'], fit['start'], fit['patch_size'], found))
        return None
    if corrections['stderr'] > XCORR_STDERR_WARNING:
        print(f"WARNING: {fit['scene']} ({pd.Timestamp(fit['start']).strftime('%Y-%m-%d')}): the {corrections['patches']} accepted "
              f"patches of the xcorr window {fit['patch_size']}x{fit['patch_size']} disagree, the alignment has a standard error of "
              f"{corrections['stderr']:.2f} pixels. Check the coherence of this date, or leave it out.")

    if debug:
        print(f"Xcorr fitoffset result:")
        print(f"  ashift={corrections['ashift']:.4f}, stretch_a={corrections['stretch_a']:.8f}, a_stretch_a={corrections['a_stretch_a']:.8f}")
        print(f"  rshift={corrections['rshift']:.4f}, stretch_r={corrections['stretch_r']:.8f}, a_stretch_r={corrections['a_stretch_r']:.8f}")

    return corrections


def _align_finish(prm_rep: "PRM", prm_ref: "PRM", batch_results: list, fit: dict | None, debug: bool = False) -> "PRM":
    """
    The last step of a repeat date's alignment (align_rep, NISAR or stripmap): the xcorr correction (_xcorr_fit of the results
    of its batches) added to the geometry offsets of prm_rep, then its Doppler with the reference's earth radius.

    Parameters
    ----------
    prm_rep : PRM
        The repeat PRM with the geometry offsets (_align_rep_geometry); changed in place.
    prm_ref : PRM
        The reference PRM (its earth_radius).
    batch_results : list of tuple
        The (results, stops) of every xcorr batch of the date, in the order of its tasks.
    fit : dict or None
        The fit arguments of _xcorr_tasks; None without the xcorr refinement (xcorr=None): the geometry alone.
    debug : bool, optional
        Print debug information.

    Returns
    -------
    PRM
        prm_rep, aligned.

    Examples
    --------
    >>> prm_rep = _align_finish(prm_rep, prm_ref, batch_results, fit)
    """
    import math

    xcorr_corrections = None if fit is None else _xcorr_fit(batch_results, fit, debug=debug)
    if xcorr_corrections is not None:
        # Get geometry from prm_rep
        geom_ashift = prm_rep.get('ashift') + prm_rep.get('sub_int_a')
        geom_rshift = prm_rep.get('rshift') + prm_rep.get('sub_int_r')
        geom_stretch_a = prm_rep.get('stretch_a')
        geom_stretch_r = prm_rep.get('stretch_r')
        geom_a_stretch_a = prm_rep.get('a_stretch_a')
        geom_a_stretch_r = prm_rep.get('a_stretch_r')

        # xcorr found residuals - ADD to geometry
        ashift_new = geom_ashift + xcorr_corrections['ashift']
        stretch_a_new = geom_stretch_a + xcorr_corrections['stretch_a']
        a_stretch_a_new = geom_a_stretch_a + xcorr_corrections['a_stretch_a']
        rshift_new = geom_rshift + xcorr_corrections['rshift']
        stretch_r_new = geom_stretch_r + xcorr_corrections['stretch_r']
        a_stretch_r_new = geom_a_stretch_r + xcorr_corrections['a_stretch_r']

        if debug:
            print(f"  Xcorr residuals: da={xcorr_corrections['ashift']:.4f}, dr={xcorr_corrections['rshift']:.4f}")

        # Update PRM (split into integer and fractional parts)
        prm_rep.set(
            ashift=int(ashift_new) if ashift_new >= 0 else int(ashift_new) - 1,
            sub_int_a=math.fmod(ashift_new, 1) if ashift_new >= 0 else math.fmod(ashift_new, 1) + 1,
            stretch_a=stretch_a_new,
            a_stretch_a=a_stretch_a_new,
            rshift=int(rshift_new) if rshift_new >= 0 else int(rshift_new) - 1,
            sub_int_r=math.fmod(rshift_new, 1) if rshift_new >= 0 else math.fmod(rshift_new, 1) + 1,
            stretch_r=stretch_r_new,
            a_stretch_r=a_stretch_r_new,
        )

        if debug:
            print(f"Xcorr alignment:")
            print(f"  ashift={ashift_new:.4f}, rshift={rshift_new:.4f}")
            print(f"  stretch_a={stretch_a_new:.8f}, stretch_r={stretch_r_new:.8f}")
            print(f"  a_stretch_a={a_stretch_a_new:.8f}, a_stretch_r={a_stretch_r_new:.8f}")

    # Recompute Doppler with earth_radius
    prm_rep.calc_dop_orb(prm_ref.get('earth_radius'), inplace=True, debug=debug)
    return prm_rep


def _xcorr_run(tasks: list, fit: dict | None, debug: bool = False) -> list:
    """
    Run the xcorr batch tasks of one repeat date (align_rep), then those of its other patches when the shift is not settled
    (_xcorr_rest), on a loky pool of its own (loky_pool), its workers started for the xcorr and stopped at its end; inside
    a task of a loky worker or an outer sequential configuration it changes nothing.
    The transform runs the batches of all its repeat dates in one pool instead (Stripmap_transform._align_dates_stripmap).

    Parameters
    ----------
    tasks : list
        The joblib.delayed batch tasks of _xcorr_tasks (empty without the xcorr refinement).
    fit : dict or None
        The fit arguments of _xcorr_tasks; None without the xcorr refinement.
    debug : bool, optional
        Print the decision of _xcorr_rest and the time of the batches.

    Returns
    -------
    list of tuple
        The (results, stops) of every batch run, in the order of the tasks.

    Examples
    --------
    >>> batch_results = _xcorr_run(tasks, fit)
    """
    import time
    from joblib import Parallel

    if fit is None:
        return []
    batch_results = []
    t0 = time.perf_counter()
    with loky_pool():
        if tasks:
            batch_results += Parallel(n_jobs=len(tasks))(tasks)
        rest = _xcorr_rest(batch_results, fit, debug=debug)
        if rest:
            batch_results += Parallel(n_jobs=len(rest))(rest)
    if debug:
        print(f"PROFILE: xcorr Parallel ({len(batch_results)} batches) {time.perf_counter() - t0:.3f}s")
    return batch_results


class Nisar_align(Nisar_slc):
    """
    Nisar alignment - simpler than S1 (no deramp/reramp needed).

    Nisar uses stripmap mode, so direct SLC interpolation works without
    the complex deramp/reramp procedure required for Sentinel-1 TOPS.
    """
    import numpy as np
    import xarray as xr
    import pandas as pd

    def align_ref(self, scene: str, debug: bool = False, return_slc: bool = True) -> tuple:
        """
        Process reference scene - extract PRM, orbit, and optionally SLC.

        All data is returned in-memory, no files are written.

        Parameters
        ----------
        scene : str
            Scene identifier.
        debug : bool, optional
            Enable debug mode.
        return_slc : bool, optional
            If True, load and return SLC data. If False, only return PRM.

        Returns
        -------
        tuple
            (prm, slc_data, None) or (prm, None, None) if return_slc=False.
            Third element (reramp_params) is always None for Nisar (no TOPS deramp).
        """
        if return_slc:
            prm_dict, orbit_df, slc_data, _ = self._make_scene(scene, mode=2)
            prm = PRM()
            prm.set(**prm_dict)
            prm.orbit_df = orbit_df
            prm.calc_dop_orb(inplace=True, debug=debug)
            return prm, slc_data, None  # No reramp_params for Nisar

        prm, orbit_df = self._make_scene(scene, mode=0, debug=debug)
        prm.calc_dop_orb(inplace=True, debug=debug)
        return prm, None, None  # No slc_data, no reramp_params for Nisar

    def align_rep(self, scene_rep: str, scene_ref: str, prm_ref: "PRM",
                  degrees: float = 12.0 / 3600, debug: bool = False,
                  return_slc: bool = True,
                  xcorr: tuple | int | None = (256, 256), n_jobs: int | None = None,
                  xcorr_min_response: float = 0.2) -> tuple:
        """
        Process and align secondary scene to reference.

        For Nisar stripmap mode, alignment is simpler - no deramp/reramp needed.
        Returns SLC with alignment offsets stored in the PRM. The joblib workers of its SAT_llt2rat and xcorr steps stay
        alive for the next call; Nisar_transform.transform releases them when it ends.

        Parameters
        ----------
        scene_rep : str
            Secondary scene identifier.
        scene_ref : str
            Reference scene identifier (used for DEM geometry).
        prm_ref : PRM
            Reference PRM object (from align_ref) with Doppler parameters.
        degrees : float, optional
            Degrees per pixel resolution for the coarse DEM.
        debug : bool, optional
            Enable debug mode.
        return_slc : bool, optional
            If True, load and return SLC data. If False, only return PRM.
        xcorr : tuple, int or None, optional
            Xcorr window (square patch) in pixels, as (height, width) or one int; the height sets the size.
            Default (256, 256). Grid is auto-computed over the whole SLC file: band A every other window, band B
            touching windows, 2x denser on an axis the file covers at most 1/2 of its full frame and 4x at most
            1/4 (never closer than half the window); each accepted patch is re-centred 3 times, and a patch
            whose re-centring stops early is skipped. The correction is bilinear on a full frame (over 1/2 of the
            frame on both axes) and a constant shift on a crop; on a crop every 4th patch on each axis is measured
            first, and the others only when these do not settle the shift.
            When the SLC area is too small for the window (fewer than 8 patches inside both SLCs, or fewer than 8
            accepted), the date keeps the position of its orbit, with a WARNING that names it: its amplitude is good, check
            it before InSAR. A smaller window (xcorr=192 or xcorr=128) or input files covering a larger area can align it.
            None disables the refinement: the geometry alone is not accurate for NISAR.
        n_jobs : int or None, optional
            Number of parallel workers of the geometry offsets (SAT_llt2rat) and the xcorr.
            None or -1 (default): all cores.
        xcorr_min_response : float, optional
            Minimum correlation response threshold. Default 0.2 matches GMTSAR's SNR=20.

        Returns
        -------
        tuple
            (prm, slc_data, None) or (prm, None) if return_slc=False
        """
        # the geometry offsets and the xcorr batch tasks, the batches, the fit: the transform runs the batches of all its
        # repeat dates in one pool (Stripmap_transform._align_dates_stripmap)
        prm_rep, slc_data, tasks, fit = self._align_rep_geometry(scene_rep, scene_ref, prm_ref, degrees=degrees, debug=debug,
                                                                 return_slc=return_slc, xcorr=xcorr, n_jobs=n_jobs,
                                                                 xcorr_min_response=xcorr_min_response)
        batch_results = _xcorr_run(tasks, fit, debug=debug)
        prm_rep = _align_finish(prm_rep, prm_ref, batch_results, fit, debug=debug)
        return prm_rep, slc_data, None  # No reramp_params for Nisar

    def _align_rep_geometry(self, scene_rep: str, scene_ref: str, prm_ref: "PRM",
                            degrees: float = 12.0 / 3600, debug: bool = False,
                            return_slc: bool = True,
                            xcorr: tuple | int | None = (256, 256), n_jobs: int | None = None,
                            xcorr_min_response: float = 0.2) -> tuple:
        """
        The first step of align_rep: the geometry offsets of a repeat scene (SAT_llt2rat of both dates, the bilinear fit) and
        the tasks of its xcorr batches (_xcorr_tasks). align_rep runs the tasks (_xcorr_run) and the fit (_align_finish).

        Parameters
        ----------
        scene_rep, scene_ref, prm_ref, degrees, debug, return_slc, xcorr, n_jobs, xcorr_min_response
            As align_rep.

        Returns
        -------
        tuple
            (prm_rep, slc_data, tasks, fit): the PRM with the geometry offsets, the SLC (None if return_slc=False), the
            joblib.delayed xcorr batch tasks and the fit arguments of _xcorr_tasks ([] and None with xcorr=None).

        Examples
        --------
        >>> prm_rep, _, tasks, fit = nisar._align_rep_geometry(scene_rep, scene_ref, prm_ref, return_slc=False)
        """
        import numpy as np

        earth_radius = prm_ref.get('earth_radius')

        # Prepare coarse DEM for alignment using REFERENCE scene geometry
        topo_llt = self._get_topo_llt(scene_ref, degrees=degrees)

        # Extract PRM and orbit for secondary scene (mode=0, no SLC yet)
        prm_rep, orbit_df = self._make_scene(scene_rep, mode=0, debug=debug)
        # its values as read, before calc_dop_orb below adds the orbit values (the PRM of the result is built from them)
        prm_dict = {k: v for k, v in prm_rep.df.itertuples()}

        # A copy of the reference PRM for SAT_llt2rat: calc_dop_orb must not change the caller's prm_ref.
        # GMTSAR's align script shifts its clock by the line offset between the frames, which is 0 for one NISAR frame
        prm_ref_copy = PRM(prm_ref)
        prm_ref_copy.orbit_df = prm_ref.orbit_df
        prm_ref_copy.calc_dop_orb(earth_radius, inplace=True, debug=debug)

        # Compute offset from reference to secondary
        tmpm_dat = prm_ref_copy.SAT_llt2rat(coords=topo_llt, precise=1, n_jobs=n_jobs, debug=debug)

        prm_rep.calc_dop_orb(earth_radius, inplace=True, debug=debug)
        tmp1_dat = prm_rep.SAT_llt2rat(coords=topo_llt, precise=1, n_jobs=n_jobs, debug=debug)

        # Compute r, dr, a, da, SNR table for fitoffset (vectorized)
        offset_dat0 = np.hstack([tmpm_dat, tmp1_dat])
        offset_dat = np.column_stack([
            offset_dat0[:, 0],                      # r_ref
            offset_dat0[:, 5] - offset_dat0[:, 0],  # dr = r_rep - r_ref
            offset_dat0[:, 1],                      # a_ref
            offset_dat0[:, 6] - offset_dat0[:, 1],  # da = a_rep - a_ref
            np.full(len(offset_dat0), 100.0)        # SNR
        ])

        # The extent of the reference image: the mask below is applied to the reference coordinates
        rmax = prm_ref.get('num_rng_bins')
        amax = prm_ref.get('num_lines')

        # Filter to points inside valid radar extent, with a finite offset
        from .utils_satellite import offset_valid_mask
        valid_mask = offset_valid_mask(offset_dat, rmax, amax)
        offset_dat_valid = offset_dat[valid_mask]

        # Extract PRM (and optionally SLC): without the SLC, the PRM values and the orbit read above
        if return_slc:
            prm_dict, orbit_df_new, slc_data, _ = self._make_scene(scene_rep, mode=2)
        else:
            orbit_df_new = orbit_df
            slc_data = None

        # Build PRM from dict
        prm_rep = PRM()
        prm_rep.set(**prm_dict)
        prm_rep.orbit_df = orbit_df_new

        # Apply fitoffset parameters (bilinear offset model stored in PRM)
        prm_rep.set(PRM.fitoffset(3, 3, offset_dat_valid))

        # Xcorr refinement: the patches whose offsets correct the geometry alignment
        tasks, fit = [], None
        if xcorr is not None:
            # Extract patch size from tuple
            xcorr_patch_size = xcorr[0] if isinstance(xcorr, tuple) else int(xcorr)

            if debug:
                print(f"Running xcorr refinement (patch_size={xcorr_patch_size})...")

            tasks, fit = self._xcorr_tasks(
                scene_ref, scene_rep, prm_rep,
                patch_size=xcorr_patch_size,
                n_jobs=n_jobs,
                min_response=xcorr_min_response,
                debug=debug
            )

        return prm_rep, slc_data, tasks, fit

    def _get_h5_path(self, scene: str) -> str:
        """Get HDF5 file path for a scene."""
        record = self.get_record(scene)
        return record['path'].iloc[0]

    def _get_slc_path(self, scene: str) -> str:
        """Get SLC dataset path within HDF5 file."""
        record = self.get_record(scene)
        pol = record.index.get_level_values(1)[0]
        return f'/science/LSAR/RSLC/swaths/frequency{self.frequency}/{pol}'

    def _xcorr_tasks(self, scene_ref: str, scene_rep: str, prm_rep: "PRM",
                     patch_size: int = 256,
                     n_jobs: int | None = None, min_response: float = 0.2,
                     debug: bool = False) -> tuple:
        """
        The xcorr patches of a repeat date as batch tasks, and the arguments of their fit (_xcorr_fit).

        The patches cover the whole reference SLC file. Their spacing per axis is the band's base (band A every other
        window, band B touching windows), 2x denser when the file covers at most 1/2 of its full frame on that axis
        and 2x denser again at most 1/4, never closer than half the window (utils_nisar.nisar_frame_fraction: the
        zeroDopplerTime span against the frame's span on the geolocation grid's zeroDopplerTime axis, the slantRange span
        against the grid's slantRange axis). Every patch accepted by
        cv2.phaseCorrelate is re-centred 3 times (_xcorr_recentre); a patch whose re-centring stops early is skipped
        (with debug=True the skipped counts are printed). The fit is bilinear (rank 3) on a full frame, a file
        covering more than 1/2 of its frame on both axes, and a constant shift (rank 1) on any crop.

        A constant shift needs far fewer patches than the dense grid of a crop where they correlate: the tasks of a crop are
        those of a regular subset, every XCORR_SUBSET_STEP-th grid row and column, centred on the grid; the tasks of the
        other patches (fit['rest']) run only when the subset does not settle the shift (_xcorr_rest), so a pair with few
        accepted patches keeps the whole grid. The fit uses every patch measured.

        The workers read the patches of column bands row by row through an HDF5 chunk cache of at most about
        XCORR_CACHE_BYTES per file, so each SLC chunk (512×512) is decoded once per band.

        Parameters
        ----------
        scene_ref : str
            Reference scene identifier.
        scene_rep : str
            Repeat scene identifier.
        prm_rep : PRM
            Repeat scene PRM with geometry alignment parameters.
        patch_size : int, optional
            Patch size in pixels. Default 256.
        n_jobs : int or None, optional
            Number of batches, of the subset and of the other patches: min(n_jobs, patches). None or -1 (default): all cores.
        min_response : float, optional
            Minimum correlation response threshold. Default 0.2 matches GMTSAR's SNR=20.
        debug : bool, optional
            Print debug information.

        Returns
        -------
        tuple
            (tasks, fit): the joblib.delayed _xcorr_batch task of every batch to run first, in patch order, and the fit
            arguments (_xcorr_fit: scene, start, patch_size, nx, ny, rank, n_patches, min_response; _xcorr_rest: rest, the
            tasks of the other patches, empty on a full frame).

        Examples
        --------
        >>> tasks, fit = nisar._xcorr_tasks(scene_ref, scene_rep, prm_rep, patch_size=256, n_jobs=16)
        """
        import os
        import numpy as np
        from joblib import delayed
        from .utils_nisar import nisar_frame_fraction, nisar_doppler_centroid

        if n_jobs is None or n_jobs == -1:
            n_jobs = os.cpu_count()

        # Get HDF5 paths and SLC dataset path
        h5_path1 = self._get_h5_path(scene_ref)
        h5_path2 = self._get_h5_path(scene_rep)
        slc_path = self._get_slc_path(scene_ref)

        # Get scene dimensions and chunking
        from insardev_toolkit.utils_files import h5open
        with h5open(h5_path1) as f:
            ny1, nx1 = f[slc_path].shape
            chunks1, itemsize1 = f[slc_path].chunks, f[slc_path].dtype.itemsize
        with h5open(h5_path2) as f:
            ny2, nx2 = f[slc_path].shape
            chunks2, itemsize2 = f[slc_path].chunks, f[slc_path].dtype.itemsize

        # The reference file's extent against its full frame (the grid and the fit are in its coordinates): the
        # patch density per axis, and the fit rank: bilinear on a full frame, a constant shift on any crop
        fractions = nisar_frame_fraction(h5_path1, self.frequency)
        rank = 3 if min(fractions) > 0.5 else 1
        n_rows, n_cols = grid = _xcorr_grid((ny1, nx1), patch_size, self.frequency, fractions)

        # Get geometry from prm_rep (computed by fitoffset)
        ashift = prm_rep.get('ashift') + prm_rep.get('sub_int_a')
        rshift = prm_rep.get('rshift') + prm_rep.get('sub_int_r')
        stretch_a = prm_rep.get('stretch_a')
        stretch_r = prm_rep.get('stretch_r')
        a_stretch_a = prm_rep.get('a_stretch_a')
        a_stretch_r = prm_rep.get('a_stretch_r')

        if debug:
            print(f"Xcorr refinement: {grid[0]}×{grid[1]} = {grid[0]*grid[1]} patches; the file covers "
                  f"{fractions[0]:.3f} x {fractions[1]:.3f} (azimuth x range) of its frame: rank {rank} fit")
            print(f"Geometry: ashift={ashift:.2f}, rshift={rshift:.2f}")

        # Generate patch grid
        half = patch_size // 2
        n_rows, n_cols = grid
        patches = []

        for row in range(n_rows):
            cy1 = int((row + 0.5) * ny1 / n_rows)
            for col in range(n_cols):
                cx1 = int((col + 0.5) * nx1 / n_cols)

                # Apply geometry offset - compute float position first
                cy2_float = cy1 + ashift + stretch_a * cx1 + a_stretch_a * cy1
                cx2_float = cx1 + rshift + stretch_r * cx1 + a_stretch_r * cy1

                # Truncate to integer for patch reading
                cy2 = int(cy2_float)
                cx2 = int(cx2_float)

                # Track truncation artifact - phaseCorrelate will "find" this
                # sub-pixel and we need to subtract it to get TRUE residual
                frac_a = cy2_float - cy2
                frac_r = cx2_float - cx2

                # Bounds check
                if cy1 < half or cy1 > ny1 - half:
                    continue
                if cy2 < half or cy2 > ny2 - half:
                    continue
                if cx1 < half or cx1 > nx1 - half:
                    continue
                if cx2 < half or cx2 > nx2 - half:
                    continue

                patches.append({'row': row, 'col': col, 'cy1': cy1, 'cx1': cx1, 'cy2': cy2, 'cx2': cx2,
                               'frac_a': frac_a, 'frac_r': frac_r})

        if debug:
            print(f"Valid patches: {len(patches)}")

        from .utils_satellite import XCORR_MIN_PATCHES
        # a date without an alignment keeps its geometry: the warning names the scene, its date, the counts
        start = self.get_record(scene_rep).startTime.iloc[0]
        if len(patches) < XCORR_MIN_PATCHES:
            print(_xcorr_area_warning(scene_rep, start, patch_size,
                                      f'{len(patches)} of the {n_rows}x{n_cols} grid patches fit inside both SLCs '
                                      f'({ny1}x{nx1} and {ny2}x{nx2})'))
            return [], None

        # The repeat's Doppler centroid at every repeat patch centre (the re-centring), one read of its LUT
        fdc = nisar_doppler_centroid(h5_path2, self.frequency, np.array([p['cy2'] - 0.5 for p in patches]),
                                     np.array([p['cx2'] - 0.5 for p in patches]))
        if not np.all(np.isfinite(fdc)):
            raise ValueError(f'{h5_path2}: the dopplerCentroid LUT of frequency{self.frequency} is not finite at '
                             f'{int(np.sum(~np.isfinite(fdc)))} of the {len(patches)} xcorr patches')
        for p, value in zip(patches, fdc):
            p['fdc'] = float(value)

        # Column bands, each processed row by row, narrow enough for the decoded chunks of its patch rows in flight
        # to fit XCORR_CACHE_BYTES per file (chunked files); the batches are consecutive runs of the bands
        cache, n_bands = None, 1
        if chunks1 is not None and chunks2 is not None:
            chunk_rows = -(-(patch_size + 1) // chunks1[0]) + 1
            budget_cols = XCORR_CACHE_BYTES // (chunk_rows * chunks1[0] * chunks1[1] * itemsize1)
            max_width = max(chunks1[1], (budget_cols - 2) * chunks1[1] - patch_size)
            n_bands = -(-nx1 // max_width)
            band_width = -(-nx1 // n_bands)
            cache = (_xcorr_cache((ny1, nx1), chunks1, itemsize1, patch_size, band_width),
                     _xcorr_cache((ny2, nx2), chunks2, itemsize2, patch_size, band_width))
        patches.sort(key=lambda p: (min(p['cx1'] * n_bands // nx1, n_bands - 1), p['cy1'], p['cx1']))

        # The patches measured first: all on a full frame, the centred subset on a crop
        first = [rank == 3 or all(k % XCORR_SUBSET_STEP == (n - 1) % XCORR_SUBSET_STEP // 2
                                  for k, n in ((p['row'], n_rows), (p['col'], n_cols))) for p in patches]

        # Split patches into batches for parallel processing
        # Each worker processes a batch with reused file handles
        def batch_tasks(patches):
            batch_size = max(1, -(-len(patches) // n_jobs))
            return [delayed(_xcorr_batch)(h5_path1, h5_path2, slc_path, patches[i:i+batch_size], patch_size, min_response, cache)
                    for i in range(0, len(patches), batch_size)]

        tasks = batch_tasks([p for p, f in zip(patches, first) if f])
        rest = batch_tasks([p for p, f in zip(patches, first) if not f])
        if debug:
            print(f"Xcorr batches: {len(tasks)} of {sum(first)} patches, then {len(rest)} of {len(patches) - sum(first)} when the "
                  f"shift is not settled, in {n_bands} column bands")
        fit = dict(scene=scene_rep, start=start, patch_size=patch_size, nx=nx1, ny=ny1, rank=rank,
                   n_patches=len(patches), min_response=min_response, rest=rest)
        return tasks, fit
