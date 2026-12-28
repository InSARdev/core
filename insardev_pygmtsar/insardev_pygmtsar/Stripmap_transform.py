# ----------------------------------------------------------------------------
# insardev_pygmtsar
#
# This file is part of the InSARdev project: https://github.com/AlexeyPechnikov/InSARdev
#
# Copyright (c) 2026, Alexey Pechnikov
#
# See the LICENSE file in the insardev_pygmtsar directory for license terms.
# ----------------------------------------------------------------------------
from .Satellite import FOOTPRINT_MARGIN
from .Stripmap_align import Stripmap_align
# the half window of the closest-approach search: the whole duration of the repeat record
from .utils_satellite import stripmap_record_half_window as _record_half_window
# the split of an output chunk into blocks by the radar box of their pixels (shared with insardev_ecef)
from insardev_toolkit.utils_chunks import radar_boxes as _radar_boxes
from insardev_toolkit.utils_pool import release_workers


def _date_groups(items: list, records) -> list:
    """
    The items (sceneId, polarization, scene) of a scene grouped by date and co-pol, the co-pol first.

    The items of one acquisition (the startTime of their record) share one alignment: the co-pol item (HH, VV) defines it and
    the cross-pol item of its transmit polarization (HV with HH, VH with VV) is resampled on it. A cross-pol item without its
    co-pol on that date forms a group of its own (it aligns itself). The groups come in the order of first appearance.

    Parameters
    ----------
    items : list of tuple
        The record indices (sceneId, polarization, scene), as get_repref() gives them.
    records : pandas.DataFrame
        The records (the scan's df): their startTime by the scene (index level 2).

    Returns
    -------
    list of list of tuple
        The groups, each the co-pol item first.

    Examples
    --------
    >>> import pandas as pd
    >>> records = pd.DataFrame({'startTime': [pd.Timestamp('2015-04-04 15:56:18')] * 2},
    ...                        index=pd.MultiIndex.from_tuples([('s', 'HH', 's_HH'), ('s', 'HV', 's_HV')]))
    >>> _date_groups([('s', 'HV', 's_HV'), ('s', 'HH', 's_HH')], records)
    [[('s', 'HH', 's_HH'), ('s', 'HV', 's_HV')]]
    """
    scenes = records.index.get_level_values(2)
    dates = {}
    for item in items:
        dates.setdefault(records.startTime[scenes == item[-1]].iloc[0], []).append(item)
    groups = {}
    for start, date_items in dates.items():
        held = {item[1] for item in date_items}
        for item in date_items:
            copol = item[1][0] * 2
            groups.setdefault((start, copol if copol in held else item[1]), []).append(item)
    return [sorted(group, key=lambda item: item[1][0] != item[1][1]) for group in groups.values()]


def _process_chunk_stripmap_worker(args):
    """
    Wrapper for the chunk pass of the transform (a task of the scene's chunk pool, pass B) - unpacks tuple and calls
    _process_chunk_stripmap.

    Parameters
    ----------
    args : tuple
        The arguments of _process_chunk_stripmap.

    Returns
    -------
    bool
        Whether the chunk holds a valid output cell (_process_chunk_stripmap).

    Examples
    --------
    >>> _process_chunk_stripmap_worker(chunk_args[0])
    """
    return _process_chunk_stripmap(*args)


def _process_chunk_stripmap(iy, ix, chunk_y, chunk_x, n_y, n_x,
                            outdir, pols, slc_box,
                            alignment_params, tidal_dt,
                            prm_rep_dict, prm_ref_dict,
                            baseline_params, sc_height_params,
                            num_lines, num_rng_bins,
                            scale, fill_value,
                            remove_topo_phase, topo_path=None, orbit_ref_dict=None,
                            reference_height=0.0, radar_shape=None, tide_nodes=None, doppler=None, native_ref=None,
                            native=None, radar_a0=0):
    """
    Process a single output chunk of every polarization of one date - designed for parallel execution.

    All parameters are serializable (no xarray/PRM objects) for the pool's worker processes. The workers of the chunk pass
    (a loky pool of its own per scene, started for the pass and stopped at its end) run the chunks of every date, one chunk
    at a time each, and keep no data of a chunk after it. The polarizations of the
    date share one alignment (the co-pol's): every block reads the box of each polarization from its SLC file and remaps it with the same maps, and the flat-earth, topo and
    tide phase of a block is computed once and applied to every polarization. tide_nodes are the tidal phase nodes of
    tidal_phase_nodes() (None: no tide) of the whole scene, so the chunk's values do not depend on the chunk size.

    Parameters
    ----------
    iy, ix : int
        The first output row and column of the chunk.
    chunk_y, chunk_x : int
        The processing chunk size.
    n_y, n_x : int
        The output grid size.
    outdir : str
        The scene's output directory (its precise transform).
    pols : list of tuple
        (img_path, zarr_path) of every polarization, the co-pol first.
    slc_box : callable
        The mission's box reader (the hook _slc_box): a top-level function (path, row_slice, col_slice) -> complex64.
    alignment_params : tuple or None
        (rshift, ashift, stretch_r, a_stretch_r, stretch_a, a_stretch_a) of the repeat date, None for the reference.
    tidal_dt : tuple or None
        (reference, repeat) datetimes of the tide, None without it.
    prm_rep_dict, prm_ref_dict : dict
        The PRMs of the date (its co-pol) and of the reference.
    baseline_params, sc_height_params : dict or None
        The baselines (None on the reference date: no phase) and the heights of the reference.
    num_lines, num_rng_bins : int
        The SLC size.
    scale : float
        The int16 scale (value = int16 x scale).
    fill_value : int
        The int16 fill value.
    remove_topo_phase : bool
        Remove the topographic phase (else the flat earth at reference_height).
    topo_path : str, optional
        The radar-coordinate topo (remove_topo_phase=True).
    orbit_ref_dict : dict, optional
        The reference orbit (the tide and the reference surface).
    reference_height : float, optional
        The height of the WGS84 ellipsoid of the flat earth (remove_topo_phase=False).
    radar_shape : tuple, optional
        The radar grid of compute_conversion_chunked() (remove_topo_phase=False).
    tide_nodes : optional
        The tidal phase nodes of the whole radar grid.
    doppler : float, optional
        The date's Doppler centroid in cycles per line (the hook _doppler_centroid): every SLC box is demodulated with it
        before the remap and its carrier is restored at the output positions after it. None (default): no demodulation.
    native_ref : dict, optional
        The native-geometry parameters of the reference date (the hook _native_geometry): its native-Doppler shift
        (utils_satellite.native_doppler_shift) at the transform's range is added to the transform's zero-Doppler line, and its
        range shift (native_doppler_range_shift) to the zero-Doppler bin, before the alignment of a repeat date, so both are
        image coordinates of the reference date. None (default): zero Doppler.
    native : dict, optional
        The native-geometry parameters of this date: after the remap every output pixel is multiplied by exp(i phase), phase
        = utils_satellite.native_doppler_phase at its zero-Doppler range bin of this date, the image bin less the date's
        native_doppler_range_shift, which includes the date's range-linear term
        native['range_phase_rate'] x R when present (the Envisat local oscillator drift). None (default): no term.
    radar_a0 : int, optional
        The first zero-Doppler line of the radar grid of compute_conversion_chunked() (the topo and radar_shape): 0 (default)
        for a zero-Doppler image, the first line of utils_satellite.native_doppler_lines() with native_ref.

    Returns
    -------
    bool
        Whether the chunk holds a valid output cell (a stored sample other than the fill value) of any polarization: False
        for an empty chunk.

    Examples
    --------
    >>> _process_chunk_stripmap(*chunk_args[0])
    """
    import numpy as np
    import cv2
    import zarr
    import os
    from .utils_satellite import precise_transform_dir, azimuth_demodulate, azimuth_carrier_restore

    jy = min(iy + chunk_y, n_y)
    jx = min(ix + chunk_x, n_x)

    # Load ONLY the chunk we need directly from zarr (not full arrays via xarray!): the precise transform of
    # compute_conversion_chunked (float32, NaN outside the swath), not its copy rounded for the stack
    precise_path = precise_transform_dir(outdir)
    trans_root = zarr.open_group(zarr.storage.LocalStore(precise_path), mode='r')
    azi_chunk = trans_root['azi'][iy:jy, ix:jx]
    rng_chunk = trans_root['rng'][iy:jy, ix:jx]
    del trans_root

    # An image focused at its Doppler centroid (native_ref, the hook _native_geometry): the transform's zero-Doppler line
    # and bin plus the reference date's native-Doppler shifts at its range are the reference image line and bin, the
    # coordinates the alignment below maps to the repeat image
    if native_ref is not None:
        from .utils_satellite import native_doppler_shift, native_doppler_range_shift
        # the line first: both shifts are taken at the zero-Doppler bin
        azi_chunk = (azi_chunk + native_doppler_shift(rng_chunk, native_ref)).astype(np.float32)
        rng_chunk = (rng_chunk + native_doppler_range_shift(rng_chunk, native_ref)).astype(np.float32)

    # Apply alignment offsets for repeat scenes
    # Use original azi/rng in both equations (bilinear model requires original coords)
    if alignment_params is not None:
        rshift, ashift, stretch_r, a_stretch_r, stretch_a, a_stretch_a = alignment_params
        # the original arrays themselves: nothing writes them, and both names are rebound to new arrays below
        azi_orig, rng_orig = azi_chunk, rng_chunk
        rng_chunk = (rng_orig + rshift + stretch_r * rng_orig + a_stretch_r * azi_orig).astype(np.float32)
        azi_chunk = (azi_orig + ashift + stretch_a * rng_orig + a_stretch_a * azi_orig).astype(np.float32)
        del azi_orig, rng_orig

    # The pixels with radar coordinates; nothing to read for an empty chunk
    valid_mask = np.isfinite(azi_chunk) & np.isfinite(rng_chunk)
    if not valid_mask.any():
        return False  # Empty chunk: no valid output cell

    # With a Doppler centroid f (doppler, one value for the date) the azimuth spectrum is centred on f, not on 0, and
    # LANCZOS4 passes only a band around 0: every box is demodulated with f at the absolute scene lines and the carrier is
    # restored at the output positions (azimuth_demodulate, azimuth_carrier_restore, as NISAR). With None (ALOS-2) the band
    # sits about 0 and there is no demodulation

    # Geocode the SLC block by block of the output chunk, each with the SLC box of its pixels plus the margin for the
    # interpolation (at most as many cells as the chunk has pixels, as the topo below): the box of a whole chunk can
    # span most of the swath, and its SLC copies of every parallel chunk worker would not fit in memory. Every
    # polarization is read and remapped with the same maps
    margin = 10  # pixels margin for interpolation
    proj_re = [np.full(azi_chunk.shape, np.nan, dtype=np.float32) for _ in pols]
    proj_im = [np.full(azi_chunk.shape, np.nan, dtype=np.float32) for _ in pols]
    for by0, by1, bx0, bx1, box_a0, box_a1, box_r0, box_r1 in _radar_boxes(
            azi_chunk, rng_chunk, valid_mask, num_lines, num_rng_bins, chunk_y * chunk_x):
        azi_min, azi_max = max(0, box_a0 - margin), min(num_lines, box_a1 + margin)
        rng_min, rng_max = max(0, box_r0 - margin), min(num_rng_bins, box_r1 + margin)
        if azi_max <= azi_min or rng_max <= rng_min:
            continue  # the block's pixels are outside of the scene: they stay NaN

        # Local coordinates in the SLC box, the maps of cv2.remap: the transform's azi/rng are the 0-based
        # pixel-centre line and bin, the coordinates cv2.remap reads, so no 0.5 shift (float32 minus a whole line or
        # bin: exact)
        azi_local = azi_chunk[by0:by1, bx0:bx1] - azi_min
        rng_local = rng_chunk[by0:by1, bx0:bx1] - rng_min
        if native is not None:
            # the date's native-geometry phase term exp(i phase) at the block's zero-Doppler range bins of this date, once
            # for every polarization. The zero-Doppler bin is the image bin less the range shift at the zero-Doppler bin; the
            # shift changes by less than 0.001 per bin, so the second step has converged
            from .utils_satellite import native_doppler_phase, native_doppler_range_shift
            image_bins = rng_chunk[by0:by1, bx0:bx1]
            zero_bins = image_bins - native_doppler_range_shift(image_bins, native)
            zero_bins = image_bins - native_doppler_range_shift(zero_bins, native)
            native_phase = native_doppler_phase(zero_bins, native)
            del image_bins, zero_bins
            native_cos, native_sin = np.cos(native_phase).astype(np.float32), np.sin(native_phase).astype(np.float32)
            del native_phase

        for k, (img_path, _) in enumerate(pols):
            # Read the block's SLC box of the polarization from its SLC file
            slc_chunk = slc_box(img_path, row_slice=slice(azi_min, azi_max), col_slice=slice(rng_min, rng_max))
            slc_re = slc_chunk.real.astype(np.float32)
            slc_im = slc_chunk.imag.astype(np.float32)
            del slc_chunk
            if doppler is not None:
                # times exp(-2 pi i f k) at the absolute scene lines k = azi_min .. azi_max - 1, in place, in row blocks
                azimuth_demodulate(slc_re, slc_im, doppler, azi_min)

            block_re = cv2.remap(slc_re, rng_local, azi_local,
                                 interpolation=cv2.INTER_LANCZOS4,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
            block_im = cv2.remap(slc_im, rng_local, azi_local,
                                 interpolation=cv2.INTER_LANCZOS4,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
            del slc_re, slc_im
            if doppler is not None:
                # Restore the carrier exp(2 pi i f azi) at the exact output position (the scene line azi_local + azi_min,
                # exact in float64), in row blocks
                azimuth_carrier_restore(block_re, block_im, doppler, azi_local, azi_min)
            if native is not None:
                # times exp(i phase): the image phase of the squinted range becomes the zero-Doppler phase
                block_re, block_im = (block_re * native_cos - block_im * native_sin,
                                      block_re * native_sin + block_im * native_cos)
            proj_re[k][by0:by1, bx0:bx1] = block_re
            proj_im[k][by0:by1, bx0:bx1] = block_im
            del block_re, block_im
        if native is not None:
            del native_cos, native_sin
        del azi_local, rng_local
    del azi_chunk, rng_chunk

    # cv2.remap doesn't reliably produce NaN when map values are NaN
    # Explicitly mask pixels where transform was fill (azi/rng was NaN)
    for k in range(len(pols)):
        proj_re[k][~valid_mask] = np.nan
        proj_im[k][~valid_mask] = np.nan
    del valid_mask

    # Apply topo/tidal phase if needed: the flat-earth and topographic phase of flat_earth_topo_phase() and the
    # tide of tidal_phase_radar() on the radar-coordinate topo, geocoded (linear) at each pixel's REFERENCE radar
    # coordinates -- the transform, not the repeat coordinates of the alignment above -- like S1. Block by block of
    # the output chunk, each with the radar box of its pixels (at most as many cells as the chunk has pixels), after
    # the SLC arrays are gone: the box of a whole chunk spans the full swath and would not fit in memory. The phase of a
    # block is computed once and applied to every polarization.
    # remove_topo_phase=False removes the flat earth alone, like S1: the topo is the WGS84 ellipsoid at
    # reference_height of reference_surface_topo(), its nodes on the whole radar grid (radar_shape), so each
    # block holds the whole-grid values; the tide as well
    # Skip for ref bursts: baseline_params=None → drho≈0 (no-op, avoids FP noise)
    if baseline_params is not None:
        from .utils_satellite import flat_earth_topo_phase, tidal_phase_radar
        from .PRM import PRM
        import xarray as xr

        if remove_topo_phase:
            # Load the topo from zarr, block by block below
            if topo_path is None or not os.path.exists(topo_path):
                raise FileNotFoundError(f'Topo not found: {topo_path}')
            topo_store = zarr.storage.LocalStore(topo_path)
            topo_root = zarr.open_group(topo_store, mode='r')

            # Get topo dimensions and scaling
            topo_n_azi = topo_root['topo'].shape[0]
            topo_n_rng = topo_root['topo'].shape[1]
            topo_scale = topo_root['topo'].attrs.get('scale_factor', 1.0)
            topo_fill = topo_root['topo'].attrs.get('_FillValue', 2147483647)
        else:
            # No topo: the radar grid of compute_conversion_chunked(), cell k centred on coordinate k (the 0-based
            # line and bin)
            from .utils_satellite import reference_surface_topo
            topo_store = topo_root = None
            topo_n_azi, topo_n_rng = radar_shape
            grid_a = np.arange(topo_n_azi, dtype=np.float64)
            if radar_a0 != 0:
                # the radar grid of a native-geometry image starts at its first zero-Doppler line
                grid_a += radar_a0
            grid_r = np.arange(topo_n_rng, dtype=np.float64)

        # Reconstruct PRM objects from dicts; the reference one with its orbit for the tide
        prm_rep = PRM()
        prm_rep.set(**prm_rep_dict)
        prm_ref = PRM()
        prm_ref.set(**prm_ref_dict)
        if orbit_ref_dict is not None:
            import pandas as pd
            prm_ref.orbit_df = pd.DataFrame(orbit_ref_dict)

        # Reference radar coordinates of the chunk, read again from the precise transform now that the SLC arrays
        # are gone
        trans_root = zarr.open_group(zarr.storage.LocalStore(precise_path), mode='r')
        azi_ref = trans_root['azi'][iy:jy, ix:jx]
        rng_ref = trans_root['rng'][iy:jy, ix:jx]
        del trans_root
        # the pixels with a value (the polarizations share the maps, so the co-pol's mask is every polarization's)
        need = np.isfinite(azi_ref) & np.isfinite(rng_ref) & np.isfinite(proj_re[0])

        # the cells of the radar grid: coordinate radar_a0 + k is cell k (radar_a0 is 0 for a zero-Doppler image)
        for by0, by1, bx0, bx1, topo_azi_min, topo_azi_max, topo_rng_min, topo_rng_max in _radar_boxes(
                azi_ref if radar_a0 == 0 else azi_ref - np.float32(radar_a0), rng_ref, need, topo_n_azi, topo_n_rng,
                chunk_y * chunk_x):
            if topo_root is not None:
                # Read only the block we need with proper fill handling
                topo_raw = topo_root['topo'][topo_azi_min:topo_azi_max, topo_rng_min:topo_rng_max]
                topo_data = np.where(topo_raw == topo_fill, np.nan, topo_raw * topo_scale).astype(np.float32)
                topo_a_coords = topo_root['a'][topo_azi_min:topo_azi_max]
                topo_r_coords = topo_root['r'][topo_rng_min:topo_rng_max]
                del topo_raw

                # Create minimal xarray DataArray for phase computation
                topo_chunk = xr.DataArray(
                    topo_data,
                    dims=['a', 'r'],
                    coords={'a': topo_a_coords, 'r': topo_r_coords}
                )
                del topo_data
            else:
                # The reference surface of the block (reference_surface_topo reads the coordinates only)
                topo_a_coords = grid_a[topo_azi_min:topo_azi_max]
                topo_r_coords = grid_r[topo_rng_min:topo_rng_max]
                topo_chunk = reference_surface_topo(
                    prm_ref, xr.DataArray(np.broadcast_to(np.float32(0), (topo_a_coords.size, topo_r_coords.size)),
                                          dims=['a', 'r'], coords={'a': topo_a_coords, 'r': topo_r_coords}),
                    reference_height, grid=(grid_a, grid_r))

            phase_chunk = flat_earth_topo_phase(topo_chunk, prm_rep, prm_ref,
                                                 baseline_params=baseline_params,
                                                 sc_height_params=sc_height_params)

            if tidal_dt is not None:
                # between the nodes of the whole radar grid, not the corners of the block (chunk-dependent)
                phase_chunk.values += tidal_phase_radar(topo_chunk, prm_ref, tidal_dt, nodes=tide_nodes).values

            # Geocode phase to the output block at the reference coordinates (cell k is centred on a[k])
            phase_local_a = (azi_ref[by0:by1, bx0:bx1] - topo_a_coords[0]).astype(np.float32)
            phase_local_r = (rng_ref[by0:by1, bx0:bx1] - topo_r_coords[0]).astype(np.float32)
            phase_proj = cv2.remap(phase_chunk.values.astype(np.float32, copy=False),
                                   phase_local_r, phase_local_a,
                                   interpolation=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_REPLICATE)
            del phase_chunk, phase_local_a, phase_local_r, topo_chunk, topo_a_coords, topo_r_coords

            # Apply the phase correction to every polarization
            cos_phase = np.cos(phase_proj)
            sin_phase = np.sin(phase_proj)
            del phase_proj
            for k in range(len(pols)):
                re_ = proj_re[k][by0:by1, bx0:bx1]
                im_ = proj_im[k][by0:by1, bx0:bx1]
                corrected_re = re_ * cos_phase + im_ * sin_phase
                corrected_im = im_ * cos_phase - re_ * sin_phase
                proj_re[k][by0:by1, bx0:bx1] = corrected_re
                proj_im[k][by0:by1, bx0:bx1] = corrected_im
                del re_, im_, corrected_re, corrected_im
            del cos_phase, sin_phase
        del azi_ref, rng_ref, need, topo_store, topo_root
        if not remove_topo_phase:
            del grid_a, grid_r

    # Convert to int16: a bright sample past the int16 range would wrap around, so its amplitude is clipped
    # keeping the phase (pack_complex_int16), below fill_value so a saturated sample is not read as NaN; each
    # polarization to its own zarr group (thread-safe region writes)
    from .utils_satellite import pack_complex_int16
    # a valid output cell is a stored sample other than the fill value (NaN), as S1's has_valid
    has_valid = False
    for k, (_, zarr_path) in enumerate(pols):
        re_int16, im_int16 = pack_complex_int16(proj_re[k], proj_im[k], scale, fill_value)
        proj_re[k] = proj_im[k] = None
        has_valid = has_valid or bool((re_int16 != fill_value).any() or (im_int16 != fill_value).any())
        root = zarr.open_group(store=zarr.storage.LocalStore(zarr_path), zarr_format=3, mode='r+')
        root['re'][iy:jy, ix:jx] = re_int16
        root['im'][iy:jy, ix:jx] = im_int16
        del re_int16, im_int16, root
    del proj_re, proj_im
    return has_valid


# the keys of SAT_baseline's result the chunk workers read (flat_earth_topo_phase); _align_finish_baseline adds B_perpendicular
_BASELINE_KEYS = ('baseline_start', 'baseline_center', 'baseline_end', 'alpha_start', 'alpha_center', 'alpha_end',
                  'B_offset_start', 'B_offset_center', 'B_offset_end')


def _captured(function, *args, **kwargs):
    """
    Run function(*args, **kwargs) as a step of the transform's alignment pass: under joblib's sequential backend (its
    SAT_llt2rat splits its work into the same blocks as with workers of its own and runs them in this process), with what it
    prints and the warnings it raises captured, so the caller prints and re-issues them in the order of the dates. A
    RuntimeError (a date that cannot be aligned: the xcorr's error) is returned with its traceback text, taken where it was
    raised (in the worker), so the pass raises the one of the first date in the order of the dates and shows where it came
    from; any other exception propagates.

    Parameters
    ----------
    function : callable
        The step.
    *args, **kwargs
        Its arguments.

    Returns
    -------
    tuple
        (result, text, warnings, error): the result of the step (None after a RuntimeError), what it printed, the list of
        (message, category, filename, lineno) it raised, and None or the (RuntimeError, its traceback text) of the step.

    Examples
    --------
    >>> _captured(print, 'aligned')
    (None, 'aligned\n', [], None)
    """
    import io
    import contextlib
    import traceback
    import warnings
    import joblib

    text = io.StringIO()
    result, error = None, None
    with warnings.catch_warnings(record=True) as caught, contextlib.redirect_stdout(text):
        warnings.simplefilter('always')
        with joblib.parallel_config(backend='sequential'):
            try:
                result = function(*args, **kwargs)
            except RuntimeError as e:
                error = (e, traceback.format_exc())
    return result, text.getvalue(), [(w.message, w.category, w.filename, w.lineno) for w in caught], error


def _align_finish_baseline(prm_rep, prm_ref, batch_results, fit, debug, half_window):
    """
    The last step of a repeat date in the alignment pass: the xcorr fit added to its geometry offsets (Nisar_align._align_finish),
    then its baselines (SAT_baseline of the reference with it, the closest-approach search of half_window).

    Parameters
    ----------
    prm_rep : PRM
        The repeat PRM with the geometry offsets.
    prm_ref : PRM
        The reference PRM, with its orbit.
    batch_results : list of tuple
        The (results, stops) of the date's xcorr batches, in the order of its tasks.
    fit : dict or None
        The fit arguments of _xcorr_tasks; None without the xcorr refinement.
    debug : bool
        Print debug information.
    half_window : callable
        The function giving SAT_baseline's search_half_window from the aligned PRM.

    Returns
    -------
    tuple
        (prm, baseline): prm the aligned PRM, baseline the dict of _BASELINE_KEYS and 'B_perpendicular'.

    Examples
    --------
    >>> _align_finish_baseline(prm_rep, prm_ref, batch_results, fit, False, _record_half_window)
    """
    from .Nisar_align import _align_finish

    prm = _align_finish(prm_rep, prm_ref, batch_results, fit, debug=debug)
    baseline_result = prm_ref.SAT_baseline(prm, search_half_window=half_window(prm))
    baseline = {name: baseline_result.get(name) for name in _BASELINE_KEYS + ('B_perpendicular',)}
    return prm, baseline


def _align_dates_stripmap(obj, dates, alignment_spacing, xcorr, n_jobs, debug, half_window=None):
    """
    The transform's alignment pass: the alignment and the baselines of every repeat date, on one loky pool (loky_pool).

    Three steps over the same workers, so that every worker is busy whatever the number of dates (the xcorr is most of the work
    of a date):
      1. one task per date: its geometry offsets and the tasks of its xcorr batches (obj._align_rep_geometry);
      2. one task per xcorr batch of all the dates together (the same batches as align_rep makes for one date), then those of
         the other patches of the dates whose shift is not settled (Nisar_align._xcorr_rest);
      3. one task per date: the xcorr fit and the baselines (_align_finish_baseline).
    A date's results are those of align_rep and SAT_baseline (the same batches, their results in the same order). Each step runs
    under _captured: what a date printed and warned is returned in its order (step 1, its batches, step 3). With debug=True the
    pass runs in the caller (as S1). A date that cannot be aligned (the xcorr's RuntimeError, steps 1 or 3) stops the call: the
    pass raises the error of the first such date in the order of the dates, after the dates before it are aligned (the dates
    after it are not continued), from an Exception holding the traceback text where it was raised; any other exception
    propagates. The pass carries the mission object (obj), which loky sends with cloudpickle: a mission subclass defined in a
    function or a notebook can be sent by value, the standard library's pickle cannot.

    Parameters
    ----------
    obj : Stripmap_transform or Nisar_transform
        The mission object (its _align_rep_geometry).
    dates : list of tuple
        (scene_name, scene_ref_name, prm_ref) of every repeat date: its scene of the defining polarization, that
        polarization's reference scene and the reference PRM, with its orbit.
    alignment_spacing : float
        The alignment spacing in decimal degrees (align_rep's degrees).
    xcorr : tuple, int or None
        The xcorr window of align_rep.
    n_jobs : int
        The transform's n_jobs: the workers of the pass, the blocks of SAT_llt2rat and the xcorr batches of a date.
    debug : bool
        Print debug information (captured).
    half_window : callable, optional
        The function giving SAT_baseline's search_half_window from the aligned PRM. None (default): the closest-approach
        search over the repeat record (utils_satellite.stripmap_record_half_window); the NISAR transform passes
        utils_satellite.nisar_granule_half_window.

    Returns
    -------
    list of tuple
        Per date, in the order of dates: (prm, baseline, text, warnings), prm the aligned PRM, baseline the dict of
        _BASELINE_KEYS and 'B_perpendicular'; text what the date printed; warnings the list of (message, category,
        filename, lineno) it raised.

    Examples
    --------
    >>> prm_ref = alos2.align_ref('AL2_129_4450_F4_20150404_HH', return_slc=False)[0]
    >>> _align_dates_stripmap(alos2, [('AL2_129_4450_F4_20150516_HH', 'AL2_129_4450_F4_20150404_HH', prm_ref)], 12.0 / 3600,
    ...                       (256, 256), 16, False)
    """
    import joblib
    from insardev_toolkit.utils_pool import loky_pool
    from .Nisar_align import _xcorr_rest

    if half_window is None:
        half_window = _record_half_window
    backend = 'sequential' if debug else None
    texts, caught, errors, outcomes = [''] * len(dates), [[] for _ in dates], {}, {}

    def collect(index, step):
        # a step of date `index`: its text and warnings appended in order, its RuntimeError kept; True when the step succeeded
        _, text, step_caught, error = step
        texts[index] += text
        caught[index] += step_caught
        if error is not None:
            errors.setdefault(index, error)
            return False
        return True

    with loky_pool():
        # 1. the geometry offsets and the xcorr batch tasks of every date
        steps = joblib.Parallel(n_jobs=n_jobs, backend=backend)(
            joblib.delayed(_captured)(obj._align_rep_geometry, scene_name, scene_ref_name, prm_ref,
                                      degrees=alignment_spacing, debug=debug, return_slc=False, xcorr=xcorr, n_jobs=n_jobs)
            for scene_name, scene_ref_name, prm_ref in dates)
        geometry = {}
        for index, step in enumerate(steps):
            if collect(index, step):
                prm_rep, _, tasks, fit = step[0]
                geometry[index] = (prm_rep, tasks, fit)
        del steps
        # the dates after the first one that cannot be aligned do not change the error the call stops with
        geometry = {index: value for index, value in geometry.items() if not errors or index < min(errors)}

        # 2. the xcorr batches of all the dates in one flat list, each with its date; then those of the dates not settled
        batch_results = {index: [] for index in geometry}

        def measure(pending):
            owners = [index for index, tasks in pending.items() for _ in tasks]
            batches = joblib.Parallel(n_jobs=n_jobs, backend=backend)(
                joblib.delayed(_captured)(function, *args, **kwargs)
                for tasks in pending.values() for function, args, kwargs in tasks)
            for index, step in zip(owners, batches):
                if collect(index, step):
                    batch_results[index].append(step[0])

        measure({index: tasks for index, (_, tasks, _) in geometry.items()})
        rest = {}
        for index, (_, _, fit) in geometry.items():
            step = _captured(_xcorr_rest, batch_results[index], fit, debug=debug)
            if collect(index, step):
                rest[index] = step[0]
        measure(rest)

        # 3. the fit and the baselines of every date whose batches ran, before the first one that cannot be aligned
        fitted = [index for index in geometry if not errors or index < min(errors)]
        finished = joblib.Parallel(n_jobs=n_jobs, backend=backend)(
            joblib.delayed(_captured)(_align_finish_baseline, geometry[index][0], dates[index][2], batch_results[index],
                                      geometry[index][2], debug, half_window)
            for index in fitted)
        for index, step in zip(fitted, finished):
            if collect(index, step):
                outcomes[index] = step[0]
    if errors:
        # the first date that cannot be aligned, in the order of the dates, stops the call; its cause shows where it was raised
        error, error_traceback = errors[min(errors)]
        raise error from Exception(error_traceback)
    return [outcomes[index] + (texts[index], caught[index]) for index in range(len(dates))]


def _stripmap_date_prepare(outdir, conversion_dir, prm_rep, prm_ref, pols, slc_box, scale,
                           baseline_params=None, sc_height_params=None,
                           remove_tidal_phase=True, remove_topo_phase=True,
                           n_jobs=None, debug=False,
                           reference_height=0.0, doppler=None, native_ref=None, native=None):
    """
    Prepare the chunks of one stripmap date: the zarr groups of its polarizations and the arguments of its chunk workers.

    The zarr output of every polarization is created (outdir/<scene>, the S1-rule chunks of grid_chunks), and the argument
    tuple of _process_chunk_stripmap is built for each processing chunk: the alignment, the tide (its nodes on the whole radar
    grid, once per date), the PRMs as dicts. The caller runs the tuples (_process_chunk_stripmap_worker) and then
    _stripmap_date_finalize writes the attributes.

    Parameters
    ----------
    outdir : str
        The scene's output directory.
    conversion_dir : str
        The directory of the radar-coordinate topo.
    prm_rep : PRM
        The PRM of the date (its co-pol), with the alignment offsets of a repeat date; prm_ref itself on the reference date.
    prm_ref : PRM
        The reference PRM, with its orbit.
    pols : list of dict
        {pol, scene_name, img_path, record_dict} of every polarization of the date, the co-pol first.
    slc_box : callable
        The mission's box reader (the hook _slc_box): a top-level function (path, row_slice, col_slice) -> complex64.
    scale : float
        The mission's int16 scale (the hook _int16_scale): value = int16 x scale.
    baseline_params, sc_height_params : dict, optional
        The baselines of the date (_BASELINE_KEYS, None on the reference date) and the heights of the reference.
    remove_tidal_phase, remove_topo_phase : bool, optional
        As transform().
    n_jobs : int, optional
        The number of chunk workers, for the debug text only. None or -1 (default): all cores.
    debug : bool, optional
        Print debug information.
    reference_height : float, optional
        With remove_topo_phase=False: the height of the WGS84 ellipsoid whose flat-earth phase is removed.
    doppler : float, optional
        The date's Doppler centroid in cycles per line (the hook _doppler_centroid of its PRM): the chunk workers demodulate
        the SLC with it. None (default): no demodulation.
    native_ref, native : dict, optional
        The native-geometry parameters (the hook _native_geometry) of the reference date and of this date: the chunk workers
        add the reference date's native-Doppler shifts to the zero-Doppler lines and bins of the transform and apply this date's
        native-geometry phase; the radar grid of the topo, the reference surface and the tide holds the zero-Doppler lines of
        the reference image (utils_satellite.native_doppler_lines, as compute_conversion_chunked builds it with native_ref).
        None (default): a zero-Doppler image, none of these.

    Returns
    -------
    tuple
        (chunk_args, prepared): the argument tuples of _process_chunk_stripmap, and the dict of what
        _stripmap_date_finalize needs (zarr_paths, fill_value, t0).

    Examples
    --------
    >>> chunk_args, prepared = _stripmap_date_prepare(outdir, conversion_dir, prm, prm_ref, pols, _alos2_slc_box, 2.0)
    """
    import os
    import time
    import numpy as np
    import zarr

    _t0_total = time.perf_counter()

    # Handle n_jobs=-1 (use all cores) - joblib convention
    if n_jobs is None or n_jobs == -1:
        n_jobs = os.cpu_count()
    if debug:
        print(f'Chunk parallelization: n_jobs={n_jobs}')

    # Get transform dimensions directly from zarr (no xarray overhead)
    from .utils_satellite import call_transform_dir
    trans_root = zarr.open_group(zarr.storage.LocalStore(call_transform_dir(outdir)), mode='r')
    out_y = trans_root['y'][:]
    out_x = trans_root['x'][:]
    n_y, n_x = len(out_y), len(out_x)
    del trans_root

    # Check if we need merged transform (repeat scene with alignment offsets)
    has_alignment = prm_rep.get('rshift') is not None
    if has_alignment:
        alignment_params = (
            prm_rep.get('rshift') + prm_rep.get('sub_int_r'),
            prm_rep.get('ashift') + prm_rep.get('sub_int_a'),
            prm_rep.get('stretch_r'),
            prm_rep.get('a_stretch_r'),
            prm_rep.get('stretch_a'),
            prm_rep.get('a_stretch_a')
        )
    else:
        alignment_params = None

    # Compute tidal datetime if needed (differential: ref - rep), in both modes like S1
    is_reference = prm_rep is prm_ref
    tidal_dt = None
    if remove_tidal_phase and not is_reference:
        import datetime as _dt
        def _sc_clock_to_dt(prm):
            """
            The middle time of a PRM's scene as a datetime.

            SC_clock is whole seconds (year x 1000 + 0-based day + second / 86400): only the year is read from it; the day and
            the time of day come from clock_start and clock_stop.

            Examples
            --------
            >>> _sc_clock_to_dt(prm_ref)
            """
            year = int(prm.get('SC_clock_start') // 1000)
            mid = (prm.get('clock_start') + prm.get('clock_stop')) / 2.0
            return _dt.datetime(year, 1, 1) + _dt.timedelta(days=mid)
        tidal_dt = (_sc_clock_to_dt(prm_ref), _sc_clock_to_dt(prm_rep))

    # The workers rebuild the PRMs from dicts, without the orbit: tidal_phase_radar() and reference_surface_topo()
    # need the reference one
    orbit_ref_dict = prm_ref.orbit_df.to_dict('list') if tidal_dt is not None or not remove_topo_phase else None
    topo_path = os.path.join(conversion_dir, 'topo')
    # the radar grid of compute_conversion_chunked(), for the reference surface of remove_topo_phase=False
    a_max, r_max = prm_ref.bounds()
    radar_shape = (len(np.arange(0, a_max, 1, dtype=np.float32)), len(np.arange(0, r_max, 1, dtype=np.float32)))
    # a native-geometry reference (native_ref): the radar grid holds the zero-Doppler lines its image covers
    # (utils_satellite.native_doppler_lines, as compute_conversion_chunked), from radar_a0
    radar_a0 = 0
    if native_ref is not None:
        from .utils_satellite import native_doppler_lines
        first, last = native_doppler_lines(native_ref, int(a_max))
        radar_a0, radar_shape = first, (last - first + 1, radar_shape[1])
    # The tide of the repeat dates at fixed nodes of that whole radar grid (cell k centred on radar_a0 + k, the 0-based
    # line, and on bin k), once per date: every block of every chunk interpolates the same nodes
    tide_nodes = None
    if tidal_dt is not None and baseline_params is not None:
        from .utils_satellite import tidal_phase_nodes
        tide_nodes = tidal_phase_nodes(prm_ref, tidal_dt, (np.arange(radar_shape[0], dtype=np.float64) + radar_a0,
                                                           np.arange(radar_shape[1], dtype=np.float64)))

    # value = int16 x scale, the mission's (the hook _int16_scale)
    fill_value = np.iinfo(np.int16).max

    # the stored chunks of the S1 rule (zarr_chunk_shape: at most 32 MiB of complex64, about equal) and a processing
    # chunk of 2 x 2 of them (grid_chunks): no small stripe at the end, and the workers write whole zarr chunks
    from insardev_toolkit.utils_chunks import grid_chunks
    zarr_chunks, (chunk_y, chunk_x) = grid_chunks((n_y, n_x))

    # Pre-create the zarr output of every polarization (scene_name may include sceneId prefix, use basename)
    zarr_paths = []
    for item in pols:
        zarr_path = os.path.join(outdir, os.path.basename(item['scene_name']))
        os.makedirs(zarr_path, exist_ok=True)
        root = zarr.group(store=zarr.storage.LocalStore(zarr_path), zarr_format=3, overwrite=True)
        root.create_array('re', shape=(n_y, n_x), chunks=zarr_chunks, dtype=np.int16,
                          fill_value=fill_value, overwrite=True, dimension_names=['y', 'x'])
        root.create_array('im', shape=(n_y, n_x), chunks=zarr_chunks, dtype=np.int16,
                          fill_value=fill_value, overwrite=True, dimension_names=['y', 'x'])
        del root
        zarr_paths.append(zarr_path)
    worker_pols = [(item['img_path'], zarr_path) for item, zarr_path in zip(pols, zarr_paths)]

    # SLC dimensions for bounds checking
    num_lines = prm_rep.get('num_lines')
    num_rng_bins = prm_rep.get('num_rng_bins')

    # Serialize PRM objects to dicts for the workers
    prm_rep_dict = {k: v for k, v in prm_rep.df.itertuples()}
    prm_ref_dict = {k: v for k, v in prm_ref.df.itertuples()}

    # Generate chunk indices
    chunks = [(iy, ix) for iy in range(0, n_y, chunk_y)
                       for ix in range(0, n_x, chunk_x)]
    n_chunks = len(chunks)

    if debug:
        n_chunks_y = (n_y + chunk_y - 1) // chunk_y
        n_chunks_x = (n_x + chunk_x - 1) // chunk_x
        print(f'Processing {n_chunks_y}x{n_chunks_x} = {n_chunks} chunks of {len(pols)} polarizations with n_jobs={n_jobs}')

    # Build argument tuples for the chunk workers
    chunk_args = [
        (iy, ix, chunk_y, chunk_x, n_y, n_x,
         outdir, worker_pols, slc_box,
         alignment_params, tidal_dt,
         prm_rep_dict, prm_ref_dict,
         baseline_params, sc_height_params,
         num_lines, num_rng_bins,
         scale, fill_value,
         remove_topo_phase, topo_path, orbit_ref_dict,
         reference_height, radar_shape, tide_nodes, doppler, native_ref, native, radar_a0)
        for iy, ix in chunks
    ]
    return chunk_args, dict(zarr_paths=zarr_paths, fill_value=fill_value, t0=_t0_total)


def _stripmap_date_finalize(outdir, prm_rep, prm_ref, pols, prepared, epsg, scale, path_attr, band, mission, has_valid,
                            baseline=None, remove_topo_phase=True, reference_height=0.0, native_ref=None, debug=False):
    """
    Finalize one stripmap date after its chunks: the attributes, y and x of every polarization's zarr group, consolidated.

    Parameters
    ----------
    outdir : str
        The scene's output directory.
    prm_rep : PRM
        The PRM of the date (its co-pol), with the alignment offsets of a repeat date; prm_ref itself on the reference date.
    prm_ref : PRM
        The reference PRM, with its orbit.
    pols : list of dict
        {pol, scene_name, img_path, record_dict} of every polarization of the date, the co-pol first.
    epsg : int
        The EPSG code of the output.
    scale : float
        The mission's int16 scale (the hook _int16_scale): value = int16 x scale.
    path_attr : str
        The PRM key of the path number (the hook _path_attr): the pathNumber attribute.
    band, mission : str
        The band and mission attributes (the hooks _band, _mission).
    prepared : dict
        What _stripmap_date_prepare returned for the date (zarr_paths, fill_value, t0).
    has_valid : bool
        Whether any chunk of the date holds a valid output cell.
    baseline : dict, optional
        The baselines of a repeat date (_align_finish_baseline: _BASELINE_KEYS and B_perpendicular, as SAT_baseline gives
        them); None (default) on the reference date: BPR and the baseline triples are 0.
    remove_topo_phase : bool, optional
        As transform(): the ref_height attribute is NaN (DEM mode) or reference_height.
    reference_height : float, optional
        With remove_topo_phase=False: the height of the WGS84 ellipsoid whose flat-earth phase is removed.
    native_ref : dict, optional
        The native-geometry parameters of the reference date (the hook _native_geometry): the extent of the stored geometry
        attribute follows the reference image. None (default): zero Doppler.
    debug : bool, optional
        Print debug information.

    Returns
    -------
    bool
        has_valid.

    Examples
    --------
    >>> _stripmap_date_finalize(outdir, prm, prm_ref, pols, prepared, 32718, 2.0, 'path', 'L', 'ALOS-2', True, baseline)
    """
    import os
    import time
    import numpy as np
    import pandas as pd
    import zarr
    from .PRM import PRM

    zarr_paths = prepared['zarr_paths']
    fill_value = prepared['fill_value']

    def _convert_value(v):
        """
        Convert numpy types to Python types for JSON serialization.

        Examples
        --------
        >>> _convert_value(np.float64(1.5))
        1.5
        """
        if isinstance(v, (np.integer,)):
            return int(v)
        elif isinstance(v, (np.floating,)):
            return float(v)
        elif isinstance(v, np.ndarray):
            return v.tolist()
        return v

    # the GMTSAR baseline triples (length m, angle to the horizontal deg, at the reference scene start, centre and
    # end) as SAT_baseline gives them, then BPR: one alignment, so the same on every polarization. The reference date's
    # are 0, as its BPR: SAT_baseline of a date with itself is undefined (NaN lengths from the closest-approach fit)
    triples = ('baseline_start', 'baseline_center', 'baseline_end', 'alpha_start', 'alpha_center', 'alpha_end')
    if baseline is None:
        BPR = 0.0
        baselines = dict.fromkeys(triples, 0.0)
    else:
        BPR = baseline['B_perpendicular']
        baselines = {name: _convert_value(baseline[name] + 0) for name in triples}

    # The exact radar extent polygon of the scene (the crop) from prm_ref, as S1 stores it; a native-geometry reference
    # (native_ref): the zero-Doppler lines its image covers, the extent of the data written
    from .utils_satellite import radar_extent_polygon
    geometry = radar_extent_polygon(prm_ref, native=native_ref)

    from pyproj import CRS
    spatial_ref = CRS.from_epsg(epsg).to_wkt()

    # Reload the coordinates for the groups (read directly from zarr, not xarray)
    from .utils_satellite import call_transform_dir
    trans_root = zarr.open_group(zarr.storage.LocalStore(call_transform_dir(outdir)), mode='r')
    out_y = trans_root['y'][:]
    out_x = trans_root['x'][:]
    del trans_root

    for item, zarr_path in zip(pols, zarr_paths):
        record_dict = item['record_dict']
        # the PRM of the polarization: the date's PRM with its polarization and input file
        prm_pol = PRM(prm_rep)
        prm_pol.set(polarization=item['pol'], input_file=item['img_path'])

        # Add metadata directly to zarr without loading data
        attrs = {}
        # Add PRM attributes first (technical parameters)
        for name, value in prm_pol.df.itertuples():
            if name not in ['input_file', 'SLC_file', 'led_file']:
                attrs[name] = _convert_value(value)
        # the flat-earth reference height for the downstream elevation, the same on every date, and NaN in DEM mode
        # (the grids give a residual height there; the elevation reads NaN as 0); a technical attribute, before BPR,
        # so to_dataframe() does not list it
        attrs['ref_height'] = float('nan') if remove_topo_phase else float(reference_height)
        attrs.update(baselines)
        # BPR is the cutoff point for to_dataframe
        attrs['BPR'] = BPR + 0

        # === User-facing attributes AFTER BPR (for Stack.to_dataframe) ===
        attrs['geometry'] = geometry
        attrs['pathNumber'] = attrs[path_attr]
        attrs['band'] = band
        # the record's own mission when the scan has a mission column (Envisat and ERS), as frequency; else the class hook
        attrs['mission'] = record_dict.get('mission', mission)
        # the scene's range bandwidth in MHz, carried from the scan record (ALOS-1), as NISAR's frequency
        if 'frequency' in record_dict:
            attrs['frequency'] = _convert_value(record_dict['frequency'])
        # the date's Doppler centroid and processed azimuth bandwidth (Hz) of the scan record (Envisat, ERS), per date in the
        # Stack; Stack.baseline() gives their pair differences
        for name in ('doppler', 'doppler_bandwidth'):
            if name in record_dict:
                attrs[name] = _convert_value(record_dict[name])
        attrs['flightDirection'] = record_dict['flightDirection']
        attrs['lookDirection'] = record_dict['lookDirection']
        attrs['polarization'] = item['pol']
        if 'startTime' in record_dict:
            st = record_dict['startTime']
            if isinstance(st, (pd.Timestamp, np.datetime64)):
                st = pd.Timestamp(st).strftime('%Y-%m-%d %H:%M:%S')
            attrs['startTime'] = st
        # Add burst (short scene name)
        attrs['burst'] = os.path.basename(item['scene_name'])
        # Add fullBurstID (like S1, this should be last for to_dataframe indices)
        attrs['fullBurstID'] = os.path.basename(outdir)
        attrs['spatial_ref'] = spatial_ref

        store = zarr.storage.LocalStore(zarr_path)
        root = zarr.open_group(store=store, zarr_format=3, mode='r+')
        root.attrs.update(attrs)

        y_arr = root.create_array('y', data=out_y.astype(np.float64), chunks=(len(out_y),), overwrite=True,
                                  dimension_names=['y'])
        x_arr = root.create_array('x', data=out_x.astype(np.float64), chunks=(len(out_x),), overwrite=True,
                                  dimension_names=['x'])

        # Add variable attributes
        for name in ('re', 'im'):
            root[name].attrs['scale_factor'] = scale
            root[name].attrs['add_offset'] = 0
            root[name].attrs['_FillValue'] = int(fill_value)
            root[name].attrs['_ARRAY_DIMENSIONS'] = ['y', 'x']
        y_arr.attrs['_ARRAY_DIMENSIONS'] = ['y']
        x_arr.attrs['_ARRAY_DIMENSIONS'] = ['x']

        # Consolidate metadata
        zarr.consolidate_metadata(store)
        del root, store

    if debug:
        print(f'Total time: {time.perf_counter() - prepared["t0"]:.1f}s')
    return has_valid


class Stripmap_transform(Stripmap_align):
    """
    Stripmap transform shared by the missions: the SLC geocoded as stripmap (no reramp), the polarizations of a date on one
    alignment. A mixin over Stripmap_align.

    The hooks of a mission subclass, besides those of Stripmap_align:

    - _int16_scale: the int16 scale of the stored re and im (value = int16 x scale);
    - _path_attr: the PRM key whose value is the pathNumber attribute;
    - _band, _mission: the band and mission attributes;
    - _doppler_centroid(prm) of Stripmap_align also sets the transform's demodulation: the chunk workers demodulate the date's
      SLC with its value (None: no demodulation);
    - _native_geometry(prm) of Stripmap_align also sets the transform's native geometry: the chunk workers read the image
      at the lines and bins of the reference date's native-Doppler shifts and apply the date's native-geometry phase, and the
      output extent follows the lines of the reference image (utils_satellite.compute_conversion_chunked with native), as does
      the stack's geometry attribute (utils_satellite.radar_extent_polygon with native; None: zero Doppler);
    - _date_groups(items, records): the items of a scene grouped by date, the item that defines the date's alignment first
      (a staticmethod; default the module's _date_groups: the co-pol with its cross-pol);
    - the default resolution: the subclass's transform has the mission's signature, defaults and docstring, and calls this
      transform.
    """

    _date_groups = staticmethod(_date_groups)

    def transform(self,
                  target: str,
                  ref: str,
                  resolution: tuple[int, int],
                  epsg: str | int | None = 'auto',
                  chunk: tuple[int, int] | None = None,
                  remove_topo_phase: bool = True,
                  remove_tidal_phase: bool = True,
                  reference_height: float | None = None,
                  dem_vertical_accuracy: float = 0.5,
                  alignment_spacing: float = 12.0 / 3600,
                  xcorr: tuple | int | None = (256, 256),
                  bbox: list | tuple | None = None,
                  overwrite: bool = True,
                  append: bool = False,
                  n_jobs: int | None = None,
                  scheduler: str | None = None,
                  tmpdir: str | None = None,
                  debug: bool = False):
        """
        Transform stripmap SLC data to geographic coordinates (the mission subclass's transform calls it).

        The polarizations of a date share ONE alignment: the co-pol (HH or VV) defines the date's alignment (geometry, xcorr,
        tide) and the cross-pol (HV or VH) is resampled on it, both in one pass over the date's chunks. A cross-pol without its
        co-pol on that date forms its own group and aligns itself. The closest-approach search of the baselines spans the
        whole duration of the repeat record (a crop does not carry its scene's duration), so every pair whose
        records overlap along track is solved (utils_satellite.stripmap_record_half_window).

        What cannot be used is skipped with a NOTE, as Sentinel-1 skips a burst (scene and crop footprints vary between
        dates): a scene whose reference misses the bbox (its footprint or its output grid) is skipped; a date (all its
        polarizations) with no valid output cell in the bbox (its radar data is NaN there) is removed, per date (Sentinel-1
        decides per burst); a scene with no date left is removed. Raises ValueError if the bbox overlaps no scene footprint
        (an existing target is not touched), or if no scene is left. A repeat date too little overlapping the reference to
        align (fewer xcorr patches than the fit needs) is not skipped: the call stops with a RuntimeError (see xcorr).

        Parameters
        ----------
        target : str
            The output directory where the results are saved.
        ref : str
            The reference scene date (YYYY-MM-DD).
            A scan of one date, or a scene with no repeat date, gives the reference date alone (no alignment runs).
        resolution : tuple[int, int]
            The resolution to use in meters per pixel (y, x). The mission subclass's transform gives its default.
        epsg : str|int|None, optional
            The EPSG code to use for the output data. Use 'auto' for automatic.
            With None, each scene uses the UTM zone of its own centroid.
            Geocoding is always enabled: epsg=0 (radar coordinates) is not supported and raises ValueError.
        chunk : None, optional
            Not used, kept for backward compatibility (a WARNING is printed when it is set). The stored chunks
            are those of the S1 rule and a worker processes 2 x 2 of them; rechunk a loaded stack with chunk2d().
        remove_topo_phase : bool, optional
            Remove the topographic phase from SLC data for interferometric processing. Set to False
            when creating a DEM from interferograms so the topo phase remains: the flat-earth phase of the
            WGS84 ellipsoid at reference_height (and the tide) is removed instead, like Sentinel-1.
        remove_tidal_phase : bool, optional
            Remove solid Earth tidal displacement phase.
        reference_height : float or None, optional
            Reference height (meters above WGS84 ellipsoid) for flat-earth phase removal.
            All scenes use this same value.
            Set to the elevation of your area of interest for best precision and fewer fringes.
            Default is None (sea level, i.e. 0). Only used when remove_topo_phase=False.
            Raises ValueError if set when remove_topo_phase=True.
        dem_vertical_accuracy : float, optional
            The DEM vertical accuracy in meters.
        alignment_spacing : float, optional
            The alignment spacing in decimal degrees.
        xcorr : tuple | int | None, optional
            Xcorr window (square patch) in pixels, as (height, width) or one int; the height sets the size.
            Default (256, 256). The grid covers the whole reference SLC file, every other window on each axis; each
            accepted patch is re-centred 3 times, and a patch whose re-centring stops early is skipped. The correction
            is a constant shift (rank 1). When that area is too small for the window (fewer than 8 patches inside both
            SLCs, or fewer than 8 accepted), the call stops with a RuntimeError naming the scene, the date and the counts:
            use input files covering a larger area, a smaller xcorr window (xcorr=192 or xcorr=128), or leave this date
            out. None disables the refinement: the geometry alone.
        bbox : list | tuple | None, optional
            Bounding box [lon_min, lat_min, lon_max, lat_max] in WGS84 to crop
            output grid. Useful when input data was downloaded for a subregion.
            Across 180 degrees any spelling gives the same result: continuous longitudes (179.6..180.4 or -180.4..-179.6)
            or the wrapped form (west > east, 179.6..-179.6); it is read once in its canonical frame
            (insardev_toolkit.utils_grid.normalize_bbox).
            Raises ValueError if it overlaps no scene footprint.
        overwrite : bool, optional
            Overwrite existing results. Default True: a completed target is removed and processed again, with a NOTE;
            overwrite=False keeps the completed target.
        append : bool, optional
            Append new scenes to existing results. Requires overwrite=True: the existing target is kept and extended
            (the consolidated zarr.json is written again). Every scene, date and polarization of the call that
            the target lacks is processed and added, the ones it holds are not processed again.
            Only what has no folder in the target is added, and nothing stored is replaced or compared: ref, bbox, resolution,
            epsg, DEM and the processing settings can differ between calls. What is added to a stored scene is on the grid of
            this call, and the scene keeps its transform; without a valid output cell in this call it stays as it is, with a NOTE.
            With overwrite=False an existing target is never modified and the call skips it, with or without append.
        n_jobs : int, optional
            Number of parallel workers of every internal step: the geocoding tiles, the alignment
            (SAT_llt2rat and xcorr) and the SLC chunks. None or -1 (default): all cores.
            The repeat dates are aligned in parallel, one date per worker, then the SLC chunks of every date run in
            parallel, one chunk at a time per worker (each step is a pool of joblib's loky workers of its own, started for
            the step and stopped at its end): a worker holds one processing chunk of every polarization, 2 x 2 zarr chunks of at most 32 MiB of
            complex64 each (the S1 rule): lower n_jobs to use less RAM.
        scheduler : str, optional
            Not used for stripmap (kept for API compatibility).
        tmpdir : str, optional
            Not used for stripmap (kept for API compatibility).
        debug : bool, optional
            Whether to print debug information.

        Examples
        --------
        >>> alos2.transform('stack', ref='2015-04-04', resolution=(4, 16), bbox=(-72.86, -41.51, -72.36, -41.15))
        """
        from tqdm.auto import tqdm
        import os
        import shutil
        import warnings
        from insardev_toolkit.utils_files import exists

        with warnings.catch_warnings():
            # zarr's 'Consolidated metadata is currently not part in the Zarr format 3 specification' (a ZarrUserWarning, zarr/api/
            # asynchronous.py consolidate_metadata), issued by each consolidation of the stores this call writes: expected, they are
            # written with consolidated metadata
            warnings.filterwarnings('ignore', message='Consolidated metadata is currently not part in the Zarr format 3 specification',
                                    category=UserWarning)

            if chunk is not None:
                print(f'WARNING: chunk={chunk} is ignored: the stored chunks follow the S1 rule (at most 32 MiB '
                      f'of complex64) and a worker processes 2 x 2 of them.')

            # radar-coordinate output (epsg=0) is not supported: geocoding is always enabled
            if epsg is not None and not isinstance(epsg, str) and epsg == 0:
                raise ValueError("ERROR: epsg=0 (radar coordinates) is not supported, geocoding is always enabled. "
                                 "Use epsg='auto' (default) or an explicit EPSG code.")

            # the bbox in its canonical frame, once (-180..180, or 0..360 across 180; any spelling, wrapped west > east too); the
            # error of no scene left names it as given
            bbox_given = bbox
            if bbox is not None:
                from insardev_toolkit.utils_grid import normalize_bbox
                bbox = normalize_bbox(bbox)

            # Validate reference_height vs remove_topo_phase
            if remove_topo_phase and reference_height is not None:
                raise ValueError("reference_height is only used when remove_topo_phase=False (flat-earth mode for DEM generation)")
            if reference_height is None:
                reference_height = 0.0

            # Control library threading
            # and put back when the transform ends, also on an error
            thread_vars = ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                           'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS']
            thread_vars_before = {var: os.environ.get(var) for var in thread_vars}
            try:
                for var in thread_vars:
                    os.environ[var] = '1'
                # the pools of this call start with those limits (a joblib pool left by an earlier call keeps the limits it
                # started with)
                release_workers()

                if self.DEM is None:
                    raise ValueError('ERROR: DEM is not set. Please create a new instance with a DEM.')

                if epsg is None:
                    print('NOTE: EPSG code will be computed automatically for each scene.')
                elif isinstance(epsg, str) and epsg == 'auto':
                    from .utils_satellite import get_utm_epsg
                    with warnings.catch_warnings():
                        warnings.filterwarnings('ignore', message='.*geographic CRS.*centroid.*')
                        epsgs = self.to_dataframe().centroid.apply(lambda geom: get_utm_epsg(geom.y, geom.x)).unique()
                    if len(epsgs) > 1:
                        raise ValueError(f'ERROR: Multiple UTM zones found: {", ".join(map(str, epsgs))}.')
                    epsg = epsgs[0]
                    print(f'NOTE: EPSG code computed automatically: {epsg}.')

                # Get reference and repeat scenes as groups
                refrep_dict = self.get_repref(ref=ref)
                if bbox is not None:
                    # only the scenes whose footprint meets the bbox, as S1 bursts: the scan geometry of the reference record.
                    # It is at one low height, and the image of higher terrain lies beyond it (FOOTPRINT_MARGIN)
                    footprints = [self.get_record(refs[0][-1]).geometry.iloc[0] for refs, _ in refrep_dict.values()]
                    refrep_dict = self._bbox_groups(refrep_dict, footprints, bbox, bbox_given, margin=FOOTPRINT_MARGIN, debug=debug)
                refreps = [v for v in refrep_dict.values()]

                assert not os.path.exists(target) or os.path.isdir(target)
                # overwrite=False keeps an existing target as it is, with or without append: nothing is modified or processed
                if os.path.exists(target) and not overwrite:
                    print(f'NOTE: target exists and overwrite=False: skipping, nothing is modified.')
                    return
                # a repeat date whose polarization has no reference record raises before anything is removed or written
                for scene_refs, scene_reps in refreps:
                    self._alignment_refs(scene_refs, scene_reps)
                # an orbit that cannot be used raises before anything is removed or written
                self._check_orbits(refreps, target, overwrite, append)
                if overwrite and not append and os.path.exists(target):
                    print(f'NOTE: Removing all previous results (overwrite=True is the default now; overwrite=False keeps the target).')
                    shutil.rmtree(target)

                metafile = os.path.join(target, 'zarr.json')
                if os.path.exists(target):
                    # append (overwrite=True) extends the existing target; an empty metadata file raises
                    if not exists(metafile, again='run the processing'):
                        print(f'NOTE: target processing is not completed. Continuing...')
                # the records of every scene that the target lacks: all of them in a new target. An empty metadata file of a scene
                # raises before any scene is processed. The metadata of the target lists its finished records until it is
                # written again at the end
                refreps = self._missing_records(refreps, target)
                self._clean_other_groups(refreps, target)

                def process_scene_sequential(scenes, target, debug=False):
                    """
                    Process a single scene group, one alignment per date: the repeat dates are aligned in parallel, their
                    geometry and fit one date per task and their xcorr batches all in one flat list (pass A,
                    _align_dates_stripmap), then the chunks of every date run in one pass (pass B), each pass a loky pool of
                    its own (loky_pool, n_jobs workers at most), its workers started for the pass and stopped at its end.

                    A scene whose output grid misses the bbox (NoOutputGridError) and a date with no valid output cell are
                    skipped, each with a NOTE; a scene with no date left is removed. A repeat date too little overlapping the
                    reference to align raises (its alignment task's RuntimeError): the call stops.

                    Returns
                    -------
                    bool
                        Whether the scene is kept (False: skipped, nothing of it is kept).

                    Examples
                    --------
                    >>> process_scene_sequential(refreps[0], 'stack')
                    """
                    import joblib
                    import pandas as pd
                    from insardev_toolkit.utils_pool import loky_pool
                    from .utils_satellite import NoOutputGridError
                    scene_refs, scene_reps, missing = scenes
                    sceneId = self.sceneId(scene_refs[0][-1])
                    # a finished scene takes the records it lacks
                    outdir = self._group_outdir(sceneId, missing, target)
                    if outdir is None:
                        return True  # Already done

                    # Phase 1: Compute transform - cache PRMs
                    prm_cache = {}
                    for scene_ref in scene_refs:
                        prm, _, _ = self.align_ref(scene_ref[-1], debug=debug, return_slc=False)
                        prm_cache[scene_ref[-1]] = prm

                    # the reference date's co-pol (the first item of its first group): its PRM and its record give the scene's
                    # reference transform
                    ref_scene_name = self._date_groups(scene_refs, self.df)[0][0][-1]
                    prm_ref_main = prm_cache[ref_scene_name]

                    # Compute transform and topo tile-by-tile, writing directly to zarr
                    # Never builds full arrays in memory - suitable for 12GB Colab
                    # Workers read DEM chunks from file - no full DEM in memory
                    from .utils_satellite import compute_conversion_chunked, get_utm_epsg
                    record = self.get_record(ref_scene_name)
                    conversion_dir = os.path.join(outdir, 'conversion')
                    # epsg=None: the scene's own UTM zone, from the centroid of its reference record
                    _centroid = record.geometry.iloc[0].centroid
                    scene_epsg = epsg if epsg is not None else get_utm_epsg(_centroid.y, _centroid.x)

                    try:
                        try:
                            compute_conversion_chunked(
                                prm_ref_main, self.DEM, record.geometry.iloc[0], outdir,
                                scale_factor=1 / dem_vertical_accuracy,
                                epsg=scene_epsg, resolution=resolution, bbox=bbox,
                                compute_topo=remove_topo_phase,
                                n_jobs=n_jobs, debug=debug, datum=self.dem_datum(),
                                # an image focused at its Doppler centroid: the extent of its image lines (None: zero Doppler)
                                native=self._native_geometry(prm_ref_main)
                            )
                        except NoOutputGridError:
                            # the bbox misses the output grid: the scene is skipped, nothing of it is kept, and a finished one
                            # stays as it is
                            print(f'NOTE: {sceneId} skipped: the bbox misses its output grid (no valid output cell).')
                            return self._skip_group(outdir, missing)

                        # Pre-compute SC_height
                        sc_height_cache = {}
                        for scene_ref in scene_refs:
                            scene_ref_name = scene_ref[-1]
                            prm_ref = prm_cache[scene_ref_name]
                            sc_height_result = prm_ref.SAT_baseline(prm_ref, search_half_window=_record_half_window(prm_ref))
                            sc_height_cache[scene_ref_name] = {
                                'SC_height': sc_height_result.get('SC_height'),
                                'SC_height_start': sc_height_result.get('SC_height_start'),
                                'SC_height_end': sc_height_result.get('SC_height_end')
                            }

                        # Phase 2: one alignment per date: a date's co-pol item and its cross-pol item are one group, the
                        # co-pol first (_date_groups); the group's PRM, xcorr and tide are the co-pol's. Two passes, each a
                        # loky pool of its own: A aligns the repeat dates (_align_dates_stripmap); B runs the chunks of every date
                        # kept
                        all_dates = self._date_groups(scene_reps, self.df) + self._date_groups(scene_refs, self.df)
                        alignment_refs = self._alignment_refs(scene_refs, scene_reps)
                        # the group's defining item, its reference scene, its polarizations and its date, in all_dates order
                        infos = []
                        for group in all_dates:
                            # a date is aligned on its co-pol, also when only its cross-pol is missing
                            if not any(item in missing for item in group):
                                continue
                            scene_item = group[0]
                            # the reference item of the group's defining polarization (the xcorr reads it on both dates)
                            is_reference = scene_item in scene_refs
                            scene_ref = scene_item if is_reference else alignment_refs[scene_item]
                            scene_name = scene_item[-1]
                            # the polarizations of the date: the SLC path and the record of each item
                            pols = []
                            for item in group:
                                if item not in missing:
                                    continue
                                rec = self.get_record(item[-1])
                                record_dict = {}
                                record_reset = rec.reset_index()
                                for col in record_reset.columns:
                                    val = record_reset[col].iloc[0]
                                    record_dict[col] = val.wkt if hasattr(val, 'wkt') else val
                                pols.append(dict(pol=item[1], scene_name=item[-1], img_path=rec['path'].iloc[0],
                                                 record_dict=record_dict))
                            infos.append(dict(
                                is_reference=is_reference, scene_name=scene_name, scene_ref_name=scene_ref[-1],
                                pols=pols,
                                # the date of the group (its co-pol's record), as the NOTEs name it
                                date=pd.Timestamp(self.get_record(scene_name).startTime.iloc[0]).strftime('%Y-%m-%d')))

                        # Pass A: the alignment and the baselines of every repeat group on a loky pool of its own
                        # (_align_dates_stripmap: the geometry and the fit one date per task, the xcorr batches of all the
                        # dates in one flat list; in the caller with debug=True, as S1); what a date printed and warned is
                        # shown in all_dates order
                        repeats = [info for info in infos if not info['is_reference']]
                        aligned = _align_dates_stripmap(self, [(info['scene_name'], info['scene_ref_name'],
                                                                prm_cache[info['scene_ref_name']]) for info in repeats],
                                                        alignment_spacing, xcorr, n_jobs, debug)
                        # one registry for the pass: a warning from one location is shown once, as the default filter
                        # showed it when the dates were aligned in this process
                        shown = {}
                        for info, (prm, baseline, text, caught) in zip(repeats, aligned):
                            print(text, end='')
                            for message, category, filename, lineno in caught:
                                warnings.warn_explicit(message, category, filename, lineno, registry=shown)
                            info['prm'], info['baseline'] = prm, baseline
                        del aligned

                        # Pass B: the chunks of every group (the reference groups included) in one pass
                        chunk_args = []
                        for info in infos:
                            prm_ref = prm_cache[info['scene_ref_name']]
                            if info['is_reference']:
                                prm = info['prm'] = prm_ref
                                baseline_params = None
                            else:
                                prm = info['prm']
                                baseline_params = {name: info['baseline'][name] for name in _BASELINE_KEYS}
                            date_args, info['prepared'] = _stripmap_date_prepare(
                                outdir, conversion_dir, prm, prm_ref, info['pols'],
                                slc_box=self._slc_box, scale=self._int16_scale,
                                baseline_params=baseline_params,
                                sc_height_params=sc_height_cache[info['scene_ref_name']],
                                remove_tidal_phase=remove_tidal_phase,
                                remove_topo_phase=remove_topo_phase,
                                n_jobs=n_jobs, debug=debug,
                                reference_height=reference_height,
                                doppler=self._doppler_centroid(prm),
                                native_ref=self._native_geometry(prm_ref),
                                native=self._native_geometry(prm))
                            info['chunks'] = slice(len(chunk_args), len(chunk_args) + len(date_args))
                            chunk_args += date_args
                        # the chunk tasks run on a loky pool of their own (loky_pool, its workers started for the pass and
                        # stopped at its end; with n_jobs=1 in this process, joblib's rule; debug=True does not change pass
                        # B): whether each chunk holds a valid output cell
                        # a worker per chunk at most (loky starts every worker of the pool), and 2 at least, so one chunk
                        # runs in a worker too
                        with loky_pool():
                            chunk_valid = joblib.Parallel(n_jobs=min(n_jobs, max(len(chunk_args), 2)))(
                                joblib.delayed(_process_chunk_stripmap_worker)(a) for a in chunk_args)
                        del chunk_args

                        # (date, its polarizations with their zarr groups, whether they hold a valid output cell) of every group
                        # written
                        written = []
                        for info in infos:
                            has_valid = _stripmap_date_finalize(
                                outdir, info['prm'], prm_cache[info['scene_ref_name']], info['pols'], info['prepared'],
                                scene_epsg, self._int16_scale, self._path_attr, self._band, self._mission,
                                any(chunk_valid[info['chunks']]),
                                baseline=None if info['is_reference'] else info['baseline'],
                                remove_topo_phase=remove_topo_phase, reference_height=reference_height,
                                native_ref=self._native_geometry(prm_cache[info['scene_ref_name']]), debug=debug)
                            written.append((info['date'], [(item['pol'], os.path.join(outdir, os.path.basename(item['scene_name'])))
                                                           for item in info['pols']], has_valid))
                        del chunk_valid, infos

                        # a date (all its polarizations) with no valid output cell is removed: stripmap footprints vary between
                        # dates, so it is decided per date (S1 decides per burst)
                        kept = []
                        for date in dict.fromkeys(d for d, _, _ in written):
                            if any(v for d, _, v in written if d == date):
                                kept.append(date)
                                continue
                            print(f'NOTE: {sceneId} {date} skipped: no valid output cell in the bbox (its radar data is NaN there).')
                            for _, path in [p for d, paths, _ in written if d == date for p in paths]:
                                shutil.rmtree(path)
                    finally:
                        # The radar-coordinate topo and the precise transform are temporary: only the dates above read them,
                        # and every call computes its own. The conversion directory is removed when they are done, and after a
                        # failure too
                        if os.path.isdir(conversion_dir):
                            shutil.rmtree(conversion_dir)

                    # Cleanup and consolidate
                    del prm_cache
                    # no date left (the reference included): the scene is removed, nothing of it is kept, and a finished one stays
                    # as it is
                    if not kept:
                        print(f'NOTE: {sceneId} skipped: no valid output cell in the bbox (its radar data is NaN there).')
                        return self._skip_group(outdir, missing)
                    self.consolidate_metadata(outdir)
                    return True

                n_scenes = len(refreps)
                # the dates of the first scene: its date groups (the polarizations of a date are one group)
                n_dates = len(self._date_groups(refreps[0][2], self.df))

                # n_jobs of every internal step (tiles, alignment and xcorr, chunks); None or -1: all cores
                if n_jobs is None or n_jobs == -1:
                    n_jobs = os.cpu_count()
                print(f'NOTE: Processing {n_scenes} scene(s), {n_dates} dates, chunks parallel with n_jobs={n_jobs}')
                valid_scenes = []
                for scenes in tqdm(refreps, desc='Transforming SLC...'.ljust(25)):
                    valid_scenes.append(process_scene_sequential(scenes, target, debug=debug))

                # the scenes with no valid output cell were skipped (each with a NOTE): when none is left, the call raises
                skipped = [self.sceneId(scenes[0][0][-1]) for scenes, valid in zip(refreps, valid_scenes) if not valid]
                if refreps and len(skipped) == len(refreps):
                    where = f'bbox {list(bbox_given)}' if bbox is not None else 'the output grid'
                    raise ValueError(f'ERROR: {where} has no valid output cell in any scene: {", ".join(skipped)}.')

                # Consolidate zarr metadata
                self.consolidate_metadata(target)
                # the idle joblib workers keep their memory: stop them, the next parallel step starts its own
                release_workers()
            finally:
                for var, value in thread_vars_before.items():
                    if value is None:
                        os.environ.pop(var, None)
                    else:
                        os.environ[var] = value
