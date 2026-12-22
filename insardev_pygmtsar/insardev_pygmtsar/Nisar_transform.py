# ----------------------------------------------------------------------------
# insardev_pygmtsar
#
# This file is part of the InSARdev project: https://github.com/AlexeyPechnikov/InSARdev
#
# Copyright (c) 2025, Alexey Pechnikov
#
# See the LICENSE file in the insardev_pygmtsar directory for license terms.
# ----------------------------------------------------------------------------
# two bbox crops of one NISAR frame can differ on the REFERENCE date by at most 0.0036 rad
# on 0.049 % of the common pixels (2,157 of 4,423,870 measured). The one quantity on this path that
# depends on the crop is the Doppler centroid, taken at the centre of the crop's own radar extent
# (nisar_doppler_centroid, called in _nisar_date_prepare). The link between it and the
# unequal pixels is not proven. A bit-reproducibility difference between crops, not an accuracy defect,
# but it can affect tests that compare crops.
from .Nisar_align import Nisar_align
from .utils_satellite import nisar_granule_half_window as _granule_half_window
from .Stripmap_transform import _date_groups, _align_group_stripmap, _BASELINE_KEYS
# the split of an output chunk into blocks by the radar box of their pixels (shared with insardev_ecef)
from insardev_toolkit.utils_chunks import radar_boxes as _radar_boxes
from insardev_toolkit.utils_pool import release_workers


def _process_chunk_nisar_worker(args):
    """Wrapper for the chunk pass of the transform (a task of the scene's chunk pool, pass B) - unpacks tuple and calls
    _process_chunk_nisar."""
    return _process_chunk_nisar(*args)


def _process_chunk_nisar(iy, ix, chunk_y, chunk_x, n_y, n_x,
                         outdir, zarr_path,
                         h5_path, pol, frequency,
                         alignment_params, tidal_dt,
                         prm_rep_dict, prm_ref_dict,
                         baseline_params, sc_height_params,
                         num_lines, num_rng_bins,
                         scale, fill_value,
                         remove_topo_phase, topo_path=None, orbit_ref_dict=None,
                         reference_height=0.0, radar_shape=None, doppler=None, tide_nodes=None):
    """
    Process a single output chunk - designed for parallel execution.

    All parameters are serializable (no xarray/PRM objects) for the pool's worker processes. The workers of the chunk
    pass (a loky pool of its own per scene, started for the pass and stopped at its end) run the chunks of every date, one
    chunk at a time each, and keep no data of a chunk after it.

    IMPORTANT: Uses zarr directly (not xarray) to avoid loading full arrays.

    doppler is the date's Doppler centroid of the demodulation (cycles per line) and tide_nodes the tidal phase
    nodes of tidal_phase_nodes() (None: no tide), both of the whole scene, so the chunk's values do not depend on
    the chunk size.
    """
    import numpy as np
    import cv2
    import zarr
    import os
    from .utils_nisar import nisar_slc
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

    # The azimuth spectrum of the RSLC is centred on its Doppler centroid f (about 0.63 cycles per line), not on 0,
    # and LANCZOS4 passes only a band around 0: the lines are demodulated with the date's f (doppler, one value for
    # the scene) and the carrier is restored at the output position below. Both carriers are taken at the absolute
    # scene line, and the products are formed part by part in float32, so every sample and output pixel gets the
    # same values in any chunk (an f per chunk and a carrier from the chunk's first line made the SLC depend on the
    # chunk size)
    assert doppler is not None, 'ERROR: the Doppler centroid of the date is required'

    # Geocode the SLC block by block of the output chunk, each with the SLC box of its pixels plus the margin for the
    # interpolation (at most as many cells as the chunk has pixels, as the topo below): the box of a whole chunk can
    # span most of the swath, and its SLC copies of every parallel chunk worker would not fit in memory. With the
    # carriers at the absolute scene line every output pixel gets the values of one SLC read of the whole chunk
    margin = 10  # pixels margin for interpolation
    proj_re = np.full(azi_chunk.shape, np.nan, dtype=np.float32)
    proj_im = np.full(azi_chunk.shape, np.nan, dtype=np.float32)
    for by0, by1, bx0, bx1, box_a0, box_a1, box_r0, box_r1 in _radar_boxes(
            azi_chunk, rng_chunk, valid_mask, num_lines, num_rng_bins, chunk_y * chunk_x):
        azi_min, azi_max = max(0, box_a0 - margin), min(num_lines, box_a1 + margin)
        rng_min, rng_max = max(0, box_r0 - margin), min(num_rng_bins, box_r1 + margin)
        if azi_max <= azi_min or rng_max <= rng_min:
            continue  # the block's pixels are outside of the scene: they stay NaN

        # Read the block's SLC box from HDF5
        slc_chunk = nisar_slc(h5_path, pol=pol, frequency=frequency,
                              row_slice=slice(azi_min, azi_max),
                              col_slice=slice(rng_min, rng_max))

        # Local coordinates in the SLC box, the maps of cv2.remap: the transform's azi/rng are the 0-based
        # pixel-centre line and bin (zeroDopplerTime[i] and slantRange[j] are the centres of line i and bin j), the
        # coordinates cv2.remap reads, so no 0.5 shift, as S1 (float32 minus a whole line or bin: exact)
        azi_local = azi_chunk[by0:by1, bx0:bx1] - azi_min
        rng_local = rng_chunk[by0:by1, bx0:bx1] - rng_min

        # Geocode SLC box
        slc_re = slc_chunk.real.astype(np.float32)
        slc_im = slc_chunk.imag.astype(np.float32)
        del slc_chunk

        # times exp(-2 pi i f k) at the absolute scene lines k = azi_min .. azi_max - 1, in place, in row blocks
        azimuth_demodulate(slc_re, slc_im, doppler, azi_min)

        block_re = cv2.remap(slc_re, rng_local, azi_local,
                             interpolation=cv2.INTER_LANCZOS4,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
        block_im = cv2.remap(slc_im, rng_local, azi_local,
                             interpolation=cv2.INTER_LANCZOS4,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
        del slc_re, slc_im, rng_local

        # Restore the carrier exp(2 pi i f azi) at the exact output position (the scene line azi_local + azi_min,
        # exact in float64), in row blocks
        azimuth_carrier_restore(block_re, block_im, doppler, azi_local, azi_min)
        proj_re[by0:by1, bx0:bx1] = block_re
        proj_im[by0:by1, bx0:bx1] = block_im
        del azi_local, block_re, block_im
    del azi_chunk, rng_chunk

    # cv2.remap doesn't reliably produce NaN when map values are NaN
    # Explicitly mask pixels where transform was fill (azi/rng was NaN)
    proj_re[~valid_mask] = np.nan
    proj_im[~valid_mask] = np.nan
    del valid_mask

    # Apply topo/tidal phase if needed: the flat-earth and topographic phase of flat_earth_topo_phase() and the
    # tide of tidal_phase_radar() on the radar-coordinate topo, geocoded (linear) at each pixel's REFERENCE radar
    # coordinates -- the transform, not the repeat coordinates of the alignment above -- like S1. Block by block of
    # the output chunk, each with the radar box of its pixels (at most as many cells as the chunk has pixels), after
    # the SLC arrays are gone: the box of a whole chunk spans the full swath and would not fit in memory.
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
        need = np.isfinite(azi_ref) & np.isfinite(rng_ref) & np.isfinite(proj_re)

        for by0, by1, bx0, bx1, topo_azi_min, topo_azi_max, topo_rng_min, topo_rng_max in _radar_boxes(
                azi_ref, rng_ref, need, topo_n_azi, topo_n_rng, chunk_y * chunk_x):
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

            # Apply phase correction
            cos_phase = np.cos(phase_proj)
            sin_phase = np.sin(phase_proj)
            del phase_proj

            re_ = proj_re[by0:by1, bx0:bx1]
            im_ = proj_im[by0:by1, bx0:bx1]
            corrected_re = re_ * cos_phase + im_ * sin_phase
            corrected_im = im_ * cos_phase - re_ * sin_phase
            del cos_phase, sin_phase
            proj_re[by0:by1, bx0:bx1] = corrected_re
            proj_im[by0:by1, bx0:bx1] = corrected_im
            del re_, im_, corrected_re, corrected_im
        del azi_ref, rng_ref, need, topo_store, topo_root
        if not remove_topo_phase:
            del grid_a, grid_r

    # Convert to int16: a bright sample past the int16 range would wrap around, so its amplitude is clipped
    # keeping the phase (pack_complex_int16), below fill_value so a saturated sample is not read as NaN
    from .utils_satellite import pack_complex_int16
    re_int16, im_int16 = pack_complex_int16(proj_re, proj_im, scale, fill_value)
    del proj_re, proj_im
    # a valid output cell is a stored sample other than the fill value (NaN), as S1's has_valid
    has_valid = bool((re_int16 != fill_value).any() or (im_int16 != fill_value).any())

    # Write to zarr (thread-safe for region writes)
    store = zarr.storage.LocalStore(zarr_path)
    root = zarr.open_group(store=store, zarr_format=3, mode='r+')
    root['re'][iy:jy, ix:jx] = re_int16
    root['im'][iy:jy, ix:jx] = im_int16
    del re_int16, im_int16
    return has_valid


def _nisar_date_prepare(outdir, conversion_dir, prm_rep, prm_ref, scene_name,
                        baseline_params=None, sc_height_params=None,
                        remove_tidal_phase=True,
                        remove_topo_phase=True,
                        h5_path=None, pol=None, frequency=None,
                        n_jobs=None, debug=False,
                        reference_height=0.0):
    """
    Prepare the chunks of one NISAR item (a date's polarization): its zarr group and the arguments of its chunk workers.

    The zarr output is created (outdir/<scene>, the S1-rule chunks of grid_chunks), the Doppler centroid of the
    demodulation is read from the item's own file, and the argument tuple of _process_chunk_nisar is built for each
    processing chunk: the alignment, the tide (its nodes on the whole radar grid, once per item), the PRMs as dicts. The
    caller runs the tuples (_process_chunk_nisar_worker) and then _nisar_date_finalize writes the attributes.
    Suitable for large NISAR frequency A data on limited RAM systems (e.g., 12GB Colab).

    Parameters
    ----------
    outdir : str
        The scene's output directory.
    conversion_dir : str
        The directory of the radar-coordinate topo.
    prm_rep : PRM
        The PRM of the item, with the alignment offsets of a repeat date; prm_ref itself on the reference date.
    prm_ref : PRM
        The reference PRM, with its orbit.
    scene_name : str
        The item's scene: its zarr group is outdir/<basename>.
    baseline_params, sc_height_params : dict, optional
        The baselines of the date (Stripmap_transform._BASELINE_KEYS, None on the reference date) and the heights of the
        reference.
    remove_tidal_phase, remove_topo_phase : bool, optional
        As transform().
    h5_path, pol, frequency : str, optional
        The item's HDF5 file, polarization and frequency band.
    n_jobs : int, optional
        The number of chunk workers, for the debug text only. None or -1 (default): all cores.
    debug : bool, optional
        Print debug information.
    reference_height : float, optional
        With remove_topo_phase=False: the height of the WGS84 ellipsoid whose flat-earth phase is removed.

    Returns
    -------
    tuple
        (chunk_args, prepared): the argument tuples of _process_chunk_nisar, and the dict of what _nisar_date_finalize
        needs (zarr_path, scale, fill_value, t0).

    Examples
    --------
    >>> chunk_args, prepared = _nisar_date_prepare(outdir, conversion_dir, prm, prm_ref, scene_name, baseline_params,
    ...                                            sc_height_params, h5_path=h5_path, pol='HH', frequency='A')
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
    trans_path = os.path.join(outdir, 'transform')
    trans_store = zarr.storage.LocalStore(trans_path)
    trans_root = zarr.open_group(trans_store, mode='r')
    out_y = trans_root['y'][:]
    out_x = trans_root['x'][:]
    n_y, n_x = len(out_y), len(out_x)
    # the reference radar extent of the output (the transform's actual_range), for the Doppler centroid below
    azi_range = trans_root['azi'].attrs.get('actual_range')
    rng_range = trans_root['rng'].attrs.get('actual_range')
    del trans_store, trans_root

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

    # The Doppler centroid of the demodulation, one per date: the date's LUT at the centre of the output's radar
    # extent, in this date's coordinates (the alignment of the chunk workers). A value per chunk, at the centre of
    # its SLC box, made the SLC depend on the chunk size
    from .utils_nisar import nisar_doppler_centroid
    if azi_range is not None and rng_range is not None:
        azi_c, rng_c = 0.5 * (azi_range[0] + azi_range[1]), 0.5 * (rng_range[0] + rng_range[1])
    else:
        # no valid output pixel: every chunk is empty, any value does
        azi_c, rng_c = 0.5 * (prm_rep.get('num_lines') - 1), 0.5 * (prm_rep.get('num_rng_bins') - 1)
    if alignment_params is not None:
        rshift, ashift, stretch_r, a_stretch_r, stretch_a, a_stretch_a = alignment_params
        azi_c, rng_c = (azi_c + ashift + stretch_a * rng_c + a_stretch_a * azi_c,
                        rng_c + rshift + stretch_r * rng_c + a_stretch_r * azi_c)
    doppler = nisar_doppler_centroid(h5_path, frequency, azi_c, rng_c)
    if debug:
        print(f'Doppler centroid {doppler:.6f} cycles per line at line {azi_c:.1f}, bin {rng_c:.1f}')

    # Compute tidal datetime if needed (differential: ref - rep), in both modes like S1
    is_reference = prm_rep is prm_ref
    tidal_dt = None
    if remove_tidal_phase and not is_reference:
        import datetime as _dt
        def _sc_clock_to_dt(prm):
            # SC_clock is whole seconds (year x 1000 + 0-based day + second / 86400): only the year is read from it;
            # the day and the time of day come from clock_start and clock_stop.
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
    # The tide of the repeat dates at fixed nodes of that whole radar grid (cell k centred on k, the 0-based line and
    # bin), once per date: every block of every chunk interpolates the same nodes
    tide_nodes = None
    if tidal_dt is not None and baseline_params is not None:
        from .utils_satellite import tidal_phase_nodes
        tide_nodes = tidal_phase_nodes(prm_ref, tidal_dt, (np.arange(radar_shape[0], dtype=np.float64),
                                                           np.arange(radar_shape[1], dtype=np.float64)))

    # Set scale - NISAR L-band has small amplitudes, use 1e-04 like GMTSAR
    # to avoid quantization to zero (with scale=0.5, ~60% of pixels become zero)
    scale = 1e-04
    fill_value = np.iinfo(np.int16).max

    # Pre-create zarr output (scene_name may include sceneId prefix, use basename)
    zarr_path = os.path.join(outdir, os.path.basename(scene_name))
    os.makedirs(zarr_path, exist_ok=True)

    # the stored chunks of the S1 rule (zarr_chunk_shape: at most 32 MiB of complex64, about equal) and a processing
    # chunk of 2 x 2 of them (grid_chunks): no small stripe at the end, and the workers write whole zarr chunks
    from insardev_toolkit.utils_chunks import grid_chunks
    zarr_chunks, (chunk_y, chunk_x) = grid_chunks((n_y, n_x))
    store = zarr.storage.LocalStore(zarr_path)
    root = zarr.group(store=store, zarr_format=3, overwrite=True)

    root.create_array('re', shape=(n_y, n_x), chunks=zarr_chunks, dtype=np.int16,
                      fill_value=fill_value, overwrite=True, dimension_names=['y', 'x'])
    root.create_array('im', shape=(n_y, n_x), chunks=zarr_chunks, dtype=np.int16,
                      fill_value=fill_value, overwrite=True, dimension_names=['y', 'x'])
    del root, store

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
        print(f'Processing {n_chunks_y}x{n_chunks_x} = {n_chunks} chunks with n_jobs={n_jobs}')

    # Build argument tuples for the chunk workers
    chunk_args = [
        (iy, ix, chunk_y, chunk_x, n_y, n_x,
         outdir, zarr_path,
         h5_path, pol, frequency,
         alignment_params, tidal_dt,
         prm_rep_dict, prm_ref_dict,
         baseline_params, sc_height_params,
         num_lines, num_rng_bins,
         scale, fill_value,
         remove_topo_phase, topo_path, orbit_ref_dict,
         reference_height, radar_shape, doppler, tide_nodes)
        for iy, ix in chunks
    ]
    return chunk_args, dict(zarr_path=zarr_path, scale=scale, fill_value=fill_value, t0=_t0_total)


def _nisar_date_finalize(outdir, prm_rep, prm_ref, scene_name, record_dict, epsg, pol, frequency, prepared, has_valid,
                         baseline=None, remove_topo_phase=True, reference_height=0.0, debug=False):
    """
    Finalize one NISAR item (a date's polarization) after its chunks: the attributes, y and x of its zarr group,
    consolidated.

    Parameters
    ----------
    outdir : str
        The scene's output directory.
    prm_rep : PRM
        The PRM of the item, with the alignment offsets of a repeat date; prm_ref itself on the reference date.
    prm_ref : PRM
        The reference PRM, with its orbit.
    scene_name : str
        The item's scene: the burst attribute.
    record_dict : dict
        The item's scan record (flightDirection, lookDirection, startTime).
    epsg : int
        The EPSG code of the output.
    pol, frequency : str
        The polarization and frequency attributes.
    prepared : dict
        What _nisar_date_prepare returned for the item (zarr_path, scale, fill_value, t0).
    has_valid : bool
        Whether any chunk of the item holds a valid output cell.
    baseline : dict, optional
        The baselines of a repeat date (Stripmap_transform._align_group_stripmap: _BASELINE_KEYS and B_perpendicular, as
        SAT_baseline gives them); None (default) on the reference date: BPR and the baseline triples are 0.
    remove_topo_phase : bool, optional
        As transform(): the ref_height attribute is NaN (DEM mode) or reference_height.
    reference_height : float, optional
        With remove_topo_phase=False: the height of the WGS84 ellipsoid whose flat-earth phase is removed.
    debug : bool, optional
        Print debug information.

    Returns
    -------
    bool
        has_valid: whether the item holds a valid output cell (a stored sample other than the fill value); the caller
        removes a scene without one on any date.

    Examples
    --------
    >>> _nisar_date_finalize(outdir, prm, prm_ref, scene_name, record_dict, 32616, 'HH', 'A', prepared, True, baseline)
    """
    import os
    import time
    import numpy as np
    import pandas as pd
    import zarr

    zarr_path = prepared['zarr_path']
    scale = prepared['scale']
    fill_value = prepared['fill_value']

    # Add metadata directly to zarr without loading data
    attrs = {}

    def _convert_value(v):
        """Convert numpy types to Python types for JSON serialization."""
        if isinstance(v, (np.integer,)):
            return int(v)
        elif isinstance(v, (np.floating,)):
            return float(v)
        elif isinstance(v, np.ndarray):
            return v.tolist()
        return v

    # Add PRM attributes first (technical parameters)
    for name, value in prm_rep.df.itertuples():
        if name not in ['input_file', 'SLC_file', 'led_file']:
            attrs[name] = _convert_value(value)
    # the flat-earth reference height for the downstream elevation, the same on every date, and NaN in DEM mode
    # (the grids give a residual height there; the elevation reads NaN as 0); a technical attribute, before BPR,
    # so to_dataframe() does not list it
    attrs['ref_height'] = float('nan') if remove_topo_phase else float(reference_height)

    # the GMTSAR baseline triples (length m, angle to the horizontal deg, at the reference scene start, centre and
    # end) as SAT_baseline gives them, then BPR (this is the cutoff point for to_dataframe). The reference date's
    # are 0, as its BPR: SAT_baseline of a date with itself is undefined (NaN lengths from the closest-approach fit)
    triples = ('baseline_start', 'baseline_center', 'baseline_end', 'alpha_start', 'alpha_center', 'alpha_end')
    if baseline is None:
        BPR = 0.0
        attrs.update(dict.fromkeys(triples, 0.0))
    else:
        # the date group's baselines of the alignment pass (one SAT_baseline per group)
        BPR = baseline['B_perpendicular']
        attrs.update({name: _convert_value(baseline[name] + 0) for name in triples})
    attrs['BPR'] = BPR + 0

    # === User-facing attributes AFTER BPR (for Stack.to_dataframe) ===
    # These appear in to_dataframe() output after reversal

    # The exact radar extent polygon of the scene (the crop) from prm_ref, as S1 stores it; the catalogue record
    # carries the whole frame
    from .utils_satellite import radar_extent_polygon
    attrs['geometry'] = radar_extent_polygon(prm_ref)

    # Add pathNumber (from track)
    if 'track' in attrs:
        attrs['pathNumber'] = attrs['track']

    # Band: L-band (LSAR paths are hardcoded in Nisar_slc)
    attrs['band'] = 'L'

    # Add mission
    attrs['mission'] = 'NISAR'

    # Add frequency
    attrs['frequency'] = frequency

    # Add directions from record (already extracted from HDF5 in Nisar_slc)
    attrs['flightDirection'] = record_dict['flightDirection']
    attrs['lookDirection'] = record_dict['lookDirection']

    # Add polarization
    attrs['polarization'] = pol

    # Add startTime from record
    if 'startTime' in record_dict:
        st = record_dict['startTime']
        if isinstance(st, (pd.Timestamp, np.datetime64)):
            st = pd.Timestamp(st).strftime('%Y-%m-%d %H:%M:%S')
        attrs['startTime'] = st

    # Add burst (short scene name)
    attrs['burst'] = os.path.basename(scene_name)

    # Add fullBurstID (like S1, this should be last for to_dataframe indices)
    attrs['fullBurstID'] = os.path.basename(outdir)

    # Add spatial ref
    from pyproj import CRS
    crs = CRS.from_epsg(epsg)
    attrs['spatial_ref'] = crs.to_wkt()

    # Reload root for metadata update (after parallel writes)
    store = zarr.storage.LocalStore(zarr_path)
    root = zarr.open_group(store=store, zarr_format=3, mode='r+')
    root.attrs.update(attrs)

    # Add coordinates as zarr arrays (read directly from zarr, not xarray)
    trans_path = os.path.join(outdir, 'transform')
    trans_store = zarr.storage.LocalStore(trans_path)
    trans_root = zarr.open_group(trans_store, mode='r')
    out_y = trans_root['y'][:]
    out_x = trans_root['x'][:]
    del trans_store, trans_root

    y_arr = root.create_array('y', data=out_y.astype(np.float64), chunks=(len(out_y),), overwrite=True,
                              dimension_names=['y'])
    x_arr = root.create_array('x', data=out_x.astype(np.float64), chunks=(len(out_x),), overwrite=True,
                              dimension_names=['x'])

    # Add variable attributes
    root['re'].attrs['scale_factor'] = scale
    root['re'].attrs['add_offset'] = 0
    root['re'].attrs['_FillValue'] = int(fill_value)
    root['re'].attrs['_ARRAY_DIMENSIONS'] = ['y', 'x']

    root['im'].attrs['scale_factor'] = scale
    root['im'].attrs['add_offset'] = 0
    root['im'].attrs['_FillValue'] = int(fill_value)
    root['im'].attrs['_ARRAY_DIMENSIONS'] = ['y', 'x']

    y_arr.attrs['_ARRAY_DIMENSIONS'] = ['y']
    x_arr.attrs['_ARRAY_DIMENSIONS'] = ['x']

    # Consolidate metadata
    zarr.consolidate_metadata(store)

    if debug:
        print(f'Total time: {time.perf_counter() - prepared["t0"]:.1f}s')
    return has_valid


def _frequency_resolution(resolution, frequency):
    """The (y, x) resolution in metres of the frequency processed, from the transform's resolution argument.

    Parameters
    ----------
    resolution : dict | tuple | list | int
        A dict holds one (y, x) per frequency and must hold the frequency processed; a (y, x) tuple (or list) of two positive
        numbers applies to the frequency processed; an int n means (n, n). Anything else raises one short ValueError.
    frequency : str
        The frequency processed, 'A' or 'B'.

    Returns
    -------
    tuple
        (y, x) in metres.

    Example
    -------
    >>> _frequency_resolution({'A': (8, 8), 'B': (8, 32)}, 'B')
    (8, 32)
    >>> _frequency_resolution(8, 'A')
    (8, 8)
    """
    import numbers
    value = resolution
    if isinstance(resolution, dict):
        if frequency not in resolution:
            raise ValueError(f"resolution {resolution} has no frequency '{frequency}'")
        value = resolution[frequency]
    if isinstance(value, numbers.Integral) and not isinstance(value, bool) and value > 0:
        return (value, value)
    if isinstance(value, (tuple, list)) and len(value) == 2 and all(
            isinstance(v, numbers.Real) and not isinstance(v, bool) and v > 0 for v in value):
        return tuple(value)
    raise ValueError(f'resolution must be an int, a (y, x) tuple or a dict of them per frequency, got {resolution!r}')


class Nisar_transform(Nisar_align):
    """Nisar transform - simplified version without reramp (stripmap mode)."""
    import pandas as pd
    import xarray as xr
    import numpy as np

    def transform(self,
                  target: str,
                  ref: str,
                  frequency: str | None = None,
                  epsg: str | int | None = 'auto',
                  resolution: dict | tuple[int, int] | int = {'A': (8, 8), 'B': (8, 32)},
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
        Transform Nisar SLC data to geographic coordinates.

        The polarizations of a date share ONE alignment: the co-pol (HH or VV) defines the date's alignment (geometry, xcorr,
        tide) and the cross-pol (HV or VH) is resampled on it. A cross-pol without its co-pol on that date forms its own
        group and aligns itself.

        Parameters
        ----------
        target : str
            The output directory where the results are saved.
        ref : str
            The reference scene date (YYYY-MM-DD).
            A scan of one date, or a scene with no repeat date, gives the reference date alone (no alignment runs).
        frequency : str | None, optional
            Frequency band to process: 'A' or 'B'.
            - None: Auto-detect if files have single frequency, error if both present
            - 'A': Process frequencyA, 20 MHz or 40 MHz of range bandwidth depending on the observation mode (the mode 4005
              granules hold 40 MHz): about 7.5 m or 3.75 m slant range resolution
            - 'B': Process frequencyB, 5 MHz of range bandwidth: about 30 m slant range resolution
        epsg : str|int|None, optional
            The EPSG code to use for the output data. Use 'auto' for automatic.
            With None, each scene uses the UTM zone of its own centroid.
            Geocoding is always enabled: epsg=0 (radar coordinates) is not supported and raises ValueError.
        resolution : dict | tuple[int, int] | int, optional
            The (y, x) resolution of the output grid in meters per pixel, y north and x east: on NISAR's near-polar orbit y lies
            near the track (azimuth) and x carries the range. Default {'A': (8, 8), 'B': (8, 32)}, one (y, x) per frequency,
            changed from (8, 8) for both (and (8, 16) before): frequency B's 5 MHz bandwidth resolves about 30 m in slant range,
            so its range (x) is 4 times coarser than A's (a finer B grid costs as much as A and adds no detail). A dict must hold
            the frequency processed; a (y, x) tuple applies to the frequency processed; an int n means (n, n). Anything else
            raises ValueError.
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
            Default (256, 256). Grid is auto-computed over the whole SLC of the input files: band A every other
            window, band B touching windows, 2x denser on an axis the file covers at most 1/2 of its full frame
            and 4x at most 1/4 (never closer than half the window); each accepted patch is re-centred 3 times,
            and a patch whose re-centring stops early is skipped. The correction is bilinear on a full frame
            (over 1/2 of the frame on both axes) and a constant shift on a crop. When that area is too small for
            the window (fewer than 8 accepted patches), the repeat date is skipped with a NOTE, nothing of it
            written; a smaller window, e.g. xcorr=192 or xcorr=128, may keep it; a scene with every repeat date
            skipped keeps its reference date. None disables the refinement: the geometry alone is not accurate for
            NISAR.
        bbox : list | tuple | None, optional
            Bounding box [lon_min, lat_min, lon_max, lat_max] in WGS84 to crop
            output grid. Useful when input data was downloaded for a subregion.
            Across 180 degrees any spelling gives the same result: continuous longitudes (179.6..180.4 or -180.4..-179.6)
            or the wrapped form (west > east, 179.6..-179.6); it is read once in its canonical frame
            (insardev_toolkit.utils_grid.normalize_bbox).
            Only the scenes whose footprint overlaps it are processed (the others are skipped, with a note), as
            Sentinel-1 bursts. A scene with no valid output cell (its output grid does not meet the bbox, or its radar
            data is NaN there) is skipped with a NOTE. Raises ValueError if it overlaps no scene, or if no scene is left
            with a valid output cell.
        overwrite : bool, optional
            Overwrite existing results. Default True (it was False before): a completed target is removed and
            processed again, with a NOTE; overwrite=False keeps the completed target.
        append : bool, optional
            Append new scenes to existing results. Requires overwrite=True: the existing target is kept and extended
            (the consolidated zarr.json is written again). With overwrite=False an existing target is never modified and
            the call skips it, with or without append.
        n_jobs : int, optional
            Number of parallel workers of every internal step: the geocoding tiles, the alignment
            (SAT_llt2rat and xcorr) and the SLC chunks. None or -1 (default): all cores.
            The repeat dates are aligned in parallel, one date per worker, then the SLC chunks of every date run in
            parallel, one chunk at a time per worker (each step is a pool of joblib's loky workers of its own, started for
            the step and stopped at its end): a worker holds one processing chunk, 2 x 2 zarr
            chunks of at most 32 MiB of complex64 (the S1 rule): lower n_jobs to use less RAM.
        scheduler : str, optional
            Not used for NISAR (kept for API compatibility).
        tmpdir : str, optional
            Directory for temporary files.
        debug : bool, optional
            Whether to print debug information.
        """
        from tqdm.auto import tqdm
        import joblib
        import os
        import tempfile
        import shutil
        import warnings
        import pandas as pd
        import numpy as np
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

            # the bbox in its canonical frame, once (-180..180, or 0..360 across 180; any spelling, wrapped west > east too);
            # the messages name it as given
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

                # Get reference and repeat scenes as groups: first, so a reference date without records raises its own error
                refrep_dict = self.get_repref(ref=ref)
                records = self.to_dataframe(ref=ref)

                # Validate and determine frequency to use
                if frequency is not None:
                    if frequency not in ('A', 'B'):
                        raise ValueError(f"frequency must be 'A', 'B', or None, got '{frequency}'")
                    use_frequency = frequency
                elif self.frequency is not None:
                    # Use frequency detected during __init__
                    use_frequency = self.frequency
                else:
                    # Check what frequencies are available in input files
                    import h5py
                    from .utils_nisar import nisar_get_frequencies
                    sample_path = records['path'].iloc[0]
                    available_freqs = nisar_get_frequencies(sample_path)
                    if len(available_freqs) == 1:
                        use_frequency = available_freqs[0]
                    else:
                        raise ValueError(
                            f"Input files contain both frequencyA and frequencyB.\n"
                            f"Please specify frequency='A' or frequency='B' parameter:\n"
                            f"  frequency='A': 20MHz bandwidth (~7m resolution)\n"
                            f"  frequency='B': 5MHz bandwidth (~25m resolution)"
                        )
                # the (y, x) grid of the frequency processed (one per frequency in a dict), checked before anything is written
                resolution = _frequency_resolution(resolution, use_frequency)

                print(f'NOTE: Processing frequency{use_frequency}.')

                if epsg is None:
                    print('NOTE: EPSG code will be computed automatically for each scene.')
                elif isinstance(epsg, str) and epsg == 'auto':
                    from .utils_satellite import get_utm_epsg
                    import warnings
                    with warnings.catch_warnings():
                        warnings.filterwarnings('ignore', message='.*geographic CRS.*centroid.*')
                        epsgs = self.to_dataframe().centroid.apply(lambda geom: get_utm_epsg(geom.y, geom.x)).unique()
                    if len(epsgs) > 1:
                        raise ValueError(f'ERROR: Multiple UTM zones found: {", ".join(map(str, epsgs))}.')
                    epsg = epsgs[0]
                    print(f'NOTE: EPSG code computed automatically: {epsg}.')

                # the scenes the bbox meets (refrep_dict, read first above)
                if bbox is not None and refrep_dict:
                    # only the scenes whose footprint meets the bbox, as S1 bursts, checked before the target is touched: the
                    # footprints of the reference records read in one window (footprint_window), each moved by whole turns
                    # next to the bbox's centre
                    from shapely import affinity
                    from shapely.geometry import box
                    from insardev_toolkit.utils_grid import footprint_window, unwrap_lon
                    centre = 0.5 * (bbox[0] + bbox[2])
                    footprints = footprint_window([self.get_record(v[0][0][-1]).geometry.iloc[0] for v in refrep_dict.values()])
                    middles = [0.5 * (f.bounds[0] + f.bounds[2]) for f in footprints]
                    skipped = [key for key, f, m in zip(refrep_dict, footprints, middles) if not affinity.translate(
                        f, xoff=360.0 * round((unwrap_lon(m, centre) - m) / 360.0)).intersects(box(*bbox))]
                    if len(skipped) == len(refrep_dict):
                        raise ValueError(f'ERROR: bbox {bbox_given} does not overlap any of the {len(refrep_dict)} scenes.')
                    if skipped:
                        if debug:
                            print(f'NOTE: bbox does not overlap {len(skipped)} of {len(refrep_dict)} scenes, skipped: {", ".join(skipped)}.')
                        refrep_dict = {key: value for key, value in refrep_dict.items() if key not in skipped}
                refreps = [v for v in refrep_dict.values()]

                assert not os.path.exists(target) or os.path.isdir(target)
                # overwrite=False keeps an existing target as it is, with or without append: nothing is modified or processed
                if os.path.exists(target) and not overwrite:
                    print(f'NOTE: target exists and overwrite=False: skipping, nothing is modified.')
                    return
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
                # an empty metadata file of a scene raises before any scene is processed and before anything is removed
                for scene_refs, _ in refreps:
                    exists(os.path.join(target, self.sceneId(scene_refs[0][-1]), 'zarr.json'), again='run the processing')
                if os.path.exists(metafile):
                    os.remove(metafile)

                tmpdir_base = tmpdir if tmpdir is not None else tempfile.gettempdir()

                def process_scene_sequential(scenes, target, debug=False):
                    """Process a single scene group, one alignment per date: the repeat dates are aligned in parallel, one
                    date per task (pass A), then the chunks of every date run in one pass (pass B), each pass a loky pool
                    of its own (loky_pool, n_jobs workers), its workers started for the pass and stopped at its end.
                    Returns whether the scene is kept (False: skipped with a NOTE, nothing of it is kept), as
                    S1.transform() for a burst."""
                    import time
                    from insardev_toolkit.utils_pool import loky_pool
                    scene_refs = scenes[0]
                    scene_reps = scenes[1]
                    sceneId = self.sceneId(scene_refs[0][-1])
                    outdir = os.path.join(target, sceneId)
                    metafile_scene = os.path.join(outdir, 'zarr.json')

                    # Check if already completed
                    if os.path.exists(outdir):
                        assert os.path.isdir(outdir)
                        if exists(metafile_scene, again='run the processing'):
                            return True
                        else:
                            print(f'NOTE: {sceneId} incomplete. Removing...')
                            shutil.rmtree(outdir)

                    # Phase 1: Compute transform - cache PRMs
                    prm_cache = {}
                    for scene_ref in scene_refs:
                        prm, _, _ = self.align_ref(scene_ref[-1], debug=debug, return_slc=False)
                        prm_cache[scene_ref[-1]] = prm

                    ref_scene_name = scene_refs[0][-1]
                    prm_ref_main = prm_cache[ref_scene_name]

                    # Compute transform and topo tile-by-tile, writing directly to zarr
                    # Never builds full arrays in memory - suitable for 12GB Colab
                    # Workers read DEM chunks from file - no full DEM in memory
                    from .utils_satellite import compute_conversion_chunked, get_utm_epsg, precise_transform_dir, NoOutputGridError
                    record = self.get_record(ref_scene_name)
                    conversion_dir = os.path.join(outdir, 'conversion')
                    # epsg=None: the scene's own UTM zone, from the centroid of its reference record
                    _centroid = record.geometry.iloc[0].centroid
                    scene_epsg = epsg if epsg is not None else get_utm_epsg(_centroid.y, _centroid.x)

                    valid_dates = []
                    try:
                        compute_conversion_chunked(
                            prm_ref_main, self.DEM, record.geometry.iloc[0], outdir,
                            scale_factor=1 / dem_vertical_accuracy,
                            epsg=scene_epsg, resolution=resolution, bbox=bbox,
                            compute_topo=remove_topo_phase,
                            n_jobs=n_jobs, debug=debug, datum=self.dem_datum()
                        )

                        # Pre-compute SC_height
                        sc_height_cache = {}
                        for scene_ref in scene_refs:
                            scene_ref_name = scene_ref[-1]
                            prm_ref = prm_cache[scene_ref_name]
                            sc_height_result = prm_ref.SAT_baseline(prm_ref, search_half_window=_granule_half_window(prm_ref))
                            sc_height_cache[scene_ref_name] = {
                                'SC_height': sc_height_result.get('SC_height'),
                                'SC_height_start': sc_height_result.get('SC_height_start'),
                                'SC_height_end': sc_height_result.get('SC_height_end')
                            }

                        # Phase 2: one alignment per date: a date's co-pol item and its cross-pol item are one group, the
                        # co-pol first (_date_groups of the stripmap base); the group's PRM, xcorr and baselines are the
                        # co-pol's, and every item of the group is resampled on them. Two passes, each a loky pool of its
                        # own, as the stripmap transform: A aligns the repeat dates, one date per task; B runs the
                        # chunks of every item of every date
                        all_groups = _date_groups(scene_reps, self.df) + _date_groups(scene_refs, self.df)
                        # the group, whether it is the reference date, its defining item and that item's reference scene
                        infos = []
                        for group in all_groups:
                            scene_item = group[0]
                            # the reference item of the group's defining polarization (the xcorr reads it on both dates)
                            scene_ref = [s for s in scene_refs if s[:2] == scene_item[:2]][0]
                            infos.append(dict(group=group, is_reference=scene_item in scene_refs,
                                              scene_name=scene_item[-1], scene_ref_name=scene_ref[-1],
                                              # the date of the group (its co-pol's record), as the NOTEs name it
                                              date=pd.Timestamp(self.get_record(scene_item[-1]).startTime.iloc[0]
                                                                ).strftime('%Y-%m-%d')))

                        # Pass A carries the mission object (self), which loky sends with cloudpickle: a mission subclass
                        # defined in a function or a notebook can be sent by value, the standard library's pickle cannot.
                        # It runs on a loky pool of its own (loky_pool), its workers started for the pass and stopped at its end
                        repeats = [info for info in infos if not info['is_reference']]
                        # the alignment and the baselines of every repeat group, one task each (in the caller with debug=True,
                        # as S1), the baselines with the closest-approach search of the NISAR granule; what a task printed
                        # and warned is shown in all_groups order
                        with loky_pool():
                            aligned = joblib.Parallel(n_jobs=n_jobs, backend='sequential' if debug else None)(
                                joblib.delayed(_align_group_stripmap)(self, info['scene_name'], info['scene_ref_name'],
                                                                      prm_cache[info['scene_ref_name']], alignment_spacing,
                                                                      xcorr, n_jobs, debug, half_window=_granule_half_window)
                                for info in repeats)
                        # one registry for the pass: a warning from one location is shown once, as the default filter
                        # showed it when the dates were aligned in this process
                        shown = {}
                        for info, (outcome, text, caught) in zip(repeats, aligned):
                            print(text, end='')
                            for message, category, filename, lineno in caught:
                                warnings.warn_explicit(message, category, filename, lineno, registry=shown)
                            if outcome[0] == 'skip':
                                # too few xcorr patches fit inside both SLCs or are accepted: the date is skipped, nothing
                                # of it is written (scene and crop footprints vary between dates)
                                print(f'NOTE: {sceneId} {info["date"]} skipped: too little overlap with the reference to '
                                      f'align ({outcome[1]}).')
                                info['skip'] = True
                            else:
                                _, info['prm'], info['baseline'] = outcome
                        del aligned
                        # the skipped dates are not processed; the reference date is always kept
                        infos = [info for info in infos if not info.get('skip')]

                        # Pass B: every item of every group (the reference groups included) is prepared in group order,
                        # then the chunks of all of them run in one pass
                        items = []
                        chunk_args = []
                        for info in infos:
                            for item in info['group']:
                                scene_name = item[-1]
                                if info['is_reference']:
                                    # the reference date: each item on its own reference PRM (prm_rep is prm_ref marks it)
                                    item_ref_name = [s for s in scene_refs if s[:2] == item[:2]][0][-1]
                                    prm_ref_item = prm_cache[item_ref_name]
                                    prm_item = prm_ref_item
                                    baseline = None
                                else:
                                    item_ref_name = info['scene_ref_name']
                                    prm_ref_item = prm_cache[item_ref_name]
                                    prm_item = info['prm']
                                    baseline = info['baseline']

                                # Get HDF5 path and polarization for this scene
                                rec = self.get_record(scene_name)
                                h5_path = rec['path'].iloc[0]
                                pol = rec.index.get_level_values(1)[0]

                                # Build record dict
                                record_dict = {}
                                record_reset = rec.reset_index()
                                for col in record_reset.columns:
                                    val = record_reset[col].iloc[0]
                                    if hasattr(val, 'wkt'):
                                        record_dict[col] = val.wkt
                                    else:
                                        record_dict[col] = val

                                # the item's zarr group and chunk arguments; its Doppler centroid is read from its own file
                                date_args, prepared = _nisar_date_prepare(
                                    outdir=outdir, conversion_dir=conversion_dir,
                                    prm_rep=prm_item, prm_ref=prm_ref_item,
                                    scene_name=scene_name,
                                    baseline_params=None if baseline is None else {name: baseline[name] for name in _BASELINE_KEYS},
                                    sc_height_params=sc_height_cache[item_ref_name],
                                    remove_tidal_phase=remove_tidal_phase,
                                    remove_topo_phase=remove_topo_phase,
                                    h5_path=h5_path, pol=pol, frequency=self.frequency,
                                    n_jobs=n_jobs, debug=debug,
                                    reference_height=reference_height)
                                items.append(dict(scene_name=scene_name, prm=prm_item, prm_ref=prm_ref_item, pol=pol,
                                                  record_dict=record_dict, baseline=baseline, prepared=prepared,
                                                  chunks=slice(len(chunk_args), len(chunk_args) + len(date_args))))
                                chunk_args += date_args
                        # the chunk tasks run on a loky pool of their own (loky_pool, its workers started for the pass and
                        # stopped at its end; with n_jobs=1 in this process, joblib's rule; debug=True does not change pass
                        # B): whether each chunk holds a valid output cell
                        _t0_chunks = time.perf_counter()
                        with loky_pool():
                            chunk_valid = joblib.Parallel(n_jobs=n_jobs)(
                                joblib.delayed(_process_chunk_nisar_worker)(a) for a in chunk_args)
                        if debug:
                            print(f'PROFILE: SLC pool ({len(chunk_args)} chunks, {n_jobs} workers) '
                                  f'{time.perf_counter() - _t0_chunks:.3f}s')
                        del chunk_args

                        # the attributes of every item, in group order
                        for it in items:
                            valid_dates.append(_nisar_date_finalize(
                                outdir, it['prm'], it['prm_ref'], it['scene_name'], it['record_dict'], scene_epsg,
                                it['pol'], self.frequency, it['prepared'], any(chunk_valid[it['chunks']]),
                                baseline=it['baseline'], remove_topo_phase=remove_topo_phase,
                                reference_height=reference_height, debug=debug))
                        del chunk_valid, items, infos
                    except NoOutputGridError:
                        # the bbox meets the footprint but not the output grid (compute_conversion_chunked): nothing is kept
                        print(f'NOTE: {sceneId} skipped: the bbox meets its footprint but not its output grid (no valid output cell).')
                        if os.path.isdir(outdir):
                            shutil.rmtree(outdir)
                        return False
                    finally:
                        # The radar-coordinate topo and the precise transform are temporary: only the dates above read them
                        # (a completed scene is skipped on a rerun or append, an incomplete one is removed and rebuilt with a
                        # new topo and transform), so they are removed when they are done, and after a failure too, with
                        # their conversion directory
                        for temp_dir in (os.path.join(conversion_dir, 'topo'), precise_transform_dir(outdir)):
                            if os.path.exists(temp_dir):
                                shutil.rmtree(temp_dir)
                        if os.path.isdir(conversion_dir) and not os.listdir(conversion_dir):
                            os.rmdir(conversion_dir)

                    # no valid output cell in any date (the radar data is NaN in the bbox): the scene is skipped, nothing is kept
                    if not any(valid_dates):
                        print(f'NOTE: {sceneId} skipped: no valid output cell in the bbox (its radar data is NaN there).')
                        shutil.rmtree(outdir)
                        return False
                    # Cleanup and consolidate
                    del prm_cache
                    self.consolidate_metadata(target, record_id=all_groups[-1][-1][-1])
                    return True

                n_scenes = len(refreps)
                n_dates = len(refreps[0][0]) + len(refreps[0][1]) if refreps else 1

                # n_jobs of every internal step (tiles, alignment and xcorr, chunks); None or -1: all cores
                if n_jobs is None or n_jobs == -1:
                    n_jobs = os.cpu_count()
                print(f'NOTE: Processing {n_scenes} scene(s), {n_dates} dates, chunks parallel with n_jobs={n_jobs}')
                # the processing reads self.frequency: it is set for this call only, and restored when the call ends or raises
                original_frequency = self.frequency
                self.frequency = use_frequency
                try:
                    valid_scenes = []
                    for scenes in tqdm(refreps, desc='Transforming SLC...'.ljust(25)):
                        valid_scenes.append(process_scene_sequential(scenes, target, debug=debug))

                    # the scenes with no valid output cell were skipped (each with a NOTE): when none is left, the call raises
                    skipped = [self.sceneId(scenes[0][0][-1]) for scenes, valid in zip(refreps, valid_scenes) if not valid]
                    if refreps and len(skipped) == len(refreps):
                        where = f'bbox {bbox_given}' if bbox is not None else 'the output grid'
                        raise ValueError(f'ERROR: {where} has no valid output cell in any scene: {", ".join(skipped)}.')
                    # Consolidate zarr metadata
                    self.consolidate_metadata(target)
                finally:
                    self.frequency = original_frequency
                # the idle joblib workers keep their memory: stop them, the next parallel step starts its own
                release_workers()
            finally:
                for var, value in thread_vars_before.items():
                    if value is None:
                        os.environ.pop(var, None)
                    else:
                        os.environ[var] = value
