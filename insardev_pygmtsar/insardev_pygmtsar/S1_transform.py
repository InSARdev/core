# ----------------------------------------------------------------------------
# insardev_pygmtsar
#
# This file is part of the InSARdev project: https://github.com/AlexeyPechnikov/InSARdev
#
# Copyright (c) 2025, Alexey Pechnikov
#
# See the LICENSE file in the insardev_pygmtsar directory for license terms.
# ----------------------------------------------------------------------------
# Accuracy note: the S1 phase follows the simplified GMTSAR model and is evaluated at the
# pixel the geocoding uses. The small difference it keeps from the exact geometry comes from
# the approximations of the model (2-D triangle, Bx term, orbit curvature), not from a defect
# of the port; it is not an error to fix.
from .S1_align import S1_align
from .Stripmap_transform import _date_groups
from .utils_satellite import remap_radar_to_geo, s1_burst_half_window as _burst_half_window
from insardev_toolkit.utils_S1 import measurement_path
from insardev_toolkit.utils_files import exists
from insardev_toolkit.utils_pool import release_workers, loky_pool

# The time of a burst's common part (its geocoding transform, topography and alignment grid, computed once) over the time
# of one date (its alignment and resampling). The common part solves the geometry of every output cell, a date only
# resamples on it. The value is that of a whole burst: a small bbox has a lower one (a date still reads and aligns its
# whole burst), but there both paths are short. Only the choice of the parallel path uses it, never the results.
_BURST_TO_DATE_TIME = 6


def _burst_parallel(n_bursts, n_rep_dates, n_jobs):
    """
    Whether the transform is estimated to be faster with a worker per burst than with a worker per date.

    A worker per burst computes the common part of its burst and then the dates one after another, and the bursts take
    ceil(n_bursts / n_jobs) rounds. A worker per date needs the common part first, so the bursts go one after another,
    each with ceil(n_rep_dates / n_jobs) rounds of dates. The shorter estimate wins, and equal ones give the bursts.

    Parameters
    ----------
    n_bursts : int
        The number of bursts to process.
    n_rep_dates : int
        The number of repeat dates of a burst, those of each polarization counted.
    n_jobs : int
        The number of parallel jobs.

    Returns
    -------
    bool
        True for the burst-parallel path, False for the date-parallel path.

    Examples
    --------
    >>> _burst_parallel(n_bursts=10, n_rep_dates=30, n_jobs=16)
    True
    >>> _burst_parallel(n_bursts=1, n_rep_dates=30, n_jobs=16)
    False
    """
    burst_time = -(-n_bursts // n_jobs) * (_BURST_TO_DATE_TIME + n_rep_dates)
    date_time = n_bursts * (_BURST_TO_DATE_TIME + -(-n_rep_dates // n_jobs))
    return burst_time <= date_time


def _process_date_worker(args):
    """Worker function for processing a single date: a task of the transform's date-parallel loky pool.

    At module level, so the loky workers import it by name. A worker runs several dates in turn and keeps the
    memory of its largest date between its tasks (the next tasks reuse it; loky's leak limit is raised for it).

    This worker does NOT create S1 instance - uses module-level functions only.
    Computes alignment shifts for repeat dates internally (not passed from main).
    n_jobs is this worker's share of the transform's n_jobs, for its SAT_llt2rat workers.
    """
    (outdir, burst_item, burst_refs, is_reference,
     xml_file, tiff_file, orbit_file, record_dict,
     topo, transform,
     prm_ref_df, prm_ref_orbit_df, sc_height,
     topo_llt, epsg, remove_tidal_phase,
     reference_height, n_jobs, debug, box) = args

    import warnings
    import numpy as np
    from insardev_pygmtsar.PRM import PRM
    from insardev_pygmtsar.utils_s1 import make_burst

    # zarr v3 consolidated metadata warnings: call-scoped (the sequential scheduler runs this in the caller)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='.*Consolidated metadata.*', category=UserWarning)

        burst_name = burst_item[-1]

        # Reconstruct prm_ref from dataframe
        prm_ref = PRM()
        for name, row in prm_ref_df.iterrows():
            prm_ref.set(**{name: row['value']})
        prm_ref.orbit_df = prm_ref_orbit_df

        # Load burst data
        if is_reference:
            # Reference: deramped SLC for symmetric geocoding (no alignment offsets)
            from insardev_pygmtsar.utils_s1 import deramped_burst as deramped_burst_func
            _, _, slc, reramp_params = deramped_burst_func(xml_file, tiff_file, orbit_file, box=box)
            prm = prm_ref
            baseline_params = None
        else:
            # Repeat: compute alignment offsets + load deramped SLC
            from insardev_pygmtsar.utils_s1 import deramped_burst
            earth_radius = prm_ref.get('earth_radius')

            # First get PRM without SLC to compute offsets
            prm_rep_temp, orbit_df_temp = make_burst(xml_file, tiff_file, orbit_file, debug=debug)
            prm_rep_temp.orbit_df = orbit_df_temp

            # Compute time offset
            t1, prf = prm_rep_temp.get('clock_start', 'PRF')
            t2 = prm_rep_temp.get('clock_start')
            nl = int((t2 - t1) * prf * 86400.0 + 0.2)

            # Create shifted reference PRM
            prm_ref_shifted = PRM(prm_ref)
            prm_ref_shifted.orbit_df = prm_ref.orbit_df
            prm_ref_shifted.set(
                prm_ref.sel('clock_start', 'clock_stop')
                + nl / prf / 86400.0
            )
            prm_ref_shifted.calc_dop_orb(earth_radius, inplace=True, debug=debug)

            # Compute offsets
            tmpm_dat = prm_ref_shifted.SAT_llt2rat(coords=topo_llt, precise=1, n_jobs=n_jobs, debug=debug)
            prm_rep_temp.calc_dop_orb(earth_radius, inplace=True, debug=debug)
            tmp1_dat = prm_rep_temp.SAT_llt2rat(coords=topo_llt, precise=1, n_jobs=n_jobs, debug=debug)

            # Compute offset table (vectorized), from the columns of the two point tables
            offset_dat = np.column_stack([
                tmpm_dat[:, 0],                     # r_ref
                tmp1_dat[:, 0] - tmpm_dat[:, 0],    # dr = r_rep - r_ref
                tmpm_dat[:, 1],                     # a_ref
                tmp1_dat[:, 1] - tmpm_dat[:, 1],    # da = a_rep - a_ref
                np.full(len(tmpm_dat), 100.0)       # SNR
            ])

            # Filter valid points for fitoffset (boolean indexing makes the copy)
            from .utils_satellite import offset_valid_mask
            # the points lie in the reference burst: its size limits them, as in align_rep
            rmax = prm_ref.get('num_rng_bins')
            amax = prm_ref.get('num_lines')
            par_tmp = offset_dat[offset_valid_mask(offset_dat, rmax, amax)]
            par_tmp[:, 2] += nl

            # Load the deramped SLC window of the output (no shift, no reramp)
            offsets = PRM.fitoffset(3, 3, par_tmp)
            prm_dict, orbit_df, slc, reramp_params = deramped_burst(
                xml_file, tiff_file, orbit_file, box=box, offsets=offsets
            )
            prm = PRM()
            prm.set(**prm_dict)
            prm.orbit_df = orbit_df

            # Apply fitoffset parameters (bilinear offset model)
            prm.set(offsets)
            prm.calc_dop_orb(earth_radius, inplace=True, debug=debug)

            baseline_result = prm_ref.SAT_baseline(prm, search_half_window=_burst_half_window(prm))
            baseline_params = {
                'baseline_start': baseline_result.get('baseline_start'),
                'baseline_center': baseline_result.get('baseline_center'),
                'baseline_end': baseline_result.get('baseline_end'),
                'alpha_start': baseline_result.get('alpha_start'),
                'alpha_center': baseline_result.get('alpha_center'),
                'alpha_end': baseline_result.get('alpha_end'),
                'B_offset_start': baseline_result.get('B_offset_start'),
                'B_offset_center': baseline_result.get('B_offset_center'),
                'B_offset_end': baseline_result.get('B_offset_end')
            }

        # Transform and save
        has_valid = _transform_slc_int16(
            outdir=outdir, transform=transform, topo=topo,
            prm_rep=prm, prm_ref=prm_ref, slc_data=slc,
            burst_name=burst_name, record_dict=record_dict,
            epsg=epsg, baseline_params=baseline_params, sc_height_params=sc_height,
            reramp_params=reramp_params, remove_tidal_phase=remove_tidal_phase,
            reference_height=reference_height,
            debug=debug
        )
        return burst_name, has_valid


def _compute_reramp_phase(azi_rep, rng_rep, reramp_params):
    """Compute TOPS reramp phase analytically at arbitrary radar coordinates.

    Each date's burst has slightly different FM rate and Doppler centroid
    parameters, so the reramp must use each burst's own parameters to restore
    the original TOPS ramp. The ramp does NOT cancel between dates.

    Parameters
    ----------
    azi_rep : np.ndarray
        Azimuth pixel coordinates (float32, 2D): the 0-based line of the valid region.
    rng_rep : np.ndarray
        Range pixel coordinates (float32, 2D): the 0-based range sample.
    reramp_params : dict
        Parameters from deramped_burst(): fka, fnc, ks, dta, dts, ts0, tau0, lpb, k_start.

    Returns
    -------
    phase : np.ndarray
        Reramp phase in radians (float32, same shape as input).
        Apply as: reramped = deramped * exp(-1j * phase)
    """
    import numpy as np

    fka = reramp_params['fka']
    fnc = reramp_params['fnc']
    ks = reramp_params['ks']
    dta = reramp_params['dta']
    dts = reramp_params['dts']
    ts0 = reramp_params['ts0']
    tau0 = reramp_params['tau0']
    lpb = reramp_params['lpb']
    k_start = reramp_params['k_start']

    # Convert pixel coordinates to time coordinates: azi_rep/rng_rep are the 0-based line of the valid region and
    # range sample, so the burst line is azi_rep + k_start, the deramped_burst convention. The + 0.5 in eta is
    # GMTSAR's burst-time centring of the deramp (utils_s1.deramped_burst), not a pixel offset
    # The same expressions in blocks of output rows, into the float32 output (no full-grid float64 temporaries)
    phase = np.empty(np.shape(azi_rep), dtype=np.float32)
    for r0 in range(0, phase.shape[0], 128):
        azi_full = azi_rep[r0:r0 + 128] + k_start
        eta = (azi_full - lpb / 2.0 + 0.5) * dta
        tau = ts0 + rng_rep[r0:r0 + 128] * dts - tau0
        ka = fka[0] + fka[1] * tau + fka[2] * tau**2
        kt = ka * ks / (ka - ks)
        fnct = fnc[0] + fnc[1] * tau + fnc[2] * tau**2
        del tau
        etaref = -fnct / ka + fnc[0] / fka[0]
        del ka
        phase[r0:r0 + 128] = (-np.pi * kt * (eta - etaref)**2 - 2.0 * np.pi * fnct * eta).astype(np.float32)
        del kt, eta, etaref, fnct, azi_full

    return phase


def _transform_slc_int16(outdir, transform, topo, prm_rep, prm_ref, slc_data,
                               burst_name, record_dict, epsg,
                               baseline_params=None, sc_height_params=None,
                               reramp_params=None, remove_tidal_phase=True,
                               reference_height=0.0,
                               debug=False):
    """Transform SLC to geocoded int16 zarr.

    Module-level function usable from both class methods and joblib workers.

    Input: complex64 SLC data from deramped_burst() (raw DN values, no scaling), whole or the window the output reads, at
    line0 and sample0 of reramp_params; topo is on the whole radar grid or the window the output reads.
    Output: int16 zarr of the raw DN at scale 0.5 (int16 = 2*DN).
    """
    import os
    import time
    import numpy as np
    import xarray as xr
    import pandas as pd
    from insardev_pygmtsar.PRM import PRM
    from insardev_pygmtsar.utils_satellite import remap_radar_to_geo, remap_source, remap_rows, tidal_phase_radar, flat_earth_topo_phase, compute_merged_transform, pack_complex_int16
    from insardev_toolkit.datagrid import datagrid

    _t0 = time.perf_counter()
    _timings = {}

    # Input: complex64 SLC data (raw DN values from deramped_burst, no scaling)
    num_lines = prm_rep.get('num_lines')
    num_rng_bins = prm_rep.get('num_rng_bins')

    # Ensure complex64 format
    slc_complex = slc_data.astype(np.complex64) if slc_data.dtype != np.complex64 else slc_data

    # Output scale: int16 = value / scale, so value = int16 * scale. Raw DN amplitude, typical range 50-5000:
    # int16 = 2*DN (same as old deramped_burst output), DN / scale = 2*DN → scale = 0.5
    scale = 0.5

    # the 0-based line and range sample of every SLC pixel, the radar coordinates of the transform
    line0, sample0 = (reramp_params['line0'], reramp_params['sample0']) if reramp_params is not None else (0, 0)
    coords = {'a': line0 + np.arange(slc_complex.shape[0]), 'r': sample0 + np.arange(slc_complex.shape[1])}
    slc_xa = xr.DataArray(slc_complex, coords=coords, dims=['a', 'r']).rename('data')
    del slc_complex
    _timings['slc_prep'] = time.perf_counter() - _t0

    # Compute differential tidal datetimes for rep bursts only.
    # Both ref and rep times are needed for differential correction:
    # tidal_los = tide(dt_ref)·look - tide(dt_rep)·look
    # Ref bursts get no tidal correction (no differential to compute).
    is_reference = prm_rep is prm_ref
    tidal_dt = None
    # the whole radar grid of the reference, whose corners the tide is interpolated between
    radar_grid = [np.arange(n, dtype=np.float32) for n in prm_ref.bounds()]
    if remove_tidal_phase and topo is not None and not is_reference:
        import datetime as _dt
        def _sc_clock_to_dt(prm):
            # SC_clock is whole seconds (year x 1000 + 0-based day + second / 86400): only the year is read from it;
            # the day and the time of day come from clock_start and clock_stop.
            year = int(prm.get('SC_clock_start') // 1000)
            mid = (prm.get('clock_start') + prm.get('clock_stop')) / 2.0
            return _dt.datetime(year, 1, 1) + _dt.timedelta(days=mid)
        tidal_dt = (_sc_clock_to_dt(prm_ref), _sc_clock_to_dt(prm_rep))

    # Convert to int16: interpolation overshoot and the reramp can push a component past the int16 range, where
    # it would wrap around, so the amplitude of such a sample is clipped keeping the phase (pack_complex_int16),
    # below fill_value so a saturated sample is not read as NaN
    fill_value = np.iinfo(np.int16).max

    if reramp_params is not None:
        # ====================================================================
        # Merged alignment + geocoding path (projected output)
        # Single interpolation: deramped SLC → projected grid
        # Then analytical reramp + topo phase correction
        # End to end in blocks of output rows: the remap of the SLC, the reramp phase, the geocoded topo phase, the
        # phase correction and the int16 conversion of one block at a time go straight into the two int16 outputs,
        # so no full-grid complex, phase or coordinate-map temporaries exist. Every output pixel is computed on its
        # own, so each block holds the rows of the whole-grid computation, bit for bit.
        # ====================================================================
        _t0 = time.perf_counter()
        try:
            prm_rep.get('rshift')
            # Rep burst: merged transform with alignment offsets
            compute_merged_transform(transform, prm_rep, rows=slice(0, 1))
            merged = True
        except:
            # Ref burst: no alignment offsets, use ref transform directly
            merged = False

        # Step 3 input: the topo phase (+ tidal) on the radar grid, geocoded block by block below
        # Skip for ref bursts: baseline=0 → drho≈0 (no-op, avoids FP noise)
        topo_src = None
        if not is_reference:
            topo_phase = flat_earth_topo_phase(topo, prm_rep, prm_ref, None,
                                                baseline_params=baseline_params,
                                                sc_height_params=sc_height_params)
            if tidal_dt is not None:
                topo_phase.values += tidal_phase_radar(topo, prm_ref, tidal_dt, grid=radar_grid).values
            topo_src = remap_source(topo_phase)
            del topo_phase
        slc_src = remap_source(slc_xa)
        del slc_xa
        _timings['phase_compute'] = time.perf_counter() - _t0

        _t0 = time.perf_counter()
        azi_ref = transform.azi.values
        rng_ref = transform.rng.values
        n_y, n_x = azi_ref.shape
        re_int16 = np.empty((n_y, n_x), dtype=np.int16)
        im_int16 = np.empty((n_y, n_x), dtype=np.int16)
        # 256 rows: faster than smaller blocks or the whole grid (a multiple of the SIMD width, as the whole grid is
        # processed); the float64 coordinate expressions go 64 rows at a time
        for r0 in range(0, n_y, 256):
            blk = slice(r0, r0 + 256)
            # Step 1: Compute transform and geocode SLC (single remap)
            if merged:
                n_blk = len(range(n_y)[blk])
                azi_map = np.empty((n_blk, n_x), dtype=np.float32)
                rng_map = np.empty((n_blk, n_x), dtype=np.float32)
                for s0 in range(0, n_blk, 64):
                    azi_map[s0:s0 + 64], rng_map[s0:s0 + 64] = compute_merged_transform(
                        transform, prm_rep, rows=slice(r0 + s0, r0 + min(s0 + 64, n_blk)))
            else:
                azi_map = azi_ref[blk].astype(np.float32)
                rng_map = rng_ref[blk].astype(np.float32)
            proj = remap_rows(slc_src, azi_map, rng_map)

            # Step 2: Compute reramp phase at geocoded radar coordinates
            phase = _compute_reramp_phase(azi_map, rng_map, reramp_params)
            del azi_map, rng_map

            # Step 3: geocoded topo phase, combined with the reramp into the total phase correction
            if topo_src is not None:
                phase += remap_rows(topo_src, azi_ref[blk], rng_ref[blk])

            # Step 4: Apply combined phase correction exp(-1j * phase): the same float32 products, in place
            cos_phase = np.cos(phase)
            sin_phase = np.sin(phase)
            del phase
            proj_re = proj.real.copy()
            proj_im = proj.imag.copy()
            proj.real = proj_re * cos_phase + proj_im * sin_phase
            proj.imag = proj_im * cos_phase - proj_re * sin_phase
            del cos_phase, sin_phase, proj_re, proj_im

            re_int16[blk], im_int16[blk] = pack_complex_int16(proj.real, proj.imag, scale, fill_value)
            del proj
        del slc_src, topo_src, azi_ref, rng_ref
        y_coords = transform.y.values
        x_coords = transform.x.values
        _timings['geocode_phase_int16'] = time.perf_counter() - _t0
    else:
        # ====================================================================
        # Original path: no reramp parameters (transform() always passes them: align_ref/align_rep return them)
        # ====================================================================

        # Compute and apply topo+tidal phase correction
        # Skip for ref bursts: baseline=0 → drho≈0 (no-op, avoids FP noise)
        _t0 = time.perf_counter()
        if not is_reference:
            phase = flat_earth_topo_phase(topo, prm_rep, prm_ref, None,
                                                       baseline_params=baseline_params,
                                                       sc_height_params=sc_height_params)
            _timings['flat_earth_topo_phase'] = time.perf_counter() - _t0

            # Tidal phase correction
            if tidal_dt is not None:
                phase.values += tidal_phase_radar(topo, prm_ref, tidal_dt, grid=radar_grid).values

            # Apply phase correction
            _t0 = time.perf_counter()
            phase_aligned = phase.reindex_like(slc_xa, method='nearest').values
            del phase
            cos_phase = np.cos(phase_aligned)
            sin_phase = np.sin(phase_aligned)
            del phase_aligned
            slc_vals = slc_xa.values
            corrected_real = slc_vals.real * cos_phase + slc_vals.imag * sin_phase
            corrected_imag = slc_vals.imag * cos_phase - slc_vals.real * sin_phase
            del cos_phase, sin_phase
            slc_corrected = xr.DataArray(
                (corrected_real + 1j * corrected_imag).astype(np.complex64),
                coords=slc_xa.coords, dims=slc_xa.dims
            )
            del corrected_real, corrected_imag, slc_vals, slc_xa
        else:
            slc_corrected = slc_xa
            del slc_xa

        complex_proj = remap_radar_to_geo(slc_corrected, transform.azi.values, transform.rng.values,
                                                   transform.y.values, transform.x.values)
        complex_proj = complex_proj.transpose('y', 'x')
        _timings['geocode'] = time.perf_counter() - _t0
        del slc_corrected

        _t0 = time.perf_counter()
        re_int16, im_int16 = pack_complex_int16(complex_proj.values.real, complex_proj.values.imag, scale, fill_value)

        y_coords = complex_proj.y.values
        x_coords = complex_proj.x.values
        del complex_proj

    data_proj = xr.Dataset({
        're': xr.DataArray(re_int16, coords={'y': y_coords, 'x': x_coords}, dims=['y', 'x']),
        'im': xr.DataArray(im_int16, coords={'y': y_coords, 'x': x_coords}, dims=['y', 'x'])
    })
    del re_int16, im_int16, y_coords, x_coords
    _timings['int16_convert'] = time.perf_counter() - _t0

    # Add PRM attributes
    for name, value in prm_rep.df.itertuples():
        if name not in ['input_file', 'SLC_file', 'led_file']:
            data_proj.attrs[name] = value

    # Add TOPS-specific parameters
    for name, value in prm_rep.read_tops_params().items():
        data_proj.attrs[name] = value

    # The reference height for downstream elevation computation, the same on every date: the flat-earth height
    # in flat mode, NaN in DEM mode (transform() passes it). A technical attribute, before BPR, so
    # to_dataframe() does not list it
    data_proj.attrs['ref_height'] = float(reference_height)

    # Add baseline: the GMTSAR baseline triples (length m, angle to the horizontal deg, at the reference scene start,
    # centre and end) as SAT_baseline gives them, then BPR. The reference date's are 0, as its BPR and the topo
    # phase's: SAT_baseline of a date with itself is undefined (NaN lengths from the closest-approach fit)
    triples = ('baseline_start', 'baseline_center', 'baseline_end', 'alpha_start', 'alpha_center', 'alpha_end')
    if prm_rep is prm_ref:
        BPR = 0.0
        data_proj.attrs.update(dict.fromkeys(triples, 0.0))
    else:
        baseline = prm_ref.SAT_baseline(prm_rep, search_half_window=_burst_half_window(prm_rep))
        BPR = baseline.get('B_perpendicular')
        data_proj.attrs.update({name: baseline.get(name) + 0 for name in triples})
    data_proj.attrs['BPR'] = BPR + 0

    # Add record attributes from dict (reverse order to match transform_slc_int16)
    for name, value in list(record_dict.items())[::-1]:
        # NOT BPR: the record carries the scan-time baseline, whose origin is
        # the first date, while the value set above is measured from THIS
        # transform's reference -- which is what makes BPR == 0 name the
        # reference in a stored stack.
        if name not in ['orbit', 'path', 'BPR']:
            if isinstance(value, (pd.Timestamp, np.datetime64)):
                # startTime keeps its fraction: core orders the bursts of a merge by it
                value = pd.Timestamp(value).strftime('%Y-%m-%d %H:%M:%S.%f')
            data_proj.attrs[name] = value
    # earth_radius stays the PRM value written above: BPR, SC_height and the topo phase are referenced to it

    # Replace approximate geometry with exact radar extent polygon from prm_ref
    from insardev_pygmtsar.utils_satellite import radar_extent_polygon
    data_proj.attrs['geometry'] = radar_extent_polygon(prm_ref)

    # DEBUG: check what was stored
    if debug:
        print(f'DEBUG: attrs stored: {sorted(data_proj.attrs.keys())}')

    # Add storage attributes
    for varname in ['re', 'im']:
        data_proj[varname].attrs['scale_factor'] = scale
        data_proj[varname].attrs['add_offset'] = 0
        data_proj[varname].attrs['_FillValue'] = np.iinfo(np.int16).max

    data_proj = datagrid.spatial_ref(data_proj, epsg)
    data_proj.attrs['spatial_ref'] = data_proj.spatial_ref.attrs['spatial_ref']
    data_proj = data_proj.drop_vars('spatial_ref')
    # a date with no valid output cell (every sample the fill value) is empty: transform() skips a burst whose dates are all empty
    has_valid = bool((data_proj.re.values != fill_value).any() or (data_proj.im.values != fill_value).any())
    data_proj = data_proj.drop_vars(['x', 'y'])

    _t0 = time.perf_counter()
    from insardev_toolkit.utils_chunks import zarr_chunk_shape
    shape = data_proj.re.shape
    # the Zarr array's own fill_value is the _FillValue attribute (as the NISAR SLC), so GDAL and zarr readers do not
    # take 0, a valid value, for the fill
    # the chunks of zarr_chunk_shape(), as insardev_ecef writes them: a burst as one chunk made every reader take
    # the whole burst for any part of it
    encoding = {var: {'chunks': zarr_chunk_shape(shape), 'fill_value': int(np.iinfo(np.int16).max)} for var in ['re', 'im']}
    data_proj.to_zarr(
        store=os.path.join(outdir, burst_name),
        mode='w',
        zarr_format=3,
        consolidated=True,
        encoding=encoding
    )
    _timings['to_zarr'] = time.perf_counter() - _t0
    del data_proj
    return has_valid


class S1_transform(S1_align):
    import pandas as pd
    import xarray as xr
    import numpy as np

    # the records of a burst grouped by date, the co-pol that defines the date's alignment first
    _date_groups = staticmethod(_date_groups)

    def transform(self,
                  target: str,
                  ref: str,
                  epsg: str|int|None='auto',
                  resolution: tuple[int, int]=(16, 4),
                  remove_topo_phase: bool = True,
                  remove_tidal_phase: bool = True,
                  reference_height: float|None = None,
                  dem_vertical_accuracy: float=0.5,
                  alignment_spacing: float=12.0/3600,
                  bbox: list|tuple|None = None,
                  overwrite: bool=True,
                  append: bool=False,
                  n_jobs: int|None=None,
                  scheduler: str|None=None,
                  debug: bool=False):
        """
        Transform SLC data to geographic coordinates.

        Parameters
        ----------
        target : str
            The output directory where the results are saved.
        ref : str
            The reference burst data. For multi-path processing only the path with this data is processed.
            A scan of one date, or a burst with no repeat date, gives the reference date alone (no alignment runs).
        epsg : str|int|None, optional
            The EPSG code to use for the output data. By default ('auto'), the EPSG code is computed automatically.
            With None, each burst uses the UTM zone of its own centroid (the projections can differ between bursts).
            Geocoding is always enabled: epsg=0 (radar coordinates) is not supported and raises ValueError.
        resolution : tuple[int, int], optional
            The resolution to use in meters per pixel in the projected coordinate system.
        remove_topo_phase : bool, optional
            Remove the topographic phase from SLC data for interferometric processing. Set to False
            when creating a DEM from interferograms so the topo phase remains.
        remove_tidal_phase : bool, optional
            Remove solid Earth tidal displacement phase. Default is True. Requires GMTSAR solid_tide binary.
        reference_height : float or None, optional
            Reference height (meters above WGS84 ellipsoid) for flat-earth phase removal.
            All bursts use this same value, ensuring consistent phase across burst boundaries.
            Set to the elevation of your area of interest for best precision and fewer fringes.
            Default is None (sea level, i.e. 0). Only used when remove_topo_phase=False.
            Raises ValueError if set when remove_topo_phase=True.
        dem_vertical_accuracy : float, optional
            The DEM vertical accuracy in meters.
        alignment_spacing : float, optional
            The alignment spacing in decimal degrees.
        bbox : list or tuple, optional
            The output area [lon_min, lat_min, lon_max, lat_max] in WGS84. Only the bursts whose footprint overlaps
            it are processed (the others are skipped, with a note), and each burst's output is cropped to it.
            Across 180 degrees any spelling gives the same result: continuous longitudes (179.6..180.4 or -180.4..-179.6)
            or the wrapped form (west > east, 179.6..-179.6); it is read once in its canonical frame
            (insardev_toolkit.utils_grid.normalize_bbox), and the footprints are compared with it in that frame.
            A burst with no valid output cell in the bbox (its output grid does not meet it, or its radar data is NaN there) is
            skipped with a NOTE. Raises ValueError if it overlaps no burst, or if no burst is left with a valid output cell.
            Without a bbox the output grid extends 100 cells beyond the burst footprint (insardev_ecef extends it 250 m),
            so the grids of the two preprocessors differ in extent on the same lattice.
        overwrite : bool, optional
            Overwrite existing results and process all bursts. Default True (it was False before): a completed
            target is removed and processed again, with a NOTE; overwrite=False keeps the completed target.
        append : bool, optional
            Append new bursts, dates and polarizations to the existing results. Requires overwrite=True: the
            existing target is kept and extended (the consolidated zarr.json is written again). Every burst, date and
            polarization of the call that the target lacks is processed and added, the ones it holds are not processed again.
            Only what has no folder in the target is added, and nothing stored is replaced or compared: ref, bbox, resolution,
            epsg, DEM and the processing settings can differ between calls. What is added to a stored burst is on the grid of
            this call, and the burst keeps its transform; without a valid output cell in this call it stays as it is, with a NOTE.
            With overwrite=False an existing target is never modified and the call skips it, with or without append.
        n_jobs : int, optional
            The number of jobs to run in parallel, for every internal step: the burst or date workers and the
            geocoding and alignment (satellite_llt2rat) workers, which share it inside a burst or date worker
            (each of W concurrent workers takes n_jobs // W, at least 1). None or -1 (default): all cores.
        scheduler : str, optional
            The parallel scheduler to use: 'loky' (default, multiprocessing), 'threading',
            or 'sequential' (no parallelism, lowest memory usage). Default is None which uses 'loky'.
        debug : bool, optional
            Whether to print debug information.

        Notes
        -----
        The processing is parallelized using joblib. All intermediate data is kept in memory.
        Only the final zarr output is written to disk.
        """
        from tqdm.auto import tqdm
        import joblib
        import os
        import shutil
        import sys
        import warnings
        import pandas as pd
        import numpy as np

        # zarr v3 consolidated metadata warnings: call-scoped
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='.*Consolidated metadata.*', category=UserWarning)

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
            # the stored ref_height, one value on every date: the flat-earth reference height, NaN in DEM mode (the
            # grids give a residual height there, and the elevation reads NaN as 0 as it read the former 0.0)
            ref_height = float('nan') if remove_topo_phase else float(reference_height)

            # Control library threading to prevent over-subscription
            # Must be set BEFORE workers spawn (loky inherits env from parent process)
            # and put back when the transform ends, also on an error
            thread_vars = ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                           'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS']
            thread_vars_before = {var: os.environ.get(var) for var in thread_vars}
            try:
                for var in thread_vars:
                    os.environ[var] = '1'

                if self.DEM is None:
                    raise ValueError('ERROR: DEM is not set. Please create a new instance of S1 with a DEM.')

                # Get reference and repeat bursts as groups: first, so a reference date without records raises its own
                # error
                refrep_dict = self.get_repref(ref=ref)
                records = self.to_dataframe(ref=ref)

                if epsg is None:
                    print('NOTE: EPSG code will be computed automatically for each burst. These projections can be different.')
                elif isinstance(epsg, str) and epsg == 'auto':
                    from .utils_satellite import get_utm_epsg
                    with warnings.catch_warnings():
                        warnings.filterwarnings('ignore', message='.*geographic CRS.*')
                        epsgs = self.to_dataframe().centroid.apply(lambda geom: get_utm_epsg(geom.y, geom.x)).unique()
                    if len(epsgs) > 1:
                        raise ValueError(f'ERROR: Multiple UTM zones found: {", ".join(map(str, epsgs))}. Specify the EPSG code manually.')
                    epsg = epsgs[0]
                    print(f'NOTE: EPSG code is computed automatically for all bursts: {epsg}.')

                if bbox is not None:
                    # only the bursts whose footprint meets the bbox: the scan geometry of the reference record, the record
                    # of the burst transform
                    footprints = [self.get_record(refs[0][-1]).geometry.iloc[0] for refs, _ in refrep_dict.values()]
                    refrep_dict = self._bbox_groups(refrep_dict, footprints, bbox, bbox_given, debug=debug)
                refreps = [v for v in refrep_dict.values()]

                # add asserts for the obvious expectations
                assert not os.path.exists(target) or os.path.isdir(target), f'ERROR: target exists but is not a directory'
                # overwrite=False keeps an existing target as it is, with or without append: nothing is modified or processed
                if os.path.exists(target) and not overwrite:
                    print(f'NOTE: target exists and overwrite=False: skipping, nothing is modified.')
                    return
                # a repeat date whose polarization has no reference record raises before anything is removed or written
                for burst_refs, burst_reps in refreps:
                    self._alignment_refs(burst_refs, burst_reps)
                # an orbit that cannot be used raises before anything is removed or written
                self._check_orbits(refreps, target, overwrite, append)
                if overwrite and not append and os.path.exists(target):
                    # remove all previous results and process all bursts; append keeps the target and extends it
                    print(f'NOTE: Removing all previous results and processing all bursts (overwrite=True is the default now; overwrite=False keeps the target).')
                    shutil.rmtree(target)
                # consolidated metadata file zarr.json is saved at the end of the processing
                metafile = os.path.join(target, 'zarr.json')
                assert not os.path.exists(metafile) or os.path.isfile(metafile), f'ERROR: target metadata is not a file'
                # append (overwrite=True) extends the existing target; an empty metadata file raises, the bursts' before any
                # processing. The metadata of the target lists its finished records until it is written again at the end
                if os.path.exists(target):
                    if not exists(metafile, again='run the processing'):
                        print(f'NOTE: target processing is not completed before. Continuing...')
                # the records of every burst that the target lacks: all of them in a new target
                refreps = self._missing_records(refreps, target)
                self._clean_other_groups(refreps, target)

                def process_burst_sequential(bursts, target, n_jobs_inner, debug=False):
                    """Process a single burst with dates processed sequentially (efficient - caches prm/transform).

            n_jobs_inner is this burst worker's share of n_jobs, for its satellite_llt2rat workers.
            """
                    with warnings.catch_warnings():
                        # zarr's 'Consolidated metadata is currently not part in the Zarr format 3 specification' (a
                        # ZarrUserWarning, zarr/api/asynchronous.py consolidate_metadata), issued by each consolidation of
                        # the burst's stores: expected; this worker's own filter, as a loky worker does not inherit the
                        # parent's (same as _process_date_worker)
                        warnings.filterwarnings('ignore',
                                                message='Consolidated metadata is currently not part in the Zarr format 3 specification',
                                                category=UserWarning)

                        burst_refs, burst_reps, missing = bursts
                        fullBurstId = self.fullBurstId(burst_refs[0][-1])
                        # a finished burst takes the records it lacks
                        outdir = self._group_outdir(fullBurstId, missing, target)
                        if outdir is None:
                            return True  # Already done

                        # Phase 1: Compute transform - cache PRMs (computed once, reused)
                        prm_cache = {}
                        for burst_ref in burst_refs:
                            prm, _, _ = self.align_ref(burst_ref[-1], debug=debug, return_slc=False)
                            prm_cache[burst_ref[-1]] = prm

                        ref_burst_name = burst_refs[0][-1]
                        prm_ref_main = prm_cache[ref_burst_name]

                        # Load DEM and compute transform
                        from .utils_satellite import compute_transform_inverse, get_dem_wgs84ellipsoid, save_transform, get_utm_epsg, NoOutputGridError, transform_radar_box, radar_window
                        record = self.get_record(ref_burst_name)
                        # epsg=None: this burst's own UTM zone, from the centroid of its reference record
                        _centroid = record.geometry.iloc[0].centroid
                        burst_epsg = epsg if epsg is not None else get_utm_epsg(_centroid.y, _centroid.x)
                        dem = get_dem_wgs84ellipsoid(self.DEM, record.geometry.iloc[0], geoid_correction=False)
                        try:
                            topo, transform = compute_transform_inverse(prm_ref_main, dem, self.DEM, scale_factor=1/dem_vertical_accuracy, epsg=burst_epsg, resolution=resolution, bbox=bbox, compute_topo=remove_topo_phase, n_jobs=n_jobs_inner, debug=debug, datum=self.dem_datum())
                        except NoOutputGridError:
                            # the bbox meets the footprint but not the output grid: nothing is written for this burst, and a
                            # finished one stays as it is
                            print(f'NOTE: {fullBurstId} skipped: the bbox meets its footprint but not its output grid (no valid output cell).')
                            return self._skip_group(outdir, missing)
                        del dem

                        # Save transform to zarr
                        # a finished burst keeps its stored transform
                        if not os.path.exists(os.path.join(outdir, 'zarr.json')):
                            save_transform(transform, outdir, scale_factor=1/dem_vertical_accuracy)

                        if not remove_topo_phase:
                            # flat-earth reference: the WGS84 ellipsoid at reference_height per radar pixel, referenced to the
                            # PRM scalar earth_radius like the DEM topo (a constant height on a per-line sphere drifted across range)
                            from .utils_satellite import reference_surface_topo
                            topo = reference_surface_topo(prm_ref_main, topo, reference_height)
                        # Drop ele - not needed for geocoding
                        transform = transform.drop_vars('ele')
                        # the radar coordinates of the output: only their window of the topo and of every SLC is processed
                        box = transform_radar_box(transform)
                        topo = topo[radar_window(box, topo.shape)]

                        # Pre-compute SC_height (cached)
                        sc_height_cache = {}
                        for burst_ref in burst_refs:
                            burst_ref_name = burst_ref[-1]
                            prm_ref = prm_cache[burst_ref_name]
                            sc_height_result = prm_ref.SAT_baseline(prm_ref, search_half_window=_burst_half_window(prm_ref))
                            sc_height_cache[burst_ref_name] = {
                                'SC_height': sc_height_result.get('SC_height'),
                                'SC_height_start': sc_height_result.get('SC_height_start'),
                                'SC_height_end': sc_height_result.get('SC_height_end')
                            }

                        # Cache topo_llt per reference burst (same DEM geometry for all dates): the alignment grid of the
                        # repeat dates, not built without one
                        topo_llt_cache = {}
                        for burst_ref in burst_refs if burst_reps else []:
                            topo_llt_cache[burst_ref[-1]] = self._get_topo_llt(burst_ref[-1], degrees=alignment_spacing)

                        # Phase 2: Process dates sequentially (efficient - reuses cached data)
                        all_dates = missing
                        alignment_refs = self._alignment_refs(burst_refs, burst_reps)
                        valid_dates = []
                        for burst_item in all_dates:
                            is_reference = burst_item in burst_refs
                            burst_ref_name = (burst_item if is_reference else alignment_refs[burst_item])[-1]
                            burst_name = burst_item[-1]
                            prm_ref = prm_cache[burst_ref_name]

                            if is_reference:
                                # Deramped SLC for symmetric geocoding (same as rep path)
                                _, slc, reramp_params = self.align_ref(burst_name, debug=debug, box=box)
                                prm = prm_ref  # use cached PRM (ensures is_reference identity check works)
                                baseline_params = None
                            else:
                                prm, slc, reramp_params = self.align_rep(burst_name, burst_ref_name, prm_ref,
                                                                          degrees=alignment_spacing, debug=debug,
                                                                          topo_llt=topo_llt_cache.get(burst_ref_name),
                                                                          n_jobs=n_jobs_inner, box=box)
                                baseline_result = prm_ref.SAT_baseline(prm, search_half_window=_burst_half_window(prm))
                                baseline_params = {
                                    'baseline_start': baseline_result.get('baseline_start'),
                                    'baseline_center': baseline_result.get('baseline_center'),
                                    'baseline_end': baseline_result.get('baseline_end'),
                                    'alpha_start': baseline_result.get('alpha_start'),
                                    'alpha_center': baseline_result.get('alpha_center'),
                                    'alpha_end': baseline_result.get('alpha_end'),
                                    'B_offset_start': baseline_result.get('B_offset_start'),
                                    'B_offset_center': baseline_result.get('B_offset_center'),
                                    'B_offset_end': baseline_result.get('B_offset_end')
                                }

                            valid_dates.append(self.transform_slc_int16(outdir, transform, topo, prm, prm_ref, slc, epsg=burst_epsg,
                                                    baseline_params=baseline_params,
                                                    sc_height_params=sc_height_cache[burst_ref_name],
                                                    reramp_params=reramp_params,
                                                    remove_tidal_phase=remove_tidal_phase,
                                                    reference_height=ref_height))
                            del slc

                        # no valid output cell in any date (the radar data is NaN in the bbox): the burst is skipped, nothing is kept,
                        # and a finished one stays as it is
                        if not any(valid_dates):
                            print(f'NOTE: {fullBurstId} skipped: no valid output cell in the bbox (its radar data is NaN there).')
                            return self._skip_group(outdir, missing)
                        # Cleanup and consolidate
                        del topo, transform, prm_cache
                        self.consolidate_metadata(outdir)
                        return True

                def process_burst_dates_parallel(bursts, target, n_jobs_inner, scheduler_inner=None, debug=False):
                    """Process a single burst with dates parallelized across n_jobs_inner workers."""
                    import numpy as np
                    import xarray as xr

                    burst_refs, burst_reps, missing = bursts
                    fullBurstId = self.fullBurstId(burst_refs[0][-1])
                    # a finished burst takes the records it lacks
                    outdir = self._group_outdir(fullBurstId, missing, target)
                    if outdir is None:
                        return True  # Already done

                    # Phase 1: Compute transform inline (same as process_burst_sequential)
                    prm_cache = {}
                    for burst_ref in burst_refs:
                        prm, _, _ = self.align_ref(burst_ref[-1], debug=debug, return_slc=False)
                        prm_cache[burst_ref[-1]] = prm

                    ref_burst_name = burst_refs[0][-1]
                    prm_ref_main = prm_cache[ref_burst_name]

                    from .utils_satellite import compute_transform_inverse, get_dem_wgs84ellipsoid, save_transform, get_utm_epsg, NoOutputGridError, transform_radar_box, radar_window
                    record = self.get_record(ref_burst_name)
                    # epsg=None: this burst's own UTM zone, from the centroid of its reference record
                    _centroid = record.geometry.iloc[0].centroid
                    burst_epsg = epsg if epsg is not None else get_utm_epsg(_centroid.y, _centroid.x)
                    dem = get_dem_wgs84ellipsoid(self.DEM, record.geometry.iloc[0], geoid_correction=False)
                    try:
                        topo, transform = compute_transform_inverse(prm_ref_main, dem, self.DEM, scale_factor=1/dem_vertical_accuracy, epsg=burst_epsg, resolution=resolution, bbox=bbox, compute_topo=remove_topo_phase, n_jobs=n_jobs_inner, debug=debug, datum=self.dem_datum())
                    except NoOutputGridError:
                        # the bbox meets the footprint but not the output grid: nothing is written for this burst, and a
                        # finished one stays as it is
                        print(f'NOTE: {fullBurstId} skipped: the bbox meets its footprint but not its output grid (no valid output cell).')
                        return self._skip_group(outdir, missing)
                    del dem

                    # a finished burst keeps its stored transform
                    if not os.path.exists(os.path.join(outdir, 'zarr.json')):
                        save_transform(transform, outdir, scale_factor=1/dem_vertical_accuracy)

                    if not remove_topo_phase:
                        from .utils_satellite import reference_surface_topo
                        topo = reference_surface_topo(prm_ref_main, topo, reference_height)
                    transform = transform.drop_vars('ele')
                    # the radar coordinates of the output: only their window of the topo and of every SLC is processed
                    box = transform_radar_box(transform)
                    topo = topo[radar_window(box, topo.shape)]

                    # Pre-compute SC_height and topo_llt caches
                    sc_height_cache = {}
                    for burst_ref in burst_refs:
                        burst_ref_name = burst_ref[-1]
                        prm_ref = prm_cache[burst_ref_name]
                        sc_height_result = prm_ref.SAT_baseline(prm_ref, search_half_window=_burst_half_window(prm_ref))
                        sc_height_cache[burst_ref_name] = {
                            'SC_height': sc_height_result.get('SC_height'),
                            'SC_height_start': sc_height_result.get('SC_height_start'),
                            'SC_height_end': sc_height_result.get('SC_height_end')
                        }

                    # the alignment grid of the repeat dates, not built without one (None: the reference date alone)
                    topo_llt_cache = {}
                    for burst_ref in burst_refs if burst_reps else []:
                        topo_llt_cache[burst_ref[-1]] = self._get_topo_llt(burst_ref[-1], degrees=alignment_spacing)

                    # Phase 2: Build worker args and process dates in parallel
                    all_dates = missing
                    prm_ref_df = prm_cache[ref_burst_name].df
                    prm_ref_orbit_df = prm_cache[ref_burst_name].orbit_df
                    topo_llt = topo_llt_cache.get(ref_burst_name)
                    # each of the concurrent date workers takes its share of n_jobs for its satellite_llt2rat workers
                    n_jobs_date = max(1, n_jobs_inner // min(n_jobs_inner, len(all_dates)))

                    alignment_refs = self._alignment_refs(burst_refs, burst_reps)
                    worker_args = []
                    for burst_item in all_dates:
                        is_ref = burst_item in burst_refs
                        burst_name = burst_item[-1]
                        burst_ref_name = (burst_item if is_ref else alignment_refs[burst_item])[-1]

                        prefix = self.fullBurstId(burst_name)
                        record = self.get_record(burst_name)
                        xml_file = os.path.join(self.datadir, prefix, 'annotation', f'{burst_name}.xml')
                        tiff_file = measurement_path(os.path.join(self.datadir, prefix, 'measurement'), burst_name)
                        orbit_file = self._orbit_file(burst_name, record)

                        record_dict = {}
                        record_reset = record.reset_index()
                        for col in record_reset.columns:
                            val = record_reset[col].iloc[0]
                            if hasattr(val, 'wkt'):
                                record_dict[col] = val.wkt
                            else:
                                record_dict[col] = val

                        worker_args.append((
                            outdir, burst_item, burst_refs, is_ref,
                            xml_file, tiff_file, orbit_file, record_dict,
                            topo, transform,
                            prm_ref_df, prm_ref_orbit_df, sc_height_cache[burst_ref_name],
                            topo_llt, burst_epsg, remove_tidal_phase,
                            ref_height, n_jobs_date, debug, box
                        ))

                    # loky_pool: a pool of its own for the dates of this burst (its workers start for them and stop when
                    # they end) with the raised memory-leak limit; the default None and 'loky' both take it
                    # a worker per date at most (loky starts every worker of the pool), and 2 at least, so one date runs
                    # in a worker too
                    with loky_pool():
                        valid_dates = joblib.Parallel(n_jobs=min(n_jobs_inner, max(len(worker_args), 2)),
                                                      backend=None if scheduler_inner == 'loky' else scheduler_inner)(
                            joblib.delayed(_process_date_worker)(args) for args in worker_args
                        )
                    # as in process_burst_sequential
                    if not any(has_valid for _, has_valid in valid_dates):
                        print(f'NOTE: {fullBurstId} skipped: no valid output cell in the bbox (its radar data is NaN there).')
                        return self._skip_group(outdir, missing)

                    # Cleanup and consolidate
                    del topo, transform, prm_cache
                    self.consolidate_metadata(outdir)
                    return True

                # Default n_jobs to cpu_count(), -1 too (joblib convention), before any min(n_jobs, ...)
                if n_jobs is None or n_jobs == -1:
                    n_jobs = os.cpu_count()

                # Auto-select sequential scheduler for single-worker mode (most memory-efficient)
                if n_jobs == 1 and scheduler is None:
                    scheduler = 'sequential'
                    if debug:
                        print(f'NOTE: n_jobs=1, auto-selecting scheduler="sequential" for lowest memory usage.')
                        print(f'      Use scheduler="loky" or "threading" to override if needed.')

                # the bursts that lack no record return at once: only the others count
                lacking = [bursts for bursts in refreps if bursts[2]]
                n_bursts = max(1, len(lacking))
                # n_dates is total dates to process, n_rep_dates is repeat dates only (excluding reference)
                n_dates = len(lacking[0][2]) if lacking else 1
                # Only repeat dates matter for parallelization comparison
                n_rep_dates = n_dates - (not lacking or any(item in lacking[0][0] for item in lacking[0][2]))

                # Force sequential scheduler for debug mode
                if debug and scheduler is None:
                    scheduler = 'sequential'

                # Determine scheduler: 'sequential', 'threading', or 'loky' (default)
                if scheduler == 'sequential' or _burst_parallel(n_bursts, n_rep_dates, n_jobs):
                    # Estimated faster with a worker per burst: parallelize across bursts
                    # e.g., 1000 bursts × 2 dates → burst-parallel
                    n_procs = min(n_jobs, n_bursts)
                    # each of the concurrent burst workers takes its share of n_jobs for its satellite_llt2rat workers
                    n_jobs_burst = n_jobs if scheduler == 'sequential' else max(1, n_jobs // n_procs)
                    if debug:
                        print(f'NOTE: Using {n_procs} workers for {n_bursts} bursts, {n_dates} dates each (burst-parallel, scheduler={scheduler}).')
                    with self.progressbar_joblib(tqdm(desc='Transforming SLC...'.ljust(25), total=len(refreps))) as progress_bar:
                        # loky_pool: a pool of its own for the bursts (its workers start for them and stop when they end)
                        # with the raised memory-leak limit; the default None and 'loky' both take it
                        with loky_pool():
                            valid_bursts = joblib.Parallel(n_jobs=n_procs, backend=None if scheduler == 'loky' else scheduler)(
                                joblib.delayed(process_burst_sequential)(bursts, target, n_jobs_burst, debug) for bursts in refreps
                            )
                else:
                    # Estimated faster with a worker per date: parallelize dates within each burst
                    # e.g., 1 burst × 100 dates → date-parallel
                    if debug:
                        print(f'NOTE: Processing {n_bursts} bursts sequentially, {n_dates} dates each with {n_jobs} workers (date-parallel, scheduler={scheduler}).')
                    valid_bursts = []
                    for bursts in tqdm(refreps, desc='Transforming SLC...'.ljust(25)):
                        valid_bursts.append(process_burst_dates_parallel(bursts, target, n_jobs_inner=n_jobs, scheduler_inner=scheduler, debug=debug))

                # the bursts with no valid output cell were skipped (each with a NOTE): when none is left, the call raises
                skipped = [self.fullBurstId(bursts[0][0][-1]) for bursts, valid in zip(refreps, valid_bursts) if not valid]
                if refreps and len(skipped) == len(refreps):
                    where = f'bbox {bbox_given}' if bbox is not None else 'the output grid'
                    raise ValueError(f'ERROR: {where} has no valid output cell in any burst: {", ".join(skipped)}.')
                # Consolidate zarr metadata for the target directory
                self.consolidate_metadata(target)
                # the idle joblib workers keep their memory: stop them, the next parallel step starts its own
                release_workers()
            finally:
                for var, value in thread_vars_before.items():
                    if value is None:
                        os.environ.pop(var, None)
                    else:
                        os.environ[var] = value

    def transform_slc_int16(self,
                            outdir: str,
                            transform: xr.Dataset,
                            topo: xr.DataArray | None,
                            prm_rep: "PRM",
                            prm_ref: "PRM",
                            slc_data: np.ndarray,
                            epsg: int,
                            baseline_params: dict=None,
                            sc_height_params: dict=None,
                            reramp_params: dict=None,
                            remove_tidal_phase: bool=True,
                            reference_height: float=0.0
                            ):
        """
        Perform geocoding from radar to geographic coordinates.

        Input: complex64 SLC data (raw DN values from deramped_burst), whole or the window the output reads.
        Output: int16 zarr of the raw DN at scale 0.5.

        Delegates to the module-level _transform_slc_int16 function.
        """
        import os
        import pandas as pd
        import numpy as np

        # Extract burst name and record dict from self
        if 'input_file' in prm_rep.df.index:
            burst_name = os.path.splitext(os.path.basename(prm_rep.get('input_file')))[0]
        else:
            burst_name = 'burst'

        df = self.get_record(burst_name)
        record_dict = {}
        for _, row in df.reset_index().iterrows():
            for name, value in row.items():
                if isinstance(value, (pd.Timestamp, np.datetime64)):
                    # startTime keeps its fraction: core orders the bursts of a merge by it
                    value = pd.Timestamp(value).strftime('%Y-%m-%d %H:%M:%S.%f')
                elif hasattr(value, 'wkt'):
                    value = value.wkt
                record_dict[name] = value

        return _transform_slc_int16(
            outdir=outdir, transform=transform, topo=topo,
            prm_rep=prm_rep, prm_ref=prm_ref, slc_data=slc_data,
            burst_name=burst_name, record_dict=record_dict,
            epsg=epsg,
            baseline_params=baseline_params, sc_height_params=sc_height_params,
            reramp_params=reramp_params, remove_tidal_phase=remove_tidal_phase,
            reference_height=reference_height,
            debug=bool(os.environ.get('INSAR_DEBUG'))
        )
