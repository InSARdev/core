# ----------------------------------------------------------------------------
# insardev_pygmtsar
#
# This file is part of the InSARdev project: https://github.com/AlexeyPechnikov/InSARdev
#
# Copyright (c) 2026, Alexey Pechnikov
#
# See the LICENSE file in the insardev_pygmtsar directory for license terms.
# ----------------------------------------------------------------------------
"""
Envisat ASAR IMS (.N1) and ERS-1 / ERS-2 SAR IMS (.E1 / .E2) crops as insardev_toolkit `ESA.download` stores them: one file per date
(`<folder>/<code>.<N1|E1|E2>`, the code `ENV|ER1|ER2_<track>_<frame>_<swath>_<yyyymmdd>_<pol>`, the scene index's code and `ESA._path`).

A crop is the product's lines i..j in the Envisat format with its header rewritten for them and the precise orbit embedded as a 19th
data set after MDS1 (`insardev_toolkit.utils_envisat`, module docstring). The readers here open the file by path and read only what
they need: the header (the bytes up to MDS1, `utils_envisat.read_header`), the precise-orbit data set (one seek to the offset of its
DSD, `utils_esa_orbit.parse_orbit_ads`), the DOP CENTROID COEFFS ADS, and a box of the MDS1 line records through a memmap (17 bytes
of time, quality and line number, then I and Q as big-endian int16 per sample).

The images are zero-Doppler (fd1 = 0, as GMTSAR's envi_slc_decode and ISCE2): measured on raw/esa_envisat_wells,
raw/esa_ers_wells and raw/esa_envisat_naples, the GEOLOCATION GRID tie points
lie on the zero-Doppler geometry of the embedded precise orbit within -0.022 .. +0.056 line (Envisat) and -0.265 .. +0.153 line (ERS)
when each tie point is taken at the height the product used (the float32 at byte 1541 of the MAIN PROCESSING PARAMS record).

Three corrections turn the annotated geometry into the measured one: the
bistatic azimuth term R / c x PRF lines per pixel in the geocoding (esa_native_geometry; ESA's zero-Doppler times do not include
the transmit-to-receive time), a range constant per product suffix added to the annotated near range (ESA_RANGE_BIAS, in esa_prm),
both measured on the corner reflectors of Rosamond, and for Envisat ASAR the local oscillator drift, a per-date phase term linear in
the slant range (ESA_LOD_RATE, esa_native_geometry's 'range_phase_rate'), measured on whole frames over Rosamond.

The GEOLOCATION GRID of a crop is kept unchanged from the product: its records refer to the lines of the WHOLE product, not the
crop (utils_envisat option a). A tie line becomes a crop line by subtracting the crop's first product line, which follows from the
crop's first line time and the line interval (esa_first_line). The SPH corner coordinates also describe the whole product: the
footprint of a crop is `esa_footprint`, from the tie points at the crop's own first and last lines and the tie lines between them.
"""
import os
import re
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from insardev_toolkit.utils_envisat import MAIN_PARAMS, RECORD_HEADER

from .utils_alos2 import SOL

# the file name: platform prefix, track (3 digits on the 35-day grids, else a phase letter and 4 digits), frame, swath, date,
# polarization, and the suffix of the platform (the scene index's code, ESA._path)
ESA_NAME = re.compile(r'^(ENV|ER1|ER2)_(\d{3}|[0-9A-Z]\d{4})_(\d{4})_(IS[1-7])_(\d{8})_(HH|HV|VH|VV)\.(N1|E1|E2)$')
# the suffix of each platform prefix, and GMTSAR's SC_identity of the suffix (envi_slc_decode.c: .N1 6, .E1 1, .E2 2)
ESA_SUFFIX = {'ENV': 'N1', 'ER1': 'E1', 'ER2': 'E2'}
ESA_SC_IDENTITY = {'N1': 6, 'E1': 1, 'E2': 2}
# the range bins added to the annotated near range, by product suffix (esa_prm). Measured at Rosamond, track 120 ascending, 2007,
# by the corrections tests of the verifications (tests/envisat|ers/t_cr_rosamond_corrections.py): the reflector offsets in samples,
# both radar positions by the exact solve (SAT_llt2rat at the peak and at the surveyed position and height), minus the ERA5 and
# IONEX slant delay; Envisat 39 reflector-dates, +0.810 bin (SE 0.008); ERS-2 37 reflector-dates, -4.777 bin (SE 0.008); ERS-1
# takes ERS-2's value (ERS-1 within 0.2-0.4 bin of ERS-2 by the alignment; Mohr and Madsen 2001: 0.47 bin);
# GMTSAR's envi_slc_decode range biases (Envisat -0.8, ERS-2 -5.3, ERS-1 -10.52) are not used (Envisat's has the opposite sign,
# ERS-1's is contradicted)
ESA_RANGE_BIAS = {'N1': 0.810, 'E1': -4.777, 'E2': -4.777}
# the step of the orbit given to the package (s), as ALOS-2's (utils_alos2.ALOS2_ORBIT_STEP): the embedded precise orbit (60 s
# Envisat, 30 s ERS) densified by the toolkit's 8-point Lagrange interpolation
ESA_ORBIT_STEP = 10.0
# the Envisat ASAR local oscillator drift (LOD): the apparent line-of-sight displacement towards the satellite of a date grows with
# its time since ESA_LOD_EPOCH and with the slant range, rate x years x R (per year, ESA_LOD_RATE). Measured on whole Envisat frames
# of track 120, frame 693 (ascending, IS2 VV) over the Rosamond calibration site: 53 dates 2003-10-29 .. 2010-09-22, 369 pairs (at
# most 400 days and 1000 m apart), ERA5 and IONEX removed; per pair the LOS displacement fitted by a + b R + c A on the coherent
# cells (R the slant range, A the azimuth; trimmed fit), b inverted per date, a line over time: +4.470e-7 per year (bootstrap sd
# 0.22e-7); the two halves of the span 4.48e-7 and 4.39e-7, the quadratic term -1.0e-8 (sd 1.9e-8): a constant rate. Envisat ASAR
# only, ERS has no entry. The epoch is Envisat's launch: any fixed epoch gives the same interferograms (another epoch adds the same
# rate x offset x R term to every date, which cancels in a pair), and a fixed one makes the correction of a date independent of
# the stack it is processed in.
ESA_LOD_RATE = {'N1': 4.47e-7}
ESA_LOD_EPOCH = datetime(2002, 3, 1)
# the offsets of the MAIN PROCESSING PARAMS fields read here (EPR ASAR_Main_ADSR, bundled in GMTSAR): the first values of
# image_parameters.tx_pulse_len_value (s) and tx_pulse_bw_value (Hz), big-endian float32
MAIN_PULSE_LENGTH = 723
MAIN_PULSE_BANDWIDTH = 743
# and the processed azimuth bandwidth (to_bw_az, Hz, big-endian float32; its neighbour look_bw_az is at 1270): ASAR_Main_ADSR (EPR
# API, the Envisat ASAR product specification's table), field "Processed Azimuth bandwidth", offset = the sum of the field sizes of the
# record (epr_api-2.3 epr_dddb.c in GMTSAR, where tx_pulse_len_value is at 723 and tx_pulse_bw_value at 743)
MAIN_AZIMUTH_BANDWIDTH = 1274
# the Doppler centroid ADS and the fields of its record (EPR ASAR_Doppler_Centroid_ADSR): the zero-Doppler time (MJD 2000), the
# two-way slant range time origin t0 (float32, ns), 5 coefficients (float32, Hz / s^k), the confidence (float32) and the flag of a
# confidence below the threshold (uchar)
DOPPLER = 'DOP CENTROID COEFFS ADS'
DOPPLER_T0 = 13
DOPPLER_COEFFICIENTS = 17
DOPPLER_CONFIDENCE = 37
DOPPLER_BELOW_THRESHOLD = 41


def _read(path: str, offset: int, size: int, what: str) -> bytes:
    """
    Bytes of a file at an offset.

    Parameters
    ----------
    path : str
        The file.
    offset : int
        The first byte.
    size : int
        The byte count.
    what : str
        The part named in the error message.

    Returns
    -------
    bytes
        The bytes.

    Raises
    ------
    ValueError
        The file ends before offset + size.

    Examples
    --------
    >>> _read('ENV_399_2781_IS2/ENV_399_2781_IS2_20070813_VV.N1', 0, 1247, 'MPH')[:8]
    """
    with open(path, 'rb') as f:
        f.seek(offset)
        data = f.read(size)
    if len(data) != size:
        raise ValueError(f'{path}: the file ends before the {what} ({len(data)} of {size} bytes at {offset})')
    return data


def esa_header(path: str) -> dict:
    """
    The header of an Envisat-format crop: `insardev_toolkit.utils_envisat.read_header` of its bytes up to MDS1.

    The MPH gives SPH_SIZE, the DSDs at the end of the SPH give the MDS1 offset, and only the bytes before it are read. The MPH's
    TOT_SIZE must equal the file size (a crop cut short by an interrupted download fails here).

    Parameters
    ----------
    path : str
        Path to the .N1, .E1 or .E2 file.

    Returns
    -------
    dict
        As utils_envisat.read_header returns it: 'mph', 'sph', 'dsds', 'main' (first_time, last_time, lines, samples,
        line_time_interval, range_sampling_rate, radar_frequency, near_range_time, state_vectors), 'geolocation', 'mds1', 'size'.

    Raises
    ------
    ValueError
        Not an Envisat-format file (no SPH_SIZE in the MPH), a malformed header (read_header), no MDS1 data set, or a file whose size is
        not the MPH's TOT_SIZE.

    Examples
    --------
    >>> esa_header('ENV_399_2781_IS2/ENV_399_2781_IS2_20070813_VV.N1')['main']['lines']
    """
    from insardev_toolkit.utils_envisat import MPH_SIZE, read_header

    mph = _read(path, 0, MPH_SIZE, 'MPH')
    match = re.search(rb'^SPH_SIZE=\+?(\d+)<bytes>$', mph, re.M)
    if match is None:
        raise ValueError(f'{path}: the MPH has no SPH_SIZE: not an Envisat-format file')
    sph_end = MPH_SIZE + int(match.group(1))
    head = _read(path, 0, sph_end, 'SPH')
    match = re.search(rb'DS_NAME="MDS1 {24}"\nDS_TYPE=M\nFILENAME="[^"]*"\nDS_OFFSET=\+(\d+)<bytes>', head)
    if match is None:
        raise ValueError(f'{path}: no MDS1 data set in the header')
    header = read_header(_read(path, 0, int(match.group(1)), 'header'))
    total, size = header['mph']['TOT_SIZE'], os.path.getsize(path)
    if total != size:
        raise ValueError(f'{path}: {size} bytes, the MPH TOT_SIZE is {total}: the file is incomplete; download it again')
    return header


def esa_precise_orbit(path: str, header: dict = None) -> dict:
    """
    The precise orbit embedded in a crop: the data set of its 19th DSD ('PRECISE ORBIT STATE VECTORS'), read by one seek.

    Parameters
    ----------
    path : str
        Path to the crop.
    header : dict, optional
        Its esa_header, when already read.

    Returns
    -------
    dict
        'times' datetime64[ns] UTC, 'vectors' (n, 6) Earth-fixed x, y, z (m) and vx, vy, vz (m/s), 'source' the orbit file names of
        the DSD's FILENAME: as utils_envisat.read_precise_orbit of the whole file.

    Raises
    ------
    ValueError
        No precise-orbit DSD (a product not stored by ESA.download), records of another size, or a file that ends before the data set.

    Examples
    --------
    >>> esa_precise_orbit('ERS_399_2781_IS2/ER2_399_2781_IS2_19951030_VV.E2')['source']
    """
    from insardev_toolkit.utils_esa_orbit import ORBIT_DS_NAME, ORBIT_DSR_SIZE, parse_orbit_ads

    if header is None:
        header = esa_header(path)
    found = [d for d in header['dsds'] if d['name'] == ORBIT_DS_NAME]
    if not found:
        raise ValueError(f'{path}: no precise-orbit data set; store the scene with ESA.download')
    dsd = found[0]
    if dsd['dsr_size'] != ORBIT_DSR_SIZE or dsd['size'] != dsd['num_dsr'] * ORBIT_DSR_SIZE:
        raise ValueError(f'{path}: precise-orbit records of {dsd["dsr_size"]} bytes, expected {ORBIT_DSR_SIZE}')
    times, vectors = parse_orbit_ads(_read(path, dsd['offset'], dsd['size'], 'precise-orbit data set'))
    return {'times': times, 'vectors': vectors, 'source': dsd['filename'].split('+')}


def esa_timing(path: str, header: dict = None) -> dict:
    """
    Line timing and range geometry of a crop.

    The first line is the SPH FIRST_LINE_TIME (the zero-Doppler time of the crop's first MDS1 record, rewritten by the download),
    the line interval the MAIN PROCESSING PARAMS line_time_interval (PRF = its inverse); the near range is c / 2 times the two-way
    slant range time of the first sample, from the first tie point of the GEOLOCATION GRID (utils_envisat.read_header's
    near_range_time): the annotated near range of GMTSAR, ISCE2 and SNAP, without the measured range constant, which esa_prm
    adds (ESA_RANGE_BIAS); the crop's first product line is that of esa_first_line.

    Parameters
    ----------
    path : str
        Path to the crop.
    header : dict, optional
        Its esa_header, when already read.

    Returns
    -------
    dict
        'day' (datetime, midnight UTC of the first line's date), 'start' (seconds of that day of line 0), 'prf' (Hz), 'near_range'
        (m, the annotated one), 'lines', 'pixels', 'first_line' (the 0-based product line of crop line 0).

    Raises
    ------
    ValueError
        The FIRST_LINE_TIME is not DD-MON-YYYY hh:mm:ss.ffffff.

    Examples
    --------
    >>> esa_timing('ENV_399_2781_IS2/ENV_399_2781_IS2_20070813_VV.N1')['first_line']
    """
    if header is None:
        header = esa_header(path)
    main = header['main']
    text = str(header['sph'].get('FIRST_LINE_TIME'))
    try:
        first = datetime.strptime(text, '%d-%b-%Y %H:%M:%S.%f')
    except ValueError:
        raise ValueError(f'{path}: FIRST_LINE_TIME {text!r} is not DD-MON-YYYY hh:mm:ss.ffffff') from None
    day = datetime(first.year, first.month, first.day)
    return {'day': day,
            'start': (first - day).total_seconds(),
            'prf': 1.0 / main['line_time_interval'],
            'near_range': 0.5 * SOL * main['near_range_time'],
            'lines': main['lines'],
            'pixels': main['samples'],
            'first_line': esa_first_line(header)}


def esa_first_line(header: dict) -> int:
    """
    The 0-based product line of a crop's first line: the GEOLOCATION GRID's first tie line (line_num - 1 of record 0, a product
    line) plus the crop's first line time minus that tie line's time, in line intervals, rounded.

    The tie points of a crop refer to the lines of the whole product (utils_envisat option a); a tie at product line L is at crop
    line L - esa_first_line (the conversion measured on the three ESA inputs).

    Parameters
    ----------
    header : dict
        The crop's esa_header.

    Returns
    -------
    int
        The product line.

    Examples
    --------
    >>> esa_first_line(esa_header('ENV_399_2781_IS2/ENV_399_2781_IS2_20070813_VV.N1'))
    """
    main, geo = header['main'], header['geolocation']
    elapsed = (np.datetime64(main['first_time'], 'ns') - np.datetime64(geo['first_time'][0], 'ns')).astype(np.int64) / 1e9
    return int(geo['line_num'][0]) - 1 + int(np.rint(elapsed / main['line_time_interval']))


def esa_orbit(path: str, t1: float = None, t2: float = None) -> pd.DataFrame:
    """
    Orbit state vectors of a crop: its embedded precise orbit (esa_precise_orbit; 60 s Envisat, 30 s ERS) densified to 10 s by
    `utils_satellite.orbit_densify`, as utils_alos2.alos2_orbit (the toolkit's 8-point Lagrange states at the times first + 10 k;
    the precise vectors themselves are among them, unchanged).

    Parameters
    ----------
    path : str
        Path to the crop.
    t1 : float, optional
        Start time as year * 1000 + 0-based day + day fraction for filtering.
    t2 : float, optional
        End time as year * 1000 + 0-based day + day fraction for filtering.

    Raises
    ------
    ValueError
        No precise-orbit data set (esa_precise_orbit), or an orbit that cannot be used (utils_satellite.orbit_defect): its state
        vectors do not cover the crop's first to last line, have a gap, or one is not finite.

    Returns
    -------
    pd.DataFrame
        The orbit as utils_satellite.orbit_densify returns it: columns iy, id (0-based day), isec, px, py, pz, vx, vy, vz, clock;
        attrs nd, iy, id, isec and idsec (10.0).

    Examples
    --------
    >>> esa_orbit('ENV_399_2781_IS2/ENV_399_2781_IS2_20070813_VV.N1')
    """
    from insardev_toolkit.utils_envisat import orbit_dict
    from .utils_satellite import orbit_densify

    header = esa_header(path)
    timing = esa_timing(path, header)
    orbit = orbit_dict(esa_precise_orbit(path, header))
    return orbit_densify(orbit, timing['day'], timing['start'], timing['lines'], timing['prf'], path, t1, t2,
                         step=ESA_ORBIT_STEP)


def esa_prm(path: str) -> dict:
    """
    PRM parameters of an Envisat or ERS crop.

    The keys of utils_alos2.alos2_prm, from the header (esa_header, esa_timing) and the file name:
    - clock_start, clock_stop, SC_clock_start, SC_clock_stop: the SPH FIRST_LINE_TIME (GMTSAR's time biases, ERS-1 +19.2501 / PRF
      and Envisat -4.25 / PRF in envi_slc_decode, are not used: the bistatic term is in the geometry, esa_native_geometry) and
      lines / PRF, the 0-based day as alos2_prm;
    - PRF: 1 / line_time_interval of the MAIN PROCESSING PARAMS;
    - near_range: the annotated near range (esa_timing) plus the measured constant (ESA_RANGE_BIAS[suffix] bins of c / (2
      rng_samp_rate), the module constant's comment gives its source; GMTSAR's range biases are not used);
    - radar_wavelength: c / the radar frequency of the MAIN PROCESSING PARAMS; rng_samp_rate: its range sampling rate;
    - num_lines, nrows, num_valid_az: the crop's own lines (the MDS1 records); num_rng_bins its samples; bytes_per_line 4 x samples
      (int16 I and Q, as GMTSAR's SLC file);
    - chirp_slope: the transmitted pulse bandwidth / pulse length of the MAIN PROCESSING PARAMS (image_parameters, the first
      value; GMTSAR divides the range look bandwidth, equal on the measured products), pulse_dur the pulse length;
    - fd1, fdd1, fddd1: 0 (zero-Doppler images; the centroid of the data is esa_doppler);
    - SC_identity: GMTSAR's 6 (.N1 Envisat), 1 (.E1 ERS-1), 2 (.E2 ERS-2), by the MPH PRODUCT's suffix;
    - orbdir 'A' when the orbit's vz at the crop's middle line is positive, else 'D'; lookdir 'R';
    - equatorial_radius, polar_radius: the WGS84 ellipsoid;
    - the name keys 'track' (int: the track number of the code's track field, its 3 digits on the 35-day grids and the 4 digits
      after the phase character on the others; the stack's pathNumber), 'frame' (int), 'subswath' (the swath, such as IS2) and
      'polarization' are technical PRM keys.

    Parameters
    ----------
    path : str
        Path to the crop, named <ENV|ER1|ER2>_<track>_<frame>_<swath>_<yyyymmdd>_<pol>.<N1|E1|E2>.

    Returns
    -------
    dict
        The PRM parameters: PRM().set(**params).

    Raises
    ------
    ValueError
        The file name is not that of an ESA crop, its suffix is not that of its platform or of the MPH PRODUCT, or its date is not
        the date of the first line (and the errors of esa_header and esa_precise_orbit).

    Examples
    --------
    >>> esa_prm('ERS_399_2781_IS2/ER2_399_2781_IS2_19951030_VV.E2')['near_range']
    """
    from insardev_toolkit.utils_alos2_orbit import orbit_state
    from insardev_toolkit.utils_envisat import orbit_dict
    from .utils_s1 import _sc_clock_whole_second

    name = os.path.basename(path)
    match = ESA_NAME.match(name)
    if match is None:
        raise ValueError(f'{path}: the file name is not <ENV|ER1|ER2>_<track>_<frame>_<swath>_<yyyymmdd>_<pol>.<N1|E1|E2>')
    prefix, track, frame, swath, date, pol, suffix = match.groups()
    header = esa_header(path)
    product = str(header['mph'].get('PRODUCT', ''))
    if suffix != ESA_SUFFIX[prefix] or not product.endswith('.' + suffix):
        raise ValueError(f'{path}: the suffix .{suffix} is not that of {prefix} or of the product {product}')
    timing = esa_timing(path, header)
    day, prf, lines, pixels = timing['day'], timing['prf'], timing['lines'], timing['pixels']
    if day.strftime('%Y%m%d') != date:
        raise ValueError(f'{path}: the first line is on {day.date()}, the name says {date}')
    year = day.year
    jd = day.timetuple().tm_yday - 1  # 0-based
    clock_start = jd + timing['start'] / 86400.0
    clock_stop = clock_start + lines / prf / 86400.0

    # the orbit direction from the precise orbit's vz at the crop's middle line (on the orbit's day)
    orbit = orbit_dict(esa_precise_orbit(path, header))
    middle = (timing['start'] + 0.5 * (lines - 1) / prf
              + 86400.0 * int((np.datetime64(day.date()) - np.datetime64(orbit['date'])).astype(np.int64)))
    _, velocity = orbit_state(orbit, middle)

    main = header['main']
    params = [d for d in header['dsds'] if d['name'] == MAIN_PARAMS][0]
    record = _read(path, params['offset'], params['dsr_size'], MAIN_PARAMS)
    pulse_length = float(np.frombuffer(record[MAIN_PULSE_LENGTH:MAIN_PULSE_LENGTH + 4], '>f4')[0])
    pulse_bandwidth = float(np.frombuffer(record[MAIN_PULSE_BANDWIDTH:MAIN_PULSE_BANDWIDTH + 4], '>f4')[0])

    return {
        'input_file': path,
        'first_line': 1,
        'st_rng_bin': 1,
        'nlooks': 1,
        'rshift': 0,
        'ashift': 0,
        'sub_int_r': 0.0,
        'sub_int_a': 0.0,
        'stretch_r': 0.0,
        'stretch_a': 0.0,
        'a_stretch_r': 0.0,
        'a_stretch_a': 0.0,
        'dtype': 'a',
        'rng_samp_rate': main['range_sampling_rate'],
        'PRF': prf,
        'SC_identity': ESA_SC_IDENTITY[suffix],
        'radar_wavelength': SOL / main['radar_frequency'],
        # year * 1000 + day and whole seconds only (never for timing, see _sc_clock_whole_second)
        'SC_clock_start': _sc_clock_whole_second(year, clock_start),
        'SC_clock_stop': _sc_clock_whole_second(year, clock_stop),
        'clock_start': clock_start,
        'clock_stop': clock_stop,
        'near_range': timing['near_range'] + ESA_RANGE_BIAS[suffix] * SOL / (2.0 * main['range_sampling_rate']),
        'num_rng_bins': pixels,
        'bytes_per_line': pixels * 4,
        'nrows': lines,
        'num_lines': lines,
        'num_valid_az': lines,
        'num_patches': 1,
        'orbdir': 'A' if float(velocity[2]) > 0 else 'D',
        'lookdir': 'R',
        'polarization': pol,
        'track': int(track[1:] if len(track) == 5 else track),
        'frame': int(frame),
        'subswath': swath,
        'chirp_slope': pulse_bandwidth / pulse_length,
        'pulse_dur': pulse_length,
        'chirp_ext': 0,
        'fd1': 0.0,
        'fdd1': 0.0,
        'fddd1': 0.0,
        'equatorial_radius': 6378137.0,
        'polar_radius': 6356752.31424518,
    }


def esa_native_geometry(prm) -> dict:
    """
    The native-geometry parameters of an Envisat-format date for utils_satellite.native_doppler_shift(): zero Doppler plus the
    bistatic azimuth term.

    The IMS image is focused at zero Doppler, so the Doppler terms fd1 and fdd1 are 0 and the Doppler shift and phase are 0; the
    shift is the bistatic term R / c x PRF lines alone ('bistatic' True: ESA's zero-Doppler times do not include the
    transmit-to-receive time; native_doppler_shift's docstring gives the sources and the measurement at Rosamond). The effective
    velocity is the speed |(vx, vy, vz)| of the orbit state nearest the middle line, for the first and the last bin; it is not
    used at zero Doppler (the Doppler shift and phase are 0 whatever it is). The near range is the PRM's, with the measured range
    constant (esa_prm).

    Parameters
    ----------
    prm : PRM
        The PRM of the date (esa_prm) with its orbit (orbit_df): clock_start, PRF, num_lines, num_rng_bins, near_range,
        rng_samp_rate and radar_wavelength are read.

    Returns
    -------
    dict
        'fd1' (0.0), 'fdd1' (0.0), 'wavelength' (m), 'prf' (Hz), 'near_range' (m), 'range_pixel' (m), 'velocity' (m/s, a pair of
        float), 'pixels' and 'bistatic' (True): plain values (the transform's chunk workers receive them). An Envisat date
        (SC_identity 6) also has 'range_phase_rate' (radians per metre of slant range): -4 pi / wavelength x ESA_LOD_RATE['N1'] x
        years, years the date's first-line time (clock_start) minus ESA_LOD_EPOCH in days / 365.25;
        native_doppler_phase adds 'range_phase_rate' x R to the phase of the date, which removes the apparent displacement towards
        the satellite of ESA_LOD_RATE x years x R (the SLC phase is exp(-4 pi i R / wavelength): a range shortened by d multiplies
        it by exp(+4 pi i d / wavelength)). An ERS date has no such key.

    Examples
    --------
    >>> esa_native_geometry(prm)['bistatic']
    >>> esa_native_geometry(prm).get('range_phase_rate')
    """
    prf, lines = float(prm.get('PRF')), int(prm.get('num_lines'))
    orbit = prm.orbit_df
    t_mid = 86400.0 * float(prm.get('clock_start')) + 0.5 * lines / prf
    k = int(np.argmin(np.abs(orbit['clock'].to_numpy() - t_mid)))
    speed = float(np.linalg.norm(orbit[['vx', 'vy', 'vz']].to_numpy()[k]))
    native = {'fd1': 0.0,
              'fdd1': 0.0,
              'wavelength': float(prm.get('radar_wavelength')),
              'prf': prf,
              'near_range': float(prm.get('near_range')),
              'range_pixel': SOL / (2.0 * float(prm.get('rng_samp_rate'))),
              'velocity': (speed, speed),
              'pixels': int(prm.get('num_rng_bins')),
              'bistatic': True}
    suffix = {identity: name for name, identity in ESA_SC_IDENTITY.items()}[int(prm.get('SC_identity'))]
    if suffix in ESA_LOD_RATE:
        # the date's first-line time: Jan 1 of the scene year (the orbit row's own date less its 'clock', the seconds from that Jan 1)
        # plus clock_start (days, with its fraction); no SC_clock (whole seconds, never for timing)
        row = orbit.iloc[k]
        jan1 = datetime(int(row['iy']), 1, 1) + timedelta(days=int(row['id']), seconds=float(row['isec'])) \
            - timedelta(seconds=float(row['clock']))
        acquired = jan1 + timedelta(days=float(prm.get('clock_start')))
        years = (acquired - ESA_LOD_EPOCH) / timedelta(days=365.25)
        native['range_phase_rate'] = -4.0 * np.pi / native['wavelength'] * ESA_LOD_RATE[suffix] * years
    return native


def esa_slc(path: str, row_slice: slice = None, col_slice: slice = None) -> np.ndarray:
    """
    Read a box of a crop's image.

    One byte range per line through a memmap of the MDS1 records: the samples after the 17-byte record header, I and Q as big-endian
    int16, converted to complex64 (I + jQ, the int16 values unscaled). The memmap is closed before returning.

    Parameters
    ----------
    path : str
        Path to the crop.
    row_slice : slice, optional
        0-based lines of the crop.
    col_slice : slice, optional
        0-based range samples.

    Returns
    -------
    numpy.ndarray
        complex64 (lines, samples) of the box.

    Examples
    --------
    >>> esa_slc('ENV_399_2781_IS2/ENV_399_2781_IS2_20070813_VV.N1', slice(0, 64), slice(0, 64))
    """
    mds1 = esa_header(path)['mds1']
    samples = (mds1['dsr_size'] - RECORD_HEADER) // 4
    if row_slice is None:
        row_slice = slice(None)
    if col_slice is None:
        col_slice = slice(None)
    first, stop, step = col_slice.indices(samples)
    if step < 0 or stop <= first:
        # a reversed or empty sample range: read its covering samples, then take the slice of them
        first, stop, step, cols = 0, samples, 1, col_slice
    else:
        cols = slice(None, None, step)
    records = np.memmap(path, dtype=np.uint8, mode='r', offset=mds1['offset'], shape=(mds1['num_dsr'], mds1['dsr_size']))
    box = np.ascontiguousarray(records[row_slice, RECORD_HEADER + 4 * first:RECORD_HEADER + 4 * stop])
    del records
    values = box.view('>i2').astype(np.float32).reshape(box.shape[0], -1, 2)[:, cols]
    slc = np.empty(values.shape[:2], dtype=np.complex64)
    slc.real, slc.imag = values[..., 0], values[..., 1]
    return slc


def esa_azimuth_bandwidth(path: str) -> float:
    """
    The processed azimuth (Doppler) bandwidth of a crop, Hz: to_bw_az of the MAIN PROCESSING PARAMS ADS record (1378 Hz for ERS).

    Two dates share an azimuth spectrum only when their Doppler centroids differ by less than the smaller of their bandwidths.

    Parameters
    ----------
    path : str
        Path to the crop.

    Returns
    -------
    float
        The bandwidth in Hz.

    Raises
    ------
    ValueError
        No MAIN PROCESSING PARAMS ADS record of the expected size.

    Examples
    --------
    >>> esa_azimuth_bandwidth('ERS_399_2781_IS2/ER2_399_2781_IS2_20020121_VV.E2')
    """
    header = esa_header(path)
    found = [d for d in header['dsds'] if d['name'] == MAIN_PARAMS and d['size'] > 0]
    if not found or found[0]['dsr_size'] < MAIN_AZIMUTH_BANDWIDTH + 4:
        raise ValueError(f'{path}: no {MAIN_PARAMS} of the expected layout')
    record = _read(path, found[0]['offset'], found[0]['dsr_size'], MAIN_PARAMS)
    return float(np.frombuffer(record[MAIN_AZIMUTH_BANDWIDTH:MAIN_AZIMUTH_BANDWIDTH + 4], '>f4')[0])


def esa_doppler(path: str, bins=None) -> dict:
    """
    The Doppler centroid polynomial of a crop: the DOP CENTROID COEFFS ADS record nearest the crop's middle line time.

    The centroid at the two-way slant range time t is sum_k c_k (t - t0)^k (Hz), the ADS polynomial ISCE2 keeps for its resampling
    carrier. Measured on the three ESA inputs, the polynomial agrees with the
    data's lag-1 azimuth phase within 0.013 cycles per line in every range window, modulo the line rate; it is the unambiguous
    centroid also on the ERS-2 zero-gyro date (about +3.9 cycles per line).

    Parameters
    ----------
    path : str
        Path to the crop.
    bins : array_like, optional
        0-based range samples at which to evaluate the centroid; the slant range time of sample j is the near range time + j / fs.

    Returns
    -------
    dict
        'time' (datetime64[ns], the record's zero-Doppler time), 't0' (s), 'coefficients' (5, Hz / s^k), 'confidence',
        'below_threshold' (the record's flag), 'records' (the ADS record count); with bins, 'centroid' (Hz) at them.

    Raises
    ------
    ValueError
        No Doppler centroid ADS, or one of an unexpected record size.

    Examples
    --------
    >>> esa_doppler('ERS_399_2781_IS2/ER2_399_2781_IS2_20020121_VV.E2', [0, 2433, 4865])['centroid']
    """
    from insardev_toolkit.utils_esa_orbit import _from_mjd

    header = esa_header(path)
    found = [d for d in header['dsds'] if d['name'] == DOPPLER and d['size'] > 0]
    if not found or found[0]['dsr_size'] < DOPPLER_BELOW_THRESHOLD + 1 or found[0]['size'] != found[0]['num_dsr'] * found[0]['dsr_size']:
        raise ValueError(f'{path}: no {DOPPLER} of the expected layout')
    dsd = found[0]
    dtype = np.dtype({'names': ['days', 'seconds', 'micro', 't0', 'coefficients', 'confidence', 'below'],
                      'formats': ['>i4', '>u4', '>u4', '>f4', ('>f4', 5), '>f4', 'u1'],
                      'offsets': [0, 4, 8, DOPPLER_T0, DOPPLER_COEFFICIENTS, DOPPLER_CONFIDENCE, DOPPLER_BELOW_THRESHOLD],
                      'itemsize': dsd['dsr_size']})
    records = np.frombuffer(_read(path, dsd['offset'], dsd['size'], DOPPLER), dtype=dtype)
    times = _from_mjd(records['days'], records['seconds'], records['micro'])
    main = header['main']
    middle = np.datetime64(main['first_time'], 'ns') + (np.datetime64(main['last_time'], 'ns')
                                                        - np.datetime64(main['first_time'], 'ns')) // 2
    k = int(np.argmin(np.abs((times - middle).astype(np.int64))))
    out = {'time': times[k], 't0': float(records['t0'][k]) * 1e-9,
           'coefficients': records['coefficients'][k].astype(float), 'confidence': float(records['confidence'][k]),
           'below_threshold': int(records['below'][k]), 'records': len(records)}
    if bins is not None:
        x = main['near_range_time'] + np.asarray(bins, dtype=float) / main['range_sampling_rate'] - out['t0']
        out['centroid'] = sum(c * x ** i for i, c in enumerate(out['coefficients']))
    return out


def esa_footprint(path: str):
    """
    Footprint of a crop from its GEOLOCATION GRID tie points: the product's own ground positions, as the other missions' footprints
    (ALOS's JAXA positions, Sentinel-1's annotation grid).

    The tie lines are the first and the last line of every GEOLOCATION GRID record (product lines, esa_first_line); the grid of
    the whole product is kept in the crop. The ring follows the image's own first and last lines:
    - the first image line, near to far: its tie points interpolated linearly in line between the two tie lines that bracket it
      (extrapolated from the first two tie lines when the crop holds none before the image);
    - the far tie point of every tie line inside the image, going down;
    - the last image line, far to near, interpolated in the same way (extrapolated from the last two tie lines when the crop
      holds none after the image);
    - the near tie points of the tie lines inside the image, going back up.

    The positions are at the product's tie-point reference height, one height per product (the float32 at byte 1541 of the MAIN
    PROCESSING PARAMS record), not on the terrain. At a fixed slant range, terrain dh above that height lies
    dh / tan(incidence) farther from the track (below it, nearer), so the true image edge on terrain departs from the polygon's
    by that across-track distance. Measured on raw/esa_envisat_naples:
    the far corner of ENV_129_0801_IS2_20080326_VV at 1,467 m DEM height, against the product's 33 m, lies 2.9 km beyond the
    far edge (incidence 26 deg), and the near corners of the 0819 frame at sea level, against 300-332 m, 0.75-0.84 km beyond
    the near edge (incidence 19 deg).

    Parameters
    ----------
    path : str
        Path to the crop.

    Returns
    -------
    shapely.geometry.Polygon
        Longitude, latitude of the ring, closed, at the product's tie-point reference height: -180..180, or 0..360 when the crop
        crosses 180 degrees (insardev_toolkit.utils_grid.normalize_geometry).

    Examples
    --------
    >>> esa_footprint('ENV_399_2781_IS2/ENV_399_2781_IS2_20070813_VV.N1').bounds
    """
    from insardev_toolkit.utils_grid import footprint_window, normalize_geometry, unwrap_lon
    from shapely.geometry import Polygon

    header = esa_header(path)
    geo = header['geolocation']
    first = esa_first_line(header)
    last = first + header['main']['lines'] - 1
    # the 0-based product line of each tie line, and its tie points, in line order (distinct lines)
    lines = np.concatenate([geo['line_num'] - 1, geo['line_num'] + geo['num_lines'] - 2]).astype(np.float64)
    # the longitudes continuous across 180 degrees, about the first tie point: they are interpolated below
    lon = unwrap_lon(np.concatenate([geo['first_lon'], geo['last_lon']]), geo['first_lon'][0, 0])
    lat = np.concatenate([geo['first_lat'], geo['last_lat']])
    lines, index = np.unique(lines, return_index=True)
    lon, lat = lon[index], lat[index]

    # the tie points of the image's first and last lines: linear in line between the two tie lines that bracket each, or
    # extrapolated from the two end tie lines when the crop holds none beyond it
    ends = np.array([first, last], dtype=np.float64)
    k = np.clip(np.searchsorted(lines, ends), 1, len(lines) - 1)
    w = ((ends - lines[k - 1]) / (lines[k] - lines[k - 1]))[:, None]
    lon_end = lon[k - 1] + w * (lon[k] - lon[k - 1])
    lat_end = lat[k - 1] + w * (lat[k] - lat[k - 1])
    inside = (lines > first) & (lines < last)
    ring = ([(x, y) for x, y in zip(lon_end[0], lat_end[0])]
            + [(x, y) for x, y in zip(lon[inside, -1], lat[inside, -1])]
            + [(x, y) for x, y in zip(lon_end[1, ::-1], lat_end[1, ::-1])]
            + [(x, y) for x, y in zip(lon[inside, 0][::-1], lat[inside, 0][::-1])])
    return normalize_geometry(footprint_window(Polygon(ring + [ring[0]])))
