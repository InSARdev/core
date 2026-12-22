# ----------------------------------------------------------------------------
# insardev_toolkit
#
# This file is part of the InSARdev project: https://InSAR.dev
#
# Copyright (c) 2026, Alexey Pechnikov
#
# See the LICENSE file in the insardev_toolkit directory for license terms.
# ----------------------------------------------------------------------------
"""
Sentinel-1 burst SLC measurement stored as compressed HDF5 through h5py, and the legacy GeoTIFF.

A downloaded burst arrives as an uncompressed complex int16 GeoTIFF. It is stored as `<burst>.nc` instead: the
(re, im) int16 pairs zigzag-encoded as uint16 -- small magnitudes of either sign become small unsigned values,
which is what makes speckle compress -- in 256 x 256 chunks compressed by Blosc2 LZ4 with byte shuffle. That is
about 2x smaller than the GeoTIFF (77.8 MB for a 155 MB burst) and a whole burst reads in about 0.1 s.

The file is NetCDF4-structured HDF5 with dimension scales, but its data needs the Blosc2 filter of hdf5plugin: it
reads through h5py with hdf5plugin imported, as everything here does, while netCDF-C, xarray or GDAL open it and
fail at the first read unless that filter is on their HDF5 plugin path.

Bursts are small by design, so a burst is converted and read whole in memory, in bands of rows so that only one
band of temporaries exists at a time: the conversion peaks at about 200 MB above the burst's own bytes. Bursts
downloaded before keep their `<burst>.tiff`, and every reader here takes either file.

`burst_xmls()` writes the annotation, noise and calibration XMLs of a burst, the same files for every source (ASF,
CDSE, a local SAFE).

The path of an IW burst, `path_number()`, follows from its ESA burst ID. `S1_PLATFORMS` and `platform_names()` read
the platform names of a catalog search.

The Sentinel-1 RAW (level-0) bursts: their IDs (`raw_parse()`), files (`raw_path()`, `raw_exists()`), catalog rows
(`raw_rows()`, `raw_groups()`, `raw_catalog()`), echo packets (`raw_packets()`, `raw_window()`, `raw_select()`) and download
(`download_raw()`).
"""
import os
from datetime import datetime as _datetime
import numpy as np

SLC_CHUNKS = (256, 256, 2)
SLC_ENCODING = 'zigzag'
# rows converted and verified at a time, one chunk of rows
BAND = SLC_CHUNKS[0]


def zigzag_encode(iq, out=None):
    """int16 -> uint16 zigzag: 0, -1, 1, -2, 2 ... -> 0, 1, 2, 3, 4 ...; a foreign byte order is converted first."""
    iq = np.asarray(iq)
    if iq.dtype != np.int16:
        iq = iq.astype(np.int16)
    if out is None:
        out = np.empty(iq.shape, np.uint16)
    np.left_shift(iq.view(np.uint16), 1, out=out)
    sign = np.right_shift(iq, 15)  # 0 or -1
    np.bitwise_xor(out, sign.view(np.uint16), out=out)
    return out


def zigzag_decode(z, out=None):
    """uint16 zigzag -> int16, the inverse of zigzag_encode()."""
    z = np.asarray(z, np.uint16)
    if out is None:
        out = np.empty(z.shape, np.int16)
    u = out.view(np.uint16)
    np.right_shift(z, 1, out=u)
    sign = z & np.uint16(1)
    np.negative(sign, out=sign)  # 0 or 0xFFFF by unsigned wrap-around
    np.bitwise_xor(u, sign, out=u)
    return out


def _to_complex64(source):
    """
    Stored uint16 zigzag (lines, samples, 2) -> complex64 (lines, samples), from an h5py dataset or an array.

    Decoded in bands of rows into the float32 result, so that the result and one band of temporaries are the only
    allocations: reading a burst costs its complex64 size, not several times that.
    """
    lines, samples = source.shape[:2]
    out = np.empty((lines, samples, 2), np.float32)
    for r in range(0, lines, BAND):
        out[r:r + BAND] = zigzag_decode(source[r:r + BAND])
    return out.view(np.complex64)[..., 0]


def _compression():
    import hdf5plugin
    return hdf5plugin.Blosc2(cname='lz4', clevel=5, filters=hdf5plugin.Blosc2.SHUFFLE)


def tiff_pairs(tiff):
    """
    The int16 (re, im) pairs of a burst GeoTIFF, given as its bytes or as the path of its file, and its data offset.

    A Sentinel-1 burst TIFF is uncompressed with contiguous strips, so the pairs are a view of the bytes, or a
    read-only memory map of the file, with no decode and no copy: the samples of a file are read as they are used.
    Any other complex TIFF layout is decoded by tifffile.

    Returns
    -------
    tuple
        (int16 array (lines, samples, 2), data offset of the image in the TIFF).
    """
    import io
    from tifffile import TiffFile
    path = isinstance(tiff, (str, os.PathLike))
    # the file or the BytesIO is closed with the TiffFile: the TiffFile's reference cycle does not hold the TIFF until a
    # collection
    with (open(tiff, 'rb') if path else io.BytesIO(tiff)) as stream, TiffFile(stream) as tif:
        page = tif.pages[0]
        if page.ndim != 2 or page.dtype != np.complex64:
            raise ValueError(f'ERROR: burst TIFF is {page.dtype} {page.shape}, expected a 2D complex int16 image')
        lines, samples = (int(n) for n in page.shape)
        offsets, counts = page.dataoffsets, page.databytecounts
        data_offset = int(offsets[0])
        contiguous = (int(page.compression) == 1 and sum(counts) == lines * samples * 4
                      and all(offsets[i] + counts[i] == offsets[i + 1] for i in range(len(offsets) - 1)))
        if contiguous and path:
            iq = np.memmap(tiff, dtype=tif.byteorder + 'i2', mode='r', offset=data_offset, shape=(lines, samples, 2))
        elif contiguous:
            iq = np.frombuffer(tiff, dtype=tif.byteorder + 'i2', count=lines * samples * 2,
                               offset=data_offset).reshape(lines, samples, 2)
        else:
            # complex int16 reads as complex64, whose float32 parts hold every int16 exactly
            c = page.asarray()
            iq = c.view(np.float32).reshape(lines, samples, 2).astype(np.int16)
    return iq, data_offset


# The data offset of pairs_tiff(), the TIFF form of stored (re, im) pairs, and the byteOffset of every stored burst
# annotation and the tiff_data_offset of every stored burst: the same for every source. The TIFF a download delivers
# is not stored, and its header length comes from the server's TIFF writer (22534 bytes for a 1509-line ASF or CDSE
# burst), not from the burst.
PAIRS_TIFF_OFFSET = 8


def pairs_tiff(iq):
    """
    A burst GeoTIFF held in memory from int16 (re, im) pairs (lines, samples, 2): classic little-endian TIFF,
    complex int16 (SampleFormat 5, 32 bits), uncompressed, one strip, the image at offset 8 (PAIRS_TIFF_OFFSET).
    """
    import struct
    iq = np.asarray(iq)
    if iq.ndim != 3 or iq.shape[2] != 2:
        raise ValueError(f'ERROR: expected (lines, samples, 2) int16 pairs, got {iq.shape}')
    lines, samples = (int(n) for n in iq.shape[:2])
    data = np.ascontiguousarray(iq, dtype='<i2').tobytes()
    data_offset = PAIRS_TIFF_OFFSET
    tags = [(256, 4, samples), (257, 4, lines), (258, 3, 32), (259, 3, 1), (262, 3, 1), (273, 4, data_offset),
            (277, 3, 1), (278, 4, lines), (279, 4, len(data)), (339, 3, 5)]
    ifd = struct.pack('<H', len(tags))
    for code, kind, value in tags:
        ifd += struct.pack('<HHII', code, kind, 1, value) if kind == 4 else struct.pack('<HHIHH', code, kind, 1, value, 0)
    ifd += struct.pack('<I', 0)
    return b'II*\x00' + struct.pack('<I', data_offset + len(data)) + data + ifd


def _slc_write(iq, target):
    """
    The NetCDF4 file of int16 pairs written to `target` (a path or a binary file object) band by band, then read back
    and compared band by band. One encoded band and one read-back band are allocated once and reused for every band.
    """
    from .utils_files import h5open
    lines, samples = (int(n) for n in iq.shape[:2])
    chunks = tuple(min(c, n) for c, n in zip(SLC_CHUNKS, (lines, samples, 2)))
    encoded = np.empty((min(BAND, lines), samples, 2), np.uint16)
    with h5open(target, 'w') as f:
        dims = {}
        for name, n in (('azimuth', lines), ('range', samples), ('component', 2)):
            dims[name] = f.create_dataset(name, data=np.arange(n, dtype=np.int32), track_times=False)
            dims[name].make_scale(name)
        ds = f.create_dataset('slc', shape=(lines, samples, 2), dtype=np.uint16, chunks=chunks,
                              compression=_compression(), track_times=False)
        for i, name in enumerate(('azimuth', 'range', 'component')):
            ds.dims[i].attach_scale(dims[name])
        ds.attrs['encoding'] = SLC_ENCODING
        ds.attrs['description'] = 'complex int16 (re, im) pairs stored as zigzag uint16'
        # the byteOffset of the burst annotation: the data offset of the TIFF form of the pairs, which does not depend
        # on the TIFF the pairs came from (PAIRS_TIFF_OFFSET)
        ds.attrs['tiff_data_offset'] = PAIRS_TIFF_OFFSET
        for r in range(0, lines, BAND):
            n = min(BAND, lines - r)
            ds[r:r + n] = zigzag_encode(iq[r:r + n], out=encoded[:n])
    # a burst that is written is a burst that reads back: re-opened and compared band by band
    back = np.empty_like(encoded)
    with h5open(target) as f:
        ds = f['slc']
        if ds.shape != (lines, samples, 2) or ds.dtype != np.uint16 or ds.attrs.get('encoding') != SLC_ENCODING:
            raise ValueError(f'ERROR: burst NetCDF verification failed: {ds.shape} {ds.dtype}')
        for r in range(0, lines, BAND):
            n = min(BAND, lines - r)
            ds.read_direct(back[:n], np.s_[r:r + n])
            if not np.array_equal(back[:n], zigzag_encode(iq[r:r + n], out=encoded[:n])):
                raise ValueError('ERROR: burst NetCDF verification failed: decoded values differ from the TIFF')


def _slc_buffer(iq):
    """The NetCDF4 file content of int16 pairs as a BytesIO, written and verified band by band (_slc_write)."""
    import io
    buf = io.BytesIO()
    _slc_write(iq, buf)
    return buf


def slc_tiff_to_nc(tiff_bytes):
    """
    Convert a burst GeoTIFF held in memory into the NetCDF4 file content.

    Parameters
    ----------
    tiff_bytes : bytes
        The burst GeoTIFF (complex int16).

    Returns
    -------
    bytes
        The NetCDF4 file content, verified to decode to exactly the TIFF values.
    """
    iq, _ = tiff_pairs(tiff_bytes)
    return _slc_buffer(iq).getvalue()


def write_slc(tiff, path):
    """
    Store a burst GeoTIFF, given as its bytes or as the path of its file (tiff_pairs()), as `path` (.nc), atomically:
    written and verified in its temporary file (utils_files.write_atomic), which is removed when the write or the
    verification fails.

    Returns
    -------
    tuple
        (lines, samples) of the burst.
    """
    from .utils_files import write_atomic
    iq, _ = tiff_pairs(tiff)
    write_atomic(path, lambda tmp: _slc_write(iq, tmp))
    return slc_shape(path)


def measurement_path(measurement_dir, burst):
    """
    The measurement file of a burst: `<burst>.nc`, or the legacy `<burst>.tiff` when only that one exists.

    An empty file raises (utils_files.exists). When neither exists, the `.nc` path a download would create is
    returned.
    """
    from .utils_files import exists
    nc = os.path.join(measurement_dir, f'{burst}.nc')
    tiff = os.path.join(measurement_dir, f'{burst}.tiff')
    if exists(nc) or not exists(tiff):
        return nc
    return tiff


def is_nc(path):
    return os.path.splitext(path)[1].lower() == '.nc'


def slc_shape(path):
    """(lines, samples) of a burst measurement file."""
    if is_nc(path):
        from .utils_files import h5open
        with h5open(path) as f:
            return tuple(int(n) for n in f['slc'].shape[:2])
    from tifffile import TiffFile
    with TiffFile(path) as tif:
        return tuple(int(n) for n in tif.pages[0].shape[:2])


def tiff_data_offset(path):
    """The annotation byteOffset of a stored burst: the tiff_data_offset of its `.nc`, PAIRS_TIFF_OFFSET (a file written
    before keeps the data offset of the TIFF it was converted from), or the data offset of a legacy `.tiff`."""
    if is_nc(path):
        from .utils_files import h5open
        with h5open(path) as f:
            return int(f['slc'].attrs['tiff_data_offset'])
    from tifffile import TiffFile
    with TiffFile(path) as tif:
        return int(tif.pages[0].dataoffsets[0])


def read_slc(path):
    """
    Read a whole burst as complex64 (lines, samples).

    Parameters
    ----------
    path : str
        `<burst>.nc` or the legacy `<burst>.tiff`.
    """
    if is_nc(path):
        from .utils_files import h5open
        import hdf5plugin  # noqa: F401  registers the Blosc2 filter
        with h5open(path) as f:
            ds = f['slc']
            if ds.attrs.get('encoding') != SLC_ENCODING:
                raise ValueError(f'ERROR: {path} is not a burst SLC file (encoding {ds.attrs.get("encoding")!r})')
            return _to_complex64(ds)
    from tifffile import imread
    c = imread(path)
    return c if c.dtype == np.complex64 else c.astype(np.complex64)


class SlcReader:
    """
    Patches of a burst `.nc` file, answering the calls the alignment code makes on a rasterio dataset:
    `height`, `width`, `count` and `read(window=...)`, which returns complex64 (1, rows, cols). A window reaching
    past the burst edge is clipped to the burst, as rasterio does.
    """

    def __init__(self, path):
        import contextlib
        import hdf5plugin  # noqa: F401  registers the Blosc2 filter
        from .utils_files import h5open
        self._files = contextlib.ExitStack()
        self._ds = self._files.enter_context(h5open(path))['slc']
        if self._ds.attrs.get('encoding') != SLC_ENCODING:
            self._files.close()
            raise ValueError(f'ERROR: {path} is not a burst SLC file')
        self.height, self.width = (int(n) for n in self._ds.shape[:2])
        self.count = 1

    def read(self, indexes=None, window=None):
        if window is None:
            r0, c0, r1, c1 = 0, 0, self.height, self.width
        else:
            r0, c0 = int(window.row_off), int(window.col_off)
            r1, c1 = r0 + int(window.height), c0 + int(window.width)
        r0, c0 = max(r0, 0), max(c0, 0)
        r1, c1 = min(r1, self.height), min(c1, self.width)
        patch = _to_complex64(self._ds[r0:max(r1, r0), c0:max(c1, c0)])
        # rasterio: an integer band index gives 2D, no index or a list of them gives (bands, rows, cols)
        return patch if isinstance(indexes, (int, np.integer)) else patch[np.newaxis]

    def close(self):
        self._files.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def open_slc(path):
    """A patch reader for a burst: SlcReader for `.nc`, a rasterio dataset for the legacy `.tiff`."""
    if is_nc(path):
        return SlcReader(path)
    import rasterio
    return rasterio.open(path)


def _as_list(items):
    return items if isinstance(items, list) else [items]


def _filter_azimuth_time(items, start, stop, delta):
    """The items (one or a list) whose azimuthTime is within delta seconds of [start, stop]."""
    from datetime import datetime, timedelta
    low, high = start - timedelta(seconds=delta), stop + timedelta(seconds=delta)
    return [item for item in _as_list(items)
            if low <= datetime.strptime(item['azimuthTime'], '%Y-%m-%dT%H:%M:%S.%f') <= high]


def processing_record(manifest):
    """
    ESA's processing record of a Sentinel-1 SLC product, from its SAFE manifest: the 'SLC Processing' step, its
    start, the IPF software and version, and the auxiliary files AUX_INS, AUX_CAL and AUX_PP1 it used.

    An SLC manifest nests its safe:processing elements (SLC Post Processing, then SLC Processing, then the level-0
    generation); the record is the first one named 'SLC Processing', read by its namespace
    (http://www.esa.int/safe/sentinel-1.0), its software from safe:facility/safe:software and the auxiliary files
    from its own safe:resource elements by their role. A resource name is kept without its path and without '.SAFE'.

    Parameters
    ----------
    manifest : bytes or str
        The XFDU manifest (manifest.safe, or the <xfdu:XFDU> element of an ASF burst manifest).

    Returns
    -------
    dict or None
        dict(software=, version=, start=, AUX_INS=, AUX_CAL=, AUX_PP1=), all str; a role or attribute that is absent
        gives None. None when the manifest has no 'SLC Processing' element.

    Raises
    ------
    xml.etree.ElementTree.ParseError
        If the manifest is not XML.

    Examples
    --------
    >>> manifest = ('<xfdu:XFDU xmlns:xfdu="urn:ccsds:schema:xfdu:1" xmlns:safe="http://www.esa.int/safe/sentinel-1.0">'
    ...             '<safe:processing name="SLC Processing" start="2025-05-16T18:08:17.000000"><safe:facility>'
    ...             '<safe:software name="Sentinel-1 IPF" version="003.91"/></safe:facility>'
    ...             '<safe:resource name="/data/S1C_AUX_INS_V20250224T000000_G20250324T091341.SAFE" role="AUX_INS"/>'
    ...             '</safe:processing></xfdu:XFDU>')
    >>> processing_record(manifest)['AUX_INS']
    'S1C_AUX_INS_V20250224T000000_G20250324T091341'
    """
    import xml.etree.ElementTree as ET
    safe = '{http://www.esa.int/safe/sentinel-1.0}'
    root = ET.fromstring(manifest)
    step = next((element for element in root.iter(f'{safe}processing') if element.get('name') == 'SLC Processing'),
                None)
    if step is None:
        return None
    software = step.find(f'{safe}facility/{safe}software')
    record = dict(software=None if software is None else software.get('name'),
                  version=None if software is None else software.get('version'),
                  start=step.get('start'))
    for role in ('AUX_INS', 'AUX_CAL', 'AUX_PP1'):
        resource = next((element for element in step.findall(f'{safe}resource') if element.get('role') == role), None)
        name = None if resource is None else resource.get('name')
        if name is not None:
            # the file name without the folder of the processing node and without the SAFE extension
            name = name.rsplit('/', 1)[-1]
            name = name[:-len('.SAFE')] if name.endswith('.SAFE') else name
        record[role] = name
    return record


def stored_processing(annotation):
    """
    The processing record stored in a burst annotation by burst_xmls(processing=...): the same dict as
    processing_record() gives.

    Parameters
    ----------
    annotation : bytes or str
        The bytes of a stored annotation, or its path.

    Returns
    -------
    dict or None
        dict(software=, version=, start=, AUX_INS=, AUX_CAL=, AUX_PP1=), an absent one None; None when the annotation
        holds no processingRecord element.

    Raises
    ------
    xml.etree.ElementTree.ParseError
        If the annotation is not XML.

    Examples
    --------
    >>> stored_processing(b'<product><processingRecord software="Sentinel-1 IPF" version="003.91" '
    ...                   b'start="2025-05-16T18:08:17.000000"><resource role="AUX_CAL">S1C_AUX_CAL_V1</resource>'
    ...                   b'</processingRecord></product>')['AUX_CAL']
    'S1C_AUX_CAL_V1'
    """
    import xml.etree.ElementTree as ET
    if isinstance(annotation, (bytes, bytearray)):
        root = ET.fromstring(annotation)
    else:
        root = ET.parse(annotation).getroot()
    element = root.find('processingRecord')
    if element is None:
        return None
    roles = {resource.get('role'): resource.text for resource in element.findall('resource')}
    record = dict(software=element.get('software'), version=element.get('version'), start=element.get('start'))
    record.update({role: roles.get(role) for role in ('AUX_INS', 'AUX_CAL', 'AUX_PP1')})
    return record


def burst_xmls(annotation, noise, calibration, burst_index, byte_offset, noise_azimuth_line=None, orbit=None,
               processing=None):
    """
    The annotation, noise and calibration XML files of one burst, as every source stores them: ASF.download (from
    the burst manifest), CDSE.download (from the burst product) and PyGMTSAR.safeload (from a SAFE).

    The entries of the burst are kept, with their lines counted from the first line of the burst, and the rest of
    the source XMLs is kept as it is, such as the attributes of the noise azimuth vector list.

    Parameters
    ----------
    annotation, noise, calibration : dict
        The <product>, <noise> and <calibration> elements of the source XMLs, parsed by xmltodict; they are changed
        in place. Their lines count from the first line of the source's burst list.
    burst_index : int
        The burst in the annotation burst list.
    byte_offset : int
        The byteOffset of the burst: PAIRS_TIFF_OFFSET, or tiff_data_offset() of a stored measurement.
    noise_azimuth_line : int, optional
        The first line of the burst in the lines of the noise azimuth vector, when that vector counts its lines from
        another first line than the rest of the source XMLs (CDSE). Default: that of the rest.
    orbit : tuple, optional
        (source, records): the orbit file name (.EOF) and its records around the burst, as EOF._orbit_records
        returns them for the burst. When given, the orbit list of the annotation is replaced by the records from the
        last one at or before utils_eof.ORBIT_MARGIN seconds before the burst start to the first one at or after
        ORBIT_MARGIN seconds after its stop, tagged by the source (utils_eof.set_orbit); the noise and calibration
        files are not changed. Default None: the orbit list of the source annotation is kept.
    processing : dict, optional
        ESA's processing record of the source product, as processing_record() gives it. When given, it is the last
        element of the annotation, <processingRecord software= version= start=> with one <resource role=> per
        auxiliary file present (read back by stored_processing()). Default None: no such element.

    Returns
    -------
    tuple of bytes
        The annotation, noise and calibration files (UTF-8).
    """
    import xmltodict
    from datetime import datetime, timedelta

    lines_per_burst = int(annotation['swathTiming']['linesPerBurst'])
    first_line = lines_per_burst * burst_index
    start_utc = _as_list(annotation['swathTiming']['burstList']['burst'])[burst_index]['azimuthTime']
    start = datetime.strptime(start_utc, '%Y-%m-%dT%H:%M:%S.%f')
    interval = float(annotation['imageAnnotation']['imageInformation']['azimuthTimeInterval'])
    stop = start + timedelta(seconds=(lines_per_burst - 1) * interval)
    stop_utc = stop.strftime('%Y-%m-%dT%H:%M:%S.%f')

    def header(element):
        element['startTime'] = start_utc
        element['stopTime'] = stop_utc
        element['imageNumber'] = '001'
        return element

    def vectors(items, delta=3):
        # the entries of the burst time, their lines counted from the burst
        items = _filter_azimuth_time(items, start, stop, delta)
        for item in items:
            item['line'] = str(int(item['line']) - first_line)
        return items

    product = {'adsHeader': header(annotation['adsHeader'])}
    if 'qualityInformation' in annotation:
        product['qualityInformation'] = {key: annotation['qualityInformation'][key]
                                         for key in ('productQualityIndex', 'qualityDataList')
                                         if key in annotation['qualityInformation']}
    if 'generalAnnotation' in annotation:
        product['generalAnnotation'] = annotation['generalAnnotation']
    image = annotation['imageAnnotation']
    image['imageInformation']['productFirstLineUtcTime'] = start_utc
    image['imageInformation']['productLastLineUtcTime'] = stop_utc
    image['imageInformation']['productComposition'] = 'Assembled'
    image['imageInformation']['sliceNumber'] = '0'
    image['imageInformation']['sliceList'] = {'@count': '0'}
    image['imageInformation']['numberOfLines'] = str(lines_per_burst)
    product['imageAnnotation'] = image
    if 'dopplerCentroid' in annotation:
        doppler = annotation['dopplerCentroid']
        items = _filter_azimuth_time(doppler['dcEstimateList']['dcEstimate'], start, stop, 3)
        doppler['dcEstimateList'] = {'@count': len(items), 'dcEstimate': items}
        product['dopplerCentroid'] = doppler
    if 'antennaPattern' in annotation:
        antenna = annotation['antennaPattern']
        items = _filter_azimuth_time(antenna['antennaPatternList']['antennaPattern'], start, stop, 3)
        antenna['antennaPatternList'] = {'@count': len(items), 'antennaPattern': items}
        product['antennaPattern'] = antenna
    timing = annotation['swathTiming']
    items = _filter_azimuth_time(timing['burstList']['burst'], start, start, 1)
    if len(items) != 1:
        raise ValueError(f'ERROR: {len(items)} bursts at {start_utc} in the annotation, expected 1.')
    items[0]['byteOffset'] = byte_offset
    timing['burstList'] = {'@count': len(items), 'burst': items}
    product['swathTiming'] = timing
    grid = annotation['geolocationGrid']
    items = vectors(grid['geolocationGridPointList']['geolocationGridPoint'], 1)
    grid['geolocationGridPointList'] = {'@count': len(items), 'geolocationGridPoint': items}
    product['geolocationGrid'] = grid
    for key in ('coordinateConversion', 'swathMerging'):
        if key in annotation:
            product[key] = annotation[key]
    if processing is not None:
        # ESA's processing record as the last element; set_orbit below edits only the orbit list
        record = {f'@{key}': processing[key] for key in ('software', 'version', 'start')
                  if processing.get(key) is not None}
        resources = [{'@role': role, '#text': processing[role]} for role in ('AUX_INS', 'AUX_CAL', 'AUX_PP1')
                     if processing.get(role) is not None]
        if resources:
            record['resource'] = resources
        product['processingRecord'] = record

    noise_out = {'adsHeader': header(noise['adsHeader'])}
    for key in ('noiseVector', 'noiseRangeVector'):
        if f'{key}List' in noise:
            items = vectors(noise[f'{key}List'].get(key, []))
            noise_out[f'{key}List'] = {'@count': len(items), key: items}
    if 'noiseAzimuthVectorList' in noise:
        azimuth = noise['noiseAzimuthVectorList']
        vector = azimuth['noiseAzimuthVector']
        line0 = first_line if noise_azimuth_line is None else noise_azimuth_line
        text = vector['line']['#text'] if isinstance(vector['line'], dict) else vector['line']
        lines = [int(line) for line in text.split()]
        # the vector lines from the last one at or before the first line of the burst to the first one at or after
        # its last line (the first or last line of the vector when there is none)
        lower = ([line for line in lines if line <= line0] or [lines[0]])[-1]
        upper = ([line for line in lines if line >= line0 + lines_per_burst - 1] or [lines[-1]])[0]
        mask = [lower <= line <= upper for line in lines]
        lines = [line - line0 for line, keep in zip(lines, mask) if keep]
        vector['firstAzimuthLine'] = lower - line0
        vector['lastAzimuthLine'] = upper - line0
        vector['line'] = {'@count': len(lines), '#text': ' '.join(str(line) for line in lines)}
        lut = vector['noiseAzimuthLut']
        lut = (lut['#text'] if isinstance(lut, dict) else lut).split()
        lut = [value for value, keep in zip(lut, mask) if keep]
        vector['noiseAzimuthLut'] = {'@count': len(lut), '#text': ' '.join(lut)}
        noise_out['noiseAzimuthVectorList'] = azimuth

    calibration_out = {'adsHeader': header(calibration['adsHeader'])}
    if 'calibrationInformation' in calibration:
        calibration_out['calibrationInformation'] = calibration['calibrationInformation']
    if 'calibrationVectorList' in calibration:
        items = vectors(calibration['calibrationVectorList'].get('calibrationVector', []))
        calibration_out['calibrationVectorList'] = {'@count': len(items), 'calibrationVector': items}

    files = tuple(xmltodict.unparse({root: content}, pretty=True, indent='  ').encode('utf-8')
                  for root, content in (('product', product), ('noise', noise_out), ('calibration', calibration_out)))
    if orbit is None:
        return files
    from .utils_eof import set_orbit
    source, records = orbit
    return (set_orbit(files[0], source, records),) + files[1:]


def iw2_annotation_xml(metadata, polarization):
    """
    The annotation XML of the IW2 product of a burst manifest, stored with the IW1 and IW3 bursts of the scene: the
    bistatic term of the ECEF range reads its slantRangeTime, numberOfSamples and rangeSamplingRate.

    The manifest holds the subswath products of the polarization, the IW2 one found by the swath its annotation names (the
    archive does not always hold it, so it is not at a fixed position). The product is written as the manifest holds it,
    every element of the subswath annotation (it is not cut to a burst).

    Parameters
    ----------
    metadata : dict
        The <metadata> element of the burst manifest, parsed by xmltodict: the lists 'product', 'noise' and
        'calibration' of the three subswaths, each with 'polarisation' and 'content'.
    polarization : str
        The polarization of the burst, e.g. 'VV'; the IW2 product must have the same.

    Returns
    -------
    bytes or None
        The IW2 annotation (UTF-8). None, with a WARNING, when the manifest holds no IW2 product of the polarization
        (the archive lacks it): the burst is then stored without it.
    """
    import xmltodict

    products = [product for product in _as_list(metadata['product'])
                if product['content'].get('adsHeader', {}).get('swath') == 'IW2' and product.get('polarisation') == polarization]
    if not products:
        print(f'WARNING: the burst manifest holds no IW2 product of {polarization}: the IW2 annotation is not stored.')
        return None
    return xmltodict.unparse({'product': products[0]['content']}, pretty=True, indent='  ').encode('utf-8')


# The Sentinel-1 IW burst ID, ESA Sentinel-1 Level 1 Detailed Algorithm Definition (SEN-TN-52-7445, issue 2/4,
# section 9.25 "Burst ID", eqs. 9-89..9-91): the orbit period of the 12-day repeat cycle of 175 orbits, the preamble
# time and the IW burst cycle time, in seconds.
S1_ORBIT_PERIOD = 12 * 24 * 3600 / 175
S1_IW_PREAMBLE = 2.299849
S1_IW_BURST_CYCLE = 2.758273
# the IW burst IDs of one repeat cycle, 1 to this one
S1_IW_BURST_IDS = 1 + int((175 * S1_ORBIT_PERIOD - S1_IW_PREAMBLE) // S1_IW_BURST_CYCLE)


def path_number(burst_id):
    """Path (relative orbit, 1-175) of a Sentinel-1 IW burst, from its ESA burst ID.

    ESA numbers the IW bursts of the repeat cycle from the ascending node crossing (ANX) of path 1 on,
    burst ID = 1 + floor((dt - Tpre) / Tbeam) for a burst dt seconds after it. A burst ID b so starts at
    dt = Tpre + (b - 1) * Tbeam, on path floor(dt / Torb) + 1. The path is a property of the burst: the same on
    every date and for every satellite (S1A, S1B, S1C, S1D), and the path of the ASF fullBurstID. It is not always
    the relative orbit of the product: a product that starts before an ANX carries the previous path, while its
    bursts past the ANX belong to the next one.

    Parameters
    ----------
    burst_id : int or str
        The ESA burst ID, e.g. 262885 or '038599' as in the burst name 'S1_038599_IW2_...'.

    Returns
    -------
    int
        The path number.

    Raises
    ------
    ValueError
        For a burst ID outside the IW burst IDs of the repeat cycle.
    """
    import math
    burst_id = int(burst_id)
    if not 1 <= burst_id <= S1_IW_BURST_IDS:
        raise ValueError(f'Sentinel-1 IW burst ID {burst_id} is outside 1..{S1_IW_BURST_IDS}.')
    return math.floor((S1_IW_PREAMBLE + (burst_id - 1) * S1_IW_BURST_CYCLE) / S1_ORBIT_PERIOD) + 1



# the Sentinel-1 platform names of the ASF and CDSE catalog searches: 'SENTINEL-1' is every satellite
S1_PLATFORMS = ('SENTINEL-1', 'SENTINEL-1A', 'SENTINEL-1B', 'SENTINEL-1C', 'SENTINEL-1D')


def platform_names(platform):
    """The platform names of one name, a comma-separated string or a list, e.g. 'SENTINEL-1C,SENTINEL-1D' or
    ['SENTINEL-1C', 'SENTINEL-1D'], without surrounding spaces."""
    return [name.strip() for name in (platform.split(',') if isinstance(platform, str) else platform)]


# The relative orbit (track) of a Sentinel-1 product from its absolute orbit, ESA's SAR Mission Performance Cluster,
# https://sar-mpc.eu/about/faq/ "How to get the relative orbit number of a product?": mod(orbit - K, 175) + 1, with K per
# satellite and period: S1C changes K on 2026-06-24 (the transition from S1A+S1C to S1C+S1D operation). Per platform
# (the names of S1_PLATFORMS), a list of (start, K), start a UTC datetime or None (the whole mission). Measured on the
# catalog 2026-12-21: S1A 73, S1B 27, S1C 172 through 2026-06-08 and 99 from 2026-06-25, S1D 42.
S1_RELATIVE_ORBIT = {
    'SENTINEL-1A': [(None, 73)],
    'SENTINEL-1B': [(None, 27)],
    'SENTINEL-1C': [(None, 172), (_datetime(2026, 6, 24), 99)],
    'SENTINEL-1D': [(None, 42)],
}


def relative_orbit(platform, orbit, time):
    """
    The relative orbit (track, 1-175) of a Sentinel-1 product from its absolute orbit: mod(orbit - K, 175) + 1 with the
    K of its satellite valid at its time (S1_RELATIVE_ORBIT, ESA's SAR Mission Performance Cluster formula).

    Parameters
    ----------
    platform : str
        The satellite as the catalog names it, e.g. 'Sentinel-1A' or 'SENTINEL-1C' (any case).
    orbit : int or str
        The absolute orbit.
    time : str or datetime.datetime or None
        The acquisition time, UTC: an ISO string such as the catalog startTime '2026-06-25T05:57:12Z' or a datetime (a
        naive one is UTC). Needed only where K changes (S1C).

    Returns
    -------
    int or None
        The relative orbit, or None for a platform not in the table, no orbit, or no time where K changes.

    Examples
    --------
    >>> relative_orbit('Sentinel-1A', 64735, '2026-05-29T17:25:00Z')
    88
    >>> relative_orbit('Sentinel-1A', 64734, '2026-05-29T17:00:00Z')
    87
    >>> relative_orbit('Sentinel-1A', 64741, '2026-05-30T05:00:00Z')
    94
    >>> relative_orbit('SENTINEL-1C', 8258, '2026-06-25T05:57:00Z')
    110
    >>> relative_orbit('Sentinel-1C', 8258, None) is None
    True
    >>> relative_orbit('NISAR', 1, '2026-06-25T05:57:00Z') is None
    True
    """
    from datetime import datetime, timezone
    periods = S1_RELATIVE_ORBIT.get((platform or '').strip().upper())
    if periods is None or orbit is None or (time is None and len(periods) > 1):
        return None
    if isinstance(time, str):
        time = datetime.fromisoformat(time)
    if time is not None and time.tzinfo is not None:
        time = time.astimezone(timezone.utc).replace(tzinfo=None)
    # the K of the latest period started at the time
    K = [K for start, K in periods if start is None or start <= time][-1]
    return (int(orbit) - K) % 175 + 1


def polarizations(polarization, example="'VV' or ['VV', 'VH']"):
    """
    The polarizations requested from a downloader (ASF, CDSE) as a list of upper-case names, or None for None.

    Parameters
    ----------
    polarization : None, str or list
        The polarization argument of the download.
    example : str, optional
        The valid values named in the error of an empty list. Default: those of Sentinel-1.

    Raises
    ------
    ValueError
        For an empty list, which selects nothing to download.
    """
    if polarization is None:
        return None
    names = [polarization.upper()] if isinstance(polarization, str) else [p.upper() for p in polarization]
    if not names:
        raise ValueError(f'ERROR: polarization={polarization!r} selects no polarization. Use polarization=None or '
                         f'name them, e.g. {example}.')
    return names


# the largest read of the calibration preamble stream of a Sentinel-1 RAW datatake (raw_preamble): stored bytes or
# compressed bytes of a deflate member, 16 MiB
_RAW_PREAMBLE_BLOCK = 16 * 1024 * 1024


def raw_path(basedir, fullBurstID, burst):
    """
    The files of one Sentinel-1 RAW burst (one polarization), in the folder of the SLC burst (its fullBurstID).

    Parameters
    ----------
    basedir : str
        Base directory of the RAW bursts.
    fullBurstID : str
        The burst folder, the catalog's fullBurstID such as '095_202699_IW2'.
    burst : str
        The RAW burst ID (raw_parse), such as 'S1_202699_IW2_20240703T051908_VV_4680-RAW'.

    Returns
    -------
    dict
        'measurement' <basedir>/<fullBurstID>/measurement/<burst>.dat (the burst's echo packets), 'annotation'
        <basedir>/<fullBurstID>/annotation/<burst>.dat (their 26-byte annot records) and 'manifest'
        <basedir>/<fullBurstID>/annotation/<burst>.safe (the RAW product's manifest.safe).

    Examples
    --------
    >>> raw_path('raw', '095_202699_IW2', 'S1_202699_IW2_20240703T051908_VV_4680-RAW')['measurement']
    'raw/095_202699_IW2/measurement/S1_202699_IW2_20240703T051908_VV_4680-RAW.dat'
    """
    import os
    folder = os.path.join(basedir, fullBurstID)
    return {'measurement': os.path.join(folder, 'measurement', f'{burst}.dat'),
            'annotation': os.path.join(folder, 'annotation', f'{burst}.dat'),
            'manifest': os.path.join(folder, 'annotation', f'{burst}.safe')}


def raw_datatake_path(basedir, datatake, polarization):
    """
    The files of the calibration preamble of one Sentinel-1 datatake (one polarization): the packets at the start of
    the datatake's first slice, before its first echo packet (raw_preamble), and that slice's manifest.safe.

    Parameters
    ----------
    basedir : str
        Base directory of the RAW bursts.
    datatake : str
        The datatake key <S1x>_<DTID>: the satellite and the datatake ID as 6 upper-case hexadecimal characters, such
        as 'S1A_06A51D' (raw_datatake).
    polarization : str
        The polarization, such as 'VV'.

    Returns
    -------
    dict
        'measurement' <basedir>/datatake/measurement/<datatake>_<POL>.dat (the preamble packets) and 'manifest'
        <basedir>/datatake/annotation/<datatake>_<POL>.safe (the first slice's manifest.safe).

    Examples
    --------
    >>> raw_datatake_path('raw', 'S1A_06A51D', 'VV')['measurement']
    'raw/datatake/measurement/S1A_06A51D_VV.dat'
    """
    import os
    folder = os.path.join(basedir, 'datatake')
    name = f'{datatake}_{polarization.upper()}'
    return {'measurement': os.path.join(folder, 'measurement', f'{name}.dat'),
            'manifest': os.path.join(folder, 'annotation', f'{name}.safe')}


def raw_datatake(manifest):
    """
    The datatake key of a Sentinel-1 RAW product from its manifest.safe: <S1x>_<DTID>, the satellite from the
    familyName and number of the platform element (SENTINEL-1 and A -> S1A) and the datatake ID, the decimal
    missionDataTakeID as 6 upper-case hexadecimal characters (as in the product's fileID).

    The elements as a RAW (level-0) manifest names them (read on the manifest of
    S1B_IW_RAW__0SSH_20200601T083207_20200601T083239_021837_029732_3492, 2026-12-17): safe:platform with its own
    safe:familyName and safe:number (its safe:instrument has a familyName too), safe the namespace
    http://www.esa.int/safe/sentinel-1.0; s1sar:missionDataTakeID in s1sar:standAloneProductInformation, s1sar the
    namespace http://www.esa.int/safe/sentinel-1.0/sentinel-1/sar (a level-1 manifest names it s1sarl1, another
    namespace).

    Parameters
    ----------
    manifest : bytes or str
        The content of the manifest.safe.

    Returns
    -------
    str
        The datatake key, such as 'S1A_06A51D'.

    Raises
    ------
    ValueError
        One line: a manifest that is not XML, or one without the element named (safe:platform, its safe:familyName
        SENTINEL-1 and its safe:number A to D, s1sar:missionDataTakeID as a decimal number).

    Examples
    --------
    >>> manifest = ('<xfdu:XFDU xmlns:xfdu="urn:ccsds:schema:xfdu:1"><platform xmlns="http://www.esa.int/safe/sentinel-1.0">'
    ...             '<familyName>SENTINEL-1</familyName><number>A</number></platform><standAloneProductInformation '
    ...             'xmlns="http://www.esa.int/safe/sentinel-1.0/sentinel-1/sar"><missionDataTakeID>435485'
    ...             '</missionDataTakeID></standAloneProductInformation></xfdu:XFDU>')
    >>> raw_datatake(manifest)
    'S1A_06A51D'
    """
    import xml.etree.ElementTree as ET
    safe = '{http://www.esa.int/safe/sentinel-1.0}'
    s1sar = '{http://www.esa.int/safe/sentinel-1.0/sentinel-1/sar}'
    try:
        root = ET.fromstring(manifest)
    except ET.ParseError as e:
        raise ValueError(f'Sentinel-1 RAW manifest.safe is not an XML document ({e})') from None
    platform = next(root.iter(f'{safe}platform'), None)
    if platform is None:
        raise ValueError('Sentinel-1 RAW manifest.safe has no safe:platform element')
    # the platform's own familyName and number (its instrument element has a familyName too)
    family, number = platform.find(f'{safe}familyName'), platform.find(f'{safe}number')
    family = None if family is None else (family.text or '').strip()
    number = None if number is None else (number.text or '').strip()
    if family != 'SENTINEL-1':
        raise ValueError(f"Sentinel-1 RAW manifest.safe: safe:familyName of safe:platform is {family!r}, "
                         f"not 'SENTINEL-1'")
    if number not in ('A', 'B', 'C', 'D'):
        raise ValueError(f"Sentinel-1 RAW manifest.safe: safe:number of safe:platform is {number!r}, not one of "
                         f"A, B, C, D")
    take = next(root.iter(f'{s1sar}missionDataTakeID'), None)
    take = None if take is None else (take.text or '').strip()
    if take is None or not take.isdigit():
        raise ValueError(f'Sentinel-1 RAW manifest.safe: s1sar:missionDataTakeID is {take!r}, not a decimal number')
    return f'S1{number}_{int(take):06X}'


def raw_exists(basedir, burst):
    """
    Check if a Sentinel-1 RAW burst is completely downloaded: its burst folder (the glob *_<burst digits>_<IW> under
    basedir, as ASF._burst_exists) holds the three files of raw_path, and the two files of its datatake's calibration
    preamble exist (raw_datatake_path of the datatake key read from the burst's stored manifest, raw_datatake, and the
    burst's polarization); for a cross-pol burst (VH, HV) also those of the datatake's co-pol channel (VV, HH), whose
    calibration pulses its focusing reads (a cross-pol receiver sees the transmit pulses only as leakage).

    Parameters
    ----------
    basedir : str
        Base directory of the RAW bursts.
    burst : str
        The RAW burst ID (raw_parse), such as 'S1_202699_IW2_20240703T051908_VV_4680-RAW'.

    Returns
    -------
    bool
        False without a burst folder; True if the three files exist and are regular files and so are the two
        datatake files. An empty one raises.

    Raises
    ------
    ValueError
        For several burst folders of the burst, or an ID that is not a RAW burst ID; a stored manifest without its
        datatake key (raw_datatake).

    Examples
    --------
    >>> raw_exists('raw', 'S1_202699_IW2_20240703T051908_VV_4680-RAW')
    False
    """
    import os
    from glob import glob
    from .utils_files import exists

    info = raw_parse(burst)
    matching_dirs = glob(f"*_{info['burstID']}_{info['swath']}", root_dir=basedir)
    if not matching_dirs:
        return False
    if len(matching_dirs) > 1:
        raise ValueError(f'ERROR: Multiple burstId directories found for {burst}: {matching_dirs}. '
                       f'This indicates inconsistent data that cannot be processed.')
    files = raw_path(basedir, matching_dirs[0], burst)
    # every file is checked, so that an empty one raises
    present = [exists(filepath) and os.path.isfile(filepath) for filepath in files.values()]
    if not all(present):
        return False
    # the datatake's calibration preamble, by the key of the burst's stored manifest
    with open(files['manifest'], 'rb') as f:
        datatake = raw_datatake(f.read())
    pol = info['polarization']
    preamble = [path for p in dict.fromkeys((pol, pol[0] * 2)) for path in raw_datatake_path(basedir, datatake, p).values()]
    present = [exists(filepath) and os.path.isfile(filepath) for filepath in preamble]
    return all(present)


def raw_groups(ids):
    """
    The groups of Sentinel-1 RAW burst IDs that one RAW product (slice) holds: one hex and one acquisition.

    The IDs are grouped by their hex (the 4 characters of the RAW product's fileID before '-RAW'): within one hex, the
    IDs sorted by their times T, a new group starts at a T more than 40 s after the group's first T (one product's
    bursts lie within 28 s of its start; products of other dates may share a hex). Each group is searched in the
    catalog on its own (raw_catalog), by one lookup job of download_raw.

    Parameters
    ----------
    ids : list
        Sentinel-1 RAW burst IDs (raw_parse).

    Returns
    -------
    list of list
        The groups, those of each hex in the order of the hex's first ID in ids, then by time; the IDs of a group
        sorted by T, each once.

    Raises
    ------
    ValueError
        An ID that is not a RAW burst ID (raw_parse).

    Examples
    --------
    >>> raw_groups(['S1_202700_IW2_20240703T051910_VV_4680-RAW', 'S1_202699_IW2_20170601T051900_VV_4680-RAW',
    ...             'S1_202699_IW2_20240703T051908_VV_4680-RAW'])
    [['S1_202699_IW2_20170601T051900_VV_4680-RAW'], ['S1_202699_IW2_20240703T051908_VV_4680-RAW', 'S1_202700_IW2_20240703T051910_VV_4680-RAW']]
    """
    from datetime import timedelta

    bursts = {i: raw_parse(i) for i in dict.fromkeys(ids)}
    by_hex = {}
    for burst, info in bursts.items():
        by_hex.setdefault(info['hex'].upper(), []).append(burst)
    groups = []
    for hexid, members in by_hex.items():
        for burst in sorted(members, key=lambda b: bursts[b]['time']):
            if not groups or groups[-1][0] != hexid \
                    or bursts[burst]['time'] - bursts[groups[-1][1][0]]['time'] > timedelta(seconds=40):
                groups.append((hexid, []))
            groups[-1][1].append(burst)
    return [members for _, members in groups]


def raw_catalog(ids, retries, timeout_second, errors=None):
    """
    The catalog entries of Sentinel-1 RAW bursts: the RAW product (slice) of each burst, its burst folder and its
    datatake key, found by catalog searches. ASF.download of burst IDs calls it per group (raw_groups) in the lookup
    jobs of download_raw (stage 1, bar 'Searching ASF RAW Bursts'), in parallel, before any ZIP is read; the first
    slice of each datatake is not searched here (raw_first_slices, stage 2 of download_raw).

    The IDs are grouped by their hex and acquisition (raw_groups). Per group, one search of the RAW products (IW, no
    platform: at the RAW level the catalog answers the family name SENTINEL-1 or a list of satellites with the S1A
    products only) over the times T of its bursts widened by 40 s each side: of the products whose fileID has the
    group's hex, exactly one must have name start <= T and T + 4 s <= name stop (the rule of ASF.search, raw_rows).
    Then one search of the bursts (the product's platform, IW) over the times T widened by 10 s each side (the
    catalog's time filter leaves out a burst named T from a window that ends 2 s after T): the fullBurstID of a burst
    is the one of the catalog rows whose sceneName starts with S1_<burst digits>_<IW>_<T>_ (any polarization, any
    hex): the relative orbit is read from the catalog, never derived. The datatake key <S1x>_<DTID> of a burst is
    read from its product's fileID `S1A_IW_RAW__0SDV_<start>_<stop>_<orbit>_<DTID>_<hex>-RAW`: the satellite (its
    first 3 characters) and the datatake field (the one before the last, the datatake ID in hexadecimal, upper case),
    the key raw_datatake reads from the product's manifest.safe (download_raw checks the two agree before anything of
    a product is written).

    Parameters
    ----------
    ids : list
        Sentinel-1 RAW burst IDs (raw_parse), such as 'S1_202699_IW2_20240703T051908_VV_4680-RAW'.
    retries : int
        Attempts of each catalog search, the first one included (HTTP.attempts), as ASF._alos1_catalog: passed to
        both searches (asf_search.search, _asf_query).
    timeout_second : float
        Seconds waited between the attempts, passed to both searches as retries.
    errors : dict or None
        None raises the first refusal below. A dict receives instead {ID: the refusal's one-line text} of every
        refused ID, which is left out of the answer, and the other IDs are answered (download_raw: a refused burst
        is that burst's failure). Default None.

    Returns
    -------
    dict
        {ID: dict(fileID, url, bytes (int, the catalog size of the product's ZIP, the size ASF serves), fullBurstID,
        datatake (the key <S1x>_<DTID> of its product's fileID))}.

    Raises
    ------
    ValueError
        An ID that is not a RAW burst ID; and, errors None, one line naming the ID: no RAW product or several that
        hold the burst, no burst row of the burst, or burst rows that disagree on the fullBurstID.

    Examples
    --------
    >>> raw_catalog(['S1_202699_IW2_20240703T051908_VV_4680-RAW'], 30, 3)
    """
    import re
    from datetime import datetime, timedelta
    from .ASF import asf_search

    def when(text):
        return datetime.strptime(text, '%Y%m%dT%H%M%S')

    def refuse(burst, text):
        # a refusal of one ID: raised, or recorded in errors with the ID left out
        if errors is None:
            raise ValueError(text)
        errors[burst] = text

    bursts = {i: raw_parse(i) for i in dict.fromkeys(ids)}
    catalog = {}
    for members in raw_groups(bursts):
        hexid = bursts[members[0]]['hex'].upper()
        times = [bursts[b]['time'] for b in members]
        # the RAW products of every Sentinel-1 satellite: no platform (IW RAW products are Sentinel-1 only); at the RAW
        # level the catalog answers a family name (SENTINEL-1) or a list of satellites with the S1A products only
        raws = [product.geojson() for product in asf_search.search(
            start=(min(times) - timedelta(seconds=40)).isoformat(),
            end=(max(times) + timedelta(seconds=40)).isoformat(),
            processingLevel='RAW', beamMode='IW', platform=None, retries=retries,
            timeout_second=timeout_second)]
        # the products of the group's hex: (fileID, name start, name stop, feature), the start and stop of the name in
        # whole seconds
        products = []
        for raw in raws:
            fileID = raw['properties'].get('fileID') or ''
            m = re.search(r'_(\d{8}T\d{6})_(\d{8}T\d{6})_', fileID)
            if m is None or not fileID.endswith('-RAW') or fileID[:-len('-RAW')][-4:].upper() != hexid:
                continue
            products.append((fileID, when(m.group(1)), when(m.group(2)), raw))
        chosen = {}
        for burst in members:
            T = bursts[burst]['time']
            holding = [p for p in products if p[1] <= T and T + timedelta(seconds=4) <= p[2]]
            if not holding:
                refuse(burst, f"Sentinel-1 RAW burst {burst}: no RAW product of hex {hexid} holds T .. T + 4 s in the "
                              f"catalog")
            elif len(holding) > 1:
                refuse(burst, f"Sentinel-1 RAW burst {burst}: {len(holding)} RAW products of hex {hexid} hold "
                              f"T .. T + 4 s in the catalog ({[p[0] for p in holding]})")
            else:
                chosen[burst] = holding[0]
        if not chosen:
            continue
        # the bursts of the group: their platform is the one of their RAW products (S1A..S1D)
        platforms = sorted({f'SENTINEL-1{p[0][2]}' for p in chosen.values()})
        rows = [product.geojson() for product in asf_search.search(
            start=(min(times) - timedelta(seconds=10)).isoformat(),
            end=(max(times) + timedelta(seconds=10)).isoformat(),
            processingLevel=asf_search.PRODUCT_TYPE.BURST, beamMode='IW', platform=','.join(platforms),
            retries=retries, timeout_second=timeout_second)]
        for burst in members:
            if burst not in chosen:
                continue
            info = bursts[burst]
            prefix = f"S1_{info['burstID']}_{info['swath']}_{info['time']:%Y%m%dT%H%M%S}_"
            ids_of = {(row['properties'].get('burst') or {}).get('fullBurstID') for row in rows
                      if (row['properties'].get('sceneName') or '').startswith(prefix)}
            if not ids_of:
                refuse(burst, f"Sentinel-1 RAW burst {burst}: no burst row {prefix}* in the catalog")
                continue
            if len(ids_of) > 1:
                refuse(burst, f"Sentinel-1 RAW burst {burst}: the burst rows {prefix}* disagree on the fullBurstID "
                              f"({sorted(map(str, ids_of))})")
                continue
            fileID, _, _, raw = chosen[burst]
            props = raw['properties']
            # the datatake key: the satellite and the datatake field of the fileID
            datatake = f"{fileID[:3]}_{fileID[:-len('-RAW')].split('_')[-2].upper()}"
            catalog[burst] = dict(fileID=fileID, url=props.get('url'), bytes=int(props['bytes']),
                                  fullBurstID=ids_of.pop(), datatake=datatake)
    return catalog


def raw_first_slices(fileIDs, retries, timeout_second):
    """
    The first slice of the datatake of each Sentinel-1 RAW product: the RAW product of the same satellite and
    datatake with the earliest start, whose packets begin with the datatake's calibration preamble (raw_preamble).

    The datatake key of a fileID `S1A_IW_RAW__0SDV_<start>_<stop>_<orbit>_<DTID>_<hex>-RAW` is <S1x>_<DTID>: the
    satellite (its first 3 characters) and the datatake field (the one before the last, upper case). Per key ONE
    catalog search of the RAW products (IW, no platform: at the RAW level the catalog answers a family name or a list
    of satellites with the S1A products only) from the earliest start of its products minus 60 min to that start plus
    1 min; of the rows whose fileID starts with the satellite and has the key's DTID as its datatake field, the one
    with the earliest name start (then the smallest fileID) is the first slice; a key with no such row has none
    (None), and the other keys are answered. download_raw calls it in stage 2 ('S1 RAW datatakes'), once per datatake
    in that datatake's job, with the fileIDs of its products: one search, then the job reads the preambles from the
    first slice found.

    Parameters
    ----------
    fileIDs : list
        The fileIDs of Sentinel-1 RAW products, such as
        'S1A_IW_RAW__0SDV_20240703T051854_20240703T051926_054592_06A51D_4680-RAW'.
    retries : int
        Attempts of each catalog search, the first one included (HTTP.attempts), as raw_catalog. A search that fails
        after its attempts raises.
    timeout_second : float
        Seconds waited between the attempts.

    Returns
    -------
    dict
        {key: dict(fileID, url, bytes (int, the catalog size of the first slice's ZIP)), or None when the search
        finds no RAW product of the datatake}, the keys in the order of the fileIDs.

    Raises
    ------
    ValueError
        One line: a fileID that is not a RAW product fileID, before any search.

    Examples
    --------
    >>> raw_first_slices(['S1A_IW_RAW__0SDV_20240703T051854_20240703T051926_054592_06A51D_4680-RAW'], 30, 3)
    """
    import re
    from datetime import datetime, timedelta
    from .ASF import asf_search

    form = re.compile(r'S1[A-D]_IW_RAW__\w{4}_(\d{8}T\d{6})_\d{8}T\d{6}_\d{6}_([0-9A-Fa-f]{6})_[0-9A-Fa-f]{4}-RAW')

    def parse(fileID):
        # (key, start) of a RAW fileID, or None
        m = form.fullmatch(fileID or '')
        if m is None:
            return None
        return f'{fileID[:3]}_{m.group(2).upper()}', datetime.strptime(m.group(1), '%Y%m%dT%H%M%S')

    # the earliest start of the products of each key
    keys = {}
    for fileID in dict.fromkeys(fileIDs):
        parsed = parse(fileID)
        if parsed is None:
            raise ValueError(f'Not a Sentinel-1 IW RAW product fileID: {fileID!r} (expected '
                             f'S1x_IW_RAW__<mode>_<start>_<stop>_<orbit>_<DTID>_<hex>-RAW)')
        key, start = parsed
        if key not in keys or start < keys[key]:
            keys[key] = start
    firsts = {}
    for key, start in keys.items():
        rows = [product.geojson()['properties'] for product in asf_search.search(
            start=(start - timedelta(minutes=60)).isoformat(), end=(start + timedelta(minutes=1)).isoformat(),
            processingLevel='RAW', beamMode='IW', platform=None, retries=retries, timeout_second=timeout_second)]
        same = []
        for row in rows:
            parsed = parse(row.get('fileID'))
            if parsed is not None and parsed[0] == key:
                same.append((parsed[1], row['fileID'], row))
        if same:
            _, first, row = min(same, key=lambda s: (s[0], s[1]))
            firsts[key] = dict(fileID=first, url=row.get('url'), bytes=int(row['bytes']))
        else:
            # no first slice of the datatake in the catalog: its calibration preamble cannot be stored (download_raw
            # stores none of its bursts)
            firsts[key] = None
    return firsts


def raw_rows(bursts, raws):
    """
    The rows of ASF.search for Sentinel-1 RAW: one row per burst, the RAW scene (slice) that holds the burst whole.

    The time T of a burst is the one of its sceneName (`S1_<burstid>_<IW>_<YYYYMMDDTHHMMSS>_<pol>_<hex>-BURST`): the
    azimuth time of its first line cut to whole seconds (the catalog startTime is rounded, so it is not used). The
    echo run of a burst starts between T + 1.0 s and T + 2.4 s and lasts 0.82 to 1.07 s (measured on the packet
    headers of one scene, 2026-12-17), so its RAW packets lie within [T, T + 4 s]. A RAW scene holds the burst when
    its fileID starts with the burst's mission (`S1` and the last letter of the burst's platform, such as 'S1A_'),
    its polarization (split on '+') holds the burst's polarization, and the start and stop of its name (whole
    seconds) span [T, T + 4 s]. The slices of one datatake overlap (32 s long, a new one every 25 s), so a burst may
    lie in two: the one with the latest name start is taken, where the burst lies earliest (many RAW zips store
    their packet members deflate-compressed, so a burst is read by decompressing its member from the start). A
    burst that no RAW scene holds is dropped, with one WARNING for all of them naming the first.

    Parameters
    ----------
    bursts : list of dict
        The GeoJSON features of Sentinel-1 bursts as the catalog returns them (properties with sceneName and
        platform), in catalog order.
    raws : list of dict
        The GeoJSON features of Sentinel-1 RAW scenes as the catalog returns them (properties with fileID,
        polarization and url).

    Returns
    -------
    geopandas.GeoDataFrame
        One row per kept burst in catalog order: the burst footprint as geometry and its catalog properties, with
        `sceneName` and `fileID` = `S1_<burstid>_<IW>_<time>_<pol>_<hex>-RAW` (hex: the 4 characters of the RAW
        fileID before '-RAW'), `processingLevel` 'RAW', `url` the RAW scene's url, `rawScene` the RAW fileID, the
        column fullBurstID, and without the burst product's own file keys (bytes, fileName, md5sum, s3Urls,
        additionalUrls, browse); CRS EPSG:4326.

    Examples
    --------
    >>> burst = {'type': 'Feature', 'properties': {'sceneName': 'S1_202691_IW2_20240703T051846_VH_4D9A-BURST',
    ...          'platform': 'Sentinel-1A', 'burst': {'fullBurstID': '095_202691_IW2'}},
    ...          'geometry': {'type': 'Polygon', 'coordinates': [[[12.5, 47.0], [13.0, 47.0], [13.0, 47.2],
    ...                       [12.5, 47.2], [12.5, 47.0]]]}}
    >>> raw = {'type': 'Feature', 'geometry': None, 'properties': {'polarization': 'VV+VH',
    ...        'fileID': 'S1A_IW_RAW__0SDV_20240703T051829_20240703T051901_054592_06A51D_41EE-RAW'}}
    >>> raw_rows([burst], [raw])[['sceneName', 'rawScene']].values.tolist()
    [['S1_202691_IW2_20240703T051846_VH_41EE-RAW', 'S1A_IW_RAW__0SDV_20240703T051829_20240703T051901_054592_06A51D_41EE-RAW']]
    """
    import re
    from datetime import datetime, timedelta
    import geopandas as gpd

    def when(text):
        return datetime.strptime(text, '%Y%m%dT%H%M%S')

    def pols_of(value):
        # the catalog polarization of a RAW scene as a set of polarizations ('VV+VH')
        value = value or ''
        value = value.split('+') if isinstance(value, str) else list(value)
        return {p.strip().upper() for p in value}

    # the RAW scenes: (fileID, start, stop, polarizations, feature); the start and stop of the name in whole seconds
    scenes = []
    for raw in raws:
        fileID = raw['properties'].get('fileID') or ''
        m = re.search(r'_(\d{8}T\d{6})_(\d{8}T\d{6})_', fileID)
        if m is None:
            continue
        scenes.append((fileID, when(m.group(1)), when(m.group(2)),
                       pols_of(raw['properties'].get('polarization')), raw))

    rows, dropped = [], []
    for burst in bursts:
        props = dict(burst['properties'])
        name = props['sceneName']
        parts = name.split('_')
        T = when(parts[3])
        pol = parts[4]
        mission = 'S1' + (props.get('platform') or '')[-1:].upper()
        candidates = [scene for scene in scenes
                      if scene[0].startswith(f'{mission}_') and pol in scene[3]
                      and scene[1] <= T and T + timedelta(seconds=4) <= scene[2]]
        if not candidates:
            dropped.append(name)
            continue
        # the slice with the latest name start: the burst lies earliest in it (a deflate-compressed member is
        # decompressed from its start)
        fileID, _, _, _, raw = max(candidates, key=lambda s: s[1])
        hexid = fileID[:-len('-RAW')][-4:]
        rawname = '_'.join(parts[:5] + [f'{hexid}-RAW'])
        for key in ('bytes', 'fileName', 'md5sum', 's3Urls', 'additionalUrls', 'browse'):
            props.pop(key, None)
        props.update(sceneName=rawname, fileID=rawname, processingLevel='RAW',
                     url=raw['properties'].get('url'), rawScene=fileID)
        rows.append({'type': 'Feature', 'geometry': burst['geometry'], 'properties': props})
    if dropped:
        print(f'WARNING: {len(dropped)} Sentinel-1 bursts are dropped: no RAW scene holds them whole '
              f'(T .. T + 4 s) ({dropped[0]} ...).')
    gdf = gpd.GeoDataFrame.from_features(rows, crs='EPSG:4326')
    if 'burst' in gdf.columns:
        gdf['fullBurstID'] = gdf['burst'].apply(lambda b: b['fullBurstID'])
    return gdf


def raw_parse(burst):
    """
    Parse the ID of one Sentinel-1 RAW burst, as the column sceneName of ASF.search gives it, without network.

    The ID is `S1_<burstid>_<IW1|IW2|IW3>_<YYYYMMDDTHHMMSS>_<VV|VH|HH|HV>_<hex>-RAW`: the burst ID digits, the swath,
    the time T of the burst (the azimuth time of its first line cut to whole seconds), the polarization and the 4
    hexadecimal characters of the RAW scene (slice) that holds the burst.

    Parameters
    ----------
    burst : str
        The burst ID, such as 'S1_202699_IW2_20240703T051908_VV_4680-RAW'.

    Returns
    -------
    dict
        'burst' (the ID), 'burstID' (the digits, str), 'swath' ('IW2'), 'time' (datetime.datetime, T),
        'polarization' ('VV') and 'hex' ('4680').

    Raises
    ------
    ValueError
        One line naming the ID and the expected form, for anything else.

    Examples
    --------
    >>> raw_parse('S1_202699_IW2_20240703T051908_VV_4680-RAW')['swath']
    'IW2'
    """
    import re
    from datetime import datetime
    form = 'S1_<burstid>_<IW1|IW2|IW3>_<YYYYMMDDTHHMMSS>_<VV|VH|HH|HV>_<4 hex>-RAW'
    m = re.fullmatch(r'S1_(\d+)_(IW[123])_(\d{8}T\d{6})_(VV|VH|HH|HV)_([0-9A-Fa-f]{4})-RAW',
                     burst if isinstance(burst, str) else '')
    time = None
    if m is not None:
        try:
            time = datetime.strptime(m.group(3), '%Y%m%dT%H%M%S')
        except ValueError:
            pass
    if time is None:
        raise ValueError(f'Not a Sentinel-1 RAW burst ID: {burst!r} (expected {form})')
    return {'burst': burst, 'burstID': m.group(1), 'swath': m.group(2), 'time': time,
            'polarization': m.group(4), 'hex': m.group(5)}


def raw_packets(annot):
    """
    The packets of one polarization of a Sentinel-1 RAW scene and its echo runs, from the bytes of its annot.dat.

    The annot.dat holds one 26-byte big-endian record per packet of the `.dat`: bytes 0-1 the days since
    2000-01-01, bytes 2-5 the milliseconds of the day, bytes 6-7 the microseconds (the packet's sensing time), and
    bytes 16-17 the packet length minus 7. The packets lie back to back in the `.dat`, so their offsets are the
    running sum of the lengths. Calibration packets come in runs of one length (20 packets, of 15188 bytes in the
    IW scenes measured on 2026-12-17), while echo packets carry FDBAQ lengths that never repeat more than 4 times
    in a row: the runs of 8 or more consecutive packets of one length are calibration, and the echo runs are the
    maximal runs of packets between them (one swath each; a run at the start or end of the scene may be cut). An echo
    packet of the calibration length next to a calibration run is counted in that run (measured (2026-12-21), the
    last echo packet of an IW3 burst), so its echo run lacks it here; raw_select extends the run by the headers.

    Parameters
    ----------
    annot : bytes
        The content of the annot.dat.

    Returns
    -------
    dict
        'length' (int64 array of n packet lengths in bytes), 'offset' (int64 array of n + 1 offsets in the `.dat`,
        from 0; the last one is the `.dat` size), 'time' (float64 array of n sensing times, seconds since
        2000-01-01T00:00:00) and 'runs' (list of the (first, end) packet indices of the echo runs, end exclusive,
        in packet order).

    Raises
    ------
    ValueError
        One line, for a size that is not a multiple of 26 bytes or no record.

    Examples
    --------
    >>> import struct
    >>> lengths = [100] * 8 + [90, 91, 92] + [100] * 8
    >>> annot = b''.join(struct.pack('>HIH8xH8x', 8950, 19149000 + i, 0, n - 7) for i, n in enumerate(lengths))
    >>> raw_packets(annot)['runs']
    [(8, 11)]
    """
    import numpy as np
    data = bytes(annot)
    if len(data) % 26 or len(data) == 0:
        raise ValueError(f'Sentinel-1 RAW annot.dat of {len(data)} bytes: expected a positive multiple of 26-byte records')
    records = np.frombuffer(data, dtype=np.uint8).reshape(-1, 26)
    n = len(records)
    days = records[:, 0:2].copy().view('>u2')[:, 0].astype(np.int64)
    millis = records[:, 2:6].copy().view('>u4')[:, 0].astype(np.int64)
    micros = records[:, 6:8].copy().view('>u2')[:, 0].astype(np.int64)
    length = records[:, 16:18].copy().view('>u2')[:, 0].astype(np.int64) + 7
    offset = np.concatenate([[0], np.cumsum(length)]).astype(np.int64)
    # the sensing time in whole microseconds first, then in seconds
    time = (days * 86_400_000_000 + millis * 1000 + micros) / 1e6
    # the maximal runs of one length; those of 8 or more packets are calibration
    change = np.flatnonzero(np.diff(length) != 0) + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [n]])
    calibration = np.repeat((ends - starts) >= 8, ends - starts)
    # the echo runs: the maximal runs of packets outside the calibration runs
    edges = np.diff(np.concatenate([[0], (~calibration).astype(np.int8), [0]]))
    runs = [(int(a), int(b)) for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))]
    return {'length': length, 'offset': offset, 'time': time, 'runs': runs}


def raw_orbit(manifest, annot, source, records):
    """
    A RAW burst's manifest with the burst's orbit stored in it (utils_eof.set_orbit), as an SLC burst's annotation
    holds it: the records of an orbit file from ORBIT_MARGIN seconds before the sensing time of the burst's first
    echo packet to as long after its last one (the burst's annot records, raw_packets).

    Parameters
    ----------
    manifest : bytes
        The manifest of the burst (the RAW product's manifest.safe), with or without a stored orbit.
    annot : bytes
        The annot records of the burst's echo packets (its annotation/<ID>.dat).
    source : str
        The orbit file name (.EOF, without .zip).
    records : list of tuple
        The records of the orbit file (utils_eof.osv_records), sorted by time.

    Returns
    -------
    bytes
        The manifest with the orbit list as its root's last element (utils_eof.set_orbit).

    Raises
    ------
    utils_eof.OrbitNotFound
        If the records do not cover the burst with the margins.

    Examples
    --------
    >>> manifest = raw_orbit(manifest, annot, 'S1A_OPER_AUX_POEORB_OPOD_20240723T070811_V20240702T225942_20240704T005942.EOF', records)
    """
    from datetime import datetime, timedelta
    from .utils_eof import set_orbit
    time = raw_packets(annot)['time']
    # the sensing times of the first and the last packet, in whole microseconds since 2000-01-01 (raw_packets)
    span = tuple(datetime(2000, 1, 1) + timedelta(microseconds=int(round(float(t) * 1e6))) for t in (time[0], time[-1]))
    return set_orbit(manifest, source, records, span)


def raw_window(packets, burst):
    """
    The candidate echo runs of one Sentinel-1 RAW burst (raw_select): the echo runs of its scene whose first
    packet time t has T + 1.0 s <= t <= T + 2.4 s, T the burst time, compared in whole microseconds since
    2000-01-01. From the annot records alone, no packet header.

    Parameters
    ----------
    packets : dict
        The packets of the scene's polarization (raw_packets): 'time' and 'runs' are used.
    burst : dict
        The burst (raw_parse): 'time' is used.

    Returns
    -------
    list of tuple
        The (first, end) of the candidate runs, end exclusive, in the order of packets['runs'].

    Examples
    --------
    >>> import numpy as np
    >>> burst = raw_parse('S1_202699_IW2_20240703T051908_VV_4680-RAW')
    >>> T = 8950 * 86400 + 5 * 3600 + 19 * 60 + 8
    >>> raw_window({'time': T + np.array([0.5, 1.2, 1.3, 3.0]), 'runs': [(0, 1), (1, 3), (3, 4)]}, burst)
    [(1, 3)]
    """
    import numpy as np
    from datetime import datetime, timedelta
    time = np.asarray(packets['time'])
    # the burst time and the window of its run start, in whole microseconds since 2000-01-01
    T = (burst['time'] - datetime(2000, 1, 1)) // timedelta(microseconds=1)
    low, high = T + 1_000_000, T + 2_400_000
    return [(first, end) for first, end in packets['runs']
            if low <= int(np.rint(time[first] * 1e6)) <= high]


def raw_select(packets, burst, header, headers=None, around=None):
    """
    The echo run of one Sentinel-1 RAW burst among the echo runs of its scene.

    The echo run of a burst named at time T starts between T + 1.0 s and T + 2.4 s (measured per swath on the
    packet headers of one scene, 2026-12-17: IW1 1.15-2.11 s, IW2 1.19-2.01 s, IW3 1.27-2.21 s); its first packet's
    time is the SLC annotation's sensingTime of the burst. Runs of other swaths can start in that window too, so
    the swath number of the packet headers decides. A packet header (its first 68 bytes) has the sync marker
    `35 2E F8 53` in bytes 12-15, the signal type in byte 63 >> 4 (0 echo, 1 noise, 8-15 calibration) and the swath
    number in byte 64 (IW1 10, IW2 11, IW3 12).

    The candidates are the echo runs whose first packet time t has T + 1.0 s <= t <= T + 2.4 s (compared in whole
    microseconds, raw_window). Of them, those whose first packet header has the sync marker, signal type 0
    and the burst's swath number are kept, and exactly one must be left. An echo packet of the calibration length
    next to a calibration run is counted in it by raw_packets (measured (2026-12-21): the last echo packet of an IW3
    burst, of 15188 bytes, before the 20 calibration packets), so the run kept is extended by the headers: its first
    packet moves back while the packet before it is an echo of the swath (sync marker, signal type 0, the swath
    number), its end moves on while the packet at the end is one; the extension is bounded by the calibration runs
    around the run, 8 or more non-echo packets each. That run must not start at the scene's first packet nor end at
    its last (a run cut by the scene's start or end), its last packet header must have the sync marker, signal type 0
    and the swath number, and the packets just outside it must have a signal type other than 0.
    Only these headers are read, each once: the first packet of each candidate (by headers, in one call, when given);
    from the run kept, the packets before it and the packets from its end on, each up to and including the first that
    is no echo of the swath; the last packet of the extended run. Those that around gives (the packet before the run
    kept, its last packet and the packet at its end) are not read by header. A run that needs no extension: one header
    per candidate and three more, or with around none more.

    Parameters
    ----------
    packets : dict
        The packets of the scene's polarization (raw_packets): 'time' and 'runs' are used.
    burst : dict
        The burst (raw_parse): 'burst', 'swath' and 'time' are used.
    header : callable
        header(k) returns the first 68 bytes of packet k (bytes).
    headers : callable or None
        headers(ks) returns the first 68 bytes of each packet of the list ks (a list of bytes), called once with the
        first packets of all the candidates (download_raw reads them at once). Default None: header(k) for each.
    around : callable or None
        around(first, end) is called once with the candidate run kept, before any other header is read, when it neither
        starts at the scene's first packet nor ends at its last (a run cut there is refused by the headers, as without
        around); it returns {k: the first 68 bytes of packet k} of the headers it read (download_raw reads the run
        extended by one packet on each side, which holds those of first - 1, end - 1 and end). Default None.

    Returns
    -------
    tuple of int
        (first, end) of the burst's echo run (extended as above), end exclusive.

    Raises
    ------
    ValueError
        One line naming the burst and the reason: no candidate, no candidate of the swath, several of it, a run cut
        by the scene's start or end, or the header of packet k.

    Examples
    --------
    >>> import numpy as np
    >>> burst = raw_parse('S1_202699_IW2_20240703T051908_VV_4680-RAW')
    >>> T = 8950 * 86400 + 5 * 3600 + 19 * 60 + 8
    >>> packets = {'time': T + np.array([0.5, 1.2, 1.3, 1.4, 1.5, 3.0]), 'runs': [(1, 5)]}
    >>> kinds = [(8, 43), (0, 11), (0, 11), (0, 11), (0, 11), (8, 43)]
    >>> header = lambda k: bytes(12) + bytes.fromhex('352EF853') + bytes(47) + bytes([kinds[k][0] << 4, kinds[k][1]]) + bytes(3)
    >>> raw_select(packets, burst, header)
    (1, 5)
    >>> # the last echo packet has the calibration length: raw_packets ends the run before it, raw_select extends it
    >>> packets = {'time': T + np.array([0.5, 1.2, 1.3, 1.4, 1.5, 3.0]), 'runs': [(1, 4)]}
    >>> raw_select(packets, burst, header)
    (1, 5)
    >>> # the candidates' first headers in one call, the headers around the run kept given with it
    >>> raw_select(packets, burst, header, headers=lambda ks: [header(k) for k in ks],
    ...            around=lambda first, end: {k: header(k) for k in (first - 1, end - 1, end)})
    (1, 5)
    """
    name = burst['burst']
    swath = burst['swath']
    number = {'IW1': 10, 'IW2': 11, 'IW3': 12}[swath]
    n = len(packets['time'])
    candidates = raw_window(packets, burst)
    if not candidates:
        raise ValueError(f'Sentinel-1 RAW burst {name}: no echo run starts between T + 1.0 s and T + 2.4 s '
                         f'in its scene')

    fields_of = {}

    def header_fields(head):
        # (sync marker found, signal type, swath number) of a header; None for one of fewer than 68 bytes
        head = bytes(head)
        return None if len(head) < 68 else (head[12:16] == b'\x35\x2e\xf8\x53', head[63] >> 4, head[64])

    def read(k):
        # the fields of packet k; each header read once
        if k not in fields_of:
            fields_of[k] = header_fields(header(k))
        return fields_of[k]

    def echo_of_swath(k):
        found = read(k)
        return found is not None and found[0] and found[1] == 0 and found[2] == number

    if headers is not None:
        # the first headers of all the candidates in one call
        starts = list(dict.fromkeys(first for first, _ in candidates))
        for k, head in zip(starts, headers(starts)):
            fields_of[k] = header_fields(head)
    kept = [(first, end) for first, end in candidates if echo_of_swath(first)]
    if not kept:
        raise ValueError(f'Sentinel-1 RAW burst {name}: none of the {len(candidates)} echo runs starting between '
                         f'T + 1.0 s and T + 2.4 s (at packets {[c[0] for c in candidates]}) is of swath {swath}')
    if len(kept) > 1:
        raise ValueError(f'Sentinel-1 RAW burst {name}: several echo runs of swath {swath} start between '
                         f'T + 1.0 s and T + 2.4 s (at packets {[c[0] for c in kept]})')
    first, end = kept[0]
    if around is not None and first > 0 and end < n:
        # the headers read with the run kept (the caller's read of the run extended by one packet on each side)
        for k, head in around(first, end).items():
            if k not in fields_of:
                fields_of[k] = header_fields(head)
    # an echo packet of the calibration length next to a calibration run is counted in it by raw_packets: the run is
    # extended over the echo packets of the swath just outside it, by their headers (bounded by the calibration runs
    # around it, 8 or more non-echo packets each)
    while first - 1 >= 0 and echo_of_swath(first - 1):
        first -= 1
    while end < n and echo_of_swath(end):
        end += 1
    if first == 0:
        raise ValueError(f'Sentinel-1 RAW burst {name}: its echo run (packets {first}..{end - 1}) is cut by the '
                         f'start of the scene')
    if end >= n:
        raise ValueError(f'Sentinel-1 RAW burst {name}: its echo run (packets {first}..{end - 1}) is cut by the '
                         f'end of the scene')
    if not echo_of_swath(end - 1):
        raise ValueError(f'Sentinel-1 RAW burst {name}: the header of packet {end - 1}, the last of its echo run, '
                         f'is not an echo packet of swath {swath}')
    for k in (first - 1, end):
        fields = read(k)
        if fields is None or fields[1] == 0:
            raise ValueError(f'Sentinel-1 RAW burst {name}: the header of packet {k}, next to its echo run '
                             f'(packets {first}..{end - 1}), is not a non-echo packet')
    return first, end


def raw_preamble(read, member, data_offset, block, label, fileID, first=None):
    """
    The calibration preamble of a Sentinel-1 RAW datatake, streamed from the `.dat` member of its first slice: the
    packets from the member's start up to, not including, the first echo packet (the noise packets, signal type 1,
    and the calibration packets, types 8-15), raw and unchanged.

    The packets are walked by their 6-byte primary header (the packet length is the big-endian uint16 at bytes 4-5
    plus 7), across the boundaries of the pieces read; the type of each packet is read from its 68-byte header as
    raw_select reads it: the sync marker `35 2E F8 53` in bytes 12-15 (checked) and the signal type in byte 63 >> 4
    (0 echo). A stored member is read from its start, the first read of `first` bytes (download_raw: the preamble's
    end from the first slice's annot records plus 68) or of `block` bytes, the next ones of `block` bytes; a
    deflate-compressed one is decompressed from its start as it arrives (ASF._inflate, compressed reads of `block`
    bytes; `first` unused), consumed lazily and closed as soon as the first echo header is seen. The walk alone decides
    the end: the bytes read after the first echo header are dropped and no further read is made, and a first read that
    ends before that header is followed by reads of `block` bytes as needed. The bytes before it are yielded as they
    arrive (bounded memory).

    Parameters
    ----------
    read : callable
        read(start, end) the bytes start..end (end exclusive) of the ZIP (the read of ASF._alos_zip).
    member : zipfile.ZipInfo
        The `.dat` member: its filename, compress_type, compress_size and file_size are read.
    data_offset : callable
        data_offset(member) the offset of the member's data in the ZIP (the data_offset of ASF._alos_zip).
    block : int
        The size of the reads, in bytes (_RAW_PREAMBLE_BLOCK in download_raw); of the first one too unless `first`.
    label : str
        The mission in the errors ('S1 RAW').
    fileID : str
        The product in the errors.
    first : int or None
        The size of the first read of a stored member, in bytes (cut at the member's end); None: `block`. Default None.

    Returns
    -------
    generator
        The pieces of the preamble's bytes, in order, none empty.

    Raises
    ------
    ValueError
        One line naming the member and the product: a compression method other than stored (0) and deflate (8), a
        packet header without the sync marker (naming its byte offset in the member), a first packet that is an
        echo (no preamble: not the first slice of its datatake), or a member that ends with no echo packet.

    Examples
    --------
    >>> import zipfile
    >>> def packet(kind, size):
    ...     head = bytes(4) + (size - 7).to_bytes(2, 'big') + bytes(6) + bytes.fromhex('352EF853') + bytes(47)
    ...     return head + bytes([kind << 4]) + bytes(size - 64)
    >>> dat = packet(1, 100) + packet(8, 120) + packet(0, 90)
    >>> member = zipfile.ZipInfo('s1a-iw-raw-s-vv-20240703t051854-20240703t051926-054592-06a51d.dat')
    >>> member.file_size = member.compress_size = len(dat)
    >>> len(b''.join(raw_preamble(lambda a, b: dat[a:b], member, lambda m: 0, 64, 'S1 RAW', 'S1A_FILE-RAW')))
    220
    >>> len(b''.join(raw_preamble(lambda a, b: dat[a:b], member, lambda m: 0, 64, 'S1 RAW', 'S1A_FILE-RAW', first=288)))
    220
    """
    import os
    import zipfile
    from .ASF import ASF

    name = os.path.basename(member.filename)
    offset = data_offset(member)
    size = member.file_size
    if member.compress_type == zipfile.ZIP_STORED:
        def stored():
            # the member from its start: the first read of `first` bytes (or block), the next ones of block bytes
            a = 0
            while a < size:
                b = min(size, a + (first if a == 0 and first is not None else block))
                yield read(offset + a, offset + b)
                a = b
        pieces = stored()
    elif member.compress_type == zipfile.ZIP_DEFLATED:
        pieces = ASF._inflate(read, offset, member, 0, size, block, label, fileID)
    else:
        raise ValueError(f"{label} member {name} of {fileID} has the compression method {member.compress_type}, "
                         f"neither stored (0) nor deflate (8)")
    try:
        # buffer: the bytes from `base` on not yielded yet; packet: the offset of the next packet's start
        buffer, base, packet = bytearray(), 0, 0
        for piece in pieces:
            buffer += piece
            while packet + 68 <= base + len(buffer):
                head = buffer[packet - base:packet - base + 68]
                if head[12:16] != b'\x35\x2e\xf8\x53':
                    raise ValueError(f"{label} member {name} of {fileID}: no sync marker 35 2E F8 53 in the packet "
                                     f"header at byte {packet}")
                if head[63] >> 4 == 0:
                    # the first echo packet: the preamble ends before it
                    if packet == 0:
                        raise ValueError(f"{label} member {name} of {fileID}: its first packet is an echo packet, "
                                         f"no calibration preamble (not the first slice of its datatake)")
                    if packet > base:
                        yield bytes(buffer[:packet - base])
                    return
                packet += int.from_bytes(head[4:6], 'big') + 7
            # the bytes of the walked (non-echo) packets that arrived
            done = min(packet, base + len(buffer)) - base
            if done > 0:
                yield bytes(buffer[:done])
                del buffer[:done]
                base += done
        raise ValueError(f"{label} member {name} of {fileID} ends at byte {size} with no echo packet")
    finally:
        pieces.close()


def download_raw(asf, basedir, ids, n_jobs, skip_exist, retries, timeout_second, min_rate, min_rate_window, debug,
                 origin=None, joblib_backend='loky', store=None, compress=False):
    """Internal: download Sentinel-1 RAW (level-0) bursts from ASF: per burst and polarization the burst's own echo
    packets, their annot records and the RAW product's manifest with the burst's orbit stored in it, read by byte ranges
    from the product's ZIP.

    The download runs in three stages, each under its own bar, the jobs of a stage in parallel:
    1. 'Searching ASF RAW Bursts' (counting the IDs): the catalog entry of every ID (its RAW product's fileID, url and
       catalog size, the burst folder, the catalog's fullBurstID, the datatake key of the product's fileID): the IDs
       grouped by RAW product (raw_groups), one lookup job per group, raw_catalog (a RAW search and a burst-row
       search; no first-slice search).
    2. 'S1 RAW datatakes' (counting the datatakes, one step when a datatake's job ends): the unique datatakes of the
       bursts to read with the preambles they need and that are not stored, one job per datatake: ONE search of its
       first slice (raw_first_slices of its products' fileIDs), then its preambles read from that first slice's ZIP
       (below). A first slice belongs to one datatake, so no two jobs read one ZIP.
    3. 'S1 RAW bursts' (counting the bursts): the bursts whose preambles are all stored, one job per RAW product.
    The orbits are requested between stages 1 and 2 (below). The bursts are read last, so a download stopped after
    stage 2 leaves the preambles in place for the next call, which finds them (skip_exist) and reads only the bursts.

    A RAW burst ID (raw_parse, the column sceneName of ASF.search(..., processingLevel='RAW')) names one burst of
    one polarization and the RAW product (slice) that holds it. A RAW product at ASF is one ZIP: in <product>.SAFE/,
    per polarization, s1<a-d>-iw-raw-s-<pol>-<start>-<stop>-<orbit>-<datatake>.dat (the packets back to back),
    ...-annot.dat (one 26-byte record per packet: its sensing time and length) and ...-index.dat, with the product's
    manifest.safe. A burst's echoes are one echo run of its swath (raw_select, from the annot records and the
    68-byte headers of a few packets), so only that run is stored, with its own annot records and the manifest (the
    product's description, which the packets do not carry): the three files of raw_path in the folder of the SLC
    burst, <basedir>/<fullBurstID>/measurement/<ID>.dat, annotation/<ID>.dat and annotation/<ID>.safe.

    The orbit of every burst to read is requested after the lookups and before any ZIP is read, as for the SLC
    bursts (EOF._orbit_records,
    the precise orbit first, then the newest production, of the burst's unit around its time), kept in memory and
    stored in the burst's manifest (raw_orbit: the orbit list as the manifest's last element, around the burst's
    packets); no orbit file is written. A burst whose orbit is not published is not downloaded (the WARNING is
    printed by EOF._orbit_records), nor is a datatake preamble that only it needs. An upload (store) requests no
    orbit. ASF().update(basedir) stores the precise orbit, once published, in the bursts stored with another one.

    The ZIP is read as for ALOS-1 (ASF._alos_zip, label 'S1 RAW'): with an account every read is a byte range of
    ASF._byte_range, the first following the login redirect and the next ones going to its signed URL over one kept
    connection per product; without one every read is ASF._cache_range of the product's
    fileID on the cache proxy _S1RAW_CACHE_PROXY (s1raw-cache-asf.insar.dev), the request paths
    <fileID>/<offset>/<length>.bin; given an origin, the same paths from it. The ZIP size is read from its ZIP end
    on every route (ASF._alos_zip tail=True): the open-ended read from the 64 KiB block before the one of the
    catalog size (through the proxy, an origin or a store the key <fileID>/<offset>/-1.bin), the size its offset
    plus its bytes, with no size request (the catalog size equals the served size, 3 of 3 products measured
    2026-12-17; the ZIP end is read first either way). The members are found by their names (in a folder or not):
    s1[a-d]-iw-raw-s-(vv|vh|hh|hv)-<start>-<stop>-<orbit>-<datatake>(-annot).dat and manifest.safe. The ZIP directory
    lies in the ZIP end read first, so it is not read again. The manifest and the polarization's annot member are read
    whole, each with its local header in one read (the data_offset of ASF._alos_zip with a length: from the header's
    offset, 64 KiB plus the member's compressed size), stored (method 0) as they are, deflate-compressed (8)
    decompressed from those bytes (ASF._inflate). A stored `.dat` member is read by byte ranges, per burst: the first
    headers of the candidate runs (68 bytes each) at once, one thread each (the proxy answers one range per request,
    measured 2026-12-22), then the run kept read extended by one packet on each side, in consecutive blocks of
    _ALOS2_BLOCK_BYTES (64 MiB, the last one shorter) held until the run is selected (raw_select around: the headers
    around the run taken from those bytes, no separate read; an IW burst run measured at most 28.6 MB, 2026-12-22), the
    run written from them; a run extended past those bytes (an echo packet of the calibration length beyond the packet
    read on either side) reads the further headers by single reads and the run again in blocks, written as they
    arrive. The files are written each to <file>.tmp and renamed: the manifest, the annotation, the measurement last;
    the folders are created only then, and a failed write removes its .tmp.

    A deflate-compressed `.dat` member (the S1A products of 2015-2022, S1B and S1C measured 2026-12-17; S1A 2024-2025
    stored) can be read only from its start, so all the bursts of one polarization share ONE decompression pass
    (ASF._inflate, compressed reads of _ALOS2_BLOCK_BYTES from the member's start): before it, from the annot
    records alone, the candidate runs of each burst (raw_window) and the headers raw_select can ask for, those of
    the calibration runs just before and just after each candidate included (raw_select extends a run over the echo
    packets of its swath there); the pass reads to the end of the calibration run after the last candidate and no
    further, so its cost is the member from its start to that byte (a burst late in the slice costs most of the
    member, about 0.9 GB). As the bytes arrive, those headers are kept, the bytes of the calibration run before each
    candidate are kept in memory until its first header arrives (one calibration run, about 300 kB in IW; before the
    first echo run of a first slice, its calibration preamble, about 9.4 MB measured 2026-12-21), and a
    candidate run whose first header is an echo of a burst's swath is written to that burst's measurement .tmp (its
    folders created then; never a run held whole in memory): the echo packets of the swath just before it, the run,
    the calibration run after it; after the pass, per burst, raw_select on the kept headers, the candidate it
    extended checked against the run written, the .tmp cut at the end selected (os.truncate), then the manifest and
    the annotation written and the measurement .tmp renamed, as for a stored member. Every other .tmp is removed,
    also on a refusal or an error, with the folders it created when they are left empty.

    A refusal of raw_select or another ValueError of one burst prints 'WARNING: <ID> is not stored: <error>.', its
    .tmp removed, and the next burst of the product follows; so does a refusal of its catalog lookup in stage 1 (no
    RAW product or several that hold the burst, no burst row or rows that disagree on the fullBurstID) and, for every
    ID of the group, a catalog search of stage 1 that fails after its attempts: a burst the catalog
    refuses is that burst's failure, never raised; a failure of a whole product (a read that fails after
    its attempts, a refusal of the product) prints the same line for each of its IDs not stored yet and fails each
    calibration preamble of it not stored yet (below); nothing of them is raised. After every product, one line
    counts them as the Sentinel-1 bursts (ASF.download): 'WARNING: <k> of <m> bursts are not stored: <IDs>. The next
    download fetches them.', m the IDs read (with an orbit, not skipped as stored), not read for a failed preamble
    (below) or refused by the catalog lookup.

    The focusing needs the instrument's internal delay of each datatake, measured from the calibration packets
    recorded only at the start of the datatake's first slice, which is often not the slice holding the burst. So
    once per datatake and polarization of the IDs, and the co-pol channel (VV, HH) of a cross-pol ID (VH, HV), whose
    calibration pulses the cross-pol's focusing reads (the datatake key of raw_catalog, its first slice found by the
    datatake's job of stage 2, raw_first_slices), the packets at the start of the first slice's `.dat` member up to
    its first echo packet are stored raw (raw_preamble: noise and calibration packets, read from the member's start
    and no further). A stored `.dat` is first read to the preamble's end given by the first slice's stored annot member
    plus one 68-byte header: the first 64 KiB of the annot (its local header and the records of about 2,500 packets)
    in one request, the offset of the first echo run in them that follows a calibration run (raw_packets; a run that
    reaches the end of the records read is not taken unless they are the whole member). This only sizes the read: the
    header walk of raw_preamble decides the end, the bytes after the first echo header dropped (one packet when the
    first echo packet has the calibration length, which raw_packets counts in the calibration run: 2 of 182 Gastein
    first-slice members, measured 2026-12-22; the annot end was never before the walk's), and a walk that needs more
    continues in reads of _RAW_PREAMBLE_BLOCK. With no such run in those records, a deflated `.dat` or annot member,
    every read is of _RAW_PREAMBLE_BLOCK from the start (decompressed as they arrive for a deflate member). The
    preamble is stored with the first slice's manifest: the two files of raw_datatake_path,
    <basedir>/datatake/measurement/<S1x>_<DTID>_<POL>.dat and annotation/<S1x>_<DTID>_<POL>.safe, written as the
    burst files (the manifest, the measurement last; the folders created when the preamble's first packet is read).
    A burst is stored only together with the preambles it needs (raw_exists: its polarization's, and a cross-pol's
    co-pol's), so the preambles come first, each ZIP read by one reader (ASF._alos_zip) at a time: stage 2, the
    preambles the bursts to read need and not stored (with skip_exist, by an earlier call; a datatake whose needed
    preambles are all stored has no job and no search), one job per datatake, its first-slice search then its
    polarizations one after another from that slice; stage 3, the bursts whose preambles are all stored, one job per
    RAW product (a first slice that holds bursts is read again: its ZIP directory and manifest). A preamble fails
    when its datatake's first-slice search fails after its attempts or finds no first slice in the catalog, the first
    slice lacks its polarization, raw_preamble refuses it (a first packet that is an echo: not the first slice of its
    datatake) or its product fails; then no burst that
    needs it is read or written, and one line per datatake names its preambles not stored and the number of its
    bursts not stored for them, 'WARNING: the calibration preamble of datatake <key> is not stored (<pol>: <error>;
    ...): <n> burst(s) of the datatake are not stored.' (without the number when every burst of it is stored
    already), before the count line, which lists those bursts: the next download tries them again. The manifest of
    the first slice and that of every product read must give the catalog's datatake key (raw_datatake) before
    anything of them is written.

    Parameters
    ----------
    asf : ASF
        The ASF instance of the download (ASF.download passes itself): its account decides the route of the reads
        (ASF._alos_zip).
    basedir : str
        Output directory; the files of a burst go into its burst folder <fullBurstID> under it.
    ids : list
        Sentinel-1 RAW burst IDs (raw_parse), one per polarization (ASF.download expands them), such as
        'S1_202699_IW2_20240703T051908_VV_4680-RAW'.
    n_jobs : int or None
        Parallel jobs (the lookups, the datatakes, the products; HTTP.download_jobs). None uses 8 for every mission,
        capped at two per CPU; 1 or debug=True downloads them one after another in this process. Each ZIP is read by
        one reader, its polarizations, bursts and preambles one after another.
    skip_exist : bool
        True skips, with no read, the bursts whose three burst files exist (raw_path) and the datatakes whose two
        files exist (raw_datatake_path): a burst stored without its datatake files (raw_exists False) has only its
        preamble read; False downloads them again.
    retries : int
        Attempts without a byte of each byte-range read (the ZIP directory, the manifest, the annot member, the
        packet headers, each block of a run), the first one included (HTTP.attempts, HTTP.resumed), as
        ASF._download_alos1.
    timeout_second : float
        Seconds waited between the attempts.
    min_rate : str or float
        Bytes per second each byte-range request must keep (HTTP.read_body).
    min_rate_window : float
        Seconds over which the rate is averaged.
    debug : bool
        Print the URLs and the packets of every run.
    origin : str or None
        The base URL of ASF.download(origin=...) read in place of the cache proxy (ASF._alos_zip), the ZIP size from
        its ZIP end as above. Default None.
    joblib_backend : str
        The joblib backend of the parallel jobs (the lookups, the datatakes, the products). Default 'loky'.
    store : str or None
        A directory every answer of the reads above is stored in as it is (ASF.upload; ASF._alos_zip with this
        store, the proxy route or the origin whatever the account, the ZIP end stored under <fileID>/<offset>/-1.bin):
        the same reads in the same order as the download, every burst read whatever skip_exist is, the run bytes read
        and dropped, no folder or file written. Default None: the download.
    compress : bool
        The gzip files of the answers (ASF._alos_zip compress): with store every answer stored as <key>.gz, from an
        origin every read asks <path>.gz. Default False.

    Returns
    -------
    pandas.DataFrame or None
        The column 'burst': the IDs stored (with store: whose answers are stored), or None when none is. The
        datatake files are not rows.

    Raises
    ------
    ValueError
        An ID that is not a RAW burst ID (raw_parse), before anything starts.

    Nothing else for a burst or a product: each failure is a WARNING line (above). The failures warned so, naming the
    product: no manifest.safe member, a member of a compression method other than stored (0) and deflate (8), an
    annot member whose packets do not end at the size of the `.dat` member, a deflate-compressed `.dat` that ends
    before the bytes needed (ASF._inflate) or whose packets written are not the run selected (naming the burst), a
    manifest whose datatake key is not the catalog's, the refusals of raw_preamble (a first slice whose first packet
    is an echo, no echo packet), a read that fails after its attempts; and naming the burst, the refusals of
    raw_select (no echo run of its swath, a run cut by the start or end of the product). The bursts stored stay.
    KeyboardInterrupt and the other BaseException are raised, the .tmp files removed.

    Examples
    --------
    >>> asf = ASF()
    >>> download_raw(asf, 'raw', ['S1_202699_IW2_20240703T051908_VV_4680-RAW'], None, True, 30, 3, '100KB', 60, False)
    """
    import itertools
    import os
    import re
    import zipfile
    from concurrent.futures import ThreadPoolExecutor
    import pandas as pd
    from tqdm.auto import tqdm
    from .ASF import ASF, _ALOS2_BLOCK_BYTES, _ASF_JOBS
    from .HTTP import download_jobs
    from .utils_files import exists

    bursts = {i: raw_parse(i) for i in dict.fromkeys(ids)}
    order = {i: k for k, i in enumerate(bursts)}
    # the catalog entries of the IDs, looked up first (below)
    catalog = {}
    fetch_jobs = download_jobs(_ASF_JOBS if n_jobs is None else n_jobs)
    jobs = 1 if fetch_jobs is None or fetch_jobs < 1 or debug else fetch_jobs

    def burst_stored(i):
        # with skip_exist (a download) the burst whose three burst files exist is not read
        return (skip_exist and store is None
                and all([exists(path) and os.path.isfile(path)
                         for path in raw_path(basedir, catalog[i]['fullBurstID'], i).values()]))

    def preamble_stored(key):
        # with skip_exist (a download) the datatake preamble whose two files exist is not read
        return (skip_exist and store is None
                and all([exists(path) and os.path.isfile(path) for path in raw_datatake_path(basedir, *key).values()]))

    # the failure of a preamble whose datatake has no first slice in the catalog (raw_first_slices: None)
    no_first = 'no first slice of the datatake in the catalog'

    def needs_of(i):
        # the preambles (datatake key, polarization) the focusing of ID i reads (raw_exists): its own polarization's
        # and, for a cross-pol, the co-pol channel's
        pol, key = bursts[i]['polarization'], catalog[i]['datatake']
        return list(dict.fromkeys([(key, pol), (key, pol[0] * 2)]))

    def blocked(members, failed):
        # {ID: datatake key} of the IDs members that need a preamble of failed: never read
        return {i: catalog[i]['datatake'] for i in members if any(k in failed for k in needs_of(i))}

    names = re.compile(r'^s1[a-d]-iw-raw-s-(vv|vh|hh|hv)-\d{8}t\d{6}-\d{8}t\d{6}-\d{6}-[0-9a-f]{6}(-annot)?\.dat$')

    def put(path, pieces):
        # one file written to <path>.tmp and renamed; a failed write removes its .tmp
        try:
            with open(path + '.tmp', 'wb') as f:
                for piece in pieces:
                    f.write(piece)
            os.replace(path + '.tmp', path)
        except BaseException:
            if os.path.exists(path + '.tmp'):
                os.remove(path + '.tmp')
            raise

    def span(held, start, stop):
        # the bytes start..stop of the ZIP, as pieces of the blocks held (read from held['lo'] in consecutive blocks of
        # _ALOS2_BLOCK_BYTES)
        for j, block in enumerate(held['blocks']):
            a = held['lo'] + j * _ALOS2_BLOCK_BYTES
            lo, hi = max(start, a), min(stop, a + len(block))
            if lo < hi:
                yield memoryview(block)[lo - a:hi - a]

    def download_zip(fileID, entry, members_ids, takes, written, handled, failed):
        """One ZIP, read by one reader with no retry of its own: every network operation is a byte-range read with
        its own attempts (as ASF._download_alos1). The calibration preambles takes [(datatake key, polarization),
        ...] of the datatake whose first slice it is (stage 2), or the bursts members_ids of the product (stage 3);
        entry its fileID, url and bytes (a catalog entry or a first slice of raw_first_slices). A read that fails
        after its attempts, or a refusal of the product, raises; a polarization the slice lacks or a refusal of
        raw_preamble fails that preamble (failed {(key, polarization): error}), and the next one follows; a refusal
        or another ValueError of one burst is a WARNING line, and the next burst follows; the IDs stored are
        appended to written, the preambles stored to handled."""
        # the reads with their attempts, the ZIP directory (its size from its ZIP end, read first on every route,
        # placed by the catalog size), the members' data (shared with ALOS-1 and ALOS-2)
        read, infos, data_offset = asf._alos_zip(fileID, entry['url'], entry['bytes'], 'S1 RAW', retries,
                                                 timeout_second, min_rate, min_rate_window, debug, origin=origin,
                                                 store=store, compress=compress, tail=True)
        # the members by their names (in a folder or not): the .dat and the annot of each polarization, the manifest
        dats, annots, manifest = {}, {}, None
        for member in infos:
            base = os.path.basename(member.filename)
            if base == 'manifest.safe' and manifest is None:
                manifest = member
            m = names.match(base)
            if m is not None:
                (annots if m.group(2) else dats)[m.group(1).upper()] = member
        if manifest is None:
            raise ValueError(f"S1 RAW product {fileID} has no manifest.safe member")

        def method(member):
            # stored (0) or deflate-compressed (8); another method raises
            if member.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                raise ValueError(f"S1 RAW member {os.path.basename(member.filename)} of {fileID} has the compression "
                                 f"method {member.compress_type}, neither stored (0) nor deflate (8)")
            return member.compress_type

        def whole(member):
            # the whole member, read with its local header in one request (data_offset with a length): a stored one
            # as it is, a deflated one decompressed from those bytes
            if member.file_size == 0:
                data_offset(member)
                return b''
            offset, data = data_offset(member, member.compress_size)
            if method(member) == zipfile.ZIP_STORED:
                return data[:member.file_size]
            return b''.join(ASF._inflate(lambda a, b: data[a - offset:b - offset], offset, member, 0,
                                         member.file_size, _ALOS2_BLOCK_BYTES, 'S1 RAW', fileID))

        def burst_files(i, first, end, annot, blocks=None):
            # the three files of ID i, its run first..end: the manifest with the burst's orbit (raw_orbit; an orbit that
            # does not cover the run raises before anything is written), the annotation, the measurement last, from
            # blocks (written to its .tmp and renamed) or, blocks None, its .tmp written already (renamed)
            paths = raw_path(basedir, catalog[i]['fullBurstID'], i)
            manifest_orbit = raw_orbit(safe, annot[26 * first:26 * end], *orbits[i])
            # the folders are created only now, after the run is found
            os.makedirs(os.path.dirname(paths['measurement']), exist_ok=True)
            os.makedirs(os.path.dirname(paths['annotation']), exist_ok=True)
            put(paths['manifest'], [manifest_orbit])
            put(paths['annotation'], [annot[26 * first:26 * end]])
            if blocks is None:
                os.replace(paths['measurement'] + '.tmp', paths['measurement'])
            else:
                put(paths['measurement'], blocks)

        def deflated(pol_ids, dat, d, packets, annot):
            """The IDs pol_ids of one polarization whose .dat member is deflate-compressed, from ONE decompression
            pass of the member from its start (ASF._inflate) up to the last byte any of them needs: per ID its
            candidate runs (raw_window) and the headers raw_select can ask for, kept as they arrive (those of the
            calibration runs just before and just after each candidate, over which raw_select extends a run);
            a candidate whose first header is an echo of an ID's swath is written as it arrives to the ID's
            measurement .tmp: the echo packets of the swath just before it (kept in memory as they arrived, the
            calibration run before it only), the run, the calibration run after it (an upload: nothing written);
            then per ID the selection on the kept headers, the .tmp cut at the end of the run selected and the
            files of the run (the .tmp of every other candidate removed). A refusal of one ID is a WARNING line,
            its .tmp removed, and the next ID follows."""
            offsets = packets['offset']
            n = len(offsets) - 1
            size = int(offsets[n])
            dat_name = os.path.basename(dat.filename)
            number = {'IW1': 10, 'IW2': 11, 'IW3': 12}
            # before the stream, from the annot records alone: the candidate runs of each ID; per candidate the
            # packets of the calibration runs just before it (from the end of the previous echo run, or 0) and just
            # after it (to the start of the next echo run, or n); the header indices raw_select can ask for (first,
            # end - 1 and every packet of these calibration runs) and the end of the last byte needed (the end of
            # the calibration run after each candidate)
            candidates = {i: raw_window(packets, bursts[i]) for i in pol_ids}
            runs = sorted({run for runs_of in candidates.values() for run in runs_of})
            scene_runs = packets['runs']
            around = {}
            for run in runs:
                j = scene_runs.index(run)
                around[run] = (scene_runs[j - 1][1] if j > 0 else 0,
                               scene_runs[j + 1][0] if j + 1 < len(scene_runs) else n)
            indices = sorted({k for (first, end), (before, after) in around.items()
                              for k in itertools.chain((first, end - 1), range(before, first), range(end, after))
                              if 0 <= k < n})
            stop = max([min(int(offsets[k]) + 68, size) for k in indices]
                       + [int(offsets[after]) for _, after in around.values()] + [0])
            # the header ranges, in order; the bytes of each kept as they arrive (a header can straddle two pieces)
            wanted = [(int(offsets[k]), min(int(offsets[k]) + 68, size), k) for k in indices]
            heads = {k: bytearray() for k in indices}
            # per candidate run: None until its first header arrived, then the IDs it is written for
            owners = {run: None for run in runs}
            # per candidate run the bytes of the calibration run before it, until its first header arrived
            # (one calibration run each, about 300 kB measured in IW; the calibration preamble before the first echo
            # run of a first slice, about 9.4 MB measured 2026-12-21); then its first packet extended back over the
            # echo packets of its swath
            lead = {run: bytearray() for run in runs} if store is None else {}
            start_of = {}
            # per ID the run written to its measurement .tmp (None: none; False: several, nothing more written)
            chosen = {i: None for i in pol_ids}
            handles, tmps, new_dirs = {}, {}, []

            def echo_of(head):
                # (sync marker found, signal type 0) and the swath number of a 68-byte header, else None
                if len(head) < 68 or head[12:16] != b'\x35\x2e\xf8\x53' or head[63] >> 4 != 0:
                    return None
                return head[64]

            def open_tmp(i):
                # the measurement .tmp of ID i, its folders created (and recorded, to be removed when left empty)
                path = raw_path(basedir, catalog[i]['fullBurstID'], i)['measurement'] + '.tmp'
                folder, made = os.path.dirname(path), []
                while folder and not os.path.isdir(folder):
                    made.append(folder)
                    parent = os.path.dirname(folder)
                    if parent == folder:
                        break
                    folder = parent
                os.makedirs(os.path.dirname(path), exist_ok=True)
                new_dirs.extend(made)
                tmps[i] = path
                handles[i] = open(path, 'wb')

            def clean():
                # every .tmp closed, those not renamed removed; then the folders this call created, the deepest
                # first, each only when empty
                for f in handles.values():
                    f.close()
                for path in tmps.values():
                    if os.path.exists(path):
                        os.remove(path)
                for folder in sorted(set(new_dirs), key=len, reverse=True):
                    try:
                        os.rmdir(folder)
                    except OSError:
                        pass

            try:
                at = 0
                pieces = ASF._inflate(read, d, dat, 0, stop, _ALOS2_BLOCK_BYTES, 'S1 RAW', fileID) if stop > 0 else ()
                for piece in pieces:
                    a, b, piece = at, at + len(piece), memoryview(piece)
                    # the header bytes in this piece
                    for lo, hi, k in wanted:
                        if lo < b and hi > a:
                            heads[k] += piece[max(lo, a) - a:min(hi, b) - a]
                    for run in runs:
                        before, after = around[run]
                        lo, hi = int(offsets[run[0]]), int(offsets[after])
                        if run in lead:
                            # the bytes of the calibration run before the run, until its first header arrived
                            low = int(offsets[before])
                            if low < b and lo > a:
                                lead[run] += piece[max(low, a) - a:min(lo, b) - a]
                        if not (lo < b and hi > a):
                            continue
                        head = heads[run[0]]
                        if owners[run] is None and len(head) == min(lo + 68, size) - lo:
                            # the run's first header arrived: the IDs whose candidate it is and whose swath it has
                            swath = echo_of(bytes(head))
                            owners[run] = [i for i in pol_ids if run in candidates[i]
                                           and swath == number[bursts[i]['swath']]]
                            # its first packet moved back while the packet before is an echo of the swath (the
                            # headers of the calibration run before it arrived already), as raw_select does
                            first = run[0]
                            while owners[run] and first - 1 >= before and echo_of(bytes(heads[first - 1])) == swath:
                                first -= 1
                            start_of[run] = first
                            leading = lead.pop(run, b'')[int(offsets[first]) - int(offsets[before]):]
                            for i in owners[run]:
                                if chosen[i] is None:
                                    chosen[i] = run
                                    if store is None:
                                        open_tmp(i)
                                        # the leading echo packets, then the run's bytes before this piece: within
                                        # its first header
                                        handles[i].write(bytes(leading))
                                        handles[i].write(bytes(head[:max(lo, a) - lo]))
                                else:
                                    # several runs for the ID: raw_select refuses it below
                                    chosen[i] = False
                        if owners[run] is not None and store is None:
                            # the run's bytes and those of the calibration run after it
                            for i in owners[run]:
                                if chosen[i] == run:
                                    handles[i].write(piece[max(lo, a) - a:min(hi, b) - a])
                    at = b
                for f in handles.values():
                    f.close()

                def header(k):
                    if k not in heads:
                        raise RuntimeError(f"S1 RAW product {fileID}: internal error, the header of packet {k} "
                                           f"of {dat_name} was not kept")
                    return bytes(heads[k])

                # per ID, in order: the selection on the kept headers, the .tmp cut at the end of the run selected,
                # the files of its run; a refusal of one ID warned, its .tmp removed
                for i in pol_ids:
                    try:
                        first, end = raw_select(packets, bursts[i], header)
                        if debug:
                            print(f"{i}: packets {first}..{end - 1} of {n}, bytes {int(offsets[first])}.."
                                  f"{int(offsets[end])} of {dat_name} (deflated, read to byte {stop})")
                        # the candidate run raw_select extended (raw_window's) is the run written, from the first
                        # packet selected, with the packets to its end
                        base = [run for run in candidates[i] if first <= run[0] and run[1] <= end]
                        if (len(base) != 1 or chosen[i] != base[0] or start_of.get(base[0]) != first
                                or end > around[base[0]][1]):
                            raise ValueError(f"S1 RAW burst {i}: the packets written ({chosen[i]}) are not its "
                                             f"echo run ({first}, {end})")
                        if store is None:
                            # the .tmp ends with the calibration run after the run: cut at the end selected
                            os.truncate(tmps[i], int(offsets[end]) - int(offsets[first]))
                            burst_files(i, first, end, annot)
                            del tmps[i]
                        written.append(i)
                    except ValueError as e:
                        error = ' '.join(str(e).splitlines())
                        print(f'WARNING: {i} is not stored: {error}.')
                        if i in tmps:
                            if os.path.exists(tmps[i]):
                                os.remove(tmps[i])
                            del tmps[i]
            except BaseException:
                clean()
                raise
            clean()

        def preamble_read(pol):
            # the size of the first read of a stored .dat's preamble (raw_preamble first): from the first 64 KiB of
            # the stored annot member, read with its local header in one request (data_offset with length 0), the
            # offset of the first echo run that follows a calibration run (raw_packets) plus one 68-byte header; a run
            # that reaches the end of the records read, unless they are all of the member, is not taken (it can be
            # the start of a calibration run). None (one _RAW_PREAMBLE_BLOCK first) for no such run, a deflated .dat
            # or annot member or none of pol
            dat, annot_member = dats[pol], annots.get(pol)
            if (annot_member is None or dat.compress_type != zipfile.ZIP_STORED
                    or annot_member.compress_type != zipfile.ZIP_STORED):
                return None
            _, head = data_offset(annot_member, 0)
            n = len(head) // 26
            if n == 0:
                return None
            whole = 26 * n == annot_member.file_size
            packets = raw_packets(head[:26 * n])
            for a, b in packets['runs']:
                if a > 0 and (b < n or whole):
                    return int(packets['offset'][a]) + 68
            return None

        safe = None
        # the calibration preambles of the datatake whose first slice this ZIP is, the polarizations one after
        # another
        for key, pol in takes:
            if pol not in dats:
                failed[(key, pol)] = (f"S1 RAW product {fileID} (the first slice of datatake {key}) has no {pol} "
                                      f"packet member")
                continue
            if safe is None:
                safe = whole(manifest)
            found = raw_datatake(safe)
            if found != key:
                raise ValueError(f"S1 RAW product {fileID}: its manifest.safe gives the datatake {found}, the "
                                 f"catalog {key}")
            try:
                pieces = raw_preamble(read, dats[pol], data_offset, _RAW_PREAMBLE_BLOCK, 'S1 RAW', fileID,
                                      first=preamble_read(pol))
                if store is not None:
                    # an upload: every read stored by the read, the bytes dropped
                    for _ in pieces:
                        pass
                else:
                    # the preamble's first piece before any folder or file: a refusal of its first packet leaves
                    # nothing
                    head = next(pieces)
                    paths = raw_datatake_path(basedir, key, pol)
                    os.makedirs(os.path.dirname(paths['manifest']), exist_ok=True)
                    os.makedirs(os.path.dirname(paths['measurement']), exist_ok=True)
                    put(paths['manifest'], [safe])
                    put(paths['measurement'], itertools.chain([head], pieces))
                    if debug:
                        print(f"{key} {pol}: {os.path.getsize(paths['measurement'])} bytes of calibration "
                              f"preamble from {os.path.basename(dats[pol].filename)} of {fileID}")
            except ValueError as e:
                # a refusal of raw_preamble (a first packet that is an echo, a member with no echo packet, ...)
                failed[(key, pol)] = ' '.join(str(e).splitlines())
                continue
            handled.append((key, pol))

        # the bursts of the product (their preambles stored), the polarizations in the order of the IDs, one
        # after another
        pols = {}
        for i in members_ids:
            pols.setdefault(bursts[i]['polarization'], []).append(i)
        for pol, pol_ids in pols.items():
            if pol not in dats or pol not in annots:
                print(f"WARNING: S1 RAW product {fileID} has no {pol} packet and annot members: "
                      f"{len(pol_ids)} burst(s) of {pol} skipped")
                continue
            dat, annot_member = dats[pol], annots[pol]
            dat_name = os.path.basename(dat.filename)
            method(dat)
            method(annot_member)
            if safe is None:
                safe = whole(manifest)
                # the product's datatake must be the catalog's: its preamble is found by this key (raw_exists)
                found = raw_datatake(safe)
                wrong = [i for i in members_ids if catalog[i]['datatake'] != found]
                if wrong:
                    raise ValueError(f"S1 RAW product {fileID}: its manifest.safe gives the datatake {found}, the "
                                     f"catalog {catalog[wrong[0]]['datatake']} (burst {wrong[0]})")
            annot = whole(annot_member)
            packets = raw_packets(annot)
            offsets = packets['offset']
            if int(offsets[-1]) != dat.file_size:
                raise ValueError(f"S1 RAW product {fileID}: the {len(offsets) - 1} packets of "
                                 f"{os.path.basename(annot_member.filename)} end at byte {int(offsets[-1])}, "
                                 f"the member {dat_name} has {dat.file_size} bytes")
            d = data_offset(dat)
            if dat.compress_type == zipfile.ZIP_DEFLATED:
                # one decompression pass for all the IDs of the polarization
                deflated(pol_ids, dat, d, packets, annot)
                continue

            def header(k):
                # the 68-byte header of packet k
                return read(d + int(offsets[k]), d + int(offsets[k]) + 68)

            def headers(ks):
                # the headers of packets ks read at once, one thread each (the S1 RAW proxy answers one range per
                # request: a multi-range path or Range header is not served, measured 2026-12-22)
                if len(ks) == 1:
                    return [header(ks[0])]
                with ThreadPoolExecutor(max_workers=len(ks)) as pool:
                    return list(pool.map(header, ks))

            for i in pol_ids:
                # a refusal of one ID (or another ValueError of it) is a WARNING line, its .tmp removed by put,
                # and the next ID follows
                held = {}

                def around(first, end, held=held):
                    # the run kept read extended by one packet on each side, in consecutive blocks held until the run
                    # is selected; the headers of the packet before it, its last packet and the packet at its end
                    # taken from those bytes
                    lo = d + int(offsets[first - 1])
                    hi = max(d + int(offsets[end + 1]), d + int(offsets[end]) + 68)
                    held.update(lo=lo, hi=hi, blocks=[read(a, min(hi, a + _ALOS2_BLOCK_BYTES))
                                                      for a in range(lo, hi, _ALOS2_BLOCK_BYTES)])
                    return {k: b''.join(span(held, d + int(offsets[k]), d + int(offsets[k]) + 68))
                            for k in (first - 1, end - 1, end)}

                try:
                    first, end = raw_select(packets, bursts[i], header, headers=headers, around=around)
                    start, stop = d + int(offsets[first]), d + int(offsets[end])
                    if debug:
                        print(f"{i}: packets {first}..{end - 1} of {len(offsets) - 1}, bytes {start - d}.."
                              f"{stop - d} of {dat_name}")
                    if held and held['lo'] <= start and stop <= held['hi']:
                        # the run's bytes from the bytes read around it
                        blocks = span(held, start, stop)
                    else:
                        # a run extended past them: its bytes in consecutive blocks, as they arrive
                        blocks = (read(a, min(stop, a + _ALOS2_BLOCK_BYTES))
                                  for a in range(start, stop, _ALOS2_BLOCK_BYTES))
                    if store is None:
                        burst_files(i, first, end, annot, blocks)
                    else:
                        # an upload: each block read (and stored by the read), its bytes dropped
                        for _ in blocks:
                            pass
                    written.append(i)
                except ValueError as e:
                    error = ' '.join(str(e).splitlines())
                    print(f'WARNING: {i} is not stored: {error}.')
                finally:
                    # the blocks held dropped before the next ID
                    held.clear()

    def zip_bursts(task):
        # (the IDs stored, the failed preambles {(key, polarization): error}) of one ZIP task (fileID, entry, IDs,
        # preambles), the IDs in the order they are stored; a failure of the product (after the attempts of its reads)
        # fails each of its preambles not stored yet and is a WARNING line for each of its IDs not stored yet, never
        # raised (KeyboardInterrupt and the other BaseException are)
        stored, handled, failed = [], [], {}
        try:
            download_zip(*task, stored, handled, failed)
        except Exception as e:
            error = ' '.join(str(e).splitlines())
            for k in task[3]:
                if k not in handled:
                    failed.setdefault(k, error)
            for i in task[2]:
                if i not in stored:
                    print(f'WARNING: {i} is not stored: {error}.')
        return stored, failed

    def lookup(group):
        # stage 1: the catalog entries of one group of IDs (raw_catalog: its RAW product, burst rows and datatake key)
        # and {ID: error} of the IDs it refuses; a search that fails after its attempts refuses every ID
        errors = {}
        try:
            return raw_catalog(group, retries, timeout_second, errors=errors), errors
        except Exception as e:
            error = ' '.join(str(e).splitlines())
            return {}, {i: error for i in group}

    def datatake(task):
        # stage 2: the preambles takes [(datatake key, polarization), ...] of one datatake key, in one job: ONE
        # search of its first slice (raw_first_slices of the fileIDs of its products), then the preambles read from
        # that slice (zip_bursts); {(key, polarization): error} of those not stored. A search that fails after its
        # attempts, or no first slice in the catalog, fails each of them
        key, fileIDs, takes = task
        try:
            first = raw_first_slices(fileIDs, retries, timeout_second)[key]
        except Exception as e:
            error = ' '.join(str(e).splitlines())
            return {k: error for k in takes}
        if first is None:
            return {k: no_first for k in takes}
        return zip_bursts((first['fileID'], first, [], takes))[1]

    def run(job, tasks, desc, sizes):
        # the jobs job(task), in parallel (each ZIP read by one reader, each read with its own attempts); one worker
        # runs them one after another in this process. One bar desc counts sizes (one per task) as each job ends, in
        # any order, the only bar of the stage; the results in the order of the tasks
        if not tasks:
            return []
        workers = min(jobs, len(tasks))
        results = [None] * len(tasks)
        with tqdm(desc=desc.ljust(25), total=sum(sizes)) as pbar:
            if workers <= 1:
                for k, task in enumerate(tasks):
                    results[k] = job(task)
                    pbar.update(sizes[k])
                return results

            def indexed(k, task):
                return k, job(task)

            import joblib
            from .utils_pool import release_workers
            for k, result in joblib.Parallel(n_jobs=workers, backend=joblib_backend,
                                             return_as='generator_unordered')(
                    joblib.delayed(indexed)(k, task) for k, task in enumerate(tasks)):
                results[k] = result
                pbar.update(sizes[k])
        if joblib_backend == 'loky':
            # the idle joblib workers keep their memory: stop them
            release_workers()
        return results

    # 1. the catalog entries of the IDs, looked up first: one job per group of one RAW product (raw_groups), in
    #    parallel, in the order of the IDs; one bar counts the IDs. A refused ID is that burst's failure, a WARNING
    #    line, counted below
    groups = sorted([sorted(group, key=order.get) for group in raw_groups(list(bursts))],
                    key=lambda group: order[group[0]])
    tried = []
    for group, (entries, errors) in zip(groups, run(lookup, groups, 'Searching ASF RAW Bursts',
                                                    [len(group) for group in groups])):
        catalog.update(entries)
        for i in group:
            if i in errors:
                print(f'WARNING: {i} is not stored: {errors[i]}.')
                tried.append(i)
    catalog = {i: catalog[i] for i in bursts if i in catalog}

    # the orbit of every burst to read (those whose three burst files exist are skipped with skip_exist, with no
    # request), kept in memory and stored in its manifest; a burst without one is not read, and its datatake preamble
    # is read only when another burst needs it. An upload requests no orbit
    reading = [i for i in catalog if not burst_stored(i)]
    orbits = {}
    if store is None and reading:
        from .EOF import EOF
        scenes = pd.DataFrame({'burst': reading, 'mission': [catalog[i]['fileID'][:3] for i in reading],
                               'startTime': [bursts[i]['time'] for i in reading]})
        found = EOF._orbit_records(scenes, n_jobs=fetch_jobs, joblib_backend=joblib_backend, retries=retries,
                                   timeout_second=timeout_second, min_rate=min_rate, min_rate_window=min_rate_window)
        orbits = {i: orbit for i, orbit in zip(reading, found) if orbit is not None}
    # the IDs whose preambles are needed: those stored (skip_exist) and those to read with an orbit
    known = [i for i in catalog if i not in reading or i in orbits or store is not None]
    reading = [i for i in reading if i in known]
    tried += reading

    # 2. the unique datatakes of the IDs with the preambles they need that are not stored (with skip_exist those whose
    #    two files exist are not; an upload reads every one), once per datatake and polarization: one job per
    #    datatake, its first-slice search then its polarizations one after another from that slice, in parallel
    #    across the datatakes (a first slice belongs to one datatake: one reader per ZIP); one bar counts the
    #    datatakes, one step when a job ends. The search window starts before the earliest of its products
    takes, products, checked = {}, {}, set()
    for i in known:
        key = catalog[i]['datatake']
        products.setdefault(key, {})[catalog[i]['fileID']] = None
        for k in needs_of(i):
            if k not in checked:
                checked.add(k)
                if not preamble_stored(k):
                    takes.setdefault(key, []).append(k)
    tasks = [(key, list(products[key]), keys) for key, keys in takes.items()]
    failed = {}
    for own_failed in run(datatake, tasks, 'S1 RAW datatakes', [1] * len(tasks)):
        failed.update(own_failed)

    # 3. the bursts whose preambles are all stored (a burst that needs a failed one is not read): one job per RAW
    #    product, its bursts in the order of the IDs, in parallel across the products; one bar counts the bursts. A
    #    first slice that holds bursts is read again here
    held = blocked(reading, failed)
    products = {}
    for i in reading:
        if i not in held:
            products.setdefault(catalog[i]['fileID'], []).append(i)
    tasks = [(fileID, catalog[members_ids[0]], members_ids, []) for fileID, members_ids in products.items()]
    written = [i for stored, _ in run(zip_bursts, tasks, 'S1 RAW bursts', [len(task[2]) for task in tasks])
               for i in stored]

    # one line per datatake whose preamble is not stored, naming its bursts not read for it (counted below)
    reasons = {}
    for (key, pol), error in failed.items():
        reasons.setdefault(key, []).append(f'{pol}: {error}')
    for key, texts in reasons.items():
        count = sum(1 for k in held.values() if k == key)
        print(f'WARNING: the calibration preamble of datatake {key} is not stored ({"; ".join(texts)})'
              + (f': {count} burst(s) of the datatake are not stored.' if count else '.'))
    # the IDs the call tried (with an orbit, not skipped as stored, or refused by the catalog) and did not store: one
    # line, as the SLC bursts
    done = set(written)
    tried = set(tried)
    missed = [i for i in bursts if i in tried and i not in done]
    if missed:
        print(f'WARNING: {len(missed)} of {len(tried)} bursts are not stored: {", ".join(missed)}. '
              f'The next download fetches them.')
    if written:
        return pd.DataFrame({'burst': written})
    return None
