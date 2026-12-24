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
SAOCOM-1 L1A stripmap products (CONAE): the product's side file and annotations, the crop to a bbox and the stored file.

A product is a `.zip` and its `.xemt` side file. The ZIP holds per polarization one deflated BigTIFF of complex64 samples,
one line after another from a fixed offset (`Data/slc-...-<pol>`), its annotation (`Data/slc-...-<pol>.xml`) and one
processing configuration (`Config/ConfFile_*.xml`, the focusing windows). The product ID is only in the side file.

One polarization is stored as one NetCDF4-structured HDF5 file with Blosc2 compression, as the Sentinel-1 bursts are
(utils_S1), its samples unchanged:
- `slc` (azimuth, range, 2): float32 (re, im) pairs. The `azimuth` and `range` scales hold the line and sample numbers of
  the product's raster, so the file itself tells the crop;
- `metadata/xemt`, `metadata/annotation`, `metadata/config`: the three texts byte for byte. Nothing in them is rewritten
  for a crop: the reference times of the Doppler polynomials and the state vectors are absolute, and the time of a stored
  line is LinesStart + azimuth * LinesStep;
- the attributes of `slc`: the product ID, its orbit type and `valid`, the lines and samples of the raster that hold data
  (first line, end line, first sample, end sample): the processor pads the raster with zeros on every side.
"""
import re
import numpy as np

_C = 299792458.0
# lines read, checked and written at a time: one chunk of the stored file
_BAND = 256
# the crop of a remote image (CropImage): the bytes decoded at a time, those searched for the start of a deflate block, the
# window of deflate, and the lines kept on each side of the predicted place of the crop
_PIECE = 1 << 24
_SEARCH = 1 << 18
_WINDOW = 1 << 15
_SPARE = 64
# the orbit types of the product names, the most precise first: final, rapid and the on-board one
ORBITS = ('OL', 'OLF', 'OLVF')
_NAME = re.compile(r'^S1[AB]_OPER_SAR_EOSSP__CORE_L1[A-D]_([A-Z]+)_\d{8}T\d{6}$')
_IMAGE = re.compile(r'^Data/slc-[^/]*-(hh|hv|vh|vv)$')
_CONFIG = re.compile(r'^Config/ConfFile_[^/]*\.xml$')


class SmallCropError(ValueError):
    """The product holds too little of the bbox, or nothing of it."""


def is_product(stem):
    """Whether a file name without its extension is the name of a SAOCOM product.

    Examples
    --------
    >>> is_product('S1A_OPER_SAR_EOSSP__CORE_L1A_OLVF_20200703T145917')
    True
    """
    return _NAME.match(stem) is not None


def parse_xemt(text, stem):
    """
    The fields of a side file (`.xemt`) that name a scene.

    Parameters
    ----------
    text : str
        The content of the side file.
    stem : str
        The name of the product's files without the extension; it holds the orbit type.

    Returns
    -------
    dict
        'id', 'satellite', 'beam', 'path', 'row' (the whole part), 'acquisition' (the ID of the data take), 'date' (YYYYMMDD), 'produced'
        and 'orbit' (one of ORBITS).

    Raises
    ------
    ValueError
        The product is not L1A, not stripmap, or a field is missing.

    Examples
    --------
    >>> parse_xemt(open('S1A_OPER_SAR_EOSSP__CORE_L1A_OLVF_20200703T145917.xemt').read(),
    ...            'S1A_OPER_SAR_EOSSP__CORE_L1A_OLVF_20200703T145917')
    """
    def field(tag, within=''):
        found = re.search(rf'{within}<{tag}>\s*([^<]+?)\s*</{tag}>', text)
        if not found:
            raise ValueError(f'{stem}.xemt has no {tag}')
        return found[1]

    level, mode, beam = field('procLevel'), field('acqMode'), field('beamID')
    if level != 'L1A':
        raise ValueError(f'{stem} is a {level} product, only L1A (SLC) is supported')
    if mode != 'SM':
        raise ValueError(f'{stem} is a TOPSAR product (mode {mode}, beam {beam}), only stripmap (SM) is supported')
    return {'id': field('id'), 'satellite': field('platform'), 'beam': beam, 'path': int(field('Path')),
            'row': int(float(field('Row'))),            # a short frame lies between two rows: 205.49
            'acquisition': field('acqID'),
            'date': field('startTime', r'<timePeriod>\s*')[:10].replace('-', ''),
            'produced': field('productionTime'), 'orbit': _NAME.match(stem)[1]}


def parse_annotation(xml):
    """
    The raster and the orbit of one polarization, from its annotation.

    Parameters
    ----------
    xml : bytes or str
        The annotation (`Data/slc-...-<pol>.xml`).

    Returns
    -------
    dict
        'lines', 'pixels', 'offset' (bytes before the samples), 'date' ('YYYY-MM-DD') and 'time' (seconds of that day) of
        the first line, 'prf' (lines per second), 'near_range' and 'spacing' (m, slant range), 'side' ('RIGHT' or 'LEFT')
        and 'orbit' as utils_alos2_orbit.orbit_state takes it.

    Raises
    ------
    ValueError
        The raster is not one stripmap image of little-endian complex64 samples.

    Examples
    --------
    >>> parse_annotation(open('slc-acqId0000011802-a-sm6-0000000000-s6qp-hh.xml').read())
    """
    from datetime import datetime
    import xml.etree.ElementTree as ET

    channels = ET.fromstring(xml).findall('Channel')
    if len(channels) != 1:
        raise ValueError(f'annotation of {len(channels)} channels, expected 1')
    channel = channels[0]

    def field(path):
        value = channel.findtext(path)
        if value is None:
            raise ValueError(f'annotation has no {path}')
        return value.strip()

    def when(path):
        # 19-MAR-2019 10:41:54.531719350724
        day, clock = field(path).split()
        hours, minutes, seconds = clock.split(':')
        return (datetime.strptime(day.title(), '%d-%b-%Y').strftime('%Y-%m-%d'),
                int(hours) * 3600 + int(minutes) * 60 + float(seconds))

    layout = tuple(field(k) for k in ('DataSetInfo/AcquisitionMode', 'BurstInfo/NumberOfBursts', 'RasterInfo/CellType',
                                      'RasterInfo/ByteOrder', 'RasterInfo/RowPrefixBytes'))
    if layout != ('STRIPMAP', '1', 'FLOAT_COMPLEX', 'LITTLEENDIAN', '0'):
        raise ValueError(f'unexpected raster: mode, bursts, samples, byte order, line prefix {layout}')
    date, time = when('RasterInfo/LinesStart')
    orbit_date, orbit_time = when('StateVectorData/t_ref_Utc')
    vectors = [np.reshape([float(v.text) for v in channel.findall(f'StateVectorData/{k}/val')], (-1, 3))
               for k in ('pSV_m', 'vSV_mOs')]
    return {'lines': int(field('RasterInfo/Lines')), 'pixels': int(field('RasterInfo/Samples')),
            'offset': int(field('RasterInfo/HeaderOffsetBytes')), 'date': date, 'time': time,
            'prf': 1.0 / float(field('RasterInfo/LinesStep')),
            'near_range': 0.5 * _C * float(field('RasterInfo/SamplesStart')),
            'spacing': 0.5 * _C * float(field('RasterInfo/SamplesStep')), 'side': field('DataSetInfo/SideLooking'),
            'orbit': {'date': orbit_date, 'seconds': orbit_time, 'step': float(field('StateVectorData/dtSV_s')),
                      'vectors': np.hstack(vectors)}}


def parse_raster(text):
    """
    The raster and the orbit of a product, from its side file: as parse_annotation returns them, without 'offset'. It is
    known before the product's ZIP is read.

    Parameters
    ----------
    text : str
        The content of the side file (`.xemt`).

    Returns
    -------
    dict
        'lines', 'pixels', 'date', 'time', 'prf', 'near_range', 'spacing', 'side' and 'orbit'.

    Raises
    ------
    ValueError
        The side file lacks a field.

    Examples
    --------
    >>> parse_raster(open('S1A_OPER_SAR_EOSSP__CORE_L1A_OLVF_20200703T145917.xemt').read())
    """
    from datetime import datetime
    import xml.etree.ElementTree as ET

    root = ET.fromstring(text.encode('utf-8'))

    def field(path):
        """The text of the first element of a path.

        Examples
        --------
        >>> field('SwathInfo/RasterInfo/LinesStep')
        """
        value = root.findtext(f'.//{path}')
        if value is None:
            raise ValueError(f'the side file has no {path}')
        return value.strip()

    # 19-MAR-2019 10:41:54.531719350724
    day, clock = field('SwathInfo/RasterInfo/LinesStart').split()
    hours, minutes, seconds = clock.split(':')
    orbit_date, orbit_clock = field('StateVectorData/t_ref_Utc').split('T')
    orbit_hours, orbit_minutes, orbit_seconds = orbit_clock.split(':')
    vectors = [np.reshape([float(v.text) for v in root.findall(f'.//StateVectorData/{k}/val')], (-1, 3))
               for k in ('pSV_m', 'vSV_mOs')]
    return {'lines': int(field('bands/band/nRows')), 'pixels': int(field('bands/band/nCols')),
            'date': datetime.strptime(day.title(), '%d-%b-%Y').strftime('%Y-%m-%d'),
            'time': int(hours) * 3600 + int(minutes) * 60 + float(seconds),
            'prf': 1.0 / float(field('SwathInfo/RasterInfo/LinesStep')),
            'near_range': 0.5 * _C * float(field('SwathInfo/RasterInfo/SamplesStart')),
            'spacing': 0.5 * _C * float(field('SwathInfo/RasterInfo/SamplesStep')), 'side': field('sideLooking').upper(),
            'orbit': {'date': orbit_date,
                      'seconds': int(orbit_hours) * 3600 + int(orbit_minutes) * 60 + float(orbit_seconds),
                      'step': float(field('StateVectorData/dtSV_s')), 'vectors': np.hstack(vectors)}}


def _outline_ground(image, time0, height):
    """
    The outline of the raster on the ground at one height: (lon, lat) in degrees, 64 points.

    Every point solves three equations by Newton's method: its slant range, zero Doppler, and the ellipsoid raised by the
    height. The start is the point of the look direction on the antenna's side.

    Examples
    --------
    >>> _outline_ground(image, image['time'], 0.0)
    """
    from .utils_alos2_orbit import orbit_state
    a, e2 = 6378137.0, 0.0066943799901413165
    u = np.linspace(0, 1, 17)[:-1]
    line = np.concatenate([0 * u, u, 0 * u + 1, 1 - u]) * (image['lines'] - 1)
    sample = np.concatenate([u, 0 * u + 1, 1 - u, 0 * u]) * (image['pixels'] - 1)
    r = image['near_range'] + sample * image['spacing']
    s, v = orbit_state(image['orbit'], time0 + line / image['prf'])
    distance = np.linalg.norm(s, axis=1)
    up, ahead = s / distance[:, None], v / np.linalg.norm(v, axis=1)[:, None]
    side = np.cross(ahead, up) * (1 if image['side'] == 'RIGHT' else -1)
    cosine = (distance**2 + r**2 - (a - 10000 + height)**2) / (2 * distance * r)
    p = s - (r * cosine)[:, None] * up + (r * np.sqrt(1 - cosine**2))[:, None] * side
    axes = np.array([a, a, a * np.sqrt(1 - e2)]) + height
    for _ in range(20):
        d = p - s
        f = np.column_stack([(d**2).sum(1) - r**2, (d * v).sum(1), ((p / axes)**2).sum(1) - 1])
        step = np.linalg.solve(np.stack([2 * d, v, 2 * p / axes**2], 1), f[..., None])[..., 0]
        p = p - step
        if np.abs(step).max() < 1e-3:
            break
    else:
        raise ValueError('the outline of the raster did not converge')
    # the raised ellipsoid's normal is the ellipsoid's within the height of the scene
    return np.degrees(np.arctan2(p[:, 1], p[:, 0])), \
        np.degrees(np.arctan2(p[:, 2] * (axes[0] / axes[2])**2, np.hypot(p[:, 0], p[:, 1])))


def bbox_layers(image, bbox, heights=(-500.0, 9000.0)):
    """
    The part of the raster that a transform's grid of a bbox reaches, on 20 heights.

    The region of the bbox (utils_grid.transform_region, in every UTM zone of the raster) is cut to the raster's own
    outline on each height before it is mapped into the raster: the state vectors of a product end seconds away from its
    first and last lines, and a point beyond them has no orbit.

    Parameters
    ----------
    image : dict
        As parse_annotation returns it.
    bbox : tuple of float
        (west, south, east, north) in WGS84 degrees, in any spelling across 180 degrees.
    heights : tuple of float, optional
        The lowest and highest heights above the WGS84 ellipsoid, metres. Default (-500, 9000).

    Returns
    -------
    list of shapely.geometry.Polygon
        (sample, line) of the raster; empty when the bbox reaches the raster at no height.

    Examples
    --------
    >>> bbox_layers(parse_annotation(xml), (-62.7, -33.3, -62.6, -33.2))
    """
    from shapely.geometry import Polygon, box
    from .utils_alos2_orbit import geo2rdr
    from .utils_grid import get_utm_epsg, normalize_bbox, transform_region, unwrap_lon

    bbox = normalize_bbox(bbox)
    centre = 0.5 * (bbox[0] + bbox[2])
    days = (np.datetime64(image['date'], 'D') - np.datetime64(image['orbit']['date'], 'D')).astype(int)
    time0 = image['time'] + 86400.0 * days
    middle = time0 + 0.5 * image['lines'] / image['prf']
    outlines = []
    for height in np.linspace(heights[0], heights[1], 20):
        lon, lat = _outline_ground(image, time0, height)
        outlines.append((height, np.column_stack([unwrap_lon(lon, centre), lat])))
    points = np.vstack([outline for _, outline in outlines])
    zones = {get_utm_epsg(lat, lon) for lat in (points[:, 1].min(), points[:, 1].max())
             for lon in (points[:, 0].min(), points[:, 0].max(), centre)}
    region = box(*transform_region(bbox, zones))
    layers = []
    for height, outline in outlines:
        part = Polygon(outline).intersection(region)
        # the raster's outline is convex: one part, and one that only touches it has no area
        if part.area == 0:
            continue
        lon, lat = np.array(part.exterior.segmentize(0.005).coords).T
        t, slant_range = geo2rdr(image['orbit'], lon, lat, height, middle)
        layers.append(Polygon(np.column_stack([(slant_range - image['near_range']) / image['spacing'],
                                               (t - time0) * image['prf']])))
    return layers


def crop_window(layers, lines, block, margin):
    """
    The lines (first, end) to store for the layers of bbox_layers: their span with `margin` lines on each side, rounded
    outward to multiples of `block` lines and clipped to the raster.

    Examples
    --------
    >>> crop_window(bbox_layers(image, bbox), image['lines'], 512, 512)
    """
    low, high = min(p.bounds[1] for p in layers), max(p.bounds[3] for p in layers)
    first, end = int(np.floor(low)) - margin, int(np.ceil(high)) + 1 + margin
    return max(0, first // block * block), min(lines, -(-end // block) * block)


def crop_extent(layers, valid):
    """
    The largest (lines, samples) of the bbox that one height finds inside the data of the raster, `valid` as (first line,
    end line, first sample, end sample).

    Examples
    --------
    >>> crop_extent(bbox_layers(image, bbox), (2383, 14670, 128, 3801))
    """
    from shapely.geometry import box
    frame = box(valid[2], valid[0], valid[3], valid[1])
    parts = [p.buffer(0).intersection(frame) for p in layers]
    bounds = [p.bounds for p in parts if not p.is_empty]
    if not bounds:
        return 0, 0
    return int(max(b[3] - b[1] for b in bounds)), int(max(b[2] - b[0] for b in bounds))


def check_extent(layers, valid, minimum):
    """
    Raise SmallCropError when the lines and samples ``valid`` (crop_extent) hold less of the bbox than ``minimum`` x
    ``minimum``.

    Examples
    --------
    >>> check_extent(bbox_layers(image, bbox), (0, image['lines'], 0, image['pixels']), 512)
    """
    if not layers:
        raise SmallCropError('it does not reach the bbox')
    extent = crop_extent(layers, valid)
    if min(extent) < minimum:
        raise SmallCropError(f'it holds {extent[0]} lines and {extent[1]} range samples of the bbox, under the minimum '
                             f'{minimum} x {minimum}')


def images(archive):
    """
    The images and the processing configuration of an open product ZIP.

    Parameters
    ----------
    archive : zipfile.ZipFile
        The product.

    Returns
    -------
    tuple
        ({polarization: its zipfile.ZipInfo}, the zipfile.ZipInfo of the configuration), polarizations as 'HH'.

    Examples
    --------
    >>> with zipfile.ZipFile('S1A_OPER_SAR_EOSSP__CORE_L1A_OLVF_20200703T145917.zip') as archive:
    ...     members, config = images(archive)
    """
    members = {found[1].upper(): i for i in archive.infolist() if (found := _IMAGE.match(i.filename))}
    configs = [i for i in archive.infolist() if _CONFIG.match(i.filename)]
    if not members or len(configs) != 1:
        raise ValueError(f'{len(members)} images and {len(configs)} processing configurations, expected 1 to 4 and 1')
    return dict(sorted(members.items())), configs[0]


class WholeImage:
    """
    The lines of an image of an open product ZIP, read once from its start to its end: iterated as (first line, band), all
    lines. The ZIP module checks its checksum at the end; then ``valid`` holds the lines and samples with data.

    Examples
    --------
    >>> for first, band in WholeImage(archive, members['HH'], image): print(first, band.shape)
    """

    def __init__(self, archive, member, image):
        self.archive, self.member, self.image, self.valid = archive, member, image, None

    def __iter__(self):
        lines, pixels = self.image['lines'], self.image['pixels']
        held = []
        with self.archive.open(self.member) as source:
            source.read(self.image['offset'])
            for r in range(0, lines, _BAND):
                n = min(_BAND, lines - r)
                band = np.frombuffer(source.read(n * pixels * 8), '<f4').reshape(n, pixels, 2)
                data = (band != 0).any(axis=2)
                if data.any():
                    y, x = np.flatnonzero(data.any(axis=1)), np.flatnonzero(data.any(axis=0))
                    held.append((r + y[0], r + y[-1] + 1, x[0], x[-1] + 1))
                yield r, band
            # the end of the member, where its own checksum is checked
            source.read()
        if held:
            low, high = np.min(held, axis=0), np.max(held, axis=0)
            self.valid = [int(low[0]), int(high[1]), int(low[2]), int(high[3])]


def _block_starts(bits):
    """
    The bits where a deflate block with its own Huffman codes can start: its header is possible and its first code is
    complete.

    Examples
    --------
    >>> _block_starts(np.unpackbits(np.frombuffer(data, np.uint8), bitorder='little'))
    """
    at = np.arange(max(len(bits) - 80, 0))
    wide = bits.astype(np.int16)

    def value(shift, n):
        """The number in n bits of the headers.

        Examples
        --------
        >>> value(3, 5)
        """
        return sum(wide[at + shift + i] << i for i in range(n))

    at = at[(bits[at] == 0) & (bits[at + 1] == 0) & (bits[at + 2] == 1)]
    at = at[(value(3, 5) <= 29) & (value(8, 5) <= 29)]
    codes, total = value(13, 4) + 4, np.zeros(len(at), int)
    for i in range(19):
        length = value(17 + 3 * i, 3)
        total += np.where((i < codes) & (length > 0), 128 >> length, 0)
    return at[total == 128]


def _shifted(blocks, shift):
    """
    The bytes of a stream that starts at a bit of its first byte.

    Examples
    --------
    >>> b''.join(_shifted([b'\\x10\\x32'], 4))
    b'!\\x03'
    """
    rest = b''
    for block in blocks:
        if shift == 0:
            yield block
            continue
        raw = np.frombuffer(rest + block, np.uint8).astype(np.uint16)
        rest = block[-1:] or rest
        yield (((raw[:-1] >> shift) | (raw[1:] << (8 - shift))) & 255).astype(np.uint8).tobytes()
    if shift and rest:
        yield bytes([rest[0] >> shift])


def _pieces(decoder, data):
    """
    The decoded bytes of the data, at most _PIECE at a time: the zero padding is deflated to less than 1 % of its size.

    Examples
    --------
    >>> for piece in _pieces(zlib.decompressobj(-15), data): print(len(piece))
    """
    while data:
        yield decoder.decompress(data, _PIECE)
        data = decoder.unconsumed_tail


def _data_edge(piece, last):
    """
    The place of the first or the last byte of a piece that belongs to a sample other than zero (+0.0 or -0.0), or None.

    Examples
    --------
    >>> _data_edge(bytes([0, 128, 0, 63, 0]), last=True)
    3
    """
    raw = np.frombuffer(piece, np.uint8)
    step = 1 << 20
    places = range(0, len(raw), step)
    for i in reversed(places) if last else places:
        found = np.flatnonzero(raw[i:i + step] & 127)
        if len(found):
            return i + int(found[-1 if last else 0])
    return None


class CropImage:
    """
    The lines ``rows`` of a deflated image that is read over a network, without the rest of it: iterated as (first line,
    band). Then ``valid`` holds the lines and samples with data, as WholeImage finds them.

    Deflate has no index, so an image is read either from its start to the last line of the crop, or from a place before
    the crop to its end, whichever is shorter. The second way uses that the samples are noise to the compressor: a line
    takes nearly the same number of bytes everywhere in the data, which predicts the place of the crop within a few lines.
    Decoding starts at the first block found there. What it copies from the bytes before the block is unknown, so it is
    decoded twice, with two different dummy windows: a byte that is equal in both does not depend on them. The exact line
    follows from the end: the size of the image is known, and the decoded bytes are counted to it. When this fails, the
    image is read from its start.

    The crop waits in a temporary file until its lines are known; the memory does not depend on the size of the image or
    of the crop. The checksum of the image covers all of it, so it is checked only when the whole image was read.

    Parameters
    ----------
    blocks : callable
        blocks(start, end) is a generator of the deflated bytes of the image from start to end; it is closed before the next
        one is read, so that one connection serves all.
    member : zipfile.ZipInfo
        The image.
    image : dict
        As parse_annotation returns it.
    rows : tuple of int
        The lines (first, end) of the crop.
    folder : str
        The folder of the temporary file.
    plan : callable, optional
        Called with the number of bytes that will be read, when it is known.
    check : callable, optional
        Called with the first and the end line of the data, when they are known and before the crop is read; it raises when
        they are not enough.

    Examples
    --------
    >>> crop = CropImage(lambda start, end: (data[i:i + 1] for i in range(start, end)), members['HH'], image, (6144, 10752), 'data')
    >>> for first, band in crop: print(first, band.shape)
    >>> crop.valid
    """

    def __init__(self, blocks, member, image, rows, folder, plan=None, check=None):
        self.blocks, self.member, self.image, self.rows, self.folder = blocks, member, image, rows, folder
        self.plan, self.check = plan or (lambda n: None), check or (lambda first, end: None)
        self.size, self.line, self.valid = member.compress_size, image['pixels'] * 8, None
        self.source = None

    def _pause(self):
        """
        End the transfer of _prefix; its next step opens it again where it stopped.

        Examples
        --------
        >>> crop._pause()
        """
        if self.source is not None:
            self.source.close()
            self.source = None

    def _suffix(self, start, spool=None, limit=0):
        """
        Decode the image from the first block after a deflated byte to its end: (the image byte of the first decoded one,
        the last image byte of the data or None, its deflated byte, the first decoded byte that is certain). The first
        ``limit`` decoded bytes are written to ``spool``.

        Examples
        --------
        >>> crop._suffix(crop.size - (1 << 22))
        """
        from contextlib import closing

        self._pause()
        with closing(self.blocks(start, self.size)) as source:
            return self._decode(source, start, spool, limit)

    def _decode(self, source, start, spool, limit):
        """
        The work of _suffix on the deflated bytes from start to the end of the image.

        Examples
        --------
        >>> crop._decode(crop.blocks(start, crop.size), start, None, 0)
        """
        import zlib
        from itertools import chain

        head = b''
        for block in source:
            head += block
            if len(head) >= _SEARCH:
                break
        windows = [bytes([v]) * _WINDOW for v in (0x55, 0xaa)]
        for bit in _block_starts(np.unpackbits(np.frombuffer(head, np.uint8), bitorder='little')):
            first, shift = int(bit) // 8, int(bit) % 8
            probe = b''.join(_shifted([head[first:]], shift))[:-1]
            try:
                # a wrong start fails within its first blocks
                if len(zlib.decompressobj(-15, zdict=windows[0]).decompress(probe, _SEARCH)) >= 2 * _WINDOW:
                    break
            except zlib.error:
                continue
        else:
            raise ValueError('no deflate block found')
        decoders = [zlib.decompressobj(-15, zdict=w) for w in windows]
        count, certain, last, place, read = 0, 0, None, start, start + first

        def take(piece):
            """Store and count the next decoded bytes.

            Examples
            --------
            >>> take(b'')
            """
            nonlocal count, last, place
            if count < limit:
                spool.write(piece[:limit - count])
            edge = _data_edge(piece, last=True)
            if edge is not None:
                last, place = count + edge, read
            count += len(piece)

        try:
            for data in _shifted(chain([head[first:]], source), shift):
                read += len(data)
                if len(decoders) == 2:
                    # both windows until one whole window is certain: from there on nothing unknown can be copied
                    pieces, other = (b''.join(_pieces(d, data)) for d in decoders)
                    differ = np.flatnonzero(np.frombuffer(pieces, np.uint8) != np.frombuffer(other, np.uint8))
                    if len(differ):
                        certain = count + int(differ[-1]) + 1
                    if count + len(pieces) - certain >= _WINDOW:
                        decoders.pop()
                    take(pieces)
                else:
                    for piece in _pieces(decoders[0], data):
                        take(piece)
            take(decoders[0].flush())
        except zlib.error as e:
            raise ValueError(f'the block found is not one: {e}') from None
        if not decoders[0].eof or len(decoders) == 2:
            raise ValueError('the image does not end where expected')
        origin = self.member.file_size - count
        return origin, None if last is None or last < certain else origin + last, place, origin + certain

    def _prefix(self):
        """
        Decode the image from its start: iterates over (the image byte of a piece, the piece, the deflated bytes read).

        Examples
        --------
        >>> place, piece, read = next(crop._prefix())
        """
        import zlib

        decoder, count, read, checksum = zlib.decompressobj(-15), 0, 0, 0
        self._pause()
        while read < self.size:
            if self.source is None:
                self.source = self.blocks(read, self.size)
            data = next(self.source, None)
            if data is None:
                break
            read += len(data)
            for piece in _pieces(decoder, data):
                checksum = zlib.crc32(piece, checksum)
                yield count, piece, read
                count += len(piece)
        piece = decoder.flush()
        if not decoder.eof or count + len(piece) != self.member.file_size or zlib.crc32(piece, checksum) != self.member.CRC:
            raise ValueError(f'{self.member.filename} is damaged')
        yield count, piece, read

    def _read(self, spool):
        """
        Write the crop to the temporary file: (the byte of the file where it starts, the first and the last image byte of
        the data or None).

        Examples
        --------
        >>> start, first, last = crop._read(spool)
        """
        offset, line, size = self.image['offset'], self.line, self.size
        low, high = (offset + r * line for r in self.rows)
        whole = low == offset and high == self.member.file_size

        def store(place, piece):
            """Write the part of a piece that is in the crop.

            Examples
            --------
            >>> store(0, piece)
            """
            if place < high and place + len(piece) > low:
                spool.write(piece[max(low - place, 0):high - place])

        # the padding before the data, from the start; what the crop needs of it is stored
        first, last, prefix = None, None, self._prefix()
        for place, piece, read in prefix:
            store(place, piece)
            edge = _data_edge(piece[max(offset - place, 0):], last=False)
            place_end = place + len(piece)
            if edge is not None:
                first = max(place, offset) + edge
                last = max(place, offset) + _data_edge(piece[max(offset - place, 0):], last=True)
                break
        if first is None:
            return 0, None, None
        head = read
        if not whole:
            # the padding after the data, from the end; as long as the one before it, or longer
            tail = head + (1 << 21)
            while True:
                try:
                    _, last, end, _ = self._suffix(max(size - tail, 0))
                except ValueError:
                    last = None
                if last is not None or tail >= size:
                    break
                tail *= 2
            if last is None:
                whole = True
        if high <= first or (last is not None and low > last):
            raise SmallCropError('it holds no data in the lines of the bbox')
        if not whole:
            self.check((first - offset) // line, (last - offset) // line + 1)
        if not whole:
            rate = (last - first) / max(end - head, 1)

            def deflated(byte):
                """The predicted deflated byte of a byte of the image.

                Examples
                --------
                >>> deflated(low)
                """
                return head + int((min(max(byte, first), last) - first) / rate)

            start = deflated(low - _SPARE * line)
            if low - _SPARE * line > first and size - start < deflated(high) - head:
                self.plan(head + tail + size - start)
                try:
                    limit = high - low + 4 * _SPARE * line
                    origin, _, _, certain = self._suffix(start, spool, limit)
                    if certain <= low and high <= max(origin + limit, 0):
                        return low - origin, first, last
                    problem = f'the crop is {abs(low - origin) / line:.0f} lines away from its predicted place'
                except ValueError as e:
                    problem = str(e)
                print(f'NOTE: {self.member.filename}: {problem}, the image is read from its start.')
                spool.seek(0)
                spool.truncate()
                prefix = self._prefix()
                place_end = 0
            self.plan(tail + deflated(high))
        else:
            self.plan(size)
        if place_end < high or whole:
            for place_, piece, _ in prefix:
                store(place_, piece)
                if whole:
                    edge = _data_edge(piece, last=True)
                    last = last if edge is None else place_ + edge
                elif place_ + len(piece) >= high:
                    break
        return 0, first, last

    def __iter__(self):
        import tempfile

        pixels, (first, end) = self.image['pixels'], self.rows
        with tempfile.TemporaryFile(dir=self.folder) as spool:
            try:
                start, low, high = self._read(spool)
            finally:
                self._pause()
            samples = []
            spool.seek(start)
            for r in range(first, end, _BAND):
                n = min(_BAND, end - r)
                raw = spool.read(n * self.line)
                if len(raw) != n * self.line:
                    raise ValueError(f'{self.member.filename}: the crop is not complete')
                band = np.frombuffer(raw, '<f4').reshape(n, pixels, 2)
                x = np.flatnonzero((band != 0).any(axis=(0, 2)))
                if len(x):
                    samples += [int(x[0]), int(x[-1]) + 1]
                yield r, band
        if low is not None:
            lines = [(byte - self.image['offset']) // self.line for byte in (low, high)]
            self.valid = [lines[0], lines[1] + 1, min(samples, default=0), max(samples, default=0)]


def write_slc(archive, member, image, target, texts, attrs, rows=None, layers=None, minimum=0, source=None):
    """
    Store the lines of one polarization, atomically (utils_files.write_atomic).

    The lines come from WholeImage, or from a CropImage of the same rows, one band of them in memory at a time. The written
    file is read back and compared with the lines by their checksum.

    Parameters
    ----------
    archive : zipfile.ZipFile
        The product.
    member : zipfile.ZipInfo
        The image of the polarization.
    image : dict
        As parse_annotation returns it.
    target : str
        The file to write.
    texts : dict of bytes
        The texts stored as `metadata/<name>`.
    attrs : dict
        Attributes stored with the samples.
    rows : tuple of int, optional
        The lines (first, end) to store. None (default): all.
    layers : list, optional
        As bbox_layers returns it; with `minimum`, checked against the data of the raster.
    minimum : int, optional
        The least lines and samples of the bbox the data must hold (crop_extent).
    source : CropImage, optional
        The reader of the lines. None (default): the member is read whole from the archive (WholeImage).

    Raises
    ------
    SmallCropError
        The data holds less of the bbox than `minimum`; nothing is stored.
    ValueError, zipfile.BadZipFile
        The member is not the raster its annotation describes, or it is damaged; nothing is stored.

    Examples
    --------
    >>> write_slc(archive, members['HH'], image, 'SAO_036_394_S6QP_20190319_HH.nc', {'xemt': xemt}, {}, rows=(6144, 10752))
    """
    import zlib
    from .utils_S1 import _compression
    from .utils_files import h5open, write_atomic

    lines, pixels = image['lines'], image['pixels']
    if member.file_size != image['offset'] + lines * pixels * 8:
        raise ValueError(f'{member.filename} has {member.file_size} bytes, expected {lines} x {pixels} complex64 samples')
    first, end = rows or (0, lines)
    shape = (end - first, pixels, 2)

    def write(tmp):
        checksum = 0
        reader = source or WholeImage(archive, member, image)
        with h5open(tmp, 'w') as f:
            ds = f.create_dataset('slc', shape=shape, dtype='<f4', track_times=False, compression=_compression(),
                                  chunks=tuple(min(c, n) for c, n in zip((_BAND, _BAND, 2), shape)))
            for i, (name, values) in enumerate((('azimuth', np.arange(first, end)), ('range', np.arange(pixels)),
                                                ('component', np.arange(2)))):
                scale = f.create_dataset(name, data=values.astype(np.int32), track_times=False)
                scale.make_scale(name)
                ds.dims[i].attach_scale(scale)
            for name, text in texts.items():
                f.create_dataset(f'metadata/{name}', data=np.frombuffer(text, np.uint8), track_times=False)
            for r, band in reader:
                part = band[max(first - r, 0):max(end - r, 0)]
                if len(part):
                    ds[max(r, first) - first:max(r, first) - first + len(part)] = part
                    checksum = zlib.crc32(part, checksum)
            valid = reader.valid
            if valid is None:
                raise ValueError(f'{member.filename} holds no data')
            if layers is not None:
                check_extent(layers, valid, minimum)
            ds.attrs.update(attrs, valid=valid, description='complex64 samples as float32 (re, im) pairs, unchanged')
        back = 0
        with h5open(tmp) as f:
            for r in range(0, shape[0], _BAND):
                back = zlib.crc32(f['slc'][r:r + _BAND], back)
        if back != checksum:
            raise ValueError(f'{target}: verification failed, the stored samples differ from the product')

    write_atomic(target, write)
