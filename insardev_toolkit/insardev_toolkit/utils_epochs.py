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
Epochs, 1-degree tiles and the VRT index of the model fields that the ERA5, VMF3 and IONEX downloaders store.

Each (epoch, tile) is one NetCDF4 file basedir/<SOURCE>/<tile>_<YYYYmmddTHHMMSS>.nc with one variable per source
variable, dims (level, lat, lon). The index basedir/<SOURCE>.vrt is one GDAL multidimensional VRT over the tile files
present. Tile files are never rewritten; the readers fill the no-data nodes (NaN) of each stored block with
utils_atmosphere atm_fill_nodata and convert nothing else.
"""
import json
import math
import os
import re
import warnings

import numpy as np
import pandas as pd

from . import utils_tiles
from .utils_atmosphere import atm_fill_nodata
from .utils_files import exists, write_file

# grid per source: node spacing (deg), nodes per tile side (edge nodes kept), epoch step (h), node offset (deg)
# node offset 0.0 for whole degrees, 0.5 for the VMF3 node centres; the VMF3 products share the VMF3 grid
SOURCES = {
    'ERA5': {'step': 0.25, 'nodes': 5, 'hours': 1, 'offset': 0.0},
    'VMF3': {'step': 1.0, 'nodes': 2, 'hours': 6, 'offset': 0.5},
    'VMF3_OP': {'step': 1.0, 'nodes': 2, 'hours': 6, 'offset': 0.5},
    'VMF3_EI': {'step': 1.0, 'nodes': 2, 'hours': 6, 'offset': 0.5},
    'VMF3_FC': {'step': 1.0, 'nodes': 2, 'hours': 6, 'offset': 0.5},
}
EPOCH_FORMAT = '%Y%m%dT%H%M%S'
# the level of a surface variable (no level dimension in the index)
_LEVEL = 'surface'
# a tile name: N40E010 for whole-degree corners, S27.5E150.5 for x.5 corners (both parts x.5 or both whole)
_FILE = re.compile(r'([NS]\d{2}(?:\.5)?[EW]\d{3}(?:\.5)?)_(\d{8}T\d{6})\.nc')
_TILE = re.compile(r'([NS])(\d{2}(?:\.5)?)([EW])(\d{3}(?:\.5)?)')


def _source(source):
    """
    The grid of a source: node spacing (deg), nodes per tile side, epoch step (h), node offset (deg).

    Parameters: source (str). Returns: dict.

    Examples
    --------
    >>> _source('ERA5')['nodes']
    5
    """
    if source not in SOURCES:
        raise ValueError(f'ERROR: unknown source {source!r}, use one of {", ".join(SOURCES)}')
    return SOURCES[source]


def _stamp(time):
    """
    A time as a naive UTC pandas.Timestamp.

    Parameters: time (str, pandas.Timestamp or datetime; a zoned time is converted to UTC). Returns: pandas.Timestamp.

    Examples
    --------
    >>> _stamp('2016-05-11 08:32:52')
    Timestamp('2016-05-11 08:32:52')
    """
    t = pd.Timestamp(time)
    if t.tzinfo is not None:
        t = t.tz_convert('UTC').tz_localize(None)
    return t


def _whole(value, name, offset=0.0):
    """
    A tile corner in degrees: an int for a whole number (offset 0.0), a float for a whole number plus 0.5 (offset 0.5);
    other values raise.

    Parameters: value (int or float); name (str, for the message); offset (0.0 or 0.5, default 0.0). Returns: int or
    float. Raises: ValueError, one ERROR: line, for a value of neither kind.

    Examples
    --------
    >>> _whole(40.0, 'lat')
    40
    >>> _whole(150.5, 'lon', 0.5)
    150.5
    """
    v = float(value)
    if not math.isfinite(v) or not (v - offset).is_integer():
        if offset == 0:
            raise ValueError(f'ERROR: {name} must be a whole degree, got {value}')
        raise ValueError(f'ERROR: {name} must be a whole degree plus 0.5 (a VMF3 node centre), got {value}')
    return int(v) if offset == 0 else v


def _origin(origin):
    """
    The node offset of a cell-corner grid: 0.0 for whole degrees, 0.5 for whole degrees plus 0.5.

    Parameters: origin (int or float, degrees). Returns: 0.0 or 0.5. Raises: ValueError, one ERROR: line, for an origin
    of neither kind.

    Examples
    --------
    >>> _origin(150.5)
    0.5
    >>> _origin(0)
    0.0
    """
    frac = float(origin) % 1
    if frac not in (0.0, 0.5):
        raise ValueError(f'ERROR: origin must be a whole degree or a whole degree plus 0.5, got {origin}')
    return frac


def _cells(lo, hi, size, origin):
    """
    Corner indices k0..k1 (inclusive) of the cells [origin + k*size, origin + (k+1)*size] that cover lo..hi; a cell
    touched only at its edge is excluded, and a zero-width span gives the cell that starts at lo.

    Parameters: lo, hi (degrees, lo <= hi); size (degrees, positive); origin (float, see _origin). Returns: tuple (k0,
    k1). Raises: ValueError, one ERROR: line, for an origin of neither kind.

    Examples
    --------
    >>> _cells(10.2, 10.8, 1, 0)
    (10, 10)
    """
    _origin(origin)
    k0 = math.floor(round((lo - origin) / size, 9))
    k1 = math.ceil(round((hi - origin) / size, 9)) - 1
    return k0, max(k0, k1)


def _corner(k, origin, size):
    """
    The corner position of cell k: an int when origin and size are whole numbers, else a float.

    Parameters: k (int); origin (float, see _origin); size (degrees). Returns: int or float. Raises: ValueError, one
    ERROR: line, for an origin of neither kind.

    Examples
    --------
    >>> _corner(10, 0, 1)
    10
    """
    _origin(origin)
    value = origin + k * size
    if float(origin).is_integer() and float(size).is_integer():
        return int(value)
    return float(value)


def _parse_tile(name, offset=None):
    """
    The corner (lon0, lat0) of a tile name: 'N40E010' gives ints, 'S27.5E150.5' floats.

    Parameters: name (str); offset (0.0 or 0.5, the node offset the name must match; None accepts either). Returns:
    tuple (lon0, lat0). Raises: ValueError, one ERROR: line, for a text that is not a tile name of that kind.

    Examples
    --------
    >>> _parse_tile('N40E010')
    (10, 40)
    >>> _parse_tile('S27.5E150.5', 0.5)
    (150.5, -27.5)
    """
    m = _TILE.fullmatch(name)
    if m is None:
        raise ValueError(f'ERROR: not a tile name: {name}')
    lat_text, lon_text = m.group(2), m.group(4)
    half = lat_text.endswith('.5')
    if half != lon_text.endswith('.5'):
        raise ValueError(f'ERROR: not a tile name: {name}')
    if offset is not None and half != (float(offset) != 0):
        kind = 'an x.5' if float(offset) != 0 else 'a whole-degree'
        raise ValueError(f'ERROR: tile name {name} is not {kind} name for this source')
    number = float if half else int
    lat0 = number(lat_text) * (1 if m.group(1) == 'N' else -1)
    lon0 = number(lon_text) * (1 if m.group(3) == 'E' else -1)
    return lon0, lat0


def bracket(time, step_hours):
    """
    The epochs that bracket a UTC time: the epoch at or before it and the one after; a time on an epoch gives that epoch
    alone.

    Parameters: time (str, pandas.Timestamp or datetime; a naive time is UTC); step_hours (int, 1 for ERA5, 6 for VMF3).
    Returns: list of pandas.Timestamp, one or two, ascending.

    Examples
    --------
    >>> bracket('2016-05-11 08:32:52', 1)
    [Timestamp('2016-05-11 08:00:00'), Timestamp('2016-05-11 09:00:00')]
    """
    if step_hours not in (1, 6):
        raise ValueError(f'ERROR: the epoch step must be 1 or 6 hours, got {step_hours}')
    t = _stamp(time)
    step = pd.Timedelta(hours=step_hours)
    floor = t.floor(step)
    return [floor] if floor == t else [floor, floor + step]


def tile_cells(west, south, east, north, size=1, origin=0):
    """
    The 1-degree tiles whose interior a box touches, with corners on origin + k * size. An edge that lies on a corner
    adds no cell in that direction; west > east crosses the antimeridian.

    The longitudes may be written in any spelling (utils_grid.normalize_bbox): -180..180, 0..360, a west edge below
    -180, or the wrapped west > east. An edge outside -180..180 is moved by whole turns into it first, each edge on
    its own, so the edges may be written up to two turns apart and the box is the narrow one, as normalize_bbox reads it:
    a box across 180 written continuously, (179.6 .. 180.4), (-180.4 .. -179.6) or (-180.4 .. 180.4), is the wrapped
    (179.6 .. -179.6), and (0 .. 360) is the point at 0. An edge on the antimeridian belongs to the box's side:
    (179.3 .. -180) and (-180.7 .. -180) end at 180, (180 .. -179.3) starts at -180. A point on the antimeridian is the
    point at -180 in every spelling, as normalize_bbox reads it: (180 .. 180), (540 .. 180) and (-180 .. -180) give the
    one cell there. The whole width is (-180 .. 180), written so.

    Parameters: west, south, east, north (degrees); size (degrees, default 1); origin (whole degree for ERA5, whole
    degree plus 0.5 for VMF3, default 0). Returns: list of (lon0, lat0), sorted by lat0 then lon0, lon0 in the
    grid's -180..180 corners. Raises: ValueError, one ERROR: line, for an origin of neither kind or bounds outside the
    grid.

    Examples
    --------
    >>> tile_cells(10.0, 40.0, 12.0, 41.0)
    [(10, 40), (11, 40)]
    >>> tile_cells(179.6, -17.0, 180.4, -16.5)
    [(-180, -17), (179, -17)]
    >>> tile_cells(-180.7, -17.0, -180.0, -16.4)
    [(179, -17)]
    >>> tile_cells(-180.7, -17.0, 180.7, -16.4)
    [(-180, -17), (179, -17)]
    >>> tile_cells(180.0, -17.0, 180.0, -16.4), tile_cells(540.0, -17.0, 180.0, -16.4)
    ([(-180, -17)], [(-180, -17)])
    """
    from .utils_grid import unwrap_lon
    frac = _origin(origin)
    if not all(math.isfinite(float(v)) for v in (west, south, east, north)):
        raise ValueError('ERROR: the bounds must be finite degrees')
    if not float(size) > 0:
        raise ValueError(f'ERROR: the cell size must be positive, got {size}')
    # an edge outside -180..180 is moved by whole turns into [-180, 180); an edge on the antimeridian is then read on the
    # box's side: a west edge of 180 is -180 and an east edge of -180 is 180, unless the box is a point there, so a box
    # touching 180 makes no zero-width span
    west_moved = not -180 <= west <= 180
    if west_moved:
        west = unwrap_lon(west, 0.0)
    if not -180 <= east <= 180:
        east = unwrap_lon(east, 0.0)
    # a point on the antimeridian is the point at -180 (normalize_bbox): both edges written 180, or a west edge moved by
    # whole turns onto -180 against an east edge of 180, (540 .. 180); the whole width is only the (-180 .. 180) written so
    if west == 180 and east == 180:
        west = east = -180
    elif west_moved and west == -180 and east == 180:
        east = -180
    if west == 180 and east < 180:
        west = -180
    if east == -180 and west > -180:
        east = 180
    if not (-90 <= south <= north <= 90) or not (-180 <= west <= 180 and -180 <= east <= 180):
        raise ValueError(f'ERROR: bounds {west}, {south}, {east}, {north} are outside -180..180 x -90..90, '
                         f'or south is above north')
    lat0_k0, lat0_k1 = _cells(south, north, size, origin)
    spans = [(west, east)] if west <= east else [(west, 180), (-180, east)]
    # lower-left corners of a grid with node offset origin % 1: lon -180..179 (wraps at 180), lat -90..89, both shifted by the offset
    # so that the pole nodes (-90 + offset, 90 - offset) bound the cells
    cells = set()
    for lo, hi in spans:
        lon_k0, lon_k1 = _cells(lo, hi, size, origin)
        for lat_k in range(lat0_k0, lat0_k1 + 1):
            for lon_k in range(lon_k0, lon_k1 + 1):
                lon0, lat0 = _corner(lon_k, origin, size), _corner(lat_k, origin, size)
                if lon0 < -180 + frac:
                    # the cell that starts west of -180 is the cell that ends at 180 + frac, wrapped (x.5 grids only)
                    lon0 += 360
                if -180 + frac <= lon0 <= 179 + frac and -90 + frac <= lat0 <= 89 - frac:
                    cells.add((lon0, lat0))
    return sorted(cells, key=lambda c: (c[1], c[0]))


def tile_nodes(source, lon0, lat0):
    """
    The grid nodes on the edges of one tile, both ends kept: ERA5 has 5 nodes per side at 0.25 degree, VMF3 its 2 corner
    nodes.

    Parameters: source (str); lon0, lat0 (degrees, the lower-left corner: whole degrees for ERA5, whole degrees plus 0.5
    for VMF3). Returns: tuple (lons, lats), float64 arrays, ascending. Raises: ValueError, one ERROR: line, for a corner
    of the other kind than the source's offset.

    Examples
    --------
    >>> lons, lats = tile_nodes('ERA5', 10, 40)
    >>> lons, lats = tile_nodes('VMF3', 150.5, -27.5)
    """
    cfg = _source(source)
    lon0, lat0 = _whole(lon0, 'lon0', cfg['offset']), _whole(lat0, 'lat0', cfg['offset'])
    k = np.arange(cfg['nodes'], dtype=np.float64)
    lons = float(lon0) + cfg['step'] * k
    lats = float(lat0) + cfg['step'] * k
    return lons, lats


def tile_name(lon0, lat0, offset=0):
    """
    The name of a 1-degree tile from its lower-left corner: 'N40E010' (sign letter, 2-digit latitude, sign letter,
    3-digit longitude); with offset 0.5 one decimal is kept, 'S27.5E150.5'.

    Parameters: lon0, lat0 (degrees: whole for offset 0, whole plus 0.5 for offset 0.5); offset (0 or 0.5, default 0).
    Returns: str. Raises: ValueError, one ERROR: line, for a corner of the other kind or outside the grid.

    Examples
    --------
    >>> tile_name(10, 40)
    'N40E010'
    >>> tile_name(150.5, -27.5, 0.5)
    'S27.5E150.5'
    """
    lon0, lat0 = _whole(lon0, 'lon0', offset), _whole(lat0, 'lat0', offset)
    if not (-180 + offset <= lon0 <= 179 + offset and -90 + offset <= lat0 <= 89 - offset):
        raise ValueError(f'ERROR: tile corner {lon0}, {lat0} is outside lon {-180 + offset:g}..{179 + offset:g}, '
                         f'lat {-90 + offset:g}..{89 - offset:g}')
    ns = 'N' if lat0 >= 0 else 'S'
    ew = 'E' if lon0 >= 0 else 'W'
    if offset == 0:
        return f'{ns}{abs(lat0):02d}{ew}{abs(lon0):03d}'
    return f'{ns}{abs(lat0):04.1f}{ew}{abs(lon0):05.1f}'


def _name_start(name):
    """
    The start time of a Sentinel-1 scene name as pandas.Timestamp.

    Parameters: name (str, scene name). Returns: pandas.Timestamp.

    Examples
    --------
    >>> _name_start('S1A_IW_SLC__1SDV_20160511T083252_20160511T083320_011063_0147A3_0001')
    Timestamp('2016-05-11 08:32:52')
    """
    m = re.search(r'(\d{8}T\d{6})', name)
    if m is None:
        raise ValueError(f'ERROR: no start time in the scene name {name}')
    return pd.to_datetime(m.group(1), format=EPOCH_FORMAT)


def scene_times(scenes):
    """
    The start and the stop time of each scene: the stopTime of its row, or its start plus 60 seconds when the row has none
    (scene names have none), a margin longer than a burst or a frame. The downloads take the model epochs or days of both, so
    the fields hold every time inside the scene, also when a model step falls between its start and its stop.

    Parameters: scenes (DataFrame with a startTime column and optionally stopTime, an object with a .df DataFrame, or a
    list of scene names). Returns: list of (start, stop), naive UTC pandas.Timestamp, in the order of the scenes. Raises:
    ValueError, one ERROR: line, for scenes of another type or without a start time.

    Examples
    --------
    >>> scene_times(['S1A_IW_SLC__1SDV_20160511T083252_20160511T083320_011063_0147A3_0001'])
    [(Timestamp('2016-05-11 08:32:52'), Timestamp('2016-05-11 08:33:52'))]
    """
    if isinstance(scenes, pd.DataFrame) or isinstance(getattr(scenes, 'df', None), pd.DataFrame):
        df = scenes if isinstance(scenes, pd.DataFrame) else scenes.df
        if 'startTime' not in df.columns:
            raise ValueError('ERROR: the scenes have no startTime column')
        try:
            starts = [_stamp(t) for t in df['startTime']]
            stops = [_stamp(t) for t in df['stopTime']] if 'stopTime' in df.columns else [pd.NaT] * len(df)
        except (TypeError, ValueError):
            raise ValueError('ERROR: the startTime or stopTime column of the scenes cannot be read as times') from None
        if any(pd.isna(t) for t in starts):
            raise ValueError(f'ERROR: {sum(pd.isna(t) for t in starts)} scene(s) have no startTime')
    elif isinstance(scenes, (list, tuple)) and all(isinstance(s, str) for s in scenes):
        starts = [_name_start(s) for s in scenes]
        stops = [pd.NaT] * len(scenes)
    else:
        raise ValueError('ERROR: scenes must be a DataFrame with startTime, an object with .df, or a list of '
                         'Sentinel-1 scene names')
    return [(start, start + pd.Timedelta(seconds=60) if pd.isna(stop) else stop) for start, stop in zip(starts, stops)]


def scene_items(scenes, source, geometry=None):
    """
    The (epoch, tile) items of the scenes: per scene the epochs that bracket its start and its stop time (scene_times) times
    the 1-degree tiles of its extent widened by utils_grid.TILE_MARGIN on every side, without duplicates; corners are on the
    source grid. High ground at the edge of the image lies outside a footprint solved at one height.

    A scene footprint (the geometry of a DataFrame or .df row) is read in the window, -180..180 or 0..360, in which it
    does not wrap (utils_grid.footprint_window): a catalogue footprint across 180, its vertices on both sides of 180, is
    one footprint across 180; the rows are not changed. The geometry= given with scene names is the user's area, an AOI,
    read by utils_grid.normalize_geometry alone: in -180..180 as given, so an area across 180 is written with
    continuous longitudes (179.6..180.4) or as a MultiPolygon split at 180. The extent is taken in its canonical frame,
    so a scene across 180 gives the tiles on both sides of it (lon 179 and -180 on the ERA5 grid), never the whole width.

    Parameters: scenes (DataFrame with startTime and geometry columns, an object with a .df DataFrame, or a list of
    scene names); source (str, 'ERA5' hourly or 'VMF3' 6-hourly); geometry (shapely geometry, the area when scenes is a
    list of names). Returns: DataFrame with columns epoch, lon, lat, one row per unique item, sorted. Raises:
    ValueError, one ERROR: line, for a footprint or an area with a pole inside or wider than 180 degrees.

    Examples
    --------
    >>> from shapely.geometry import box
    >>> scene_items(['S1A_IW_SLC__1SDV_20160511T083252_20160511T083320_011063_0147A3_0001'], 'ERA5',
    ...             geometry=box(10.2, 40.2, 10.8, 40.8))
    """
    from .utils_grid import footprint_window, normalize_geometry, widen_bbox
    cfg = _source(source)
    # scene footprints (DataFrame or .df rows), or the user's area given with scene names
    footprints = isinstance(scenes, pd.DataFrame) or hasattr(scenes, 'df')
    if footprints:
        df = scenes if isinstance(scenes, pd.DataFrame) else scenes.df
        if not {'startTime', 'geometry'} <= set(df.columns):
            raise ValueError('ERROR: the scenes need startTime and geometry columns')
        geoms = list(df['geometry'])
    elif isinstance(scenes, (list, tuple)) and scenes and all(isinstance(s, str) for s in scenes):
        if geometry is None:
            raise ValueError('ERROR: scene names need geometry= for the area of the scenes')
        geoms = [geometry] * len(scenes)
    else:
        raise ValueError('ERROR: scenes must be a DataFrame with startTime and geometry, an object with .df, '
                         'or a list of scene names')
    if not geoms:
        raise ValueError('ERROR: no scenes')
    rows = set()
    for (start, stop), geom in zip(scene_times(scenes), geoms):
        if getattr(geom, 'bounds', None) is None:
            raise ValueError('ERROR: a scene has no geometry')
        # a footprint in its no-wrap window, then the extent in the canonical frame: a scene across 180 spans
        # 179.6 .. 180.4, not -179.6 .. 179.6
        # and the margin around it for high ground
        west, south, east, north = widen_bbox(normalize_geometry(footprint_window(geom) if footprints else geom).bounds)
        tiles = tile_cells(west, south, east, north, origin=cfg['offset'])
        for epoch in {*bracket(start, cfg['hours']), *bracket(stop, cfg['hours'])}:
            rows.update((epoch, lon0, lat0) for lon0, lat0 in tiles)
    return pd.DataFrame(sorted(rows), columns=['epoch', 'lon', 'lat'])


def _summary(structure):
    """
    The variables of a structure with their level counts, as text.

    Parameters: structure (list of [variable, dtype, [levels]]). Returns: str.

    Examples
    --------
    >>> _summary([['t', 'float32', ['1000', '850']], ['sp', 'float32', ['surface']]])
    't (2 levels), sp (1 level)'
    """
    return ', '.join(f'{var} ({len(labels)} level{"s" if len(labels) != 1 else ""})' for var, _, labels in structure)


def _normalise(served, source):
    """
    The served values of one (epoch, tile): level labels as str, 2-D arrays checked against the tile nodes, and the
    structure in served order.

    Parameters: served (dict {variable: {level: 2-D array}}); source (str). Returns: tuple (normalised dict, structure).

    Examples
    --------
    >>> _normalise({'sp': {'surface': np.zeros((5, 5), np.float32)}}, 'ERA5')[1]
    [['sp', 'float32', ['surface']]]
    """
    n = _source(source)['nodes']
    if not isinstance(served, dict) or not served:
        raise ValueError('ERROR: fetch must return {variable: {level: 2-D array}}')
    out, structure = {}, []
    for var, levels in served.items():
        if not isinstance(levels, dict) or not levels:
            raise ValueError(f'ERROR: fetch returned no levels for {var}')
        labels = [str(k) for k in levels]
        if len(set(labels)) != len(labels):
            raise ValueError(f'ERROR: fetch returned repeated levels for {var}')
        out[var], dtypes = {}, set()
        for k, arr in levels.items():
            a = np.asarray(arr)
            if a.shape != (n, n):
                raise ValueError(f'ERROR: fetch returned {var} level {k} with shape {a.shape}, expected {(n, n)}')
            out[var][str(k)] = a
            dtypes.add(a.dtype.name)
        if len(dtypes) != 1:
            raise ValueError(f'ERROR: fetch returned mixed dtypes for {var}: {sorted(dtypes)}')
        dtype = dtypes.pop()
        if dtype not in utils_tiles._GDAL_TYPES:
            raise ValueError(f'ERROR: fetch returned {var} as {dtype}, not a supported type')
        structure.append([var, dtype, labels])
    return out, structure


def _write_tile(path, source, lon0, lat0, served, structure, epoch):
    """
    Writes one tile file (variables, coordinates, CRS), built in memory, verified by reading back, and written
    atomically.

    Parameters: path (str); source (str); lon0, lat0 (int); served, structure (as _normalise returns them); epoch
    (pandas.Timestamp). Returns: bool, the latitudes are north-up (read back from the verified bytes, in the same open).

    Examples
    --------
    >>> _write_tile('ERA5/N40E010_20160511T080000.nc', 'ERA5', 10, 40, served, structure, epoch)
    """
    import io
    utils_tiles.hdf5_plugins()
    from .utils_files import h5open
    lons, lats = tile_nodes(source, lon0, lat0)
    stacks = {var: np.stack([served[var][lev] for lev in labels]) for var, _, labels in structure}
    buf = io.BytesIO()
    with h5open(buf, 'w') as f:
        dl = f.create_dataset('lat', data=lats, track_times=False)
        dl.make_scale('lat')
        dl.attrs.update(units='degrees_north', standard_name='latitude', long_name='latitude', axis='Y')
        do = f.create_dataset('lon', data=lons, track_times=False)
        do.make_scale('lon')
        do.attrs.update(units='degrees_east', standard_name='longitude', long_name='longitude', axis='X')
        grid = f.create_dataset('crs', data=np.int32(0), track_times=False)
        grid.attrs.update(grid_mapping_name='latitude_longitude', semi_major_axis=6378137.0,
                          inverse_flattening=298.257223563, crs_wkt=utils_tiles.crs_wkt())
        for var, dtype, labels in structure:
            arr = stacks[var]
            dz = f.create_dataset(var, data=arr, chunks=(1, arr.shape[1], arr.shape[2]),
                                  compression=utils_tiles._compression(), track_times=False)
            dz.dims[1].attach_scale(dl)
            dz.dims[2].attach_scale(do)
            dz.attrs['grid_mapping'] = 'crs'
        f.attrs['Conventions'] = 'CF-1.8'
        f.attrs['source'] = source
        f.attrs['epoch'] = epoch.isoformat()
        f.attrs['variables'] = json.dumps(structure)
    data = buf.getvalue()
    with h5open(io.BytesIO(data)) as f:
        for var, _, labels in structure:
            # the VRT declares NaN as nodata for float bands: NaN is read back as stored, in the same cells
            if not np.array_equal(f[var][()], stacks[var], equal_nan=np.issubdtype(stacks[var].dtype, np.floating)):
                raise ValueError(f'ERROR: tile verification failed for {path}')
        lat = np.asarray(f['lat'][()])
    write_file(path, data)
    return bool(lat.size > 1 and lat[1] < lat[0])


def _read_tile(path):
    """
    The structure [[variable, dtype, [levels]], ...] of a tile file and whether its latitudes are north-up, from one open.

    Parameters: path (str). Returns: tuple (list, bool).

    Examples
    --------
    >>> _read_tile('ERA5/N40E010_20160511T080000.nc')
    ([['sp', 'float32', ['surface']]], False)
    """
    utils_tiles.hdf5_plugins()
    from .utils_files import h5open
    try:
        with h5open(path) as f:
            structure = json.loads(f.attrs['variables'])
            lat = np.asarray(f['lat'][()])
    except (OSError, KeyError, ValueError) as e:
        raise ValueError(f'ERROR: tile file {path} cannot be read: {type(e).__name__}') from None
    return structure, bool(lat.size > 1 and lat[1] < lat[0])


def _scan(folder, tolerant=False, offset=None, listed=None):
    """
    The tile files of a source folder, sorted by name, with their epoch, corner, structure and north-up flag. An unreadable
    file raises its ERROR: line; with tolerant it is listed with structure None. A file in listed (dict {path: structure},
    the files a VRT lists) is not opened: its structure is the one given and it is north-up False (checked when indexed).

    Parameters: folder (str, e.g. basedir/ERA5); tolerant (bool, default False); offset (0.0 or 0.5, None accepts
    either); listed (dict or None, default None). Returns: list of dict.

    Examples
    --------
    >>> _scan('ERA5', offset=0.0)
    []
    """
    out = []
    if not os.path.isdir(folder):
        return out
    # one absolute, resolved form on both sides of the match: a relative folder and an absolute one give the same files
    listed = {os.path.realpath(p): s for p, s in (listed or {}).items()}
    for name in sorted(os.listdir(folder)):
        m = _FILE.fullmatch(name)
        if m is None:
            continue
        path = os.path.join(folder, name)
        lon0, lat0 = _parse_tile(m.group(1), offset)
        structure, north_up, error = None, False, None
        key = os.path.realpath(path)
        if key in listed:
            structure = listed[key]
        else:
            try:
                structure, north_up = _read_tile(path)
            except ValueError as e:
                # one ERROR: line that names the file and says to delete it; store() raises it before any fetch
                error = f'{e}, delete it, then store again'
                if not tolerant:
                    raise ValueError(error) from None
        out.append({'path': path, 'epoch': pd.to_datetime(m.group(2), format=EPOCH_FORMAT), 'lon0': lon0,
                    'lat0': lat0, 'structure': structure, 'north_up': north_up, 'error': error})
    return out


def _vrt_tiles(vrt):
    """
    The tile files that a VRT lists, and the structure of its variables; both read from the VRT alone (no tile file is
    opened). The structure is the inverse of _index_xml: [[variable, dtype, [levels]], ...], None when the VRT has no variable.

    Parameters: vrt (str). Returns: tuple (list of the absolute paths, sorted; list or None). Raises: ValueError, one ERROR:
    line, for a VRT that cannot be read.

    Examples
    --------
    >>> _vrt_tiles('ERA5.vrt')
    ([], None)
    """
    import xml.etree.ElementTree as ET
    try:
        root = ET.parse(vrt).getroot()
    except (OSError, ET.ParseError) as e:
        raise ValueError(f'ERROR: {vrt} cannot be read: {type(e).__name__}') from None
    base = os.path.dirname(os.path.abspath(vrt))
    out = set()
    for name in root.iter('SourceFilename'):
        text = (name.text or '').strip()
        if text.startswith('NETCDF:'):
            text = text[len('NETCDF:'):].rsplit(':', 1)[0].strip('"')
        out.add(os.path.join(base, text) if name.get('relativeToVRT', '0') == '1' else text)
    dtypes = {gdal: dtype for dtype, gdal in utils_tiles._GDAL_TYPES.items()}
    labels, structure = None, []
    for array in root.iter('Array'):
        if array.get('name') == 'level':
            for attr in array.iter('Attribute'):
                if attr.get('name') == 'labels':
                    labels = attr.find('Value').text.split(',')
    for array in root.iter('Array'):
        name = array.get('name')
        if name in ('epoch', 'level', 'lat', 'lon'):
            continue
        dims = [ref.get('ref') for ref in array.iter('DimensionRef')]
        levels = ['surface'] if 'level' not in dims else labels
        dtype = dtypes.get((array.find('DataType').text or '').strip())
        if dtype is None or levels is None:
            raise ValueError(f'ERROR: {vrt} cannot be read: the variable {name} has no known type or levels')
        structure.append([name, dtype, levels])
    return sorted(out), (structure or None)


def _listed(vrt):
    """
    The absolute paths of the tile files that a VRT lists.

    Parameters: vrt (str). Returns: list of str.

    Examples
    --------
    >>> _listed('ERA5.vrt')
    []
    """
    import xml.etree.ElementTree as ET
    try:
        root = ET.parse(vrt).getroot()
    except (OSError, ET.ParseError) as e:
        raise ValueError(f'ERROR: {vrt} cannot be read: {type(e).__name__}') from None
    base = os.path.dirname(os.path.abspath(vrt))
    out = set()
    for name in root.iter('SourceFilename'):
        text = (name.text or '').strip()
        if text.startswith('NETCDF:'):
            text = text[len('NETCDF:'):].rsplit(':', 1)[0].strip('"')
        out.add(os.path.join(base, text) if name.get('relativeToVRT', '0') == '1' else text)
    return sorted(out)


def _xml(text):
    """
    Text escaped for an XML element.

    Parameters: text (str). Returns: str.

    Examples
    --------
    >>> _xml('a<b')
    'a&lt;b'
    """
    from xml.sax.saxutils import escape
    return escape(str(text))


def _seconds(epoch):
    """
    The epoch as whole seconds since 1970-01-01 UTC.

    Parameters: epoch (pandas.Timestamp or str, on the whole second). Returns: float.

    Examples
    --------
    >>> _seconds('2016-05-11T08:00:00')
    1462953600.0
    """
    return float(pd.Timestamp(epoch).value // 10**9)


def _numbers(values):
    """
    The values of a coordinate array as comma-separated reprs, so that each value reads back exactly.

    Parameters: values (iterable of float). Returns: str.

    Examples
    --------
    >>> _numbers([38.0, 38.25])
    '38.0,38.25'
    """
    return ','.join(repr(float(v)) for v in values)


def _index_xml(vrt, source, files):
    """
    The text of the GDAL multidimensional VRT over the tile files present: dimensions epoch (seconds since 1970), level
    (pressure levels, where the model has them), lat and lon; one array per variable with one source per tile file,
    placed by its offset.

    Parameters: vrt (str; tile paths are relative to its folder); source (str); files (list of dict, from _scan or the
    writer, with the structure and the north-up flag of each tile; no tile file is opened here).
    Returns: str. Raises: ValueError, one ERROR: line, when the tiles differ in variables or levels, or a tile is
    north-up.

    Examples
    --------
    >>> _index_xml('dem/ERA5.vrt', 'ERA5', _scan('dem/ERA5'))
    """
    from xml.sax.saxutils import escape
    cfg = _source(source)
    step, n = cfg['step'], cfg['nodes']
    base = os.path.dirname(os.path.abspath(vrt))
    structure = files[0]['structure']
    for f in files:
        if f['structure'] != structure:
            raise ValueError(f'ERROR: {os.path.relpath(f["path"], base)} has variables {_summary(f["structure"])}, '
                             f'the other tiles have {_summary(structure)}')
    labels = None
    for var, dtype, labs in structure:
        if labs == ['surface']:
            continue
        if labels is None:
            labels = labs
        elif labs != labels:
            raise ValueError(f'ERROR: {var} has the levels {_summary([[var, dtype, labs]])}, the other variables have '
                             f'the levels of {labels[0]} to {labels[-1]}: one level dimension holds all of them')
    for f in files:
        if f['north_up']:
            raise ValueError(f'ERROR: {os.path.relpath(f["path"], base)} is north-up: delete it, then store() again')
    lon_min = float(min(f['lon0'] for f in files))
    lat_min = float(min(f['lat0'] for f in files))
    lon_max = float(max(f['lon0'] for f in files) + 1)
    lat_max = float(max(f['lat0'] for f in files) + 1)
    ncols = round((lon_max - lon_min) / step) + 1
    nrows = round((lat_max - lat_min) / step) + 1
    lon = lon_min + step * np.arange(ncols, dtype=np.float64)
    lat = lat_min + step * np.arange(nrows, dtype=np.float64)
    by_epoch = {}
    for f in files:
        by_epoch.setdefault(pd.Timestamp(f['epoch']), []).append(f)
    epochs = sorted(by_epoch)
    e_attr = '<Attribute name="{}"><DataType>String</DataType><Value>{}</Value></Attribute>'
    out = ['<VRTDataset>\n<Group name="/">\n',
           '  ' + e_attr.format('model', escape(source)) + '\n',
           f'  <Dimension name="epoch" size="{len(epochs)}" type="TEMPORAL" indexingVariable="epoch"/>\n']
    if labels is not None:
        out.append(f'  <Dimension name="level" size="{len(labels)}" type="VERTICAL" indexingVariable="level"/>\n')
    out.append(f'  <Dimension name="lat" size="{nrows}" type="HORIZONTAL_Y" indexingVariable="lat"/>\n'
               f'  <Dimension name="lon" size="{ncols}" type="HORIZONTAL_X" indexingVariable="lon"/>\n')
    out.append(f'  <Array name="epoch"><DataType>Float64</DataType><DimensionRef ref="epoch"/>'
               f'<InlineValues>{_numbers(_seconds(e) for e in epochs)}</InlineValues>'
               + e_attr.format('units', 'seconds since 1970-01-01 00:00:00') + '</Array>\n')
    if labels is not None:
        out.append(f'  <Array name="level"><DataType>Float64</DataType><DimensionRef ref="level"/>'
                   f'<InlineValues>{_numbers(float(t) for t in labels)}</InlineValues>'
                   + e_attr.format('labels', escape(','.join(labels))) + '</Array>\n')
    out.append(f'  <Array name="lat"><DataType>Float64</DataType><DimensionRef ref="lat"/>'
               f'<InlineValues>{_numbers(lat)}</InlineValues>' + e_attr.format('units', 'degrees_north') + '</Array>\n')
    out.append(f'  <Array name="lon"><DataType>Float64</DataType><DimensionRef ref="lon"/>'
               f'<InlineValues>{_numbers(lon)}</InlineValues>' + e_attr.format('units', 'degrees_east') + '</Array>\n')
    for var, dtype, labs in structure:
        surface = labs == ['surface']
        dims = ['epoch'] + ([] if surface else ['level']) + ['lat', 'lon']
        nodata = '<NoDataValue>nan</NoDataValue>' if dtype.startswith('float') else ''
        out.append(f'  <Array name="{escape(var)}"><DataType>{utils_tiles._GDAL_TYPES[dtype]}</DataType>'
                   + ''.join(f'<DimensionRef ref="{d}"/>' for d in dims) + nodata + '\n')
        for ei, epoch in enumerate(epochs):
            for f in sorted(by_epoch[epoch], key=lambda f: (f['lat0'], f['lon0'])):
                yoff = round((f['lat0'] - lat_min) / step)
                xoff = round((f['lon0'] - lon_min) / step)
                rel = os.path.relpath(f['path'], base)
                dest = f'{ei},{yoff},{xoff}' if surface else f'{ei},0,{yoff},{xoff}'
                view = '' if surface else '<SourceView>[newaxis,...]</SourceView>'
                out.append(f'    <Source><SourceFilename relativeToVRT="1">{escape(rel)}</SourceFilename>'
                           f'<SourceArray>{escape(var)}</SourceArray>{view}<DestSlab offset="{dest}"/></Source>\n')
        out.append('  </Array>\n')
    out.append('</Group>\n</VRTDataset>\n')
    return ''.join(out)


def _write_vrt(vrt, source, files):
    """
    Writes the index over the tile files present, atomically, as the VRT of _index_xml.

    Parameters: vrt (str); source (str); files (list of dict, from _scan). Returns: None.

    Examples
    --------
    >>> _write_vrt('dem/ERA5.vrt', 'ERA5', _scan('dem/ERA5'))
    """
    write_file(vrt, _index_xml(vrt, source, files))


def _tile_file(folder, source, epoch, lon0, lat0):
    """
    The tile file of an item, folder/<tile>_<epoch>.nc.

    Parameters: folder (str, basedir/<source>); source (str); epoch (pandas.Timestamp, UTC); lon0, lat0 (the corner of the tile).
    Returns: str.

    Examples
    --------
    >>> _tile_file('dem_tiles/ERA5', 'ERA5', pd.Timestamp('2016-05-11 08:00:00'), 10, 40)
    """
    return os.path.join(folder, f'{tile_name(lon0, lat0, _source(source)["offset"])}_{epoch.strftime(EPOCH_FORMAT)}.nc')


def _lists_all(vrt, paths):
    """
    True when the VRT exists and lists every path, read from the VRT alone (no tile file is read). A VRT that cannot be
    read lists nothing.

    Parameters: vrt (str, basedir/<source>.vrt); paths (list of str, the files of a call). Returns: bool.

    Examples
    --------
    >>> _lists_all('dem_tiles/ERA5.vrt', ['dem_tiles/ERA5/N40E010_20160511T080000.nc'])
    False
    """
    if not os.path.isfile(vrt):
        return False
    try:
        listed = set(_listed(vrt))
    except ValueError:
        return False
    return all(os.path.abspath(p) in listed for p in paths)


def _items(basedir, source, items):
    """
    The (epoch, lon0, lat0) items of a store call, validated and without repeats, with their tile files.

    Parameters: basedir (str); source (str); items (DataFrame with columns epoch, lon, lat, see store). Returns: (base,
    folder, vrt, wanted, paths): base the absolute basedir, wanted the items, paths the tile file of each item.
    Raises: ValueError, one ERROR: line, for items that are not a DataFrame with epoch, lon and lat, an epoch off the grid,
    another corner, or no items.

    Examples
    --------
    >>> _items('dem_tiles', 'ERA5', scene_items(scenes, 'ERA5'))
    """
    cfg = _source(source)
    if not isinstance(items, pd.DataFrame) or not {'epoch', 'lon', 'lat'} <= set(items.columns):
        raise ValueError('ERROR: items must be a DataFrame with epoch, lon and lat columns')
    base = os.path.abspath(basedir)
    folder = os.path.join(base, source)
    vrt = os.path.join(base, f'{source}.vrt')
    wanted, seen = [], set()
    for e, lon, lat in zip(items['epoch'], items['lon'], items['lat']):
        epoch = _stamp(e)
        if bracket(epoch, cfg['hours'])[0] != epoch:
            raise ValueError(f'ERROR: epoch {epoch} is not on the {source} grid, every {cfg["hours"]} h')
        lon0, lat0 = _whole(lon, 'lon', cfg['offset']), _whole(lat, 'lat', cfg['offset'])
        tile_name(lon0, lat0, cfg['offset'])
        key = (epoch, lon0, lat0)
        if key not in seen:
            seen.add(key)
            wanted.append(key)
    if not wanted:
        raise ValueError('ERROR: no items to store')
    return base, folder, vrt, wanted, [_tile_file(folder, source, *key) for key in wanted]


def _complete(basedir, source, items):
    """
    True when the VRT of the items exists and lists every tile file of them: all done, decided from the VRT alone.

    Parameters: basedir (str); source (str); items (DataFrame, as for store). Returns: bool.

    Examples
    --------
    >>> _complete('dem_tiles', 'ERA5', scene_items(scenes, 'ERA5'))
    """
    _, _, vrt, _, paths = _items(basedir, source, items)
    return _lists_all(vrt, paths)


class TileWriter:
    """
    The tile files of one store call, written as their values arrive: the folder is made when the call opens, write
    stores one tile file atomically (existing tile files are kept), and close writes the VRT over the files present once
    every item of the call is written. done is True when the VRT already lists every item: nothing is written then, and
    close returns None.

    Parameters: basedir (str); source (str, as store); items (DataFrame, as store). Attributes: new (list of (epoch, lon0,
    lat0), the items without a tile file, in the order of the items); done (bool); rows (list of (epoch, tile, path) written).

    Examples
    --------
    >>> writer = TileWriter('dem_tiles', 'ERA5', scene_items(scenes, 'ERA5'))
    >>> writer.write(epoch, 10, 40, served)
    >>> writer.close()
    """

    def __init__(self, basedir, source, items):
        self.source = source
        self.offset = _source(source)['offset']
        self.base, self.folder, self.vrt, self.wanted, self.paths = _items(basedir, source, items)
        self.done = _lists_all(self.vrt, self.paths)
        self.new, self.rows, self.structure, self.files = [], [], None, []
        if self.done:
            return
        os.makedirs(self.folder, exist_ok=True)
        # the files the VRT lists keep their structure from the VRT and are not opened (checked when they were indexed);
        # the other tile files of the folder are read once, here: this is the one scan of the call
        listed, vrt_structure = _vrt_tiles(self.vrt) if os.path.isfile(self.vrt) else ([], None)
        present = _scan(self.folder, tolerant=True, offset=self.offset,
                        listed={p: vrt_structure for p in listed} if vrt_structure is not None else None)
        bad = [f for f in present if f['structure'] is None]
        if bad:
            more = f' (and {len(bad) - 1} more unreadable tile files)' if len(bad) > 1 else ''
            raise ValueError(bad[0]['error'] + more)
        self.structure = vrt_structure if vrt_structure is not None else (present[0]['structure'] if present else None)
        for f in present:
            if f['structure'] != self.structure:
                raise ValueError(f'ERROR: {os.path.relpath(f["path"], self.base)} has variables {_summary(f["structure"])}, '
                                 f'the other tiles have {_summary(self.structure)}')
        requested = set(self.paths)
        for path in listed:
            if not os.path.isfile(path) and path not in requested:
                raise ValueError(f'ERROR: {os.path.basename(self.vrt)} lists the tile file '
                                 f'{os.path.relpath(path, self.base)}, which is missing: request its epoch and tile '
                                 f'again to fetch it')
        self.files = present
        self.new = [key for key, path in zip(self.wanted, self.paths) if not exists(path)]

    def write(self, epoch, lon0, lat0, served):
        """
        Writes the tile file of one item, atomically, from its served values as the fetch of store returns them; the file's
        structure and latitude order come from the write itself (no reopen).

        Parameters: epoch (pandas.Timestamp); lon0, lat0 (int, the corner); served (dict {variable: {level: 2-D array}}).
        Returns: None.

        Examples
        --------
        >>> writer.write(pd.Timestamp('2016-05-11 08:00:00'), 10, 40, served)
        """
        served, structure = _normalise(served, self.source)
        if self.structure is None:
            self.structure = structure
        elif structure != self.structure:
            raise ValueError(f'ERROR: {tile_name(lon0, lat0, self.offset)} at {epoch} has variables {_summary(structure)}, '
                             f'the tiles have {_summary(self.structure)}')
        path = _tile_file(self.folder, self.source, epoch, lon0, lat0)
        north_up = _write_tile(path, self.source, lon0, lat0, served, self.structure, epoch)
        self.rows.append((epoch, tile_name(lon0, lat0, self.offset), os.path.abspath(path)))
        # the entry as _scan makes it from the file name (the corner parsed from the tile name)
        lon_name, lat_name = _parse_tile(tile_name(lon0, lat0, self.offset), self.offset)
        self.files.append({'path': path, 'epoch': pd.to_datetime(epoch.strftime(EPOCH_FORMAT), format=EPOCH_FORMAT),
                           'lon0': lon_name, 'lat0': lat_name, 'structure': self.structure, 'north_up': north_up,
                           'error': None})

    def close(self):
        """
        Writes the VRT over the tile files present (the files of the scan and of the writes), after every item of the call is
        written; returns the rows of the call as store does: DataFrame with columns epoch, tile, path, or None when no file
        was written.

        Examples
        --------
        >>> writer.close()
        """
        if self.done:
            return None
        if self.files:
            _write_vrt(self.vrt, self.source, self.files)
        if not self.rows:
            return None
        return pd.DataFrame(self.rows, columns=['epoch', 'tile', 'path'])


def store(basedir, source, items, fetch, n_jobs=8, joblib_backend='loky', progress=True):
    """
    Stores the (epoch, tile) items of a source: a VRT basedir/<source>.vrt that lists every item means all done, and None
    is returned at once (no tile file read, no fetch, no bar, no folder). Otherwise each item without a tile file is
    fetched and written as one NetCDF4 file (existing tile files are kept) as its fetch completes. A failed fetch does not
    stop the others: every item is attempted, the completed files are kept, and the call raises the first failure in the
    order of the items (one ERROR: line) with no VRT written, so the rerun fetches only the missing items. The VRT is
    rebuilt over the files present after every fetch succeeded. Fetches run in joblib workers, at most 2 x n_jobs started and
    not yet written, while this process writes each file as its fetch completes (the files are the same as those of
    n_jobs=1; the VRT is written at the end in the order of the items); an interrupt keeps the files written and
    loses at most the 2 x n_jobs fetches in flight. An unreadable or missing
    listed tile file raises one ERROR: line before any fetch that needs it. A bar 'Downloading <source>' counts the files
    fetched; none is shown when nothing is fetched.

    Parameters: basedir (str, tiles go to basedir/<source>/, the index to basedir/<source>.vrt); source (str, 'ERA5',
    'VMF3', 'VMF3_OP', 'VMF3_EI' or 'VMF3_FC'); items (DataFrame with columns epoch, lon, lat; whole-degree corners for
    ERA5, whole plus 0.5 for VMF3, another corner raises one ERROR: line); fetch (callable fetch(epoch, lon, lat)
    returning {variable: {level: 2-D array}} on the tile_nodes; called for new items only, and picklable when n_jobs is
    not 1); n_jobs (int or None, at most two fetches per CPU; negative values follow joblib: -1 all CPUs, -2 all but one, and so on;
    0 raises ValueError; None or 1 fetches here; default 8); joblib_backend (str,
    default 'loky' (worker processes); 'threading' (threads); 'sequential' fetches here; another value raises ValueError);
    progress (bool, default True: the bar of the files fetched; False for a caller with its own bar).
    Returns: DataFrame with columns epoch, tile, path, one row per file fetched by this call in the order of the items, path
    absolute; None when nothing is fetched.

    Examples
    --------
    >>> store('dem_tiles', 'ERA5', scene_items(scenes, 'ERA5'), fetch)
    >>> store('dem_tiles', 'ERA5', scene_items(scenes, 'ERA5'), fetch, n_jobs=4)
    """
    if not callable(fetch):
        raise ValueError('ERROR: fetch must be a function fetch(epoch, lon, lat)')
    writer = TileWriter(basedir, source, items)
    if writer.done:
        return None
    offset = _source(source)['offset']
    new = writer.new

    def fetched(epoch, lon0, lat0):
        """
        The fetch of one item: (True, values), or (False, one ERROR: line that names the item) for an exception it raises.

        Examples
        --------
        >>> fetched(pd.Timestamp('2016-05-11 08:00:00'), 10, 40)
        """
        try:
            return True, fetch(epoch, lon0, lat0)
        except Exception as e:
            text = ' '.join(str(e).split())
            if isinstance(e, ValueError) and text.startswith('ERROR: '):
                text = text[len('ERROR: '):]
            else:
                text = f'{type(e).__name__}: {text}'
            return False, (f'ERROR: fetch of {tile_name(lon0, lat0, offset)} at {epoch.isoformat()} failed: {text}')

    # the items without a tile file, in the order of the items: only these are fetched
    new = list(new)
    parallel = bool(new) and n_jobs is not None and n_jobs != 1 and joblib_backend != 'sequential'
    pool, window = None, 0
    if parallel:
        from .HTTP import download_jobs
        n_jobs = download_jobs(n_jobs)
        # at most 2 x n_jobs fetches are started and not yet written (running, or fetched and waiting for the write): a
        # fetch is submitted only when the file of an earlier one is written, so an interrupt loses at most that many
        window = 2 * n_jobs
        if joblib_backend == 'loky':
            from joblib.externals.loky import get_reusable_executor
            pool = get_reusable_executor(max_workers=n_jobs, timeout=300)
        elif joblib_backend == 'threading':
            from concurrent.futures import ThreadPoolExecutor
            pool = ThreadPoolExecutor(max_workers=n_jobs)
        else:
            raise ValueError(f"ERROR: joblib_backend must be 'loky', 'threading' or 'sequential', not {joblib_backend!r}")
    # a failed fetch is a value, not an exception: no fetch is cancelled, and the failures are raised after all are written
    failures = []
    # the bar of the files fetched: none when nothing is fetched, or when the caller shows its own bar
    bar = None
    if new and progress:
        from tqdm.auto import tqdm
        bar = tqdm(desc=f'Downloading {source}'.ljust(25), total=len(new))

    def write_one(k, ok, value):
        """
        Writes the file of item k, or records its failure; counts a written file on the bar (as the serial path did).

        Examples
        --------
        >>> write_one(0, False, 'ERROR: fetch of S27E150 at 2016-05-11T00:00:00 failed: OSError: x')
        """
        epoch, lon0, lat0 = new[k]
        if not ok:
            failures.append((k, ValueError(value)))
        else:
            try:
                writer.write(epoch, lon0, lat0, value)
            except Exception as e:
                failures.append((k, e))
            else:
                if bar is not None:
                    bar.update(1)

    pending = {}
    try:
        if not parallel:
            for k, (epoch, lon0, lat0) in enumerate(new):
                write_one(k, *fetched(epoch, lon0, lat0))
        else:
            from concurrent.futures import wait, FIRST_COMPLETED
            queue = iter(enumerate(new))

            def fill():
                """
                Submits the next items while fewer than the window are started and not yet written.

                Examples
                --------
                >>> fill()
                """
                for k, (epoch, lon0, lat0) in queue:
                    pending[pool.submit(fetched, epoch, lon0, lat0)] = k
                    if len(pending) >= window:
                        break

            fill()
            while pending:
                done, _ = wait(list(pending), return_when=FIRST_COMPLETED)
                # each fetch is written as it completes, and the freed slot is filled at once
                for future in done:
                    write_one(pending.pop(future), *future.result())
                    fill()
    finally:
        # an unfinished parallel call is aborted here (the queued fetches are cancelled), before its workers are stopped
        for future in pending:
            future.cancel()
        if parallel:
            if joblib_backend == 'loky':
                from .utils_pool import release_workers
                release_workers()
            else:
                pool.shutdown(wait=True)
        if bar is not None:
            bar.close()
    # the files of the completed items are kept; the call raises its first failure in the order of the items, and no VRT is written
    if failures:
        raise min(failures, key=lambda f: f[0])[1]
    # the rows in the order of the items (the files are written in the order the fetches complete)
    order = {(epoch, tile_name(lon0, lat0, offset)): k for k, (epoch, lon0, lat0) in enumerate(new)}
    writer.rows.sort(key=lambda row: order.get((row[0], row[1]), len(order)))
    # the index over the files present, written only after every fetch of the call succeeded
    return writer.close()


def _warn_filled(vrt_path, count):
    """
    Warns once per call that no-data nodes of the stored blocks were filled.

    Parameters: vrt_path (str, e.g. basedir/ERA5.vrt); count (int, filled nodes of the call; no warning for 0). Returns:
    None.

    Examples
    --------
    >>> _warn_filled('dem_tiles/ERA5.vrt', 3)
    """
    if count:
        model = os.path.splitext(os.path.basename(vrt_path))[0]
        warnings.warn(f'{model}: {count} no-data nodes of the stored tiles are filled from the valid nodes '
                      f'(linear, nearest on the border)', stacklevel=3)


def _node_range(first, step, count, lo, hi):
    """
    The first and last index of the nodes of an ascending axis within [lo - step, hi + step]: the nodes inside the
    bounds with one more on each side.

    Parameters: first (float, first node); step (float); count (int, nodes of the axis); lo, hi (float, bounds).
    Returns: tuple (first, last) indices, inclusive; last is below first when no node is there.

    Examples
    --------
    >>> _node_range(10.0, 0.25, 9, 10.3, 10.6)
    (1, 3)
    """
    i0 = math.ceil((lo - step - first) / step - 1e-6)
    i1 = math.floor((hi + step - first) / step + 1e-6)
    return max(i0, 0), min(i1, count - 1)


# the model name of an index: its group attribute
def _attribute(group, name):
    """
    A string attribute of a group of a multidimensional index; empty when missing.

    Parameters: group (xml.etree.ElementTree.Element); name (str). Returns: str.

    Examples
    --------
    >>> _attribute(ET.parse('dem/ERA5.vrt').getroot().find('Group'), 'model')
    """
    for attr in group.findall('Attribute'):
        if attr.get('name') == name:
            return (attr.findtext('Value') or '').strip()
    return ''


def _inline(group, name):
    """
    The values of a coordinate array of a multidimensional index, in index order.

    Parameters: group (xml.etree.ElementTree.Element); name (str). Returns: list of float. Raises: ValueError, one
    ERROR: line, when the array is missing.

    Examples
    --------
    >>> _inline(ET.parse('dem/ERA5.vrt').getroot().find('Group'), 'lat')
    """
    for arr in group.findall('Array'):
        if arr.get('name') == name:
            return [float(v) for v in (arr.findtext('InlineValues') or '').split(',')]
    raise ValueError(f'ERROR: the index has no {name} array')


class Index:
    """
    The multidimensional VRT index of one model folder, parsed once: model name, epochs, pressure levels, node axes and,
    per variable, its sources by epoch (tile file, file variable, lattice offsets).

    Parameters: vrt_path (str, e.g. basedir/ERA5.vrt). Raises: ValueError, one ERROR: line, when the index cannot be
    read or is not multidimensional.

    Examples
    --------
    >>> index = Index('dem_tiles/ERA5.vrt')
    """

    def __init__(self, vrt_path):
        import xml.etree.ElementTree as ET
        try:
            root = ET.parse(vrt_path).getroot()
        except (OSError, ET.ParseError) as e:
            raise ValueError(f'ERROR: {vrt_path} cannot be read: {type(e).__name__}') from None
        group = root.find('Group')
        if group is None:
            raise ValueError(f'ERROR: {vrt_path} is not a multidimensional index: store() again over its tile files')
        self.path = os.path.abspath(vrt_path)
        self.base = os.path.dirname(self.path)
        self.model = _attribute(group, 'model')
        if self.model not in SOURCES:
            raise ValueError(f'ERROR: {vrt_path} has the model {self.model!r}, not one of {", ".join(SOURCES)}')
        self.step = SOURCES[self.model]['step']
        self.nodes = SOURCES[self.model]['nodes']
        self.epochs = [int(v) for v in _inline(group, 'epoch')]
        self.epoch_index = {s: i for i, s in enumerate(self.epochs)}
        self.lat = np.asarray(_inline(group, 'lat'), dtype=np.float64)
        self.lon = np.asarray(_inline(group, 'lon'), dtype=np.float64)
        self.levels = []
        for arr in group.findall('Array'):
            if arr.get('name') == 'level':
                self.levels = [str(v) for v in _attribute_of(arr, 'labels').split(',')]
        self.arrays = {}
        for arr in group.findall('Array'):
            name = arr.get('name')
            if name in ('epoch', 'level', 'lat', 'lon'):
                continue
            dims = [d.get('ref') for d in arr.findall('DimensionRef')]
            sources = {}
            for src in arr.findall('Source'):
                fname = src.find('SourceFilename')
                text = (fname.text or '').strip()
                path = os.path.join(self.base, text) if fname.get('relativeToVRT', '0') == '1' else text
                dest = [int(v) for v in src.find('DestSlab').get('offset').split(',')]
                ei = dest[0]
                yoff, xoff = dest[-2], dest[-1]
                sources.setdefault(ei, []).append((os.path.normpath(path), src.findtext('SourceArray'), yoff, xoff))
            self.arrays[name] = {'surface': 'level' not in dims, 'sources': sources}

    def axes(self, bounds):
        """
        The lattice indices (i0, i1, j0, j1), inclusive, of the nodes inside the bounds with one more on each side,
        clipped to the index.

        Parameters: bounds (lon_min, lat_min, lon_max, lat_max, degrees). Returns: tuple (i0, i1, j0, j1). Raises:
        ValueError, one ERROR: line, when the window holds no node.

        Examples
        --------
        >>> Index('dem_tiles/ERA5.vrt').axes((10.3, 40.3, 10.6, 40.6))
        """
        i0, i1 = _node_range(self.lon[0], self.step, self.lon.size, bounds[0], bounds[2])
        j0, j1 = _node_range(self.lat[0], self.step, self.lat.size, bounds[1], bounds[3])
        if i0 > i1 or j0 > j1:
            raise ValueError(f'ERROR: window {tuple(bounds)} is outside the extent of {self.path}')
        return i0, i1, j0, j1

    def epoch_of(self, epoch):
        """
        The index of an epoch in the epoch dimension.

        Parameters: epoch (str or pandas.Timestamp). Returns: int. Raises: ValueError, one ERROR: line, when the index
        has no such epoch.

        Examples
        --------
        >>> Index('dem_tiles/ERA5.vrt').epoch_of('2016-05-11 08:00:00')
        """
        stamp = _stamp(epoch)
        ei = self.epoch_index.get(_seconds(stamp))
        if ei is None:
            raise ValueError(f'ERROR: no epoch {stamp.isoformat()} in {self.path}: store() that epoch first')
        return ei

    def cut(self, epochs, row0, col0):
        """
        A copy of the index that lists only the sources of one tile at the given epochs: all that tile_window reads of
        them. A dask task carries its arguments serialized, so a task given the copy stays small in a folder of any size.
        The node axes and the levels are kept whole: the lattice offsets of the tile stay valid.

        Parameters: epochs (list of str or pandas.Timestamp, each once); row0, col0 (int, lattice row and column of the
        tile's first node). Returns: Index. Raises: ValueError, one ERROR: line, as epoch_of.

        Examples
        --------
        >>> Index('dem_tiles/ERA5.vrt').cut(['2016-05-11 08:00:00'], 0, 0)
        """
        import copy
        kept = [self.epoch_of(epoch) for epoch in epochs]
        part = copy.copy(self)
        part.epochs = [self.epochs[ei] for ei in kept]
        part.epoch_index = {s: i for i, s in enumerate(part.epochs)}
        part.arrays = {name: {'surface': arr['surface'],
                              'sources': {i: [src for src in arr['sources'].get(ei, []) if src[2:] == (row0, col0)]
                                          for i, ei in enumerate(kept)}}
                       for name, arr in self.arrays.items()}
        return part


def _attribute_of(arr, name):
    """
    An attribute of an array element of a multidimensional index; empty when missing.

    Parameters: arr (xml.etree.ElementTree.Element); name (str). Returns: str.

    Examples
    --------
    >>> _attribute_of(array_element, 'labels')
    """
    for attr in arr.findall('Attribute'):
        if attr.get('name') == name:
            return (attr.findtext('Value') or '').strip()
    return ''


_EXISTS = set()   # the files confirmed to exist in this process: each file is checked once


def exists_once(path):
    """
    Whether a file exists, checked once per process: a file confirmed by an earlier call is not checked again.

    Parameters: path (str). Returns: bool, as utils_files.exists (an empty file raises EmptyFileError).

    Examples
    --------
    >>> exists_once('dem_tiles/ERA5/10_40_20160511T080000.nc')
    """
    if path in _EXISTS:
        return True
    if not exists(path):
        return False
    _EXISTS.add(path)
    return True


def _read_blocks(index, plan):
    """
    The stored blocks of a plan, each file opened once and each variable read whole; the no-data nodes (NaN) of each 2-D
    block are filled (atm_fill_nodata), and one warning counts the filled nodes. The tile files are not checked here:
    the verify of the index does that (once per file per process).

    Parameters: index (Index, of the model folder); plan (dict {path: variables}). Returns: dict {(path, variable):
    array (levels, rows, columns)}. Raises: ValueError, one ERROR: line, when a listed tile file is missing or
    unreadable, or lacks a listed variable.

    Examples
    --------
    >>> _read_blocks(Index('dem_tiles/ERA5.vrt'), {'dem_tiles/ERA5/10_40_20160511T080000.nc': ['t']})
    """
    utils_tiles.hdf5_plugins()
    from .utils_files import h5open
    blocks = {}
    filled = 0
    for path, names in plan.items():
        try:
            with h5open(path) as f:
                for sv in sorted(names):
                    if sv not in f:
                        raise ValueError(f'ERROR: {path} has no variable {sv}: call store() again with the same items '
                                         f'to fetch it')
                    whole = np.asarray(f[sv][()])
                    # the no-data nodes of each stored 2-D block are filled, then the window is cut from the block
                    levels = []
                    for k in range(whole.shape[0]):
                        block, count = atm_fill_nodata(whole[k])
                        filled += count
                        levels.append(block)
                    blocks[(path, sv)] = np.stack(levels)
        except FileNotFoundError:
            raise ValueError(f'ERROR: {path} listed in {index.path} is missing: call store() again with the same items '
                             f'to fetch it') from None
        except OSError as e:
            raise ValueError(f'ERROR: {path} cannot be read: {type(e).__name__}, delete it, then store() again') from None
    _warn_filled(index.path, filled)
    return blocks


def tile_window(index, epoch, bands, row0, col0):
    """
    The values of several bands of one epoch on the nodes of one tile, read from that tile's file only (no-data nodes
    filled as in _read_blocks); a shared edge node takes the value of the tile's own file.

    Parameters: index (Index); epoch (str or pandas.Timestamp); bands (list of (variable, level)); row0, col0 (int,
    lattice row and column of the tile's first node). Returns: dict {(variable, level): float32 array (nodes, nodes)},
    NaN where no file of the tile is listed. Raises: ValueError, one ERROR: line, as _read_blocks.

    Examples
    --------
    >>> tile_window(Index('dem_tiles/ERA5.vrt'), '2016-05-11 08:00:00', [('t', '1000')], 0, 0)
    """
    ei = index.epoch_of(epoch)
    n = index.nodes
    keys, wanted = [], {}
    for variable, level in bands:
        level = str(level)
        arr = index.arrays.get(variable)
        if arr is None:
            raise ValueError(f'ERROR: no band {index.epochs[ei]} {variable} {level} in {index.path}')
        if arr['surface']:
            if level != _LEVEL:
                raise ValueError(f'ERROR: no band {variable} at level {level} in {index.path}: {variable} is a surface variable')
            wanted.setdefault(variable, {})[_LEVEL] = 0
        else:
            if level not in index.levels:
                raise ValueError(f'ERROR: no band {variable} at level {level} in {index.path}')
            wanted.setdefault(variable, {})[level] = index.levels.index(level)
        keys.append((variable, level))
    # the file of the tile for each variable: the source of the epoch at the tile's offsets (the last one listed)
    own, plan = {}, {}
    for variable in wanted:
        for path, sv, yoff, xoff in index.arrays[variable]['sources'].get(ei, []):
            if yoff == row0 and xoff == col0:
                own[variable] = (path, sv)
        if variable in own:
            plan.setdefault(own[variable][0], set()).add(own[variable][1])
    blocks = _read_blocks(index, plan)
    out = {key: np.full((n, n), np.nan, dtype=np.float32) for key in keys}
    for variable, labels in wanted.items():
        if variable not in own:
            continue
        block = blocks[own[variable]]
        for label, lev in labels.items():
            out[(variable, label)][:] = block[lev, :n, :n]
    return out


# VRT indexes that sources() lists: the SOURCES grids except 'VMF3' (stored as VMF3_OP, VMF3_EI, VMF3_FC), and IONEX
_INDEXES = tuple(name for name in SOURCES if name != 'VMF3') + ('IONEX',)


def sources(folder):
    """
    The names of the VRT indexes in a folder (ERA5, VMF3_OP, VMF3_EI, VMF3_FC, IONEX) that exist there; none for a
    missing folder.

    Parameters: folder (str). Returns: list of str, in that order.

    Examples
    --------
    >>> sources('dem_tiles')
    ['ERA5', 'IONEX']
    """
    base = os.path.abspath(folder)
    return [name for name in _INDEXES if os.path.isfile(os.path.join(base, f'{name}.vrt'))]


# the IONEX day files as published (IONEX.download stores basedir/IONEX/<name>): the long CODE name from 2022-11-27, the
# short one before; the maps of 00:00 to 24:00, INTERVAL apart (one hour, or two hours in the CODE files up to 2014)
_DAY_FILE = re.compile(r'COD0OPSFIN_(\d{4})(\d{3})0000_01D_01H_GIM\.INX\.gz|codg(\d{3})0\.(\d{2})i\.Z')
_IONEX_UNITS = 'seconds since 1970-01-01 00:00:00'


def _file_day(m):
    """
    The UTC day of an IONEX day file name: the year and day of year of the long name, or the day of year and two-digit year
    of the short one (the CODE maps begin in 1995).

    Parameters: m (re.Match of _DAY_FILE). Returns: pandas.Timestamp, or None for a day of year the year does not have.

    Examples
    --------
    >>> _file_day(_DAY_FILE.fullmatch('codg1320.16i.Z'))
    Timestamp('2016-05-11 00:00:00')
    """
    if m.group(1):
        year, doy = int(m.group(1)), int(m.group(2))
    else:
        year, doy = int(m.group(4)), int(m.group(3))
        year += 1900 if year >= 90 else 2000
    first = pd.Timestamp(year, 1, 1)
    if not 1 <= doy <= (366 if first.is_leap_year else 365):
        return None
    return first + pd.Timedelta(days=doy - 1)


def _axis(values, name, path):
    """
    The first node and step of a regular ascending axis of a day file.

    Parameters: values (numpy.ndarray); name (str, 'lat' or 'lon'); path (str). Returns: tuple (first, step) as floats.
    Raises: ValueError, one ERROR: line, for fewer than two nodes or an axis that is not ascending with one step.

    Examples
    --------
    >>> _axis(np.array([-87.5, -85.0, -82.5]), 'lat', 'IONEX/codg1320.16i.Z')
    """
    steps = np.diff(values)
    if len(values) < 2 or not steps[0] > 0 or not np.allclose(steps, steps[0], rtol=0, atol=1e-6):
        raise ValueError(f'ERROR: {path} {name} is not ascending with one step')
    return float(values[0]), float(steps[0])


def _read_day(path, day):
    """
    The map epochs and grid of one IONEX day file as published, from its header alone (the maps are not read).

    Parameters: path (str, basedir/IONEX/<name>); day (pandas.Timestamp, the UTC day of the file name). Returns: dict with
    epochs (DatetimeIndex) and grid (first node, step and count of lon and lat, ascending). Raises: ValueError, one ERROR:
    line, for an unreadable file or header, maps that do not run from 00:00 of the day to 24:00 at its INTERVAL
    (IONEX._day_epochs), or no regular grid.

    Examples
    --------
    >>> _read_day('IONEX/codg1320.16i.Z', pd.Timestamp('2016-05-11'))
    """
    from .IONEX import IONEX
    text = IONEX._head(path)
    try:
        head = IONEX._header(text)
    except ValueError as e:
        raise ValueError(f'ERROR: {path}: {str(e).removeprefix("ERROR: ")}') from None
    epochs = IONEX._day_epochs(head, day, path)
    lon0, dlon = _axis(np.sort(np.asarray(head['lon'], dtype=np.float64)), 'lon', path)
    lat0, dlat = _axis(np.sort(np.asarray(head['lat'], dtype=np.float64)), 'lat', path)
    grid = {'lon0': lon0, 'dlon': dlon, 'nlon': len(head['lon']), 'lat0': lat0, 'dlat': dlat, 'nlat': len(head['lat'])}
    return {'epochs': pd.DatetimeIndex(epochs), 'grid': grid}


def _days_listed(vrt, base):
    """
    What an IONEX index lists, read from the VRT alone (no day file is opened): the day files it lists (absolute path, normalised,
    -> the seconds since 1970 of their maps) and its lat and lon arrays. Nothing is listed, and the arrays are None, for a VRT
    that is missing, unreadable or lacks those arrays: the index is then written over the day files present, as with no index.

    Parameters: vrt (str, basedir/IONEX.vrt); base (str, the absolute basedir). Returns: tuple (dict, numpy.ndarray or None,
    numpy.ndarray or None).

    Examples
    --------
    >>> _days_listed('dem_tiles/IONEX.vrt', 'dem_tiles')
    ({}, None, None)
    """
    import xml.etree.ElementTree as ET
    if not os.path.isfile(vrt):
        return {}, None, None
    try:
        root = ET.parse(vrt).getroot()
    except (OSError, ET.ParseError):
        return {}, None, None
    arrays = {array.get('name'): array for array in root.iter('Array')}

    def values(name):
        inline = arrays[name].find('InlineValues') if name in arrays else None
        if inline is None or not inline.text:
            return None
        return np.array([float(v) for v in inline.text.split(',')], dtype=np.float64)
    lat, lon, seconds = values('lat'), values('lon'), values('epoch')
    if lat is None or lon is None or seconds is None or 'tec' not in arrays:
        return {}, None, None
    # the maps of a source run from its offset to the offset of the next source (or the end): a listed day of maps from 00:00 to 24:00
    # at one spacing (25 one hour apart, 13 two hours apart); another slice is not listed, and its day file is read again
    sources = sorted((int(source.find('DestSlab').get('offset').split(',')[0]), (source.find('SourceFilename').text or '').strip())
                     for source in arrays['tec'].iter('Source'))
    listed = {}
    for n, (start, name) in enumerate(sources):
        stop = sources[n + 1][0] if n + 1 < len(sources) else seconds.size
        epochs = seconds[start:stop]
        steps = np.diff(epochs)
        if (len(epochs) >= 2 and epochs[0] % 86400 == 0 and epochs[-1] - epochs[0] == 86400 and steps[0] > 0
                and np.all(steps == steps[0])):
            listed[os.path.normpath(os.path.join(base, name))] = [float(s) for s in epochs]
    return listed, lat, lon


def index_days(basedir, source='IONEX'):
    """
    Writes the multidimensional VRT index basedir/IONEX.vrt over the IONEX day files as published, atomically: dimensions
    epoch (seconds since 1970, the maps of the day files in day order), lat and lon (the node latitudes and longitudes of the
    day files, as ascending values); one array tec (Int32, as published) with one source per day file, placed at its first
    epoch. The rms maps are not indexed. The day files the index already lists are not opened: only the headers of the others
    are read, and the index is rewritten on each call.

    Parameters: basedir (str, the download folder with the IONEX subfolder); source (str, 'IONEX'). Returns: None.
    Raises: ValueError, one ERROR: line, when the source is not IONEX, there is no day file, two files hold one day, a day
    file is unreadable or its maps do not run from 00:00 of its day to 24:00 at its INTERVAL, or the grids differ.

    Examples
    --------
    >>> index_days('dem_tiles', source='IONEX')
    """
    if source != 'IONEX':
        raise ValueError(f"ERROR: index_days indexes the IONEX day files, source must be 'IONEX', not {source!r}")
    base = os.path.abspath(basedir)
    folder = os.path.join(base, source)
    found = {}
    for name in (sorted(os.listdir(folder)) if os.path.isdir(folder) else []):
        m = _DAY_FILE.fullmatch(name)
        day = _file_day(m) if m else None
        if day is None:
            continue
        if day in found:
            raise ValueError(f'ERROR: two IONEX day files of {day:%Y-%m-%d} in {folder}: {os.path.basename(found[day])} and {name}')
        found[day] = os.path.join(folder, name)
    if not found:
        raise ValueError(f'ERROR: no IONEX day file (COD0OPSFIN_<yyyy><ddd>0000_01D_01H_GIM.INX.gz or codg<ddd>0.<yy>i.Z) in {folder}')
    # the day files the index lists keep their entries as it has them (their grid was checked when they were indexed); each other
    # day file is read here once, and its grid is checked against the lat and lon arrays of the index (or of the first new day
    # file, when there is no index)
    listed, lat, lon = _days_listed(os.path.join(base, f'{source}.vrt'), base)
    first_path, days = None, []
    for day in sorted(found):
        path = found[day]
        if os.path.normpath(path) in listed:
            days.append((path, listed[os.path.normpath(path)]))
            continue
        info = _read_day(path, day)
        grid = info['grid']
        node_lat = grid['lat0'] + grid['dlat'] * np.arange(grid['nlat'], dtype=np.float64)
        node_lon = grid['lon0'] + grid['dlon'] * np.arange(grid['nlon'], dtype=np.float64)
        if lat is None:
            lat, lon, first_path = node_lat, node_lon, path
        elif not (np.array_equal(node_lat, lat) and np.array_equal(node_lon, lon)):
            named = first_path or os.path.join(base, f'{source}.vrt')
            raise ValueError(f'ERROR: {path} has a grid other than {named}')
        days.append((path, [_seconds(when) for when in info['epochs']]))
    seconds, sources, offset = [], [], 0
    for path, epochs in days:
        seconds.extend(epochs)
        sources.append((offset, os.path.relpath(path, base)))
        offset += len(epochs)
    e_attr = '<Attribute name="{}"><DataType>String</DataType><Value>{}</Value></Attribute>'
    out = ['<VRTDataset>\n<Group name="/">\n',
           '  ' + e_attr.format('model', source) + '\n',
           f'  <Dimension name="epoch" size="{len(seconds)}" type="TEMPORAL" indexingVariable="epoch"/>\n',
           f'  <Dimension name="lat" size="{len(lat)}" type="HORIZONTAL_Y" indexingVariable="lat"/>\n',
           f'  <Dimension name="lon" size="{len(lon)}" type="HORIZONTAL_X" indexingVariable="lon"/>\n',
           f'  <Array name="epoch"><DataType>Float64</DataType><DimensionRef ref="epoch"/>'
           f'<InlineValues>{_numbers(seconds)}</InlineValues>' + e_attr.format('units', _IONEX_UNITS) + '</Array>\n',
           f'  <Array name="lat"><DataType>Float64</DataType><DimensionRef ref="lat"/>'
           f'<InlineValues>{_numbers(lat)}</InlineValues>' + e_attr.format('units', 'degrees_north') + '</Array>\n',
           f'  <Array name="lon"><DataType>Float64</DataType><DimensionRef ref="lon"/>'
           f'<InlineValues>{_numbers(lon)}</InlineValues>' + e_attr.format('units', 'degrees_east') + '</Array>\n',
           f'  <Array name="tec"><DataType>{utils_tiles._GDAL_TYPES["int32"]}</DataType>'
           '<DimensionRef ref="epoch"/><DimensionRef ref="lat"/><DimensionRef ref="lon"/>\n']
    for start, rel in sources:
        out.append(f'    <Source><SourceFilename relativeToVRT="1">{_xml(rel)}</SourceFilename>'
                   f'<SourceArray>tec</SourceArray><DestSlab offset="{start},0,0"/></Source>\n')
    out.append('  </Array>\n</Group>\n</VRTDataset>\n')
    write_file(os.path.join(base, f'{source}.vrt'), ''.join(out))
