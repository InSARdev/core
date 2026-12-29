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
Geographic raster grids (DEM, land mask) as NetCDF4 files read and written through h5py alone.

Downloads are stored as tiles, one NetCDF4 file per source tile under its original name, with a GDAL VRT file
over them as the index: `dem.vrt` next to the tile folder `dem/`. A tile is compressed by Blosc2 zstd with byte
shuffle in 512 x 512 chunks, which reads DEM windows faster than gzip at the same size. Downloads are not merged
into one file anymore, but a single NetCDF4 grid such as a `dem.nc` downloaded before is read as well.

Every reader of a DEM goes through open_grid(): NetCDF4 grids (.nc, .netcdf, .grd) and VRT files of NetCDF4
tiles, including a VRT written by gdalbuildvrt over the tile folder. A grid stored with descending latitude is
read ascending. GeoTIFF and classic NetCDF3 files are refused with a hint how to convert them.

A DEM download records the vertical datum of its heights as a compound CRS (e.g. EPSG:4326+3855, WGS 84 + EGM2008
height) in the VRT <SRS> and in each tile's crs_wkt with the CF geoid_name; utils_geoid reads it back.

The tiles need the Blosc2 filter of hdf5plugin, which h5py gets by importing hdf5plugin, as every reader here
does. GDAL, QGIS or netCDF-C read the tiles and the VRT only with HDF5_PLUGIN_PATH set to hdf5plugin.PLUGIN_PATH in
their own environment. The package never sets that variable itself: a process that inherits it before h5py loads
cannot write the tiles anymore (HDF5 loads the filter a second time and the compression fails).
"""
import os
import numpy as np
from .utils_files import exists, write_file

TILE_CHUNK = 512
NETCDF_EXTENSIONS = ('.nc', '.netcdf', '.grd')
# data variable names tried first, in this order, before the first 2D variable of a NetCDF grid
DATA_NAMES = ('z', 'elevation', 'dem', 'Band1', 'band_data')
# CF attributes of a packed or masked variable
CF_ATTRS = ('scale_factor', 'add_offset', '_FillValue', 'missing_value')


def hdf5_plugins():
    """The hdf5plugin module, whose import registers its filters with h5py."""
    import hdf5plugin
    return hdf5plugin


def _compression():
    hdf5plugin = hdf5_plugins()
    return hdf5plugin.Blosc2(cname='zstd', clevel=1, filters=hdf5plugin.Blosc2.SHUFFLE)


def is_hdf5(path):
    if not os.path.isfile(path):
        return False
    with open(path, 'rb') as f:
        return f.read(8).startswith(b'\x89HDF')


def cf_decode(raw, attrs):
    """
    float32 values of a NetCDF variable decoded as xarray does it: _FillValue and missing_value become NaN, then
    raw * scale_factor + add_offset.

    Parameters
    ----------
    raw : numpy.ndarray
        Values as stored.
    attrs : mapping
        Attributes of the variable; only CF_ATTRS are used.
    """
    def numbers(name):
        return np.asarray(attrs[name]).ravel() if name in attrs else np.empty(0)
    scale, offset = numbers('scale_factor'), numbers('add_offset')
    scale = float(scale[0]) if scale.size else 1.0
    offset = float(offset[0]) if offset.size else 0.0
    packed = scale != 1.0 or offset != 0.0
    values = np.asarray(raw, dtype=np.float64 if packed else np.float32)
    fills = [m for m in np.concatenate([numbers('_FillValue'), numbers('missing_value')]) if not np.isnan(m)]
    if fills:
        missing = np.isin(raw, fills)
        if missing.any():
            values = np.where(missing, np.nan, values)
    if packed:
        values = values * scale + offset
    return values.astype(np.float32, copy=False)


def check_format(path):
    """Raise for any DEM file the readers do not take: GeoTIFF, classic NetCDF3, an unknown extension."""
    ext = os.path.splitext(path)[1].lower()
    if ext in ('.tif', '.tiff'):
        raise ValueError(f'ERROR: GeoTIFF DEM files are not supported: {path}. Convert it to NetCDF4 with lat/lon '
                         f'coordinates, e.g. gdal_translate -of netCDF -co FORMAT=NC4 dem.tif dem.nc')
    if ext not in NETCDF_EXTENSIONS + ('.vrt',):
        raise ValueError(f'ERROR: DEM file extension not recognized: {path}. Use NetCDF4 (.nc, .netcdf, .grd) '
                         f'or a VRT file of NetCDF4 tiles (.vrt)')
    # an empty file raises
    if not exists(path):
        also = f' nor {os.path.splitext(path)[0]}.vrt' if ext == '.nc' else ''
        raise FileNotFoundError(f'ERROR: DEM file not found: {path}{also}')
    if not os.path.isfile(path):
        raise ValueError(f'ERROR: DEM path is not a file: {path}')
    if ext in NETCDF_EXTENSIONS and not is_hdf5(path):
        raise ValueError(f'ERROR: classic NetCDF3 DEM files are not supported: {path}. Convert it to NetCDF4, '
                         f'e.g. nccopy -k nc4 dem.nc dem_nc4.nc')


# -----------------------------------------------------------------------------------------------------------------
# writing
# -----------------------------------------------------------------------------------------------------------------

def vertical_datum_name(crs):
    """The vertical datum name of a compound CRS (e.g. 'EGM2008 geoid' for EPSG:4326+3855), or None for a CRS
    without heights, None or one that does not parse."""
    if crs is None:
        return None
    from pyproj import CRS as ProjCRS
    try:
        crs = ProjCRS.from_user_input(crs)
    except Exception:
        return None
    for sub in crs.sub_crs_list if crs.is_compound else []:
        if sub.type_name == 'Vertical CRS':
            return sub.datum.name
    return None


def declared_crs(path):
    """The CRS a DEM file declares, as stored: the VRT <SRS>, or the crs_wkt (spatial_ref) of the NetCDF grid
    mapping 'crs' or 'spatial_ref'; None when there is none."""
    path = resolve(path)
    check_format(path)
    if path.lower().endswith('.vrt'):
        import xml.etree.ElementTree as ET
        srs = ET.parse(path).getroot().findtext('SRS')
        return srs.strip() if srs and srs.strip() else None
    from .utils_files import h5open
    with h5open(path) as f:
        for name in ('crs', 'spatial_ref'):
            if name in f:
                for key in ('crs_wkt', 'spatial_ref'):
                    value = f[name].attrs.get(key)
                    if value is not None:
                        return value.decode() if isinstance(value, bytes) else str(value)
    return None


def crs_wkt(crs=None):
    """WKT of a horizontal lat/lon CRS or a compound one with heights, as GDAL writes it; EPSG:4326 when None."""
    from rasterio.crs import CRS
    return CRS.from_epsg(4326).to_wkt() if crs is None else CRS.from_user_input(crs).to_wkt()


def _define_grid(f, lat, lon, dtype, shape, units=None, source=None, chunks=None, fillvalue=None, crs=None):
    """
    Coordinates, CF grid mapping and the data variable of a NetCDF4 lat/lon grid, in an open h5py file. A compound
    CRS such as 'EPSG:4326+3855' (WGS 84 + EGM2008 height) is written as crs_wkt with the CF geoid_name.
    """
    dl = f.create_dataset('lat', data=np.asarray(lat, dtype=np.float64), track_times=False)
    dl.make_scale('lat')
    dl.attrs.update(units='degrees_north', standard_name='latitude', long_name='latitude', axis='Y')
    do = f.create_dataset('lon', data=np.asarray(lon, dtype=np.float64), track_times=False)
    do.make_scale('lon')
    do.attrs.update(units='degrees_east', standard_name='longitude', long_name='longitude', axis='X')
    grid_mapping = f.create_dataset('crs', data=np.int32(0), track_times=False)
    grid_mapping.attrs.update(grid_mapping_name='latitude_longitude', semi_major_axis=6378137.0,
                              inverse_flattening=298.257223563, crs_wkt=crs_wkt(crs))
    geoid = vertical_datum_name(crs)
    if geoid is not None:
        grid_mapping.attrs['geoid_name'] = geoid
    dtype = np.dtype(dtype)
    if fillvalue is None and dtype.kind == 'f':
        fillvalue = np.nan
    chunks = chunks or (min(TILE_CHUNK, shape[0]), min(TILE_CHUNK, shape[1]))
    dz = f.create_dataset('z', shape=shape, dtype=dtype, chunks=chunks, compression=_compression(),
                          fillvalue=fillvalue, track_times=False)
    dz.dims[0].attach_scale(dl)
    dz.dims[1].attach_scale(do)
    dz.attrs['grid_mapping'] = 'crs'
    if units is not None:
        dz.attrs['units'] = units
    f.attrs['Conventions'] = 'CF-1.8'
    if source is not None:
        f.attrs['source'] = source
    return dz


def write_tile(path, values, lat, lon, units=None, source=None, crs=None):
    """
    Store one tile as a NetCDF4 file, built in memory, verified and written atomically.

    Parameters
    ----------
    path : str
        Output file.
    values : numpy.ndarray
        2D grid on (lat, lon), both ascending; its own dtype is kept.
    lat, lon : numpy.ndarray
        Pixel centre coordinates, ascending.
    units : str, optional
        Units of the values.
    source : str, optional
        Where the tile came from.
    crs : str, optional
        CRS of the tile, e.g. 'EPSG:4326+3855' for heights on the EGM2008 geoid. EPSG:4326 when None.
    """
    import io
    from .utils_files import h5open
    lat, lon = np.asarray(lat, np.float64), np.asarray(lon, np.float64)
    if values.shape != (lat.size, lon.size):
        raise ValueError(f'ERROR: tile values {values.shape} do not match coordinates ({lat.size}, {lon.size})')
    if lat.size > 1 and not lat[1] > lat[0] or lon.size > 1 and not lon[1] > lon[0]:
        raise ValueError('ERROR: tile coordinates must ascend')
    buf = io.BytesIO()
    with h5open(buf, 'w') as f:
        dz = _define_grid(f, lat, lon, values.dtype, values.shape, units=units, source=source, crs=crs)
        dz[...] = values
    data = buf.getvalue()
    with h5open(io.BytesIO(data)) as f:
        if not np.array_equal(f['z'][:], values, equal_nan=True):
            raise ValueError(f'ERROR: tile verification failed for {path}')
    write_file(path, data)


def tile_grid(path):
    """Lattice of one tile: first pixel centre and step on each axis, sizes and dtype."""
    from .utils_files import h5open
    with h5open(path) as f:
        lat, lon = f['lat'][:], f['lon'][:]
        dtype = f['z'].dtype
    if lat.size < 2 or lon.size < 2 or not (lat[1] > lat[0] and lon[1] > lon[0]):
        raise ValueError(f'ERROR: tile {path} must have ascending lat and lon with at least 2 pixels each')
    return dict(path=path, lat0=float(lat[0]), dlat=float((lat[-1] - lat[0]) / (lat.size - 1)), nlat=int(lat.size),
                lon0=float(lon[0]), dlon=float((lon[-1] - lon[0]) / (lon.size - 1)), nlon=int(lon.size),
                dtype=np.dtype(dtype))


_GDAL_TYPES = {'float32': 'Float32', 'float64': 'Float64', 'int16': 'Int16', 'uint16': 'UInt16',
               'int32': 'Int32', 'uint8': 'Byte', 'int8': 'Int8'}


def write_vrt(vrt_path, tile_paths, crs=None, frame=None):
    """
    Write the VRT index over NetCDF4 tiles, with paths relative to the VRT.

    All tiles must share one latitude step. The longitude step of the index is the smallest one of the tiles: Copernicus DEM
    tiles have wider pixels from 50, 60, 70, 80 and 85 degrees of latitude on. The tiles stay as downloaded: read_dem_rows() reads
    their own pixels, and a reader that needs one grid (read_dem, open_dem) interpolates the wider ones along
    their rows in the window it reads; GDAL does it by resampling="bilinear" of their source. Tiles of the
    smallest step must share one lattice; their pixels are read as they are. Tiles are listed south to north and west to east, so
    where tiles overlap by a shared edge (SRTM) the northern and eastern one gives the value, the same choice
    the merged grids made before.

    crs is the CRS of the <SRS> element, e.g. 'EPSG:4326+3855' for heights on the EGM2008 geoid, written as GDAL
    writes it (WKT with the lat/lon axes swapped to the data order); EPSG:4326 when None.

    frame is the longitude frame of the index, given by its west end: -180 (the frame -180..180) or 0 (the frame
    0..360, for an AOI across 180 degrees). Each tile is placed by whole turns so that the centre of its longitudes
    lies in [frame, frame + 360): in the frame 0..360 a tile served west of 180 (W180, longitudes -180..-179) is
    placed at 180..181, next to E179. The tiles themselves keep their own coordinates. The VRT records the frame by
    its own coordinates (the GeoTransform), so the readers (crop, read_dem) take it from there. None places every
    tile at its own coordinates.

    Examples
    --------
    >>> write_vrt('dem.vrt', ['dem/E179.nc', 'dem/W180.nc'], crs='EPSG:4326+3855', frame=0)
    """
    infos = [tile_grid(p) for p in tile_paths]
    if frame is not None:
        if float(frame) not in (-180.0, 0.0):
            raise ValueError(f'ERROR: the frame is -180 (-180..180) or 0 (0..360), got {frame}')
        from .utils_grid import unwrap_lon
        for t in infos:
            centre = t['lon0'] + 0.5 * (t['nlon'] - 1) * t['dlon']
            turns = round((unwrap_lon(centre, float(frame) + 180.0) - centre) / 360.0)
            if turns != 0:
                t['lon0'] = t['lon0'] + 360.0 * turns
    infos = sorted(infos, key=lambda t: (t['lat0'], t['lon0']))
    if not infos:
        raise ValueError('ERROR: no tiles to index')
    a, e = min(t['dlon'] for t in infos), infos[0]['dlat']
    for t in infos:
        if abs(t['dlat'] - e) > 1e-9 * e:
            raise ValueError(f'ERROR: tiles of different latitude steps cannot be combined: {os.path.basename(t["path"])} '
                             f'has {t["dlat"] * 3600:.3f}", the first one {e * 3600:.3f}"')
        t['wide'] = abs(t['dlon'] - a) > 1e-9 * a
    x0 = min(t['lon0'] - a / 2 for t in infos if not t['wide'])
    # the lattice of the smallest step goes on to the first pixel centre in the tiles of wider pixels
    x0 += a * min([0] + [int(np.ceil((t['lon0'] - a / 2 - x0) / a - 1e-6)) for t in infos if t['wide']])
    y0 = max(t['lat0'] + (t['nlat'] - 0.5) * e for t in infos)
    body = []
    nx = ny = 0
    for t in infos:
        xoff = (t['lon0'] - a / 2 - x0) / a
        yoff = (y0 - (t['lat0'] + (t['nlat'] - 0.5) * e)) / e
        if (not t['wide'] and abs(xoff - round(xoff)) > 1e-6) or abs(yoff - round(yoff)) > 1e-6:
            raise ValueError(f'ERROR: tile {os.path.basename(t["path"])} is not on the lattice of the other tiles')
        yoff = int(round(yoff))
        if t['wide']:
            # the edges of the tile in pixels of the index
            width = t['nlon'] * t['dlon'] / a
            nx = max(nx, int(np.ceil(xoff + width - 1e-6)))
            xoff, width = repr(float((t['lon0'] - t['dlon'] / 2 - x0) / a)), repr(float(width))
            kind = 'SimpleSource resampling="bilinear"'
        else:
            xoff, width, kind = int(round(xoff)), t['nlon'], 'SimpleSource'
            nx = max(nx, xoff + width)
        ny = max(ny, yoff + t['nlat'])
        rel = os.path.relpath(t['path'], os.path.dirname(os.path.abspath(vrt_path)))
        body.append(f'    <{kind}>\n'
                    f'      <SourceFilename relativeToVRT="1">{rel}</SourceFilename>\n'
                    f'      <SourceBand>1</SourceBand>\n'
                    f'      <SourceProperties RasterXSize="{t["nlon"]}" RasterYSize="{t["nlat"]}" '
                    f'DataType="{_GDAL_TYPES.get(t["dtype"].name, "Float32")}" BlockXSize="{TILE_CHUNK}" '
                    f'BlockYSize="{TILE_CHUNK}"/>\n'
                    f'      <SrcRect xOff="0" yOff="0" xSize="{t["nlon"]}" ySize="{t["nlat"]}"/>\n'
                    f'      <DstRect xOff="{xoff}" yOff="{yoff}" xSize="{width}" ySize="{t["nlat"]}"/>\n'
                    f'    </SimpleSource>\n')
    # the heights axis of a compound or 3D CRS keeps its place, as GDAL writes it
    mapping = '2,1'
    if crs is not None:
        from pyproj import CRS as ProjCRS
        if len(ProjCRS.from_user_input(crs).axis_info) == 3:
            mapping = '2,1,3'
    xml = (f'<VRTDataset rasterXSize="{nx}" rasterYSize="{ny}">\n'
           f'  <SRS dataAxisToSRSAxisMapping="{mapping}">{crs_wkt(crs)}</SRS>\n'
           f'  <GeoTransform>{x0!r}, {a!r}, 0.0, {y0!r}, 0.0, {-e!r}</GeoTransform>\n'
           f'  <VRTRasterBand dataType="Float32" band="1">\n'
           f'    <NoDataValue>nan</NoDataValue>\n' + ''.join(body) +
           f'  </VRTRasterBand>\n</VRTDataset>\n')
    write_file(vrt_path, xml)


# -----------------------------------------------------------------------------------------------------------------
# reading
# -----------------------------------------------------------------------------------------------------------------

def data_variable(f):
    """The DEM variable of an open NetCDF4 file (h5py.File): the first 2D variable of DATA_NAMES, otherwise the
    first 2D variable by name; None when there is none."""
    coords = ('lat', 'lon', 'y', 'x')
    names = [n for n in DATA_NAMES if n in f and getattr(f[n], 'ndim', 0) == 2]
    names += sorted(n for n in f if n not in coords and getattr(f[n], 'ndim', 0) == 2)
    return names[0] if names else None


class _NetCDFGrid:
    """A NetCDF4 grid file: lat and lon ascending, a file stored the other way round is flipped on read."""

    def __init__(self, path):
        from .utils_files import h5open
        self.path = path
        with h5open(path) as f:
            lat = f['lat'] if 'lat' in f else f['y'] if 'y' in f else None
            lon = f['lon'] if 'lon' in f else f['x'] if 'x' in f else None
            if lat is None or lon is None:
                raise ValueError(f'ERROR: {path} has no lat/lon (or y/x) coordinates')
            self.lat = lat[:].astype(np.float64)
            self.lon = lon[:].astype(np.float64)
            self.var = data_variable(f)
            if self.var is None:
                raise ValueError(f'ERROR: no 2D data variable found in {path}')
            if f[self.var].shape != (self.lat.size, self.lon.size):
                raise ValueError(f'ERROR: {path}: variable {self.var} is {f[self.var].shape}, not (lat, lon) '
                                 f'{(self.lat.size, self.lon.size)}')
            self.attrs = {k: f[self.var].attrs[k] for k in CF_ATTRS if k in f[self.var].attrs}
        # the readers work on ascending axes; a north-up file (descending lat) is flipped on read
        self.flip_lat = self.lat.size > 1 and self.lat[1] < self.lat[0]
        self.flip_lon = self.lon.size > 1 and self.lon[1] < self.lon[0]
        if self.flip_lat:
            self.lat = self.lat[::-1]
        if self.flip_lon:
            self.lon = self.lon[::-1]

    @staticmethod
    def _file_slice(n, i0, i1, s, flip):
        """The file slice of the ascending indices i0:i1:s, and whether the block must be reversed."""
        if not flip:
            return slice(i0, i1, s), False
        last = i0 + s * ((i1 - 1 - i0) // s)
        return slice(n - 1 - last, n - i0, s), True

    def read(self, r0, r1, c0, c1, sr=1, sc=1):
        from .utils_files import h5open
        hdf5_plugins()
        rows, flip_r = self._file_slice(self.lat.size, r0, r1, sr, self.flip_lat)
        cols, flip_c = self._file_slice(self.lon.size, c0, c1, sc, self.flip_lon)
        with h5open(self.path) as f:
            block = f[self.var][rows, cols]
        if flip_r:
            block = block[::-1]
        if flip_c:
            block = block[:, ::-1]
        return cf_decode(block, self.attrs)


def _row_weights(t):
    """
    The weights (6, len(t)) of the posts i-2..i+3 of a row at the fractions t past post i: the quintic Hermite piece between
    the posts i and i+1, with their slopes and curvatures by 5-point differences, the interpolation of the ecef transforms' DEM heights. At
    t = 0 the value is the post i.

    Examples
    --------
    >>> _row_weights(np.array([0.0, 0.5])).sum(axis=0)
    """
    t = np.asarray(t, dtype=np.float64)
    h01 = t ** 3 * (10.0 + t * (-15.0 + 6.0 * t))
    slope0, slope1 = t + t ** 3 * (-6.0 + t * (8.0 - 3.0 * t)), t ** 3 * (-4.0 + t * (7.0 - 3.0 * t))
    curve0, curve1 = 0.5 * t ** 2 * (1.0 + t * (-3.0 + t * (3.0 - t))), 0.5 * t ** 3 * (1.0 + t * (-2.0 + t))
    weights = np.zeros((6, t.size))
    weights[2], weights[3] = 1.0 - h01, h01
    slope, curve = np.array([1.0, -8.0, 0.0, 8.0, -1.0]) / 12.0, np.array([-1.0, 16.0, -30.0, 16.0, -1.0]) / 12.0
    weights[:5] += slope[:, None] * slope0 + curve[:, None] * curve0
    weights[1:] += slope[:, None] * slope1 + curve[:, None] * curve1
    return weights


class _Wide:
    """The tiles of one wider longitude step of a VRT on a lattice of their own: ratio, its step, and start, its first centre, both in
    pixels of the index; lon, its centres; sources, the tiles placed on it as those of the index."""

    def __init__(self, ratio, start):
        self.ratio, self.start, self.sources = ratio, start, []

    def at(self, cols):
        """The positions of the columns cols of the index on the lattice; a centre that falls on a post is on it exactly."""
        at = (np.asarray(cols) - self.start) / self.ratio
        near = np.rint(at)
        return np.where(np.abs(at - near) < 1e-6, near, at)


class _VRTGrid:
    """A VRT of NetCDF4 tiles: one lattice (lat and lon ascending), windows stitched from the tiles they touch. The tiles of wider
    pixels in longitude (write_vrt) have lattices of their own (wide): read_rows() gives their own pixels, read() interpolates them along their rows
    onto the lattice of the index, in the window it reads. kind: per row of the index 0, or the number of its wide lattice from 1."""

    # the rows interpolated at a time: the working arrays stay small against the window
    ROWS = 64

    def __init__(self, path):
        import xml.etree.ElementTree as ET
        self.path = path
        root = ET.parse(path).getroot()
        self.nx, self.ny = int(root.get('rasterXSize')), int(root.get('rasterYSize'))
        x0, a, _, y0, _, e = (float(v) for v in root.findtext('GeoTransform').split(','))
        e = -e
        # lattice rows from the south: row g is the centre at y0 - (ny - g - 0.5) * e
        self.lat = y0 - (self.ny - np.arange(self.ny) - 0.5) * e
        self.lon = x0 + (np.arange(self.nx) + 0.5) * a
        base = os.path.dirname(os.path.abspath(path))
        self.sources = []
        self.wide = []
        self.kind = np.full(self.ny, -1, dtype=np.int16)
        # the sources as written here (SimpleSource) and as gdalbuildvrt writes them (ComplexSource with NODATA)
        for src in [s for s in root.iter() if s.tag in ('SimpleSource', 'ComplexSource')]:
            for element in ('ScaleOffset', 'ScaleRatio', 'LUT', 'ColorTableComponent'):
                if src.find(element) is not None:
                    raise ValueError(f'ERROR: {path}: VRT sources with {element} are not supported')
            name = src.find('SourceFilename')
            fname = name.text.strip()
            # GDAL may name a NetCDF variable as NETCDF:"file":variable
            if fname.startswith('NETCDF:'):
                fname = fname[len('NETCDF:'):].rsplit(':', 1)[0].strip('"')
            if name.get('relativeToVRT', '0') == '1':
                fname = os.path.join(base, fname)
            # an empty tile raises
            if not exists(fname):
                raise FileNotFoundError(f'ERROR: {path}: the tile {name.text.strip()} listed in the index is '
                                        f'missing; run the download again to fetch it')
            if os.path.splitext(fname)[1].lower() not in NETCDF_EXTENSIONS or not is_hdf5(fname):
                raise ValueError(f'ERROR: {path}: VRT sources must be NetCDF4 tiles as written by '
                                 f'insardev_toolkit.Tiles, found {name.text.strip()}')
            dst = src.find('DstRect')
            yoff, ysize = int(float(dst.get('yOff'))), int(float(dst.get('ySize')))
            rect = src.find('SrcRect')
            nlon = float(rect.get('xSize')) if rect is not None else float(dst.get('xSize'))
            if abs(float(dst.get('xSize')) - nlon) > 1e-6:
                ratio = float(dst.get('xSize')) / nlon
                start = float(dst.get('xOff')) + 0.5 * ratio - 0.5
                number = next((k for k, w in enumerate(self.wide, 1) if abs(w.ratio - ratio) < 1e-9 * ratio
                               and abs((start - w.start) / ratio - round((start - w.start) / ratio)) < 1e-6), None)
                if number is None:
                    self.wide.append(_Wide(ratio, start))
                    number = len(self.wide)
                lattice = self.wide[number - 1]
                lattice.sources.append((fname, self.ny - yoff - ysize, ysize, int(round((start - lattice.start) / ratio)), int(nlon)))
            else:
                number = 0
                xoff, xsize = int(float(dst.get('xOff'))), int(float(dst.get('xSize')))
                # the tile's rows from the south start at lattice row ny - yoff - ysize
                self.sources.append((fname, self.ny - yoff - ysize, ysize, xoff, xsize))
            rows = self.kind[self.ny - yoff - ysize:self.ny - yoff]
            if ((rows >= 0) & (rows != number)).any():
                raise ValueError(f'ERROR: {path}: the tile {name.text.strip()} has pixels of another width than the other tiles at its latitude')
            rows[:] = number
        if not self.sources and not self.wide:
            raise ValueError(f'ERROR: {path}: the VRT lists no tiles')
        self.kind[self.kind < 0] = 0
        for w in self.wide:
            # the first column of the lattice is that of its westernmost tile
            first = min(source[3] for source in w.sources)
            w.start += first * w.ratio
            w.sources = [(fname, g0, ysize, h0 - first, xsize) for fname, g0, ysize, h0, xsize in w.sources]
            w.lon = self.lon[0] + (w.start + np.arange(max(h0 + xsize for _, _, _, h0, xsize in w.sources)) * w.ratio) * a

    @staticmethod
    def _stitch(sources, rows, cols, sr, sc):
        """The pixels of the tiles sources at the rows and columns (steps sr and sc) of their lattice, float32, NaN where no tile is."""
        from .utils_files import h5open
        out = np.full((rows.size, cols.size), np.nan, dtype=np.float32)
        for fname, g0, ysize, h0, xsize in sources:
            # output rows and columns that fall inside this tile, on the stride grid
            ri = np.nonzero((rows >= g0) & (rows < g0 + ysize))[0]
            ci = np.nonzero((cols >= h0) & (cols < h0 + xsize))[0]
            if ri.size == 0 or ci.size == 0:
                continue
            t_r0, t_c0 = rows[ri[0]] - g0, cols[ci[0]] - h0
            with h5open(fname) as f:
                block = f['z'][t_r0:t_r0 + (ri.size - 1) * sr + 1:sr, t_c0:t_c0 + (ci.size - 1) * sc + 1:sc]
            out[ri[0]:ri[-1] + 1, ci[0]:ci[-1] + 1] = block
        return out

    def read(self, r0, r1, c0, c1, sr=1, sc=1):
        """The window on the lattice of the index. A row of wider pixels is interpolated through the 6 pixels around each column
        (_row_weights), linearly where one of the 6 is missing; where one of the two pixels beside the column is missing, the column takes the
        other one if it lies inside that pixel."""
        hdf5_plugins()
        rows = np.arange(r0, r1, sr)
        cols = np.arange(c0, c1, sc)
        out = self._stitch(self.sources, rows, cols, sr, sc)
        for number, w in enumerate(self.wide, 1):
            ri = np.nonzero(self.kind[rows] == number)[0]
            at = w.at(cols)
            ci = np.nonzero((at >= -0.5) & (at <= w.lon.size - 0.5))[0]
            if ri.size == 0 or ci.size == 0:
                continue
            at = at[ci]
            post = np.floor(at).astype(np.int64)
            part = at - post
            weights = _row_weights(part)
            first = int(post[0]) - 2
            post -= first
            for run in np.split(ri, np.nonzero(np.diff(ri) > 1)[0] + 1):
                tiles = self._stitch(w.sources, rows[run], np.arange(first, first + int(post[-1]) + 4), sr, 1)
                for a in range(0, run.size, self.ROWS):
                    block = tiles[a:a + self.ROWS].astype(np.float64)
                    values = np.zeros((block.shape[0], ci.size))
                    for k in range(6):
                        values += weights[k] * block[:, post + k - 2]
                    lost = np.isnan(values)
                    if lost.any():
                        low, high = block[:, post], block[:, post + 1]
                        beside = np.where((part <= 0.5) & ~np.isnan(low), low, np.where(part >= 0.5, high, np.nan))
                        line = low + part * (high - low)
                        values = np.where(lost, np.where(np.isnan(line), beside, line), values)
                    out[run[a]:run[a] + block.shape[0], ci[0]:ci[-1] + 1] = values
        return out

    def read_rows(self, r0, r1, c0, c1):
        """The window as its parts from south to north, one per run of rows of one pixel width: (values float32, lat, lon) with the
        tiles' own pixels. A part of wider pixels holds 3 more columns than the window on each side, as far as its lattice goes."""
        hdf5_plugins()
        rows = np.arange(r0, r1)
        parts = []
        for run in np.split(rows, np.nonzero(np.diff(self.kind[r0:r1]))[0] + 1):
            number = self.kind[run[0]]
            sources, lon, first, last = self.sources, self.lon, c0, c1
            if number:
                w = self.wide[number - 1]
                west, east = w.at(np.array([c0, c1 - 1]))
                sources, lon = w.sources, w.lon
                first = min(max(int(np.floor(west)) - 3, 0), max(lon.size - 2, 0))
                last = max(min(int(np.ceil(east)) + 4, lon.size), min(2, lon.size))
            parts.append((self._stitch(sources, run, np.arange(first, last), 1, 1), self.lat[run[0]:run[-1] + 1], lon[first:last]))
        return parts


_GRIDS = {}
_SAID = set()


def _once(key, message):
    """Print a message once per process."""
    if key not in _SAID:
        print(message)
        _SAID.add(key)


def resolve(path):
    """
    The DEM file read for a path. The downloader writes 'dem.vrt' in place of a requested 'dem.nc', so a 'dem.nc'
    that does not exist is read from the 'dem.vrt' next to it, with a warning. An existing 'dem.nc', as downloaded
    by the versions before, is read itself, with a warning when a newer 'dem.vrt' sits next to it. An empty file
    raises.
    """
    if not isinstance(path, str):
        raise TypeError(f'ERROR: the DEM must be a file name, a NetCDF4 grid or a VRT of tiles, got '
                        f'{type(path).__name__}')
    if path.lower().endswith('.nc'):
        vrt = os.path.splitext(path)[0] + '.vrt'
        if not exists(path):
            if exists(vrt):
                _once(('replaced', path), f'WARNING: {path} does not exist, {vrt} is read instead: the downloader '
                                          f'stores the tiles with this VRT index in place of a single .nc file.')
                return vrt
        elif os.path.exists(vrt) and os.path.getmtime(vrt) > os.path.getmtime(path):
            _once(('stale', path), f'WARNING: {path} is read, but the newer {vrt} next to it is not: delete '
                                   f'{path} to use the downloaded tiles.')
    exists(path)
    return path


def open_grid(path):
    """The grid object of a DEM file, cached per process until the file changes."""
    path = resolve(path)
    check_format(path)
    key = os.path.abspath(path)
    stamp = os.path.getmtime(key)
    cached = _GRIDS.get(key)
    if cached is None or cached[0] != stamp:
        grid = _VRTGrid(key) if key.lower().endswith('.vrt') else _NetCDFGrid(key)
        grid.stamp = stamp
        _GRIDS[key] = cached = (stamp, grid)
    return cached[1]


def _index_range(coords, lo, hi):
    """
    First and last+1 index of the pixel centres inside [lo, hi], or None.

    A centre within a millionth of a pixel of a bound counts as inside: coordinates computed on different paths
    (a tile's own axis, the VRT lattice, a merged grid) differ in the last bits, and a bound that falls on a
    pixel centre -- a round-number area on an arc-second grid -- must not keep or drop that row by rounding.
    """
    tol = 1e-6 * abs(float(coords[1] - coords[0])) if coords.size > 1 else 0.0
    idx = np.nonzero((coords >= lo - tol) & (coords <= hi + tol))[0]
    if idx.size == 0:
        return None
    return int(idx[0]), int(idx[-1]) + 1


def _lon_window(lon, lon_min, lon_max, bounds, name):
    """
    The longitudes (lon_min, lon_max) of a bbox moved by whole turns into the frame of a grid's ascending lon axis: the
    west edge about the grid centre (utils_grid.unwrap_lon), the east edge at west + the width ((east - west) mod 360,
    so a wrapped bbox west > east is read across 180).

    A grid indexed in another frame, which holds the bbox on both of its ends (a grid on -180..180 for a bbox across
    180), raises ValueError: one window of the grid cannot hold it. A bbox that only touches the meridian where the grid
    wraps (east = 180 on a grid whose first centre is -180, or west = -180 on a grid whose last centre is 180) does not
    cross it: it holds data at one end only and is read as it is.

    Examples
    --------
    >>> _lon_window(np.arange(179.005, 181.0, 0.01), -180.4, -179.6, bounds, 'the grid')
    """
    from .utils_grid import unwrap_lon
    lon_min, lon_max = float(lon_min), float(lon_max)
    if lon.size == 0:
        return lon_min, lon_max
    width = (lon_max - lon_min) % 360.0
    west = unwrap_lon(lon_min, 0.5 * (float(lon[0]) + float(lon[-1])))
    # the east edge by whole turns only, so a bbox already in the grid's frame keeps its bits
    east = lon_max + 360.0 * round((west + width - lon_max) / 360.0)
    tol = 1e-6 * abs(float(lon[1] - lon[0])) if lon.size > 1 else 0.0
    # the far end must pass the meridian where the grid wraps (a bbox ending on it only touches it)
    if (east > lon[-1] + tol and east - 360.0 > lon[0] + tol) or (west < lon[0] - tol and west + 360.0 < lon[-1] - tol):
        raise ValueError(f'ERROR: {name} (lon {float(lon[0]):g}..{float(lon[-1]):g}) holds the bounds {tuple(bounds)} '
                         f'on both of its ends: it is indexed in another longitude frame, download the tiles again '
                         f'for these bounds')
    return west, east


def crop(da, bounds):
    """
    Crop a DataArray on (lat, lon) to (lon_min, lat_min, lon_max, lat_max) by the rule of _index_range().

    The longitudes of the bounds are moved by whole turns into the grid's frame first (a bbox in 0..360, below -180 or
    wrapped across 180 is read on a grid in either frame); the crop keeps the grid's own coordinates. A grid in another
    frame that holds the bounds on both of its ends raises ValueError (_lon_window).

    Examples
    --------
    >>> crop(open_dem('dem.vrt'), (179.6, -17.0, 180.4, -16.5))
    """
    lon_min, lat_min, lon_max, lat_max = bounds
    lon_min, lon_max = _lon_window(da.lon.values, lon_min, lon_max, bounds, 'the grid')
    rows = _index_range(da.lat.values, lat_min, lat_max)
    cols = _index_range(da.lon.values, lon_min, lon_max)
    if rows is None or cols is None:
        raise ValueError(f'ERROR: the bounds {bounds} miss the grid')
    return da.isel(lat=slice(*rows), lon=slice(*cols))


def _window(grid, bounds, path):
    """The row and column ranges ((r0, r1), (c0, c1)) of a grid's pixel centres inside the bounds (read_dem), or None."""
    if bounds is None:
        return (0, grid.lat.size), (0, grid.lon.size)
    lon_min, lat_min, lon_max, lat_max = bounds
    lon_min, lon_max = _lon_window(grid.lon, lon_min, lon_max, bounds, path)
    rows = _index_range(grid.lat, lat_min, lat_max)
    cols = _index_range(grid.lon, lon_min, lon_max)
    return None if rows is None or cols is None else (rows, cols)


def read_dem_rows(path, bounds=None):
    """
    Read a DEM window as the tiles' own pixels: read_dem() without its interpolation of the rows of wider pixels.

    Parameters
    ----------
    path, bounds
        As read_dem().

    Returns
    -------
    list or None
        [(values float32, lat, lon), ...] from south to north, one part per run of rows with pixels of one width: a single one, the window of
        read_dem(), unless the tiles have pixels of several widths (Copernicus DEM: from 50, 60, 70, 80 and 85 degrees of
        latitude on). A part of wider pixels holds 3 more columns than the bounds on each side where the tiles go on. None when the bounds miss the grid.

    Examples
    --------
    >>> for values, lat, lon in read_dem_rows('dem.vrt', (8.4, 49.9, 8.6, 50.1)): print(values.shape)
    """
    grid = open_grid(path)
    window = _window(grid, bounds, path)
    if window is None:
        return None
    rows, cols = window
    if not getattr(grid, 'wide', None):
        return [(grid.read(*rows, *cols), grid.lat[slice(*rows)], grid.lon[slice(*cols)])]
    return grid.read_rows(*rows, *cols)


def read_dem(path, bounds=None, stride=1):
    """
    Read a DEM window: the pixel centres inside the bounds, both ends included.

    Parameters
    ----------
    path : str
        NetCDF4 grid (.nc, .netcdf, .grd) or VRT of NetCDF4 tiles (.vrt).
    bounds : tuple, optional
        (lon_min, lat_min, lon_max, lat_max). The whole grid when None. The longitudes are moved by whole turns into
        the grid's frame first (a bbox in 0..360, below -180 or wrapped across 180 is read on a grid in either frame).
    stride : int, optional
        Keep every stride-th pixel on both axes, starting from the first selected one. Default 1.

    Returns
    -------
    tuple or None
        (values float32, lat, lon) with both coordinates ascending, lon in the grid's frame, or None when the bounds
        miss the grid. The cells of a VRT that no tile covers read as NaN.

    Raises
    ------
    ValueError
        A grid in another longitude frame that holds the bounds on both of its ends (a grid on -180..180 for a bbox
        across 180): download the tiles again for the bounds.
    """
    grid = open_grid(path)
    window = _window(grid, bounds, path)
    if window is None:
        return None
    rows, cols = window
    s = max(1, int(stride))
    values = grid.read(rows[0], rows[1], cols[0], cols[1], s, s)
    return values, grid.lat[rows[0]:rows[1]:s], grid.lon[cols[0]:cols[1]:s]


def dem_step(path):
    """(dlat, dlon) pixel size of a DEM file, absolute."""
    grid = open_grid(path)
    return abs(float(grid.lat[1] - grid.lat[0])), abs(float(grid.lon[1] - grid.lon[0]))


def _read_block(path, stamp, block_info=None):
    (r0, r1), (c0, c1) = block_info[None]['array-location']
    grid = open_grid(path)
    if grid.stamp != stamp:
        # a re-download rewrites the index; the lazy array's lattice would no longer be the file's
        raise RuntimeError(f'ERROR: {path} changed since it was opened; open it again')
    return grid.read(r0, r1, c0, c1)


def open_dem(path, chunks=2048):
    """
    Open a DEM file lazily as an xarray DataArray on (lat, lon), read through h5py block by block.

    The grid keeps the file it is read from as its `source` attribute, so utils_geoid.dem_datum() finds the
    vertical datum of the grid as it finds the datum of the file.

    Parameters
    ----------
    path : str
        NetCDF4 grid (.nc, .netcdf, .grd) or VRT of NetCDF4 tiles (.vrt).
    chunks : int, optional
        Dask chunk size on both axes. Default 2048.
    """
    import dask.array as da
    import xarray as xr
    grid = open_grid(path)
    ny, nx = grid.lat.size, grid.lon.size
    c = int(chunks)
    shape_chunks = (tuple(min(c, ny - i) for i in range(0, ny, c)), tuple(min(c, nx - i) for i in range(0, nx, c)))
    data = da.map_blocks(_read_block, grid.path, grid.stamp, dtype=np.float32, chunks=shape_chunks,
                         meta=np.empty((0, 0), dtype=np.float32))
    return xr.DataArray(data, coords={'lat': grid.lat, 'lon': grid.lon}, dims=('lat', 'lon'), name='z',
                        attrs={'source': grid.path})
