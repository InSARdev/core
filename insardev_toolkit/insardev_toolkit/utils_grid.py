# ----------------------------------------------------------------------------
# insardev_toolkit
#
# This file is part of the InSARdev project: https://github.com/AlexeyPechnikov/InSARdev
#
# Copyright (c) 2026, Alexey Pechnikov
#
# See the LICENSE file in the insardev_toolkit directory for license terms.
# ----------------------------------------------------------------------------
"""
The UTM output grid of the preprocessors' transforms for a WGS84 bbox: the automatic UTM zone, the projection, the grid
edges (bbox_grid_bounds, used by insardev_pygmtsar's transforms) and the lon/lat region that grid covers
(transform_region, used by the downloaders to crop what the transform processes).

Longitudes across 180 degrees (the antimeridian): every AOI has one canonical frame, -180..180, or 0..360 when the AOI
crosses +-180, so that its longitudes never wrap. Stacks cover less than 180 degrees of longitude, so one of the two frames
always holds an AOI. normalize_bbox and normalize_geometry convert any spelling of an AOI (-180..180, 0..360, a west edge
below -180; for a bbox the wrapped west > east, for a geometry a split at 180) into its canonical frame, once, at a
public entry; unwrap_lon moves longitudes into the frame of a reference longitude. An AOI with a pole inside, or wider
than 180 degrees, is refused (a geometry in -180..180 is taken as given, so one whose vertices jump across 180 is wide).
A scene footprint from a catalogue is read in the window, -180..180 or 0..360, in which it does not wrap
(footprint_window), so its vertices on both sides of 180 are one footprint across 180; the catalogue rows are unchanged.
"""
import numpy as np

# the margin of the DEM and the atmosphere model tiles around a scene, metres on the ground: a footprint is solved at one height, and high
# ground at the edge of the image lies height / tan(incidence angle) away from there
TILE_MARGIN = 10000.0


def unwrap_lon(lon, around):
    """
    Longitudes moved by whole turns (360 degrees) into the frame of a reference longitude: the value equal to lon modulo
    360 in [around - 180, around + 180), that is around + ((lon - around + 180) mod 360) - 180. A longitude already in that
    interval is returned unchanged, bit for bit.

    Parameters
    ----------
    lon : float or array-like
        Longitudes in degrees, in any frame.
    around : float or array-like
        The reference longitude in degrees, such as the centre of a bbox or of a grid.

    Returns
    -------
    float or numpy.ndarray
        The longitudes in [around - 180, around + 180): a float for scalar inputs, an array otherwise.

    Examples
    --------
    >>> unwrap_lon(-179.6, 180.0)
    180.4
    >>> unwrap_lon([179.6, -179.6], 0.0)
    """
    lon_arr = np.asarray(lon, dtype=np.float64)
    turns = np.floor((lon_arr - np.asarray(around, dtype=np.float64) + 180.0) / 360.0)
    # whole turns only: a longitude that needs none keeps its bits
    out = np.where(turns != 0, lon_arr - 360.0 * turns, lon_arr)
    return float(out) if out.ndim == 0 else out


def normalize_bbox(bbox):
    """
    A WGS84 bbox in its canonical frame: -180..180, or 0..360 when the bbox crosses +-180.

    Any spelling of one bbox gives the same tuple: (179.6, -17.0, 180.4, -16.5) (0..360), (-180.4, -17.0, -179.6, -16.5)
    (a west edge below -180) and the wrapped (179.6, -17.0, -179.6, -16.5) (west > east) all give
    (179.6, -17.0, 180.4, -16.5); (180.2, -17.0, 180.4, -16.5) and (-179.8, -17.0, -179.6, -16.5) give
    (-179.8, -17.0, -179.6, -16.5). The width is (east - west) mod 360. The edges are moved by whole turns only, so a
    bbox already in its frame is returned unchanged.

    A point or a line is an AOI of zero size and is accepted: west == east (modulo 360) is a zero width, never a full
    turn, and south == north a zero height; the frame rule applies to them as to any AOI, so a point at 180.2 or
    -179.8 gives (-179.8, lat, -179.8, lat).

    Parameters
    ----------
    bbox : tuple of float
        (west, south, east, north) in degrees.

    Returns
    -------
    tuple of float
        (west, south, east, north) with west <= east and south <= north: -180 <= west < 180 and east <= 180 in the
        frame -180..180, or 0 < west < 180 < east in the frame 0..360.

    Raises
    ------
    ValueError
        A value that is not finite, south > north, a pole inside (south <= -90 or north >= 90), or a width above 180
        degrees.

    Examples
    --------
    >>> normalize_bbox((179.6, -17.0, -179.6, -16.5))
    (179.6, -17.0, 180.4, -16.5)
    >>> normalize_bbox((180.2, -16.75, 180.2, -16.75))
    (-179.8, -16.75, -179.8, -16.75)
    """
    if len(bbox) != 4:
        raise ValueError(f'ERROR: a bbox is (west, south, east, north), got {bbox}')
    west, south, east, north = (float(v) for v in bbox)
    if not all(np.isfinite(v) for v in (west, south, east, north)):
        raise ValueError(f'ERROR: the bbox {tuple(bbox)} holds a value that is not finite')
    # south == north is a zero height (a point or an east-west line)
    if south > north:
        raise ValueError(f'ERROR: the bbox {tuple(bbox)} needs south <= north')
    if south <= -90.0 or north >= 90.0:
        raise ValueError(f'ERROR: the bbox {tuple(bbox)} holds a pole, which is not supported')
    # west == east (modulo 360) is a zero width (a point or a north-south line), never a full turn
    width = (east - west) % 360.0
    if width > 180.0:
        raise ValueError(f'ERROR: the bbox {tuple(bbox)} is {width:g} degrees wide, more than the 180 supported')
    # west into [-180, 180), east by whole turns to west + width
    west = unwrap_lon(west, 0.0)
    east = east + 360.0 * round((west + width - east) / 360.0)
    # the frame -180..180 holds the bbox when east <= 180; otherwise 0 < west < 180 < east, the frame 0..360
    return west, south, east, north


def widen_bbox(bbox, margin=TILE_MARGIN):
    """
    A WGS84 bbox widened on every side by a distance on the ground, in its canonical frame (normalize_bbox): the DEM tiles stored for
    the transforms and the atmosphere model tiles are those of the area widened by TILE_MARGIN.

    A degree of longitude is taken at the widened latitude farthest from the equator, where it is shortest, so the margin is
    at least the asked one everywhere. A side stops short of a pole, and the width at 180 degrees.

    Parameters
    ----------
    bbox : tuple of float
        (west, south, east, north) in degrees, in any spelling of normalize_bbox.
    margin : float, optional
        The distance in metres. Default TILE_MARGIN.

    Returns
    -------
    tuple of float
        (west, south, east, north) in degrees; a bbox widened across 180 is in the frame 0..360.

    Examples
    --------
    >>> [round(v, 3) for v in widen_bbox((10.0, 59.0, 11.0, 60.0))]
    [9.82, 58.91, 11.18, 60.09]
    >>> [round(v, 3) for v in widen_bbox((179.0, 0.0, 179.95, 1.0))]
    [178.91, -0.09, 180.04, 1.09]
    """
    west, south, east, north = normalize_bbox(bbox)
    # the shortest degree of latitude, at the equator, and of longitude there, metres
    dlat = margin / 110574.0
    pole = float(np.nextafter(90.0, 0.0))
    south, north = max(south - dlat, -pole), min(north + dlat, pole)
    dlon = margin / (111319.0 * np.cos(np.radians(max(abs(south), abs(north)))))
    # below 180 by more than the rounding of the edges
    dlon = float(min(dlon, max((180.0 - 1e-9 - (east - west)) / 2.0, 0.0)))
    return normalize_bbox((west - dlon, south, east + dlon, north))


def normalize_geometry(geometry):
    """
    A WGS84 geometry in its canonical frame (normalize_bbox): -180..180, or 0..360 when it crosses +-180.

    A geometry whose longitudes all lie in -180..180 is taken as given (GeoJSON, RFC 7946): no vertex is moved, and its
    width is the width of its bounds, so a polygon whose vertices jump across 180 (179.6 -> -179.6) is about 359 degrees
    wide and is refused, as is box(-100, ..., 100). An AOI across 180 is written in one of two ways:
    - continuous longitudes, any of them outside -180..180 (179.6..180.4, or -180.4..-179.6): read as written, no vertex
      is unwrapped; the width is east - west of all vertices of all parts and rows, so box(0, ..., 181) and
      box(150, ..., 340) are refused, and box(0, ..., 360) is 360 degrees wide, never a line;
    - a multi-geometry (or the rows of a GeoSeries or GeoDataFrame) split at 180: when its parts touch both +180 and
      -180, every part west of 0 (its east edge at most 0) is moved by +360, so that the parts join across 180.
    The whole is then moved by whole turns so that its bounds are normalize_bbox(bounds), which also gives the other
    refusals. A geometry already in its frame is returned as it is. A point or a line (zero width or height) is
    accepted and moved into its frame like any geometry.

    Parameters
    ----------
    geometry : shapely geometry, geopandas.GeoSeries or geopandas.GeoDataFrame
        Longitude/latitude coordinates in degrees: in -180..180 as given, a split at 180, or continuous longitudes.

    Returns
    -------
    shapely geometry, geopandas.GeoSeries or geopandas.GeoDataFrame
        The same type, in the canonical frame.

    Raises
    ------
    ValueError
        A width above 180 degrees (a polygon in -180..180 whose vertices jump across 180 among them, with the hint to
        split it at 180 or to give continuous longitudes; a split at 180 still wider than 180 when joined, without that
        hint; a geometry in continuous longitudes whose vertices span more than 180), and as normalize_bbox for the
        bounds: an empty geometry or a pole inside.

    Examples
    --------
    >>> from shapely.geometry import MultiPolygon, box
    >>> normalize_geometry(box(179.6, -17.0, 180.4, -16.5))
    >>> normalize_geometry(MultiPolygon([box(179.6, -17.0, 180.0, -16.5), box(-180.0, -17.0, -179.6, -16.5)]))
    """
    import geopandas as gpd
    from shapely import affinity

    def shifted(geom, turns):
        """The geometry moved east by whole turns, itself for none.

        >>> shifted(geom, 1)
        """
        return geom if turns == 0 else affinity.translate(geom, xoff=360.0 * turns)

    def leaves(geom):
        """The single parts of a geometry, at any depth of multi-geometries and collections.

        >>> list(leaves(multipolygon))
        """
        if geom is None or geom.is_empty:
            return
        if hasattr(geom, 'geoms'):
            for part in geom.geoms:
                yield from leaves(part)
        else:
            yield geom

    def joined(geom):
        """A geometry split at 180 with its parts west of 0 (east edge at most 0) moved by +360.

        >>> joined(multipolygon)
        """
        if geom is None or geom.is_empty:
            return geom
        if hasattr(geom, 'geoms'):
            parts = list(geom.geoms)
            moved = [joined(p) for p in parts]
            return geom if all(a is b for a, b in zip(parts, moved)) else type(geom)(moved)
        return shifted(geom, 1) if geom.bounds[2] <= 0.0 else geom

    def bounds_of(rows):
        """(west, south, east, north) of the non-empty rows; NaN when there is none.

        >>> bounds_of([polygon])
        """
        b = np.asarray([g.bounds for g in rows if g is not None and not g.is_empty], dtype=np.float64).reshape(-1, 4)
        if not b.shape[0]:
            return (np.nan,) * 4
        return float(b[:, 0].min()), float(b[:, 1].min()), float(b[:, 2].max()), float(b[:, 3].max())

    frame = isinstance(geometry, (gpd.GeoSeries, gpd.GeoDataFrame))
    series = geometry.geometry if frame else None
    rows = list(series) if frame else [geometry]
    west, _, east, _ = bounds_of(rows)
    as_given = bool(west >= -180.0 and east <= 180.0)
    split = False
    if as_given:
        # longitudes in -180..180 as given (RFC 7946): only a split at 180 (parts touching +180 and -180) is joined
        parts = [p for g in rows for p in leaves(g)]
        ends = [i for i, p in enumerate(parts) if p.bounds[2] == 180.0]
        starts = [i for i, p in enumerate(parts) if p.bounds[0] == -180.0]
        if ends and starts:
            rows = [joined(g) for g in rows]
            # split at 180: one part ends on +180 and another starts on -180
            split = any(i != j for i in ends for j in starts)
    # continuous longitudes (any vertex outside -180..180) are read as written: no vertex is unwrapped
    bounds = bounds_of(rows)
    width = bounds[2] - bounds[0]
    if width > 180.0:
        if not as_given:
            hint = '; continuous longitudes are read as written'
        elif split:
            # an input already split at 180, still wide when joined, gets no hint to split it
            hint = ''
        else:
            hint = ('; an AOI across 180 degrees: split it at 180 into a MultiPolygon, or give continuous longitudes such as '
                    '179.6..180.4')
        raise ValueError(f'ERROR: the geometry is {width:g} degrees wide, more than the 180 supported{hint}')
    west, _, _, _ = normalize_bbox(tuple(bounds))
    turns = round((west - float(bounds[0])) / 360.0)
    if not frame:
        return shifted(rows[0], turns)
    rows = [g if g is None or g.is_empty else shifted(g, turns) for g in rows]
    if all(a is b for a, b in zip(series, rows)):
        # nothing moved: the input itself
        return geometry
    out = geometry.copy()
    if isinstance(out, gpd.GeoDataFrame):
        out[out.geometry.name] = gpd.GeoSeries(rows, index=out.index, crs=series.crs)
    else:
        out = gpd.GeoSeries(rows, index=out.index, crs=series.crs, name=series.name)
    return out


def footprint_window(geometry):
    """
    A scene footprint in the window, -180..180 or 0..360, in which it does not wrap: at most 180 degrees wide (east - west
    of its vertices) as given, it is returned unchanged; otherwise its vertices are moved into 0..360 (lon % 360, -180
    becoming 180). A catalogue footprint across 180, its vertices on both sides of 180, is so read as one footprint across
    180, while the catalogue row is never changed; a user AOI keeps normalize_geometry's rule and never comes here.
    A set of footprints (a GeoSeries, a GeoDataFrame or a list of geometries, such as the footprints of one scan) is read
    in ONE window: the width is east - west of all vertices of all rows as given; at most 180 degrees, the set is returned
    unchanged (the same object); otherwise every vertex of every row is moved into 0..360, so that rows west of 180, rows
    across it and rows wholly east of it (-179.x) are one set across 180. Empty and missing rows are kept as they are.

    Parameters
    ----------
    geometry : shapely geometry, geopandas.GeoSeries, geopandas.GeoDataFrame or list of shapely geometries
        A scene footprint, or a set of footprints, in longitude and latitude (degrees).

    Returns
    -------
    shapely geometry, geopandas.GeoSeries, geopandas.GeoDataFrame or list
        The input itself, or the same type (index, CRS and other columns kept) with its longitudes in 0..360.

    Raises
    ------
    ValueError
        A footprint (or a set) wider than 180 degrees in both windows, or one whose vertices all lie on +-180 (or on 0
        and 360): wider than 180 as given and of zero width in 0..360, it spans every longitude.

    Examples
    --------
    >>> from shapely.geometry import Polygon
    >>> footprint_window(Polygon([(179.6, -17.0), (-179.6, -17.0), (-179.6, -16.5), (179.6, -16.5)])).bounds
    (179.6, -17.0, 180.4, -16.5)
    """
    import geopandas as gpd
    import shapely

    frame = isinstance(geometry, (gpd.GeoSeries, gpd.GeoDataFrame))
    # a set of footprints is read in one window; a single footprint is the set of one
    many = frame or isinstance(geometry, list)
    rows = (list(geometry.geometry) if frame else list(geometry)) if many else [geometry]

    def extent(geoms):
        """(west, east) of all vertices of the non-empty rows of a set, of the single footprint as it is (NaN when empty).

        >>> extent([polygon])
        """
        b = [g.bounds for g in geoms if g is not None and not g.is_empty] if many else [geoms[0].bounds]
        return (min(v[0] for v in b), max(v[2] for v in b)) if b else (np.nan, np.nan)

    west, east = extent(rows)
    # an empty footprint or set (NaN bounds) is returned as it is: normalize_geometry refuses it
    if not east - west > 180.0:
        return geometry

    def window360(coords):
        """The (N, 2) or (N, 3) coordinates with their longitudes moved into 0..360 (lon % 360).

        >>> window360(np.array([[179.6, -17.0], [-179.6, -17.0]]))
        """
        coords = coords.copy()
        coords[:, 0] = np.mod(coords[:, 0], 360.0)
        return coords
    moved = [g if g is None or g.is_empty else shapely.transform(g, window360, include_z=g.has_z) for g in rows]
    west360, east360 = extent(moved)
    if east360 - west360 == 0.0:
        # vertices all on +-180 (or on 0 and 360) collapse to one meridian in 0..360: the footprint spans every longitude
        raise ValueError(f'ERROR: the geometry is {east - west:g} degrees wide, more than the 180 supported; a scene footprint '
                         f'with its vertices all on 180 and -180 (or on 0 and 360) spans every longitude')
    if east360 - west360 > 180.0:
        width = min(east - west, east360 - west360)
        raise ValueError(f'ERROR: the geometry is {width:g} degrees wide, more than the 180 supported; a scene footprint is '
                         f'read in -180..180 or in 0..360, and it is wider than 180 in both')
    if not many:
        return moved[0]
    if not frame:
        return moved
    series = geometry.geometry
    if isinstance(geometry, gpd.GeoSeries):
        return gpd.GeoSeries(moved, index=series.index, crs=series.crs, name=series.name)
    out = geometry.copy()
    out[series.name] = gpd.GeoSeries(moved, index=series.index, crs=series.crs)
    return out


def get_utm_epsg(lat, lon):
    """
    The UTM EPSG code of a point: 326zz north of the equator (lat >= 0), 327zz south. The longitude is normalized to
    [-180, 180) first, so any spelling gives the same zone: 180 and -180 are zone 1, 179.999 is zone 60.

    Examples
    --------
    >>> get_utm_epsg(-16.75, 180.0)
    32701
    """
    # (lon + 180) mod 360 is the longitude normalized to [-180, 180), plus 180
    zone_num = int(((lon + 180) % 360) // 6) + 1
    return 32600 + zone_num if lat >= 0 else 32700 + zone_num



def check_epsg(epsg):
    """Raise when the CRS of an output grid is geographic: the steps of a grid are metres. None and 'auto' (a UTM zone) pass.

    Examples
    --------
    >>> check_epsg(32638)
    """
    from pyproj import CRS
    if epsg is None or epsg == 'auto':
        return
    if CRS.from_user_input(epsg).is_geographic:
        raise ValueError(f"ERROR: epsg={epsg} is a geographic CRS (degrees), the output grid needs a projected one in metres. "
                         f"Use epsg='auto' (default, a UTM zone) or the code of a projected CRS.")


def proj(ys, xs, to_epsg, from_epsg):
    """Project coordinates between EPSG codes.

    Longitudes are taken in any frame (PROJ is periodic: 180.4 and -179.6 project to the same point). Longitudes
    projected to EPSG:4326 come out in -180..180: a caller whose AOI is in the frame 0..360 moves them into it with
    unwrap_lon.

    Parameters
    ----------
    ys : array-like
        Y coordinates (latitude for EPSG:4326)
    xs : array-like
        X coordinates (longitude for EPSG:4326)
    to_epsg : int
        Target EPSG code
    from_epsg : int
        Source EPSG code

    Returns
    -------
    tuple
        (ys_new, xs_new) in target CRS
    """
    from pyproj import CRS, Transformer
    from_crs = CRS.from_epsg(from_epsg)
    to_crs = CRS.from_epsg(to_epsg)
    transformer = Transformer.from_crs(from_crs, to_crs, always_xy=True)
    xs_new, ys_new = transformer.transform(xs, ys)
    del transformer, from_crs, to_crs
    return ys_new, xs_new


# the points projected on each edge of a bbox (bbox_grid_bounds): the extreme of a curved edge between two of them
# is missed by at most 0.06 mm for a bbox up to 1 degree wide and 2.7 mm up to 6 degrees (UTM, measured)
BBOX_EDGE_POINTS = 1025


def bbox_grid_bounds(bbox, epsg, dy, dx):
    """The grid edges (y_min, y_max, x_min, x_max) in EPSG epsg that cover a WGS84 bbox [lon_min, lat_min, lon_max,
    lat_max]: its projected extent, snapped outward to multiples of the spacing (dy, dx). The four EDGES are projected
    (BBOX_EDGE_POINTS points each), not two corners: a lon/lat rectangle is not a rectangle in the output CRS, and its
    extreme x/y can lie at any corner or inside a curved edge (a parallel across a UTM central meridian). The S1 and
    NISAR transforms crop their grid to these edges.

    The bbox is a normalized one (normalize_bbox: west < east, continuous across 180 degrees, as (179.6, -17.0, 180.4,
    -16.5)); PROJ projects its edges across 180 continuously. A wrapped bbox (west > east) would be read the long way
    round."""
    t = np.linspace(0.0, 1.0, BBOX_EDGE_POINTS)
    lon = np.r_[bbox[0] + (bbox[2] - bbox[0]) * t, np.full(t.size, bbox[2]),
                bbox[2] - (bbox[2] - bbox[0]) * t, np.full(t.size, bbox[0])]
    lat = np.r_[np.full(t.size, bbox[1]), bbox[1] + (bbox[3] - bbox[1]) * t,
                np.full(t.size, bbox[3]), bbox[3] - (bbox[3] - bbox[1]) * t]
    ys, xs = proj(lat, lon, from_epsg=4326, to_epsg=epsg)
    return (float(dy * np.floor(np.min(ys) / dy)), float(dy * np.ceil(np.max(ys) / dy)),
            float(dx * np.floor(np.min(xs) / dx)), float(dx * np.ceil(np.max(xs) / dx)))


def transform_region(bbox, epsgs, margin=100.0):
    """
    The lon/lat envelope of the output grid a transform makes for a WGS84 bbox, in every given UTM zone.

    The bbox is taken in any spelling and normalized first (normalize_bbox), and the region is returned in the bbox's
    canonical frame: the projected longitudes are unwrapped about the bbox centre (unwrap_lon), so a bbox across 180
    degrees gives a region across 180 in the frame 0..360, never the whole globe.

    For each EPSG code the grid rectangle is bbox_grid_bounds(bbox, epsg, 1.0, 1.0), the bbox's projected extent
    snapped outward to whole metres, expanded by `margin` metres on every side. A transform with the spacing d snaps
    the same extent outward to multiples of d, which moves each edge less than d beyond the 1 m edge: the default
    100 m covers that snapping for any spacing up to 100 m. The four edges of each rectangle are sampled at
    BBOX_EDGE_POINTS points each and projected to EPSG:4326 (a UTM rectangle is not a lon/lat rectangle); the
    envelope is the minimum and maximum of all of them.

    Parameters
    ----------
    bbox : tuple of float
        (west, south, east, north) in WGS84 degrees, in any spelling (normalize_bbox).
    epsgs : iterable of int
        The EPSG codes of the grids (such as the UTM zones get_utm_epsg gives); at least one.
    margin : float, optional
        Metres added on every side of each grid rectangle. Default 100.

    Returns
    -------
    tuple of float
        (west, south, east, north) in WGS84 degrees, holding every grid rectangle, in the bbox's canonical frame.

    Raises
    ------
    ValueError
        If no EPSG code is given, or the bbox is refused by normalize_bbox.

    Examples
    --------
    >>> transform_region((-72.40, -40.65, -72.00, -40.30), {32718, 32719})
    """
    epsgs = sorted({int(epsg) for epsg in epsgs})
    if not epsgs:
        raise ValueError('transform_region needs at least one EPSG code')
    bbox = normalize_bbox(bbox)
    centre = 0.5 * (bbox[0] + bbox[2])
    t = np.linspace(0.0, 1.0, BBOX_EDGE_POINTS)
    lons, lats = [], []
    for epsg in epsgs:
        y_min, y_max, x_min, x_max = bbox_grid_bounds(bbox, epsg, 1.0, 1.0)
        y_min, y_max, x_min, x_max = y_min - margin, y_max + margin, x_min - margin, x_max + margin
        xs = np.r_[x_min + (x_max - x_min) * t, np.full(t.size, x_max),
                   x_max - (x_max - x_min) * t, np.full(t.size, x_min)]
        ys = np.r_[np.full(t.size, y_min), y_min + (y_max - y_min) * t,
                   np.full(t.size, y_max), y_max - (y_max - y_min) * t]
        lat, lon = proj(ys, xs, to_epsg=4326, from_epsg=epsg)
        # PROJ returns -180..180: the edges into the bbox's frame
        lons.append(np.asarray(unwrap_lon(np.asarray(lon), centre)))
        lats.append(np.asarray(lat))
    lon, lat = np.concatenate(lons), np.concatenate(lats)
    return float(lon.min()), float(lat.min()), float(lon.max()), float(lat.max())
