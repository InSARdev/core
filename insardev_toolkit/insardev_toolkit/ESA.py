# ----------------------------------------------------------------------------
# insardev_toolkit
#
# This file is part of the InSARdev project: https://github.com/AlexeyPechnikov/InSARdev
#
# Copyright (c) 2025, Alexey Pechnikov
#
# See the LICENSE file in the insardev_toolkit directory for license terms.
# ----------------------------------------------------------------------------
"""
ESA: search and cropped download of Envisat ASAR and ERS-1 / ERS-2 Image Mode SLC products (ASA_IMS_1P, SAR_IMS_1P) from ESA's
(A)SAR Online Dissemination service, with the precise orbit embedded (utils_envisat, utils_esa_orbit).

Facts for a future switch of source or reader:

The scene index: ESA.search and ESA.download read the static scene index of the orbit
repository (https://ersorbits.insar.dev/, <MISSION>/scenes/; its README, section "Scene index"), built from ESA's catalogue and the
precise orbits: every archive record that the orbits place, with its code and its footprint over the lines of its delivered
product. They send no catalogue query and run no orbit model or naming: the catalogue's filter, the naming and the footprints
are the index build's (ERSorbits build_scenes.py); ESA.search only chooses among the overlapping scenes of one orbit (_choose).
ESA.download takes the codes of the search's rows as given, a code's row from its
band file, and a productId's row from the band files of its orbit's track (the naming rule's track count and constant, _GRIDS).

The two kinds of catalogue records (SO-Cat):
- ARCHIVE records: ESA's catalogue of its archive, one record per 15 s scene of every acquisition, complete. ESA.search lists
  them and ESA.download requests them by their productId: ESA processes an archive record's scene on request with its current
  processor and serves it, so every scene of an AOI is available, all of one processor version. This is the route ESA's OTF user
  manual v2.5 (2025-10-02) gives: "L1 products generated on-the-fly are provided as fixed standard scenes in Envisat format,
  processed from Level 0 on user request by the system", chosen by mission phase, year, relative orbit and frame.
- DELIVERY records: the copies ESA delivered on request (created in 2025: the 18 s scenes, the short scenes inside them and the
  REOD records), partial (only the scenes someone requested) and duplicating archive scenes. They are never listed.

The selection by archive spans: ESA delivers L1 as fixed standard scenes processed on request, with "an overlap between
scenes ... added" (ESA OTF user manual v2.5): the delivered 18 s scene of an archive record is its 15 s span, 1.5 s before and
2.5 s after (an ERS extra record is served as kind A [b - 0.998, b + 16.997] or kind B [b - 1.498, e + 0.996] around its
acquisition b..e). The catalogue selection of the library before the scene index (ESA.search and ESA.download until
2026-11-27) selected the scenes that reach the AOI by their archive spans alone (the catalogue span of a regular record, the
acquisition of an extra record), never by the delivered overlap: the same slots served the AOI on every date, and no neighbour
was listed for the overlap only. The archive spans tile the track except at data-take changes and missing records: on 323 of
5,840 cached dates the listed spans left 0.02-3.58 s of the AOI's time window, which the
delivered overlap of the listed scenes covered. At the end of a data take ESA's delivered scene ends with the acquisition
(measured: 0.023 s before the catalogue end, orbit 40149), so there no scene holds the missing part. The scene index's footprints
reproduce ESA's delivered lines (2026-12-08, 863 product headers: the sensing window [begin - 1.5 s, end + 2.5 s] inside a data
take, about begin - 0.9 s and end + 1.0 to 1.4 s at its ends, less a focusing margin of about 0.3 s per end; ERSorbits README
"Footprints"), and ESA.search lists per orbit only the scenes that add a part of the AOI to the ones listed before them, the
regular scenes first (_choose): on the notebooks' four searches one scene per date (the rebuilt index, 2026-12-09: Campi Flegrei
ERS ascending 46 and descending 53, Yazd Envisat ascending 17 and descending 23). The crop of a scene keeps every line of its
delivered scene that holds the AOI, the overlap included.

Sources and access (measured 2026-11-23):
- ESA's (A)SAR service (esar-ds.eo.esa.int): the SO-Cat catalogue is public, with no login (the scene index's build reads it;
  the library does not); the products are served by their archive record IDs (the 15 s records ESA.search lists) to an ESA EO
  Sign In account (SAML sign-in). The first request of a
  product not yet processed answers HTTP 202 with Retry-After while ESA processes it on request (1.7-17 min; the ERS extra
  records 2-3 min), then 206 to Range requests. ESA drops kept-alive connections: every request sends Connection: close.
  The OTF user manual v2.5 limits a standard account to 20 L1 scenes per day and
  collection; no counter is shown, and whether Range reads or 202 polls count is not established.
- Without an account ESA.download reads the products through the cache proxy esar-cache-esa.insar.dev (_ESA_CACHE_PROXY),
  which signs in to ESA with its own account: one block per request, <proxy>/<collection>/<productId>/<offset>/<length>.bin,
  answered 200 with the bytes and ESA's Content-Range in X-Upstream-Range, 202 with Retry-After while ESA processes the
  product, 502 with ESA's own HTTP 500 for a product ESA cannot serve ("ERROR The requested product ..."; ESA's notices name
  such products as not processable from their raw data and withdraw them), 429 at its daily limit. Through it the headers
  of 437 Envisat and 445 ERS products were read (1,033 and 1,337
  requests, 2026-11-25..26) with no refusal; their 202 waits had medians of 3-10 min. With ESA(username, password) the downloads sign in to ESA
  directly, as before the proxy.
- ESA may stop accepting a session during a transfer: it then redirects the product request to its sign-in, whose HTML page
  requests returns as HTTP 200. A download signs in again and goes on from the bytes already read (_ranged).
- ESA processes every product requested: ESA.download first reads the scene's precise orbit (ersorbits.insar.dev, no ESA
  request) and skips, with no request, a scene whose orbit is refused or whose footprint in the scene index misses the bbox
  (_precheck). ESA.search itself reads no orbit: it reads the scene index of the same repository, whose footprints the orbits
  gave.
- No ESA module reads ~/.netrc: the orbit and scene index reads and the downloads go through sessions that never look it up
  (HTTP._NetrcFreeSession); the account of the direct downloads is the one given to ESA(username, password), and the
  proxy route sends none.
- CDSE lists ASA_IMS_1P only offline (Online false, no size, no S3 path) and no ERS SLC.
- ASF took ERS-1 and ERS-2 out of its search and download tools on 2026-10-01; its files still answer a direct URL with an
  Earthdata login, but nothing lists them.
- Level 0 (ASA_IM__0P, SAR_IM__0P) is listed by SO-Cat but answers 403 NOT_AUTHORIZED: restricted data, granted only to
  projects ESA approves; it is not supported.

Processor versions (2026-11-23):
- An archive record ID serves ESA's on-request product of the scene, processed with ASAR/7.00 (every archive record request
  measured), under its delivered 18 s name. The 18 s name of a delivery record
  requested directly serves the 2023 version (ASAR/6.03 for Envisat, ASAR/6.05 for ERS).
- The two versions of one scene (Envisat 2008-01-16, lines 14336-16383): equal record headers, 11.75 % of the samples differ, by
  at most 15 counts (RMS amplitude 104.7), coherence 0.999994, phase 0.0012 deg.
- ESA.search lists and ESA.download requests the archive record IDs only: one processor version per stack while ESA serves
  them so. The delivery records' 18 s names are not supported and no test uses them. The library does not compare versions;
  the MPH SOFTWARE_VER and PROC_TIME of each stored file name its processor.
"""
from .HTTP import _NetrcFreeSession
import re

# the scene index of ESA.search and ESA.download: the folder <MISSION>/scenes/ of the orbit repository (utils_esa_orbit.BASE_URL,
# https://ersorbits.insar.dev/; its README, section "Scene index"), 5 x 5 degree tile files and track band files of 180 frames.
# The largest file read, in bytes (the committed index of 2026-11-27: tiles at most 136,811 bytes, band files at most
# 1,696,402), and the attempts of each read, the first included, and the seconds between them (as the catalogue queries had)
_INDEX_LIMIT = 16 * 1024 * 1024
_INDEX_RETRIES = 30
_INDEX_WAIT = 3.0
# the index files read in this process: path -> bytes, or None for a file not served (HTTP 404, an empty tile)
_INDEX_CACHE = {}
# the band files of a track: 180 x (frame // 180) for the frames 0..7199 of an orbit (README "Layout and file formats"); a
# scene moved across the ascending node (README "Names") lies in the last band of the previous orbit's track or the first band
# of the next orbit's track
_BANDS = tuple(range(0, 7200, 180))

# the products of the ESA (A)SAR Online Dissemination service (collection, productId, extension) and its EO Sign In pages
_OADS_URL = 'https://esar-ds.eo.esa.int/oads/data/{}/{}{}'
_OADS_LOGIN = 'https://esar-ds.eo.esa.int/oads/access/login'
_OADS_ACCESS = 'https://esar-ds.eo.esa.int/oads/access/'
# the host of the EO Sign In account form: ESA redirects a request there when it does not accept the session
_IDP_HOST = 'eoiam-idp.eo.esa.int'
# the cache proxy of the same products for the downloads without an account (it signs in to ESA with its own): GET
# <proxy>/<collection>/<productId>/<offset>/<length>.bin, a length of at most 128 MB (the reads of _fetch_scene are at most
# _BLOCK_BYTES, 64 MiB); 200 with the bytes and ESA's Content-Range in X-Upstream-Range, 202 with Retry-After passed through,
# 502 with X-Upstream-Status 500 and ESA's text for a product ESA cannot serve, 429 at its daily limit
_ESA_CACHE_PROXY = 'https://esar-cache-esa.insar.dev'
# ESA's limit for a standard account: 20 L1 products per day and collection (ESA OTF manual v2.5; no counter is shown)
_QUOTA = 20
# The largest block of MDS1 line records read and written at once (64 MiB), as the ALOS-2 and NISAR downloaders do
# (ASF._ALOS2_BLOCK_BYTES, _NISAR_BLOCK_BYTES): one Range request per block of whole records, resumed within the block after
# a drop, then one write of the block, so a scene's download holds one block in memory; a write per network read (64 kB) is
# slow on Google Colab's disks
_BLOCK_BYTES = 64 * 1024 * 1024
# the first request of a product reads this many bytes: its header through MDS1 (24,854-25,896 bytes in every product
# measured); a longer header is read again whole
_HEAD_BYTES = 65536
# the longest wait for a product that ESA processes on the request (HTTP 202 with Retry-After), seconds per scene: the
# processing took 1.7-17 min for the regular scenes and 2-3 min for the ERS extra records
_PROCESSING_WAIT = 1800
# the wait when a 202 answer carries no Retry-After, seconds
_RETRY_AFTER = 60
# the shortest wait between two requests of a product that ESA processes (HTTP 202), whatever its Retry-After asks, seconds:
# ESA asked for 180 s (Retry-After, measured 2026-11) and processes a product in 1.7-17 min, so asking sooner gains nothing;
# at most _PROCESSING_WAIT / _RETRY_MIN = 60 requests of a scene within its wait
_RETRY_MIN = 30
# the parallel scene downloads for n_jobs=None. Measured 2026-11-23 (15 MB Range reads of three processed products):
# one connection alone 0.22 MB/s, three at once 0.20, 0.20 and 1.19 MB/s each, so the rate per connection does not drop
# with three (the full products of the same day: 0.44-0.54 MB/s, one at a time); more were not measured.
_JOBS = 3
# the scenes whose headers are asked at once, ahead of their transfers (_headers_ahead): ESA processes a product on its first
# request and the products asked at the same time in parallel, so the next scenes are ready when a transfer ends
_AHEAD = 8
# ESA's sensing window of a product inside a data take, seconds from the row's begin and from its end: [begin - 1.5 s, end +
# 2.5 s] (ERSorbits README "Footprints"), the span of the precise orbit read before the product is requested (_precheck), for
# every kind of row
_WINDOW = (-1.5, 2.5)
# the longest span of a row of the scene index, seconds (README "The catalogue": records longer than 15.1 s are left out): the end
# of a scene given without its row's end (_precheck)
_SPAN_MAX = 15.1
# the heights of the AOI in the checks before a request, as the crop takes them (utils_envisat.aoi_window), metres
_HEIGHTS = (-500.0, 9000.0)
# the smallest crop of a bbox, in lines and in range samples: a smaller block is practically an empty crop, a header only, and
# cannot be processed. ESA.search keeps no minimum
_MIN_CROP_PIXELS = 512
# the narrowest part of the AOI, metres, that a scene must add to the scenes of its orbit listed before it to be listed
# (_choose): the accuracy of the index footprints (ERSorbits README "Footprints": the stored outline lies within
# 500 m of the predicted one), below which an added strip is the outlines' own error
_ADD_WIDTH = 500.0
# the largest PRF (Hz) of each satellite and swath, for the bbox's own extent in lines before a request (_precheck): the
# largest PRF gives the most lines, so a bbox is refused only when it is too small on every scene of its swath. Envisat: the
# largest over the two phases (2 and 3) of the 437 headers decoded (phase 3 holds
# the largest of every swath); ERS: the largest of the 408 ERS headers
# (90 ERS-1, 318 ERS-2), rounded up to 1 mHz (ERS-1 1694.9176, ERS-2
# 1679.9023 Hz measured)
_PRF_MAX = {'ENVISAT': {'IS1': 1746.153, 'IS2': 1686.067, 'IS3': 2149.472, 'IS4': 1729.175, 'IS5': 2128.511, 'IS6': 1741.719,
                        'IS7': 2116.316},
            'ERS-1': {'IS2': 1694.918}, 'ERS-2': {'IS2': 1679.903}}
# the range sampling rate (Hz) of each satellite: the MAIN PROCESSING PARAMS range_sampling_rate of the stored test inputs
# (utils_envisat.read_header; raw/esa_envisat_wells: 4 Envisat IS2 products of 2007-2008, raw/esa_ers_wells: 1 ERS-1 and 3 ERS-2
# products of 1995-2002, each value the same in every product)
_RANGE_RATE = {'ENVISAT': 19207680.0, 'ERS-1': 18962468.0, 'ERS-2': 18962468.0}
# the slowest product transfer accepted (HTTP.iter_body), bytes per second over 60 s: a slower one is read again from where
# it stopped. ESA served 22-45 KB/s per connection for minutes on 2026-11-23 (a 50 KB/s floor cut one transfer 7
# times, each new connection as slow), so the floor only catches a stalled connection
_MIN_RATE = '10KB'

# platform names of ESA.search, and the satellites each one means
_PLATFORMS = {'ENVISAT': ('ENVISAT',), 'ERS-1': ('ERS-1',), 'ERS-2': ('ERS-2',), 'ERS': ('ERS-1', 'ERS-2')}
# code prefix and file extension per satellite, and the satellite of a code prefix
_PREFIX = {'ENVISAT': 'ENV', 'ERS-1': 'ER1', 'ERS-2': 'ER2'}
_EXTENSION = {'ENV': '.N1', 'ER1': '.E1', 'ER2': '.E2'}
_SATELLITE = {prefix: satellite for satellite, prefix in _PREFIX.items()}
_SWATHS = ('IS1', 'IS2', 'IS3', 'IS4', 'IS5', 'IS6', 'IS7')
_POLARIZATIONS = ('HH', 'HV', 'VH', 'VV')

# the mission phases per (satellite, missionPhase): the track count N and the track constant c of rule U (ERSorbits README
# "Names", PHASES of its build_scenes.py: the track of an orbit is (orbit - c - 1) mod N + 1), and whether it is a 35-day grid (a
# 3-digit track field in the code; the other phases carry the phase letter before a 4-digit track). ERS-1 phases R, E and F
# (the roll-tilt campaign of 1992-04 and the 168-day phases) and ERS-2 phase X (the transition of 2011-02), without repeat
# passes, are not in the scene index (README "The catalogue", SKIP of build_scenes.py): no N and c
_GRIDS = {
    ('ENVISAT', '2'): (501, 54, True), ('ENVISAT', '3'): (431, 18, False),
    ('ERS-1', 'R'): (None, None, True), ('ERS-1', 'C'): (501, 145, True), ('ERS-1', 'G'): (501, 489, True),
    ('ERS-1', 'A'): (43, 11, False), ('ERS-1', 'B'): (43, 11, False), ('ERS-1', 'D'): (43, 42, False),
    ('ERS-1', 'E'): (None, None, False), ('ERS-1', 'F'): (None, None, False),
    ('ERS-2', 'A'): (501, 355, True), ('ERS-2', 'B'): (43, 30, False), ('ERS-2', 'X'): (None, None, False),
}
# the first date of ERS-1's 35-day phase C, YYYYMMDD: an ERS-1 code with a 3-digit track field dated earlier is of phase R, the
# roll-tilt campaign (its 3-digit track field is that of the 35-day grids; the 3-day phases A and B before it carry their
# letter). Measured: the earliest such code of the committed scene index (ERSorbits b681618a7, ERS1/scenes/tracks/<3 digits>/)
# is of 1992-04-14; the catalogue's phase R records lie on 1992-04-02..13 and its phase C ones from 1992-04-14 on (the dump of 2026-11-25)
_ERS1_PHASE_C = '19920414'

_ID = re.compile(r'^(?P<collection>ASA_IMS_1P|SAR_IMS_1P)(?P<centre>N[A-Z0-9]{3}|REOD)(?P<date>\d{8})_(?P<time>\d{6})_'
                 r'(?P<duration>\d{8})(?P<phase>[0-9A-Z])(?P<cycle>\d{3})_(?P<track>\d{5})_(?P<orbit>\d{5})_(?P<counter>\d{4})$')
_CODE = re.compile(r'^(?P<prefix>ENV|ER1|ER2)_(?P<track>\d{3}|[0-9A-Z]\d{4})_(?P<frame>\d{4})_(?P<swath>IS[1-7])_'
                   r'(?P<date>\d{8})_(?P<polarization>HH|HV|VH|VV)$')


def _names(value, allowed, what):
    """
    The names of a search argument: None for all, one name, a comma-separated string or a list, upper case.

    Parameters
    ----------
    value : str, list or None
        The argument.
    allowed : iterable of str
        The accepted names.
    what : str
        The argument's name for the error message.

    Returns
    -------
    list of str or None
        The names, None for None.

    Raises
    ------
    ValueError
        For a name not in allowed, or a value that is neither a string nor a list (a number, say).

    Examples
    --------
    >>> _names('is2, IS6', ('IS2', 'IS6'), 'swath')
    ['IS2', 'IS6']
    """
    if value is None:
        return None
    if not isinstance(value, (str, list, tuple, set)):
        raise ValueError(f'Unknown {what} {value!r}: use {", ".join(allowed)}.')
    items = value.split(',') if isinstance(value, str) else list(value)
    names = [str(item).strip().upper() for item in items if str(item).strip()]
    unknown = [name for name in names if name not in allowed]
    if unknown or not names:
        raise ValueError(f'Unknown {what} {unknown or value!r}: use {", ".join(allowed)}.')
    return names


def _epoch(text):
    """
    Seconds since 1970 (UTC) of a catalogue time such as '2008-01-16T20:47:12.123Z'.

    Parameters
    ----------
    text : str
        ISO time, with or without 'Z'.

    Returns
    -------
    float

    Examples
    --------
    >>> _epoch('1970-01-01T00:00:01.500Z')
    1.5
    """
    from datetime import datetime, timezone
    value = datetime.fromisoformat(text.replace('Z', '+00:00'))
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.timestamp()


def _index_get(session, path):
    """
    One file of the scene index by HTTPS GET from the orbit repository (utils_esa_orbit.BASE_URL, https://ersorbits.insar.dev/),
    with the toolkit's retries and timeouts (utils_esa_orbit._fetch: _INDEX_RETRIES attempts _INDEX_WAIT seconds apart, a
    failure that a retry cannot change at once; read at most _INDEX_LIMIT bytes).

    Parameters
    ----------
    session : requests.Session
        The session (ESA.search opens a HTTP._NetrcFreeSession, which never reads ~/.netrc).
    path : str
        The file, relative to the repository root, such as 'ENVISAT/scenes/tiles/N40E010.csv'.

    Returns
    -------
    bytes or None
        The body; None for a file the repository does not serve (HTTP 404 or 410): a tile without scenes.

    Raises
    ------
    Exception
        The last failure of the read (HTTP.final, HTTP.attempts).

    Examples
    --------
    >>> _index_get(_NetrcFreeSession(), 'ENVISAT/scenes/tiles/N40E010.csv')[:12]
    b'track,frame,'
    """
    from . import HTTP
    from .utils_esa_orbit import BASE_URL, _fetch
    try:
        return _fetch(session, BASE_URL + path, _INDEX_LIMIT, retries=_INDEX_RETRIES, wait=_INDEX_WAIT)
    except HTTP.NotFound:
        return None


def _index_read(session, path):
    """
    One file of the scene index, read once per process: the first read goes through _index_get and is kept in _INDEX_CACHE
    (the body, or None for a file not served), the next ones take the kept answer with no request.

    Parameters
    ----------
    session : requests.Session
        The session of the read (used only for a file not read yet).
    path : str
        The file, relative to the repository root.

    Returns
    -------
    list of dict or None
        The CSV rows of the file (column name to text); None for a file not served.

    Examples
    --------
    >>> _index_read(_NetrcFreeSession(), 'ERS2/scenes/tracks/129/0720.csv')[0]['kind']
    'regular'
    """
    import csv
    import io
    if path not in _INDEX_CACHE:
        _INDEX_CACHE[path] = _index_get(session, path)
    body = _INDEX_CACHE[path]
    if body is None:
        return None
    return list(csv.DictReader(io.StringIO(body.decode('utf-8'))))


def _polygon(text, around=None):
    """
    A polygon of the scene index ('lat lon lat lon ...', the footprint of a scene or the outline of a granule) in longitude and
    latitude; with around, the copy of it, moved by whole turns of 360 degrees, whose longitude centre lies within 180 degrees of
    around (an AOI's frame: a polygon across 180 is stored in 0..360, every other in -180..180, README "Across 180 degrees").

    Parameters
    ----------
    text : str
        The vertices, latitude then longitude.
    around : float, optional
        The longitude of the frame's centre (the AOI's). None keeps the stored longitudes.

    Returns
    -------
    shapely.geometry.Polygon

    Examples
    --------
    >>> _polygon('40.0 14.0 41.0 14.0 41.0 15.0').bounds
    (14.0, 40.0, 15.0, 41.0)
    >>> _polygon('-17.0 179.5 -16.0 179.5 -16.0 180.5', around=-179.9).bounds
    (-180.5, -17.0, -179.5, -16.0)
    """
    from shapely.geometry import Polygon
    values = [float(v) for v in text.split()]
    polygon = Polygon(list(zip(values[1::2], values[0::2])))
    return polygon if around is None else _turned(polygon, around)


def _turned(geometry, around):
    """
    The copy of a geometry, moved by whole turns of 360 degrees of longitude, whose longitude centre lies within 180 degrees of
    around (an AOI's or a bbox's frame, README "Across 180 degrees").

    Parameters
    ----------
    geometry : shapely geometry
        In longitude and latitude.
    around : float
        The longitude of the frame's centre.

    Returns
    -------
    shapely geometry

    Examples
    --------
    >>> from shapely.geometry import box
    >>> _turned(box(179.5, -17.0, 180.5, -16.0), -179.9).bounds
    (-180.5, -17.0, -179.5, -16.0)
    """
    from shapely import affinity
    from .utils_grid import unwrap_lon
    west, _, east, _ = geometry.bounds
    centre = (west + east) / 2
    turns = round((unwrap_lon(centre, around) - centre) / 360.0)
    return geometry if turns == 0 else affinity.translate(geometry, xoff=360.0 * turns)


def _tiles(bounds):
    """
    The 5 x 5 degree tiles of the scene index that a bbox touches, named by their south-west corner as the DEM tiles are
    (N40E010, S20W180): the tile columns of the bbox's longitudes modulo 360, so that a bbox across 180 in its 0..360 frame
    gives the tiles of both sides (E175 and W180).

    Parameters
    ----------
    bounds : tuple of float
        (west, south, east, north), degrees, in the AOI's frame (-180..180, or 0..360 across 180), south > -90, north < 90.

    Returns
    -------
    list of str
        The tile names, sorted.

    Examples
    --------
    >>> _tiles((14.0, 40.7, 14.2, 40.9))
    ['N40E010']
    >>> _tiles((179.0, 66.0, 181.0, 66.5))
    ['N65E175', 'N65W180']
    """
    import math
    west, south, east, north = bounds
    names = set()
    for lat in range(5 * math.floor(south / 5), 5 * math.floor(north / 5) + 1, 5):
        for lon in range(5 * math.floor(west / 5), 5 * math.floor(east / 5) + 1, 5):
            lon = (lon + 180) % 360 - 180
            names.add(f'{"N" if lat >= 0 else "S"}{abs(lat):02d}{"E" if lon >= 0 else "W"}{abs(lon):03d}')
    return sorted(names)


def _index_rows(geometry, satellites, first, last, direction, swaths, polarizations, read):
    """
    The scenes of the scene index whose footprint meets an AOI (README "Scene index", "Layout and file formats"): for each
    mission folder of the satellites, the tile files that the AOI's bounds touch (_tiles; a tile not served is empty), the
    granules of their rows whose outline meets the AOI and whose direction, swath and dates (first..last) pass the arguments,
    the band file of each granule's track and slot once (<MISSION>/scenes/tracks/<track>/<180 x (frame // 180):04d>.csv), and its
    rows whose footprint meets the AOI and whose direction, begin, and the swath and polarization of their code pass the
    arguments. No margin: a footprint that only comes near the AOI is not a row. Every polygon is compared in the AOI's frame
    (_polygon). Nothing is chosen among overlapping scenes, nothing is named: the code, the kind and the footprint are the
    index row's.

    Parameters
    ----------
    geometry : shapely geometry
        The AOI in its frame (utils_grid.normalize_geometry).
    satellites : list of str
        'ENVISAT', 'ERS-1', 'ERS-2'.
    first, last : float or None
        The interval of the begin, seconds since 1970 (UTC); None for no bound.
    direction : str or None
        'ASCENDING' or 'DESCENDING'; None for both.
    swaths, polarizations : list of str or None
        The swaths and polarizations; None for all.
    read : callable
        path -> the CSV rows of an index file (list of dict), or None for a file not served (_index_read).

    Returns
    -------
    list of dict
        The rows of ESA.search (sceneName, code, platform, track, phase, frame, swath, polarization, flightDirection,
        orbitNumber, startTime, stopTime, kind, geometry), in the order read.

    Raises
    ------
    IOError
        A band file of a granule that a tile lists is not served (HTTP 404): the index is not consistent.

    Examples
    --------
    >>> from shapely.geometry import box
    >>> _index_rows(box(14.0, 40.7, 14.2, 40.9), ['ENVISAT'], None, None, None, None, None, lambda path: None)
    []
    """
    from datetime import datetime, timezone
    from shapely import prepared
    from .utils_esa_orbit import SATELLITES

    west, _, east, _ = geometry.bounds
    around = (west + east) / 2
    aoi = prepared.prep(geometry)
    want = None if direction is None else direction[0]
    day = lambda t: None if t is None else datetime.fromtimestamp(t, timezone.utc).strftime('%Y%m%d')
    first_day, last_day = day(first), day(last)
    out, seen = [], set()
    for satellite in satellites:
        folder = SATELLITES[satellite]
        granules = []
        for tile in _tiles(geometry.bounds):
            for row in read(f'{folder}/scenes/tiles/{tile}.csv') or []:
                if want is not None and row['direction'] != want or swaths is not None and row['swath'] not in swaths:
                    continue
                if first_day is not None and row['last'] < first_day or last_day is not None and row['first'] > last_day:
                    continue
                if aoi.intersects(_polygon(row['outline'], around)):
                    granules.append((row['track'], 180 * (int(row['frame']) // 180), tile))
        bands = {}
        for track, band, tile in granules:
            bands.setdefault((track, band), tile)
        for (track, band), tile in bands.items():
            path = f'{folder}/scenes/tracks/{track}/{band:04d}.csv'
            rows = read(path)
            if rows is None:
                raise IOError(f'ESA scene index: {path} of a granule of tile {tile} is not served (HTTP 404).')
            for row in rows:
                # <prefix>_<track field>_<frame>_<swath>_<date>_<polarization> (README "Names")
                _, field, frame, swath, _, polarization = row['code'].split('_')
                if want is not None and row['direction'] != want:
                    continue
                if swaths is not None and swath not in swaths:
                    continue
                if polarizations is not None and polarization not in polarizations:
                    continue
                begin = _epoch(row['begin'])
                if first is not None and begin < first or last is not None and begin > last:
                    continue
                if row['productId'] in seen:
                    continue
                footprint = _polygon(row['footprint'], around)
                if not aoi.intersects(footprint):
                    continue
                seen.add(row['productId'])
                out.append(dict(sceneName=row['productId'], code=row['code'], platform=satellite,
                                track=int(field[1:] if len(field) == 5 else field), phase=row['phase'], frame=int(frame),
                                swath=swath, polarization=polarization,
                                flightDirection='ASCENDING' if row['direction'] == 'A' else 'DESCENDING',
                                orbitNumber=int(row['orbit']), startTime=row['begin'], stopTime=row['end'], kind=row['kind'],
                                geometry=footprint))
    return out


def _choose(rows, geometry):
    """
    The rows ESA.search lists among the index rows that meet an AOI (_index_rows): per orbit, swath and polarization, the
    regular scenes one at a time, the one whose footprint adds the most AOI area that the footprints listed for the orbit do
    not cover, until none adds a part wider than _ADD_WIDTH; then the off-grid scenes and the ERS extra records the same way;
    a tie goes to the earlier begin, then to the smaller productId. An AOI that is itself not wider than _ADD_WIDTH (a point,
    a line, a box under 500 m) takes any part that is not empty, so every orbit that meets it gives a row. Of the records that share a code (the same data
    catalogued twice) only the one ESA.download takes is a candidate: the earliest begin, on a tie the smaller productId. A
    scene whose part of the AOI the scenes listed before it already cover is not listed (regular scenes
    are chosen by the coverage they add, as the others): on the index footprints of the delivered products, the four searches
    of the user's notebooks (Campi Flegrei ERS ascending and descending, Yazd Envisat ascending and descending) list one
    scene per date, the scene the notebook processes. Areas are taken in the azimuthal equidistant projection at the AOI's
    centroid, each footprint made valid (shapely.make_valid) for the overlay.

    Parameters
    ----------
    rows : list of dict
        Rows of _index_rows (sceneName, code, platform, orbitNumber, swath, polarization, startTime, kind, geometry in the
        AOI's frame).
    geometry : shapely geometry
        The AOI in its frame (utils_grid.normalize_geometry).

    Returns
    -------
    list of dict
        The rows listed, in the order of rows.

    Examples
    --------
    >>> from shapely.geometry import box
    >>> row = dict(sceneName='a', code='a', platform='ERS-2', orbitNumber=1, swath='IS2', polarization='VV',
    ...            startTime='1999-01-01T00:00:00.000Z', kind='extra', geometry=box(14.0, 40.0, 15.0, 41.0))
    >>> regular = dict(row, sceneName='b', code='b', kind='regular')
    >>> [r['sceneName'] for r in _choose([row, regular], box(14.2, 40.2, 14.4, 40.4))]
    ['b']
    >>> wide = dict(row, sceneName='c', code='c', kind='regular')
    >>> part = dict(row, sceneName='d', code='d', kind='regular', startTime='1999-01-01T00:00:15.000Z',
    ...             geometry=box(14.0, 40.3, 15.0, 41.0))
    >>> [r['sceneName'] for r in _choose([wide, part], box(14.2, 40.2, 14.4, 40.4))]
    ['c']
    >>> from shapely.geometry import Point
    >>> [r['sceneName'] for r in _choose([wide, part], Point(14.3, 40.5))]
    ['c']
    """
    import pyproj
    import shapely
    from shapely.ops import transform, unary_union

    centre = geometry.centroid
    crs = pyproj.CRS.from_proj4(f'+proj=aeqd +lat_0={centre.y} +lon_0={centre.x} +datum=WGS84 +units=m')
    project = pyproj.Transformer.from_crs('EPSG:4326', crs, always_xy=True).transform
    aoi = shapely.make_valid(transform(project, geometry))
    # an AOI not wider than _ADD_WIDTH itself: any part that is not empty counts
    narrow = aoi.buffer(-_ADD_WIDTH / 2).is_empty
    # of the records of a shared code, the one ESA.download takes
    taken = {}
    for i, row in enumerate(rows):
        j = taken.get(row['code'])
        if j is None or (row['startTime'], row['sceneName']) < (rows[j]['startTime'], rows[j]['sceneName']):
            taken[row['code']] = i
    groups = {}
    for i in sorted(taken.values()):
        row = rows[i]
        groups.setdefault((row['platform'], row['orbitNumber'], row['swath'], row['polarization']), []).append(i)
    keep = set()
    for members in groups.values():
        members.sort(key=lambda i: (rows[i]['startTime'], rows[i]['sceneName']))
        parts = {i: shapely.make_valid(transform(project, rows[i]['geometry'])).intersection(aoi) for i in members}
        listed, cover = [], None
        regulars = [i for i in members if rows[i]['kind'] == 'regular']
        for rest in (regulars, [i for i in members if rows[i]['kind'] != 'regular']):
            while rest:
                gains = []
                for i in rest:
                    added = parts[i] if cover is None else parts[i].difference(cover)
                    counts = not added.is_empty and (narrow or not added.buffer(-_ADD_WIDTH / 2).is_empty)
                    gains.append((counts, added.area if counts else 0.0))
                best = max(range(len(rest)), key=lambda j: (gains[j], -j))
                if not gains[best][0]:
                    break
                i = rest.pop(best)
                listed.append(i)
                cover = parts[i] if cover is None else unary_union([cover, parts[i]])
        keep.update(listed)
    return [row for i, row in enumerate(rows) if i in keep]


def _id_bands(info):
    """
    The band files of the scene index that may hold the row of a productId, in the order a lookup reads them (README "Names",
    "Layout and file formats"): every band of the track of its orbit by rule U, (orbit - c - 1) mod N + 1 with the phase's N and c
    (_GRIDS); then the last band of the track of the orbit before and the first band of the track of the orbit after, where a
    scene moved across the ascending node lies (its row's orbit and track are the next or the previous one). No orbit model and
    no frame: the tracks come from the orbit number alone.

    Parameters
    ----------
    info : dict
        The fields of the productId (ESA._parse_id).

    Returns
    -------
    list of str or None
        The paths, relative to the repository root; None for a phase that the scene index does not hold (no N and c: ERS-1
        phases R, E and F, ERS-2 phase X).

    Examples
    --------
    >>> _id_bands(ESA._parse_id('ASA_IMS_1PNESA20080116_204713_000000152065_00129_30744_0000'))[:2]
    ['ENVISAT/scenes/tracks/129/0000.csv', 'ENVISAT/scenes/tracks/129/0180.csv']
    """
    from .utils_esa_orbit import SATELLITES
    n, c, _ = _GRIDS.get((info['platform'], info['phase']), (None, None, None))
    if n is None:
        return None
    folder = SATELLITES[info['platform']]
    track = lambda orbit: _field(info['platform'], info['phase'], (orbit - c - 1) % n + 1)
    own = [f'{folder}/scenes/tracks/{track(info["orbit"])}/{band:04d}.csv' for band in _BANDS]
    moved = [f'{folder}/scenes/tracks/{track(info["orbit"] - 1)}/{_BANDS[-1]:04d}.csv',
             f'{folder}/scenes/tracks/{track(info["orbit"] + 1)}/{_BANDS[0]:04d}.csv']
    return own + moved


def _index_lookup(names, read):
    """
    The scene index rows of productIds and codes (README "Layout and file formats"; the files read through read, once per process
    by _index_read): a code names its band file, <MISSION>/scenes/tracks/<track field>/<180 x (frame // 180):04d>.csv, which
    holds its rows (two or three for a shared code, README "Every granule listed"); a productId is looked up in the band files of
    _id_bands, in their order, until its row is found. A band file not served (HTTP 404) holds no scene. A code or productId of a
    phase the index skips (ERS-1 R, E and F, ERS-2 X; README "The catalogue") is not found, with no read: a productId's phase is
    its field, a code's the letter of its track field, or for an ERS-1 3-digit track field a date before phase C (_ERS1_PHASE_C).

    Parameters
    ----------
    names : list of str
        productIds (ESA._parse_id) and codes (ESA._parse_code).
    read : callable
        path -> the CSV rows of an index file (list of dict), or None for a file not served (_index_read).

    Returns
    -------
    tuple
        (rows, missing): rows maps each name found to its band rows (a productId to its one row, a code to every row of the
        code); missing maps each name not found to the reason, a short text.

    Examples
    --------
    >>> _index_lookup(['ENV_129_0819_IS2_20080116_VV'], lambda path: None)
    ({}, {'ENV_129_0819_IS2_20080116_VV': 'no row of the scene index holds it'})
    >>> _index_lookup(['ER1_E1672_2655_IS2_19940917_VV'], lambda path: None)[1]
    {'ER1_E1672_2655_IS2_19940917_VV': 'ERS-1 phase E is not in the scene index (a phase without repeat passes)'}
    """
    from .utils_esa_orbit import SATELLITES
    rows, missing = {}, {}
    wanted = {}
    skipped = lambda platform, phase: (f'{platform} phase {phase} is not in the scene index (a phase without repeat passes)')
    for name in names:
        if _CODE.match(name):
            info = ESA._parse_code(name)
            platform = _SATELLITE[info['prefix']]
            # a code of a phase the index skips, with no read: its phase letter (ERS-1 E and F, ERS-2 X), or an ERS-1 3-digit
            # track dated before phase C (phase R, _ERS1_PHASE_C)
            if len(info['track']) == 5 and _GRIDS[(platform, info['track'][0])][0] is None:
                missing[name] = skipped(platform, info['track'][0])
                continue
            if platform == 'ERS-1' and len(info['track']) == 3 and info['date'] < _ERS1_PHASE_C:
                missing[name] = skipped(platform, 'R')
                continue
            path = (f'{SATELLITES[platform]}/scenes/tracks/{info["track"]}/'
                    f'{180 * (info["frame"] // 180):04d}.csv')
            found = [row for row in read(path) or [] if row['code'] == name]
            if found:
                rows[name] = found
            else:
                missing[name] = 'no row of the scene index holds it'
            continue
        info = ESA._parse_id(name)
        paths = _id_bands(info)
        if paths is None:
            missing[name] = skipped(info['platform'], info['phase'])
            continue
        wanted[name] = paths
    # the productIds of one track read its band files once each, in their order, until every one of them is found
    left = dict(wanted)
    while left:
        path = next(iter(left.values()))[0]
        band = {row['productId']: row for row in read(path) or []}
        for name in list(left):
            if name in band:
                rows[name] = [band[name]]
                del left[name]
            elif left[name][0] == path:
                left[name] = left[name][1:]
                if not left[name]:
                    missing[name] = ('no row of the scene index holds it (in its track, or its neighbours for a node move: a '
                                     'left-out orbit, no orbit, or not in ESA\'s catalogue)')
                    del left[name]
    return rows, missing


def _bbox(bbox):
    """
    The bbox of ESA.download: None, or four numbers (west, south, east, north) in WGS84 degrees, not empty, in any
    spelling across 180 degrees (-180..180, 0..360, a west edge below -180, or wrapped with west > east), returned in
    its canonical frame (utils_grid.normalize_bbox: -180..180, or 0..360 when it crosses 180).

    Parameters
    ----------
    bbox : tuple of float or None
        The bbox.

    Returns
    -------
    tuple of float or None
        (west, south, east, north) as floats, in the bbox's canonical frame.

    Raises
    ------
    ValueError
        A bbox of another form, an empty one (zero width or height), or one that normalize_bbox refuses (a pole
        inside, wider than 180 degrees).

    Examples
    --------
    >>> _bbox((14.34, 40.323, 14.4, 40.363))
    (14.34, 40.323, 14.4, 40.363)
    >>> _bbox((179.8, -17.0, -179.8, -16.6))
    (179.8, -17.0, 180.2, -16.6)
    """
    import math
    from .utils_grid import normalize_bbox
    if bbox is None:
        return None
    try:
        values = tuple(float(value) for value in bbox)
    except (TypeError, ValueError):
        values = ()
    if len(values) != 4 or not all(math.isfinite(v) for v in values):
        raise ValueError(f'ESA bbox {bbox!r}: expected (west, south, east, north) in degrees, west < east and south < north.')
    # any spelling across 180 degrees into its canonical frame, where west < east
    values = normalize_bbox(values)
    if not (values[0] < values[2] and values[1] < values[3]):
        raise ValueError(f'ESA bbox {bbox!r}: expected (west, south, east, north) in degrees, west < east and south < north.')
    return values


def _field(platform, phase, track):
    """
    The track field of a code (README "Names"): <track:03d> on the 35-day grids (Envisat phase 2, ERS-1 phases C, R and G, ERS-2
    phase A) and <phase><track:04d> on the others, so that codes that look alike are always the same ground track.

    Parameters
    ----------
    platform : str
        'ENVISAT', 'ERS-1' or 'ERS-2'.
    phase : str
        The mission phase.
    track : int
        The track.

    Returns
    -------
    str

    Raises
    ------
    ValueError
        For a (platform, phase) of no known mission phase (_GRIDS).

    Examples
    --------
    >>> _field('ERS-2', 'B', 22)
    'B0022'
    """
    if (platform, phase) not in _GRIDS:
        raise ValueError(f'No orbit grid known for {platform} phase {phase!r}.')
    return f'{track:03d}' if _GRIDS[(platform, phase)][2] else f'{phase}{track:04d}'


class _ESASession(_NetrcFreeSession):
    """
    The HTTP session of ESA.download: its credentials are those given to ESA(username, password), never a ~/.netrc entry
    (_NetrcFreeSession: no netrc lookup for a request or a redirect; the sign-in redirects to eoiam-idp.eo.esa.int). It
    sends a browser's User-Agent. The environment's proxies and CA bundle apply as usual.
    """

    def __init__(self):
        """
        A new session with no credentials.

        Examples
        --------
        >>> _ESASession().auth is not None
        True
        """
        super().__init__()
        self.headers['User-Agent'] = 'Mozilla/5.0 (insardev-toolkit)'


def _login(username, password, retries=30, timeout_second=3):
    """
    Sign in to the ESA (A)SAR Online Dissemination service with an ESA EO Sign In account, as a browser does: the login page
    of the service, the account form of eoiam-idp.eo.esa.int, then the SAML answer forms back to the service. The account is
    sent to the sign-in form only and never printed.

    Parameters
    ----------
    username, password : str
        The ESA EO Sign In account.
    retries : int, optional
        Attempts of the sign-in, the first one included (HTTP.attempts). Default 30.
    timeout_second : float, optional
        Seconds between attempts. Default 3.

    Returns
    -------
    _ESASession
        The signed-in session.

    Raises
    ------
    ValueError
        The service does not accept the account.

    Examples
    --------
    >>> _login('user', 'pass')
    """
    import html
    import time
    from urllib.parse import parse_qs, urljoin, urlparse
    from .HTTP import attempts, final, send

    n = attempts(retries)
    for attempt in range(n):
        session = _ESASession()
        try:
            r = send(session.get, _OADS_LOGIN, timeout=(30, 120))
            body = r.text[:200000]
            key = parse_qs(urlparse(r.url).query).get('sessionDataKey', [None])[0]
            form = re.search(r'<form[^>]+action="([^"]+)"', body)
            r = send(session.post, urljoin(r.url, html.unescape(form.group(1)) if form else '../commonauth'), timeout=(30, 120),
                     data={'username': username, 'password': password, 'sessionDataKey': key, 'tocommonauth': 'true'})
            body = r.text[:200000]
            # the SAML answer forms, posted on as a browser does
            for _ in range(4):
                found = re.search(r'<form[^>]+action="([^"]+)"[^>]*>(.*?)</form>', body, re.S)
                if not found or 'SAMLResponse' not in found.group(2):
                    break
                fields = {}
                for tag in re.findall(r'<input[^>]*>', found.group(2)):
                    name = re.search(r'name\s*=\s*[\'"]([^\'"]+)[\'"]', tag)
                    value = re.search(r'value\s*=\s*[\'"]([^\'"]*)[\'"]', tag)
                    if name:
                        fields[name.group(1)] = html.unescape(value.group(1)) if value else ''
                r = send(session.post, html.unescape(found.group(1)), data=fields, timeout=(30, 120))
                body = r.text[:200000]
            page = send(session.get, _OADS_ACCESS, timeout=(30, 120)).text[:300000]
        except Exception as e:
            session.close()
            stop = final(e)
            print(f'ESA sign-in attempt {attempt + 1} failed{" (not retried)" if stop else ""}: {e}')
            if stop or attempt + 1 == n:
                raise
            time.sleep(timeout_second)
            continue
        if 'Not signed in' in page:
            session.close()
            raise ValueError('ESA EO Sign In refused the account of ESA(username, password).')
        return session


def _complete(path):
    """
    The header of a complete crop file (ESA.download), read from the file: its MPH TOT_SIZE equals the file size and its 19th
    DSD is the precise-orbit dataset (utils_esa_orbit.ORBIT_DS_NAME); None for a missing, short or malformed file.

    Parameters
    ----------
    path : str
        The file.

    Returns
    -------
    dict or None
        As utils_envisat.read_header.

    Examples
    --------
    >>> _complete('data/ENV_129_0801_IS2/ENV_129_0801_IS2_20080116_VV.N1')
    """
    import os
    from . import utils_envisat
    from .utils_esa_orbit import ORBIT_DS_NAME
    try:
        size = os.path.getsize(path)
        with open(path, 'rb') as f:
            head = f.read(min(size, 1 << 20))
        header = utils_envisat.read_header(head)
    except (OSError, ValueError):
        return None
    dsds = header['dsds']
    if header['mph']['TOT_SIZE'] != size or len(dsds) != 19 or dsds[18]['name'] != ORBIT_DS_NAME:
        return None
    return header


def _covers(path, bbox):
    """
    Whether a stored crop holds every line of the bbox that its product can hold, from the file alone.

    The product's own lines are known to the crop: the GEOLOCATION GRID, which the crop keeps whole
    (utils_envisat.crop_header), holds the time of the product's line 1 and its last line, and the first MDS1 record holds
    its line number in the product. The lines of the bbox are taken on these lines and the embedded precise orbit as a
    download takes them (utils_envisat.aoi_window), so they end where the product ends; a bbox outside the product, or one
    that a download refuses, asks for no line.

    Parameters
    ----------
    path : str
        The complete crop file (_complete).
    bbox : tuple of float
        (west, south, east, north) in WGS84 degrees (_bbox).

    Returns
    -------
    bool

    Examples
    --------
    >>> _covers('data/ENV_129_0819_IS2/ENV_129_0819_IS2_20080116_VV.N1', (14.28, 40.32, 14.46, 40.365))
    True
    """
    from . import utils_envisat
    from .utils_esa_orbit import parse_orbit_ads

    header = _complete(path)
    main, grid, dsd = header['main'], header['geolocation'], header['dsds'][18]
    with open(path, 'rb') as f:
        # the line number of a record, from 1, ends its header
        f.seek(header['mds1']['offset'])
        first = int.from_bytes(f.read(utils_envisat.RECORD_HEADER)[13:], 'big') - 1
        f.seek(dsd['offset'])
        times, vectors = parse_orbit_ads(f.read(dsd['size']))
    product = dict(header, main=dict(main, first_time=grid['first_time'][0],
                                     lines=int((grid['line_num'] + grid['num_lines'] - 1).max())))
    try:
        window = utils_envisat.aoi_window(product, bbox, dict(times=times, vectors=vectors), _HEIGHTS)
    except (ValueError, RuntimeError):
        # a bbox that reaches beyond the orbit's span or over too many UTM zones: a download refuses it and writes no line
        return True
    return window is None or (first <= window[0] and window[1] < first + main['lines'])


class _NotServed(Exception):
    """A product that ESA does not serve within _PROCESSING_WAIT (HTTP 202 on every request)."""


class _ProductError(Exception):
    """A product that ESA cannot serve: the cache proxy's HTTP 502 carrying ESA's HTTP 500 (never retried)."""


class _NotInOrigin(Exception):
    """A request that the origin of ESA.download(origin=...) does not hold: its HTTP 404 (never retried)."""


class _SignInRefused(Exception):
    """A session that ESA does not accept and that a new sign-in does not replace (never retried)."""


def _asks_sign_in(response):
    """
    Whether the answer to a direct product request is ESA's sign-in: ESA redirects a request of a session it does not accept
    to the account form (_IDP_HOST), to the service's Shibboleth handler or to its login page (requests follows the
    redirect, so the URL of the answer tells), or answers an HTML page (HTTP 200, text/html) in place of the product.

    Parameters
    ----------
    response : requests.Response
        The answer, its redirects followed.

    Returns
    -------
    bool

    Examples
    --------
    >>> response = requests.Response()
    >>> response.status_code, response.url = 200, _OADS_LOGIN
    >>> _asks_sign_in(response)
    True
    """
    from urllib.parse import urlsplit
    url = urlsplit(response.url)
    return (url.hostname == _IDP_HOST or '/Shibboleth.sso' in url.path or url.path.startswith(urlsplit(_OADS_LOGIN).path)
            or (response.status_code == 200 and response.headers.get('Content-Type', '').lower().startswith('text/html')))


def _described(response, account=None):
    """
    An answer that is not the product, for an error text: its Content-Type, its final URL without the query (the sign-in's
    tokens) and the start of its body, with the values of the account replaced by '***'.

    Parameters
    ----------
    response : requests.Response
        The answer, requested with stream=True, its body not read yet.
    account : tuple of str, optional
        The username and the password of the direct downloads. Default None.

    Returns
    -------
    str

    Examples
    --------
    >>> _described(response, ('user', 'pass'))
    "Content-Type 'text/plain' from https://esar-ds.eo.esa.int/oads/data/x.N1, body 'Service closed'"
    """
    from urllib.parse import urlsplit
    url = urlsplit(response.url)._replace(query='', fragment='').geturl()
    body = response.raw.read(4096, decode_content=True).decode('utf-8', 'replace')
    for value in account or ():
        body = body.replace(value, '***')
    return f'Content-Type {response.headers.get("Content-Type")!r} from {url}, body {" ".join(body.split())[:200]!r}'


class _Block:
    """
    The sink of _ranged for one block of MDS1 records: a buffer allocated once per scene and filled in place, so a block is
    held once in memory and written to the file in one call (_fetch_scene). ``len`` counts the bytes read into it, ``+=``
    puts the next ones after them.

    Parameters
    ----------
    buffer : bytearray
        The scene's block buffer, at least as long as the block.
    size : int
        The block's length in bytes.

    Examples
    --------
    >>> block = _Block(bytearray(8), 4)
    >>> block += b'ab'
    >>> len(block), bytes(block.view())
    (2, b'ab')
    """

    def __init__(self, buffer, size):
        self.buffer, self.size, self.count = memoryview(buffer)[:size], size, 0

    def __len__(self):
        return self.count

    def __iadd__(self, data):
        self.buffer[self.count:self.count + len(data)] = data
        self.count += len(data)
        return self

    def view(self):
        """
        The bytes read so far, a view of the buffer (no copy).

        Returns
        -------
        memoryview

        Examples
        --------
        >>> bytes(_Block(bytearray(4), 4).view())
        b''
        """
        return self.buffer[:self.count]


def _ranged(task, start, stop, sink, state):
    """
    Read the bytes [start, stop) of a product by HTTP Range requests (Connection: close), one request at a time (never
    parallel requests: ESA processes the product per session), resumed from the last byte read when a request fails: a retry
    asks only for the bytes not read yet, as the toolkit's downloaders do (HTTP.final, HTTP.attempts, HTTP.resumed). A failed
    request is an attempt only when it read no byte: one that read bytes before it failed is not counted (the next request
    resumes after them), so a slow but moving transfer completes, and a server that brings no byte ends the reads after
    retries attempts without a byte; the requests are timeout_second apart. A 206 answer whose body brings no byte (its
    headers consistent) is a failed attempt as well, so a server that keeps answering so ends the reads after the attempts. An HTTP 202 answer
    (ESA processes the product on the request) is waited for as its Retry-After asks, at least _RETRY_MIN (30 s), up to the
    scene's _PROCESSING_WAIT in all; those waits are not attempts.

    On the direct route, when ESA answers with its sign-in (_asks_sign_in: the session is no longer accepted), a new sign-in
    with task['account'] replaces task['session'] and the reads go on after the bytes already read; it is not an attempt. A
    new session refused at its first request, a sign-in that fails or a task without an account raises _SignInRefused, never
    retried. Any other answer that is not 206 is a failed attempt, its error naming the Content-Type, the final URL and the
    start of the body (_described).

    Through the cache proxy (task['proxy'], no account) each request is the block <url>/<offset>/<length>.bin of the bytes
    still to read, answered 200, with ESA's Content-Range in X-Upstream-Range; its 202 is waited for as above, and its 502
    carrying ESA's HTTP 500 (X-Upstream-Status 500: a product ESA cannot serve) raises _ProductError at once, never retried.
    Every other answer is handled as on the direct route.

    From an origin (task['origin'], ESA.download(origin=...)) every request is the plain file <url>/<start>/<length>.bin of
    the call's own range, asked with no Range header and Accept-Encoding: gzip, answered 200 and decoded as it arrives
    (HTTP.iter_body: a gzip stream cut or with data after its end fails the attempt) to exactly its length, the Content-Length
    compared only for an uncoded answer (a dropped transfer asks the same path again and skips the bytes already read), and
    its HTTP 404 raises _NotInOrigin at once, never retried. With task['compress'] (and no store) the
    file is <url>/<start>/<length>.bin.gz, asked whole (no Range header, Accept-Encoding: identity), and its body is
    decoded on arrival (zlib.decompressobj(wbits=31), HTTP._inflate): the decoded bytes are the range, the length checks
    are made on them (its Content-Length, the compressed size, is not compared), a dropped transfer asks the same file
    again whole and skips the decoded bytes already in the sink; a gzip error, data after the gzip member, a member cut
    at the body's end or a decoded length other than the range's fails the attempt as a wrong length does.

    With a store (task['store'], ESA.upload) the answer is kept as it is under the path that download(origin=...) asks after
    its base, <store>/<collection>/<productId>/<start>/<length>.bin, by the file rules of HTTP.Kept: a complete stored file is
    the range, read with no request; the bytes of its .tmp (an interrupted upload) are taken and the reads go on after them
    (through the proxy the next request asks from there); every byte read is appended to the .tmp, renamed when the range is
    complete. A retry through the proxy asks another path, as without a store; the stored file is the whole range under the
    range's own path. With task['compress'] the store keeps the range as <path>.gz (HTTP.Kept(compress=True): the .tmp
    read and resumed as above, compressed when complete; a stored .gz is the range, decoded with no request); the reads
    stay plain.

    Parameters
    ----------
    task : dict
        The scene's task (_fetch_scene): url (the product's URL, or <proxy>/<collection>/<productId> through the proxy, or
        <origin>/<collection>/<productId> from an origin), proxy (optional, default False), origin (optional, default False),
        store (optional: the folder of an upload, with collection and scene; default None), compress (optional: from an
        origin without a store the .gz files, with a store the .gz keys; default False), session, account (optional: the
        username and password of the direct route's new sign-in; default None), retries, timeout_second, wait, debug.
    start, stop : int
        The byte range, stop excluded.
    sink : bytearray or _Block
        The bytes read are appended to it (``sink += chunk``; ``len(sink)`` counts them).
    state : dict
        The scene's counters: 'gets' (requests sent), 'bytes' (bytes read), 'waited' (seconds), 'total' (the product's
        size, from Content-Range, or X-Upstream-Range through the proxy; never set from an origin). Optional: 'tick' (a
        function called with the bytes of each network read, for the scene's byte bar). From an origin, 'bytes' and
        'tick' count the decoded bytes.

    Returns
    -------
    None

    Raises
    ------
    _NotServed
        Every answer within the scene's wait is 202.
    IOError
        With a store: a stored file of another size than the range, a stored .tmp longer than it (HTTP.Kept); with
        compress, a stored .gz whose gzip ISIZE is not the range's length modulo 2**32 or that does not decode to it, a
        plain file found. From an origin with compress, the last attempt's gzip error or decoded length.
    _ProductError
        Through the proxy: ESA cannot serve the product (the proxy's 502 with ESA's HTTP 500).
    _NotInOrigin
        From an origin: the origin does not hold the request (HTTP 404).
    _SignInRefused
        On the direct route: ESA does not accept the session, and no new sign-in replaces it.
    Exception
        A failure a retry cannot change (HTTP.final), or the last failure.

    Examples
    --------
    >>> _ranged(task, 0, 65536, bytearray(), dict(gets=0, bytes=0, waited=0.0, total=None))
    """
    import os
    import time
    import zlib
    from .HTTP import Kept, _inflate, attempts, final, iter_body, raise_for_status, reply, returned, send, \
        session_get

    session, url, proxy = task['session'], task['url'], task.get('proxy', False)
    origin = task.get('origin', False)
    compress = task.get('compress', False)
    n = attempts(task['retries'])
    attempt, base = 0, len(sink)
    # a new session that no answer has accepted yet
    new_session = False
    tick = state.get('tick')
    kept = None
    if task.get('store') is not None:
        # an upload: the range kept under the path download(origin=...) asks (with compress, as <path>.gz); a stored one is
        # read with no request
        kept = Kept(os.path.join(task['store'], task['collection'], task['scene'], str(start), f'{stop - start}.bin'),
                    stop - start, url, compress=compress)
        if kept.size:
            data = bytearray(kept.size)
            kept.load(memoryview(data))
            sink += data
            del data

    def keep(piece):
        # an upload: the bytes the sink gets appended to the stored range's .tmp, after the range's bytes already in it
        if kept is not None and len(piece):
            kept.append(piece, len(sink) - base)

    try:
        while base + (stop - start) > len(sink):
            offset = start + len(sink) - base
            before = len(sink)
            try:
                state['gets'] += 1
                if origin:
                    # the origin: one plain file per call, the call's own range in the path (never a partial one); a dropped
                    # transfer asks the same path again and skips the bytes already in the sink
                    # with compress (a download, no store) the range's .gz file, decoded on arrival; an upload reads plain
                    gz = compress and kept is None
                    target = f'{url}/{start}/{stop - start}.bin{".gz" if gz else ""}'
                    # the plain file asked as gzip (no Range; decoded as it arrives, HTTP.iter_body), the .gz file uncoded
                    with send(session_get(session), target, headers={'Accept-Encoding': 'identity' if gz else 'gzip'}, stream=True,
                              timeout=(30, 300), check=False) as response:
                        if response.status_code == 404:
                            raise _NotInOrigin(f'{target} is not in the origin (HTTP 404)')
                        raise_for_status(response, target)
                        if response.status_code != 200:
                            raise IOError(f'{target}: HTTP {response.status_code} from the origin, 200 expected')
                        if gz:
                            # the decoded bytes are the range, checked as the plain body's bytes below (its Content-Length,
                            # the compressed size, not compared); a decoded piece goes to the sink when the next one
                            # arrives, the last one when the gzip member ended with exactly stop - start decoded bytes
                            decoder, decoded, at, held = zlib.decompressobj(wbits=31), 0, 0, b''
                            for chunk in iter_body(response, min_rate=_MIN_RATE):
                                for piece in _inflate(decoder, chunk, target):
                                    state['bytes'] += len(piece)
                                    if tick is not None:
                                        tick(len(piece))
                                    decoded += len(piece)
                                    if decoded > stop - start:
                                        raise IOError(f'{target}: decodes to more than {stop - start} bytes')
                                    if len(sink) - base < at + len(held):
                                        part = held[len(sink) - base - at:]
                                        keep(part)
                                        sink += part
                                    at, held = at + len(held), piece
                            if not decoder.eof or decoded != stop - start:
                                raise IOError(f'{target}: decodes to {decoded} of {stop - start} bytes'
                                              f'{"" if decoder.eof else ", its gzip member cut"}')
                            if len(sink) - base < at + len(held):
                                part = held[len(sink) - base - at:]
                                keep(part)
                                sink += part
                            continue
                        # the Content-Length of an uncoded answer only (a gzip answer's counts its compressed bytes)
                        length = response.headers.get('Content-Length')
                        identity = response.headers.get('Content-Encoding', 'identity').lower() == 'identity'
                        if identity and length is not None and (not length.strip().isdigit() or int(length) != stop - start):
                            raise IOError(f'{target}: Content-Length {length} from the origin, {stop - start} expected')
                        # the decoded bytes of a network read go to the sink when the next one arrives, the last read when
                        # the body ends with exactly stop - start decoded bytes: the sink is complete only for a body of the
                        # call's length
                        received, at, held = 0, 0, b''
                        for chunk in iter_body(response, min_rate=_MIN_RATE):
                            state['bytes'] += len(chunk)
                            if tick is not None:
                                tick(len(chunk))
                            received += len(chunk)
                            if received > stop - start:
                                raise IOError(f'{target}: more than {stop - start} bytes from the origin')
                            if len(sink) - base < at + len(held):
                                piece = held[len(sink) - base - at:]
                                keep(piece)
                                sink += piece
                            at, held = at + len(held), chunk
                        if received != stop - start:
                            raise IOError(f'{target}: {received} bytes from the origin, {stop - start} expected')
                        if len(sink) - base < at + len(held):
                            piece = held[len(sink) - base - at:]
                            keep(piece)
                            sink += piece
                    continue
                if proxy:
                    # the cache proxy: the bytes still to read as one block, its offset and length in the path
                    target, headers = f'{url}/{offset}/{stop - offset}.bin', {'Accept-Encoding': 'identity'}
                else:
                    target, headers = url, {'Range': f'bytes={offset}-{stop - 1}', 'Connection': 'close'}
                with send(session_get(session), target, headers=headers, stream=True, timeout=(30, 300), check=False) as response:
                    if proxy and response.status_code == 502 and response.headers.get('X-Upstream-Status') == '500':
                        raise _ProductError(f'ESA cannot serve the product (the cache proxy answered HTTP 502 with ESA\'s HTTP 500: '
                                            f'{reply(response)})')
                    if not proxy and _asks_sign_in(response):
                        account = task.get('account')
                        if new_session or account is None:
                            raise _SignInRefused(f'ESA does not accept the {"new " if new_session else ""}session: '
                                                 f'{_described(response, account)}')
                        if task['debug']:
                            print(f'ESA asks to sign in again for {url}')
                        try:
                            session = _login(*account, retries=task['retries'], timeout_second=task['timeout_second'])
                        except Exception as e:
                            raise _SignInRefused(f'the new ESA sign-in failed: {e}') from e
                        task['session'], new_session = session, True
                        continue
                    new_session = False
                    if response.status_code == 202:
                        text = response.headers.get('Retry-After', '')
                        wait = float(text) if text.strip().isdigit() else _RETRY_AFTER
                        left = task['wait'] - state['waited']
                        if left <= 0:
                            raise _NotServed(f'ESA did not serve it within {task["wait"]:.0f} s of processing (HTTP 202)')
                        wait = min(max(wait, _RETRY_MIN), left)
                        if task['debug']:
                            print(f'ESA processes {url}: waiting {wait:.0f} s (HTTP 202)')
                        time.sleep(wait)
                        state['waited'] += wait
                        continue
                    raise_for_status(response, url)
                    if proxy:
                        # the proxy answers a block as a whole resource (200), ESA's Content-Range in X-Upstream-Range
                        if response.status_code != 200:
                            raise IOError(f'{target}: HTTP {response.status_code} from the cache proxy, 200 expected')
                        found = re.match(r'bytes (\d+)-(\d+)/(\d+)', response.headers.get('X-Upstream-Range', ''))
                        if not found or int(found.group(1)) != offset or int(found.group(2)) > stop - 1:
                            raise IOError(f'{target}: X-Upstream-Range {response.headers.get("X-Upstream-Range")!r} for bytes '
                                          f'{offset}-{stop - 1}')
                    else:
                        if response.status_code != 206:
                            raise IOError(f'{url}: HTTP {response.status_code} for a Range request, 206 expected: '
                                          f'{_described(response, task.get("account"))}')
                        found = re.match(r'bytes (\d+)-(\d+)/(\d+)', response.headers.get('Content-Range', ''))
                        if not found or int(found.group(1)) != offset or int(found.group(2)) > stop - 1:
                            raise IOError(f'{url}: Content-Range {response.headers.get("Content-Range")!r} for bytes {offset}-{stop - 1}')
                    state['total'] = int(found.group(3))
                    for chunk in iter_body(response, min_rate=_MIN_RATE):
                        piece = chunk[:max(0, base + (stop - start) - len(sink))]
                        keep(piece)
                        sink += piece
                        state['bytes'] += len(chunk)
                        if tick is not None:
                            tick(len(chunk))
                    if len(sink) == before:
                        raise IOError(f'{url}: an empty body for bytes {offset}-{stop - 1}')
            except (_NotServed, _ProductError, _NotInOrigin, _SignInRefused):
                raise
            except Exception as e:
                stop_now = final(e)
                if len(sink) > before and task['debug']:
                    # the request read bytes before it failed: not counted, the next one resumes after them
                    print(f'ESA transfer cut after {len(sink) - before} bytes for {url}: {returned(e) or e}')
                if len(sink) <= before:
                    # an attempt without a byte
                    attempt += 1
                if task['debug'] or stop_now or attempt == n:
                    print(f'ERROR: ESA download attempt {attempt}/{n} failed{" (not retried)" if stop_now else ""} '
                          f'for {url}: {returned(e) or e}')
                if stop_now or attempt == n:
                    raise
                time.sleep(task['timeout_second'])
    finally:
        if kept is not None:
            kept.close()
    if kept is not None:
        # the range complete: its .tmp becomes the stored answer
        kept.finish()


def _precheck(task, session, cache):
    """
    The checks of a scene before its product is requested, with no ESA request: with a bbox, the scene's footprint of the scene
    index (the orbit's prediction of its product over the lines ESA delivers, the measured look angles of its swath; ERSorbits
    README "Footprints") meets the bbox, with no margin; then the precise orbit of its served scene (utils_esa_orbit.orbit_vectors
    over ESA's sensing window of the row inside a data take, [begin - 1.5 s, end + 2.5 s], _WINDOW, for every kind of row;
    ersorbits.insar.dev) is not refused. A task without a footprint (rows given
    without geometry) is not checked against the bbox here: the crop decides. The crop's own window on the served header is taken
    after the request (_fetch_scene), as before.

    A scene to request also gets the bbox's own extent on it (utils_envisat.bbox_extent, clip=False: the bbox itself, wherever it
    lies): in lines at the largest PRF of the satellite and swath (_PRF_MAX: the most lines, so a bbox too small here is too small
    on every scene of its swath) and in range samples at the satellite's range sampling rate (_RANGE_RATE); ESA.download refuses
    the call when it is under _MIN_CROP_PIXELS.

    Parameters
    ----------
    task : dict
        The scene's task (ESA.download): scene, satellite, begin (the row's begin, seconds since 1970), swath, bbox (or None),
        and optional: end (the row's end, seconds since 1970; default begin + _SPAN_MAX, the longest row), footprint (the row's
        footprint, a shapely geometry in longitude and latitude; default None) and begin_late (seconds the true begin may lie
        after begin, 1 for the whole seconds of a productId).
    session : requests.Session
        The session of the orbit reads.
    cache : dict
        The orbit files read in this call (utils_esa_orbit.orbit_vectors).

    Returns
    -------
    tuple
        (status, reason, extent): (None, None, extent) to request the scene, extent the bbox's own (lines, range samples) on
        it, or None without a bbox or when the bbox reaches beyond the orbit's span with a part only (the crop decides);
        ('outside', the reason, None) or ('no_orbit', the refusal, None) to skip it with no product request.

    Examples
    --------
    >>> _precheck(dict(scene='ASA_IMS_1PNESA20080116_204713_000000152065_00129_30744_0000', satellite='ENVISAT',
    ...                begin=1200516433.693, end=1200516448.783, swath='IS2', bbox=(14.28, 40.32, 14.46, 40.365)),
    ...           _NetrcFreeSession(), {})
    (None, None, (2033, 803))
    """
    import numpy as np
    from shapely.geometry import box
    from . import utils_envisat, utils_esa_orbit

    bbox = task['bbox']
    footprint = task.get('footprint')
    if bbox is not None and footprint is not None:
        # the footprint in the bbox's frame (-180..180, or 0..360 across 180), no margin
        if not _turned(footprint, 0.5 * (bbox[0] + bbox[2])).intersects(box(*bbox)):
            return 'outside', 'its footprint in the scene index misses the bbox', None
    end = task.get('end')
    end = task['begin'] + _SPAN_MAX if end is None else end
    second = np.timedelta64(1_000_000_000, 'ns')
    epoch = np.datetime64('1970-01-01T00:00:00', 'ns')
    first = epoch + int(round((task['begin'] + _WINDOW[0]) * 1e9)) * np.timedelta64(1, 'ns')
    last = epoch + int(round((end + _WINDOW[1] + task.get('begin_late', 0.0)) * 1e9)) * np.timedelta64(1, 'ns')
    try:
        vectors = utils_esa_orbit.orbit_vectors(task['satellite'], first, last, session=session, cache=cache)
    except ValueError as e:
        return 'no_orbit', str(e), None
    if bbox is None:
        return None, None, None
    orbit = utils_envisat.orbit_dict(vectors)
    day = np.datetime64(orbit['date'], 'D').astype('datetime64[ns]')
    time0 = (first - day) / second
    span = (last - first) / second
    # the bbox's own extent on the scene: the most lines (the largest PRF of the swath) and the range samples
    prf_max = _PRF_MAX[task['satellite']][task['swath']]
    image = dict(lines=int(np.ceil(span * prf_max)) + 1, pixels=1, time=time0, prf=prf_max, near_range=0.0, date=orbit['date'])
    try:
        extent = utils_envisat.bbox_extent(orbit, image, _RANGE_RATE[task['satellite']], bbox, _HEIGHTS, clip=False)
    except ValueError:
        # the bbox reaches beyond the orbit's span with a part only: the crop decides
        extent = None
    return None, None, extent


def _fetch_scene(task):
    """
    Download one scene of ESA.download: its header by Range, the precise orbit of the served scene
    (utils_esa_orbit.orbit_vectors), the line window of the bbox (utils_envisat.aoi_window; the whole product without a
    bbox), and the crop file (the bytes of utils_envisat.crop) written through a temporary file of its own
    (utils_files.write_atomic: renamed when complete, removed when the write fails, a stale one never read).
    The crop is written in blocks, never held in memory whole: the records i and j are read first by Range (their times are in
    the rewritten header, utils_envisat.crop_header), the header is written, the MDS1 records i..j are read by one Range
    request per block of whole records of at most _BLOCK_BYTES (resumed within the block after a drop) into one buffer
    (_Block) and each block is written in one call, and the precise-orbit dataset (utils_envisat.crop_orbit) ends the file.
    The scene is read by one reader, one block after another, and shown by its own byte bar (tqdm, as the ASF downloads
    do: the total is the scene's records once known, the description the scene's file name without its extension, updated as
    each network read arrives; the bar of a scene that fails is removed); the line of the scene when it is stored (name, MB,
    minutes, MB/s) is written above the bars. The records i and j are read back from the file and must
    equal their first reads. ESA may serve the scene under another name than the one requested: the served product is
    cropped. A served scene that holds less of the bbox than min_pixels lines or range samples (utils_envisat.bbox_extent of
    the bbox clipped to the served product) is not stored: no record is read after the header. From an origin
    (task['origin']) the same ranges are read as the plain files of the cache proxy's paths, the product's size taken from
    its header's TOT_SIZE, and a range the origin does not hold ends the scene as 'not_in_origin'; with task['compress']
    each range is its .gz file, decoded on arrival (_ranged). With a store
    (task['store'], ESA.upload) every read is made as from an origin (the header reads of the origin, the product's size
    from TOT_SIZE when no answer served it, the orbit, the window, the records i and j, every block) and kept in the store
    by _ranged; no crop file, folder, crop header or orbit dataset is made, the blocks are read and dropped, and the scene
    is 'stored' when every read is stored (file: the folder <store>/<collection>/<productId> of its answers).

    A header asked ahead (_ask_header) is taken from the task, with the counters of its reads, and is not asked again; a scene
    whose header read failed ahead gets that failure.

    Parameters
    ----------
    task : dict
        scene (the productId), satellite, url, proxy (optional: True reads every range through the cache proxy, url then
        <proxy>/<collection>/<productId>, and session a plain one with no sign-in; _ranged), origin (optional: True reads
        every range from the origin of ESA.download, url then <origin>/<collection>/<productId>, session a plain one with
        no sign-in; _ranged), store (optional: the folder of ESA.upload, with collection; _ranged), compress (optional:
        from an origin the .gz files, with a store the .gz keys; _ranged; default False), path (the file), bbox (or None),
        session, account (optional; _ranged), retries, timeout_second, wait (seconds of 202 processing accepted), head and
        state (optional: the header bytes and the counters of _ask_header) or refused (its failure: the status and the
        reason), min_pixels (the smallest overlap of the bbox and the served scene stored, lines and range samples:
        _MIN_CROP_PIXELS), debug, position (optional: the tqdm
        position of the scene's byte bar, its index modulo the parallel scenes plus 1 in a parallel download; default None).

    Returns
    -------
    dict
        scene, status ('stored', 'no_orbit', 'no_aoi', 'small', 'not_served', 'not_in_origin' (from an origin, its
        HTTP 404: _NotInOrigin) or 'failed', the last also for a product ESA cannot serve through the proxy,
        _ProductError), reason (None or the text of the reason),
        requested (whether a product request was sent), served (the served product's name), lines ((i, j) or None),
        gets, bytes (read from ESA), seconds, file (the file stored or None).

    Examples
    --------
    >>> _fetch_scene(task)['status']
    'stored'
    """
    import os
    import time
    from . import utils_envisat, utils_esa_orbit
    from tqdm.auto import tqdm
    from .utils_files import write_atomic

    t0 = time.monotonic()
    out = dict(scene=task['scene'], status='failed', reason=None, requested=False, served=None, lines=None, file=None)
    state = task.get('state') or dict(gets=0, bytes=0, waited=0.0, total=None)
    try:
        out['requested'] = True
        if 'refused' in task:
            # the header read failed ahead
            out['status'], out['reason'] = task['refused']
            return out
        head = bytearray(task.get('head', b''))
        size = _HEAD_BYTES
        while True:
            _ranged(task, len(head), size, head, state)
            try:
                header = utils_envisat.read_header(bytes(head))
                break
            except ValueError:
                # a header longer than the bytes read: read it again, twice as long (at most 4 MB); an upload makes the
                # reads of an origin
                if task.get('origin') or task.get('store') is not None:
                    # an origin serves no total: the products are far larger than 4 MB, the same requests as the proxy's
                    if size >= (4 << 20):
                        raise
                    size = 2 * size
                    continue
                if size >= state['total'] or size >= (4 << 20):
                    raise
                size = min(2 * size, state['total'])
        out['served'] = header['mph'].get('PRODUCT')
        if task.get('origin') or (task.get('store') is not None and state['total'] is None):
            # the product's size from its header: the check against a served total is the proxy and direct routes' only
            # (an upload whose header reads were all stored has no served total)
            state['total'] = header['mph']['TOT_SIZE']
        if header['mph']['TOT_SIZE'] != state['total']:
            raise IOError(f'{task["url"]}: TOT_SIZE {header["mph"]["TOT_SIZE"]} of {out["served"]} is not the served '
                          f'size {state["total"]}')
        main = header['main']
        try:
            orbit = utils_esa_orbit.orbit_vectors(task['satellite'], main['first_time'], main['last_time'])
        except ValueError as e:
            out.update(status='no_orbit', reason=str(e))
            return out
        if task['bbox'] is None:
            window = (0, main['lines'] - 1)
        else:
            window = utils_envisat.aoi_window(header, task['bbox'], orbit)
            if window is None:
                out.update(status='no_aoi', reason=f'its served scene {out["served"]} holds no line of the bbox')
                return out
            # the part of the bbox the served scene holds: a smaller one is practically an empty crop
            held = utils_envisat.bbox_extent(utils_envisat.orbit_dict(orbit), utils_envisat.product_image(header),
                                             main['range_sampling_rate'], task['bbox'], _HEIGHTS, clip=True)
            minimum = task['min_pixels']
            if held[0] < minimum or held[1] < minimum:
                out.update(status='small', reason=f'its served scene {out["served"]} holds {held[0]} lines and {held[1]} range '
                                                  f'samples of the bbox, under the minimum {minimum} x {minimum}')
                return out
        i, j = window
        out['lines'] = window
        mds1 = header['mds1']
        size = mds1['dsr_size']
        start, stop = mds1['offset'] + i * size, mds1['offset'] + (j + 1) * size
        # the records i and j: their times are in the header, which is written before the records
        first = bytearray()
        _ranged(task, start, start + size, first, state)
        last = first
        if j > i:
            last = bytearray()
            _ranged(task, stop - size, stop, last, state)
        store = task.get('store')
        if store is None:
            crop_head = utils_envisat.crop_header(bytes(head[:header['size']]), i, j, bytes(first), bytes(last), orbit)
            crop_tail = utils_envisat.crop_orbit(orbit)
        records = stop - start
        # the records per block
        step = max(1, _BLOCK_BYTES // size)
        if store is None:
            os.makedirs(os.path.dirname(task['path']), exist_ok=True)

        def write(tmp):
            # a stale temporary file is overwritten; tmp None (an upload): the blocks are read, no file
            buffer = bytearray(min(step * size, records))
            code = os.path.splitext(os.path.basename(task['path']))[0]
            with tqdm(total=records, unit='B', unit_scale=True, desc=code, position=task.get('position'), leave=True,
                      dynamic_ncols=False, ncols=80, mininterval=0.3, smoothing=0) as bar:
                state['tick'] = bar.update
                try:
                    if tmp is None:
                        # every block read as by a download, kept in the store by _ranged, its bytes dropped
                        for a in range(start, stop, step * size):
                            block = _Block(buffer, min(step * size, stop - a))
                            _ranged(task, a, a + block.size, block, state)
                        return
                    with open(tmp, 'wb') as f:
                        f.write(crop_head)
                        for a in range(start, stop, step * size):
                            block = _Block(buffer, min(step * size, stop - a))
                            _ranged(task, a, a + block.size, block, state)
                            f.write(block.view())
                        f.write(crop_tail)
                except BaseException:
                    # a scene that fails leaves no partial bar
                    bar.leave = False
                    raise
                finally:
                    state.pop('tick')
            # the records i and j written are the ones the header was written for
            with open(tmp, 'rb') as f:
                f.seek(len(crop_head))
                written_first = f.read(size)
                f.seek(len(crop_head) + records - size)
                written_last = f.read(size)
            if (written_first, written_last) != (bytes(first), bytes(last)):
                raise IOError(f'{task["url"]}: the records of lines {i + 1} and {j + 1} differ between two reads')

        if store is not None:
            # an upload: every read stored, no file
            write(None)
            out.update(status='stored', file=os.path.join(store, task['collection'], task['scene']))
            seconds = time.monotonic() - t0
            tqdm.write(f'ESA scene {task["scene"]}: stored, {state["bytes"] / 1e6:.1f} MB read in {seconds / 60:.1f} min, '
                       f'{state["bytes"] / 1e6 / max(seconds, 1e-9):.2f} MB/s')
            return out
        write_atomic(task['path'], write)
        out.update(status='stored', file=task['path'])
        seconds = time.monotonic() - t0
        tqdm.write(f'ESA scene {task["scene"]}: {os.path.getsize(task["path"]) / 1e6:.1f} MB in {seconds / 60:.1f} min, '
                   f'{state["bytes"] / 1e6 / max(seconds, 1e-9):.2f} MB/s')
    except Exception as e:
        out['status'], out['reason'] = _failure(e)
    finally:
        # the scene's own session keeps no connection after the scene
        task['session'].close()
        out.update(gets=state['gets'], bytes=state['bytes'], seconds=round(time.monotonic() - t0, 1))
    return out


def _failure(error):
    """
    The status and the reason of a scene whose reads failed.

    Parameters
    ----------
    error : Exception
        The failure of _ranged or _fetch_scene.

    Returns
    -------
    tuple of str
        The status ('not_served', 'not_in_origin' or 'failed') and the reason, one line.

    Examples
    --------
    >>> _failure(_NotServed('ESA did not serve it'))
    ('not_served', 'ESA did not serve it')
    """
    status = 'not_served' if isinstance(error, _NotServed) else 'not_in_origin' if isinstance(error, _NotInOrigin) else 'failed'
    return status, ' '.join(str(error).splitlines()) or type(error).__name__


def _ask_header(task):
    """
    Read the first _HEAD_BYTES of a scene's product ahead of its transfer, the wait for ESA's processing included (_ranged).

    Parameters
    ----------
    task : dict
        The scene's task (_fetch_scene).

    Returns
    -------
    dict
        The same task with head (the bytes) and state (the counters of the reads), or with refused (_failure) and state when
        the read failed.

    Examples
    --------
    >>> len(_ask_header(task)['head'])
    65536
    """
    head, state = bytearray(), dict(gets=0, bytes=0, waited=0.0, total=None)
    try:
        _ranged(task, 0, _HEAD_BYTES, head, state)
        task['head'] = bytes(head)
    except Exception as e:
        task['refused'] = _failure(e)
    # no connection stays open while the scene waits for its transfer: one per scene would reach the limit of open files
    task['session'].close()
    task['state'] = state
    return task


def _headers_ahead(tasks, limit=None):
    """
    The scenes' tasks as they become ready to transfer: their headers are asked in the order of the scenes, _AHEAD at once, by
    threads of this process (_ask_header), and each task comes when its header is read or has failed. ESA processes a product
    on its first request, so it prepares the next scenes while the transfers of the ready ones run.

    ESA counts the products of an account per day and collection: with limit, the scenes after the first limit of their
    collection are not asked ahead; they come last, without a header, and are asked when their transfer starts.

    Closing the generator before its end leaves no thread that polls on: a waiting one ends at its next answer.

    Parameters
    ----------
    tasks : list of dict
        The tasks of the scenes (_fetch_scene).
    limit : int or None, optional
        The scenes of a collection asked ahead at most. Default None, all of them.

    Yields
    ------
    dict
        A task of tasks.

    Examples
    --------
    >>> [task['scene'] for task in _headers_ahead(tasks)]
    """
    from multiprocessing.pool import ThreadPool

    ahead, later, counts = [], [], {}
    for task in tasks:
        counts[task['collection']] = counts.get(task['collection'], 0) + 1
        (ahead if limit is None or counts[task['collection']] <= limit else later).append(task)
    pool = ThreadPool(min(_AHEAD, len(ahead)))
    try:
        yield from pool.imap_unordered(_ask_header, ahead)
        yield from later
    except BaseException:
        # stopped: no more wait for the scenes that ESA still processes
        for task in ahead:
            task['wait'] = 0
        raise
    finally:
        pool.terminate()


def _transfers(ready, workers, backend, bar):
    """
    Download the scenes as they become ready (_fetch_scene), at most workers at once: with one worker in the calling thread,
    else in processes (loky) or threads. A scene that waits for ESA holds no worker. A failure or an interrupt stops the
    worker processes.

    Parameters
    ----------
    ready : iterable of dict
        The tasks, as they become ready (_headers_ahead).
    workers : int
        The scenes downloaded at once.
    backend : str
        'loky' or 'threading'.
    bar : tqdm
        The bar of the call, one step per finished scene.

    Returns
    -------
    list of dict
        The results of _fetch_scene, in the order in which the scenes became ready.

    Examples
    --------
    >>> _transfers(_headers_ahead(tasks), 3, 'loky', tqdm(total=len(tasks)))
    """
    from concurrent.futures import ThreadPoolExecutor
    from threading import Semaphore
    from joblib.externals.loky import get_reusable_executor

    results, futures, counted = [], [], Semaphore(0)
    if workers == 1:
        for task in ready:
            results.append(_fetch_scene(task))
            bar.update()
        return results

    def done(future):
        bar.update()
        counted.release()

    # the idle processes stay for the next scene, as joblib keeps them
    pool = get_reusable_executor(max_workers=workers, timeout=300) if backend == 'loky' else ThreadPoolExecutor(workers)
    try:
        for k, task in enumerate(ready):
            # each scene has its own byte bar below the call's bar (position 0), at its index modulo the workers (two scenes
            # running at once may share a line now and then)
            task['position'] = k % workers + 1
            futures.append(pool.submit(_fetch_scene, task))
            futures[-1].add_done_callback(done)
        results = [future.result() for future in futures]
        for _ in futures:
            # a result may come before its step of the bar
            counted.acquire()
    except BaseException:
        pool.shutdown(**(dict(kill_workers=True) if backend == 'loky' else dict(wait=False, cancel_futures=True)))
        raise
    # the idle processes keep their memory: stop them
    pool.shutdown()
    return results


class ESA:
    """
    Envisat ASAR and ERS-1/ERS-2 SAR single-look complex scenes (ASA_IMS_1P, SAR_IMS_1P) of the ESA (A)SAR Online Dissemination
    service.

    ESA.search needs no account. Downloads without an account go through the cache proxy esar-cache-esa.insar.dev
    (_ESA_CACHE_PROXY); with an ESA EO Sign In account they sign in to ESA directly.
    """

    def __init__(self, username=None, password=None):
        """
        Keep the ESA EO Sign In account of the downloads; no network call is made. Without an account (username and
        password both None) the downloads without an origin go through the cache proxy esar-cache-esa.insar.dev, and
        ESA.download prints the NOTE line then.

        Parameters
        ----------
        username : str, optional
            ESA EO Sign In username. ESA.search needs none; without one the downloads use the cache proxy.
        password : str, optional
            ESA EO Sign In password.

        Examples
        --------
        >>> ESA(username=None, password=None)
        """
        self.username = username
        self.password = password

    @staticmethod
    def _parse_id(productId):
        """
        The fields of a productId, the ID that the download takes.

        Parameters
        ----------
        productId : str
            Such as 'SAR_IMS_1PNESA19960227_211738_00000015G154_00129_24165_0000'. The 1,488 delivery records of the cached
            catalogue whose centre field is REOD instead of NESA (all created in 2025, 28-30 s long; the scene index leaves them
            out) have the same fields and are read as well.

        Returns
        -------
        dict
            collection ('ASA_IMS_1P' or 'SAR_IMS_1P'), platform ('ENVISAT', 'ERS-1', 'ERS-2'), start (datetime, UTC), orbit,
            track, phase, cycle (int), duration (seconds, int) and centre ('NESA' and the like, or 'REOD'). ERS-2 is told from
            ERS-1 by its phases: A or B from 1995 on, and X.

        Raises
        ------
        ValueError
            For a malformed ID.

        Examples
        --------
        >>> ESA._parse_id('ASA_IMS_1PNESA20080116_204713_000000152065_00129_30744_0000')['platform']
        'ENVISAT'
        """
        from datetime import datetime, timezone
        match = _ID.match(productId) if isinstance(productId, str) else None
        try:
            start = datetime.strptime(match['date'] + match['time'], '%Y%m%d%H%M%S').replace(tzinfo=timezone.utc)
        except (TypeError, ValueError):
            raise ValueError(f'Malformed ESA productId {productId!r}: expected such as '
                             f'SAR_IMS_1PNESA19960227_211738_00000015G154_00129_24165_0000.') from None
        phase = match['phase']
        if match['collection'] == 'ASA_IMS_1P':
            platform = 'ENVISAT'
        elif phase == 'X' or (phase in 'AB' and start.year >= 1995):
            platform = 'ERS-2'
        else:
            platform = 'ERS-1'
        return dict(collection=match['collection'], platform=platform, start=start, orbit=int(match['orbit']),
                    track=int(match['track']), phase=phase, cycle=int(match['cycle']), duration=int(match['duration']),
                    centre=match['centre'])

    @staticmethod
    def _parse_code(code):
        """
        The fields of a scene code of the scene index (ERSorbits README "Names"): ENV_|ER1_|ER2_<track>_<frame:04d>_<swath>_
        <YYYYMMDD>_<pol>, the track field <track:03d> on the 35-day grids (Envisat phase 2, ERS-1 phases C, R and G, ERS-2 phase
        A) and <phase><track:04d> on the others (_field).

        Parameters
        ----------
        code : str
            Such as 'ER1_E2117_2777_IS2_19940503_VV'.

        Returns
        -------
        dict
            prefix, track (the code's field), frame (int), swath, date, polarization.

        Raises
        ------
        ValueError
            For a malformed code, or a 5-character track field whose phase letter is not a grid of the satellite with a
            phase-letter track (a 35-day phase takes a 3-digit track).

        Examples
        --------
        >>> ESA._parse_code('ENV_129_0819_IS2_20080116_VV')['frame']
        819
        """
        match = _CODE.match(code) if isinstance(code, str) else None
        if match is None:
            raise ValueError(f'Malformed ESA scene code {code!r}: expected such as ENV_129_0819_IS2_20080116_VV.')
        out = match.groupdict()
        out['frame'] = int(out['frame'])
        if len(out['track']) == 5:
            grid = _GRIDS.get((_SATELLITE[out['prefix']], out['track'][0]))
            if grid is None or grid[2]:
                raise ValueError(f'Malformed ESA scene code {code!r}: phase {out["track"][0]!r} is not an orbit grid of '
                                 f'{_SATELLITE[out["prefix"]]} with a phase-letter track.')
        return out

    @staticmethod
    def _path(basedir, code):
        """
        The file of a scene: <basedir>/<folder>/<code>.<N1|E1|E2>, one folder per granule, the slot that holds the code's frame,
        18 x (frame // 18) + 9 (ERSorbits README "Names": a scene off the grid lies in the folder of the slot that holds its
        centre):
        - a 3-digit track (the 35-day phases, where ERS-1 and ERS-2 share their ground tracks): ERS_<track>_<slot>_<swath>, shared by
          both satellites (on the cached records the ERS-2 footprints of the 35-day phase A lie 0.03-0.10 degree east of
          the ERS-1 footprints of the same track in the archive records, a catalogue artefact, and within 0.02 degree in the delivery
          records, against a track spacing of 0.72 degree);
        - a phase letter plus a track (every other phase): the satellite's own folder, ER1_<phase><track>_<slot>_<swath> or
          ER2_<phase><track>_<slot>_<swath> (ERS-1 phase B and ERS-2 phase B of one track number are ground tracks 0.67 degree apart);
        - Envisat: ENV_<track>_<slot>_<swath> (Envisat and ERS-2 share the 35-day track numbers).

        Parameters
        ----------
        basedir : str
            The download folder.
        code : str
            The scene code (ESA._parse_code).

        Returns
        -------
        str

        Examples
        --------
        >>> ESA._path('data', 'ER1_129_0819_IS2_19960227_VV')
        'data/ERS_129_0819_IS2/ER1_129_0819_IS2_19960227_VV.E1'
        >>> ESA._path('data', 'ENV_129_0815_IS2_20050824_VV')
        'data/ENV_129_0819_IS2/ENV_129_0815_IS2_20050824_VV.N1'
        """
        import os
        info = ESA._parse_code(code)
        shared = info['prefix'] != 'ENV' and len(info['track']) == 3
        slot = 18 * (info['frame'] // 18) + 9
        folder = f'{"ERS" if shared else info["prefix"]}_{info["track"]}_{slot:04d}_{info["swath"]}'
        return os.path.join(basedir, folder, code + _EXTENSION[info['prefix']])

    @staticmethod
    def _existing(basedir, code):
        """
        The complete crop file of a scene in basedir, found by its code with no request: the file ESA._path names, when its header
        is complete (_complete: its MPH TOT_SIZE equals the file size and its 19th DSD is the precise orbit).

        Parameters
        ----------
        basedir : str
            The download folder.
        code : str
            The scene's code (ESA.search's code).

        Returns
        -------
        str or None
            The file, or None when it is absent or not complete.

        Examples
        --------
        >>> ESA._existing('data', 'ENV_129_0819_IS2_20080116_VV')
        """
        path = ESA._path(basedir, code)
        return path if _complete(path) is not None else None

    def download(self, basedir, scenes, bbox=None, session=None, n_jobs=None, joblib_backend='loky', skip_exist=True,
                 retries=30, timeout_second=3, debug=False, origin=None, compress=False, *, _store=None):
        """
        Download Envisat and ERS scenes from the ESA (A)SAR Online Dissemination service, cropped to a bbox, with the precise
        orbit embedded.

        The scenes are named by the scene index (https://ersorbits.insar.dev/, its README, section "Scene index") as ESA.search
        lists them: the search's rows, their sceneName values (the productIds of the archive records) or their codes. Each is
        stored as one file, <basedir>/<folder>/<code>.<N1|E1|E2>, the folder the slot that holds the code's frame (ESA._path):
        ENV_129_0819_IS2/ENV_129_0819_IS2_20080116_VV.N1, ERS_129_0819_IS2/ER1_129_0819_IS2_19960227_VV.E1 (the 35-day ERS tracks
        share their folders), ER1_E1672_2655_IS2/... for the other ERS phases; an off-grid scene or an ERS extra record lies in the
        folder of the slot that holds its own frame (ENV_129_0819_IS2/ENV_129_0815_IS2_20050824_VV.N1).
        - Given the search's rows (a DataFrame with sceneName and code): each scene is stored under its row's code, with no index
          read; the row's startTime, stopTime and geometry (its footprint) serve the checks before the request.
        - Given codes: the code's band file of the index (<MISSION>/scenes/tracks/<track>/<180 x (frame // 180)>.csv) gives its
          row: the productId, the begin, the end and the footprint. A code of a phase the index skips (its track field's phase
          letter, ERS-1 E and F or ERS-2 X, or an ERS-1 3-digit track dated before phase C, phase R) is refused with no read.
        - Given productIds: the track of the productId's orbit by the index's naming rule (README "Names": the phase's track
          count and constant) gives the track's band files, read until the row is found; then the last band of the previous
          orbit's track and the first of the next one's (a scene moved across the ascending node).
        A code or productId that no row of the index holds (a phase without repeat passes, an orbit the index leaves out, a scene
        without an orbit, or a record not in ESA's catalogue) refuses the call with one ValueError before any product request.
        The index files read are kept for the process. When the scenes hold two records of one code (the data ESA catalogued
        twice, README "Every granule listed"), the one with the earliest begin is downloaded (on a tie the smaller productId) and
        the other is not stored, with a WARNING: one file per code.

        Before any product request, with a bbox, the scene's footprint (the index's prediction of its product over the lines
        ESA delivers) must meet the bbox, with no margin; a footprint that misses it skips the scene with no request (rows
        given without geometry are not checked here: the crop decides). Then the precise orbit of ESA's sensing window of the
        row inside a data take, [begin - 1.5 s, end + 2.5 s] (_WINDOW, README "Footprints"; for every kind of row;
        a row without its end: begin + 15.1 s, the longest row), is read from ersorbits.insar.dev (no ESA request): a refused
        orbit skips the scene with no product request. On each scene left, the bbox's own extent is
        taken on the same orbit (utils_envisat.bbox_extent): in lines at the largest PRF measured for the satellite and swath
        (_PRF_MAX), in range samples at its range sampling rate (_RANGE_RATE). When it is under 512 lines or 512 range samples
        (_MIN_CROP_PIXELS) on any of them, the call is refused with one ValueError before any product request, file or folder:
        a smaller crop is practically empty and cannot be processed, and the bbox is not enlarged. ESA.search has no such
        minimum. The crop's lines are then taken from the served header, as below.

        Without an account (ESA() and no session) every product read goes through the cache proxy esar-cache-esa.insar.dev
        (_ESA_CACHE_PROXY), which signs in to ESA with its own account (a NOTE line says so when a scene is requested): no
        sign-in here, each read the block
        <proxy>/<collection>/<productId>/<offset>/<length>.bin of the same byte range as the direct route, the product's
        size from the proxy's X-Upstream-Range. A product ESA cannot serve (the proxy's HTTP 502 carrying ESA's HTTP 500,
        "ERROR The requested product ...") is not retried: its scene is not stored, with one WARNING line naming it. With
        ESA(username, password) each product is requested with that account: a browser-like sign-in to the service at the
        start of the call, unless session is given, and again for a scene when ESA no longer accepts its session (the scene
        goes on from the bytes already read); the account is never read from ~/.netrc. ESA processes a scene on its first request
        (HTTP 202 with Retry-After, 1.7-17 min measured; the ERS extra records 2-3 min; through the proxy the median waits
        were 3-10 min) and keeps it; the scene is asked again after the Retry-After of the answer, at least 30 s later, and
        the wait is capped at 30 minutes per scene. The headers of the next scenes are asked ahead, 8 at once in the order of
        the scenes, while n_jobs scenes are transferred: ESA prepares the products in parallel, and a scene is transferred
        when its header is read (_headers_ahead). With an account, at most 20 scenes per collection are asked ahead, ESA's daily
        limit; the others are asked when their transfer starts. ESA serves the scene of a 15 s archive record as its 18 s
        scene, under
        another name (the served name is the PRODUCT field of the file): the served product is cropped. Every direct product
        request is a Range request with Connection: close (ESA drops kept-alive connections),
        and every read is resumed from the last byte read when it fails. Given an origin, every product read is the plain
        file of the cache proxy's path at the origin, with no sign-in and no request to ESA.

        The file is the Envisat format of the product (MPH, SPH, DSDs, ADS, MDS1) with the MDS1 line records of the bbox,
        unchanged: the lines of the transform's UTM grid of the bbox at every height from -500 to 9000 m, from the precise
        orbit, rounded outward to multiples of 512 lines of the product (utils_envisat.aoi_window), all range samples; the
        whole product without a bbox. The records are read and written in blocks of at most 64 MiB (one Range request and one
        write per block, as the ALOS-2 and NISAR downloads): a scene is read by one reader, one block after another, and its
        download holds one block in memory; the scenes are downloaded in parallel (n_jobs). The file is written through
        a temporary file of its own (<file>.<process>-<random token>.tmp) and renamed when complete (a failed write removes
        it; a stale one is never read, and removed by a later process), so an interrupted scene is read again from
        its start. The bar of the call counts the scenes done; each scene has its own byte bar (the scene's records, updated
        as each network read arrives) and, when it is stored, one line with its name, MB, minutes and MB/s. Nothing but the
        files of the scenes and their temporary files is written into the folder. The
        header is rewritten for the crop (utils_envisat.crop_header): MPH TOT_SIZE, SPH_SIZE,
        NUM_DSD and NUM_DATA_SETS; SPH FIRST_LINE_TIME and LAST_LINE_TIME; the MAIN PROCESSING PARAMS first and last
        zero-Doppler times, line count and its 5 orbit state vectors, replaced by the precise orbit at their epochs. The
        precise orbit of the scene (utils_esa_orbit.orbit_vectors, from https://ersorbits.insar.dev/: Envisat DORIS GDR-D,
        ERS Delft ODR or ESA PRC, the most recent public set covering the scene) is embedded as a 19th DSD and dataset,
        'PRECISE ORBIT STATE VECTORS', about +-14 min around the scene (Envisat 60 s, ERS 30 s steps), its FILENAME the
        source orbit files (utils_envisat.read_precise_orbit reads it). GMTSAR's envi_slc_decode reads the file.

        A scene is not stored, with a WARNING naming the reason and its code, and the call goes on: its footprint misses the
        bbox (no request); another scene of its code is downloaded (one file per code); its orbit is refused (no orbit, a jump
        between joined arcs, a window
        of the repository's no_orbit.csv, a leap second inside the orbit's nodes; before the request, and again for the
        served scene's times); its served scene holds no line of the bbox; its served scene holds less than 512 lines or
        512 range samples of the bbox (utils_envisat.bbox_extent clipped to the served product, after its header, no
        record read); ESA does not serve it within 30 minutes; it fails after its attempts; ESA cannot serve it (through
        the proxy). One WARNING line counts the scenes not stored with their reasons. One line counts the product
        requests of the call per collection: with an account (or a session), with ESA's limit for a standard account, 20
        L1 products per day and collection (no counter is shown by ESA); through the cache proxy, marked as such and
        with no limit quoted (through the proxy's one account the headers of 437 Envisat and
        445 ERS products were read with no refusal). The same line counts the scenes skipped with no request, apart: those whose
        footprint misses the bbox and those with a refused orbit (the WARNING line counts the same two kinds).

        Parameters
        ----------
        basedir : str
            Output directory.
        scenes : str, list or geopandas.GeoDataFrame
            The sceneName values of ESA.search, such as 'ASA_IMS_1PNESA20080116_204713_000000152065_00129_30744_0000', or its
            codes, such as 'ENV_129_0819_IS2_20080116_VV' (one name, a list or a newline-separated string of them, both kinds
            mixed), or the search's rows: with a code column, each scene is stored under its row's code (a code of another
            satellite or date than the scene's is refused); its startTime and stopTime are the begin and the end of the checks
            before the request (without startTime, the productId's start and one second more; without stopTime, the begin and
            15.1 s) and its geometry the footprint checked against the bbox (without geometry, none).
        bbox : tuple or None, optional
            (west, south, east, north) in WGS84 degrees. A scene whose footprint misses it is not stored. None downloads the
            whole products. Default None.
        session : requests.Session, optional
            A signed-in session; None signs in with ESA(username, password), or uses the cache proxy without an account. When
            ESA no longer accepts it, the account of ESA(username, password), if given, signs in again. Default None.
        n_jobs : int or None, optional
            Scenes transferred at once, at most two per CPU this process may use (HTTP.download_jobs); negative values follow
            joblib. None uses 3 (the count measured without a slower connection). debug=True downloads one after another.
        joblib_backend : str, optional
            'loky' transfers the scenes in worker processes, 'threading' in threads of this process. Default 'loky'.
        skip_exist : bool, optional
            True skips a scene whose file exists complete (its MPH TOT_SIZE equals the file size and its 19th DSD is the
            precise orbit) with no sign-in and no product request: the file named by its code (ESA._existing; given a
            productId, its code is read from the index first; given rows or codes, no request at all). False downloads every
            scene again. Default True.
            A file is skipped whatever its crop. One WARNING names the files whose lines do not cover the part of the bbox that
            their product can hold: skip_exist=False rewrites them for this bbox. The files alone tell it, with no request
            (_covers); a crop that ends where its product ends is not named. Without a bbox the lines are not compared.
        retries : int, optional
            Attempts of each request, the first one included; 0 makes one attempt, as 1 does (HTTP.attempts); for the product
            reads the attempts without a byte. A failure a retry cannot change (HTTP.final) is not retried. The 202 waits are
            not attempts, and neither is a product request that fails after reading bytes (the next one asks only for the
            bytes not read yet, _ranged). Default 30.
        timeout_second : int, optional
            Seconds between attempts. Default 3.
        debug : bool, optional
            Print every attempt and wait. Default False.
        origin : str or None, optional
            A location that holds, as plain files, exactly the cache proxy's requests of the same scenes and bbox:
            'https://host[/prefix]', or a bare host such as 'esar-cache-r2.insar.dev' (https:// is added). Every product
            read is then the file <origin>/<collection>/<productId>/<offset>/<length>.bin (the header, the first and last
            records and the blocks, the same requests as through the cache proxy), with no sign-in and no account
            (ESA(username, password) is ignored); the scene index reads, skip_exist and the checks before the request are
            as without it. A scene the origin does not hold (HTTP 404) is not stored, as 'not_in_origin', with no ESA request;
            another call without origin downloads such scenes from ESA, skip_exist skipping the stored ones. Not with a
            session. None reads from the cache proxy or ESA as above. Default None.
        compress : bool, optional
            True reads the origin's compressed files (as ESA.upload(..., compress=True) stores them): every product read
            is the file <origin>/<collection>/<productId>/<offset>/<length>.bin.gz, asked whole (no Range header,
            Accept-Encoding: identity) and decoded on arrival (gzip); the decoded bytes are the answer, of exactly its
            length (a gzip error, data after the gzip member or another decoded length fails the attempt, retried as a
            dropped transfer: a cut transfer is asked again whole and its decoded bytes already read are skipped). The
            byte bar counts the decoded bytes. Needs origin. Default False.
        _store : str or None, optional
            Internal, the store mode of ESA.upload (not for a direct call): the folder every product answer is kept in
            under its request path, no file written. Default None.

        Returns
        -------
        pandas.DataFrame or None
            The files stored by this call (sceneName, code, file), or None when none is.

        Raises
        ------
        ValueError
            Before any request: no scene, a malformed sceneName or code, a row's code of another satellite or date, one scene
            given with two codes, a malformed bbox, an origin with another scheme than http or https or together with a
            session, compress=True without origin, or a joblib_backend other than loky and threading. Before any product
            request: a code or productId
            that no row of the scene index holds (after the index reads); a bbox under 512 x 512 radar pixels on a scene to
            request (after the precise-orbit checks). A refused sign-in (with an account).

        Examples
        --------
        >>> # no account: through the cache proxy
        >>> esa = ESA()
        >>> # one Envisat scene, the lines of a bbox of about 15 x 5 km at the middle of its served product, at most 2,033 lines
        >>> # and 803 range samples (a bbox of 5 x 4.4 km there, at most 1,362 lines and 297 range samples, is refused)
        >>> esa.download('data', 'ASA_IMS_1PNESA20080116_204713_000000152065_00129_30744_0000', bbox=(14.28, 40.32, 14.46, 40.365))
        >>> # the same scene by its code
        >>> esa.download('data', 'ENV_129_0819_IS2_20080116_VV', bbox=(14.28, 40.32, 14.46, 40.365))
        >>> # the rows of a search
        >>> esa.download('data', ESA.search(geometry=AOI, startTime='2008-01-01', stopTime='2008-12-31'), bbox=AOI.bounds)
        >>> # the same rows read from an origin that holds the cache proxy's requests
        >>> esa.download('data', rows, bbox=AOI.bounds, origin='https://esar-cache-r2.insar.dev')
        >>> # the same rows read from an origin that holds the compressed answers of ESA.upload(..., compress=True)
        >>> esa.download('data', rows, bbox=AOI.bounds, origin='https://esar-cache-r2.insar.dev', compress=True)
        """
        import contextlib
        import copy
        import time
        import pandas as pd
        from tqdm.auto import tqdm
        from .HTTP import attempts, download_jobs

        # _store (private, used by ESA.upload): a folder that receives every product answer of the reads below under the
        # path download(origin=...) asks, and no file; every scene is requested (no skip-exist check), through the cache
        # proxy or the origin, with no ESA session and no account

        # every check before any request or folder
        attempts(retries)
        given = {}
        if hasattr(scenes, 'columns') and 'sceneName' in scenes.columns:
            if 'code' in scenes.columns:
                # the search's rows: their codes and folders are taken as they are
                for _, row in scenes.iterrows():
                    item = {key: row[key] for key in ('code', 'startTime', 'stopTime', 'geometry') if key in scenes.columns}
                    name = row['sceneName'].strip() if isinstance(row['sceneName'], str) else row['sceneName']
                    if name in given and given[name]['code'] != item['code']:
                        raise ValueError(f'ESA scene {name} is given with two codes: {given[name]["code"]}, {item["code"]}.')
                    given[name] = item
            scenes = scenes['sceneName'].tolist()
        elif isinstance(scenes, str):
            scenes = scenes.split('\n')
        elif hasattr(scenes, 'tolist'):
            scenes = scenes.tolist()
        elif not isinstance(scenes, (list, tuple)):
            raise ValueError(f'ESA scenes {type(scenes).__name__}: give the sceneName values or the codes of ESA.search.')
        scenes = list(dict.fromkeys(s.strip() if isinstance(s, str) else s for s in scenes if not isinstance(s, str) or s.strip()))
        if not scenes:
            raise ValueError('No ESA scene to download: give the sceneName values or the codes of ESA.search.')
        # a code of the index (ESA._parse_code) or a productId (ESA._parse_id): a malformed name raises
        codes = [name for name in scenes if name not in given and isinstance(name, str) and _CODE.match(name)]
        for name in codes:
            ESA._parse_code(name)
        infos = {name: ESA._parse_id(name) for name in scenes if name not in codes}
        for scene, item in given.items():
            # a row's code names the scene's satellite and date (its track may differ from the productId's: the index derives
            # the track from the orbit, README "Names")
            code, info = ESA._parse_code(item['code']), infos[scene]
            if code['prefix'] != _PREFIX[info['platform']] or code['date'] != f'{info["start"]:%Y%m%d}':
                raise ValueError(f'ESA scene {scene}: its code {item["code"]} names another satellite or date.')
        bbox = _bbox(bbox)
        if _store is not None:
            # upload: the cache proxy or the origin, never an ESA session; every scene requested, whatever skip_exist is
            if session is not None:
                raise ValueError('ESA upload reads through the cache proxy or an origin, with no ESA session.')
            skip_exist = False
        if origin is not None:
            # 'https://host[/prefix]' or a bare host (https:// added), with no trailing '/'
            text = origin.strip().rstrip('/') if isinstance(origin, str) else ''
            text = text if '://' in text else f'https://{text}'
            scheme, _, host = text.partition('://')
            if scheme.lower() not in ('http', 'https') or not host.strip('/'):
                raise ValueError(f'ESA origin {origin!r}: give https://host[/prefix] or a bare host.')
            if session is not None:
                raise ValueError('ESA origin and session cannot be given together.')
            origin = text
        if compress and origin is None and _store is None:
            # the compressed answers are the files of an origin (an upload with compress reads plain answers, stores .gz)
            raise ValueError('ESA compress reads .gz files from an origin: give origin.')
        if joblib_backend not in ('loky', 'threading'):
            raise ValueError(f'ESA joblib_backend {joblib_backend!r}: use loky or threading.')
        jobs = download_jobs(_JOBS if n_jobs is None else n_jobs)

        # the rows of the scenes: as given, or from the scene index; a code whose file exists needs no read
        rows = {scene: dict(item) for scene, item in given.items()}
        order = [scene for scene in scenes if scene in given]
        existing = [code for code in codes if skip_exist and ESA._existing(basedir, code) is not None]
        lookup = [name for name in scenes if name not in given and name not in existing]
        if lookup:
            with _NetrcFreeSession() as index_session:
                found, missing = _index_lookup(lookup, lambda path: _index_read(index_session, path))
            if missing:
                listed = '; '.join(f'{name}: {reason}' for name, reason in list(missing.items())[:3])
                more = f'; and {len(missing) - 3} more' if len(missing) > 3 else ''
                counted = '1 ESA scene is' if len(missing) == 1 else f'{len(missing)} ESA scenes are'
                raise ValueError(f'{counted} not in the scene index, nothing was downloaded: {listed}{more}.')
            for name in lookup:
                # a code of two records: the earliest begin, on a tie the smaller productId (README "Every granule listed")
                row = min(found[name], key=lambda r: (_epoch(r['begin']), r['productId']))
                scene = row['productId']
                if scene not in rows:
                    rows[scene] = dict(code=row['code'], startTime=row['begin'], stopTime=row['end'],
                                       geometry=_polygon(row['footprint']))
                    order.append(scene)
                    infos.setdefault(scene, ESA._parse_id(scene))

        # the row's begin, the productId's start (whole seconds) when the row has none; the row's end, None when it has none
        begins, ends = {}, {}
        for scene in order:
            start, stop = rows[scene].get('startTime'), rows[scene].get('stopTime')
            begins[scene] = _epoch(start) if isinstance(start, str) and start else infos[scene]['start'].timestamp()
            ends[scene] = _epoch(stop) if isinstance(stop, str) and stop else None

        # the complete files, found by their codes with no request
        pending = [scene for scene in order if not (skip_exist and ESA._existing(basedir, rows[scene]['code']) is not None)]
        if bbox is not None:
            stored = existing + [rows[scene]['code'] for scene in order if scene not in pending]
            stored = {code: ESA._path(basedir, code) for code in stored}
            short = [path for path in stored.values() if not _covers(path, bbox)]
            if short:
                print(f'WARNING: the stored lines do not cover the bbox in {len(short)} of {len(stored)} existing ESA files: '
                      f'{", ".join(short)}. skip_exist=False rewrites them.')
        if not pending:
            return None
        # no account and no session: every product read goes through the cache proxy, with no sign-in (an upload always
        # does, whatever the account)
        proxy = session is None and (_store is not None or not (self.username and self.password))
        if origin is not None:
            # an origin: every product read from it, with no sign-in and no account
            proxy = False

        reasons, tasks, by_code = {}, [], {}
        for scene in pending:
            by_code.setdefault(rows[scene]['code'], []).append(scene)
        for code, names in by_code.items():
            # one file per code: the earliest begin, on a tie the smaller productId
            taken = min(names, key=lambda scene: (begins[scene], scene))
            for scene in names:
                if scene != taken:
                    reasons[scene] = ('shared', f'{taken} has the same code and is downloaded instead (the earliest begin, on a '
                                                f'tie the smaller productId): one file per code')
        for scene in pending:
            if scene in reasons:
                continue
            row, info = rows[scene], infos[scene]
            start = row.get('startTime')
            geometry = row.get('geometry')
            url = (f'{_ESA_CACHE_PROXY}/{info["collection"]}/{scene}' if proxy
                   else _OADS_URL.format(info['collection'], scene, _EXTENSION[_PREFIX[info['platform']]]))
            tasks.append(dict(scene=scene, satellite=info['platform'], collection=info['collection'], url=url, proxy=proxy,
                              path=ESA._path(basedir, row['code']), bbox=bbox, retries=retries, timeout_second=timeout_second,
                              wait=_PROCESSING_WAIT, min_pixels=_MIN_CROP_PIXELS, debug=debug, begin=begins[scene], end=ends[scene],
                              footprint=geometry if getattr(geometry, 'is_empty', True) is False else None,
                              swath=ESA._parse_code(row['code'])['swath'], compress=bool(compress)))
            if origin is not None:
                tasks[-1].update(url=f'{origin}/{info["collection"]}/{scene}', origin=True)
            if _store is not None:
                # an upload: every read kept in the store, no file (_fetch_scene, _ranged)
                tasks[-1]['store'] = _store
            if not (isinstance(start, str) and start):
                tasks[-1]['begin_late'] = 1.0

        # the footprint and the precise orbit of each scene before its request: a footprint that misses the bbox, or a refused
        # orbit, is skipped with no product request
        skipped, extents = {}, {}
        if tasks:
            cache = {}
            with _NetrcFreeSession() as orbit_session:
                for task in tasks:
                    t0 = time.monotonic()
                    status, reason, extent = _precheck(task, orbit_session, cache)
                    if debug:
                        print(f'ESA {task["scene"]}: footprint and precise orbit check {status or "requested"}'
                              f'{"" if extent is None else f", the bbox {extent[0]} lines x {extent[1]} range samples"} '
                              f'in {time.monotonic() - t0:.1f} s')
                    if status is not None:
                        skipped[task['scene']] = status
                        reasons[task['scene']] = (status, reason)
                    elif extent is not None:
                        extents[task['scene']] = extent
            tasks = [task for task in tasks if task['scene'] not in skipped]
        # a bbox smaller than the minimum crop on a scene to request: one refusal before any product request, file or folder
        small = [(min(extents[task['scene']]), task) for task in tasks
                 if task['scene'] in extents and min(extents[task['scene']]) < _MIN_CROP_PIXELS]
        if small:
            task = min(small, key=lambda item: item[0])[1]
            lines, samples = extents[task['scene']]
            raise ValueError(f'ESA bbox {tuple(float(v) for v in bbox)} is too small to crop: at most {lines} lines and {samples} '
                             f'range samples on scene {task["scene"]} ({task["swath"]}). The minimum is {_MIN_CROP_PIXELS} x '
                             f'{_MIN_CROP_PIXELS} radar pixels: smaller crops cannot be processed, and the bbox is not enlarged '
                             f'automatically. Pass a larger bbox here; a smaller processing bbox can still be passed to the '
                             f'preprocessor. Nothing was downloaded.')

        results = []
        if tasks:
            if proxy:
                # the product reads go through the cache proxy (no account, no session, no origin)
                print("NOTE: Using insar.dev Cache API. Free for non-commercial use; license required for funded academic, institutional, or professional use.")
            if proxy or origin is not None:
                # the proxy signs in to ESA itself, an origin needs no sign-in: a plain session (no ~/.netrc lookup), no
                # account sent
                session = _NetrcFreeSession()
            elif session is None:
                session = _login(self.username, self.password, retries=retries, timeout_second=timeout_second)
            # the account of a new sign-in when ESA no longer accepts the session: the direct route only
            direct = not proxy and origin is None
            account = (self.username, self.password) if direct and self.username and self.password else None
            for task in tasks:
                # a session of its own per scene: the threads and a new sign-in of one scene change no other's cookies
                task['session'], task['account'] = copy.deepcopy(session), account
            if jobs is None or jobs < 1 or debug:
                jobs = 1
            with tqdm(desc='Downloading ESA SLC'.ljust(25), total=len(tasks)) as bar, \
                    contextlib.closing(_headers_ahead(tasks, _QUOTA if direct else None)) as ready:
                found = {result['scene']: result for result in _transfers(ready, min(jobs, len(tasks)), joblib_backend, bar)}
            results = [found[task['scene']] for task in tasks]
        for task, result in zip(tasks, results):
            if debug:
                print(f'ESA {task["scene"]}: {result["status"]}, lines {result["lines"]}, {result["gets"]} requests, '
                      f'{result["bytes"]} bytes in {result["seconds"]} s')
            if result['status'] != 'stored':
                reasons[task['scene']] = (result['status'], result['reason'])

        for scene in pending:
            if scene in reasons:
                print(f'WARNING: ESA scene {scene} ({rows[scene]["code"]}) is not stored: {reasons[scene][1]}.')
        counts = {collection: 0 for collection in dict.fromkeys(infos[scene]['collection'] for scene in pending)}
        for task, result in zip(tasks, results):
            counts[task['collection']] += bool(result['requested'])
        kinds = list(skipped.values())
        # ESA's limit of a standard account applies to the caller's account only: through the cache proxy it is not quoted
        requested = ", ".join(f"{c} {n}" for c, n in counts.items())
        requested = (f'{requested} (through the cache proxy)' if proxy
                     else f'{requested} (ESA allows a standard account {_QUOTA} L1 products per day and collection)')
        if origin is not None:
            # no ESA request: the scenes whose reads the origin answered, per collection
            read = {collection: 0 for collection in counts}
            for task, result in zip(tasks, results):
                read[task['collection']] += bool(result['requested']) and result['status'] != 'not_in_origin'
            requested = f'none; read from the origin {origin}: {", ".join(f"{c} {n}" for c, n in read.items())}'
        print(f'ESA product requests in this call: {requested}; skipped with no request: {kinds.count("outside")} whose footprint '
              f'misses the bbox, {kinds.count("no_orbit")} with a refused orbit.')
        if reasons:
            kinds = [kind for kind, _ in reasons.values()]
            absent = '' if origin is None else f', {kinds.count("not_in_origin")} not in the origin'
            print(f'WARNING: {len(reasons)} of {len(scenes)} ESA scenes {"is" if len(reasons) == 1 else "are"} not stored ({kinds.count("outside")} skipped with no '
                  f'request as their footprint misses the bbox, {kinds.count("shared")} sharing the code of a scene downloaded '
                  f'instead, {kinds.count("no_orbit")} without an orbit, {kinds.count("no_aoi")} '
                  f'without a line of the bbox, {kinds.count("small")} with less than {_MIN_CROP_PIXELS} x {_MIN_CROP_PIXELS} '
                  f'radar pixels of the bbox, {kinds.count("not_served")} not served by ESA within {_PROCESSING_WAIT / 60:g} '
                  f'min, {kinds.count("failed")} failed to download{absent}): '
                  f'{", ".join(s for s in pending if s in reasons)}.')
        stored = [(task['scene'], rows[task['scene']]['code'], result['file'])
                  for task, result in zip(tasks, results) if result['status'] == 'stored']
        if not stored:
            return None
        return pd.DataFrame(stored, columns=['sceneName', 'code', 'file'])

    def upload(self, basedir, scenes, bbox=None, n_jobs=None, joblib_backend='loky', retries=30, timeout_second=3, debug=False,
               origin=None, compress=False):
        """
        Store every answer of the product reads ESA.download makes, as it is, without producing local scenes.

        upload() makes the product reads of download(origin=...) for the same scenes and bbox, with download()'s own code
        (the same scene index reads, checks before the request, header reads, precise orbit, line window of the bbox, records
        and blocks), and stores each answer as it is under basedir/<collection>/<productId>/<offset>/<length>.bin, the path
        that download(origin=...) asks after its base: the header, the first and last records of the bbox's lines and
        every block of the records. It writes no product: no scene folder, no crop file, no rewritten header, no orbit
        dataset (the scene index and the orbits are read from ersorbits.insar.dev as by download, not stored). The file name
        is the only state: <key>.tmp is an incomplete answer, <key> a complete one, written to <key>.tmp and renamed when
        complete; a complete key is never requested again (a repeated call over a complete folder makes no product
        request), and a cut transfer is continued from the bytes of its .tmp (through the cache proxy the next request asks
        from there). Every scene is requested (there is no skip_exist).

        It reads through the cache proxy esar-cache-esa.insar.dev with no account (ESA(username, password) is not used),
        or from origin; a session is refused (ValueError). The folder can be copied to R2 as it is, and read by
        ESA().download(..., origin=<its base URL>), which then makes the same requests and gets the same answers.

        With compress=True each answer is read and kept as above (its bytes in <key>.tmp, a cut transfer continued from
        them) and, when complete, compressed (gzip level 6, mtime 0 and no file name in its header: the same answer gives
        the same bytes) to <key>.gz.tmp, renamed to <key>.gz, and the .tmp removed: the stored keys are <key>.gz and no
        <key> is written (HTTP.Kept). A stored <key>.gz is complete (no request; its gzip ISIZE must be the answer's length
        modulo 2**32), a <key>.gz.tmp found is made again from the .tmp, and a plain <key> found raises IOError (the scene
        fails). The reads stay plain (the cache proxy, or an origin's plain files). The folder is read by
        ESA().download(..., origin=<its base URL>, compress=True).

        Parameters
        ----------
        basedir : str
            The folder of the stored answers.
        scenes, bbox, n_jobs, joblib_backend
            As for ESA.download.
        retries, timeout_second, debug, origin
            As for ESA.download (origin: its plain files; reading an origin's .gz files is not supported here).
        compress : bool, optional
            Store each answer as <key>.gz, as above. Default False.

        Returns
        -------
        pandas.DataFrame or None
            The scenes whose answers are all stored (sceneName, code, file: the folder <basedir>/<collection>/<productId>
            of their answers), or None when none is.

        Raises
        ------
        ValueError
            As ESA.download, before any request.

        Examples
        --------
        >>> esa = ESA()
        >>> esa.upload('chunks', rows, bbox=AOI.bounds)
        >>> # later, the folder copied to R2 as it is
        >>> esa.download('data', rows, bbox=AOI.bounds, origin='https://esar-cache-r2.insar.dev')
        >>> # the answers stored compressed, read back by download(..., compress=True)
        >>> esa.upload('chunks_gz', rows, bbox=AOI.bounds, compress=True)
        """
        return self.download(basedir, scenes, bbox=bbox, n_jobs=n_jobs, joblib_backend=joblib_backend, retries=retries,
                             timeout_second=timeout_second, debug=debug, origin=origin, compress=compress, _store=basedir)

    @staticmethod
    def search(geometry, startTime=None, stopTime=None, flightDirection=None, platform='ENVISAT', polarization=None, swath=None):
        """
        Search the Envisat and ERS scene index (https://ersorbits.insar.dev/, no login) for the scenes whose footprint meets the AOI.

        The index lists every Envisat ASAR (ASA_IMS_1P) and ERS-1/2 SAR (SAR_IMS_1P) archive scene of ESA's catalogue that the
        precise orbits of the same repository place, with a stable code, its acquisition and the footprint of its product
        predicted from the orbit over the lines ESA delivers: ESA's sensing window, [begin - 1.5 s, end + 2.5 s] clipped at
        the ends of the data take, less the focusing margin of the satellite and swath (the repository's README, sections
        "Scene index" and "Footprints"). The search reads the 5 x 5 degree tile files that the AOI's bounds touch (a tile
        without scenes is not served, HTTP 404, and lists nothing), takes the granules (track, slot, swath, direction) whose
        outline meets the AOI, reads the band file of each granule's track and slot, and keeps the rows whose footprint meets
        the AOI, no margin and no orbit model (_index_rows). Among them, per orbit, swath and polarization, it lists a scene
        only for a part of the AOI wider than 500 m that the scenes listed before it do not cover, the one adding most first,
        the regular scenes before the off-grid scenes and the ERS extra records (_choose): a scene whose part of the AOI
        another scene of its orbit covers is not listed. An AOI that is itself not wider than 500 m (a point, a small box)
        takes any part that is not empty, so every orbit that meets it gives a row. Of two regular records under one code
        (the same data catalogued twice) the earlier is listed, the one ESA.download takes. The index files read are kept for
        the process (_INDEX_CACHE): a file is read once. The AOI may be of any size: the search has no minimum (ESA.download
        refuses a bbox under 512 x 512 radar pixels).

        The AOI is taken in its frame (utils_grid.normalize_geometry): -180..180, or 0..360 when it crosses 180 degrees
        (continuous longitudes past 180 or below -180, or a MultiPolygon split at 180), and its footprints are given in that
        frame. An AOI with a pole inside or wider than 180 degrees is refused before any request.

        The code is the index's: <ENV|ER1|ER2>_<track>_<frame:04d>_<swath>_<YYYYMMDD>_<pol>, the track with 3 digits on the
        35-day grids and the phase letter and 4 digits on the others, the frame from the scene's time after the ascending node on
        ESA's catalogue grid (a regular scene the centre of its slot, 18 k + 9; an off-grid scene or an ERS extra record its own
        frame). The folder of a scene (ESA._path), named by the slot that holds its frame, 18 x (frame // 18) + 9:
        ERS_<track>_<slot>_<swath> for the 35-day phases, shared by ERS-1 and ERS-2 (a 3-digit track in the code);
        ER1_<phase><track>_<slot>_<swath> or ER2_<phase><track>_<slot>_<swath> for every other phase of ERS;
        ENV_<track>_<slot>_<swath> for Envisat.

        Parameters
        ----------
        geometry : shapely geometry, geopandas.GeoDataFrame or geopandas.GeoSeries
            The AOI in longitude and latitude; across 180 degrees, continuous longitudes or a MultiPolygon split at 180 (a
            polygon whose vertices jump across 180 is refused); a closed LineString is taken as its Polygon.
        startTime, stopTime : str, optional
            The time interval of the scene's begin; a date 'YYYY-MM-DD' covers the whole day. None: no bound.
        flightDirection : str, optional
            'A' or 'ASCENDING', 'D' or 'DESCENDING'; None for both.
        platform : str or list, optional
            'ENVISAT', 'ERS-1', 'ERS-2' or 'ERS' (both ERS satellites), one name, a comma-separated string or a list: the
            index folders ENVISAT, ERS1 and ERS2. Default 'ENVISAT'.
        polarization : str or list, optional
            'HH', 'HV', 'VH' or 'VV', one name, a comma-separated string or a list; None for all. Default None.
        swath : str or list, optional
            'IS1'..'IS7', one name, a comma-separated string or a list; None for all. Default None.

        Returns
        -------
        geopandas.GeoDataFrame
            One row per scene, sorted by startTime, CRS EPSG:4326: sceneName (the productId, the ID the download takes), code,
            platform, track, phase, frame, swath, polarization, flightDirection ('ASCENDING' or 'DESCENDING'), orbitNumber (the
            orbit that holds the scene's centre), startTime and stopTime (the acquisition begin and end, the row's begin and
            end), kind and geometry (the index footprint, in the AOI's frame). kind tells how ESA serves the scene: 'regular' for a regular scene that starts on the orbit's frame
            grid, 'offgrid' for a regular scene off the grid and 'extra' for an ERS extra record.

        Raises
        ------
        ValueError
            Before any request: an unknown platform (also one that is neither a string nor a list), swath, polarization or
            flightDirection, or an AOI that utils_grid.normalize_geometry refuses (a pole inside, wider than 180 degrees).
        IOError
            A band file of a granule that a tile lists is not served (an index that is not consistent); the last failure of
            a read after its attempts.

        Examples
        --------
        >>> ESA.search(geometry=AOI, startTime='2005-01-01', stopTime='2008-12-31', flightDirection='A', platform='ENVISAT', swath='IS2')
        """
        import geopandas as gpd
        import pandas as pd
        import shapely
        from .utils_grid import normalize_geometry

        satellites = []
        for name in _names(platform, tuple(_PLATFORMS), 'platform') or []:
            satellites += [s for s in _PLATFORMS[name] if s not in satellites]
        if not satellites:
            raise ValueError(f'Unknown platform {platform!r}: use ENVISAT, ERS-1, ERS-2, ERS.')
        swaths = _names(swath, _SWATHS, 'swath')
        polarizations = _names(polarization, _POLARIZATIONS, 'polarization')
        directions = {None: None, 'A': 'ASCENDING', 'ASCENDING': 'ASCENDING', 'D': 'DESCENDING', 'DESCENDING': 'DESCENDING'}
        key = flightDirection.upper() if isinstance(flightDirection, str) else flightDirection
        if key not in directions:
            raise ValueError(f'Unknown flightDirection {flightDirection!r}: use A, ASCENDING, D, DESCENDING or None.')
        direction = directions[key]

        # one geometry in the AOI's frame (-180..180, or 0..360 across 180), the rows of a GeoDataFrame first moved into one frame
        if isinstance(geometry, (gpd.GeoDataFrame, gpd.GeoSeries)):
            geometry = normalize_geometry(geometry).geometry.union_all()
        if geometry.geom_type == 'LineString' and geometry.coords[0] == geometry.coords[-1]:
            geometry = shapely.geometry.Polygon(geometry.coords)
        geometry = normalize_geometry(geometry)

        def bound(value, end):
            if value is None:
                return None
            text = str(value)
            if len(text) == 10:
                text += 'T23:59:59.999999' if end else 'T00:00:00'
            return _epoch(text)
        t0, t1 = bound(startTime, False), bound(stopTime, True)

        with _NetrcFreeSession() as session:
            rows = _choose(_index_rows(geometry, satellites, t0, t1, direction, swaths, polarizations,
                                       lambda path: _index_read(session, path)), geometry)
        columns = ['sceneName', 'code', 'platform', 'track', 'phase', 'frame', 'swath', 'polarization', 'flightDirection',
                   'orbitNumber', 'startTime', 'stopTime', 'kind', 'geometry']
        if not rows:
            return gpd.GeoDataFrame(pd.DataFrame(columns=columns), geometry='geometry', crs='EPSG:4326')
        gdf = gpd.GeoDataFrame(pd.DataFrame(rows, columns=columns), geometry='geometry', crs='EPSG:4326')
        return gdf.sort_values(['startTime', 'sceneName'], kind='stable').reset_index(drop=True)
