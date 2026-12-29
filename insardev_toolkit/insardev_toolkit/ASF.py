# ----------------------------------------------------------------------------
# insardev_toolkit
#
# This file is part of the InSARdev project: https://github.com/AlexeyPechnikov/InSARdev
#
# Copyright (c) 2025, Alexey Pechnikov
#
# See the LICENSE file in the insardev_toolkit directory for license terms.
# ----------------------------------------------------------------------------
from .progressbar_joblib import progressbar_joblib
import re

# ============================================================================
# Minimal asf_search replacement (replaces ~9000 lines with ~150 lines)
# ============================================================================
import requests
from .HTTP import _NetrcFreeSession

# ASF/Earthdata authentication constants
_EDL_HOST = 'urs.earthdata.nasa.gov'
_EDL_CLIENT_ID = 'BO_n7nTIlMljdvU6kRRB3g'
_ASF_AUTH_HOST = 'cumulus.asf.alaska.edu'
_AUTH_DOMAINS = ['asf.alaska.edu', 'earthdata.nasa.gov', 'daac.asf.alaska.edu']
_AUTH_COOKIES = ['urs_user_already_logged', 'uat_urs_user_already_logged', 'asf-urs']
# the (URL, error type) of the Earthdata token failures warned about in this process (_ASFSession.auth_with_creds)
_TOKEN_WARNED = set()
_ASF_SEARCH_URL = 'https://api.daac.asf.alaska.edu/services/search/param'
# granules per catalog request, matching the ASF/CMR page size
_ASF_GRANULE_CHUNK = 250
# the widening (km, on the ground) of the AOI of the Sentinel-1 RAW scene request of ASF.search: measured 2026-12-20 over
# 126 passes of 20 sites (78N to 64S, both directions, 2017, 2021, 2025, 2026); a burst's footprint lies up to 42.98 km
# outside the catalogue footprint of the RAW slice that holds it (utils_S1.raw_rows); the median of the pass maxima is
# 19.2 km.
S1RAW_AOI_KM = 45.0


class _PRODUCT_TYPE:
    """ASF product type constants."""
    BURST = 'BURST'
    SLC = 'SLC'
    GRD = 'GRD_HD'
    RAW = 'RAW'


class _ASFSearchResult:
    """Minimal ASF search result wrapper."""
    def __init__(self, geojson_feature):
        self._geojson = geojson_feature

    def geojson(self):
        return self._geojson


def _short_reason(error):
    """The short reason of a request that got no answer: the text of the operating system error inside the requests
    error, such as 'Connection refused', or the name of the error type when it holds none."""
    seen, todo = set(), [error]
    while todo:
        e = todo.pop()
        if not isinstance(e, BaseException) or id(e) in seen:
            continue
        seen.add(id(e))
        if isinstance(e, OSError) and e.strerror:
            return e.strerror
        todo += [arg for arg in e.args if isinstance(arg, BaseException)]
        todo += [getattr(e, 'reason', None), e.__cause__, e.__context__]
    return type(error).__name__


# the query of a URL or of a request path in a text: a signed URL's query is its signature
_URL_QUERY = re.compile(r'''(/[^\s?'"]*)\?[^\s'")]*[^\s'"):]''')


def _redact(text):
    """
    A text with the query of every URL and request path in it replaced by '?<query removed>' (scheme, host and path
    kept): the text of a failed request to a signed URL (requests names the URL it could not reach, its query the
    signature that opens the file for about an hour) is printed or raised without it.

    Parameters
    ----------
    text : str
        The text, such as the message of a requests error.

    Returns
    -------
    str
        The text without the queries.

    Examples
    --------
    >>> _redact("Max retries exceeded with url: /data/file.zip?Expires=1&Signature=abc (Caused by ...)")
    'Max retries exceeded with url: /data/file.zip?<query removed> (Caused by ...)'
    """
    return _URL_QUERY.sub(r'\1?<query removed>', text)


def _redacted(error):
    """
    The error with the queries removed from its text (_redact), raised by the download code in its place: when its
    text holds a query, its arguments become the redacted text and its chained errors (which hold the URL too) are
    dropped; the error's type is kept. An error whose text holds no query is returned unchanged.

    Parameters
    ----------
    error : BaseException
        The error of a failed request.

    Returns
    -------
    BaseException
        The same error object.

    Examples
    --------
    >>> raise _redacted(e)
    """
    text = str(error)
    clean = _redact(text)
    if clean != text:
        error.args = (clean,)
        error.__cause__ = None
        error.__suppress_context__ = True
    return error


class _ASFSession(_NetrcFreeSession):
    """Authenticated session for ASF/Earthdata downloads.

    Handles the NASA Earthdata Login (EDL) of an account as the asf_search library does (ASFSession.auth_with_creds).
    """

    def __init__(self):
        super().__init__()
        self._authenticated = False
        self._username = None
        self._password = None

    def auth_with_creds(self, username, password):
        """Authenticate with Earthdata Login credentials.

        As asf_search: the account's bearer token is asked of the Earthdata user API with basic auth (POST
        https://urs.earthdata.nasa.gov/api/users/find_or_create_token, the token of the answer's access_token), then the
        Earthdata authorize call of ASF's client with basic auth (GET https://urs.earthdata.nasa.gov/oauth/authorize,
        redirected to the ASF auth host cumulus.asf.alaska.edu) sets the asf-urs cookie in the session; the session then
        sends the token as its Authorization header (Bearer) and no basic auth. When either request fails, or the
        token or the cookie is missing from its answer, basic auth is used, with one WARNING line naming the request and
        what it returned (one per URL and error type in a process); the account values are never printed.

        Parameters
        ----------
        username : str
            Earthdata Login username.
        password : str
            Earthdata Login password.

        Returns
        -------
        _ASFSession
            Self, for method chaining.

        Examples
        --------
        >>> session = _ASFSession().auth_with_creds('user', 'password')
        """
        self._username = username
        self._password = password

        token_url = f'https://{_EDL_HOST}/api/users/find_or_create_token'
        authorize_url = (f'https://{_EDL_HOST}/oauth/authorize?splash=false&client_id={_EDL_CLIENT_ID}'
                         f'&response_type=code&redirect_uri=https://{_ASF_AUTH_HOST}/login')
        from .HTTP import send, returned
        url = token_url
        try:
            # (connect, read) timeouts, as the other toolkit requests (HTTP.fetch)
            response = send(self.post, token_url, auth=(self._username, self._password), timeout=(10, 300))
            token = response.json().get('access_token')
            if token:
                url = authorize_url
                # the asf-urs cookie of ASF's auth host, through the authorize redirect
                send(self.get, authorize_url, auth=(self._username, self._password), timeout=(10, 300))
                if any(name in self.cookies.get_dict() for name in _AUTH_COOKIES):
                    self.headers['Authorization'] = f"Bearer {token}"
                    self._authenticated = True
                    return self
                key, failure = (authorize_url, None), f'{authorize_url}: no asf-urs cookie in the answer'
            else:
                key, failure = (token_url, None), f'{token_url}: no access token in the answer'
        except Exception as e:
            # an HTTP error names the URL and what the server returned (HTTP.send); an error with no answer gives
            # its short reason, as its full text holds object addresses that differ for every session
            key = (url, type(e))
            failure = str(e) if returned(e) else f'{url}: {_short_reason(e)}'

        # Fallback: use basic auth (works for many ASF endpoints); one WARNING per URL and error type in a process
        if key not in _TOKEN_WARNED:
            _TOKEN_WARNED.add(key)
            print(f'WARNING: Earthdata token request failed ({failure}), basic auth is used.')
        self.auth = (username, password)
        self._authenticated = True
        return self

    def rebuild_auth(self, prepared_request, response):
        """Maintain auth across redirects to authorized domains."""
        # Check if redirecting to an authorized domain
        url = prepared_request.url.lower()
        if any(domain in url for domain in _AUTH_DOMAINS):
            # Keep existing auth header
            return
        # For other domains, use default behavior
        super().rebuild_auth(prepared_request, response)


def _asf_query(params, retries=30, timeout_second=3):
    """POST a query to the ASF SearchAPI and return the parsed GeoJSON.

    POST is used instead of GET because query strings are limited to a few
    kilobytes by the server: a granule list of ~180 bursts, or a detailed WKT
    geometry, exceeds that and the request is rejected with HTTP 414
    (Request-URI Too Large). The SearchAPI accepts exactly the same parameters
    form-encoded in the request body, without any length limit.

    Parameters
    ----------
    params : dict
        SearchAPI parameters, e.g. {'granule_list': '...', 'output': 'geojson'}.
    retries : int, optional
        Number of attempts, the first one included; 0 makes one attempt (HTTP.attempts). A failure that a retry
        cannot change (HTTP.final) raises at its first attempt. Default 30.
    timeout_second : int, optional
        Seconds to wait between attempts. Default 3.

    Returns
    -------
    dict
        Parsed GeoJSON response.
    """
    import time
    from .HTTP import final, attempts, http_post, send
    n = attempts(retries)
    for attempt in range(n):
        try:
            # (connect, read) timeouts: the catalog is slow for large granule lists
            response = send(http_post, _ASF_SEARCH_URL, data=params, timeout=(30, 300))
            return response.json()
        except Exception as e:
            stop = final(e)
            if stop:
                print(f'ASF catalog search attempt {attempt+1} failed (not retried): {e}')
            if stop or attempt + 1 == n:
                raise
            print(f'ASF catalog search attempt {attempt+1} failed: {e}, retrying in {timeout_second}s...')
            time.sleep(timeout_second)


def _asf_granule_search(granule_list, retries=30, timeout_second=3):
    """Search ASF by granule names (burst IDs or product names).

    The list is split into chunks so that a single request stays within the
    catalog limits regardless of how many granules are requested.

    Parameters
    ----------
    granule_list : list
        List of granule identifiers.
    retries : int, optional
        Attempts of each catalog request, passed to _asf_query. Default 30.
    timeout_second : int, optional
        Seconds between the attempts, passed to _asf_query. Default 3.

    Returns
    -------
    list
        List of _ASFSearchResult objects, in the order the granules were requested.
    """
    if not granule_list:
        return []

    if isinstance(granule_list, str):
        granule_list = [granule_list]
    else:
        granule_list = list(granule_list)

    features = {}
    for chunk in [granule_list[idx:idx + _ASF_GRANULE_CHUNK]
                  for idx in range(0, len(granule_list), _ASF_GRANULE_CHUNK)]:
        # ASF SearchAPI accepts comma-separated granule list
        data = _asf_query({'granule_list': ','.join(chunk), 'output': 'geojson'}, retries, timeout_second)
        for feature in data.get('features', []):
            fileID = feature.get('properties', {}).get('fileID')
            # the catalog can report the same granule twice, keep the first entry
            features.setdefault(fileID, feature)

    # return in the requested order, ignoring granules missing from the catalog
    ordered = [features.pop(granule) for granule in granule_list if granule in features]
    # keep any extra entries the catalog returned under a different name
    return [_ASFSearchResult(f) for f in ordered + list(features.values())]


def _asf_search(start=None, end=None, flightDirection=None, intersectsWith=None,
                platform=None, processingLevel=None, polarization=None, beamMode=None, retries=30, timeout_second=3):
    """Search ASF catalog with various filters.

    Parameters
    ----------
    start : str, optional
        Start datetime (ISO format or 'YYYY-MM-DD HH:MM:SS').
    end : str, optional
        End datetime.
    flightDirection : str, optional
        'ASCENDING' or 'DESCENDING'.
    intersectsWith : str, optional
        WKT geometry string.
    platform : str, optional
        e.g., 'SENTINEL-1', 'SENTINEL-1A', 'SENTINEL-1B'.
    processingLevel : str, optional
        e.g., 'BURST', 'SLC', 'GRD_HD'.
    polarization : str, optional
        e.g., 'VV', 'VH', 'HH', 'HV', 'VV+VH'.
    beamMode : str, optional
        e.g., 'IW', 'EW', 'SM'.
    retries : int, optional
        Attempts of the catalog request, passed to _asf_query. Default 30.
    timeout_second : int, optional
        Seconds between the attempts, passed to _asf_query. Default 3.

    Returns
    -------
    list
        List of _ASFSearchResult objects.

    Notes
    -----
    The SearchAPI refuses a request whose expected results exceed 2000 ("SearchAPI no longer supports unbounded
    searches with expected results over 2000"). On that refusal, and only on it, the interval [start, end] is split
    at its midpoint and both halves are searched, recursively (_asf_search_split), with one line printed per split;
    the halves' features are merged by fileID, the first kept (a product at the midpoint is answered by both). A
    refused request without both start and end, or of an interval under 1 s, raises the refusal; any other error
    raises as before.
    """
    params = {'output': 'geojson'}

    if start:
        params['start'] = start
    if end:
        params['end'] = end
    if flightDirection:
        params['flightDirection'] = flightDirection
    if intersectsWith:
        params['intersectsWith'] = intersectsWith
    if platform:
        params['platform'] = platform
    if processingLevel:
        params['processingLevel'] = processingLevel
    if polarization:
        params['polarization'] = polarization
    if beamMode:
        params['beamMode'] = beamMode

    features = _asf_search_split(params, retries, timeout_second)

    return [_ASFSearchResult(f) for f in features]


def _asf_search_split(params, retries=30, timeout_second=3):
    """The GeoJSON features of one SearchAPI request, its interval split while the SearchAPI refuses it.

    The SearchAPI refuses a request whose expected results exceed 2000 with an HTTP error whose text holds "no longer
    supports unbounded searches with expected results over 2000" (_asf_query prints it and raises). On that refusal,
    and only on it, the interval [start, end] of the request (pandas Timestamps) is split at its midpoint, both halves
    are searched the same way, recursively, and their features are merged by fileID, the first kept and the
    duplicates dropped (a product at the midpoint is answered by both halves). One line is printed per split, naming
    the interval and its two halves. A refusal of a request without both start and end, or of an interval under
    1 s, raises the refusal; any other error raises unchanged.

    Parameters
    ----------
    params : dict
        SearchAPI parameters, as _asf_query takes them; 'start' and 'end' are the interval.
    retries : int, optional
        Attempts of each catalog request, passed to _asf_query. Default 30.
    timeout_second : int, optional
        Seconds between the attempts, passed to _asf_query. Default 3.

    Returns
    -------
    list of dict
        The GeoJSON features, those of the first half first.
    """
    import pandas as pd
    try:
        return _asf_query(params, retries, timeout_second).get('features', [])
    except requests.HTTPError as e:
        if 'no longer supports unbounded searches with expected results over 2000' not in str(e):
            raise
        start, end = params.get('start'), params.get('end')
        if not start or not end:
            raise
        first, last = pd.Timestamp(start), pd.Timestamp(end)
        if last - first < pd.Timedelta(seconds=1):
            raise
    middle = first + (last - first) / 2
    halves = [(first, middle), (middle, last)]
    print(f'ASF catalog search {first.isoformat()} .. {last.isoformat()} is split: '
          + ' and '.join(f'{a.isoformat()} .. {b.isoformat()}' for a, b in halves))
    merged = {}
    for a, b in halves:
        for feature in _asf_search_split(dict(params, start=a.isoformat(), end=b.isoformat()), retries, timeout_second):
            merged.setdefault(feature['properties'].get('fileID'), feature)
    return list(merged.values())


def _s1raw_aoi(geometry, km=S1RAW_AOI_KM):
    """
    An AOI widened on the ground by km, for the Sentinel-1 RAW scene request and the request groups of ASF.search.

    Each part of the AOI (a polygon, line or point of a multi-part geometry) is densified to 0.1 degree per edge,
    projected into a local azimuthal equidistant projection (WGS84) centred on the part, buffered there by km and
    densified to 5 km per edge, and projected back; the longitudes of each part are kept within 180 degrees of its
    centre (utils_grid.unwrap_lon), and the parts are joined. The buffer is a polygon of 8 segments per quarter
    circle whose edges touch the circle of radius km (its vertices lie km / cos(pi / 32) away), so it holds every
    point within km of the AOI. The AOI is in its canonical frame (utils_grid.normalize_geometry), as ASF.search
    takes it: the widened AOI stays in that frame and may pass 180; one that passes -180 is moved by 360 degrees
    into the frame past 180, so ASF.search splits it at 180 as it splits the AOI.

    Parameters
    ----------
    geometry : shapely geometry
        The AOI in longitude and latitude (degrees), in its canonical frame.
    km : float, optional
        The widening on the ground in km. Default S1RAW_AOI_KM.

    Returns
    -------
    shapely geometry
        The widened AOI in longitude and latitude (degrees).

    Examples
    --------
    >>> import shapely
    >>> [round(v, 2) for v in _s1raw_aoi(shapely.geometry.Point(33.0, 35.0), 45.0).bounds]
    [32.5, 34.59, 33.5, 35.41]
    """
    import math
    import pyproj
    import shapely
    from shapely import affinity
    from shapely.ops import transform
    from .utils_grid import unwrap_lon

    quad_segs = 8
    radius = 1000.0 * km / math.cos(math.pi / (4 * quad_segs))
    widened = []
    for part in getattr(geometry, 'geoms', [geometry]):
        if part.is_empty:
            continue
        centre = part.centroid
        # the bare projection of the part: making a pyproj.Transformer takes milliseconds, too long for thousands of parts
        local = pyproj.Proj(f'+proj=aeqd +lat_0={centre.y} +lon_0={centre.x} +datum=WGS84 +units=m')
        plane = transform(local, shapely.segmentize(shapely.force_2d(part), 0.1)).buffer(radius, quad_segs=quad_segs)
        plane = shapely.segmentize(plane, 5000.0)

        def back(x, y, z=None, around=centre.x, local=local):
            lon, lat = local(x, y, inverse=True)
            return unwrap_lon(lon, around), lat
        widened.append(transform(back, plane))
    widened = shapely.union_all(widened)
    if widened.bounds[0] < -180.0:
        widened = affinity.translate(widened, xoff=360.0)
    return widened


def _aoi_groups(geometry, km=50.0):
    """
    The parts of an AOI grouped by their distance, one catalog request per group (ASF.search).

    The catalog joins the disjoint parts of one request into their convex hull, so an AOI of separate sites sent as one
    MULTIPOLYGON also lists the products between the sites. Each part is widened on the ground by half of km
    (_s1raw_aoi), and the parts whose widened areas join, directly or through other parts, are one group: parts nearer
    than km stay in one request, so many small sites close together do not make as many requests.

    Parameters
    ----------
    geometry : shapely geometry
        The AOI in longitude and latitude (degrees), in its canonical frame (utils_grid.normalize_geometry).
    km : float, optional
        The distance on the ground in km below which two parts are joined. Default 50.

    Returns
    -------
    list of shapely geometry
        The groups, each a single part (a polygon counterclockwise, as the catalog reads it) or a multi-part geometry of
        the AOI's type, in the AOI's frame. The AOI itself, as it is, when it is one part or one group.

    Examples
    --------
    >>> import shapely
    >>> sites = [shapely.geometry.box(33.0, 35.0, 33.2, 35.2), shapely.geometry.box(40.0, 38.0, 40.2, 38.2)]
    >>> [group.bounds for group in _aoi_groups(shapely.geometry.MultiPolygon(sites))]
    [(33.0, 35.0, 33.2, 35.2), (40.0, 38.0, 40.2, 38.2)]
    """
    import numpy as np
    import shapely
    from shapely import affinity

    parts = shapely.get_parts(geometry)
    if len(parts) < 2:
        return [geometry]
    widened = _s1raw_aoi(geometry, km / 2)
    if widened.bounds[0] > geometry.bounds[0]:
        # the widened AOI passed -180 and was moved past 180: back into the AOI's frame
        widened = affinity.translate(widened, xoff=-360.0)
    areas = shapely.get_parts(widened)
    if len(areas) < 2:
        return [geometry]
    parts = np.array([shapely.geometry.polygon.orient(p, sign=1.0) if p.geom_type == 'Polygon' else p for p in parts])
    groups = [parts[shapely.intersects(parts, area)] for area in areas]
    return [group[0] if len(group) == 1 else type(geometry)(list(group)) for group in groups]


# Module-like namespace for compatibility with: import asf_search; asf_search.search()
class _asf_search_module:
    """Namespace mimicking asf_search module interface."""
    ASFSession = _ASFSession
    PRODUCT_TYPE = _PRODUCT_TYPE()
    search = staticmethod(_asf_search)
    granule_search = staticmethod(_asf_granule_search)

asf_search = _asf_search_module()
# ============================================================================

import io


class _RangeReader(io.RawIOBase):
    """A read-only, seekable file over the byte ranges of a remote file, for zipfile: the reads go through
    `read(start, end)` in aligned 64 KiB blocks, which are kept, so that the ZIP directory and the local headers of
    a large archive are read with a few small requests."""

    def __init__(self, read, size, blocks=None):
        """
        Parameters
        ----------
        read : callable
            read(start, end) -> the bytes of the remote file from start to end (end exclusive).
        size : int
            The size of the remote file in bytes.
        blocks : dict or None
            Blocks of the file already read, {block index k: the bytes [k * 65536, min((k + 1) * 65536, size))}, such
            as the end of a ZIP read by one open-ended request (ASF._cache_range length -1): kept as if read, so no
            request asks for them; the last block of the file may be shorter, ending at size. A block of another
            length, or an index outside the file, raises ValueError. Default None: no block.

        The error of the last failed read is kept in the attribute error (None at start): zipfile reports a failed
        read of the archive's directory as BadZipFile ('File is not a zip file'), so the caller raises the error
        itself.

        Examples
        --------
        >>> _RangeReader(lambda start, end: data[start:end], len(data))
        >>> _RangeReader(lambda start, end: data[start:end], len(data), blocks={len(data) // 65536: data[len(data) // 65536 * 65536:]})
        """
        super().__init__()
        self._read = read
        self._size = size
        self._position = 0
        self._block = 64 * 1024
        self._cache = {}
        for k, data in (blocks or {}).items():
            want = min(self._block, size - k * self._block)
            if not 0 <= k * self._block < size or len(data) != want:
                raise ValueError(f'block {k} of {len(data)} bytes is not a 64 KiB block of the {size}-byte file')
            self._cache[k] = bytes(data)
        self.error = None

    def readable(self):
        """
        Whether the file can be read: always True.

        Examples
        --------
        >>> reader.readable()
        True
        """
        return True

    def seekable(self):
        """
        Whether the file supports seek: always True.

        Examples
        --------
        >>> reader.seekable()
        True
        """
        return True

    def tell(self):
        """
        The current position in the file.

        Examples
        --------
        >>> reader.tell()
        """
        return self._position

    def seek(self, offset, whence=0):
        """
        Move the position: from the start (whence 0), the current position (1) or the end (2).

        Parameters
        ----------
        offset : int
            The offset in bytes.
        whence : int, optional
            0, 1 or 2 as io.IOBase.seek. Default 0.

        Returns
        -------
        int
            The new position.

        Raises
        ------
        ValueError
            For another whence or a negative position.

        Examples
        --------
        >>> reader.seek(-22, 2)
        """
        if whence == 0:
            position = offset
        elif whence == 1:
            position = self._position + offset
        elif whence == 2:
            position = self._size + offset
        else:
            raise ValueError(f'whence {whence} is not 0, 1 or 2')
        if position < 0:
            raise ValueError(f'negative seek position {position}')
        self._position = position
        return position

    def readinto(self, buffer):
        """
        Read bytes from the current position into a buffer: the blocks not kept yet are requested in one range.

        Parameters
        ----------
        buffer : bytearray or memoryview
            The buffer to fill.

        Returns
        -------
        int
            The number of bytes read: 0 at the end of the file.

        Examples
        --------
        >>> reader.readinto(bytearray(30))
        """
        n = min(len(buffer), max(0, self._size - self._position))
        if n == 0:
            return 0
        first = self._position // self._block
        last = (self._position + n - 1) // self._block
        missing = [k for k in range(first, last + 1) if k not in self._cache]
        if missing:
            start = missing[0] * self._block
            try:
                data = self._read(start, min(self._size, (missing[-1] + 1) * self._block))
            except Exception as e:
                # kept for the caller: zipfile replaces it by BadZipFile
                self.error = e
                raise
            for k in range(missing[0], missing[-1] + 1):
                self._cache[k] = data[k * self._block - start:(k + 1) * self._block - start]
        data = b''.join(self._cache[k] for k in range(first, last + 1))
        offset = self._position - first * self._block
        buffer[:n] = data[offset:offset + n]
        self._position += n
        return n


def _asf_burst_records(bursts, missing_note=None, retries=30, timeout_second=3):
    """Find Sentinel-1 bursts in the ASF catalog by name, in one batched granule search.

    The catalog occasionally omits one polarization channel of an otherwise complete dual-polarization scene. The
    channels differ only by the polarization in the name and in the url path, so the record of such a burst is rebuilt
    from a sibling channel, which a second search finds, and a NOTE names the record it was rebuilt from.

    Parameters
    ----------
    bursts : list
        Burst names, e.g. 'S1_262885_IW2_20190702T032452_VV_69C5-BURST'.
    missing_note : str, optional
        The NOTE printed for each burst that neither the catalog nor a sibling gives, with '{burst}' for its name.
        None prints nothing.
    retries : int, optional
        Attempts of each catalog search, passed to the granule search. Default 30.
    timeout_second : int, optional
        Seconds between the attempts of a catalog search. Default 3.

    Returns
    -------
    list
        _ASFSearchResult records: those of the catalog, in the requested order, then those rebuilt from a sibling.
        A burst that neither the catalog nor a sibling gives has none.
    """
    from tqdm.auto import tqdm

    with tqdm(desc=f'Downloading ASF Catalog'.ljust(25), total=1) as pbar:
        results = asf_search.granule_search(bursts, retries=retries, timeout_second=timeout_second)
        pbar.update(1)

    def polarization_siblings(burst):
        # the polarization channels of a scene share every part of the name but the channel
        parts = burst.split('_')
        names = ['_'.join(parts[:4] + [pol] + parts[5:]) for pol in ['VV', 'VH', 'HH', 'HV']]
        return [name for name in names if name != burst]

    def replace_polarization(url, polarization):
        # burst urls end with .../<subswath>/<polarization>/<burstIndex>.<ext>
        parts = url.split('/')
        parts[-2] = polarization
        return '/'.join(parts)

    catalog = {result.geojson()['properties']['fileID']: result for result in results}
    bursts_absent = [burst for burst in bursts if burst not in catalog]
    if bursts_absent:
        # a sibling is not necessarily requested here, it can be downloaded already
        siblings = {name for burst in bursts_absent for name in polarization_siblings(burst)}
        for result in asf_search.granule_search(sorted(siblings - set(catalog)), retries=retries,
                                                timeout_second=timeout_second):
            catalog.setdefault(result.geojson()['properties']['fileID'], result)
    for burst in bursts_absent:
        sibling = next((catalog[name] for name in polarization_siblings(burst)
                        if name in catalog), None)
        if sibling is None:
            if missing_note is not None:
                print(missing_note.format(burst=burst))
            continue
        feature = sibling.geojson()
        properties = dict(feature['properties'])
        polarization = burst.split('_')[4]
        properties['fileID'] = burst
        properties['sceneName'] = burst
        # the catalog names the served TIFF; the measurement is stored as <burst>.nc (or the legacy <burst>.tiff)
        properties['fileName'] = f'{burst}.tiff'
        properties['polarization'] = polarization
        properties['url'] = replace_polarization(properties['url'], polarization)
        properties['additionalUrls'] = [replace_polarization(url, polarization)
                                        for url in properties['additionalUrls']]
        results.append(_ASFSearchResult(dict(feature, properties=properties)))
        print(f'NOTE: burst {burst} is missing in the ASF catalog, '
              f'catalog record rebuilt from {feature["properties"]["fileID"]}.')
    return results

# Cloudflare Worker cache proxy for S1 bursts (handles auth internally)
_S1_CACHE_PROXY = 'https://s1-cache-asf.insar.dev'
_ASF_BURST_HOST = 'https://sentinel1-burst.asf.alaska.edu'

# Cloudflare Worker cache proxy for NISAR (handles auth internally)
# API: /GRANULE_ID/OFFSET.bin → 128MB block at OFFSET
# The longest path of one NISAR cache request after the base URL, <gid>/<offset>_<length>,.../ranges.bin: the object key limit of
# R2 (1,024 bytes), so that an origin of plain files (ASF.download(origin=...)) can hold every request of the cache route
_CACHE_KEY_BYTES = 1024
# The longest name (path component) of such a path, its list of pieces: the longest file name of APFS, ext4 and NTFS (255 bytes), so
# that every request can be stored as a plain file on a local disk (a copy of an origin, before its upload)
_CACHE_NAME_BYTES = 255
_NISAR_CACHE_PROXY = 'https://nisar-cache-asf.insar.dev'
# The first request of a NISAR granule's metadata (64 MiB, _NisarRemoteFile): the superblock and most of the structure
_NISAR_HEAD_BYTES = 64 * 1024 * 1024
# The first request of a NISAR raw (RRSD) granule's metadata (16 MiB, _NisarRemoteFile(..., head=...)): the superblock and most
# of the structure; utils_nisar.metadata_walk then fetches the rest of the structure block by block (download_raw). Measured on
# the RRSD granule NISAR_L0_PR_RRSD_009_019_A_156S_20251229T120500_20251229T121145_P05023_F_J_001 (2026-12-17): its
# first 16 MiB hold 3,243 of its 4,462 structure blocks; 64 MiB would add 31 more
_NISAR_RAW_HEAD_BYTES = 16 * 1024 * 1024
# The page of every further metadata read of a NISAR granule (16 MiB, _NisarRemoteFile): the structure past the head
_NISAR_PAGE_BYTES = 16 * 1024 * 1024
# The largest byte range the NISAR direct route reads at once (64 MiB): one block of chunks, written before the next is read
_NISAR_BLOCK_BYTES = 64 * 1024 * 1024
# Cloudflare Worker cache proxy for ALOS-2 (handles auth internally)
# API: /FILE_ID/OFFSET/LENGTH.bin → LENGTH bytes (≤128MB) of the granule's ZIP at OFFSET
_ALOS2_CACHE_PROXY = 'https://alos2-cache-asf.insar.dev'
# Cloudflare Worker cache proxy for ALOS-1 PALSAR L1.1 and L1.0 (handles auth internally)
# API: /FILE_ID/OFFSET/LENGTH.bin → LENGTH bytes (≤128MB) of the product's ZIP at OFFSET
_ALOS1_CACHE_PROXY = 'https://alos1-cache-asf.insar.dev'
# Cloudflare Worker cache proxy for the Sentinel-1 RAW products by fileID (handles auth internally), the same API as
# alos1-cache-asf: /FILE_ID/OFFSET/LENGTH.bin → LENGTH bytes (≤128MB) of the product's ZIP at OFFSET
_S1RAW_CACHE_PROXY = 'https://s1raw-cache-asf.insar.dev'
_NISAR_BLOCK_SIZE = 128 * 1024 * 1024  # 128 MB blocks
# Minimum side of a NISAR bbox crop on the ground: smaller crops cannot be processed accurately
_NISAR_MIN_CROP_KM = 20
# The ALOS-2 line window of a bbox is rounded outward to multiples of this many image lines: a margin for the
# resampling and for the shifts between dates, as the 512 x 512 chunks of a NISAR crop give
_ALOS2_LINE_BLOCK = 512
# The smallest part of a bbox an ALOS-2 subswath or an ALOS-1 image must hold to be stored, in lines and in range
# samples (as ESA.download's): a smaller block is practically an empty crop and cannot be processed
_MIN_CROP_PIXELS = 512
# The largest block of ALOS-2 image records read and written at once (64 MiB), below the proxy's 128 MB per range
_ALOS2_BLOCK_BYTES = 64 * 1024 * 1024
# The largest piece of decompressed data of a deflate-compressed ZIP member (8 MiB, ASF._inflate) and block of its image
# records (ASF._download_alos1): a block is copied several times on its way to the file, so a small one keeps the copies small.
# The compressed data is read in blocks of _ALOS2_BLOCK_BYTES, which name the requests of the proxy and the caches
_INFLATE_BLOCK_BYTES = 8 * 1024 * 1024
# The default n_jobs of every ASF download (n_jobs=None), capped at two per CPU by HTTP.download_jobs
_ASF_JOBS = 8
# The ALOS-2 ScanSAR subswath footprints in the catalog polygon of a scene (ASF.search: the catalog holds one polygon per
# scene, none per subswath), measured against JAXA's line coordinates of 23 right- and 18 left-looking scenes. Lengths in
# km, in the tangent plane at the scene centre.
_ALOS2_FOOTPRINT = {
    # a catalog polygon is a scene outline when its 4 sides and 4 angles lie in these ranges (measured: 351-370 km and
    # 89.5-90.5 degrees; the broken ones, near the South Pole, have sides of 9-506 km and angles of 44-167 degrees)
    'side_km': (330.0, 390.0),
    'angle_deg': (85.0, 95.0),
    # the heading at the scene from its frame F: argument of latitude frame_deg * F, orbit inclination, and the Earth
    # rotation term of the ground track (earth_rotation * cos(latitude)); it picks the near edge (40 of 40 scenes)
    'frame_deg': 0.05,
    'inclination_deg': 97.9,
    'earth_rotation': 0.067,
    # per subswath: the across-track fractions of the scene width (near edge 0, far edge 1, the same on both
    # across-track sides) and the terrain margins of its near and far side for heights -500..9000 m
    # (500 m / tan(near incidence), 9000 m / tan(far incidence))
    'subswaths': {
        'F1': (-0.0033, 0.2305, 1.05, 14.33),
        'F2': (0.2165, 0.4078, 0.81, 12.10),
        'F3': (0.3941, 0.6134, 0.68, 10.22),
        'F4': (0.5996, 0.8049, 0.57, 8.90),
        'F5': (0.7912, 1.0036, 0.50, 7.81),
    },
    # the margin of the fractions across track per look side: the largest measured error is 3.3 km over 23
    # right-looking scenes and 8.5 km over 13 left-looking ones
    'model_km': {'R': 4.0, 'L': 9.0},
    # the margin along track per look side, beyond the start and end edges of the catalog polygon: the true subswaths
    # reach up to 2.92 km (right-looking) and 4.52 km (left-looking) beyond them (43 scenes); terrain height does not
    # move points along track (zero-Doppler images)
    'along_km': {'R': 3.0, 'L': 5.0},
}
# The range bandwidth in MHz of the ALOS-1 PALSAR stripmap modes (JAXA's PALSAR modes), the `frequency` of the
# ALOS-1 search rows (ASF._alos1_rows)
_ALOS1_FREQUENCY = {'FBS': 28, 'FBD': 14, 'PLR': 14}
# NISAR product name (fileID): level config product cycle track direction frame mode polarization x start stop crid processing coverage source counter
_NISAR_NAME = re.compile(
    r'^NISAR_L(?P<level>\d)_(?P<config>[A-Z]{2})_(?P<product>[A-Z]+)_(?P<cycle>\d{3})_(?P<track>\d{3})'
    r'_(?P<direction>[AD])_(?P<frame>\d{3})_(?P<mode>\d{4})_(?P<polarization>[A-Z]{4})_(?P<x>[A-Z])'
    r'_(?P<start>\d{8}T\d{6})_(?P<stop>\d{8}T\d{6})_(?P<crid>[A-Z]\d{5})_(?P<processing>[A-Z])'
    r'_(?P<coverage>[A-Z])_(?P<source>[A-Z])_(?P<counter>\d{3})$')


class _NisarRemoteFile(io.RawIOBase):
    """A read-only, seekable file over one remote NISAR granule, for h5py: `h5open(remote)` (utils_files) reads the granule's
    metadata wherever the granule stores it, without downloading the granule.

    Design: on creation the head, the first `head` bytes (_NISAR_HEAD_BYTES, 64 MiB, by default; at most the file), is
    read in one request; it holds the HDF5 superblock, whose end-of-file address is the size of the file, and most of
    the structure (groups, object headers, chunk indexes). Every later read of bytes that are not kept fetches the
    _NISAR_PAGE_BYTES-aligned pages (16 MiB, the last page clipped at the size) that cover them, one request per missing
    page: the structure past the head arrives on demand. prefetch(ranges) fetches the given byte ranges that are not
    kept (the values of the metadata datasets, which a granule may store gigabytes past its structure; or the structure
    itself, utils_nisar.metadata_walk) in ONE request of the route, and keeps their bytes not kept yet as they are. The
    kept ranges do not overlap, and a read is served from consecutive kept ranges that touch. Everything fetched is kept
    for the life of the object (one granule); the requests and bytes fetched are counted in the attributes requests and
    bytes_read.

    Every network operation is the route's read_ranges(ranges): it takes a list of (offset, length) and returns a list
    of bytes of exactly those lengths, with the route's own retries.

    Examples
    --------
    >>> remote = _NisarRemoteFile(lambda ranges: [data[offset:offset + length] for offset, length in ranges])
    """

    def __init__(self, read_ranges, size=None, head=None):
        """
        Parameters
        ----------
        read_ranges : callable
            read_ranges(ranges) -> a list of bytes, one per (offset, length) of ranges, of exactly that length: one
            network operation of the route, with its retries.
        size : int or None
            The size of the file when the route knows it (the direct route's HEAD); None reads it from the superblock.
        head : int or None
            The bytes of the first request (at least 52, the superblock's end-of-file address); None is
            _NISAR_HEAD_BYTES (64 MiB).

        Raises
        ------
        IOError
            When the head does not start with the HDF5 signature (the route retries it), or a read gives other
            lengths than the ones asked for.
        ValueError
            When size is given and differs from the end-of-file address of the superblock, or the superblock version
            is not 0, 1, 2 or 3.

        Examples
        --------
        >>> _NisarRemoteFile(read_ranges, size=file_size)
        >>> _NisarRemoteFile(read_ranges, head=_NISAR_RAW_HEAD_BYTES)
        """
        import struct
        super().__init__()
        self._read_ranges = read_ranges
        self._position = 0
        # page index -> the bytes of the page; the kept ranges (of prefetch, and a head that is not whole pages), not
        # overlapping: sorted starts and (start, end, bytes)
        self._pages = {}
        self._starts = []
        self._ranges = []
        self.requests = 0
        self.bytes_read = 0
        head_bytes = _NISAR_HEAD_BYTES if head is None else int(head)
        length = head_bytes if size is None else min(head_bytes, size)
        head = self._fetch([(0, length)])[0]
        if not bytes(head[:8]) == b'\x89HDF\r\n\x1a\n':
            raise IOError(f'NISAR metadata is not HDF5: the first bytes are {bytes(head[:100])!r}')
        # the end-of-file address of the superblock (little-endian unsigned 64 bit): version 0 at bytes 40-48,
        # version 1 at 44-52 (4 more bytes of the indexed storage K), versions 2 and 3 at 28-36
        version = head[8]
        field = {0: 40, 1: 44, 2: 28, 3: 28}.get(version)
        if field is None:
            raise ValueError(f'NISAR metadata: HDF5 superblock version {version} is not supported')
        eof = struct.unpack('<Q', bytes(head[field:field + 8]))[0]
        if size is not None and size != eof:
            raise ValueError(f'NISAR file size {size} differs from the end of file {eof} of its HDF5 superblock')
        self.size = eof
        # the head kept as pages (a head padded past a smaller file is cut at its end); a part shorter than its page
        # (a head that ends inside a page) as a kept range
        view = memoryview(head)[:min(len(head), eof)]
        for k in range(0, len(view), _NISAR_PAGE_BYTES):
            piece = view[k:k + _NISAR_PAGE_BYTES]
            if len(piece) == min(_NISAR_PAGE_BYTES, eof - k):
                self._pages[k // _NISAR_PAGE_BYTES] = piece
            else:
                self._starts.append(k)
                self._ranges.append((k, k + len(piece), piece))

    def _fetch(self, ranges):
        """
        The bytes of the ranges by one call of read_ranges, counted in requests and bytes_read.

        Parameters
        ----------
        ranges : list of tuple
            (offset, length) of each range.

        Returns
        -------
        list of bytes
            The bytes of each range.

        Raises
        ------
        IOError
            When read_ranges gives other lengths than the ones asked for.

        Examples
        --------
        >>> remote._fetch([(0, 16)])
        """
        data = self._read_ranges(list(ranges))
        if len(data) != len(ranges) or any(len(d) != n for d, (_, n) in zip(data, ranges)):
            raise IOError(f'NISAR metadata read: got {[len(d) for d in data]} bytes for the ranges {list(ranges)}')
        self.requests += 1
        self.bytes_read += sum(n for _, n in ranges)
        return data

    def _kept(self, start, end):
        """
        The bytes start..end from the kept ranges, as pieces of consecutive ranges that touch, or None when a byte is
        not in a kept range.

        Parameters
        ----------
        start : int
            First byte.
        end : int
            Byte after the last one.

        Returns
        -------
        list of memoryview or None
            The pieces in order, or None.

        Examples
        --------
        >>> remote._kept(0, 16)
        """
        import bisect
        pieces = []
        position = start
        i = bisect.bisect_right(self._starts, start) - 1
        while position < end:
            if i < 0 or i >= len(self._ranges):
                return None
            first, last, data = self._ranges[i]
            if not first <= position < last:
                return None
            stop = min(end, last)
            pieces.append(memoryview(data)[position - first:stop - first])
            position = stop
            i += 1
        return pieces

    def _missing(self, offset, length):
        """
        The parts of the bytes offset..offset + length (cut at the size) that are neither in a kept page nor in a kept
        range.

        Parameters
        ----------
        offset : int
            First byte.
        length : int
            Number of bytes.

        Returns
        -------
        list of tuple
            (start, end) of each part not kept, in order; parts that touch are joined.

        Examples
        --------
        >>> remote._missing(0, 4096)
        """
        import bisect
        page = _NISAR_PAGE_BYTES
        end = min(offset + length, self.size)
        position = max(0, offset)
        parts = []
        while position < end:
            k = position // page
            kept = self._pages.get(k)
            if kept is not None and position < k * page + len(kept):
                position = min(end, k * page + len(kept))
                continue
            i = bisect.bisect_right(self._starts, position) - 1
            if i >= 0 and position < self._ranges[i][1]:
                position = min(end, self._ranges[i][1])
                continue
            # not kept: up to the next kept range or the next page, whichever comes first
            stop = min(end, (k + 1) * page)
            if i + 1 < len(self._starts):
                stop = min(stop, self._starts[i + 1])
            if parts and parts[-1][1] == position:
                parts[-1] = (parts[-1][0], stop)
            else:
                parts.append((position, stop))
            position = stop
        return parts

    def _pieces(self, start, end, fetch=True):
        """
        The bytes start..end as pieces, page by page: a kept page, else a kept range of prefetch, else (fetch) the page
        fetched now and kept.

        Parameters
        ----------
        start : int
            First byte.
        end : int
            Byte after the last one, at most the size.
        fetch : bool
            True fetches the missing pages; False gives None when a piece is not kept.

        Returns
        -------
        list of memoryview or None
            The pieces in order, or None (fetch False) when some bytes are not kept.

        Examples
        --------
        >>> remote._pieces(0, 16)
        """
        pieces = []
        page = _NISAR_PAGE_BYTES
        for k in range(start // page, (end - 1) // page + 1):
            a, b = max(start, k * page), min(end, (k + 1) * page)
            if k not in self._pages:
                kept = self._kept(a, b)
                if kept is not None:
                    pieces += kept
                    continue
                if not fetch:
                    return None
                length = min(page, self.size - k * page)
                self._pages[k] = memoryview(self._fetch([(k * page, length)])[0])
            pieces.append(self._pages[k][a - k * page:b - k * page])
        return pieces

    def prefetch(self, ranges):
        """
        Fetch the given byte ranges that are not kept (wholly) in ONE call of read_ranges and keep their bytes that are
        not kept yet as they are (not as pages); ranges past the end of the file are cut at it, empty ones ignored.

        Parameters
        ----------
        ranges : iterable of tuple
            (offset, length) of each range, such as the storage of the values of the metadata datasets.

        Examples
        --------
        >>> remote.prefetch([(0, 16), (1024, 16)])
        """
        import bisect
        missing = set()
        for offset, length in ranges:
            length = min(length, self.size - offset)
            if offset < 0 or length <= 0:
                continue
            if self._missing(offset, length):
                missing.add((offset, length))
        if not missing:
            return
        missing = sorted(missing)
        for (offset, length), data in zip(missing, self._fetch(missing)):
            # only the parts not kept yet (by a page, an earlier range or an overlapping one of this call): the kept
            # ranges do not overlap
            view = memoryview(data)
            for a, b in self._missing(offset, length):
                i = bisect.bisect_right(self._starts, a)
                self._starts.insert(i, a)
                self._ranges.insert(i, (a, b, view[a - offset:b - offset]))

    def readable(self):
        """
        Whether the file can be read: always True.

        Examples
        --------
        >>> remote.readable()
        True
        """
        return True

    def seekable(self):
        """
        Whether the file supports seek: always True.

        Examples
        --------
        >>> remote.seekable()
        True
        """
        return True

    def tell(self):
        """
        The current position in the file.

        Examples
        --------
        >>> remote.tell()
        """
        return self._position

    def seek(self, offset, whence=0):
        """
        Move the position: from the start (whence 0), the current position (1) or the end (2).

        Parameters
        ----------
        offset : int
            The offset in bytes.
        whence : int, optional
            0, 1 or 2 as io.IOBase.seek. Default 0.

        Returns
        -------
        int
            The new position.

        Raises
        ------
        ValueError
            For another whence or a negative position.

        Examples
        --------
        >>> remote.seek(0, 2)
        """
        if whence == 0:
            position = offset
        elif whence == 1:
            position = self._position + offset
        elif whence == 2:
            position = self.size + offset
        else:
            raise ValueError(f'whence {whence} is not 0, 1 or 2')
        if position < 0:
            raise ValueError(f'negative seek position {position}')
        self._position = position
        return position

    def readinto(self, buffer):
        """
        Read bytes from the current position into a buffer: the bytes not kept are fetched as the pages that cover
        them.

        Parameters
        ----------
        buffer : bytearray or memoryview
            The buffer to fill.

        Returns
        -------
        int
            The number of bytes read: 0 at the end of the file.

        Examples
        --------
        >>> remote.readinto(bytearray(96))
        """
        n = min(len(buffer), max(0, self.size - self._position))
        if n == 0:
            return 0
        out = memoryview(buffer).cast('B')
        pos = 0
        for piece in self._pieces(self._position, self._position + n):
            out[pos:pos + len(piece)] = piece
            pos += len(piece)
        self._position += n
        return n


class ASF(progressbar_joblib):
    import pandas as pd
    from datetime import timedelta

    def __init__(self, username=None, password=None):
        """Initialize ASF downloader.

        Parameters
        ----------
        username : str, optional
            Earthdata Login username. If not provided, uses cache proxy.
        password : str, optional
            Earthdata Login password. If not provided, uses cache proxy.

        Notes
        -----
        When no credentials provided, downloads use Cloudflare cache proxy
        at s1-cache-asf.insar.dev which handles authentication internally. No line is printed here: ASF.download
        prints the NOTE line when its reads go through a cache proxy (no account and no origin).
        """
        self.username = username
        self.password = password

    def _get_asf_session(self):
        """Get authenticated session for ASF downloads.

        Returns a session with no login if no credentials (uses cache proxy).
        """
        if self.username is None:
            # Cache proxy handles auth - just need a plain session
            return _NetrcFreeSession()
        return asf_search.ASFSession().auth_with_creds(self.username, self.password)

    def _get_burst_url(self, original_url):
        """Convert ASF burst URL to cache proxy URL if no credentials."""
        if self.username is None and original_url.startswith(_ASF_BURST_HOST):
            return original_url.replace(_ASF_BURST_HOST, _S1_CACHE_PROXY)
        return original_url

    @staticmethod
    def _detect_mission(granule_name):
        """Detect satellite mission from granule/burst name.

        Parameters
        ----------
        granule_name : str
            Granule identifier (S1 burst, NISAR granule, ALOS-2 subswath or ALOS-1 PALSAR product).

        Returns
        -------
        str
            'S1' for Sentinel-1, 'S1RAW' for a Sentinel-1 RAW burst (a name starting with S1_ and ending with -RAW),
            'NISARRAW' for a NISAR raw (RRSD) frame (a name starting with NISAR_ and ending with -RRSD, the ID
            `<RSLC fileID>-RRSD` of ASF.search(..., processingLevel='RRSD')), 'NISAR' for NISAR, 'ALOS2' for ALOS-2 (a
            name starting with ALOS2), 'ALOS1' for ALOS-1 PALSAR (a name starting with ALPSRP).

        Raises
        ------
        ValueError
            If mission cannot be detected from name.

        Examples
        --------
        >>> ASF._detect_mission('ALOS2592361150-250512-WBDR1.1__A-F2')
        'ALOS2'
        >>> ASF._detect_mission('ALPSRP131296360-L1.1')
        'ALOS1'
        >>> ASF._detect_mission('S1_202699_IW2_20240703T051908_VV_4680-RAW')
        'S1RAW'
        >>> ASF._detect_mission('NISAR_L1_PR_RSLC_009_019_A_011_4005_DHDH_A_20251229T120541_20251229T120616_P05023_N_F_J_002-RRSD')
        'NISARRAW'
        """
        if granule_name.startswith('S1_') and granule_name.endswith('-BURST'):
            return 'S1'
        elif granule_name.startswith('S1_') and granule_name.endswith('-RAW'):
            return 'S1RAW'
        elif granule_name.startswith('NISAR_') and granule_name.endswith('-RRSD'):
            return 'NISARRAW'
        elif granule_name.startswith('NISAR_'):
            return 'NISAR'
        elif granule_name.startswith('ALOS2'):
            return 'ALOS2'
        elif granule_name.startswith('ALPSRP'):
            return 'ALOS1'
        else:
            raise ValueError(f"Unknown mission for granule: {granule_name}. "
                           f"Expected S1_*-BURST, S1_*-RAW, NISAR_*-RRSD, NISAR_*, ALOS2* or ALPSRP* format.")

    @staticmethod
    def _burst_exists(basedir, burst):
        """
        Check if a burst is completely downloaded with all required files.

        Parameters
        ----------
        basedir : str
            Base directory containing burst data.
        burst : str
            Burst name like 'S1_370328_IW1_20150121T134421_VV_DBBE-BURST'.

        Returns
        -------
        bool
            True if all files of the burst exist and are regular files: the 4 of the burst, and for an IW1 or IW3 burst
            its IW2 annotation (annotation/<name>.xml with the burst name changed to IW2), which a burst downloaded
            before lacks (ASF fetches the burst again). An empty one raises.
        """
        import os
        from glob import glob
        from .utils_files import exists

        # Extract burstId pattern from burst name (orbital path unknown, use wildcard)
        # burst: S1_370328_IW1_20150121T134421_VV_DBBE-BURST
        # burstId: 071_370328_IW1 (path number varies)
        parts = burst.split('_')
        burstid_pattern = f'*_{parts[1]}_{parts[2]}'

        # Find matching burstId directory
        matching_dirs = glob(burstid_pattern, root_dir=basedir)
        if not matching_dirs:
            return False
        if len(matching_dirs) > 1:
            raise ValueError(f'ERROR: Multiple burstId directories found for {burst}: {matching_dirs}. '
                           f'This indicates inconsistent data that cannot be processed.')

        burst_dir = os.path.join(basedir, matching_dirs[0])

        # Define expected file paths: the measurement is <burst>.nc, or the legacy <burst>.tiff
        from .utils_S1 import measurement_path
        files = [
            measurement_path(os.path.join(burst_dir, 'measurement'), burst),
            os.path.join(burst_dir, 'annotation', f'{burst}.xml'),
            os.path.join(burst_dir, 'calibration', f'{burst}.xml'),
            os.path.join(burst_dir, 'noise', f'{burst}.xml'),
        ]
        # the IW2 annotation of an IW1 or IW3 burst: the burst name with its subswath token changed to IW2
        if parts[2] in ('IW1', 'IW3'):
            files.append(os.path.join(burst_dir, 'annotation', '_'.join(parts[:2] + ['IW2'] + parts[3:]) + '.xml'))

        # Check all files: exist and regular file; every one is checked, so that an empty one raises
        present = [exists(filepath) and os.path.isfile(filepath) for filepath in files]
        return all(present)

    @staticmethod
    def _nisar_path(basedir, granule_id, polarization):
        """The output file of one polarization of a NISAR granule."""
        import os

        # Parse granule ID to get output filename
        # NISAR_L1_PR_RSLC_006_172_A_008_2005_DHDH_A_20251204T024618_...
        # Output: track_frame/NSR_172_008_20251204T024618_HH.h5
        parts = granule_id.replace('.h5', '').split('_')
        track = int(parts[5])  # 172
        frame = int(parts[7])  # 008
        datetime_str = parts[11][:15]  # 20251204T024618

        # Files are stored in track_frame subdirectory
        subdir = f"{track:03d}_{frame:03d}"
        out_name = f"NSR_{track:03d}_{frame:03d}_{datetime_str}_{polarization}.h5"
        return os.path.join(basedir, subdir, out_name)

    @staticmethod
    def _nisar_exists(basedir, granule_id, polarization):
        """Check if NISAR per-pol file exists.

        Parameters
        ----------
        basedir : str
            Base directory containing NISAR data.
        granule_id : str
            Full NISAR granule ID.
        polarization : str
            Single polarization to check (e.g., 'HH').

        Returns
        -------
        bool
            True if output file exists. An empty one raises.
        """
        from .utils_files import exists
        return exists(ASF._nisar_path(basedir, granule_id, polarization))

    @staticmethod
    def _nisar_complete(basedir, granule_id, polarizations, frequency):
        """Whether every file of a NISAR granule already exists, for skip_exist=True.

        Parameters
        ----------
        basedir : str
            Base directory containing NISAR data.
        granule_id : str
            Full NISAR granule ID.
        polarizations : list or None
            The requested polarizations. None: the polarizations the product has, read from the metadata of a file
            of the granule that exists: the attribute granulePolarizations of the listOfPolarizations of each frequency it
            holds (the dataset's values are the file's own polarization), or, in a file written before that attribute,
            the dataset's values (then the granule's list).
        frequency : str or list
            The requested frequencies: 'A', 'B' or ['A', 'B']. An existing file without one that the product has raises
            (utils_nisar.check_bands).

        Returns
        -------
        bool
            True when every file of the granule exists; False with polarizations=None and no file of the granule.
            An empty file raises.
        """
        from .utils_files import h5open
        from .utils_nisar import check_bands

        def present(pols):
            # every file is checked, so that an empty one, or one without a requested frequency, raises
            found = [ASF._nisar_exists(basedir, granule_id, p) for p in pols]
            for p in (p for p, held in zip(pols, found) if held):
                check_bands(ASF._nisar_path(basedir, granule_id, p), granule_id, p, frequency, 'science/LSAR/RSLC/swaths')
            return found

        linear = ['HH', 'HV', 'VH', 'VV']
        if polarizations is None:
            first = next((p for p in linear if ASF._nisar_exists(basedir, granule_id, p)), None)
            if first is None:
                return False
            path = ASF._nisar_path(basedir, granule_id, first)
            # a file holds the frequencies it was downloaded with, each with the product's list: the attribute
            # granulePolarizations of its listOfPolarizations (whose values are the file's polarization), or the values of
            # a file written before that attribute
            with h5open(path) as h5:
                keys = [f'science/LSAR/RSLC/swaths/{freq}/listOfPolarizations' for freq in ('frequencyA', 'frequencyB')]
                lists = [h5[key].attrs['granulePolarizations'] if 'granulePolarizations' in h5[key].attrs else h5[key][()]
                         for key in keys if key in h5]
            if not lists:
                print(f'WARNING: {path} has no science/LSAR/RSLC/swaths/frequency*/listOfPolarizations, so the '
                      f'polarizations of the product are unknown here: its metadata is downloaded to find them, and '
                      f'the files that exist are not downloaded again.')
                present(linear)
                return False
            listed = {v.decode() if isinstance(v, bytes) else str(v) for values in lists for v in values}
            polarizations = [p for p in linear if p in listed]
        return bool(polarizations) and all(present(polarizations))

    @staticmethod
    def _nisar_pols(polarizations, available, granule_id):
        """The polarizations of a NISAR granule to download: the requested ones that the product has (a WARNING
        names the others), or every one it has for polarizations=None."""
        if polarizations is None:
            return list(available)
        missing = [p for p in polarizations if p not in available]
        if missing:
            print(f'WARNING: Polarizations {missing} not available in {granule_id}')
        return [p for p in polarizations if p in available]

    @staticmethod
    def _nisar_band_pols(polarizations, bands, frequency, granule_id):
        """The polarizations of a NISAR RSLC granule to download at the requested frequencies.

        A granule can hold other polarizations in frequencyB than in frequencyA (such as HH and HV beside a quad-pol
        frequencyA). A polarization that no requested frequency holds has no raster to write: it is dropped, with one
        WARNING naming all of them (ASF._nisar_pols).

        Parameters
        ----------
        polarizations : list or None
            The requested polarizations; None: every one of frequencyA.
        bands : dict
            {frequency letter: the list of polarizations of that frequency in the granule}; 'A' is always given.
        frequency : str or list
            The requested frequency letters: 'A', 'B' or a list of them.
        granule_id : str
            The granule ID, in the texts.

        Returns
        -------
        list of str
            The polarizations with a raster in at least one requested frequency, never empty.

        Raises
        ------
        ValueError
            When no requested polarization is left.

        Examples
        --------
        >>> ASF._nisar_band_pols(['HH'], {'A': ['HH', 'HV', 'VH', 'VV'], 'B': ['HH', 'HV']}, 'B', 'GRANULE')
        ['HH']
        """
        letters = [frequency] if isinstance(frequency, str) else list(frequency)
        where = f"frequency{'+'.join(letters)} of {granule_id}"
        available = [p for p in bands['A'] if any(p in bands.get(letter, ()) for letter in letters)]
        pols = ASF._nisar_pols(bands['A'] if polarizations is None else polarizations, available, where)
        if not pols:
            raise ValueError(f'No requested polarization in {where}')
        return pols

    @staticmethod
    def _alos2_parse(granule):
        """
        Parse the ID of one ALOS-2 ScanSAR subswath, `<fileID>-F<n>`, without network.

        The fileID is ALOS2 + orbit (5 digits) + frame (4 digits) + '-' + YYMMDD + '-' + the product code (mode, one
        letter, '1.1__', one letter), as the column sceneName of ASF.search gives it; F<n> is the subswath 1..5.

        Parameters
        ----------
        granule : str
            The subswath ID, such as 'ALOS2592361150-250512-WBDR1.1__A-F2'.

        Returns
        -------
        dict
            'scene' (ALOS2 + orbit + frame + '-' + YYMMDD), 'fileID', 'orbit', 'frame', 'path'
            ((14 * orbit + 23) mod 207 + 1), 'date' ('YYYYMMDD'), 'mode' (the three mode letters of the product
            code: one for the HH products, one for the HH+HV products) and 'subswath' (int).

        Raises
        ------
        ValueError
            One line, for an ID that is not an ALOS-2 subswath ID, a scene name without the product code, a fileID
            without its subswath, a product other than the 5-subswath ScanSAR products in HH or HH+HV, or a subswath
            outside F1..F5.

        Examples
        --------
        >>> ASF._alos2_parse('ALOS2592361150-250512-WBDR1.1__A-F2')['path']
        86
        """
        import re
        m = re.match(r'^(ALOS2(\d{5})(\d{4})-(\d{6}))(?:-([A-Z]{3})[A-Z]1\.1__[A-Z])?(?:-F(\d))?$', granule)
        if m is None:
            raise ValueError(f"Not an ALOS-2 subswath ID: {granule}")
        if m.group(5) is None:
            raise ValueError(f"ALOS-2 ID {granule} needs the fileID with its subswath, such as <fileID>-F1 "
                             f"(column sceneName of ASF.search)")
        fileID = granule if m.group(6) is None else granule[:m.start(6) - 2]
        if m.group(6) is None:
            raise ValueError(f"ALOS-2 ID {granule} names no subswath: use {fileID}-F1, {fileID}-F2, {fileID}-F3, "
                             f"{fileID}-F4 or {fileID}-F5")
        mode = m.group(5)
        if mode not in ('WBD', 'WBS'):
            raise ValueError(f"ALOS-2 product {granule} is not supported: only the 5-subswath ScanSAR products in HH or "
                             f"HH+HV are")
        n = int(m.group(6))
        if not 1 <= n <= 5:
            raise ValueError(f"ALOS-2 subswath F{n} of {granule} does not exist (F1..F5)")
        orbit = int(m.group(2))
        return {'scene': m.group(1), 'fileID': fileID, 'orbit': orbit, 'frame': int(m.group(3)),
                'path': (14 * orbit + 23) % 207 + 1, 'date': '20' + m.group(4), 'mode': mode, 'subswath': n}

    @staticmethod
    def _alos2_path(basedir, info, polarization=None):
        """
        The file of an ALOS-2 subswath: `<basedir>/<path>_<frame>_F<n>/AL2_<path>_<frame>_F<n>_<YYYYMMDD>_<pol>.img`,
        or its `.led` (no polarization) for polarization=None.

        Parameters
        ----------
        basedir : str
            The download folder.
        info : dict
            The subswath as ASF._alos2_parse gives it.
        polarization : str or None, optional
            The polarization of the image file; None for the leader file. Default None.

        Returns
        -------
        str
            The path of the file.

        Examples
        --------
        >>> ASF._alos2_path('data', ASF._alos2_parse('ALOS2592361150-250512-WBDR1.1__A-F2'), 'HH')
        'data/086_1150_F2/AL2_086_1150_F2_20250512_HH.img'
        """
        import os
        name = f"{info['path']:03d}_{info['frame']:04d}_F{info['subswath']}"
        suffix = '.led' if polarization is None else f'_{polarization}.img'
        return os.path.join(basedir, name, f"AL2_{name}_{info['date']}{suffix}")

    @staticmethod
    def _remove_empty_folder(basedir, folder):
        """
        Remove the folder of an ALOS-1 product or ALOS-2 subswath that failed, when it holds nothing: only a folder
        directly inside basedir (checked on the absolute paths), and only when empty (os.rmdir). A folder elsewhere,
        a missing one and one that holds a file stay.

        Parameters
        ----------
        basedir : str
            The download folder.
        folder : str
            The folder of the product (ASF._alos1_path) or subswath (ASF._alos2_path).

        Returns
        -------
        bool
            Whether the folder was removed.

        Examples
        --------
        >>> ASF._remove_empty_folder('data', 'other/086_1150_F2')
        False
        """
        import os
        if os.path.dirname(os.path.abspath(folder)) != os.path.abspath(basedir):
            return False
        try:
            os.rmdir(folder)
        except OSError:
            # missing, or holds a file
            return False
        return True

    @staticmethod
    def _alos2_pols(polarizations, info):
        """
        The polarizations of an ALOS-2 subswath to download: its product has HH and HV (HH+HV) or HH (HH); the
        requested ones that it has (a WARNING names the others), or every one it has for polarizations=None.

        Parameters
        ----------
        polarizations : list or None
            The requested polarizations.
        info : dict
            The subswath as ASF._alos2_parse gives it.

        Returns
        -------
        list
            The polarizations to download.

        Examples
        --------
        >>> ASF._alos2_pols(None, ASF._alos2_parse('ALOS2592361150-250512-WBDR1.1__A-F2'))
        ['HH', 'HV']
        """
        available = ['HH', 'HV'] if info['mode'] == 'WBD' else ['HH']
        if polarizations is None:
            return list(available)
        missing = [p for p in polarizations if p not in available]
        if missing:
            print(f"WARNING: Polarizations {missing} not available in {info['fileID']}-F{info['subswath']}")
        return [p for p in polarizations if p in available]

    @staticmethod
    def _alos2_complete(basedir, info, polarizations):
        """
        Whether every file of an ALOS-2 subswath already exists, for skip_exist=True, without network: its `.led`
        and the `.img` of every polarization of ASF._alos2_pols.

        Parameters
        ----------
        basedir : str
            The download folder.
        info : dict
            The subswath as ASF._alos2_parse gives it.
        polarizations : list or None
            The requested polarizations (None: every one the product has).

        Returns
        -------
        bool
            True when every file exists. An empty file raises.

        Examples
        --------
        >>> ASF._alos2_complete('data', ASF._alos2_parse('ALOS2592361150-250512-WBDR1.1__A-F2'), None)
        """
        from .utils_files import exists
        files = [ASF._alos2_path(basedir, info)] + [ASF._alos2_path(basedir, info, p)
                                                    for p in ASF._alos2_pols(polarizations, info)]
        # every file is checked, so that an empty one raises
        return all([exists(path) for path in files])

    @staticmethod
    def _alos1_parse(granule):
        """
        Parse the ID of one ALOS-1 PALSAR L1.1 (SLC) product, `ALPSRP<orbit><frame>-L1.1`, or L1.0 (raw signal data)
        product, `ALPSRP<orbit><frame>-L1.0`, without network.

        The ID is the product's fileID in the ASF catalog (the column sceneName of ASF.search): ALPSRP + orbit (5
        digits) + frame (4 digits) + '-L1.1' or '-L1.0' (measured 2026-11-23: the L1.0 fileID, such as
        'ALPSRP055006360-L1.0', and its ZIP 'ALPSRP055006360-L1.0.zip'). The path is (46 * orbit + 84) mod 671 + 1
        (checked against the catalog's pathNumber of 17,500 L1.1 products of 283 paths, 3..671, 2026-11-22). The ID
        holds no date: 'date' is the UTC date of the scene centre predicted from the orbit and the frame, t =
        2006-01-24T01:30:51.5 UTC + 5923.0978 s * (orbit + frame / 7200), fitted to the catalog's scene centres of the
        same 17,500 products (largest error 214 s): it can be one day off for a scene within minutes of midnight. The
        files of a product are named with the date of its first image line (ASF._download_alos1); ASF._alos1_complete
        looks for them within one day of this date (a path and frame repeat every 46 days).

        Parameters
        ----------
        granule : str
            The product ID, such as 'ALPSRP131296360-L1.1' or 'ALPSRP055006360-L1.0'.

        The level is the ID's suffix, 'L1.1' or 'L1.0': the supported levels, which ASF.download and the file names
        (ASF._alos1_path) follow (info['level']).

        Returns
        -------
        dict
            'scene' (ALPSRP + orbit + frame), 'fileID', 'level' ('L1.1' or 'L1.0'), 'orbit', 'frame', 'path' and
            'date' ('YYYYMMDD', predicted).

        Raises
        ------
        ValueError
            One line, for an ID that is not an ALOS-1 PALSAR product ID, a scene name without the '-L1.1' or '-L1.0'
            suffix, or a product of another level than L1.1 and L1.0.

        Examples
        --------
        >>> ASF._alos1_parse('ALPSRP131296360-L1.1')['path']
        119
        >>> ASF._alos1_parse('ALPSRP131296360-L1.1')['date']
        '20080712'
        >>> ASF._alos1_parse('ALPSRP055006360-L1.0')['level']
        'L1.0'
        """
        import re
        from datetime import datetime, timedelta, timezone
        m = re.match(r'^(ALPSRP(\d{5})(\d{4}))(?:-(.+))?$', granule)
        if m is None:
            raise ValueError(f"Not an ALOS-1 PALSAR product ID: {granule}")
        if m.group(4) is None:
            raise ValueError(f"ALOS-1 ID {granule} needs the product suffix: use {granule}-L1.1 (SLC) or "
                             f"{granule}-L1.0 (raw) (column sceneName of ASF.search)")
        # the supported levels (the ID suffix)
        if m.group(4) not in ('L1.1', 'L1.0'):
            raise ValueError(f"ALOS-1 product {granule} is not supported: only the L1.1 (SLC) and L1.0 (raw) products "
                             f"are")
        orbit, frame = int(m.group(2)), int(m.group(3))
        centre = datetime(2006, 1, 24, 1, 30, 51, 500000, tzinfo=timezone.utc) + \
            timedelta(seconds=5923.0978 * (orbit + frame / 7200))
        return {'scene': m.group(1), 'fileID': granule, 'level': m.group(4), 'orbit': orbit, 'frame': frame,
                'path': (46 * orbit + 84) % 671 + 1, 'date': centre.strftime('%Y%m%d')}

    @staticmethod
    def _alos1_path(basedir, info, polarization=None):
        """
        The file of an ALOS-1 product: `<basedir>/<path>_<frame>_<offnadir>/AL1_<path>_<frame>_<offnadir>_<YYYYMMDD>_<pol>.img`,
        or its `.led` (no polarization) for polarization=None; <offnadir> is the off-nadir angle in tenths of a degree
        (3 digits). The one place where the names of the ALOS-1 files are formed, per level (info['level']): an L1.1
        (SLC) product as above, an L1.0 (raw) product with the same folder and file names,
        `<path>_<frame>_<offnadir>/AL1_<path>_<frame>_<offnadir>_<YYYYMMDD>_<pol>.raw`, the `.raw` extension for its
        image files, and its own `.led`. Raw and SLC products are downloaded into different base folders (their leader
        files have the same name).

        Parameters
        ----------
        basedir : str
            The download folder.
        info : dict
            The product as ASF._alos1_parse gives it, with 'offnadir' (degrees, from the product's leader file) and
            'date' ('YYYYMMDD', of the first image line) added by the download.
        polarization : str or None, optional
            The polarization of the image file; None for the leader file. Default None.

        Returns
        -------
        str
            The path of the file.

        Examples
        --------
        >>> ASF._alos1_path('data', dict(ASF._alos1_parse('ALPSRP131296360-L1.1'), offnadir=34.3), 'HV')
        'data/119_6360_343/AL1_119_6360_343_20080712_HV.img'
        >>> ASF._alos1_path('data', dict(ASF._alos1_parse('ALPSRP055006360-L1.0'), offnadir=34.3, date='20070205'), 'HH')
        'data/118_6360_343/AL1_118_6360_343_20070205_HH.raw'
        """
        import os
        name = f"{info['path']:03d}_{info['frame']:04d}_{int(round(info['offnadir'] * 10)):03d}"
        raw = info['level'] == 'L1.0'
        suffix = '.led' if polarization is None else f"_{polarization}{'.raw' if raw else '.img'}"
        return os.path.join(basedir, name, f"AL1_{name}_{info['date']}{suffix}")

    @staticmethod
    def _alos1_pols(polarizations, available, granule):
        """
        The polarizations of an ALOS-1 product to download: the requested ones that it has (a WARNING names the
        others), or every one it has for polarizations=None. The product's polarizations are its image files, the same
        for its L1.1 (SLC) and L1.0 (raw) products (FBS: HH or VV; FBD: HH and HV or VV and VH; PLR: HH, HV, VH and
        VV).

        Parameters
        ----------
        polarizations : list or None
            The requested polarizations.
        available : list
            The polarizations of the product.
        granule : str
            The product ID, for the WARNING.

        Returns
        -------
        list
            The polarizations to download.

        Examples
        --------
        >>> ASF._alos1_pols(None, ['HH', 'HV'], 'ALPSRP131296360-L1.1')
        ['HH', 'HV']
        >>> ASF._alos1_pols(['HV'], ['HH', 'HV'], 'ALPSRP131296360-L1.1')
        ['HV']
        """
        if polarizations is None:
            return list(available)
        missing = [p for p in polarizations if p not in available]
        if missing:
            print(f'WARNING: Polarizations {missing} not available in {granule}')
        return [p for p in polarizations if p in available]

    @staticmethod
    def _stored_lines(paths, lines, record_length):
        """
        The lines of the source image that the first existing one of some cropped ALOS image files holds.

        Parameters
        ----------
        paths : list of str
            The image files of the other polarizations of the product.
        lines : int
            The number of lines of the source image.
        record_length : int
            The record length of the source image.

        Returns
        -------
        tuple or None
            (path, start, end): the file and its 0-based lines of the source image, end exclusive
            (utils_alos2_ceos.crop_lines). None when no file exists.

        Raises
        ------
        ValueError
            When the file holds lines beyond the source image.

        Examples
        --------
        >>> ASF._stored_lines(['118_6360_343/AL1_118_6360_343_20070205_HH.img'], 18432, 37788)
        """
        import os
        from .utils_files import exists
        from .utils_alos2_ceos import crop_lines, DESCRIPTOR
        for path in paths:
            if exists(path):
                with open(path, 'rb') as f:
                    start, end = crop_lines(f.read(DESCRIPTOR + 16), record_length)
                if end > lines:
                    raise ValueError(f"{os.path.basename(path)} holds lines {start}..{end}, beyond the {lines} lines of "
                                     f"the product")
                return path, start, end
        return None

    @staticmethod
    def _added_window(window, stored):
        """
        The line window of a polarization added to a stored one: the stored lines, as the polarizations of a date are read by
        the same lines.

        Parameters
        ----------
        window : tuple of int
            (start, end), the lines the request needs.
        stored : tuple
            (path, start, end) of the stored image (ASF._stored_lines).

        Returns
        -------
        tuple of int
            (start, end) of the stored image.

        Raises
        ------
        ValueError
            When the stored lines do not hold the window.

        Examples
        --------
        >>> ASF._added_window((1024, 2048), ('118_6360_343/AL1_118_6360_343_20070205_HH.img', 512, 2560))
        (512, 2560)
        """
        import os
        path, start, end = stored
        if window[0] < start or window[1] > end:
            raise ValueError(f"lines {window[0]}..{window[1]} are needed and {os.path.basename(path)} holds {start}..{end}: "
                             f"download all polarizations in one call with skip_exist=False")
        return start, end

    @staticmethod
    def _alos1_complete(basedir, info, polarizations):
        """
        Whether every file of an ALOS-1 product already exists, for skip_exist=True, without network.

        The files of a product are found by its path and frame and a date within one day of the predicted date of
        ASF._alos1_parse, at any off-nadir angle (a path and frame repeat every 46 days, so at most one product
        matches), in its folder (ASF._alos1_path: `<path>_<frame>_<offnadir>` for both levels, with `.img` image files
        for L1.1 and `.raw` image files for L1.0). The product is complete when its
        `.led` exists and either the image file of every requested polarization exists, or the image files that exist
        are as many as the product's image channels (the number of channels of the data set summary record of the
        `.led`, bytes 389-392): every polarization the product has. With polarizations=None only the second rule
        applies.

        Parameters
        ----------
        basedir : str
            The download folder.
        info : dict
            The product as ASF._alos1_parse gives it.
        polarizations : list or None
            The requested polarizations (None: every one the product has).

        Returns
        -------
        bool
            True when every file exists. An empty file raises.

        Raises
        ------
        ValueError
            When more than one leader file matches the product.

        Examples
        --------
        >>> ASF._alos1_complete('data', ASF._alos1_parse('ALPSRP131296360-L1.1'), None)
        False
        >>> ASF._alos1_complete('data', ASF._alos1_parse('ALPSRP055006360-L1.0'), ['HH'])
        False
        """
        import os
        from glob import glob
        from datetime import datetime, timedelta
        from .utils_files import exists
        from .utils_alos2_orbit import _record, _field
        day = datetime.strptime(info['date'], '%Y%m%d')
        dates = [(day + timedelta(days=k)).strftime('%Y%m%d') for k in (-1, 0, 1)]
        name = f"{info['path']:03d}_{info['frame']:04d}"
        raw = info['level'] == 'L1.0'
        folder, extension = f'{name}_???', ('.raw' if raw else '.img')
        leds = sorted({p for d in dates for p in glob(os.path.join(folder, f'AL1_{name}_???_{d}.led'),
                                                         root_dir=basedir)})
        if not leds:
            return False
        if len(leds) > 1:
            raise ValueError(f"Multiple ALOS-1 leader files found for {info['fileID']}: {leds}")
        led_path = os.path.join(basedir, leds[0])
        if not exists(led_path):
            return False
        stem = led_path[:-len('.led')]
        # every file is checked, so that an empty one raises
        stored = [p for p in ('HH', 'HV', 'VH', 'VV') if exists(f'{stem}_{p}{extension}')]
        if polarizations is not None and all(p in stored for p in polarizations):
            return True
        with open(led_path, 'rb') as f:
            led = f.read()
        record = _record(led, 10)
        if record is None:
            raise ValueError(f'{led_path} has no data set summary record (type 10)')
        return len(stored) == int(_field(record, 389, 392))

    @staticmethod
    def _alos1_catalog(ids, retries, timeout_second):
        """
        The catalog entries of ALOS-1 products, found by one catalog search before any of them is downloaded.

        ASF.download calls it before the download of any mission starts, so a product missing from the catalog leaves
        nothing of the call written; ASF._download_alos1 reads its products' URLs and footprints from it.

        Parameters
        ----------
        ids : list
            ALOS-1 product IDs (ASF._alos1_parse), such as 'ALPSRP131296360-L1.1' or 'ALPSRP055006360-L1.0'.
        retries : int
            Attempts of the catalog search, the first one included (HTTP.attempts).
        timeout_second : float
            Seconds waited between the attempts.

        Returns
        -------
        dict
            {fileID: (url, footprint GeoJSON geometry or None, beamModeType or None, bytes or None)}, bytes the
            catalog size of the product's ZIP (ASF._download_alos1 reads it from an origin only).

        Raises
        ------
        ValueError
            One line, for a product the catalog does not hold.

        Examples
        --------
        >>> ASF._alos1_catalog(['ALPSRP131296360-L1.1', 'ALPSRP055006360-L1.0'], 30, 3)
        """
        products = {i: ASF._alos1_parse(i) for i in dict.fromkeys(ids)}
        print(f"Connecting to ASF...", end='\r', flush=True)
        search_results = asf_search.granule_search(list(products), retries=retries, timeout_second=timeout_second)
        print(f"Searching ASF for {len(products)} product(s)... done ({len(search_results)} found)")
        catalog = {}
        for result in search_results:
            feature = result.geojson()
            props = feature['properties']
            catalog.setdefault(props['fileID'], (props['url'], feature.get('geometry'), props.get('beamModeType'),
                                                 None if props.get('bytes') is None else int(props['bytes'])))
        missing = [g for g in products if g not in catalog]
        if missing:
            raise ValueError(f"Granules not found in ASF: {missing}")
        return catalog

    # https://asf.alaska.edu/datasets/data-sets/derived-data-sets/sentinel-1-bursts/
    def download(self, basedir, bursts, polarization=None, frequency=None, bbox=None, session=None, n_jobs=None, joblib_backend='loky', skip_exist=True,
                        retries=30, timeout_second=3, min_rate='100KB', min_rate_window=60, debug=False, origin=None,
                        compress=False, *, _store=None):
        """
        Download SAR data from ASF.

        Supports Sentinel-1 bursts, Sentinel-1 RAW (level-0) bursts, NISAR RSLC granules, ALOS-2 PALSAR-2 ScanSAR L1.1
        subswaths (the 5-subswath products in HH or HH+HV), ALOS-1 PALSAR L1.1 (SLC) products and ALOS-1 PALSAR L1.0
        (raw signal data) products of the stripmap modes FBS, FBD and PLR. Mission is auto-detected from ID format.

        A Sentinel-1 RAW burst is named as the column sceneName of ASF.search(..., processingLevel='RAW') gives it:
        'S1_202699_IW2_20240703T051908_VV_4680-RAW' (the burst ID digits, the swath, the time of the burst, the
        polarization and the 4 hexadecimal characters of the RAW product that holds it); another form raises a one-line
        ValueError before anything is downloaded. Its polarizations are expanded as those of the Sentinel-1 bursts. Per
        burst and polarization the burst's own echo packets (one echo run of its swath in the RAW product's packet
        file), their 26-byte annot records and the RAW product's manifest.safe, with the burst's orbit stored in it as an
        SLC burst's annotation holds it (utils_S1.raw_orbit; a burst whose orbit is not published is not downloaded), are
        stored, in the folder of the SLC burst (the catalog's fullBurstID): <basedir>/095_202699_IW2/measurement/<ID>.dat,
        annotation/<ID>.dat and annotation/<ID>.safe (utils_S1.raw_path, utils_S1.download_raw). Once per datatake and polarization of the
        bursts, the calibration preamble of the datatake (the noise and calibration packets at the start of its first
        slice, before the first echo packet, which the focusing needs for the instrument's internal delay of the
        datatake) and that slice's manifest.safe are stored raw: <basedir>/datatake/measurement/<S1x>_<DTID>_<POL>.dat
        and datatake/annotation/<S1x>_<DTID>_<POL>.safe (utils_S1.raw_datatake_path, utils_S1.raw_preamble; the first
        slice found by utils_S1.raw_first_slices). The download runs in three stages (utils_S1.download_raw), each
        under its own bar, the jobs of a stage in parallel: 1. 'Searching ASF RAW Bursts' (counting the IDs): the
        catalog entries of the RAW bursts (their RAW products, burst folders and datatakes), looked up by burst ID (the
        table of ASF.search(..., processingLevel='RAW') gives its column sceneName, as for every mission), one job per
        group of IDs of one RAW product (utils_S1.raw_catalog: a RAW search and a burst search); a burst the catalog
        refuses is that burst's failure, as below; 2. 'S1 RAW datatakes' (counting the datatakes): one job per datatake
        whose preambles are not stored, ONE search of its first slice, then its preambles read from that slice; 3. 'S1
        RAW bursts' (counting the bursts): one job per RAW product. A burst is stored only together with the
        calibration preamble of its datatake (and, for a cross-pol, the co-pol's; utils_S1.raw_exists): a download
        stopped after stage 2 keeps the preambles, and the next one reads only the bursts. A burst whose preamble is
        not stored (its datatake has no first slice in the catalog or its search fails, the first slice lacks the
        polarization or holds no preamble, a read fails) is not read, one line per datatake
        'WARNING: the calibration preamble of datatake <key> is not stored (...): <n> burst(s) of the datatake are not
        stored.', and it is counted in the line below. The Earthdata account is optional, as for ALOS-1:
        with one, ASF(username, password), the RAW product's ZIP is read by byte ranges directly from ASF; without one,
        ASF(), through the cache proxy s1raw-cache-asf.insar.dev. A burst that fails (its echo run refused by
        utils_S1.raw_select, or another error of it) or a product that fails (a read that fails after its attempts,
        a refusal of the product, a refusal or a failed search of its catalog lookup in stage 1) is not stored and
        raises nothing, as a Sentinel-1 burst: 'WARNING: <ID> is not stored: <error>.' for each of its IDs, the
        other bursts of the call stored, then one line 'WARNING: <k> of <m> bursts are not stored: <IDs>. The next
        download fetches them.' (m the IDs read: with an orbit, not skipped as stored, not read for a preamble not
        stored, or refused by the catalog lookup).

        A NISAR raw (L0B RRSD) frame is named `<RSLC fileID>-RRSD`, as the column sceneName of ASF.search(...,
        processingLevel='RRSD') gives it:
        'NISAR_L1_PR_RSLC_009_019_A_011_4005_DHDH_A_20251229T120541_20251229T120616_P05023_N_F_J_002-RRSD'; an ID whose
        RSLC fileID is not a NISAR product name raises a one-line ValueError before anything is downloaded. Per frame and
        polarization one file is stored: the crop of the RRSD granule of the frame, its echo cubes cut to the
        pulses and columns that hold the echoes of the frame (with a bbox, of the bbox inside the frame) as their stored
        chunks, and every metadata dataset cut to them, with the RSLC's orbit (MOE or POE, its orbitType) added as
        science/LSAR/RRSD/metadata/orbit (utils_nisar.download_raw). A frame may continue from one granule into the next.
        Granules that touch in time with equal radar settings are one recording: each that holds needed pulses gives its own
        file, with the same range interval and a list of all of them (science/LSAR/RRSD/metadata/pieces, utils_nisar.raw_list);
        this is decided per frequency (utils_nisar.raw_joined). At such a cut the crop also holds every synthetic aperture that crosses
        it (with a bbox, of the bbox), past the outline of the frame (utils_nisar.raw_extended).
        Granules that do not join are not combined: with a bbox the
        crop is cut from the granule that has all its pulses, and a bbox whose pulses lie in more than one raises ValueError
        naming them; without one, from the granule that overlaps the frame most, with a WARNING naming the seconds of the
        frame it lacks. Its files are named as the RSLC files of the frame
        with -RRSD before .h5 (utils_nisar.raw_path), <basedir>/019_011/NSR_019_011_20251229T120541_HH-RRSD.h5; of several
        pieces the one with the most needed pulses has this name and the others their number in time order, ..._HH_2-RRSD.h5. Raw and
        SLC files do not collide and may share a base folder. The frequency is required as for NISAR. The catalog entries of the frames (the RSLC frame and the
        RRSD granules, utils_nisar.raw_catalog) are looked up before the download of any mission starts. The account is
        optional, as for NISAR: with one the granules are read directly from ASF, without one through the cache proxy
        nisar-cache-asf.insar.dev.

        An ALOS-1 product is named by its fileID in the ASF catalog (the column sceneName of ASF.search):
        'ALPSRP131296360-L1.1' (SLC) or 'ALPSRP055006360-L1.0' (raw). A scene name without '-L1.1' or '-L1.0' or a
        product of another level raises a one-line ValueError before anything is downloaded. An FBS SLC (one
        polarization, HH or VV, with twice the range samples of FBD: 32 MHz sampling) is downloaded the same way as an
        FBD SLC, its samples unchanged. The
        catalog entries of the ALOS-1 products are looked up before the download of any mission starts, so a missing
        ALOS-1 product leaves nothing of the call written (Sentinel-1, NISAR and ALOS-2 IDs of the same call included).
        The Earthdata account is optional, as for ALOS-2 and NISAR: with one, ASF(username, password), ALOS-1 is read
        directly from ASF; without one, ASF(), through the cache proxy alos1-cache-asf.insar.dev, SLC and raw products
        alike. Its files are cropped CEOS files in a folder per (path, frame,
        off-nadir angle in tenths of a degree), with the path (46 * orbit + 84) mod 671 + 1, the off-nadir angle of the
        product's leader file and the date of its first image line:
        <basedir>/119_6360_343/AL1_119_6360_343_20080712_HH.img (and _HV.img) and AL1_119_6360_343_20080712.led; the SLC
        dates of one path, frame and off-nadir angle (FBS, FBD and PLR) share it. The raw
        products have the same folder and file names, with the `.raw` extension for the image files:
        <basedir>/118_6360_343/AL1_118_6360_343_20070205_HH.raw and its own leader file AL1_118_6360_343_20070205.led
        (the line records of the raw signal data, ASF._alos1_path); raw and SLC products are downloaded into different
        base folders. The image and leader files are written as for ALOS-2. The ZIP of a product stores its
        files uncompressed or deflate-compressed (the '-L1.1.zip' packaging of some FBS and PLR products): the lines of
        a stored image file are read by byte ranges, those of a compressed one by decompressing it from its start to the
        last line kept, once (never the whole file in memory).

        An ALOS-2 subswath is named by the granule's fileID (the column sceneName of ASF.search) and the subswath
        F1..F5, as JAXA names its files: 'ALOS2592361150-250512-WBDR1.1__A-F2'. A fileID without its subswath, a
        scene name without the product code, another product or subswath raise a one-line ValueError before anything is
        downloaded. The Earthdata account is optional, as for NISAR: with one, ASF(username, password), ALOS-2 is read
        directly from ASF; without one, ASF(), through the cache proxy alos2-cache-asf.insar.dev. Its
        files are cropped CEOS files in a folder per (path, frame, subswath), with the path
        (14 * orbit + 23) mod 207 + 1 and the date of the ID: <basedir>/086_1150_F2/AL2_086_1150_F2_20250512_HH.img
        (and _HV.img) and AL2_086_1150_F2_20250512.led. The image files keep the line records (prefix and samples) of
        the source unchanged, with the line counts of the file descriptor and the record sequence numbers set for the
        crop; the leader file is the source's.

        ALOS-1 and ALOS-2 show one bar each, 'Downloading ALOS-1' counting the products and 'Downloading ALOS-2'
        counting the granules, opened before the first read. An ALOS-1 product or ALOS-2 granule that fails after the
        attempts of its reads (an origin's 404 included) or on a format error of its files is not stored and raises
        nothing: 'WARNING: <fileID> is not stored: <error>.', the others stored, then one line 'WARNING: <k> of <m>
        products (granules) are not stored: <fileIDs>. The next download fetches them.', and its own folder removed when
        it holds nothing (ASF._download_alos1, ASF._download_alos2). NISAR granules are all tried too, but a call with
        failed ones ends with one error that names them (ASF._nisar_each). The input checks raise before any download.

        Sentinel-1 bursts of subswaths IW1 and IW3 also get the annotation of the IW2 product of the scene, from the
        burst manifest, in the burst folder as annotation/<name>.xml, where <name> is the burst name with the subswath
        token changed to IW2: S1_135523_IW1_20221016T015057_VV_6681-BURST gets
        annotation/S1_135523_IW2_20221016T015057_VV_6681-BURST.xml. An IW2 burst gets no such file. When the manifest
        holds no IW2 product, a WARNING is printed and the file is not stored. The file is mandatory for ASF: a burst
        folder without it is incomplete, and a rerun over it (skip_exist=True) fetches the burst again, which adds that
        file when the manifest holds the IW2 product. CDSE does not need the file (see CDSE.download).

        The annotation of a Sentinel-1 burst holds its orbit: generalAnnotation/orbitList, with the attribute source =
        the name of the orbit (EOF) file it comes from, holds the orbit state vectors of that file from the last one at
        or before 120 s (utils_eof.ORBIT_MARGIN) before the burst start to the first one at or after 120 s after the
        burst stop. The file is the one of the burst's mission whose validity covers the burst, a precise orbit (POEORB)
        first, then the newest production. The orbits are downloaded with the bursts and kept in memory: no orbit file
        is written. A burst whose orbit is not published is not downloaded and gets a WARNING; a burst that fails after
        its attempts gets a WARNING; the call does not raise for them, and one WARNING line counts the bursts not stored
        (not in the catalog, without an orbit, failed to download). The next download fetches them. A
        repeated call over complete burst folders changes no file and makes no network request.

        The annotation of a Sentinel-1 burst also holds ESA's processing record of its product, read from the SAFE
        manifest in the burst manifest (utils_S1.processing_record): the IPF version and the AUX_INS, AUX_CAL and
        AUX_PP1 files it used, as its last element processingRecord (utils_S1.stored_processing).

        Parameters
        ----------
        basedir : str
            Output directory.
        bursts : str or list
            Burst/granule identifiers. Can be:
            - S1 burst: 'S1_262885_IW2_20190702T032452_VV_69C5-BURST'
            - S1 RAW burst: 'S1_202699_IW2_20240703T051908_VV_4680-RAW'
            - NISAR RSLC: 'NISAR_L1_PR_RSLC_006_172_A_008_2005_DHDH_A_20251204T024618_...'
            - NISAR RRSD (raw) frame: 'NISAR_L1_PR_RSLC_009_019_A_011_4005_DHDH_A_20251229T120541_..._002-RRSD'
            - ALOS-2 subswath: 'ALOS2592361150-250512-WBDR1.1__A-F2'
            - ALOS-1 product: 'ALPSRP131296360-L1.1' (SLC), 'ALPSRP055006360-L1.0' (raw)
            - Newline-separated string of multiple IDs
        polarization : None, str, or list, optional
            Polarization(s) to download.
            - None: S1 (bursts and RAW bursts) uses pol from name, NISAR downloads all available, ALOS-2 HH and HV of an HH+HV product,
              HH of an HH product (a requested polarization the product lacks gets a WARNING and is skipped),
              ALOS-1 every polarization of the product (FBS one, FBD two, PLR four)
            - 'VV': Download only VV (S1) or 'HH' (NISAR)
            - ['VV', 'VH']: Download both polarizations
            An empty list raises a ValueError.
        frequency : str or list, required for NISAR (RSLC and RRSD)
            Which frequency band(s) to download (NISAR stores two frequencies with different resolutions):
            - 'A': frequencyA (20MHz bandwidth, ~7m range resolution, ~10GB per scene)
            - 'B': frequencyB (5MHz bandwidth, ~25m range resolution, ~1.5GB per scene)
            - ['A', 'B']: Both frequencies in same file (~14GB per scene)
            An RSLC polarization that no requested band of the granule holds (such as VH and VV of a quad-pol frequencyA
            beside a dual-pol frequencyB, with 'B') gets a WARNING and is skipped; with none left, ValueError.
        bbox : tuple or None, optional (NISAR only)
            Bounding box in WGS84 coordinates: (west, south, east, north). A bbox across 180 degrees is taken in
            any spelling (-180..180, 0..360, a west edge below -180, or wrapped with west > east) and normalized
            once (utils_grid.normalize_bbox); the windows of every mission are computed in its canonical frame.
            When provided, only the part of the frame covering the bbox is downloaded: the exact radar extent
            of the bbox over every height layer of the product's geolocation grid (such as -500 to 9000 m),
            with no margin added, rounded out to the file's chunk grid (such as 512 x 512 pixels).
            Each side must be at least 20 km long on the ground (the south and north sides along their
            parallels): smaller crops cannot be processed accurately, so a smaller bbox raises a ValueError
            before anything is downloaded. The bbox is never enlarged. To process a smaller area, download a
            bbox of at least 20 x 20 km and pass the smaller bbox to the preprocessor, which can use the whole
            downloaded area for alignment.
            The bbox checks (this minimum size and the coordinate format) apply to every download that will
            happen, and to nothing else: with skip_exist=True, a granule whose files already exist is skipped
            without any check; every other granule is checked before any network call, and when the check fails
            nothing is downloaded and no folder is created. With skip_exist=False the check always runs.
            The cache proxy uses its cache-optimized multi-offset endpoint for the partial extraction.
            If None, downloads the full frame (the cache proxy uses aligned blocks for caching benefit).
            ALOS-2: optional as well. Without it every listed subswath is downloaded whole; with it only the lines
            of the subswath that the bbox reaches at any height from -500 to 9000 m (all range pixels), from the
            orbit of the leader file, rounded outward to multiples of 512 lines (a margin for the resampling and the
            shifts between dates; the image's last line ends the last block). A listed subswath that the bbox does
            not reach gets a WARNING and nothing is stored for it (no folder, no file). A subswath that holds less than
            512 lines or 512 range samples of the bbox (the part of the bbox inside the image on the orbit of the
            leader file, utils_envisat.bbox_extent; ESA.download's minimum) is not stored either, with one WARNING
            naming both counts: a smaller block is practically an empty crop. The same 20 km minimum and checks apply.
            A polarization added to a stored one of the same product takes the stored lines, as all polarizations of a
            date hold the same lines; when they do not hold the bbox, it is not stored and the WARNING names both line
            ranges: download all polarizations in one call with skip_exist=False.
            ALOS-1: the same as ALOS-2, for the whole product image (the part of the bbox it holds at the image's
            Doppler centroid). An ALOS-1 raw (L1.0) frame keeps the lines that
            hold every echo of the transform's grid: its beam-centre lines widened on each side by half the synthetic
            aperture (utils_alos2_orbit.raw_window), rounded outward to multiples of 512 lines; the part of the bbox it
            holds is taken at its beam-centre Doppler and its line rate, on its lines and echo samples.
            NISAR RRSD: the pulses and columns that hold the echoes of the bbox (utils_nisar.raw_window at the Doppler
            centroid of the RSLC frame, widened by half the synthetic aperture) inside those of the frame, rounded
            outward to the echo cube's chunks; a bbox whose echoes miss the frame's raises ValueError ('Bbox ... does
            not intersect scene'), and one whose pulses lie in RRSD granules that do not join raises too. The same 20 km
            minimum and checks apply.
        session : asf_search.ASFSession, optional
            Authenticated session. Created automatically if None. Without an account its requests go to the cache proxy:
            a session that sends a user name and password raises a ValueError before any request (HTTP.refuse_password);
            one with a token passes.
        n_jobs : int or None, optional
            Parallel download jobs, at most two per CPU this process may use (a larger number is capped, with a
            note). Negative values follow joblib: -1 all CPUs, -2 all but one, and so on; 0 raises ValueError.
            None uses 8 for every mission, capped at two per CPU. The subswaths of one ALOS-2 granule are read one
            after another, as are the bursts of one S1 RAW product.
        joblib_backend : str, optional
            Backend for parallel processing. Default 'loky' (multiprocessing, faster on Colab).
        skip_exist : bool, optional
            skip_exist=True skips downloading files that already exist; skip_exist=False downloads them again.
            Default True. With skip_exist=False every requested Sentinel-1 burst is downloaded again and all its files
            are written again, its annotation with the newest published orbit. The files of a NISAR granule are those of the requested polarizations, or with
            polarization=None those the product has, read from the metadata of a file of the granule that exists
            (with none, every file is missing). Only the missing files are downloaded, and a granule whose files
            all exist is skipped without network access. A NISAR file (RSLC or RRSD) holds the frequencies it was downloaded with:
            an existing one without a requested frequency that the product has raises a ValueError before any download, as
            a call for the other frequency would replace the stored one; frequency=['A', 'B'] with skip_exist=False stores
            both. The NISAR bbox checks apply to every download that will
            happen, and to nothing else. The files of an ALOS-2 subswath are its .led and the .img of every
            polarization to download, known from the ID alone: a subswath whose files all exist is skipped without
            network access and without an account. The files of an ALOS-1 product are its .led and the .img (.raw for
            L1.0) of every requested polarization, or of every polarization the product has (the channel count of its
            stored .led):
            a product whose files all exist is skipped without network access and without an account. The files of
            an S1 RAW burst are the three of its burst folder (measurement/<ID>.dat, annotation/<ID>.dat and
            annotation/<ID>.safe) and the two of its datatake's calibration preamble (datatake/measurement/
            <S1x>_<DTID>_<POL>.dat and datatake/annotation/<S1x>_<DTID>_<POL>.safe, the key read from the burst's stored
            manifest, utils_S1.raw_exists): a burst whose files all exist is skipped without network access.
            The files of a NISAR RRSD frame are those of its RSLC fileID with -RRSD before .h5 (utils_nisar.raw_path,
            utils_nisar.raw_complete), apart from its SLC files, and every piece that they list: a frame whose files all exist
            is skipped without network access.
        retries : int, optional
            Number of attempts of each request, the first one included; 0 makes one attempt, as 1 does
            (HTTP.attempts). For the byte ranges of NISAR, ALOS-2, ALOS-1 and S1 RAW (direct and cache proxy) the attempts
            without a byte: a read that brought bytes before it failed is not counted, and its next attempt asks only for
            the rest of the range (HTTP.resumed); the Sentinel-1 bursts (no Range on their upstream) count every
            attempt. A failure that a retry cannot change (HTTP.final, such as HTTP 404) is not retried. Default 30.
        timeout_second : int, optional
            Seconds between retries. Default 3.
        min_rate : str or float, optional
            Bytes per second every download request (a Sentinel-1 burst file, a NISAR byte range or cache block)
            must keep, a size string such as '100KB' or a number, averaged over min_rate_window seconds from its
            first byte, or it is retried on a new connection (HTTP.read_body); the rate every one of the n_jobs
            parallel downloads must reach. Default '100KB'.
        min_rate_window : float, optional
            Seconds over which the rate is averaged. Default 60.
        debug : bool, optional
            Print debug information. Default False.
        origin : str or None, optional
            A base URL that holds, as plain files, exactly the cache proxy's requests of the same products,
            'https://host[/prefix]' or a bare host such as 'alos1-cache-r2.insar.dev' (https:// is added, a trailing '/'
            dropped), read with no Earthdata login and no account (ASF(username, password) is ignored for these reads).
            ALOS-1, ALOS-2 and S1 RAW: every product read is <origin>/<fileID>/<offset>/<length>.bin, the cache proxy's
            request path read from that base URL; the ALOS-1 L1.1 and ALOS-2 product size is then the catalog size, the
            ALOS-1 L1.0 and S1 RAW product size the one of the ZIP end read first, <origin>/<fileID>/<offset>/-1.bin
            (ASF._alos_zip tail=True). Sentinel-1:
            the manifest
            and the TIFF of every burst are <origin>/<path>, the path of the catalog URL on the burst host
            sentinel1-burst.asf.alaska.edu, as the cache proxy s1-cache-asf.insar.dev asks it; the catalog records and the
            orbits are read as without an origin. NISAR: every request of the cache route (ASF._download_nisar_via_cache:
            <origin>/<granule ID>/<offset>/<length>.bin and <origin>/<granule ID>/<offset>_<length>,.../ranges.bin, each
            path at most 1,024 bytes and each name in it at most 255) is read from the origin. A request the origin
            does not hold fails as any HTTP failure (a 404 is not retried) and that product, burst or granule is not
            stored. With a session a ValueError is raised before any request. None reads through the cache proxy or
            directly from ASF as above. Default None.
        compress : bool, optional
            Read the origin's gzip files of the answers (ASF.upload(..., compress=True)): every request of the
            Sentinel-1, S1 RAW, ALOS-1, ALOS-2 and NISAR routes asks <path>.gz in place of <path>, with no Range header and
            'Accept-Encoding: identity', and its body is decoded as it arrives (HTTP.resumed gz=True; Sentinel-1:
            ASF._download_s1); a cut transfer is asked again whole, the decoded bytes already kept skipped. A body that
            does not decode to the answer's length, a gzip error or data after the gzip member fail the attempt (retried
            as any failed attempt). The NISAR request paths are
            planned with 3 bytes kept free for '.gz' (ASF._cache_groups compress=True), so each <path>.gz is at most
            1,024 bytes and each name in it at most 255; they can differ from the paths of compress=False. Needs origin.
            Default False.
        _store : str or None, optional
            Internal, the store mode of ASF.upload (not for a direct call): the folder every response is kept in under
            its request path, no product written; with compress=True each as <key>.gz (ASF.upload compress), the
            reads plain. ALOS-1 L1.0 products are uploaded too, their ZIP end stored under <fileID>/<offset>/-1.bin.
            Default None.

        Returns
        -------
        pandas.DataFrame or None
            The files downloaded by this call (the column 'burst' for Sentinel-1 and S1 RAW: the bursts stored by this call;
            'file' for NISAR (RSLC and RRSD) and for the ALOS-2 and ALOS-1 image files), or None when nothing is downloaded (every file exists,
            or no burst is stored).

        Raises
        ------
        ValueError
            compress=True without origin ('ASF compress reads .gz files from an origin: give origin.'), before any request;
            and the refusals named above (an ID, a polarization, the NISAR frequency, the bbox, origin with a session),
            before any request; a NISAR RSLC granule with no requested polarization in the requested bands, once its
            metadata is read.

        Examples
        --------
        >>> asf = ASF('user', 'pass')
        >>> # S1: download VV only
        >>> asf.download('data/', 'S1_262885_IW2_20190702T032452_VV_69C5-BURST')
        >>> # S1: download both pols
        >>> asf.download('data/', 'S1_262885_IW2_20190702T032452_VV_69C5-BURST', polarization=['VV','VH'])
        >>> # NISAR: download HH frequencyA (primary InSAR, ~7m range resolution)
        >>> asf.download('data/freqA/', 'NISAR_L1_PR_RSLC_006_172_A_008_...', polarization='HH', frequency='A')
        >>> # NISAR: download HH frequencyB (quick look or iono correction, 4x less data)
        >>> asf.download('data/freqB/', 'NISAR_L1_PR_RSLC_006_172_A_008_...', polarization='HH', frequency='B')
        >>> # ALOS-2: HH and HV of subswath F3 of an HH+HV scene, the lines a 22 x 22 km bbox reaches
        >>> asf.download('data/', 'ALOS2100352900-160401-WBDR1.1__D-F3', bbox=(-121.228, 35.504, -120.978, 35.704))
        >>> # ALOS-1: HH and HV of an FBD product, the lines a 20 x 20 km bbox reaches
        >>> asf.download('data/', 'ALPSRP131296360-L1.1', bbox=(-72.2092, -40.545, -72.0908, -40.455))
        >>> # ALOS-1: HH of an FBS product, the lines a 20 x 21 km bbox reaches
        >>> asf.download('data/', 'ALPSRP055006360-L1.1', bbox=(-72.27, -40.595, -72.03, -40.405))
        >>> # ALOS-1 raw: HH of an FBS frame, the echoes of a 20 x 21 km bbox
        >>> asf.download('data/', 'ALPSRP055006360-L1.0', bbox=(-72.27, -40.595, -72.03, -40.405))
        >>> # Sentinel-1 RAW: the echo packets of a burst in VV and VH, through the cache proxy
        >>> ASF().download('raw', 'S1_202699_IW2_20240703T051908_VV_4680-RAW', polarization=['VV', 'VH'])
        >>> # NISAR raw (RRSD): the HH echoes of frequency A of a frame inside a bbox, through the cache proxy
        >>> ASF().download('raw', 'NISAR_L1_PR_RSLC_009_019_A_011_4005_DHDH_A_20251229T120541_20251229T120616_P05023_N_F_J_002-RRSD', polarization='HH', frequency='A', bbox=AOI.bounds)
        >>> # ALOS-1: the same reads from an origin that holds the cache proxy's request paths
        >>> asf.download('data', scenes, polarization='HH', bbox=AOI.bounds, origin='https://alos1-cache-r2.insar.dev')
        >>> # Sentinel-1 bursts and NISAR granules from their origins
        >>> asf.download('data', bursts, polarization=['VV', 'VH'], origin='s1-cache-r2.insar.dev')
        >>> asf.download('data', granules, polarization=['HH'], frequency=['A', 'B'], bbox=AOI.bounds, origin='nisar-cache-r2.insar.dev')
        >>> # the gzip files of an upload(..., compress=True) copied to an origin
        >>> asf.download('data', scenes, polarization='HH', bbox=AOI.bounds, origin='alos1-cache-r2.insar.dev', compress=True)
        """
        import pandas as pd
        from .HTTP import attempts
        from .utils_S1 import polarizations, raw_parse, raw_exists, download_raw
        from . import utils_nisar

        # _store (private, used by ASF.upload): a directory that receives every answer of the requests below under its
        # request path, and no product; every product is requested (no skip-exist check), through the cache proxies or
        # the origin, with no ASF session and no account

        # a negative retries raises before any file is checked or downloaded
        attempts(retries)
        # the gzip files are read from an origin only (an upload stores them, its reads stay plain)
        if compress and origin is None and _store is None:
            raise ValueError('ASF compress reads .gz files from an origin: give origin.')

        # Normalize inputs
        import geopandas as gpd
        if isinstance(bursts, gpd.GeoDataFrame):
            bursts = bursts['sceneName'].tolist()
        elif isinstance(bursts, str):
            bursts = list(filter(None, map(str.strip, bursts.split('\n'))))

        # No output directory here: each writer creates its own subdirectory (which creates basedir) once every
        # check has passed, so a refused request leaves nothing behind

        # Group by mission (auto-detect from ID format)
        s1_bursts = []
        s1raw_ids = []
        nisarraw_ids = []
        nisar_granules = []
        alos2_ids = []
        alos1_ids = []
        for burst in bursts:
            mission = self._detect_mission(burst)
            if mission == 'S1':
                s1_bursts.append(burst)
            elif mission == 'S1RAW':
                s1raw_ids.append(burst)
            elif mission == 'NISARRAW':
                nisarraw_ids.append(burst)
            elif mission == 'NISAR':
                nisar_granules.append(burst)
            elif mission == 'ALOS2':
                alos2_ids.append(burst)
            elif mission == 'ALOS1':
                alos1_ids.append(burst)
        # every ALOS-2, ALOS-1 and Sentinel-1 RAW ID is checked before any request or folder (a one-line ValueError)
        alos2_info = {i: self._alos2_parse(i) for i in alos2_ids}
        alos1_info = {i: self._alos1_parse(i) for i in alos1_ids}
        for i in s1raw_ids:
            raw_parse(i)
        # a NISAR RRSD ID is `<RSLC fileID>-RRSD`, its RSLC fileID a NISAR product name (as utils_nisar.raw_catalog checks it)
        for i in nisarraw_ids:
            if _NISAR_NAME.match(i[:-len('-RRSD')]) is None:
                raise ValueError(f"NISAR RRSD ID {i}: not <NISAR product fileID>-RRSD (ASF.search(..., "
                                 f"processingLevel='RRSD'))")
        if origin is not None:
            # 'https://host[/prefix]' or a bare host (https:// added), with no trailing '/'
            text = origin.strip().rstrip('/') if isinstance(origin, str) else ''
            text = text if '://' in text else f'https://{text}'
            scheme, _, host = text.partition('://')
            if scheme.lower() not in ('http', 'https') or not host.strip('/'):
                raise ValueError(f'ASF origin {origin!r}: give https://host[/prefix] or a bare host.')
            if session is not None and _store is None:
                raise ValueError('ASF origin and session cannot be given together.')
            origin = text
        elif session is not None and self.username is None and _store is None:
            from .HTTP import refuse_password
            refuse_password(session)
        if _store is not None:
            # upload: the cache route or the origin, never an ASF session
            if session is not None:
                raise ValueError('ASF upload reads through the cache proxies or an origin, with no ASF session.')

        # an empty polarization list selects nothing to download and raises, before any request or folder
        pols = polarizations(polarization, "'HH' or ['HH', 'HV']"
                             if (nisar_granules or nisarraw_ids or alos2_ids or alos1_ids) and not (s1_bursts or s1raw_ids)
                             else "'VV' or ['VV', 'VH']")

        # Require explicit frequency for NISAR to prevent accidental large downloads
        if (nisar_granules or nisarraw_ids) and frequency is None:
            raise ValueError(
                "NISAR data requires explicit frequency parameter:\n"
                "  frequency='B': 5MHz bandwidth (~25m res, ~1.5GB) - recommended for quick look\n"
                "  frequency='A': 20MHz bandwidth (~7m res, ~10GB) - full resolution InSAR\n"
                "  frequency=['A','B']: Both frequencies in same file (~14GB)"
            )

        # Expand S1 burst names (SLC and RAW: the polarization is the fifth field of both) by requested polarizations
        # before skip-exist check
        def expand(names):
            expanded = []
            for burst in names:
                parts = burst.split('_')
                for pol in pols:
                    new_parts = parts.copy()
                    new_parts[4] = pol
                    expanded.append('_'.join(new_parts))
            seen = set()
            return [b for b in expanded if not (b in seen or seen.add(b))]
        if s1_bursts and pols:
            s1_bursts = expand(s1_bursts)
        if s1raw_ids and pols:
            s1raw_ids = expand(s1raw_ids)

        # the polarizations of each ALOS-2 subswath (a WARNING names the requested ones its product lacks); a subswath
        # with none of them has nothing to download
        alos2_pols = {i: self._alos2_pols(pols, alos2_info[i]) for i in dict.fromkeys(alos2_ids)}

        # Check if any downloads needed BEFORE creating session (avoid network call); an upload (_store) needs every
        # product, whatever skip_exist is
        if skip_exist and _store is None:
            # Filter S1 bursts that need download
            s1_needed = [b for b in s1_bursts if not self._burst_exists(basedir, b)]
            # Sentinel-1 RAW bursts with a missing file (utils_S1.raw_exists: the three files of the burst folder and
            # the two of its datatake's calibration preamble)
            s1raw_needed = [b for b in dict.fromkeys(s1raw_ids) if not raw_exists(basedir, b)]
            # Filter NISAR granules that need download: a granule with a missing file; the downloaders then skip its
            # files that exist, so only the missing ones are downloaded
            nisar_needed = [g for g in nisar_granules if not self._nisar_complete(basedir, g, pols, frequency)]
            # NISAR raw (RRSD) frames with a missing file (utils_nisar.raw_complete: the files of its RSLC fileID)
            nisarraw_needed = [i for i in dict.fromkeys(nisarraw_ids)
                               if not utils_nisar.raw_complete(basedir, i[:-len('-RRSD')], pols, frequency)]
            # ALOS-2 subswaths with a missing file (the polarizations of a product follow from its mode)
            alos2_needed = [i for i, p in alos2_pols.items()
                            if p and not self._alos2_complete(basedir, alos2_info[i], p)]
            # ALOS-1 products with a missing file (the polarizations of a product are known from its stored leader file)
            alos1_needed = [i for i in dict.fromkeys(alos1_ids) if not self._alos1_complete(basedir, alos1_info[i], pols)]
        else:
            s1_needed = s1_bursts
            s1raw_needed = list(dict.fromkeys(s1raw_ids))
            nisar_needed = nisar_granules
            nisarraw_needed = list(dict.fromkeys(nisarraw_ids))
            alos2_needed = [i for i, p in alos2_pols.items() if p]
            alos1_needed = list(dict.fromkeys(alos1_ids))

        # NISAR bbox crop: checked for the granules that will be downloaded, before any network call (session, S1
        # and both NISAR paths); a granule skipped as existing is not checked
        # and the bbox passed on in its canonical frame (any spelling across 180 degrees is normalized once here)
        if (nisar_needed or nisarraw_needed) and bbox is not None:
            bbox = self._nisar_check_bbox(bbox)
        # the same minimum for the ALOS-2 subswaths that will be downloaded
        if alos2_needed and bbox is not None:
            bbox = self._nisar_check_bbox(bbox, mission='ALOS-2')
        # and for the ALOS-1 products that will be downloaded (directly with an account, through the cache proxy
        # without one)
        if alos1_needed and bbox is not None:
            bbox = self._nisar_check_bbox(bbox, mission='ALOS-1')

        # Return early if nothing to download (no network call!)
        if (not s1_needed and not s1raw_needed and not nisar_needed and not nisarraw_needed and not alos2_needed
                and not alos1_needed):
            return None
        if (self.username is None or _store is not None) and origin is None:
            # every mission reads through its cache proxy without an account (S1 _get_burst_url, NISAR
            # _download_nisar_via_cache, ALOS-2 and ALOS-1 _alos_zip); an upload always does, whatever the account
            print("NOTE: Using insar.dev Cache API. Free for non-commercial use; license required for funded academic, institutional, or professional use.")

        # the catalog entries of the ALOS-1 products that will be downloaded, before the download of any mission: a
        # product missing from the catalog raises with nothing of the call written
        alos1_catalog = self._alos1_catalog(alos1_needed, retries, timeout_second) if alos1_needed else None
        # and for the NISAR raw (RRSD) frames: their RSLC frames and RRSD granules
        nisarraw_catalog = (utils_nisar.raw_catalog(nisarraw_needed, retries, timeout_second)
                            if nisarraw_needed else None)

        # Prepare session only when actually needed (none with an origin: no Earthdata login; the Sentinel-1 reads from
        # an origin go through a plain session, as the Sentinel-1 reads of an upload: the account is not used)
        if session is None and origin is None and _store is None:
            session = self._get_asf_session()
        elif session is None and s1_needed:
            session = _NetrcFreeSession()

        results = []

        # Download S1 bursts
        if s1_needed:
            df = self._download_s1(basedir, s1_needed, pols, session,
                                   n_jobs, joblib_backend, skip_exist, retries, timeout_second,
                                   min_rate, min_rate_window, debug, origin=origin, store=_store, compress=compress)
            if df is not None:
                results.append(df)

        # Download NISAR granules
        if nisar_needed:
            df = self._download_nisar(basedir, nisar_needed, pols, frequency, bbox, session,
                                       n_jobs, joblib_backend, skip_exist, retries, timeout_second,
                                       min_rate, min_rate_window, debug, origin=origin, store=_store, compress=compress)
            if df is not None:
                results.append(df)

        # Download ALOS-2 subswaths
        if alos2_needed:
            df = self._download_alos2(basedir, alos2_needed, pols, bbox, n_jobs, skip_exist, retries, timeout_second,
                                      min_rate, min_rate_window, debug, origin=origin, joblib_backend=joblib_backend,
                                      store=_store, compress=compress)
            if df is not None:
                results.append(df)

        # Download ALOS-1 products of both levels (the ID suffix of ASF._alos1_parse): L1.1, the cropped SLC products,
        # and L1.0, the cropped raw frames (ASF._download_alos1 follows info['level'])
        if alos1_needed:
            df = self._download_alos1(basedir, alos1_needed, pols, bbox, n_jobs, skip_exist, retries, timeout_second,
                                      min_rate, min_rate_window, debug, catalog=alos1_catalog, origin=origin,
                                      joblib_backend=joblib_backend, store=_store, compress=compress)
            if df is not None:
                results.append(df)

        # Download Sentinel-1 RAW bursts: the echo run of each burst and polarization, from its RAW product
        if s1raw_needed:
            df = download_raw(self, basedir, s1raw_needed, n_jobs, skip_exist, retries, timeout_second, min_rate,
                              min_rate_window, debug, origin=origin,
                              joblib_backend=joblib_backend, store=_store, compress=compress)
            if df is not None:
                results.append(df)

        # Download NISAR raw (RRSD) frames: per frame and polarization the crop of its RRSD granules
        if nisarraw_needed:
            df = utils_nisar.download_raw(self, basedir, nisarraw_needed, pols, frequency, bbox, n_jobs, skip_exist,
                                          retries, timeout_second, min_rate, min_rate_window, debug, nisarraw_catalog,
                                          origin=origin, store=_store, compress=compress)
            if df is not None:
                results.append(df)

        if results:
            return pd.concat(results, ignore_index=True)
        return None

    def upload(self, basedir, bursts, polarization=None, frequency=None, bbox=None, n_jobs=None, joblib_backend='loky',
               retries=30, timeout_second=3, min_rate='100KB', min_rate_window=60, debug=False, origin=None,
               compress=False):
        """
        Store every answer of the requests ASF.download makes, as it is, without producing local scenes.

        upload() makes exactly the requests of download(..., origin=...) for the same arguments, with download()'s own
        code (the same catalog records, request paths, retries, rate rule and checks of every answer), and stores each
        answer as it is under basedir/<request path>, the path of the request after the base URL: Sentinel-1, the
        manifest and the TIFF of every burst (the path of its catalog URL on sentinel1-burst.asf.alaska.edu); NISAR,
        every request of the cache route (<granule ID>/<offset>/<length>.bin and <granule ID>/<offset>_<length>,.../
        ranges.bin, each path at most 1,024 bytes and each name in it at most 255); ALOS-2, ALOS-1 and S1 RAW, every
        read of the product's ZIP (<fileID>/<offset>/<length>.bin, at the catalog size, as download(origin=...) reads;
        for ALOS-1 L1.0 and S1 RAW the ZIP end first, <fileID>/<offset>/-1.bin, the open-ended read placed by the
        catalog size, ASF._alos_zip tail=True, so an L1.0 catalog size that differs from the served one is no
        obstacle). It
        writes no product: no folder, no product file, no orbit (no orbit is requested). The file name is the only
        state: <key>.tmp is an incomplete answer, <key> a complete one, renamed from its .tmp after its checks; a
        complete key is never requested again, so a repeated call over a complete folder makes no data request. A
        Sentinel-1 .tmp is deleted and requested again whole; a .tmp of the other missions is continued from its bytes
        (the origin's file is assumed unchanged). Every product is requested (there is no skip_exist).

        It reads through the cache proxies with no account (ASF(username, password) is not used), or from origin;
        a session is refused (ValueError). The folder can be copied to R2 as it is, and read by
        ASF().download(..., origin=<its base URL>), which then makes the same requests and gets the same answers.

        Parameters
        ----------
        basedir : str
            The folder of the stored answers.
        bursts, polarization, frequency, bbox, n_jobs, joblib_backend
            As for ASF.download.
        retries, timeout_second, min_rate, min_rate_window, debug, origin
            As for ASF.download.
        compress : bool, optional
            Store every answer as a gzip file <key>.gz (level 6, mtime 0, no file name in its header: the same answer
            gives the same bytes), read by ASF.download(..., origin=<its base URL>, compress=True). The answers are read
            as without compress (the cache proxies, or the plain files of origin; reading an origin's .gz files is not
            supported here) and kept in <key>.tmp, continued from its bytes after a cut; a complete and checked answer
            is compressed to <key>.gz.tmp, renamed to <key>.gz, and its <key>.tmp removed (HTTP.Kept). A stored <key>.gz
            is complete: not requested again. A plain <key> found raises IOError (the folder holds the plain form). The
            NISAR request paths are planned with 3 bytes kept free for '.gz' (ASF._cache_groups compress=True), so each
            stored key is at most 1,024 bytes and each name in it at most 255. Default False: the answers stored as they
            are, under <key>.

        Returns
        -------
        pandas.DataFrame or None
            As ASF.download, for the products whose answers are stored, or None when none is.

        Raises
        ------
        IOError
            compress=True and a plain <key> in basedir, or compress=False and a <key> of another size; before its request.
        ValueError
            A session, an ID, a polarization or a bbox refused as by ASF.download, before any request.

        Examples
        --------
        >>> ASF().upload('chunks', bursts, polarization=['VV', 'VH'])
        >>> # later, the folder copied to R2 as it is
        >>> ASF().download('data', bursts, polarization=['VV', 'VH'], origin='s1-cache-r2.insar.dev')
        >>> # the answers stored as gzip files, read back with compress=True
        >>> ASF().upload('chunks', scenes, polarization='HH', bbox=AOI.bounds, compress=True)
        """
        return self.download(basedir, bursts, polarization=polarization, frequency=frequency, bbox=bbox,
                             n_jobs=n_jobs, joblib_backend=joblib_backend, retries=retries,
                             timeout_second=timeout_second, min_rate=min_rate, min_rate_window=min_rate_window,
                             debug=debug, origin=origin, compress=compress, _store=basedir)

    def _download_s1(self, basedir, bursts, polarizations, session, n_jobs,
                      joblib_backend, skip_exist, retries, timeout_second, min_rate, min_rate_window, debug,
                      origin=None, store=None, compress=False):
        """Internal: Download Sentinel-1 bursts.

        Parameters
        ----------
        basedir : str
            Output directory; each burst is written into its own folder under it.
        bursts : list
            List of S1 burst IDs.
        polarizations : list or None
            If None, use polarization from burst name.
            If list, replace polarization in burst name with each requested pol.
        session : asf_search.ASFSession or requests.Session
            Session that every burst request is sent through (HTTP.session_get), created by download().
        n_jobs : int or None
            Parallel burst downloads (joblib), at most two per CPU this process may use (a larger number is capped,
            with a note). Negative values follow joblib: -1 all CPUs, -2 all but one, and so on; 0 raises ValueError.
            None uses 8 for every mission, capped at two per CPU.
        joblib_backend : str
            Backend of the parallel burst downloads; replaced by 'sequential' when debug is True.
        skip_exist : bool
            True skips the bursts whose four files already exist (_burst_exists), and keeps every file of a burst
            that exists; False downloads every burst again and writes all its files again, the annotation with the
            newest published orbit. When no burst is missing, no network request is made.
        retries : int
            Attempts per burst, the first one included; 0 makes one attempt, as 1 does (HTTP.attempts). A failure
            that a retry cannot change (HTTP.final, such as HTTP 404) is not retried.
        timeout_second : float
            Seconds waited between the attempts of one burst, not after the last one.
        min_rate : str or float
            Bytes per second each burst request (the manifest and the TIFF) must keep, a size string such as '100KB'
            or a number, averaged over min_rate_window seconds from its first byte, or the request is retried
            (HTTP.read_body).
        min_rate_window : float
            Seconds over which the rate is averaged.
        debug : bool
            Print debug information of the burst requests; with True the bursts are downloaded one after another.
        origin : str or None
            The base URL of ASF.download(origin=...): the manifest and the TIFF of every burst are read from
            <origin>/<path>, the path of the catalog URL on _ASF_BURST_HOST, in place of the cache proxy or ASF; None:
            ASF._get_burst_url. Default None.
        store : str or None
            ASF.upload: the folder that receives the answers. Every burst is requested (skip_exist is ignored), through
            the cache proxy (whatever the account) or the origin; the manifest and the TIFF are checked as without it
            and stored as they are at <store>/<key>, the path of their catalog URL after _ASF_BURST_HOST + '/', through
            <key>.tmp renamed after the checks (a <key>.tmp found is deleted and the answer requested whole; a <key>
            found is not requested again, a stored manifest is read for the TIFF checks). No burst folder, XML or
            product file is written and no orbit is requested. None: the download as above. Default None.
        compress : bool
            With store: the manifest and the TIFF are stored as <key>.gz in place of <key> (gzip, level 6, mtime 0 and
            no file name in the header, so the same answer gives the same bytes), written to <key>.gz.tmp, closed and
            renamed (os.replace); a <key>.gz found is complete and not requested again (a stored manifest is decoded
            for the TIFF checks: a gzip error, a cut gzip member or data after it raises IOError); a <key>.gz.tmp found
            is deleted and the answer requested whole; a plain <key>.tmp found (a cut plain upload) is deleted, also
            beside a complete <key>.gz; a plain <key> found raises IOError (the store holds the plain
            form). The reads of an upload stay plain. Without store (an origin, which ASF.download requires with
            compress): every request asks <origin>/<path>.gz with no Range and the header Accept-Encoding: identity,
            and its body is decoded as it arrives (HTTP._inflate) before the checks of the manifest and the TIFF; a
            gzip error, a cut gzip member or data after its end raises IOError, and the burst is retried as any failed
            attempt. False: the requests and the stored files as above. Default False.

        The orbit of every burst is read before the bursts are downloaded (EOF._orbit_records, with the same n_jobs,
        backend and request settings) and stored in its annotation (utils_S1.burst_xmls with orbit): the orbitList
        with the attribute source = the orbit file name, a precise orbit (POEORB) first, then the newest production,
        and the records from the last one at or before 120 s before the burst start to the first one at or after 120 s
        after the burst stop. No orbit file is written. A burst without a published orbit is not downloaded, and a
        burst that fails after its attempts is not stored: each gets a WARNING, the call does not raise, and one
        WARNING line counts the bursts not stored.

        Returns
        -------
        pandas.DataFrame or None
            The bursts stored by this call (column 'burst'), or None when none is.
        """
        if n_jobs is None:
            n_jobs = _ASF_JOBS

        import rioxarray as rio
        from tifffile import TiffFile
        from .utils_S1 import measurement_path, slc_shape, tiff_data_offset, write_slc, burst_xmls, iw2_annotation_xml, PAIRS_TIFF_OFFSET
        from .utils_S1 import processing_record
        from .utils_files import exists, EmptyFileError, temporary_name, write_file
        from .HTTP import final, attempts, send, session_get, read_body, iter_body, _inflate
        import xmltodict
        import zlib
        from xml.etree import ElementTree
        import pandas as pd
        import joblib
        from tqdm.auto import tqdm
        import os
        from datetime import datetime
        import time

        # Expand bursts by polarization if specified
        if polarizations is not None:
            expanded_bursts = []
            for burst in bursts:
                # S1_262885_IW2_20190702T032452_VV_69C5-BURST
                #                              ^^ pol at position 4
                parts = burst.split('_')
                for pol in polarizations:
                    new_parts = parts.copy()
                    new_parts[4] = pol  # Replace polarization
                    new_burst = '_'.join(new_parts)
                    expanded_bursts.append(new_burst)
            # Remove duplicates while preserving order
            seen = set()
            bursts = [b for b in expanded_bursts if not (b in seen or seen.add(b))]

        # skip existing bursts (check all 4 files: tiff + 3 xml, regular files, non-zero size); a store needs every
        # burst (its complete answers are skipped per request in download_burst)
        if skip_exist and store is None:
            bursts_missed = [burst for burst in bursts if not self._burst_exists(basedir, burst)]
        else:
            bursts_missed = bursts
        # do not use internet connection, work offline when all the scenes already available
        if len(bursts_missed) == 0:
            return None

        # the URL of a burst file: from the origin (the path of the catalog URL on the burst host), else through the
        # cache proxy without an account (ASF._get_burst_url)
        def get_burst_url(url):
            if origin is not None:
                return url.replace(_ASF_BURST_HOST, origin, 1)
            if store is not None:
                # an upload reads through the cache proxy whatever the account (ASF._get_burst_url without one)
                return url.replace(_ASF_BURST_HOST, _S1_CACHE_PROXY)
            return self._get_burst_url(url)

        def store_path(url):
            # the stored answer of a catalog URL: <store>/<its path after the burst host>, the path download(origin=...)
            # asks under its origin
            return os.path.join(store, *url[len(_ASF_BURST_HOST) + 1:].split('/'))

        def stored_name(path):
            # the stored file of a key: <key>.gz with compress, else <key>
            return path + '.gz' if compress else path

        def store_answer(path, data):
            # the answer, checked, written to <key>.tmp, its handle closed, then renamed to <key>
            os.makedirs(os.path.dirname(path), exist_ok=True)
            if compress:
                import gzip
                # compressed to <key>.gz.tmp (level 6, no file name, mtime 0: the same answer gives the same bytes),
                # both handles closed before the rename to <key>.gz (no open file is renamed)
                with open(path + '.gz.tmp', 'wb') as f:
                    with gzip.GzipFile(filename='', mode='wb', compresslevel=6, fileobj=f, mtime=0) as packed:
                        packed.write(data)
                os.replace(path + '.gz.tmp', path + '.gz')
                return
            with open(path + '.tmp', 'wb') as f:
                f.write(data)
            os.replace(path + '.tmp', path)

        def store_file(path, source):
            # the answer held in the file source stored as store_answer() stores it, the same bytes under the same name:
            # compressed from the file in pieces to <key>.gz.tmp and renamed to <key>.gz, or the plain file renamed to <key>
            if compress:
                import gzip
                import shutil
                with open(source, 'rb') as src, open(path + '.gz.tmp', 'wb') as f:
                    with gzip.GzipFile(filename='', mode='wb', compresslevel=6, fileobj=f, mtime=0) as packed:
                        shutil.copyfileobj(src, packed, 1 << 20)
                os.replace(path + '.gz.tmp', path + '.gz')
                return
            os.replace(source, path)

        def decoded(parts, what):
            # the decoded pieces of a gzip member read in parts (HTTP._inflate: a gzip error, also a wrong CRC or length in
            # its trailer, or data after the member raises IOError); a member cut before its end raises IOError
            decoder, size = zlib.decompressobj(wbits=31), 0
            for part in parts:
                for piece in _inflate(decoder, part, what):
                    size += len(piece)
                    yield piece
            if not decoder.eof:
                raise IOError(f'{what}: the gzip member is cut after {size} decoded bytes')

        def inflated(parts, what):
            # the decoded bytes of a gzip member read in parts (decoded())
            body = bytearray()
            for piece in decoded(parts, what):
                body += piece
            return bytes(body)

        def requested(session, url):
            # (the body, the response) of one burst request; with compress and no store (an origin) <url>.gz is asked
            # with no Range and Accept-Encoding: identity, and its body decoded as it arrives (the reads of an upload
            # stay plain). The plain file of an origin is asked with Accept-Encoding: gzip (no Range), its body decoded
            # as it arrives (HTTP.iter_body: a cut gzip stream raises), the checks made on the decoded bytes. A transfer
            # slower than min_rate is cut (HTTP.read_body, HTTP.iter_body) and retried
            if not compress or store is not None:
                if origin is not None:
                    with send(session_get(session), url, stream=True, timeout=(10, 300),
                              headers={'Accept-Encoding': 'gzip'}) as response:
                        return read_body(response, min_rate, min_rate_window), response
                with send(session_get(session), url, stream=True, timeout=(10, 300)) as response:
                    return read_body(response, min_rate, min_rate_window), response
            with send(session_get(session), url + '.gz', stream=True, timeout=(10, 300),
                      headers={'Accept-Encoding': 'identity'}) as response:
                return inflated(iter_body(response, min_rate, min_rate_window), f'download of {url}.gz'), response

        def fetched(session, url, part):
            # the response of the requested() request of a burst TIFF, its body written to the file part as it arrives
            # (an existing part is overwritten), so that the TIFF is never held in memory; the .gz answer is decoded as it
            # arrives (a cut member raises IOError). A transfer slower than min_rate is cut (HTTP.iter_body) and retried
            if not compress or store is not None:
                extra = {'headers': {'Accept-Encoding': 'gzip'}} if origin is not None else {}
                asked, gz = url, None
            else:
                extra = {'headers': {'Accept-Encoding': 'identity'}}
                asked, gz = url + '.gz', f'download of {url}.gz'
            with send(session_get(session), asked, stream=True, timeout=(10, 300), **extra) as response, open(part, 'wb') as f:
                body = iter_body(response, min_rate, min_rate_window)
                for piece in (body if gz is None else decoded(body, gz)):
                    f.write(piece)
            return response

        def tiff_part(properties):
            # the temporary file of a burst's TIFF while it is downloaded, checked and stored, in the burst's measurement
            # folder, or beside the stored answer of an upload. Its name is new at every call (temporary_name), so that
            # two calls for one burst, also in two processes, never write into one file
            if store is not None:
                path = store_path(properties['url'])
            else:
                path = os.path.join(basedir, properties['burst']['fullBurstID'], 'measurement', f"{properties['fileID']}.tiff")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            return temporary_name(path)

        def download_burst(result, basedir, session, orbit, part):
            properties = result.geojson()['properties']
            #print ('result properties', properties)
            burst = properties['fileID']
            burstId = properties['burst']['fullBurstID']
            burstIndex = properties['burst']['burstIndex']
            platform = properties['platform'][-2:]
            polarization = properties['polarization']
            #print ('polarization', polarization)
            subswath = properties['burst']['subswath']

            if store is not None:
                # upload: the stored answers of the manifest and the TIFF; a complete one is not requested again, an
                # incomplete one (<key>.tmp) is deleted and requested whole (no resume for Sentinel-1). No folder of the
                # product is made and no product file is written
                manifest_store = store_path(properties['additionalUrls'][0])
                tiff_store = store_path(properties['url'])
                if compress:
                    # a compressed store holds <key>.gz; a plain <key> is the plain form of another upload
                    for path in (manifest_store, tiff_store):
                        if os.path.exists(path):
                            raise IOError(f'the store holds the plain file {path}, a compressed {path}.gz expected')
                    # a plain <key>.tmp (a cut plain upload) is deleted: no .tmp is left beside the <key>.gz
                    for path in (manifest_store, tiff_store):
                        if os.path.isfile(path + '.tmp'):
                            os.remove(path + '.tmp')
                manifest_stored = os.path.isfile(stored_name(manifest_store))
                tiff_stored = os.path.isfile(stored_name(tiff_store))
                if manifest_stored and tiff_stored:
                    return
                # an incomplete answer (<key>.tmp, with compress <key>.gz.tmp) is deleted and requested whole
                for path, stored in ((manifest_store, manifest_stored), (tiff_store, tiff_stored)):
                    if not stored and os.path.isfile(stored_name(path) + '.tmp'):
                        os.remove(stored_name(path) + '.tmp')
            else:
                # create the directories if needed
                burst_dir = os.path.join(basedir, burstId)
                tif_dir = os.path.join(burst_dir, 'measurement')
                xml_annot_dir = os.path.join(burst_dir, 'annotation')
                xml_noise_dir = os.path.join(burst_dir, 'noise')
                xml_calib_dir = os.path.join(burst_dir, 'calibration')
                # save annotation using the burst and scene names
                xml_file = os.path.join(xml_annot_dir, f'{burst}.xml')
                xml_noise_file = os.path.join(xml_noise_dir, f'{burst}.xml')
                xml_calib_file = os.path.join(xml_calib_dir, f'{burst}.xml')
                #rint ('xml_file', xml_file)
                # the burst is stored as <burst>.nc; bursts downloaded before keep their <burst>.tiff
                nc_file = os.path.join(tif_dir, f'{burst}.nc')
                tif_file = measurement_path(tif_dir, burst)
                #print ('tif_file', tif_file)
                # the IW2 annotation of an IW1 or IW3 burst, named as the burst with its subswath token changed to IW2
                burst_parts = burst.split('_')
                iw2_file = None
                if subswath in ('IW1', 'IW3'):
                    iw2_file = os.path.join(xml_annot_dir, '_'.join(burst_parts[:2] + ['IW2'] + burst_parts[3:]) + '.xml')
                for dirname in [burst_dir, tif_dir, xml_annot_dir, xml_noise_dir, xml_calib_dir]:
                    os.makedirs(dirname, exist_ok=True)

                def measurement_exists():
                    # with skip_exist=False every file of the burst is written again
                    if not skip_exist:
                        return False
                    if not exists(tif_file):
                        return False
                    if tif_file.endswith('.tiff'):
                        return os.path.getsize(tif_file) >= int(properties['bytes'])
                    return True

                # check if all files already exist; every one is checked before any download, so that an empty one raises.
                # With skip_exist=False none is kept: the burst is written again, as one that has none of its files.
                if skip_exist:
                    xml_exist = [exists(filepath) for filepath in (xml_file, xml_noise_file, xml_calib_file)]
                    iw2_exist = iw2_file is None or exists(iw2_file)
                else:
                    xml_exist = [False, False, False]
                    iw2_exist = iw2_file is None
                all_exist = measurement_exists() and all(xml_exist) and iw2_exist

                if all_exist:
                    # validate existing measurement dimensions using local annotation XML
                    with open(xml_file, 'r') as f:
                        local_annotation = xmltodict.parse(f.read())['product']
                    lines_per_burst = int(local_annotation['swathTiming']['linesPerBurst'])
                    samples_per_burst = int(local_annotation['imageAnnotation']['imageInformation']['numberOfSamples'])
                    actual_lines, actual_samples = slc_shape(tif_file)
                    if actual_lines != lines_per_burst or actual_samples != samples_per_burst:
                        raise Exception(f'ERROR: Existing measurement dimensions mismatch for {burst}: '
                                      f'got {actual_lines}x{actual_samples}, expected {lines_per_burst}x{samples_per_burst}. '
                                      f'Delete the corrupted file and re-download.')
                    # all files valid, skip download
                    return

            # download manifest to memory to get dimensions for TIFF validation.
            # A burst absent from the cache is extracted from the archived scene on demand,
            # and the server answers nothing at all while it does that, measured at 150s for
            # a single manifest. The read timeout has to outlast that silence, otherwise every
            # attempt aborts before the first byte and no number of retries ever succeeds.
            # Once the body flows, a transfer slower than min_rate is cut (HTTP.read_body) and retried.
            # An upload keeps the raw bytes of the answer (decoded only for the checks), and reads a stored manifest
            # from the store for the TIFF checks
            if store is not None and manifest_stored:
                manifest_url = stored_name(manifest_store)
                with open(manifest_url, 'rb') as f:
                    if compress:
                        manifest_bytes = inflated(iter(lambda: f.read(1 << 20), b''), f'the stored file {manifest_url}')
                    else:
                        manifest_bytes = f.read()
                xml_content = manifest_bytes.decode('utf-8')
                cache_status = 'STORED'
            else:
                manifest_url = get_burst_url(properties['additionalUrls'][0])
                manifest_bytes, response = requested(session, manifest_url)
                # a decoded .gz is read as UTF-8 (its own Content-Type names the gzip file, not the XML)
                xml_content = manifest_bytes.decode('utf-8' if compress and store is None else response.encoding or 'utf-8')
                cache_status = response.headers.get('x-cache', 'N/A')
            if debug:
                size_mb = len(xml_content.encode()) / 1024 / 1024
                print(f'  XML  {cache_status:4} {size_mb:5.1f}MB {burst}')
            if len(xml_content) == 0:
                raise Exception(f'ERROR: Downloaded manifest is empty: {manifest_url}')
            # check if server returned JSON error instead of XML
            if xml_content.lstrip().startswith('{'):
                try:
                    import json
                    error_json = json.loads(xml_content)
                    error_msg = error_json.get('message', error_json.get('error', str(error_json)))
                    raise Exception(f'ERROR: ASF server returned error instead of manifest for {burst}: {error_msg}')
                except json.JSONDecodeError:
                    raise Exception(f'ERROR: ASF server returned invalid response for {burst}: {xml_content[:200]}')
            # check XML file validity by parsing it (the parse also gives the SAFE manifest of the product, below)
            burst_root = ElementTree.fromstring(xml_content)

            metadata = xmltodict.parse(xml_content)['burst']['metadata']

            def of_subswath(kind):
                # the item (product, noise or calibration) of this burst's subswath, found by the swath its own annotation
                # names: the position in the list is not the subswath, as a manifest may lack the IW2 product
                items = [item for item in (metadata[kind] if isinstance(metadata[kind], list) else [metadata[kind]])
                         if item['content'].get('adsHeader', {}).get('swath') == subswath]
                if len(items) != 1:
                    raise Exception(f'ERROR: The burst manifest holds {len(items)} {kind} annotations of {subswath} for {burst}; '
                                    f'one is expected.')
                return items[0]

            content = of_subswath('product')
            assert polarization == content['polarisation'], 'ERROR: XML polarization differs from burst polarization'
            annotation = content['content']

            # get dimensions from manifest
            lines_per_burst = int(annotation['swathTiming']['linesPerBurst'])
            samples_per_burst = int(annotation['swathTiming']['samplesPerBurst'])

            annotation_burst = annotation['swathTiming']['burstList']['burst'][burstIndex]
            start_utc = annotation_burst['azimuthTime']
            start_utc_dt = datetime.strptime(start_utc, '%Y-%m-%dT%H:%M:%S.%f')

            # validate startTime matches burst name date (detect manifest mix-up)
            burst_date_str = burst.split('_')[3]  # e.g., '20210211T135237'
            expected_date = datetime.strptime(burst_date_str, '%Y%m%dT%H%M%S').date()
            if start_utc_dt.date() != expected_date:
                raise Exception(f'ERROR: Manifest data mismatch for burst {burst}: '
                              f'parsed startTime {start_utc_dt.date()} does not match expected date {expected_date}. '
                              f'This indicates corrupted manifest data.')

            def side_items():
                # the noise and calibration items of this burst's subswath, of its polarization
                parts = {}
                for kind in ('noise', 'calibration'):
                    content = of_subswath(kind)
                    assert polarization == content['polarisation'], 'ERROR: XML polarization differs from burst polarization'
                    parts[kind] = content['content']
                return parts

            if store is not None:
                # an upload checks the noise and calibration items as the download does to build its XMLs, then stores
                # the manifest as it was answered
                side_items()
                if not manifest_stored:
                    store_answer(manifest_store, manifest_bytes)
                if tiff_stored:
                    return

            # download tif if needed
            tif_exist = store is None and measurement_exists()
            if tif_exist:
                # validate existing file dimensions
                actual_lines, actual_samples = slc_shape(tif_file)
                if actual_lines != lines_per_burst or actual_samples != samples_per_burst:
                    raise Exception(f'ERROR: Existing measurement dimensions mismatch for {burst}: '
                                  f'got {actual_lines}x{actual_samples}, expected {lines_per_burst}x{samples_per_burst}. '
                                  f'Delete the corrupted file and re-download.')
            else:
                # Download the TIFF to its temporary file as it arrives (fetched()) and validate it there before
                # anything is stored; the file is removed when the burst ends (download_burst_with_retry), a transfer
                # slower than min_rate is cut (HTTP.iter_body) and retried
                tiff_url = get_burst_url(properties['url'])
                response = fetched(session, tiff_url, part)
                tiff_size = os.path.getsize(part)
                cache_status = response.headers.get('x-cache', 'N/A')
                original_size = int(response.headers.get('X-Original-Size', 0))
                if debug:
                    size_mb = tiff_size / 1024 / 1024
                    print(f'  TIFF {cache_status:4} {size_mb:5.1f}MB {burst}')
                if tiff_size == 0:
                    raise Exception(f'ERROR: Downloaded TIFF is empty: {tiff_url}')

                # Early truncation check using expected size from server or ASF metadata
                expected_size = original_size or int(properties['bytes'])
                if expected_size > 0 and tiff_size < expected_size:
                    pct = 100 * tiff_size / expected_size
                    raise Exception(f'ERROR: Downloaded TIFF truncated for {burst}: '
                                  f'got {tiff_size} bytes ({pct:.0f}%) of {expected_size} expected '
                                  f'(cache: {cache_status}). '
                                  f'The cache proxy may have timed out fetching from upstream.')

                # Check if server returned JSON error instead of TIFF
                # TIFF magic bytes: II*\x00 (little-endian) or MM\x00* (big-endian)
                with open(part, 'rb') as f:
                    head = f.read(100)
                if head[:2] not in (b'II', b'MM'):
                    # Not a TIFF - likely JSON error from server
                    try:
                        import json
                        with open(part, 'rb') as f:
                            error_json = json.loads(f.read().decode('utf-8', errors='replace'))
                        error_msg = error_json.get('message', error_json.get('error', str(error_json)))
                        raise Exception(f'ERROR: ASF server returned error instead of TIFF for {burst}: {error_msg}')
                    except json.JSONDecodeError:
                        raise Exception(f'ERROR: ASF server returned invalid response for {burst}: {head!r}')

                # Validate TIFF structure, dimensions, and completeness using TiffFile on the file, closed after use
                with TiffFile(part) as tif:
                    page = tif.pages[0]
                    actual_lines, actual_samples = page.shape
                    if actual_lines != lines_per_burst or actual_samples != samples_per_burst:
                        raise Exception(f'ERROR: Downloaded TIFF dimensions mismatch for {burst}: '
                                      f'got {actual_lines}x{actual_samples}, expected {lines_per_burst}x{samples_per_burst}. '
                                      f'ASF burst extraction may have failed.')
                    # Verify all strip data fits within the downloaded bytes
                    for offset, bytecount in zip(page.dataoffsets, page.databytecounts):
                        if offset + bytecount > tiff_size:
                            raise Exception(f'ERROR: Downloaded TIFF truncated for {burst}: '
                                          f'strip at offset {offset} needs {bytecount} bytes '
                                          f'but file is only {tiff_size} bytes.')

                # TIFF validated - now build XML content in memory before writing anything

            if store is not None:
                # an upload stores the TIFF as it was answered, and builds and writes nothing else
                store_file(tiff_store, part)
                return

            # Build XML content in memory (or skip if files exist)
            xml_contents = {}  # {filepath: content}

            if not all(xml_exist):
                # the XMLs of the burst, as every source writes them (utils_S1.burst_xmls); the byteOffset is that of
                # the measurement stored: the .nc written below, or the existing one. An XML that exists is kept as it is.
                # The annotation holds the orbit of the burst (utils_eof.set_orbit).
                byte_offset = tiff_data_offset(tif_file) if tif_exist else PAIRS_TIFF_OFFSET
                parts = side_items()
                # ESA's processing record of the product, from its SAFE manifest (the <xfdu:XFDU> element in
                # <burst><manifest>) of the parse above, re-serialised; none when the burst manifest holds none
                safe_manifest = burst_root.find('manifest/*')
                processing = None if safe_manifest is None else processing_record(ElementTree.tostring(safe_manifest))
                built = burst_xmls(annotation, parts['noise'], parts['calibration'], burstIndex, byte_offset,
                                   orbit=orbit, processing=processing)
                for filepath, present, content in zip((xml_file, xml_noise_file, xml_calib_file), xml_exist, built):
                    if not present:
                        xml_contents[filepath] = content
            # the IW2 annotation, when the burst lacks it: from the manifest, which holds the IW2 product; none when the
            # manifest has none (a WARNING from iw2_annotation_xml)
            if iw2_file is not None and not iw2_exist:
                iw2_content = iw2_annotation_xml(metadata, polarization)
                if iw2_content is not None:
                    xml_contents[iw2_file] = iw2_content

            # All validations passed - write to temp files then atomic rename.
            # This guarantees no partial files on disk if interrupted mid-write.
            if not tif_exist:
                # the burst is stored as compressed NetCDF4, converted from its TIFF file and verified
                write_slc(part, nc_file)

            for filepath, content in xml_contents.items():
                write_file(filepath, content)

        # the catalog records of the bursts, rebuilt from a sibling polarization channel the catalog omits
        results = _asf_burst_records(bursts_missed,
                                     missing_note='NOTE: burst {burst} is missing in the ASF catalog and is not downloaded.',
                                     retries=retries, timeout_second=timeout_second)

        # Check for conflicting bursts from different paths with same burstNum_subswath pattern
        # Such data cannot be stored in the same basedir without conflicts
        pattern_to_fullburstid = {}
        for result in results:
            props = result.geojson()['properties']
            full_burst_id = props['burst']['fullBurstID']  # e.g., '071_151226_IW3'
            # Extract pattern without path: '151226_IW3'
            parts = full_burst_id.split('_')
            pattern = f'{parts[1]}_{parts[2]}'
            if pattern in pattern_to_fullburstid:
                if pattern_to_fullburstid[pattern] != full_burst_id:
                    raise ValueError(f'ERROR: Conflicting bursts from different paths: '
                                   f'{pattern_to_fullburstid[pattern]} and {full_burst_id} '
                                   f'both match pattern *_{pattern}. '
                                   f'Download bursts from different paths into separate directories.')
            else:
                pattern_to_fullburstid[pattern] = full_burst_id

        from .HTTP import download_jobs
        from .utils_pool import release_workers
        n_jobs = download_jobs(n_jobs)
        if n_jobs is None or debug == True:
            print ('Note: sequential joblib processing is applied when "n_jobs" is None or "debug" is True.')
            joblib_backend = 'sequential'

        # the orbit of every burst, kept in memory and stored in its annotation; no orbit file is written. A burst
        # whose orbit is not published is not downloaded (the WARNING is printed by EOF._orbit_records). An upload
        # requests no orbit: every burst of the catalog is a task
        orbits = []
        if store is not None:
            no_orbit = []
            tasks = [(result, None) for result in results]
        elif results:
            from .EOF import EOF
            names = [result.geojson()['properties']['fileID'] for result in results]
            scenes = pd.DataFrame({'burst': names,
                                   'mission': ['S1' + result.geojson()['properties']['platform'][-1].upper()
                                               for result in results],
                                   'startTime': [datetime.strptime(name.split('_')[3], '%Y%m%dT%H%M%S')
                                                 for name in names]})
            orbits = EOF._orbit_records(scenes, n_jobs=n_jobs, joblib_backend=joblib_backend, retries=retries,
                                        timeout_second=timeout_second, min_rate=min_rate,
                                        min_rate_window=min_rate_window)
        if store is None:
            no_orbit = [result.geojson()['properties']['fileID'] for result, orbit in zip(results, orbits) if orbit is None]
            tasks = [(result, orbit) for result, orbit in zip(results, orbits) if orbit is not None]

        def download_burst_with_retry(result, basedir, session, orbit, retries, timeout_second):
            # retries=0 makes one attempt (HTTP.attempts); a failure that a retry cannot change (HTTP.final) ends the
            # attempts of the burst at once
            # the temporary TIFF file of the burst, one name for all its attempts, is removed when each attempt ends, after
            # a failure too
            burst_id = result.geojson()['properties']['fileID']
            part = None
            n = attempts(retries)
            for retry in range(n):
                try:
                    if part is None:
                        part = tiff_part(result.geojson()['properties'])
                    download_burst(result, basedir, session, orbit, part)
                    return True
                except EmptyFileError:
                    raise
                except Exception as e:
                    stop = final(e)
                    print(f'ERROR: download attempt {retry+1} failed{" (not retried)" if stop else ""} '
                          f'for {burst_id}: {e}')
                    if stop or retry + 1 == n:
                        error = ' '.join(str(e).splitlines())
                        print(f'WARNING: {burst_id} is not stored: {error}.')
                        return False
                finally:
                    if part is not None and os.path.isfile(part):
                        os.remove(part)
                time.sleep(timeout_second)

        # download bursts
        with self.progressbar_joblib(tqdm(desc='Downloading ASF SLC'.ljust(25), total=len(tasks))) as progress_bar:
            statuses = joblib.Parallel(n_jobs=n_jobs, backend=joblib_backend)(joblib.delayed(download_burst_with_retry)\
                                    (result, basedir, session, orbit, retries=retries, timeout_second=timeout_second)
                                    for result, orbit in tasks)

        # the idle joblib workers keep their memory: stop them, the next parallel step starts its own
        release_workers()
        stored = [result.geojson()['properties']['fileID'] for (result, _), status in zip(tasks, statuses) if status]
        failed = [result.geojson()['properties']['fileID'] for (result, _), status in zip(tasks, statuses) if not status]
        found = {result.geojson()['properties']['fileID'] for result in results}
        not_in_catalog = [burst for burst in bursts_missed if burst not in found]
        missed = set(not_in_catalog) | set(no_orbit) | set(failed)
        if missed:
            names = [burst for burst in bursts_missed if burst in missed]
            print(f'WARNING: {len(names)} of {len(bursts_missed)} bursts are not stored ({len(not_in_catalog)} not in the '
                  f'catalog, {len(no_orbit)} without an orbit, {len(failed)} failed to download): '
                  f'{", ".join(names)}. The next download fetches them.')
        if not stored:
            return None
        # the bursts stored by this call, which excludes any burst the catalog does not know about, without a
        # published orbit or failed
        return pd.DataFrame(stored, columns=['burst'])

    # =========================================================================
    # NISAR Helper Methods (shared between direct and cache downloads)
    # =========================================================================

    @staticmethod
    def _byte_range(url, start, end, auth_tuple, min_rate, min_rate_window, pbar=None, http_session=None,
                    signed_url=None, retries=1, timeout_second=0, what=None, check=None, signed_session=None):
        """Download a byte range by HTTP Range requests, resumed (HTTP.resumed): a retry asks only for the bytes the
        range does not have yet.

        The request is shared by the NISAR and ALOS-2 direct downloads.
        If signed_url is provided, uses it directly (skipping OAuth).
        If pbar is provided, updates it instead of creating a new one.
        If http_session is provided, reuses the connection.
        If signed_session is provided, every request to the signed URL goes over it, so the reads of one reader share
        its kept connection; else each such request is a bare http_get (a new connection each).

        Every request is 'Range: bytes=<start + done>-<end - 1>' for the bytes from done on (0 at the first attempt),
        answered 206 with a Content-Range from start + done (a 200 only for a range from byte 0: HTTP.range_served), each
        answer read into one buffer of the range; a failed attempt keeps the bytes it brought, and retries counts only
        the attempts that brought no byte. Every failed attempt is printed as HTTP.resumed prints it, the query of a URL
        removed from the printed and the raised text (_redact).

        A signed URL expires about an hour after the redirect that gave it, and the server refuses it with HTTP 403
        from then on: a request to the signed URL answered 403 is made once more for the same bytes without it, through
        http_session (its redirect gives a new signed URL, used by the next requests and returned) or else with
        auth_tuple. A 403 of that repeated request, or of a request made without a signed URL, raises at once (HTTP.final);
        every other error is an attempt. A response longer than the bytes it serves (a server that ignores Range answers
        200 with the whole file) raises IOError, and is never read beyond them. The request asks for an uncoded answer
        (Accept-Encoding: identity), so the response comes with its Content-Length and a longer one is refused before
        a byte of it is read.

        end None is the open-ended read, the bytes from start to the end of the file: the first request asks
        'Range: bytes=<start>-', and its answer must be 206 with 'Content-Range: bytes <start>-<size - 1>/<size>' (a 200,
        the whole file, only when start is 0, its uncoded Content-Length the size), else IOError before a byte of it is
        read; the total is size - start. Until that answer arrives a failed request is an attempt without a byte,
        printed as 'ERROR: <what> attempt failed (0 bytes kept, <k>/<n> attempts without a byte)...'; from then on the
        read is the read of the range [start, size), as above (the attempts spent before it counted): a cut answer is
        resumed by 'Range: bytes=<start + done>-<size - 1>'. The caller learns the size from the bytes:
        start + len(bytes).

        Parameters
        ----------
        url : str
            URL of the file; the request goes to it, unless signed_url is given.
        start : int
            First byte of the range.
        end : int or None
            Byte after the last one of the range; None: to the end of the file, as above.
        auth_tuple : tuple
            (user, password) for the basic-auth request, used when neither signed_url nor http_session is given.
        min_rate : str or float
            Minimum transfer rate (HTTP.iter_body), a size string such as '100KB' or a number; a slower transfer is
            cut, its bytes kept, and the rest asked again.
        min_rate_window : float
            Seconds over which min_rate is averaged from the first byte.
        pbar : tqdm or None
            Progress bar updated with every byte as it arrives (nothing taken back after a failure); None shows no
            progress.
        http_session : requests.Session or None
            Session that reuses its connection.
        signed_session : requests.Session or None
            A plain session (no Earthdata auth: CloudFront refuses a second auth mechanism) of the requests to the
            signed URL, kept by the caller for all the reads of one reader, so they go over one kept connection (a
            response read to its end returns it to the session's pool; one closed on a failure drops it, and the next
            request opens a new one). Never http_session. None: each request to the signed URL is a bare http_get,
            a new connection. Default None.
        signed_url : str or None
            Signed URL the request goes to directly, without the OAuth redirect. None: the request goes to url, and
            with http_session the CloudFront URL it is redirected to is returned.
        retries : int
            Attempts without a byte, the first one included; 0 makes one, as 1 does (HTTP.attempts). Default 1.
        timeout_second : float
            Seconds between a failed attempt and the next one. Default 0.
        what : str or None
            The name of the read in the messages; None: '<url> bytes <start>..<end>' ('..end' for end None).
        check : callable or None
            HTTP.resumed check: check(data) of the complete range, an exception from it drops the bytes and is a failed
            attempt (such as a head of the file that is not HDF5). Default None.

        Returns
        -------
        tuple
            (bytes, signed_url) - signed_url for reuse in subsequent requests: the one given, the one of the redirect
            of http_session, or the one of the repeated request when signed_url was refused with 403 (None when that
            request went with auth_tuple)

        Examples
        --------
        >>> data, signed = ASF._byte_range(url, 0, 1024, None, '100KB', 60, http_session=session)
        >>> data, signed = ASF._byte_range(url, size - 65536, None, None, '100KB', 60, http_session=session)
        >>> data, signed = ASF._byte_range(url, 1024, 2048, None, '100KB', 60, http_session=session, signed_url=signed,
        ...                                signed_session=requests.Session())
        """
        import re
        import time
        import requests
        from .HTTP import send, http_get, answer, range_served, resumed, attempts, final, returned, _announced

        signed = [signed_url]
        # the open-ended read (end None): the last byte is fixed by the first answer
        last = [None if end is None else end - 1]

        def request(done):
            first = start + done
            # HTTP Range is inclusive; an uncoded answer carries its Content-Length (a longer one is refused)
            headers = {'Range': f'bytes={first}-' if last[0] is None else f'bytes={first}-{last[0]}',
                       'Accept-Encoding': 'identity'}
            # a failed request raises with its response closed (HTTP.http_error)
            r = None
            if signed[0]:
                # Use signed URL directly (much faster - no OAuth redirects); an error names the file URL; over the
                # caller's kept plain session when given (one connection for its reads), never the login session
                get = http_get if signed_session is None else signed_session.get
                try:
                    r = send(get, signed[0], what=url, headers=headers, stream=True, timeout=(10, 300))
                except (requests.HTTPError, requests.exceptions.ProxyError) as e:
                    # the status as HTTP.final reads it: 403 is an expired or refused signed URL
                    line = answer(e)
                    if line is None or int(line.split()[0]) != 403:
                        raise
                    # the same bytes once more without the signed URL (outside the except block: a failure of the
                    # repeated request raises on its own)
                    signed[0] = None
                if r is None:
                    return request(done)
            elif http_session:
                r = send(http_session.get, url, headers=headers, stream=True, timeout=(10, 300))
                # Capture signed URL from redirect chain
                if 'cloudfront.net' in r.url:
                    signed[0] = r.url
            else:
                r = send(http_get, url, headers=headers, auth=auth_tuple, stream=True, timeout=(10, 300))
            try:
                if last[0] is None:
                    # the open-ended answer: the file's size from its Content-Range (a 200 from byte 0: its length)
                    if r.status_code == 206:
                        value = r.headers.get('Content-Range')
                        found = None if value is None else re.fullmatch(r'\s*bytes\s+(\d+)-(\d+)/(\d+)\s*', value)
                        if (not found or int(found.group(1)) != first or int(found.group(3)) <= first
                                or int(found.group(2)) != int(found.group(3)) - 1):
                            raise IOError(f'{url}: Content-Range {value!r} for bytes {first}- (to the end of the file)')
                        return r, int(found.group(3)) - first
                    if r.status_code == 200 and first == 0 and _announced(r):
                        return r, _announced(r)
                    raise IOError(f'{url}: HTTP {r.status_code} for bytes {first}- (to the end of the file), 206 '
                                  f'expected')
                return r, range_served(r, first, last[0], url)
            except BaseException:
                r.close()
                raise

        spent, opened = 0, []
        if end is None:
            what = what or f'{url} bytes {start}..end'
            # the first answer fixes the total; until it arrives every failed request is an attempt without a byte
            n = attempts(retries)
            while True:
                try:
                    response, total = request(0)
                    break
                except Exception as e:
                    spent += 1
                    stop = final(e)
                    print(_redact(f'ERROR: {what} attempt failed (0 bytes kept, {spent}/{n} attempts without a byte)'
                                  f'{" (not retried)" if stop else ""}: {returned(e) or e}'))
                    if stop or spent >= n:
                        clean = _redact(str(e))
                        if clean != str(e):
                            e.args = (clean,)
                            e.__cause__ = None
                            e.__suppress_context__ = True
                        raise
                    time.sleep(timeout_second)
            opened.append(response)
            end = start + total
            last[0] = end - 1

        def ask(done):
            # the first answer of the open-ended read, opened above; then the closed ranges
            return (opened.pop(), end - start) if opened else request(done)

        try:
            data = resumed(what or f'{url} bytes {start}..{end}', end - start, ask, retries, timeout_second, min_rate,
                           min_rate_window, progress=pbar.update if pbar else None, redact=_redact, check=check,
                           spent=spent)
        finally:
            if opened:
                # resumed raised before it asked for the first answer
                opened.pop().close()
        return data, signed[0]

    @staticmethod
    def _cache_answer(proxy, granule_id, offset, length, session, skip=0, plain=False, coded=True):
        """The open answer of a cache proxy to the single-block request GET <proxy>/<granule_id>/<offset>/<length>.bin,
        and the bytes it serves from offset (HTTP.served: the fewer bytes its uncoded Content-Length announces, else
        length), for HTTP.resumed. An error status raises (HTTP.send), and an upstream answer other than 206 named by the
        proxy (X-Upstream-Status) raises IOError before a byte of the body is read (ASF._cache_range). The proxy is asked
        for an uncoded answer (Accept-Encoding: identity). From a location of plain files of these requests (plain=True,
        ASF.download(origin=...)) the request without skip asks 'Accept-Encoding: gzip' (the answer decoded as it
        arrives, HTTP.iter_body), or 'Accept-Encoding: identity' with coded=False; with skip the same path is asked from
        its byte skip on, 'Range: bytes=<skip>-<length - 1>' with 'Accept-Encoding: identity', answered 206 with a
        Content-Range from skip (HTTP.range_served), and n counts the bytes from offset + skip.

        length -1 is the open-ended request GET <proxy>/<granule_id>/<offset>/-1.bin, the bytes from offset to the end of
        the file (the proxy asks its upstream 'Range: bytes=<offset>-'), asked 'Accept-Encoding: identity' from the proxy
        and from an origin alike, with no skip (ValueError): n is the answer's uncoded Content-Length, required (an answer
        without it raises IOError); a proxy answer must carry X-Upstream-Range 'bytes <offset>-<size - 1>/<size>' ending
        at the file's last byte with size - offset = n, and its X-Block-Length, when present, must equal n, else IOError,
        all before a byte of the body is read. An origin's answer (plain=True, a stored -1.bin) is the object as it is.

        Parameters
        ----------
        proxy : str
            Base URL of the cache proxy, or of a location of plain files of its requests (plain=True).
        granule_id : str
            The granule ID the proxy knows.
        offset : int
            First byte of the range in the granule's file.
        length : int
            Number of bytes of the range; -1: from offset to the end of the file, as above.
        session : requests.Session
            Session of the request.
        skip : int
            The bytes of the answer already read (the plain route): the same path is asked from byte skip on by a
            Range. Default 0.
        plain : bool
            proxy is a location of plain files of the proxy's requests (an origin). Default False.
        coded : bool
            A plain origin's whole answer is asked as gzip (decoded as it arrives); False asks it uncoded, for data that
            is compressed already (NISAR). Default True.

        Returns
        -------
        tuple
            (response, n, note): the response requested with stream=True, its body not read; n the bytes it serves; note
            the text of its X-Upstream-* headers for the messages ('' without them).

        Examples
        --------
        >>> response, n, note = ASF._cache_answer(_ALOS2_CACHE_PROXY, 'ALOS2592361150-250512-WBDR1.1__A', 0, 16, requests.Session())
        >>> response, n, note = ASF._cache_answer(_ALOS1_CACHE_PROXY, 'ALPSRP098110630', 1000000, -1, requests.Session())
        """
        import re
        from .HTTP import send, served, range_served, _announced

        if length == -1 and skip:
            raise ValueError(f'the open-ended request (length -1) is asked from offset {offset} whole, '
                             f'not from byte {skip}')
        url = f"{proxy}/{granule_id}/{offset}/{length}.bin"
        # an uncoded answer carries its Content-Length (HTTP.resumed refuses a longer one); a plain file of an origin is
        # asked whole as gzip (decoded as it arrives, its decoded length checked) unless coded=False, a Range of it uncoded;
        # the open-ended answer is asked uncoded (its Content-Length is its length)
        headers = {'Accept-Encoding': 'gzip' if plain and coded and not skip and length != -1 else 'identity'}
        if skip:
            headers['Range'] = f'bytes={skip}-{length - 1}'
        resp = send(session.get, url, headers=headers, stream=True, timeout=120)
        try:
            # both proxies (ALOS-2 and NISAR, the latter from its next deploy) name their upstream answer
            # (X-Upstream-*); an answer without these headers keeps the texts without the note
            h = resp.headers
            upstream = h.get('X-Upstream-Status')
            note = '' if upstream is None else (
                f" (proxy upstream: status {upstream}, length {h.get('X-Upstream-Length', 'none')}, "
                f"range {h.get('X-Upstream-Range', 'none')}, via {h.get('X-Upstream-Via', 'none')}, "
                f"host {h.get('X-Upstream-Host', 'none')}, redirected {h.get('X-Upstream-Redirected', 'none')}, "
                f"{h.get('X-Upstream-Ms', 'none')} ms, cache {h.get('cf-cache-status', 'none')})")
            # an upstream answer other than 206 ignored the Range: refused before a byte of its body is read
            if upstream is not None and upstream != '206':
                raise IOError(f'Cache proxy: the upstream answered {upstream} for {length} bytes at {offset}, '
                              f'not the range{note}')
            if length == -1:
                # the open-ended answer: its length is its Content-Length, checked against the proxy's headers
                n = _announced(resp)
                if n is None or n < 1:
                    raise IOError(f'{url}: the open-ended answer carries no uncoded Content-Length '
                                  f'({h.get("Content-Length")!r}, encoding {h.get("Content-Encoding")!r}){note}')
                block = h.get('X-Block-Length')
                if block is not None and block.strip() != str(n):
                    raise IOError(f'{url}: X-Block-Length {block!r} is not the Content-Length {n}{note}')
                if not plain:
                    # the proxy's upstream range must end at the file's last byte, its length the answer's
                    value = h.get('X-Upstream-Range')
                    found = None if value is None else re.fullmatch(r'\s*bytes\s+(\d+)-(\d+)/(\d+)\s*', value)
                    if (not found or int(found.group(1)) != offset or int(found.group(2)) != int(found.group(3)) - 1
                            or int(found.group(3)) - offset != n):
                        raise IOError(f'{url}: X-Upstream-Range {value!r} is not bytes {offset}-<size - 1>/<size> of '
                                      f'the {n} bytes answered{note}')
                return resp, n, note
            n = range_served(resp, skip, length - 1, url) if skip else served(resp, length)
            return resp, n, note
        except BaseException:
            resp.close()
            raise

    @staticmethod
    def _cache_range(proxy, granule_id, offset, length, min_rate, min_rate_window, session=None, retries=1,
                     timeout_second=0, what=None, progress=None, check=None, plain=False, store=None, compress=False,
                     coded=True):
        """Fetch a byte range of a granule from a cache proxy: GET <proxy>/<granule_id>/<offset>/<length>.bin, resumed
        (HTTP.resumed): a retry asks only for the bytes the range does not have yet,
        <proxy>/<granule_id>/<offset + done>/<length - done>.bin.

        The request is shared by the NISAR, ALOS-2 and ALOS-1 downloads through the cache proxies (no account; the
        ALOS-1 proxy is _ALOS1_CACHE_PROXY, alos1-cache-asf.insar.dev). Every answer is read into one buffer of the
        range (ASF._cache_answer); a failed attempt keeps the bytes it brought, an answer that ends at the fewer bytes its
        Content-Length announces is followed by the request for the rest, and retries counts only the attempts that
        brought no byte. A failure a retry cannot change (HTTP.final, such as HTTP 404) raises at once. Every failed
        attempt is printed as HTTP.resumed prints it, the query of a URL removed (_redact). The request asks for an
        uncoded answer (Accept-Encoding: identity), so the response comes with its Content-Length and a longer one is
        refused before a byte of it is read. The proxies, alos1-cache-asf.insar.dev, alos2-cache-asf.insar.dev and
        nisar-cache-asf.insar.dev (from its next deploy), name their upstream answer in the headers X-Upstream-* (status,
        length, range, via, host, redirected, ms), which the refusal quotes, and an upstream status other than 206 (the
        Range ignored, the body the whole file) is refused before a byte of the body is read; a proxy answer without
        these headers keeps the texts without the note. From a location of plain files of these requests (plain=True,
        ASF.download(origin=...)) the first request asks 'Accept-Encoding: gzip' (no Range; its body decoded as it
        arrives, HTTP.iter_body, the lengths checked on the decoded bytes, a Content-Length compared only for an uncoded
        answer), or 'Accept-Encoding: identity' with coded=False, and a retry asks the same path for the rest by
        'Range: bytes=<done>-<length - 1>' with 'Accept-Encoding: identity' (the location holds no file of another offset
        or length).

        length -1 is the open-ended read: the bytes from offset to the end of the file, the first request
        <proxy>/<granule_id>/<offset>/-1.bin (the proxy asks its upstream 'Range: bytes=<offset>-'). Its total is fixed by
        the first answer (ASF._cache_answer): its uncoded Content-Length, which the proxy's X-Block-Length, when present,
        must equal, and a proxy answer whose X-Upstream-Range is not 'bytes <offset>-<size - 1>/<size>' of that length
        raises IOError before a byte is read. Until that answer arrives a failed request is an attempt without a byte,
        printed as 'ERROR: <what> attempt failed (0 bytes kept, <k>/<n> attempts without a byte)...' (a failure HTTP.final
        names, such as the proxy's HTTP 400 for an answer above its 128 MB, raises at once with the proxy's text); from
        then on the read is the read of a range of that total, as above (HTTP.resumed, the attempts spent before it
        counted): a cut answer is resumed through the proxy by the closed rest <proxy>/<granule_id>/<offset + done>/
        <total - done>.bin, from an origin by 'Range: bytes=<done>-<total - 1>' of the same -1.bin path, uncoded. From an
        origin the -1.bin request asks 'Accept-Encoding: identity' (the object is small, the end of a ZIP, and its
        Content-Length is its length). The caller learns the length from the bytes: offset + len(content) is the file's
        size. With store the key is <store>/<granule_id>/<offset>/-1.bin: a complete stored -1.bin (with compress
        -1.bin.gz, its length the ISIZE of its gzip trailer) is the answer whatever its size, read with no request; a
        stored -1.bin.tmp is removed and the answer requested again whole (its total is not known before the answer,
        HTTP.Kept with total None). With plain and compress and no store the origin's <proxy>/<granule_id>/<offset>/
        -1.bin.gz is asked 'Accept-Encoding: identity', read whole and decoded: the decoded body is the answer, checked by
        the gzip CRC and ISIZE of its trailer (zlib) instead of a length; every failed attempt counts as one without a
        byte and asks the whole file again.

        Parameters
        ----------
        proxy : str
            Base URL of the cache proxy, such as _NISAR_CACHE_PROXY, _ALOS2_CACHE_PROXY or _ALOS1_CACHE_PROXY.
        granule_id : str
            The granule ID the proxy knows: a NISAR granule ID, or the fileID of an ALOS-2 granule or ALOS-1 product.
        offset : int
            First byte of the range in the granule's file.
        length : int
            Number of bytes of the range, at most 128 MB (the proxy's limit); -1: from offset to the end of the file (at
            most 128 MB too), as above. Another length below 1 raises ValueError.
        min_rate : str or float
            Minimum transfer rate (HTTP.iter_body), a size string such as '100KB' or a number; a slower transfer is
            cut, its bytes kept.
        min_rate_window : float
            Seconds over which min_rate is averaged from the first byte.
        session : requests.Session or None
            Session that reuses its connection; None makes a new one.
        retries : int
            Attempts without a byte, the first one included; 0 makes one, as 1 does (HTTP.attempts). Default 1.
        timeout_second : float
            Seconds between a failed attempt and the next one. Default 0.
        what : str or None
            The name of the read in the messages; None: '<proxy>/<granule_id> bytes <offset>..<offset + length>', for
            length -1 '<proxy>/<granule_id> bytes <offset>..end'.
        progress : callable or None
            Called with the bytes of every network read as they arrive (a progress bar's update). Default None.
        check : callable or None
            HTTP.resumed check of the complete range (such as a head that must be HDF5). Default None.
        plain : bool
            proxy is a location of plain files of the proxy's requests (an origin): the rest of the range by an HTTP
            Range of the same path. Default False.
        store : str or None
            A directory the answer is stored in as it is, under the path of the first request after the base URL,
            <store>/<granule_id>/<offset>/<length>.bin (HTTP.resumed keep=): the path ASF.download(origin=...) asks. A
            stored file is the answer (nothing requested), a stored .tmp is continued; a retry through the proxy asks
            other paths, the file is still the whole answer under the first one. Default None: nothing stored.
        compress : bool
            With store: the answer is stored as the gzip file <key>.gz (HTTP.resumed keep_gz, ASF.upload compress), the
            reads as without compress. With plain and no store: every request asks the gzip file of the answer,
            <proxy>/<granule_id>/<offset>/<length>.bin.gz, with no Range header and 'Accept-Encoding: identity', and
            its body is decoded as it arrives (HTTP.resumed gz=True: a retry asks the whole file again, the decoded bytes
            already kept skipped). Otherwise unused. Default False.
        coded : bool
            A plain origin's whole answer is asked as gzip (decoded as it arrives); False asks it uncoded, for data that
            is compressed already (NISAR) (ASF._cache_answer). Default True.

        Returns
        -------
        tuple
            (content, cache_hit): the bytes of the range, and whether the proxy or the CDN served them from its cache
            (the header X-Cache or cf-cache-status is HIT on every answer that served bytes of it; True when nothing
            was requested).

        Raises
        ------
        IOError
            The last failure: an answer longer than the bytes it serves (never read beyond them), a truncated
            transfer, an X-Upstream-Status other than 206 (before the body is read); with compress, a gzip answer that
            does not decode to length bytes. With store: a stored file of another answer (HTTP.Kept), before any request.
            For length -1: an answer without an uncoded Content-Length, an X-Block-Length other than it, a proxy's
            X-Upstream-Range that does not end at the file's last byte or names another length, all before a byte is
            read; with compress, an origin's -1.bin.gz that is cut, fails its gzip CRC or ISIZE, or holds data after its
            gzip member.
        ValueError
            A length other than -1 or at least 1, before any request.

        Examples
        --------
        >>> content, cache_hit = ASF._cache_range(_ALOS2_CACHE_PROXY, 'ALOS2592361150-250512-WBDR1.1__A', 0, 16,
        ...                                       '100KB', 60)
        >>> content, cache_hit = ASF._cache_range('https://alos2-cache-r2.insar.dev', 'ALOS2592361150-250512-WBDR1.1__A', 0, 16, '100KB', 60, plain=True, compress=True)
        >>> content, cache_hit = ASF._cache_range(_ALOS1_CACHE_PROXY, 'ALPSRP098110630', 1000000, -1, '100KB', 60)
        """
        import os
        import requests
        from .HTTP import resumed, send

        if length != -1 and not length >= 1:
            raise ValueError(f'length {length}: -1 (from offset to the end of the file) or at least 1 bytes')
        sess = session or _NetrcFreeSession()
        hits = []
        # the origin's gzip file of the answer (a store reads plain and keeps the gzip file)
        gz = compress and plain and store is None
        if length == -1:
            import time
            import zlib
            from .HTTP import Kept, attempts, final, returned, read_body, range_served, _inflate

            what = what or f'{proxy}/{granule_id} bytes {offset}..end'
            keep = None if store is None else os.path.join(store, f'{granule_id}/{offset}/-1.bin')
            if keep is not None:
                # a complete stored answer is the answer whatever its size; a .tmp is removed (Kept with total None)
                kept = Kept(keep, None, what, compress=compress)
                if kept.complete:
                    content = resumed(what, kept.total, None, retries, timeout_second, min_rate, min_rate_window,
                                      keep=keep, keep_gz=compress)
                    return content, True

            def hit(resp):
                # Check both X-Cache (proxy) and cf-cache-status (CDN) headers
                return (resp.headers.get('X-Cache', '').upper() == 'HIT' or
                        resp.headers.get('cf-cache-status', '').upper() == 'HIT')

            # the first answer fixes the total; until it arrives every failed request is an attempt without a byte
            n, spent = attempts(retries), 0
            while True:
                try:
                    if gz:
                        # the origin's gzip file of the answer, read whole and decoded: its CRC and ISIZE checked by zlib
                        url = f"{proxy}/{granule_id}/{offset}/-1.bin.gz"
                        resp = send(sess.get, url, headers={'Accept-Encoding': 'identity'}, stream=True, timeout=120)
                        with resp:
                            hits.append(hit(resp))
                            packed = read_body(resp, min_rate, min_rate_window)
                        decoder, content = zlib.decompressobj(wbits=31), bytearray()
                        for piece in _inflate(decoder, packed, f'{url}: gzip body'):
                            content += piece
                        if not decoder.eof or not content:
                            raise IOError(f'{url}: the gzip answer decodes to {len(content)} bytes'
                                          f'{"" if decoder.eof else ", its gzip member cut"}')
                        if check is not None:
                            check(content)
                        if progress is not None:
                            progress(len(content))
                        return content, all(hits)
                    first, total, _ = ASF._cache_answer(proxy, granule_id, offset, -1, sess, plain=plain)
                    hits.append(hit(first))
                    break
                except Exception as e:
                    spent += 1
                    stop = final(e)
                    text = _redact(f'ERROR: {what} attempt failed (0 bytes kept, {spent}/{n} attempts without a byte)'
                                   f'{" (not retried)" if stop else ""}: {returned(e) or e}')
                    print(text)
                    if stop or spent >= n:
                        clean = _redact(str(e))
                        if clean != str(e):
                            e.args = (clean,)
                            e.__cause__ = None
                            e.__suppress_context__ = True
                        raise
                    time.sleep(timeout_second)
            opened = [first]

            def request(done):
                if opened:
                    # the first answer, opened above
                    return opened.pop(), total
                if plain:
                    # the rest of the same -1.bin path, uncoded
                    url = f"{proxy}/{granule_id}/{offset}/-1.bin"
                    headers = {'Accept-Encoding': 'identity', 'Range': f'bytes={done}-{total - 1}'}
                    resp = send(sess.get, url, headers=headers, stream=True, timeout=120)
                    try:
                        count = range_served(resp, done, total - 1, url)
                    except BaseException:
                        resp.close()
                        raise
                else:
                    # the closed rest through the proxy
                    resp, count, _ = ASF._cache_answer(proxy, granule_id, offset + done, total - done, sess)
                hits.append(hit(resp))
                return resp, count

            try:
                content = resumed(what, total, request, retries, timeout_second, min_rate, min_rate_window,
                                  progress=progress, redact=_redact, check=check, spent=spent, keep=keep,
                                  keep_gz=compress and keep is not None)
            finally:
                if opened:
                    # resumed raised before it asked for the first answer
                    opened.pop().close()
            return content, all(hits)

        def request(done):
            if gz:
                # the whole gzip file at every attempt, uncoded by the server (HTTP.resumed decodes it)
                url = f"{proxy}/{granule_id}/{offset}/{length}.bin.gz"
                resp = send(sess.get, url, headers={'Accept-Encoding': 'identity'}, stream=True, timeout=120)
                hits.append(resp.headers.get('X-Cache', '').upper() == 'HIT' or
                            resp.headers.get('cf-cache-status', '').upper() == 'HIT')
                return resp, length
            if plain:
                resp, n, _ = ASF._cache_answer(proxy, granule_id, offset, length, sess, skip=done, plain=True,
                                               coded=coded)
            else:
                resp, n, _ = ASF._cache_answer(proxy, granule_id, offset + done, length - done, sess)
            # Check both X-Cache (proxy) and cf-cache-status (CDN) headers
            hits.append(resp.headers.get('X-Cache', '').upper() == 'HIT' or
                        resp.headers.get('cf-cache-status', '').upper() == 'HIT')
            return resp, n

        keep = None if store is None else os.path.join(store, f'{granule_id}/{offset}/{length}.bin')
        content = resumed(what or f'{proxy}/{granule_id} bytes {offset}..{offset + length}', length, request, retries,
                          timeout_second, min_rate, min_rate_window, progress=progress, redact=_redact, check=check,
                          keep=keep, keep_gz=compress and keep is not None, gz=gz)
        return content, all(hits)

    @staticmethod
    def _cache_pieces(proxy, granule_id, pieces, min_rate, min_rate_window, minimum, session=None, retries=1,
                      timeout_second=0, what=None, plain=False, store=None, compress=False, coded=True):
        """The bytes of the pieces [(offset, length), ...] of a granule in order, by the multi-offset request of the
        NISAR cache proxy GET <proxy>/<granule_id>/<off1>_<len1>,.../ranges.bin, resumed (HTTP.resumed): a retry asks
        only for the bytes not read yet, the pieces from byte done of the answer (the cut piece from its next byte); a
        remainder of at least minimum bytes (MIN_MULTI_BLOCK, the proxy's minimum of a multi-offset request) as one
        multi-offset request, a smaller one as the single-block request of its first remaining piece
        (ASF._cache_answer), the next request asking for the rest. The first request is the pieces as given (the caller
        pads a small group up to the minimum). retries counts the attempts without a byte (HTTP.attempts); a failure a
        retry cannot change (HTTP.final) raises at once; every failed attempt is printed as HTTP.resumed prints it. From a
        location of plain files of these requests (plain=True, ASF.download(origin=...)) the first request asks
        'Accept-Encoding: gzip' (no Range; its body decoded as it arrives, HTTP.iter_body, the lengths checked on the
        decoded bytes, a Content-Length compared only for an uncoded answer), or 'Accept-Encoding: identity' with
        coded=False, and a retry asks the same path for the rest by 'Range: bytes=<done>-<total - 1>' with
        'Accept-Encoding: identity' (the location holds no file of another list of pieces).

        Parameters
        ----------
        proxy : str
            Base URL of the cache proxy (_NISAR_CACHE_PROXY).
        granule_id : str
            The granule ID the proxy knows.
        pieces : list of tuple
            (offset, length) of each piece, in the order of the answer.
        min_rate, min_rate_window
            As ASF._cache_range.
        minimum : int
            The smallest total of a multi-offset request the proxy accepts, in bytes.
        session : requests.Session or None
            Session that reuses its connection; None makes a new one.
        retries, timeout_second
            As ASF._cache_range. Default 1 and 0.
        what : str or None
            The name of the read in the messages; None: '<proxy>/<granule_id> pieces'.
        plain : bool
            proxy is a location of plain files of the proxy's requests (an origin): the rest of the answer by an HTTP
            Range of the same path. Default False.
        store : str or None
            A directory the answer is stored in as it is, under the path of the first request after the base URL,
            <store>/<granule_id>/<off1>_<len1>,.../ranges.bin (HTTP.resumed keep=): the path ASF.download(origin=...)
            asks. A stored file is the answer (nothing requested), a stored .tmp is continued; a retry through the proxy
            asks other paths, the file is still the whole answer under the first one. Default None: nothing stored.
        compress : bool
            With store: the answer is stored as the gzip file <key>.gz (HTTP.resumed keep_gz, ASF.upload compress), the
            reads as without compress. With plain and no store: every request asks the gzip file of the answer,
            <proxy>/<granule_id>/<off1>_<len1>,.../ranges.bin.gz, with no Range header and 'Accept-Encoding: identity',
            and its body is decoded as it arrives (HTTP.resumed gz=True: a retry asks the whole file again, the decoded
            bytes already kept skipped). Otherwise unused. Default False.
        coded : bool
            A plain origin's whole answer is asked as gzip (decoded as it arrives); False asks it uncoded, for data that
            is compressed already (NISAR) (ASF._cache_answer). Default True.

        Returns
        -------
        tuple
            (content, cache_hit): the bytes of the pieces in order, and whether every answer was a HIT of the proxy or the
            CDN (X-Cache or cf-cache-status; True when nothing was requested).

        Raises
        ------
        IOError
            The last failure, as ASF._cache_range; with compress, a gzip answer that does not decode to the pieces'
            total. With store: a stored file of another answer (HTTP.Kept), before any request.

        Examples
        --------
        >>> content, cache_hit = ASF._cache_pieces(_NISAR_CACHE_PROXY, granule_id, [(0, 524288), (1048576, 524288)], '100KB', 60, 1024 * 1024)
        >>> content, cache_hit = ASF._cache_pieces('https://nisar-cache-r2.insar.dev', granule_id, [(0, 524288), (1048576, 524288)], '100KB', 60, 1024 * 1024, plain=True, compress=True)
        """
        import os
        import requests
        from .HTTP import send, served, resumed, range_served

        total = sum(n for _, n in pieces)
        sess = session or _NetrcFreeSession()
        hits = []
        # the origin's gzip file of the answer (a store reads plain and keeps the gzip file)
        gz = compress and plain and store is None

        def request(done):
            if gz:
                # the whole gzip file at every attempt, uncoded by the server (HTTP.resumed decodes it)
                url = f"{proxy}/{granule_id}/{','.join(f'{o}_{n}' for o, n in pieces)}/ranges.bin.gz"
                resp = send(sess.get, url, headers={'Accept-Encoding': 'identity'}, stream=True, timeout=120)
                hits.append(resp.headers.get('X-Cache', '').upper() == 'HIT' or
                            resp.headers.get('cf-cache-status', '').upper() == 'HIT')
                return resp, total
            if plain:
                # the same path, from byte done of its answer: asked whole as gzip (decoded as it arrives, its decoded
                # length checked) unless coded=False, a Range of it uncoded
                url = f"{proxy}/{granule_id}/{','.join(f'{o}_{n}' for o, n in pieces)}/ranges.bin"
                headers = {'Accept-Encoding': 'gzip' if coded and not done else 'identity'}
                if done:
                    headers['Range'] = f'bytes={done}-{total - 1}'
                resp = send(sess.get, url, headers=headers, stream=True, timeout=120)
                try:
                    count = range_served(resp, done, total - 1, url) if done else served(resp, total)
                except BaseException:
                    resp.close()
                    raise
                hits.append(resp.headers.get('X-Cache', '').upper() == 'HIT' or
                            resp.headers.get('cf-cache-status', '').upper() == 'HIT')
                return resp, count
            # the pieces from byte done of the answer: the cut piece from its next byte
            rest, pos = [], 0
            for o, n in pieces:
                if pos + n > done:
                    skip = max(0, done - pos)
                    rest.append((o + skip, n - skip))
                pos += n
            need = total - done
            if done == 0 or need >= minimum:
                url = f"{proxy}/{granule_id}/{','.join(f'{o}_{n}' for o, n in rest)}/ranges.bin"
                # an uncoded answer carries its Content-Length (HTTP.resumed refuses a longer one)
                resp = send(sess.get, url, headers={'Accept-Encoding': 'identity'}, stream=True, timeout=120)
                count = served(resp, need)
            else:
                resp, count, _ = ASF._cache_answer(proxy, granule_id, rest[0][0], rest[0][1], sess, coded=coded)
            # Check both X-Cache (proxy) and cf-cache-status (CDN) headers
            hits.append(resp.headers.get('X-Cache', '').upper() == 'HIT' or
                        resp.headers.get('cf-cache-status', '').upper() == 'HIT')
            return resp, count

        key = f"{granule_id}/{','.join(f'{o}_{n}' for o, n in pieces)}/ranges.bin"
        keep = None if store is None else os.path.join(store, key)
        content = resumed(what or f'{proxy}/{granule_id} pieces', total, request, retries, timeout_second, min_rate,
                          min_rate_window, redact=_redact, keep=keep, keep_gz=compress and keep is not None, gz=gz)
        return content, all(hits)

    @staticmethod
    def _cache_runs(pieces):
        """The pieces [(offset, length), ...] of a multi-offset request in order, a piece that starts where the previous one
        ends joined to it: the same bytes in the same order, a shorter path (the NISAR cache proxy fetches each contiguous run
        by one Range).

        Examples
        --------
        >>> ASF._cache_runs([(0, 10), (10, 5), (20, 5)])
        [(0, 15), (20, 5)]
        """
        out = []
        for o, n in pieces:
            if out and out[-1][0] + out[-1][1] == o:
                out[-1] = (out[-1][0], out[-1][1] + n)
            else:
                out.append((o, n))
        return out

    @staticmethod
    def _cache_groups(granule_id, pieces, max_key, max_name, max_total=None, reserve=0, compress=False):
        """The pieces [(offset, length), ...] of a granule split in order into multi-offset requests
        <granule_id>/<offset>_<length>,.../ranges.bin: the path of each (after the base URL) at most max_key bytes and its list of
        pieces (a name of the path) at most max_name bytes, reserve bytes of both kept free (room for a later change of the
        path, such as the padding of a small request), and the total of each at most max_total bytes (None: no limit). A piece
        too long for a request of its own is a request of its own. compress=True keeps 3 more bytes of both free, for the
        '.gz' of the gzip file of each answer (<path>.gz within max_key; ASF.upload and ASF.download compress); compress=False
        (default) plans as without it.

        Examples
        --------
        >>> ASF._cache_groups('G', [(0, 10), (20, 10), (40, 10)], 25, 255)
        [[(0, 10), (20, 10)], [(40, 10)]]
        >>> ASF._cache_groups('G', [(0, 10), (20, 10), (40, 10)], 1024, 10)
        [[(0, 10), (20, 10)], [(40, 10)]]
        >>> ASF._cache_groups('G', [(0, 10), (20, 10), (40, 10)], 29, 255)
        [[(0, 10), (20, 10), (40, 10)]]
        >>> ASF._cache_groups('G', [(0, 10), (20, 10), (40, 10)], 29, 255, compress=True)
        [[(0, 10), (20, 10)], [(40, 10)]]
        """
        # the '.gz' of the gzip files: 3 bytes of the path and of the name
        extra = 3 if compress else 0
        room = min(max_key - len(f'{granule_id}//ranges.bin') - extra, max_name - extra) - reserve
        # chars: the list's characters, each piece with its comma, the last one's not counted
        groups, current, total, chars = [], [], 0, -1
        for o, n in pieces:
            text = len(f'{o}_{n},')
            if current and (chars + text > room or (max_total is not None and total + n > max_total)):
                groups.append(current)
                current, total, chars = [], 0, -1
            current.append((o, n))
            total += n
            chars += text
        if current:
            groups.append(current)
        return groups

    @staticmethod
    def _nisar_get_chunk_info(h5, pol, frequency='A'):
        """Query chunk byte offsets from HDF5 file.

        Parameters
        ----------
        h5 : h5py.File
            Open HDF5 file handle
        pol : str
            Polarization ('HH', 'HV', 'VH', 'VV')
        frequency : str
            Frequency band ('A' or 'B')

        Returns
        -------
        dict with keys:
            'chunks': list of {'offset', 'size', 'row', 'col', 'coord'}
            'min_offset', 'max_end': byte range span
            'shape', 'chunk_shape': array dimensions
            'dtype', 'compression', 'compression_opts', 'shuffle': HDF5 dataset properties
            'n_az', 'n_rg': number of chunks in each dimension
        """
        slc = h5[f'science/LSAR/RSLC/swaths/frequency{frequency}/{pol}']
        shape = slc.shape
        chunk_shape = slc.chunks

        n_az = (shape[0] + chunk_shape[0] - 1) // chunk_shape[0]
        n_rg = (shape[1] + chunk_shape[1] - 1) // chunk_shape[1]

        chunks = []
        for row in range(n_az):
            for col in range(n_rg):
                coord = (row * chunk_shape[0], col * chunk_shape[1])
                info = slc.id.get_chunk_info_by_coord(coord)
                chunks.append({
                    'offset': info.byte_offset,
                    'size': info.size,
                    'row': row,
                    'col': col,
                    'coord': coord
                })

        min_offset = min(c['offset'] for c in chunks)
        max_end = max(c['offset'] + c['size'] for c in chunks)

        return {
            'chunks': chunks,
            'min_offset': min_offset,
            'max_end': max_end,
            'shape': shape,
            'chunk_shape': chunk_shape,
            'dtype': slc.dtype,
            'compression': slc.compression,
            'compression_opts': slc.compression_opts,
            'shuffle': slc.shuffle,
            'n_az': n_az,
            'n_rg': n_rg
        }

    @staticmethod
    def _nisar_parse_granule_id(granule_id):
        """Parse NISAR granule ID to extract track, frame, and datetime.

        Format: NISAR_L1_PR_RSLC_006_172_A_008_2005_DHDH_A_20251204T024618_20251204T024653_X05007_N_F_J_001.h5
                ^product^     ^cycle^track^dir^frame^...^pols^..^start_time^     ^end_time^
        """
        parts = granule_id.replace('.h5', '').split('_')
        track = int(parts[5])
        frame = int(parts[7])
        datetime_str = parts[11]
        return track, frame, datetime_str

    @staticmethod
    def _nisar_merge_chunks_to_regions(chunks, gap_threshold=1024*1024, max_size=None):
        """Merge adjacent chunks into contiguous regions allowing small gaps.

        Parameters
        ----------
        chunks : list
            List of {'offset': int, 'size': int, ...} dicts, or (offset, size) tuples
        gap_threshold : int
            Maximum gap in bytes to merge (default 1MB)
        max_size : int or None
            The longest region in bytes: a region is closed before a chunk that would make it longer than max_size
            (from its first byte to the chunk's end), and a single chunk longer than max_size is a region of its own.
            None: no limit.

        Returns
        -------
        list of (region_start, region_size, chunk_list)
            chunk_list contains the original chunks in this region

        Examples
        --------
        >>> ASF._nisar_merge_chunks_to_regions([(0, 40), (40, 40), (80, 40)], gap_threshold=0, max_size=100)
        """
        if not chunks:
            return []

        # Normalize to list of dicts
        if isinstance(chunks[0], tuple):
            chunks = [{'offset': off, 'size': sz} for off, sz in chunks]

        # Sort by offset
        sorted_chunks = sorted(chunks, key=lambda c: c['offset'])

        regions = []
        region_start = sorted_chunks[0]['offset']
        region_end = sorted_chunks[0]['offset'] + sorted_chunks[0]['size']
        region_chunks = [sorted_chunks[0]]

        for chunk in sorted_chunks[1:]:
            if chunk['offset'] <= region_end + gap_threshold and \
                    (max_size is None or chunk['offset'] + chunk['size'] - region_start <= max_size):
                # Extend current region
                region_end = max(region_end, chunk['offset'] + chunk['size'])
                region_chunks.append(chunk)
            else:
                # Save current region and start new one
                regions.append((region_start, region_end - region_start, region_chunks))
                region_start = chunk['offset']
                region_end = chunk['offset'] + chunk['size']
                region_chunks = [chunk]

        regions.append((region_start, region_end - region_start, region_chunks))
        return regions

    @staticmethod
    def _nisar_check_bbox(bbox, mission='NISAR'):
        """Validate a NISAR crop bbox (west, south, east, north) in WGS84 degrees before any download, and return it in
        its canonical frame.

        The bbox is taken in any spelling across 180 degrees (-180..180, 0..360, a west edge below -180, or wrapped with
        west > east) and normalized first (utils_grid.normalize_bbox, which refuses a pole inside and a width above
        180 degrees). Each side must be at least _NISAR_MIN_CROP_KM long on the WGS84 ellipsoid: the south and north
        sides along their parallels over the bbox's width, the west and east sides along the meridian. The bbox is never
        enlarged.

        Parameters
        ----------
        bbox : tuple
            (west, south, east, north) in WGS84 degrees, in any spelling across 180 degrees.
        mission : str
            The mission name of the message; the check is the same for every mission.

        Returns
        -------
        tuple of float
            The bbox in its canonical frame (normalize_bbox): -180..180, or 0..360 when it crosses 180.

        Raises
        ------
        ValueError
            For a malformed bbox, or a side shorter than the minimum.

        Examples
        --------
        >>> ASF._nisar_check_bbox((179.8, -17.0, -179.8, -16.6))
        (179.8, -17.0, 180.2, -16.6)
        """
        import numpy as np
        from pyproj import Geod
        from .utils_grid import normalize_bbox

        if len(bbox) != 4:
            raise ValueError("bbox must be (west, south, east, north) in WGS84 coordinates")
        # any spelling across 180 degrees into its canonical frame: east - west is the width
        west, south, east, north = normalize_bbox(bbox)

        geod = Geod(ellps='WGS84')

        def parallel_km(lat):
            """Arc of the parallel at lat over the bbox longitudes."""
            phi = np.radians(lat)
            return geod.a * np.cos(phi) / np.sqrt(1 - geod.es * np.sin(phi) ** 2) * np.radians(east - west) / 1000

        sides = {'south': parallel_km(south), 'north': parallel_km(north),
                 'west and east': geod.inv(west, south, west, north)[2] / 1000}
        # compared at 1 mm
        short = [k for k, v in sides.items() if round(v * 1e6) < _NISAR_MIN_CROP_KM * 10**6]
        if short:
            sizes = ', '.join(f'{k} {v:.3f} km' for k, v in sides.items())
            raise ValueError(
                f"{mission} bbox {tuple(float(v) for v in bbox)} is too small to crop (too short: {', '.join(short)}). "
                f"The minimum is {_NISAR_MIN_CROP_KM} km per side on the ground; the requested sides are {sizes}. "
                f"Smaller crops cannot be processed accurately, and the bbox is not enlarged automatically. "
                f"Pass a bbox of at least {_NISAR_MIN_CROP_KM} x {_NISAR_MIN_CROP_KM} km here; a smaller "
                f"processing bbox can still be passed to the preprocessor, which can use the whole downloaded "
                f"area for alignment. Nothing was downloaded.")
        return west, south, east, north

    @staticmethod
    def _nisar_bbox_to_pixel_indices(h5, bbox, chunk_info_a, chunk_info_b=None):
        """Convert WGS84 bbox to pixel indices using geolocationGrid.

        The geolocation grid gives longitude and latitude on a regular (zeroDopplerTime, slantRange) node grid
        for every height layer (such as -500 to 9000 m). A lon/lat box is curved in radar coordinates, so
        its outline is sampled at a quarter of the smallest node spacing and mapped to fractional nodes on
        every layer, by inverting the bilinear interpolation of the grid (Newton
        iterations, extrapolated from the edge cells beyond the grid), then to swath lines and range bins. The
        window is the extreme extent over all layers, so it covers the bbox at any terrain height within the
        layers. No margin is added: the window ends at the pixels nearest to the extreme outline points. The
        callers round the window out to the file's chunk grid.

        The bbox is taken in any spelling across 180 degrees and normalized first (utils_grid.normalize_bbox), and the
        grid's longitudes (stored in -180..180) are moved into the bbox's frame, within 180 degrees of its centre
        (utils_grid.unwrap_lon), so a scene across 180 is continuous over it.

        Parameters
        ----------
        h5 : h5py.File
            Open HDF5 file with geolocationGrid
        bbox : tuple
            (west, south, east, north) in WGS84 degrees, in any spelling across 180 degrees
        chunk_info_a : dict or None
            Chunk info for frequencyA (has shape), None when only frequencyB is requested
        chunk_info_b : dict, optional
            Chunk info for frequencyB

        Returns
        -------
        dict with keys:
            'az_start', 'az_end': azimuth pixel range
            'rg_start_a', 'rg_end_a': range pixel range for freqA (if provided)
            'rg_start_b', 'rg_end_b': range pixel range for freqB (if provided)

        Raises
        ------
        ValueError
            "does not intersect scene" when the bbox misses the swath of a requested band (only the grid nodes
            inside the swath count) or a window would be empty.
        """
        import numpy as np
        from .utils_grid import normalize_bbox, unwrap_lon

        def interp(x, xp, fp):
            """Linear interpolation over increasing xp, extrapolated linearly beyond both ends."""
            y = np.interp(x, xp, fp)
            lo, hi = x < xp[0], x > xp[-1]
            y[lo] = fp[0] + (x[lo] - xp[0]) * (fp[1] - fp[0]) / (xp[1] - xp[0])
            y[hi] = fp[-1] + (x[hi] - xp[-1]) * (fp[-1] - fp[-2]) / (xp[-1] - xp[-2])
            return y

        def window(pixels, n):
            """Pixels nearest to the extreme fractional positions, clamped to [0, n)."""
            return max(0, int(np.floor(pixels.min() + 0.5))), min(n, int(np.floor(pixels.max() + 0.5)) + 1)

        # Bbox format: (west, south, east, north) = (lon_min, lat_min, lon_max, lat_max), in its canonical frame
        bbox = normalize_bbox(bbox)
        west, south, east, north = bbox
        geo = h5['science/LSAR/RSLC/metadata/geolocationGrid']

        # All height layers, (n_height, n_az_geo, n_rg_geo)
        # NISAR EPSG 4326 convention: coordinateX = longitude, coordinateY = latitude; the longitudes (-180..180) within
        # 180 degrees of the bbox centre, continuous over 180 for a scene across it
        lon = geo['coordinateX'][:]
        lon = unwrap_lon(lon, 0.5 * (west + east)).astype(lon.dtype, copy=False)
        lat = geo['coordinateY'][:]
        n_layers, n_az_geo, n_rg_geo = lon.shape

        # The part of the bbox beyond the grid's own lon/lat extent is outside the scene
        w, e = max(west, lon.min()), min(east, lon.max())
        s, n = max(south, lat.min()), min(north, lat.max())
        if w >= e or s >= n:
            raise ValueError(f"Bbox {bbox} does not intersect scene")

        # Outline of the (clipped) bbox, sampled at a quarter of the smallest node spacing in degrees
        step = 0.25 * min(np.hypot(np.diff(lon, axis=axis), np.diff(lat, axis=axis)).min() for axis in (1, 2))
        xs = np.linspace(w, e, int(np.ceil((e - w) / step)) + 1)
        ys = np.linspace(s, n, int(np.ceil((n - s) / step)) + 1)
        px = np.concatenate([xs, np.full(ys.size, e), xs, np.full(ys.size, w)])
        py = np.concatenate([np.full(xs.size, s), ys, np.full(xs.size, n), ys])

        # Fractional nodes (u along azimuth, v along range) of the outline on every layer, (n_height, n_points).
        # Start: the affine map through each layer's first node and the two grid axes.
        k = np.arange(n_layers)[:, None]
        ox, oy = lon[:, 0, 0][:, None], lat[:, 0, 0][:, None]
        ux, uy = (lon[:, -1, 0][:, None] - ox) / (n_az_geo - 1), (lat[:, -1, 0][:, None] - oy) / (n_az_geo - 1)
        vx, vy = (lon[:, 0, -1][:, None] - ox) / (n_rg_geo - 1), (lat[:, 0, -1][:, None] - oy) / (n_rg_geo - 1)
        det = ux * vy - uy * vx
        u = ((px - ox) * vy - (py - oy) * vx) / det
        v = ((py - oy) * ux - (px - ox) * uy) / det

        def bilinear(g, i, j, a, b):
            """Value and its derivatives along u and v of grid g in cells (i, j) at cell fractions (a, b)."""
            g00, g10, g01, g11 = g[k, i, j], g[k, i + 1, j], g[k, i, j + 1], g[k, i + 1, j + 1]
            c = g11 - g10 - g01 + g00
            return g00 + a * (g10 - g00) + b * (g01 - g00) + a * b * c, (g10 - g00) + b * c, (g01 - g00) + a * c

        for _ in range(50):
            i = np.clip(np.floor(u).astype(np.int64), 0, n_az_geo - 2)
            j = np.clip(np.floor(v).astype(np.int64), 0, n_rg_geo - 2)
            fx, xu, xv = bilinear(lon, i, j, u - i, v - j)
            fy, yu, yv = bilinear(lat, i, j, u - i, v - j)
            det = xu * yv - xv * yu
            du = ((px - fx) * yv - (py - fy) * xv) / det
            dv = ((py - fy) * xu - (px - fx) * yu) / det
            u, v = u + du, v + dv
            if max(np.abs(du).max(), np.abs(dv).max()) < 1e-6:
                break
        else:
            raise ValueError(f"Bbox {bbox}: the geolocation grid inversion did not converge")

        # Fractional nodes -> zeroDopplerTime / slantRange -> fractional swath lines and range bins
        swaths = h5['science/LSAR/RSLC/swaths']
        full_az_time = swaths['zeroDopplerTime'][:]
        az_time = interp(u.ravel(), np.arange(n_az_geo), geo['zeroDopplerTime'][:])
        slant_range = interp(v.ravel(), np.arange(n_rg_geo), geo['slantRange'][:])
        lines = interp(az_time, full_az_time, np.arange(full_az_time.size))
        az_start, az_end = window(lines, (chunk_info_a or chunk_info_b)['shape'][0])

        # The grid reaches beyond the swath (such as 5 nodes in time and range), so only its nodes inside the
        # swath count: their lines and each band's bins
        node_lines = interp(geo['zeroDopplerTime'][:], full_az_time, np.arange(full_az_time.size))
        in_bbox = (lon >= west) & (lon <= east) & (lat >= south) & (lat <= north)

        def in_swath(lines, bins, n_bins):
            """Fractional lines and bins inside the swath of a band with n_bins range bins."""
            return (lines > -0.5) & (lines < full_az_time.size - 0.5) & (bins > -0.5) & (bins < n_bins - 0.5)

        # Every requested band must intersect the bbox: an outline point inside the band's swath on some layer, or
        # a node inside the band's swath within the bbox (a bbox containing the whole scene); its window is not empty
        result = {'az_start': az_start, 'az_end': az_end}
        missed = []
        for band, chunk_info in (('A', chunk_info_a), ('B', chunk_info_b)):
            if not chunk_info:
                continue
            full_slant_range = swaths[f'frequency{band}/slantRange'][:]
            bins = interp(slant_range, full_slant_range, np.arange(full_slant_range.size))
            node_bins = interp(geo['slantRange'][:], full_slant_range, np.arange(full_slant_range.size))
            hit = (in_swath(lines, bins, full_slant_range.size).any() or
                   (in_bbox & in_swath(node_lines[:, None], node_bins[None, :], full_slant_range.size)).any())
            rg_start, rg_end = window(bins, chunk_info['shape'][1])
            if not hit or az_start >= az_end or rg_start >= rg_end:
                missed.append(band)
            result[f'rg_start_{band.lower()}'], result[f'rg_end_{band.lower()}'] = rg_start, rg_end
        if missed:
            requested = [band for band, ci in (('A', chunk_info_a), ('B', chunk_info_b)) if ci]
            raise ValueError(f"Bbox {bbox} does not intersect scene" +
                             ('' if missed == requested else f" in frequency{missed[0]}"))

        return result

    @staticmethod
    def _nisar_filter_chunks_by_pixel_range(chunk_info, az_start, az_end, rg_start, rg_end):
        """Filter chunks to only those overlapping the given pixel range.

        Parameters
        ----------
        chunk_info : dict
            Output from _nisar_get_chunk_info()
        az_start, az_end : int
            Azimuth pixel range (start inclusive, end exclusive)
        rg_start, rg_end : int
            Range pixel range (start inclusive, end exclusive)

        Returns
        -------
        list of chunk dicts that overlap the pixel range
        """
        chunk_shape = chunk_info['chunk_shape']
        filtered = []

        for chunk in chunk_info['chunks']:
            # Chunk covers pixels [row*chunk_az, (row+1)*chunk_az) in azimuth
            chunk_az_start = chunk['row'] * chunk_shape[0]
            chunk_az_end = (chunk['row'] + 1) * chunk_shape[0]
            chunk_rg_start = chunk['col'] * chunk_shape[1]
            chunk_rg_end = (chunk['col'] + 1) * chunk_shape[1]

            # Check overlap
            if (chunk_az_end > az_start and chunk_az_start < az_end and
                chunk_rg_end > rg_start and chunk_rg_start < rg_end):
                filtered.append(chunk)

        return filtered

    @staticmethod
    def _nisar_crop_times(metadata, az_start, az_end):
        """identification/zeroDopplerStartTime and zeroDopplerEndTime of a crop of the swath lines [az_start, az_end).

        They are the times of the crop's first and last lines: swaths/zeroDopplerTime on the epoch of its units
        ("seconds since 2025-12-24T00:00:00"), in the source's format (2025-12-24T01:13:36.042105263). Only a
        moved side is returned: a crop that starts at line 0 or ends at the frame's last line keeps the source's
        string there, byte for byte.

        Returns
        -------
        dict
            {dataset path: numpy.bytes_} of the times to replace (empty without a moved side); numpy.bytes_ as
            read from the source, so the dataset stays a fixed-length string.
        """
        import numpy as np
        from datetime import datetime, timedelta

        zdt = metadata['science/LSAR/RSLC/swaths/zeroDopplerTime']
        times = zdt['data']
        az_end = min(az_end, len(times)) if az_end else len(times)
        sides = {'zeroDopplerStartTime': az_start if az_start > 0 else None,
                 'zeroDopplerEndTime': az_end - 1 if az_end < len(times) else None}
        sides = {f'science/LSAR/identification/{k}': v for k, v in sides.items() if v is not None}
        sides = {k: v for k, v in sides.items() if k in metadata}
        if not sides:
            return {}
        units = zdt['attrs'].get('units', b'')
        units = units.decode() if isinstance(units, bytes) else str(units)
        if 'since' not in units:
            print(f"WARNING: swaths/zeroDopplerTime has no 'seconds since <UTC epoch>' units ({units!r}), so the "
                  f"crop keeps the frame's identification/zeroDopplerStartTime and zeroDopplerEndTime instead of "
                  f"its own first and last line times.")
            return {}
        epoch = datetime.fromisoformat(units.split('since', 1)[1].strip().replace(' ', 'T')[:19])
        out = {}
        for path, line in sides.items():
            old = metadata[path]['data']
            old = old.decode() if isinstance(old, bytes) else str(old)
            digits = len(old.split('.', 1)[1]) if '.' in old else 0
            ns = int(round(float(times[line]) * 1e9))
            text = (epoch + timedelta(seconds=ns // 10**9)).strftime('%Y-%m-%dT%H:%M:%S')
            if digits:
                text += '.' + f'{ns % 10**9:09d}'[:digits]
            out[path] = np.bytes_(text.encode())
        return out

    @staticmethod
    def _nisar_each(granules, download):
        """
        Download the NISAR granules of a call one after another: every one is tried, whatever happened to the others.

        A granule that fails prints 'WARNING: <granule> is not stored: <error>.' and the next one is downloaded. After
        the last one a RuntimeError names every granule that failed and its error; the files of the others are stored,
        so the same call then downloads only the missing ones. The error of a call for one granule is raised as it is.

        Parameters
        ----------
        granules : list of str
            The granule IDs.
        download : callable
            download(granule) stores the files of one granule and returns their names (list of str).

        Returns
        -------
        list of str
            The names of the stored files, in the order of the granules.

        Examples
        --------
        >>> ASF._nisar_each(['A', 'B'], lambda granule: [f'{granule}_HH.h5'])
        ['A_HH.h5', 'B_HH.h5']
        """
        if len(granules) == 1:
            return list(download(granules[0]))
        files, failed = [], []
        for granule in granules:
            try:
                files.extend(download(granule))
            except Exception as e:
                # only the text is kept: the exception holds the frames of the download with their buffers
                failed.append(f'{granule}: {_redact(str(e)) or type(e).__name__}')
                print(f'WARNING: {granule} is not stored: {failed[-1][len(granule) + 2:]}.')
        if failed:
            raise RuntimeError(f'ERROR: {len(failed)} of {len(granules)} NISAR granules are not stored. {"; ".join(failed)}. '
                               f'The others are stored: the same call downloads only the missing ones.')
        return files

    def _download_nisar(self, basedir, granules, polarizations, frequency, bbox, session,
                         n_jobs, joblib_backend, skip_exist, retries, timeout_second, min_rate, min_rate_window, debug,
                         origin=None, store=None, compress=False):
        """Internal: Download NISAR RSLC granules with per-polarization output.

        With an account (the direct route) each granule is read through HTTP Range requests, the first following the
        login redirect on the login session and the next ones going to its signed URL over kept connections
        (utils_nisar.direct_reader):
        1. Its size (HEAD) and its metadata, read by h5py through _NisarRemoteFile wherever the granule stores it (no
           128 MB limit): a 64 MiB head (_NISAR_HEAD_BYTES), 16 MiB pages (_NISAR_PAGE_BYTES) on demand for the rest
           of the structure (the chunk byte offsets, the geolocation grid), and the values of the copied metadata
           datasets in one batch of ranges, merged into regions of at most _NISAR_BLOCK_BYTES (gaps up to 16 MiB read
           through), one Range request each, sent side by side in the threads of n_jobs. The copy omits metadata/RFI
           (see _read_nisar_metadata_direct). The metadata progress bar counts the bytes fetched.
        2. Its data in blocks of at most _NISAR_BLOCK_BYTES (64 MiB): the chunks (all of them, or those the bbox
           reaches) merged into chunk-aligned regions (ASF._nisar_merge_chunks_to_regions, gaps up to 2 MiB read
           through), one Range request each, sent side by side in the threads of n_jobs (utils_nisar.in_order). The
           blocks are written to the output in their order (ASF._nisar_stream_writer), the bytes of each released
           after it, at most 2 * n_jobs of them read or being read and not yet written.
        Every network operation of a granule is a read retried on its own (the session does not raise:
        _ASFSession.auth_with_creds falls back to basic auth), so there is no granule-level retry, which would only
        repeat a read that has used its attempts. A byte range (the metadata regions, the data blocks) is resumed
        (ASF._byte_range, HTTP.resumed): a retry asks only for the bytes the range does not have yet. A read that fails after its attempts raises through
        _nisar_stream_writer, which removes its .tmp file. Without an account, with an origin, or with a store
        (ASF.upload), the cache route is used (_download_nisar_via_cache).

        Output naming: NSR_{track}_{frame}_{datetime}_{pol}.h5
        (same naming for all frequency modes - check datasets to see what's included)

        Parameters
        ----------
        granules : list
            List of NISAR granule IDs.
        polarizations : list or None
            If None, download all available polarizations.
            If list, download only specified polarizations.
            A polarization that no requested frequency of a granule holds is dropped with a WARNING; ValueError when
            none is left (_nisar_band_pols).
        frequency : str
            'A' for frequencyA (20 MHz, high resolution).
            'B' for frequencyB (5 MHz, 4x less data, for quick look).
        basedir : str
            Output directory; the files of each granule go into its subfolder track_frame under it.
        bbox : tuple or None
            Bounding box (west, south, east, north) in WGS84. With it only the byte ranges of the chunks overlapping
            the box are downloaded, and the file is cropped to the radar extent of the box (crop_info); None downloads
            the full frame.
        session : asf_search.ASFSession or requests.Session
            Not used by the NISAR download: each granule opens its own session with the ASF login (_get_asf_session).
            Kept for the signature shared with the Sentinel-1 download.
        n_jobs : int or None
            The number of threads of this process that send the metadata requests and download the blocks (and, on the
            cache-proxy path, the small chunks), at most two per CPU (HTTP.download_jobs; negative values follow joblib:
            -1 all CPUs); 1 or debug sends them one after another. The granules are downloaded one after another whatever
            the value. None uses 8 for every mission, capped at two per CPU.
        joblib_backend : str
            Not read by the NISAR download, which downloads in threads of this process (or sequentially for n_jobs 1 or
            debug) and starts no joblib pool. Kept for the signature shared with the
            Sentinel-1 download.
        skip_exist : bool
            True skips the polarization files that exist (ASF._nisar_exists), and a granule whose files all exist is
            not downloaded; False downloads them again.
        retries : int
            Attempts without a byte of each read of a granule (the HEAD of its size, its metadata, each block of
            data), the first one included; 0 makes one attempt, as 1 does (HTTP.attempts): an attempt of a byte range
            that brought bytes before it failed is not counted, and the next one asks for the rest of the range. A
            failure that a retry cannot change (HTTP.final), a format error (ValueError) and an empty file
            (EmptyFileError) are not retried. Every failed attempt is printed; the progress bar counts every byte as
            it arrives, once (the kept bytes are not read again).
        timeout_second : float
            Seconds waited between the attempts of one read, not after the last one.
        min_rate : str or float
            Bytes per second each byte-range request of a granule (the metadata read and the data ranges) must keep,
            a size string such as '100KB' or a number, averaged over min_rate_window seconds from its first byte, or
            the request is cut, its bytes kept, and the rest asked again (HTTP.resumed).
        min_rate_window : float
            Seconds over which the rate is averaged.
        debug : bool
            Print debug information of the granules; with True their requests are sent one after another.
        origin : str or None
            The base URL of ASF.download(origin=...): the cache route's requests read from it in place of the cache
            proxy (_download_nisar_via_cache), with or without an account; None: ASF with an account, else the cache
            proxy. Default None.
        store : str or None
            The folder of ASF.upload: the cache route is used whatever the account (_download_nisar_via_cache, its
            store mode), every answer stored under its request path, no product written. Default None.
        compress : bool
            The gzip files of the answers (ASF.download and ASF.upload compress), passed to _download_nisar_via_cache:
            with store each answer stored as <key>.gz, with origin every request asks <path>.gz; the request paths
            planned with 3 bytes kept free for '.gz'. Used with origin or store only (the cache route). Default False.
        """
        if n_jobs is None:
            n_jobs = _ASF_JOBS

        from .utils_files import h5open
        import contextlib
        import functools
        import fsspec
        import aiohttp
        import requests
        import numpy as np
        import pandas as pd
        from tqdm.auto import tqdm
        from datetime import datetime, timedelta
        import os
        import time
        import threading
        from .utils_files import EmptyFileError
        from .HTTP import final, attempts, send, download_jobs
        from .utils_nisar import direct_reader, in_order

        # Use cache proxy when no credentials provided, or its requests from an origin, or an upload (store)
        if self.username is None or origin is not None or store is not None:
            return self._download_nisar_via_cache(
                basedir, granules, polarizations, frequency, bbox,
                n_jobs, skip_exist, retries, timeout_second, min_rate, min_rate_window, debug, origin=origin,
                store=store, compress=compress
            )

        # Initialize tqdm lock for thread-safe progress bars
        tqdm.set_lock(threading.RLock())

        # Batch ASF search for all granules at once (instead of per-granule)
        # Show connecting status first, then search status
        granule_ids = [g.replace('.h5', '') for g in granules]
        print(f"Connecting to ASF...", end='\r', flush=True)
        search_results = asf_search.granule_search(granule_ids, retries=retries, timeout_second=timeout_second)
        print(f"Searching ASF for {len(granules)} granule(s)... done ({len(search_results)} found)")

        # Build URL lookup: granule_id -> url
        url_lookup = {}
        for result in search_results:
            props = result.geojson()['properties']
            # Match by granule name (without .h5)
            gid = props['fileID'].replace('.h5', '')
            url_lookup[gid] = props['url']

        # Verify all granules found
        missing = [g for g in granule_ids if g not in url_lookup]
        if missing:
            raise ValueError(f"Granules not found in ASF: {missing}")

        # Use shared helper for chunk info
        get_chunk_info = ASF._nisar_get_chunk_info

        def read(what, request):
            """The result of request() (the size of a granule, a request without a body) with the attempts of
            retries (HTTP.attempts): a format error (ValueError) or an empty file (EmptyFileError) raises at once, a
            failure that a retry cannot change (HTTP.final) at its first attempt; every failed attempt is printed. The
            printed and the raised text hold no URL query (_redacted). The byte ranges are resumed by ASF._byte_range
            itself (HTTP.resumed)."""
            n = attempts(retries)
            for k in range(1, n + 1):
                try:
                    return request()
                except (ValueError, EmptyFileError):
                    # format errors and empty files are permanent - don't retry
                    raise
                except Exception as e:
                    stop = final(e)
                    # the text of a failed request to the signed URL without its query (its signature): _redact
                    print(f"ERROR downloading {what} (attempt {k}/{n}){' (not retried)' if stop else ''}: "
                          f"{_redact(str(e))}")
                    if stop or k == n:
                        raise _redacted(e)
                    time.sleep(timeout_second)

        # Use shared helper for granule ID parsing
        parse_nisar_granule_id = ASF._nisar_parse_granule_id

        # the threads of the metadata requests and the data blocks (inline, one after another, for n_jobs 1 or debug)
        jobs = None if n_jobs == 1 or debug else download_jobs(n_jobs)

        def download_nisar_granule(granule_id, basedir, polarizations, skip_exist, debug, position=None):
            """Download single NISAR granule, split by polarization.

            position: tqdm position for parallel downloads (None for sequential)
            """

            # 1. Parse granule ID for output naming (fast, no network)
            track, frame, datetime_str = parse_nisar_granule_id(granule_id)

            # 2. Construct output paths to check existence early
            subdir = f"{track:03d}_{frame:03d}"
            out_dir = os.path.join(basedir, subdir)

            # 3. download() passes only granules with a missing file (skip_exist); the files that exist are not
            # downloaded again (below, once the metadata names the polarizations of the product)

            # 4. Get URL from pre-fetched lookup (batch search done at start)
            short_name = f"NSR_{track:03d}_{frame:03d}_{datetime_str}"
            granule_search_id = granule_id.replace('.h5', '')
            url = url_lookup[granule_search_id]

            if debug:
                print(f"NISAR URL: {url}")

            # 5. Setup auth and session for connection reuse
            # Use ASF session which handles OAuth for Earthdata Cloud
            auth_tuple = (self.username, self.password)
            http_session = self._get_asf_session()

            def size():
                # Get file size (HEAD request)
                head_resp = send(http_session.head, url, allow_redirects=True, timeout=(10, 30))
                file_size = head_resp.headers.get('Content-Length')
                if file_size is None:
                    # a broken answer, retried
                    raise IOError(f'{url}: no Content-Length in the answer')
                return int(file_size)

            file_size = read(f'{granule_id} size', size)

            # the metadata progress bar of the current stage: the bytes the metadata reads fetch (no fixed total)
            meta_bar = [None]

            def metadata_bar():
                """A progress bar of the metadata bytes fetched, current while it is open: its total grows by each
                region before it is read."""
                bar = tqdm(total=0, unit='B', unit_scale=True, desc=f"{short_name} metadata", leave=False,
                           dynamic_ncols=False, ncols=80, mininterval=0.3, smoothing=0,
                           disable=(position is not None))
                meta_bar[0] = bar if position is None else None
                return bar

            # the metadata reads and the data blocks over one signed URL (direct_reader)
            read_ranges, read_block = direct_reader(url, auth_tuple, http_session, min_rate, min_rate_window, retries,
                                                    timeout_second, granule_id, lambda: meta_bar[0], jobs)

            # the metadata through a file object over the granule: its 64 MiB head, then pages on demand
            with metadata_bar():
                remote = _NisarRemoteFile(read_ranges, size=file_size)

            if debug and position is None:
                print(f"  File size: {file_size/(1024**3):.2f} GB, metadata head: "
                      f"{remote.bytes_read/(1024**2):.0f} MiB")

            # Get available polarizations from the granule's metadata
            with metadata_bar(), h5open(remote) as h5_meta:
                swaths_path = 'science/LSAR/RSLC/swaths'
                if swaths_path not in h5_meta:
                    raise ValueError(
                        f"Unsupported NISAR file format: '{swaths_path}' not found in {granule_id}. "
                        f"This may be an older simulated scene with incompatible structure."
                    )
                swaths_grp = h5_meta[swaths_path]

                # Check for frequencyA (required for current implementation)
                if 'frequencyA' not in swaths_grp:
                    available_keys = list(swaths_grp.keys())
                    raise ValueError(
                        f"Unsupported NISAR file format: 'frequencyA' not found in {granule_id}. "
                        f"Available keys in swaths: {available_keys}. "
                        f"This may be an older simulated scene with incompatible structure."
                    )

                swaths = swaths_grp['frequencyA']
                available_pols = [k for k in swaths.keys() if k in ['HH', 'HV', 'VH', 'VV']]

                if not available_pols:
                    raise ValueError(
                        f"No polarization data found in {granule_id}/frequencyA. "
                        f"Available keys: {list(swaths.keys())}. "
                        f"This may be an older simulated scene with incompatible structure."
                    )

                has_freq_b = 'frequencyB' in swaths_grp
                if has_freq_b:
                    freq_b_pols = [k for k in swaths_grp['frequencyB'].keys()
                                   if k in ['HH', 'HV', 'VH', 'VV']]
                else:
                    freq_b_pols = []

            # Determine which pols to download: those a requested frequency holds
            pols_to_download = ASF._nisar_band_pols(polarizations, {'A': available_pols, 'B': freq_b_pols}, frequency,
                                                    granule_id)
            # the files that exist are not downloaded again
            if skip_exist:
                pols_to_download = [p for p in pols_to_download if not ASF._nisar_exists(basedir, granule_id, p)]
                if not pols_to_download:
                    return []

            # Update frequency download flags based on actual availability
            # Normalize frequency to list for consistent checking
            freq_list = [frequency] if isinstance(frequency, str) else frequency
            download_freq_a = 'A' in freq_list
            download_freq_b = 'B' in freq_list and has_freq_b

            if debug and position is None:
                freq_str = '+'.join(f for f in freq_list if f == 'A' or (f == 'B' and has_freq_b))
                print(f"NISAR {track}_{frame}: downloading {pols_to_download} (frequency{freq_str})")

            # the chunk indexes and the geolocation grid through the same file object
            with metadata_bar(), h5open(remote) as h5_meta:
                # Get chunk info for pols we're actually downloading
                all_chunk_info = {}
                for pol in pols_to_download:
                    chunk_info_a = None
                    chunk_info_b = None
                    if download_freq_a:
                        chunk_info_a = get_chunk_info(h5_meta, pol, 'A')
                    if download_freq_b and pol in freq_b_pols:
                        chunk_info_b = get_chunk_info(h5_meta, pol, 'B')
                    all_chunk_info[pol] = (chunk_info_a, chunk_info_b)

                # Calculate bbox pixel indices if bbox provided (uses the granule's geolocationGrid)
                bbox_info = None
                if bbox is not None:
                    first_ci_a = next((ci_a for ci_a, _ in all_chunk_info.values() if ci_a), None)
                    first_ci_b = next((ci_b for _, ci_b in all_chunk_info.values() if ci_b), None)
                    if first_ci_a or first_ci_b:
                        bbox_info = ASF._nisar_bbox_to_pixel_indices(
                            h5_meta, bbox, first_ci_a, first_ci_b
                        )
                        if debug and position is None:
                            print(f"  Bbox {bbox} -> pixels az[{bbox_info['az_start']}:{bbox_info['az_end']}], "
                                  f"rg_a[{bbox_info.get('rg_start_a', 'N/A')}:{bbox_info.get('rg_end_a', 'N/A')}]")

            def blocks(chunk_info, freq):
                """The blocks read of one frequency: the chunks (those the bbox reaches with a bbox) merged into
                chunk-aligned regions of at most _NISAR_BLOCK_BYTES, gaps up to 2 MiB read through."""
                if bbox_info is not None:
                    chunks = ASF._nisar_filter_chunks_by_pixel_range(
                        chunk_info, bbox_info['az_start'], bbox_info['az_end'],
                        bbox_info[f'rg_start_{freq.lower()}'], bbox_info[f'rg_end_{freq.lower()}']
                    )
                else:
                    chunks = chunk_info['chunks']
                return ASF._nisar_merge_chunks_to_regions(chunks, 2 * 1024 * 1024, max_size=_NISAR_BLOCK_BYTES)

            # Calculate total SLC size: the bytes of the blocks read
            total_slc_size = 0
            for pol, (chunk_info_a, chunk_info_b) in all_chunk_info.items():
                for freq, chunk_info in (('A', chunk_info_a), ('B', chunk_info_b)):
                    if chunk_info:
                        total_slc_size += sum(r[1] for r in blocks(chunk_info, freq))

            # the rasters of the requested frequencies hold no stored bytes
            if total_slc_size == 0:
                raise ValueError(f"No SLC data stored for {pols_to_download} in {granule_id}")

            if debug and position is None:
                for pol, (chunk_info_a, chunk_info_b) in all_chunk_info.items():
                    if chunk_info_a:
                        total_data = sum(c['size'] for c in chunk_info_a['chunks'])
                        span_size = chunk_info_a['max_end'] - chunk_info_a['min_offset']
                        overhead = (span_size - total_data) / total_data * 100
                        print(f"    FreqA: {len(chunk_info_a['chunks'])} chunks, "
                              f"Data: {total_data/(1024**3):.2f} GB, "
                              f"Span: {span_size/(1024**3):.2f} GB ({overhead:.1f}% overhead)")
                    if chunk_info_b:
                        total_data_b = sum(c['size'] for c in chunk_info_b['chunks'])
                        span_size_b = chunk_info_b['max_end'] - chunk_info_b['min_offset']
                        overhead_b = (span_size_b - total_data_b) / total_data_b * 100
                        print(f"    FreqB: {len(chunk_info_b['chunks'])} chunks, "
                              f"Data: {total_data_b/(1024**3):.2f} GB, "
                              f"Span: {span_size_b/(1024**3):.2f} GB ({overhead_b:.1f}% overhead)")

            # Create progress bar for SLC download
            desc = f"{short_name}"
            with tqdm(total=total_slc_size, unit='B', unit_scale=True, desc=desc,
                      position=position, leave=True,
                      dynamic_ncols=False, ncols=80, mininterval=0.3, smoothing=0) as pbar:

                # Download and write each polarization
                downloaded_files = []
                os.makedirs(out_dir, exist_ok=True)

                for pol in pols_to_download:
                    out_name = f"NSR_{track:03d}_{frame:03d}_{datetime_str}_{pol}.h5"
                    out_path = os.path.join(out_dir, out_name)

                    chunk_info_a, chunk_info_b = all_chunk_info[pol]

                    if debug and position is None:
                        if chunk_info_a:
                            total_data = sum(c['size'] for c in chunk_info_a['chunks'])
                            span_size = chunk_info_a['max_end'] - chunk_info_a['min_offset']
                            overhead = (span_size - total_data) / total_data * 100
                            print(f"    FreqA: {len(chunk_info_a['chunks'])} chunks, "
                                  f"Data: {total_data/(1024**3):.2f} GB, "
                                  f"Span: {span_size/(1024**3):.2f} GB ({overhead:.1f}% overhead)")
                        if chunk_info_b:
                            total_data_b = sum(c['size'] for c in chunk_info_b['chunks'])
                            span_size_b = chunk_info_b['max_end'] - chunk_info_b['min_offset']
                            overhead_b = (span_size_b - total_data_b) / total_data_b * 100
                            print(f"    FreqB: {len(chunk_info_b['chunks'])} chunks, "
                                  f"Data: {total_data_b/(1024**3):.2f} GB, "
                                  f"Span: {span_size_b/(1024**3):.2f} GB ({overhead_b:.1f}% overhead)")

                    # the metadata of the polarization, read by the writer on its exit: the values of its datasets fetched
                    # in one batch of ranges, its masks cut to the written window
                    def read_metadata(window):
                        with metadata_bar():
                            return self._read_nisar_metadata_direct(pol, remote, window=window)

                    write_debug = debug and (position is None)
                    if write_debug:
                        n_chunks_total = sum(len(ci['chunks']) for ci in (chunk_info_a, chunk_info_b) if ci is not None)
                        print(f"    Writing {n_chunks_total} chunks...")

                    # frequencyA, then frequencyB: the blocks read side by side, each with its own attempts
                    # (direct_reader: ASF._byte_range), and written in their order (the output's chunk addresses follow
                    # the order of the writes)
                    regions = [region for freq, chunk_info in (('A', chunk_info_a), ('B', chunk_info_b))
                               if chunk_info is not None for region in blocks(chunk_info, freq)]
                    tasks = (functools.partial(read_block, start, start + length, pbar,
                                               f'downloading {granule_id} bytes {start}..{start + length}')
                             for start, length, _ in regions)
                    regions_read = iter(regions)
                    with self._nisar_stream_writer(out_path, pol, chunk_info_a, chunk_info_b, read_metadata,
                                                   bbox_info) as write, \
                            contextlib.closing(in_order(tasks, jobs)) as results:
                        for data in results:
                            start, _, chunks = next(regions_read)
                            write((c['offset'], data[c['offset'] - start:c['offset'] - start + c['size']])
                                  for c in chunks)
                            # the block's bytes are released before the next result is taken
                            del data

                    if write_debug:
                        print(f"    Done: {os.path.getsize(out_path) / (1024**3):.2f} GB written")

                    downloaded_files.append(out_name)

            return downloaded_files

        # Process granules one after another (n_jobs and debug do not change it): each read of a granule has its own
        # attempts, so a granule is not retried as a whole
        all_downloaded = ASF._nisar_each(granules, lambda granule: download_nisar_granule(granule, basedir, polarizations,
                                                                                          skip_exist, debug))

        if all_downloaded:
            return pd.DataFrame({'file': all_downloaded})
        return None

    def _download_nisar_via_cache(self, basedir, granules, polarizations, frequency, bbox,
                                   n_jobs, skip_exist, retries, timeout_second, min_rate, min_rate_window, debug,
                                   origin=None, store=None, compress=False):
        """Download NISAR via Cloudflare cache proxy (no credentials required).

        Uses cache proxy at nisar-cache-asf.insar.dev with two APIs:
        1. Single block: /GRANULE_ID/OFFSET/LENGTH.bin → single byte range (≤128MB)
        2. Multi-offset: /GRANULE_ID/off1_len1,off2_len2,.../ranges.bin → 25x25km blocks (8-96MB)

        When bbox is provided, downloads only the aligned blocks covering the bbox.
        For full downloads, also uses aligned blocks to maximize cache efficiency.

        The metadata of a granule is read by h5py through _NisarRemoteFile wherever the granule stores it (no 128 MB
        limit): a 64 MiB head (_NISAR_HEAD_BYTES) and 16 MiB pages (_NISAR_PAGE_BYTES) on demand for the structure,
        each by the single-block API, and the values of the copied metadata datasets in one batch: one multi-offset
        request, or as few as the proxy's limits allow (at most _NISAR_HEAD_BYTES per request; a total below 1 MiB, the
        proxy's minimum, is padded with bytes of the file around the ranges, which are discarded). Every request has the
        retries of the route. The copy omits metadata/RFI (see _read_nisar_metadata_direct).

        The pieces of a multi-offset request are the chunks of a block with the chunks that touch joined (the proxy
        fetches each contiguous run by one Range: the same bytes, a shorter path), and the path of every request after
        the base URL is at most _CACHE_KEY_BYTES (1,024 bytes, the object key limit of R2) and its list of pieces at most
        _CACHE_NAME_BYTES (255 bytes, the longest file name of APFS, ext4 and NTFS): a longer list of pieces is split into
        several requests, and a part below the proxy's minimum (1 MiB) is read piece by piece by the
        single-block request. An origin (ASF.download(origin=...)) holds these requests as plain files: it is read in
        place of the proxy, a retry asking the same path for the rest (plain, ASF._cache_range and ASF._cache_pieces).

        Parameters
        ----------
        basedir : str
            Directory of the per-polarization NISAR files, checked by skip_exist.
        granules : list
            List of NISAR granule IDs.
        polarizations : list or None
            If None, download all available polarizations. A polarization that no requested frequency of a granule holds
            is dropped with a WARNING; ValueError when none is left (_nisar_band_pols).
        frequency : str or None
            If None, download both frequencyA and frequencyB.
            If 'A', download only frequencyA. If 'B', download only frequencyB.
        bbox : tuple or None
            Bounding box (west, south, east, north) in WGS84.
            If provided, only download blocks covering this area.
        n_jobs : int or None
            Number of threads of this process that send the metadata requests of a granule and that download the blocks
            and the single chunks of a polarization, at most two per CPU this process may use (a larger number is capped,
            with a note). Negative values follow joblib: -1 all CPUs, -2 all but one, and so on; 0 raises ValueError. None
            uses 8 for every mission, capped at two per CPU. The blocks are written in their order as they are answered, at
            most 2 * n_jobs of them submitted and not yet written.
        skip_exist : bool
            Skip the polarizations whose files already exist in basedir.
        retries : int
            Attempts without a byte of each cache request (a metadata range, a block, a single chunk), the first one
            included: 0 makes one attempt. An attempt that brought bytes before it failed is not counted, and the next
            one asks only for the bytes not read yet (HTTP.resumed). A failure that a retry cannot change (such as
            HTTP 404) is raised at once.
        timeout_second : float
            Seconds to wait before the next attempt of a failed request: a pause between
            retries, not a request timeout.
        min_rate : str or float
            Minimum transfer rate in bytes per second, a size string such as '100KB' or a
            number. A transfer slower than it is cut, its bytes kept, and the rest asked again.
        min_rate_window : float
            Seconds over which min_rate is measured.
        debug : bool
            Print the progress and each failed attempt; the download then uses the sequential backend.
        origin : str or None
            The base URL of ASF.download(origin=...), read in place of _NISAR_CACHE_PROXY; None: the cache proxy.
            Default None.
        store : str or None
            The folder of ASF.upload: every request above is made as the download makes it (the same order, paths and
            reads of the metadata, the blocks and the single chunks, and the metadata values the product writer reads),
            and its answer stored as it is under its request path (ASF._cache_range and ASF._cache_pieces with store:
            <store>/<granule>/<offset>/<length>.bin and <store>/<granule>/<off>_<len>,.../ranges.bin, the paths
            ASF.download(origin=...) asks; a stored answer is not requested again, a stored .tmp is continued); no
            folder, file or existence check of a product (skip_exist ignored), the block answers dropped. Returns the
            files of the polarizations whose answers are stored, as the download names them. Default None.
        compress : bool
            The gzip files of the answers: every request path is planned with 3 bytes of the path and of each name kept
            free for '.gz' (ASF._cache_groups compress=True: each <path>.gz at most _CACHE_KEY_BYTES, each name at most
            _CACHE_NAME_BYTES), so the paths can differ from those of compress=False; with store each answer is stored
            as <key>.gz (read as without compress), from an origin every request asks <path>.gz, decoded as it arrives
            (ASF._cache_range and ASF._cache_pieces compress). Default False: the plain answers, the paths of today.
        """
        if n_jobs is None:
            n_jobs = _ASF_JOBS

        from .utils_files import h5open
        import contextlib
        import numpy as np
        import pandas as pd
        from tqdm.auto import tqdm
        import os
        from .utils_nisar import cache_reader, bbox_blocks, in_order, block_chunks, MIN_MULTI_BLOCK, MAX_MULTI_BLOCK

        # the proxy, or an origin of plain files of its requests (a retry asks the same path for the rest)
        proxy = origin or _NISAR_CACHE_PROXY
        plain = origin is not None

        # 25x25km aligned block constants (for cache efficiency)
        # 512 pixels × 4.46m = 2.28km azimuth, 512 pixels × 9.44m = 4.83km range
        ALIGNED_AZ_CHUNKS = 15  # 15 chunks azimuth (~34km, ~105MB blocks for FreqB)
        ALIGNED_RG_CHUNKS = 7   # FreqB has 13 rg chunks, use 7 to get 7+6=2 blocks

        # Use shared helpers
        parse_nisar_granule_id = ASF._nisar_parse_granule_id
        get_chunk_info = ASF._nisar_get_chunk_info

        # Note: get_chunk_info already returns dict with keys:
        # 'chunks', 'min_offset', 'max_end', 'shape', 'chunk_shape',
        # 'dtype', 'compression', 'compression_opts', 'shuffle', 'n_az', 'n_rg'

        def bbox_to_block_indices(h5, bbox, chunk_info_a, chunk_info_b=None):
            """Convert WGS84 bbox to chunk indices for bbox-optimized download.

            Uses shared _nisar_bbox_to_pixel_indices for pixel conversion,
            then calculates exact chunk indices (not aligned blocks) for minimal traffic.

            Returns dict with pixel indices + chunk indices for bbox area.
            """
            # Get pixel indices from shared helper
            result = ASF._nisar_bbox_to_pixel_indices(h5, bbox, chunk_info_a, chunk_info_b)

            # Calculate exact chunk indices for bbox (not aligned blocks); chunk_info_a is None for frequencyB only
            chunk_az = (chunk_info_a or chunk_info_b)['chunk_shape'][0]

            result['az_chunk_start'] = result['az_start'] // chunk_az
            result['az_chunk_end'] = (result['az_end'] + chunk_az - 1) // chunk_az
            if chunk_info_a:
                chunk_rg = chunk_info_a['chunk_shape'][1]
                result['rg_chunk_start_a'] = result['rg_start_a'] // chunk_rg
                result['rg_chunk_end_a'] = (result['rg_end_a'] + chunk_rg - 1) // chunk_rg

            # Handle frequencyB chunk indices if present
            if chunk_info_b and 'rg_start_b' in result:
                chunk_rg_b = chunk_info_b['chunk_shape'][1]
                result['rg_chunk_start_b'] = result['rg_start_b'] // chunk_rg_b
                result['rg_chunk_end_b'] = (result['rg_end_b'] + chunk_rg_b - 1) // chunk_rg_b

            return result

        def chunks_to_aligned_blocks(chunk_info, az_block_start=None, az_block_end=None,
                                      rg_block_start=None, rg_block_end=None):
            """Group chunks into aligned blocks for cache efficiency.

            Each aligned block covers ALIGNED_AZ_CHUNKS × ALIGNED_RG_CHUNKS HDF5 chunks.
            All clients requesting the same scene get identical block boundaries,
            ensuring consistent cache hits.

            Parameters
            ----------
            chunk_info : dict
                Output from get_chunk_info()
            az_block_start, az_block_end : int, optional
                Azimuth block indices to extract (0-indexed). If None, extract all.
            rg_block_start, rg_block_end : int, optional
                Range block indices to extract. If None, extract all.

            Returns
            -------
            list of dict
                Each dict: {'az_block': int, 'rg_block': int, 'chunks': list, 'total_size': int}
                where 'chunks' is list of (offset, size) tuples
            """
            if not chunk_info:
                return []

            n_az = chunk_info['n_az']
            n_rg = chunk_info['n_rg']
            chunks = chunk_info['chunks']

            # Build lookup: (row, col) -> chunk
            chunk_lookup = {(c['row'], c['col']): c for c in chunks}

            # Calculate number of aligned blocks
            n_az_blocks = (n_az + ALIGNED_AZ_CHUNKS - 1) // ALIGNED_AZ_CHUNKS
            n_rg_blocks = (n_rg + ALIGNED_RG_CHUNKS - 1) // ALIGNED_RG_CHUNKS

            # Apply block range filters
            if az_block_start is None:
                az_block_start = 0
            if az_block_end is None:
                az_block_end = n_az_blocks
            if rg_block_start is None:
                rg_block_start = 0
            if rg_block_end is None:
                rg_block_end = n_rg_blocks

            aligned_blocks = []

            for ab in range(az_block_start, min(az_block_end, n_az_blocks)):
                for rb in range(rg_block_start, min(rg_block_end, n_rg_blocks)):
                    # Chunk range for this aligned block
                    az_start = ab * ALIGNED_AZ_CHUNKS
                    az_end = min((ab + 1) * ALIGNED_AZ_CHUNKS, n_az)
                    rg_start = rb * ALIGNED_RG_CHUNKS
                    rg_end = min((rb + 1) * ALIGNED_RG_CHUNKS, n_rg)

                    # Collect chunks for this block
                    raw_chunks = []
                    for row in range(az_start, az_end):
                        for col in range(rg_start, rg_end):
                            if (row, col) in chunk_lookup:
                                c = chunk_lookup[(row, col)]
                                raw_chunks.append((c['offset'], c['size']))

                    if raw_chunks:
                        # Pass raw chunks directly - worker handles defragmentation
                        total_size = sum(size for _, size in raw_chunks)
                        aligned_blocks.append({
                            'az_block': ab,
                            'rg_block': rb,
                            'chunks': raw_chunks,  # Raw chunks - worker merges with 16MB gap
                            'total_size': total_size
                        })

            return aligned_blocks

        # Process granules (the bbox is validated by download())
        granule_ids = [g.replace('.h5', '') for g in granules]

        print(f"Downloading {len(granule_ids)} NISAR granule(s) via cache proxy (aligned blocks)...")

        # The metadata requests and the block downloads run in threads of this process (inline, one after another, for
        # n_jobs 1 or debug)
        import functools
        from .HTTP import download_jobs
        jobs = None if n_jobs == 1 or debug else download_jobs(n_jobs)

        def download_granule(gid):
            """The product files of one granule, stored one polarization after another; their names."""
            downloaded = []

            # 1. The metadata of this granule through a file object over it: its 64 MiB head, then pages on demand
            if debug:
                print(f"Fetching metadata for {gid}...")
            # the readers take the size of the file from a list, not from the file object, which holds them: a cycle would keep the
            # head and the connections of every granule in memory
            size = []
            read_ranges, read_block, read_single = cache_reader(proxy, gid, lambda: size[0], min_rate, min_rate_window,
                                                                retries, timeout_second, plain, store, compress, jobs)
            remote = _NisarRemoteFile(read_ranges)
            size.append(remote.size)
            if debug:
                print(f"  Metadata head: {remote.bytes_read/(1024**2):.1f}MB")

            with h5open(remote) as h5:
                swaths = h5['science/LSAR/RSLC/swaths']
                avail_pols = [k for k in swaths['frequencyA'].keys() if k in ['HH','HV','VH','VV']]
                has_freq_b = 'frequencyB' in swaths
                freq_b_pols = [k for k in swaths['frequencyB'].keys() if k in ['HH','HV','VH','VV']] if has_freq_b else []
                # the requested pols that a requested frequency holds
                pols = ASF._nisar_band_pols(polarizations, {'A': avail_pols, 'B': freq_b_pols}, frequency, gid)
                # the files that exist are not downloaded again (an upload checks no product)
                if skip_exist and store is None:
                    pols = [p for p in pols if not ASF._nisar_exists(basedir, gid, p)]
                # Normalize frequency to list for consistent checking
                freq_list = [frequency] if isinstance(frequency, str) else frequency
                dl_a = 'A' in freq_list
                dl_b = 'B' in freq_list and has_freq_b

                # Pre-collect chunk info for all pols while h5 is open
                all_chunk_info = {}
                for pol in pols:
                    ci_a, ci_b = None, None
                    if dl_a:
                        ci_a = get_chunk_info(h5, pol, 'A')
                    if dl_b and pol in freq_b_pols:
                        ci_b = get_chunk_info(h5, pol, 'B')
                    all_chunk_info[pol] = (ci_a, ci_b)

                # Calculate bbox chunk indices if bbox provided
                bbox_info = None
                if bbox is not None:
                    # Use first available chunk_info for bbox calculation
                    first_ci_a = next((ci_a for ci_a, _ in all_chunk_info.values() if ci_a), None)
                    first_ci_b = next((ci_b for _, ci_b in all_chunk_info.values() if ci_b), None)
                    if first_ci_a or first_ci_b:
                        bbox_info = bbox_to_block_indices(h5, bbox, first_ci_a, first_ci_b)
                        if debug:
                            print(f"  Bbox {bbox} -> chunks az[{bbox_info['az_chunk_start']}:{bbox_info['az_chunk_end']}], "
                                  f"rg_a[{bbox_info.get('rg_chunk_start_a', 'N/A')}:{bbox_info.get('rg_chunk_end_a', 'N/A')}]")

            track, frame, datetime_str = parse_nisar_granule_id(gid)
            subdir = f"{track:03d}_{frame:03d}"
            out_dir = os.path.join(basedir, subdir)
            if store is None:
                os.makedirs(out_dir, exist_ok=True)

            # Process one polarization at a time to limit memory usage
            for pol in pols:
                ci_a, ci_b = all_chunk_info[pol]
                blocks_to_download = []
                small_chunks_to_download = []

                # Use bbox-optimized blocks when bbox provided, otherwise aligned blocks
                if bbox_info:
                    # Bbox mode: download only exact chunks needed
                    az_start = bbox_info['az_chunk_start']
                    az_end = bbox_info['az_chunk_end']

                    if ci_a:
                        rg_start = bbox_info.get('rg_chunk_start_a', 0)
                        rg_end = bbox_info.get('rg_chunk_end_a', ci_a['n_rg'])
                        for block in bbox_blocks(ci_a, az_start, az_end, rg_start, rg_end):
                            if MIN_MULTI_BLOCK <= block['total_size'] <= MAX_MULTI_BLOCK:
                                blocks_to_download.append((ASF._cache_runs(block['chunks']), block['total_size'], block['chunks']))
                            else:
                                small_chunks_to_download.extend(block['chunks'])

                    if ci_b:
                        rg_start = bbox_info.get('rg_chunk_start_b', 0)
                        rg_end = bbox_info.get('rg_chunk_end_b', ci_b['n_rg'])
                        for block in bbox_blocks(ci_b, az_start, az_end, rg_start, rg_end):
                            if MIN_MULTI_BLOCK <= block['total_size'] <= MAX_MULTI_BLOCK:
                                blocks_to_download.append((ASF._cache_runs(block['chunks']), block['total_size'], block['chunks']))
                            else:
                                small_chunks_to_download.extend(block['chunks'])
                else:
                    # Full download: use cache-aligned blocks
                    if ci_a:
                        for block in chunks_to_aligned_blocks(ci_a):
                            if MIN_MULTI_BLOCK <= block['total_size'] <= MAX_MULTI_BLOCK:
                                blocks_to_download.append((ASF._cache_runs(block['chunks']), block['total_size'], block['chunks']))
                            else:
                                small_chunks_to_download.extend(block['chunks'])

                    if ci_b:
                        for block in chunks_to_aligned_blocks(ci_b):
                            if MIN_MULTI_BLOCK <= block['total_size'] <= MAX_MULTI_BLOCK:
                                blocks_to_download.append((ASF._cache_runs(block['chunks']), block['total_size'], block['chunks']))
                            else:
                                small_chunks_to_download.extend(block['chunks'])

                # Debug: show block stats for this pol
                if debug and blocks_to_download:
                    sizes_mb = [blk[1] / (1024**2) for blk in blocks_to_download]
                    mode = "bbox-optimized" if bbox_info else "aligned"
                    print(f"    {pol}: {len(blocks_to_download)} {mode} blocks, "
                          f"size: {min(sizes_mb):.1f}-{max(sizes_mb):.1f}MB (avg {sum(sizes_mb)/len(sizes_mb):.1f}MB)")

                total_size = sum(blk[1] for blk in blocks_to_download) + sum(c[1] for c in small_chunks_to_download)
                cache_hits = 0
                cache_misses = 0
                out_name = f"NSR_{track:03d}_{frame:03d}_{datetime_str}_{pol}.h5"
                out_path = os.path.join(out_dir, out_name)
                # The chunks are written to the output at its temporary name as the blocks arrive, and each block's bytes are
                # released after its chunks are written; the output is renamed to its final name when complete. An upload
                # (store) writes no product: the fetchers store the answers, the blocks are dropped here.
                if store is None:
                    writer = self._nisar_stream_writer(out_path, pol, ci_a, ci_b,
                                                       lambda window: self._read_nisar_metadata_direct(pol, remote,
                                                                                                       window=window),
                                                       bbox_info)
                else:
                    writer = contextlib.nullcontext()
                with tqdm(desc=f"NSR_{track:03d}_{frame:03d}_{datetime_str}_{pol}",
                          total=total_size, unit='B', unit_scale=True, unit_divisor=1024,
                          smoothing=0) as pbar, writer as write:

                    # Download blocks via multi-offset API: written in their order (the output's chunk addresses
                    # follow the order of the writes), each block's answers dropped before the next result is taken
                    if blocks_to_download:
                        blocks = iter(blocks_to_download)
                        tasks = (functools.partial(read_block, pieces)
                                 for pieces, _, _ in blocks_to_download)
                        with contextlib.closing(in_order(tasks, jobs)) as results:
                            for answers, cache_hit in results:
                                _, total_sz, chunks = next(blocks)
                                if cache_hit:
                                    cache_hits += 1
                                else:
                                    cache_misses += 1
                                pbar.update(total_sz)
                                pbar.set_postfix_str(f"H{cache_hits}M{cache_misses}")
                                if store is None:
                                    pairs = block_chunks(chunks, answers)
                                    write(pairs)
                                    del pairs
                                del answers

                    # Download small chunks via single-block API
                    if small_chunks_to_download:
                        tasks = (functools.partial(read_single, off, size)
                                 for off, size in small_chunks_to_download)
                        with contextlib.closing(in_order(tasks, jobs)) as results:
                            for off, size, data in results:
                                pbar.update(size)
                                if store is None:
                                    write([(off, data)])
                                del data

                    if store is not None:
                        # the metadata values, read as the product writer reads them on its exit (the same requests)
                        self._read_nisar_metadata_direct(pol, remote)
                downloaded.append(out_name)

            return downloaded

        all_downloaded = ASF._nisar_each(granule_ids, download_granule)
        if all_downloaded:
            return pd.DataFrame({'file': all_downloaded})
        return None

    @staticmethod
    def _line_window(bbox, orbit, image, sampling_rate, epsgs=None, doppler=None):
        """Internal: the line window of an ALOS-2 subswath or an ALOS-1 image over the transform's UTM grid of the bbox
        in the given zones: one attempt of ASF._crop_window, without its check of the zones of the stored lines.

        The grid is utils_grid.transform_region(bbox, epsgs) (the grid rectangles of the bbox plus 100 m, in lon/lat),
        mapped by utils_alos2_orbit.bbox_window with the image's Doppler centroid, and the window is rounded outward to
        multiples of _ALOS2_LINE_BLOCK lines (512), ending at the image's last line at most.

        Parameters
        ----------
        bbox : tuple
            (west, south, east, north) in WGS84 degrees, in any spelling across 180 degrees (normalized first,
            utils_grid.normalize_bbox).
        orbit : dict
            The LED orbit (utils_alos2_orbit.led_orbit).
        image : dict
            The image (utils_alos2_ceos.image_info).
        sampling_rate : float
            The range sampling rate in Hz (utils_alos2_orbit.led_sampling_rate).
        epsgs : set of int or None, optional
            The EPSG codes of the grid. None (default): the set of the UTM zone of the bbox centre (the first attempt
            of ASF._crop_window).
        doppler : tuple of float or None, optional
            (constant, slope, wavelength) of the image's Doppler centroid (utils_alos2_orbit.geo2rdr). None (default):
            zero Doppler (ALOS-2 L1.1).

        Returns
        -------
        tuple
            (window, epsgs): window (start, end), 0-based lines, end exclusive, or None when the bbox reaches the image
            at no height; epsgs the EPSG codes of the grid (the set given, or the new one of the bbox centre's zone).

        Examples
        --------
        >>> ASF._line_window((-72.27, -40.595, -72.03, -40.405), orbit, image, 32e6, doppler=(78.837, -1.009178e-4, 0.2360571))
        """
        from .utils_alos2_orbit import bbox_window
        from .utils_grid import get_utm_epsg, transform_region, normalize_bbox

        # the bbox in its canonical frame
        bbox = normalize_bbox(bbox)
        if epsgs is None:
            epsgs = {get_utm_epsg(0.5 * (bbox[1] + bbox[3]), 0.5 * (bbox[0] + bbox[2]))}
        window = bbox_window(orbit, image, sampling_rate, transform_region(tuple(bbox), epsgs), doppler=doppler)
        if window is None:
            return None, epsgs
        # rounded outward on the image's grid of _ALOS2_LINE_BLOCK lines
        return ((window[0] // _ALOS2_LINE_BLOCK) * _ALOS2_LINE_BLOCK,
                min(image['lines'], -(-window[1] // _ALOS2_LINE_BLOCK) * _ALOS2_LINE_BLOCK)), epsgs

    @staticmethod
    def _crop_window(bbox, orbit, image, sampling_rate, prefix, prefix_length, label, doppler=None):
        """Internal: the line window of an ALOS-2 subswath or an ALOS-1 image that a cropped download stores: the lines
        that the transform's UTM grid of the bbox reaches at any height from -500 to 9000 m.

        Each attempt's window is ASF._line_window: the grid utils_grid.transform_region(bbox, zones) (the grid
        rectangles of the bbox plus 100 m, in lon/lat), mapped by utils_alos2_orbit.bbox_window with the image's Doppler
        centroid, the window rounded outward to multiples of _ALOS2_LINE_BLOCK lines (512), ending at the image's last
        line at most. The zones: first the UTM zone of the bbox centre; the transform takes the zone of the centroid of
        the stored footprint, so the prefixes of the window's first and last lines are read (JAXA's lon/lat of their
        first, mid and last pixel; each line's prefix asked of `prefix` at most once in a call) and, when their span
        reaches another UTM zone or hemisphere, the window is computed again over the grids of all those zones (once).
        The bbox is taken in any spelling across 180 degrees and normalized first (utils_grid.normalize_bbox), and the
        prefix longitudes are moved within 180 degrees of its centre (utils_grid.unwrap_lon), so the lines of a scene
        across 180 span the zones on both sides of it (32760 and 32701 at 17 S), not the whole globe.

        Parameters
        ----------
        bbox : tuple
            (west, south, east, north) in WGS84 degrees, in any spelling across 180 degrees.
        orbit : dict
            The LED orbit (utils_alos2_orbit.led_orbit).
        image : dict
            The image (utils_alos2_ceos.image_info).
        sampling_rate : float
            The range sampling rate in Hz (utils_alos2_orbit.led_sampling_rate).
        prefix : callable
            prefix(line) returns the prefix bytes of the 0-based image line (one read); called at most once per line.
        prefix_length : int
            The length of the line prefix: utils_alos2_ceos.PREFIX (544) for ALOS-2, PREFIX_ALOS1 (412) for ALOS-1.
        label : str
            The mission and the ID, for the error message ('ALOS-2 <subswath ID>').
        doppler : tuple of float or None, optional
            (constant, slope, wavelength) of the image's Doppler centroid (utils_alos2_orbit.geo2rdr). None (default):
            zero Doppler (ALOS-2 L1.1).

        Returns
        -------
        tuple
            (window, zones): window (start, end), 0-based lines, end exclusive, or None when the bbox reaches the image
            at no height; zones the set of the EPSG codes of the grid.

        Raises
        ------
        RuntimeError
            The lines of the second window reach a zone outside its grid.

        Examples
        --------
        >>> ASF._crop_window((-72.9, -41.39, -72.5, -41.19), orbit, image, 32e6, prefix, 544, 'ALOS-2 <ID>')
        """
        import numpy as np
        from .utils_alos2_ceos import prefix_lonlat
        from .utils_grid import get_utm_epsg, normalize_bbox, unwrap_lon

        # the bbox in its canonical frame
        bbox = normalize_bbox(bbox)
        # the prefixes read in this call, by line: a line of both attempts' windows is read once
        prefixes = {}

        def span_zones(window):
            """The UTM EPSG codes of every zone and hemisphere between the minimum and maximum of JAXA's lon/lat of the
            first, mid and last pixel of the window's first and last lines (one prefix read each, none read again): the
            span of the stored footprint, which holds its centroid. The longitudes are taken within 180 degrees of the
            bbox centre, so a footprint across 180 spans the zones on both sides of it.

            Examples
            --------
            >>> span_zones((6144, 22016))
            """
            lon, lat = [], []
            for line in (window[0], window[1] - 1):
                if line not in prefixes:
                    prefixes[line] = prefix(line)
                line_lon, line_lat = prefix_lonlat(prefixes[line], prefix_length)
                lon.extend(line_lon)
                lat.extend(line_lat)
            # JAXA's longitudes (-180..180) in the bbox's frame, continuous over 180
            lon = unwrap_lon(np.asarray(lon, dtype=float), 0.5 * (bbox[0] + bbox[2]))
            # a longitude every 6 degrees from the west end, and the east end: one in every zone between
            lons = np.r_[np.arange(lon.min(), lon.max(), 6.0), lon.max()]
            return {get_utm_epsg(y, x) for y in (min(lat), max(lat)) for x in lons}

        # the transform's UTM grid of the bbox: first in the zone of the bbox centre, then (once) in every zone the stored
        # lines span (the first attempt's zone set is the new one of _line_window, extended in place)
        epsgs = None
        for attempt in (1, 2):
            window, epsgs = ASF._line_window(bbox, orbit, image, sampling_rate, epsgs, doppler)
            if window is None:
                break
            zones = span_zones(window)
            if zones <= epsgs:
                break
            if attempt == 2:
                raise RuntimeError(f"{label}: lines {window[0]}..{window[1]} reach UTM {sorted(zones - epsgs)} outside "
                                   f"the grid of {sorted(epsgs)}")
            epsgs |= zones
        return window, epsgs

    def _alos_zip(self, fileID, url, size, label, retries, timeout_second, min_rate, min_rate_window, debug, origin=None,
                  store=None, compress=False, tail=False):
        """Internal: the byte-range access to one product ZIP at ASF, shared by the ALOS-2 and the ALOS-1 downloads
        (ASF._download_alos2, ASF._download_alos1): the reads with their attempts, the ZIP directory and the offset of a
        member's data.

        With an account every read is a byte range of ASF._byte_range on one login session, the first request following
        the login redirect and the next ones going to its signed URL over one plain requests.Session of this reader
        (signed_session: one kept connection for all its reads, never the login session), closed when a read raises
        and when the reader is dropped (the read returned, with infos and data_offset, no longer referenced); without
        one, the mission's cache proxy
        (_ALOS2_CACHE_PROXY, _ALOS1_CACHE_PROXY or _S1RAW_CACHE_PROXY): every read is ASF._cache_range of the
        fileID on it, on one requests.Session (no Earthdata session, no signed URL). Given an origin, the same proxy
        route with the origin as its base URL, with or without an account. The ZIP directory is read through byte
        ranges (zipfile over _RangeReader).

        Parameters
        ----------
        fileID : str
            The product's fileID: the name of its reads in the messages, and the ID the cache proxy knows.
        url : str
            The catalog URL of the product's ZIP.
        size : int or None
            The ZIP's size in bytes. None: the size the server reports, with an account the Content-Range of the
            one-byte range 0-0, without one the proxy's X-Upstream-Range of the one-byte range <proxy>/<fileID>/0/1.bin
            (the catalog size can differ from it, ASF._download_alos1), with the attempts of retries; its one-byte body
            is read, so the connection goes back to the pool for the next reads, and the signed URL of its redirect (with
            an account) is kept for them. With tail=True: the catalog size, which only places the read of the ZIP end
            (below); None raises ValueError.
        label : str
            'ALOS-2', 'ALOS-1' or 'S1 RAW': the mission in the messages, and the cache proxy of the mission
            (_ALOS2_CACHE_PROXY, _ALOS1_CACHE_PROXY or _S1RAW_CACHE_PROXY).
        retries, timeout_second, min_rate, min_rate_window, debug
            As ASF._download_alos2.
        origin : str or None
            The base URL of ASF.download(origin=...) read in place of the cache proxy; None: as above. Default None.
        store : str or None
            A directory every answer of the reads is stored in as it is (ASF.upload): the proxy route (or the origin)
            whatever the account, each read ASF._cache_range with this store, under <store>/<fileID>/<offset>/<length>.bin,
            the path ASF.download(origin=...) asks; a stored answer is read from it, not requested again. Default None:
            nothing stored.
        compress : bool
            The gzip files of the answers (ASF._cache_range compress): with store every answer stored as <key>.gz, from
            an origin every read asks <path>.gz, decoded as it arrives. Used on the proxy route only (origin or store).
            Default False.
        tail : bool
            True: the first read of the product is the ZIP end, by the open-ended read from offset
            max(0, (size // 65536 - 1) * 65536), the last 64 to 128 KiB of the ZIP whatever the error of the catalog
            size up to 64 KiB (the ZIP directory lies inside it): on the proxy route ASF._cache_range of length -1 (the
            request and the key <fileID>/<offset>/-1.bin, which names no size), with an account ASF._byte_range with end
            None ('Range: bytes=<offset>-') on the login session, the signed URL of its redirect kept for the next reads.
            The ZIP's size is offset + the length of that answer, and its 64 KiB blocks are kept by the reader
            (_RangeReader blocks); no size request is made. For a catalog size that can differ from the served one
            (ALOS-1 L1.0) and for the ZIPs read with it from the start (Sentinel-1 RAW). False: the size as above (the
            ZIPs whose R2 caches exist, ALOS-1 L1.1 and ALOS-2, keep it, so their keys stay). Default False.

        Returns
        -------
        tuple
            (read, infos, data_offset): read(start, end, pbar=None) the bytes start..end (end exclusive) of the ZIP,
            resumed (ASF._cache_range or ASF._byte_range, HTTP.resumed): a failed attempt keeps the bytes it brought
            and the next one asks only for the rest of the range; retries counts the attempts without a byte
            (HTTP.attempts), a failure that a retry cannot change (HTTP.final) raises at its first attempt; every
            failed attempt is printed ('ERROR: downloading <fileID> bytes <start>..<end> attempt failed (...)'), pbar
            counts every byte once as it arrives, and the query of a URL in the text is removed (_redact: a signed
            URL's query is its signature), also in the error raised; infos the members (zipfile.ZipFile.infolist);
            data_offset(member) the offset of a member's data, after its local header (read through the reader's 64 KiB
            blocks); data_offset(member, length) (that offset, the member's first bytes as stored): the local header and
            the member's bytes after it read in ONE request from the header's offset, 64 KiB plus length bytes cut at the
            ZIP's end, the bytes after the header that it brought returned, at most the member's compressed size and at
            least length of them (a local header longer than 64 KiB: the rest read by a second request).

        Examples
        --------
        >>> read, infos, data_offset = ASF('user', 'pass')._alos_zip('ALPSRP131296360-L1.1', url, None, 'ALOS-1', 30, 3,
        ...                                                          '100KB', 60, False)
        >>> read, infos, data_offset = ASF()._alos_zip('ALPSRP055006360-L1.0', url, 470065141, 'ALOS-1', 30, 3, '100KB',
        ...                                            60, False, tail=True)
        """
        import os
        import time
        import weakref
        import zipfile
        from .HTTP import final, attempts, send
        from .utils_files import EmptyFileError

        def attempt(what, request):
            """request() (the size of the ZIP) with the attempts of retries; every failed one printed as
            'ERROR <what> ...'. The byte ranges are resumed by ASF._cache_range or ASF._byte_range itself."""
            n = attempts(retries)
            for k in range(1, n + 1):
                try:
                    return request()
                except (ValueError, EmptyFileError):
                    # format errors and empty files are permanent - don't retry
                    raise
                except Exception as e:
                    stop = final(e)
                    print(f"ERROR {what} (attempt {k}/{n}){' (not retried)' if stop else ''}: {_redact(str(e))}")
                    if stop or k == n:
                        raise _redacted(e)
                    time.sleep(timeout_second)

        if tail and size is None:
            raise ValueError(f'{label} product {fileID}: the read of the ZIP end (tail=True) needs the catalog size')
        signed = [None]
        # the mission's cache proxy (used without an account), or the origin in its place (with or without one)
        proxy = origin or (_S1RAW_CACHE_PROXY if label == 'S1 RAW' else
                           _ALOS1_CACHE_PROXY if label == 'ALOS-1' else _ALOS2_CACHE_PROXY)
        # an upload (store) always reads through the proxy route, whatever the account
        routed = self.username is None or origin is not None or store is not None
        if routed:
            # through the cache proxy: no Earthdata session, no signed URL
            if debug:
                print(f"{label} URL: {proxy}/{fileID}")
            session = _NetrcFreeSession()

            def fetch(start, end, pbar=None):
                # resumed: a retry asks only for the bytes of the range not read yet
                data, _ = ASF._cache_range(proxy, fileID, start, end - start, min_rate, min_rate_window, session,
                                           retries=retries, timeout_second=timeout_second,
                                           what=f'downloading {fileID} bytes {start}..{end}',
                                           progress=None if pbar is None else pbar.update,
                                           plain=origin is not None, store=store, compress=compress)
                return data
        else:
            if debug:
                print(f"{label} URL: {url}")
            session = self._get_asf_session()
            # the reader's one plain session of its signed-URL reads (one kept connection for all of them; never the
            # login session, which may carry the Earthdata auth), closed when a read raises and when the reader is
            # dropped (below)
            signed_session = _NetrcFreeSession()

            def signed_range(start, end, **kwargs):
                # the first request follows the login redirect, the next ones go to its signed URL over signed_session;
                # resumed: a retry asks only for the bytes of the range not read yet
                try:
                    data, signed[0] = ASF._byte_range(url, start, end, None, min_rate, min_rate_window,
                                                      http_session=session, signed_url=signed[0], retries=retries,
                                                      timeout_second=timeout_second, signed_session=signed_session,
                                                      **kwargs)
                except BaseException:
                    # a read that raises ends the reader: its connection closed (a later read opens a new one)
                    signed_session.close()
                    raise
                return data

            def fetch(start, end, pbar=None):
                return signed_range(start, end, pbar=pbar, what=f'downloading {fileID} bytes {start}..{end}')

        def read(start, end, pbar=None):
            return fetch(start, end, pbar)

        if not routed:
            # the reader is done when its read is dropped, and with it signed_range, which only the read holds:
            # signed_session closed then
            weakref.finalize(signed_range, signed_session.close)

        def remote_size():
            if routed:
                # the proxy's answer to the one-byte range at 0 names the upstream's range, with its total, in
                # X-Upstream-Range (also on a cache hit)
                request = dict(url=f'{proxy}/{fileID}/0/1.bin', headers={'Accept-Encoding': 'identity'})
                header = 'X-Upstream-Range'
            else:
                request = dict(url=url, headers={'Range': 'bytes=0-0', 'Accept-Encoding': 'identity'})
                header = 'Content-Range'
            with send(session.get, request['url'], headers=request['headers'], stream=True, timeout=(10, 300)) as r:
                if 'cloudfront.net' in r.url:
                    signed[0] = r.url
                m = re.match(r'^bytes 0-0/(\d+)$', r.headers.get(header, ''))
                if m is None:
                    raise ValueError(f"{label} product {fileID}: no file size in the answer to a byte range "
                                     f"(HTTP {r.status_code}, {header} {r.headers.get(header)!r})")
                # the one byte of the range 0-0, read only after its size header is checked
                r.content
                return int(m.group(1))

        try:
            blocks = None
            if tail:
                # the ZIP end by the open-ended read, from the 64 KiB block before the one of the catalog size: the
                # last 64 to 128 KiB of the ZIP whatever the catalog error up to 64 KiB; the served size is the offset
                # plus its bytes
                offset = max(0, (size // 65536 - 1) * 65536)
                what = f'downloading {fileID} bytes {offset}..end'
                if routed:
                    data, _ = ASF._cache_range(proxy, fileID, offset, -1, min_rate, min_rate_window, session,
                                               retries=retries, timeout_second=timeout_second, what=what,
                                               plain=origin is not None, store=store, compress=compress)
                else:
                    # the first request follows the login redirect; its signed URL is kept for the next reads
                    data = signed_range(offset, None, what=what)
                size = offset + len(data)
                # the answer's 64 KiB blocks, kept by the reader as if read
                blocks = {offset // 65536 + k: data[k * 65536:(k + 1) * 65536] for k in range(-(-len(data) // 65536))}
            elif size is None:
                size = attempt(f'reading the size of {fileID}', remote_size)
            reader = _RangeReader(read, size, blocks=blocks)
            try:
                with zipfile.ZipFile(reader) as archive:
                    infos = archive.infolist()
            except zipfile.BadZipFile as e:
                # zipfile reports a failed read as 'File is not a zip file': the read's own error is raised (after its
                # attempts)
                if reader.error is not None:
                    raise reader.error from e
                raise
        except BaseException:
            if not routed:
                # the reader fails before it is returned: its connection closed
                signed_session.close()
            raise

        def data_offset(member, length=None):
            # the data follows the local header; with length, the member's first bytes read with it in one request
            if length is None:
                reader.seek(member.header_offset)
                header = reader.read(30)
            else:
                # from the header's offset, 64 KiB (the local header) plus length, cut at the ZIP's end
                ahead = read(member.header_offset, min(size, member.header_offset + 65536 + length))
                header = ahead[:30]
            if header[:4] != b'PK\x03\x04':
                raise ValueError(f"{label} member {os.path.basename(member.filename)}: no local header at "
                                 f"{member.header_offset}")
            name_length = int.from_bytes(header[26:28], 'little')
            extra_length = int.from_bytes(header[28:30], 'little')
            offset = member.header_offset + 30 + name_length + extra_length
            if length is None:
                return offset
            # the bytes after the header that the request brought, at most the member's stored bytes; a header longer
            # than 64 KiB: the rest of the length read by a second request
            stop = min(offset + member.compress_size, member.header_offset + len(ahead))
            data = ahead[offset - member.header_offset:max(offset, stop) - member.header_offset]
            want = min(length, member.compress_size)
            if len(data) < want:
                data = data + read(offset + len(data), offset + want)
            return offset, data

        return read, infos, data_offset

    @staticmethod
    def _inflate(read, offset, member, first, last, chunk, label, fileID):
        """Internal: the bytes first..last (end exclusive) of a deflate-compressed ZIP member, decompressed as its data
        arrives (raw deflate), shared by the ALOS-1 and the Sentinel-1 RAW downloads.

        The compressed data is read from its start in reads of at most `chunk` bytes until the byte `last` is
        decompressed, and nothing after it; every piece holds at most _INFLATE_BLOCK_BYTES decompressed bytes (bounded
        memory, never the whole member). The member ends early only when no compressed data is left and the
        decompressor gives no more output: a call that reaches the output limit can hold back output with all its input
        consumed, which the next call gives.

        Parameters
        ----------
        read : callable
            read(start, end) the bytes start..end (end exclusive) of the ZIP (the read of ASF._alos_zip).
        offset : int
            The offset of the member's data in the ZIP, after its local header.
        member : zipfile.ZipInfo
            The member: its filename (the name in the error) and compress_size are read.
        first, last : int
            The decompressed bytes first..last (end exclusive) yielded.
        chunk : int
            The largest read of compressed data, in bytes.
        label : str
            The mission in the error ('ALOS-1', 'S1 RAW').
        fileID : str
            The product in the error.

        Returns
        -------
        generator
            The pieces of the bytes first..last, in order.

        Raises
        ------
        ValueError
            '<label> member <name> of <fileID> ends at <n> bytes, before byte <last>', for a member that ends before
            the byte last.

        Examples
        --------
        >>> import zlib, zipfile
        >>> data = bytes(range(256)) * 1000
        >>> packer = zlib.compressobj(wbits=-15)
        >>> stream = packer.compress(data) + packer.flush()
        >>> member = zipfile.ZipInfo('IMG-HH-ALPSRP000000000-H1.0__A')
        >>> member.compress_size = len(stream)
        >>> pieces = ASF._inflate(lambda start, end: stream[start:end], 0, member, 1000, 5000, 4096, 'ALOS-1',
        ...                       'ALPSRP000000000-L1.0')
        >>> b''.join(pieces) == data[1000:5000]
        True
        """
        import os
        import zlib
        name = os.path.basename(member.filename)
        inflater = zlib.decompressobj(-15)
        position, stop, at, pending = offset, offset + member.compress_size, 0, b''
        while at < last:
            if not pending and position < stop and not inflater.eof:
                pending = read(position, min(stop, position + chunk))
                position += len(pending)
            out = inflater.decompress(pending, _INFLATE_BLOCK_BYTES)
            pending = inflater.unconsumed_tail
            if not out and not pending and (position >= stop or inflater.eof):
                raise ValueError(f"{label} member {name} of {fileID} ends at {at} bytes, before byte {last}")
            lo, hi = max(at, first), min(at + len(out), last)
            if lo < hi:
                yield out[lo - at:hi - at]
            at += len(out)

    def _download_alos2(self, basedir, ids, polarizations, bbox, n_jobs, skip_exist, retries, timeout_second, min_rate,
                        min_rate_window, debug, origin=None, joblib_backend='loky', store=None, compress=False):
        """Internal: download ALOS-2 ScanSAR subswaths from ASF, cropped to a bbox: directly with an Earthdata
        account, through the cache proxy _ALOS2_CACHE_PROXY without one (the account is optional, as for NISAR).

        A granule at ASF is one stored (uncompressed) ZIP archive. Its directory is read through byte ranges
        (zipfile over _RangeReader), then only the leader file (LED) and the line records of the subswaths' image
        files (IMG) that the bbox reaches are read. With an account every read is a byte range of ASF._byte_range, the
        first following the login redirect and the next ones going to its signed URL over one kept connection per
        granule (ASF._alos_zip); without one every read is
        ASF._cache_range of the granule's fileID on _ALOS2_CACHE_PROXY, on one requests.Session per granule (no
        Earthdata session, no signed URL). Each image file is streamed to disk in blocks of at most
        _ALOS2_BLOCK_BYTES (64 MiB), below the proxy's 128 MB (utils_alos2_ceos.write_crop: a temporary file renamed
        when complete). Each byte-range read has its own attempts: a failed block is read again, not the whole file.
        The catalog search for the size of each granule is the public one in both cases.

        One bar 'Downloading ALOS-2' in this process counts the granules as each one ends, in any order, opened before
        the first read of any granule (the ZIP directory, the LED and the image heads are read under it); a granule
        has no bar of its own. A granule that fails (a read that fails after its attempts, a request an origin does not
        hold (its HTTP 404) included, a format error, a zone check that raises) is not stored and raises nothing:
        'WARNING: <fileID> is not stored: <error>.', the other granules stored, then one line 'WARNING: <k> of <m>
        granules are not stored: <fileIDs>. The next download fetches them.', m the granules of the call (a granule
        failed is listed with its image files written before its failure, each complete; the next download skips them).
        The folder of each subswath of a failed granule is removed when it holds nothing once every granule has ended
        (ASF._remove_empty_folder). KeyboardInterrupt raises. The LED of a subswath is stored after its first image
        file, so that a call stopped before leaves no leader file without an image.

        Parameters
        ----------
        basedir : str
            Output directory; the files of a subswath go into its folder <path>_<frame>_F<n> under it.
        ids : list
            ALOS-2 subswath IDs (ASF._alos2_parse), such as 'ALOS2592361150-250512-WBDR1.1__A-F2'.
        polarizations : list or None
            The requested polarizations; those the product lacks are skipped (download() names them in a WARNING).
            None: every one the product has (HH and HV of an HH+HV product, HH of an HH product).
        bbox : tuple or None
            (west, south, east, north) in WGS84 degrees: only the lines of a subswath that the transform's UTM grid
            of the bbox reaches at any height from -500 to 9000 m are stored (utils_alos2_orbit.bbox_window over
            utils_grid.transform_region: the grid rectangles of the bbox plus 100 m, in lon/lat), rounded outward to
            multiples of _ALOS2_LINE_BLOCK lines (512) and ending at the image's last line at most. The grid is first
            taken in the UTM zone of the bbox centre; the transform takes the zone of the centroid of the stored
            footprint, so the prefixes of the window's first and last lines are read (JAXA's lon/lat of their first,
            mid and last pixel) and, when their span reaches another UTM zone or hemisphere, the window is computed
            again over the grids of all those zones (once; a zone still outside raises RuntimeError, and the granule is
            not stored, as above): ASF._crop_window, zero Doppler. A subswath the bbox does not reach gets a WARNING and nothing is stored. A subswath that
            holds less than _MIN_CROP_PIXELS (512) lines or range samples of the bbox (utils_envisat.bbox_extent of the
            bbox, clipped to the image) gets a WARNING naming both counts and nothing is stored (the window's records
            are not read, no folder). A polarization added to a stored one takes the stored lines
            (utils_alos2_ceos.crop_lines) when they hold the window; else a ValueError names both line ranges (the granule
            is not stored, as above). None stores the whole subswath.
        n_jobs : int or None
            Parallel granule downloads (HTTP.download_jobs). None uses 8 for every mission, capped at two per CPU;
            1 or debug=True downloads them one after another in this process. Each granule, with its subswaths, is
            read by one reader, one block after another.
        skip_exist : bool
            True skips the image files that exist; False downloads them again.
        retries : int
            Attempts of the catalog search, and attempts without a byte of each byte-range read (the ZIP directory, the
            LED, the image heads, each block of image records), the first one included; 0 makes one attempt
            (HTTP.attempts). A read that brought bytes before it failed is not counted, and its next attempt asks only
            for the rest of the range (HTTP.resumed). A failure that a retry cannot change (HTTP.final), a format error
            (ValueError) and an empty file (EmptyFileError) are not retried. Every failed attempt is printed.
        timeout_second : float
            Seconds waited between the attempts.
        min_rate : str or float
            Bytes per second each byte-range request must keep (HTTP.read_body).
        min_rate_window : float
            Seconds over which the rate is averaged.
        debug : bool
            Print the URLs and the line windows.
        origin : str or None
            The base URL of ASF.download(origin=...) read in place of the cache proxy (ASF._alos_zip). Default None.
        joblib_backend : str
            The joblib backend of the parallel granule downloads. Default 'loky'.
        store : str or None
            A directory every answer of the reads above is stored in as it is (ASF.upload; ASF._alos_zip with this
            store, the proxy route or the origin whatever the account): the same reads in the same order as the download,
            and no folder, LED or image file written; every polarization is read whatever skip_exist is, the image
            blocks read and dropped. Default None: the download.
        compress : bool
            The gzip files of the answers (ASF._alos_zip compress): with store every answer stored as <key>.gz, from an
            origin every read asks <path>.gz. Default False.

        Returns
        -------
        pandas.DataFrame or None
            The column 'file': the names of the image files written (with store: whose answers are stored), those of a
            failed granule written before its failure included, or None when none is.

        Examples
        --------
        >>> # without an account, through the cache proxy
        >>> ASF()._download_alos2('data', ['ALOS2100352900-160401-WBDR1.1__D-F3'], None, None, None, True, 30, 3, '100KB',
        ...                       60, False)
        >>> asf = ASF('user', 'pass')
        >>> asf._download_alos2('data', ['ALOS2100352900-160401-WBDR1.1__D-F3'], None, None, None, True, 30, 3, '100KB', 60,
        ...                     False)
        """
        import os
        import pandas as pd
        from tqdm.auto import tqdm
        from .utils_files import exists
        from .utils_alos2_orbit import led_orbit, led_sampling_rate
        from .utils_alos2_ceos import image_info, write_crop, DESCRIPTOR, PREFIX
        from .utils_envisat import bbox_extent

        # the subswaths of each granule, in the order of the IDs
        granules = {}
        for subswath_id in dict.fromkeys(ids):
            info = ASF._alos2_parse(subswath_id)
            granules.setdefault(info['fileID'], []).append((subswath_id, info))

        print(f"Connecting to ASF...", end='\r', flush=True)
        search_results = asf_search.granule_search(list(granules), retries=retries, timeout_second=timeout_second)
        print(f"Searching ASF for {len(granules)} granule(s)... done ({len(search_results)} found)")
        catalog = {}
        for result in search_results:
            props = result.geojson()['properties']
            catalog.setdefault(props['fileID'], (props['url'], int(props['bytes'])))
        missing = [g for g in granules if g not in catalog]
        if missing:
            raise ValueError(f"Granules not found in ASF: {missing}")

        def download_granule(fileID, subswaths, written, folders):
            """One granule, with no retry of its own: every network operation of a granule is a byte-range read
            with its own attempts (the ZIP directory, the LED, the image heads, the blocks; the login session does
            not raise, _ASFSession.auth_with_creds falls back to basic auth), so a granule-level retry would only
            repeat a read that has used its attempts. A read that fails after its attempts raises (write_crop
            removes its .tmp; granule_files reports it). The names of the image files written are appended to
            written, the folder of each subswath to be written to folders. No bar of its own: the call's bar counts
            the granules."""
            url, size = catalog[fileID]
            # the reads with their attempts, the ZIP directory, the members' data (shared with ALOS-1)
            read, infos, data_offset = self._alos_zip(fileID, url, size, 'ALOS-2', retries, timeout_second, min_rate,
                                                      min_rate_window, debug, origin=origin, store=store,
                                                      compress=compress)
            members = {os.path.basename(m.filename): m for m in infos}

            def member_data(name):
                # (offset of the member's data, its size)
                member = members.get(name)
                if member is None:
                    raise ValueError(f"ALOS-2 granule {fileID} has no {name}")
                if member.compress_type != 0:
                    raise ValueError(f"ALOS-2 member {name} is compressed (method {member.compress_type}), not stored")
                return data_offset(member), member.file_size

            led_offset, led_size = member_data(f'LED-{fileID}')
            led = read(led_offset, led_offset + led_size)
            if bbox is not None:
                orbit = led_orbit(led)
                sampling_rate = led_sampling_rate(led)

            for subswath_id, info in subswaths:
                available = ASF._alos2_pols(None, info)
                pols = available if polarizations is None else [p for p in polarizations if p in available]
                if not pols:
                    continue
                img = {p: member_data(f"IMG-{p}-{fileID}-F{info['subswath']}") for p in pols}
                head = read(img[pols[0]][0], img[pols[0]][0] + 1264)
                image = image_info(head)
                if bbox is not None:

                    def prefix(line):
                        # the 544-byte prefix of an image line of the first polarization (one byte-range read)
                        first = img[pols[0]][0] + DESCRIPTOR + line * image['record_length']
                        return read(first, first + PREFIX)

                    window, epsgs = ASF._crop_window(bbox, orbit, image, sampling_rate, prefix, PREFIX,
                                                     f'ALOS-2 {subswath_id}')
                    if window is None:
                        print(f"WARNING: bbox {tuple(bbox)} does not reach {subswath_id} at heights -500 to 9000 m: "
                              f"nothing stored")
                        continue
                    if debug:
                        print(f"{subswath_id}: the grid of the bbox in EPSG {sorted(epsgs)}")
                    # the part of the bbox the subswath holds (utils_envisat.bbox_extent, clipped to the image): a
                    # smaller one is practically an empty crop, and nothing of the subswath is stored
                    held = bbox_extent(orbit, image, sampling_rate, bbox)
                    if min(held) < _MIN_CROP_PIXELS:
                        print(f"WARNING: ALOS-2 subswath {subswath_id} is not stored: it holds {held[0]} lines and "
                              f"{held[1]} range samples of the bbox, under the minimum {_MIN_CROP_PIXELS} x "
                              f"{_MIN_CROP_PIXELS}.")
                        continue
                else:
                    window = (0, image['lines'])
                # an upload (store) reads every polarization and writes no file
                todo = pols if store is not None else \
                    [p for p in pols if not (skip_exist and exists(ASF._alos2_path(basedir, info, p)))]
                # a polarization added to a stored one takes its lines
                stored = None if store is not None else ASF._stored_lines(
                    [ASF._alos2_path(basedir, info, q) for q in available if q not in todo], image['lines'],
                    image['record_length'])
                if todo and stored is not None:
                    window = ASF._added_window(window, stored)
                start, end = window
                record_length = image['record_length']
                if debug:
                    print(f"{subswath_id}: lines {start}..{end} of {image['lines']}, {record_length} bytes each")

                led_path = ASF._alos2_path(basedir, info)
                if store is None:
                    # the subswath's folder (granule_files removes it when the granule fails with nothing in it)
                    folders.append(os.path.dirname(led_path))

                # the LED is stored after the subswath's first image file, so that a call stopped before leaves no
                # leader file without an image (ASF._alos2_complete needs the images, processing scans the images)
                for p in todo:
                    offset, member_size = img[p]
                    own = head if p == pols[0] else read(offset, offset + 1264)
                    own_image = image_info(own)
                    if any(own_image[k] != image[k] for k in ('lines', 'record_length', 'pixels')):
                        raise ValueError(f"ALOS-2 IMG-{p} of {subswath_id} has another size than IMG-{pols[0]}")
                    if member_size != 720 + image['lines'] * record_length:
                        raise ValueError(f"ALOS-2 IMG-{p} of {subswath_id} has {member_size} bytes, expected "
                                         f"{720 + image['lines'] * record_length}")
                    first = offset + 720
                    step = max(1, _ALOS2_BLOCK_BYTES // record_length)
                    # one block of records in memory at a time
                    blocks = (read(first + a * record_length, first + min(end, a + step) * record_length)
                              for a in range(start, end, step))
                    img_path = ASF._alos2_path(basedir, info, p)
                    if store is None:
                        os.makedirs(os.path.dirname(img_path), exist_ok=True)
                        write_crop(img_path, own[:720], blocks, end - start, record_length)
                        store_led(led_path, led)
                    else:
                        # an upload: each block read (and stored by the read), its bytes dropped
                        for _ in blocks:
                            pass
                    name = os.path.basename(img_path)
                    if name not in written:
                        written.append(name)
                # the LED of a subswath whose images all exist (none read by this call)
                if store is None:
                    store_led(led_path, led)

        def store_led(led_path, led):
            # the folder is created when a file is written
            os.makedirs(os.path.dirname(led_path), exist_ok=True)
            if not exists(led_path):
                with open(led_path + '.tmp', 'wb') as f:
                    f.write(led)
                os.replace(led_path + '.tmp', led_path)

        def granule_files(fileID, subswaths):
            # (the names of the image files of one granule in the order they are written, the error text of a failed
            # granule or None, the folders of its subswaths): a failure of the granule, an origin's 404 included, is
            # reported, never raised; KeyboardInterrupt and the other BaseException are raised
            names, folders = [], []
            try:
                download_granule(fileID, subswaths, names, folders)
            except Exception as e:
                return names, ' '.join(str(e).splitlines()), folders
            return names, None, folders

        # the granules in parallel, each read by one reader (its subswaths one after another, each read with its own
        # attempts); one worker downloads them one after another in this process. One bar in this process counts the
        # granules as each one ends, in any order; it opens before the first read
        from .HTTP import download_jobs
        tasks = list(granules.items())
        jobs = download_jobs(_ASF_JOBS if n_jobs is None else n_jobs)
        if jobs is None or jobs < 1 or debug:
            jobs = 1
        workers = min(jobs, len(tasks))
        results = [None] * len(tasks)
        with tqdm(desc='Downloading ALOS-2'.ljust(25), total=len(tasks)) as pbar:
            if workers <= 1:
                for k, (fileID, subswaths) in enumerate(tasks):
                    results[k] = granule_files(fileID, subswaths)
                    if results[k][1] is not None:
                        print(f'WARNING: {fileID} is not stored: {results[k][1]}.')
                    pbar.update(1)
            else:
                import joblib

                def indexed(k, fileID, subswaths):
                    return k, granule_files(fileID, subswaths)

                for k, result in joblib.Parallel(n_jobs=workers, backend=joblib_backend,
                                                 return_as='generator_unordered')(
                        joblib.delayed(indexed)(k, fileID, subswaths) for k, (fileID, subswaths) in enumerate(tasks)):
                    results[k] = result
                    if result[1] is not None:
                        print(f'WARNING: {tasks[k][0]} is not stored: {result[1]}.')
                    pbar.update(1)
        if workers > 1 and joblib_backend == 'loky':
            from .utils_pool import release_workers
            # the idle joblib workers keep their memory: stop them
            release_workers()
        # the granules that failed: one line, as the Sentinel-1 bursts
        failed = [fileID for (fileID, _), (_, error, _) in zip(tasks, results) if error is not None]
        if failed:
            print(f'WARNING: {len(failed)} of {len(tasks)} granules are not stored: {", ".join(failed)}. '
                  f'The next download fetches them.')
        # the subswath folders of the failed granules that hold nothing, removed once every granule has ended (a
        # folder is shared by the dates of a subswath)
        for folder in dict.fromkeys(f for _, error, folders in results if error is not None for f in folders):
            ASF._remove_empty_folder(basedir, folder)
        # the names in the order of the granules, each once (of a failed granule, the image files it wrote before
        # its failure, each complete)
        written = []
        for name in (name for granule, _, _ in results for name in granule):
            if name not in written:
                written.append(name)

        if written:
            return pd.DataFrame({'file': written})
        return None

    def _download_alos1(self, basedir, ids, polarizations, bbox, n_jobs, skip_exist, retries, timeout_second, min_rate,
                        min_rate_window, debug, catalog=None, origin=None, joblib_backend='loky', store=None,
                        compress=False):
        """Internal: download ALOS-1 PALSAR L1.1 (SLC) and L1.0 (raw signal data) products from ASF, cropped to a bbox:
        directly with an Earthdata account, through the cache proxy _ALOS1_CACHE_PROXY (alos1-cache-asf.insar.dev)
        without one, SLC and raw products alike (the account is optional, as for ALOS-2 and NISAR).

        A product at ASF is one ZIP archive. The catalog size can differ from the served size: for 79 of the 109 L1.0
        products of orbit 5500 (-14 to +11 bytes) and for none of 232 L1.1 products (measured 2026-11-23). The size
        of an L1.1 product is the one the server reports (the Content-Range of a one-byte range; through the proxy its
        X-Upstream-Range); from an origin (ASF.download(origin=...), which answers no size header) and for an upload
        the catalog size. The size of an L1.0 product, on every route, is read from its ZIP end (ASF._alos_zip
        tail=True): the open-ended read from the 64 KiB block before the one of the catalog size (through the proxy, an
        origin or a store the key <fileID>/<offset>/-1.bin, which names no size), the size its offset plus its bytes,
        with no size request. Its
        directory is read through byte ranges (zipfile over _RangeReader), then only the leader file (LED) and the line
        records of the image files (IMG, one per polarization) that the bbox reaches are read, as for ALOS-2
        (ASF._alos_zip, shared with ASF._download_alos2): with an account every read is a byte range of ASF._byte_range,
        the first following the login redirect and the next ones going to its signed URL over one kept connection per
        product; without one every read is
        ASF._cache_range of the product's fileID on _ALOS1_CACHE_PROXY. The members are found by their names
        (LED-<scene>-<code>, IMG-<pol>-<scene>-<code>, in a folder or not), each by its own ZIP method: a stored member
        (0) is read by byte ranges of the window's lines; a deflate-compressed member (8) is read from its start and
        decompressed as it arrives (raw deflate) up to the window's last line, nothing after it, the lines before the
        window dropped, once for the window's records and the zone check of a cropped L1.1 image together (below, bbox).
        The LED is read whole either way; another method raises a one-line ValueError. The off-nadir angle of the file names is the nominal off-nadir angle of the data set
        summary record of the LED (bytes 1839-1854), the date the date of the first image line. Each image file is
        streamed to disk (utils_alos2_ceos.write_crop: a temporary file renamed when complete), a stored member in blocks
        of at most _ALOS2_BLOCK_BYTES (64 MiB). Of a compressed member one such block of compressed data is in memory at a
        time, with a copy of its part not decompressed yet, and the decompressed data in blocks of at most
        _INFLATE_BLOCK_BYTES (8 MiB), each held in the few copies of its way to the file. The leader file is stored after
        the product's first image file, so that a call stopped before leaves no leader file without an image. The
        image line prefix of ALOS-1 is 412 bytes (utils_alos2_ceos.PREFIX_ALOS1).

        One bar 'Downloading ALOS-1' in this process counts the products as each one ends, in any order, opened before
        the first read of any product (the ZIP directory, the LED, the image heads and the prefixes are read under it);
        a product has no bar of its own. A product that fails (a read that fails after its attempts, a request an origin
        does not hold (its HTTP 404, such as an L1.0 product on an origin that holds only L1.1 uploads) included, a
        format error, a raw leader file refused, a zone check that raises) is not stored and raises nothing: 'WARNING:
        <fileID> is not stored: <error>.', the other products stored, then one line 'WARNING: <k> of <m> products are
        not stored: <fileIDs>. The next download fetches them.', m the products of the call (a product failed is listed
        with its image files written before its failure, each complete; the next download skips them). The folder of a
        failed product is removed when it holds nothing once every product has ended (ASF._remove_empty_folder).
        KeyboardInterrupt raises.

        The L1.1 (SLC) products of the modes FBS, FBD and PLR are read and written the same way: the image channels of
        the data set summary record (bytes 389-392) are FBS 1, FBD 2, PLR 4 (measured on L1.1 and L1.0 leader files),
        and the record length of each image file is its own (its file descriptor), so the twice as many range samples
        of an FBS image (32 MHz sampling, FBD 16 MHz) change nothing in the crop.

        An L1.0 (raw) product is stored as its leader file and the whole line records (412-byte line header, 8-bit I, Q
        echo samples, fill) of the window, as they are in the source (only the record sequence numbers renumbered, as
        for L1.1; no missing-line repair): ASF._alos1_path, `<path>_<frame>_<offnadir>/...<pol>.raw`. Its members
        are deflate-compressed (measured on 21 products and the 109 of orbit 5500), read as above; the leader file is
        stored with the first image file, once its lines are found. A raw download reads no SLC (L1.1) product.

        Parameters
        ----------
        basedir : str
            Output directory; the files of a product go into its folder <path>_<frame>_<offnadir> under it.
        ids : list
            ALOS-1 product IDs (ASF._alos1_parse), such as 'ALPSRP131296360-L1.1' or 'ALPSRP055006360-L1.0'.
        polarizations : list or None
            The requested polarizations; those the product lacks get a WARNING and are skipped (ASF._alos1_pols).
            None: every one the product has.
        bbox : tuple or None
            (west, south, east, north) in WGS84 degrees, in any spelling across 180 degrees (normalized first,
            utils_grid.normalize_bbox): only the lines of the image that the transform's UTM grid of
            the bbox reaches at any height from -500 to 9000 m are stored, rounded outward to multiples of
            _ALOS2_LINE_BLOCK lines (512) and ending at the image's last line at most: the rule of ALOS-2
            (ASF._crop_window), with the image's Doppler centroid of the LED (ALOS-1 L1.1 is not zero-Doppler) and the
            412-byte prefixes of the window's first and last lines. When the first polarization's member is
            compressed and its image is read (written, or read by an upload), it is decompressed once: the records of
            the first attempt's window (the grid of the UTM zone of the bbox centre, ASF._line_window) are written (an
            upload: read and dropped) as they arrive, and the zone check takes the prefixes of that window's first and
            last lines from them; when the stored lines reach another UTM zone (the window of the second attempt
            differs), that file is removed and the image is read again for the final window, any other prefix the
            check needs read by one decompression stream from the member's start. Otherwise (a stored member, or a
            compressed one whose first image is not read) the prefixes are read before the records: byte ranges of a
            stored member, one decompression stream from the start of a compressed one. A raw (L1.0) frame keeps the
            lines whose own time tags (the line headers) fall in the time
            span of utils_alos2_orbit.raw_window: the beam-centre times of the transform's region
            (utils_grid.transform_region of the bbox in every UTM zone of the frame's longitude span, the catalog
            footprint with its longitudes within 180 degrees of the bbox centre: the raw line prefixes hold no ground
            coordinates) at the beam-centre Doppler of the raw leader
            file's own yaw and orbit (utils_alos2_orbit.raw_doppler: the raw leader files hold no Doppler centroid),
            widened on each side by half the synthetic aperture and by the margin of the frame's steering state, from
            JAXA's yaw steering mode flag of the leader file (utils_alos2_orbit.raw_margin: ALOS1_DOPPLER_MARGIN steered,
            ALOS1_DOPPLER_MARGIN_UNSTEERED not); a raw leader file without a readable attitude data record or with
            another flag value fails the product (a one-line ValueError naming the product, reported as above). A span
            outside the frame's own time span (from its first line: its time, and its lines at the line rate of line 1
            plus utils_alos2_orbit.ALOS1_FRAME_END_SLACK) gets a WARNING before the member is read. The lines are
            selected while the first image streams from its first line (utils_alos2_ceos.select_lines), rounded outward
            to _ALOS2_LINE_BLOCK lines and clipped to the frame, so a PRF change inside the frame moves no line; the
            other polarizations take the same lines, and so does a resumed download: the lines of an image of the
            product already stored (utils_alos2_ceos.crop_lines). A product it does not reach gets a WARNING and
            nothing is stored (no folder is created). A polarization added to a stored one takes the stored lines
            when they hold the window, the zone check reading its prefixes from the stored file; else a ValueError names
            both line ranges (reported as above). A product whose image holds less than _MIN_CROP_PIXELS (512)
            lines or range samples of the bbox (utils_envisat.bbox_extent of the bbox clipped to the image, at the
            Doppler centroid of the LED; of a raw frame at its beam-centre Doppler and line rate, on its echo samples)
            gets a WARNING naming both counts and nothing is stored (no folder), before the window's records are read
            (of a raw frame, before its member is streamed). None stores the whole image.
        n_jobs : int or None
            Parallel product downloads (HTTP.download_jobs). None uses 8 for every mission, capped at two per CPU;
            1 or debug=True downloads them one after another in this process. Each product is read by one reader, one
            block after another.
        skip_exist : bool
            True skips the image files that exist; False downloads them again.
        retries : int
            Attempts of the catalog search, and attempts without a byte of each byte-range read (the ZIP directory, the
            LED, the image heads, each block of image records), the first one included; 0 makes one attempt
            (HTTP.attempts). A read that brought bytes before it failed is not counted, and its next attempt asks only
            for the rest of the range (HTTP.resumed). A failure that a retry cannot change (HTTP.final), a format error
            (ValueError) and an empty file (EmptyFileError) are not retried. Every failed attempt is printed.
        timeout_second : float
            Seconds waited between the attempts.
        min_rate : str or float
            Bytes per second each byte-range request must keep (HTTP.read_body).
        min_rate_window : float
            Seconds over which the rate is averaged.
        debug : bool
            Print the URLs and the line windows.
        catalog : dict or None
            The catalog entries of the products as ASF._alos1_catalog gives them (ASF.download looks them up before
            the download of any mission). None: looked up here (ASF._alos1_catalog).
        origin : str or None
            The base URL of ASF.download(origin=...) read in place of the cache proxy (ASF._alos_zip), the product
            size the catalog's. Default None.
        joblib_backend : str
            The joblib backend of the parallel product downloads. Default 'loky'.
        store : str or None
            A directory every answer of the reads above is stored in as it is (ASF.upload; ASF._alos_zip with this
            store, the proxy route or the origin whatever the account, the product size the catalog's as from an
            origin): the same reads in the same order as the download (the LED, the image heads, the prefixes of the
            window and the records, or of a compressed first polarization the one decompression stream up to the
            window's last line), and no folder, LED or image
            file written; every polarization is read whatever skip_exist is; the image records read and dropped. An
            L1.0 product's ZIP end is stored under <fileID>/<offset>/-1.bin (ASF._alos_zip tail=True). Default None:
            the download.
        compress : bool
            The gzip files of the answers (ASF._alos_zip compress): with store every answer stored as <key>.gz, from an
            origin every read asks <path>.gz. Default False.

        Returns
        -------
        pandas.DataFrame or None
            The column 'file': the names of the image files written (with store: whose answers are stored), those of a
            failed product written before its failure included, or None when none is written.

        Examples
        --------
        >>> asf = ASF('user', 'pass')
        >>> asf._download_alos1('data', ['ALPSRP131296360-L1.1'], None, None, None, True, 30, 3, '100KB', 60, False)
        >>> asf._download_alos1('data', ['ALPSRP055006360-L1.0'], ['HH'], (-72.27, -40.595, -72.03, -40.405), None, True, 30, 3, '100KB', 60, False)
        """
        import math
        import os
        import re
        import zipfile
        import numpy as np
        import pandas as pd
        import shapely.geometry
        from tqdm.auto import tqdm
        from .utils_files import exists
        from itertools import chain
        from .utils_alos2_orbit import (led_orbit, led_sampling_rate, led_attitude, raw_doppler, raw_margin, raw_window,
                                        _record, _field, ALOS1_FRAME_END_SLACK)
        from .utils_alos2_ceos import image_info, line_seconds, write_crop, select_lines, DESCRIPTOR, PREFIX_ALOS1
        from .utils_grid import get_utm_epsg, transform_region, normalize_bbox, unwrap_lon
        from .utils_envisat import bbox_extent

        def small(fileID, held):
            # the part of the bbox the image holds is under the minimum: a WARNING, and nothing of the product stored
            if min(held) >= _MIN_CROP_PIXELS:
                return False
            print(f"WARNING: ALOS-1 product {fileID} is not stored: it holds {held[0]} lines and {held[1]} range "
                  f"samples of the bbox, under the minimum {_MIN_CROP_PIXELS} x {_MIN_CROP_PIXELS}.")
            return True

        products = {i: ASF._alos1_parse(i) for i in dict.fromkeys(ids)}
        # the bbox in its canonical frame (any spelling across 180 degrees)
        if bbox is not None:
            bbox = normalize_bbox(bbox)

        # the catalog entries (a product missing from the catalog raises there, before any product is downloaded)
        if catalog is None:
            catalog = ASF._alos1_catalog(list(products), retries, timeout_second)

        def download_product(fileID, info, written, folders):
            """One product, with no retry of its own: every network operation is a byte-range read with its own
            attempts (as ASF._download_alos2). A read that fails after its attempts raises (write_crop removes its
            .tmp; product_files reports it). The names of the image files written are appended to written, the
            product's folder to be written to folders. No bar of its own: the call's bar counts the products."""
            url, footprint, _, size = catalog[fileID]
            raw = info['level'] == 'L1.0'
            # the reads with their attempts, the ZIP directory, the members' data (shared with ALOS-2); an L1.1 ZIP's
            # size the one the server reports (from an origin, which answers no size header, and for an upload, the
            # same keys and no size request, the catalog's); an L1.0 ZIP's size from its ZIP end on every route (its
            # catalog size can differ from the served one, and only places that read)
            if raw:
                read, infos, data_offset = self._alos_zip(fileID, url, size, 'ALOS-1', retries, timeout_second,
                                                          min_rate, min_rate_window, debug, origin=origin, store=store,
                                                          compress=compress, tail=True)
            else:
                read, infos, data_offset = self._alos_zip(fileID, url,
                                                          size if origin is not None or store is not None else None,
                                                          'ALOS-1', retries, timeout_second, min_rate, min_rate_window,
                                                          debug, origin=origin, store=store, compress=compress)

            # the LED and the image files of the product, by their names (in a folder or not)
            scene = info['scene']
            members = {}
            # the code of the level in the member names: H1.1__A, P1.1__D (L1.1), H1.0__A, P1.0__A (L1.0)
            digit = '0' if raw else '1'
            for member in infos:
                m = re.match(rf'^(LED|IMG-(HH|HV|VH|VV))-{scene}-[A-Z]1\.{digit}__[AD]$', os.path.basename(member.filename))
                if m is not None:
                    members[m.group(2) or 'LED'] = member
            if 'LED' not in members:
                raise ValueError(f"ALOS-1 product {fileID} has no LED-{scene}-* member")
            available = [p for p in ('HH', 'HV', 'VH', 'VV') if p in members]
            if not available:
                raise ValueError(f"ALOS-1 product {fileID} has no IMG-*-{scene}-* member")

            def member_data(key):
                # (offset of the member's data, the member): stored (method 0) or deflate-compressed (method 8) members
                member = members[key]
                if member.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                    raise ValueError(f"ALOS-1 member {os.path.basename(member.filename)} of {fileID} has the compression "
                                     f"method {member.compress_type}, neither stored (0) nor deflate (8)")
                return data_offset(member), member

            def member_bytes(key, first, last, chunk=_ALOS2_BLOCK_BYTES):
                """The bytes first..last of a member, stored or compressed, in one piece (the LED, the image heads)."""
                offset, member = member_data(key)
                if member.compress_type == zipfile.ZIP_STORED:
                    return read(offset + first, offset + last)
                return b''.join(ASF._inflate(read, offset, member, first, last, chunk, 'ALOS-1', fileID))

            def records(key, start, end, record_length):
                """The image records start..end (0-based lines, end exclusive) of a member in blocks of whole records,
                byte ranges of a stored member, each at most _ALOS2_BLOCK_BYTES, or the streamed decompression of a
                compressed one up to the last record, each at most _INFLATE_BLOCK_BYTES."""
                offset, member = member_data(key)
                first = DESCRIPTOR + start * record_length
                if member.compress_type == zipfile.ZIP_STORED:
                    step = max(1, _ALOS2_BLOCK_BYTES // record_length)
                    for a in range(start, end, step):
                        yield read(offset + first + (a - start) * record_length,
                                   offset + first + (min(end, a + step) - start) * record_length)
                    return
                step, block = max(1, _INFLATE_BLOCK_BYTES // record_length), bytearray()
                for piece in ASF._inflate(read, offset, member, first, DESCRIPTOR + end * record_length,
                                          _ALOS2_BLOCK_BYTES, 'ALOS-1', fileID):
                    block += piece
                    while len(block) >= step * record_length:
                        out = bytes(block[:step * record_length])
                        del block[:step * record_length]
                        yield out
                if block:
                    yield bytes(block)

            # the LED first
            led = member_bytes('LED', 0, members['LED'].file_size)
            summary = _record(led, 10)
            if summary is None:
                raise ValueError(f"ALOS-1 LED of {fileID} has no data set summary record (type 10)")
            pols = ASF._alos1_pols(polarizations, available, fileID)
            if not pols:
                return
            head_length = DESCRIPTOR + PREFIX_ALOS1
            # the head of a compressed member: read in 64 KiB of compressed data at a time (one read holds it)
            head = member_bytes(pols[0], 0, head_length, 64 * 1024)
            image = image_info(head, PREFIX_ALOS1, raw)
            record_length = image['record_length']
            # the off-nadir angle of the LED and the date of the first image line name the files
            info = dict(info, offnadir=float(_field(summary, 1839, 1854)), date=image['date'].replace('-', ''))
            # an upload (store) reads every polarization, takes no window from a stored image and writes no file
            todo = pols if store is not None else \
                [p for p in pols if not (skip_exist and exists(ASF._alos1_path(basedir, info, p)))]
            # the lines of an image of the product already stored (and not written again)
            stored = None if store is not None else ASF._stored_lines(
                [ASF._alos1_path(basedir, info, q) for q in available if q not in todo], image['lines'], record_length)

            def stored_prefix(line):
                # the 412-byte prefix of a line of the stored image, from its file
                with open(stored[0], 'rb') as f:
                    f.seek(DESCRIPTOR + (line - stored[1]) * record_length)
                    return f.read(PREFIX_ALOS1)
            # a cropped L1.1 image of a compressed first polarization that is read: its window's records and the
            # prefixes of the zone check come from one decompression (below, in the loop)
            one_pass = False
            if bbox is not None and raw:
                # the beam-centre Doppler from the raw leader file's own yaw and orbit (the raw leader files hold no
                # Doppler centroid; a raw download reads no L1.1 product): utils_alos2_orbit.raw_doppler; raw_window adds
                # the margin of the frame's steering state (raw_margin) on both sides. The line rate: the header PRF,
                # half of it for PLR (4 channels)
                wavelength = float(_field(summary, 501, 516))
                rate = image['prf'] / (2 if int(_field(summary, 389, 392)) == 4 else 1)
                orbit, sampling_rate = led_orbit(led), led_sampling_rate(led)
                try:
                    attitude = led_attitude(led)
                    doppler = raw_doppler(orbit, attitude, image, sampling_rate, wavelength, rate)
                    margin = raw_margin(led)
                except ValueError as e:
                    raise ValueError(f"ALOS-1 product {fileID}: {e}") from None
                # the transform's region in every UTM zone of the frame's longitude span (the catalog footprint): the
                # zone of the focused image's footprint is one of them
                if not footprint:
                    raise ValueError(f"ALOS-1 product {fileID}: the catalog gives no footprint")
                # the catalog footprint's longitudes in the bbox's frame (the catalog wraps a footprint across 180)
                points = shapely.get_coordinates(shapely.geometry.shape(footprint))
                lons = unwrap_lon(points[:, 0], 0.5 * (bbox[0] + bbox[2]))
                west, east = float(lons.min()), float(lons.max())
                south, north = float(points[:, 1].min()), float(points[:, 1].max())
                epsgs = {get_utm_epsg(y, x) for y in (south, north) for x in np.r_[np.arange(west, east, 6.0), east]}
                # the time span of the echoes of the region; the lines are selected by their own time tags while the
                # first image streams (below), so the line rate of the frame (a PLR frame's lines come at half its
                # header PRF) and a PRF change inside it move no line
                span = raw_window(orbit, image, sampling_rate, transform_region(tuple(bbox), epsgs), wavelength, doppler,
                                  margin=margin)
                if span is None:
                    print(f"WARNING: bbox {tuple(bbox)} does not reach {fileID} at heights -500 to 9000 m: "
                          f"nothing stored")
                    return
                # the frame's own time span, from its first line: a span before its first line or after its end (its
                # lines at the line rate of line 1, plus ALOS1_FRAME_END_SLACK for a PRF change) holds none of its
                # lines, and the member is not read
                if span[1] < image['time'] or span[0] > image['time'] + image['lines'] / rate + ALOS1_FRAME_END_SLACK:
                    print(f"WARNING: bbox {tuple(bbox)} does not reach {fileID} at heights -500 to 9000 m "
                          f"(its time span is outside the frame): nothing stored")
                    return
                # the part of the bbox the frame holds at its beam-centre Doppler, its lines at the frame's line rate
                # (utils_envisat.bbox_extent, clipped to the frame's lines and echo samples), before the member is read
                if small(fileID, bbox_extent(orbit, dict(image, prf=rate), sampling_rate, bbox, doppler=doppler)):
                    return
                window = None
                if debug:
                    print(f"{fileID}: the grid of the bbox in EPSG {sorted(epsgs)}, Doppler {doppler[0]:.3f} + "
                          f"{doppler[1]:.6g} * R Hz, margin {margin[0]} s, seconds {span[0]:.3f}..{span[1]:.3f} of "
                          f"{image['date']}")
            elif bbox is not None:
                # the image's Doppler centroid fd1 + fdd1 * R (Hz, R the slant range in m), as GMTSAR's ALOS
                # preprocessing reads it from the data set summary record: bytes 1735-1750 (Hz) and 1751-1766 (Hz/km);
                # the radar wavelength bytes 501-516 (m).
                # Measured 2026-11-23 against JAXA's per-line ground points (prefix bytes 193-216): with this Doppler the
                # predicted line is constant across the swath (spread 0.04 lines) but 4.24 (FBD, path 119) and 5.23 (FBS, path 118)
                # lines off. The line times are whole milliseconds, plus a fixed 2.74 ms ALOS-1 offset between the line time tag
                # and JAXA's geolocation (GMTSAR adds +4 lines, ALOS_llt2rat.c). It is not applied here: the windows hold the
                # transform grid with at least 252 lines to spare. It belongs to the ALOS-1 preprocessor.
                doppler = (float(_field(summary, 1735, 1750)), 1e-3 * float(_field(summary, 1751, 1766)),
                           float(_field(summary, 501, 516)))
                orbit, sampling_rate, label = led_orbit(led), led_sampling_rate(led), f'ALOS-1 {fileID}'
                stream = {'pieces': None, 'at': 0, 'kept': b'', 'next': 0, 'prefixes': {}}

                def prefix(line):
                    """The 412-byte prefix of an image line of the first polarization: a byte-range read of a stored
                    member; of a compressed one, from one decompression stream from its start that goes on forward as
                    far as a call needs and keeps the prefix of every line it passes (412 bytes a line), so that a
                    second pass reads no line again; one piece of decompressed data in memory. Of a compressed member
                    whose image is read (one_pass), only the prefixes the records of the first window do not give. A line
                    of a stored image of the product is read from its file."""
                    if stored is not None and stored[1] <= line < stored[2]:
                        return stored_prefix(line)
                    first = DESCRIPTOR + line * record_length
                    offset, member = member_data(pols[0])
                    if member.compress_type == zipfile.ZIP_STORED:
                        return read(offset + first, offset + first + PREFIX_ALOS1)
                    if stream['pieces'] is None:
                        stream['pieces'] = ASF._inflate(read, offset, member, 0, member.file_size,
                                                       _ALOS2_BLOCK_BYTES, 'ALOS-1', fileID)
                    while line not in stream['prefixes']:
                        piece = next(stream['pieces'])
                        # the end of the previous piece stays: a prefix may begin in it
                        stream['kept'] = stream['kept'][-PREFIX_ALOS1:] + piece
                        stream['at'] += len(piece)
                        start = stream['at'] - len(stream['kept'])
                        while (stream['next'] < image['lines']
                               and DESCRIPTOR + stream['next'] * record_length + PREFIX_ALOS1 <= stream['at']):
                            a = DESCRIPTOR + stream['next'] * record_length - start
                            stream['prefixes'][stream['next']] = stream['kept'][a:a + PREFIX_ALOS1]
                            stream['next'] += 1
                    return stream['prefixes'][line]

                # (with a stored image the zone check takes the prefixes from its file, before the records)
                one_pass = (members[pols[0]].compress_type == zipfile.ZIP_DEFLATED and pols[0] in todo
                            and stored is None)
                if one_pass:
                    # the first attempt's window (the grid of the bbox centre's zone): its records are read once in
                    # the loop, and the zone check (ASF._crop_window) takes its prefixes from them there
                    window, epsgs = ASF._line_window(bbox, orbit, image, sampling_rate, doppler=doppler)
                else:
                    # the line window of the bbox: the window rule shared with ALOS-2
                    window, epsgs = ASF._crop_window(bbox, orbit, image, sampling_rate, prefix, PREFIX_ALOS1, label,
                                                     doppler)
                    # the decompressed data kept for the prefixes is released
                    stream.update(pieces=None, kept=b'', prefixes={})
                if window is None:
                    print(f"WARNING: bbox {tuple(bbox)} does not reach {fileID} at heights -500 to 9000 m: "
                          f"nothing stored")
                    return
                # the part of the bbox the image holds at its Doppler centroid (utils_envisat.bbox_extent, clipped to
                # the image), before the window's records are read
                if small(fileID, bbox_extent(orbit, image, sampling_rate, bbox, doppler=doppler)):
                    return
                if debug and not one_pass:
                    print(f"{fileID}: the grid of the bbox in EPSG {sorted(epsgs)}, Doppler {doppler[0]} + "
                          f"{doppler[1]} * R Hz")
            else:
                window = (0, image['lines'])
            if todo and stored is not None:
                # a polarization added to a stored one takes its lines
                if window is None:
                    # a raw crop: the lines of the time span, counted at the line rate from the time tags of the first and
                    # last stored lines. A span reaches up to one line period past the lines selected for it, and half a
                    # period more in the other channels of a PLR frame: two periods past the stored lines need no other line
                    first, last = line_seconds(stored_prefix(stored[1]) + stored_prefix(stored[2] - 1), PREFIX_ALOS1,
                                               image['date'])
                    window = (max(0, stored[1] - math.ceil((first - span[0]) * rate) + 2),
                              min(image['lines'], stored[2] + math.ceil((span[1] - last) * rate) - 2))
                window = ASF._added_window(window, stored)
            # (one_pass: the window is printed after the zone check, in the loop)
            if debug and window is not None and not one_pass:
                print(f"{fileID}: lines {window[0]}..{window[1]} of {image['lines']}, {record_length} bytes each")

            led_path = ASF._alos1_path(basedir, info)
            if store is None:
                # the product's folder (product_files removes it when the product fails with nothing in it)
                folders.append(os.path.dirname(led_path))

            def store_led():
                # the folder is created when a file is written
                os.makedirs(os.path.dirname(led_path), exist_ok=True)
                if not exists(led_path):
                    with open(led_path + '.tmp', 'wb') as f:
                        f.write(led)
                    os.replace(led_path + '.tmp', led_path)

            # the folders of the product this call creates, the deepest first (first_pass removes them with nothing
            # stored: the folders only when empty)
            new_dirs = []
            folder = os.path.dirname(led_path)
            while store is None and folder and not os.path.isdir(folder):
                new_dirs.append(folder)
                parent = os.path.dirname(folder)
                if parent == folder:
                    break
                folder = parent

            def remove_new_dirs():
                # the folders this call created, the deepest first, each only when empty (a folder that holds a file of
                # another product, or that existed before the call, stays)
                for d in new_dirs:
                    try:
                        os.rmdir(d)
                    except OSError:
                        break
            # the LED is stored after the first image file (of a raw crop, once its lines are found), so that a call
            # stopped before leaves no leader file without an image (ASF._alos1_complete needs the images, processing
            # scans the images)

            def first_pass(p, own, img_path):
                """one_pass: the records of the first attempt's window of the compressed first polarization, written
                (an upload: read and dropped) as they arrive, then the zone check (ASF._crop_window) with the prefixes
                of the window's first and last lines taken from them, any other line's prefix from prefix(). Returns
                the final window: the first one (its file is complete), another one (its file removed, the image to be
                read again) or None (nothing stored: no file, and no folder this call created). A zone check that raises
                leaves nothing stored either."""
                kept = {}

                def passing(blocks):
                    # the blocks of whole records as they pass; the prefixes of the window's first and last records kept
                    # (412 bytes each, no block held)
                    last = None
                    for block in blocks:
                        if window[0] not in kept:
                            kept[window[0]] = block[:PREFIX_ALOS1]
                        last = block[len(block) - record_length:len(block) - record_length + PREFIX_ALOS1]
                        yield block
                    if last is not None:
                        kept[window[1] - 1] = last

                blocks = passing(records(p, window[0], window[1], record_length))
                if store is None:
                    os.makedirs(os.path.dirname(img_path), exist_ok=True)
                    write_crop(img_path, own[:DESCRIPTOR], blocks, window[1] - window[0], record_length)
                else:
                    # an upload: each block read (and stored by the read), its bytes dropped
                    for _ in blocks:
                        pass
                try:
                    final, epsgs = ASF._crop_window(bbox, orbit, image, sampling_rate,
                                                    lambda line: kept[line] if line in kept else prefix(line),
                                                    PREFIX_ALOS1, label, doppler)
                except BaseException:
                    # a zone check that raises (lines outside the second grid, a failed prefix read) stores nothing, as
                    # when it runs before the records: the file of the first window and the empty folders this call
                    # created removed (the LED is stored after it)
                    if store is None:
                        os.remove(img_path)
                        remove_new_dirs()
                    raise
                # the decompressed data kept for the prefixes is released
                stream.update(pieces=None, kept=b'', prefixes={})
                if debug:
                    print(f"{fileID}: the grid of the bbox in EPSG {sorted(epsgs)}, Doppler {doppler[0]} + "
                          f"{doppler[1]} * R Hz")
                if final != window and store is None:
                    # the stored lines reach another UTM zone: the file of the first window is removed
                    os.remove(img_path)
                if final is None:
                    # not met (the grid of the second attempt holds the first's): nothing stored, as for a first window
                    # of None (no folder, no file)
                    remove_new_dirs()
                    print(f"WARNING: bbox {tuple(bbox)} does not reach {fileID} at heights -500 to 9000 m: "
                          f"nothing stored")
                elif debug:
                    print(f"{fileID}: lines {final[0]}..{final[1]} of {image['lines']}, {record_length} bytes each")
                return final
            for p in todo:
                own = head if p == pols[0] else member_bytes(p, 0, head_length, 64 * 1024)
                own_image = image_info(own, PREFIX_ALOS1, raw)
                if any(own_image[k] != image[k] for k in ('lines', 'record_length', 'pixels')):
                    raise ValueError(f"ALOS-1 IMG-{p} of {fileID} has another size than IMG-{pols[0]}")
                member_size = members[p].file_size
                if member_size != DESCRIPTOR + image['lines'] * record_length:
                    raise ValueError(f"ALOS-1 IMG-{p} of {fileID} has {member_size} bytes, expected "
                                     f"{DESCRIPTOR + image['lines'] * record_length}")
                img_path = ASF._alos1_path(basedir, info, p)
                if one_pass and p == pols[0]:
                    # the compressed first polarization: one decompression for its records and the zone check
                    final = first_pass(p, own, img_path)
                    if final is None:
                        return
                    if final != window:
                        # the image is read again below for the final window
                        window = final
                    else:
                        if store is None:
                            store_led()
                        name = os.path.basename(img_path)
                        if name not in written:
                            written.append(name)
                        continue
                if window is None:
                    # the first image of a raw crop: the records stream from line 1 and the lines whose time tags meet
                    # the span are kept (utils_alos2_ceos.select_lines), the window rounded outward to
                    # _ALOS2_LINE_BLOCK lines and clipped to the frame; nothing is read after its last line, and the
                    # other polarizations take the same lines
                    found = {}
                    blocks = select_lines(records(p, 0, image['lines'], record_length), record_length,
                                          image['lines'], image['date'], span[0], span[1], _ALOS2_LINE_BLOCK, found)
                    # the first block of the window, before the folder is created: none when no line lies in the span
                    first = next(blocks, None)
                    if first is None:
                        print(f"WARNING: bbox {tuple(bbox)} does not reach {fileID} at heights -500 to 9000 m "
                              f"(no line of the frame in its time span): nothing stored")
                        return
                    os.makedirs(os.path.dirname(img_path), exist_ok=True)
                    write_crop(img_path, own[:DESCRIPTOR], chain([first], blocks), None, record_length)
                    window = (found['start'], found['end'])
                    if debug:
                        print(f"{fileID}: lines {window[0]}..{window[1]} of {image['lines']}, {record_length} bytes "
                              f"each")
                    store_led()
                elif store is None:
                    # one block of records in memory at a time
                    os.makedirs(os.path.dirname(img_path), exist_ok=True)
                    write_crop(img_path, own[:DESCRIPTOR], records(p, window[0], window[1], record_length),
                               window[1] - window[0], record_length)
                    store_led()
                else:
                    # an upload: each block read (and stored by the read), its bytes dropped
                    for _ in records(p, window[0], window[1], record_length):
                        pass
                name = os.path.basename(img_path)
                if name not in written:
                    written.append(name)
            # the LED of a product whose images all exist (none read by this call)
            if store is None:
                store_led()

        def product_files(fileID, info):
            # (the names of the image files of one product in the order they are written, the error text of a failed
            # product or None, the product's folder): a failure of the product, an origin's 404 included, is reported,
            # never raised; KeyboardInterrupt and the other BaseException are raised
            names, folders = [], []
            try:
                download_product(fileID, info, names, folders)
            except Exception as e:
                return names, ' '.join(str(e).splitlines()), folders
            return names, None, folders

        # the products in parallel, each read by one reader (each read with its own attempts); one worker downloads
        # them one after another in this process. One bar in this process counts the products as each one ends, in
        # any order; it opens before the first read
        from .HTTP import download_jobs
        tasks = list(products.items())
        jobs = download_jobs(_ASF_JOBS if n_jobs is None else n_jobs)
        if jobs is None or jobs < 1 or debug:
            jobs = 1
        workers = min(jobs, len(tasks))
        results = [None] * len(tasks)
        with tqdm(desc='Downloading ALOS-1'.ljust(25), total=len(tasks)) as pbar:
            if workers <= 1:
                for k, (fileID, info) in enumerate(tasks):
                    results[k] = product_files(fileID, info)
                    if results[k][1] is not None:
                        print(f'WARNING: {fileID} is not stored: {results[k][1]}.')
                    pbar.update(1)
            else:
                import joblib

                def indexed(k, fileID, info):
                    return k, product_files(fileID, info)

                for k, result in joblib.Parallel(n_jobs=workers, backend=joblib_backend,
                                                 return_as='generator_unordered')(
                        joblib.delayed(indexed)(k, fileID, info) for k, (fileID, info) in enumerate(tasks)):
                    results[k] = result
                    if result[1] is not None:
                        print(f'WARNING: {tasks[k][0]} is not stored: {result[1]}.')
                    pbar.update(1)
        if workers > 1 and joblib_backend == 'loky':
            from .utils_pool import release_workers
            # the idle joblib workers keep their memory: stop them
            release_workers()
        # the products that failed: one line, as the Sentinel-1 bursts
        failed = [fileID for (fileID, _), (_, error, _) in zip(tasks, results) if error is not None]
        if failed:
            print(f'WARNING: {len(failed)} of {len(tasks)} products are not stored: {", ".join(failed)}. '
                  f'The next download fetches them.')
        # the folders of the failed products that hold nothing, removed once every product has ended (a folder is
        # shared by the dates of a path and frame)
        for folder in dict.fromkeys(f for _, error, folders in results if error is not None for f in folders):
            ASF._remove_empty_folder(basedir, folder)
        # the names in the order of the products, each once (of a failed product, the image files it wrote before
        # its failure, each complete)
        written = []
        for name in (name for product, _, _ in results for name in product):
            if name not in written:
                written.append(name)

        if written:
            return pd.DataFrame({'file': written})
        return None

    def _read_nisar_metadata_direct(self, pol, remote, window=None):
        """Read the metadata datasets of one polarization of a NISAR granule, to copy into its output file.

        The granule is opened by h5py through remote (_NisarRemoteFile): its structure is read from the head and the
        pages remote fetches on demand. The datasets to copy are collected (every dataset but the SLC rasters and the
        objects of the other polarizations; an object whose structure cannot be read is skipped), then the storage of
        their values (contiguous: its offset and size; chunked: the offset and size of every chunk; compact or not
        allocated: nothing) is fetched by remote.prefetch in one batch, wherever the granule stores it, and the values
        are read. A value that cannot be read raises, with the dataset's path: nothing is dropped silently.

        The mask science/LSAR/RSLC/swaths/frequency{F}/inputDataExceptionMask is read as its stored chunks, never decoded:
        a whole-frame mask decodes to GBs; it is stored in a few MiB. Its entry holds the stored chunks whose start lies in
        the window of F (all of them without one), each at its offset in the output raster, to be written as they are,
        and the source's type and creation property list, with which the output dataset is created: its chunk shape,
        filter pipeline and fill value are the source's by construction, so the stored chunks match it whatever filters
        the granule uses.

        Under metadata/geolocationGrid only what the product keeps is read: of a 3-D dataset (height, az, rg) the sea level
        layer ds[1:2, :, :] (index 1 = 0 m; the 3-D shape (1, az, rg) kept for compatibility, about 162 MB less than its 20
        layers), of a 1-D dataset whose name contains 'height' its sea level value ds[1:2]; their entry's 'shape' is the
        read shape.

        The dimension scales (the geolocationGrid datasets' axes: heightAboveEllipsoid, zeroDopplerTime, slantRange) are
        read as paths, as their attributes DIMENSION_LIST and REFERENCE_LIST hold object references, addresses in the
        source that do not resolve in the output: the references of each axis of a dataset with DIMENSION_LIST are resolved
        while the source is open, and the writer rebuilds the scales and attaches them in the output.

        The group science/LSAR/RSLC/metadata/RFI and everything below it is not copied (never listed, prefetched or
        read): it holds the RFI detection statistics of the focusing stage in raw-data geometry (the raw slow time and
        raw slant range of analysis blocks; hitCount is a 1024-bin spectrum per block, 61 MiB uncompressed in a validated
        granule), which no processor of the focused SLC uses; it is not downloaded, to limit the downloaded size.
        calibrationInformation/.../rfiLikelihood is outside it and is copied.

        Parameters
        ----------
        pol : str
            Polarization being processed (e.g., 'HH').
        remote : _NisarRemoteFile
            The file object over the granule.
        window : dict, optional
            {frequency letter: (az0, az1, rg0, rg1)}, the pixel bounds of that frequency's output SLC raster in the frame;
            a frequency not in it (or window None) gets its whole mask.

        Returns
        -------
        dict
            {dataset path: {'data', 'dtype', 'shape', 'attrs'}}, '_group_attrs' {group path: attributes} and
            '_root_attrs'. The entry of a mask (inputDataExceptionMask) holds no 'data' but 'chunks', a list of
            (output_offset, filter_mask, stored bytes) per stored chunk whose start (row, col) lies in [az0, az1) x
            [rg0, rg1), output_offset = (row - az0, col - rg0); 'shape' (az1 - az0, rg1 - rg0) (the source's without a
            window); 'dtype' and 'type' (the source's HDF5 type), 'dcpl' (the source's creation property list,
            ds.id.get_create_plist(): its chunk shape, filter pipeline and fill value) and 'attrs'. Any entry may also
            hold 'dims', a list with one list per axis of the paths (without the leading '/') of the scales attached to
            that axis (from DIMENSION_LIST), and 'scale': True for a dimension scale (CLASS DIMENSION_SCALE). 'attrs'
            never holds DIMENSION_LIST or REFERENCE_LIST, nor a scale's CLASS and NAME: the writer rebuilds them.

        Raises
        ------
        OSError
            When the values of a dataset cannot be read, or a DIMENSION_LIST reference does not resolve (the text names
            the dataset).
        ValueError
            When a window's start is not a multiple of the mask's chunk shape (the text names the mask).

        Examples
        --------
        >>> metadata = asf._read_nisar_metadata_direct('HH', remote)
        """
        import h5py
        from .utils_files import h5open

        # ALL main SLC datasets to skip (stored later in file)
        all_slc = {f'science/LSAR/RSLC/swaths/frequency{f}/{p}'
                   for f in ['A', 'B'] for p in ['HH', 'HV', 'VH', 'VV']}

        # Other polarizations to skip (their metadata may be stored later)
        other_pols = {'HH', 'HV', 'VH', 'VV'} - {pol}

        # RFI detection statistics in raw-data geometry, unused for the focused SLC: not downloaded
        rfi = 'science/LSAR/RSLC/metadata/RFI'

        def should_skip_path(path):
            """Check if path should be skipped - SLC, other-pol data or metadata/RFI."""
            if path in all_slc:
                return True
            if path == rfi or path.startswith(f'{rfi}/'):
                return True
            # Skip paths containing other polarizations
            for other_pol in other_pols:
                if f'/{other_pol}' in path or path.endswith(f'/{other_pol}'):
                    return True
            return False

        def iterate_safe(group, prefix=''):
            """Iterate HDF5 checking paths before accessing objects."""
            datasets = []
            groups = []
            for name in group.keys():
                path = f"{prefix}/{name}" if prefix else name
                if should_skip_path(path):
                    continue
                try:
                    item = group[name]
                    if isinstance(item, h5py.Group):
                        groups.append((path, item))
                        sub_ds, sub_grp = iterate_safe(item, path)
                        datasets.extend(sub_ds)
                        groups.extend(sub_grp)
                    elif isinstance(item, h5py.Dataset):
                        datasets.append((path, item))
                except Exception:
                    pass  # Skip inaccessible items
            return datasets, groups

        def storage(ds):
            """The (offset, size) byte ranges that store the values of ds in the file."""
            layout = ds.id.get_create_plist().get_layout()
            if layout == h5py.h5d.CONTIGUOUS:
                offset, size = ds.id.get_offset(), ds.id.get_storage_size()
                return [(offset, size)] if offset is not None and size else []
            if layout == h5py.h5d.CHUNKED:
                chunks = (ds.id.get_chunk_info(i) for i in range(ds.id.get_num_chunks()))
                return [(c.byte_offset, c.size) for c in chunks if c.byte_offset is not None and c.size]
            # compact (the values are in the object header, read with the structure) or virtual
            return []

        # the masks, copied as their stored chunks: path -> frequency letter
        masks = {f'science/LSAR/RSLC/swaths/frequency{f}/inputDataExceptionMask': f for f in ['A', 'B']}

        def entry(h5, path, ds):
            """The attributes of ds to copy and its dimension scale fields: 'dims' (the scale paths of each axis, resolved from
            DIMENSION_LIST while the source is open) and 'scale' (CLASS DIMENSION_SCALE). The raw DIMENSION_LIST and
            REFERENCE_LIST, and the CLASS and NAME of a scale, hold object references of the source: they are rebuilt by
            the writer, never copied."""
            attrs = dict(ds.attrs)
            out = {}
            if 'DIMENSION_LIST' in attrs:
                try:
                    out['dims'] = [[h5[ref].name.lstrip('/') for ref in refs] for refs in attrs['DIMENSION_LIST']]
                except Exception as e:
                    raise OSError(f'NISAR metadata {path}: a DIMENSION_LIST reference does not resolve: {e}') from e
            if attrs.get('CLASS') == b'DIMENSION_SCALE':
                out['scale'] = True
                attrs.pop('CLASS')
                attrs.pop('NAME', None)
            attrs.pop('DIMENSION_LIST', None)
            attrs.pop('REFERENCE_LIST', None)
            out['attrs'] = attrs
            return out

        metadata = {}

        with h5open(remote) as h5:
            # Use safe iteration that checks paths before accessing
            datasets, groups = iterate_safe(h5)

            # Collect group attributes
            metadata['_group_attrs'] = {}
            for path, grp in groups:
                if grp.attrs:
                    metadata['_group_attrs'][path] = dict(grp.attrs)

            # Root attributes
            metadata['_root_attrs'] = dict(h5.attrs)

            # the values of every dataset to copy, fetched in one batch wherever the granule stores them
            remote.prefetch([r for _, ds in datasets for r in storage(ds)])

            # Read dataset values: a value that cannot be read raises
            for path, ds in datasets:
                freq = masks.get(path)
                if freq is not None:
                    # the mask: its stored chunks in the window, as they are (never decoded)
                    az0, az1, rg0, rg1 = (window or {}).get(freq, (0, ds.shape[0], 0, ds.shape[1]))
                    if az0 % ds.chunks[0] or rg0 % ds.chunks[1]:
                        raise ValueError(f'NISAR {path}: window start ({az0}, {rg0}) is not on its chunks {ds.chunks}')
                    chunks = []
                    try:
                        for i in range(ds.id.get_num_chunks()):
                            row, col = ds.id.get_chunk_info(i).chunk_offset
                            if az0 <= row < az1 and rg0 <= col < rg1:
                                filter_mask, chunk_bytes = ds.id.read_direct_chunk((row, col))
                                chunks.append(((row - az0, col - rg0), filter_mask, chunk_bytes))
                    except Exception as e:
                        raise OSError(f'NISAR metadata {path}: its values cannot be read: {e}') from e
                    metadata[path] = {
                        'chunks': chunks,
                        'dtype': ds.dtype,
                        'type': ds.id.get_type(),
                        'shape': (az1 - az0, rg1 - rg0),
                        # the source's chunk shape, filter pipeline and fill value: the stored chunks match it as they are
                        'dcpl': ds.id.get_create_plist(),
                        **entry(h5, path, ds)
                    }
                    continue
                try:
                    # geolocationGrid: only the sea level height layer (index 1 = 0 m) is copied, the 3-D shape (1, az, rg)
                    # kept for compatibility (about 162 MB less: 20 layers -> 1); its 1-D height coordinate: the sea level value
                    if 'geolocationGrid' in path and ds.ndim == 3:
                        data = ds[1:2, :, :]
                    elif 'geolocationGrid' in path and ds.ndim == 1 and 'height' in path.split('/')[-1].lower():
                        data = ds[1:2]
                    else:
                        data = ds[()]
                except Exception as e:
                    raise OSError(f'NISAR metadata {path}: its values cannot be read: {e}') from e
                metadata[path] = {
                    'data': data,
                    'dtype': ds.dtype,
                    'shape': getattr(data, 'shape', ds.shape),   # the read shape (a scalar string reads as bytes)
                    **entry(h5, path, ds)
                }

        return metadata

    @staticmethod
    def _nisar_stream_writer(out_path, pol, chunk_info_a, chunk_info_b, get_metadata, crop_info=None):
        """Write one polarization of a NISAR HDF5 file to out_path + '.tmp' as its chunks arrive, then rename it to out_path.

        Returns a context manager whose value is write(pairs): pairs is an iterable of (chunk_offset, chunk_bytes). Each chunk of the
        output is written to the file at once, so its bytes are not kept; a chunk outside the output (outside the crop) is ignored.
        The output datasets are created on entry. On a normal exit the metadata is written, the file is validated and renamed to
        out_path (os.replace). On an exception the temporary file is removed and nothing is written under out_path.

        The metadata is written consistent with the output: with a crop, swaths/zeroDopplerTime, frequency{A,B}/slantRange and
        validSamplesSubSwath{n} are cut to the crop's lines and range samples, and the values of validSamplesSubSwath{n} (the
        first and last valid sample of each line, read as [start, stop) as ISCE3's SubSwaths does) are shifted to the crop's
        range start and clipped to [0, its range samples] (a line with no valid sample in the crop gets start == stop);
        identification/listOfFrequencies lists the frequencies written (A, B in that order), with a crop or without;
        swaths/frequency{F}/listOfPolarizations holds the file's polarization pol (a 1-element array of the source's dtype),
        and the source's list (the granule's polarizations) as its attribute granulePolarizations (an array of the same
        dtype). With a crop smaller than the source SLC raster (its share: the written lines x range samples of frequency
        A, or B when A is not written, over the source raster's, chunk_info_a/_b['shape']), identification/isFullFrame is
        b'False' (a fixed-length string of its own length) and its attribute frameCoveragePercentage the source's value
        times the share, its other attributes kept; without a crop, or with a share of 1, both stay the source's;
        identification/boundingPolygon stays the frame's. After
        every dataset is written, the dimension scales are rebuilt: each entry with 'scale' is made a scale (make_scale),
        then each axis of an entry with 'dims' gets its scales attached (attach_scale), in the metadata's order, so the bytes
        are reproducible. A scale that is not in the output, not 1-D or not of its axis length raises ValueError naming both:
        an inconsistent crop is never written.

        Parameters
        ----------
        out_path : str
            The final file name.
        pol : str
            Polarization, e.g. 'HH'.
        chunk_info_a, chunk_info_b : dict or None
            Chunk metadata from get_chunk_info() for frequencyA and frequencyB; None when that frequency is not written.
        get_metadata : callable
            get_metadata(window) returns ALL metadata from _read_nisar_metadata_direct(..., window=window), called on a
            normal exit (after the chunks, as the metadata is read after the downloads). window is {frequency letter:
            (az0, az1, rg0, rg1)}, the bounds in the frame of each written frequency's output SLC raster, with a crop, and
            None without one; a mask entry (with 'chunks') is written as its stored chunks, never decoded, into a dataset
            created with the source's type and creation property list (h5py.h5d.create with its 'type' and 'dcpl'); the
            'dims' and 'scale' fields of an entry (the scale paths of its axes; a dimension scale) are rebuilt as scales
            in the output.
        crop_info : dict, optional
            The bbox crop: the output is cropped to chunk-aligned bounds, and the identification times to the crop's lines.
        """
        import contextlib
        import os
        import h5py
        import numpy as np
        from .utils_files import h5open

        def stream():
            has_freq_a = chunk_info_a is not None
            has_freq_b = chunk_info_b is not None
            tmp_path = out_path + '.tmp'
            try:
                # through Python's handle (h5open): the block downloads start processes while the file is open for writing
                with h5open(tmp_path, 'w') as h5_out:
                    # Calculate chunk-aligned crop extents if cropping
                    crop_az_start, crop_az_end = 0, None
                    crop_rg_start_a, crop_rg_end_a = 0, None
                    crop_rg_start_b, crop_rg_end_b = 0, None

                    if crop_info:
                        # Get chunk-aligned bounds (full chunks, not pixels)
                        if has_freq_a:
                            chunk_az = chunk_info_a['chunk_shape'][0]
                            chunk_rg = chunk_info_a['chunk_shape'][1]
                            # Align to chunk boundaries
                            crop_az_start = (crop_info['az_start'] // chunk_az) * chunk_az
                            crop_az_end = ((crop_info['az_end'] + chunk_az - 1) // chunk_az) * chunk_az
                            # Only set freqA crop bounds if they exist in crop_info
                            if 'rg_start_a' in crop_info:
                                crop_rg_start_a = (crop_info['rg_start_a'] // chunk_rg) * chunk_rg
                                crop_rg_end_a = ((crop_info['rg_end_a'] + chunk_rg - 1) // chunk_rg) * chunk_rg
                        if has_freq_b:
                            chunk_az_b = chunk_info_b['chunk_shape'][0]
                            chunk_rg_b = chunk_info_b['chunk_shape'][1]
                            if crop_az_start == 0:  # Not set by freqA
                                crop_az_start = (crop_info['az_start'] // chunk_az_b) * chunk_az_b
                                crop_az_end = ((crop_info['az_end'] + chunk_az_b - 1) // chunk_az_b) * chunk_az_b
                            # Only set freqB crop bounds if they exist in crop_info
                            if 'rg_start_b' in crop_info:
                                crop_rg_start_b = (crop_info['rg_start_b'] // chunk_rg_b) * chunk_rg_b
                                crop_rg_end_b = ((crop_info['rg_end_b'] + chunk_rg_b - 1) // chunk_rg_b) * chunk_rg_b

                    wanted = {}   # chunk offset -> (dataset, coordinate in the output, frequency label)
                    written = {}  # frequency label -> chunks written

                    # 1. frequencyA SLC if available: the dataset now, its chunks as they arrive
                    if has_freq_a:
                        orig_shape = chunk_info_a['shape']
                        chunk_shape = chunk_info_a['chunk_shape']
                        dtype = chunk_info_a['dtype']
                        compression = chunk_info_a['compression']
                        compression_opts = chunk_info_a['compression_opts']
                        shuffle = chunk_info_a.get('shuffle', False)

                        # Calculate output shape (cropped or full)
                        if crop_info:
                            out_shape = (min(crop_az_end, orig_shape[0]) - crop_az_start,
                                         min(crop_rg_end_a, orig_shape[1]) - crop_rg_start_a)
                        else:
                            out_shape = orig_shape

                        dst_slc = h5_out.create_dataset(
                            f'science/LSAR/RSLC/swaths/frequencyA/{pol}',
                            shape=out_shape, dtype=dtype, chunks=chunk_shape,
                            compression=compression, compression_opts=compression_opts,
                            shuffle=shuffle
                        )

                        for chunk in chunk_info_a['chunks']:
                            row, col = chunk['row'], chunk['col']
                            orig_coord = chunk['coord']  # (row_idx * chunk_az, col_idx * chunk_rg)

                            # Skip chunks outside crop area
                            if crop_info:
                                pixel_row = row * chunk_shape[0]
                                pixel_col = col * chunk_shape[1]
                                if pixel_row < crop_az_start or pixel_row >= crop_az_end:
                                    continue
                                if pixel_col < crop_rg_start_a or pixel_col >= crop_rg_end_a:
                                    continue
                                # Adjust coord for cropped output
                                new_coord = (pixel_row - crop_az_start, pixel_col - crop_rg_start_a)
                            else:
                                new_coord = orig_coord
                            wanted[chunk['offset']] = (dst_slc, new_coord, 'A')

                    # 2. frequencyB SLC if available
                    if has_freq_b:
                        orig_shape_b = chunk_info_b['shape']
                        chunk_shape_b = chunk_info_b['chunk_shape']
                        dtype_b = chunk_info_b['dtype']
                        compression_b = chunk_info_b['compression']
                        compression_opts_b = chunk_info_b['compression_opts']
                        shuffle_b = chunk_info_b.get('shuffle', False)

                        # Calculate output shape (cropped or full)
                        if crop_info:
                            out_shape_b = (min(crop_az_end, orig_shape_b[0]) - crop_az_start,
                                           min(crop_rg_end_b, orig_shape_b[1]) - crop_rg_start_b)
                        else:
                            out_shape_b = orig_shape_b

                        dst_slc_b = h5_out.create_dataset(
                            f'science/LSAR/RSLC/swaths/frequencyB/{pol}',
                            shape=out_shape_b, dtype=dtype_b, chunks=chunk_shape_b,
                            compression=compression_b, compression_opts=compression_opts_b,
                            shuffle=shuffle_b
                        )

                        for chunk in chunk_info_b['chunks']:
                            row, col = chunk['row'], chunk['col']
                            orig_coord = chunk['coord']

                            # Skip chunks outside crop area
                            if crop_info:
                                pixel_row = row * chunk_shape_b[0]
                                pixel_col = col * chunk_shape_b[1]
                                if pixel_row < crop_az_start or pixel_row >= crop_az_end:
                                    continue
                                if pixel_col < crop_rg_start_b or pixel_col >= crop_rg_end_b:
                                    continue
                                new_coord = (pixel_row - crop_az_start, pixel_col - crop_rg_start_b)
                            else:
                                new_coord = orig_coord
                            wanted[chunk['offset']] = (dst_slc_b, new_coord, 'B')

                    def write(pairs):
                        for offset, chunk_bytes in pairs:
                            target = wanted.pop(offset, None)
                            if target is None:
                                continue  # not in the output
                            dataset, coord, label = target
                            if len(chunk_bytes) == 0:
                                raise ValueError(f'freq{label} {pol}: empty chunk at offset {offset}')
                            dataset.id.write_direct_chunk(coord, chunk_bytes)
                            written[label] = written.get(label, 0) + 1

                    yield write

                    # every chunk of the output has to have arrived
                    for label, has_freq in (('A', has_freq_a), ('B', has_freq_b)):
                        if has_freq and written.get(label, 0) == 0:
                            raise ValueError(f'freq{label} {pol}: no chunks downloaded')
                    if wanted:
                        raise ValueError(f'{pol}: {len(wanted)} chunk(s) of the output not downloaded')

                    # 3. Write metadata datasets (filter by frequency if needed); a crop gets the identification start and
                    # end times of its own first and last lines
                    # the window of each written frequency in the frame: its masks' stored chunks are cut to it
                    window = None
                    if crop_info:
                        window = {}
                        if has_freq_a:
                            window['A'] = (crop_az_start, crop_az_start + out_shape[0],
                                           crop_rg_start_a, crop_rg_start_a + out_shape[1])
                        if has_freq_b:
                            window['B'] = (crop_az_start, crop_az_start + out_shape_b[0],
                                           crop_rg_start_b, crop_rg_start_b + out_shape_b[1])
                    # the crop's share of the source SLC raster of frequency A (B when A is not written): the written lines x
                    # range samples over the source raster's lines x samples (chunk_info_a/_b['shape'], from the source dataset)
                    share = 1.0
                    if crop_info:
                        written_shape, source_shape = (out_shape, orig_shape) if has_freq_a else (out_shape_b, orig_shape_b)
                        share = (written_shape[0] * written_shape[1]) / (source_shape[0] * source_shape[1])
                    metadata = get_metadata(window)
                    crop_times = ASF._nisar_crop_times(metadata, crop_az_start, crop_az_end) if crop_info else {}
                    written_meta = []   # the metadata datasets written, in the metadata's order
                    for ds_path, ds_info in metadata.items():
                        if ds_path in ('_root_attrs', '_group_attrs'):
                            continue  # Handle separately

                        # Skip frequency-specific metadata when not writing that frequency
                        if not has_freq_a and 'frequencyA' in ds_path:
                            continue
                        if not has_freq_b and 'frequencyB' in ds_path:
                            continue

                        # Ensure parent groups exist
                        parent_path = '/'.join(ds_path.split('/')[:-1])
                        if parent_path and parent_path not in h5_out:
                            h5_out.create_group(parent_path)

                        # a mask: its stored chunks, written as they are (never decoded), into a dataset created with
                        # the source's type and creation property list (chunk shape, filter pipeline, fill value)
                        if 'chunks' in ds_info:
                            space = h5py.h5s.create_simple(tuple(ds_info['shape']))
                            # no creation time in its header: the product stays byte-reproducible, as its other datasets carry no times
                            dcpl = ds_info['dcpl'].copy()
                            dcpl.set_obj_track_times(False)
                            ds = h5py.Dataset(h5py.h5d.create(h5_out.id, ds_path.encode(), ds_info['type'], space,
                                                              dcpl=dcpl))
                            for offset, filter_mask, chunk_bytes in ds_info['chunks']:
                                ds.id.write_direct_chunk(offset, chunk_bytes, filter_mask)
                            for attr_key, attr_val in ds_info['attrs'].items():
                                try:
                                    ds.attrs[attr_key] = attr_val
                                except Exception:
                                    pass
                            written_meta.append(ds_path)
                            continue

                        # Get data, potentially cropping coordinate arrays
                        data = ds_info['data']
                        if crop_info:
                            # Crop zeroDopplerTime (shared azimuth coordinate)
                            if ds_path == 'science/LSAR/RSLC/swaths/zeroDopplerTime':
                                az_end = min(crop_az_end, len(data)) if crop_az_end else len(data)
                                data = data[crop_az_start:az_end]
                            # Crop frequencyA slantRange
                            elif ds_path == 'science/LSAR/RSLC/swaths/frequencyA/slantRange':
                                rg_end = min(crop_rg_end_a, len(data)) if crop_rg_end_a else len(data)
                                data = data[crop_rg_start_a:rg_end]
                            # Crop frequencyB slantRange
                            elif ds_path == 'science/LSAR/RSLC/swaths/frequencyB/slantRange':
                                rg_end = min(crop_rg_end_b, len(data)) if crop_rg_end_b else len(data)
                                data = data[crop_rg_start_b:rg_end]
                            # Crop validSamplesSubSwath arrays: the azimuth lines, then the values (range sample indices of
                            # the frame) to the crop's range. ISCE3's SubSwaths reads each line's pair as [start, stop): the
                            # stop is clipped to the crop's range samples, and a line with no valid sample in the crop gets
                            # start == stop
                            elif 'validSamplesSubSwath' in ds_path and len(data.shape) == 2:
                                az_end = min(crop_az_end, data.shape[0]) if crop_az_end else data.shape[0]
                                data = data[crop_az_start:az_end, :]
                                if 'frequencyA' in ds_path:
                                    rg0, n_rg = crop_rg_start_a, out_shape[1]
                                else:
                                    rg0, n_rg = crop_rg_start_b, out_shape_b[1]
                                data = np.clip(data.astype(np.int64) - rg0, 0, n_rg).astype(data.dtype)
                            # identification/zeroDopplerStartTime and zeroDopplerEndTime of the cropped lines
                            elif ds_path in crop_times:
                                data = crop_times[ds_path]
                        attrs = dict(ds_info.get('attrs', {}))
                        # the frequencies written, in the order A, B (with a crop or without)
                        if ds_path == 'science/LSAR/identification/listOfFrequencies':
                            data = np.array([f.encode() for f, has in (('A', has_freq_a), ('B', has_freq_b)) if has],
                                            dtype=data.dtype)
                        # the file's polarization; the granule's list kept as the attribute granulePolarizations
                        elif ds_path.endswith('/listOfPolarizations') and '/swaths/frequency' in ds_path:
                            attrs['granulePolarizations'] = np.asarray(data)
                            data = np.array([pol.encode()], dtype=data.dtype)
                        # a crop smaller than the source raster is a partial frame: isFullFrame "False" and the frame
                        # coverage scaled by the crop's share (boundingPolygon stays the frame's)
                        elif ds_path == 'science/LSAR/identification/isFullFrame' and share < 1:
                            data = np.bytes_(b'False')
                            if 'frameCoveragePercentage' in attrs:
                                attrs['frameCoveragePercentage'] = np.float64(attrs['frameCoveragePercentage'] * share)

                        # Create dataset with compression for metadata (matches source HDF5)
                        try:
                            # Use gzip compression for arrays, skip for scalars
                            if hasattr(data, 'shape') and len(data.shape) > 0 and data.size > 100:
                                ds = h5_out.create_dataset(ds_path, data=data, compression='gzip', compression_opts=4)
                            else:
                                ds = h5_out.create_dataset(ds_path, data=data)
                            # Copy dataset attributes (description, units, etc.)
                            if attrs:
                                for attr_key, attr_val in attrs.items():
                                    try:
                                        ds.attrs[attr_key] = attr_val
                                    except Exception:
                                        pass
                            written_meta.append(ds_path)
                        except Exception as e:
                            print(f"    Warning: could not create {ds_path}: {e}")

                    # the dimension scales, rebuilt in the output (the source's DIMENSION_LIST and REFERENCE_LIST hold
                    # addresses in the source): each scale made, then attached to the axes of the datasets that use it,
                    # in the metadata's order; a scale missing, not 1-D or not of its axis length is an inconsistent crop
                    for ds_path in written_meta:
                        if metadata[ds_path].get('scale'):
                            h5_out[ds_path].make_scale()
                    for ds_path in written_meta:
                        ds = h5_out[ds_path]
                        for i, scale_paths in enumerate(metadata[ds_path].get('dims', [])):
                            for scale_path in scale_paths:
                                scale = h5_out.get(scale_path)
                                if not isinstance(scale, h5py.Dataset) or scale.ndim != 1 or scale.shape[0] != ds.shape[i]:
                                    found = 'absent' if scale is None else f'of shape {getattr(scale, "shape", None)}'
                                    raise ValueError(f'NISAR {ds_path}: axis {i} of length {ds.shape[i]} has scale {scale_path} '
                                                     f'{found}')
                                ds.dims[i].attach_scale(scale)

                    # 4. Copy group attributes (filter by frequency if needed)
                    if '_group_attrs' in metadata:
                        for grp_path, grp_attrs in metadata['_group_attrs'].items():
                            # Skip frequency-specific groups when not writing that frequency
                            if not has_freq_a and 'frequencyA' in grp_path:
                                continue
                            if not has_freq_b and 'frequencyB' in grp_path:
                                continue
                            if grp_path in h5_out:
                                for attr_key, attr_val in grp_attrs.items():
                                    try:
                                        h5_out[grp_path].attrs[attr_key] = attr_val
                                    except Exception:
                                        pass

                    # 5. Copy root attributes
                    if '_root_attrs' in metadata:
                        for key, value in metadata['_root_attrs'].items():
                            h5_out.attrs[key] = value

                # Validate the finished file before it gets its final name
                with h5open(tmp_path) as h5_check:
                    swaths = h5_check['science/LSAR/RSLC/swaths']
                    for freq_key in ['frequencyA', 'frequencyB']:
                        if freq_key in swaths and pol in swaths[freq_key]:
                            ds = swaths[freq_key][pol]
                            if ds.shape[0] == 0 or ds.shape[1] == 0:
                                raise ValueError(f'{freq_key}/{pol} has zero dimension: {ds.shape}')
                            break
                    else:
                        raise ValueError(f'No SLC dataset found for {pol}')

                os.replace(tmp_path, out_path)
            except BaseException:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
                raise

        return contextlib.contextmanager(stream)()

    @staticmethod
    def update(basedir, skip_exist=True, n_jobs=8, joblib_backend='loky', retries=30, timeout_second=3, min_rate='100KB',
               min_rate_window=60):
        """
        Update the orbit stored in the Sentinel-1 bursts of a data directory.

        The orbit stored in every Sentinel-1 burst in basedir, the SLC burst's annotation (generalAnnotation/orbitList)
        and the RAW burst's manifest (its last element orbitList), with the attribute source = the orbit file name, is
        replaced by the most precise, most recent published orbit: the orbit file of the burst's mission that covers
        the burst, a precise orbit (POEORB) first, then the newest production. With skip_exist=True only the bursts whose stored orbit (source) differs from the selected file
        are rewritten, such as a restituted orbit (RESORB) once the POEORB is published (about 20 days after the
        acquisition), a reprocessed POEORB, or a burst downloaded before the orbit was stored in it; with
        skip_exist=False the orbit of every stored burst is rewritten. Only the annotation files (of a RAW burst its
        manifest) change, each written to a temporary file and renamed when complete; the measurement, noise,
        calibration and annot files and the IW2 annotation of IW1 and IW3 bursts are not changed. The orbit files are read from the orbit server: the call
        needs internet and no account. A burst with no published orbit keeps its own, with a WARNING.

        Parameters
        ----------
        basedir : str
            The data directory of the burst folders.
        skip_exist : bool, optional
            True rewrites only the bursts whose stored orbit differs from the selected one; False rewrites the orbit
            of every stored burst. Default True.
        n_jobs : int, optional
            The number of concurrent orbit downloads (HTTP.download_jobs). Default 8.
        joblib_backend : str, optional
            The backend for parallel processing. Default 'loky'.
        retries : int, optional
            The number of attempts of each orbit index and orbit file request (HTTP.attempts). Default 30.
        timeout_second : float, optional
            Seconds between the attempts. Default 3.
        min_rate : str or float, optional
            Bytes per second an orbit download must keep (HTTP.read_body). Default '100KB'.
        min_rate_window : float, optional
            Seconds over which the rate is averaged. Default 60.

        Returns
        -------
        pandas.DataFrame or None
            The rewritten bursts (column burst) and their new orbit (column orbit, the orbit file name), or None when
            no burst is rewritten.

        Examples
        --------
        >>> asf = ASF()
        >>> asf.update(DATADIR)
        >>> # rewrite the orbit of every stored burst
        >>> asf.update(DATADIR, skip_exist=False)
        """
        from .EOF import EOF
        return EOF._update_bursts(basedir, skip_exist=skip_exist, n_jobs=n_jobs, joblib_backend=joblib_backend,
                                  retries=retries, timeout_second=timeout_second, min_rate=min_rate,
                                  min_rate_window=min_rate_window)

    @staticmethod
    def _alos2_subswath_rows(features, geometry):
        """
        The rows of ASF.search for ALOS-2 scenes: per scene, one row per subswath F1..F5 that the AOI may reach.

        The catalog holds one polygon per ALOS-2 scene and none per subswath. Each subswath is a fixed across-track
        fraction of the scene polygon (_ALOS2_FOOTPRINT), measured from the near edge, which follows from the frame in
        the fileID (the heading) and the look side (R right, L left). A subswath is kept when the AOI intersects its
        footprint widened across track by the model error and the terrain margins (heights -500..9000 m) and along
        track by the measured reach of the subswaths beyond the start and end edges of the scene polygon. The work is
        done in the tangent plane at the scene centre (WGS84), so it holds near the poles and across the antimeridian.
        A catalog polygon that is not a scene outline (its sides or angles out of the measured ranges, or not 4 corners)
        lists all 5 subswaths without the AOI filter, with one WARNING naming the fileID. The AOI is read first by
        utils_grid.normalize_geometry: in -180..180 as given, so an AOI across 180 is written with continuous longitudes
        (179.6..180.4 or -180.4..-179.6) or as a MultiPolygon split at 180, and a single polygon whose vertices jump
        across 180 is refused. A catalog polygon across 180 is measured in the tangent plane, so its vertices may be
        continuous or on both sides of 180.

        Parameters
        ----------
        features : list of dict
            The GeoJSON features of ALOS-2 scenes as the catalog returns them (properties with fileID, Polygon geometry).
        geometry : shapely geometry
            The AOI in longitude and latitude (degrees): in -180..180, in continuous longitudes, or a MultiPolygon split
            at 180 (utils_grid.normalize_geometry).

        Returns
        -------
        geopandas.GeoDataFrame
            One row per kept subswath, in scene order and then F1..F5: the scene's catalog properties, `subswath`
            ('F1'..'F5'), `sceneName` = `<fileID>-F<n>` (the ID ASF.download takes), `fileID` unchanged, and the
            subswath footprint as geometry (the scene polygon of the catalog, unchanged, for a scene listed without the
            AOI filter). The subswath footprints are in the AOI's frame: their longitudes within 180 degrees of the
            AOI centre (utils_grid.unwrap_lon), so for an AOI across 180 (the frame 0..360) they are continuous over
            180, and near the antimeridian they may pass 180 or -180.

        Examples
        --------
        >>> scene = {'type': 'Feature', 'properties': {'fileID': 'ALOS2516422900-231215-WBSR1.1__D'},
        ...          'geometry': {'type': 'Polygon', 'coordinates': [[[-123.323, 34.277], [-119.548, 33.723],
        ...                       [-118.793, 36.9], [-122.726, 37.45], [-123.323, 34.277]]]}}
        >>> ASF._alos2_subswath_rows([scene], shapely.geometry.box(-121.228, 35.504, -120.978, 35.704))['sceneName'].tolist()
        ['ALOS2516422900-231215-WBSR1.1__D-F3']
        """
        import re
        import numpy as np
        import shapely
        import geopandas as gpd
        from .utils_grid import normalize_geometry, unwrap_lon

        a, e2 = 6378137.0, 6.69437999014e-3
        table = _ALOS2_FOOTPRINT
        # the AOI in its canonical frame; the footprints computed here go to the frame of its centre
        geometry = normalize_geometry(geometry)
        around = 0.5 * (geometry.bounds[0] + geometry.bounds[2])

        def ecef(lonlat):
            """WGS84 ECEF (m) of longitude/latitude points (degrees) at h = 0, shape (n, 3)."""
            lon, lat = np.radians(lonlat[:, 0]), np.radians(lonlat[:, 1])
            n = a / np.sqrt(1 - e2 * np.sin(lat) ** 2)
            return np.stack([n * np.cos(lat) * np.cos(lon), n * np.cos(lat) * np.sin(lon),
                             n * (1 - e2) * np.sin(lat)], axis=1)

        def plane(origin):
            """The east, north and up unit vectors at the geodetic position of an ECEF point."""
            x, y, z = origin
            p = np.hypot(x, y)
            lon = np.arctan2(y, x)
            lat = np.arctan2(z, p * (1 - e2))
            for _ in range(5):
                n = a / np.sqrt(1 - e2 * np.sin(lat) ** 2)
                h = p / np.cos(lat) - n
                lat = np.arctan2(z, p * (1 - e2 * n / (n + h)))
            east = np.array([-np.sin(lon), np.cos(lon), 0.0])
            north = np.array([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)])
            up = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
            return east, north, up, np.degrees(lon)

        def to_plane(lonlat, origin, east, north):
            """Tangent-plane east/north (km) of longitude/latitude points, shape (n, 2)."""
            d = ecef(np.asarray(lonlat, dtype=float)) - origin
            return np.stack([d @ east, d @ north], axis=1) / 1000.0

        def to_lonlat(points, origin, east, north, up, lon0):
            """Longitude/latitude of tangent-plane points: the ellipsoid point (h = 0) on the plane normal through each,
            the inverse of to_plane; longitudes within 180 degrees of lon0."""
            q = origin + 1000.0 * (points[:, :1] * east + points[:, 1:2] * north)
            w = np.array([1 / a ** 2, 1 / a ** 2, 1 / (a ** 2 * (1 - e2))])
            qa, qb, qc = (up * up * w).sum(), (q * up * w).sum(axis=1), (q * q * w).sum(axis=1) - 1
            # the root of the quadratic nearer the plane
            root = np.sqrt(qb * qb - qa * qc)
            s1, s2 = (-qb + root) / qa, (-qb - root) / qa
            s = np.where(np.abs(s1) <= np.abs(s2), s1, s2)
            r = q + s[:, None] * up
            lon = np.degrees(np.arctan2(r[:, 1], r[:, 0]))
            lat = np.degrees(np.arctan2(r[:, 2], (1 - e2) * np.hypot(r[:, 0], r[:, 1])))
            lon = unwrap_lon(lon, lon0)
            return np.stack([lon, lat], axis=1)

        def unit(v):
            return v / np.linalg.norm(v)

        def cosine(u, v):
            return abs(float(np.dot(u, v))) / (np.linalg.norm(u) * np.linalg.norm(v))

        # the AOI densified to at most 0.1 degree per edge before it is projected into each scene's plane
        aoi = shapely.segmentize(geometry, 0.1)
        rows = []
        for feature in features:
            props = dict(feature['properties'])
            fileID = props['fileID']
            m = re.match(r'^ALOS2\d{5}(\d{4})-\d{6}-[A-Z]{3}([RL])1\.1__[A-Z]$', fileID)
            shape = shapely.geometry.shape(feature['geometry'])
            corners = None
            if shape.geom_type == 'Polygon':
                coords = np.asarray(shape.exterior.coords, dtype=float)[:, :2]
                if len(coords) > 1 and np.array_equal(coords[0], coords[-1]):
                    coords = coords[:-1]
                if len(coords) == 4:
                    corners = coords
            footprints = {}
            if corners is not None and m is not None:
                xyz = ecef(corners)
                origin = xyz.mean(axis=0)
                east, north, up, _ = plane(origin)
                c = to_plane(corners, origin, east, north)
                sides = [c[(k + 1) % 4] - c[k] for k in range(4)]
                lengths = [float(np.linalg.norm(s)) for s in sides]
                angles = [float(np.degrees(np.arccos(np.clip(np.dot(-sides[k - 1], sides[k]) /
                                                             (lengths[k - 1] * lengths[k]), -1, 1))))
                          for k in range(4)]
                if all(table['side_km'][0] <= v <= table['side_km'][1] for v in lengths) \
                        and all(table['angle_deg'][0] <= v <= table['angle_deg'][1] for v in angles):
                    # the heading at the scene from its frame (argument of latitude u, inclination i)
                    u = np.radians(table['frame_deg'] * int(m.group(1)))
                    i = np.radians(table['inclination_deg'])
                    phs = np.arcsin(np.sin(u) * np.sin(i))
                    ratio = np.cos(i) / np.cos(phs)
                    tE = ratio - table['earth_rotation'] * np.cos(phs)
                    tN = np.sign(np.cos(u)) * np.sqrt(max(0.0, 1 - min(1.0, ratio ** 2)))
                    t = unit(np.array([tE, tN]))
                    right = np.array([t[1], -t[0]])
                    look = m.group(2)
                    # the along-track sides: the pair of opposite sides more parallel to the heading
                    j = 0 if cosine(sides[0], t) + cosine(sides[2], t) >= cosine(sides[1], t) + cosine(sides[3], t) else 1
                    mids = {k: float(np.dot((c[k] + c[(k + 1) % 4]) / 2, right)) for k in (j, j + 2)}
                    near = min(mids, key=mids.get) if look == 'R' else max(mids, key=mids.get)
                    # the two across-track sides, each from its near corner to its far corner
                    pairs = [(c[near], c[(near + 3) % 4]), (c[(near + 1) % 4], c[(near + 2) % 4])]
                    aoi_plane = shapely.transform(aoi, lambda xy: to_plane(xy, origin, east, north))
                    model = table['model_km'][look]
                    along = table['along_km'][look]
                    for name, (f0, f1, h0, h1) in table['subswaths'].items():
                        # near side: fraction f0, moved toward the near edge; far side: f1, moved toward the far edge
                        near_side, far_side = (f0, -(model + h0)), (f1, model + h1)
                        outline, selection = [], []
                        for (n0, n1), order in zip(pairs, ((near_side, far_side), (far_side, near_side))):
                            d = n1 - n0
                            for f, shift in order:
                                outline.append(n0 + f * d)
                                selection.append(n0 + f * d + shift * unit(d))
                        # along track: the corners of each across-track side moved away from the other side's corners
                        # of the same near or far side (outline order: near, far on one side, far, near on the other)
                        for k, other in ((0, 3), (1, 2), (2, 1), (3, 0)):
                            selection[k] = selection[k] + along * unit(outline[k] - outline[other])
                        if aoi_plane.intersects(shapely.geometry.Polygon(selection)):
                            lonlat = to_lonlat(np.array(outline), origin, east, north, up, around)
                            footprints[name] = shapely.geometry.polygon.orient(shapely.geometry.Polygon(lonlat), sign=1.0)
                else:
                    corners = None
            if corners is None or m is None:
                print(f'WARNING: The catalog footprint of the ALOS-2 scene {fileID} is not a scene outline: its 5 '
                      f'subswaths are listed without the AOI filter.')
                footprints = {name: shape for name in table['subswaths']}
            for name, footprint in footprints.items():
                rows.append({'type': 'Feature', 'geometry': shapely.geometry.mapping(footprint),
                             'properties': {**props, 'sceneName': f'{fileID}-{name}', 'subswath': name}})
        return gpd.GeoDataFrame.from_features(rows, crs='EPSG:4326')

    @staticmethod
    def _alos1_rows(features, polarization=None):
        """
        The rows of ASF.search for ALOS-1 PALSAR: one row per L1.1 (SLC) product and per L1.0 (raw signal data) product
        of the stripmap modes FBS, FBD and PLR, with the products holding every requested polarization.

        A product of another level or mode (found with an explicit processingLevel or beamMode) is dropped with one
        WARNING (ASF.download does not support it). The polarizations
        of a product are its catalog polarization: 'HH', 'VV', 'HH+HV', 'VV+VH', or 'quadrature' (PLR: HH, HV, VH and
        VV). The catalog's own polarization filter matches
        the whole value ('HH' finds no HH+HV product, measured 2026-11-22), so the filter is applied to the rows here.

        Parameters
        ----------
        features : list of dict
            The GeoJSON features of ALOS-1 products as the catalog returns them (properties with fileID, beamModeType,
            polarization).
        polarization : str, list or None, optional
            The polarizations a product must hold: 'HH' keeps the HH, HH+HV and PLR products, 'HH+HV' or 'HV' the
            HH+HV and PLR products, 'VV' the VV, VV+VH and PLR products. None (default) keeps every product (VV and
            VV+VH included).

        Returns
        -------
        geopandas.GeoDataFrame
            One row per product in catalog order: the catalog properties with `sceneName` = the fileID (the ID
            ASF.download takes, such as 'ALPSRP131296360-L1.1' or 'ALPSRP055006360-L1.0'), `beamMode` = the catalog
            beamModeType, `frequency` = the range bandwidth of that mode in whole MHz (FBS 28, FBD and PLR 14; a raw
            product has the bandwidth of its mode), the catalog processingLevel ('L1.1' or 'L1.0'), and the catalog
            footprint as geometry; CRS EPSG:4326.

        Examples
        --------
        >>> product = {'type': 'Feature', 'properties': {'fileID': 'ALPSRP131296360-L1.1', 'beamModeType': 'FBD',
        ...            'polarization': 'HH+HV'}, 'geometry': {'type': 'Polygon', 'coordinates': [[[-72.89, -40.297],
        ...            [-72.684, -40.813], [-71.885, -40.621], [-72.097, -40.107], [-72.89, -40.297]]]}}
        >>> ASF._alos1_rows([product], 'HV')[['sceneName', 'frequency']].values.tolist()
        [['ALPSRP131296360-L1.1', 14]]
        """
        import geopandas as gpd

        def pols_of(value):
            # the catalog polarization of a product as a set of polarizations
            value = value or ''
            if isinstance(value, str):
                value = ['HH', 'HV', 'VH', 'VV'] if value.strip().lower() == 'quadrature' \
                    else value.replace(',', '+').split('+')
            return {p.strip().upper() for p in value}

        def modes(fileID):
            # the modes of the products ASF.download takes, for an ID that ASF._alos1_parse accepts (an SLC, L1.1, or
            # a raw product, L1.0): FBS, FBD and PLR
            try:
                ASF._alos1_parse(fileID or '')
            except ValueError:
                return ()
            return ('FBS', 'FBD', 'PLR')

        supported = [f for f in features if f['properties'].get('beamModeType') in modes(f['properties'].get('fileID'))]
        if len(supported) < len(features):
            print(f'WARNING: {len(features) - len(supported)} ALOS-1 products other than the L1.1 and L1.0 products '
                  f'of the modes FBS, FBD and PLR are dropped (ASF.download does not support them).')
        if polarization is not None:
            requested = pols_of('+'.join([polarization] if isinstance(polarization, str) else list(polarization)))
            supported = [f for f in supported if requested <= pols_of(f['properties'].get('polarization'))]
        rows = [{'type': 'Feature', 'geometry': f['geometry'],
                 'properties': {**f['properties'], 'sceneName': f['properties']['fileID'],
                                'beamMode': f['properties'].get('beamModeType'),
                                'frequency': _ALOS1_FREQUENCY[f['properties'].get('beamModeType')]}}
                for f in supported]
        if not rows:
            return gpd.GeoDataFrame(columns=['geometry', 'sceneName', 'beamMode', 'frequency'], geometry='geometry',
                                    crs='EPSG:4326')
        return gpd.GeoDataFrame.from_features(rows, crs='EPSG:4326')

    @staticmethod
    def _nisar_latest(features):
        """
        The NISAR catalog features with, for each acquisition, only the most recent production product.

        An acquisition is the (level, product, track, direction, frame, mode, polarization, start) of the product name
        (_NISAR_NAME). Its products are ranked by the config PR (production) above any other (such as UR, urgent
        response), then the five digits of the CRID as a number (P05036 > P05023 > X05010 > X05009), then the product
        counter as a number; the highest rank is kept. The kept features keep their catalog order. A feature whose
        fileID is not a NISAR product name is kept as it is.

        Parameters
        ----------
        features : list of dict
            The GeoJSON features as the catalog returns them (properties with fileID).

        Returns
        -------
        list of dict
            The kept features, in catalog order.

        Examples
        --------
        >>> old = {'properties': {'fileID': 'NISAR_L1_PR_RSLC_033_113_D_079_4005_DHDH_A_20261020T011329_20261020T011403_P05023_N_F_J_001'}}
        >>> new = {'properties': {'fileID': 'NISAR_L1_PR_RSLC_033_113_D_079_4005_DHDH_A_20261020T011329_20261020T011403_P05036_P_F_J_001'}}
        >>> ASF._nisar_latest([old, new]) == [new]
        True
        """
        keys, best = [], {}
        for index, feature in enumerate(features):
            m = _NISAR_NAME.match(feature['properties'].get('fileID') or '')
            if m is None:
                keys.append(None)
                continue
            key = tuple(m.group(name) for name in
                        ('level', 'product', 'track', 'direction', 'frame', 'mode', 'polarization', 'start'))
            rank = (m.group('config') == 'PR', int(m.group('crid')[1:]), int(m.group('counter')))
            keys.append(key)
            if key not in best or rank > best[key][0]:
                best[key] = (rank, index)
        return [feature for index, (feature, key) in enumerate(zip(features, keys))
                if key is None or best[key][1] == index]

    @staticmethod
    def search(geometry, startTime=None, stopTime=None, flightDirection=None,
               platform='SENTINEL-1', processingLevel='auto', polarization=None, beamMode='auto'):
        """
        Search the ASF catalog for the products that intersect an AOI.

        Sentinel-1 (the default): one row per burst (processingLevel 'auto' is the burst level, beamMode 'auto' is IW),
        with the column fullBurstID. The track of the fullBurstID (its first field) of a burst is checked against the
        relative orbit of its absolute orbit (utils_S1.relative_orbit, ESA's SAR Mission Performance Cluster formula),
        from the fields of the catalog answer only: the catalog's pathNumber and the track of the fullBurstID each are
        wrong on some passes (measured 2026-12-21). The track is accepted when it is the relative orbit or the next one:
        the catalog gives a burst the absolute orbit of its slice, which does not change at the ascending node, while
        the bursts after the node name the next track. An accepted burst row (and its RAW row) takes pathNumber = the
        track of its fullBurstID; a burst whose fullBurstID names another track is dropped, with one WARNING naming up to
        10 of them; one WARNING counts the kept rows whose catalog pathNumber differs, naming the first; a burst without
        a relative orbit (an unknown platform, no orbit) keeps the track of its fullBurstID, with one WARNING.

        Sentinel-1 RAW (processingLevel='RAW', searched alone): one row per burst, its RAW scene (slice) found
        (utils_S1.raw_rows). The bursts are searched at the burst level with the given polarization, one request per
        AOI part; then the RAW scenes of the same direction and beam mode, every polarization and every satellite (no
        platform: at the RAW level the catalog answers a family name or a list of satellites with the S1A products
        only), one request per part of the AOI widened on the ground by S1RAW_AOI_KM (45 km; the catalog footprint of
        a RAW scene is narrower than its swath: a burst lies up to 43 km outside the footprint of the RAW slice that
        holds it, measured 2026-12-20), the AOI widened first and then split at 180 as below, the interval widened by
        60 s each side (a slice holding a burst can start before the burst). Each burst takes the
        RAW scene of its mission and polarization that holds its packets whole ([T, T + 4 s] of the burst time T of
        its name), the one with the latest name start when two overlapping slices hold it (the burst lies earliest in it);
        a burst that no RAW scene holds is dropped with a WARNING. The columns sceneName and fileID are the burst's RAW ID
        `S1_<burstid>_<IW>_<time>_<pol>_<hex>-RAW` (hex: the 4 characters of the RAW fileID before '-RAW'), rawScene the
        RAW fileID, url the RAW scene's url and processingLevel 'RAW', with the burst footprint and fullBurstID.

        ALOS-2 (platform='ALOS-2', searched alone): one row per subswath F1..F5 of the
        5-subswath ScanSAR products in HH and in HH+HV that the AOI may reach (ASF._alos2_subswath_rows): the catalog
        holds one polygon per scene, so the subswath footprints are predicted from it and the selection is widened by
        the footprint error, the terrain and the along-track reach; a neighbouring subswath may be listed, and
        ASF.download with a bbox warns about a subswath the bbox does not reach. The column sceneName is the subswath ID
        `<fileID>-F<n>` that ASF.download takes, `subswath` is 'F1'..'F5' and the geometry is the predicted subswath
        footprint.

        ALOS-1 PALSAR (platform='ALOS', searched alone): one row per L1.1 (SLC) product of the stripmap modes FBS, FBD
        and PLR, or with processingLevel='L1.0' one row per raw signal data product of the same modes
        (ASF._alos1_rows): the default search lists SLC products only, the L1.0 search raw products only. The column
        sceneName is the product ID that ASF.download
        takes, such as 'ALPSRP131296360-L1.1' or 'ALPSRP055006360-L1.0', with the catalog columns pathNumber,
        frameNumber, offNadirAngle, polarization, startTime, processingLevel, beamMode (the catalog beamModeType),
        frequency (the range bandwidth of the mode in whole MHz: FBS 28, FBD and PLR 14) and the catalog footprint.

        NISAR (platform='NISAR'): one row per acquisition, the most recent production product of it
        (ASF._nisar_latest); processingLevel 'auto' is 'RSLC', the level ASF.download takes. The catalog holds BETA, PROVISIONAL and VALIDATED versions of one acquisition and the
        reprocessed products of earlier acquisitions, and ASF.download writes them all to the same file. An acquisition
        is the (level, product, track, direction, frame, mode, polarization, start) of the product name; its products
        are ranked by the config PR (production) above any other (such as UR, urgent response), then the five digits of
        the CRID as a number (P05036 > P05023 > X05010 > X05009), then the product counter as a number.

        NISAR RRSD (L0B raw, processingLevel='RRSD', searched alone): one row per RSLC frame, its RRSD granule found
        (utils_nisar.raw_rows), as Sentinel-1 RAW lists one row per burst. Two requests are sent per AOI part: the frames
        at the level 'RSLC' with the given polarization (the most recent product per acquisition, as above), and the
        RRSD granules of the same platform and AOI, every direction and polarization, the interval widened by 15 min each
        side (the catalog answers every granule that overlaps the interval). Each frame takes, of the most recent granules,
        the one whose name start and stop (whole seconds) overlap the frame's longest, the one with the latest start when several do: the granule that holds
        the frame, or the longest part of a frame that continues into the next granule. A frame that no granule
        overlaps is dropped with a WARNING.
        The columns sceneName and fileID are `<RSLC fileID>-RRSD`, rawScene the RRSD fileID, url the
        granule's url and processingLevel 'RRSD', with the frame footprint and the frame's catalog columns (pathNumber,
        frameNumber).

        An AOI across 180 degrees of longitude is taken as utils_grid.normalize_geometry takes it (continuous longitudes
        past 180 or below -180, or a MultiPolygon split at 180) and normalized first. The catalog reads a polygon across
        180 the long way round (one polygon or a MULTIPOLYGON), so a crossing AOI is searched as two requests, the part
        west of 180 and the part east of it moved into -180..180, and their rows are merged by fileID (the row of the
        west part first). The rows are the catalog's as it returns them, their footprints unchanged in the catalog's
        longitudes: ASF clips the footprint of a Sentinel-1 burst that crosses 180 at 180 (its west part only). The
        ALOS-2 subswath footprints, which are computed here, are in the AOI's frame (ASF._alos2_subswath_rows).

        An AOI of separate sites (a multi-part geometry, or several rows) is searched site by site, the rows merged by
        fileID: the catalog joins the disjoint parts of one request, so it would list the products between the sites
        too. Parts nearer than 50 km on the ground share one request (_aoi_groups), so the products between them can be
        listed; an AOI of one connected part is one request.

        A catalog request that the SearchAPI refuses for more than 2000 expected results is split by time at the
        midpoint of its interval, recursively, and the answers merged by fileID (_asf_search), for every kind of search.

        Parameters
        ----------
        geometry : shapely geometry, geopandas.GeoDataFrame or geopandas.GeoSeries
            The AOI in longitude and latitude; across 180 degrees, continuous longitudes or a MultiPolygon split at
            180 (a polygon whose vertices jump across 180 is refused); a closed LineString is taken as its Polygon.
        startTime, stopTime : str, optional
            The time interval; a date 'YYYY-MM-DD' covers the whole day.
        flightDirection : str, optional
            'A' or 'ASCENDING', 'D' or 'DESCENDING'; None for both.
        platform : str or list, optional
            One platform name, a comma-separated string or a list, such as 'SENTINEL-1', 'SENTINEL-1C', 'ALOS-2' or
            'ALOS' (ALOS-1 PALSAR). ALOS-2 and ALOS cannot be mixed with other platforms. Default 'SENTINEL-1'.
        processingLevel : str, optional
            The catalog processing level; 'auto' is the burst level for Sentinel-1, 'RSLC' for NISAR, no filter for
            ALOS-2, L1.1 (SLC) for ALOS, and no filter for other platforms; 'L1.0' selects the ALOS raw products. An ALOS search is of one level: None (no filter) or a value
            naming both 'L1.0' and 'L1.1' raises ValueError, as raw and SLC products are never listed together.
            For Sentinel-1, 'RAW' (any case) lists the bursts with their RAW scenes (one row per burst, above); a
            list or a comma-separated string naming 'RAW' with another level raises ValueError. For NISAR, 'RRSD'
            (any case) lists the RSLC frames with their RRSD granules (one row per frame, above); a list or a
            comma-separated string naming 'RRSD' with another level raises ValueError.
            Default 'auto'.
        polarization : str, optional
            For Sentinel-1 the catalog filter, such as 'VV'. For ALOS-2 the products holding every named
            polarization: None or 'HH' keeps the HH and HH+HV products, 'HH+HV' or 'HV' the HH+HV products only.
            For ALOS the same rule (a PLR product holds HH, HV, VH and VV). Default None.
        beamMode : str, optional
            The catalog beam mode; 'auto' is IW for Sentinel-1, the 5-subswath ScanSAR products in HH and HH+HV for
            ALOS-2, FBS, FBD and PLR for the ALOS L1.1 and L1.0 products, and no filter for other platforms. An ALOS-2
            or ALOS product of another mode (or an ALOS product of another level), found with an explicit beamMode or
            processingLevel, is dropped with a WARNING
            (ASF.download does not support it). Default 'auto'.

        Returns
        -------
        geopandas.GeoDataFrame
            The catalog rows (Sentinel-1 bursts, ALOS-2 subswaths, ALOS-1 products, NISAR products) with their
            footprints, CRS EPSG:4326.

        Raises
        ------
        ValueError
            For a platform list that names ALOS-2 or ALOS and other platforms, an ALOS search with processingLevel
            None or naming both 'L1.0' and 'L1.1', a Sentinel-1 search naming 'RAW' with another processingLevel, a
            NISAR search naming 'RRSD' with another processingLevel, or an AOI that normalize_geometry refuses (a pole inside, wider than 180 degrees).

        Examples
        --------
        >>> ASF.search(geometry=AOI, startTime='2024-07-03', stopTime='2024-07-03', processingLevel='RAW')
        >>> ASF.search(geometry=AOI, startTime='2025-12-29', stopTime='2025-12-29', platform='NISAR', processingLevel='RRSD')
        >>> ASF.search(geometry=AOI, startTime='2016-01-01', stopTime='2023-12-31', flightDirection='D', platform='ALOS-2')
        >>> ASF.search(geometry=AOI, startTime='2006-01-01', stopTime='2011-12-31', flightDirection='A', platform='ALOS')
        >>> ASF.search(geometry=AOI, startTime='2006-01-01', stopTime='2011-12-31', platform='ALOS', processingLevel='L1.0')
        """
        import geopandas as gpd
        import shapely
        from shapely import affinity
        from .utils_grid import normalize_geometry

        # cover defined time interval
        if len(startTime)==10:
            startTime=f'{startTime} 00:00:01'
        if len(stopTime)==10:
            stopTime=f'{stopTime} 23:59:59'

        if flightDirection == 'D':
            flightDirection = 'DESCENDING'
        elif flightDirection == 'A':
            flightDirection = 'ASCENDING'

        # convert to a single geometry, its rows first moved into one frame across 180 degrees
        if isinstance(geometry, (gpd.GeoDataFrame, gpd.GeoSeries)):
            geometry = normalize_geometry(geometry).geometry.union_all()
        # convert closed linestring to polygon
        if geometry.geom_type == 'LineString' and geometry.coords[0] == geometry.coords[-1]:
            geometry = shapely.geometry.Polygon(geometry.coords)
        # any spelling across 180 degrees into the AOI's canonical frame (0..360 when it crosses 180)
        geometry = normalize_geometry(geometry)
        if geometry.geom_type == 'Polygon':
            # force counterclockwise orientation.
            geometry = shapely.geometry.polygon.orient(geometry, sign=1.0)
        #print ('wkt', geometry.wkt)
        # the catalog requests: one per group of near parts of the AOI (the catalog joins the disjoint parts of one
        # request, _aoi_groups), a connected AOI as it is; a group across 180 as its part west of 180 and its part east of
        # 180 moved into -180..180 (the catalog reads one polygon or a MULTIPOLYGON across 180 the long way round)
        def split(geometry):
            parts = []
            for group in _aoi_groups(geometry):
                west, south, east, north = group.bounds
                if west >= 180.0:
                    parts.append(affinity.translate(group, xoff=-360.0))
                elif east > 180.0:
                    halves = [group.intersection(shapely.geometry.box(west, south, 180.0, north)),
                              affinity.translate(group.intersection(shapely.geometry.box(180.0, south, east, north)),
                                                 xoff=-360.0)]
                    parts += [shapely.geometry.polygon.orient(p, sign=1.0) if p.geom_type == 'Polygon' else p
                              for p in halves if not p.is_empty]
                else:
                    parts.append(group)
            return parts
        parts = split(geometry)

        # one platform name, a comma-separated string or a list; the catalog takes several as a comma-separated string
        from .utils_S1 import S1_PLATFORMS, platform_names, raw_rows
        names = platform_names(platform) if platform else []
        alos2 = [name for name in names if name.upper() == 'ALOS-2']
        if alos2 and len(alos2) != len(names):
            raise ValueError(f'ALOS-2 is searched alone: platform={platform!r} names other platforms too.')
        alos1 = [name for name in names if name.upper() == 'ALOS']
        if alos1 and len(alos1) != len(names):
            raise ValueError(f'ALOS is searched alone: platform={platform!r} names other platforms too.')
        sentinel1 = bool(names) and all(name.upper() in S1_PLATFORMS for name in names)
        nisar = bool(names) and all(name.upper() == 'NISAR' for name in names)
        # 'auto' is the burst level of every Sentinel-1 platform name; ALOS-2 has no processing level in the catalog;
        # ALOS-1 is the L1.1 (SLC) level; NISAR is the RSLC level (the products ASF.download takes); any other platform
        # is not filtered (as beamMode 'auto'): the word 'auto' itself is no catalog level and matches no product
        if isinstance(processingLevel, str) and processingLevel=='auto':
            if sentinel1:
                processingLevel = asf_search.PRODUCT_TYPE.BURST
            elif alos1:
                processingLevel = 'L1.1'
            elif nisar:
                processingLevel = 'RSLC'
            else:
                processingLevel = None
        # ALOS: raw (L1.0) and SLC (L1.1) products are never listed together
        if alos1:
            levels = [] if processingLevel is None else \
                [processingLevel] if isinstance(processingLevel, str) else list(processingLevel)
            levels = {level.strip().upper() for name in levels for level in str(name).split(',')} - {''}
            if not levels or {'L1.0', 'L1.1'} <= levels:
                raise ValueError(f"ALOS is searched at one level: processingLevel='L1.1' (SLC) or 'L1.0' (raw), "
                                 f"not {processingLevel!r}.")
        # Sentinel-1 RAW: the bursts and the RAW scenes are searched, one row per burst in the RAW scene holding it
        s1raw = False
        if sentinel1 and processingLevel is not None:
            levels = [processingLevel] if isinstance(processingLevel, str) else list(processingLevel)
            levels = {level.strip().upper() for name in levels for level in str(name).split(',')} - {''}
            if 'RAW' in levels:
                if levels != {'RAW'}:
                    raise ValueError("Sentinel-1 RAW is searched alone: processingLevel='RAW'")
                s1raw = True
        # NISAR RRSD: the RSLC frames and the RRSD granules are searched, one row per frame, its main granule
        nisarraw = False
        if nisar and processingLevel is not None:
            levels = [processingLevel] if isinstance(processingLevel, str) else list(processingLevel)
            levels = {level.strip().upper() for name in levels for level in str(name).split(',')} - {''}
            if 'RRSD' in levels:
                if levels != {'RRSD'}:
                    raise ValueError("NISAR RRSD is searched alone: processingLevel='RRSD'")
                nisarraw = True
        # 'auto' is IW for Sentinel-1, the 5-subswath ScanSAR products (WBD: HH+HV, WBS: HH) for ALOS-2 and for ALOS-1
        # the stripmap modes FBS, FBD and PLR of the SLC or of the raw products
        if isinstance(beamMode, str) and beamMode=='auto':
            beamMode = 'IW' if sentinel1 else 'WBD,WBS' if alos2 else 'FBS,FBD,PLR' if alos1 else None

        def merge(requests):
            if len(requests) == 1:
                return requests[0]
            # the rows of the parts merged by fileID, unchanged (a product on 180, or one that reaches two sites, is
            # listed by several)
            merged = {}
            for feature in (f for request in requests for f in request):
                merged.setdefault(feature['properties'].get('fileID'), feature)
            return list(merged.values())

        # search bursts; the ALOS-2 and ALOS-1 polarizations are filtered on the rows (the catalog's 'HH+HV' filter
        # returns no ALOS-2 product; for ALOS-1 it matches the whole value)
        requests = [[product.geojson() for product in asf_search.search(
            start=startTime,
            end=stopTime,
            flightDirection=flightDirection,
            intersectsWith=part.wkt,
            platform=','.join(names) if names else platform,
            processingLevel=asf_search.PRODUCT_TYPE.BURST if s1raw else 'RSLC' if nisarraw else processingLevel,
            polarization=None if (alos2 or alos1) else polarization,
            beamMode=beamMode,
        )] for part in parts]
        features = merge(requests)
        if sentinel1:
            # the track of a Sentinel-1 burst is checked against the relative orbit of its absolute orbit
            # (utils_S1.relative_orbit, ESA's SAR Mission Performance Cluster formula, https://sar-mpc.eu/about/faq/).
            # The catalog's pathNumber and the track of its fullBurstID each are wrong on some passes (measured
            # 2026-12-21): S1A orbits 64734, 64735 and 64741 (2026-05-29/30) carry the pathNumber of another track, and
            # S1C orbit 8258 (2026-06-25) lists two track-110 bursts with track-37 fullBurstIDs, besides their own.
            # The catalog gives a burst the absolute orbit of its slice, which does not change at the ascending node,
            # while the burst ID does: the bursts after the node in a slice name the next track (measured 2026-12-21,
            # S1A orbit 61368 of 2025-10-10: 046_098804, then 047_098805 to 047_098813, all with orbit 61368 and
            # pathNumber 46). A burst whose fullBurstID track is its relative orbit or the next one is kept and takes
            # pathNumber = that track; any other is dropped. Without a relative orbit (an unknown platform, no orbit) a
            # burst keeps the track of its fullBurstID, unchecked.
            from .utils_S1 import relative_orbit
            kept, dropped, differ, unchecked = [], [], [], []
            for feature in features:
                props = feature['properties']
                burst = props.get('burst')
                fullBurstID = burst.get('fullBurstID') if isinstance(burst, dict) else None
                if not fullBurstID:
                    kept.append(feature)
                    continue
                track = int(fullBurstID.split('_')[0])
                rel = relative_orbit(props.get('platform'), props.get('orbit'), props.get('startTime'))
                if rel is None:
                    unchecked.append(props.get('sceneName'))
                elif track not in (rel, rel % 175 + 1):
                    dropped.append(props.get('sceneName'))
                    continue
                elif props.get('pathNumber') is not None and int(props['pathNumber']) != track:
                    differ.append((props.get('sceneName'), props['pathNumber'], track))
                kept.append(dict(feature, properties=dict(props, pathNumber=track)))
            features = kept
            if dropped:
                shown = ', '.join(dropped[:10]) + (' ...' if len(dropped) > 10 else '')
                print(f'WARNING: {len(dropped)} Sentinel-1 bursts are dropped: their fullBurstID names another track '
                      f'than the relative orbit of their absolute orbit (ESA MPC formula) or the next one ({shown}).')
            if differ:
                name, catalog, track = differ[0]
                print(f'WARNING: {len(differ)} Sentinel-1 bursts have a catalog pathNumber unlike the track of their '
                      f'fullBurstID, which is taken ({name}: pathNumber {catalog}, fullBurstID track {track} ...).')
            if unchecked:
                print(f'WARNING: {len(unchecked)} Sentinel-1 bursts keep the track of their fullBurstID unchecked: no '
                      f'relative orbit of their platform and absolute orbit ({unchecked[0]} ...).')
        if nisarraw:
            import pandas as pd
            features = ASF._nisar_latest(features)
            # the RRSD granules of the same AOI, every polarization and flight direction (a granule has that of its start and
            # runs on over the turn of the orbit), the interval widened by 15 min each side
            widen = pd.Timedelta(minutes=15)
            raws = merge([[product.geojson() for product in asf_search.search(
                start=(pd.Timestamp(startTime) - widen).isoformat(),
                end=(pd.Timestamp(stopTime) + widen).isoformat(),
                intersectsWith=part.wkt,
                platform=','.join(names) if names else platform,
                processingLevel='RRSD',
                polarization=None,
                beamMode=beamMode,
            )] for part in parts])
            from .utils_nisar import raw_rows
            return raw_rows(features, raws)
        if s1raw:
            import pandas as pd
            # the RAW scenes, geometrically: the catalog footprint of a RAW scene is narrower than its swath, so the
            # AOI is widened on the ground by S1RAW_AOI_KM (the largest measured distance of a burst outside the
            # footprint of its RAW slice) before it is split at 180 as above; one request per part, the interval
            # widened by 60 s each side (a slice holding a burst can start before it), every polarization; no
            # platform: at the RAW level the catalog answers a family name (SENTINEL-1) or a list of satellites
            # (comma-separated or repeated, in any order) with the S1A products only, and no platform with every
            # satellite's (IW RAW products are Sentinel-1 only); each burst takes a slice of its own satellite (raw_rows)
            widen = pd.Timedelta(seconds=60)
            raws = merge([[product.geojson() for product in asf_search.search(
                start=None if startTime is None else (pd.Timestamp(startTime) - widen).isoformat(),
                end=None if stopTime is None else (pd.Timestamp(stopTime) + widen).isoformat(),
                flightDirection=flightDirection,
                intersectsWith=part.wkt,
                platform=None,
                processingLevel='RAW',
                polarization=None,
                beamMode=beamMode,
            )] for part in split(_s1raw_aoi(geometry))])
            return raw_rows(features, raws)
        if alos1:
            return ASF._alos1_rows(features, polarization)
        if alos2:
            import re
            # the products ASF.download takes: the 5-subswath ScanSAR products in HH (WBS) and HH+HV (WBD)
            supported = [f for f in features
                         if re.match(r'^ALOS2\d{9}-\d{6}-(WBD|WBS)[RL]1\.1__[AD]$', f['properties'].get('fileID') or '')]
            if len(supported) < len(features):
                print(f'WARNING: {len(features) - len(supported)} ALOS-2 products other than the 5-subswath ScanSAR '
                      f'products in HH or HH+HV are dropped (ASF.download does not support them).')
            if polarization is not None:
                requested = [polarization] if isinstance(polarization, str) else list(polarization)
                requested = {p.strip().upper() for name in requested for p in name.replace(',', '+').split('+')}
                def held(f):
                    pols = f['properties'].get('polarization') or []
                    pols = pols.replace(',', '+').split('+') if isinstance(pols, str) else pols
                    return requested <= {p.strip().upper() for p in pols}
                supported = [f for f in supported if held(f)]
            return ASF._alos2_subswath_rows(supported, geometry)
        # NISAR: per acquisition the most recent production product (the versions are written to the same file)
        if nisar:
            features = ASF._nisar_latest(features)
        gdf = gpd.GeoDataFrame.from_features(features, crs="EPSG:4326")
        if 'burst' in gdf.columns:
            gdf['fullBurstID'] = gdf['burst'].apply(lambda b: b['fullBurstID'])
        return gdf

    @staticmethod
    def plot(bursts, ax=None, figsize=None):
        """
        Plot the burst footprints of a search on a map, one outline colour per flight direction (orange ascending,
        cyan descending) and one legend entry per direction, date and path.

        The legend also holds a red 'AOI' entry; the AOI itself is not drawn, the caller plots it on the same axes.

        Parameters
        ----------
        bursts : geopandas.GeoDataFrame
            The rows of ASF.search() with the columns startTime, flightDirection, pathNumber and the footprints.
            The columns 'date' and 'label' are added to it in place.
        ax : matplotlib.axes.Axes, optional
            The axes to draw on. Default None creates a figure.
        figsize : tuple of float, optional
            The size of the created figure, when ax is None. Default None (matplotlib's).

        Returns
        -------
        None

        Examples
        --------
        >>> bursts = ASF.search(geometry=AOI, startTime='2024-07-03', stopTime='2024-07-03')
        >>> ASF.plot(bursts, figsize=(8, 6))
        """
        import pandas as pd
        import matplotlib
        import matplotlib.pyplot as plt

        bursts['date'] = pd.to_datetime(bursts['startTime']).dt.strftime('%Y-%m-%d')
        bursts['label'] = bursts.apply(lambda rec: f"{rec['flightDirection'].replace('E','')[:3]} {rec['date']} [{rec['pathNumber']}]", axis=1)
        unique_labels = sorted(bursts['label'].unique())
        unique_paths = sorted(bursts['pathNumber'].astype(str).unique())
        colors = {label[-4:-1]: 'orange' if label[0] == 'A' else 'cyan' for i, label in enumerate(unique_labels)}
        if ax is None:
            fig, ax = plt.subplots(figsize=figsize)
        for label, group in bursts.groupby('label'):
            group.plot(ax=ax, edgecolor=colors[label[-4:-1]], facecolor='none', linewidth=1, alpha=1, label=label)
        burst_handles = [matplotlib.lines.Line2D([0], [0], color=colors[label[-4:-1]], lw=1, label=label) for label in unique_labels]
        aoi_handle = matplotlib.lines.Line2D([0], [0], color='red', lw=1, label='AOI')
        handles = burst_handles + [aoi_handle]
        ax.legend(handles=handles, loc='upper right')
        ax.set_title('Sentinel-1 Burst Footprints')
        ax.set_xlabel('Longitude')
        ax.set_ylabel('Latitude')
