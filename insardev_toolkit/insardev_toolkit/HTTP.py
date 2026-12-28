# ----------------------------------------------------------------------------
# insardev_toolkit
#
# This file is part of the InSARdev project: https://github.com/AlexeyPechnikov/InSARdev
#
# Copyright (c) 2025, Alexey Pechnikov
#
# See the LICENSE file in the insardev_toolkit directory for license terms.
# ----------------------------------------------------------------------------
import io
import os
import re
import requests
import zipfile
import shutil
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from tqdm.auto import tqdm


class _NoAuth(requests.auth.AuthBase):
    """
    The authentication of a _NetrcFreeSession: only the login the caller writes into the URL (https://user:password@host/),
    never one of ~/.netrc. A session with an auth never looks up ~/.netrc for a request (requests reads it only for a
    session and a request without one), and the environment's proxies still apply. requests takes the login of the URL
    for the same requests only, so it is applied here.
    """

    def __call__(self, request):
        """
        The request, with the login of its own URL as basic auth when the URL holds one and the request carries no
        Authorization header (a token of the session is kept). A redirect to another host drops the header (rebuild_auth).

        Parameters
        ----------
        request : requests.PreparedRequest
            The request.

        Returns
        -------
        requests.PreparedRequest

        Examples
        --------
        >>> _NoAuth()(requests.Request('GET', 'https://ersorbits.insar.dev/').prepare()).url
        'https://ersorbits.insar.dev/'
        """
        username, password = requests.utils.get_auth_from_url(request.url)
        if (username or password) and 'Authorization' not in request.headers:
            return requests.auth.HTTPBasicAuth(username, password)(request)
        return request


class _NetrcFreeSession(requests.Session):
    """
    The HTTP session of the toolkit: it never reads ~/.netrc. The toolkit has two routes, the cache proxies
    without credentials and the direct downloads with the credentials the caller gives; requests on its own would add the login
    of a netrc entry (also of a 'default' one) to any request without an auth. Its auth (_NoAuth) skips the netrc lookup of
    every request, and rebuild_auth that of every redirect (requests reads the netrc entry of the redirect's host there
    whatever the session's auth). The environment's proxies and CA bundle apply as usual.
    """

    def __init__(self):
        """
        A new session with no credentials.

        Examples
        --------
        >>> _NetrcFreeSession().auth is not None
        True
        """
        super().__init__()
        self.auth = _NoAuth()

    def rebuild_auth(self, prepared_request, response):
        """
        On a redirect, drop the Authorization header when the host changes, as requests does, and never add one from
        ~/.netrc.

        Parameters
        ----------
        prepared_request : requests.PreparedRequest
            The redirected request.
        response : requests.Response
            The redirect answer.

        Returns
        -------
        None

        Examples
        --------
        >>> _NetrcFreeSession().rebuild_auth(prepared_request, response)
        """
        headers = prepared_request.headers
        if 'Authorization' in headers and self.should_strip_auth(response.request.url, prepared_request.url):
            del headers['Authorization']


# the login of a URL in a text (https://user:password@host/)
_URL_LOGIN = re.compile(r'(://)[^\s/]*@')


def _shown(text):
    """
    A text without the logins of its URLs, for the messages that name a URL.

    Parameters
    ----------
    text : str
        The text, such as a URL.

    Returns
    -------
    str

    Examples
    --------
    >>> _shown('download of https://user:password@example.invalid/file.zip')
    'download of https://example.invalid/file.zip'
    """
    return _URL_LOGIN.sub(r'\1', text)


def _one_request(method, url, **kwargs):
    """
    One request over a new _NetrcFreeSession, as requests.request makes it over a new plain session.

    Parameters
    ----------
    method : str
        The HTTP method.
    url : str
        The URL.
    **kwargs
        The arguments of requests.Session.request.

    Returns
    -------
    requests.Response
        The answer.

    Examples
    --------
    >>> _one_request('GET', 'https://ersorbits.insar.dev/ERS2/no_orbit.csv', timeout=(10, 30))
    """
    with _NetrcFreeSession() as session:
        return session.request(method, url, **kwargs)


def http_get(url, **kwargs):
    """
    requests.get without the netrc lookup (_NetrcFreeSession).

    Parameters
    ----------
    url : str
        The URL.
    **kwargs
        The arguments of requests.get.

    Returns
    -------
    requests.Response
        The answer.

    Examples
    --------
    >>> http_get('https://ersorbits.insar.dev/ERS2/no_orbit.csv', timeout=(10, 30))
    """
    return _one_request('GET', url, **kwargs)


def http_head(url, **kwargs):
    """
    requests.head without the netrc lookup (_NetrcFreeSession); redirects are followed only on request, as there.

    Parameters
    ----------
    url : str
        The URL.
    **kwargs
        The arguments of requests.head.

    Returns
    -------
    requests.Response
        The answer.

    Examples
    --------
    >>> http_head('https://ersorbits.insar.dev/ERS2/no_orbit.csv', timeout=(10, 30))
    """
    kwargs.setdefault('allow_redirects', False)
    return _one_request('HEAD', url, **kwargs)


def http_post(url, **kwargs):
    """
    requests.post without the netrc lookup (_NetrcFreeSession).

    Parameters
    ----------
    url : str
        The URL.
    **kwargs
        The arguments of requests.post.

    Returns
    -------
    requests.Response
        The answer.

    Examples
    --------
    >>> http_post('https://example.invalid/search', data={'output': 'geojson'}, timeout=(10, 30))
    """
    return _one_request('POST', url, **kwargs)


def _session_view(session, **attributes):
    """
    A session of the same class that shares the headers, the cookies and the connections of another one.

    Parameters
    ----------
    session : requests.Session
        The session, not changed.
    **attributes
        The attributes that differ in the new session.

    Returns
    -------
    requests.Session

    Examples
    --------
    >>> _session_view(_NetrcFreeSession(), trust_env=False).trust_env
    False
    """
    view = object.__new__(type(session))
    vars(view).update(vars(session))
    vars(view).update(attributes)
    return view


def session_get(session):
    """
    The get of a session the caller gives, which sends the session's own login and never one of ~/.netrc.

    requests looks up ~/.netrc in two places: for a request without an auth, and in rebuild_auth for the host of every
    redirect, whatever the session's auth. The first gets the auth of the session or none (_NoAuth); the redirects keep the
    rule of the session's class for its own Authorization header, run without the lookup (trust_env off for this step
    only, so the environment's proxies and CA bundle still apply). The caller's session is not changed.

    Parameters
    ----------
    session : requests.Session
        The session.

    Returns
    -------
    callable
        The get method.

    Examples
    --------
    >>> session_get(_NetrcFreeSession())
    """
    if isinstance(session, _NetrcFreeSession) or not isinstance(session, requests.Session):
        return session.get
    return _session_view(session, auth=session.auth or _NoAuth(),
                         rebuild_auth=_session_view(session, trust_env=False).rebuild_auth).get


def refuse_password(session):
    """
    Raise for a session that sends a user name and password (basic or digest auth): they never go to a cache proxy. A
    session with a token (Authorization: Bearer) or with no login passes.

    Parameters
    ----------
    session : requests.Session
        The session the caller gives.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        The session sends a user name and password.

    Examples
    --------
    >>> refuse_password(_NetrcFreeSession())
    """
    auth = getattr(session, 'auth', None)
    header = (getattr(session, 'headers', None) or {}).get('Authorization', '')
    if isinstance(header, bytes):
        header = header.decode('latin-1')
    if (isinstance(auth, (tuple, list, requests.auth.HTTPBasicAuth, requests.auth.HTTPDigestAuth))
            or header.lower().startswith(('basic', 'digest'))):
        raise ValueError('the session sends a user name and password, which are never sent to a cache proxy: give the '
                         'account to the constructor for the direct download.')


class HTTPRangeReader(io.RawIOBase):
    """
    A RawIOBase wrapper that does HTTP Range requests on demand,
    reusing a single Session + HTTPAdapter for keep-alive and retries,
    and feeding a tqdm bar as it reads.

    Every range is read by resumed() into the caller's buffer, one network read at a time, and cut when the
    transfer stays slower than min_rate; a range that fails so, or in any other way a retry can change (final()),
    keeps the bytes it brought and asks for the bytes it does not have yet on a new connection; retries counts only
    the attempts that brought no byte (attempts without a byte). The first request (HEAD, the size and the name of the
    file) is repeated in the same way: up to retries attempts, timeout_second seconds apart, and a failure that a retry
    cannot change raises at once.
    """
    def __init__(self, url: str, max_retries=3, backoff=0.5, retries: int = 30, timeout_second: float = 3,
                 timeout=(10, 300), min_rate='100KB', min_rate_window: float = 60):
        import time
        # no bar of its own: the caller sets one (unzip), and close() closes it
        self.bar = None
        self.url = url
        self.retries, self.timeout_second, self.timeout = retries, timeout_second, timeout
        self.min_rate, self.min_rate_window = min_rate, min_rate_window
        # a negative retries raises before any request
        n, empty = attempts(retries), 0
        # fetch total size once
        while True:
            try:
                head = send(http_head, url, allow_redirects=True, timeout=timeout)
                break
            except Exception as e:
                empty += 1
                stop = final(e)
                if stop or empty >= n:
                    print(f'ERROR: size request attempt {empty}/{n} failed{" (not retried)" if stop else ""} '
                          f'for {_shown(url)}: {returned(e) or e}')
                    raise
                time.sleep(timeout_second)
        self.total_size = int(head.headers.get("Content-Length", 0))
        # the read limit: no range reaches at or past it (unzip sets it to the end of a run of members)
        self.limit = self.total_size
        # the file name the server gives (Content-Disposition), else the last part of the URL
        self.name = os.path.basename(url)
        for item in head.headers.get("Content-Disposition", "").split(";"):
            key, sep, value = item.partition("=")
            if sep and key.strip().lower() == "filename" and value.strip().strip('"'):
                self.name = value.strip().strip('"')
        self.pos = 0

        # set up session + retries
        self.session = _NetrcFreeSession()
        retry = Retry(
            total=max_retries,
            backoff_factor=backoff,
            status_forcelist=[500, 502, 503, 504],
        )
        adapter = HTTPAdapter(max_retries=retry, pool_connections=1, pool_maxsize=1)
        self.session.mount("https://", adapter)
        self.session.mount("http://", adapter)

    def readinto(self, b: bytearray) -> int:
        """
        Read the range from the current position into b: len(b) bytes, or fewer at the read limit, by resumed() into
        b itself. Every request is 'Range: bytes=<first>-<last>' for the bytes still missing, answered 206 with a
        Content-Range from <first> (range_served()): a retry asks only for the bytes the range does not have yet, and
        retries counts only the attempts that brought no byte. The bar counts every byte as it arrives.
        """
        limit = min(self.limit, self.total_size)
        if self.pos >= limit:
            return 0
        pos = self.pos
        length = min(len(b), limit - pos)

        def request(done):
            first, last = pos + done, pos + length - 1
            response = send(self.session.get, self.url, headers={"Range": f"bytes={first}-{last}"}, stream=True,
                            timeout=self.timeout)
            try:
                return response, range_served(response, first, last, self.url)
            except BaseException:
                response.close()
                raise

        view = memoryview(b).cast('B')
        resumed(f'download of {self.url} bytes {pos}..{pos + length}', length, request, self.retries,
                self.timeout_second, self.min_rate, self.min_rate_window,
                progress=None if self.bar is None else self.bar.update, into=view[:length], quiet=True)
        self.pos += length
        return length

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.total_size + offset
        else:
            raise ValueError("Invalid whence")
        self.pos = max(0, min(self.pos, self.total_size))
        return self.pos

    def tell(self):
        return self.pos

    def readable(self):
        return True

    def seekable(self):
        return True

    def close(self):
        # the bar its caller set, if any
        if self.bar is not None:
            self.bar.close()
        return super().close()

def unzip(url: str, target_dir: str|None = None, pattern: str|None = None, buffer_size: int = 64 << 20,
          retries: int = 30, timeout_second: float = 3, min_rate='100KB', min_rate_window: float = 60):
    """
    Stream-download unpacking remote ZIP content via HTTP Range requests.
    Skips already-extracted files. Each member is written under a temporary name and renamed when complete
    (utils_files.write_atomic): an interrupted unzip keeps the members it completed and leaves no partial member.
    Works well with large files on Zenodo not hummering the server.

    The members are read in blocks of at most buffer_size bytes (64 MiB) and written one block at a time. A member's part
    of the archive is from its header to the next header or the central directory; the selected members to extract whose
    parts follow each other (the directory entries between them included) are one run, read block after block, so that
    many small members come with one request, and no block reaches past the end of the run.
    The bar counts the selected members (already-extracted ones at once) and is named by the archive's file name.

    A range slower than min_rate (bytes per second over min_rate_window seconds, a size string such as '100KB' or
    a number), or failing in any other way a retry can change, keeps the bytes it brought and asks for the rest of
    the range, timeout_second seconds later; retries counts the attempts without a byte (HTTPRangeReader, resumed()).

    pattern=None extracts every member. A pattern is a shell-style pattern matched against each member's name in the zip
    (fnmatch.fnmatchcase: case-sensitive, and '*' also crosses '/', so 'InSAR/Envisat/*' takes every member below that
    folder); a member or directory entry that does not match is skipped before any byte of it is read. A pattern that
    matches no member raises ValueError before any member is written.

    Examples
    --------
    >>> unzip('https://zenodo.org/api/records/5138190/files/InSAR_Results.zip/content', 'data/paper', pattern='InSAR/Envisat/*')
    """
    if target_dir is None:
        target_dir = os.path.basename(url).split('.')[0]
    else:
        target_dir = os.path.expanduser(target_dir)
    os.makedirs(target_dir, exist_ok=True)

    from .utils_files import write_atomic
    raw = HTTPRangeReader(url, retries=retries, timeout_second=timeout_second,
                          min_rate=min_rate, min_rate_window=min_rate_window)
    # buffer_size: the block of the scene downloads (64 MiB), one range request per block; Zenodo answers the first
    # byte of a range after 2-4 s (measured 2026-12-04), so the 4 MiB ranges spent most of the time waiting
    buf = io.BufferedReader(raw, buffer_size=buffer_size)

    # the reader closes with the bar on leaving, also on an error
    with raw, zipfile.ZipFile(buf) as zf:
        entries = zf.infolist()
        # skip macOS metadata folder contents
        # it is empty and useless but requires extra long time to extract
        members = [info for info in entries if not info.filename.startswith("__MACOSX/")]
        if pattern is not None:
            from fnmatch import fnmatchcase
            # the members that do not match are skipped before any byte of them is read
            members = [info for info in members if fnmatchcase(info.filename, pattern)]
            if not members:
                raise ValueError(f"unzip: no member of {_shown(url)} matches {pattern!r}")

        # the part of the archive of a member: from its header to the next header of any entry (directories and
        # __MACOSX/ included), else to the central directory
        from bisect import bisect_right
        offsets = sorted(info.header_offset for info in entries)

        def part_end(info):
            i = bisect_right(offsets, info.header_offset)
            return offsets[i] if i < len(offsets) else zf.start_dir

        # the bar of the selected members; the reads of the zip directory above are not counted
        raw.bar = tqdm(total=sum(part_end(info) - info.header_offset for info in members),
                       unit="B", unit_scale=True, unit_divisor=1024, desc=raw.name)

        # in the order of the archive, the end of the run of every member to read, by the start of its part: a run is
        # followed from its last member back, and a directory entry belongs to the run that follows it
        members.sort(key=lambda info: info.header_offset)
        run_ends = {}
        for info in reversed(members):
            start, end = info.header_offset, part_end(info)
            out_path = os.path.join(target_dir, info.filename)
            if info.is_dir():
                if end in run_ends:
                    run_ends[start] = run_ends[end]
            elif not (os.path.exists(out_path) and os.path.getsize(out_path) == info.file_size):
                run_ends[start] = run_ends.get(end, end)

        # the end of the run being read
        reading = 0
        for info in members:
            start = info.header_offset
            out_path = os.path.join(target_dir, info.filename)
            # create empty directories listed in zip
            if info.is_dir():
                os.makedirs(out_path, exist_ok=True)
            # a directory, or a member already extracted and complete: its part is counted at once, or, for a directory
            # inside the run, as the run is read
            if info.is_dir() or start not in run_ends:
                if start >= reading:
                    raw.bar.update(part_end(info) - start)
                continue

            # extract creating non-empty unlisted directories for all files
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            # no range reaches past the run: its blocks are min(buffer_size, rest of the run)
            raw.limit = reading = run_ends[start]
            with zf.open(info) as src:
                def write(tmp):
                    # one block at a time
                    with open(tmp, "wb") as dst:
                        shutil.copyfileobj(src, dst, length=buffer_size)
                write_atomic(out_path, write)

class NotFound(Exception):
    """A resource that does not exist, as the server states or as the delivered product shows (an archive without
    a file it must hold), which a retry cannot change (final())."""


class ProxyStatusError(requests.exceptions.ProxyError):
    """A proxy answered the request for an HTTPS tunnel (CONNECT) with an HTTP error status: status_line is its
    answer, such as '407 Proxy Authentication Required'."""

    def __init__(self, *args, status_line=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.status_line = status_line


# The HTTP error statuses that a retry cannot change: a bad request, a missing or refused authorization (407: of a
# proxy), no such resource, a method, state or content that the server does not accept. 408 (request timeout), 429
# (too many requests) and the 5xx server errors are temporary and retried, as every other status is.
FINAL_STATUS = (400, 401, 403, 404, 405, 407, 409, 410, 422)
# the start of the OSError text that http.client raises when a proxy answers the HTTPS tunnel request (CONNECT) with
# an HTTP status, followed by the status line of the proxy; requests wraps that OSError into its ProxyError
_TUNNEL_FAILED = 'Tunnel connection failed: '
# the longest message of an answer that is shown, in characters, and the most bytes of a body read for it
MESSAGE_LENGTH = 200
_MESSAGE_BYTES = 65536
# the fields of a JSON answer that hold its message, in the order they are taken, as the servers send them: message
# (the CDSE catalogue in its 'detail' object, the ASF burst service), msg (the items of the 'detail' list of the CDSE
# catalogue), detail (the CDSE catalogue), report (the ASF catalogue in its 'error' object), error_description and
# error (the CDSE token service)
_MESSAGE_FIELDS = ('message', 'msg', 'detail', 'report', 'error_description', 'error')


def status_line(response) -> str:
    """The status line that a server or proxy returned, such as '503 Service Unavailable'."""
    reason = response.reason
    if isinstance(reason, bytes):
        try:
            reason = reason.decode('utf-8')
        except UnicodeDecodeError:
            reason = reason.decode('iso-8859-1')
    return f'{response.status_code} {reason or ""}'.strip()


def _json_message(value):
    """The message of a parsed JSON answer: a string, the first of _MESSAGE_FIELDS of an object that holds one, or
    the messages of a list joined by '; '; None when it holds none."""
    if isinstance(value, str):
        return value.strip() or None
    if isinstance(value, dict):
        for key in _MESSAGE_FIELDS:
            text = _json_message(value.get(key))
            if text:
                return text
        return None
    if isinstance(value, list):
        return '; '.join(filter(None, map(_json_message, value))) or None
    return None


def message(response):
    """
    The error message that a server or a proxy returned in the body of its answer, whitespace collapsed and cut to
    MESSAGE_LENGTH characters: the message field of a JSON body (_MESSAGE_FIELDS), or the text of a plain-text
    body.

    Returns
    -------
    str or None
        The message; None when the answer carries none: an HTML or XML page, a JSON body without a message field,
        an empty or binary body, or a body that cannot be read.
    """
    import json
    body = b''
    try:
        for chunk in response.iter_content(8192):
            body += chunk
            if len(body) >= _MESSAGE_BYTES:
                break
    except (requests.RequestException, OSError):
        return None
    try:
        text = body.decode('utf-8-sig').strip()
    except UnicodeDecodeError:
        return None
    if not text:
        return None
    try:
        data = json.loads(text) if 'json' in response.headers.get('Content-Type', '').lower() or text[0] in '{[' \
            else text
    except ValueError:
        # not JSON: the text itself
        data = text
    if data is not text:
        text = _json_message(data)
        if text is None:
            return None
    elif text.startswith('<'):
        # an HTML or XML page
        return None
    text = ' '.join(text.split())
    if not text.isprintable():
        return None
    return text if len(text) <= MESSAGE_LENGTH else text[:MESSAGE_LENGTH - 3].rstrip() + '...'


def reply(response) -> str:
    """What a server or a proxy returned for a failed request: the message of its answer (message()), or its status
    line (status_line()) when the answer carries none."""
    return message(response) or status_line(response)


def _tunnel_status(error):
    """The status line that a proxy answered the HTTPS tunnel request (CONNECT) with, taken whole from the OSError
    of http.client inside the requests ProxyError, such as "501 Unsupported method ('CONNECT')"; None for a proxy
    that is not reached."""
    seen, todo = set(), [error]
    while todo:
        e = todo.pop()
        if not isinstance(e, BaseException) or id(e) in seen:
            continue
        seen.add(id(e))
        text = str(e)
        if isinstance(e, OSError) and text.startswith(_TUNNEL_FAILED):
            return text[len(_TUNNEL_FAILED):].strip() or None
        todo += [arg for arg in e.args if isinstance(arg, BaseException)]
        todo += [getattr(e, 'reason', None), e.__cause__, e.__context__]
    return None


def answer(error):
    """
    The status line that a server or a proxy returned for a failed request, such as '503 Service Unavailable': of
    an HTTP error status (requests.HTTPError with its response), or of a proxy that answered the HTTPS tunnel
    request with an HTTP status (ProxyStatusError, or the requests ProxyError it is made from).

    Returns
    -------
    str or None
        The status line; None when nothing was returned (no connection, DNS failure, timeout) and for every other
        error.
    """
    if isinstance(error, ProxyStatusError):
        return error.status_line
    if isinstance(error, requests.exceptions.ProxyError):
        return _tunnel_status(error)
    if isinstance(error, requests.HTTPError) and error.response is not None:
        return status_line(error.response)
    return None


def returned(error):
    """
    What a server or a proxy returned for a failed request, as its error shows it: the message of the answer or its
    status line (reply()) of an HTTP error status raised by http_error(), and the status line of a proxy that
    answered the HTTPS tunnel request with an HTTP status (ProxyStatusError).

    Returns
    -------
    str or None
        None when nothing was returned (no connection, DNS failure, timeout) and for every other error.
    """
    if isinstance(error, ProxyStatusError):
        return error.status_line
    if isinstance(error, requests.HTTPError):
        return getattr(error, 'reply', None)
    return None


def http_error(response, what):
    """
    requests.HTTPError of the response, with the message '<what>: <reply>', where reply is the message the server
    or proxy returned in its answer, or its status line when it returned none (reply()), also kept as the attribute
    reply of the error. The response is closed: a streamed one would hold its connection.
    """
    text = reply(response)
    response.close()
    error = requests.HTTPError(f'{_shown(what)}: {text}', response=response)
    error.reply = text
    return error


def raise_for_status(response, what):
    """Raise http_error(response, what) for an HTTP error status (400 to 599)."""
    if 400 <= response.status_code < 600:
        raise http_error(response, what)


def send(method, url, *args, what=None, check=True, **kwargs):
    """
    method(url, *args, **kwargs), such as http_get or session.head, with a failed answer raised as the
    message '<what>: <reply>' (what: the URL by default), where reply is the message the server or proxy returned
    (reply()), such as 'https://s1-cache-cdse.insar.dev/<uuid>: CDSE error: 404 Not Found ...': an HTTP error
    status (400 to 599) raises requests.HTTPError with the response, closed (check=False returns the response
    instead), and a proxy that answers the HTTPS tunnel request (CONNECT) with an HTTP status raises
    ProxyStatusError with its status line. A failure with no answer (no connection, DNS failure, timeout) raises as
    requests raises it.
    """
    try:
        response = method(url, *args, **kwargs)
    except requests.exceptions.ProxyError as e:
        line = answer(e)
        if line is None:
            raise
        raise ProxyStatusError(f'{_shown(what or url)}: {line}', status_line=line) from None
    if check:
        raise_for_status(response, what or url)
    return response


def final(error) -> bool:
    """
    Whether a failed request fails the same way on every retry, so that the downloaders of the toolkit raise it
    at once instead of retrying it.

    Final: an HTTP error status of FINAL_STATUS, also from a proxy that answers the HTTPS tunnel request with it
    (answer()), a URL that cannot be requested (no scheme, a scheme with no connection adapter, an invalid URL), a
    redirect loop, and NotFound (a resource that does not exist, such as an orbit index that does not list the
    orbit file). Everything else is temporary and retried: a server or proxy that is not reached (connection error,
    DNS failure, timeout), HTTP 408, 429 and 5xx (also from a proxy), and a body that cannot be used (it may be a
    truncated transfer).
    """
    if isinstance(error, (requests.HTTPError, requests.exceptions.ProxyError)):
        line = answer(error)
        return line is not None and int(line.split()[0]) in FINAL_STATUS
    return isinstance(error, (NotFound, requests.exceptions.MissingSchema, requests.exceptions.InvalidSchema,
                              requests.exceptions.InvalidURL, requests.exceptions.TooManyRedirects))


def attempts(retries: int) -> int:
    """
    The number of attempts of a request for the retries argument of the toolkit's downloaders: retries counts the
    attempts, the first one included, and 0 makes one attempt, as 1 does.

    Raises
    ------
    ValueError
        For a negative retries.
    """
    if retries < 0:
        raise ValueError(f'retries must be 0 or more, got {retries}')
    return max(retries, 1)


# body signatures of the payloads the downloaders fetch
MAGIC_ZIP = (b'PK\x03\x04',)
MAGIC_GZIP = (b'\x1f\x8b',)
MAGIC_TIFF = (b'II*\x00', b'MM\x00*')
MAGIC_HDF5 = (b'\x89HDF',)
MAGIC_IMAGE = (b'\x89PNG', b'\xff\xd8\xff', b'GIF8', b'RIFF')

_sessions = {}


def _session():
    """One keep-alive session per process and thread, reused by every fetch() call in it."""
    import threading
    key = (os.getpid(), threading.get_ident())
    if key not in _sessions:
        _sessions[key] = _NetrcFreeSession()
    return _sessions[key]


def iter_body(response, min_rate='100KB', min_rate_window: float = 60, progress=None):
    """
    The body of a response requested with stream=True, chunk by chunk as the network delivers it, cut when the
    transfer stays slower than min_rate. One network read (up to 64 KB) is held at a time, so a body of any size
    can be written as it arrives (download(), HTTPRangeReader); read_body() collects it for a body that is needed in
    memory anyway.

    A read timeout alone never fires while bytes keep arriving, however slowly, so a trickling transfer is cut by the
    rate check instead, made after every network read; the caller retries it, and closing the response drops the
    connection, so the next attempt starts a new one. The rate is measured from the first byte of the body: a
    server that stays silent before it, as a proxy does while it fetches the data upstream, is bounded by the read
    timeout of the request. A transfer that keeps the minimum rate is never cut, however long it takes.

    The body is decoded as it arrives. An answer with Content-Encoding: gzip is read as sent and decoded here
    (zlib.decompressobj(wbits=31), _inflate): urllib3's own decoder ends a cut gzip stream without an error, so a body
    cut where its framing does not show it (an answer ended by the server's close) would look complete; here the gzip
    member must end at the body's end, with no data after it, else IOError. Other encodings are decoded by urllib3,
    and only an uncoded body (no Content-Encoding, or identity) is compared with its Content-Length. The rate, progress
    and the chunks yielded count the decoded bytes.

    Parameters
    ----------
    response : requests.Response
        A response requested with stream=True, its body not read yet.
    min_rate : str or float, optional
        Minimum transfer rate in bytes per second, a size string such as '100KB' or a number, checked over each
        min_rate_window. Default '100KB'.
    min_rate_window : float, optional
        Seconds over which the rate is measured. Default 60.
    progress : callable, optional
        Called with the decoded byte count of every network read, such as the update of a progress bar.

    Yields
    ------
    bytes
        The next part of the body, decoded.

    Raises
    ------
    TimeoutError
        The transfer stays slower than min_rate.
    requests.RequestException
        A network read that fails, raised as requests raises it when it reads a body itself (Response.iter_content):
        a read timeout as requests.ConnectionError, a broken transfer, also a body that ends before its
        Content-Length, as requests.ChunkedEncodingError.
    IOError
        A body shorter than its Content-Length that the read did not report. A gzip answer whose gzip member has not
        ended at the body's end ('truncated body: the gzip stream ended before its end'), with data after its end
        ('gzip body: data after the end of the gzip member') or a gzip error ('gzip body: gzip error: ...').
    """
    import time
    import zlib
    from urllib3.exceptions import DecodeError, ProtocolError, ReadTimeoutError, SSLError

    if isinstance(min_rate, str):
        from dask.utils import parse_bytes
        min_rate = parse_bytes(min_rate)
    size = 0
    window_t = window_n = None
    # read1() returns what one network read brings, up to 64 KB, so the rate check never waits for
    # more; urllib3 before 2.0 has no read1() and its read() waits for the whole 64 KB
    read1 = getattr(response.raw, 'read1', None)
    # a gzip answer is read as sent and decoded here: urllib3's decoder ends a cut gzip stream without an error (it never
    # checks the member's end), so a body cut where its framing does not show it (a close-delimited answer) would look whole
    gzipped = response.headers.get('Content-Encoding', 'identity').strip().lower() in ('gzip', 'x-gzip')
    decoder = zlib.decompressobj(wbits=31) if gzipped else None

    def reads():
        # the decoded bytes of every network read
        while True:
            try:
                chunk = (read1(64 * 1024, decode_content=not gzipped) if read1
                         else response.raw.read(64 * 1024, decode_content=not gzipped))
            except ProtocolError as e:
                raise requests.exceptions.ChunkedEncodingError(e)
            except DecodeError as e:
                raise requests.exceptions.ContentDecodingError(e)
            except ReadTimeoutError as e:
                raise requests.exceptions.ConnectionError(e)
            except SSLError as e:
                raise requests.exceptions.SSLError(e)
            if not chunk:
                return
            if decoder is None:
                yield chunk
            else:
                yield from _inflate(decoder, chunk, 'gzip body')

    for chunk in reads():
        size += len(chunk)
        yield chunk
        if progress is not None:
            progress(len(chunk))
        now = time.monotonic()
        if window_t is None:
            # the rate is measured from the first byte, the silence before it is the read timeout's
            window_t, window_n = now, 0
            continue
        window_n += len(chunk)
        if now - window_t >= min_rate_window:
            rate = window_n / (now - window_t)
            if rate < min_rate:
                raise TimeoutError(f'transfer rate {rate / 1000:.1f} KB/s is below {min_rate / 1000:.0f} KB/s')
            window_t, window_n = now, 0
    if decoder is not None and not decoder.eof:
        # the body ended inside its gzip member: cut (the data after its end raised in _inflate)
        raise IOError('truncated body: the gzip stream ended before its end')
    # a decoded body has another length than the one announced
    encoding = response.headers.get('Content-Encoding', 'identity').lower()
    expected = response.headers.get('Content-Length')
    if expected is not None and encoding == 'identity' and size != int(expected):
        raise IOError(f'truncated body: {size} of {expected} bytes')


def read_body(response, min_rate='100KB', min_rate_window: float = 60, progress=None, limit=None) -> bytes:
    """
    The whole body of a response requested with stream=True, read by iter_body(): cut when the transfer stays
    slower than min_rate. For a body needed in memory anyway, such as a burst or a NISAR block; a body that is
    stored as a file is written from iter_body() as it arrives.

    A server may answer a range request with more bytes than the range, up to the whole file (HTTP allows it to
    ignore Range and answer 200), and this function would collect them all. With limit, the length of the range,
    the body is never read beyond it: an uncompressed body (no Content-Encoding, or identity) whose Content-Length
    is larger than limit raises before any byte is read, and any body raises as soon as its decoded bytes would pass
    limit, so at most one network read (64 KB, decoded) beyond limit is held. The Content-Length of a compressed
    body counts its compressed bytes, not the decoded ones the limit applies to, so it is not checked beforehand.

    Parameters
    ----------
    response, min_rate, min_rate_window, progress
        As iter_body().
    limit : int, optional
        Largest body accepted, in bytes; None reads the body to its end, whatever its length. Default None.

    Returns
    -------
    bytes
        The response body, transparently decoded.

    Raises
    ------
    IOError
        With limit: a body longer than limit ('range response longer than the <limit> bytes requested').
    Others as iter_body().
    """
    if limit is not None:
        # a compressed body announces its compressed length, the limit applies to the decoded bytes
        encoding = response.headers.get('Content-Encoding', 'identity').lower()
        expected = response.headers.get('Content-Length')
        if expected is not None and encoding == 'identity' and int(expected) > limit:
            raise IOError(f'range response longer than the {limit} bytes requested')
    body = bytearray()
    for chunk in iter_body(response, min_rate, min_rate_window, progress):
        if limit is not None and len(body) + len(chunk) > limit:
            raise IOError(f'range response longer than the {limit} bytes requested')
        body += chunk
    return bytes(body)


def _announced(response):
    """The Content-Length of an uncoded answer (no Content-Encoding, or identity) as a number; None for a compressed
    answer (its Content-Length counts the compressed bytes) and for an answer without a valid one."""
    encoding = response.headers.get('Content-Encoding', 'identity').lower()
    value = (response.headers.get('Content-Length') or '').strip()
    return int(value) if encoding == 'identity' and value.isdigit() else None


def served(response, length):
    """
    The bytes that an answer to a request for `length` bytes serves, for resumed(): the fewer bytes its uncoded
    Content-Length announces (a server may answer a part of what was asked), else length; a longer one is refused by
    resumed() before a byte of its body is read.

    Examples
    --------
    >>> served(requests.Response(), 16)
    16
    """
    announced = _announced(response)
    return announced if announced is not None and 0 < announced < length else length


def range_served(response, first, last, what):
    """
    The bytes that the answer to the request 'Range: bytes=<first>-<last>' serves from byte first, for resumed(): a 206
    whose Content-Range starts at first and ends at most at last serves the bytes it names; a 206 without a
    Content-Range serves the range, or the fewer bytes its uncoded Content-Length announces (served()); a 200 (the
    Range ignored: the body is the file from its first byte) serves the range only when the range starts at byte 0.
    Every other answer raises IOError before a byte of its body is read, so that no byte of another part of the file
    is kept: a Content-Range from another byte or past last, a 200 to a range from a later byte, any other status.

    Parameters
    ----------
    response : requests.Response
        The answer, requested with stream=True, its body not read yet; an HTTP error status is raised by the caller.
    first, last : int
        The first and the last byte of the range asked (HTTP Range: both included).
    what : str
        The name of the request in the error, such as its URL.

    Returns
    -------
    int
        The bytes the answer serves from first, 1 to last - first + 1.

    Examples
    --------
    >>> range_served(response, 1024, 2047, url)
    1024
    """
    what = _shown(what)
    length = last - first + 1
    if response.status_code == 206:
        value = response.headers.get('Content-Range')
        if value is None:
            return served(response, length)
        found = re.fullmatch(r'\s*bytes\s+(\d+)-(\d+)/(\d+|\*)\s*', value)
        if not found or int(found.group(1)) != first or not first <= int(found.group(2)) <= last:
            raise IOError(f'{what}: Content-Range {value!r} for bytes {first}-{last}')
        return int(found.group(2)) - first + 1
    if response.status_code == 200 and first == 0:
        return served(response, length)
    raise IOError(f'{what}: HTTP {response.status_code} for bytes {first}-{last}, 206 expected')


def _inflate(decoder, data, what):
    """
    The decoded bytes of the next part of a gzip member, fed to decoder (zlib.decompressobj(wbits=31)), at most 1 MiB at a
    time (a highly compressed part is never decoded whole in memory). Data after the end of the member, here or in a later
    part, and a gzip error raise IOError; whether the member is complete is the caller's check at its end (decoder.eof).

    Parameters
    ----------
    decoder : zlib.Decompress
        The decoder of the member, zlib.decompressobj(wbits=31).
    data : bytes-like
        The next compressed bytes.
    what : str
        The name of the read in the errors, such as 'download of <url>'.

    Yields
    ------
    bytes
        The next decoded bytes.

    Raises
    ------
    IOError
        Data after the end of the gzip member, a gzip error.

    Examples
    --------
    >>> b''.join(_inflate(zlib.decompressobj(wbits=31), gzip.compress(b'abcd', mtime=0), 'read of abcd'))
    b'abcd'
    """
    import zlib
    limit = 1 << 20
    while True:
        if decoder.eof:
            if data or decoder.unused_data:
                raise IOError(f'{what}: data after the end of the gzip member')
            return
        try:
            out = decoder.decompress(data, limit)
        except zlib.error as e:
            raise IOError(f'{what}: gzip error: {e}') from e
        data = decoder.unconsumed_tail
        if out:
            yield out
        # an output of exactly the limit may leave decoded bytes in the decoder: asked again with no input
        if not data and len(out) < limit:
            if decoder.eof and decoder.unused_data:
                raise IOError(f'{what}: data after the end of the gzip member')
            return


class Kept:
    """
    The file of one answer kept as it is under its request path (the store of an upload): the one implementation of the
    store's file rules, used by resumed(keep=) and by ESA's _ranged with a store. The file name is the only state: a file of
    exactly total bytes at keep is the complete answer, read with no request; a file of another size raises IOError (the
    store holds another answer under this path). keep + '.tmp' holds the bytes of an interrupted read: they are loaded
    (load()) and the read goes on after them; a .tmp longer than total raises IOError. Every chunk read is appended to the
    .tmp (created with its folders at the first byte) and flushed (append()), so the .tmp holds exactly the bytes kept:
    when bytes are dropped it is cut back to them (cut()). When the read is complete the .tmp is closed (close()) and then
    renamed to keep (finish(), os.replace; never an open file renamed).

    total None is an open-ended answer (ASF._cache_range length -1, <id>/<offset>/-1.bin), whose length is not known before
    it is read: a complete stored file is the answer whatever its size (its size, with compress the ISIZE of its gzip
    trailer, an open-ended answer being at most the proxies' 128 MB), and total becomes that length; a .tmp found is
    removed (its total is not known: the answer is requested again whole), and total stays None (no answer stored, nothing
    to load; resumed() is then called with the total of the first answer). A stored answer of 0 bytes raises IOError.

    With compress=True the stored answer is keep + '.gz' (gzip, level 6, mtime 0 and no file name in its header, so the
    same answer gives the same bytes), and no keep is written. A stored .gz is the complete answer, read with no request:
    its gzip trailer's ISIZE (its last 4 bytes, little-endian) must equal total modulo 2**32, else IOError (the store holds
    another answer under this path); load() decodes it whole, and a decoded length other than total, a gzip error or data
    after the gzip member raises IOError. A plain keep found raises IOError (the store holds the plain form). A
    keep + '.gz.tmp' found (a cut compression) is removed, and the .gz is made again from the .tmp; a .tmp found beside a
    complete .gz (a stop between its rename and the removal of the .tmp) is removed. The .tmp is read,
    resumed and cut as without compress; finish() compresses the closed .tmp to keep + '.gz.tmp' in blocks (the answer
    never held twice), closes it, renames it to keep + '.gz' (os.replace) and then removes the .tmp.

    Parameters
    ----------
    keep : str
        The path of the stored answer.
    total : int or None
        The bytes of the answer, at least 1; None for an open-ended answer, as above.
    what : str
        The name of the read in the errors, such as 'download of <url>'.
    compress : bool, optional
        Store the answer as keep + '.gz', as above. Default False.

    Attributes
    ----------
    total : int or None
        The bytes of the answer: the total given, or for total None the length of the complete stored answer (else None).
    size : int
        The bytes stored: total for the complete answer, the size of the .tmp, or 0.
    complete : bool
        Whether keep (with compress, keep + '.gz') holds the complete answer.
    stored : str
        The path of the complete answer: keep, or keep + '.gz' with compress.

    Raises
    ------
    IOError
        A stored file of another size than total, a stored .tmp longer than total; with compress, a stored .gz whose ISIZE
        is not total modulo 2**32, and a plain keep found; for total None, a stored answer of 0 bytes.

    Examples
    --------
    >>> kept = Kept('store/G/0/16.bin', 16, 'download of url')
    >>> kept.size, kept.complete
    (0, False)
    >>> kept = Kept('store/G/0/16.bin', 16, 'download of url', compress=True)
    >>> kept = Kept('store/G/0/-1.bin', None, 'download of url')
    """

    def __init__(self, keep, total, what, compress=False):
        self.keep, self.total, self.what, self.tmp = keep, total, what, keep + '.tmp'
        self.handle, self.part, self.complete = None, False, False
        self.compress = compress
        self.stored = keep + '.gz' if compress else keep
        if compress:
            if os.path.exists(keep):
                raise IOError(f'{what}: the store holds the plain file {keep}, a compressed {self.stored} expected')
            if os.path.exists(keep + '.gz.tmp'):
                # a cut compression: made again from the .tmp
                os.remove(keep + '.gz.tmp')
        if compress and os.path.exists(self.stored):
            with open(self.stored, 'rb') as f:
                length = f.seek(0, os.SEEK_END)
                isize = None
                if length >= 18:
                    # the gzip trailer (18 bytes at least in a member): CRC32, then ISIZE, the decoded length
                    # modulo 2**32, little-endian
                    f.seek(length - 4)
                    isize = int.from_bytes(f.read(4), 'little')
            if isize is None:
                raise IOError(f'{what}: the stored file {self.stored} holds {length} bytes, no gzip member')
            if total is None:
                # an open-ended answer: its length is the stored one (at most 128 MB, below 2**32)
                if isize == 0:
                    raise IOError(f'{what}: the stored file {self.stored} holds an answer of 0 bytes')
                total = self.total = isize
            if isize != total % 2**32:
                raise IOError(f'{what}: the stored file {self.stored} holds an answer of {isize} (mod 2**32) bytes, '
                              f'{total} expected')
            if os.path.exists(self.tmp):
                # a stop between the rename of the .gz and the removal of the .tmp: the .gz is the answer
                os.remove(self.tmp)
            self.size, self.complete = total, True
        elif os.path.exists(self.stored):
            size = os.path.getsize(keep)
            if total is None:
                # an open-ended answer: its length is the stored one
                if size == 0:
                    raise IOError(f'{what}: the stored file {keep} holds an answer of 0 bytes')
                total = self.total = size
            if size != total:
                raise IOError(f'{what}: the stored file {keep} holds {size} bytes, {total} expected')
            self.size, self.complete = total, True
        elif os.path.exists(self.tmp) and total is None:
            # an open-ended answer: the total of its bytes is not known, so it is requested again whole
            os.remove(self.tmp)
            self.size = 0
        elif os.path.exists(self.tmp):
            size = os.path.getsize(self.tmp)
            if size > total:
                raise IOError(f'{what}: the stored part {self.tmp} holds {size} bytes, more than the {total} expected')
            self.size, self.part = size, True
        else:
            self.size = 0

    def load(self, view):
        """
        Read the stored bytes into view (a writable buffer of at least size bytes): the complete answer, or the bytes of
        the .tmp, which is then opened for the bytes that follow them. With compress the complete answer is the .gz,
        decoded in blocks.

        Parameters
        ----------
        view : writable buffer
            The buffer of the bytes, at least size bytes.

        Returns
        -------
        int
            The bytes read, size.

        Raises
        ------
        IOError
            A stored file that gives fewer bytes than size; with compress, a .gz that decodes to another length than
            total, a gzip error, data after the gzip member.

        Examples
        --------
        >>> done = kept.load(memoryview(bytearray(16)))
        """
        if self.complete and self.compress:
            import zlib
            decoder, got = zlib.decompressobj(wbits=31), 0
            with open(self.stored, 'rb') as f:
                while block := f.read(1 << 20):
                    for piece in _inflate(decoder, block, f'{self.what}: the stored file {self.stored}'):
                        if got + len(piece) > self.total:
                            raise IOError(f'{self.what}: the stored file {self.stored} decodes to more than '
                                          f'{self.total} bytes')
                        view[got:got + len(piece)] = piece
                        got += len(piece)
            if not decoder.eof or got != self.total:
                raise IOError(f'{self.what}: the stored file {self.stored} decodes to {got} of {self.total} bytes'
                              f'{"" if decoder.eof else ", its gzip member cut"}')
            return got
        if self.complete:
            with open(self.keep, 'rb') as f:
                got = f.readinto(view[:self.total])
            if got != self.total:
                raise IOError(f'{self.what}: the stored file {self.keep} gave {got} of {self.total} bytes')
            return got
        if not self.part:
            return 0
        with open(self.tmp, 'rb') as f:
            done = f.readinto(view[:self.size])
        if done != self.size:
            raise IOError(f'{self.what}: the stored part {self.tmp} gave {done} of {self.size} bytes')
        self.handle = open(self.tmp, 'r+b')
        self.handle.seek(done)
        return done

    def cut(self, done):
        """
        Cut the .tmp back to the done bytes kept, when bytes were dropped.

        Parameters
        ----------
        done : int
            The bytes kept.

        Examples
        --------
        >>> kept.cut(0)
        """
        if self.handle is not None and self.handle.tell() != done:
            self.handle.seek(done)
            self.handle.truncate()
            self.handle.flush()

    def append(self, chunk, done):
        """
        Append a chunk read after the done bytes kept to the .tmp (created with its folders at the first byte), flushed.

        Parameters
        ----------
        chunk : bytes-like
            The bytes read.
        done : int
            The bytes kept before the chunk.

        Examples
        --------
        >>> kept.append(b'abcd', 0)
        """
        if self.handle is None:
            os.makedirs(os.path.dirname(os.path.abspath(self.keep)), exist_ok=True)
            self.handle = open(self.tmp, 'w+b')
        self.cut(done)
        self.handle.write(chunk)
        self.handle.flush()

    def close(self):
        """
        Close the .tmp, if one was opened.

        Examples
        --------
        >>> kept.close()
        """
        if self.handle is not None:
            # closed before the rename: no open file is renamed (Windows)
            self.handle.close()

    def finish(self):
        """
        Rename the closed .tmp of a complete read to keep (os.replace), if one was opened. With compress the .tmp is
        compressed in blocks to keep + '.gz.tmp' (gzip level 6, mtime 0, no file name), which is closed and renamed to
        keep + '.gz' (os.replace), and then the .tmp is removed.

        Examples
        --------
        >>> kept.finish()
        """
        if self.handle is not None and self.compress:
            import gzip
            # every byte read and checked: the .tmp compressed, block by block, to the stored answer
            part = self.keep + '.gz.tmp'
            with open(self.tmp, 'rb') as src, open(part, 'wb') as dst:
                # no file name and mtime 0 in the header: the same answer gives the same bytes
                with gzip.GzipFile(filename='', mode='wb', compresslevel=6, fileobj=dst, mtime=0) as packed:
                    shutil.copyfileobj(src, packed, 1 << 20)
            # both closed before the rename and the removal: no open file is renamed or removed (Windows)
            os.replace(part, self.stored)
            os.remove(self.tmp)
        elif self.handle is not None:
            # every byte read and checked: the .tmp becomes the stored answer
            os.replace(self.tmp, self.keep)


def resumed(what, total, request, retries: int = 30, timeout_second: float = 3, min_rate='100KB',
            min_rate_window: float = 60, progress=None, into=None, quiet=False, redact=None, check=None, spent=0,
            keep=None, keep_gz=False, gz=False):
    """
    The `total` bytes of a resource read by requests that each ask only for the bytes not read yet: a failed transfer
    keeps the bytes it brought, and the next attempt asks for the rest. The one retry loop of the toolkit's downloaders
    of a known number of bytes (HTTPRangeReader, fetch() of a resumable answer, the ASF byte ranges and cache proxy
    blocks).

    request(done) sends the request for the bytes from done on (0 at the first attempt) and returns (response, n): an
    open response requested with stream=True, its status and headers already checked by the caller's own rules (such
    as range_served()), that serves exactly the bytes [done, done + n) of the resource, 0 < n <= total - done. Its body
    is read by iter_body() into one buffer at done; an answer that announces (uncoded Content-Length) or sends more
    than n bytes raises IOError ('range response longer than the <n> bytes requested', as read_body(limit=) does): it
    is not the answer asked for, none of its bytes is kept, and the attempt counts as one without a byte. An answer
    that ends at exactly n bytes is not a failure: request(done + n) is sent for the rest until done == total.
    request(done) may also return (response, n, 0): the answer serves the bytes [0, n) instead (a server that ignored
    the Range, fetch()): the bytes kept are dropped, read again from it, and the attempt counts as one without a byte.

    A failure, any exception of the request or of the body (a cut, a transfer slower than min_rate, a body shorter than
    its n bytes), keeps the bytes read before it, and the next attempt is request(done) after timeout_second seconds.
    An attempt counts toward attempts(retries) only when it added no byte: a slow but moving transfer completes, and
    one that brings nothing fails after retries attempts without a byte. A failure that a retry cannot change (final())
    raises at once; NotFound raises at once and is not printed (the caller decides whether a missing resource is an
    error). Every other failed attempt is printed as 'ERROR: <what> attempt failed (<done> of <total> bytes kept,
    <k>/<n> attempts without a byte)<" (not retried)">: <error>' (quiet=True: only the last one and one not retried).

    Parameters
    ----------
    what : str
        The name of the read in the messages, such as 'download of <url>'.
    total : int
        The bytes to read, at least 1.
    request : callable
        request(done) -> (response, n) or (response, n, 0), as above.
    retries : int, optional
        Attempts without a byte, the first one included; 0 makes one, as 1 does (attempts()). Default 30.
    timeout_second : float, optional
        Seconds between a failed attempt and the next one. Default 3.
    min_rate, min_rate_window : optional
        As iter_body(): a transfer slower than min_rate over min_rate_window seconds is cut (a failure; its bytes kept).
    progress : callable, optional
        Called with the byte count of every network read as it arrives, such as the update of a progress bar; nothing
        is taken back after a failure (the kept bytes stay). Default None.
    into : writable buffer, optional
        The caller's buffer of at least total bytes the bytes are written to (such as the buffer of readinto()); None
        reads into a new bytearray, returned as it is (no copy of it is made). Default None.
    quiet : bool, optional
        Print only the last failed attempt and one not retried. Default False.
    redact : callable, optional
        A function applied to the printed text and to the text of the error raised (its chained errors dropped when it
        changes it), such as ASF._redact for the queries of signed URLs. Default None.
    check : callable, optional
        check(data), called with the complete bytes: an exception from it fails the attempt (as a body a retry may
        change, such as the head of a file that is not the expected format), every byte read is dropped, the attempt
        counts as one without a byte and the next one reads from byte 0. Default None.
    spent : int, optional
        Attempts without a byte the caller made before this call (fetch()), counted toward retries. Default 0.
    keep : str, optional
        The path of a file the answer is stored in as it is (the store of an upload, ASF._cache_range with store), by
        the file rules of Kept. A file
        of exactly total bytes at keep is the answer: its bytes are returned and request is never called; a file of
        another size raises IOError (the store holds another answer under this path). Every chunk read is appended to
        keep + '.tmp' (created with its folders at the first byte) and flushed, so the .tmp holds exactly the bytes
        kept: when bytes are dropped (an answer from byte 0, a check failure, an over-long answer) it is cut back to
        them. A .tmp left by an interrupted call holds the bytes already read: they are loaded, and the first request
        asks from byte <its size> (a .tmp longer than total raises IOError; a complete one is checked as a completed
        read). When all total bytes are read and check passed, the .tmp is closed and renamed to keep (os.replace;
        never an open file renamed). Progress is not called for the stored bytes (no network read). Default None: no
        file.
    keep_gz : bool, optional
        With keep: the answer is stored compressed as keep + '.gz' (Kept(compress=True)): a stored .gz is the answer,
        decoded with no request (a .gz whose gzip ISIZE is not total modulo 2**32 raises IOError before any request,
        a plain keep found raises IOError); the bytes read are kept in keep + '.tmp' as without keep_gz, and the
        complete .tmp is compressed to keep + '.gz' and then removed. Default False.
    gz : bool, optional
        The answers are a gzip file of the whole resource (an origin's <path>.gz): request(done) returns (response,
        total) for every done (no Range), and (response, n, 0) or n other than total raises IOError (a failed attempt).
        The body is decoded chunk by chunk (zlib.decompressobj(wbits=31)): the decoded bytes before done (kept by an
        earlier attempt or the .tmp) are skipped, the ones after them are kept (and appended to the .tmp with keep);
        an attempt counts as one with bytes only when it adds decoded bytes. At the end of the body the gzip member must
        be complete, with no data after it, and decode to total bytes; a body that decodes to more, a gzip error, data
        after the member, a member that is cut or decodes to another length: IOError, none of the bytes of the attempt
        is kept (it counts as one without a byte), retried. The Content-Length (of the compressed body) is not compared
        with total. progress is called with the decoded bytes added (iter_body() gets none). Default False.

    Returns
    -------
    bytearray or the into buffer
        The total bytes: the new bytearray they were read into, or into; the buffer itself, so a block is held once.

    Raises
    ------
    ValueError
        For a negative retries, before any request.
    IOError
        With keep: a stored file of another size than total, a stored .tmp longer than total, before any request. With
        keep_gz: a stored .gz whose gzip ISIZE is not total modulo 2**32, or that does not decode to total bytes, a
        plain keep found, before any request.
    Exception
        A failure a retry cannot change, at once, or the failure of the last attempt without a byte.

    Examples
    --------
    >>> data = resumed('download of ' + url, size, lambda done: (requests.get(url, headers={'Range': f'bytes={done}-{size - 1}'}, stream=True), size - done))
    >>> data = resumed('download of ' + url, size, request, keep='store/G/0/16.bin')
    >>> data = resumed('download of ' + url, size, lambda done: (requests.get(url + '.gz', stream=True), size), gz=True, keep='store/G/0/16.bin', keep_gz=True)
    """
    import time
    import zlib

    n = attempts(retries)
    what = _shown(what)
    if isinstance(min_rate, str):
        from dask.utils import parse_bytes
        min_rate = parse_bytes(min_rate)
    buffer = bytearray(total) if into is None else into
    view = memoryview(buffer).cast('B')
    done, empty = 0, spent
    kept = None
    if keep is not None:
        # the store's file rules (Kept): the stored answer, or the bytes an interrupted call read
        try:
            kept = Kept(keep, total, what, compress=keep_gz)
            done = kept.load(view)
        except BaseException:
            view.release()
            raise
        if kept.complete:
            # the stored answer: no request
            view.release()
            return buffer

    try:
        if kept is not None and done == total and check is not None:
            # a complete stored part is checked as a completed read
            try:
                check(view[:total])
            except Exception as e:
                done = 0
                kept.cut(done)
                text = f'ERROR: {what} stored part failed the check, read again from byte 0: {returned(e) or e}'
                print(redact(text) if redact is not None else text)
        while done < total:
            before, dropped = done, False
            try:
                answer_ = request(done)
                response, count = answer_[0], answer_[1]
                with response:
                    if gz:
                        # the whole resource as a gzip file: decoded as it arrives, the decoded bytes kept skipped
                        if len(answer_) > 2 or count != total:
                            raise IOError(f'{what}: a gzip answer of {count} bytes'
                                          f'{" from byte 0" if len(answer_) > 2 else ""}, the whole {total} expected')
                        decoder, decoded = zlib.decompressobj(wbits=31), 0
                        for chunk in iter_body(response, min_rate, min_rate_window):
                            try:
                                for piece in _inflate(decoder, chunk, what):
                                    decoded += len(piece)
                                    if decoded > total:
                                        raise IOError(f'{what}: the gzip answer decodes to more than {total} bytes')
                                    if decoded > done:
                                        new = piece[len(piece) - (decoded - done):]
                                        view[done:decoded] = new
                                        if kept is not None:
                                            # the decoded bytes appended to the .tmp, cut back first to the bytes kept
                                            kept.append(new, done)
                                        done = decoded
                                        if progress is not None:
                                            progress(len(new))
                            except IOError:
                                # not the answer asked for: none of the bytes of this attempt is kept
                                done, dropped = before, True
                                raise
                        if not decoder.eof or decoded != total:
                            # not the answer asked for: none of the bytes of this attempt is kept
                            done, dropped = before, True
                            raise IOError(f'{what}: the gzip answer decodes to {decoded} of {total} bytes'
                                          f'{"" if decoder.eof else ", its gzip member cut"}')
                    else:
                        if len(answer_) > 2 and answer_[2] == 0 and done:
                            # the answer is the resource from its first byte: the bytes kept are dropped, read again
                            # from it
                            done, dropped = 0, True
                        if not 0 < count <= total - done:
                            raise IOError(f'{what}: an answer of {count} bytes for the {total - done} bytes from byte '
                                          f'{done}')
                        announced = _announced(response)
                        if announced is not None and announced > count:
                            raise IOError(f'range response longer than the {count} bytes requested')
                        end = done + count
                        for chunk in iter_body(response, min_rate, min_rate_window, progress):
                            if done + len(chunk) > end:
                                # not the answer asked for: none of its bytes is kept
                                done, dropped = before if not dropped else 0, True
                                raise IOError(f'range response longer than the {count} bytes requested')
                            view[done:done + len(chunk)] = chunk
                            if kept is not None:
                                # the chunk appended to the .tmp, cut back first to the bytes kept
                                kept.append(chunk, done)
                            done += len(chunk)
                        if done < end:
                            raise IOError(f'truncated body: {count - (end - done)} of {count} bytes')
                if done == total and check is not None:
                    try:
                        check(view[:total])
                    except BaseException:
                        # the bytes are not the expected ones: none is kept
                        done, dropped = 0, True
                        raise
            except NotFound:
                # an expected answer for some callers: the caller prints its own message, or raises
                raise
            except Exception as e:
                if kept is not None:
                    # the .tmp holds exactly the bytes kept: cut back when bytes were dropped
                    kept.cut(done)
                stop = final(e)
                if dropped or done <= before:
                    empty += 1
                last = stop or empty >= n
                text = (f'ERROR: {what} attempt failed ({done} of {total} bytes kept, {empty}/{n} attempts without a '
                        f'byte){" (not retried)" if stop else ""}: {returned(e) or e}')
                if redact is not None:
                    text = redact(text)
                if not quiet or last:
                    print(text)
                if last:
                    if redact is not None:
                        clean = redact(str(e))
                        if clean != str(e):
                            e.args = (clean,)
                            e.__cause__ = None
                            e.__suppress_context__ = True
                    raise
                time.sleep(timeout_second)
    finally:
        if kept is not None:
            kept.close()
    if kept is not None:
        # every byte read and checked: the .tmp becomes the stored answer
        kept.finish()
    view.release()
    return buffer


def fetch(url: str, session=None, headers=None, magic=None, retries: int = 30, timeout_second: float = 3,
          timeout=(10, 300), min_rate='100KB', min_rate_window: float = 60,
          debug: bool = False) -> bytes | bytearray:
    """
    Download a whole response body into memory.

    Every failure that a retry can change is retried: connection errors, the HTTP errors other than FINAL_STATUS,
    a body shorter than its Content-Length, a body that is not the expected payload, and a transfer that stays
    slower than the minimum rate. The body is read by read_body(): a read timeout
    alone never fires while bytes keep arriving, however slowly, so a trickling transfer is cut by the rate check
    instead, made after every network read, and the next attempt starts a new connection. The rate is measured
    from the first byte of the body: a server that stays silent before it, as a proxy does while it fetches the
    data upstream, is bounded by the read timeout. A transfer that keeps the minimum rate is never cut, however
    long it takes.

    A first answer that can be resumed (200 with 'Accept-Ranges: bytes', a Content-Length and no Content-Encoding) is
    read by resumed(): a failed transfer keeps the bytes it brought, and the next attempt asks only for the rest
    ('Range: bytes=<done>-<length - 1>', answered 206 with a Content-Range from <done>, range_served()); a server that
    answers it 200 with the whole body restarts from byte 0 (the bytes kept dropped, the attempt counted as one without
    a byte). Every other first answer is read whole at every attempt, as before, and each failed attempt counts. The
    payload check (magic) is made on the first bytes of the complete body.

    A failure that a retry cannot change (final()) raises at its first attempt. An explicit "does not exist" raises
    NotFound, with nothing printed, as the caller decides whether a missing resource is an error: HTTP 404 or 410,
    and an HTML page served with HTTP 200 in place of the expected payload (a soft 404 page). The other statuses of
    FINAL_STATUS (400, 401, 403, 405, 407, 409, 422), also from a proxy, a URL that cannot be requested and a
    redirect loop raise their error, printed as not retried. An HTTP error status, of the server or of a proxy,
    raises as '<url>: <reply>' (send()), where reply is the message the server or proxy returned, or its status
    line when it returned none, and its printed line gives the reply alone.

    Parameters
    ----------
    url : str
        URL to download.
    session : requests.Session, optional
        Session to use. A per-process keep-alive session by default.
    headers : dict, optional
        Request headers.
    magic : tuple of bytes, optional
        Accepted leading bytes of the body, e.g. MAGIC_ZIP. No check when None.
    retries : int, optional
        Number of attempts without a byte, the first one included; 0 makes one attempt, as 1 does (attempts()): an
        attempt of a resumable answer that brought bytes before it failed is not counted, every failed attempt of an
        answer that cannot be resumed is. Default 30.
    timeout_second : float, optional
        Seconds between attempts. Default 3.
    timeout : tuple, optional
        (connect, read) timeouts in seconds. Default (10, 300): a proxy can stay silent for minutes while it
        fetches the data upstream.
    min_rate : str or float, optional
        Minimum transfer rate in bytes per second, a size string such as '100KB' or a number, checked over each
        min_rate_window. Default '100KB'.
    min_rate_window : float, optional
        Seconds over which the rate is measured. Default 60.
    debug : bool, optional
        Print the retried failed attempts too; the last failed attempt and one that is not retried are always
        printed, and NotFound never is. Default False. The failed attempts of a resumable answer are printed as
        resumed() prints them ('ERROR: download of <url> attempt failed (<done> of <total> bytes kept, ...)'), the
        others as 'ERROR: download attempt <k>/<n> failed for <url>: ...'.

    Returns
    -------
    bytes or bytearray
        The response body: the bytearray it was read into for a resumable answer (resumed(), no copy of it made),
        bytes for the others.

    Raises
    ------
    NotFound
        The resource does not exist.
    ValueError
        For a negative retries, before any request.
    Exception
        A failure that a retry cannot change, at once, or the last error once all attempts have failed.
    """
    import time

    n = attempts(retries)
    if isinstance(min_rate, str):
        from dask.utils import parse_bytes
        min_rate = parse_bytes(min_rate)
    session = session or _session()
    # the Content-Type of the answer that served the first bytes: an HTML page in place of the payload is NotFound
    content_type = ['']

    def payload(data):
        if magic is not None and not bytes(data[:8]).startswith(tuple(magic)):
            if 'text/html' in content_type[0].lower():
                raise NotFound(f'HTML page instead of the expected payload: {_shown(url)}')
            raise IOError(f'unexpected payload {bytes(data[:8])!r}')

    def opened(ask):
        # an answer of the URL, its 404 or 410 NotFound and its other error statuses raised (closed)
        response = send(session.get, url, headers=ask, stream=True, timeout=timeout, check=False)
        if response.status_code in (404, 410):
            text = reply(response)
            response.close()
            raise NotFound(f'{_shown(url)}: {text}')
        raise_for_status(response, url)
        return response

    spent = 0
    while True:
        resuming = False
        try:
            response = opened(headers)
            length = _announced(response)
            if (response.status_code == 200 and length and
                    response.headers.get('Accept-Ranges', '').strip().lower() == 'bytes'):
                # a resumable answer: a later attempt asks only for the bytes not read yet (resumed)
                first = [response]

                def request(done):
                    if first:
                        r = first.pop()
                    else:
                        ask = dict(headers or {})
                        if done:
                            ask['Range'] = f'bytes={done}-{length - 1}'
                        r = opened(ask)
                    try:
                        if r.status_code == 200 and _announced(r) == length:
                            # the whole body (the first answer, or a server that ignored the Range): from byte 0
                            content_type[0] = r.headers.get('Content-Type', '')
                            return r, length, 0
                        if done and r.status_code == 206:
                            return r, range_served(r, done, length - 1, url)
                        raise IOError(f'{_shown(url)}: HTTP {r.status_code} with Content-Length '
                                      f'{r.headers.get("Content-Length")} for the {length} bytes from byte {done}')
                    except BaseException:
                        r.close()
                        raise

                resuming = True
                return resumed(f'download of {url}', length, request, retries, timeout_second, min_rate,
                               min_rate_window, quiet=not debug, check=payload, spent=spent)
            # not resumable: the whole body at every attempt
            with response:
                content_type[0] = response.headers.get('Content-Type', '')
                body = read_body(response, min_rate, min_rate_window)
                payload(body)
                return body
        except NotFound:
            # an expected answer for some callers (an offshore DEM tile, a map tile the service does not have):
            # the caller prints its own message, or raises
            raise
        except Exception as e:
            if resuming:
                # resumed() counted, printed and raised it
                raise
            spent += 1
            stop = final(e)
            if debug or stop or spent == n:
                print(f'ERROR: download attempt {spent}/{n} failed{" (not retried)" if stop else ""} '
                      f'for {_shown(url)}: {returned(e) or e}')
            if stop or spent == n:
                raise
            time.sleep(timeout_second)


def _cpus():
    """The CPUs this process may use (os.process_cpu_count, else the affinity mask, else os.cpu_count), at least 1."""
    import os
    if hasattr(os, 'process_cpu_count'):
        cpus = os.process_cpu_count()
    elif hasattr(os, 'sched_getaffinity'):
        cpus = len(os.sched_getaffinity(0))
    else:
        cpus = os.cpu_count()
    return max(1, cpus or 1)


def joblib_jobs(n_jobs):
    """
    The number of jobs for `n_jobs` in joblib's convention: a positive count as it is, -1 all CPUs this process may
    use, -2 all but one, and so on (at least one); None as it is. 0 raises ValueError, as joblib does.

    >>> joblib_jobs(None) is None
    True
    """
    if n_jobs is None or n_jobs > 0:
        return n_jobs
    if n_jobs == 0:
        raise ValueError('ERROR: n_jobs=0 has no meaning: use a positive count, or a negative one (-1 all CPUs, -2 all but one)')
    return max(_cpus() + 1 + n_jobs, 1)


def download_jobs(n_jobs):
    """
    The parallel downloads to run for `n_jobs` (joblib's convention, see joblib_jobs): at most two per CPU this process
    may use. Each download unpacks its data in its own process, so more of them than that hold memory and gain nothing:
    8 on one CPU took 1 GiB of a 2 GB container. A cap is noted. None and 1 are returned as they are.
    """
    n_jobs = joblib_jobs(n_jobs)
    if n_jobs is None or n_jobs <= 1:
        return n_jobs
    limit = 2 * _cpus()
    if n_jobs > limit:
        print(f'NOTE: {n_jobs} parallel downloads capped at {limit}, two per CPU.')
        return limit
    return n_jobs


def _listing(url, body):
    """
    The files that a folder listing links directly in its folder url (an HTML page of links, as an Apache or nginx
    index page): (file name, URL) pairs in the order of the page. Sort links (a query), subfolders, the parent folder
    and links to other hosts are left out.

    Examples
    --------
    >>> _listing('http://host/data/', b'<a href="?C=N;O=D">Name</a><a href="/">Parent</a><a href="x.shp">x.shp</a><a href="sub/">sub/</a>')
    [('x.shp', 'http://host/data/x.shp')]
    """
    import html
    from urllib.parse import urljoin, urlsplit, unquote

    base = urlsplit(url)
    folder = re.sub('/+', '/', base.path.rsplit('/', 1)[0] + '/')
    found = []
    for href in re.findall(r'''href\s*=\s*["']([^"']+)["']''', body.decode('utf-8', 'replace'), re.I):
        target = urljoin(url, html.unescape(href))
        part = urlsplit(target)
        path = re.sub('/+', '/', part.path)
        if part.netloc != base.netloc or part.query or path.endswith('/') or path.rsplit('/', 1)[0] + '/' != folder:
            continue
        name = unquote(path.rsplit('/', 1)[1])
        if name not in (n for n, _ in found):
            found.append((name, target))
    return found


def download(url: str, dst: str, retries: int = 30, timeout_second: float = 3, timeout=(10, 300),
             min_rate='100KB', min_rate_window: float = 60):
    """
    Download url into the file dst, or the files that a URL template matches into the folder dst. In a template the
    file name is a shell-style pattern (fnmatch.fnmatchcase, case-sensitive, with * or [...]; ? begins the query of a
    URL and is no wildcard): 'https://host/path/name.*' is every file of the server's folder listing of
    https://host/path/ named name.<anything>, each written to dst under its name.

    Nothing is requested when the call's data is stored: the file dst for a URL, any file of dst that matches the
    pattern for a template. The files of a call are written as their bodies arrive (iter_body), so that the memory used
    is one network read whatever the size of a file, under their temporary names, and renamed together once
    every one is complete: one stored file means the whole set (when stored files and temporary files of the set are
    found together, the renames were interrupted and are completed with no request), and a call over downloaded data
    runs offline.

    A failed attempt keeps the bytes it wrote, and the next attempt continues the temporary file: a request for the
    rest of the file from the size of its temporary file ('Range: bytes=<size>-'), so that a file already complete
    costs one request and no body, and a partial one its missing bytes only; a server that does not answer the range
    restarts that file from its first byte. The temporary files of a pattern, <file>.tmp, are also kept when the call
    fails, and the next call continues them. A URL continues only the bytes of the earlier attempts of the same call: its
    temporary file has a name of its own per call (utils_files.temporary_name), so that two calls for one file, also in two
    processes, never mix their bytes; it is removed when the call fails, and one left by a process that was killed is
    removed by a later process.

    Every failure that a retry can change, also a transfer slower than min_rate, repeats the request (the folder
    listing, or the rest of one file) on a new connection; an attempt that grew the temporary file is not counted, so
    that retries counts the attempts without a byte, and every failed attempt is printed as 'ERROR: download of <url>
    attempt failed (<kept> of <size> bytes kept, <k>/<n> attempts without a byte): <error>'. A failure that a retry
    cannot change (final()) raises at once.

    Parameters
    ----------
    url : str
        URL to download, or a URL template whose file name is a pattern.
    dst : str
        The file to write for a URL, the folder of the files for a template; a missing folder is created.
    retries : int, optional
        Number of attempts without a byte of each file (and of the folder listing, fetch()), the first one included;
        0 makes one attempt, as 1 does (attempts()). An attempt that wrote bytes before it failed is not counted.
        Default 30.
    timeout_second : float, optional
        Seconds between attempts. Default 3.
    timeout : tuple, optional
        (connect, read) timeouts in seconds. Default (10, 300).
    min_rate : str or float, optional
        Minimum transfer rate in bytes per second, a size string such as '100KB' or a number, checked over each
        min_rate_window (iter_body). Default '100KB'.
    min_rate_window : float, optional
        Seconds over which the rate is measured. Default 60.

    Raises
    ------
    ValueError
        For a template that matches no file of the folder listing.

    Examples
    --------
    >>> download('https://zenodo.org/api/records/4743058/files/ALOS_SM_131_7160_7180_20070115_20110313.he5/content', 'data/paper/ALOS_SM.he5')
    >>> download('http://www.geosar-iridium.cs.ingv.it/InSAR_ground_displacement_time_series/Volcanoes/Campi_Flegrei/ERS/ASC/TS_INGV_ITA_ERS_1993_2002_TRE.*', 'data/ingv')
    """
    import os
    import time
    import requests
    from fnmatch import fnmatchcase
    from tqdm.auto import tqdm
    from .utils_files import temporary_name, writer

    folder_url, pattern = url.split('?', 1)[0].rsplit('/', 1)
    template = any(c in pattern for c in '*[')
    if not template:
        if os.path.exists(dst):
            print(f'{dst} is already fully downloaded.')
            return
        missing = [(url, dst)]
    else:
        # a stored file of the set means the whole set: the files appear together, renamed once all are complete; its
        # temporary files found beside it are complete files whose renames were interrupted (not the temporary files of
        # one writer: a URL's download into the same folder)
        names = [f for f in os.listdir(dst) if writer(f) is None] if os.path.isdir(dst) else []
        if any(fnmatchcase(f, pattern) for f in names if not f.endswith('.tmp')):
            for f in names:
                if f.endswith('.tmp') and fnmatchcase(f[:-len('.tmp')], pattern):
                    os.replace(os.path.join(dst, f), os.path.join(dst, f[:-len('.tmp')]))
            print(f'{os.path.join(dst, pattern)} is already fully downloaded.')
            return
        listing = fetch(folder_url + '/', retries=retries, timeout_second=timeout_second, timeout=timeout,
                        min_rate=min_rate, min_rate_window=min_rate_window)
        missing = [(u, os.path.join(dst, name)) for name, u in _listing(folder_url + '/', listing)
                   if fnmatchcase(name, pattern)]
        if not missing:
            raise ValueError(f'download: no file of {folder_url}/ matches {pattern!r}')
    for folder in {os.path.dirname(f) for _, f in missing} - {''}:
        os.makedirs(folder, exist_ok=True)
    # a pattern's temporary files are continued by the next call, a URL's is this call's own
    missing = [(u, f, f + '.tmp' if template else temporary_name(f)) for u, f in missing]

    def content_range(resp):
        # (first byte, total size) of a Content-Range 'bytes a-b/total' or 'bytes */total'; None for a missing part
        value = resp.headers.get('content-range', '').replace('bytes', '').strip()
        span, _, total = value.partition('/')
        first = span.split('-', 1)[0]
        return (int(first) if first.isdigit() else None, int(total) if total.isdigit() else None)

    n = attempts(retries)
    for u, f, tmp in missing:
        # the attempts without a byte (the temporary file did not grow), and the size of the file when known
        empty, expected = 0, None
        try:
            while True:
                # the temporary file is continued: a request for the bytes after it
                have = os.path.getsize(tmp) if os.path.exists(tmp) else 0
                try:
                    headers = {'Range': f'bytes={have}-'} if have else None
                    with send(http_get, u, headers=headers, stream=True, timeout=timeout, check=False) as resp:
                        length = int(resp.headers.get('content-length', -1))
                        first, total = content_range(resp)
                        if have and resp.status_code == 416 and total is None:
                            # a 416 without the size of the file (as Apache answers it): the size from the answer
                            # for the last byte of the temporary file
                            with send(http_get, u, headers={'Range': f'bytes={have - 1}-'}, stream=True,
                                      timeout=timeout, check=False) as last:
                                total = content_range(last)[1] if last.status_code == 206 else None
                        # the temporary file is the whole file: nothing after its last byte, or a range ignored by
                        # the server with the length of the file
                        if have and ((resp.status_code == 416 and total == have)
                                     or (resp.status_code == 200 and length == have)):
                            break
                        # a temporary file that is not the start of this file (longer than the file, or a range
                        # answered from another byte): removed, the next attempt downloads the file from its first byte
                        if have and (resp.status_code == 416 or (resp.status_code == 206 and first != have)):
                            os.remove(tmp)
                            raise IOError(f'{_shown(u)}: the answer to the range from byte {have} is {resp.status_code} '
                                          f'{resp.headers.get("content-range")}')
                        raise_for_status(resp, u)
                        done = have if resp.status_code == 206 else 0
                        if length >= 0:
                            expected = done + length
                        with open(tmp, 'ab' if done else 'wb') as out, \
                             tqdm(total=done + max(length, 0), initial=done, unit="B", unit_scale=True,
                                  unit_divisor=1024, desc=os.path.basename(f)) as bar:
                            for chunk in iter_body(resp, min_rate, min_rate_window, progress=bar.update):
                                out.write(chunk)
                    break
                except Exception as e:
                    stop = final(e)
                    # an attempt that grew the temporary file is not counted: the next one asks for the rest
                    kept = os.path.getsize(tmp) if os.path.exists(tmp) else 0
                    if kept <= have:
                        empty += 1
                    of = f' of {expected}' if expected is not None else ''
                    print(f'ERROR: download of {_shown(u)} attempt failed ({kept}{of} bytes kept, {empty}/{n} attempts without '
                          f'a byte){" (not retried)" if stop else ""}: {returned(e) or e}')
                    if stop or empty >= n:
                        raise
                    time.sleep(timeout_second)
        except BaseException:
            # a URL leaves no temporary file; the temporary files of a pattern are kept for the next call
            if not template and os.path.exists(tmp):
                os.remove(tmp)
            raise
    # every file of the call is complete: the set appears at once
    for _, f, tmp in missing:
        os.replace(tmp, f)
