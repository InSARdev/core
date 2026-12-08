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
import requests
import zipfile
import shutil
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from tqdm.auto import tqdm

class HTTPRangeReader(io.RawIOBase):
    """
    A RawIOBase wrapper that does HTTP Range requests on demand,
    reusing a single Session + HTTPAdapter for keep-alive and retries,
    and feeding a tqdm bar as it reads.

    Every range is read by iter_body() into the caller's buffer, one network read at a time, and cut when the
    transfer stays slower than min_rate; a range that fails so, or in any other way a retry can change (final()),
    is requested again on a new connection, up to retries attempts.
    """
    def __init__(self, url: str, max_retries=3, backoff=0.5, retries: int = 30, timeout_second: float = 3,
                 timeout=(10, 300), min_rate='100KB', min_rate_window: float = 60):
        # no bar of its own: the caller sets one (unzip), and close() closes it
        self.bar = None
        self.url = url
        self.retries, self.timeout_second, self.timeout = retries, timeout_second, timeout
        self.min_rate, self.min_rate_window = min_rate, min_rate_window
        # a negative retries raises before any request
        attempts(retries)
        # fetch total size once
        head = send(requests.head, url, allow_redirects=True, timeout=timeout)
        self.total_size = int(head.headers.get("Content-Length", 0))
        # the read limit: no range reaches at or past it (unzip sets it to the end of a member's part of the archive)
        self.limit = self.total_size
        # the file name the server gives (Content-Disposition), else the last part of the URL
        self.name = os.path.basename(url)
        for item in head.headers.get("Content-Disposition", "").split(";"):
            key, sep, value = item.partition("=")
            if sep and key.strip().lower() == "filename" and value.strip().strip('"'):
                self.name = value.strip().strip('"')
        self.pos = 0

        # set up session + retries
        self.session = requests.Session()
        retry = Retry(
            total=max_retries,
            backoff_factor=backoff,
            status_forcelist=[500, 502, 503, 504],
        )
        adapter = HTTPAdapter(max_retries=retry, pool_connections=1, pool_maxsize=1)
        self.session.mount("https://", adapter)
        self.session.mount("http://", adapter)

    def readinto(self, b: bytearray) -> int:
        limit = min(self.limit, self.total_size)
        if self.pos >= limit:
            return 0
        import time
        length = len(b)
        end = min(self.pos + length - 1, limit - 1)
        headers = {"Range": f"bytes={self.pos}-{end}"}
        view = memoryview(b)
        n = attempts(self.retries)
        for attempt in range(n):
            try:
                count = 0
                with send(self.session.get, self.url, headers=headers, stream=True, timeout=self.timeout) as r:
                    # read into the buffer as the body arrives; a server that ignores the range sends more
                    for chunk in iter_body(r, self.min_rate, self.min_rate_window):
                        if count + len(chunk) > length:
                            raise IOError(f'range response longer than the {length} bytes requested')
                        view[count:count + len(chunk)] = chunk
                        count += len(chunk)
                break
            except Exception as e:
                stop = final(e)
                if stop or attempt + 1 == n:
                    print(f'ERROR: download attempt {attempt + 1}/{n} failed{" (not retried)" if stop else ""} '
                          f'for {self.url}: {returned(e) or e}')
                    raise
                time.sleep(self.timeout_second)
        self.pos += count
        if self.bar is not None:
            self.bar.update(count)
        return count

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

    The members are read in blocks of at most buffer_size bytes (64 MiB), each within the member's own part of the
    archive (from its header to the next header or the central directory), and written one block at a time.
    The bar counts the selected members (already-extracted ones at once) and is named by the archive's file name.

    A range slower than min_rate (bytes per second over min_rate_window seconds, a size string such as '100KB' or
    a number), or failing in any other way a retry can change, is requested again, up to retries attempts with
    timeout_second seconds between them (HTTPRangeReader).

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
                raise ValueError(f"unzip: no member of {url} matches {pattern!r}")

        # the part of the archive of a member: from its header to the next header of any entry (directories and
        # __MACOSX/ included), else to the central directory
        from bisect import bisect_right
        offsets = sorted(info.header_offset for info in entries)

        def part_end(info):
            i = bisect_right(offsets, info.header_offset)
            return offsets[i] if i < len(offsets) else zf.start_dir

        files = [info for info in members if not (info.is_dir() or info.filename.endswith("/"))]
        # the bar of the selected members; the reads of the zip directory above are not counted
        raw.bar = tqdm(total=sum(part_end(info) - info.header_offset for info in files),
                       unit="B", unit_scale=True, unit_divisor=1024, desc=raw.name)

        for info in members:
            out_path = os.path.join(target_dir, info.filename)

            # create empty directories listed in zip
            if info.is_dir() or info.filename.endswith("/"):
                os.makedirs(out_path, exist_ok=True)
                continue

            end = part_end(info)
            # skip if already extracted and complete, counting its part at once
            if os.path.exists(out_path) and os.path.getsize(out_path) == info.file_size:
                raw.bar.update(end - info.header_offset)
                continue

            # extract creating non-empty unlisted directories for all files
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            # no range reaches into another member: the member's blocks are min(buffer_size, rest of its part)
            raw.limit = end
            with zf.open(info) as src:
                def write(tmp):
                    # one block at a time
                    with open(tmp, "wb") as dst:
                        shutil.copyfileobj(src, dst, length=buffer_size)
                write_atomic(out_path, write)
            raw.limit = raw.total_size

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
    error = requests.HTTPError(f'{what}: {text}', response=response)
    error.reply = text
    return error


def raise_for_status(response, what):
    """Raise http_error(response, what) for an HTTP error status (400 to 599)."""
    if 400 <= response.status_code < 600:
        raise http_error(response, what)


def send(method, url, *args, what=None, check=True, **kwargs):
    """
    method(url, *args, **kwargs), such as requests.get or session.head, with a failed answer raised as the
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
        raise ProxyStatusError(f'{what or url}: {line}', status_line=line) from None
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
        _sessions[key] = requests.Session()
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
        Called with the byte count of every network read, such as the update of a progress bar.

    Yields
    ------
    bytes
        The next part of the body, transparently decoded.

    Raises
    ------
    TimeoutError
        The transfer stays slower than min_rate.
    requests.RequestException
        A network read that fails, raised as requests raises it when it reads a body itself (Response.iter_content):
        a read timeout as requests.ConnectionError, a broken transfer, also a body that ends before its
        Content-Length, as requests.ChunkedEncodingError.
    IOError
        A body shorter than its Content-Length that the read did not report.
    """
    import time
    from urllib3.exceptions import DecodeError, ProtocolError, ReadTimeoutError, SSLError

    if isinstance(min_rate, str):
        from dask.utils import parse_bytes
        min_rate = parse_bytes(min_rate)
    size = 0
    window_t = window_n = None
    # read1() returns what one network read brings, up to 64 KB, so the rate check never waits for
    # more; urllib3 before 2.0 has no read1() and its read() waits for the whole 64 KB
    read1 = getattr(response.raw, 'read1', None)
    while True:
        try:
            chunk = read1(64 * 1024, decode_content=True) if read1 else response.raw.read(64 * 1024, decode_content=True)
        except ProtocolError as e:
            raise requests.exceptions.ChunkedEncodingError(e)
        except DecodeError as e:
            raise requests.exceptions.ContentDecodingError(e)
        except ReadTimeoutError as e:
            raise requests.exceptions.ConnectionError(e)
        except SSLError as e:
            raise requests.exceptions.SSLError(e)
        if not chunk:
            break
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
    # a transparently decoded body has another length than the one announced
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


def fetch(url: str, session=None, headers=None, magic=None, retries: int = 30, timeout_second: float = 3,
          timeout=(10, 300), min_rate='100KB', min_rate_window: float = 60,
          debug: bool = False) -> bytes:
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
        Number of attempts, the first one included; 0 makes one attempt, as 1 does (attempts()). Default 30.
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
        printed, and NotFound never is. Default False.

    Returns
    -------
    bytes
        The response body.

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
    for attempt in range(n):
        try:
            with send(session.get, url, headers=headers, stream=True, timeout=timeout, check=False) as response:
                if response.status_code in (404, 410):
                    raise NotFound(f'{url}: {reply(response)}')
                raise_for_status(response, url)
                body = read_body(response, min_rate, min_rate_window)
                if magic is not None and not body[:8].startswith(tuple(magic)):
                    if 'text/html' in response.headers.get('Content-Type', '').lower():
                        raise NotFound(f'HTML page instead of the expected payload: {url}')
                    raise IOError(f'unexpected payload {body[:8]!r}')
                return body
        except NotFound:
            # an expected answer for some callers (an offshore DEM tile, a map tile the service does not have):
            # the caller prints its own message, or raises
            raise
        except Exception as e:
            stop = final(e)
            if debug or stop or attempt + 1 == n:
                print(f'ERROR: download attempt {attempt + 1}/{n} failed{" (not retried)" if stop else ""} '
                      f'for {url}: {returned(e) or e}')
            if stop or attempt + 1 == n:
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
    import re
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
    is one network read whatever the size of a file, under their temporary names <file>.tmp, and renamed together once
    every one is complete: one stored file means the whole set (when stored files and temporary files of the set are
    found together, the renames were interrupted and are completed with no request), and a call over downloaded data
    runs offline.

    The temporary files of a pattern are kept when the call fails, and the next attempt or call continues them: a
    request for the rest of a file from the size of its temporary file (HTTP Range), so that a file already complete
    costs one request and no body, and a partial one its missing bytes only; a server that does not answer the range
    restarts that file from its first byte. The temporary file of a URL is removed when the call fails, and each
    attempt downloads the file from its first byte.

    Every failure that a retry can change, also a transfer slower than min_rate, repeats the request (the folder
    listing, or one file) on a new connection, up to retries attempts; a failure that a retry cannot change (final())
    raises at once.

    Parameters
    ----------
    url : str
        URL to download, or a URL template whose file name is a pattern.
    dst : str
        The file to write for a URL, the folder of the files for a template; a missing folder is created.
    retries : int, optional
        Number of attempts, the first one included; 0 makes one attempt, as 1 does (attempts()). Default 30.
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

    folder_url, pattern = url.split('?', 1)[0].rsplit('/', 1)
    template = any(c in pattern for c in '*[')
    if not template:
        if os.path.exists(dst):
            print(f'{dst} is already fully downloaded.')
            return
        missing = [(url, dst)]
    else:
        # a stored file of the set means the whole set: the files appear together, renamed once all are complete; its
        # temporary files found beside it are complete files whose renames were interrupted
        names = os.listdir(dst) if os.path.isdir(dst) else []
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
    def content_range(resp):
        # (first byte, total size) of a Content-Range 'bytes a-b/total' or 'bytes */total'; None for a missing part
        value = resp.headers.get('content-range', '').replace('bytes', '').strip()
        span, _, total = value.partition('/')
        first = span.split('-', 1)[0]
        return (int(first) if first.isdigit() else None, int(total) if total.isdigit() else None)

    n = attempts(retries)
    for u, f in missing:
        tmp = f + '.tmp'
        try:
            for attempt in range(n):
                try:
                    # a pattern download continues its temporary file; a URL is downloaded from its first byte
                    have = os.path.getsize(tmp) if template and os.path.exists(tmp) else 0
                    headers = {'Range': f'bytes={have}-'} if have else None
                    with send(requests.get, u, headers=headers, stream=True, timeout=timeout, check=False) as resp:
                        length = int(resp.headers.get('content-length', -1))
                        first, total = content_range(resp)
                        if have and resp.status_code == 416 and total is None:
                            # a 416 without the size of the file (as Apache answers it): the size from the answer
                            # for the last byte of the temporary file
                            with send(requests.get, u, headers={'Range': f'bytes={have - 1}-'}, stream=True,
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
                            raise IOError(f'{u}: the answer to the range from byte {have} is {resp.status_code} '
                                          f'{resp.headers.get("content-range")}')
                        raise_for_status(resp, u)
                        done = have if resp.status_code == 206 else 0
                        with open(tmp, 'ab' if done else 'wb') as out, \
                             tqdm(total=done + max(length, 0), initial=done, unit="B", unit_scale=True,
                                  unit_divisor=1024, desc=os.path.basename(f)) as bar:
                            for chunk in iter_body(resp, min_rate, min_rate_window, progress=bar.update):
                                out.write(chunk)
                    break
                except Exception as e:
                    stop = final(e)
                    print(f'ERROR: download attempt {attempt + 1}/{n} failed{" (not retried)" if stop else ""} '
                          f'for {u}: {returned(e) or e}')
                    if stop or attempt + 1 == n:
                        raise
                    time.sleep(timeout_second)
        except BaseException:
            # a URL leaves no temporary file; the temporary files of a pattern are kept for the next call
            if not template and os.path.exists(tmp):
                os.remove(tmp)
            raise
    # every file of the call is complete: the set appears at once
    for _, f in missing:
        os.replace(f + '.tmp', f)
