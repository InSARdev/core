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
The readers of a NISAR granule's bytes, shared by the NISAR downloads (ASF._download_nisar, the direct route with an
account, and ASF._download_nisar_via_cache, the cache proxy, an origin of its requests or an upload store).

A reader is made for one granule and holds its route: `read_ranges(ranges)` gives the bytes of each (offset, length) of
ranges for the metadata file object (ASF's _NisarRemoteFile, read by h5py), and the block readers give the chunks of
the data in blocks. `bbox_blocks` groups the chunks a bbox reaches into the blocks of the multi-offset request,
`in_order` runs the block reads in threads and gives their results in order, and `block_chunks` cuts a block's answers
into its chunks.

The functions use the transport of ASF (ASF._cache_range, ASF._cache_pieces, ASF._cache_groups, ASF._byte_range) and
its constants, imported inside each function: ASF imports this module, so a module-level import would be a cycle.

The NISAR raw (L0B RRSD) granules: raw_overlaps finds the RRSD granules that overlap an RSLC frame, raw_rows joins the
RSLC frames of ASF.search to them, raw_catalog finds the frames and granules of RRSD IDs, raw_frame reads the Doppler
centroid LUT and the outline of an RSLC frame for its raw crop, metadata_walk fetches a granule's HDF5 structure block by block (breadth first, one
request per dependency step) before h5py reads it, in both formats of the granules (superblock version 0 with symbol
table groups, and superblock version 2 with version 2 object headers, compact and dense links and dense attributes),
and raw_metadata and raw_writer make the crop file of one polarization. One recording may be stored in several granules that touch in time:
raw_joined and raw_pieces decide which granules continue it, in which frequencies; each gives its own file (raw_path with a
piece number), and every file lists them all (raw_list, raw_listed).

The crop of a NISAR raw (L0B RRSD) granule: the chunk index of an echo cube and the pulses and columns that hold the
echoes of a region.

An RRSD echo cube ``science/LSAR/RRSD/swaths/frequency{A,B}/txH/rx{H,V}/{HH,HV}`` is (pulses, columns), stored in chunks
(512 x 512 on the granules measured 2026-12-17) whose index is an HDF5 version-1 B-tree (data layout message version 3,
class 2 chunked). Its nodes are spread through the file, so the chunk-info calls of h5py, which walk the leaves from the
index start, read GiBs for a chunk in the middle. Here the tree is read node by node instead: chunk_btree parses the
dataset's object header for the root of the index, chunk_index descends it level by level, keeping only the nodes whose
keys meet the chunk rows wanted (one read per level; a node is ``24 + (2K + 1) * (8 + 8 * (rank + 1)) + 2K * 8`` bytes,
2616 bytes for K = 32 and rank 2).

The column c of a pulse holds the echo from the slant range ``R(c) = near_range + (c - column_offset) * spacing``
(column_offset 18.133 at 40 MHz, the atmosphere removed, measured 2026-12-20 at the Rosamond reflectors), and a target at
the slant range R fills the columns c(R) .. c(R) + chirp_samples - 1.
NISAR's beam points forward (Doppler centroid about 950-973 Hz): a target is at beam centre about 2.1 s before its
zero-Doppler time. raw_window maps a region on height layers to its beam-centre times (geo2rdr at the Doppler centroid
that doppler_line fits to the RSLC's dopplerCentroid LUT), widens them by half the synthetic aperture as the ALOS-1 raw
window does (utils_alos2_orbit.raw_window), and gives the pulses of that span and the columns of the slant ranges over
it, the chirp included; raw_echoes gives the times and slant ranges themselves, before they are clipped to a granule.
These five functions (chunk_btree, chunk_index, doppler_line, raw_echoes, raw_window) are pure: no network and no
file access (chunk_btree and chunk_index read through a callable).
"""
import math
import re
import struct

import numpy as np

from .utils_alos2_orbit import _A, _F, _ecef, _outline, geo2rdr, orbit_state

# Minimum total of a multi-range request (.../ranges.bin), the proxy's own message: "Total size 426567 below min 1048576".
# A block below it is fetched chunk by chunk with the single-range form (.../OFFSET/LENGTH.bin): measured on 2026-10-12,
# the proxy answers the two chunks of the failing block (228477 and 198090 bytes) with HTTP 200.
MIN_MULTI_BLOCK = 1024 * 1024  # 1 MB
MAX_MULTI_BLOCK = 128 * 1024 * 1024  # 128 MB max for multi-offset (15×7 aligned blocks)


def session_pool():
    """The kept sessions of one reader (cache_reader, direct_reader), shared by its threads: a request takes a free
    session (the last one given back) or makes one when none is free, and gives it back when it returns or raises, so the
    reader's connections are the most requests open at once, reused by all its reads and threads.

    Returns
    -------
    tuple of callables
        (session, close): session() is a context manager of one free plain requests.Session; close() closes the free
        sessions.

    Examples
    --------
    >>> session, close = session_pool()
    >>> with session() as sess:
    ...     pass
    >>> close()
    """
    import threading
    from contextlib import contextmanager

    from .HTTP import _NetrcFreeSession

    free = []
    lock = threading.Lock()

    @contextmanager
    def session():
        with lock:
            sess = free.pop() if free else _NetrcFreeSession()
        try:
            yield sess
        finally:
            with lock:
                free.append(sess)

    def close():
        for sess in free:
            sess.close()

    return session, close


def cache_reader(proxy, gid, size, min_rate, min_rate_window, retries, timeout_second, plain, store, compress, n_jobs):
    """The readers of granule gid on the cache route (ASF._download_nisar_via_cache): the cache proxy, an origin of plain
    files of its requests, or an upload store. No request is made here. The sessions of the granule's requests are kept
    in one pool (session_pool) for all its reads and threads.

    Parameters
    ----------
    proxy : str
        The base URL of the requests: the cache proxy (_NISAR_CACHE_PROXY of ASF) or an origin (ASF.download(origin=...)).
    gid : str
        The granule ID (without .h5).
    size : callable
        size() is the size of the granule's file in bytes (the size from the superblock), asked only when a metadata
        request is padded.
    min_rate : str or float
        Minimum transfer rate in bytes per second of each request (HTTP.resumed).
    min_rate_window : float
        Seconds over which min_rate is measured.
    retries : int
        Attempts without a byte of each request, the first one included.
    timeout_second : float
        Seconds to wait before the next attempt of a failed request.
    plain : bool
        True for an origin: a retry asks the same path for the rest.
    store : str or None
        The folder of ASF.upload: every answer stored under its request path; None: no store.
    compress : bool
        The gzip files of the answers (ASF._cache_groups, ASF._cache_range and ASF._cache_pieces compress).
    n_jobs : int or None
        The threads that send the multi-offset requests of one read_ranges call (in_order); None sends them one after
        another.

    Returns
    -------
    tuple of callables
        (read_ranges, read_block, read_single): read_ranges(ranges) the bytes of each (offset, length) of ranges, the
        read_ranges of _NisarRemoteFile; read_block(pieces) the (answers, cache_hit) of a block's pieces by the
        multi-offset request; read_single(offset, length) the (offset, length, content) of one chunk by the
        single-block request.

    Examples
    --------
    >>> read_ranges, read_block, read_single = cache_reader('https://nisar-cache-asf.insar.dev', 'GRANULE', lambda: 0,
    ...                                                     '100KB', 10, 3, 1, False, None, False, 8)
    """
    import functools

    from .ASF import ASF, _CACHE_KEY_BYTES, _CACHE_NAME_BYTES, _NISAR_HEAD_BYTES
    from .HTTP import MAGIC_HDF5

    # the reads run in the threads of in_order's pools, one pool per call
    session, _ = session_pool()

    def multi_range(pieces, what):
        """The bytes of the pieces of granule gid by the multi-offset request, resumed (ASF._cache_pieces, the
        retries of the route)."""
        # NISAR's HDF5 chunks are compressed already, so the reads ask an uncoded answer
        with session() as sess:
            return ASF._cache_pieces(proxy, gid, pieces, min_rate, min_rate_window, MIN_MULTI_BLOCK, session=sess,
                                     retries=retries, timeout_second=timeout_second, what=what, plain=plain,
                                     store=store, compress=compress, coded=False)

    # The most bytes of one metadata request to the proxy (single-block or multi-offset): 64 MiB, below the proxy's
    # 128 MB top limit
    MAX_METADATA_REQUEST = _NISAR_HEAD_BYTES
    # The characters a metadata request's padding may add to its path: the lengths of its first and last pieces grow
    # to below 2 MiB (a padded request is below 1 MiB), at most 7 digits each
    METADATA_PAD_CHARS = 2 * len(str(2 * MIN_MULTI_BLOCK))

    import bisect

    def hdf5_head(content):
        # a head that is not HDF5 is a broken answer: its bytes dropped, read again
        if not bytes(content[:8]).startswith(MAGIC_HDF5):
            raise IOError(f'Cache returned invalid metadata (not HDF5): {bytes(content[:100])!r}')

    def single(offset, length):
        # NISAR's HDF5 chunks are compressed already, so the reads ask an uncoded answer
        with session() as sess:
            content, _ = ASF._cache_range(proxy, gid, offset, length, min_rate, min_rate_window, session=sess,
                                          retries=retries, timeout_second=timeout_second, what='metadata download',
                                          check=hdf5_head if offset == 0 else None, plain=plain, store=store,
                                          compress=compress, coded=False)
        return content

    def multi(pieces):
        return multi_range(pieces, 'metadata download')[0]

    def read_ranges(ranges):
        """read_ranges of _NisarRemoteFile for granule gid: the bytes of each (offset, length) of ranges, each
        request resumed on its own ('metadata download', HTTP.resumed). One range: single-block requests
        (ASF._cache_range) of at most MAX_METADATA_REQUEST each; a head (offset 0) that is not HDF5 is read again,
        as a broken transfer. Several
        ranges: merged where they touch, cut into pieces of at most MAX_METADATA_REQUEST and packed in order into
        as few multi-offset requests (/GID/off_len,.../ranges.bin) as the limits allow (a total of at most
        MAX_METADATA_REQUEST, a path of at most _CACHE_KEY_BYTES and a list of at most _CACHE_NAME_BYTES, METADATA_PAD_CHARS
        of both kept for the padding); a request below MIN_MULTI_BLOCK is
        padded with the bytes after its last piece, up to the end of the file (size(), the size from the
        superblock), then before its first one, and the padding discarded (the padding of the first attempt: a
        retry asks for the pieces not read yet, multi_range). The requests do not depend on each other: n_jobs of them
        are sent side by side (in_order)."""
        if len(ranges) == 1:
            offset, length = ranges[0]
            parts = [single(o, min(MAX_METADATA_REQUEST, offset + length - o))
                     for o in range(offset, offset + length, MAX_METADATA_REQUEST)]
            # one request (such as the 64 MiB head): its buffer itself (a join would copy it)
            return [parts[0] if len(parts) == 1 else b''.join(parts)]
        spans = []
        for o, n in sorted(set(ranges)):
            if spans and o <= spans[-1][1]:
                spans[-1][1] = max(spans[-1][1], o + n)
            else:
                spans.append([o, o + n])
        pieces = [(o, min(MAX_METADATA_REQUEST, end - o))
                  for start, end in spans for o in range(start, end, MAX_METADATA_REQUEST)]
        groups = ASF._cache_groups(gid, pieces, _CACHE_KEY_BYTES, _CACHE_NAME_BYTES, max_total=MAX_METADATA_REQUEST,
                                   reserve=METADATA_PAD_CHARS, compress=compress)
        padded = []
        for group in groups:
            sent = list(group)
            need = MIN_MULTI_BLOCK - sum(n for _, n in group)
            if need > 0:
                o, n = sent[-1]
                after = max(0, min(need, size() - (o + n)))
                sent[-1] = (o, n + after)
                o, n = sent[0]
                before = max(0, min(need - after, o))
                sent[0] = (o - before, n + before)
            padded.append(sent)
        got = {}
        contents = in_order([functools.partial(multi, sent) for sent in padded], n_jobs)
        for content, group, sent in zip(contents, groups, padded):
            # the pieces in the answer: each sent piece in order, the requested bytes inside it
            pos = 0
            for (o, n), (sent_o, sent_n) in zip(group, sent):
                a = pos + o - sent_o
                # a piece that is the whole answer is its buffer itself (a slice or a join would copy it)
                got[o] = content if (a, n) == (0, len(content)) else content[a:a + n]
                pos += sent_n
        data = {}
        for start, end in spans:
            parts = [got[o] for o in range(start, end, MAX_METADATA_REQUEST)]
            data[start] = parts[0] if len(parts) == 1 else b''.join(parts)
        starts = [s for s, _ in spans]
        out = []
        for offset, length in ranges:
            start = starts[bisect.bisect_right(starts, offset) - 1]
            whole = offset == start and length == len(data[start])
            out.append(data[start] if whole else data[start][offset - start:offset - start + length])
        return out

    def read_block(pieces):
        """Download aligned 25x25km block via multi-offset API, resumed (multi_range): a transfer slower than
        min_rate or cut keeps its bytes, and the next request asks for the pieces not read yet. pieces: the runs of
        the block's chunks (ASF._cache_runs), in order, split into the requests whose path fits _CACHE_KEY_BYTES
        and whose list fits _CACHE_NAME_BYTES (ASF._cache_groups); a request below MIN_MULTI_BLOCK is read piece by
        piece by the single-block request. The requests are read one after another. Returns (answers, cache_hit):
        the answer of each request in order as its read returned it (the bytearray HTTP.resumed reads into, no
        copy, no join)."""
        answers, cache_hit = [], True
        for group in ASF._cache_groups(gid, pieces, _CACHE_KEY_BYTES, _CACHE_NAME_BYTES, compress=compress):
            if sum(n for _, n in group) >= MIN_MULTI_BLOCK:
                asked = [(group, multi_range(group, 'block download'))]
            else:
                # NISAR's HDF5 chunks are compressed already, so the reads ask an uncoded answer
                with session() as sess:
                    asked = [([(o, n)], ASF._cache_range(proxy, gid, o, n, min_rate, min_rate_window, session=sess,
                                                         retries=retries, timeout_second=timeout_second,
                                                         what='block download', plain=plain, store=store,
                                                         compress=compress, coded=False))
                             for o, n in group]
            for request, (content, hit) in asked:
                assert len(content) == sum(n for _, n in request), (len(content), request)
                answers.append(content)
                cache_hit = cache_hit and hit
        return answers, cache_hit

    def read_single(offset, length):
        """Download single chunk via single-block API (for small blocks), resumed (ASF._cache_range): a retry
        asks only for the bytes of the chunk not read yet. Returns (offset, length, content), content the answer as
        its read returned it (no copy)."""
        # NISAR's HDF5 chunks are compressed already, so the reads ask an uncoded answer
        with session() as sess:
            content, _ = ASF._cache_range(proxy, gid, offset, length, min_rate, min_rate_window, session=sess,
                                          retries=retries, timeout_second=timeout_second,
                                          what='single chunk download', plain=plain, store=store,
                                          compress=compress, coded=False)
        return (offset, length, content)

    return read_ranges, read_block, read_single


def bbox_blocks(chunk_info, az_chunk_start, az_chunk_end, rg_chunk_start, rg_chunk_end):
    """Create optimized blocks for bbox download - only exact chunks needed.

    Groups chunks into ~64MB blocks for efficient HTTP requests while
    downloading only the chunks that cover the bbox area.
    Worker handles defragmentation (merging with 16MB gap threshold).

    Returns list of dicts with 'chunks' (raw chunk offsets) and 'total_size'.

    Parameters
    ----------
    chunk_info : dict or None
        The chunk index of one dataset (ASF._nisar_get_chunk_info): its 'chunks', each a dict with 'row', 'col'
        (chunk indices), 'offset' and 'size'. None or empty gives no block.
    az_chunk_start, az_chunk_end : int
        The chunk rows of the bbox, end exclusive.
    rg_chunk_start, rg_chunk_end : int
        The chunk columns of the bbox, end exclusive.

    Returns
    -------
    list of dict
        Each dict: {'az_block': int, 'rg_block': int, 'chunks': list of (offset, size), 'total_size': int}: one block
        when the chunks total at most MAX_MULTI_BLOCK, else blocks of whole chunk rows of about 64 MB.

    Examples
    --------
    >>> bbox_blocks({'chunks': [{'row': 0, 'col': 0, 'offset': 0, 'size': 10},
    ...                         {'row': 0, 'col': 1, 'offset': 10, 'size': 10}]}, 0, 1, 1, 2)
    [{'az_block': 0, 'rg_block': 0, 'chunks': [(10, 10)], 'total_size': 10}]
    """
    if not chunk_info:
        return []

    chunks = chunk_info['chunks']
    chunk_lookup = {(c['row'], c['col']): c for c in chunks}

    # Collect only chunks within bbox range
    raw_chunks = []
    for row in range(az_chunk_start, az_chunk_end):
        for col in range(rg_chunk_start, rg_chunk_end):
            if (row, col) in chunk_lookup:
                c = chunk_lookup[(row, col)]
                raw_chunks.append((c['offset'], c['size']))

    if not raw_chunks:
        return []

    # Pass raw chunks directly - worker handles defragmentation
    total_size = sum(size for _, size in raw_chunks)

    # Return as single block (or split if too large)
    if total_size <= MAX_MULTI_BLOCK:
        return [{
            'az_block': 0,
            'rg_block': 0,
            'chunks': raw_chunks,
            'total_size': total_size
        }]
    else:
        # Split into multiple blocks if too large
        # Group by azimuth rows
        blocks = []
        current_chunks = []
        current_size = 0
        BLOCK_TARGET = 64 * 1024 * 1024  # 64MB target per block

        for row in range(az_chunk_start, az_chunk_end):
            row_chunks = []
            for col in range(rg_chunk_start, rg_chunk_end):
                if (row, col) in chunk_lookup:
                    c = chunk_lookup[(row, col)]
                    row_chunks.append((c['offset'], c['size']))

            row_size = sum(s for _, s in row_chunks)
            if current_size + row_size > BLOCK_TARGET and current_chunks:
                # Flush current block
                blocks.append({
                    'az_block': len(blocks),
                    'rg_block': 0,
                    'chunks': current_chunks,
                    'total_size': current_size
                })
                current_chunks = []
                current_size = 0

            current_chunks.extend(row_chunks)
            current_size += row_size

        # Flush remaining
        if current_chunks:
            blocks.append({
                'az_block': len(blocks),
                'rg_block': 0,
                'chunks': current_chunks,
                'total_size': current_size
            })

        return blocks


def in_order(tasks, n_jobs):
    """The results of tasks (callables without arguments) in their order. n_jobs None: each run inline in turn.
    Otherwise a ThreadPoolExecutor of n_jobs threads with a window of at most 2 * n_jobs
    tasks submitted and not yet taken: the next task is submitted only when the caller comes back for the next
    result, so a slow early task holds at most the window behind it (joblib's ordered generator dispatches a
    task when one completes, not when its result is taken). A task's error is raised where its result is taken,
    and then the tasks not started are cancelled and the running ones waited for (also when the caller closes
    the generator).

    Parameters
    ----------
    tasks : iterable of callables
        The tasks, each called without arguments; taken from the iterable only when submitted.
    n_jobs : int or None
        The threads of the pool; None runs each task inline, one after another.

    Returns
    -------
    generator
        The result of each task, in the order of tasks.

    Examples
    --------
    >>> list(in_order([lambda: 1, lambda: 2], None))
    [1, 2]
    """
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor
    if n_jobs is None:
        for task in tasks:
            yield task()
        return
    window = 2 * n_jobs
    pending = deque()
    with ThreadPoolExecutor(max_workers=n_jobs) as pool:
        try:
            for task in tasks:
                if len(pending) == window:
                    yield pending.popleft().result()
                pending.append(pool.submit(task))
            while pending:
                yield pending.popleft().result()
        except BaseException:
            # the with-block's exit does not cancel the tasks not started
            pool.shutdown(wait=True, cancel_futures=True)
            raise


def block_chunks(chunks, answers):
    """The (offset, bytes) of a block's chunks, each a memoryview slice of its answer (no copy). Each chunk lies
    in one answer: ASF._cache_groups keeps every piece whole and a piece is a run of whole chunks, so the block's
    chunks in order walk through its answers exactly, each walk ending at its answer's end.

    Parameters
    ----------
    chunks : list of (offset, size)
        The block's chunks in order.
    answers : list of bytes-like
        The answers of the block's requests in order (cache_reader's read_block).

    Returns
    -------
    list of (offset, memoryview)
        Each chunk's offset and its bytes.

    Examples
    --------
    >>> [(o, bytes(v)) for o, v in block_chunks([(0, 2), (2, 1)], [b'abc'])]
    [(0, b'ab'), (2, b'c')]
    """
    pairs, i = [], 0
    for answer in answers:
        view, pos = memoryview(answer), 0
        while pos < len(answer):
            chunk_off, chunk_size = chunks[i]
            pairs.append((chunk_off, view[pos:pos + chunk_size]))
            pos += chunk_size
            i += 1
        assert pos == len(answer), (pos, len(answer))
    assert i == len(chunks), (i, len(chunks))
    return pairs


def direct_reader(url, auth_tuple, http_session, min_rate, min_rate_window, retries, timeout_second, granule_id, bar,
                  n_jobs, gap=16 * 1024 * 1024):
    """The readers of one granule on the direct route (ASF._download_nisar, with an account): HTTP Range requests,
    every read resumed (ASF._byte_range, its own attempts). The signed URL of a read is the one the
    next read uses (the metadata reads and the data blocks); None before the first read. No request is made here.

    The first read follows the login redirect on http_session; every read to the signed URL goes over a plain
    requests.Session of these readers (ASF._byte_range signed_session, never the login session, which may carry the
    Earthdata auth), from one pool for all the reads of the granule (session_pool: one kept connection per request open
    at once), closed when a read raises and when both readers are dropped. One reader per granule: its sessions are never
    shared with another granule or process.

    Parameters
    ----------
    url : str
        The granule's URL (ASF search).
    auth_tuple : tuple
        (username, password) of the ASF login.
    http_session : requests.Session
        The ASF login session (ASF._get_asf_session).
    min_rate : str or float
        Bytes per second each byte-range request must keep (HTTP.resumed).
    min_rate_window : float
        Seconds over which the rate is averaged.
    retries : int
        Attempts without a byte of each read, the first one included.
    timeout_second : float
        Seconds waited between the attempts of one read.
    granule_id : str
        The granule ID, in the texts of the metadata reads.
    bar : callable
        bar() is the current metadata progress bar, or None: it counts the bytes of the metadata regions.
    n_jobs : int or None
        The threads that read the regions of one read_ranges call after its first one (in_order); None reads them one
        after another.
    gap : int
        The longest gap in bytes between two ranges of one read_ranges call that are read as one region (the gap's
        bytes read through). Default 16 MiB (the RSLC metadata); download_raw passes _RAW_DIRECT_GAP for the RRSD.

    Returns
    -------
    tuple of callables
        (read_ranges, read_block): read_ranges(ranges) the bytes of each (offset, length) of ranges, the read_ranges of
        _NisarRemoteFile; read_block(start, end, pbar, what) the bytes start..end of the granule, counted by pbar,
        what the text of its failures.

    Examples
    --------
    >>> read_ranges, read_block = direct_reader('https://example.invalid/GRANULE.h5', ('user', 'password'), None,
    ...                                         '100KB', 10, 3, 1, 'GRANULE', lambda: None, 8)
    """
    import functools
    import weakref
    from .ASF import ASF, _NISAR_BLOCK_BYTES

    # the signed URL of a read is the one the next read uses (the metadata reads and the data blocks)
    signed_url = None
    # the readers' plain sessions of their signed-URL reads (never the login session), closed when a read raises and
    # when both readers are dropped (below)
    session, close = session_pool()

    def signed_range(start, end, pbar, what, check=None):
        """The bytes start..end of the granule (ASF._byte_range, its own attempts), a new signed URL of the read kept
        for the next ones; a read that raises closes its session (a later read opens a new connection). When the kept URL
        expires, each read that was given it renews it for itself on the login session, so one expiry costs at most one
        login per thread; a read that ends later with the URL it was given does not put that one back."""
        nonlocal signed_url
        given = signed_url
        with session() as signed_session:
            try:
                data, signed = ASF._byte_range(
                    url, start, end, auth_tuple, min_rate, min_rate_window,
                    pbar=pbar, http_session=http_session, signed_url=given, retries=retries,
                    timeout_second=timeout_second, what=what, check=check, signed_session=signed_session
                )
            except BaseException:
                signed_session.close()
                raise
        if signed != given:
            signed_url = signed
        return data

    def hdf5_head(data):
        # the head of the granule is HDF5, or the answer is broken: its bytes dropped, read again
        if bytes(data[:4]) != b'\x89HDF':
            raise IOError(f'Server returned invalid response (not HDF5): {bytes(data[:100])!r}')

    def read_ranges(ranges):
        """The bytes of each (offset, length) of ranges (_NisarRemoteFile): the ranges merged into regions of
        at most _NISAR_BLOCK_BYTES (gaps up to gap bytes read through), each region one Range request on its own
        (read, with its attempts: ASF._byte_range resumes it, a head that is not HDF5 read again), then each range
        sliced out of its region. The first region is read alone: its read gives the signed URL (a new one when the
        kept one has expired) that the others, n_jobs side by side (in_order), use."""
        import bisect
        starts, tasks = [], []
        for start, length, _ in ASF._nisar_merge_chunks_to_regions(
                [(int(o), int(n)) for o, n in ranges], gap, max_size=_NISAR_BLOCK_BYTES):
            end = start + length
            if bar() is not None:
                bar().total += length
                bar().refresh()

            # the region resumed (ASF._byte_range, its own attempts)
            starts.append(start)
            tasks.append(functools.partial(
                signed_range, start, end, bar(), f'downloading {granule_id} metadata bytes {start}..{end}',
                check=hdf5_head if start == 0 else None))
        regions = [*in_order(tasks[:1], None), *in_order(tasks[1:], n_jobs)]
        out = []
        for offset, length in ranges:
            i = bisect.bisect_right(starts, offset) - 1
            start, data = starts[i], regions[i]
            # a range that is its whole region is the region's buffer itself (a slice would copy it)
            whole = offset == start and length == len(data)
            out.append(data if whole else data[offset - start:offset - start + length])
        return out

    def read_block(start, end, pbar, what):
        """The bytes start..end of the granule, resumed (ASF._byte_range, its own attempts), counted by pbar; what is
        the text of its failures. The caller may read blocks in several threads."""
        return signed_range(start, end, pbar, what)

    # the readers are done when both are dropped, and with them signed_range, which only they hold: its sessions
    # closed then
    weakref.finalize(signed_range, close)
    return read_ranges, read_block


# The seconds before and after an RSLC frame's name times in which an RRSD granule can have echoes of its crop: the beam points
# forward, so the echoes of a line come before its zero-Doppler time, the synthetic aperture extends them on both sides, and at a
# joined cut the crop reaches up to two apertures farther (raw_extended)
_RAW_NEIGHBOUR_SECONDS = 15
# The largest pulse gap in seconds between two RRSD granules of one recording: a few pulse intervals. A longer gap leaves a hole in
# the synthetic aperture
_RAW_JOIN_GAP = 0.002
# The group of a crop file that lists the files of its date (raw_list)
_RAW_LIST = 'science/LSAR/RRSD/metadata/pieces'
# NISAR raw (L0B RRSD) granule name (fileID), one observation (a piece of a datatake in one radar mode) without frame, mode or polarization:
# level config product cycle track direction segment start stop crid coverage source counter
RAW_NAME = re.compile(
    r'^NISAR_L(?P<level>\d)_(?P<config>[A-Z]{2})_(?P<product>RRSD)_(?P<cycle>\d{3})_(?P<track>\d{3})'
    r'_(?P<direction>[AD])_(?P<segment>\d{3}[A-Z])_(?P<start>\d{8}T\d{6})_(?P<stop>\d{8}T\d{6})'
    r'_(?P<crid>[A-Z]\d{5})_(?P<coverage>[A-Z])_(?P<source>[A-Z])_(?P<counter>\d{3})$')

# The undefined address of HDF5 (a chunked dataset with no chunk written has no index)
_UNDEFINED = 0xFFFFFFFFFFFFFFFF
# The read-ahead and the gaps of download_raw's RRSD metadata (metadata_walk's ahead and gap, raw_metadata's values prefetch, the
# direct route's read_ranges), measured live on the RRSD granule
# NISAR_L0_PR_RRSD_009_019_A_156S_20251229T120500_20251229T121145_P05023_F_J_001 (2026-12-17; download_raw's sequence for
# HH, frequency A, after its 16 MiB head; direct route: every request one Range request, the bytes needed by the walk and the values
# outside the head are 39.36 MB; requests are the HTTP requests after the head, resumed attempts included): ahead 0 / 4 KiB / 16 KiB
# (walk gap 64 KiB, values gap 256 KiB): 15 / 8 / 7 steps, 1,715 / 1,263 / 1,257 requests, 39.8 / 41.8 / 50.7 MB; ahead 4 KiB with
# values gap 1 MiB: 1,175 requests, 109.5 MB (with ahead 16 KiB 118.3 MB, above 3 x 39.36 MB). Chosen: the fewest requests whose
# bytes stay below three times the needed bytes
# The bytes fetched past the end of each block of metadata_walk: the next blocks HDF5 writes right after a header (B-tree, local heap,
# names) arrive in the same step
_WALK_AHEAD = 4 * 1024
# The gap of metadata_walk: the parts of a step that lie at most this many bytes apart are fetched as one range
_WALK_GAP = 64 * 1024
# The gap of raw_metadata's values prefetch: the value ranges that lie at most this many bytes apart are fetched as one range
_VALUES_GAP = 1024 * 1024
# The merge gap of the direct route's read_ranges for the RRSD granule (direct_reader(..., gap=)): each region one Range request
_RAW_DIRECT_GAP = 64 * 1024
# The column offset of raw_window (column c holds the echo from near_range + (c - column_offset) * spacing) of a frequency, by its
# swaths/frequency{F}/tx{T}/rangeBandwidth in Hz, used by download_raw: the radar's timing constant without the atmosphere and
# without the range-Doppler coupling of the chirp, the values as measured, not rounded. Measured 2026-12-20 with a coherent
# one-point focus at the Rosamond corner reflectors 13-27 (three dates of track 034 frame 019, P05036, mode 4005): each
# reflector's peak refined below the 0.25 column trial step (a parabola through the three trials about the largest score), the
# range-Doppler coupling compensated as insardev_ecef utils_raw.backproject compensates it (each pulse read at the delay minus
# f / kr, f the target's Doppler at the pulse, kr the chirp slope), the troposphere (ERA5) and the ionosphere (IONEX) removed;
# the median over the dates: rangeBandwidth 40 MHz (frequency A) 18.133 columns, 5 MHz (frequency B) 0.573 columns. The raw
# readings (about 20.24 and 0.82 columns, the coupling compensated) include the troposphere and the ionosphere, about +2.1 columns
# at 40 MHz and +0.25 at 5 MHz on these dates; the coupling is +0.038 and +0.005 columns at the 960 Hz Doppler of these data. An
# earlier raw reading (2026-12-17, track 009 frame 019, P05023) was 19.0 +-1 at 40 MHz. Modes measured: 4005 (A 40 MHz, B 5 MHz).
# Not measured, for later: 2005 (A 20 MHz), the 77 MHz modes and the quad-pol modes; a delay counted in samples can change with the
# sample rate and the filter, so a bandwidth not listed keeps the frequency's whole width
_RAW_COLUMN_OFFSETS = {40000000.0: 18.133, 5000000.0: 0.573}

# The data layout classes and the chunk index types of the layout message (version 4 and later), as HDF5 names them
_LAYOUT_CLASSES = {0: 'compact', 1: 'contiguous', 2: 'chunked', 3: 'virtual'}
_INDEX_TYPES = {1: 'single chunk', 2: 'implicit', 3: 'fixed array', 4: 'extensible array', 5: 'version 2 B-tree'}


def _messages(block, start, end, version, creation_order):
    """
    The header messages of an object header block: ``(type, data)`` pairs in their order.

    Parameters
    ----------
    block : bytes
        The block.
    start, end : int
        The positions of the first message and of the end of the messages in the block.
    version : int
        The object header version: 1 (8-byte message headers: type u16, size u16, flags, 3 reserved bytes) or 2 (type u8,
        size u16, flags, and a 2-byte creation order when ``creation_order``). A gap shorter than a message header ends
        the messages of a version-2 block.
    creation_order : bool
        Version 2: the message headers hold the creation order.

    Returns
    -------
    list of tuple
        ``(type, data)`` per message.

    Examples
    --------
    >>> _messages(bytes(8) + b'\\x08\\x00\\x00\\x00' + bytes(8), 8, 12, 2, False)
    [(8, b'')]
    """
    messages = []
    position = start
    head = 8 if version == 1 else (6 if creation_order else 4)
    while position + head <= end:
        if version == 1:
            kind, size = struct.unpack('<HH', block[position:position + 4])
        else:
            kind, size = block[position], struct.unpack('<H', block[position + 1:position + 3])[0]
        position += head
        messages.append((kind, bytes(block[position:position + size])))
        position += size
    return messages


def _layout(data):
    """
    The v1 B-tree root, rank and chunk shape of a data layout message.

    Parameters
    ----------
    data : bytes
        The message data (type 8).

    Returns
    -------
    dict
        ``{'btree': address, 'rank': rank, 'chunk': tuple}``.

    Raises
    ------
    ValueError
        A layout other than version 3 chunked, named by its version, class and (version 4 and later) chunk index type.

    Examples
    --------
    >>> _layout(bytes([3, 2, 3]) + (4096).to_bytes(8, 'little') + struct.pack('<3I', 512, 512, 4))
    {'btree': 4096, 'rank': 2, 'chunk': (512, 512)}
    """
    version = data[0]
    if version in (1, 2):
        kind = data[2]
    else:
        kind = data[1]
    name = _LAYOUT_CLASSES.get(kind, f'class {kind}')
    if version == 3 and kind == 2:
        dimensions = data[2]
        btree = struct.unpack('<Q', data[3:11])[0]
        sizes = struct.unpack(f'<{dimensions}I', data[11:11 + 4 * dimensions])
        # the last size is that of a dataset element: the chunk shape is the others
        return {'btree': btree, 'rank': dimensions - 1, 'chunk': tuple(int(v) for v in sizes[:-1])}
    if version >= 4 and kind == 2:
        dimensions, encoded = data[3], data[4]
        index = data[5 + dimensions * encoded]
        name = f"chunked with the chunk index '{_INDEX_TYPES.get(index, f'type {index}')}'"
    raise ValueError(f'data layout message version {version}, {name}: a version 3 chunked layout (version 1 B-tree '
                     f'index) is needed')


def chunk_btree(read, address):
    """
    The chunk index of a chunked HDF5 dataset from its object header: the root of its version-1 B-tree, its rank and
    its chunk shape.

    The object header at ``address`` is read (version 1, or version 2 with the signature ``OHDR``), its messages walked
    in order, following the continuation messages (type 0x10: the address and length of the next block; a version-2
    block starts with ``OCHK`` and ends with a checksum), until the data layout message (type 8) is found. Addresses
    and lengths are taken as 8 bytes (the superblock's default).

    Parameters
    ----------
    read : callable
        ``read(ranges)`` takes a list of ``(offset, length)`` and returns a list of bytes, one per range.
    address : int
        The address of the dataset's object header (the hard link's address).

    Returns
    -------
    dict
        ``{'btree': the address of the v1 B-tree root, 'rank': the dataset rank, 'chunk': the chunk shape (rank
        values)}``.

    Raises
    ------
    ValueError
        An object header of another version, no layout message, or a layout other than version 3 chunked (named by
        its version, class and chunk index type).

    Examples
    --------
    >>> chunk_btree(lambda ranges: [remote_bytes(offset, length) for offset, length in ranges], 2048)
    """
    prefix = read([(address, 64)])[0]
    if prefix[:4] == b'OHDR':
        version, flags = prefix[4], prefix[5]
        position = 6 + (16 if flags & 0x20 else 0) + (4 if flags & 0x10 else 0)
        width = 1 << (flags & 0x03)
        size = int.from_bytes(prefix[position:position + width], 'little')
        position += width
        block = read([(address, position + size)])[0]
        creation_order = bool(flags & 0x04)
        messages = _messages(block, position, position + size, 2, creation_order)
    elif prefix[0] == 1:
        version, creation_order = 1, False
        size = struct.unpack('<I', prefix[8:12])[0]
        block = read([(address, 16 + size)])[0]
        messages = _messages(block, 16, 16 + size, 1, False)
    else:
        raise ValueError(f'object header at {address}: version {prefix[0]}, neither version 1 nor OHDR')
    pending = []
    while True:
        for kind, data in messages:
            if kind == 8:
                return _layout(data)
            if kind == 0x10:
                pending.append(struct.unpack('<QQ', data[:16]))
        if not pending:
            raise ValueError(f'object header at {address}: no data layout message')
        offset, length = pending.pop(0)
        block = read([(offset, length)])[0]
        if version == 1:
            messages = _messages(block, 0, length, 1, False)
        else:
            if block[:4] != b'OCHK':
                raise ValueError(f'object header continuation at {offset}: signature {bytes(block[:4])!r}, not OCHK')
            messages = _messages(block, 4, length - 4, 2, creation_order)


def chunk_index(read, root, chunk, rows, k=32):
    """
    The chunks of chunk rows of a dataset from its version-1 chunk B-tree, read level by level.

    The tree is descended from ``root``: each level's nodes are read in one ``read`` call, every node
    ``24 + (2k + 1) * (8 + 8 * (rank + 1)) + 2k * 8`` bytes (the header, 2k + 1 keys of the chunk size, filter mask and
    rank + 1 element offsets, and 2k child addresses). Each node's signature ``TREE``, its type 1 (chunk data) and its
    level are checked. At an internal node only the children whose key range [key_i, key_{i+1}) meets the element
    offsets of the rows, ``[(first * chunk[0], 0, ...), (end * chunk[0], 0, ...))``, are kept (offsets compared as
    tuples, as the tree orders them); at a leaf the chunks whose offset lies in it.

    Parameters
    ----------
    read : callable
        ``read(ranges)`` takes a list of ``(offset, length)`` and returns a list of bytes, one per range.
    root : int
        The address of the B-tree root (chunk_btree's ``'btree'``); the undefined address (no chunk written) gives no
        chunk.
    chunk : tuple of int
        The chunk shape (chunk_btree's ``'chunk'``); its length is the dataset rank.
    rows : tuple of int
        ``(first, end)``: the chunk rows (chunk indices along the first axis), end exclusive.
    k : int, optional
        The B-tree's K for chunk indexes (the superblock's indexed storage internal node K). Default 32.

    Returns
    -------
    list of dict
        One per chunk, sorted by its offsets (by ``(row, col)`` for rank 2): ``'row'``, ``'col'`` (the chunk indices
        along the first two axes; ``col`` 0 for rank 1), ``'offset'`` (the chunk's address), ``'size'`` (its stored
        bytes) and ``'mask'`` (its filter mask).

    Raises
    ------
    ValueError
        A node whose signature, type or level is wrong, or whose bytes are too short.

    Examples
    --------
    >>> chunk_index(lambda ranges: [remote_bytes(offset, length) for offset, length in ranges], 4096, (512, 512), (10, 12))
    """
    first, end = (int(v) for v in rows)
    if end <= first or root == _UNDEFINED:
        return []
    chunk = tuple(int(v) for v in chunk)
    dimensions = len(chunk) + 1
    key_size = 8 + 8 * dimensions
    node_size = 24 + (2 * k + 1) * key_size + 2 * k * 8
    low = (first * chunk[0],) + (0,) * (dimensions - 1)
    high = (end * chunk[0],) + (0,) * (dimensions - 1)
    found = []
    frontier, level = [int(root)], None
    while frontier:
        blobs = read([(address, node_size) for address in frontier])
        children = []
        for address, blob in zip(frontier, blobs):
            if len(blob) < 24 or blob[:4] != b'TREE':
                raise ValueError(f'B-tree node at {address}: signature {bytes(blob[:4])!r}, not TREE')
            kind, node_level, used = blob[4], blob[5], struct.unpack('<H', blob[6:8])[0]
            if kind != 1:
                raise ValueError(f'B-tree node at {address}: type {kind}, not 1 (chunk data)')
            if level is None:
                level = node_level
            if node_level != level:
                raise ValueError(f'B-tree node at {address}: level {node_level}, {level} expected')
            if used > 2 * k or len(blob) < 24 + (used + 1) * key_size + used * 8:
                raise ValueError(f'B-tree node at {address}: {used} entries in {len(blob)} bytes (K {k})')
            keys, addresses = [], []
            position = 24
            for index in range(used + 1):
                size, mask = struct.unpack('<II', blob[position:position + 8])
                offsets = struct.unpack(f'<{dimensions}Q', blob[position + 8:position + key_size])
                keys.append((size, mask, offsets))
                position += key_size
                if index < used:
                    addresses.append(struct.unpack('<Q', blob[position:position + 8])[0])
                    position += 8
            for index in range(used):
                offsets = keys[index][2]
                if level == 0:
                    if low <= offsets < high:
                        found.append({'row': offsets[0] // chunk[0],
                                      'col': offsets[1] // chunk[1] if len(chunk) > 1 else 0,
                                      'offset': addresses[index], 'size': keys[index][0], 'mask': keys[index][1],
                                      'key': offsets})
                elif offsets < high and keys[index + 1][2] > low:
                    children.append(addresses[index])
        frontier = children if level > 0 else []
        level -= 1
    found.sort(key=lambda item: item['key'])
    for item in found:
        del item['key']
    return found


def _attribute_heaps(data):
    """
    The global heap collections that an attribute message's variable-length values point to.

    Parameters
    ----------
    data : bytes
        The message data (type 0x0C), version 1 (name, datatype and dataspace padded to 8 bytes), 2 or 3 (not padded;
        version 3 with an encoding byte).

    Returns
    -------
    list of int
        The collection address of each value of a variable-length datatype (class 9), in order; none for another
        datatype, a shared datatype or dataspace, or an empty value.

    Examples
    --------
    >>> _attribute_heaps(bytes(8))
    []
    """
    version = data[0]
    if version not in (1, 2, 3) or (version > 1 and data[1] & 0x03):
        return []
    # version 1 pads the name, datatype and dataspace to multiples of 8 bytes
    align = 8 if version == 1 else 1
    position = 9 if version == 3 else 8
    name_size, type_size, space_size = struct.unpack('<HHH', data[2:8])
    position += -(-name_size // align) * align
    datatype = data[position:position + type_size]
    position += -(-type_size // align) * align
    space = data[position:position + space_size]
    position += -(-space_size // align) * align
    if not datatype or datatype[0] & 0x0F != 9 or not space:
        return []
    # the dataspace: version 1 (rank, flags, 5 reserved bytes, then the sizes), version 2 (rank, flags, type: 2 null)
    rank = space[1]
    if space[0] == 1:
        sizes = struct.unpack(f'<{rank}Q', space[8:8 + 8 * rank])
    elif space[0] == 2:
        if space[3] == 2:
            return []
        sizes = struct.unpack(f'<{rank}Q', space[4:4 + 8 * rank])
    else:
        return []
    count = math.prod(sizes)
    # a value: its length (4 bytes), then its global heap ID (the collection address, 8 bytes, and the object index)
    heaps = []
    for i in range(count):
        value = data[position + 16 * i:position + 16 * i + 16]
        if len(value) < 16:
            break
        length, address = struct.unpack('<IQ', value[:12])
        if length and address not in (0, _UNDEFINED):
            heaps.append(address)
    return heaps


def _link(data):
    """
    The name and the object header address of a link message.

    Parameters
    ----------
    data : bytes
        The message data (type 0x06, version 1): flags, the optional link type, creation order and character set, the
        name length (1, 2, 4 or 8 bytes by the flags), the name, then the link information.

    Returns
    -------
    tuple
        ``(name, address)``: the address of the object header a hard link names, None for a soft, external or
        user-defined link (it names no object of the file).

    Examples
    --------
    >>> _link(bytes([1, 0, 2]) + b'HH' + (4096).to_bytes(8, 'little'))
    ('HH', 4096)
    """
    flags = data[1]
    position = 2
    kind = 0
    if flags & 0x08:
        kind = data[position]
        position += 1
    if flags & 0x04:
        position += 8
    if flags & 0x10:
        position += 1
    width = 1 << (flags & 0x03)
    size = int.from_bytes(data[position:position + width], 'little')
    position += width
    name = bytes(data[position:position + size]).decode()
    position += size
    if kind != 0:
        return name, None
    return name, struct.unpack('<Q', data[position:position + 8])[0]


def _fractal_heap(block, address):
    """
    The fields of a fractal heap header (``FRHP``, 146 bytes for 8-byte offsets and lengths and no I/O filters) that
    locate its blocks and objects.

    Parameters
    ----------
    block : bytes
        The header's bytes.
    address : int
        Its address (named in the errors).

    Returns
    -------
    dict
        'address', 'id' (the heap ID length), 'width' (of the doubling table), 'start' (the starting block size),
        'direct' (the maximum direct block size), 'managed' (the maximum size of managed objects), 'bits' (the maximum
        heap size, log2), 'space' (the address of the free-space manager header ``FSHD`` of its managed blocks), 'root'
        (the root block's address), 'rows' (the current rows of the root indirect block, 0 when the root is a direct
        block), 'direct_rows' (the rows of direct blocks of an indirect block: ``log2(direct) - log2(start) + 2``),
        'offset' (the bytes of a block offset and of a managed object's offset in its heap ID: the maximum heap size
        divided by 8, rounded up) and 'length' (the bytes of a managed object's length in its heap ID, as HDF5 sets it:
        the smaller of ``(log2(direct) + 7) // 8`` and ``log2(managed) // 8 + 1``, with the integer log2; one byte
        fewer than the fewest bytes that hold ``min(direct, managed)`` when the maximum direct block size is that
        minimum, as 65536 is in the example).

    Raises
    ------
    ValueError
        A signature other than ``FRHP``, or a heap with I/O filters (its encoded length above 0).

    Examples
    --------
    >>> _fractal_heap(remote_bytes(3846, 146), 3846)
    >>> _fractal_heap(b'FRHP' + bytes(6) + (65536).to_bytes(4, 'little') + bytes(96) + (4).to_bytes(2, 'little') + (512).to_bytes(8, 'little') + (65536).to_bytes(8, 'little') + (32).to_bytes(2, 'little') + bytes(16), 0)['length']
    2
    """
    if bytes(block[:4]) != b'FRHP':
        raise ValueError(f'HDF5 structure at {address}: signature {bytes(block[:4])!r}, not {b"FRHP"!r}')
    identifier, filters = struct.unpack('<HH', block[5:9])
    if filters:
        raise ValueError(f'HDF5 fractal heap at {address}: I/O filters ({filters} bytes encoded), metadata_walk reads '
                         f'unfiltered heaps')
    managed = struct.unpack('<I', block[10:14])[0]
    space = struct.unpack('<Q', block[38:46])[0]
    width = struct.unpack('<H', block[110:112])[0]
    start, direct = struct.unpack('<QQ', block[112:128])
    bits = struct.unpack('<H', block[128:130])[0]
    root = struct.unpack('<Q', block[132:140])[0]
    rows = struct.unpack('<H', block[140:142])[0]
    # HDF5 (H5HF__hdr_finish_init_phase1): MIN(H5HF_SIZEOF_OFFSET_LEN(direct), H5VM_limit_enc_size(managed))
    length = min(((direct.bit_length() - 1) + 7) // 8, (managed.bit_length() - 1) // 8 + 1)
    return {'address': address, 'id': identifier, 'width': width, 'start': start, 'direct': direct, 'managed': managed,
            'bits': bits, 'space': space, 'root': root, 'rows': rows,
            'direct_rows': (direct.bit_length() - 1) - (start.bit_length() - 1) + 2,
            'offset': (bits + 7) // 8, 'length': length}


def _heap_indirect_size(heap, rows):
    """
    The bytes of a fractal heap indirect block (``FHIB``) of rows rows (no I/O filters): signature, version, heap header
    address, block offset, the addresses of its child direct blocks (``min(rows, direct_rows) * width``) and child
    indirect blocks (``(rows - direct_rows) * width`` when more rows), checksum.

    Parameters
    ----------
    heap : dict
        _fractal_heap's fields.
    rows : int
        The rows of the indirect block.

    Returns
    -------
    int
        Its size in bytes.

    Examples
    --------
    >>> _heap_indirect_size({'offset': 4, 'width': 4, 'direct_rows': 9}, 1)
    53
    """
    entries = (min(rows, heap['direct_rows']) + max(0, rows - heap['direct_rows'])) * heap['width']
    return 4 + 1 + 8 + heap['offset'] + 8 * entries + 4


def _heap_children(block, heap, rows):
    """
    The child blocks of a fractal heap indirect block (``FHIB``): its direct blocks, each of the size of its row of the
    doubling table (the starting block size in rows 0 and 1, doubled in each next row), then its indirect blocks, each of
    the rows that cover its row's block size (``log2(size) - log2(start) - log2(width) + 1``: the heap address space of
    those rows is the block size).

    Parameters
    ----------
    block : bytes
        The indirect block's bytes.
    heap : dict
        _fractal_heap's fields.
    rows : int
        The rows of the indirect block.

    Returns
    -------
    list of tuple
        ``(address, size, rows)`` per child entry in order: rows None for a direct block; the undefined address for an
        entry not allocated.

    Examples
    --------
    >>> _heap_children(bytes(13 + 4) + (8192).to_bytes(8, 'little') + bytes(28), {'offset': 4, 'width': 4, 'direct_rows': 9, 'start': 512}, 1)[0]
    (8192, 512, None)
    """
    width, start = heap['width'], heap['start']
    position = 13 + heap['offset']
    children = []
    for i in range(min(rows, heap['direct_rows']) * width):
        address = struct.unpack('<Q', block[position:position + 8])[0]
        position += 8
        children.append((address, start << max(0, i // width - 1), None))
    for i in range(max(0, rows - heap['direct_rows']) * width):
        address = struct.unpack('<Q', block[position:position + 8])[0]
        position += 8
        size = start << (heap['direct_rows'] + i // width - 1)
        child = (size.bit_length() - 1) - (start.bit_length() - 1) - (width.bit_length() - 1) + 1
        children.append((address, _heap_indirect_size(heap, child), child))
    return children


def _heap_object(heap, heap_id, direct, read):
    """
    The bytes of a fractal heap object from its heap ID.

    A managed ID (type 0) holds the object's offset in the heap address space ('offset' bytes) and its length ('length'
    bytes); the object is the bytes at that offset of the direct block whose range ``[block offset, block offset +
    size)`` holds it (the offset counted from the block's first byte). A tiny ID (type 2) holds the object: its length
    less 1 in the low 4 bits of the first byte (heap IDs of at most 18 bytes), or in those bits and the next byte
    (longer IDs), then the data.

    Parameters
    ----------
    heap : dict
        _fractal_heap's fields.
    heap_id : bytes
        The heap ID.
    direct : list of tuple
        ``(block offset, address, size)`` of the heap's direct blocks.
    read : callable
        ``read(offset, length)`` gives the bytes of the file at offset.

    Returns
    -------
    bytes
        The object.

    Raises
    ------
    ValueError
        A huge object (type 1) or another ID version or type, or a managed object outside the direct blocks.

    Examples
    --------
    >>> _heap_object({'id': 7}, bytes([0x21]) + b'ab' + bytes(4), [], None)
    b'ab'
    """
    version, kind = heap_id[0] >> 6, (heap_id[0] >> 4) & 0x03
    if version == 0 and kind == 2:
        if heap['id'] <= 18:
            size, position = (heap_id[0] & 0x0F) + 1, 1
        else:
            size, position = ((heap_id[0] & 0x0F) << 8 | heap_id[1]) + 1, 2
        return bytes(heap_id[position:position + size])
    if version != 0 or kind != 0:
        name = 'a huge object' if kind == 1 else f'ID version {version} type {kind}'
        raise ValueError(f"HDF5 fractal heap at {heap['address']}: {name}, metadata_walk reads managed and tiny objects")
    offset = int.from_bytes(heap_id[1:1 + heap['offset']], 'little')
    length = int.from_bytes(heap_id[1 + heap['offset']:1 + heap['offset'] + heap['length']], 'little')
    for start, address, size in direct:
        if start <= offset and offset + length <= start + size:
            return read(address + offset - start, length)
    raise ValueError(f"HDF5 fractal heap at {heap['address']}: object at offset {offset} ({length} bytes) is in no "
                     f"direct block")


def _btree2(block, address):
    """
    The fields of a version 2 B-tree header (``BTHD``, 38 bytes for 8-byte offsets and lengths), with the sizes of the
    child pointer fields of its internal nodes.

    The number of records of a child is held in the fewest bytes that hold the most records of a leaf
    (``(node - 10) // record``, the largest node). The total number of records of a child, in the nodes of depth 2 and
    more, is held in the fewest bytes that hold the most records below a node of the child's depth: for depth d
    ``(most_d + 1) * below_{d-1} + most_d``, where most_d is the most records of an internal node of depth d,
    ``(node - 10 - pointer_d) // (record + pointer_d)``, and pointer_d its child pointer's bytes (the address, the
    number of records and, from depth 2, the total).

    Parameters
    ----------
    block : bytes
        The header's bytes.
    address : int
        Its address (named in the errors).

    Returns
    -------
    dict
        'type' (the record type), 'node' (the node size), 'record' (the record size), 'depth', 'root' (the root node's
        address), 'records' (in the root node), 'count' (the bytes of a child's number of records) and 'totals' (per
        depth d, the bytes of the total number of records of a child of a node of depth d + 1).

    Raises
    ------
    ValueError
        A signature other than ``BTHD``.

    Examples
    --------
    >>> _btree2(remote_bytes(8848, 38), 8848)
    """
    if bytes(block[:4]) != b'BTHD':
        raise ValueError(f'HDF5 structure at {address}: signature {bytes(block[:4])!r}, not {b"BTHD"!r}')
    node, record, depth = struct.unpack('<IHH', block[6:14])
    root, records = struct.unpack('<QH', block[16:26])
    leaf = (node - 10) // record
    count = (leaf.bit_length() - 1) // 8 + 1
    totals, below = [0], leaf
    for level in range(1, depth + 1):
        pointer = 8 + count + (totals[level - 1] if level > 1 else 0)
        most = (node - 10 - pointer) // (record + pointer)
        below = (most + 1) * below + most
        totals.append((below.bit_length() - 1) // 8 + 1)
    return {'type': block[5], 'node': node, 'record': record, 'depth': depth, 'root': root, 'records': records,
            'count': count, 'totals': totals}


def _btree2_node(block, tree, depth, records):
    """
    The records and the child pointers of a version 2 B-tree node (``BTIN`` internal, ``BTLF`` leaf).

    Parameters
    ----------
    block : bytes
        The node's bytes (the header's node size).
    tree : dict
        _btree2's fields.
    depth : int
        The node's depth (0 a leaf).
    records : int
        Its number of records (from its parent's pointer, or the header for the root).

    Returns
    -------
    tuple
        ``(records, children)``: the bytes of each record, and ``(address, records)`` of each child (none for a leaf).

    Examples
    --------
    >>> _btree2_node(b'BTLF' + bytes([0, 5]) + bytes(11) + bytes(4), {'record': 11}, 0, 1)
    ([b'\\x00\\x00\\x00\\x00\\x00\\x00\\x00\\x00\\x00\\x00\\x00'], [])
    """
    size = tree['record']
    found = [bytes(block[6 + i * size:6 + (i + 1) * size]) for i in range(records)]
    position = 6 + records * size
    children = []
    if depth > 0:
        for _ in range(records + 1):
            address = struct.unpack('<Q', block[position:position + 8])[0]
            position += 8
            count = int.from_bytes(block[position:position + tree['count']], 'little')
            position += tree['count'] + (tree['totals'][depth - 1] if depth > 1 else 0)
            children.append((address, count))
    return found, children


def metadata_walk(remote, skip, ahead=None, gap=None):
    """
    Fetch the HDF5 structure of a granule into its remote file, breadth first from the superblock, one prefetch per
    dependency step, so that h5py later reads the structure from kept bytes only.

    Both formats of the NISAR raw granules are read. The old one (superblock version 0 or 1, processing version P05023):
    version 1 object headers and their continuation blocks (message 0x10), groups by their symbol table message (0x11:
    the group's version 1 B-tree, ``TREE`` type 0, its symbol table nodes ``SNOD`` and its local heap ``HEAP`` with its
    data segment, which holds the names). The newer one (superblock version 2 or 3, processing version P05036): the
    superblock extension's object header (the K values of the version 1 B-trees from its B-tree K values message 0x13,
    else the defaults 32, 16 and 4), version 2 object headers (``OHDR``, continuation blocks ``OCHK``) beside version 1
    ones, groups by their link messages (0x06, compact links: a hard link names a child, a soft or external link
    nothing) or by their link info message (0x02) with a fractal heap (dense links: the heap header ``FRHP``, its
    free-space manager header ``FSHD``, its indirect blocks ``FHIB`` and direct blocks ``FHDB``, and the name index, a
    version 2 B-tree ``BTHD`` with its nodes
    ``BTIN`` and ``BTLF``, records of type 5 whose heap IDs locate the link messages in the heap), and the dense
    attributes of an attribute info message (0x15) the same way (records of type 8, attribute messages in the heap). In
    both: the version 1 chunk B-trees (``TREE`` type 1) of chunked datasets (data layout message 0x08 version 3) down to
    their leaves, and the global heap collections (``GCOL``) that the variable-length values of the attributes (message
    0x0C, compact or dense) point to.

    A step's blocks are the ones the previous step's parsed blocks name: the root's object header (and the superblock
    extension's) after the superblock; after a header, its continuation blocks, its group's B-tree root and local heap
    or its links' fractal heap and name index, its children's object headers (compact links), its chunk B-tree root,
    its attributes' collections and its dense attributes' heap and name index; after a group B-tree node its children
    (nodes or SNODs); after a local heap its data segment; after the SNODs and the data segment of a group its
    children's object headers; after a fractal heap header its free-space manager header and its root block, after an
    indirect block its children; after
    a version 2 B-tree header its root node, after an internal node its children; after all the B-tree nodes and heap
    direct blocks of a dense group its children's object headers (of dense attributes their collections); after a chunk
    B-tree node its child nodes (the chunks themselves are values, not fetched). The version 1 B-tree nodes wait for
    the superblock extension to be read (their sizes depend on its K values). Each block is read with the size HDF5
    reads at its address (measured 2026-12-17): an object header 512 bytes (HDF5's speculative read; a
    header longer than that is completed with its whole length), a local heap 512 bytes, a global heap collection 4096
    bytes (a longer one completed with its whole length), the other nodes and blocks their exact sizes (a fractal heap
    header 146 bytes, a free-space manager header 82 bytes, a version 2 B-tree header 38 bytes, a direct block the size
    of its row of the doubling table, an indirect block by its rows, a version 2 B-tree node the header's node size).
    HDF5 reads a fractal heap's free-space manager header, of dense links and of dense attributes alike, whenever it
    takes the object info of the heap's object (a lookup of a path through a dense group, as ``'group/name' in file``,
    a visit, h5o.get_info), and never its free-space section list (``FSSE``), at lookups, iteration or attribute reads
    (measured with HDF5 1.14.6, 2026-12-20); the walk fetches the header and not the list. Each block of
    a step is fetched ahead
    bytes further (cut at the end of the file): HDF5 writes a group's B-tree, local heap and names right after its object
    header, so the next blocks often arrive with it. The bytes not kept of a step's blocks are fetched as ranges joined
    where they lie at most gap bytes apart, in ONE remote.prefetch (a step whose blocks are all kept fetches nothing).
    After the prefetch the step's blocks are parsed, and so is every block they name whose bytes are kept already (in
    the head, or arrived ahead or in a gap), and so on, before the next step: only the blocks not kept wait for the next
    step's prefetch. The values of the datasets are not fetched (raw_metadata prefetches them). The structures of Raises
    raise ValueError: there is no fallback to h5py's own reads. Creation-order indexes and shared attribute messages,
    which the granules do not hold, are not walked and do not raise (h5py reads them itself).

    Parameters
    ----------
    remote : _NisarRemoteFile
        The granule's file object (its head read): its kept bytes are read and its prefetch fetches the rest.
    skip : callable
        ``skip(path)`` for each object a group lists (path as raw_metadata names it: without the leading '/'): True
        leaves it out with all it holds (its object header is not fetched); 'tree' fetches its object header but not
        its chunk B-tree (an echo cube); anything else walks it.
    ahead : int or None
        The bytes fetched past the end of each block; None is _WALK_AHEAD.
    gap : int or None
        The longest gap in bytes between two parts of a step that are fetched as one range; None is _WALK_GAP.

    Returns
    -------
    dict
        'steps' (the dependency steps, each one prefetch call), 'ranges' and 'bytes' (the ranges given to prefetch and
        their bytes), 'requests' (the prefetch calls that fetched).

    Raises
    ------
    ValueError
        A superblock other than versions 0 to 3 or with addresses or lengths other than 8 bytes, an object header other
        than version 1 or ``OHDR``, a block whose signature is not the one expected, a chunked data layout of version 4
        or later (the text of _layout), a fractal heap with I/O filters, a huge heap object or an unknown heap ID, a
        version 2 B-tree of another record type than its use (5 links, 8 attributes) (each named with its address).

    Examples
    --------
    >>> remote = _NisarRemoteFile(read_ranges, head=_NISAR_RAW_HEAD_BYTES)
    >>> metadata_walk(remote, lambda path: path.endswith('/HH') and 'tree')
    >>> metadata_walk(remote, lambda path: False, ahead=0, gap=0)
    """
    ahead = _WALK_AHEAD if ahead is None else int(ahead)
    gap = _WALK_GAP if gap is None else int(gap)
    def get(offset, length):
        """The kept bytes offset..offset + length of remote (cut at its size), fetching nothing.

        Examples
        --------
        >>> get(0, 100)
        """
        length = max(0, min(length, remote.size - offset))
        pieces = remote._pieces(offset, offset + length, fetch=False) if length else []
        if pieces is None:
            raise ValueError(f'metadata_walk: bytes {offset}..{offset + length} are not kept after their prefetch')
        return b''.join(pieces)

    def signature(block, name, address):
        """Raise ValueError when the block at address does not start with the signature name.

        Examples
        --------
        >>> signature(block, b'TREE', 4096)
        """
        if bytes(block[:4]) != name:
            raise ValueError(f'HDF5 structure at {address}: signature {bytes(block[:4])!r}, not {name!r}')

    counts = {'steps': 0, 'ranges': 0, 'bytes': 0, 'requests': 0}
    # the B-tree K values and the root's object header from the superblock (version 0: 96 bytes, version 1: 100,
    # versions 2 and 3: 48; in the head, else fetched as a step of its own)
    if remote._missing(0, 100):
        requests = remote.requests
        remote.prefetch([(0, 100)])
        counts['steps'], counts['ranges'], counts['bytes'] = 1, 1, min(100, remote.size)
        counts['requests'] = remote.requests - requests
    block = get(0, 100)
    version = block[8]
    if version not in (0, 1, 2, 3):
        raise ValueError(f'HDF5 superblock version {version}: metadata_walk reads versions 0 to 3')
    if version < 2:
        if (block[13], block[14]) != (8, 8):
            raise ValueError(f'HDF5 superblock: {block[13]}-byte addresses and {block[14]}-byte lengths, 8 and 8 needed')
        leaf_k, group_k = struct.unpack('<HH', block[16:20])
        chunk_k, position = (struct.unpack('<H', block[24:26])[0], 28) if version == 1 else (32, 24)
        # the root's symbol table entry after the base, free-space, end-of-file and driver addresses
        root = struct.unpack('<Q', block[position + 40:position + 48])[0]
        extension = _UNDEFINED
    else:
        if (block[9], block[10]) != (8, 8):
            raise ValueError(f'HDF5 superblock: {block[9]}-byte addresses and {block[10]}-byte lengths, 8 and 8 needed')
        # the base, superblock extension, end-of-file and root object header addresses; the K values of the version 1
        # B-trees are the defaults unless the extension holds a B-tree K values message
        extension, _, root = struct.unpack('<QQQ', block[20:44])
        leaf_k, group_k, chunk_k = 4, 16, 32
    # the K values, final once the superblock extension (if any) is read
    k = {'leaf': leaf_k, 'group': group_k, 'chunk': chunk_k, 'final': extension in (0, _UNDEFINED)}

    def node_size(kind, context):
        """The bytes of a version 1 B-tree node or symbol table node by the K values (context: a chunk key's bytes).

        Examples
        --------
        >>> node_size('chunk_node', 32)
        """
        if kind == 'group_node':
            return 24 + (2 * k['group'] + 1) * 8 + 2 * k['group'] * 8
        if kind == 'snod':
            return 8 + 2 * k['leaf'] * 40
        return 24 + (2 * k['chunk'] + 1) * context + 2 * k['chunk'] * 8

    seen = {('header', root)}
    groups = []
    denses = []
    # the version 1 B-tree nodes named before the superblock extension is read
    held = []

    def schedule(out, kind, address, length, context):
        """Add the block (kind, address, length, context) to out unless its address is undefined or already scheduled
        (a version 1 B-tree node or symbol table node with its size by the K values, held while they are not final).
        Returns whether it was added (or held).

        Examples
        --------
        >>> schedule(following, 'header', 2048, 512, {'path': 'science', 'skip': False})
        """
        if address in (0, _UNDEFINED) or (kind, address) in seen:
            return False
        seen.add((kind, address))
        if kind in ('group_node', 'snod', 'chunk_node'):
            if not k['final']:
                held.append((kind, address, None, context))
                return True
            length = node_size(kind, context)
        out.append((kind, address, length, context))
        return True

    def link(out, path, name, address):
        """Schedule into out the object header of the child name (at address) of the group path, unless skip leaves it out.

        Examples
        --------
        >>> link(following, 'science/LSAR', 'RRSD', 4096)
        """
        path = name if path == '/' else f'{path}/{name}'
        rule = skip(path)
        if rule is True:
            return
        schedule(out, 'header', address, 512, {'path': path, 'skip': rule})

    def dense(out, path, what, heap, tree):
        """Schedule into out the fractal heap header and the name index header of the dense links or attributes
        (what) of the object path; nothing when the heap address is undefined (compact storage).

        Examples
        --------
        >>> dense(following, 'science/LSAR/identification', 'links', 3528, 8848)
        """
        if heap in (0, _UNDEFINED):
            return
        structure = {'path': path, 'what': what, 'pending': 0, 'heap': None, 'tree': None, 'ids': [], 'direct': []}
        denses.append(structure)
        structure['pending'] += schedule(out, 'fractal_heap', heap, 146, (structure, None))
        structure['pending'] += schedule(out, 'btree2', tree, 38, (structure, None))

    def header_messages(messages, context, out, header=(1, False)):
        """Schedule into out the blocks the messages of an object header name (continuation, symbol table, links, link
        info, chunked layout, attributes with variable-length values, attribute info); header is the header's version and
        whether its messages hold the creation order.

        Examples
        --------
        >>> header_messages(_messages(block, 16, 16 + size, 1, False), {'path': '/', 'skip': False}, following)
        """
        for kind, data in messages:
            if kind == 0x10:
                offset, length = struct.unpack('<QQ', data[:16])
                schedule(out, 'continuation', offset, length, context if header[0] == 1 else dict(context, header=header))
            elif kind == 0x11:
                tree, heap = struct.unpack('<QQ', data[:16])
                group = {'path': context['path'], 'nodes': 0, 'entries': [], 'names': None}
                groups.append(group)
                group['nodes'] += schedule(out, 'group_node', tree, None, group)
                schedule(out, 'heap', heap, 512, group)
            elif kind == 0x06:
                name, address = _link(data)
                if address is not None:
                    link(out, context['path'], name, address)
            elif kind == 0x02:
                position = 2 + (8 if data[1] & 0x01 else 0)
                heap, tree = struct.unpack('<QQ', data[position:position + 16])
                dense(out, context['path'], 'links', heap, tree)
            elif kind == 0x15:
                position = 2 + (2 if data[1] & 0x01 else 0)
                heap, tree = struct.unpack('<QQ', data[position:position + 16])
                dense(out, context['path'], 'attributes', heap, tree)
            elif kind == 0x13 and context.get('extension'):
                k['chunk'], k['group'], k['leaf'] = struct.unpack('<HHH', data[1:7])
            elif kind == 0x08 and context['skip'] != 'tree' and len(data) >= 11 and data[0] == 3 and data[1] == 2:
                dimensions, tree = data[2], struct.unpack('<Q', data[3:11])[0]
                schedule(out, 'chunk_node', tree, None, 8 + 8 * dimensions)
            elif kind == 0x08 and data[0] >= 4 and data[1] == 2:
                # a chunk index other than the version 1 B-tree: _layout raises naming it
                _layout(data)
            elif kind == 0x0C:
                for address in _attribute_heaps(data):
                    schedule(out, 'collection', address, 4096, None)

    def parse(kind, address, length, context, out):
        """Parse the kept block (kind, address, length, context) and schedule into out the blocks it names.

        Examples
        --------
        >>> parse('header', 96, 512, {'path': '/', 'skip': False}, following)
        """
        block = get(address, length)
        if kind == 'header':
            if bytes(block[:4]) == b'OHDR':
                # version 2: flags, the optional times and attribute phase change values, the size of chunk 0 (1, 2, 4
                # or 8 bytes), its messages, the checksum
                flags = block[5]
                position = 6 + (16 if flags & 0x20 else 0) + (4 if flags & 0x10 else 0)
                width = 1 << (flags & 0x03)
                size = int.from_bytes(block[position:position + width], 'little')
                position += width
                if position + size + 4 > len(block) and address + len(block) < remote.size:
                    out.append((kind, address, position + size + 4, context))
                    return
                order = bool(flags & 0x04)
                header_messages(_messages(block, position, min(len(block), position + size), 2, order), context, out,
                                (2, order))
                return
            if block[0] != 1:
                raise ValueError(f"HDF5 object header at {address} ({context['path']}): version {block[0]}, neither 1 "
                                 f"nor OHDR")
            size = struct.unpack('<I', block[8:12])[0]
            if 16 + size > len(block) and address + len(block) < remote.size:
                # longer than the speculative read: the whole header in the next step
                out.append((kind, address, 16 + size, context))
                return
            header_messages(_messages(block, 16, min(len(block), 16 + size), 1, False), context, out)
        elif kind == 'continuation':
            header = context.get('header', (1, False))
            if header[0] == 1:
                header_messages(_messages(block, 0, len(block), 1, False), context, out)
            else:
                signature(block, b'OCHK', address)
                header_messages(_messages(block, 4, len(block) - 4, 2, header[1]), context, out, header)
        elif kind == 'group_node':
            signature(block, b'TREE', address)
            if block[4] != 0:
                raise ValueError(f'HDF5 B-tree node at {address}: type {block[4]}, not 0 (group)')
            level, used = block[5], struct.unpack('<H', block[6:8])[0]
            context['nodes'] -= 1
            for i in range(used):
                child = struct.unpack('<Q', block[24 + 16 * i + 8:24 + 16 * i + 16])[0]
                context['nodes'] += schedule(out, 'group_node' if level > 0 else 'snod', child, None, context)
        elif kind == 'snod':
            signature(block, b'SNOD', address)
            context['nodes'] -= 1
            for i in range(struct.unpack('<H', block[6:8])[0]):
                entry = block[8 + 40 * i:8 + 40 * i + 16]
                context['entries'].append(struct.unpack('<QQ', entry))
        elif kind == 'heap':
            signature(block, b'HEAP', address)
            size, _, data = struct.unpack('<QQQ', block[8:32])
            if size == 0:
                context['names'] = b''
            else:
                out.append(('heap_data', data, size, context))
        elif kind == 'heap_data':
            context['names'] = block
        elif kind == 'collection':
            signature(block, b'GCOL', address)
            size = struct.unpack('<Q', block[8:16])[0]
            if size > len(block) and address + len(block) < remote.size:
                out.append((kind, address, size, context))
        elif kind == 'chunk_node':
            signature(block, b'TREE', address)
            if block[4] != 1:
                raise ValueError(f'HDF5 B-tree node at {address}: type {block[4]}, not 1 (chunk data)')
            level, used = block[5], struct.unpack('<H', block[6:8])[0]
            if level > 0:
                for i in range(used):
                    position = 24 + (i + 1) * context + i * 8
                    schedule(out, 'chunk_node', struct.unpack('<Q', block[position:position + 8])[0], None, context)
        elif kind == 'free_space':
            # a fractal heap's free-space manager header: kept for HDF5, which reads it, nothing named in it is read
            signature(block, b'FSHD', address)
        else:
            # the blocks of dense links or attributes: context (structure, rows of an indirect block or (depth, records)
            # of a B-tree node)
            structure, value = context
            if kind == 'fractal_heap':
                heap = structure['heap'] = _fractal_heap(block, address)
                # the free-space manager header (82 bytes for 8-byte offsets and lengths), which HDF5 reads at every
                # object info of the heap's object (a path lookup through it, a visit); not its section list
                schedule(out, 'free_space', heap['space'], 82, None)
                if heap['rows'] == 0:
                    structure['pending'] += schedule(out, 'heap_direct', heap['root'], heap['start'], (structure, None))
                else:
                    structure['pending'] += schedule(out, 'heap_indirect', heap['root'],
                                                     _heap_indirect_size(heap, heap['rows']), (structure, heap['rows']))
            elif kind == 'heap_indirect':
                signature(block, b'FHIB', address)
                for child, size, rows in _heap_children(block, structure['heap'], value):
                    structure['pending'] += schedule(out, 'heap_direct' if rows is None else 'heap_indirect', child, size,
                                                     (structure, rows))
            elif kind == 'heap_direct':
                signature(block, b'FHDB', address)
                offset = int.from_bytes(block[13:13 + structure['heap']['offset']], 'little')
                structure['direct'].append((offset, address, length))
            elif kind == 'btree2':
                tree = structure['tree'] = _btree2(block, address)
                expected = 5 if structure['what'] == 'links' else 8
                if tree['type'] != expected:
                    raise ValueError(f"HDF5 version 2 B-tree at {address} ({structure['path']} {structure['what']}): "
                                     f"record type {tree['type']}, {expected} expected")
                structure['pending'] += schedule(out, 'btree2_node', tree['root'], tree['node'],
                                                 (structure, (tree['depth'], tree['records'])))
            elif kind == 'btree2_node':
                depth, records = value
                signature(block, b'BTIN' if depth > 0 else b'BTLF', address)
                tree = structure['tree']
                found, nodes = _btree2_node(block, tree, depth, records)
                # the heap ID of a record: type 5 (links) after the 4-byte name hash, 7 bytes; type 8 (attributes) first,
                # 8 bytes
                structure['ids'] += [record[4:11] if tree['type'] == 5 else record[:8] for record in found]
                for child, count in nodes:
                    structure['pending'] += schedule(out, 'btree2_node', child, tree['node'], (structure, (depth - 1, count)))
            structure['pending'] -= 1

    def children(out):
        """Schedule into out the object headers listed by every group whose nodes and names are all read, and the
        children (links) or collections (attributes) of every dense structure whose heap and name index are all read.

        Examples
        --------
        >>> children(following)
        """
        for group in [g for g in groups if g['nodes'] == 0 and g['names'] is not None]:
            groups.remove(group)
            names = group['names']
            for offset, address in group['entries']:
                name = bytes(names[offset:names.index(b'\0', offset)]).decode()
                link(out, group['path'], name, address)
        for structure in [s for s in denses if s['pending'] == 0]:
            denses.remove(structure)
            for heap_id in structure['ids']:
                data = _heap_object(structure['heap'], heap_id, structure['direct'], get)
                if structure['what'] == 'links':
                    name, address = _link(data)
                    if address is not None:
                        link(out, structure['path'], name, address)
                else:
                    for address in _attribute_heaps(data):
                        schedule(out, 'collection', address, 4096, None)

    step = [('header', root, 512, {'path': '/', 'skip': False})]
    if not k['final']:
        seen.add(('header', extension))
        step.append(('header', extension, 512, {'path': 'superblock extension', 'skip': False, 'extension': True}))
    while step:
        # one prefetch of the step's blocks (each ahead bytes further) not kept, joined where they lie at most gap bytes apart
        parts = sorted(part for _, address, length, _ in step for part in remote._missing(address, length + ahead))
        ranges = []
        for a, b in parts:
            if ranges and a - ranges[-1][1] <= gap:
                ranges[-1][1] = max(ranges[-1][1], b)
            else:
                ranges.append([a, b])
        ranges = [(a, b - a) for a, b in ranges]
        requests = remote.requests
        remote.prefetch(ranges)
        counts['steps'] += 1
        counts['ranges'] += len(ranges)
        counts['bytes'] += sum(n for _, n in ranges)
        counts['requests'] += remote.requests - requests
        # the step's blocks, then every block they name whose bytes are kept already, and so on; the others wait for the
        # next step
        following = []
        ready = step
        while ready:
            named = []
            for kind, address, length, context in ready:
                parse(kind, address, length, context, named)
            # a group whose nodes and names (or heap and name index) are all read lists its children: their object headers
            children(named)
            ready = []
            for block in named:
                (following if remote._missing(block[1], block[2]) else ready).append(block)
            if not k['final'] and not any(isinstance(block[3], dict) and block[3].get('extension')
                                          for block in ready + following):
                # the superblock extension is read: the K values are final, the held nodes get their sizes
                k['final'] = True
                for kind, address, _, context in held:
                    block = (kind, address, node_size(kind, context), context)
                    (following if remote._missing(address, block[2]) else ready).append(block)
                held.clear()
        step = following
    return counts


def doppler_line(times, ranges, lut, t):
    """
    The Doppler centroid of a LUT at a time as a line over the slant range, as geo2rdr takes it.

    The LUT (len(times) x len(ranges), Hz; the RSLC's ``dopplerCentroid`` over ``zeroDopplerTime`` and ``slantRange``)
    is interpolated linearly in time at ``t``, then a least-squares line ``fd(R) = constant + slope * R`` is fitted over
    the ranges (the closed form on the centred ranges).

    Parameters
    ----------
    times : array_like
        The LUT's times, ascending (seconds; the units of ``t``).
    ranges : array_like
        The LUT's slant ranges in metres (at least two).
    lut : array_like
        The Doppler centroid in Hz, shape (len(times), len(ranges)).
    t : float
        The time, inside ``times``.

    Returns
    -------
    tuple of float
        ``(constant, slope)``: Hz and Hz per metre.

    Raises
    ------
    ValueError
        ``t`` outside ``times``, or a LUT whose shape is not (len(times), len(ranges)).

    Examples
    --------
    >>> doppler_line([0.0, 10.0], [1000.0, 2000.0, 3000.0], [[900.0, 910.0, 930.0], [1000.0, 1006.0, 1006.0]], 2.5)
    (912.0, 0.012)
    """
    times = np.asarray(times, dtype=float).ravel()
    ranges = np.asarray(ranges, dtype=float).ravel()
    lut = np.asarray(lut, dtype=float)
    if lut.shape != (len(times), len(ranges)):
        raise ValueError(f'Doppler LUT shape {lut.shape}, not {(len(times), len(ranges))}')
    t = float(t)
    if not times[0] <= t <= times[-1]:
        raise ValueError(f'time {t:.3f} outside the Doppler LUT times {times[0]:.3f}..{times[-1]:.3f}')
    if len(times) == 1:
        row = lut[0]
    else:
        index = min(int(np.searchsorted(times, t, side='right')) - 1, len(times) - 2)
        weight = (t - times[index]) / (times[index + 1] - times[index])
        row = (1.0 - weight) * lut[index] + weight * lut[index + 1]
    centred = ranges - ranges.mean()
    slope = float((centred * (row - row.mean())).sum() / (centred * centred).sum())
    return float(row.mean() - slope * ranges.mean()), slope


def raw_window(orbit, utc, near_range, spacing, columns, bbox, wavelength, doppler, chirp_samples,
               column_offset=_RAW_COLUMN_OFFSETS[40000000.0], heights=(-500.0, 9000.0), antenna_length=12.0, outline=None):
    """
    The pulses and columns of a NISAR RRSD echo cube that hold every echo of a region.

    The region's outline (each side sampled at 33 points, 128 points closed) on 20 height layers from heights[0] to
    heights[1] is mapped by ``geo2rdr`` at the Doppler centroid ``doppler`` to each point's beam-centre time t_b and
    slant range R_b, and at zero Doppler to t0, R0. With ``outline``, its ground points are used as they are, one layer
    at their own heights, in place of the bbox outline on the height layers: the frame case, the vertices of the RSLC's
    ``identification/boundingPolygon`` (the frame's edge on the ground, each vertex with its height).

    Half the synthetic aperture is ``h = wavelength * R_far / (2 * antenna_length * v_ground)``
    (utils_alos2_orbit.raw_window), R_far the largest R_b and v_ground = |V| * r / |S| the ground speed of the
    sub-satellite point at the orbit state S, V of the middle of the t_b span (r the ellipsoid's geocentric radius
    under S). A point's echoes span [t_b - h, t_b + h], over which its slant range is |S(t) - P| at both ends, and R0
    when t0 lies inside.

    The pulses run from the last pulse at or before min(t_b) - h to the first pulse at or after max(t_b) + h, both
    included, clipped to the cube (raw_echoes gives the times before the clipping).
    The columns run from floor((min range - near_range) / spacing + column_offset) to
    ceil((max range - near_range) / spacing + column_offset) + chirp_samples (end exclusive), clipped to [0, columns):
    the column c holds the echo from the slant range ``near_range + (c - column_offset) * spacing``, and an echo fills
    chirp_samples columns from there.

    Parameters
    ----------
    orbit : dict
        The orbit as ``utils_alos2_orbit.led_orbit`` returns it (``'date'``, ``'seconds'``, ``'step'``, ``'vectors'``
        Earth-fixed): the RRSD ``lowRateTelemetry/orbit``.
    utc : array_like
        The pulse times, ascending, in seconds of the orbit's day (``swaths/frequencyA/txH/UTCtime``).
    near_range : float
        The slant range of column 0 in metres (``slantRange[0]``).
    spacing : float
        The slant range spacing of the columns in metres (``slantRangeSpacing``).
    columns : int
        The cube's columns.
    bbox : tuple of float or None
        ``(west, south, east, north)`` of the region in degrees (utils_grid.transform_region); None with ``outline``.
    wavelength : float
        The radar wavelength in metres.
    doppler : tuple of float
        ``(constant, slope)``: the Doppler centroid ``constant + slope * R`` in Hz at the slant range R (doppler_line).
    chirp_samples : int
        The samples of the transmitted chirp (``chirpWaveform``; 1571 for frequency A at 48 MHz).
    column_offset : float, optional
        The columns between a column's ``slantRange`` and the slant range of its echo: ``R(c) = slantRange[c] -
        column_offset * spacing``, without the atmosphere. Default _RAW_COLUMN_OFFSETS[40000000.0] (18.133), the
        offset of rangeBandwidth 40 MHz, frequency A of the common modes: measured 2026-12-20 with a coherent one-point
        focus at the Rosamond corner reflectors 13-27, the peaks refined below the trial step, the range-Doppler coupling
        compensated as insardev_ecef utils_raw.backproject compensates it, the troposphere (ERA5) and the ionosphere
        (IONEX) removed, the median over three dates of track 034 frame 019, P05036, mode 4005. It depends on the range
        bandwidth: download_raw passes each frequency's offset from _RAW_COLUMN_OFFSETS (40 MHz: 18.133, 5 MHz: 0.573).
    heights : tuple of float, optional
        The lowest and highest heights above the WGS84 ellipsoid, metres.
    antenna_length : float, optional
        The antenna length along the track in metres. Default 12.0: the 12 m NISAR reflector.
    outline : tuple of array_like or None, optional
        ``(lon, lat, height)``: ground points in degrees and metres above the WGS84 ellipsoid, used as they are in place
        of the bbox outline on the height layers (``bbox`` and ``heights`` are then not used), such as the exterior
        vertices of the RSLC's boundingPolygon for the whole frame. None (default): the bbox.

    Returns
    -------
    tuple of int or None
        ``(pulse_start, pulse_end, column_start, column_end)``, ends exclusive; None when the region meets no pulse or
        no column at any height.

    Raises
    ------
    ValueError
        geo2rdr does not converge, or a time leaves the orbit.

    Examples
    --------
    >>> raw_window(orbit, utc, 891234.5, 3.122, 20000, (-72.3, -40.6, -72.0, -40.4), 0.2384, (965.0, 1e-5), 1571)
    >>> raw_window(orbit, utc, 891234.5, 3.122, 20000, None, 0.2384, (965.0, 1e-5), 1571,
    ...            outline=([-72.3, -72.0, -72.0, -72.3], [-40.6, -40.6, -40.4, -40.4], [120.0, 95.0, 410.0, 300.0]))
    """
    utc = np.asarray(utc, dtype=float).ravel()
    start, end, nearest, farthest = raw_echoes(orbit, 0.5 * (utc[0] + utc[-1]), bbox, wavelength, doppler, heights,
                                               antenna_length, outline)
    pulses = raw_pulses(utc, start, end)
    span = raw_columns(near_range, spacing, columns, nearest, farthest, chirp_samples, column_offset)
    return None if pulses is None or span is None else pulses + span


def raw_pulses(utc, start, end):
    """
    The pulses of a granule that hold the times [start, end], as raw_window takes them.

    Parameters
    ----------
    utc : array_like
        The pulse times, ascending, in seconds.
    start, end : float
        The first and last time (raw_echoes), in the same seconds.

    Returns
    -------
    tuple of int or None
        ``(first, end)``, end exclusive: from the last pulse at or before start to the first pulse at or after end, clipped to
        the granule; None when the times miss it.

    Examples
    --------
    >>> raw_pulses([10.0, 10.5, 11.0, 11.5], 10.6, 10.9)
    (1, 3)
    """
    utc = np.asarray(utc, dtype=float).ravel()
    if end < utc[0] or start > utc[-1]:
        return None
    return (max(0, int(np.searchsorted(utc, start, side='right')) - 1),
            min(len(utc) - 1, int(np.searchsorted(utc, end, side='left'))) + 1)


def raw_columns(near_range, spacing, columns, nearest, farthest, chirp_samples, column_offset):
    """
    The columns of an echo cube that hold the echoes from the slant ranges [nearest, farthest], as raw_window takes them.

    The granules of one recording start at different slant ranges: the same range interval is other columns in each.

    Parameters
    ----------
    near_range, spacing, columns, chirp_samples, column_offset
        As raw_window takes them.
    nearest, farthest : float
        The slant ranges in metres (raw_echoes).

    Returns
    -------
    tuple of int or None
        ``(first, end)``, end exclusive, clipped to the cube; None when it holds none of them.

    Examples
    --------
    >>> raw_columns(1000.0, 10.0, 200, 1500.0, 1800.0, 20, 0.5)
    (50, 101)
    """
    first = int(math.floor((nearest - float(near_range)) / float(spacing) + float(column_offset)))
    end = int(math.ceil((farthest - float(near_range)) / float(spacing) + float(column_offset))) + int(chirp_samples)
    if end <= 0 or first >= int(columns):
        return None
    return max(0, first), min(int(columns), end)


def raw_echoes(orbit, guess, bbox, wavelength, doppler, heights=(-500.0, 9000.0), antenna_length=12.0, outline=None):
    """
    The time and slant range spans of every echo of a region, as raw_window computes them, whatever pulses a granule holds.

    Parameters
    ----------
    orbit : dict
        The orbit, as raw_window takes it.
    guess : float
        The start time of the geometry's iterations in seconds of the orbit's day, such as the middle of the pulse times.
    bbox, wavelength, doppler, heights, antenna_length, outline
        As raw_window takes them.

    Returns
    -------
    tuple of float
        ``(start, end, nearest, farthest)``: the first and last time in seconds of the orbit's day (min(t_b) - h and
        max(t_b) + h of raw_window) and the smallest and largest slant range in metres.

    Raises
    ------
    ValueError
        geo2rdr does not converge, or a time leaves the orbit.

    Examples
    --------
    >>> raw_echoes(orbit, 43200.0, (-72.3, -40.6, -72.0, -40.4), 0.2384, (965.0, 1e-5))
    """
    if outline is None:
        lon, lat = _outline(bbox)
        levels = np.linspace(heights[0], heights[1], 20)
    else:
        # the ground points as they are: one layer, each point at its own height
        lon, lat, height = (np.asarray(v, dtype=float).ravel() for v in outline)
        levels = [height]
    centroid = (float(doppler[0]), float(doppler[1]), float(wavelength))
    layers = []
    for height in levels:
        beam_time, beam_range = geo2rdr(orbit, lon, lat, height, guess, centroid)
        zero_time, zero_range = geo2rdr(orbit, lon, lat, height, guess)
        layers.append((height, beam_time, beam_range, zero_time, zero_range))
    beam_times = np.concatenate([layer[1] for layer in layers])
    far_range = float(max(layer[2].max() for layer in layers))
    middle = 0.5 * (float(beam_times.min()) + float(beam_times.max()))
    half = 0.5 * raw_aperture(orbit, middle, wavelength, far_range, antenna_length)
    nearest, farthest = math.inf, -math.inf
    for height, beam_time, _, zero_time, zero_range in layers:
        points = _ecef(lon, lat, height)
        ends = [np.linalg.norm(orbit_state(orbit, beam_time + sign * half)[0] - points, axis=1) for sign in (-1.0, 1.0)]
        inside = (zero_time >= beam_time - half) & (zero_time <= beam_time + half)
        nearest = min(nearest, float(np.minimum(*ends).min()))
        farthest = max(farthest, float(np.maximum(*ends).max()))
        if inside.any():
            nearest = min(nearest, float(zero_range[inside].min()))
    return float(beam_times.min()) - half, float(beam_times.max()) + half, nearest, farthest


def raw_aperture(orbit, time, wavelength, slant_range, antenna_length=12.0):
    """
    The synthetic aperture at a slant range: how long the beam sees one ground point, wavelength * R / (antenna_length * v_ground).

    Parameters
    ----------
    orbit : dict
        The orbit, as raw_window takes it.
    time : float
        The time of the ground speed, in seconds of the orbit's day.
    wavelength : float
        The radar wavelength in metres.
    slant_range : float
        The slant range R in metres.
    antenna_length : float, optional
        The antenna length along the track in metres, as raw_window takes it. Default 12.0.

    Returns
    -------
    float
        The full echo duration in seconds.

    Raises
    ------
    ValueError
        The time leaves the orbit.

    Examples
    --------
    >>> raw_aperture(orbit, 43200.0, 0.2384, 950000.0)
    """
    position, velocity = orbit_state(orbit, float(time))
    distance = float(np.linalg.norm(position))
    # the ellipsoid's geocentric radius under the satellite: a b / sqrt(b^2 cos^2 + a^2 sin^2) of its geocentric latitude
    sine = float(position[2]) / distance
    polar = _A * (1.0 - _F)
    radius = _A * polar / math.sqrt(polar ** 2 * (1.0 - sine ** 2) + _A ** 2 * sine ** 2)
    ground_speed = float(np.linalg.norm(velocity)) * radius / distance
    return float(wavelength) * float(slant_range) / (float(antenna_length) * ground_speed)


def raw_overlaps(names, raws):
    """
    The NISAR RRSD (L0B raw) granules that overlap each RSLC frame, the longest overlap first.

    An RRSD granule (RAW_NAME) is a piece of a datatake: a segment of several minutes, or a shorter piece where the radar
    mode changes, so that a frame may continue from one granule into the next. Of the granules of one (cycle, track,
    direction, segment, start) of the name only the most recent is kept, ranked as ASF._nisar_latest ranks products: the
    config PR (production) above any other, then the five digits of the CRID as a number, then the counter as a number; a
    feature whose fileID is not an RRSD name is not used. A granule overlaps a frame when their name intervals (whole
    seconds) share some time, whatever the track and direction of its name: they are those of its start, and a granule runs
    on over the turn of the orbit and into the next track. The longest overlap is first, of equal ones the latest start: a
    granule that holds the whole frame comes before any that holds a part of it. The granules within _RAW_NEIGHBOUR_SECONDS
    of an overlapped frame follow, the nearest first: they can have echoes of its first and last lines.

    Parameters
    ----------
    names : list of str
        The fileIDs of the RSLC frames; one that is not a NISAR product name (_NISAR_NAME) overlaps nothing.
    raws : list of dict
        The GeoJSON features of the NISAR RRSD granules as the catalog returns them (properties with fileID and url).

    Returns
    -------
    dict
        {fileID of the frame: [(start, stop, feature), ...]}: the name times (datetime) and the feature of each
        overlapping granule and of the neighbours after them; an empty list when no granule overlaps the frame.

    Examples
    --------
    >>> frame = 'NISAR_L1_PR_RSLC_009_019_A_011_4005_DHDH_A_20251229T120541_20251229T120616_P05023_N_F_J_002'
    >>> raw = {'type': 'Feature', 'geometry': None, 'properties': {'url': 'https://example.org/granule.h5',
    ...        'fileID': 'NISAR_L0_PR_RRSD_009_019_A_156S_20251229T120500_20251229T121145_P05023_F_J_001'}}
    >>> [feature['properties']['url'] for start, stop, feature in raw_overlaps([frame], [raw])[frame]]
    ['https://example.org/granule.h5']
    """
    from datetime import datetime
    from .ASF import _NISAR_NAME

    def when(text):
        return datetime.strptime(text, '%Y%m%dT%H%M%S')

    # the granules: per (cycle, track, direction, segment, start) the most recent one, as (rank, match, feature)
    best = {}
    for raw in raws:
        m = RAW_NAME.match(raw['properties'].get('fileID') or '')
        if m is None:
            continue
        key = tuple(m.group(name) for name in ('cycle', 'track', 'direction', 'segment', 'start'))
        rank = (m.group('config') == 'PR', int(m.group('crid')[1:]), int(m.group('counter')))
        if key not in best or rank > best[key][0]:
            best[key] = (rank, m, raw)
    granules = [(when(m.group('start')), when(m.group('stop')), raw) for _, m, raw in best.values()]

    overlaps = {}
    for name in names:
        overlaps[name] = []
        m = _NISAR_NAME.match(name)
        if m is None:
            continue
        first, last = when(m.group('start')), when(m.group('stop'))
        # (the overlap, negative for a neighbour; the start), the largest first
        near = sorted((((min(last, g[1]) - max(first, g[0])).total_seconds(), g[0], g) for g in granules),
                      key=lambda n: n[:2], reverse=True)
        if near and near[0][0] > 0:
            overlaps[name] = [g for overlap, _, g in near if overlap > -_RAW_NEIGHBOUR_SECONDS]
    return overlaps


def raw_rows(frames, raws):
    """
    The rows of ASF.search for NISAR RRSD (L0B raw): one row per RSLC frame, with the RRSD granule that overlaps it most.

    A frame (an RSLC feature, its fileID a NISAR product name) takes the first granule of raw_overlaps: the one that
    holds it, or, when the frame continues from one granule into the next, the one with the longest part of it. A frame
    that no granule overlaps is dropped, with one WARNING for all of them naming the first.

    Parameters
    ----------
    frames : list of dict
        The GeoJSON features of the NISAR RSLC frames as the catalog returns them (properties with fileID), in
        catalog order.
    raws : list of dict
        The GeoJSON features of the NISAR RRSD granules as the catalog returns them (properties with fileID and url).

    Returns
    -------
    geopandas.GeoDataFrame
        One row per kept frame in catalog order: the frame footprint as geometry and its catalog properties (such as
        pathNumber and frameNumber), with `sceneName` and `fileID` = `<RSLC fileID>-RRSD`, `processingLevel` 'RRSD',
        `url` the granule's url, `rawScene` the granule's fileID, and without the frame product's own file keys
        (bytes, fileName, md5sum, s3Urls, additionalUrls, browse); CRS EPSG:4326.

    Examples
    --------
    >>> frame = {'type': 'Feature', 'properties': {'frameNumber': 11,
    ...          'fileID': 'NISAR_L1_PR_RSLC_009_019_A_011_4005_DHDH_A_20251229T120541_20251229T120616_P05023_N_F_J_002'},
    ...          'geometry': {'type': 'Polygon', 'coordinates': [[[-100.8, 17.4], [-97.9, 17.4], [-97.9, 20.1],
    ...                       [-100.8, 20.1], [-100.8, 17.4]]]}}
    >>> raw = {'type': 'Feature', 'geometry': None, 'properties': {'url': 'https://example.org/granule.h5',
    ...        'fileID': 'NISAR_L0_PR_RRSD_009_019_A_156S_20251229T120500_20251229T121145_P05023_F_J_001'}}
    >>> raw_rows([frame], [raw])[['sceneName', 'rawScene']].values.tolist()
    [['NISAR_L1_PR_RSLC_009_019_A_011_4005_DHDH_A_20251229T120541_20251229T120616_P05023_N_F_J_002-RRSD', 'NISAR_L0_PR_RRSD_009_019_A_156S_20251229T120500_20251229T121145_P05023_F_J_001']]
    """
    import geopandas as gpd

    overlaps = raw_overlaps([frame['properties'].get('fileID') or '' for frame in frames], raws)
    rows, dropped = [], []
    for frame in frames:
        props = dict(frame['properties'])
        fileID = props.get('fileID') or ''
        if not overlaps[fileID]:
            dropped.append(fileID)
            continue
        raw = overlaps[fileID][0][2]
        rawname = f'{fileID}-RRSD'
        for key in ('bytes', 'fileName', 'md5sum', 's3Urls', 'additionalUrls', 'browse'):
            props.pop(key, None)
        props.update(sceneName=rawname, fileID=rawname, processingLevel='RRSD',
                     url=raw['properties'].get('url'), rawScene=raw['properties']['fileID'])
        rows.append({'type': 'Feature', 'geometry': frame['geometry'], 'properties': props})
    if dropped:
        print(f'WARNING: {len(dropped)} NISAR frames are dropped: no RRSD granule overlaps them '
              f'({dropped[0]} ...).')
    return gpd.GeoDataFrame.from_features(rows, crs='EPSG:4326')


def raw_joined(before, after):
    """
    The frequencies in which an RRSD granule continues the recording of the granule before it.

    The radar keeps its pulse sequence over such a cut: the first pulse of `after` follows the last one of `before` within
    _RAW_JOIN_GAP, and a frequency joins when its radar settings are equal in both.

    Parameters
    ----------
    before, after : dict
        A granule: 'start' and 'stop', its first and last pulse time in seconds, and 'bands', {frequency: its radar settings, a
        tuple (centre frequency, range bandwidth, chirp slope, chirp duration, slant range spacing)}.

    Returns
    -------
    list of str
        The frequencies that join ('A', 'B'); empty when none does.

    Examples
    --------
    >>> a = {'start': 0.0, 'stop': 9.9995, 'bands': {'A': (1.239e9, 20e6), 'B': (1.2935e9, 5e6)}}
    >>> b = {'start': 10.0, 'stop': 12.0, 'bands': {'A': (1.239e9, 40e6), 'B': (1.2935e9, 5e6)}}
    >>> raw_joined(a, b)
    ['B']
    """
    if not 0 < after['start'] - before['stop'] <= _RAW_JOIN_GAP:
        return []
    return [f for f in ('A', 'B') if f in before['bands'] and before['bands'][f] == after['bands'].get(f)]


def raw_missing(needed, span):
    """
    The parts of the times needed that lie before and after a span of pulses.

    Parameters
    ----------
    needed : tuple of float
        The first and last time needed.
    span : tuple of float
        The first and last pulse time.

    Returns
    -------
    list of tuple
        The (start, end) of each part; empty when the span holds the times needed.

    Examples
    --------
    >>> raw_missing((5.0, 12.0), (0.0, 10.0))
    [(10.0, 12.0)]
    """
    parts = [(needed[0], min(needed[1], span[0])), (max(needed[0], span[1]), needed[1])]
    return [(a, b) for a, b in parts if a < b]


def raw_pieces(granules, needed, whole=False, main=None):
    """
    The granules a crop is cut from, in time order: those that hold needed pulses of one recording.

    The granules that join one after another (raw_joined) make a chain. The chain is the first granule's; with `whole`, the first
    one, in the order of the granules, that lacks no needed pulse which another granule holds. Of its granules those with
    needed pulses are taken. The one with the most of them is the main piece (of equal ones the first in the order). A
    frequency of another piece is used when it joins at every cut from the main piece to it; a piece with none is left out.

    Parameters
    ----------
    granules : list of dict
        The granules as raw_joined takes them, in the order of preference, each with 'raw' (its fileID), 'pulses' (how many
        needed pulses it has) and 'held' (True: it has every echo cube of the crop, so that it can be the main piece).
    needed : tuple of float
        The first and last time needed.
    whole : bool, optional
        True: only a chain with every needed pulse that a granule holds. Default False.
    main : str or None, optional
        The 'raw' of the main piece, when it is known. Default None.

    Returns
    -------
    list of dict or None
        The granules used, each with 'joined' (its frequencies used) and 'main' (bool); None when no chain has all the pulses.

    Examples
    --------
    >>> radar = {'A': (1.239e9, 40e6)}
    >>> long = {'raw': 'long', 'start': 0.0, 'stop': 9.9995, 'bands': radar, 'pulses': 8000, 'held': True}
    >>> tail = {'raw': 'tail', 'start': 10.0, 'stop': 12.0, 'bands': radar, 'pulses': 2000, 'held': True}
    >>> [(p['raw'], p['joined'], p['main']) for p in raw_pieces([tail, long], (6.0, 11.0))]
    [('long', ['A'], True), ('tail', ['A'], False)]
    """
    ordered = sorted(granules, key=lambda g: g['start'])
    chains = [[ordered[0]]]
    for before, after in zip(ordered, ordered[1:]):
        if raw_joined(before, after):
            chains[-1].append(after)
        else:
            chains.append([after])
    names = [g['raw'] for g in granules]
    for chain in sorted(chains, key=lambda c: min(names.index(g['raw']) for g in c)):
        members = [g for g in chain if g['start'] < needed[1] and g['stop'] > needed[0]]
        if not members and granules[0] in chain:
            members = [granules[0]]
        heads = [g for g in members if g['held'] and main in (None, g['raw'])]
        if not heads:
            continue
        head = min(heads, key=lambda g: (-g['pulses'], names.index(g['raw'])))
        at = members.index(head)
        pieces = [{**head, 'joined': [f for f in ('A', 'B') if f in head['bands']], 'main': True}]
        for step in (-1, 1):
            joined, k = pieces[0 if step < 0 else -1]['joined'], at + step
            while 0 <= k < len(members):
                cut = (members[k], members[k - step]) if step < 0 else (members[k - step], members[k])
                joined = [f for f in raw_joined(*cut) if f in joined]
                if not joined:
                    break
                pieces.insert(0 if step < 0 else len(pieces), {**members[k], 'joined': joined, 'main': False})
                k += step
        if not whole or not any(g['start'] < b and a < g['stop'] for g in granules if g['held']
                                for a, b in raw_missing(needed, (pieces[0]['start'], pieces[-1]['stop']))):
            return pieces
    return None


def raw_cuts(granules, main, frequencies):
    """
    The joined cuts on both sides of a granule: where the recording goes on into the next granule in every frequency of the crop.

    Parameters
    ----------
    granules : list of dict
        The granules as raw_joined takes them, each with 'raw' (its fileID).
    main : str
        The 'raw' of the granule from which the cuts are followed, one granule after another.
    frequencies : list of str
        The frequencies of the crop ('A', 'B'), those of the granules' 'bands'. A cut at which one of them does not join ends the
        recording.

    Returns
    -------
    tuple
        ``(cuts, (start, stop))``: the times of the cuts, ascending, and the first and last pulse time of the joined granules.

    Examples
    --------
    >>> radar = {'A': (1.239e9, 40e6)}
    >>> long = {'raw': 'long', 'start': 0.0, 'stop': 9.5, 'bands': radar}
    >>> tail = {'raw': 'tail', 'start': 9.501, 'stop': 12.0, 'bands': radar}
    >>> raw_cuts([tail, long], 'long', ['A'])
    ([9.5005], (0.0, 12.0))
    """
    ordered = sorted(granules, key=lambda g: g['start'])
    first = last = [g['raw'] for g in ordered].index(main)
    while first > 0 and raw_joined(ordered[first - 1], ordered[first]) == sorted(frequencies):
        first -= 1
    while last < len(ordered) - 1 and raw_joined(ordered[last], ordered[last + 1]) == sorted(frequencies):
        last += 1
    cuts = [0.5 * (a['stop'] + b['start']) for a, b in zip(ordered[first:last], ordered[first + 1:last + 1])]
    return cuts, (ordered[first]['start'], ordered[last]['stop'])


def raw_extended(needed, cuts, recording, aperture, limits=(-math.inf, math.inf)):
    """
    The times needed of a frame, with every synthetic aperture that crosses a joined cut next to them.

    An SLC frame ends short of a cut because the aperture of its last ground points would be split there. Joined echoes are not
    split: the ground between the frames on both sides of the cut can be focused, when a crop holds its whole aperture. An aperture
    that crosses the cut lies within one aperture of it, so the times needed are extended to that much on both sides of a cut
    which they reach over or come within one aperture of. The rule looks at the times needed as given, never at the
    extended ones: it does not run on from cut to cut.

    Parameters
    ----------
    needed : tuple of float
        The first and last time needed by the frame, or by the bbox inside the frame.
    cuts, recording
        The joined cuts and the first and last pulse time of the joined granules (raw_cuts). Nothing is extended beyond them.
    aperture : float
        The longest synthetic aperture of the crop in seconds (raw_aperture at its farthest slant range).
    limits : tuple of float, optional
        The first and last time that the bbox needs without the frame. The extension stays inside them, and a cut outside them
        is not used: no aperture of the bbox crosses it. Default: no limits, without a bbox.

    Returns
    -------
    tuple of float
        The first and last time needed; never less than given.

    Examples
    --------
    >>> raw_extended((0.0, 10.0), [12.0, 14.0], (0.0, 100.0), 3.0)
    (0.0, 15.0)
    >>> raw_extended((0.0, 10.0), [12.0], (0.0, 100.0), 3.0, (0.0, 11.0))
    (0.0, 10.0)
    """
    start, end = needed
    if start >= end:
        # a bbox that misses the frame
        return needed
    for cut in cuts:
        if limits[0] < cut < limits[1] and needed[0] - aperture <= cut <= needed[1] + aperture:
            start = min(start, max(cut - aperture, limits[0], recording[0]))
            end = max(end, min(cut + aperture, limits[1], recording[1]))
    return start, end


def raw_catalog(ids, retries, timeout_second):
    """
    The catalog entries of NISAR raw (RRSD) frames: the RSLC frame of each ID and the RRSD granules that overlap it,
    found by catalog searches before any of them is downloaded.

    An ID is `<RSLC fileID>-RRSD` (the sceneName of ASF.search(..., processingLevel='RRSD')), its RSLC fileID a
    NISAR product name (_NISAR_NAME). One catalog request of the RSLC fileIDs (asf_search.granule_search) gives the
    frames and their urls. The frames are grouped by the (cycle, track, direction) of their names; per group one
    request of the RRSD granules (platform 'NISAR', processingLevel 'RRSD') over [the earliest frame name start -
    15 min, the latest frame name stop + 15 min], as ASF.search widens its interval (the catalog answers every granule
    that overlaps it). Frames and granules are joined by raw_overlaps: the frame's granule is the one with
    the longest overlap, as in raw_rows, and the other granules that can have echoes of the frame are listed with it.

    Parameters
    ----------
    ids : list
        NISAR RRSD IDs, such as
        'NISAR_L1_PR_RSLC_009_019_A_011_4005_DHDH_A_20251229T120541_20251229T120616_P05023_N_F_J_002-RRSD'.
    retries : int
        Attempts of each catalog request, the first one included (HTTP.attempts), passed to both searches.
    timeout_second : float
        Seconds waited between the attempts, passed to both searches.

    Returns
    -------
    dict
        {ID: {'rslc': the RSLC fileID, 'rslc_url': its url, 'raw': the RRSD granule's fileID, 'url': its url,
        'bytes': its size from the catalog (int): the 'bytes' of the entry '<RRSD fileID>.h5' of the granule's
        'bytes' property, a dict by file name ({'<fileID>.h5': {'bytes': ..., 'format': 'HDF5'},
        '<fileID>.h5.iso.xml': {...}, ...}), 'start', 'stop': its name times (datetime), 'others': the other granules
        of raw_overlaps in its order, each {'raw', 'url', 'bytes', 'start', 'stop'} ('bytes' None when the catalog lists
        none)}}.

    Raises
    ------
    ValueError
        One line naming the IDs, before any download: an ID that is not `<NISAR product fileID>-RRSD`, an ID whose
        RSLC frame is not in the catalog, a frame that no RRSD granule of the catalog overlaps, or a frame whose RRSD
        granule has no '<RRSD fileID>.h5' entry in its 'bytes'.

    Examples
    --------
    >>> raw_catalog(['NISAR_L1_PR_RSLC_009_019_A_011_4005_DHDH_A_20251229T120541_20251229T120616_P05023_N_F_J_002-RRSD'], 30, 3)
    """
    from datetime import datetime, timedelta
    from .ASF import asf_search, _NISAR_NAME

    def when(text):
        return datetime.strptime(text, '%Y%m%dT%H%M%S')

    # the RSLC fileID and its name's fields of each ID
    frames = {}
    for i in dict.fromkeys(ids):
        m = _NISAR_NAME.match(i[:-len('-RRSD')]) if i.endswith('-RRSD') else None
        if m is None:
            raise ValueError(f"NISAR RRSD ID {i}: not <NISAR product fileID>-RRSD (ASF.search(..., "
                             f"processingLevel='RRSD'))")
        frames[i] = (i[:-len('-RRSD')], m)
    print("Connecting to ASF...", end='\r', flush=True)
    rslc = {}
    for result in asf_search.granule_search([name for name, _ in frames.values()], retries=retries,
                                            timeout_second=timeout_second):
        feature = result.geojson()
        rslc.setdefault(feature['properties'].get('fileID'), feature)
    missing = [i for i, (name, _) in frames.items() if name not in rslc]
    if missing:
        raise ValueError(f"NISAR RRSD frames whose RSLC is not in ASF: {missing}")
    # the groups of one (cycle, track, direction): one RRSD request each, over the frames' name times widened
    groups = {}
    for i, (_, m) in frames.items():
        groups.setdefault((m.group('cycle'), m.group('track'), m.group('direction')), []).append(i)
    widen = timedelta(minutes=15)
    catalog, found, unheld, unsized = {}, set(), [], []
    for members in groups.values():
        start = min(when(frames[i][1].group('start')) for i in members) - widen
        stop = max(when(frames[i][1].group('stop')) for i in members) + widen
        raws = [product.geojson() for product in asf_search.search(
            start=start.isoformat(), end=stop.isoformat(), platform='NISAR', processingLevel='RRSD',
            retries=retries, timeout_second=timeout_second)]
        # the size of a granule: the 'bytes' of its '<fileID>.h5' entry (the property is a dict by file name)
        sizes = {}
        for raw in raws:
            fileID = raw['properties'].get('fileID')
            entry = (raw['properties'].get('bytes') or {}).get(f'{fileID}.h5')
            sizes[fileID] = None if entry is None or entry.get('bytes') is None else int(entry['bytes'])
        overlaps = raw_overlaps([frames[i][0] for i in members], raws)
        for i in members:
            name = frames[i][0]
            granules = [{'raw': raw['properties']['fileID'], 'url': raw['properties'].get('url'),
                         'bytes': sizes[raw['properties']['fileID']], 'start': first, 'stop': last}
                        for first, last, raw in overlaps[name]]
            if not granules:
                unheld.append(i)
                continue
            if granules[0]['bytes'] is None:
                unsized.append(i)
                continue
            catalog[i] = {'rslc': name, 'rslc_url': rslc[name]['properties'].get('url'), **granules[0],
                          'others': granules[1:]}
            found.add(granules[0]['raw'])
    if unheld:
        raise ValueError(f"NISAR RRSD frames that no RRSD granule in ASF overlaps: {unheld}")
    if unsized:
        raise ValueError(f"NISAR RRSD frames whose RRSD granule in ASF lists no .h5 size: {unsized}")
    print(f"Searching ASF for {len(frames)} NISAR RRSD frame(s)... done ({len(found)} RRSD granule(s) found)")
    return catalog


def raw_frame(h5, frequency):
    """
    The frame of a NISAR RSLC for its raw (RRSD) crop: the Doppler centroid LUT, the frame's edge on the ground and
    its zero-Doppler times, read from the open RSLC granule.

    Parameters
    ----------
    h5 : h5py.File
        The open RSLC granule (such as through _NisarRemoteFile).
    frequency : str
        'A' or 'B'.

    Returns
    -------
    dict
        'doppler': ``(times, ranges, lut)`` of
        ``science/LSAR/RSLC/metadata/processingInformation/parameters/frequency<F>/``: ``zeroDopplerTime``,
        ``slantRange`` and ``dopplerCentroid`` (Hz, times x ranges) as read (doppler_line);
        'outline': ``(lon, lat, height)`` float arrays of the exterior vertices of
        ``science/LSAR/identification/boundingPolygon`` (WKT ``POLYGON ((lon lat h, ...))``, the closing vertex
        that repeats the first left out; raw_window's outline); 'start', 'stop': the first and
        last ``science/LSAR/RSLC/swaths/zeroDopplerTime``, seconds of the day of the epoch of its units
        ('seconds since 2025-12-29T00:00:00'); 'epoch': that day, 'YYYY-MM-DD'.

    Raises
    ------
    ValueError
        A frequency other than 'A' or 'B', a boundingPolygon without heights, or a zeroDopplerTime without
        'seconds since <UTC epoch>' units.

    Examples
    --------
    >>> with h5py.File(_NisarRemoteFile(read_ranges, size=file_size), 'r') as h5:
    ...     raw_frame(h5, 'A')
    """
    from datetime import datetime
    import numpy as np
    import shapely.wkt

    if frequency not in ('A', 'B'):
        raise ValueError(f"NISAR frequency {frequency!r}: 'A' or 'B'")
    base = f'science/LSAR/RSLC/metadata/processingInformation/parameters/frequency{frequency}'
    doppler = tuple(np.asarray(h5[f'{base}/{name}'][...])
                    for name in ('zeroDopplerTime', 'slantRange', 'dopplerCentroid'))
    text = h5['science/LSAR/identification/boundingPolygon'][()]
    text = text.decode() if isinstance(text, bytes) else str(text)
    polygon = shapely.wkt.loads(text)
    if not polygon.has_z:
        raise ValueError(f'NISAR RSLC identification/boundingPolygon has no heights: {text[:80]}')
    vertices = np.asarray(polygon.exterior.coords, dtype=float)
    if len(vertices) > 1 and np.array_equal(vertices[0], vertices[-1]):
        vertices = vertices[:-1]
    zdt = h5['science/LSAR/RSLC/swaths/zeroDopplerTime']
    units = zdt.attrs.get('units', b'')
    units = units.decode() if isinstance(units, bytes) else str(units)
    if 'since' not in units:
        raise ValueError(f"NISAR RSLC swaths/zeroDopplerTime has no 'seconds since <UTC epoch>' units ({units!r})")
    epoch = datetime.fromisoformat(units.split('since', 1)[1].strip().replace(' ', 'T')[:19])
    # the seconds of the epoch's day: the epoch's own time of day (midnight on the granules) added
    offset = epoch.hour * 3600 + epoch.minute * 60 + epoch.second
    return {'doppler': doppler, 'outline': (vertices[:, 0], vertices[:, 1], vertices[:, 2]),
            'start': float(zdt[0]) + offset, 'stop': float(zdt[-1]) + offset, 'epoch': epoch.strftime('%Y-%m-%d')}


def _value_ranges(ds, blocks, sieve):
    """
    The byte ranges of the stored values of an h5py dataset that a read of its rows (first axis) reads.

    A contiguous dataset: its whole storage, or for each block of rows its bytes and after them up to the sieve buffer
    (HDF5 reads a selection smaller than it from the selection's start to the sieve buffer's size, clipped to the
    dataset's storage). A chunked dataset: its stored chunks that meet the rows, from its chunk index (h5py's
    get_chunk_info_by_coord), or every stored chunk (get_chunk_info). Any other layout (compact: the values are in the
    object header) has none.

    Parameters
    ----------
    ds : h5py.Dataset
        The dataset.
    blocks : list of tuple or None
        The (start, stop) rows read, stop exclusive; None: the whole dataset.
    sieve : int
        The sieve buffer size of the file (h5.id.get_access_plist().get_sieve_buf_size()).

    Returns
    -------
    list of tuple
        (offset, length) of each range, in order of the blocks (a chunked dataset: of its chunk index).

    Examples
    --------
    >>> _value_ranges(h5['science/LSAR/RRSD/swaths/frequencyA/txH/rxH/attenuation'], [(1024, 2048)], 65536)
    """
    import itertools
    import h5py
    layout = ds.id.get_create_plist().get_layout()
    if layout == h5py.h5d.CHUNKED:
        chunks = ds.chunks
        if blocks is None:
            infos = [ds.id.get_chunk_info(i) for i in range(ds.id.get_num_chunks())]
        else:
            rows = sorted({r for a, b in blocks if b > a for r in range(a // chunks[0], (b - 1) // chunks[0] + 1)})
            others = [range(0, n, c) for n, c in zip(ds.shape[1:], chunks[1:])]
            infos = [ds.id.get_chunk_info_by_coord((r * chunks[0],) + rest)
                     for r in rows for rest in itertools.product(*others)]
        return [(info.byte_offset, info.size) for info in infos if info.byte_offset is not None and info.size]
    if layout != h5py.h5d.CONTIGUOUS:
        return []
    offset, size = ds.id.get_offset(), ds.id.get_storage_size()
    if offset is None or not size:
        return []
    if blocks is None:
        return [(offset, size)]
    row = size // ds.shape[0]
    ranges = []
    for a, b in blocks:
        start = offset + a * row
        end = max(offset + b * row, min(start + sieve, offset + size))
        ranges.append((start, end - start))
    return ranges


def raw_metadata(h5, remote, pol, windows):
    """The groups and datasets of a NISAR raw (L0B RRSD) granule that its crop file of one polarization holds, with their
    attributes and the datasets' values, cut and replaced for the crop windows.

    The file of a polarization pol holds every group and dataset of the granule but: the receive groups of the other
    polarizations (swaths/frequency{F}/tx{T}/rx{X}, X not pol[1]), the groups swaths/frequency{G} of the frequencies not in
    windows, and the echo cubes (swaths/frequency{F}/tx{T}/rx{R}/{HH,HV,VH,VV}), which the writer (raw_writer) writes
    as their stored chunks. What is not copied is told by its path and never opened. science/LSAR/RRSD/highRateTelemetry is
    kept, both receive groups and all of it, cut per pulse (ISCE3's default focusing reads it: QFSP*/CHIRP_CORRELATOR_*,
    QFSP0/CP_CAL_TYPE_*, RangeLine/RH_RANGELINE_INDEX); lowRateTelemetry (orbit, attitude, GPS, DRT) is kept whole.

    The groups are walked with keys(), never visititems or visit: on a granule those ask the object information of every
    dataset, which walks the whole chunk index of the echo cubes (GiBs of index nodes spread through the data;
    2026-12-17). For every contiguous dataset to copy, the byte range of its values that is read (its offset and storage
    size; of a cut dataset only its rows, plus up to the file's sieve buffer size after them, the bytes HDF5 reads for a
    small selection of a contiguous dataset) is collected, and so are the stored chunks of every chunked dataset to copy
    (attenuation, telemetry) that its read touches (of a cut dataset the chunks that meet its rows, from its chunk index
    by h5py's get_chunk_info_by_coord; else every chunk, get_chunk_info); all of them, joined where they lie at most
    _VALUES_GAP bytes apart (the gap's bytes fetched too: fewer ranges, fewer requests), are fetched with ONE
    remote.prefetch before any value is read, wherever the granule stores them. After metadata_walk the chunk indexes
    are kept, so finding the chunks fetches nothing.

    Cut, per frequency F of windows (P0, P1, C0, C1), with the pulse count of F the length of swaths/frequency{F}/tx{T}/UTCtime:
    tx{T}/slantRange to [C0:C1]; any other dataset under swaths/frequency{F} whose first dimension is the pulse count to
    [P0:P1]; the values of tx{T}/validSamplesSubSwath{n} (the first and last valid sample of each pulse, 4294967295 for none):
    a pair with both values set is shifted by -C0, then a pair wholly outside [0, C1 - C0 - 1] becomes (4294967295,
    4294967295), any other is clipped to it. Under highRateTelemetry, with N the pulse count of the first frequency of windows
    (A and B have the same pulses): a dataset whose first dimension is N is cut to [P0:P1]; one whose first dimension is 3 * N
    (three pulse-length blocks laid end to end: the QFSP*/HWID_*, PRF_COUNT_*, PRF_TIME_* datasets) to the three blocks
    [k * N + P0:k * N + P1], k = 0, 1, 2, concatenated in that order; any other is copied whole.

    Replaced: identification/zeroDopplerStartTime and zeroDopplerEndTime by the times (UTCtime, on the epoch of its units) of
    the crop's first and last pulse, in the source's format and dtype, only on a side the crop moved (P0 > 0; P1 below the
    pulse count): the other side keeps the source's bytes (ASF._nisar_crop_times); identification/listOfFrequencies by the
    frequencies of windows (A, B in that order, the source's dtype); swaths/frequency{F}/tx{T}/listOfRxPolarizations by
    [pol[1]] (the source's dtype), the source's list kept as its attribute granulePolarizations.

    Parameters
    ----------
    h5 : h5py.File
        The granule, open: over remote (utils_files.h5open(remote)), or a local file.
    remote : _NisarRemoteFile or None
        The file object under h5, whose prefetch fetches the values; None for a local file (nothing prefetched).
    pol : str
        The polarization of the file, e.g. 'HH': transmit pol[0] (group tx{pol[0]}), receive pol[1] (group rx{pol[1]}).
    windows : dict
        {frequency letter: (P0, P1, C0, C1)}, the pulses [P0, P1) and columns [C0, C1) of the crop of each frequency written;
        every frequency has the same P0 and P1.

    Returns
    -------
    dict
        {path: entry} in the walk's order (a group before what it holds; the root group as '/', other paths without the
        leading '/'). A group's entry: {'kind': 'group', 'attrs'}; a dataset's: {'kind': 'dataset', 'attrs', 'value' (the cut
        or replaced value; h5py.Empty for a dataset with no dataspace), 'dtype' (the source's), 'chunks' (the source's chunk
        shape clipped to the value's shape, None for a dataset not chunked in the source), 'compression', 'compression_opts',
        'shuffle' (the source's for a chunked dataset; None, None, False otherwise)}.

    Raises
    ------
    ValueError
        When windows names no frequency, a frequency other than A or B, frequencies with other pulses, or a window outside
        its cube's pulses or columns; or an object is neither a group nor a dataset (the text names it).
    OSError
        When an object, its attributes or its values cannot be read (the text names the path).

    Examples
    --------
    >>> entries = raw_metadata(h5, remote, 'HH', {'A': (1024, 2048, 512, 1024)})
    """
    import re
    import h5py
    import numpy as np
    from .ASF import ASF

    root = 'science/LSAR/RRSD'
    swaths = f'{root}/swaths'
    tx = f'tx{pol[0]}'
    none = 4294967295
    letters = [f for f in ('A', 'B') if f in windows]
    if not letters or len(letters) != len(windows):
        raise ValueError(f'NISAR raw {pol}: windows {sorted(windows)} are not frequencies A and/or B')
    if len({tuple(windows[f][:2]) for f in letters}) != 1:
        raise ValueError(f'NISAR raw {pol}: the frequencies of windows {windows} have other pulses')

    # not copied, told by the path (never opened): the frequencies not written, the receive groups of
    # the other polarizations, the echo cubes
    frequency = re.compile(rf'{swaths}/frequency([A-Z])')
    receive = re.compile(rf'{swaths}/frequency[A-Z]/tx[A-Z]/rx([A-Z])')
    cube = re.compile(rf'{swaths}/frequency[A-Z]/tx[A-Z]/rx[A-Z]/(?:HH|HV|VH|VV)')

    # the walk by keys(), a group before what it holds; pending holds the objects to visit, the next one last
    entries = {}
    datasets = []
    pending = [('/', h5)]
    while pending:
        path, obj = pending.pop()
        try:
            attrs = dict(obj.attrs)
        except Exception as e:
            raise OSError(f'NISAR raw metadata {path}: its attributes cannot be read: {e}') from e
        if isinstance(obj, h5py.Dataset):
            entries[path] = {'kind': 'dataset', 'attrs': attrs}
            datasets.append((path, obj))
            continue
        if not isinstance(obj, h5py.Group):
            raise ValueError(f'NISAR raw metadata {path}: neither a group nor a dataset ({type(obj).__name__})')
        entries[path] = {'kind': 'group', 'attrs': attrs}
        children = []
        for name in obj.keys():
            child = name if path == '/' else f'{path}/{name}'
            in_frequency, in_receive = frequency.fullmatch(child), receive.fullmatch(child)
            if (cube.fullmatch(child)
                    or (in_frequency and in_frequency.group(1) not in letters)
                    or (in_receive and in_receive.group(1) != pol[1])):
                continue
            try:
                children.append((child, obj[name]))
            except Exception as e:
                raise OSError(f'NISAR raw metadata {child}: it cannot be opened: {e}') from e
        pending.extend(reversed(children))

    # the pulses and columns of each frequency, and its window inside them
    pulses = {}
    for f in letters:
        pulses[f] = h5[f'{swaths}/frequency{f}/{tx}/UTCtime'].shape[0]
        columns = h5[f'{swaths}/frequency{f}/{tx}/slantRange'].shape[0]
        p0, p1, c0, c1 = windows[f]
        if not (0 <= p0 < p1 <= pulses[f] and 0 <= c0 < c1 <= columns):
            raise ValueError(f'NISAR raw {pol} frequency{f}: window {windows[f]} is outside its {pulses[f]} pulses and '
                             f'{columns} columns')

    # the cut of each dataset: the blocks (start, stop) of its first axis, concatenated in their order
    cuts = {}
    n = pulses[letters[0]]
    for path, ds in datasets:
        in_frequency = re.match(rf'{swaths}/frequency([A-Z])/', path)
        if in_frequency and ds.shape:
            f = in_frequency.group(1)
            p0, p1, c0, c1 = windows[f]
            if path == f'{swaths}/frequency{f}/{tx}/slantRange':
                cuts[path] = [(c0, c1)]
            elif ds.shape[0] == pulses[f]:
                cuts[path] = [(p0, p1)]
        elif path.startswith(f'{root}/highRateTelemetry/') and ds.shape:
            # per pulse, or three pulse-length blocks laid end to end (QFSP*/HWID_*, PRF_COUNT_*, PRF_TIME_*)
            p0, p1 = windows[letters[0]][:2]
            if ds.shape[0] == n:
                cuts[path] = [(p0, p1)]
            elif ds.shape[0] == 3 * n:
                cuts[path] = [(k * n + p0, k * n + p1) for k in range(3)]

    # the bytes of the values, fetched in ONE prefetch before any value is read: of a contiguous dataset its storage, of a
    # cut one its rows, and after them up to the sieve buffer (HDF5 reads a selection smaller than it from the
    # selection's start to the sieve buffer's size, clipped to the dataset's storage); of a chunked dataset the stored
    # chunks its read touches; joined where they lie at most _VALUES_GAP bytes apart
    sieve = h5.id.get_access_plist().get_sieve_buf_size()
    ranges = []
    for offset, length in sorted(r for path, ds in datasets for r in _value_ranges(ds, cuts.get(path), sieve)):
        if ranges and offset - ranges[-1][1] <= _VALUES_GAP:
            ranges[-1][1] = max(ranges[-1][1], offset + length)
        else:
            ranges.append([offset, offset + length])
    if remote is not None:
        remote.prefetch([(a, b - a) for a, b in ranges])

    # the values: a value that cannot be read raises
    for path, ds in datasets:
        try:
            if path not in cuts:
                value = ds[()]
            elif len(cuts[path]) == 1:
                value = ds[cuts[path][0][0]:cuts[path][0][1]]
            else:
                value = np.concatenate([ds[a:b] for a, b in cuts[path]])
        except Exception as e:
            raise OSError(f'NISAR raw metadata {path}: its values cannot be read: {e}') from e
        entry = entries[path]
        entry['value'] = value
        entry['dtype'] = ds.dtype
        if ds.chunks:
            entry['chunks'] = tuple(max(1, min(c, n)) for c, n in zip(ds.chunks, np.shape(value)))
            entry['compression'], entry['compression_opts'], entry['shuffle'] = ds.compression, ds.compression_opts, ds.shuffle
        else:
            entry['chunks'], entry['compression'], entry['compression_opts'], entry['shuffle'] = None, None, None, False

    # validSamplesSubSwath{n} on the crop's columns: a pair with both values set shifted by -C0, then wholly outside
    # [0, C1 - C0 - 1] none, else clipped to it
    for f in letters:
        c0, c1 = windows[f][2:]
        for path in entries:
            if not re.fullmatch(rf'{swaths}/frequency{f}/{tx}/validSamplesSubSwath\d+', path):
                continue
            value = entries[path]['value']
            if np.ndim(value) != 2:
                continue
            pairs = value.astype(np.int64)
            valid = (pairs != none).all(axis=1)
            first, last = pairs[:, 0] - c0, pairs[:, 1] - c0
            outside = valid & ((last < 0) | (first > c1 - c0 - 1))
            inside = valid & ~outside
            pairs[inside, 0] = np.clip(first[inside], 0, c1 - c0 - 1)
            pairs[inside, 1] = np.clip(last[inside], 0, c1 - c0 - 1)
            pairs[outside] = none
            entries[path]['value'] = pairs.astype(value.dtype)

    # the identification times of the crop's first and last pulse, on a moved side only, by the RSLC crop's rule
    # (ASF._nisar_crop_times reads the line times at the path of the RSLC's swaths/zeroDopplerTime: the pulse times are
    # put there, the crop's rows at their pulses)
    p0, p1 = windows[letters[0]][:2]
    utc = entries[f'{swaths}/frequency{letters[0]}/{tx}/UTCtime']
    times = np.full(pulses[letters[0]], np.nan)
    times[p0:p1] = utc['value']
    identification = 'science/LSAR/identification'
    sides = {f'{identification}/zeroDopplerStartTime', f'{identification}/zeroDopplerEndTime'}
    lines = {'science/LSAR/RSLC/swaths/zeroDopplerTime': {'data': times, 'attrs': utc['attrs']},
             **{path: {'data': entries[path]['value']} for path in sides if path in entries}}
    for path, text in ASF._nisar_crop_times(lines, p0, p1).items():
        entries[path]['value'] = np.asarray(text, dtype=entries[path]['dtype'])

    # the frequencies written; the receive polarization of the file, the granule's list kept as an attribute
    if f'{identification}/listOfFrequencies' in entries:
        entry = entries[f'{identification}/listOfFrequencies']
        entry['value'] = np.array([f.encode() for f in letters], dtype=entry['dtype'])
    for f in letters:
        entry = entries.get(f'{swaths}/frequency{f}/{tx}/listOfRxPolarizations')
        if entry is not None:
            entry['attrs']['granulePolarizations'] = np.asarray(entry['value'])
            entry['value'] = np.array([pol[1].encode()], dtype=entry['dtype'])
    return entries


def _raw_skip(pols, letters):
    """
    The skip rule of metadata_walk for download_raw: what raw_metadata leaves out for the requested polarizations and
    frequencies, less what download_raw itself opens.

    Left out (True): under swaths, the objects in the receive groups rx{X} whose X is the receive letter of no
    requested polarization (the group itself is kept: download_raw looks its echo cube up by name), and everything of a
    frequency{G} not requested but its transmit groups tx{T} and their centerFrequency (download_raw reads the
    wavelength of every frequency). The echo cubes swaths/frequency{F}/tx{T}/rx{R}/{HH,HV,VH,VV}: 'tree' (their object
    headers and attributes are read, their chunk B-trees are not: chunk_btree and chunk_index read the nodes needed).

    Parameters
    ----------
    pols : list or None
        The requested polarizations ('HH', 'HV', ...); None: every one.
    letters : list
        The requested frequencies ('A', 'B').

    Returns
    -------
    callable
        skip(path) -> True, 'tree' or False.

    Examples
    --------
    >>> _raw_skip(['HH'], ['A'])('science/LSAR/RRSD/swaths/frequencyA/txH/rxV/HV')
    True
    """
    swaths = 'science/LSAR/RRSD/swaths'
    receive = None if pols is None else {p[1] for p in pols if len(p) == 2}
    frequency = re.compile(rf'{swaths}/frequency([A-Z])(?:/(.+))?')
    kept = re.compile(r'tx[A-Z](?:/centerFrequency)?')
    inside = re.compile(rf'{swaths}/frequency[A-Z]/tx[A-Z]/rx([A-Z])/.+')
    cube = re.compile(rf'{swaths}/frequency[A-Z]/tx[A-Z]/rx[A-Z]/(?:HH|HV|VH|VV)')

    def skip(path):
        """True, 'tree' or False for the object at path (the rule above).

        Examples
        --------
        >>> skip('science/LSAR/RRSD/swaths/frequencyA/txH/rxH/HH')
        'tree'
        """
        match = frequency.fullmatch(path)
        if match and match.group(1) not in letters:
            return not (match.group(2) is None or kept.fullmatch(match.group(2)))
        match = inside.fullmatch(path)
        if match and receive is not None and match.group(1) not in receive:
            return True
        if cube.fullmatch(path):
            return 'tree'
        return False
    return skip


def raw_writer(out_path, pol, entries, cubes):
    """Write the crop file of one polarization of a NISAR raw (L0B RRSD) granule to out_path + '.tmp' as the chunks of its
    echo cubes arrive, then rename it to out_path.

    Returns a context manager whose value is write(F, row, col, data, mask): the stored bytes data and filter mask of the
    source chunk (row, col) (chunk indices) of the echo cube of frequency F, written as they are (never decoded) at
    ((row - P0 / rows) * rows, (col - C0 / cols) * cols) of the output cube, rows x cols the chunk shape; a chunk outside
    the window, or of a frequency not in cubes, is ignored. The output cube of F,
    science/LSAR/RRSD/swaths/frequency{F}/tx{pol[0]}/rx{pol[1]}/{pol}, of shape (P1 - P0, C1 - C0), is created on entry with
    the source's dtype, chunk shape, compression, compression level and shuffle (so the stored chunks match it as they are)
    and its attributes; an axis shorter than its chunk (a window of fewer pulses or columns than a chunk) is made
    extendable (maximum size unlimited), as HDF5 refuses a chunk longer than a fixed axis. On a normal exit every chunk of
    the window of every cube is checked to have been written, then the
    entries (raw_metadata) are written in their order: a group with its attributes; a dataset with its value, dtype
    and attributes, contiguous and uncompressed, or with its entry's chunk shape, compression and shuffle when it has
    one. The file is closed and renamed to out_path (os.replace). On an exception the .tmp file is removed and nothing is
    written under out_path.

    Parameters
    ----------
    out_path : str
        The final file name.
    pol : str
        Polarization, e.g. 'HH'.
    entries : dict
        The groups and datasets to write, as raw_metadata returns them.
    cubes : dict
        {frequency letter: cube}, cube a dict of the source echo cube: 'shape', 'dtype', 'chunks', 'compression',
        'compression_opts', 'shuffle', optional 'attrs', and 'window' (P0, P1, C0, C1): its pulses [P0, P1) and columns
        [C0, C1), P0 and C0 multiples of the chunk shape, P1 and C1 multiples of it or the cube's end.

    Returns
    -------
    contextlib.AbstractContextManager
        Its value is write(F, row, col, data, mask).

    Raises
    ------
    ValueError
        On creation, when a window is outside its cube or not on its chunks; on exit, when a chunk of a window was not
        written (the text names the first one missing, as frequency and source chunk indices), or an entry cannot be
        written (the text names its path).

    Examples
    --------
    >>> with raw_writer('scene.h5', 'HH', entries, cubes) as write:
    ...     write('A', 2, 1, data, 0)
    """
    import contextlib
    import os
    import h5py
    import numpy as np
    from .utils_files import h5open

    # the chunk rows and columns of each window: [first, end)
    grids = {}
    for f, cube in cubes.items():
        p0, p1, c0, c1 = cube['window']
        rows, cols = cube['chunks']
        n_pulses, n_columns = cube['shape']
        if (not (0 <= p0 < p1 <= n_pulses and 0 <= c0 < c1 <= n_columns) or p0 % rows or c0 % cols
                or (p1 % rows and p1 != n_pulses) or (c1 % cols and c1 != n_columns)):
            raise ValueError(f'NISAR raw {pol} frequency{f}: window {cube["window"]} is not on the chunks {cube["chunks"]} '
                             f'of its cube {cube["shape"]}')
        grids[f] = (p0 // rows, -(-p1 // rows), c0 // cols, -(-c1 // cols))

    def stream():
        """The writer's generator: the file and its cubes, write() yielded, then the check of the chunks and the entries.

        Examples
        --------
        >>> generator = stream()
        """
        tmp_path = out_path + '.tmp'
        missing = {f: {(r, c) for r in range(g[0], g[1]) for c in range(g[2], g[3])} for f, g in grids.items()}
        try:
            # through Python's handle (h5open): processes started while the file is open do not inherit it
            with h5open(tmp_path, 'w') as h5_out:
                outputs = {}
                for f, cube in cubes.items():
                    p0, p1, c0, c1 = cube['window']
                    outputs[f] = h5_out.create_dataset(
                        f'science/LSAR/RRSD/swaths/frequency{f}/tx{pol[0]}/rx{pol[1]}/{pol}', shape=(p1 - p0, c1 - c0),
                        dtype=cube['dtype'], chunks=tuple(cube['chunks']), compression=cube['compression'],
                        compression_opts=cube['compression_opts'], shuffle=cube['shuffle'],
                        # HDF5 refuses a chunk longer than a fixed axis: an axis shorter than its chunk is extendable
                        maxshape=tuple(None if n < c else n for n, c in zip((p1 - p0, c1 - c0), cube['chunks'])))
                    for key, value in cube.get('attrs', {}).items():
                        outputs[f].attrs[key] = value

                def write(f, row, col, data, mask):
                    """Write the stored bytes of the source chunk (row, col) of the cube of frequency f as they are; a chunk
                    outside the window is ignored.

                    Examples
                    --------
                    >>> write('A', 2, 1, data, 0)
                    """
                    grid = grids.get(f)
                    if grid is None or not (grid[0] <= row < grid[1] and grid[2] <= col < grid[3]):
                        return
                    rows, cols = cubes[f]['chunks']
                    outputs[f].id.write_direct_chunk(((row - grid[0]) * rows, (col - grid[2]) * cols), data, mask)
                    missing[f].discard((row, col))

                yield write

                for f in sorted(missing):
                    if missing[f]:
                        row, col = min(missing[f])
                        grid = grids[f]
                        raise ValueError(f'NISAR raw {pol} frequency{f}: chunk ({row}, {col}) of the window not written '
                                         f'({len(missing[f])} of {(grid[1] - grid[0]) * (grid[3] - grid[2])} chunks missing)')

                for path, entry in entries.items():
                    try:
                        if entry['kind'] == 'group':
                            obj = h5_out if path == '/' else h5_out.require_group(path)
                        elif isinstance(entry['value'], h5py.Empty):
                            obj = h5_out.create_dataset(path, data=entry['value'])
                        else:
                            obj = h5_out.create_dataset(
                                path, data=np.asarray(entry['value'], dtype=entry['dtype']), chunks=entry['chunks'],
                                compression=entry['compression'], compression_opts=entry['compression_opts'],
                                shuffle=entry['shuffle'])
                        for key, value in entry['attrs'].items():
                            obj.attrs[key] = value
                    except Exception as e:
                        raise ValueError(f'NISAR raw {pol}: {path} cannot be written: {e}') from e
            # every handle closed: the finished file gets its name
            os.replace(tmp_path, out_path)
        except BaseException:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise

    return contextlib.contextmanager(stream)()


def raw_path(basedir, rslc_id, pol, piece=None):
    """
    The file of one polarization of a NISAR raw (L0B RRSD) frame: the RSLC download's file name of the frame
    (ASF._nisar_path) with -RRSD before .h5, so that raw and SLC files of a frame may share a base folder.

    A frame cut from several touching granules has one file per granule: the main piece's name is the one above, the others carry
    their number before -RRSD.

    Parameters
    ----------
    basedir : str
        The base folder of the raw files.
    rslc_id : str
        The RSLC fileID of the frame (its RRSD ID without '-RRSD').
    pol : str
        The polarization, e.g. 'HH'.
    piece : int or None, optional
        The number of a piece other than the main one, from 1 in time order. Default None: the main piece, or the only one.

    Returns
    -------
    str
        <basedir>/<track>_<frame>/NSR_<track>_<frame>_<start>_<pol>-RRSD.h5, with a piece number
        NSR_<track>_<frame>_<start>_<pol>_<piece>-RRSD.h5.

    Examples
    --------
    >>> raw_path('raw', 'NISAR_L1_PR_RSLC_009_019_A_011_4005_DHDH_A_20251229T120541_20251229T120616_P05023_N_F_J_002', 'HH')
    'raw/019_011/NSR_019_011_20251229T120541_HH-RRSD.h5'
    >>> raw_path('raw', 'NISAR_L1_PR_RSLC_009_019_A_011_4005_DHDH_A_20251229T120541_20251229T120616_P05023_N_F_J_002', 'HH', 2)
    'raw/019_011/NSR_019_011_20251229T120541_HH_2-RRSD.h5'
    """
    from .ASF import ASF
    path = ASF._nisar_path(basedir, rslc_id, pol)
    return path[:-len('.h5')] + ('' if piece is None else f'_{piece}') + '-RRSD.h5'


def raw_list(pieces, number, units):
    """
    The group of a crop file that lists all the files of its date and polarization, as raw_writer's entries.

    Written only when the crop has several pieces: a file without the group is the whole crop. Every file of the date holds the same
    lists, one row per piece in time order, and its own number.

    Parameters
    ----------
    pieces : list of dict
        The pieces in time order, each with 'raw' (the granule's fileID), 'file' (the file name), 'joined' (its frequencies),
        'span' (the first and last pulse time of the file) and 'ranges' ({frequency: the slant ranges in metres of the first
        and last column of the file}).
    number : int
        The number of the file's own piece, from 1.
    units : str
        The units of the pulse times, 'seconds since <UTC>'.

    Returns
    -------
    dict
        The entries of science/LSAR/RRSD/metadata/pieces: the group, 'number', 'granuleId', 'fileName', 'listOfFrequencies' (such as
        'AB'), 'UTCtime' (pieces x 2, with units) and per frequency 'slantRangeA', 'slantRangeB' (pieces x 2; NaN for a
        piece without the frequency).

    Examples
    --------
    >>> pieces = [{'raw': 'G1', 'file': 'a.h5', 'joined': ['A'], 'span': (1.0, 2.0), 'ranges': {'A': (9e5, 9.1e5)}},
    ...           {'raw': 'G2', 'file': 'b.h5', 'joined': ['A'], 'span': (2.0005, 3.0), 'ranges': {'A': (9e5, 9.1e5)}}]
    >>> raw_list(pieces, 2, 'seconds since 2025-12-29T00:00:00')['science/LSAR/RRSD/metadata/pieces/number']['value']
    array(2, dtype=uint8)
    """
    none = (math.nan, math.nan)
    values = {'number': np.asarray(number, dtype=np.uint8),
              'granuleId': np.array([p['raw'].encode() for p in pieces]),
              'fileName': np.array([p['file'].encode() for p in pieces]),
              'listOfFrequencies': np.array([''.join(p['joined']).encode() for p in pieces]),
              'UTCtime': np.array([p['span'] for p in pieces], dtype=float)}
    for f in sorted({f for p in pieces for f in p['joined']}):
        values[f'slantRange{f}'] = np.array([p['ranges'].get(f, none) for p in pieces], dtype=float)
    entries = {_RAW_LIST: {'kind': 'group', 'attrs': {}}}
    for name, value in values.items():
        attrs = {'UTCtime': {'units': np.bytes_(units.encode())}}.get(
            name, {'units': np.bytes_(b'meters')} if name.startswith('slantRange') else {})
        entries[f'{_RAW_LIST}/{name}'] = {'kind': 'dataset', 'attrs': attrs, 'value': value, 'dtype': value.dtype, 'chunks': None,
                                          'compression': None, 'compression_opts': None, 'shuffle': False}
    return entries


def raw_listed(path):
    """
    The list of pieces of an existing crop file, as raw_list wrote it.

    Parameters
    ----------
    path : str
        The crop file.

    Returns
    -------
    dict
        {name of the dataset: its value}; empty for a file without the list, whose crop has one piece.

    Examples
    --------
    >>> raw_listed('raw/019_011/NSR_019_011_20251229T120541_HH-RRSD.h5')
    """
    from .utils_files import h5open
    with h5open(path) as h5:
        return {name: ds[()] for name, ds in h5[_RAW_LIST].items()} if _RAW_LIST in h5 else {}


def raw_stored(basedir, rslc_id, pol):
    """
    Whether the crop of one polarization of a NISAR raw (RRSD) frame is stored: its file and every file that it lists, each with the
    same list. A piece with another list belongs to a crop of another box, which an interrupted download did not replace.

    Parameters
    ----------
    basedir, rslc_id, pol
        As raw_path takes them.

    Returns
    -------
    bool
        False when a file is missing or lists other pieces; an empty file raises (utils_files.exists).

    Examples
    --------
    >>> raw_stored('raw', 'NISAR_L1_PR_RSLC_009_019_A_011_4005_DHDH_A_20251229T120541_20251229T120616_P05023_N_F_J_002', 'HH')
    False
    """
    import os
    from .utils_files import exists
    path = raw_path(basedir, rslc_id, pol)
    if not exists(path):
        return False
    listed = raw_listed(path)

    def held(number, name):
        """Whether the listed file exists and is the piece `number` of the same list.

        Examples
        --------
        >>> held(1, b'NSR_019_011_20251229T120541_HH-RRSD.h5')
        """
        file = os.path.join(os.path.dirname(path), name.decode())
        if not exists(file):
            return False
        own = raw_listed(file)
        return (own.keys() == listed.keys() and own['number'] == number
                and all(np.array_equal(own[key], value, equal_nan=value.dtype.kind == 'f')
                        for key, value in listed.items() if key != 'number'))

    # every listed file is checked, so that an empty one raises
    return all([held(number, name) for number, name in enumerate(listed.get('fileName', []), 1)])


def download_raw(asf, basedir, ids, pols, frequency, bbox, n_jobs, skip_exist, retries, timeout_second, min_rate,
                 min_rate_window, debug, catalog, origin=None, store=None, compress=False):
    """Internal: download NISAR raw (L0B RRSD) frames from ASF: per ID and polarization one crop file of each RRSD granule
    that holds needed pulses, the echoes of the frame (or of the bbox inside it) and every metadata dataset cut to them.

    An ID is `<RSLC fileID>-RRSD` (ASF.search(..., processingLevel='RRSD')); its catalog entry (raw_catalog) names the RSLC
    frame, the RRSD granule that overlaps it most and the others that can have echoes of it. The IDs are downloaded one after
    another, each as follows.

    Route, as the RSLC download: with an account and no origin and no store, the direct route (direct_reader over the
    catalog urls on the ASF login session, the data blocks read one after another); otherwise the
    cache route (cache_reader of each granule on the cache proxy _NISAR_CACHE_PROXY, or on the origin of
    ASF.download(origin=...) as plain files, or into the store of ASF.upload; the data blocks through in_order in
    threads, as ASF._download_nisar_via_cache). Each granule is read through a _NisarRemoteFile (its size from the
    superblock); the RRSD granule's with a 16 MiB head (_NISAR_RAW_HEAD_BYTES), its structure then fetched by
    metadata_walk before any h5py read (left out what raw_metadata leaves out for the requested polarizations and
    frequencies, and the echo cubes' chunk B-trees: _raw_skip), and the values read before raw_metadata (pulse times,
    orbit, wavelengths, range bandwidths, receive polarizations, range spacing, first slant range) in one prefetch. On the
    direct route the
    RRSD granule's reader joins the ranges of a read only across gaps of at most _RAW_DIRECT_GAP bytes (each region one
    Range request over a kept connection to the signed URL, direct_reader), the RSLC granule's across
    16 MiB as the RSLC download. On both routes the requests of one metadata read are sent side by side in the threads of
    n_jobs; the reads themselves follow each other, as each step of metadata_walk needs the bytes of the one before.

    The frame: raw_frame of the RSLC for each requested frequency it has; a requested frequency it lacks takes the frame of
    A with the Doppler centroid LUT scaled by lambda_A / lambda_F (the wavelengths of the RRSD's centerFrequency). The
    RSLC's orbit, science/LSAR/RSLC/metadata/orbit (MOE or POE, its orbitType; 10 s steps; the RRSD's own
    lowRateTelemetry/orbit is FOE at 30 s, and the window is computed on it), is read there too, every dataset with its
    attributes, dtype, chunks and compression.

    The RRSD granule: a requested frequency it lacks is left out (as the RSLC download leaves out a missing B). Every time
    (the pulses' UTCtime, the orbit lowRateTelemetry/orbit/time, the frame's LUT times, start and stop) is taken in seconds
    of the day of the epoch of UTCtime's units, shifted by the difference of the epochs of the 'seconds since <UTC>' units.
    The pulses and the radar of a frequency are those of its first transmit group (txH on the granules measured).

    The window of a frequency: the Doppler lines (doppler_line) at the frame's start, middle and stop; the frame window
    is the union of raw_window(..., outline=the frame's boundingPolygon vertices) over the three lines; with a bbox the
    bbox window is the union of raw_window(..., region) over them, the region the transform processes for the bbox
    (utils_grid.transform_region: its grid rectangles plus 100 m, in every UTM zone of the frame outline's longitude
    span, as the ALOS-1 raw window), and the window is the frame window AND the bbox window
    (the crop stays inside the frame, as the RSLC crop). The column_offset of raw_window is the frequency's from
    _RAW_COLUMN_OFFSETS by its rangeBandwidth (swaths/frequency{F}/tx{T}/rangeBandwidth of its first transmit group;
    40 MHz: 18.133, 5 MHz: 0.573); a frequency whose bandwidth is not listed there, or without that dataset, keeps its whole
    width (columns 0 to its columns) and a WARNING per ID and frequency names its bandwidth, whose column offset is not
    measured. The pulses of all frequencies are their union, rounded out to the cubes' chunk rows and clipped to the
    pulses; the columns rounded out to the chunk columns and clipped.

    The granules of the crop: a frame may continue from one granule into the next. The pulses needed are the times of the window
    before any clipping (raw_echoes). When the granule that overlaps the frame most lacks some of them, the others of the
    frame that can have them are read (metadata only), and raw_pieces takes those that hold needed pulses of one recording: the
    pulses of one granule follow those of the one before within _RAW_JOIN_GAP, and the centre frequency, range bandwidth,
    chirp and range spacing of a frequency are equal (raw_joined). Each gives one file. The piece with the most needed
    pulses has the frame's file name, the others carry their number in time order (raw_path), and every file lists all of them
    (raw_list); a crop of one piece has no list. The range interval is one for all pieces: the slant ranges of the window,
    converted to columns with each piece's own first slant range and rounded out to its chunks. A frequency that does not join
    at a cut is left out of the pieces beyond it, with a WARNING.
    At a cut that joins in every frequency of the crop, the pulses needed are extended to hold each synthetic aperture that crosses
    the cut (raw_cuts, raw_extended): the frame's outline ends short of the cut, where the SLC could not be focused, and joined
    echoes can. The granules after a cut are therefore looked up also when the crop only comes near it, up to two apertures past
    the pulses needed. A bbox is extended only inside the pulses that it needs itself.
    Granules that join in no frequency are not combined: with a bbox, the granule that has all the pulses which any of
    them has is used, with one line naming it, and when none has them all a ValueError names the granules; without a bbox
    the granule that overlaps the frame most is used. Pulses that no piece has (without a bbox, also those of granules that do
    not join; the end of the datatake; a change of the radar mode) are left out of the crop, with one WARNING naming their times.

    Per polarization (T + R for each transmit group T and R of its listOfRxPolarizations whose echo cube exists): the
    chunks of the window from the cube's chunk index (chunk_btree, chunk_index: the B-tree nodes of the window's chunk
    rows only), the metadata (raw_metadata) with the RSLC's orbit added as the group
    science/LSAR/RRSD/metadata/orbit (its datasets unchanged: values, attributes, dtype, chunks, compression; the group's
    attribute source the RSLC fileID), and the file written as its chunks arrive (raw_writer), named by raw_path of the
    RSLC fileID: <basedir>/<track>_<frame>/NSR_<track>_<frame>_<start>_<pol>-RRSD.h5 (and ..._<pol>_<piece>-RRSD.h5). Raw and SLC files do not collide:
    they may share a base folder.

    Parameters
    ----------
    asf : ASF
        The ASF instance of the download (ASF.download passes itself): its account decides the route.
    basedir : str
        Output directory.
    ids : list
        NISAR RRSD IDs, such as
        'NISAR_L1_PR_RSLC_009_019_A_011_4005_DHDH_A_20251229T120541_20251229T120616_P05023_N_F_J_002-RRSD'.
    pols : list or None
        The polarizations to download ('HH', 'HV', ...): the requested ones the granule has (a WARNING names the others);
        None: every one it has.
    frequency : str or list
        'A', 'B' or ['A', 'B'].
    bbox : tuple or None
        (west, south, east, north) in WGS84 degrees (ASF._nisar_check_bbox): the crop of the frame; None: the whole frame.
    n_jobs : int or None
        Threads of the metadata requests of both routes and of the cache route's block reads (HTTP.download_jobs). None
        uses 8 for every mission, capped at two per CPU; 1 or debug reads them one after another. The direct route reads
        its blocks one after another.
    skip_exist : bool
        True skips the polarizations whose files exist, the listed pieces included (raw_stored; an empty file raises), and of an
        incomplete one the pieces stored with the same list; False downloads them again.
    retries : int
        Attempts without a byte of each read, the first one included (HTTP.attempts, HTTP.resumed).
    timeout_second : float
        Seconds waited between the attempts.
    min_rate : str or float
        Bytes per second each request must keep (HTTP.read_body).
    min_rate_window : float
        Seconds over which the rate is averaged.
    debug : bool
        Print the windows of every ID.
    catalog : dict
        The catalog entries of the IDs as raw_catalog gives them.
    origin : str or None
        The base URL of ASF.download(origin=...): the cache route's requests read from it as plain files. Default None.
    store : str or None
        The folder of ASF.upload: every answer stored under its request path, the same reads as the download, no file
        written and no existence check. Default None.
    compress : bool
        The gzip files of the answers (ASF.download and ASF.upload compress). Default False.

    Returns
    -------
    pandas.DataFrame or None
        The column 'file': the file names written (with store: whose answers are stored), or None when none is.

    Raises
    ------
    ValueError
        A frequency other than 'A' and 'B'; a granule without any requested frequency; a time without 'seconds since
        <UTC>' units (naming the dataset); an orbit whose steps are not uniform (naming the granule); an RSLC without
        science/LSAR/RSLC/metadata/orbit, or an RRSD granule with science/LSAR/RRSD/metadata/orbit (naming it); frequencies A and B
        with other pulse times; echo cubes of other chunk rows; a frame that meets no pulse of the granule; a bbox whose
        window does not meet the frame's ("Bbox ... does not intersect scene"); a bbox whose pulses lie in granules that do not
        join (naming the granules, their pulse times and the times needed); all before an echo of the ID is read.

    Examples
    --------
    >>> asf = ASF()
    >>> ids = ['NISAR_L1_PR_RSLC_009_019_A_011_4005_DHDH_A_20251229T120541_20251229T120616_P05023_N_F_J_002-RRSD']
    >>> download_raw(asf, 'raw', ids, ['HH'], 'A', None, None, True, 30, 3, '100KB', 60, False, raw_catalog(ids, 30, 3))
    """
    import contextlib
    import functools
    import os
    from datetime import datetime, timedelta
    import h5py
    import pandas as pd
    from tqdm.auto import tqdm
    from .ASF import ASF, _NisarRemoteFile, _ASF_JOBS, _NISAR_CACHE_PROXY, _NISAR_BLOCK_BYTES, _NISAR_RAW_HEAD_BYTES
    from .HTTP import download_jobs
    from .utils_files import h5open, exists
    from .utils_grid import get_utm_epsg, transform_region, normalize_bbox, unwrap_lon

    if n_jobs is None:
        n_jobs = _ASF_JOBS
    # the bbox in its canonical frame (any spelling across 180 degrees)
    if bbox is not None:
        bbox = normalize_bbox(bbox)
    requested = [frequency] if isinstance(frequency, str) else list(frequency)
    if not requested or any(f not in ('A', 'B') for f in requested):
        raise ValueError(f"NISAR RRSD frequency {frequency!r}: 'A', 'B' or ['A', 'B']")
    letters = [f for f in ('A', 'B') if f in requested]
    # the route of the RSLC download: direct with an account, else the cache proxy, an origin or an upload store
    direct = asf.username is not None and origin is None and store is None
    proxy = origin or _NISAR_CACHE_PROXY
    plain = origin is not None
    sequential = n_jobs == 1 or debug
    jobs = None if sequential else download_jobs(n_jobs)
    linear = ['HH', 'HV', 'VH', 'VV']
    swaths = 'science/LSAR/RRSD/swaths'

    def granule(kept, gid, url, head=None, gap=16 * 1024 * 1024):
        """The file object of granule gid (_NisarRemoteFile, its size from the superblock, its first request head bytes:
        None is _NisarRemoteFile's default) and its readers on the route: (remote, read_ranges, read_block, read_single),
        read_single None on the direct route; gap the merge gap of the direct route's read_ranges (direct_reader). kept
        holds those of the granules of the ID already opened: their bytes are not read again.

        Examples
        --------
        >>> remote, read_ranges, read_block, read_single = granule({}, 'NISAR_L0_PR_RRSD_...', url, _NISAR_RAW_HEAD_BYTES,
        ...                                                        _RAW_DIRECT_GAP)
        """
        if gid in kept:
            return kept[gid]
        if direct:
            read_ranges, read_block = direct_reader(url, (asf.username, asf.password), asf._get_asf_session(), min_rate,
                                                    min_rate_window, retries, timeout_second, gid, lambda: None, jobs, gap)
            kept[gid] = _NisarRemoteFile(read_ranges, head=head), read_ranges, read_block, None
            return kept[gid]
        held = []
        read_ranges, read_block, read_single = cache_reader(proxy, gid, lambda: held[0].size, min_rate, min_rate_window,
                                                            retries, timeout_second, plain, store, compress, jobs)
        held.append(_NisarRemoteFile(read_ranges, head=head))
        kept[gid] = held[0], read_ranges, read_block, read_single
        return kept[gid]

    def epoch(h5, path, name):
        """The epoch of the 'seconds since <UTC>' units of the dataset path of h5; name is the granule, for the message.

        Examples
        --------
        >>> epoch(h5, 'science/LSAR/RRSD/lowRateTelemetry/orbit/time', 'NISAR_L0_PR_RRSD_...')
        """
        units = h5[path].attrs.get('units', b'')
        units = units.decode() if isinstance(units, bytes) else str(units)
        if 'since' not in units:
            raise ValueError(f"NISAR {name} {path} has no 'seconds since <UTC epoch>' units ({units!r})")
        return datetime.fromisoformat(units.split('since', 1)[1].strip().replace(' ', 'T')[:19])

    def union(windows):
        """The union (min start, max end) of the windows that are not None; None when all are.

        Examples
        --------
        >>> union([(0, 10, 5, 8), None, (4, 12, 2, 6)])
        (0, 12, 2, 8)
        """
        windows = [w for w in windows if w is not None]
        if not windows:
            return None
        return (min(w[0] for w in windows), max(w[1] for w in windows), min(w[2] for w in windows),
                max(w[3] for w in windows))

    def piece(h5, remote, gid, cubes, txs, day, needed, spans):
        """The RRSD granule gid (open: h5 over remote) as a piece of a crop, from its metadata, as raw_pieces takes it. cubes: {(pol, F):
        path} of the echo cubes of the crop, txs: the transmit groups of its frequencies, day: the day of its times, needed: the
        first and last time needed, spans: {F: (nearest, farthest, chirp samples, column offset or None)} the range interval of
        the crop. 'bands' holds the frequencies that have the settings, every echo cube and a column of the interval,
        'columns', 'slant' and 'chunks' their columns of the interval, slant ranges and chunk shape (cropped).

        Examples
        --------
        >>> piece(h5, remote, 'NISAR_L0_PR_RRSD_...', {('HH', 'A'): f'{swaths}/frequencyA/txH/rxH/HH'}, {'A': ['txH']},
        ...       datetime(2025, 12, 29), (43200.0, 43203.0), {'A': (9e5, 9.1e5, 1571, 18.133)})
        """
        settings = ('centerFrequency', 'rangeBandwidth', 'chirpSlope', 'chirpDuration', 'slantRangeSpacing')
        found = {f: f'{swaths}/frequency{f}/{txs[f][0]}' for f in spans if all(c in h5 for (_, g), c in cubes.items() if g == f)}
        if not found:
            return None
        # the RSLC's orbit is added to the crop of every piece
        if 'science/LSAR/RRSD/metadata/orbit' in h5:
            raise ValueError(f'NISAR RRSD {gid} holds science/LSAR/RRSD/metadata/orbit: the RSLC orbit cannot be added to its crop')
        sieve = h5.id.get_access_plist().get_sieve_buf_size()
        remote.prefetch([r for tx in found.values() for name, blocks in
                         (('UTCtime', None), ('slantRange', None), *((name, None) for name in settings))
                         if f'{tx}/{name}' in h5 for r in _value_ranges(h5[f'{tx}/{name}'], blocks, sieve)])
        own = {'raw': gid, 'held': len(found) == len(spans), 'bands': {}, 'columns': {}, 'slant': {}, 'chunks': {}}
        for f, tx in found.items():
            path = f'{tx}/UTCtime'
            utc = np.asarray(h5[path][()], dtype=float) + (epoch(h5, path, gid) - day).total_seconds()
            if 'utc' not in own:
                own.update(utc=utc, start=float(utc[0]), stop=float(utc[-1]))
            if any(f'{tx}/{name}' not in h5 for name in settings) or not np.array_equal(utc, own['utc']):
                continue
            slant = h5[f'{tx}/slantRange'][()]
            nearest, farthest, chirp, offset = spans[f]
            values = tuple(float(h5[f'{tx}/{name}'][()]) for name in settings)
            columns = ((0, len(slant)) if offset is None else
                       raw_columns(slant[0], values[-1], len(slant), nearest, farthest, chirp, offset))
            if columns is None or columns[0] >= columns[1]:
                continue
            own['bands'][f], own['columns'][f], own['slant'][f] = values, columns, slant
            own['chunks'][f] = h5[next(c for (_, g), c in cubes.items() if g == f)].chunks
        own['pulses'] = int(((own['utc'] >= needed[0]) & (own['utc'] <= needed[1])).sum())
        return own

    def cropped(own, needed):
        """A piece (piece) with its crop for the times needed, rounded out to the chunks: 'window' {F: (P0, P1, C0, C1)}, 'span' the first
        and last pulse time and 'ranges' {F: the first and last slant range} (raw_list).

        Examples
        --------
        >>> cropped(own, (43200.0, 43203.0))['window']
        """
        utc, (first, end) = own['utc'], raw_pulses(own['utc'], *needed)
        window, ranges = {}, {}
        for f, (c0, c1) in own['columns'].items():
            (rows, cols), slant = own['chunks'][f], own['slant'][f]
            window[f] = (first // rows * rows, min(len(utc), -(-end // rows) * rows),
                         c0 // cols * cols, min(len(slant), -(-c1 // cols) * cols))
            ranges[f] = (float(slant[window[f][2]]), float(slant[window[f][3] - 1]))
        p0, p1 = next(iter(window.values()))[:2]
        return {**own, 'window': window, 'span': (float(utc[p0]), float(utc[p1 - 1])), 'ranges': ranges}

    def same_list(path, listed):
        """Whether the crop file path exists with the list of pieces `listed` (raw_list's entries): the same piece of the same crop.

        Examples
        --------
        >>> same_list('raw/019_011/NSR_019_011_20251229T120541_HH_2-RRSD.h5', raw_list(pieces, 2, units))
        """
        if not exists(path):
            return False
        old = raw_listed(path)
        new = {name.rsplit('/', 1)[1]: e['value'] for name, e in listed.items() if e['kind'] == 'dataset'}
        return old.keys() == new.keys() and all(np.array_equal(old[k], v, equal_nan=v.dtype.kind == 'f') for k, v in new.items())

    def indexes(raw, h5, read_ranges, cubes):
        """The chunk index root and the chunk shape of every echo cube {(pol, F): path} of the granule raw, from its object header
        (the hard link's address): ({(pol, F): chunk_btree's answer}, the chunk rows of them all).

        Examples
        --------
        >>> trees, rows = indexes('NISAR_L0_PR_RRSD_...', h5, read_ranges, {('HH', 'A'): f'{swaths}/frequencyA/txH/rxH/HH'})
        """
        trees = {}
        for key, path in cubes.items():
            group, name = path.rsplit('/', 1)
            # the group held while its link is read (a temporary group's identifier is closed under the call)
            parent = h5[group]
            trees[key] = chunk_btree(read_ranges, parent.id.links.get_info(name.encode()).u)
        rows = {tree['chunk'][0] for tree in trees.values()}
        if len(rows) != 1:
            raise ValueError(f'NISAR RRSD {raw}: echo cubes of other chunk rows {sorted(rows)}')
        columns_chunk = {}
        for (pol, f), tree in trees.items():
            if columns_chunk.setdefault(f, tree['chunk'][1]) != tree['chunk'][1]:
                raise ValueError(f'NISAR RRSD {raw} frequency{f}: echo cubes of other chunk columns')
        return trees, rows.pop()

    def save(raw, h5, readers, trees, cubes_at, pol, pol_windows, added, out_path):
        """Download the crop of one polarization of the granule raw (h5, open over readers[0] of granule()) to out_path: its chunks, its
        metadata and the entries added. cubes_at: {(pol, F): path}, pol_windows: {F: (P0, P1, C0, C1)}.

        Examples
        --------
        >>> save('NISAR_L0_PR_RRSD_...', h5, granule({}, 'NISAR_L0_PR_RRSD_...', url), trees, cubes, 'HH',
        ...      {'A': (512, 1024, 0, 512)}, moe, 'raw/019_011/NSR_019_011_20251229T120541_HH-RRSD.h5')
        """
        remote, read_ranges, read_block, read_single = readers
        cubes, kept = {}, {}
        for f, (p0, p1, c0, c1) in pol_windows.items():
            tree = trees[(pol, f)]
            rows, cols = tree['chunk'][:2]
            found = chunk_index(read_ranges, tree['btree'], tree['chunk'], (p0 // rows, -(-p1 // rows)))
            kept[f] = [c for c in found if c0 // cols <= c['col'] < -(-c1 // cols)]
            ds = h5[cubes_at[(pol, f)]]
            cubes[f] = dict(shape=ds.shape, dtype=ds.dtype, chunks=ds.chunks, compression=ds.compression,
                            compression_opts=ds.compression_opts, shuffle=ds.shuffle, attrs=dict(ds.attrs),
                            window=(p0, p1, c0, c1))
        entries = raw_metadata(h5, remote, pol, pol_windows)
        entries.update(added)
        out_name = os.path.basename(out_path)
        # the chunks are written as they arrive; an upload (store) writes no file, the answers are stored
        if store is None:
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            writer = raw_writer(out_path, pol, entries, cubes)
        else:
            writer = contextlib.nullcontext()
        total = sum(c['size'] for chunks in kept.values() for c in chunks)
        with tqdm(desc=out_name[:-len('.h5')], total=total, unit='B', unit_scale=True, unit_divisor=1024,
                  smoothing=0) as pbar, writer as write:
            for f, chunks in kept.items():
                at = {c['offset']: c for c in chunks}
                if direct:
                    # chunk-aligned regions of at most _NISAR_BLOCK_BYTES, gaps up to 16 MB read through
                    for start, length, region in ASF._nisar_merge_chunks_to_regions(
                            chunks, 16 * 1024 * 1024, max_size=_NISAR_BLOCK_BYTES):
                        data = memoryview(read_block(start, start + length, pbar,
                                                     f'downloading {raw} bytes {start}..{start + length}'))
                        for c in region:
                            write(f, c['row'], c['col'], data[c['offset'] - start:c['offset'] - start + c['size']],
                                  c['mask'])
                        del data
                    continue
                # the cache route: the blocks of the multi-offset request, a block outside its limits chunk by
                # chunk; the results in their order
                p0, p1, c0, c1 = pol_windows[f]
                rows, cols = trees[(pol, f)]['chunk'][:2]
                plan = []
                for block in bbox_blocks({'chunks': chunks}, p0 // rows, -(-p1 // rows), c0 // cols,
                                         -(-c1 // cols)):
                    if MIN_MULTI_BLOCK <= block['total_size'] <= MAX_MULTI_BLOCK:
                        plan.append(('block', block['chunks'],
                                     functools.partial(read_block, ASF._cache_runs(block['chunks']))))
                    else:
                        plan += [('single', [(o, n)], functools.partial(read_single, o, n))
                                 for o, n in block['chunks']]
                with contextlib.closing(in_order((task for _, _, task in plan), jobs)) as results:
                    for (kind, pieces, _), result in zip(plan, results):
                        # a block: (answers, cache_hit); a single chunk: (offset, length, content)
                        pairs = block_chunks(pieces, result[0]) if kind == 'block' else [(result[0], result[2])]
                        pbar.update(sum(n for _, n in pieces))
                        if store is None:
                            for offset, data in pairs:
                                c = at[offset]
                                write(f, c['row'], c['col'], data, c['mask'])
                        del pairs, result
        written.append(out_name)

    written = []
    # an ID whose main granule is another one of its frame returns to the queue with that granule and the readers opened
    queue = [(i, catalog[i], {}) for i in dict.fromkeys(ids)]
    while queue:
        i, entry, kept = queue.pop(0)
        rslc, raw = entry['rslc'], entry['raw']

        # b. the frame of each requested frequency from the RSLC (a frequency it lacks: A's frame, scaled below)
        remote = granule(kept, rslc, entry['rslc_url'])[0]
        frames = {}
        with h5open(remote) as h5:
            parameters = 'science/LSAR/RSLC/metadata/processingInformation/parameters'
            read = {}
            for f in letters:
                g = f if f'{parameters}/frequency{f}/dopplerCentroid' in h5 else 'A'
                if g not in read:
                    read[g] = raw_frame(h5, g)
                    read[g]['lut_epoch'] = epoch(h5, f'{parameters}/frequency{g}/zeroDopplerTime', rslc)
                frames[f] = (read[g], g)
            # the RSLC's orbit (MOE or POE, its orbitType): every group and dataset of science/LSAR/RSLC/metadata/orbit, as
            # raw_metadata's entries at science/LSAR/RRSD/metadata/orbit, the group's attribute source the RSLC fileID
            moe_path = 'science/LSAR/RSLC/metadata/orbit'
            if moe_path not in h5:
                raise ValueError(f'NISAR RSLC {rslc} has no {moe_path}')
            moe = {}
            pending = [('science/LSAR/RRSD/metadata/orbit', h5[moe_path])]
            while pending:
                path, obj = pending.pop()
                if isinstance(obj, h5py.Group):
                    moe[path] = {'kind': 'group', 'attrs': dict(obj.attrs)}
                    pending.extend(reversed([(f'{path}/{name}', obj[name]) for name in obj.keys()]))
                    continue
                value = obj[()]
                moe[path] = {'kind': 'dataset', 'attrs': dict(obj.attrs), 'value': value, 'dtype': obj.dtype}
                if obj.chunks:
                    moe[path]['chunks'] = tuple(max(1, min(c, n)) for c, n in zip(obj.chunks, np.shape(value)))
                    moe[path].update(compression=obj.compression, compression_opts=obj.compression_opts,
                                     shuffle=obj.shuffle)
                else:
                    moe[path].update(chunks=None, compression=None, compression_opts=None, shuffle=False)
            moe['science/LSAR/RRSD/metadata/orbit']['attrs']['source'] = rslc
        del remote

        # c. the RRSD granule, open for the rest of the ID: its 16 MiB head, then its structure block by block
        # (metadata_walk, all but what the requested polarizations and frequencies leave out), before any h5py read
        readers = granule(kept, raw, entry['url'], _NISAR_RAW_HEAD_BYTES, _RAW_DIRECT_GAP)
        remote, read_ranges = readers[:2]
        walked = metadata_walk(remote, _raw_skip(pols, letters))
        if debug:
            print(f'NISAR RRSD {raw}: structure {walked}')
        with h5open(remote) as h5:
            present = [f for f in letters if f'frequency{f}' in h5[swaths]]
            if not present:
                raise ValueError(f'NISAR RRSD {raw} holds none of the frequencies {letters}')
            # the crop's orbit group is the RSLC's (above): a granule with its own one is not overwritten
            if 'science/LSAR/RRSD/metadata/orbit' in h5:
                raise ValueError(f'NISAR RRSD {raw} holds science/LSAR/RRSD/metadata/orbit: the RSLC orbit cannot be '
                                 f'added to its crop')
            # the transmit groups of each frequency; its pulses and radar are those of the first one
            txs = {f: sorted(k for k in h5[f'{swaths}/frequency{f}'].keys() if re.fullmatch(r'tx[A-Z]', k))
                   for f in ('A', 'B') if f'frequency{f}' in h5[swaths]}
            first = f'{swaths}/frequency{present[0]}/{txs[present[0]][0]}/UTCtime'
            orbit_path = 'science/LSAR/RRSD/lowRateTelemetry/orbit'
            # the values read below, before raw_metadata, in one prefetch: the pulse times, the orbit, the wavelengths,
            # the range bandwidths, the receive polarizations, the range spacing and the first slant range (its sieve
            # buffer)
            sieve = h5.id.get_access_plist().get_sieve_buf_size()
            early = [(f'{swaths}/frequency{f}/{txs[f][0]}/{name}', blocks) for f in present
                     for name, blocks in (('UTCtime', None), ('slantRangeSpacing', None), ('slantRange', [(0, 1)]),
                                          ('rangeBandwidth', None))]
            early += [(f'{orbit_path}/{name}', None) for name in ('time', 'position', 'velocity')]
            early += [(f'{swaths}/frequency{f}/{txs[f][0]}/centerFrequency', None) for f in txs]
            early += [(f'{swaths}/frequency{f}/{tx}/listOfRxPolarizations', None) for f in present for tx in txs[f]]
            remote.prefetch([r for path, blocks in early if path in h5 for r in _value_ranges(h5[path], blocks, sieve)])
            day = epoch(h5, first, raw)
            day = datetime(day.year, day.month, day.day)

            def seconds(path):
                """The values of the time dataset path in seconds of the day of UTCtime's epoch.

                Examples
                --------
                >>> seconds('science/LSAR/RRSD/lowRateTelemetry/orbit/time')
                """
                return np.asarray(h5[path][()], dtype=float) + (epoch(h5, path, raw) - day).total_seconds()

            utc = {f: seconds(f'{swaths}/frequency{f}/{txs[f][0]}/UTCtime') for f in present}
            if len(present) == 2 and not np.array_equal(utc['A'], utc['B']):
                raise ValueError(f'NISAR RRSD {raw}: the pulse times (UTCtime) of frequencyA and frequencyB differ')
            pulses = len(utc[present[0]])
            times = seconds(f'{orbit_path}/time')
            steps = np.diff(times)
            if len(times) < 2 or np.abs(steps - steps[0]).max() > 1e-6:
                raise ValueError(f'NISAR RRSD {raw}: the orbit times {orbit_path}/time are not uniform '
                                 f'(steps {steps.min() if len(steps) else None}..{steps.max() if len(steps) else None} s)')
            orbit = {'date': day.strftime('%Y-%m-%d'), 'seconds': float(times[0]),
                     'step': float(times[-1] - times[0]) / (len(times) - 1),
                     'vectors': np.hstack([np.asarray(h5[f'{orbit_path}/position'][()], dtype=float),
                                           np.asarray(h5[f'{orbit_path}/velocity'][()], dtype=float)])}
            # the wavelength of each frequency of the granule (c / centerFrequency)
            wavelength = {f: 299792458.0 / float(h5[f'{swaths}/frequency{f}/{txs[f][0]}/centerFrequency'][()])
                          for f in txs}

            # e. the polarizations: T + R of each transmit group T and R of its listOfRxPolarizations, its cube present
            cubes_of = {}
            for f in present:
                for tx in txs[f]:
                    for r in h5[f'{swaths}/frequency{f}/{tx}/listOfRxPolarizations'][()]:
                        r = r.decode() if isinstance(r, bytes) else str(r)
                        pol = tx[2:] + r
                        if f'{swaths}/frequency{f}/{tx}/rx{r}/{pol}' in h5:
                            cubes_of.setdefault(pol, {})[f] = f'{swaths}/frequency{f}/{tx}/rx{r}/{pol}'
            available = [p for p in linear if p in cubes_of] + [p for p in cubes_of if p not in linear]
            todo = ASF._nisar_pols(pols, available, i)
            # the files that exist are not downloaded again (an upload checks no product)
            if skip_exist and store is None:
                todo = [p for p in todo if not raw_stored(basedir, rslc, p)]
            if not todo:
                continue

            # the chunk index root and the chunk shape of every cube to read
            cubes = {(pol, f): path for pol in todo for f, path in cubes_of[pol].items()}
            trees, rows = indexes(raw, h5, read_ranges, cubes)
            columns_chunk = {f: tree['chunk'][1] for (pol, f), tree in trees.items()}

            # d. the window of each frequency: the frame's, and with a bbox its intersection with the bbox's
            windows, spans, intervals, limits = {}, [], {}, []
            guess = 0.5 * (utc[present[0]][0] + utc[present[0]][-1])
            for f in sorted({f for pol, f in trees}):
                frame, g = frames[f]
                lut_times, lut_ranges, lut = frame['doppler']
                lut = np.asarray(lut, dtype=float)
                if g != f:
                    # A's Doppler centroid in Hz on the wavelength of F
                    lut = lut * (wavelength[g] / wavelength[f])
                lut_times = np.asarray(lut_times, dtype=float) + (frame['lut_epoch'] - day).total_seconds()
                shift = (datetime.fromisoformat(frame['epoch']) - day).total_seconds()
                start, stop = frame['start'] + shift, frame['stop'] + shift
                lines = [doppler_line(lut_times, lut_ranges, lut, t) for t in (start, 0.5 * (start + stop), stop)]
                tx = f'{swaths}/frequency{f}/{txs[f][0]}'
                spacing = float(h5[f'{tx}/slantRangeSpacing'][()])
                near_range = float(h5[f'{tx}/slantRange'][0])
                columns = h5[f'{tx}/slantRange'].shape[0]
                chirp = h5[f'{tx}/chirpWaveform'].shape[0]
                # the column offset of the frequency's range bandwidth; a bandwidth not measured keeps the whole width
                bandwidth = float(h5[f'{tx}/rangeBandwidth'][()]) if f'{tx}/rangeBandwidth' in h5 else None
                offset = {} if bandwidth not in _RAW_COLUMN_OFFSETS else {'column_offset': _RAW_COLUMN_OFFSETS[bandwidth]}
                if not offset:
                    named = 'no rangeBandwidth' if bandwidth is None else f'rangeBandwidth {bandwidth / 1e6:g} MHz'
                    print(f'WARNING: NISAR RRSD {i} frequency{f}: {named}, its column offset is not measured '
                          f'(_RAW_COLUMN_OFFSETS): its whole width of {columns} columns is kept.')
                window = union([raw_window(orbit, utc[f], near_range, spacing, columns, None, wavelength[f], line, chirp,
                                           outline=frame['outline'], **offset) for line in lines])
                if window is None:
                    raise ValueError(f'NISAR RRSD {i}: the frame meets no pulse and column of {raw}')
                echoes = [raw_echoes(orbit, guess, None, wavelength[f], line, outline=frame['outline']) for line in lines]
                span = (min(e[0] for e in echoes), max(e[1] for e in echoes))
                interval = (min(e[2] for e in echoes), max(e[3] for e in echoes))
                if bbox is not None:
                    # the region the transform processes: its grid rectangles of the bbox plus 100 m
                    # (utils_grid.transform_region), in every UTM zone of the frame outline's longitude span (its
                    # longitudes unwrapped about the bbox centre), as the ALOS-1 and ALOS-2 raw windows
                    lons = unwrap_lon(np.asarray(frame['outline'][0], dtype=float), 0.5 * (bbox[0] + bbox[2]))
                    west, east = float(lons.min()), float(lons.max())
                    south, north = float(np.min(frame['outline'][1])), float(np.max(frame['outline'][1]))
                    epsgs = {get_utm_epsg(y, x) for y in (south, north) for x in np.r_[np.arange(west, east, 6.0), east]}
                    region = transform_region(tuple(bbox), epsgs)
                    box = union([raw_window(orbit, utc[f], near_range, spacing, columns, region, wavelength[f], line,
                                            chirp, **offset) for line in lines])
                    window = None if box is None else (max(window[0], box[0]), min(window[1], box[1]),
                                                       max(window[2], box[2]), min(window[3], box[3]))
                    if window is not None and (window[0] >= window[1] or window[2] >= window[3]):
                        window = None
                    echoes = [raw_echoes(orbit, guess, region, wavelength[f], line) for line in lines]
                    span = (max(span[0], min(e[0] for e in echoes)), min(span[1], max(e[1] for e in echoes)))
                    interval = (max(interval[0], min(e[2] for e in echoes)), min(interval[1], max(e[3] for e in echoes)))
                    limits.append((min(e[0] for e in echoes), max(e[1] for e in echoes)))
                if window is not None and not offset:
                    window = (window[0], window[1], 0, columns)
                windows[f] = (window, columns)
                spans.append(span)
                intervals[f] = (*interval, chirp, offset.get('column_offset'))
            # the granules of the crop: this one, and when it lacks pulses needed those of the frame that have them
            needed = (min(s[0] for s in spans), max(s[1] for s in spans))
            held = (float(utc[present[0]][0]), float(utc[present[0]][-1]))
            lost = raw_missing(needed, held)
            # the longest synthetic aperture of the crop, and the times the bbox needs without the frame (raw_extended)
            aperture = max(raw_aperture(orbit, 0.5 * (needed[0] + needed[1]), wavelength[f], intervals[f][1]) for f in intervals)
            limits = (min(t[0] for t in limits), max(t[1] for t in limits)) if limits else (-math.inf, math.inf)
            # the times that can be needed: past an end of this granule within one aperture, two apertures more
            reach = (min(needed[0], max(needed[0] - 2 * aperture, limits[0]))
                     if held[0] >= needed[0] - aperture and held[0] > limits[0] else needed[0],
                     max(needed[1], min(needed[1] + 2 * aperture, limits[1]))
                     if held[1] <= needed[1] + aperture and held[1] < limits[1] else needed[1])
            extended = False
            pieces = []

            def clock(span):
                """The times of a span, seconds of the day of UTCtime's epoch, as 'HH:MM:SS.sss to HH:MM:SS.sss'.

                Examples
                --------
                >>> clock((43200.0, 43201.5))
                '12:00:00.000 to 12:00:01.500'
                """
                return ' to '.join((day + timedelta(seconds=t)).strftime('%H:%M:%S.%f')[:-3] for t in span)

            area = 'frame' if bbox is None else 'bbox'
            # the times of a name are whole seconds: a granule that can have a pulse needed is read
            near = [o for o in entry['others'] if any((o['start'] - day).total_seconds() - 1 < b
                                                      and a < (o['stop'] - day).total_seconds() + 1
                                                      for a, b in raw_missing(reach, held))]
            if near:
                found = [piece(h5, remote, raw, cubes, txs, day, needed, intervals)]
                for other in near:
                    other_remote = granule(kept, other['raw'], other['url'], _NISAR_RAW_HEAD_BYTES, _RAW_DIRECT_GAP)[0]
                    metadata_walk(other_remote, _raw_skip(pols, letters))
                    with h5open(other_remote) as other_h5:
                        own = piece(other_h5, other_remote, other['raw'], cubes, txs, day, needed, intervals)
                    if own is not None:
                        found.append(own)
                pieces = raw_pieces(found, needed, bbox is not None, raw if entry.get('main') else None)
                if pieces is None:
                    raise ValueError(f'NISAR RRSD {i}: the pulses of bbox {bbox}, {clock(needed)}, lie in more than one '
                                     f'granule, which are not joined (take a bbox inside one): '
                                     + ', '.join(f'{g["raw"]} {clock((g["start"], g["stop"]))}' for g in found if g['held']))
                main = next(p['raw'] for p in pieces if p['main'])
                wider = raw_extended(needed, *raw_cuts(found, main, list(intervals)), aperture, limits)
                if wider != needed:
                    needed, extended = wider, True
                    pieces = raw_pieces(found, needed, bbox is not None, main)
                if main != raw:
                    if len(pieces) == 1:
                        print(f'NISAR RRSD {i}: the pulses of the {area}, {clock(needed)}, are taken from {main}, not {raw}')
                    # the same crop with the main piece as its granule; the other pieces stay with it
                    names = [p['raw'] for p in pieces if not p['main']]
                    others = [{k: entry[k] for k in ('raw', 'url', 'bytes', 'start', 'stop')}, *entry['others']]
                    chosen = next(o for o in others if o['raw'] == main)
                    queue.insert(0, (i, {**entry, **chosen, 'others': [o for o in others if o['raw'] in names], 'main': True}, kept))
                    continue
                lost = raw_missing(needed, (pieces[0]['start'], pieces[-1]['stop']))
            if len(pieces) > 1:
                print(f'NISAR RRSD {i}: the pulses of the {area}, {clock(needed)}, lie in {len(pieces)} granules of one '
                      f'recording, one file each: '
                      + ', '.join(f'{p["raw"]} {clock((p["start"], p["stop"]))}' for p in pieces))
                for f in windows:
                    apart = [p['raw'] for p in pieces if f not in p['joined']]
                    if apart:
                        print(f'WARNING: NISAR RRSD {i} frequency{f}: the recording of {raw} does not continue in '
                              f'{", ".join(apart)}: no echoes of frequency{f} are taken from there.')
            if lost:
                lacking = f'{raw} lacks' if len(pieces) < 2 else f'{", ".join(p["raw"] for p in pieces)} lack'
                print(f'WARNING: NISAR RRSD {i}: {lacking} {sum(b - a for a, b in lost):.1f} s of the '
                      f'{needed[1] - needed[0]:.1f} s of pulses of the {area} '
                      f'({", ".join(clock(part) for part in lost)}).')
            if any(w is None for w, _ in windows.values()):
                raise ValueError(f"Bbox {bbox} does not intersect scene")
            # the pulses of all frequencies, and the columns, rounded out to the chunks and clipped
            spans = [w[:2] for w, _ in windows.values()] + ([raw_pulses(utc[present[0]], *needed)] if extended else [])
            first_pulse = min(first for first, _ in spans) // rows * rows
            end_pulse = min(pulses, -(-max(end for _, end in spans) // rows) * rows)
            windows = {f: (first_pulse, end_pulse, w[2] // columns_chunk[f] * columns_chunk[f],
                           min(columns, -(-w[3] // columns_chunk[f]) * columns_chunk[f]))
                       for f, (w, columns) in windows.items()}
            if debug:
                print(f'NISAR RRSD {i}: {raw} windows (pulses and columns) {windows}')

            # f. each piece and polarization: its chunks, its metadata, its file; the files of a date list each other
            pieces = [cropped(p, needed) for p in pieces] if len(pieces) > 1 else []
            units = day.strftime('seconds since %Y-%m-%dT%H:%M:%S')
            lists = {}
            for pol in todo:
                # a polarization without a frequency that joins has the main piece only
                files = [{**p, 'joined': [f for f in p['joined'] if (pol, f) in cubes]} for p in pieces]
                files = [p for p in files if p['joined']]
                files = files if len(files) > 1 else []
                for number, p in enumerate(files, 1):
                    p['path'] = raw_path(basedir, rslc, pol, None if p['main'] else number)
                    p['file'] = os.path.basename(p['path'])
                    p['ranges'] = {f: p['ranges'][f] for f in p['joined']}
                lists[pol] = {p['raw']: (p, raw_list(files, number, units)) for number, p in enumerate(files, 1)}
            for pol in todo:
                pol_windows = {f: windows[f] for f in ('A', 'B') if f in cubes_of[pol] and f in windows}
                p, listed = lists[pol].get(raw, ({'path': raw_path(basedir, rslc, pol)}, {}))
                if not (skip_exist and store is None and listed and same_list(p['path'], listed)):
                    save(raw, h5, readers, trees, cubes, pol, pol_windows, {**moe, **listed}, p['path'])
            for own in pieces:
                wanted = [] if own['main'] else [pol for pol in todo if own['raw'] in lists[pol]]
                wanted = [pol for pol in wanted if not (skip_exist and store is None and same_list(
                    lists[pol][own['raw']][0]['path'], lists[pol][own['raw']][1]))]
                if not wanted:
                    continue
                other_readers = kept[own['raw']]
                with h5open(other_readers[0]) as other_h5:
                    other_cubes = {key: path for key, path in cubes.items() if key[0] in wanted and key[1] in own['joined']}
                    other_trees, _ = indexes(own['raw'], other_h5, other_readers[1], other_cubes)
                    for pol in wanted:
                        p, listed = lists[pol][own['raw']]
                        save(own['raw'], other_h5, other_readers, other_trees, other_cubes, pol,
                             {f: own['window'][f] for f in p['joined']}, {**moe, **listed}, p['path'])
        del remote, readers
        kept.clear()

    if written:
        return pd.DataFrame({'file': written})
    return None


# the polarizations of one frequency by the two-character code of a NISAR RSLC file name (four characters: frequency A, then B;
# ISCE3, nisar/products/granule_id.py)
_POLARIZATION_CODES = {'SH': ('HH',), 'SV': ('VV',), 'DH': ('HH', 'HV'), 'DV': ('VV', 'VH'), 'QP': ('HH', 'HV', 'VH', 'VV'),
                       'QD': ('HH', 'VV'), 'CL': ('LH', 'LV'), 'CR': ('RH', 'RV'), 'NA': ()}


def check_bands(path, rslc_id, pol, frequency, swaths):
    """
    Raise when an existing file of a NISAR frame lacks a requested frequency that the product has.

    One file holds the frequencies of the call that wrote it, and its name does not tell them. The frequencies of the file are
    its groups swaths/frequency{A,B}; those the product has in this polarization are told by the RSLC file name, so a frequency
    that the product lacks is not missed.

    Parameters
    ----------
    path : str
        The existing file of the polarization.
    rslc_id : str
        The RSLC fileID of the frame.
    pol : str
        The polarization of the file, such as 'HH'.
    frequency : str or list
        The requested frequencies: 'A', 'B' or ['A', 'B'].
    swaths : str
        The group of the frequencies: 'science/LSAR/RSLC/swaths' or 'science/LSAR/RRSD/swaths'.

    Returns
    -------
    list of str
        The frequencies of the file.

    Raises
    ------
    ValueError
        When the file lacks a requested frequency of the product: the file, its frequencies and the call that stores both.

    Examples
    --------
    >>> check_bands('data/113_079/NSR_113_079_20251212T011331_HH.h5',
    ...             'NISAR_L1_PR_RSLC_007_113_D_079_4005_DHDH_A_20251212T011331_20251212T011406_P05036_N_F_J_001',
    ...             'HH', 'A', 'science/LSAR/RSLC/swaths')
    """
    from .utils_files import h5open
    codes = rslc_id.split('_')[9]
    product = {'A': _POLARIZATION_CODES[codes[:2]], 'B': _POLARIZATION_CODES[codes[2:]]}
    with h5open(path) as h5:
        stored = [f for f in product if f'{swaths}/frequency{f}' in h5]
    if any(f in frequency and f not in stored and pol in product[f] for f in product):
        raise ValueError(f"{path} holds only frequency {' and '.join(stored)}: download it with frequency=['A', 'B'] and "
                         f"skip_exist=False")
    return stored


def raw_complete(basedir, rslc_id, pols, frequency):
    """Whether every file of a NISAR raw (RRSD) frame already exists, for skip_exist=True (as ASF._nisar_complete).

    The files are raw_path's (-RRSD before .h5), so the SLC files of the frame in the same base folder are not counted:
    raw and SLC files may share a base folder. A file that lists the pieces of its date (raw_list) is complete with all of them.

    Parameters
    ----------
    basedir : str
        The base folder of the raw files.
    rslc_id : str
        The RSLC fileID of the frame (its ID without '-RRSD'): the files are raw_path(basedir, rslc_id, pol).
    pols : list or None
        The requested polarizations. None: the polarizations the granule has, read from the first existing file of the
        frame (HH, HV, VH, VV in turn): T + R for each transmit group tx{T} of science/LSAR/RRSD/swaths/frequency{A,B} and
        each R of the attribute granulePolarizations of its listOfRxPolarizations.
    frequency : str or list
        The requested frequencies: 'A', 'B' or ['A', 'B']. An existing file without one that the granule has raises
        (check_bands), and so does a file without a piece of its list that holds a frequency not requested: the download
        writes it again with the requested ones only.

    Returns
    -------
    bool
        True when every file exists; False with pols=None and no file of the frame, or a file without that attribute (a
        WARNING names it). An empty file raises.

    Examples
    --------
    >>> raw_complete('raw', 'NISAR_L1_PR_RSLC_009_019_A_011_4005_DHDH_A_20251229T120541_20251229T120616_P05023_N_F_J_002', ['HH'],
    ...              'A')
    False
    """
    from .utils_files import h5open, exists

    linear = ['HH', 'HV', 'VH', 'VV']

    def present(names):
        """Whether the crop of each polarization of names is stored (raw_stored): every one is checked, so that an empty file, or
        one without a requested frequency (check_bands), raises, and so does a crop to be completed that holds another one.

        Examples
        --------
        >>> present(['HH', 'HV'])
        """
        found = [raw_stored(basedir, rslc_id, p) for p in names]
        for p, held in zip(names, found):
            path = raw_path(basedir, rslc_id, p)
            if exists(path):
                stored = check_bands(path, rslc_id, p, frequency, 'science/LSAR/RRSD/swaths')
                if not held and any(f not in frequency for f in stored):
                    raise ValueError(f"{path} holds frequency {' and '.join(stored)} and lacks a piece: download it with "
                                     f"frequency={stored}")
        return found

    if pols is None:
        first = next((p for p in linear if exists(raw_path(basedir, rslc_id, p))), None)
        if first is None:
            return False
        path = raw_path(basedir, rslc_id, first)
        listed = set()
        with h5open(path) as h5:
            for f in ('A', 'B'):
                group = f'science/LSAR/RRSD/swaths/frequency{f}'
                if group not in h5:
                    continue
                for tx in h5[group].keys():
                    key = f'{group}/{tx}/listOfRxPolarizations'
                    if not re.fullmatch(r'tx[A-Z]', tx) or key not in h5 or 'granulePolarizations' not in h5[key].attrs:
                        continue
                    for r in h5[key].attrs['granulePolarizations']:
                        listed.add(tx[2:] + (r.decode() if isinstance(r, bytes) else str(r)))
        if not listed:
            print(f'WARNING: {path} has no science/LSAR/RRSD/swaths/frequency*/tx*/listOfRxPolarizations attribute '
                  f'granulePolarizations, so the polarizations of the granule are unknown here: its metadata is downloaded '
                  f'to find them, and the files that exist are not downloaded again.')
            present(linear)
            return False
        pols = [p for p in linear if p in listed] + sorted(p for p in listed if p not in linear)
    return bool(pols) and all(present(pols))
