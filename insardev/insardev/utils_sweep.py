# ----------------------------------------------------------------------------
# insardev
#
# This file is part of the InSARdev project: https://github.com/AlexeyPechnikov/InSARdev
#
# Copyright (c) 2026, Alexey Pechnikov
#
# See the LICENSE file in the insardev directory for license terms.
# Professional use requires an active per-seat subscription at: https://pechnikov.dev/membership
# ----------------------------------------------------------------------------
"""The sweep reader: a window function over (date, y, x) inputs, computed chunk by chunk of the input's own grid. The MAIN dask
cluster reads or computes every input block; ONE process holds the blocks and runs the window function.

A window function needs, for a chunk, the chunk and a halo of its neighbours. Asking dask for the haloed window makes it read the
eight neighbours of every chunk again and hold them where it likes. Here the chunks are swept in order instead:

  - the sweep goes in lines along the long side of the chunk grid; a step makes one output chunk;
  - a step holds whole the CURRENT chunk and the NEXT chunk of the sweep (at a line's end the next is in the next line);
  - a chunk that arrives whole is cropped at once to the halo pieces its not yet processed neighbours need, and the pieces are
    kept until that neighbour is processed;
  - a future neighbour that is not the next chunk (a side chunk) gives ONE STRIP, cut on the cluster: the box around the pieces
    needed before it is read whole (its halo rows next to the current line, across its full width). Only the strip travels and
    its pieces are cut from it here; the chunk is read again, whole, in its turn;
  - inside a step the next chunk and the new strips are requested first; the 2 x 2 quarter tiles of the current chunk that need
    neither run meanwhile, the other tiles when both have arrived.

So an input chunk is read 2 - 1/L times (L lines), and two chunks, the pieces, one output and one tile window are in memory.
The first step of a sweep compares that memory, estimated from the layout, with its worker's own Dask limits (_sweep_check).

The reads: a step asks the cluster for its blocks through the worker's own client, one request per date block (the block, or
the strip's box of it). The requests of one date block (the same date of every array) are one submission, pinned to one
worker, the workers in turn: the tasks of a date run where their inputs are, the persisted keys of the input among them. The
step secedes first, so it holds no thread slot of its worker while it waits. At most `bound` blocks are in flight (requested
and not yet released; the cluster's threads), on the scheduler too: a submission follows the releases made before it. They
are gathered as they complete, straight from the worker that holds them, and each is released at once. A step that is not a
task of a distributed worker computes the same requests one after another on dask's synchronous scheduler, with one WARNING
per sweep.

The steps are a chain of tasks: each takes the state of the one before, so one runs at a time and all follow the first one's
worker. The state is a cache: a step reads whatever the state does not hold, and the state's pickle is empty, so nothing of it
ever leaves its process.

THE TILE READER (`_TileSource`, `_tile_read`, `_tile_window`, `_tile_close`) is the second reader, for a pass whose caller
drives the steps itself: a step asks the cluster for its chunk ONCE, whole (the same read primitive, `_SweepFetch`), and with
chunk (i, j) in hand it computes the pixels whose windows became complete with it, the chunk's box moved back by the pass's
reach (the pixels a window extends beyond its tile),

    rows [F_y[i], F_y[i + 1]) x columns [F_x[j], F_x[j + 1]),
    F[0] = 0,  F[i + 1] = the last lattice line at or before edge[i + 1] - reach  (the burst's end for the last chunk),

so their windows lie inside chunk (i, j) and the chunks before it in both axes: nothing ahead of the sweep is ever read. The
regions of all steps tile the burst. From the chunk the step cuts the pieces the LATER steps' windows touch and keeps them in
the sweep's state; the chunk is freed in its own step. A region is cut into sub tiles on the lattice by a byte bound
(`_tile_limit`), so the working set follows the tile and not the chunk. A step in another process reads the boxes it lacks
again (one box of each chunk behind); the values never depend on the state.
"""
import logging

import numpy as np

# one DEBUG record per step (a dict as the record's args), for measurements; nothing without a handler at DEBUG
_log = logging.getLogger(__name__)
# the sweeps (tokens) that named their fallback in this process: one WARNING per sweep
_warned = set()


class _SweepState:
    """What a step hands to the next one, by reference inside one process: the chunks held whole and the halo pieces.

    whole  {chunk: [[date block, ...] per array]}: the next chunk of the sweep, as the block objects the read returned.
    pieces {(chunk, user): (box, [[crop, ...] per array])}: the part of `chunk` inside the haloed window of `user`.
    Pickled, it is empty: a step in another process, or after a spill, reads again instead of moving gigabytes.
    """
    __slots__ = ('token', 'whole', 'pieces')

    def __init__(self, token=None, whole=None, pieces=None):
        self.token = token
        self.whole = {} if whole is None else whole
        self.pieces = {} if pieces is None else pieces

    def __reduce__(self):
        return (_SweepState, ())

    def nbytes(self):
        """The bytes of the blocks and pieces held."""
        n = sum(b.nbytes for per in self.whole.values() for blocks in per for b in blocks)
        return n + sum(b.nbytes for _, per in self.pieces.values() for blocks in per for b in blocks)

    def __sizeof__(self):
        # the real size, so the scheduler knows what the key holds
        return object.__sizeof__(self) + self.nbytes()


class _SweepSource:
    """One burst's input and sweep plan, an ordinary argument of the steps (dask sees no collection in it, so the input's
    blocks are no tasks of the output's graph).

    arrays  the dask arrays (date, y, x) on one (y, x) chunk grid, as they are chunked.
    ey, ex  the chunk edges; halo (hy, hx); along 'x' (lines are rows of chunks) or 'y'.
    threads the kernel's threads; kw the caller's arguments for its kernel; token names the sweep; name the caller's function.
    bound   the input blocks in flight on the cluster, None for the cluster's threads (a number is for tests).
    debug   the first step prints its memory estimate (_sweep_check).
    """
    __slots__ = ('arrays', 'ey', 'ex', 'halo', 'along', 'threads', 'kw', 'token', 'name', 'bound', 'debug')

    def __init__(self, arrays, halo, along, threads, kw, token, name='sweep', bound=None, debug=False):
        self.arrays = list(arrays)
        chunks = self.arrays[0].chunks
        self.ey = (0,) + tuple(int(v) for v in np.cumsum(chunks[1]))
        self.ex = (0,) + tuple(int(v) for v in np.cumsum(chunks[2]))
        self.halo = (int(halo[0]), int(halo[1]))
        self.along = along
        self.threads = max(1, int(threads))
        self.kw = kw
        self.token = token
        self.name = name
        self.bound = bound
        self.debug = debug

    @property
    def grid(self):
        """(R, K): the chunks in y and in x."""
        return len(self.ey) - 1, len(self.ex) - 1

    def pos(self, c):
        """The position of chunk c = (i, j) in the sweep."""
        R, K = self.grid
        return c[0] * K + c[1] if self.along == 'x' else c[1] * R + c[0]

    def chunk(self, t):
        """The chunk (i, j) at position t."""
        R, K = self.grid
        return (t // K, t % K) if self.along == 'x' else (t % R, t // R)

    def box(self, c):
        """(y0, y1, x0, x1) of chunk c in the burst."""
        return self.ey[c[0]], self.ey[c[0] + 1], self.ex[c[1]], self.ex[c[1] + 1]

    def window(self, c):
        """The haloed window of chunk c, clipped to the burst."""
        y0, y1, x0, x1 = self.box(c)
        return max(y0 - self.halo[0], 0), min(y1 + self.halo[0], self.ey[-1]), max(x0 - self.halo[1], 0), min(x1 + self.halo[1], self.ex[-1])

    def near(self, c):
        """The chunks other than c that the haloed window of c touches, in sweep order: its neighbours (8 at most when the
        chunks are wider than the halo). The relation is symmetric: they also are the chunks whose windows touch c."""
        from bisect import bisect_right
        y0, y1, x0, x1 = self.window(c)
        i0, i1 = bisect_right(self.ey, y0) - 1, bisect_right(self.ey, y1 - 1) - 1
        j0, j1 = bisect_right(self.ex, x0) - 1, bisect_right(self.ex, x1 - 1) - 1
        found = [(i, j) for i in range(i0, i1 + 1) for j in range(j0, j1 + 1)
                 if (i, j) != c and self.ey[i + 1] > self.ey[i] and self.ex[j + 1] > self.ex[j]]
        return sorted(found, key=self.pos)

    def overlap(self, s, u):
        """The part of chunk s inside the haloed window of chunk u: (y0, y1, x0, x1) in the burst."""
        sy0, sy1, sx0, sx1 = self.box(s)
        wy0, wy1, wx0, wx1 = self.window(u)
        return max(sy0, wy0), min(sy1, wy1), max(sx0, wx0), min(sx1, wx1)


def _sweep_keep(source, gate=None):
    """The source, having waited for the gate (the last state of the burst before): bursts are swept one after another."""
    return source


def _sweep_order(R, K, along=None):
    """The sweep over an R x K chunk grid: ('x' or 'y', [(i, j), ...]). Lines along the long side of the grid (x when
    K >= R), raster: reads per chunk are 2 - 1/L with L lines, so the fewest lines win."""
    if along is None:
        along = 'x' if K >= R else 'y'
    if along not in ('x', 'y'):
        raise ValueError(f"along is 'x', 'y' or None, got {along!r}")
    if along == 'x':
        return along, [(i, j) for i in range(R) for j in range(K)]
    return along, [(i, j) for j in range(K) for i in range(R)]


def _sweep_burst(arrays, halo, threads, kw, gate=None, along=None, name='sweep', bound=None, debug=False):
    """The sweep of one burst, lazy: (source, order, token).

    source  a Delayed of the burst's _SweepSource, after `gate` (the last state of the burst before, or None);
    order   the chunks (i, j) in sweep order: the caller makes one step task per chunk, each taking the state of the one
            before (see _sweep_step), and names them with `token`.
    Nothing is computed, and the input's graph is not read: the steps hand its blocks to the cluster as they are.
    """
    import dask
    from dask.base import tokenize
    arrays = list(arrays)
    grid = arrays[0].chunks[1:]
    if any(a.ndim != 3 or a.chunks[1:] != grid for a in arrays):
        raise ValueError('the arrays of one sweep are (date, y, x) on the same (y, x) chunks')
    along, order = _sweep_order(len(grid[0]), len(grid[1]), along)
    token = tokenize([a.name for a in arrays], [a.chunks for a in arrays], halo, along, int(threads), kw, name, bound, debug)
    source = dask.delayed(_sweep_keep)(_SweepSource(arrays, halo, along, threads, kw, token, name, bound, debug), gate,
                                       dask_key_name=f'{name}_source-{token}')
    return source, order, token


def _sweep_tiles(box):
    """The 2 x 2 quarter tiles of a chunk's box (y0, y1, x0, x1): each axis in two halves (one on an axis below 2 pixels)."""
    y0, y1, x0, x1 = box
    ys = [(y0, y0 + (y1 - y0) // 2), (y0 + (y1 - y0) // 2, y1)] if y1 - y0 >= 2 else [(y0, y1)]
    xs = [(x0, x0 + (x1 - x0) // 2), (x0 + (x1 - x0) // 2, x1)] if x1 - x0 >= 2 else [(x0, x1)]
    return [(a, b, c, d) for a, b in ys for c, d in xs]


def _sweep_crop(blocks, box, part):
    """Copies of `part` (y0, y1, x0, x1 in the burst) of one chunk's blocks ([[date block, ...] per array], chunk at `box`)."""
    ya, yb, xa, xb = part[0] - box[0], part[1] - box[0], part[2] - box[2], part[3] - box[2]
    return [[np.array(b[:, ya:yb, xa:xb]) for b in per] for per in blocks]


def _sweep_memory(source, dtype, tables=(0, 0)):
    """The bytes a step of the sweep holds in its process, from the layout alone (the largest chunk of the grid): {term: bytes}.

    chunks   the current and the next input chunk, whole: all dates of every array;
    pieces   the halo pieces kept for the chunks not yet processed: a line of strips and the side columns;
    out      the output chunk (`dtype`), and the one of the step before, which dask holds until its consumer ran;
    windows  the windows of one quarter tile, one per array;
    tables   the kernel's own: `tables` gives its bytes per tile pixel and per window pixel;
    need     their sum: the live bytes (measured within 1 % on stored and computed stacks, while the output chunk of the
             step before waits for its consumer). The process holds more -- freed blocks its allocator keeps, a consumer
             beside the step -- which no layout tells.
    """
    dates = source.arrays[0].shape[0]
    item = sum(a.dtype.itemsize for a in source.arrays)
    cy = max(b - a for a, b in zip(source.ey, source.ey[1:]))
    cx = max(b - a for a, b in zip(source.ex, source.ex[1:]))
    (hy, hx), (R, K) = source.halo, source.grid
    if source.along == 'y':
        cy, cx, hy, hx, K = cx, cy, hx, hy, R
    ty, tx = -(-cy // 2), -(-cx // 2)
    window = (ty + 2 * hy) * (tx + 2 * hx)
    memory = {'chunks': 2 * dates * cy * cx * item,
              'pieces': dates * item * ((K + 4) * hy * (cx + 2 * hx) + 3 * hx * cy),
              'out': 2 * dates * cy * cx * np.dtype(dtype).itemsize,
              'windows': dates * window * item,
              'tables': tables[0] * ty * tx + tables[1] * window}
    memory['need'] = sum(memory.values())
    return memory


def _sweep_bytes(n, up=False):
    """n bytes as text in the units of a Dask memory limit ('8GB'): two decimals of GB, MB or kB; rounded up for a limit to set."""
    import math
    unit, size = next(((u, s) for u, s in (('GB', 1e9), ('MB', 1e6)) if n >= s), ('kB', 1e3))
    return f'{math.ceil(n / size * 100) / 100 if up else n / size:.2f} {unit}'


def _sweep_check(source, memory, worker):
    """The memory check of a sweep's first step: the estimate (_sweep_memory) against the limits of the step's own Dask worker,
    with no factor of ours. Above distributed.worker.memory.pause x the worker's memory limit the worker would start no
    task while the step holds its chunks: ValueError, before anything is asked for. Above distributed.worker.memory.target x
    the limit dask moves what the worker holds to disk: a WARNING. A fraction set to False is no check, and so is no limit
    (a step outside a distributed worker has none). With the source's `debug` the estimate is printed always."""
    need = memory['need']
    cy = max(b - a for a, b in zip(source.ey, source.ey[1:]))
    cx = max(b - a for a, b in zip(source.ex, source.ex[1:]))
    manager = worker.memory_manager if worker is not None else None
    limit = manager.memory_limit if manager is not None else None
    fractions = {} if manager is None else {'pause': manager.memory_pause_fraction, 'target': manager.memory_target_fraction}
    what = (f'{source.name}(): one Dask worker holds about {_sweep_bytes(need)} for chunks of {cy} x {cx} pixels and '
            f'{source.arrays[0].shape[0]} dates')
    if source.debug:
        print(f"{what}: 2 input chunks {_sweep_bytes(memory['chunks'])}, halo pieces {_sweep_bytes(memory['pieces'])}, 2 output "
              f"chunks {_sweep_bytes(memory['out'])}, tile windows {_sweep_bytes(memory['windows'])}, kernel tables "
              f"{_sweep_bytes(memory['tables'])}; worker memory limit {_sweep_bytes(limit) if limit else None}, target "
              f"{fractions.get('target')}, pause {fractions.get('pause')}.", flush=True)
    for key, fraction in fractions.items():
        if limit and fraction and need > fraction * limit:
            text = (f'{what}, above distributed.worker.memory.{key} {fraction} x its memory limit {_sweep_bytes(limit)}. Use chunks '
                    f'of about {int(fraction * limit * cy * cx / need)} pixels, a memory limit of {_sweep_bytes(need / fraction, up=True)}, '
                    f'or set distributed.worker.memory.{key} to False.')
            if key == 'pause':
                raise ValueError('ERROR: ' + text)
            print('WARNING: ' + text, flush=True)


def _sweep_client():
    """(client, worker) of a step that runs as a task of a distributed worker: the worker's own client. (None, None) for a
    step anywhere else, also in a process that has a client of its own."""
    try:
        from distributed import get_client, get_worker
        worker = get_worker()
    except (ImportError, ValueError):
        return None, None
    return get_client(), worker


class _SweepJob:
    """One read of chunk s at step t: whole (the blocks are kept), or ONE box of it cut on the cluster (a side chunk's strip).

    users   [(u, box)]: the neighbours u of s that get their piece (s, u) from this read, cut here from each block as it
            arrives: those not processed before step t that have none yet. A side chunk still ahead in the sweep gives only
            the pieces of the neighbours processed before it is read whole (as the next chunk, one step before its own):
            that read gives the others.
    part    None for a whole read; else (y0, y1, x0, x1) in the burst, the box around the users' pieces: all that is asked for.
    blocks  [[date block, ...] per array] of a whole read, as the objects that arrived; crops {u: the same of the pieces}.
    asked   {(a, d): the lazy request}, made at the first request (see lazy).
    """
    __slots__ = ('s', 'arrays', 'box', 'users', 'part', 'blocks', 'crops', 'asked')

    def __init__(self, source, s, t, keep, pieces):
        turn = source.pos(s)
        self.s = s
        self.arrays = source.arrays
        self.box = source.box(s)
        self.users = [(u, source.overlap(s, u)) for u in source.near(s)
                      if source.pos(u) >= t and (s, u) not in pieces and (keep or turn < t or source.pos(u) < turn - 1)]
        if keep:
            self.part = None
        else:
            boxes = [b for _, b in self.users]
            self.part = (min(b[0] for b in boxes), max(b[1] for b in boxes), min(b[2] for b in boxes), max(b[3] for b in boxes))
        self.blocks = [[None] * a.numblocks[0] for a in self.arrays] if keep else None
        self.crops = {u: [[None] * a.numblocks[0] for a in self.arrays] for u, _ in self.users}
        self.asked = None

    def requests(self):
        """[(a, d)]: every date block d of every array a."""
        return [(a, d) for d in range(self.arrays[0].numblocks[0]) for a in range(len(self.arrays))]

    def lazy(self, a, d):
        """Date block d of array a of the chunk, or its part, lazy: one key for the cluster. The requests of the job are
        optimized together, once, at the first call (dask.optimize): each then carries the tasks of this chunk only. As it
        is, a request carries the input's whole graph, and every submission pickles it and has the scheduler unpack it
        (measured on a stored stack of 91 dates x 64 chunks: 0.96 MB and 59 ms per submission, against 0.25 s once per
        chunk read)."""
        if self.asked is None:
            import dask
            y0, y1, x0, x1 = self.part or self.box
            cut = (slice(None), slice(y0 - self.box[0], y1 - self.box[0]), slice(x0 - self.box[2], x1 - self.box[2]))
            keys = self.requests()
            blocks = [self.arrays[i].blocks[j, self.s[0], self.s[1]] for i, j in keys]
            self.asked = dict(zip(keys, dask.optimize(*(blocks if self.part is None else [b[cut] for b in blocks]))))
        return self.asked[a, d]

    def sink(self, a, d, block):
        """Take block (a, d) as it arrives: the users' pieces as copies; a whole block is kept as it is, a part is dropped."""
        org = self.box if self.part is None else self.part
        for u, b in self.users:
            self.crops[u][a][d] = np.array(block[:, b[0] - org[0]:b[1] - org[0], b[2] - org[2]:b[3] - org[2]])
        if self.part is None:
            self.blocks[a][d] = block


class _SweepFetch:
    """The block requests of some jobs, in order. Through the cluster: at most `bound` blocks in flight (requested and not yet
    released), gathered as they complete, each future released at once. The requests of ONE DATE BLOCK of a job (that date
    block of every array) are one graph submission, pinned to ONE worker; the workers take the date blocks in turn, each
    within its share of the bound (its threads' part). Left to the scheduler, the inputs of a block are computed on whatever
    workers are free and moved to the one that combines them (measured on a computed input: nine tenths of the bytes that
    moved between the workers). A submission follows one round of the client's loop (settle), so the scheduler too holds
    at most `bound` requested keys. Without a client: one block after another on dask's synchronous scheduler, in this
    thread. start() sends the first request, finish() the others and runs to the end; `rec` counts."""
    __slots__ = ('todo', 'client', 'worker', 'bound', 'flying', 'done', 'rec', 'share', 'load')

    def __init__(self, jobs, client, worker, bound, rec):
        # the date blocks of the jobs in order, each with the requests of its arrays: [[(job, a, d), ...], ...], last first
        self.todo = []
        for job in jobs:
            dates = {}
            for a, d in job.requests():
                dates.setdefault(d, []).append((job, a, d))
            self.todo.extend(dates.values())
        self.todo.reverse()
        self.client = client
        self.worker = worker
        self.bound = max(1, int(bound))
        self.flying = {}
        self.done = None
        self.rec = rec
        self.share = self.load = None

    def settle(self):
        """Wait for one round of the client's loop. A release reaches the scheduler two callbacks of that loop after the
        call, a submission one: sent right after a release, a request is there first, and for a moment the scheduler holds
        more requested keys than `bound`. After the round the releases made so far are queued ahead of the next submission."""
        import threading
        ran = threading.Event()
        self.client.loop.add_callback(ran.set)
        ran.wait()

    def refill(self, most=None):
        """Request more date blocks, each in ONE graph submission pinned to one worker, while a worker has room for the next
        one within its share of the bound (a worker that holds nothing takes one of any size) and the bound has; `most`
        stops after that many submissions."""
        import time
        import dask
        for address in self.load:
            while self.todo:
                n = len(self.todo[-1])
                if self.flying and len(self.flying) + n > self.bound:
                    return
                if self.load[address] and self.load[address] + n > self.share[address]:
                    break
                batch = self.todo.pop()
                t0 = time.perf_counter()
                # the tasks of this date block only (the requests of a job share the job's graph), after the releases
                requests = dask.optimize(*[job.lazy(a, d) for job, a, d in batch])
                self.settle()
                futures = self.client.compute(list(requests), workers=[address], allow_other_workers=True)
                self.rec['submit_s'] += time.perf_counter() - t0
                self.rec['submits'] += 1
                self.load[address] += n
                self.flying.update(zip(futures, [item + (address,) for item in batch]))
                self.rec['flying_max'] = max(self.rec['flying_max'], len(self.flying))
                self.done.update(futures)
                if most is not None:
                    most -= 1
                    if most < 1:
                        return

    def release(self):
        """Release every block still in flight: an error or an interrupt leaves nothing requested."""
        for future in self.flying:
            future.release()
        self.flying.clear()

    def take(self, job, a, d, block, local=False):
        """Count block (a, d) of a job and hand it to the job."""
        rec = self.rec
        rec['blocks'] += 1
        rec['bytes_whole' if job.part is None else 'bytes_part'] += block.nbytes
        if local:
            rec['bytes_local'] += block.nbytes
        job.sink(a, d, block)

    def start(self):
        """Send the first request, one date block: the caller's kernel starts as soon as it has left, and finish() sends the
        others (nothing without a client: finish() computes)."""
        if self.client is None or not self.todo:
            return
        from distributed import as_completed
        self.done = as_completed(loop=self.client.loop)
        threads = self.client.nthreads()
        total = sum(threads.values())
        self.share = {address: self.bound * n / total for address, n in threads.items()}
        self.load = dict.fromkeys(threads, 0)
        self.refill(1)

    def finish(self):
        """Run to the end: every block of every job is with its job when this returns."""
        import time
        if self.client is None:
            import dask
            while self.todo:
                for job, a, d in self.todo.pop():
                    self.take(job, a, d, dask.compute(job.lazy(a, d), scheduler='synchronous')[0])
            return
        try:
            if self.flying:
                self.refill()
            while self.flying:
                done = self.done.next_batch(block=True)
                # a block this worker computed is taken by reference, the others come from the workers that hold them
                local = [future.key in self.worker.data for future in done]
                t0 = time.perf_counter()
                blocks = self.client.gather(done)
                self.rec['gather_s'] += time.perf_counter() - t0
                for future, block, here in zip(done, blocks, local):
                    job, a, d, address = self.flying.pop(future)
                    future.release()
                    self.load[address] -= 1
                    self.take(job, a, d, block, here)
                done = blocks = block = None
                self.refill()
        finally:
            self.release()


def _sweep_touch(source, c, tile):
    """The neighbours of chunk c that the haloed window of `tile` (y0, y1, x0, x1 in the burst) touches."""
    hy, hx = source.halo
    w = max(tile[0] - hy, 0), min(tile[1] + hy, source.ey[-1]), max(tile[2] - hx, 0), min(tile[3] + hx, source.ex[-1])
    found = []
    for s in source.near(c):
        b = source.box(s)
        if max(b[0], w[0]) < min(b[1], w[1]) and max(b[2], w[2]) < min(b[3], w[3]):
            found.append(s)
    return found


def _sweep_window(source, c, tile, blocks, pieces, buffers):
    """The windows of one tile of chunk c, one (dates, tile + halo) array per input array: the tile's part of the chunk's own
    blocks, of the pieces (neighbour, c) of the neighbours the window touches (the others may not have arrived), and outside
    the burst the edge replicated (the rows first over the interior columns, then the columns over all rows: numpy's edge
    padding). The windows lie on the step's `buffers` (one flat array per input array, as large as its largest window): a
    step fills them tile after tile and allocates no window per tile."""
    hy, hx = source.halo
    ny, nx = source.ey[-1], source.ex[-1]
    wy0, wy1, wx0, wx1 = tile[0] - hy, tile[1] + hy, tile[2] - hx, tile[3] + hx
    iy0, iy1, ix0, ix1 = max(wy0, 0), min(wy1, ny), max(wx0, 0), min(wx1, nx)
    parts = [(source.box(c), blocks)] + [pieces[s, c] for s in _sweep_touch(source, c, tile)]
    wins = []
    for a, arr in enumerate(source.arrays):
        win = np.ndarray((arr.shape[0], wy1 - wy0, wx1 - wx0), dtype=arr.dtype, buffer=buffers[a])
        for box, data in parts:
            ya, yb, xa, xb = max(box[0], iy0), min(box[1], iy1), max(box[2], ix0), min(box[3], ix1)
            if ya >= yb or xa >= xb:
                continue
            d0 = 0
            for b in data[a]:
                win[d0:d0 + b.shape[0], ya - wy0:yb - wy0, xa - wx0:xb - wx0] = b[:, ya - box[0]:yb - box[0], xa - box[2]:xb - box[2]]
                d0 += b.shape[0]
        py0, py1, px0, px1 = iy0 - wy0, wy1 - iy1, ix0 - wx0, wx1 - ix1
        H, W = win.shape[1:]
        if py0:
            win[:, :py0, px0:W - px1] = win[:, py0:py0 + 1, px0:W - px1]
        if py1:
            win[:, H - py1:, px0:W - px1] = win[:, H - py1 - 1:H - py1, px0:W - px1]
        if px0:
            win[:, :, :px0] = win[:, :, px0:px0 + 1]
        if px1:
            win[:, :, W - px1:] = win[:, :, W - px1 - 1:W - px1]
        wins.append(win)
    return wins


def _sweep_step(source, t, state, kernel, dtype, tables=(0, 0)):
    """Step t of a burst's sweep: (the output chunk at position t, the state for step t + 1).

    kernel(*windows, out, ty0, tx0): the caller's window function on one tile's windows (one per input array, the tile with
    the halo on every side); it writes the tile's (dates, tile y, tile x) values into `out`, the whole output chunk
    (`dtype`, C-contiguous), at the tile's offset (ty0, tx0) in the chunk (int64).
    `tables`: the bytes the kernel holds beside them per tile pixel and per window pixel (_sweep_memory). `state` is the
    state the step before returned (None, another sweep's or an empty one: everything is asked for again).

    The first step (t = 0) checks the sweep's memory against its worker's limits before anything else (_sweep_check).

    The blocks come from the cluster (_SweepFetch). First what every tile needs and the state does not hold, waited for: the
    current chunk, the boxes of the neighbours behind. Then, ahead of the sweep: the next chunk whole and the strip of every
    side chunk without a piece yet; while they arrive, a thread of the step runs the kernel on the tiles whose windows touch
    none of them, and the other tiles follow when all have arrived. The tile order changes no value: a tile's output depends
    on its own window only. The state is a cache, so the values never depend on it; the incoming state is emptied at the end:
    the processed chunk is free when the step returns.
    """
    import time
    from concurrent.futures import ThreadPoolExecutor
    t0 = time.perf_counter()
    client, worker = _sweep_client()
    if t == 0:
        _sweep_check(source, _sweep_memory(source, dtype, tables), worker)
    if worker is not None:
        # the step holds no thread slot of its worker while it waits for the cluster; it ends seceded (no rejoin)
        from distributed import secede
        secede()
    elif source.token not in _warned:
        _warned.add(source.token)
        print(f"WARNING: {source.name}(): the compute does not run on a Dask distributed cluster: the input blocks are computed "
              f"one after another on dask's synchronous scheduler in this process.", flush=True)
    bound = source.bound
    if bound is None:
        bound = sum(client.nthreads().values()) if client is not None else 1
    c = source.chunk(t)
    box = source.box(c)
    if box[1] == box[0] or box[3] == box[2]:
        # before any job is built: a job for a neighbour of an empty chunk has no piece to cut
        raise ValueError(f'the sweep met an empty chunk {c}')
    R, K = source.grid
    nxt = source.chunk(t + 1) if t + 1 < R * K else None
    mine = isinstance(state, _SweepState) and state.token == source.token
    whole = dict(state.whole) if mine else {}
    pieces = dict(state.pieces) if mine else {}
    near = source.near(c)
    rec = {'sweep': source.token, 'step': t, 'chunk': c, 'next': nxt, 'carried': c in whole, 'cluster': client is not None,
           'bound': bound, 'submits': 0, 'submit_s': 0.0, 'gather_s': 0.0, 'blocks': 0, 'bytes_whole': 0, 'bytes_part': 0,
           'bytes_local': 0, 'flying_max': 0, 'jobs': [], 't_first_request': None}

    def merge(jobs):
        for job in jobs:
            if job.part is None:
                whole[job.s] = job.blocks
            for u, b in job.users:
                pieces[job.s, u] = (b, job.crops[u])
            rec['jobs'].append({'chunk': job.s, 'mode': 'whole' if job.part is None else 'part', 'box': job.part or job.box,
                                'users': [u for u, _ in job.users]})

    # behind: what every tile needs and is missing -- the current chunk (the first step of a burst, a lost state) and the
    # boxes of the neighbours behind (a lost state)
    behind = [_SweepJob(source, c, t, True, pieces)] if c not in whole else []
    behind += [_SweepJob(source, s, t, False, pieces) for s in near if source.pos(s) < t and (s, c) not in pieces]
    if behind:
        fetch = _SweepFetch(behind, client, worker, bound, rec)
        fetch.start()
        fetch.finish()
        merge(behind)
    for s in near:
        if (s, c) not in pieces and s in whole:
            # a chunk held whole whose piece a lost state did not carry: cut from the held blocks, no read
            part = source.overlap(s, c)
            pieces[s, c] = (part, _sweep_crop(whole[s], source.box(s), part))
    rec['behind_s'] = round(time.perf_counter() - t0, 4)
    # ahead: the next chunk whole, and the strip of every side chunk that has no piece for the current chunk yet
    ahead = [_SweepJob(source, nxt, t, True, pieces)] if nxt is not None and nxt not in whole else []
    ahead += [_SweepJob(source, s, t, False, pieces) for s in near if s != nxt and (s, c) not in pieces]
    late = {job.s for job in ahead}
    tiles = [tile for tile in _sweep_tiles(box) if tile[1] > tile[0] and tile[3] > tile[2]]
    ready = [tile for tile in tiles if not late.intersection(_sweep_touch(source, c, tile))]
    rest = [tile for tile in tiles if tile not in ready]
    # ONE window buffer per input array for the whole step, and the output chunk before the first tile: a tile's windows are
    # laid on the buffers and the kernel writes its part of the chunk, so no window and no tile output is allocated per tile
    hy, hx = source.halo
    largest = max((tile[1] - tile[0] + 2 * hy) * (tile[3] - tile[2] + 2 * hx) for tile in tiles)
    buffers = [np.empty(arr.shape[0] * largest, dtype=arr.dtype) for arr in source.arrays]
    out = np.empty((source.arrays[0].shape[0], box[1] - box[0], box[3] - box[2]), dtype=dtype)

    def run(some, mark):
        for tile in some:
            kernel(*_sweep_window(source, c, tile, whole[c], pieces, buffers), out, np.int64(tile[0] - box[0]),
                   np.int64(tile[2] - box[2]))
        rec[mark] = time.monotonic_ns()

    fetch = _SweepFetch(ahead, client, worker, bound, rec)
    fetch.start()
    if fetch.flying:
        rec['t_first_request'] = time.monotonic_ns()
    rec['t_kernel_start'] = time.monotonic_ns()
    with ThreadPoolExecutor(1, thread_name_prefix='sweep-kernel') as pool:
        # the sinks fill the jobs only: the kernel's thread never sees `whole` or `pieces` change
        early = pool.submit(run, ready, 't_ready_end')
        fetch.finish()
        rec['t_fetch_end'] = time.monotonic_ns()
        early.result()
    merge(ahead)
    run(rest, 't_kernel_end')
    new = _SweepState(source.token, {nxt: whole[nxt]} if nxt is not None else {},
                      {k: v for k, v in pieces.items() if source.pos(k[1]) > t})
    if _log.isEnabledFor(logging.DEBUG):
        rec.update({'tiles_ready': len(ready), 'tiles_rest': len(rest), 'whole_held': len(whole),
                    'whole_bytes': sum(b.nbytes for per in whole.values() for bl in per for b in bl),
                    'pieces': len(pieces), 'pieces_bytes': sum(b.nbytes for _, per in pieces.values() for bl in per for b in bl),
                    'out_bytes': out.nbytes, 'submit_s': round(rec['submit_s'], 4), 'gather_s': round(rec['gather_s'], 4),
                    'step_s': round(time.perf_counter() - t0, 4)})
        _log.debug('sweep step %s', rec)
    if mine:
        state.whole.clear()
        state.pieces.clear()
    return out, new


# ----------------------------------------------------------------------------
# The tile reader: a pass over a burst that reads every input chunk ONCE (see the module docstring)
# ----------------------------------------------------------------------------

def _to_run(keys, own, dask_scheduler=None):
    """On the scheduler (`Client.run_on_scheduler`): is one of the tasks `keys` still to run? A key the scheduler does not know is not part of any compute, or its result was used and released. None when the task `own`, the one that
    asks, is no longer wanted: its compute failed or was cancelled, which releases all its tasks, `keys` too.

    >>> from types import SimpleNamespace as N
    >>> tasks = {'me': N(state='processing'), 'b': N(state='waiting')}
    >>> _to_run(('a', 'b'), 'me', N(tasks=tasks)), _to_run(('a',), 'me', N(tasks=tasks)), _to_run(('a', 'b'), 'me', N(tasks={}))
    (True, False, None)
    """
    tasks = dask_scheduler.tasks
    if own not in tasks or tasks[own].state != 'processing':
        return None
    return any(k in tasks and tasks[k].state in ('waiting', 'queued', 'no-worker', 'processing') for k in keys)


def _wait_for(client, keys, own):
    """Wait until none of the tasks `keys` is still to run on the cluster (`_to_run`), asking after a tenth of the time waited so far, every 0.1 to 2 s. A running task cannot be stopped from outside, so when the task `own`, which
    waits here, is no longer wanted it leaves with dask's `Reschedule`: dask drops it, or runs it again if a later compute asked for the same key meanwhile."""
    import time
    from distributed import Reschedule
    t0 = time.monotonic()
    while (more := client.run_on_scheduler(_to_run, keys, own)):
        time.sleep(min(2.0, max(0.1, (time.monotonic() - t0) / 10)))
    if more is None:
        raise Reschedule()


def _tile_limit(threads, budget_mb):
    """The byte bound of one tile window: `threads` x the dask chunk size (`budget_mb`, MiB: the unit the callers' batches are
    sized by).

    >>> _tile_limit(16, 128)
    2147483648
    """
    return int(max(1, int(threads)) * float(budget_mb) * 2 ** 20)


def _tile_cuts(a, b, parts, lat, off):
    """The edges of [a, b) cut into `parts` equal parts, each inner edge moved back to a lattice line (scene row r with
    (off + r) % lat == 0); an edge that meets its neighbour is dropped.

    >>> _tile_cuts(0, 100, 2, 12, 0), _tile_cuts(5, 30, 4, 12, 7)
    ([0, 48, 100], [5, 17, 30])
    """
    out = [a]
    for k in range(1, parts):
        v = a + (b - a) * k // parts
        v = ((off + v) // lat) * lat - off
        if out[-1] < v < b:
            out.append(v)
    return out + [b]


def _tile_split(region, reach, lattice, offset, shape, pixel, limit):
    """The sub tiles [(y0, y1, x0, x1)] of a step's `region`: the FEWEST tiles (equal cuts per axis, on the lattice; among equal
    counts the smaller largest window) whose windows (the tile with `reach` on every side, clipped to the burst of `shape`
    (ny, nx)) hold at most `limit` bytes at `pixel` bytes a pixel. A tile is no smaller than the reach and a lattice cell along an
    axis; where that allows no cut fine enough, the finest cut.

    >>> _tile_split((0, 100, 0, 400), (10, 40), (3, 12), (0, 0), (100, 400), 8, 10 ** 9)
    [(0, 100, 0, 400)]
    >>> _tile_split((0, 100, 0, 400), (10, 40), (3, 12), (0, 0), (100, 400), 8, 200000)
    [(0, 100, 0, 192), (0, 100, 192, 400)]
    """
    y0, y1, x0, x1 = region
    (ry, rx), (ly, lx), (oy, ox), (ny, nx) = reach, lattice, offset, shape
    # a tile is no smaller than the reach (and a lattice cell) along an axis: a window is at most three tiles long
    my, mx = max(1, (y1 - y0) // max(ry, ly)), max(1, (x1 - x0) // max(rx, lx))
    ys, xs = {}, {}

    def side(memo, a, b, parts, lat, off, r, n):
        # (the edges, the largest window along the axis) of a cut into `parts`
        if parts not in memo:
            e = _tile_cuts(a, b, parts, lat, off)
            memo[parts] = (e, max(min(q + r, n) - max(p - r, 0) for p, q in zip(e, e[1:])))
        return memo[parts]

    best = None
    for count in range(1, my * mx + 1):
        for sy in range(1, min(count, my) + 1):
            if count % sy or count // sy > mx:
                continue
            ey, wy = side(ys, y0, y1, sy, ly, oy, ry, ny)
            ex, wx = side(xs, x0, x1, count // sy, lx, ox, rx, nx)
            if wy * wx * pixel <= limit and (best is None or wy * wx < best[0]):
                best = (wy * wx, ey, ex)
        if best is not None:
            break
    if best is None:
        best = (0, side(ys, y0, y1, my, ly, oy, ry, ny)[0], side(xs, x0, x1, mx, lx, ox, rx, nx)[0])
    _, ey, ex = best
    return [(a, b, c, d) for a, b in zip(ey, ey[1:]) for c, d in zip(ex, ex[1:])]


class _TileSource:
    """One burst's input and tile plan for one pass, an ordinary argument of the steps (dask sees no collection in it, so the
    input's blocks are no tasks of the output's graph).

    arrays   the dask arrays (date, y, x) on one (y, x) chunk grid, as they are chunked.
    reach    (ry, rx): the pixels of a tile's window beyond the tile, each side.
    lattice  (ly, lx) and offset (oy, ox), the burst's place in the scene: a tile edge inside the burst lies on a scene row r
             with (oy + r) % ly == 0.
    threads  the kernel's threads; kw the caller's arguments for its kernel; token names the sweep; name the caller's function.
    bound    the input blocks in flight on the cluster, None for the cluster's threads (a number is for tests).
    debug    the first step prints its memory estimate (the caller's check, `_tile_read`).
    limit    the bytes of one tile window at most (_tile_limit); None: no cut.
    results  the bytes of the pass's results that the cluster holds until their consumer ran (for the estimate).
    along    'x' (lines are rows of chunks) or 'y': None takes the direction whose pieces, replayed over the sweep from the
             geometry, hold fewer bytes at their peak (`replay`: {'x': bytes, 'y': bytes}).
    label    the pass in the memory check's text ('the scan', 'the level 2 sweep'); kernel the pass's own arrays, for the caller's memory estimate (None: the caller's default).
    after    keys of tasks of other scenes, no dependencies: the first step reads nothing while the cluster still has one of them to run (`_wait_for`).
    """
    __slots__ = ('arrays', 'ey', 'ex', 'reach', 'lattice', 'offset', 'along', 'threads', 'kw', 'token', 'name', 'bound', 'debug',
                 'limit', 'results', 'label', 'kernel', 'after', 'fy', 'fx', 'replay', '_src', '_use', '_tiles')

    def __init__(self, arrays, reach, lattice, offset, threads, kw, token, name='fit3d_network', bound=None, debug=False,
                 limit=None, results=0, along=None, label='the scan', kernel=None, after=()):
        self.arrays = list(arrays)
        chunks = self.arrays[0].chunks
        if any(a.ndim != 3 or a.chunks[1:] != chunks[1:] for a in self.arrays):
            raise ValueError('the arrays of one sweep are (date, y, x) on the same (y, x) chunks')
        self.ey = (0,) + tuple(int(v) for v in np.cumsum(chunks[1]))
        self.ex = (0,) + tuple(int(v) for v in np.cumsum(chunks[2]))
        self.reach = (int(reach[0]), int(reach[1]))
        self.lattice = (int(lattice[0]), int(lattice[1]))
        self.offset = (int(offset[0]), int(offset[1]))
        self.threads = max(1, int(threads))
        self.kw, self.token, self.name, self.bound, self.debug = kw, token, name, bound, bool(debug)
        self.limit = None if limit is None else int(limit)
        self.results = int(results)
        self.label = str(label)
        self.kernel = None if kernel is None else dict(kernel)
        self.after = tuple(after)
        self.fy = self._frontier(self.ey, self.reach[0], self.lattice[0], self.offset[0])
        self.fx = self._frontier(self.ex, self.reach[1], self.lattice[1], self.offset[1])
        self._tiles = {}
        R, K = self.grid
        cs = [(i, j) for i in range(R) for j in range(K)]
        self._src = {u: ([s for s in self._touch(self.window(u)) if s != u] if self.region(u) is not None else []) for u in cs}
        self._use = {s: [] for s in cs}
        for u in cs:
            for s in self._src[u]:
                self._use[s].append(u)
        if along not in (None, 'x', 'y'):
            raise ValueError(f"along is 'x', 'y' or None, got {along!r}")
        self.replay = {}
        for way in ('x', 'y'):
            self.along = way
            self.replay[way] = self._replay()
        self.along = along if along is not None else ('x' if self.replay['x'] <= self.replay['y'] else 'y')
        for s in cs:
            self._use[s].sort(key=self.pos)

    @staticmethod
    def _frontier(edges, reach, lat, off):
        """F of the module docstring for one axis."""
        n = len(edges) - 1
        F = [0]
        for i in range(n):
            if i == n - 1:
                F.append(edges[-1])
            else:
                v = ((off + edges[i + 1] - reach) // lat) * lat - off
                F.append(min(max(F[-1], v), edges[-1]))
        return tuple(F)

    def _replay(self):
        """The largest bytes of pieces held in any step of the sweep along `self.along`: a piece (s, u), the part of chunk s
        inside the window of step u, lives from the step that reads s to the step u that uses it."""
        R, K = self.grid
        per = self.arrays[0].shape[0] * sum(a.dtype.itemsize for a in self.arrays)
        change = [0] * (R * K + 1)
        for s, users in self._use.items():
            for u in users:
                b = self.overlap(s, u)
                n = (b[1] - b[0]) * (b[3] - b[2]) * per
                change[self.pos(s)] += n
                change[self.pos(u) + 1] -= n
        held = peak = 0
        for v in change:
            held += v
            peak = max(peak, held)
        return peak

    @property
    def grid(self):
        """(R, K): the chunks in y and in x."""
        return len(self.ey) - 1, len(self.ex) - 1

    def pos(self, c):
        """The position of chunk c = (i, j) in the sweep."""
        R, K = self.grid
        return c[0] * K + c[1] if self.along == 'x' else c[1] * R + c[0]

    def chunk(self, t):
        """The chunk (i, j) at position t."""
        R, K = self.grid
        return (t // K, t % K) if self.along == 'x' else (t % R, t // R)

    def box(self, c):
        """(y0, y1, x0, x1) of chunk c in the burst."""
        return self.ey[c[0]], self.ey[c[0] + 1], self.ex[c[1]], self.ex[c[1] + 1]

    def region(self, c):
        """(y0, y1, x0, x1): the pixels step c computes, or None for none."""
        r = self.fy[c[0]], self.fy[c[0] + 1], self.fx[c[1]], self.fx[c[1] + 1]
        return r if r[1] > r[0] and r[3] > r[2] else None

    def halo(self, box):
        """`box` with the reach on every side, clipped to the burst."""
        return (max(box[0] - self.reach[0], 0), min(box[1] + self.reach[0], self.ey[-1]),
                max(box[2] - self.reach[1], 0), min(box[3] + self.reach[1], self.ex[-1]))

    def window(self, c):
        """The window of step c (its region with the reach, clipped to the burst), or None."""
        r = self.region(c)
        return None if r is None else self.halo(r)

    def chunks_of(self, w):
        """The chunks (not empty) that the box w (y0, y1, x0, x1 in the burst) touches, row-major."""
        return self._touch(w)

    def _touch(self, w):
        """The chunks (not empty) that the box w touches."""
        from bisect import bisect_right
        i0, i1 = bisect_right(self.ey, w[0]) - 1, bisect_right(self.ey, w[1] - 1) - 1
        j0, j1 = bisect_right(self.ex, w[2]) - 1, bisect_right(self.ex, w[3] - 1) - 1
        return [(i, j) for i in range(i0, i1 + 1) for j in range(j0, j1 + 1)
                if self.ey[i + 1] > self.ey[i] and self.ex[j + 1] > self.ex[j]]

    def sources(self, c):
        """The chunks other than c that the window of step c touches: all are before c in the sweep."""
        return self._src[c]

    def users(self, s):
        """The steps other than s whose windows touch chunk s, in sweep order: all are after s."""
        return self._use[s]

    def overlap(self, s, u):
        """The part of chunk s inside the window of step u: (y0, y1, x0, x1) in the burst."""
        b, w = self.box(s), self.window(u)
        return max(b[0], w[0]), min(b[1], w[1]), max(b[2], w[2]), min(b[3], w[3])

    def covering(self, box):
        """The steps whose regions touch `box` (y0, y1, x0, x1 in the burst), row-major.

        A 16 x 16 burst in 8 x 8 chunks, a reach of 2 (the steps' regions end at rows and columns 6 and 16):

        >>> import dask.array as da
        >>> s = _TileSource([da.zeros((1, 16, 16), chunks=(1, 8, 8))], (2, 2), (1, 1), (0, 0), 1, {}, 't')
        >>> s.covering((7, 9, 0, 16)), s.covering((10, 16, 10, 16)), s.covering((0, 1, 0, 1))
        ([(1, 0), (1, 1)], [(1, 1)], [(0, 0)])
        """
        R, K = self.grid
        rows = [i for i in range(R) if max(self.fy[i], box[0]) < min(self.fy[i + 1], box[1])]
        cols = [j for j in range(K) if max(self.fx[j], box[2]) < min(self.fx[j + 1], box[3])]
        return [(i, j) for i in rows for j in cols]

    def tiles(self, c):
        """The sub tiles of step c's region, cut on the lattice by the byte bound (_tile_split)."""
        if c not in self._tiles:
            r = self.region(c)
            if r is None:
                self._tiles[c] = []
            elif self.limit is None:
                self._tiles[c] = [r]
            else:
                pixel = self.arrays[0].shape[0] * sum(a.dtype.itemsize for a in self.arrays)
                self._tiles[c] = _tile_split(r, self.reach, self.lattice, self.offset, (self.ey[-1], self.ex[-1]), pixel, self.limit)
        return self._tiles[c]


class _TileJob:
    """One read of chunk s at step t: whole (the blocks are kept for the step), or ONE box of it cut on the cluster (only after
    a lost state: the box around the pieces of this step and of the later steps that have none). The pieces of the users are
    copied from each block as it arrives. The interface is `_SweepJob`'s, whose requests and lazy keys are used as they are."""
    __slots__ = ('s', 'arrays', 'box', 'users', 'part', 'blocks', 'crops', 'asked')

    def __init__(self, source, s, t, keep, pieces):
        self.s = s
        self.arrays = source.arrays
        self.box = source.box(s)
        self.users = [(u, source.overlap(s, u)) for u in source.users(s) if source.pos(u) >= t and (s, u) not in pieces]
        if keep:
            self.part = None
        else:
            boxes = [b for _, b in self.users]
            self.part = (min(b[0] for b in boxes), max(b[1] for b in boxes), min(b[2] for b in boxes), max(b[3] for b in boxes))
        self.blocks = [[None] * a.numblocks[0] for a in self.arrays] if keep else None
        self.crops = {u: [[None] * a.numblocks[0] for a in self.arrays] for u, _ in self.users}
        self.asked = None

    requests = _SweepJob.requests
    lazy = _SweepJob.lazy

    def sink(self, a, d, block):
        """Take block (a, d) as it arrives (`_SweepJob.sink`: the users' pieces as copies, a whole block kept). A whole block that
        is a view of a larger buffer (a stored edge chunk decoded at the full chunk shape) is kept as its copy, so the buffer is
        freed."""
        _SweepJob.sink(self, a, d, block)
        if self.part is None:
            root = block
            while isinstance(getattr(root, 'base', None), np.ndarray):
                root = root.base
            if getattr(root, 'nbytes', block.nbytes) > block.nbytes:
                self.blocks[a][d] = np.array(block)


def _tile_read(source, t, state, check=None, leave=True):
    """The reads of step t, through the cluster (_SweepFetch): its chunk whole, and after a lost state one box of every chunk
    behind that its window touches. The first step (t = 0) runs the caller's memory check before anything else: `check(source, worker)`, the
    caller's estimate of what a step holds against the limits of the step's own worker (None outside a distributed worker); None is no check. `leave` False: the step does not secede from its worker's
    thread pool (the steps of one task secede once). Returns (the chunk, its blocks [[date block, ...] per array] or None for an empty chunk, the pieces
    {(chunk, user): (box, [[crop, ...] per array])}, the step's record, whether the state was this sweep's)."""
    import os
    import time
    t0 = time.perf_counter()
    # the step's start on the wall clock: the record below is built after the scheduler's round trips
    wall0 = time.time()
    waited = 0.0
    client, worker = _sweep_client()
    if t == 0 and check is not None:
        check(source, worker)
    if worker is not None:
        # the step holds no thread slot of its worker while it waits for the cluster; it ends seceded (no rejoin)
        if leave:
            from distributed import secede
            secede()
        if t == 0 and source.after:
            _wait_for(client, source.after, worker.get_current_task())
            # the step's record starts with its reads: the wait is no part of its time (`_tile_close`)
            waited = time.perf_counter() - t0
            t0, wall0 = time.perf_counter(), time.time()
    elif source.token not in _warned:
        _warned.add(source.token)
        print(f"WARNING: {source.name}(){source.kw.get('tag', '')}: the compute does not run on a Dask distributed cluster: the input blocks "
              f"are computed one after another on dask's synchronous scheduler in this process.", flush=True)
    bound = source.bound
    if bound is None:
        bound = sum(client.nthreads().values()) if client is not None else 1
    c = source.chunk(t)
    box = source.box(c)
    mine = isinstance(state, _SweepState) and state.token == source.token
    pieces = dict(state.pieces) if mine else {}
    rec = {'sweep': source.token, 'pass': source.name, 'label': source.label, 'step': t, 'chunk': c, 'carried': bool(mine), 'cluster': client is not None, 'wall': wall0, 'waited_s': round(waited, 4),
           'bound': bound, 'submits': 0, 'submit_s': 0.0, 'gather_s': 0.0, 'blocks': 0, 'bytes_whole': 0, 'bytes_part': 0,
           'bytes_local': 0, 'flying_max': 0, 'jobs': [], 'pid': os.getpid()}
    jobs = [_TileJob(source, c, t, True, pieces)] if box[1] > box[0] and box[3] > box[2] else []
    jobs += [_TileJob(source, s, t, False, pieces) for s in source.sources(c) if (s, c) not in pieces]
    if jobs:
        fetch = _SweepFetch(jobs, client, worker, bound, rec)
        fetch.start()
        fetch.finish()
    blocks = None
    for job in jobs:
        if job.part is None:
            blocks = job.blocks
        for u, b in job.users:
            pieces[job.s, u] = (b, job.crops[u])
        rec['jobs'].append({'chunk': job.s, 'mode': 'whole' if job.part is None else 'part', 'box': job.part or job.box,
                            'users': [u for u, _ in job.users]})
    rec['read_s'] = round(time.perf_counter() - t0, 4)
    rec['chunk_bytes'] = sum(b.nbytes for per in (blocks or []) for b in per)
    rec['pieces'] = len(pieces)
    rec['pieces_bytes'] = sum(b.nbytes for _, per in pieces.values() for bl in per for b in bl)
    return c, blocks, pieces, rec, mine


def _tile_window(source, c, win, blocks, pieces):
    """One (dates, window) array per input array: `win` (y0, y1, x0, x1 in the burst) filled from the chunk's blocks and the
    pieces (s, c) of the chunks before it. Every pixel of the window is written (the pixel count is checked)."""
    parts = ([(source.box(c), blocks)] if blocks is not None else []) + [pieces[s, c] for s in source.sources(c)]
    wins = []
    for a, arr in enumerate(source.arrays):
        out = np.empty((arr.shape[0], win[1] - win[0], win[3] - win[2]), dtype=arr.dtype)
        got = 0
        for box, data in parts:
            ya, yb, xa, xb = max(box[0], win[0]), min(box[1], win[1]), max(box[2], win[2]), min(box[3], win[3])
            if ya >= yb or xa >= xb:
                continue
            d0 = 0
            for b in data[a]:
                out[d0:d0 + b.shape[0], ya - win[0]:yb - win[0], xa - win[2]:xb - win[2]] = b[:, ya - box[0]:yb - box[0], xa - box[2]:xb - box[2]]
                d0 += b.shape[0]
            got += (yb - ya) * (xb - xa)
        if got != out.shape[1] * out.shape[2]:
            raise RuntimeError(f'{source.name}(): window {win} of step {c}: {got} of {out.shape[1] * out.shape[2]} pixels filled')
        wins.append(out)
    return wins


def _tile_close(source, rec, state, later, tiles, peak, t0, t1):
    """The end of a step: the state for the next step (the pieces `later` steps use) and, when the logger is at DEBUG, the step's record."""
    import time
    new = _SweepState(source.token, {}, later)
    if _log.isEnabledFor(logging.DEBUG):
        rec.update({'tiles': tiles, 'window_bytes_max': peak, 'kept': len(later), 'kept_bytes': new.nbytes(),
                    'kernel_s': round(time.perf_counter() - t1, 4), 'submit_s': round(rec['submit_s'], 4),
                    'gather_s': round(rec['gather_s'], 4), 'step_s': round(time.perf_counter() - t0 - rec['waited_s'], 4)})
        _log.debug('tile step %s', rec)
    return new
