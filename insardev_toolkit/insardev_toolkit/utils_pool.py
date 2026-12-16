# ----------------------------------------------------------------------------
# insardev_toolkit
#
# This file is part of the InSARdev project: https://github.com/AlexeyPechnikov/InSARdev
#
# Copyright (c) 2026, Alexey Pechnikov
#
# See the LICENSE file in the insardev_toolkit directory for license terms.
# ----------------------------------------------------------------------------
"""The joblib (loky) worker pools of the downloaders, the preprocessors and Stack.load: the configuration of the
preprocessors' process pools (loky_backend, raise_leak_limit) and the release of the idle workers at the end of a
parallel step (release_workers); a pool of its own per stage of a preprocessor (loky_pool)."""

import contextlib

# The memory a loky worker may hold above its size after its first task before loky replaces it (loky's memory-leak
# check, 300 MB by default: joblib.externals.loky.process_executor._MAX_MEMORY_LEAK_SIZE). A worker keeps the memory of
# its largest task, because the allocator does not give it back to the system (macOS), and the next tasks reuse it: that
# is no leak, and every replacement is announced by a 'memory leak' UserWarning. The value insardev_ecef's pools used first.
LOKY_LEAK_SIZE = int(2e9)


def raise_leak_limit():
    """
    The initializer of the loky workers of the library's process pools: loky's memory-leak limit of this worker becomes
    LOKY_LEAK_SIZE.

    The check runs in the worker and reads loky's module value at every check, so the value is set in each worker. joblib
    1.5 (loky 3.5) reads no setting for it; loky 3.7 reads the LOKY_MAX_MEMORY_LEAK_SIZE environment variable when it is
    imported, which this initializer overrides afterwards.

    Example
    -------
    >>> raise_leak_limit()
    """
    import joblib.externals.loky.process_executor as process_executor
    process_executor._MAX_MEMORY_LEAK_SIZE = LOKY_LEAK_SIZE


def loky_backend():
    """
    The joblib configuration of a process pool of the preprocessors: a joblib.Parallel call inside it with backend=None
    runs on loky, every worker started with raise_leak_limit; the arguments are sent as joblib sends them by default. The
    calls inside it with the same n_jobs share the workers: loky keeps them for the next call while its configuration is
    the same (the small chunk calls of one stage of a transform start their workers once); release_workers() stops them,
    and loky_pool() gives a stage a pool of its own.

    An active configuration that is not loky is kept: an outer joblib.parallel_config(backend='sequential') or
    'threading', and joblib's threads inside a loky worker (the nested calls of a task); then the returned context changes
    nothing. A Parallel call that names backend='loky' itself does not take this configuration (joblib's rule): inside it,
    the loky pools pass backend=None. With n_jobs=1 joblib runs the tasks in the calling process.

    Example
    -------
    >>> import joblib
    >>> with loky_backend():
    ...     results = joblib.Parallel(n_jobs=2)(joblib.delayed(abs)(-i) for i in range(4))
    """
    import contextlib
    import joblib
    from joblib.parallel import get_active_backend, BACKENDS
    backend, _ = get_active_backend()
    if not isinstance(backend, BACKENDS['loky']):
        return contextlib.nullcontext()
    return joblib.parallel_config(backend='loky', initializer=raise_leak_limit)


def loky_pool():
    """
    A loky process pool of its own for one stage of a preprocessor (a pool of tasks of one kind and size): the joblib
    configuration of loky_backend, with the idle loky workers stopped when the stage starts and when it ends
    (release_workers). The stage's Parallel calls with the same n_jobs share its workers; the next stage starts new ones.

    A worker keeps the memory of its largest task between its tasks (the next tasks reuse it), and loky's memory-leak
    check measures a worker against its size after its first task: in a pool of one task kind that first task is like
    the others, so the check sees the growth of a larger task of the same kind, not the gap between a small task of an
    earlier stage and a large one of this stage, and a worker holds the memory of this stage's tasks only.

    As loky_backend, an active configuration that is not loky is kept (an outer sequential or threading configuration,
    joblib's threads inside a loky worker): then it stops no worker and changes nothing. It stops the loky workers of
    every joblib user of this process (release_workers), so a stage runs it from the thread that runs the stage.

    Example
    -------
    >>> import joblib
    >>> with loky_pool():
    ...     results = joblib.Parallel(n_jobs=2)(joblib.delayed(abs)(-i) for i in range(4))
    """
    import joblib
    from joblib.parallel import get_active_backend, BACKENDS

    @contextlib.contextmanager
    def pool():
        backend, _ = get_active_backend()
        if not isinstance(backend, BACKENDS['loky']):
            yield
            return
        release_workers()
        try:
            with joblib.parallel_config(backend='loky', initializer=raise_leak_limit):
                yield
        finally:
            release_workers()
    return pool()


def release_workers():
    """
    Stop the idle workers of joblib's loky pool of this process, now.

    joblib keeps the workers of a Parallel call alive for 300 s for its next call, with the memory they hold; this
    gives that memory back where the parallel step of an entry point is done, or before a step that needs it (the
    dask workers, the chunk process pools). The next Parallel call starts new workers.

    It is process-global: it stops the loky workers of every joblib user of this process, so it must not run while
    another thread, or a Parallel(return_as='generator') that is not exhausted yet, still has tasks to dispatch:
    that Parallel call fails or hangs. It waits for the tasks the workers still run.
    """
    from joblib.externals.loky import get_reusable_executor
    get_reusable_executor(reuse=True).shutdown(wait=True)
