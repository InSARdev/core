# ----------------------------------------------------------------------------
# insardev
#
# This file is part of the InSARdev project: https://github.com/AlexeyPechnikov/InSARdev
#
# Copyright (c) 2025, Alexey Pechnikov
#
# See the LICENSE file in the insardev directory for license terms.
# Professional use requires an active per-seat subscription at: https://pechnikov.dev/membership
# ----------------------------------------------------------------------------
import contextlib
from insardev_toolkit.progressbar_joblib import progressbar_joblib

# Zarr v3 performance fix: disable expensive all_equal() check on every chunk
# See https://github.com/zarr-developers/zarr-python/issues/2710
import zarr
zarr.config.set({'array.write_empty_chunks': True})

# TensorStore target for concurrent-safe zarr writes from dask workers.
# zarr-python v3 has no synchronization for concurrent writes (zarr-python#1596),
# and da.store lock parameter does not work with distributed (dask#12109).
# TensorStore handles concurrent writes safely via its own locking.
# Imported lazily inside _TensorStoreTarget._open() to avoid hard dependency at load time.
import numpy as np
# geopandas is loaded with the package, never inside a function: the table functions run in dask tasks, and when a task makes the first import of a
# worker while another thread unpickles a GeoDataFrame, one of the two gets a partially initialized module (ImportError).
import geopandas as gpd

# the group attribute save() writes the data variable order in, and open() reads and removes
_DATA_VARS_ATTR = '__data_vars__'

# the reserved variable attribute save() writes the names of the datetime64 and timedelta64 attributes under, each with its
# dtype ('datetime64[ns]' or 'timedelta64[ns]'); open() restores them from their int64 nanoseconds and removes it
_TIME_ATTRS = '__time_attrs__'

# the reserved variable attribute save() writes on a grid of bytes (dtype V<n>, fit3d_network fit): Zarr v3 has no type for it, so the
# store holds a uint8 array with the bytes along the first dimension, without a compressor: the bytes are a compressed code
# already; open() restores the grid and removes the attribute
_BYTES_ATTR = '__bytes__'

# the root attributes of a stored Table: the number of its parts, the divisions of its index, the footprints of the parts
# and the radar geometry of its bursts, and the units of its values
_TABLE_ATTR = '__table__'
_DIVISIONS_ATTR = '__divisions__'
_FOOTPRINTS_ATTR = '__footprints__'
_GEOMETRY_ATTR = '__geometry__'
_UNITS_ATTR = '__units__'


def _json_attrs(attrs):
    """The attributes of a variable, a coordinate or a group as Python types, for the JSON a Zarr node holds: a numpy scalar
    (np.float32, np.int16, np.bool_) as its Python value, an array as a list, a list or tuple and a dict element by element.
    A datetime64 or timedelta64 scalar or array is written as its int64 nanoseconds since 1970 (NaT as the int64 minimum)
    and its name goes under the reserved _TIME_ATTRS with its dtype: open() restores it as a datetime64[ns] or
    timedelta64[ns] array of the same shape (a scalar as a scalar). Another unit is converted to ns, and a value that ns
    cannot hold exactly raises. A time value inside a list or a dict is cast as any other value. JSON has no complex
    number: a complex scalar, array or element raises, naming the attribute and its dtype."""
    time_attrs = {}

    def cast(v, name):
        if isinstance(v, (complex, np.complexfloating)) or (isinstance(v, np.ndarray) and v.dtype.kind == 'c'):
            raise ValueError(f'ERROR: attribute {name!r} is {np.asarray(v).dtype}: JSON has no complex number')
        if isinstance(v, np.generic):
            return v.item()
        if isinstance(v, np.ndarray):
            return v.tolist() if v.dtype != object else [cast(x, name) for x in v.tolist()]
        if isinstance(v, (list, tuple)):
            return [cast(x, name) for x in v]
        if isinstance(v, dict):
            return {k: cast(x, name) for k, x in v.items()}
        return v

    def time_ns(v):
        """The int64 nanoseconds of a datetime64 or timedelta64 array (a 0-d array as a Python int), exact or raises."""
        nat = np.isnat(v)
        ns = v.astype('datetime64[ns]' if v.dtype.kind == 'M' else 'timedelta64[ns]')
        if not np.array_equal(ns.astype(v.dtype)[~nat], v[~nat]):
            raise ValueError(f'attribute value {v!r} cannot be stored in nanoseconds exactly')
        return ns.astype(np.int64).tolist()

    out = {}
    for k, v in attrs.items():
        arr = np.asarray(v) if isinstance(v, (np.datetime64, np.timedelta64, np.ndarray)) else None
        if arr is not None and arr.dtype.kind in 'mM':
            out[k] = time_ns(arr)
            time_attrs[k] = 'datetime64[ns]' if arr.dtype.kind == 'M' else 'timedelta64[ns]'
        else:
            out[k] = cast(v, k)
    if time_attrs:
        out[_TIME_ATTRS] = time_attrs
    return out


def _bytes_split(block):
    """A block (y, x) of V<n> as its bytes, uint8 (n, y, x).

    >>> b = _bytes_split(np.array([[b'ab', b'cd']], 'S2').view('V2')); b.shape, b[:, 0, 1].tolist(), bool((_bytes_join(b) == np.array([[b'ab', b'cd']], 'S2').view('V2')).all())
    ((2, 1, 2), [99, 100], True)
    """
    block = np.ascontiguousarray(block)
    return np.moveaxis(block.view(np.uint8).reshape(block.shape + (-1,)), -1, 0)


def _bytes_join(block):
    """The inverse of _bytes_split(): uint8 (n, y, x) as (y, x) of V<n>."""
    return np.ascontiguousarray(np.moveaxis(block, 0, -1)).view(f'V{len(block)}')[..., 0]


def _bytes_stored(a, name):
    """The variable save() writes for the grid of bytes `a`: its bytes along a first dimension of one chunk."""
    import xarray as xr
    n, data = a.dtype.itemsize, a.data
    data = data.map_blocks(_bytes_split, dtype=np.uint8, new_axis=0, chunks=((n,),) + data.chunks) if hasattr(data, 'dask') else _bytes_split(data)
    return xr.Variable((f'{name}_byte',) + a.dims, data, attrs={**a.attrs, _BYTES_ATTR: n})


def _bytes_opened(a):
    """The grid of bytes of a stored variable of _bytes_stored()."""
    import xarray as xr
    n = a.attrs[_BYTES_ATTR]
    data = a.data.rechunk({0: -1}).map_blocks(_bytes_join, dtype=f'V{n}', drop_axis=0) if hasattr(a.data, 'dask') else _bytes_join(np.asarray(a.data))
    return xr.Variable(a.dims[1:], data, attrs={k: v for k, v in a.attrs.items() if k != _BYTES_ATTR})


def _zarr_fill_value(da):
    """The Zarr fill_value of an array save() writes, the same for a dask and a numpy array and for the first save
    and a re-save: NaN for float and complex (0 is a valid value, never a fill value); None otherwise: zarr's own
    default (0 for an integer array, False, '')."""
    kind = np.dtype(da.dtype).kind
    if kind in 'fc':
        return np.nan
    return None

def _store_path_to_kvstore(store_path, storage_options=None):
    """
    The TensorStore kvstore spec of a store path: a local folder, s3:// or gs:// (gcs://); another protocol raises.

    TensorStore signs its requests with the credentials of the environment (an AWS profile, the Google application
    credentials) and has no place for a key or a token in a spec: such an option raises, it is never dropped.

    Parameters
    ----------
    store_path : str
        The path or the URL of the store or of an array in it.
    storage_options : dict, optional
        The options of the fsspec file system. s3://: endpoint_url and region_name (also inside client_kwargs), anon, profile
        and requester_pays.

    Returns
    -------
    dict
        The kvstore spec.

    Examples
    --------
    >>> _store_path_to_kvstore('s3://bucket/store', {'endpoint_url': 'https://host', 'profile': 'work'})
    """
    import os
    if '://' not in store_path:
        return {'driver': 'file', 'path': os.path.abspath(store_path) + '/'}
    protocol, path = store_path.split('://', 1)
    bucket, _, path = path.partition('/')
    opts = {**(storage_options or {}), **((storage_options or {}).get('client_kwargs') or {})}
    if protocol == 's3':
        kvstore = {'driver': 's3', 'bucket': bucket, 'path': path}
        if opts.get('endpoint_url'): kvstore['endpoint'] = opts['endpoint_url']
        if opts.get('region_name'): kvstore['aws_region'] = opts['region_name']
        if opts.get('requester_pays'): kvstore['requester_pays'] = True
        if opts.get('anon'):
            kvstore['aws_credentials'] = {'type': 'anonymous'}
        elif opts.get('profile'):
            kvstore['aws_credentials'] = {'type': 'profile', 'profile': opts['profile']}
        refused = ('key', 'secret', 'token', 'username', 'password', 'aws_access_key_id', 'aws_secret_access_key', 'aws_session_token')
    elif protocol in ('gs', 'gcs'):
        kvstore = {'driver': 'gcs', 'bucket': bucket, 'path': path}
        # 'google_default' names the credentials of the environment, the ones TensorStore takes
        refused = ('token',) if opts.get('token') != 'google_default' else ()
    else:
        raise ValueError(f'lazy data cannot be written to {protocol}://, use a folder, s3:// or gs://')
    given = [name for name in refused if opts.get(name)]
    if given:
        raise ValueError(f'storage option {given[0]!r} cannot be used to write {protocol}://, set the credentials in the environment')
    return kvstore

def _zarr_codecs_to_ts(zarr_codecs):
    """Convert zarr v3 codec config to TensorStore codec list."""
    ts_codecs = []
    for codec in zarr_codecs:
        # the class name, never str(codec): a blosc codec with cname='zstd' holds 'zstd' in its text and would be taken for zstd
        name = codec.name if hasattr(codec, 'name') else type(codec).__name__
        if 'bytes' in name.lower():
            endian = getattr(codec, 'endian', None)
            if endian is not None:
                endian = str(endian.value) if hasattr(endian, 'value') else str(endian)
            ts_codecs.append({'name': 'bytes', 'configuration': {'endian': endian or 'little'}})
        elif 'zstd' in name.lower():
            ts_codecs.append({'name': 'zstd', 'configuration': {
                'level': int(getattr(codec, 'level', 0)), 'checksum': bool(getattr(codec, 'checksum', False))}})
        elif 'blosc' in name.lower():
            # every parameter of zarr's blosc codec (cname and shuffle are strings, or enums of an older zarr); TensorStore
            # writes its own shuffle and typesize for a missing one
            cname = getattr(codec, 'cname', 'lz4')
            shuffle = getattr(codec, 'shuffle', 'noshuffle')
            config = {'cname': str(getattr(cname, 'value', cname)), 'clevel': int(getattr(codec, 'clevel', 5)),
                      'shuffle': str(getattr(shuffle, 'value', shuffle))}
            # typesize and blocksize only when the codec holds a value (zarr's blosc codec may hold None)
            for key in ('typesize', 'blocksize'):
                value = getattr(codec, key, None)
                if value is not None:
                    config[key] = int(value)
            ts_codecs.append({'name': 'blosc', 'configuration': config})
        elif 'gzip' in name.lower():
            ts_codecs.append({'name': 'gzip', 'configuration': {'level': int(getattr(codec, 'level', 6))}})
    return ts_codecs or [{'name': 'bytes', 'configuration': {'endian': 'little'}}]

# WHY zstd level -1 for what snapshot() writes (SNAPIO, measured). A snapshot is a temporary that saves memory, and it
# holds complex data (the stack's complex VV is 98.4 % of its bytes). On complex64 stack chunks zstd level 0 (zarr's
# default) stores a full chunk at 0.931 of its raw size and decodes at 0.6-1.05 GB/s on one thread; level -1 stores it at
# 1.000 (as is) and decodes at 40-42 GB/s, so a zarr chunk read takes 0.10 s instead of 0.80 s; the whole Gastein VV takes
# 0.744 of its raw size against 0.799 (edge chunks 0.298 against 0.320). The stack's float32 geometry variables (ele, azi,
# rng) compress worse with -1 by 14.7, 37.4 and 17.3 % of their raw size, which is about 0.2 % of a stack snapshot (they
# are 1.6 % of its bytes), so one codec serves all variables of a snapshot. save() keeps zarr's default ('auto'): its
# stores are results kept on disk, where the size counts.
_SNAPSHOT_COMPRESSOR = zarr.codecs.ZstdCodec(level=-1)

def _make_ts_target(zarr_array, store_path, var_name, group_path=None, storage_options=None):
    """Build a picklable TensorStore target from an existing zarr v3 array."""
    array_path = f'{store_path}/{group_path}/{var_name}' if group_path else f'{store_path}/{var_name}'
    dtype = zarr_array.dtype
    dtype_map = {
        np.float32: 'float32', np.float64: 'float64',
        np.int16: 'int16', np.int32: 'int32', np.int64: 'int64',
        np.uint8: 'uint8', np.uint16: 'uint16', np.uint32: 'uint32',
        np.complex64: 'complex64', np.complex128: 'complex128',
    }
    codecs = zarr_array.metadata.codecs if hasattr(zarr_array.metadata, 'codecs') else []
    spec = {
        'driver': 'zarr3',
        'kvstore': _store_path_to_kvstore(array_path, storage_options),
        'metadata': {
            'shape': list(zarr_array.shape),
            'chunk_grid': {'name': 'regular', 'configuration': {'chunk_shape': list(zarr_array.chunks)}},
            'codecs': _zarr_codecs_to_ts(codecs),
            'data_type': dtype_map.get(dtype.type, str(dtype)),
        },
    }
    fill = zarr_array.fill_value
    if fill is not None:
        if np.issubdtype(dtype, np.complexfloating):
            spec['metadata']['fill_value'] = [float('nan'), 0.0] if np.isnan(fill) else [float(np.real(fill)), float(np.imag(fill))]
        elif np.issubdtype(dtype, np.floating):
            spec['metadata']['fill_value'] = float(fill)
        else:
            spec['metadata']['fill_value'] = bool(fill) if dtype.kind == 'b' else int(fill)
    return _TensorStoreTarget(spec)

class _TensorStoreTarget:
    """Picklable da.store target that writes via TensorStore (concurrent-safe)."""
    def __init__(self, spec):
        self.spec = spec
        self._store = None
    def _open(self):
        if self._store is None:
            import tensorstore as ts
            self._store = ts.open(self.spec, open=True, write=True).result()
        return self._store
    def __setitem__(self, key, value):
        self._open()[key] = value
    @property
    def shape(self):
        return tuple(self.spec['metadata']['shape'])
    def __getstate__(self):
        return {'spec': self.spec}
    def __setstate__(self, state):
        self.spec = state['spec']
        self._store = None


# def snapshot_interleave(*args, store: str | None = None, storage_options: dict[str, str] | None = None,
#                         compat: bool = True, n_jobs: int = -1, debug=False):
#     """
#     Save and open a Zarr store or just open it when no data arguments are provided.
#     This function is a shortcut for snapshot(...) with interleave=True.
#     """
#     return snapshot(*args, store=store, storage_options=storage_options, compat=compat, interleave=True, n_jobs=n_jobs, debug=debug)

def write_wanted(store, storage_options: dict[str, str] | None = None, overwrite: bool = True) -> bool:
    """
    True when snapshot() writes the store, False when it keeps the complete store it finds.

    overwrite=True always writes. overwrite=False keeps a complete store: one whose consolidated metadata exists and opens,
    with every part of its table when it holds a Table. An incomplete store (no readable consolidated
    metadata, a missing part, not zarr) is written, and a NOTE line is printed for an existing path, since the store is
    replaced.
    """
    if overwrite:
        return True
    import os
    root = _consolidated_root(store, storage_options)
    if root is not None:
        n_parts = root.attrs.get(_TABLE_ATTR)
        if n_parts is None or _table_folder(store) is None:
            return False
        found = _table_found(store, n_parts, storage_options)
        if found == n_parts:
            return False
        print(f'NOTE: {store!r} holds {found} of {n_parts} parts of its table, overwriting it', flush=True)
        return True
    if isinstance(store, str) and os.path.exists(store):
        print(f'NOTE: {store!r} has no readable consolidated metadata (incomplete or not zarr), overwriting it', flush=True)
    return True

def _consolidated_root(store, storage_options: dict[str, str] | None = None):
    """The root group of a store read from its consolidated metadata, or None when it is missing or unreadable."""
    import zarr
    try:
        return zarr.open_consolidated(store, storage_options=storage_options, zarr_format=3, mode='r')
    except (ValueError, KeyError, FileNotFoundError):
        # no consolidated record, a record that does not parse (ValueError), or no store at all. Any other error (a permission, a
        # connection of a remote store) propagates: a complete store is never overwritten because a read failed.
        return None

def _table_folder(store):
    """The folder of the table inside a store given by its path; None for a store object, which has no folder."""
    import os
    if not isinstance(store, (str, os.PathLike)):
        return None
    path = os.fspath(store)
    # absolute here: a relative path is the caller's, a worker has another current directory
    return (path.rstrip('/') if '://' in path else os.path.abspath(path)) + '/table.parquet'

def _table_part_name(i):
    return f'part.{i}.parquet'

def _table_found(store, n_parts, storage_options=None):
    """How many of the table's n_parts files the store holds."""
    import fsspec
    fs, folder = fsspec.core.url_to_fs(_table_folder(store), **(storage_options or {}))
    fs.invalidate_cache()
    try:
        names = {str(path).rstrip('/').rsplit('/', 1)[-1] for path in fs.ls(folder, detail=False)}
    except FileNotFoundError:
        return 0
    return sum(_table_part_name(i) in names for i in range(n_parts))

def _table_attrs(n_parts, divisions, footprints=None):
    """The root attributes of a store with a table of n_parts parts; divisions are those of its index, footprints is a
    GeoSeries (one per part) or None."""
    attrs = {_TABLE_ATTR: n_parts, _DIVISIONS_ATTR: list(divisions)}
    if footprints is not None:
        attrs[_FOOTPRINTS_ATTR] = {'wkb': footprints.to_wkb(hex=True).tolist(),
                                   'crs': None if footprints.crs is None else footprints.crs.to_wkt()}
    return attrs

@contextlib.contextmanager
def _replaced_store(store):
    """
    The path to write a store to, so that a store of the same name stays whole until the new one is complete.

    A local store is written into a sibling folder with a name of its own in every call and renamed over the old one at the end
    of the with-block: data read from the old store can be saved under its name, and a task of a stopped call never writes into
    a later store. When the block fails or is interrupted, the old store stays and the sibling folder is removed. Both stores
    take disk space until the rename. A URL and a store object have no rename: they are written in place.

    Parameters
    ----------
    store : str or zarr.storage.Store
        The path, the URL or the store object the data are saved to.

    Yields
    ------
    str or zarr.storage.Store
        The path to write to: the sibling folder of a local path, else the store itself.

    Examples
    --------
    >>> with _replaced_store('stack_snapshot') as path:
    ...     zarr.group(store=path, zarr_format=3)
    """
    import os, shutil, time, uuid
    if not isinstance(store, str) or '://' in store:
        yield store
        return
    # the folder itself, not a link to it: the sibling has to be on its disk, and the link stays
    path = os.path.realpath(store)
    if os.path.exists(path) and not os.path.isdir(path):
        raise NotADirectoryError(f'{store!r} is a file, not a store folder')
    name = f'{path}.{uuid.uuid4().hex}'
    new, old = f'{name}.tmp', f'{name}.old'
    try:
        yield new
        # a folder cannot be renamed over a folder with files
        if os.path.exists(path):
            os.rename(path, old)
        os.rename(new, path)
    finally:
        if os.path.exists(old) and not os.path.exists(path):
            os.rename(old, path)
        # ignore_errors: macOS writes .DS_Store files into a folder while it is removed
        shutil.rmtree(old, ignore_errors=True)
        # the new folder is here only after a failure: a task that was in the middle of a write makes its folder again after the
        # removal, so it is removed for as long as such a write takes (a later one finds no array to open and writes nothing)
        for _ in range(10 if os.path.exists(new) else 0):
            shutil.rmtree(new, ignore_errors=True)
            time.sleep(0.2)

def _write_table_part(part, meta, folder, i, storage_options=None):
    """Write one part of the table, a GeoDataFrame, with the dtypes and the CRS of meta. The file gets its name when it is
    complete."""
    import fsspec
    from .Table import Table
    fs, folder = fsspec.core.url_to_fs(folder, **(storage_options or {}))
    path = f'{folder}/{_table_part_name(i)}'
    with fs.open(path + '.tmp', 'wb') as f:
        Table._concat([part], meta).to_parquet(f)
    fs.mv(path + '.tmp', path)

def _save_table(parts, meta, attrs, store, storage_options=None):
    """Write a store that holds a Table alone: its root with the attributes, no group; the parts as GeoParquet files in the
    table's folder, the delayed ones on the workers that hold them, the computed ones here; the consolidated metadata,
    which declares the store complete, last."""
    import warnings
    import dask
    import fsspec
    import zarr
    root = zarr.group(store=store, zarr_format=3, overwrite=True, storage_options=storage_options)
    root.attrs['__class__'] = ['Table']
    root.attrs.update(attrs)
    folder = _table_folder(store)
    fs, path = fsspec.core.url_to_fs(folder, **(storage_options or {}))
    fs.makedirs(path, exist_ok=True)
    write = dask.delayed(_write_table_part, pure=False)
    dask.compute(*[(write if dask.is_dask_collection(part) else _write_table_part)(part, meta, folder, i, storage_options)
                   for i, part in enumerate(parts)])
    with warnings.catch_warnings():
        # zarr's 'Object at table.parquet is not recognized as a component of a Zarr hierarchy' (a ZarrUserWarning): expected,
        # the table's folder holds GeoParquet files; and the same for a .DS_Store file of macOS, as in _write_store()
        warnings.filterwarnings('ignore', message=r'Object at (table\.parquet|\.DS_Store) is not recognized as a component of a Zarr '
                                r'hierarchy', category=UserWarning)
        zarr.consolidate_metadata(root.store_path, zarr_format=3)

def _read_table_part(folder, i, storage_options=None, empty=False):
    """One part of a stored table, a GeoDataFrame; empty=True reads the file's schema only and returns no rows."""
    import io
    import fsspec
    import pandas as pd
    import pyarrow.parquet as pq
    fs, folder = fsspec.core.url_to_fs(folder, **(storage_options or {}))
    with fs.open(f'{folder}/{_table_part_name(i)}', 'rb') as f:
        schema = pq.read_schema(f)
        if empty:
            source = io.BytesIO()
            pq.write_table(schema.empty_table(), source)
        else:
            source = f
        source.seek(0)
        part = gpd.read_parquet(source)
    # a text column of object dtype comes back as str, a category column without categories as object; the schema keeps their
    # dtypes (a geometry is object there too)
    columns = schema.pandas_metadata['columns']
    dtypes = {c['name']: object for c in columns
              if c['numpy_type'] == 'object' and isinstance(part.dtypes.get(c['name']), pd.StringDtype)}
    dtypes.update({c['name']: 'category' for c in columns if c['pandas_type'] == 'categorical'})
    return part.astype(dtypes)

def _open_table(store, attrs, storage_options=None):
    """The lazy (parts, meta, footprints, divisions) of a stored Table from the store's root attributes. Only the schema of
    the first part is read here."""
    import dask
    n_parts = attrs[_TABLE_ATTR]
    folder = _table_folder(store)
    if folder is None:
        raise ValueError('open: a Table opens from a folder store only')
    found = _table_found(store, n_parts, storage_options)
    if found != n_parts:
        raise ValueError(f'open: the store is incomplete, {found} of {n_parts} parts of its table; save it again')
    meta = _read_table_part(folder, 0, storage_options, empty=True)
    # keys of their own for every open (pure=False): a key made of the path would be the same after the store is overwritten,
    # and the scheduler would serve the old part while something holds it
    read = dask.delayed(_read_table_part, pure=False)
    parts = [read(folder, i, storage_options) for i in range(n_parts)]
    footprints = attrs.get(_FOOTPRINTS_ATTR)
    if footprints is not None:
        footprints = gpd.GeoSeries.from_wkb(footprints['wkb'], crs=footprints['crs'])
    return parts, meta, footprints, tuple(attrs[_DIVISIONS_ATTR])

def snapshot(*args, store: str | None = None, storage_options: dict[str, str] | None = None,
                caption: str | None = 'Snapshotting...',
                debug=False, overwrite: bool = True, **kwargs):
    """
    Save and open a Zarr store or just open it when no data arguments are provided.
    This function wraps save(...) and open(...) functions.

    Parameters
    ----------
    *args : dict[str, xr.Dataset]
        Batch/BatchComplex dicts to save. Each arg is a dict mapping burst ID to Dataset.
    store : str, optional
        Path to the store (directory name). A local store is written beside the old one and replaces it when it is complete
        (see save).
    storage_options : dict[str, str], optional
        Storage options for the store.
    caption : str, optional
        Caption for the progress bar. Default is 'Snapshotting...'.
    debug : bool, optional
        If True, print debug information. Default is False.
    overwrite : bool, optional
        True (default) writes the store, replacing an existing one. False keeps an existing complete store
        (see write_wanted) and returns it opened.
    """
    return _snapshot(*args, store=store, storage_options=storage_options, caption=caption,
                     debug=debug, overwrite=overwrite, compressors=_SNAPSHOT_COMPRESSOR, **kwargs)

def _snapshot(*args, store: str | None = None, storage_options: dict[str, str] | None = None,
                caption: str | None = 'Snapshotting...',
                debug=False, overwrite: bool = True, compressors='auto', **kwargs):
    """The body of snapshot(): `compressors` is zarr's argument of create_array, _SNAPSHOT_COMPRESSOR (zstd level -1) for a
    snapshot (a temporary) and 'auto' (zarr's default, zstd level 0) for the write of Batches.archive (an export)."""
    # call the function without data arguments to only open existing store
    if len(args) > 0 and write_wanted(store, storage_options, overwrite):
        _save(*args, store=store, storage_options=storage_options, caption=caption,
              debug=debug, compressors=compressors, **kwargs)
    # Release input references and worker memory before opening the result
    import gc
    del args, kwargs
    gc.collect()
    try:
        from dask.distributed import get_client
        get_client().run(gc.collect)
    except (ValueError, ImportError):
        pass
    # Always use -1 for open (fast parallel loading)
    return open(store=store, storage_options=storage_options,
                n_jobs=-1, debug=debug)

def save(*args, store, storage_options: dict[str, str] | None = None,
            caption: str | None = 'Saving...', debug=False,
            class_names: list[str] | None = None, wrapper: type | None = None):
    """
    Save Batch/BatchComplex dicts into one Zarr store, each burst under its own subgroup.

    Parameters
    ----------
    *args : dict[str, xr.Dataset]
        One or two Batch/BatchComplex dicts to save. Each maps burst ID to Dataset.
        Two args = interleaved save (e.g., phase + correlation).
    store : str or zarr.storage.Store
        Path to the store directory or a Zarr storage object: a folder or a cloud storage.
        zarr.storage.MemoryStore is not intended for it and not supported: it belongs to the memory of one process, and the
        dask workers are other processes.
    storage_options : dict[str, str], optional
        Storage options for cloud stores. Lazy data are written to s3:// and gs:// with the credentials of the environment: a
        key or a token among the options raises.
    caption : str, optional
        The text of the progress bar. Default is 'Saving...'.
    debug : bool, optional
        If True, print debug information. Default is False.

    class_names : list[str], optional
        The classes recorded in the store, one per arg (a Stack saves its per-burst Datasets as 'Stack').
        Default: the type names of the args.
    wrapper : type, optional
        The class that holds the args (Batches), recorded in the store so that it is opened as that class. Default None.

    Notes
    -----
    Uses dask.array.store() to write arrays with shared upstream computation.
    Interleaved outputs from the same burst are written together to avoid
    duplicate computation.

    A local store is written into a folder beside the old store and renamed over it when it is complete. The data may be
    read from the store they replace, and a failed or interrupted call leaves the old store as it was; both stores take
    disk space meanwhile. A killed process (a restarted kernel) cannot remove its folder, '<store>.<id>.tmp': delete it by hand.
    An object store (s3://, gs://) and a Zarr storage object have no rename: the old store is
    replaced at the start, so data read from it are lost and a failed call leaves an incomplete store.
    """
    return _save(*args, store=store, storage_options=storage_options, caption=caption, debug=debug,
                 class_names=class_names, wrapper=wrapper)

def _save(*args, store, **kwargs):
    """The body of save() and of snapshot()'s write, with the arguments of _write_store(): the store replaces the old one when
    it is complete (see _replaced_store)."""
    import os
    with _replaced_store(os.fspath(store) if isinstance(store, os.PathLike) else store) as path:
        _write_store(*args, store=path, **kwargs)

def _write_store(*args, store, storage_options: dict[str, str] | None = None,
            caption: str | None = 'Saving...', debug=False,
            class_names: list[str] | None = None, wrapper: type | None = None,
            compressors='auto', root_attrs: dict | None = None):
    """Write the data and the metadata of a store: `compressors` is zarr's argument of create_array, 'auto' (zarr's
    default, zstd level 0) for save() and _SNAPSHOT_COMPRESSOR (zstd level -1) for a snapshot; `root_attrs` are written with
    the other root attributes, before any data."""
    import warnings
    import xarray as xr
    import dask
    import dask.array as da
    import zarr
    import gc
    from dask.distributed import get_client, futures_of
    from tqdm.auto import tqdm

    interleave = len(args) > 1

    # All args must be dicts (Batch/BatchComplex are dict subclasses)
    datas = {}
    if interleave:
        for idx, arg in enumerate(args):
            if not isinstance(arg, dict):
                raise ValueError(f'Interleaved save: arg {idx} is {type(arg).__name__}, expected Batch dict')
            for k, v in arg.items():
                datas[f'i{idx}_{k}'] = v
    else:
        if not isinstance(args[0], dict):
            raise ValueError(f'Expected Batch dict, got {type(args[0]).__name__}')
        datas.update(args[0])
    if not datas:
        raise ValueError('save: the batch holds no bursts')

    for grp, ds in datas.items():
        packed = {v: _bytes_stored(ds[v], v) for v in ds.data_vars if ds[v].dtype.kind == 'V'} if isinstance(ds, xr.Dataset) else {}
        if packed:
            datas[grp] = ds.assign(packed)

    # THE LAZY STRINGS OF AN OPENED STORE (burst, startTime, ...), read here in one compute. The lazy variables
    # are written through TensorStore, which has no string type; these are written directly, as the first save
    # wrote them.
    text = [(grp, v) for grp, ds in datas.items() if isinstance(ds, xr.Dataset) for v in ds.data_vars
            if hasattr(ds[v].data, 'dask') and ds[v].dtype.kind not in 'biufc']
    if text:
        values = dask.compute(*[datas[grp][v].data for grp, v in text])
        for (grp, v), value in zip(text, values):
            datas[grp] = datas[grp].assign({v: datas[grp][v].copy(data=value)})
        del values

    # Check if store is a string path or a store object
    is_store_object = not isinstance(store, str)

    # a protocol or an option the writer of the lazy data cannot serve raises here, before an old store is replaced
    if not is_store_object and any(hasattr(ds[v].data, 'dask') for ds in datas.values() for v in ds.data_vars):
        _store_path_to_kvstore(store, storage_options)
    root = zarr.group(store=store, zarr_format=3, overwrite=True, storage_options=storage_options)
    root.attrs['__class__'] = list(class_names) if class_names is not None else [
        type(arg).__name__ for arg in args
    ]
    if wrapper is not None:
        root.attrs['__wrapper__'] = wrapper.__name__
    if root_attrs:
        root.attrs.update(root_attrs)

    # Group datasets by burst (keeping interleaved pairs together for shared computation)
    burst_groups = {}  # burst_id -> [(grp, ds), ...]
    for grp, ds in datas.items():
        burst_id = grp.split('_', 1)[1] if interleave else grp
        burst_groups.setdefault(burst_id, []).append((grp, ds))

    burst_ids = list(burst_groups.keys())

    # Get dask distributed client (if available)
    try:
        _client = get_client()
    except ValueError:
        _client = None

    # Process all bursts together
    pbar = tqdm(desc=caption.ljust(25), total=0)  # set total after path selection

    # Prepare zarr targets for dask arrays
    sources = []
    targets = []
    grp_info = []  # Track (grp, ds, grp_store) for metadata writing

    for burst_id in burst_ids:
        for grp, ds in burst_groups[burst_id]:
            # Create zarr group for this dataset
            if is_store_object:
                grp_path = grp
                grp_store = store
            else:
                grp_path = None
                grp_store = f'{store}/{grp}'

            # Initialize the group structure
            ds_grp = zarr.group(store=grp_store, path=grp_path, zarr_format=3, overwrite=True, storage_options=storage_options)
            grp_info.append((grp, ds, grp_store))

            for var_name in ds.data_vars:
                da_xr = ds[var_name]
                # Get dimension names for zarr v3 metadata
                dim_names = list(da_xr.dims)
                fill_value = _zarr_fill_value(da_xr)
                if hasattr(da_xr.data, 'dask'):
                    chunks = da_xr.data.chunksize
                    z = ds_grp.create_array(
                        var_name,
                        shape=da_xr.shape,
                        chunks=chunks,
                        dtype=da_xr.dtype,
                        dimension_names=dim_names,
                        overwrite=True,
                        compressors=None if _BYTES_ATTR in da_xr.attrs else compressors,
                        fill_value=0 if fill_value is None else fill_value,
                    )
                    # THE VARIABLE'S OWN ATTRIBUTES: the metadata pass below
                    # drops every data_var and writes coordinates only, so a
                    # variable that is not stamped here loses them -- and
                    # actual_range among them, which a reader needs.
                    if da_xr.attrs:
                        z.attrs.update(_json_attrs(da_xr.attrs))
                    sources.append(da_xr.data)
                    if not is_store_object:
                        # ANY rank, not just 3D: TensorStore serialises
                        # concurrent chunk writes itself, and that is what a
                        # plain zarr target lacks. It needs a URI to open, so
                        # the only case it cannot serve is a store OBJECT --
                        # commonly a cloud-fs driver, which has no path to
                        # hand it.
                        targets.append(_make_ts_target(z, store, var_name, group_path=grp,
                                                        storage_options=storage_options))
                    else:
                        targets.append(z)
                else:
                    # Non-dask array - write directly with dimension_names; the same Zarr fill_value
                    # as a dask one (_zarr_fill_value), never zarr's default 0
                    _z = ds_grp.create_array(
                        var_name,
                        data=np.asarray(da_xr.data),
                        chunks=da_xr.shape,
                        dimension_names=dim_names,
                        overwrite=True,
                        compressors=None if _BYTES_ATTR in da_xr.attrs else compressors,
                        **({} if fill_value is None else {'fill_value': fill_value}),
                    )
                    if da_xr.attrs:
                        _z.attrs.update(_json_attrs(da_xr.attrs))

    # Write dask arrays to zarr in memory-controlled batches.
    # Each batch slice goes to da.store as built; the scheduler optimizes (and culls) the merged graph of the arrays
    # stored together.
    if sources:
        if _client is not None:
            n_workers = max(len(_client.nthreads()), 1)
        else:
            n_workers = 1

        idx_2d = [i for i, s in enumerate(sources) if s.ndim < 3]
        # the grids of one chunk along dates or pairs are written in one pass, the others in batches of dates or pairs
        idx_merged = [i for i, s in enumerate(sources) if s.ndim >= 3 and s.chunksize[0] == s.shape[0]]
        idx_3d = [i for i, s in enumerate(sources) if s.ndim >= 3 and s.chunksize[0] != s.shape[0]]
        # the bursts can have different numbers of dates: the batches run to the largest
        n_pairs = max((sources[i].shape[0] for i in idx_3d), default=0)

        if debug:
            print(f'DEBUG save: {len(sources)} sources, 2D={len(idx_2d)}, one chunk along dates={len(idx_merged)}, '
                  f'in batches={len(idx_3d)}, n_pairs={n_pairs}')
            for i, s in enumerate(sources):
                print(f'  source[{i}]: ndim={s.ndim}, shape={s.shape}, '
                      f'chunks={s.chunks if hasattr(s, "chunks") else "N/A"}')

        # LOCK ONLY WHERE WE FELL BACK TO A PLAIN ZARR ARRAY. The array is
        # created with a single uniform `chunksize`, while dask chunks may be
        # IRREGULAR -- a 4088-wide axis split for a memory budget gives 66s
        # with 65s among them. From the first odd block on, every dask block
        # straddles two zarr chunks, so two of them read-modify-write the same
        # chunk at once; unlocked, one loses and the region it should have
        # written reads back as the fill value. Silent, because that fill is
        # NaN and NaN is a legitimate value for these rasters.
        #
        # TensorStore handles exactly this, so with a path store nothing needs
        # locking whatever the rank.
        _lock = bool(is_store_object)
        if idx_merged:
            # ONE PASS FOR BOTH GROUPS: the grids without dates can come from the same calculation as the ones of one chunk along dates
            # (the planes and `fit` of one model), which two passes would run twice
            idx_2d, idx_merged = [], sorted(idx_2d + idx_merged)
        if idx_2d:
            # HANDED OVER AS BUILT. `dask.optimize` rewrites each
            # collection into a self-contained graph, and a layer feeding
            # SEVERAL outputs is fused into every one of them -- so a
            # computation whose results are split into more than one variable
            # is executed once per variable. `da.store` computes the arrays
            # together and the scheduler optimises the merged graph, which is
            # where the optimisation belongs. dask says as much of calling it
            # by hand: "in most cases you shouldn't need to call this function
            # directly".
            da.store([sources[i] for i in idx_2d],
                     [targets[i] for i in idx_2d], lock=_lock)

        def write(store_arr, step):
            """Compute the lazy writes of one pass, step(finished now, finished, all) shows them in the bar; the writes a failure
            or an interrupt leaves are cancelled."""
            if _client is None:
                dask.compute(store_arr)
                step(1, 1, 1)
                return
            all_futures = futures_of(_client.persist(store_arr))
            n_done = 0
            try:
                for batch in dask.distributed.as_completed(all_futures, with_results=False).batches():
                    for f in batch:
                        if f.status == 'error':
                            raise f.exception()
                        f.cancel()
                    n_done += len(batch)
                    step(len(batch), n_done, len(all_futures))
            finally:
                _client.cancel([f for f in all_futures if not f.cancelled()])

        if idx_merged:
            # 1D chunks: single pass, scheduler pipelines optimally. The arrays go to da.store as built, as the
            # 2D ones above: dask.optimize by hand computed a layer feeding several variables once per variable
            store_arr = da.store([sources[i] for i in idx_merged], [targets[i] for i in idx_merged],
                                 lock=_lock, compute=False)

            def count(n, done, total):
                pbar.total = total
                pbar.update(n)
            write(store_arr, count)
            del store_arr
        # 2D chunks: batch by pairs, same pipeline as 1D per batch; a batch holds the sources that still have pairs there.
        # A batch is made of whole chunks along the pairs: a chunk divided between batches is computed again in each of them
        chunk_pairs = max((sources[i].chunksize[0] for i in idx_3d), default=1)
        batch_pairs = -(-n_workers // chunk_pairs) * chunk_pairs
        pbar.total += (n_pairs + batch_pairs - 1) // batch_pairs
        for k in range(0, n_pairs, batch_pairs):
            idx = [i for i in idx_3d if sources[i].shape[0] > k]
            store_arr = da.store([sources[i][k:k + batch_pairs] for i in idx], [targets[i] for i in idx],
                                 lock=_lock, compute=False,
                                 regions=[(slice(k, min(k + batch_pairs, sources[i].shape[0])),) for i in idx])
            write(store_arr, lambda n, done, total: pbar.set_postfix_str(f'{done}/{total}'))
            del store_arr
            pbar.set_postfix_str('')
            pbar.update(1)

    with warnings.catch_warnings():
        # zarr's 'Consolidated metadata is currently not part in the Zarr format 3 specification' (a ZarrUserWarning, zarr/api/
        # asynchronous.py consolidate_metadata), issued by the consolidated to_zarr of each group and by the consolidation of the
        # store: expected, the store is written with consolidated metadata; and zarr's 'Object at .DS_Store is not recognized as a
        # component of a Zarr hierarchy' (a ZarrUserWarning, zarr/core/group.py), issued by the consolidation for a .DS_Store
        # file that macOS Finder or Spotlight writes into the store: expected, it is not part of the store
        warnings.filterwarnings('ignore', message='Consolidated metadata is currently not part in the Zarr format 3 specification',
                                category=UserWarning)
        warnings.filterwarnings('ignore', message=r'Object at \.DS_Store is not recognized as a component of a Zarr hierarchy',
                                category=UserWarning)
        # Write xarray metadata (coords, attrs) AFTER data is written
        for grp, ds, grp_store in grp_info:
            ds_clean = ds.copy()
            for v in list(ds_clean.data_vars):
                ds_clean = ds_clean.drop_vars(v)
            # THE VARIABLE ORDER, which a Zarr group does not keep: it lists its arrays sorted or in the order they
            # come back, which differs between two opens of one store. Stack.to_dataframe() takes its columns by
            # position (the per-date variables after BPR), so open() restores this order.
            ds_clean.attrs[_DATA_VARS_ATTR] = [str(v) for v in ds.data_vars]
            # the time attributes of the group and of its coordinates are written as _json_attrs writes them (int64 ns, names under _TIME_ATTRS)
            ds_clean.attrs = _json_attrs(ds_clean.attrs)
            for coord in ds_clean.coords:
                ds_clean[coord].encoding.pop('chunks', None)
                ds_clean[coord].attrs = _json_attrs(ds_clean[coord].attrs)
            if is_store_object:
                # consolidated=True consolidates the root here, which declares the groups still to be written complete
                ds_clean.to_zarr(store=store, group=grp, mode='a', consolidated=False, zarr_format=3)
            else:
                ds_clean.to_zarr(store=grp_store, mode='a', consolidated=True, zarr_format=3, storage_options=storage_options)

        # idx_3d / idx_2d exist only when there were dask arrays to write: a numpy-backed batch has none
        del sources, targets, grp_info
        pbar.close()

        # consolidate metadata for the groups in the store
        zarr.consolidate_metadata(root.store_path, zarr_format=3)
    del datas, burst_groups

    gc.collect()
    try:
        client = get_client()
        client.run(gc.collect)
    except ValueError:
        pass

def open(store: str, storage_options: dict[str, str] | None = None,
            caption: str | None = 'Opening...', n_jobs: int = -1, debug=False, **kwargs):
    """
    Load a Zarr store created by save(...).

    Parameters
    ----------
    store : str | zarr.storage.Store
        Path to the store (directory) or a Zarr storage object: a folder or a cloud storage.
        zarr.storage.MemoryStore is not intended for it and not supported: it belongs to the memory of one process, and the
        dask workers are other processes.
    storage_options : dict[str, str], optional
        Storage options for the store.
    caption : str, optional
        Caption for the progress bar. Default is 'Opening...'.
    n_jobs : int, optional
        Number of parallel jobs to use for opening. Default is -1 (use all available cores).
    debug : bool, optional
        If True, print debug information and use sequential backend. Default is False.

    Returns
    -------
    Batch, Batches or Table
    """
    import os
    import dask
    import zarr
    import xarray as xr
    import joblib
    from tqdm.auto import tqdm

    # Check if store is a string path or a store object
    # a plain local path that does not exist is a missing file, not an incomplete store
    if isinstance(store, str) and '://' not in store and not os.path.exists(store):
        raise FileNotFoundError(f'open {store!r}: no such path')

    try:
        # one read of the root's consolidated metadata: the tree holds every group's metadata in memory;
        # chunks={} keeps each variable's stored zarr chunks ('auto' re-splits or merges them)
        dt = xr.open_datatree(store, engine='zarr', consolidated=True, zarr_format=3, chunks={},
                              backend_kwargs={'storage_options': storage_options})
    except (ValueError, KeyError, FileNotFoundError) as e:
        raise ValueError(f'open {store!r}: no readable consolidated metadata (zarr.json); the store is incomplete '
                         f'or not zarr, save it again') from e
    from .Batch import Batch
    from .BatchComplex import BatchComplex
    from .BatchUnit import BatchUnit
    from .BatchWrap import BatchWrap
    from .Stack import Stack
    _class_map = {
        'Batch': Batch, 'BatchComplex': BatchComplex,
        'BatchUnit': BatchUnit, 'BatchWrap': BatchWrap,
        'Stack': Stack,
    }

    def _resolve(name):
        # Never default silently: an unknown name falling back to Batch
        # downgrades a stored Stack and only surfaces at the next method call.
        cls = _class_map.get(name.rsplit('.', 1)[-1])
        if cls is None:
            raise TypeError(
                f"Unknown stored class {name!r} in {store!r}. "
                f"Known: {sorted(_class_map)}."
            )
        return cls

    if dt.attrs.get('__class__') == ['Table']:
        # a Table alone: its parts stay lazy, an incomplete table is refused
        from .Table import Table
        return Table(Table._lazy(*_open_table(store, dt.attrs, storage_options)), dt.attrs[_GEOMETRY_ATTR],
                     dt.attrs[_UNITS_ATTR])
    classes = [_resolve(c) for c in dt.attrs.get('__class__')]
    interleave = len(classes) > 1

    def _build(cls, dss_):
        """The stored class over the opened datasets. A BatchUnit or BatchWrap holds float grids only;
        a store saved before that rule with other grids (unwrap2d's uint16 conncomp was a
        BatchUnit) is read as a plain Batch, with a WARNING, instead of failing to open."""
        if cls in (BatchUnit, BatchWrap):
            from .BatchCore import BatchCore
            bad = sorted({str(n) for n, dt in BatchCore._named_dtypes(dss_) if dt.kind != 'f'})
            if bad:
                print(f'WARNING: open {store!r}: stored {cls.__name__} {", ".join(bad)} is not float; '
                      f'read as Batch. Save it again to store it as Batch.', flush=True)
                return Batch(dss_)
        return cls(dss_)
    groups = list(dt.children)
    # THE STORED COORDINATE ORDER: the 'coordinates' attribute xarray writes on each group (and pops on
    # decode), read from the consolidated metadata; nothing is added to the store
    stored_coords = {grp: str(dt[grp].attrs.get('coordinates') or '').split() for grp in groups}

    joblib_backend = 'sequential' if debug else 'threading'

    def _load_grp(grp):
        import uuid
        import dask.array as da
        import rioxarray
        # the group from the consolidated tree, read once by the open above: no metadata file per group; a copy,
        # so the attributes popped below are not the tree's
        ds = dt[grp].to_dataset(inherit=False).copy(deep=False)
        # the time attributes save() wrote as int64 nanoseconds: restored as datetime64[ns] / timedelta64[ns], the reserved name removed,
        # on the group, its variables and its coordinates
        for attrs in [ds.attrs, *[ds.variables[v].attrs for v in ds.variables]]:
            for name, dtype in attrs.pop(_TIME_ATTRS, {}).items():
                attrs[name] = np.array(attrs[name], dtype=np.int64).astype(dtype)[()]
        packed = {v: _bytes_opened(ds.variables[v]) for v in ds.data_vars if _BYTES_ATTR in ds.variables[v].attrs}
        if packed:
            ds = ds.assign(packed)
        # the variable order save() wrote; a store saved before it has none and keeps the listing order
        order = ds.attrs.pop(_DATA_VARS_ATTR, None)
        note = None
        if order is not None:
            names = [v for v in order if v in ds.data_vars]
            extra = [v for v in ds.data_vars if v not in order]
            if len(names) < len(order) or extra:
                note = (f'group {grp!r}: the stored variable order names {sorted(set(order) - set(names))} '
                        f'that the group does not hold and misses {extra}, which are placed last')
            names += extra
            if list(ds.data_vars) != names:
                ds = ds.drop_vars(list(ds.data_vars)).assign({v: ds.variables[v] for v in names})
        # Unique dask layer to separate different opens of the same zarr.
        # NOTE: The underlying open_dataset keys are deterministic from the
        # path. If the zarr was overwritten between opens, the scheduler may
        # serve stale cached source reads. This is mitigated by:
        # 1. save() calls gc.collect + client.run(gc.collect) to release old futures
        # 2. map_blocks identity prevents downstream key collisions
        # 3. Stale source reads only occur if old futures survive gc — rare in practice
        # Note: xr.open_zarr keys are deterministic from the path.
        # Stale cache collisions are mitigated by save()'s gc.collect cleanup.
        # restore rioxarray CRS from spatial_ref coordinate/variable if present
        # read from a skeleton of the group (utils_xarray.crs_of): the accessor cached in the Dataset itself would hold it
        # and its data in a reference cycle
        from .utils_xarray import crs_of, write_crs
        if crs_of(ds) is None:
            # check both coords and data_vars for spatial_ref
            spatial_ref_var = None
            if 'spatial_ref' in ds.coords:
                spatial_ref_var = ds.coords['spatial_ref']
            elif 'spatial_ref' in ds.data_vars:
                spatial_ref_var = ds.data_vars['spatial_ref']
            if spatial_ref_var is not None:
                spatial_ref_attrs = spatial_ref_var.attrs
                crs_wkt = spatial_ref_attrs.get('crs_wkt') or spatial_ref_attrs.get('spatial_ref')
                if crs_wkt:
                    ds = write_crs(ds, crs_wkt)
        # xr.open_zarr does not preserve coordinate ordering — reorder to
        # match the dimension order of data variables so that downstream
        # code (e.g. plot.scatter) picks the correct default axis.
        # Zero-cost: reuses same dask arrays, only rebuilds metadata.
        # A FIXED ORDER, the same on every open: the store lists its members in the order they come back,
        # which differs between two opens of one store. Dimension coordinates in the first grid's dimension
        # order, other dimensions by name; then the other coordinates in the stored order, the rest by name.
        dim_order = []
        for vname in ds.data_vars:
            if ds[vname].ndim >= 2:
                dim_order = list(ds[vname].dims)
                break
        if ds.coords:
            dim_order += sorted((d for d in ds.dims if d not in dim_order), key=str)
            dim_coords = [c for c in dim_order if c in ds.coords]
            rest = [c for c in ds.coords if c not in set(dim_order)]
            stored = [c for c in stored_coords.get(grp, []) if c in rest]
            non_dim_coords = stored + sorted((c for c in rest if c not in stored), key=str)
            ordered = dim_coords + non_dim_coords
            if list(ds.coords) != ordered:
                # the Variable objects themselves: a (dims, data, attrs) tuple would drop the stored encoding
                new_vars = {v: ds.variables[v] for v in ds.data_vars}
                new_coords = {c: ds.variables[c] for c in ordered}
                ds = xr.Dataset(new_vars, coords=new_coords, attrs=ds.attrs)
        return grp, ds, order is not None, note

    with progressbar_joblib.progressbar_joblib(tqdm(desc=caption.ljust(25), total=len(groups))) as progress_bar:
        results = joblib.Parallel(n_jobs=n_jobs, backend=joblib_backend)(joblib.delayed(_load_grp) (grp) for grp in groups)
    dss = {grp: ds for grp, ds, _, _ in results}
    unordered = [grp for grp, _, ordered, _ in results if not ordered]
    if unordered:
        print(f'WARNING: open {store!r}: {len(unordered)} of {len(groups)} group(s) store no variable order (saved '
              f'before save() wrote it), so their variables come in the order the store lists them, which can '
              f'differ between two opens. Stack.to_dataframe() takes its columns by that order and can fail or '
              f'take the wrong ones. Save the snapshot again to fix it.', flush=True)
    for _, _, _, note in results:
        if note is not None:
            print(f'WARNING: open {store!r}: {note}.', flush=True)
    del results

    # Read chunks exactly as stored in zarr — no rechunking.
    # The zarr chunks match what was computed and stored by save().

    if interleave:
        # unpack interleaved datasets and return as Batches for chaining
        from .Batches import Batches
        batches = []
        for idx, cls in enumerate(classes):
            prefix = f'i{idx}_'
            batch_dss = {k[len(prefix):]: v for k, v in dss.items() if k.startswith(prefix)}
            batches.append(_build(cls, batch_dss))
        return Batches(batches)
    result = _build(classes[0], dss)
    wrapper_name = dt.attrs.get('__wrapper__')
    if wrapper_name is not None:
        from .Batches import Batches
        _wrapper_map = {'Batches': Batches}
        wrapper_cls = _wrapper_map.get(wrapper_name.rsplit('.', 1)[-1])
        if wrapper_cls is not None:
            return wrapper_cls((result,))
    return result
