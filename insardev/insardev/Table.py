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
from __future__ import annotations
import numpy as np

# the row index of the table: partition x _ROWS + the row's number in its partition
_ROWS = 10**9

# the heights above and below the DEM (m) that the footprints of a converted table cover
_FOOTPRINT_HEIGHT = 1000.0

# the rows of one block of the date columns, megabytes of one float64 (dates, rows) array
_DATES_MB = 4

# the model's variables that become columns as they are, in the table's order
_PLANES = ('level', 'conncomp', 'velocity', 'height', 'coherence', 'rmse')


class _Rows:
    """`table.loc` and `table.cx`: the frame's own indexer; rows of the whole table come back as a Table."""

    def __init__(self, table, name):
        self._table, self._name = table, name

    def __getitem__(self, key):
        return self._table._same(getattr(self._table._frame, self._name)[key])


class Table:
    """
    The solved pixels of a model as a table of points: a GeoPandas frame, lazy (dask-geopandas) or computed, and the
    radar geometry of its bursts.

        table = stack.to_table(model)
        table = stack.to_table(model, dates=True)
        table.displacement_los(units='mm').to_geopackage('insardev.gpkg')

    Every attribute and method of the frame is available on the table (`table.x`, `table.velocity`, `table[dates]`,
    `table.to_parquet(...)`) and returns what GeoPandas returns; `table.frame` is the frame itself. Rows of the whole
    table (`table[mask]`, `table.loc[rows]`, `table.cx[x0:x1, y0:y1]`, `table.copy()`) are a Table again.

    One row per solved pixel of a burst (its `velocity` is a number); a pixel that two bursts solve has a row in each.
    The index is one int64 per row, unique and the same lazy and computed: the partition x 1,000,000,000 + the row's
    number in its partition, and a partition is one chunk of a burst of the stack, so the table with and without dates
    has the same rows under the same labels. The lazy table builds only the partitions that a label, a range of labels
    or a region names:
        table.loc[2_000_000_005].compute()
        table.cx[x0:x1, y0:y1].compute()
    """

    def __init__(self, frame, geometry, units='rad'):
        """
        Parameters
        ----------
        frame : geopandas.GeoDataFrame or dask_geopandas.GeoDataFrame
            The rows.
        geometry : dict
            {burst: the numbers of its radar geometry}, as Stack.to_table() reads them from the stack.
        units : str, optional
            The units of the values: 'rad' (default), or 'm' or 'mm' once displacement_los() has converted them.

        Examples
        --------
        >>> table = Table(frame, geometry)
        """
        self._frame = frame
        self._geometry = geometry
        self._units = units

    @property
    def frame(self):
        """The GeoPandas frame of the table, lazy or computed.

        >>> table.frame"""
        return self._frame

    def __getattr__(self, name):
        # the frame's own attributes and methods. A private name is the table's (copy and pickle ask for them before the frame is
        # set), and `expr` is what dask takes a collection by: the table is none (__dask_graph__)
        if name.startswith('_') or name == 'expr':
            raise AttributeError(name)
        return getattr(self._frame, name)

    def __getitem__(self, key):
        return self._same(self._frame[key])

    def __iter__(self):
        return iter(self._frame)

    def __len__(self):
        return len(self._frame)

    def __repr__(self):
        return repr(self._frame)

    def _same(self, out):
        """`out` as a Table when it is rows of the whole table (the frame's type and columns), else as it is."""
        if type(out) is type(self._frame) and list(out.columns) == list(self._frame.columns):
            return Table(out, self._geometry, self._units)
        return out

    @property
    def loc(self):
        """Rows by their labels, as the frame's `loc`.

        >>> table.loc[2_000_000_005]"""
        return _Rows(self, 'loc')

    @property
    def cx(self):
        """Rows inside a box of map coordinates, as the frame's `cx`.

        >>> table.cx[x0:x1, y0:y1]"""
        return _Rows(self, 'cx')

    def copy(self):
        """A copy of the table.

        >>> table.copy()"""
        return Table(self._frame.copy(), self._geometry, self._units)

    def _is_lazy(self) -> bool:
        import dask
        return dask.is_dask_collection(self._frame)

    def __dask_graph__(self):
        """The refusal of dask.compute() and dask.persist() on a lazy table (BatchCore.__dask_graph__); None when it is computed."""
        if self._is_lazy():
            raise TypeError('ERROR: dask cannot compute a Table: use its compute()')

    @staticmethod
    def _lazy(parts, meta, footprints, divisions):
        """The lazy frame of the delayed `parts` (each returns a GeoDataFrame with its index): `meta` its empty frame,
        `footprints` one rectangle per part (the frame's spatial_partitions) or None, `divisions` those of its index."""
        import dask.dataframe as dd
        import dask_geopandas  # noqa: F401  (registers the GeoDataFrame collection of a geopandas meta)
        frame = dd.from_delayed(parts, meta=meta, divisions=divisions, verify_meta=False)
        if footprints is not None:
            frame.spatial_partitions = footprints
        return frame

    @staticmethod
    def _join_categories(frames, name):
        """The parts with one dtype of the category column `name`: the categories of all the parts."""
        columns = [frame[name].astype('category') for frame in frames]
        if any(column.dtype != columns[0].dtype for column in columns):
            # a part without categories (no rows, all NaN) has no type for them either
            found = [column.cat.categories for column in columns if len(column.cat.categories)] or [columns[0].cat.categories]
            categories = found[0].append(found[1:]).unique()
            columns = [column.cat.set_categories(categories, ordered=False) for column in columns]
        return [frame.assign(**{name: column}) for frame, column in zip(frames, columns)]

    @staticmethod
    def _concat(frames, meta):
        """The computed parts as one geopandas GeoDataFrame with the dtypes and the CRS of meta. A category column keeps the
        categories of the parts: those of meta may be unknown."""
        import pandas as pd
        if not len(frames):
            return meta.copy()
        dtypes = {name: dtype for name, dtype in meta.dtypes.items() if name != meta.geometry.name}
        frames = list(frames)
        for name in [name for name, dtype in dtypes.items() if isinstance(dtype, pd.CategoricalDtype)]:
            frames = Table._join_categories(frames, name)
            del dtypes[name]
        table = pd.concat(frames).astype(dtypes)
        if table.crs is None:
            table = table.set_crs(meta.crs)
        return table

    def compute(self) -> Table:
        """
        Compute the table: its partitions are held in the worker memory, with the progress shown, and gathered into one
        geopandas GeoDataFrame. A computed table comes back as it is.

        Returns
        -------
        Table
            The table with a geopandas GeoDataFrame.

        Examples
        --------
        >>> table = stack.to_table(model, dates=True).compute()
        """
        import dask
        from .utils_dask import progress_persisted

        if not self._is_lazy():
            return self
        parts = dask.persist(*self._frame.to_delayed())
        progress_persisted(parts, desc='Computing Table...'.ljust(25))
        return Table(Table._concat(dask.compute(*parts), self._frame._meta), self._geometry, self._units)

    def snapshot(self, store: str | None = None, storage_options: dict[str, str] | None = None,
                 debug: bool = False, overwrite: bool = True) -> Table:
        """
        Save the table to a store and return it opened, lazy.

        The rows are written as GeoParquet files in the store's folder table.parquet, one per partition, by the workers
        that compute them; the bursts' geometry is kept with them, so the opened table converts as this one.
        Stack().snapshot(store) opens the store later.

        Parameters
        ----------
        store : str
            The path of the store, a folder. A local store is written beside the old one and replaces it when it is complete;
            the store of a URL has no rename and is replaced at the start.
        storage_options : dict, optional
            Storage options of a cloud store.
        debug : bool, optional
            Print debug information. Default False.
        overwrite : bool, optional
            True (default) replaces an existing store; False keeps a complete one and returns it opened.

        Returns
        -------
        Table
            The stored table, lazy.

        Examples
        --------
        >>> table = table.snapshot('fit1d_table')
        >>> table = Stack().snapshot('fit1d_table')
        """
        import os
        from . import utils_io

        if isinstance(store, os.PathLike):
            store = os.fspath(store)
        if not isinstance(store, str):
            raise ValueError('snapshot(): a Table needs the path of a folder store')
        if utils_io.write_wanted(store, storage_options, overwrite):
            frame = self._frame
            if self._is_lazy():
                parts, meta, footprints = frame.to_delayed(), frame._meta, frame.spatial_partitions
                divisions = tuple(None if d is None else int(d) for d in frame.divisions)
            else:
                # a computed table is one part; without rows it keeps its columns
                parts, meta, footprints = [frame], frame.iloc[:0], None
                divisions = (int(frame.index[0]), int(frame.index[-1])) if len(frame) else (0, 0)
            attrs = utils_io._table_attrs(len(parts), divisions, footprints)
            attrs[utils_io._GEOMETRY_ATTR] = self._geometry
            attrs[utils_io._UNITS_ATTR] = self._units
            with utils_io._replaced_store(store) as path:
                utils_io._save_table(parts, meta, attrs, path, storage_options)
        return utils_io.open(store=store, storage_options=storage_options, n_jobs=-1, debug=debug)

    @staticmethod
    def _stack_geometry(stack, keys) -> dict:
        """{burst: the numbers of its radar geometry} of the bursts `keys` of the stack: what turns their heights into metres
        and moves the table's points, plain values that a store keeps. `values` are the per-burst numbers of the reference
        date, or of the date of the smallest baseline when the reference date is not in the stack; `centre` is the constant
        the fits take for elevation_phase()."""
        from . import utils_geometry as ug
        from .Batch import Batch, _computed, _crs_wkt, _ele_midpoint

        transform = stack.transform()
        names = ug.SCALARS + ('BPR', 'ref_height')
        missing = [key for key in keys if key not in transform]
        if missing:
            raise KeyError(f"to_table(): the stack has no burst {', '.join(map(str, missing))}")
        bursts = Batch({key: transform[key] for key in keys})
        for key, ds in bursts.items():
            missing = [name for name in names if name not in ds.variables]
            if missing:
                raise KeyError(f"to_table(): no {missing[0]} of burst {key} in the stack")
        centre = Batch._elevation_phase_approximate(bursts)
        out = {}
        for key, ds in bursts.items():
            values = {name: np.ravel(value) for name, value in _computed(ds, names).items()}
            i = int(np.argmin(np.abs(values['BPR'].astype(np.float64))))
            h_ref, dem_mode = ug._ref_mode(values['ref_height'])
            scalars = {name: values[name][i if values[name].size > 1 else 0].item() for name in ug.SCALARS}
            out[key] = dict(values=scalars, crs=_crs_wkt(ds), h_ref=float(h_ref), dem_mode=bool(dem_mode),
                            h_attr=float(_ele_midpoint(ds, key, 'to_table()') or 0.0), centre=float(centre[key]))
        return out

    @staticmethod
    def _meta(planes, dates, crs):
        """The empty GeoDataFrame of the table: its columns, in order, and their dtypes. `planes` is {name: dtype} of the
        model's variables, `dates` the names of the columns per date (float32), `crs` anything geopandas takes.

        `y`, `x` (float64), `burst` (text), then what the model has of `level` and `label` (its `conncomp`), `velocity`,
        `height`, `coherence`, `rmse`; the columns per date; the point `geometry`.

        >>> m = Table._meta({'velocity': 'float32', 'conncomp': 'int8'}, ['d20181017'], 'EPSG:32633')
        >>> list(m.columns)
        ['y', 'x', 'burst', 'label', 'velocity', 'd20181017', 'geometry']
        """
        import geopandas as gpd
        import pandas as pd
        cols = [('y', np.float64), ('x', np.float64), ('burst', str)]
        cols += [('label' if name == 'conncomp' else name, planes[name]) for name in _PLANES if name in planes]
        cols += [(name, np.float32) for name in dates]
        df = pd.DataFrame({name: pd.Series(dtype=dtype) for name, dtype in cols})
        return gpd.GeoDataFrame(df, geometry=gpd.GeoSeries([], crs=crs), crs=crs)

    @staticmethod
    def _solved(velocity):
        """The solved pixels of a block: the mask of its finite `velocity`."""
        return np.isfinite(velocity)

    @staticmethod
    def _rows(mask, planes):
        """The values of the pixels of `mask` of one block of the model: {name: (pixels,)}."""
        return {name: np.asarray(plane)[mask] for name, plane in planes.items()}

    @staticmethod
    def _dated(names):
        """{name: its date} of the names of date columns among `names`: `d` and YYYYMMDD of a calendar date, as TRE names them.

        >>> Table._dated(['velocity', 'd20181017', 'd20181345', 'dates'])
        {'d20181017': np.datetime64('2018-10-17')}
        """
        import datetime
        out = {}
        for name in names:
            if isinstance(name, str) and len(name) == 9 and name[0] == 'd' and name[1:].isdigit():
                try:
                    out[name] = np.datetime64(datetime.date(int(name[1:5]), int(name[5:7]), int(name[7:9])))
                except ValueError:
                    pass
        return out

    @staticmethod
    def _series(planes, frame):
        """(values, movement), (dates, pixels) float32 radians in the model's sign: the date values of the solved pixels and the movement
        of the model from the first date, movement[d] = velocity dt[d] + path[d] - path[0] (the path of the model's `fit`,
        utils_fit1d.movement_path()). A value is the movement and what the pixel's own phase leaves around the model on the date
        (the model's `phase`, its bytes read as the path's are: utils_spiht.spiht_series()).

        `planes` are the model's values at the pixels ({name: (pixels,)}) and `frame` its dates: `dt` years since the first one, `fit`
        those of the `fit`. The pixels are computed a block at a time (`_DATES_MB`): the float64 arrays exist for one block.

        >>> from insardev.utils_spiht import spiht_write
        >>> f, c = dict(dt=np.array([0., .5]), fit=np.array([0., .5])), np.zeros(10, np.uint8)
        >>> spiht_write(np.array([0., .1]), c)
        >>> p = dict(velocity=np.array([2.], np.float32), fit=np.zeros(1, 'V10'), phase=c.view('V10'))
        >>> values, movement = Table._series(p, f)
        >>> values.round(3).tolist(), movement.round(3).tolist()
        ([[0.0], [1.100000023841858]], [[0.0], [1.0]])
        """
        from . import utils_fit1d
        from .utils_spiht import spiht_series
        n, pixels = len(frame['dt']), len(planes['velocity'])
        out, moved = np.empty((n, pixels), np.float32), np.empty((n, pixels), np.float32)
        step = max(1, int(_DATES_MB * 1024 * 1024 // (8 * max(1, n))))
        for c0 in range(0, pixels, step):
            sl = slice(c0, c0 + step)
            path = utils_fit1d.movement_path(planes['fit'][sl], frame['fit'], frame['dt'], constant=True)
            trend = np.asarray(planes['velocity'][sl], np.float64)[None] * np.asarray(frame['dt'])[:, None] + path - path[0]
            codes = np.ascontiguousarray(planes['phase'][sl])
            out[:, sl], moved[:, sl] = trend + spiht_series(codes.view(np.uint8).reshape(len(codes), -1), n), trend
        return out, moved

    @staticmethod
    def _rmse(values, frame):
        """The scatter of every series of `values` (dates, pixels) around its own line, float32 in their units:
        sqrt(sum of the squared residuals / (dates - 1)). Around a least-squares fit of a constant and a rate, the same for
        every pixel: a step and all the noise of the pixel stay in it. The dates are those the series
        has; NaN for 2 of them or fewer (the fit is exact). `frame` as in `_series`.

        >>> dt = np.arange(8) / 8
        >>> f = dict(dt=dt)
        >>> v = 3 * dt + 0.1 * np.array([1, -1, 1, -1, 1, -1, 1, -1])
        >>> Table._rmse(np.stack([v, v * np.nan], 1), f).astype(float).round(3).tolist()
        [0.104, nan]
        >>> Table._rmse(np.stack([np.where(dt == 0.5, np.nan, 3 * dt)], 1), f).round(3).tolist()
        [0.0]
        """
        dt = np.asarray(frame['dt'], np.float64)
        basis = np.stack([np.ones_like(dt), dt], axis=1)
        out = np.full(values.shape[1], np.nan, np.float32)
        step = max(1, int(_DATES_MB * 1024 * 1024 // (8 * len(dt))))
        for c0 in range(0, values.shape[1], step):
            v = values[:, c0:c0 + step].astype(np.float64)
            held = np.isfinite(v)
            # the pixels of a chunk have the same dates but for rare gaps: one fit for each pattern of dates
            patterns, which = np.unique(np.packbits(held, axis=0), axis=1, return_inverse=True)
            for k in range(patterns.shape[1]):
                at = np.flatnonzero(which.ravel() == k)
                on = held[:, at[0]]
                if on.sum() > 2:
                    r = v[np.ix_(on, at)]
                    r -= basis[on] @ (np.linalg.pinv(basis[on]) @ r)
                    out[c0 + at] = np.sqrt((r * r).sum(axis=0) / (on.sum() - 1))
        return out

    @staticmethod
    def _part(i, key, y, x, crs, mask, rows, dates=None, frame=None, compact=False):
        """Partition `i` of the table: the solved pixels (`mask`) of one chunk of burst `key`, one row each in row-major order,
        as `_meta` describes it, with its row index. `y`, `x` are the chunk's coordinate values, `rows` the model's values at
        these pixels (`_rows`), and for the columns per date `dates` their names and `frame` the model's dates (`_series`):
        the pixels of level 2 have no series of their own, their dates are NaN. The date columns hold the pixel's own date
        values, with `compact` the movement of the model alone; in both `rmse` is the scatter of the pixel's own series (`_rmse`)
        around its `fit`, in place of the model's.

        >>> pl = dict(velocity=np.array([[1., np.nan], [3., 4.]], np.float32))
        >>> ok = np.isfinite(pl['velocity'])
        >>> t = Table._part(2, 'A', np.array([10., 9.]), np.array([5., 6.]), 'EPSG:32633', ok, Table._rows(ok, pl))
        >>> t.index.tolist(), t[['y', 'x', 'burst', 'velocity']].values.tolist()
        ([2000000000, 2000000001, 2000000002], [[10.0, 5.0, 'A', 1.0], [9.0, 5.0, 'A', 3.0], [9.0, 6.0, 'A', 4.0]])
        """
        import geopandas as gpd
        import pandas as pd
        from . import utils_fit1d
        iy, ix = np.nonzero(mask)
        n = len(iy)
        planes = rows
        py, px = np.asarray(y, np.float64)[iy], np.asarray(x, np.float64)[ix]
        cols = dict(y=py, x=px, burst=pd.Series(np.full(n, key, object), dtype=str))
        cols.update({'label' if name == 'conncomp' else name: planes[name] for name in _PLANES if name in planes})
        if dates is not None:
            own = planes['level'] < 2
            # the series first: its working arrays are freed before the full table of dates is allocated
            series, moved = Table._series({name: plane[own] for name, plane in planes.items()}, frame)
            values = np.full((len(dates), n), np.nan, np.float32)
            values[:, own] = series
            del series
            if 'rmse' in cols:
                around = values - utils_fit1d.movement_path(planes['fit'], frame['fit'], frame['dt'])
                cols['rmse'] = Table._rmse(around, frame)
                del around
            if compact:
                values[:, own] = moved
            del moved
            cols.update({name: values[d] for d, name in enumerate(dates)})
        part = gpd.GeoDataFrame(pd.DataFrame(cols), geometry=gpd.points_from_xy(px, py), crs=crs)
        # the index is unnamed: a named index would be written to a file as a column
        return part.set_axis(pd.RangeIndex(i * _ROWS, i * _ROWS + n))

    @staticmethod
    def _from_model(stack, model, dates, compact=False) -> Table:
        """Stack.to_table(), which see."""
        import dask
        import dask.array as da
        import geopandas as gpd
        from shapely.geometry import box
        from . import utils_calendar, utils_fit1d
        from .BatchComplex import BatchComplex
        from .BatchCore import BatchCore

        keys = list(model.keys())
        geometry = Table._stack_geometry(stack, keys)
        data = BatchComplex(stack)
        crs = geometry[keys[0]]['crs']
        solved, part, rows_of = (dask.delayed(f, pure=True) for f in (Table._solved, Table._part, Table._rows))
        boxes, meta, parts = [], None, []
        for key in keys:
            mds, ds = model[key], data[key]
            if not (np.array_equal(mds['y'].values, ds['y'].values) and np.array_equal(mds['x'].values, ds['x'].values)):
                raise ValueError(f'ERROR: to_table(): the model and the stack have different grids in burst {key}')
            missing = [name for name in ('fit', 'phase', 'level', 'conncomp') if name not in mds]
            if dates and missing:
                raise ValueError(f'ERROR: to_table(dates=True) needs the model of fit3d_network(), {key} has no {missing[0]}')
            pols = {name: a for name, a in BatchCore._vars_of(ds).items() if a.dtype.kind == 'c' and set(a.dims) == {'date', 'y', 'x'}}
            chunks = utils_fit1d._asdask(next(iter(pols.values())).transpose('date', 'y', 'x').data).chunks[1:]
            names = [name for name in _PLANES + ('fit', 'phase') if name in mds and (dates or name not in ('fit', 'phase'))]
            names_dates, frame = None, None
            if dates:
                # the dates and their values are the model's own: the stack it was solved from is expected
                days = np.array(mds['phase'].attrs['dates'], 'datetime64[D]')
                if not np.array_equal(days, np.asarray(ds['date'].values).astype('datetime64[D]')):
                    raise ValueError(f'ERROR: to_table(dates=True): the dates of the stack are not the dates of the model in burst {key}')
                names_dates = ['d' + str(d).replace('-', '') for d in days]
                cal = utils_calendar.calendar_years(days.astype(np.float64))
                frame = dict(dt=cal - cal[0])
                frame['fit'] = utils_fit1d.movement_dates(mds['fit']) - cal[0]
            if meta is None:
                meta = Table._meta({name: mds[name].dtype for name in names}, names_dates if dates else [], crs)
            planes = {}
            for name in names:
                plane = mds[name].transpose('y', 'x').data
                plane = plane.rechunk(chunks) if isinstance(plane, da.Array) else da.from_array(plane, chunks=chunks)
                planes[name] = plane.to_delayed()
            yv, xv = np.asarray(ds['y'].values, np.float64), np.asarray(ds['x'].values, np.float64)
            hy, hx = (0.5 * abs(float(v[1] - v[0])) if len(v) > 1 else 0.0 for v in (yv, xv))
            y1 = np.cumsum(chunks[0])
            x1 = np.cumsum(chunks[1])
            for a, (ya, yb) in enumerate(zip(y1 - chunks[0], y1)):
                for b, (xa, xb) in enumerate(zip(x1 - chunks[1], x1)):
                    mask = solved(planes['velocity'][a, b])
                    rows = rows_of(mask, {name: planes[name][a, b] for name in names})
                    parts.append(part(len(parts), key, yv[ya:yb], xv[xa:xb], crs, mask, rows, names_dates, frame, bool(compact)))
                    # the rectangle that covers every pixel of the chunk: each row's point lies inside it
                    boxes.append(box(xv[xa:xb].min() - hx, yv[ya:yb].min() - hy, xv[xa:xb].max() + hx, yv[ya:yb].max() + hy))
        divisions = tuple(i * _ROWS for i in range(len(parts) + 1))
        return Table(Table._lazy(parts, meta, gpd.GeoSeries(boxes, crs=crs), divisions), geometry)

    @staticmethod
    def _to_los(table, units, geometry, offset=0.0):
        """One part of the table (radians) as line-of-sight displacement, its points moved by their heights: see
        displacement_los(). `geometry` is {burst: (its radar geometry, the constant its fit took for elevation_phase())}."""
        import geopandas as gpd
        from . import utils_calendar
        from . import utils_geometry as ug

        # the years of every date column since the first one, as the model counts them
        dated = Table._dated(table.columns)
        years = utils_calendar.calendar_years(np.array(list(dated.values()), 'datetime64[D]').astype(np.float64)) if dated else np.zeros(0)
        years = dict(zip(dated, years - years.min(initial=np.inf)))
        columns = {}
        for name in table.columns:
            column = table[name]
            if name == 'velocity' or name in years:
                los = ug.phase_to_los(column, Table._wavelength(geometry), units) + offset * years.get(name, 1.0)
            elif name == 'rmse':
                # a magnitude: the minus sign of the LOS scale is undone
                los = ug.phase_to_los(-column, Table._wavelength(geometry), units)
            elif name == 'height':
                # a height, positive up: always metres. The fit takes one elevation_phase() for the burst, the pixel has its own
                burst, y, x = table['burst'].astype(str).to_numpy(), table['y'].to_numpy().copy(), table['x'].to_numpy().copy()
                los = ug.phase_to_los(-column, Table._wavelength(geometry)).astype(np.float64)
                for key in np.unique(burst):
                    rows, (geo, centre) = burst == key, geometry[key]
                    los[rows] *= centre / ug.elevation_phase_points(geo, y[rows], x[rows])
                    y[rows], x[rows] = ug.height_shift(geo, y[rows], x[rows], los[rows].to_numpy())
                columns.update(y=y, x=x, geometry=gpd.points_from_xy(x, y, crs=table.crs))
            else:
                continue
            columns[name] = los.astype(column.dtype)
        return table.assign(**columns)

    @staticmethod
    def _wavelength(geometry):
        """The radar wavelength (metres) of the table: its first burst's."""
        return next(iter(geometry.values()))[0]['lam']

    @staticmethod
    def _footprints_to_los(footprints, geometry):
        """The footprints of the table's parts, wider by the way of a point of _FOOTPRINT_HEIGHT metres above or below the DEM:
        `table.cx` misses no point."""
        import geopandas as gpd
        from shapely.geometry import box
        from . import utils_geometry as ug

        bounds = footprints.bounds.to_numpy()
        x, y = bounds[:, [0, 2, 0, 2]].ravel(), bounds[:, [1, 1, 3, 3]].ravel()
        reach = np.zeros(2)
        for geo, _ in geometry.values():
            for dh in (-_FOOTPRINT_HEIGHT, _FOOTPRINT_HEIGHT):
                Y, X = ug.height_shift(geo, y, x, np.full(len(x), dh))
                if len(x):
                    reach = np.maximum(reach, [np.abs(X - x).max(), np.abs(Y - y).max()])
        return gpd.GeoSeries([box(a - reach[0], b - reach[1], c + reach[0], d + reach[1]) for a, b, c, d in bounds],
                             index=footprints.index, crs=footprints.crs)

    def displacement_los(self, units: str = 'm', offset: float = 0.0) -> Table:
        """
        Convert the table from phase to line-of-sight displacement, positive toward the satellite.

        The one place that converts a model's values, of every fit (fit3d_network, fit1d_network, fit1d). The input is in
        radians in the model's sign (positive away from the satellite). `velocity` and the columns per date
        change sign and are in units; `rmse` is a magnitude in units. Everything else is unchanged. A lazy table stays lazy. A converted table raises: it is not
        converted twice.

        `height` is always in metres above the DEM, positive up, by the exact geometry of every pixel. The points (`y`,
        `x`, the geometry) move from the centres of their pixels to the scatterers' own places: about height /
        tan(incidence) away from the satellite, or towards it for a negative height; a height that is not a number moves
        nothing. With and without dates the points are the same.

        Parameters
        ----------
        units : str, optional
            'm' (default) for meters or 'mm' for millimeters; the rates are per year.
        offset : float, optional
            A constant rate added to the whole table, in `units` per year, positive toward the satellite: the velocities of a
            model are relative, and it ties them to a stable area or an external reference. `velocity` takes it, and every
            date column the motion it makes since the first date. Default 0.

        Returns
        -------
        Table
            The converted table.

        Examples
        --------
        >>> table = stack.to_table(model).displacement_los(units='mm')
        >>> table = stack.to_table(model, dates=True).displacement_los(units='mm', offset=-4)
        """
        from . import utils_geometry as ug

        if self._units != 'rad':
            raise ValueError(f'displacement_los(): the table is already in {self._units}')
        geometry = {key: (ug.burst_geometry(g['values'], g['crs'], g['h_ref'], g['dem_mode'], g['h_attr']), g['centre'])
                    for key, g in self._geometry.items()}
        # wrong units raise here, not on a worker
        ug.phase_to_los(np.zeros(0), Table._wavelength(geometry), units)
        frame = self._frame
        if not self._is_lazy():
            return Table(Table._to_los(frame, units, geometry, offset), self._geometry, units)
        footprints = frame.spatial_partitions
        frame = frame.map_partitions(Table._to_los, units, geometry, offset, meta=frame._meta)
        if footprints is not None:
            frame.spatial_partitions = Table._footprints_to_los(footprints, geometry) if 'height' in frame.columns else footprints
        return Table(frame, self._geometry, units)

    def to_geopackage(self, filename: str, crs: str | int | None = 4326, layer: str | None = None,
                      overwrite: bool = True) -> None:
        """
        Write the table to a GeoPackage as ONE layer.

        Every column keeps its name: the date columns are named as TRE names them already (d20181017). The points are
        reprojected to crs. A lazy table is computed.

        Parameters
        ----------
        filename : str
            The output GeoPackage; the .gpkg extension is added when missing.
        crs : str | int | None, optional
            The CRS of the written points. Default 4326; None keeps the table's own CRS.
        layer : str, optional
            The layer name. Default: the file's stem.
        overwrite : bool, optional
            Replace an existing file. Default True. When False a new layer is added to the file, and an existing layer of the
            same name gets the rows appended.

        Returns
        -------
        None

        Examples
        --------
        >>> table.to_geopackage('insardev.gpkg')
        >>> table.to_geopackage('insardev.gpkg', crs=32637, layer='dates')
        """
        from . import utils_export

        utils_export._table_to_geopackage(self.compute()._frame, filename, crs, layer, overwrite)
