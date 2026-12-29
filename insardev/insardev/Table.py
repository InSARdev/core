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
_PLANES = ('level', 'conncomp', 'velocity', 'height', 'coherence', 'rmse', 'acceleration')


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
        model's variables, `dates` the names of the date columns (float32), `crs` anything geopandas takes.

        `y`, `x` (float64), `burst` (text), then what the model has of `level` and `label` (its `conncomp`), `velocity`,
        `height`, `coherence`, `rmse`, `acceleration`, and `seasonal_amplitude`, `seasonal_phase` (float32) of its
        `seasonal`; the date columns; the point `geometry`.

        >>> m = Table._meta({'velocity': 'float32', 'conncomp': 'int8', 'seasonal': 'complex64'}, ['2018-10-17'], 'EPSG:32633')
        >>> list(m.columns)
        ['y', 'x', 'burst', 'label', 'velocity', 'seasonal_amplitude', 'seasonal_phase', '2018-10-17', 'geometry']
        """
        import geopandas as gpd
        import pandas as pd
        cols = [('y', np.float64), ('x', np.float64), ('burst', str)]
        cols += [('label' if name == 'conncomp' else name, planes[name]) for name in _PLANES if name in planes]
        if 'seasonal' in planes:
            cols += [('seasonal_amplitude', np.float32), ('seasonal_phase', np.float32)]
        cols += [(name, np.float32) for name in dates]
        df = pd.DataFrame({name: pd.Series(dtype=dtype) for name, dtype in cols})
        return gpd.GeoDataFrame(df, geometry=gpd.GeoSeries([], crs=crs), crs=crs)

    @staticmethod
    def _solved(velocity):
        """The solved pixels of a block: the mask of its finite `velocity`."""
        return np.isfinite(velocity)

    @staticmethod
    def _measured(mask, level):
        """The solved pixels of a block (`mask`) that have a series of their own: levels 0 and 1. A pixel of level 2 holds the
        rate of the solved pixel it resembles, for the coverage of a map."""
        return mask & (level < 2)

    @staticmethod
    def _pick(block, mask):
        """The series of the pixels of `mask` of one block of the stack, (dates of the block, pixels) in row-major order."""
        return block[:, mask]

    @staticmethod
    def _series(picks, planes, frame):
        """The date values (dates, pixels) of the solved pixels, float32 radians in the model's sign: the model's trend from
        the first date plus what the pixel's own phase leaves around the model.

        `picks` are the pixels' series a block of dates each ((dates, pixels) complex, the stack's phase), `planes` the
        model's values at the pixels ({name: (pixels,)}: `velocity`, `height` and what it has of `acceleration` and
        `seasonal`) and `frame` the stack's dates: `dt` years since the first date, `e2p` the height-to-phase factor per
        date, `car` exp(2j pi calendar years), and with an acceleration its curve `q`
        (utils_fit1d.acceleration_curve). value[d] = trend[d] - angle(r[d] conj(mean_d r)), with
        trend[d] = velocity dt[d] + acceleration / 2 (q[d] - q[0]) + Re(seasonal conj(car[d] - car[0])) and
        r[d] = phase[d] exp(1j model[d]), the model with its height term -height e2p[d]: the residual of BatchComplex.mix(),
        wrapped to (-pi, pi], around the pixel's mean phasor. A NaN height or seasonal contributes nothing, as in predict().
        The pixels are computed a block at a time (`_DATES_MB`): the float64 arrays exist for one block.

        >>> f = dict(dt=np.array([0., .5]), e2p=np.array([0., 1.]), car=np.ones(2, np.complex128))
        >>> p = dict(velocity=np.array([2.], np.float32), height=np.array([0.], np.float32))
        >>> Table._series([np.exp(-1j * np.array([[0.1], [1.2]])).astype(np.complex64)], p, f).round(3).tolist()
        [[-0.05], [1.05]]
        """
        series = picks[0] if len(picks) == 1 else np.concatenate(picks, axis=0)
        dt, e2p, car = (np.asarray(frame[name])[:, None] for name in ('dt', 'e2p', 'car'))
        dcar = np.conj(car - car[0])
        q = np.asarray(frame['q'], np.float64)[:, None] if 'acceleration' in planes else None
        out = np.empty(series.shape, np.float32)
        step = max(1, int(_DATES_MB * 1024 * 1024 // (8 * max(1, series.shape[0]))))
        for c0 in range(0, series.shape[1], step):
            sl = slice(c0, c0 + step)
            trend = np.asarray(planes['velocity'][sl], np.float64)[None] * dt
            model = trend - np.nan_to_num(np.asarray(planes['height'][sl], np.float64))[None] * e2p
            if q is not None:
                half = 0.5 * np.asarray(planes['acceleration'][sl], np.float64)[None]
                trend, model = trend + half * (q - q[0]), model + half * q
            if 'seasonal' in planes:
                sea = np.nan_to_num(np.asarray(planes['seasonal'][sl], np.complex128))[None]
                trend, model = trend + np.real(sea * dcar), model + np.real(sea * np.conj(car))
            r = series[:, sl] * np.exp(1j * model)
            out[:, sl] = trend - np.angle(r * np.conj(np.nanmean(r, axis=0)))
        return out

    @staticmethod
    def _rmse(values, frame):
        """The scatter of every series of `values` (dates, pixels) around its own line and annual, float32 in their units:
        sqrt(sum of the squared residuals / (dates - 1)). Around a least-squares fit of a constant, a rate and an annual, the
        same for every pixel: the acceleration, a step and all the noise of the pixel stay in it. The dates are those the series
        has; NaN for 4 of them or fewer (the fit is exact). `frame` as in `_series`.

        >>> dt = np.arange(8) / 8
        >>> f = dict(dt=dt, car=np.exp(2j * np.pi * dt))
        >>> v = 3 * dt + np.cos(2 * np.pi * dt) + 0.1 * np.array([1, -1, 1, -1, 1, -1, 1, -1])
        >>> Table._rmse(np.stack([v, v * np.nan], 1), f).round(3).tolist()
        [0.099, nan]
        >>> Table._rmse(np.stack([np.where(dt == 0.5, np.nan, 3 * dt)], 1), f).round(3).tolist()
        [0.0]
        """
        dt, car = np.asarray(frame['dt'], np.float64), np.asarray(frame['car'])
        basis = np.stack([np.ones_like(dt), dt, car.real, car.imag], axis=1)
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
                if on.sum() > 4:
                    r = v[np.ix_(on, at)]
                    r -= basis[on] @ (np.linalg.pinv(basis[on]) @ r)
                    out[c0 + at] = np.sqrt((r * r).sum(axis=0) / (on.sum() - 1))
        return out

    @staticmethod
    def _part(i, key, y, x, crs, mask, planes, dates=None, frame=None, picks=None):
        """Partition `i` of the table: the solved pixels (`mask`) of one chunk of burst `key`, one row each in row-major order,
        as `_meta` describes it, with its row index. `y`, `x` are the chunk's coordinate values, `planes` the model's blocks
        of the chunk ({name: (y, x)}), and for the date columns `dates` their names, `frame` the stack's dates and `picks`
        the series of the pixels of `_measured` (`_series`): the dates of the others are NaN. With the dates `rmse` is the
        scatter of the row's own series (`_rmse`) in place of the model's.

        >>> pl = dict(velocity=np.array([[1., np.nan], [3., 4.]], np.float32), seasonal=np.array([[3 - 4j, 0], [-2j, 1 - 1e-12j]], np.complex64))
        >>> t = Table._part(2, 'A', np.array([10., 9.]), np.array([5., 6.]), 'EPSG:32633', np.isfinite(pl['velocity']), pl)
        >>> t.index.tolist(), t[['y', 'x', 'burst', 'velocity', 'seasonal_amplitude']].values.tolist()
        ([2000000000, 2000000001, 2000000002], [[10.0, 5.0, 'A', 1.0, 5.0], [9.0, 5.0, 'A', 3.0, 2.0], [9.0, 6.0, 'A', 4.0, 1.0]])
        >>> t['seasonal_phase'].round(3).tolist()
        [5.356, 4.712, 0.0]
        """
        import geopandas as gpd
        import pandas as pd
        iy, ix = np.nonzero(mask)
        n = len(iy)
        planes = {name: np.asarray(plane)[iy, ix] for name, plane in planes.items()}
        py, px = np.asarray(y, np.float64)[iy], np.asarray(x, np.float64)[ix]
        cols = dict(y=py, x=px, burst=pd.Series(np.full(n, key, object), dtype=str))
        cols.update({'label' if name == 'conncomp' else name: planes[name] for name in _PLANES if name in planes})
        if 'seasonal' in planes:
            sea = planes['seasonal'].astype(np.complex128)
            phase = np.mod(np.angle(sea), 2.0 * np.pi).astype(np.float32)
            phase[phase == np.float32(2.0 * np.pi)] = 0.0  # an angle just below zero rounds up to float32(2 pi): the same angle as 0, kept inside [0, 2 pi)
            cols.update(seasonal_amplitude=np.abs(sea).astype(np.float32), seasonal_phase=phase)
        if dates is not None:
            own = planes['level'] < 2 if 'level' in planes else np.ones(n, bool)
            # the series first: its working copy of the picks is freed before the full table of dates is allocated
            series = Table._series(picks, {name: plane[own] for name, plane in planes.items()}, frame)
            values = np.full((len(dates), n), np.nan, np.float32)
            values[:, own] = series
            del series
            if 'rmse' in cols:
                cols['rmse'] = Table._rmse(values, frame)
            cols.update({name: values[d] for d, name in enumerate(dates)})
        part = gpd.GeoDataFrame(pd.DataFrame(cols), geometry=gpd.points_from_xy(px, py), crs=crs)
        # the index is unnamed: a named index would be written to a file as a column
        return part.set_axis(pd.RangeIndex(i * _ROWS, i * _ROWS + n))

    @staticmethod
    def _from_model(stack, model, dates) -> Table:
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
        solved, measured, pick, part = (dask.delayed(f, pure=True) for f in (Table._solved, Table._measured, Table._pick, Table._part))
        parts, boxes, meta = [], [], None
        for key in keys:
            mds, ds = model[key], data[key]
            if not (np.array_equal(mds['y'].values, ds['y'].values) and np.array_equal(mds['x'].values, ds['x'].values)):
                raise ValueError(f'ERROR: to_table(): the model and the stack have different grids in burst {key}')
            pols = {name: a for name, a in BatchCore._vars_of(ds).items() if a.dtype.kind == 'c' and set(a.dims) == {'date', 'y', 'x'}}
            if dates and len(pols) != 1:
                others = list(pols)[1:]
                raise ValueError(f'ERROR: to_table(dates=True) takes one polarisation, {key} has {len(pols)}: '
                                 f'use stack.drop_vars({others[0] if len(others) == 1 else others!r})')
            phase = utils_fit1d._asdask(next(iter(pols.values())).transpose('date', 'y', 'x').data)
            chunks = phase.chunks[1:]
            names = [name for name in _PLANES + ('seasonal',) if name in mds]
            names_dates, frame, blocks = None, None, None
            if dates:
                days = np.asarray(ds['date'].values).astype('datetime64[D]')
                names_dates = [str(d) for d in days]
                cal = utils_calendar.calendar_years(days.astype(np.float64))
                baseline = np.asarray(ds['BPR'].values, dtype=np.float64)
                frame = dict(dt=cal - cal[0], car=np.exp(2j * np.pi * cal),
                             e2p=utils_fit1d.elevation_to_phase(baseline, geometry[key]['values']['radar_wavelength'], geometry[key]['centre']))
                if 'acceleration' in mds:
                    attrs = mds['acceleration'].attrs
                    frame['q'] = utils_fit1d.acceleration_curve(cal, attrs['centre'], attrs['slope'])
                blocks = phase.to_delayed()
            if meta is None:
                meta = Table._meta({name: mds[name].dtype for name in names}, names_dates or [], crs)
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
                    picks = None
                    if dates:
                        own = measured(mask, planes['level'][a, b]) if 'level' in planes else mask
                        picks = [pick(blocks[d, a, b], own) for d in range(blocks.shape[0])]
                    parts.append(part(len(parts), key, yv[ya:yb], xv[xa:xb], crs, mask, {name: planes[name][a, b] for name in names},
                                      names_dates, frame, picks))
                    # the rectangle that covers every pixel of the chunk: each row's point lies inside it
                    boxes.append(box(xv[xa:xb].min() - hx, yv[ya:yb].min() - hy, xv[xa:xb].max() + hx, yv[ya:yb].max() + hy))
        divisions = tuple(i * _ROWS for i in range(len(parts) + 1))
        return Table(Table._lazy(parts, meta, gpd.GeoSeries(boxes, crs=crs), divisions), geometry)

    @staticmethod
    def _to_los(table, units, geometry):
        """One part of the table (radians) as line-of-sight displacement, its points moved by their heights: see
        displacement_los(). `geometry` is {burst: (its radar geometry, the constant its fit took for elevation_phase())}."""
        import geopandas as gpd
        from . import utils_geometry as ug
        from .utils_export import _tre_name

        columns = {}
        for name in table.columns:
            column = table[name]
            if name in ('velocity', 'acceleration') or _tre_name(name) != name:
                los = ug.phase_to_los(column, Table._wavelength(geometry), units)
            elif name in ('rmse', 'seasonal_amplitude'):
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
            elif name == 'seasonal_phase':
                # the minus sign turns the annual maximum into a minimum: half a year
                los = np.mod(column.astype(np.float64) + np.pi, 2 * np.pi)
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

    def displacement_los(self, units: str = 'm') -> Table:
        """
        Convert the table from phase to line-of-sight displacement, positive toward the satellite.

        The one place that converts a model's values, of every fit (fit3d_network, fit1d_network, fit1d). The input is in
        radians in the model's sign (positive away from the satellite). `velocity`, `acceleration` and the date columns
        change sign and are in units; `rmse` and `seasonal_amplitude` are magnitudes in units; `seasonal_phase` (radians)
        moves by half a year. Everything else is unchanged. A lazy table stays lazy. A converted table raises: it is not
        converted twice.

        `height` is always in metres above the DEM, positive up, by the exact geometry of every pixel. The points (`y`,
        `x`, the geometry) move from the centres of their pixels to the scatterers' own places: about height /
        tan(incidence) away from the satellite, or towards it for a negative height; a height that is not a number moves
        nothing. With and without dates the points are the same.

        Parameters
        ----------
        units : str, optional
            'm' (default) for meters or 'mm' for millimeters; the rates are per year.

        Returns
        -------
        Table
            The converted table.

        Examples
        --------
        >>> table = stack.to_table(model).displacement_los(units='mm')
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
            return Table(Table._to_los(frame, units, geometry), self._geometry, units)
        footprints = frame.spatial_partitions
        frame = frame.map_partitions(Table._to_los, units, geometry, meta=frame._meta)
        if footprints is not None:
            frame.spatial_partitions = Table._footprints_to_los(footprints, geometry) if 'height' in frame.columns else footprints
        return Table(frame, self._geometry, units)

    def to_geopackage(self, filename: str, crs: str | int | None = 4326, layer: str | None = None,
                      overwrite: bool = True) -> None:
        """
        Write the table to a GeoPackage as ONE layer, with the TRE column names.

        The columns named by an ISO date become d + YYYYMMDD (2018-10-17 becomes d20181017); the other columns keep their
        names. The points are reprojected to crs. A lazy table is computed.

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
