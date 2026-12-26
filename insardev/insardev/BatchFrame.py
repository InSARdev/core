# ----------------------------------------------------------------------------
# insardev
#
# This file is part of the InSARdev project: https://github.com/AlexeyPechnikov/InSARdev
#
# Copyright (c) 2025, Alexey Pechnikov
#
# See the LICENSE file in the insardev directory for license terms.
# Professional use requires an active per-seat subscription at: https://patreon.com/pechnikov
# ----------------------------------------------------------------------------
from __future__ import annotations
from .BatchCore import BatchCore

# the row index of the table: partition x _ROWS + the row's number in its partition
_ROWS = 10**9

# the heights above and below the DEM (m) that the footprints of a converted table cover
_FOOTPRINT_HEIGHT = 1000.0


class BatchFrame(tuple):
    """
    A (model, table) pair: a Batch and a table of points that come from one calculation. Without a table it is (model, None).

    Unpacks as a tuple, lazy or computed:
        model, table = stack.fit3d_network(..., dates=True)
        model, table = stack.fit3d_network(..., dates=True).compute()
        stack.fit3d_network(..., dates=True).to_geopackage('insardev.gpkg')
        stack.fit3d_network(..., dates=True).displacement_los(stack, units='mm').to_geopackage('insardev.gpkg')

    The lazy table is a dask-geopandas GeoDataFrame, one partition per part; the computed one is a geopandas GeoDataFrame. The
    parts and the model share the tasks of the calculation: compute() runs them once.

    The table's index is one int64 per row, unique and the same lazy and computed: the partition x 1,000,000,000 + the row's
    number in its partition. `table.index // 1_000_000_000` is the partition, and the lazy table builds only the partitions
    that a label or a range of labels names:
        table.loc[2_000_000_005].compute()
    """

    def __new__(cls, model, parts=None, meta=None, footprints=None, divisions=None):
        """
        Parameters
        ----------
        model : Batch
            The model, lazy or computed.
        parts : list, optional
            The table's parts: dask.delayed objects that each return a geopandas GeoDataFrame (a lazy frame), or computed
            GeoDataFrames (a computed frame). Default None: no table.
        meta : geopandas.GeoDataFrame, optional
            The empty GeoDataFrame of the table's columns, dtypes and CRS. Required with parts.
        footprints : geopandas.GeoSeries, optional
            One footprint per part. They become the spatial_partitions of the lazy table.
        divisions : tuple of int, optional
            The first index label of each part, then an upper bound of the last part's labels, as dask defines them; the parts
            carry their index. Default None: the rows are numbered here.

        Returns
        -------
        BatchFrame
            The tuple (model, table); the table is None without parts.

        Examples
        --------
        >>> frame = BatchFrame(model, parts, meta, footprints)
        >>> model, table = frame
        """
        import dask
        if parts is not None:
            if meta is None:
                raise ValueError('BatchFrame: the parts of a table need its meta')
            parts = list(parts)
            if divisions is None:
                number = dask.delayed(BatchFrame._number, pure=True)
                parts = [(number if dask.is_dask_collection(part) else BatchFrame._number)(part, i)
                         for i, part in enumerate(parts)]
                meta = BatchFrame._number(meta, 0)
                divisions = tuple(i * _ROWS for i in range(len(parts) + 1))
        if parts is None:
            table = divisions = None
        elif any(dask.is_dask_collection(part) for part in parts):
            import dask.dataframe as dd
            import dask_geopandas  # noqa: F401  (registers the GeoDataFrame collection of a geopandas meta)
            table = dd.from_delayed(parts, meta=meta, divisions=divisions, verify_meta=False)
            if footprints is not None:
                table.spatial_partitions = footprints
        else:
            table = BatchFrame._concat(parts, meta)
        self = super().__new__(cls, (model, table))
        self._parts = parts
        self._meta = meta
        self._footprints = footprints
        self._divisions = divisions
        return self

    def __getnewargs__(self):
        """The arguments of __new__ for copy and pickle: a tuple's own would pass the pair as the model."""
        return self[0], self._parts, self._meta, self._footprints, self._divisions

    @staticmethod
    def _number(part, i):
        """The part i of the table with its row index, unnamed: a named index would be written to a file as a column."""
        import pandas as pd
        return part.set_axis(pd.RangeIndex(i * _ROWS, i * _ROWS + len(part)))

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
            frames = BatchFrame._join_categories(frames, name)
            del dtypes[name]
        table = pd.concat(frames).astype(dtypes)
        if table.crs is None:
            table = table.set_crs(meta.crs)
        return table

    def __dask_graph__(self):
        """The refusal of dask.compute() and dask.persist() on a lazy frame (BatchCore.__dask_graph__); None when nothing is lazy."""
        import dask
        if BatchCore._is_lazy_any(self[0]) or any(dask.is_dask_collection(part) for part in self._parts or ()):
            raise TypeError('ERROR: dask cannot compute a BatchFrame: use its compute()')

    def compute(self):
        """
        Compute the model and the table together.

        Adopted from BatchCore.compute: the model's bursts and the lazy parts are persisted in ONE dask.persist call, so the
        tasks they share run once; the progress is shown as for a Batch; the model keeps its data in the worker memory,
        rechunked to its input chunks; the parts are gathered into one geopandas GeoDataFrame. A frame with nothing lazy comes
        back as it is; one without a table computes its model as Batch.compute().

        Returns
        -------
        BatchFrame
            The computed model and the table as a geopandas GeoDataFrame (None without a table).

        Raises
        ------
        RuntimeError
            The frame needs data the cluster no longer holds (e.g. after client.restart()).

        Examples
        --------
        >>> model, table = frame.compute()
        """
        import dask
        from .utils_dask import progress_persisted

        model = self[0]
        if self._parts is None:
            return BatchFrame(model.compute())
        lazy_parts = [part for part in self._parts if dask.is_dask_collection(part)]
        # NOTHING LAZY, NOTHING TO COMPUTE
        if not lazy_parts and not BatchCore._is_lazy_any(model):
            return self

        # Save input chunk structure per burst
        all_input_chunks = {key: BatchCore._input_chunks(v) for key, v in model.items()}

        # One persist of the model's bursts and the parts: the shared tasks run once. optimize_graph=False: dask optimizes the
        # model's arrays and the delayed parts as separate groups; the array optimization fuses a shared task into its getitem
        # and renames it (level1_of_scans-getitem-<id>), while the parts keep _level1_of_scans-<id>. The keys differ, so the
        # task runs once for each (measured on the fit3d_network frame). Unoptimized, the key is shared.
        result, persisted_parts = dask.persist(dict(model), self._parts, optimize_graph=False)
        progress_persisted((result, persisted_parts), desc='Computing BatchFrame...'.ljust(25))

        # Finalize the model: materialize coordinates, hold the futures, rechunk to match input
        model_computed = type(model)({key: BatchCore._persisted(v, all_input_chunks[key]) for key, v in result.items()})
        # Gather the parts, which are on the cluster already
        frames = dask.compute(*persisted_parts) if lazy_parts else persisted_parts
        # one part now, its rows keep their labels
        return BatchFrame(model_computed, [BatchFrame._concat(frames, self._meta)], self._meta,
                          divisions=(self._divisions[0], self._divisions[-1]))

    def snapshot(self, store: str | None = None, storage_options: dict[str, str] | None = None,
                 caption: str | None = 'Snapshotting...', debug: bool = False, overwrite: bool = True) -> BatchFrame:
        """
        Save the model and the table to one store and return it opened, lazy.

        The model is written as Batch.snapshot() writes it, the table as GeoParquet files in the store's folder table.parquet,
        one per part, by the workers. The calculation they share runs once: a lazy frame with a table is held in the worker
        memory while it is written. Stack().snapshot(store) opens the store later.

        Parameters
        ----------
        store : str
            The path of the store. A store object holds a frame without a table only.
        storage_options : dict, optional
            Storage options of a cloud store.
        caption : str, optional
            The caption of the progress bar.
        debug : bool, optional
            Print debug information. Default False.
        overwrite : bool, optional
            True (default) replaces an existing store; False keeps a complete one and returns it opened.

        Returns
        -------
        BatchFrame
            The stored model and table, lazy (the table is None without a table).

        Examples
        --------
        >>> model, table = frame.snapshot('fit3d')
        >>> model, table = Stack().snapshot('fit3d')
        """
        import gc
        import os
        import dask
        from . import utils_io
        from .utils_dask import progress_persisted

        if isinstance(store, os.PathLike):
            store = os.fspath(store)
        if self._parts is not None and not isinstance(store, str):
            raise ValueError('snapshot(): a BatchFrame with a table needs the path of a folder store')
        if len(self[0]) > 0 and utils_io.write_wanted(store, storage_options, overwrite):
            model, parts, root_attrs = self[0], self._parts, None
            if parts is not None:
                # a table without parts is stored as one empty part, which keeps its columns
                parts, footprints, divisions = ((parts, self._footprints, self._divisions) if len(parts)
                                                else ([self._meta], None, (0, 0)))
                root_attrs = utils_io._table_attrs(len(parts), divisions, footprints)
                if any(dask.is_dask_collection(part) for part in parts):
                    # one persist, unoptimized: the shared tasks run once, see compute()
                    result, parts = dask.persist(dict(model), parts, optimize_graph=False)
                    progress_persisted((result, parts), desc='Computing BatchFrame...'.ljust(25))
                    model = type(model)(result)
                    del result
            utils_io._save(model, store=store, storage_options=storage_options, caption=caption, debug=debug,
                           wrapper=BatchFrame, compressors=utils_io._SNAPSHOT_COMPRESSOR, root_attrs=root_attrs)
            if parts is not None:
                utils_io._save_table(parts, self._meta, store, storage_options)
            # release the worker memory before the store is opened
            del model, parts
            gc.collect()
        return utils_io.open(store=store, storage_options=storage_options, n_jobs=-1, debug=debug)

    @staticmethod
    def _height_geometry(transform, keys) -> dict:
        """{burst: (its radar geometry, the constant its fit took for elevation_phase())} of the bursts `keys`: what turns their
        heights into metres and moves the table's points. The geometry is the reference date's, or that of the date of the
        smallest baseline when the reference date is not in the stack."""
        import numpy as np
        from . import utils_geometry as ug
        from .Batch import Batch, _computed, _crs_wkt, _ele_midpoint
        from .Stack import Stack

        if isinstance(transform, Stack):
            transform = transform.transform()
        names = ug.SCALARS + ('BPR', 'ref_height')
        missing = [key for key in keys if key not in transform]
        if missing:
            raise KeyError(f"displacement_los(): the stack has no burst {', '.join(map(str, missing))}")
        bursts = Batch({key: transform[key] for key in keys})
        for key, ds in bursts.items():
            missing = [name for name in names if name not in ds.variables]
            if missing:
                raise KeyError(f"displacement_los(): heights need the geometry of burst {key}: no {missing[0]} in the stack")
        centre = Batch._elevation_phase_approximate(bursts)
        out = {}
        for key, ds in bursts.items():
            values = {name: np.ravel(value) for name, value in _computed(ds, names).items()}
            i = int(np.argmin(np.abs(values['BPR'].astype(np.float64))))
            h_ref, dem_mode = ug._ref_mode(values['ref_height'])
            scalars = {name: values[name][i if values[name].size > 1 else 0] for name in ug.SCALARS}
            geo = ug.burst_geometry(scalars, _crs_wkt(ds), h_ref, dem_mode, _ele_midpoint(ds, key, 'displacement_los()') or 0.0)
            out[key] = geo, float(centre[key])
        return out

    @staticmethod
    def _height_plane(ds, plane, geo, centre):
        """centre / elevation_phase() on the grid of the height `plane`, in its chunks: lazy for a lazy plane."""
        import numpy as np
        from . import utils_geometry as ug
        from .Batch import _geometry_grid

        y, x = ds['y'].values, ds['x'].values
        if plane.chunks is None:
            factor = ug.elevation_phase_block(np.arange(len(y)), np.arange(len(x)), geo=geo, ycoord=np.asarray(y, np.float64),
                                              xcoord=np.asarray(x, np.float64))
        else:
            factor = _geometry_grid(ug.elevation_phase_block, geo, y, x, plane.transpose('y', 'x').chunks)
        return plane.transpose('y', 'x').copy(data=np.float32(centre) / factor)

    @staticmethod
    def _model_to_los(model, wavelength, units, geometry):
        """The model's planes (radians) as line-of-sight displacement: see displacement_los()."""
        from . import utils_geometry as ug

        out = {}
        for key, ds in model.items():
            planes = BatchCore._vars_of(ds)
            for name, plane in planes.items():
                if name in ('velocity', 'acceleration', 'seasonal'):
                    los = ug.phase_to_los(plane, wavelength, units)
                elif name == 'rmse':
                    # a magnitude: the minus sign of the LOS scale is undone
                    los = ug.phase_to_los(-plane, wavelength, units)
                elif name == 'height':
                    # a height, positive up: always metres. The fit takes one elevation_phase() for the burst, the pixel has its own
                    los = ug.phase_to_los(-plane, wavelength) * BatchFrame._height_plane(ds, plane, *geometry[key])
                else:
                    continue
                planes[name] = los.astype(plane.dtype)
            out[key] = BatchCore._form(ds, planes, coords=ds.coords, attrs=ds.attrs)
        return type(model)(out)

    @staticmethod
    def _table_to_los(table, wavelength, units, geometry):
        """One part of the table (radians) as line-of-sight displacement, its points moved by their heights: see
        displacement_los()."""
        import geopandas as gpd
        import numpy as np
        from . import utils_geometry as ug
        from .utils_export import _tre_name

        columns = {}
        for name in table.columns:
            column = table[name]
            if name in ('velocity', 'acceleration') or _tre_name(name) != name:
                los = ug.phase_to_los(column, wavelength, units)
            elif name == 'seasonal_amplitude':
                los = ug.phase_to_los(-column, wavelength, units)
            elif name == 'height':
                burst, y, x = table['burst'].astype(str).to_numpy(), table['y'].to_numpy().copy(), table['x'].to_numpy().copy()
                los = ug.phase_to_los(-column, wavelength).astype(np.float64)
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
    def _footprints_to_los(footprints, geometry):
        """The footprints of the table's parts, wider by the way of a point of _FOOTPRINT_HEIGHT metres above or below the DEM:
        `table.cx` misses no point."""
        import geopandas as gpd
        import numpy as np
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

    def displacement_los(self, transform, units: str = 'm') -> BatchFrame:
        """
        Convert the model and the table from phase to line-of-sight displacement, positive toward the satellite.

        The input is in radians in the model's sign (positive away from the satellite). Velocity, acceleration, the seasonal
        term and the table's dates change sign and are in units; `rmse` and `seasonal_amplitude` are magnitudes in units;
        `seasonal_phase` (radians) moves by half a year. Everything else is unchanged. A lazy frame stays lazy.

        `height` is always in metres above the DEM, positive up, by the exact geometry of every pixel. The table's points (`y`,
        `x`, the geometry) move from the centres of their pixels to the scatterers' own places: about height / tan(incidence) away
        from the satellite, or towards it for a negative height. The model stays on the grid of the stack.

        Parameters
        ----------
        transform : Batch or Stack
            The Stack or its transform() Batch, providing radar_wavelength and, for a frame with heights, the radar geometry.
        units : str, optional
            'm' (default) for meters or 'mm' for millimeters; the rates are per year.

        Returns
        -------
        BatchFrame
            The converted model and table.

        Examples
        --------
        >>> model, table = frame.displacement_los(stack, units='mm')
        """
        import dask
        import numpy as np
        from . import utils_geometry as ug
        from .Batch import Batch

        wavelength = Batch._radar_wavelength(transform)
        # wrong units raise here, not on a worker
        ug.phase_to_los(np.zeros(0), wavelength, units)
        heights = 'height' in self._meta.columns if self._parts is not None else False
        keys = [key for key, ds in self[0].items() if heights or 'height' in BatchCore._vars_of(ds)]
        geometry = BatchFrame._height_geometry(transform, keys) if keys else {}
        model = BatchFrame._model_to_los(self[0], wavelength, units, geometry)
        if self._parts is None:
            return BatchFrame(model)
        table_to_los = dask.delayed(BatchFrame._table_to_los, pure=True)
        parts = [(table_to_los if dask.is_dask_collection(part) else BatchFrame._table_to_los)(part, wavelength, units, geometry)
                 for part in self._parts]
        footprints = BatchFrame._footprints_to_los(self._footprints, geometry) if heights and self._footprints is not None else self._footprints
        return BatchFrame(model, parts, self._meta, footprints, self._divisions)

    def to_geopackage(self, filename: str, crs: str | int | None = 4326, layer: str | None = None,
                      overwrite: bool = True) -> None:
        """
        Write the table to a GeoPackage as ONE layer, with the TRE column names.

        The columns named by an ISO date become d + YYYYMMDD (2018-10-17 becomes d20181017); the other columns keep their
        names. The points are reprojected to crs. A lazy frame computes its parts only, never the model. A frame without a table
        writes its model by Batch.to_geopackage(), one layer per burst.

        Parameters
        ----------
        filename : str
            The output GeoPackage; the .gpkg extension is added when missing.
        crs : str | int | None, optional
            The CRS of the written points. Default 4326; None keeps the table's own CRS.
        layer : str, optional
            The layer name. Default: the file's stem. Only for a frame with a table.
        overwrite : bool, optional
            Replace an existing file. Default True. When False a new layer is added to the file, and an existing layer of the
            same name gets the rows appended.

        Returns
        -------
        None

        Examples
        --------
        >>> frame.to_geopackage('insardev.gpkg')
        >>> frame.to_geopackage('insardev.gpkg', crs=32637, layer='dates')
        """
        import dask
        from . import utils_export

        if self._parts is None:
            if layer is not None:
                raise ValueError('to_geopackage(): layer needs a table; a model has one layer per burst')
            # decimals: a velocity in metres a year keeps its micrometres
            self[0].to_geopackage(filename, crs=crs, overwrite=overwrite, decimals=6)
            return
        if any(dask.is_dask_collection(part) for part in self._parts):
            table = BatchFrame._concat(dask.compute(*self._parts), self._meta)
        else:
            table = self[1]
        utils_export._table_to_geopackage(table, filename, crs, layer, overwrite)
