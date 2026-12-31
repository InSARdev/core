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
from . import utils_io,  utils_xarray, utils_align
from . import utils_rotate
from .utils_circular import wrap_phase, dissolve_pol
import operator
from types import FunctionType
import numpy as np
import xarray as xr
from . import utils_complex, utils_export, utils_stats
from collections.abc import Mapping
from typing import TYPE_CHECKING
from .utils_dask import graph_check, join_blocks, needed_tasks, window_blocks
if TYPE_CHECKING:
    from .Batch import Batch
    from .BatchWrap import BatchWrap
    from .BatchUnit import BatchUnit
    from .BatchComplex import BatchComplex
    from .Batch import BatchVar
    from .Stack import Stack
    import rasterio as rio
    import pandas as pd
    import matplotlib

# the scalar operands of the Batch operators (a complex scalar included: ph * 1j)
_SCALARS = (int, float, complex, np.number)
# the other operand of a binary operator, by type: a scalar or an xarray array of the operator rule (_binary_vars)
_RULE_OPERANDS = _SCALARS + (xr.DataArray, xr.Dataset)

# the points projected on each edge of a crop() bounding box in another CRS, as the preprocessors' bbox_grid_bounds()
# (insardev_pygmtsar utils_satellite.BBOX_EDGE_POINTS): the extreme of a curved edge between two of them is missed by
# at most 0.06 mm for a bbox up to 1 degree wide and 2.7 mm up to 6 degrees (UTM, measured there)
BBOX_EDGE_POINTS = 1025


def _parse_budget(budget):
    """
    A budget string such as 128MiB, 256MB, 0.5MB, 64KiB or 1GiB in MiB, a float (KB and KiB / 1024, GB and GiB x 1024; MB is read as MiB).

    >>> _parse_budget('0.5MB')
    0.5
    """
    import re
    s = budget.strip().upper()
    m = re.match(r'^([\d.]+)\s*(MIB|MB|GIB|GB|KIB|KB)$', s)
    if not m:
        raise ValueError(f"Cannot parse budget '{budget}'. Use e.g. '128MiB', '256MB', '1GiB'.")
    val = float(m.group(1))
    unit = m.group(2)
    if unit in ('GIB', 'GB'):
        return val * 1024
    elif unit in ('MIB', 'MB'):
        return val
    return val / 1024


def _nodata_of(dtype):
    """THE NODATA VALUE OF A MERGED GRID, by its dtype (to_dataset()): NaN for float and
    complex grids, -1 for signed integers (fit1d_network level and conncomp), 0 for unsigned
    integers (unwrap2d conncomp: 0 is no component) and False for bool. Not the dtype's
    maximum: 0 and -1 are the values a plot and a colormap handle easily. For a grid of bytes
    (fit3d_network fit) every byte is 0x80, -128 as a signed one."""
    dtype = np.dtype(dtype)
    if dtype.kind in 'fc':
        return np.nan
    if dtype.kind == 'i':
        return -1
    if dtype.kind == 'u':
        return 0
    if dtype.kind == 'b':
        return False
    if dtype.kind == 'V' and dtype.names is None:
        return np.void(b'\x80' * dtype.itemsize)
    raise TypeError(f'ERROR: to_dataset() cannot merge a {dtype} grid. Convert it to a number first.')


def _where(a, cond, other, **kwargs):
    """a.where(cond, other) of a DataArray, or of every variable of a Dataset. A grid of bytes
    (fit3d_network fit) has no NaN and no number: it takes its own nodata (_nodata_of)."""
    if isinstance(a, xr.Dataset):
        return a.assign({v: _where(a[v], cond, other, **kwargs) for v in a.data_vars})
    return a.where(cond, _nodata_of(a.dtype) if a.dtype.kind == 'V' else other, **kwargs)


def _warn_int_nodata(who, dtypes):
    """ONE WARNING per call naming the integer and bool grids of {name: dtype}, whose
    nodata is set by the dtype (_nodata_of), for one burst or many, so the user is
    aware of them."""
    ints = [f'{name} {np.dtype(dt)} {_nodata_of(dt)}' for name, dt in dtypes.items() if np.dtype(dt).kind in 'biu']
    if ints:
        print(f"WARNING: {who}(): integer grids with nodata by dtype: {', '.join(ints)}. "
              f"Replace the nodata value or convert the dtype first if that is wrong.")


def _skip_nodata(value):
    """An integer or bool grid's nodata (_nodata_of: -1, 0, False) as NaN, the way the
    exports skip it as to_dataset() does: to_geojson() leaves it
    out, plot() and to_vtk() do not draw it. Float and complex grids as they are. A grid of
    bytes (fit3d_network fit) has no value to draw: a Dataset leaves it out."""
    def skip(a):
        return a.where(a != _nodata_of(a.dtype)) if a.dtype.kind in 'biu' else a
    if isinstance(value, xr.DataArray):
        return skip(value)
    value = value.drop_vars([v for v in value.data_vars if value[v].dtype.kind == 'V'])
    return value.assign({v: skip(value[v]) for v in value.data_vars if value[v].dtype.kind in 'biu'})


def _decimate_on_lattice(batch, var, factor_y, factor_x, dy, dx):
    """plot()'s decimation of every burst ON ONE LATTICE: each burst keeps the pixels whose
    index on the common grid of spacing (dy, dx) is a multiple of the factor, so the kept
    centres of every burst lie on one grid of the display spacing (factor * spacing; for the
    stored lattice, centre - spacing / 2 on multiples of it), whatever pixel each burst starts
    at. Decimated from its own first pixel, a burst landed off that grid by up to half a
    displayed pixel, and to_dataset() rounded it onto the first burst's (the Tuerkiye pair at
    48 m: one burst drawn 12 m east). The pixel index of a centre c is
    round((c - c0) / d) + round((c0 - d / 2) / d) from one origin c0, the first burst's first
    centre: every burst on the grid of c0 gets the same index of the same position."""
    da = next(iter(dict.values(batch)))[var]
    origin = {'y': float(da.y.values[0]), 'x': float(da.x.values[0])}
    out = {}
    for key, ds in dict.items(batch):
        da = ds[var]
        sel = {}
        for dim, f, d in (('y', factor_y, dy), ('x', factor_x, dx)):
            if f == 1 or not da.sizes.get(dim, 0):
                sel[dim] = slice(None, None, f)
                continue
            c0 = float(da[dim].values[0])
            k = int(np.round((c0 - origin[dim]) / d)) + int(np.round((origin[dim] - d / 2) / d))
            sel[dim] = slice((-k) % f, None, f)
        out[key] = ds.isel(sel)
    # a burst decimated to nothing is dropped, as isel() drops it
    return batch._view(BatchCore._drop_empty(out))


def _tile_for_dask(block, s0, s1, y0, y1, x0, x1):
    """One tile of to_dataset(): dates [s0, s1) of a 3-D input block cut to rows [y0, y1) and columns [x0, x1); a 2-D block cut (s0 None)."""
    if s0 is None:
        return block[y0:y1, x0:x1]
    return block[s0:s1, y0:y1, x0:x1]


def _merge_stack_for_dask(offsets, picks, out_shape, fill_dtype, nodata, n_dates, *tiles):
    """One output block of to_dataset(): merge_tiles() of each of its n_dates dates, the dates looped in numpy inside, as (n_dates, ny, nx).
    picks[d][j] = (tile, date) of tile j of date d (date None: a 2-D tile); a tile is a cut of an input block or the whole block."""
    out = np.empty((n_dates,) + tuple(out_shape), dtype=fill_dtype)
    for d in range(n_dates):
        out[d] = utils_xarray.merge_tiles([tiles[t][np.newaxis] if s is None else tiles[t][s:s + 1] for t, s in picks[d]],
                                          offsets, out_shape, fill_dtype, nodata)
    return out


def _dissolve_pol_for_dask(da_current, das_others, wrap, extend, weight):
    """
    Module-level function for dissolving one polarization in dissolve().

    Defined at module level to avoid dask serialization issues with nested functions.
    When using dask distributed, closures with nested functions may not serialize correctly,
    causing random/incorrect behavior on workers.

    Args:
        da_current: xarray DataArray of current burst
        das_others: list of xarray DataArrays from overlapping bursts
        wrap: bool, True for wrapped phase (circular mean)
        extend: bool, True to fill NaN areas from overlapping bursts
        weight: float or None, weight of current burst

    Returns:
        numpy array with dissolved values
    """
    # Use exact coordinates from da_current - do NOT modify them
    ys = da_current.y.values
    xs = da_current.x.values

    # Reindex das_others to match da_current coordinates
    # Grids are consistent with exactly matched coordinates in overlap areas
    das_reindexed = []
    for d in das_others:
        das_reindexed.append(d.reindex(y=ys, x=xs, fill_value=np.nan))

    # the weighted mean on the common grid (utils_circular.dissolve_pol)
    return dissolve_pol(da_current.values, [d.values for d in das_reindexed], wrap, extend, weight, da_current.dtype)




def _dissolve_raw_for_dask(current_arr, current_y, current_x,
                            others_arrs, others_ys, others_xs,
                            wrap, extend, weight):
    """
    Dissolve using raw numpy arrays + coordinates.

    Receives raw arrays (dask resolves them to numpy before calling) and
    numpy coordinate arrays. Reconstructs minimal xarray DataArrays for
    the interp-based coordinate matching, then delegates to _dissolve_pol_for_dask.

    For 3D arrays (pair, y, x), iterates over first dim.
    """
    import xarray as xr

    if current_arr.ndim > 2:
        n_stack = current_arr.shape[0]
        slices = []
        for i in range(n_stack):
            da_c = xr.DataArray(current_arr[i], dims=['y', 'x'],
                                coords={'y': current_y, 'x': current_x})
            das_o = [xr.DataArray(arr[i], dims=['y', 'x'],
                                  coords={'y': y, 'x': x})
                     for arr, y, x in zip(others_arrs, others_ys, others_xs)]
            slices.append(_dissolve_pol_for_dask(da_c, das_o, wrap, extend, weight))
        return np.stack(slices, axis=0)
    else:
        da_c = xr.DataArray(current_arr, dims=['y', 'x'],
                            coords={'y': current_y, 'x': current_x})
        das_o = [xr.DataArray(arr, dims=['y', 'x'],
                              coords={'y': y, 'x': x})
                 for arr, y, x in zip(others_arrs, others_ys, others_xs)]
        return _dissolve_pol_for_dask(da_c, das_o, wrap, extend, weight)


def _dissolve_blocks_for_dask(plans, ys, xs, wrap, extend, weight, *blocks):
    """
    One task of dissolve(): the pair chunk of the current burst (the first of plans, ys and xs) and the parts of the
    overlapping bursts inside its box, joined from their stored blocks (utils_dask.window_blocks), then dissolved.
    """
    current, *others = join_blocks(plans, blocks)
    return _dissolve_raw_for_dask(current, ys[0], xs[0], others, ys[1:], xs[1:], wrap, extend, weight)


def _geometry_mask_block(block, y=None, x=None, geoms=None, block_info=None, res=None):
    """
    The polygon test of one block of a burst, lazily: True where the pixel centre of the block lies inside the geometries,
    rasterized as rio.clip does (rasterio geometry_mask, all_touched=False). The rows and columns of the block are read from
    block_info; its transform is built from the burst's own coordinates y and x and their resolution res, so no array
    larger than the block is built.
    """
    from . import utils_geometry as ug
    (y0, y1), (x0, x1) = block_info[None]['array-location']
    dx, dy = res
    return ug.geometry_mask((y1 - y0, x1 - x0), x[x0], y[y0], dx, dy, geoms)


class BatchCore(dict):
    """
    This class has 'pair' stack variable for the datasets in the dict and stores real values (correlation and unwrapped phase).
    
    Examples:
    intfs60_detrend = Batch(intfs60) - Batch(intfs60_trend)

    dss = intfs60_detrend.sel(['106_226487_IW2','106_226488_IW2','106_226489_IW2','106_226490_IW2','106_226491_IW2'])
    dss_fixed = dss + {'106_226490_IW2': 2.6, '106_226491_IW2': 3})

    intfs60_detrend.isel(1)
    intfs60_detrend.isel([0, 2])
    intfs60_detrend.isel(slice(1, None))

    THE OPERATOR RULE. A burst Dataset is a container of GRIDS, the
    variables carrying both y and x. Every operator -- arithmetic with a
    scalar, a DataArray or a Dataset in either order, comparisons, unary
    operators, numpy ufuncs, reductions, where() and the map helpers -- acts on
    the grids only, and every other variable (numeric or string, any dims)
    passes through unchanged. A Dataset without grids raises and names the
    variable to select. A Batch of DataArrays takes every operator directly;
    x.name and x['name'] both give it, as in xarray. A (y, x) grid keeps the
    batch's class (w['VV'] is a BatchWrap); any other variable or coordinate
    (BPR, near_range, residual, ref, y, ...) is a plain Batch. Class
    conversion (BatchWrap wraps) happens on explicit construction only,
    never on a selection or a mask.

    THE CLASS HOLDS ITS VALUES: BatchWrap(x) wraps float phase and
    BatchUnit(x) holds float units, and both raise for bool, integer or
    complex grids; BatchComplex(x) takes any dtype. A result the class does
    not keep -- a comparison, ~, np.isfinite() of a BatchWrap or a BatchUnit,
    any boolean result of a BatchComplex -- is a plain Batch (_as_class).

    A MASK MATCHES BY NAME (where(), mask()): a Dataset mask masks each grid
    by its grid of the same name, and a grid it lacks raises; a DataArray
    mask masks every grid. Non-grid variables pass through.

    A WEIGHT IS A BATCHUNIT: of Datasets, each grid weighted by its grid of
    the same name (a grid it lacks raises), or of one (y, x) DataArray that
    weights every grid. Anything else raises (_weight).

    A BATCH OF DATAARRAYS TAKES THE METHODS DIRECTLY: a DataArray in, a
    DataArray out (or the method's own named outputs). A method that needs
    the Dataset's non-grid variables (radar_wavelength, BPR, the radar
    geometry) raises for it and names them. Only the methods about named
    Dataset structure (plot, export, save, assign, merge, align) see it as
    one-variable Datasets (_DA_AS_DATASETS).
    """

    class CoordCollection:
        def __init__(self, ds):
            self._ds = ds
        def __getitem__(self, key):
            return self._ds.coords[key]
        def __contains__(self, key):
            return key in self._ds.coords
        def get(self, key, default=None):
            return self._ds.coords.get(key, default)
        def keys(self):
            return self._ds.coords.keys()
        def values(self):
            return self._ds.coords.values()
        def items(self):
            return self._ds.coords.items()

    @property
    def is_lazy(self) -> bool:
        """
        Check if batch data is lazy (dask arrays).

        Only GRIDDED variables count -- those carrying y and x. chunk1d() and
        chunk2d() rechunk exactly those and leave per-date metadata (BPR,
        startTime, fullBurstID, ...) alone, so requiring the metadata to be
        dask too would make the check unsatisfiable however the user chunks.
        Every operation that asks for lazy data works on the gridded arrays.

        Returns True if all gridded variables are dask arrays (lazy/deferred
        computation). Returns False if any has been computed to numpy.

        Returns
        -------
        bool
            True if data is lazy (dask), False if materialized (numpy).

        Examples
        --------
        >>> if phase.is_lazy:
        ...     phase = phase.compute()
        >>> assert not phase.is_lazy  # Now it's computed
        """
        import dask.array as da

        for key, ds in self.items():
            # a Dataset's variables, or a DataArray as its own one
            for var, arr in BatchCore._vars_of(ds).items():
                if 'y' not in arr.dims or 'x' not in arr.dims:
                    continue
                if not isinstance(arr.data, da.Array):
                    return False
            break  # Only check first burst
        return True

    @staticmethod
    def _require_lazy(batch, func_name: str):
        """
        Require that batch data is lazy (dask arrays) for memory-efficient processing.

        Parameters
        ----------
        batch : BatchCore
            Batch to validate.
        func_name : str
            Name of the calling function for error messages.

        Raises
        ------
        TypeError
            If data is not a dask array (e.g., numpy array from .compute(load=True)).
        """
        if not batch.is_lazy:
            # name the OFFENDING variable: reporting the first one prints the
            # type of a perfectly lazy array and hides which is materialised
            import dask.array as da
            offenders = []
            for key, ds in batch.items():
                for var, arr in BatchCore._vars_of(ds).items():
                    if 'y' not in arr.dims or 'x' not in arr.dims:
                        continue
                    if not isinstance(arr.data, da.Array):
                        offenders.append(f"{var} ({type(arr.data).__name__})")
                break
            raise TypeError(
                f"{func_name}() requires lazy (dask) data; these gridded "
                f"variables are materialised: {', '.join(offenders) or 'unknown'}. "
                f"Use .chunk('auto') to convert to dask arrays before calling {func_name}()."
            )

    def __init__(self, mapping: Mapping[str, xr.Dataset] | Stack | BatchComplex | None = None):
        from .Stack import Stack
        from .Batch import Batch
        from .BatchWrap import BatchWrap
        from .BatchUnit import BatchUnit
        from .BatchComplex import BatchComplex
        #print('BatchCore __init__', 0 if mapping is None else len(mapping))
        # Batch/etc. initialization won't filter out the data when it's a child class of BatchCore
        if isinstance(mapping, (Stack, BatchComplex)) and not isinstance(self, (Batch, BatchWrap, BatchUnit, BatchComplex)):
            real_dict = {}
            for key, ds in mapping.items():
                # pick only the data_vars whose dtype is not complex
                real_vars = [v for v in ds.data_vars if ds[v].dtype.kind != 'c' and tuple(ds[v].dims) == ('y', 'x')]
                real_dict[key] = ds[real_vars]
            mapping = real_dict
        #print('BatchCore __init__ mapping', mapping or {}, '\n')
        super().__init__(mapping or {})

    def from_dataset(self, data: xr.Dataset | xr.DataArray, **kwargs) -> Batch:
        """
        Create a Batch by selecting each burst's coordinates from a merged Dataset.

        The input Dataset should have been created via to_dataset() or have
        coordinates that are supersets of each burst's coordinates.

        Parameters
        ----------
        data : xr.Dataset or xr.DataArray
            The input data to split back into per-burst datasets. A Batch of
            DataArrays takes its own variable from a merged Dataset (the one
            x['VV'].to_dataset() returns) and gives DataArrays back; a merged
            DataArray (merged['VV']) splits into DataArrays.

        Returns
        -------
        Batch
            A new Batch with the same keys as self, each containing the
            selected subset of the Dataset (or of the DataArray).

        Examples
        --------
        # Round-trip: merge, process, split
        merged = batch.to_dataset()
        processed = some_processing(merged)
        result = batch.from_dataset(processed)
        """
        from .Batch import Batch
        from .utils_dask import rechunk2d

        # Validate input type: a merged Dataset, or a merged DataArray (merged['VV']), which
        # comes back as a Batch of DataArrays
        if not isinstance(data, (xr.Dataset, xr.DataArray)):
            raise TypeError(f"data must be xr.Dataset or xr.DataArray, got {type(data).__name__}")
        # A BATCH OF DATAARRAYS takes the merged Dataset's ONE variable: to_dataset()
        # always returns a Dataset, and the round trip gives DataArrays back. A DataArray is
        # one variable, so its name is never compared; a Dataset of several RAISES, to be picked
        first = next(iter(dict.values(self)), None)
        if isinstance(data, xr.Dataset) and isinstance(first, xr.DataArray):
            data = BatchCore._mask_of_dataarray(data, first, 'from_dataset', what='data')

        def rechunk_like(arr, src):
            """`arr` in the chunks of this burst's `src`: only the dims whose chunks differ are rechunked, a dim
            that matches (the pair dim) gets no layer."""
            if src is None or not hasattr(src.data, 'chunks'):
                return None
            chunks = dict(zip(src.dims, src.data.chunks))
            if isinstance(arr.data, np.ndarray):
                return arr.chunk(chunks)
            if hasattr(arr.data, 'chunks'):
                current = dict(zip(arr.dims, arr.data.chunks))
                differ = {dim: c for dim, c in chunks.items() if dim in current and current[dim] != c}
                if differ:
                    return arr.chunk(differ)
            return None

        out = {}
        for key, ds in dict.items(self):
            # Select burst's spatial extent - coordinates match exactly
            selected = data.sel(y=ds.y, x=ds.x)

            # Align non-spatial dims (pair, date) if needed
            for dim in data.dims:
                if dim not in ('y', 'x') and dim in ds.dims:
                    # Select matching size and assign burst's coordinates
                    selected = selected.isel({dim: slice(0, ds.sizes[dim])})
                    selected = selected.assign_coords({dim: ds.coords[dim]})

            # Rechunk to match self's chunk structure per burst: a burst's variables, or a
            # DataArray burst as its own one variable
            src_vars = BatchCore._vars_of(ds)
            if isinstance(selected, xr.DataArray):
                src = src_vars.get(selected.name, ds if isinstance(ds, xr.DataArray) else None)
                rechunked = rechunk_like(selected, src)
                if rechunked is not None:
                    selected = rechunked
            else:
                rechunked_vars = {}
                for var_name in selected.data_vars:
                    rechunked = rechunk_like(selected[var_name], src_vars.get(var_name))
                    if rechunked is not None:
                        rechunked_vars[var_name] = rechunked
                if rechunked_vars:
                    selected = selected.assign(rechunked_vars)

            # RESTORE THE PER-BURST METADATA FROM SELF. to_dataset() merges the
            # bursts into ONE raster, and only the grids can survive that: the
            # 1D geometry is per burst and per date, so a merged raster has
            # nowhere to put it. This Batch still holds it, and the split back
            # is where it belongs -- nothing else in the round trip knows both
            # halves.
            #
            # Without this an unwrapped phase comes back carrying no
            # radar_wavelength, near_range, earth_radius, SC_height_start,
            # rng_samp_rate or BPR, and nothing notices until a fit asks for
            # them: `KeyError: radar_wavelength` out of fit1d(), several cells
            # after the step that actually dropped it.
            #
            # Only what the merged Dataset did NOT bring back is restored, so
            # anything the processing computed keeps precedence over the
            # original, and only where the dims still line up.
            # A DataArray holds no metadata variables: only a Dataset burst carries them,
            # into a Dataset result.
            both = isinstance(ds, xr.Dataset) and isinstance(selected, xr.Dataset)
            carry = {v: ds[v] for v in ds.data_vars
                     if v not in selected.data_vars
                     and not ('y' in ds[v].dims and 'x' in ds[v].dims)
                     and all(d in selected.sizes
                             and selected.sizes[d] == ds.sizes[d]
                             for d in ds[v].dims)} if both else {}
            if carry:
                selected = selected.assign(carry)
            carry_coords = {c: ds.coords[c] for c in ds.coords
                            if c not in selected.coords
                            and all(d in selected.sizes
                                    and selected.sizes[d] == ds.sizes[d]
                                    for d in ds.coords[c].dims)}
            if carry_coords:
                selected = selected.assign_coords(carry_coords)
            if type(ds) is type(selected):
                for a_, v_ in ds.attrs.items():
                    selected.attrs.setdefault(a_, v_)
            out[key] = selected
        return Batch(out)

    # def __repr__(self):
    #     if not self:
    #         return f"{self.__class__.__name__}(empty)"
    #     n = len(self)
    #     if n <= 1:
    #         # delegate to the underlying dict repr
    #         return dict.__repr__(self)
    #     sample = next(iter(self.values()))
    #     if not 'date' in sample and not 'pair' in sample:
    #         return f'{self.__class__.__name__} object containing {len(self)} items'
    #     sample_len = f'{len(sample.date)} date' if 'date' in sample else f'{len(sample.pair)} pair'
    #     keys = list(self.keys())
    #     return f'{self.__class__.__name__} object containing {len(self)} items for {sample_len} ({keys[0]} ... {keys[-1]})'

    # def __repr__(self):
    #     if not self:
    #         return f"{self.__class__.__name__}(empty)"
    #     sample = next(iter(self.values()))  # pick any dataset
    #     # figure out which stack coord we have
    #     if 'date' in sample.coords:
    #         count = sample.coords['date'].size
    #         axis_name = 'date'
    #     elif 'pair' in sample.coords:
    #         count = sample.coords['pair'].size
    #         axis_name = 'pair'
    #     else:
    #         # fallback if neither coord is present
    #         return f"{self.__class__.__name__} containing {len(self)} items"
    #     keys = list(self.keys())
    #     return (
    #         f"{self.__class__.__name__} containing {len(self)} items "
    #         f"for {count} {axis_name} "
    #         f"({keys[0]} … {keys[-1]})"
    #     )

    def __repr__(self):
        # empty case
        if not self:
            return f"{self.__class__.__name__}(empty)"

        n = len(self)
        # single‐item: show the actual Dataset repr
        if n == 1:
            key, ds = next(iter(self.items()))
            return f"{self.__class__.__name__}['{key}']:\n{ds!r}"

        # multi‐item: show summary
        sample = next(iter(self.values()))
        
        # Handle CoordCollection objects
        if isinstance(sample, self.CoordCollection):
            keys = list(self.keys())
            return f"{self.__class__.__name__} coords containing {n} items ({keys[0]} … {keys[-1]})"
        
        if 'date' in sample.coords:
            count = sample.coords['date'].size
            axis = 'date'
        elif 'pair' in sample.coords:
            count = sample.coords['pair'].size
            axis = 'pair'
        else:
            return f"{self.__class__.__name__} containing {n} items"

        keys = list(self.keys())
        return (
            f"{self.__class__.__name__} containing {n} items "
            f"for {count} {axis} "
            f"({keys[0]} … {keys[-1]})"
        )

    def __or__(self, other):
        # Batch | Mapping
        if not isinstance(other, Mapping):
            return NotImplemented
        merged = dict(self)
        merged.update(other)
        return type(self)(merged)

    def __ror__(self, other):
        # Mapping | Batch
        if not isinstance(other, Mapping):
            return NotImplemented
        merged = dict(other)
        merged.update(self)
        return type(self)(merged)

    @property
    def data(self) -> xr.Dataset:
        """
        Return the single Dataset in this Batch.

        Raises
        ------
        ValueError
            if the Batch has zero or more than one item.
        """
        n = len(self)
        if n != 1:
            raise ValueError(f'Batch.data is only available for single-item Batches, but this Batch has {n} items')
        # return the only Dataset
        return next(iter(self.values()))

    # @property
    # def chunks(self) -> tuple[int, int, int]:
    #     sample = next(iter(self.values()))
    #     # for DatasetCoarsen extract the original Dataset
    #     if hasattr(sample, 'obj'):
    #         sample = sample.obj
    #     data_var = [var for var in sample.data_vars if (sample[var].ndim in (2,3) and sample[var].dims[-2:] == ('y','x'))][0]

    #     if sample[data_var].chunks is None:
    #         print ('WARNING: Batch.chunks undefined, i.e. the data is not lazy and parallel chunks processing is not possible.')
    #         return (1, -1, -1)
    #     else:
    #         return tuple(chunks[0] for chunks in sample[data_var].chunks)

    @property
    def crs(self) -> rio.crs.CRS:
        # read from a coordinates-only view: the rioxarray accessor is cached in the object it is read from (a reference
        # cycle object -> cache -> accessor -> object), which on the burst itself keeps its data (and the futures of a
        # computed batch) alive after the last reference is gone, until the garbage collector runs
        return next(iter(self.values())).coords.to_dataset().rio.crs

    @property
    def chunks(self) -> dict[str, int]:
        try:
            sample = next(iter(self.values()))
        except StopIteration:
            return {}

        # for DatasetCoarsen extract the original Dataset
        if hasattr(sample, 'obj'):
            sample = sample.obj
        if isinstance(sample, xr.DataArray):
            # a Batch of DataArrays: the chunks of the DataArray itself
            arr = sample
        else:
            data_var = [var for var in sample.data_vars if (sample[var].ndim in (2,3) and sample[var].dims[-2:] == ('y','x'))][0]
            arr = sample[data_var]

        chunks = arr.chunks
        #print ('chunks', chunks)
        if chunks is None:
            # Data is not lazy (numpy arrays) - return empty dict silently
            # Use batch.is_lazy to check if data is lazy before calling .chunks
            return {}

        # build dict of first‐chunk sizes, one chunk means chunk size 1 or -1
        return {dim: sizes[0] if len(sizes) > 1 else (1 if sizes[0] == 1 else -1) for dim, sizes in zip(arr.dims, chunks)}

    def __getitem__(self, key):
        """
        Access coordinates, data variables, or datasets in the batch.
        
        Parameters
        ----------
        key : str, list, or tuple
            If str: access coordinate or data variable across all datasets
            If list/tuple: select subset of datasets
            
        Returns
        -------
        Batch
            Batch of the requested coordinate/variable or selected datasets

        Raises
        ------
        KeyError
            if the key is neither a burst nor a name any burst carries.
        TypeError
            if a list names only non-spatial variables, or x[[]] on a batch of DataArrays.

        Notes
        -----
        A list keeps the listed spatial variables, every non-spatial one and the attributes: x[['VV']].
        x[[]] keeps the non-spatial ones alone, for x[[]].assign(VV=...).
        """
        # Handle list/tuple keys for variable selection (x[['VV']]): the listed spatial variables, every non-spatial
        # one (no y or x among its dims) and the attributes; x[[]] keeps the non-spatial ones alone. Lazy, as a selection.
        if isinstance(key, (list, tuple)):
            key = list(key)
            out = {}
            spatial = False
            for burst_id, ds in self.items():
                miss = [k for k in key
                        if isinstance(k, str) and k.endswith('²')
                        and k not in getattr(ds, 'data_vars', ())]
                if miss:
                    ds = ds.assign({k: self._square_of(ds, k, burst_id)
                                    for k in miss})
                if not isinstance(ds, xr.Dataset):
                    # a batch of DataArrays holds no variables to keep: x[[]] selects nothing
                    if not key:
                        raise TypeError("ERROR: x[[]] on a batch of DataArrays selects nothing: a DataArray is one variable. "
                                        "Select the grid itself, e.g. x['VV'].")
                    out[burst_id] = ds[key]
                    continue
                absent = [k for k in key if k not in ds.variables]
                if absent:
                    raise KeyError(absent[0])
                spatial = spatial or any('y' in ds[k].dims or 'x' in ds[k].dims for k in key)
                out[burst_id] = ds.drop_vars([v for v in ds.data_vars if v not in key
                                              and ('y' in ds[v].dims or 'x' in ds[v].dims)])
            # a list of non-spatial names only (x[['date']], x[['BPR']]): one line, the variable and the metadata named
            if self and key and not spatial:
                raise TypeError(f"ERROR: x[{key!r}] names no spatial variable (1-D variables and scalars only). "
                                f"Select one alone, e.g. {', '.join(f'x[{k!r}]' for k in key)}; x[[]] returns the metadata.")
            return self._view(out)

        # Try to access as a dataset key first
        if dict.__contains__(self, key):
            return super().__getitem__(key)
        # If not a dataset key, try to access as coordinate/variable
        return self._select_var(key)

    def _select_var(self, key):
        """The variable or coordinate `key` of every burst that carries it: a Batch
        of DataArrays, as xarray's ds[key] and ds.key both give.

        THE CLASS IS THE GRIDS'. A (y, x) grid keeps this batch's
        class: w['VV'] is wrapped phase and stays a BatchWrap, corr['VV'] a
        BatchUnit, intf['VV'] a BatchComplex. Anything else -- BPR,
        near_range, residual, ref, rep, y, x -- is not what the class
        describes and comes back as a plain Batch.

        A SELECTION IS NOT A CONSTRUCTION either way: no constructor runs
        (_view), so the values are the stored ones. A BatchWrap's w.BPR used
        to keep the class, and the next isel() or compute() rebuilt it through
        BatchWrap(...) and wrapped it into [-pi, pi].
        """
        subset = {
            k: ds[key] if not isinstance(ds, self.CoordCollection) else ds._ds.coords[key]
            for k, ds in self.items()
            if (isinstance(ds, self.CoordCollection) and key in ds._ds.coords) or
               (not isinstance(ds, self.CoordCollection)
                and (key in ds.coords or key in getattr(ds, 'data_vars', ())))
        }
        # NEITHER A BURST NOR A NAME ANY BURST CARRIES: that is a miss, and
        # a miss raises -- as __getattr__ raises AttributeError and
        # Stack.__getitem__ raises here. An empty Batch made a typo, and a
        # burst a selection dropped, read as a result that simply held
        # nothing. A name some bursts carry still returns those bursts.
        if not subset:
            raise KeyError(key)
        if all(BatchCore._is_grid(v) for v in subset.values()):
            return self._view(subset)
        from .Batch import Batch
        return BatchCore._view_as(Batch, subset)

    def _view(self, mapping):
        """This batch's class over `mapping`, WITHOUT the conversion its constructor
        applies (BatchWrap wraps to [-pi, pi]).

        Class conversion happens on EXPLICIT construction only -- BatchWrap(x)
        -- never on a selection or a mask taken from data that already is of
        this class: wrapping a boolean mask made it floats, and sel()
        then read the floats as labels and kept the wrong pairs.
        """
        return BatchCore._view_as(type(self), mapping)

    @staticmethod
    def _view_as(klass, mapping):
        """`klass` over `mapping` without running its constructor (see _view)."""
        out = dict.__new__(klass)
        dict.__init__(out, mapping)
        return out

    @staticmethod
    def _named_dtypes(mapping):
        """(name, dtype) of every grid of every Dataset in `mapping`, and of every
        DataArray; anything else (a coarsen() window) has none."""
        out = []
        for v in (dict.values(mapping) if isinstance(mapping, dict) else mapping.values()):
            if isinstance(v, xr.DataArray):
                out.append((v.name, v.dtype))
            elif isinstance(v, xr.Dataset):
                out += [(n, v[n].dtype) for n in v.data_vars if 'y' in v[n].dims and 'x' in v[n].dims]
        return out

    @classmethod
    def _keeps(cls, dtype) -> bool:
        """Whether a result of this dtype keeps the class (_as_class)."""
        return True

    @staticmethod
    def _require_float(mapping, what):
        """THE CLASS HOLDS ITS VALUES: BatchWrap and BatchUnit hold float grids
        only. `what` names the class and its values in the error."""
        for name, dt in BatchCore._named_dtypes(mapping or {}):
            if dt.kind != 'f':
                raise TypeError(f'ERROR: {what}, got {dt} {name}. Use Batch(x).')

    @staticmethod
    def _as_class(klass, mapping, view=False):
        """`klass` over an operation's result when the class keeps its values,
        otherwise a plain Batch.

        A BatchWrap holds wrapped float phase and a BatchUnit float units: a
        comparison, ~, np.isfinite() or astype(bool) of either is a mask, not a
        phase or a unit, and as a BatchWrap it was wrapped into floats, which
        sel() read as labels. A BatchComplex keeps any result but a boolean one.
        view=True skips the constructor (_view): a mask is not a construction.
        """
        if all(klass._keeps(dt) for _, dt in BatchCore._named_dtypes(mapping)):
            return BatchCore._view_as(klass, mapping) if view else klass(mapping)
        from .Batch import Batch
        return BatchCore._view_as(Batch, mapping)

    def _result(self, mapping, view=False):
        """This batch's class over an operation's result, or a plain Batch (_as_class)."""
        return BatchCore._as_class(type(self), mapping, view)

    def _like(self, mapping):
        """This batch's class over `mapping` as a resample or a reduction builds it: the constructor (BatchWrap overrides it
        to skip its wrap, see BatchWrap._like)."""
        return type(self)(mapping)

    @staticmethod
    def _square_of(ds, name, key='', actual_range=None):
        """`<var>²` built on demand from `<var>`: a VIRTUAL VARIABLE, no
        store holds it.

        It is `(v - centre)²` about the midpoint of the variable's own
        actual_range, not the raw square. `span{1, v, (v-c)²}` is
        `span{1, v, v²}` for any c, so the fit of ONE burst is the same either
        way while the numbers are not: the raw square of a map coordinate is a
        straight line to float32. One fit over several bursts needs one
        centre: `actual_range`, the base's range over all of them, replaces
        the variable's own. The centre travels in the variable's own
        attrs, so whatever evaluates the model later rebuilds exactly this
        and not a square about some other point.
        """
        base = name[:-1]
        if base not in getattr(ds, 'data_vars', ()) and base not in ds.coords:
            raise KeyError(
                f"'{name}' is the square of '{base}', which "
                f"{'burst ' + repr(key) if key else 'this dataset'} does not "
                f"carry. Nothing stores a squared variable; it is built from "
                f"its base, so the base has to be there.")
        v = ds[base]
        ar = actual_range if actual_range is not None else v.attrs.get('actual_range')
        if ar is None:
            raise ValueError(
                f"'{base}' carries no actual_range, so the centre of "
                f"'{name}' is unknown. Squaring about a measured midpoint "
                f"instead would make the variable depend on which crop it was "
                f"built from -- write the attribute.")
        from . import utils_detrend
        q_data, c, new_range = utils_detrend.centred_square(v.data, ar)
        q = v.copy(data=q_data)
        q.attrs = {k: val for k, val in v.attrs.items() if k != 'actual_range'}
        q.attrs['square_of'] = base
        q.attrs['square_centre'] = c
        q.attrs['actual_range'] = new_range
        return q

    def __getattr__(self, name: str):
        """Attribute-style access to a variable or coordinate: `x.name` is
        `x['name']`, a Batch of DataArrays, as xarray's ds.name is ds['name'].
        Only names that are not methods reach here, as in xarray."""
        if name.startswith('_') or name in ('keys', 'values', 'items', 'get'):
            raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

        if not self:
            raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

        try:
            return self._select_var(name)
        except KeyError:
            raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'") from None

    # A BATCH OF DATAARRAYS TAKES EVERY CORE METHOD DIRECTLY. A method on the
    # grids alone works variable by variable (_vars_of): a DataArray in, a DataArray
    # out, or the method's own named outputs (aspect(), stl()). A method that needs
    # the Dataset's non-grid variables -- radar_wavelength, BPR, the radar geometry --
    # raises for a DataArray at its start (_needs_dataset): the DataArray does not
    # carry them, and a fit without them is silently another fit.
    # ONLY THESE, ABOUT NAMED DATASET STRUCTURE BY DESIGN, see a Batch of DataArrays
    # as ONE-VARIABLE DATASETS named after the DataArray (what x[['name']] holds):
    # plot and export by name, the store layout, Dataset structure (assign,
    # rename_vars, merge) and align(), whose output adds the 'residual' variable.
    # So do the modules' own methods, which core does not define.
    _DA_AS_DATASETS = frozenset({
        'plot', 'plot2', 'rgb', 'to_dataframe', 'to_geojson', 'to_geopackage', 'to_vtk',
        'to_vtks', 'save', 'snapshot', 'assign', 'rename_vars', 'merge', 'align',
    })

    def __getattribute__(self, name):
        if name[0] != '_':
            first = next(iter(dict.values(self)), None)
            if isinstance(first, xr.DataArray):
                # a method or property of the Batch classes (the modules' ones included)
                for klass in type(self).__mro__:
                    if klass is dict:
                        break
                    attr = klass.__dict__.get(name)
                    if attr is not None:
                        if isinstance(attr, (FunctionType, property)) and \
                                (name in BatchCore._DA_AS_DATASETS or not BatchCore._is_core(attr)):
                            routed = getattr(BatchCore._as_datasets(self, name), name)
                            if name in BatchCore._DA_AS_DATASETS or not isinstance(attr, FunctionType):
                                return routed

                            # A MODULE METHOD gives its result in core's form: one (y, x) grid per burst comes back
                            # as the DataArray, as core's own methods return it (_form), not as a one-variable Dataset
                            def call(*args, **kwargs):
                                return BatchCore._as_dataarrays(routed(*args, **kwargs))
                            call.__name__, call.__doc__ = name, routed.__doc__
                            return call
                        break
        return dict.__getattribute__(self, name)

    @staticmethod
    def _as_dataarrays(result):
        """What a module method returned for a Batch of DataArrays, in core's form (_form): a Batch whose every
        burst is a Dataset of ONE (y, x) grid comes back as the grids' DataArrays, named as the grids are. Anything else
        (several variables, a burst without a grid, not a Batch) is returned as it is."""
        if not isinstance(result, BatchCore) or not len(result):
            return result
        out = {}
        for k, ds in dict.items(result):
            if not isinstance(ds, xr.Dataset) or len(ds.data_vars) != 1:
                return result
            (name, da), = ds.data_vars.items()
            if not BatchCore._is_grid(da):
                return result
            out[k] = da.rename(name)
        return result._view(out)

    @staticmethod
    def _is_core(attr) -> bool:
        """Whether a method is core insardev's, defined here. A module adds methods of its
        own or fills a core placeholder, and never wraps a core method."""
        fn = attr.fget if isinstance(attr, property) else attr
        return (getattr(fn, '__module__', None) or '').split('.')[0] == 'insardev'

    # the per-date radar geometry the scene-centre and pixelwise conversions read
    _GEOMETRY = ('radar_wavelength', 'near_range', 'rng_samp_rate', 'earth_radius', 'SC_height_start',
                 'SC_height_end', 'num_lines', 'num_rng_bins')

    @staticmethod
    def _needs_dataset(batch, what, names, action='Call it on the Dataset batch x.'):
        """A method that needs the Dataset's non-grid variables `names` RAISES for a Batch
        of DataArrays: a DataArray does not carry them, and without them the result
        is another one, silently -- a fit without its baselines, a trend without its epoch."""
        first = next(iter(dict.values(batch)), None)
        if isinstance(first, xr.DataArray):
            raise TypeError(f"ERROR: {what}() needs the Dataset ({', '.join(names)}), which "
                            f"x['{first.name}'] does not carry. {action}")

    @staticmethod
    def _needs_vars(batch, what, names, action='Call it on the Dataset batch x.'):
        """_needs_dataset(), and a Dataset burst without any of `names` RAISES too, naming
        them: x[['VV']] drops them as x['VV'] does, and the result is then another
        one, silently -- no height term, or another reference date."""
        BatchCore._needs_dataset(batch, what, names, action)
        for key, ds in dict.items(batch):
            missing = [n for n in names if n not in ds.variables] if isinstance(ds, xr.Dataset) else []
            if missing:
                raise KeyError(f"ERROR: {what}() needs {', '.join(missing)}, which burst {key} "
                               f"does not carry. {action}")

    @staticmethod
    def _as_datasets(batch, what):
        """A Batch of DataArrays as one-variable Datasets named after each DataArray, for `what`()
        (_DA_AS_DATASETS and the modules' methods only)."""
        out = {}
        for k, v in dict.items(batch):
            if isinstance(v, xr.DataArray):
                if v.name is None:
                    raise TypeError(f"ERROR: {what}() needs a named DataArray batch. Name it: x.rename('name').")
                if v.name in v.coords:
                    # a coordinate's own DataArray (x.BPR on pair products, x.pair) carries
                    # that coordinate, and xarray refuses a Dataset of it: the variable is
                    # the coordinate's values, so the coordinate itself is dropped
                    v = v.drop_vars(v.name)
                v = v.to_dataset()
            out[k] = v
        return batch._view(out)

    @staticmethod
    def _is_dataarray_batch(batch) -> bool:
        """A Batch of DataArrays: processed as xarray processes a DataArray, with or
        without (y, x) -- only a Batch of Datasets applies its operators to the grids only."""
        return isinstance(next(iter(dict.values(batch)), None), xr.DataArray)

    @staticmethod
    def _is_grid(da) -> bool:
        """A GRIDDED variable carries both y and x."""
        return 'y' in da.dims and 'x' in da.dims

    @staticmethod
    def _vars_of(value) -> dict:
        """{name: DataArray} of one burst: a Dataset's variables, or a DataArray as its own
        one variable. A method that works variable by variable takes a Batch of DataArrays
        directly through it, with no Dataset built and no name required."""
        if isinstance(value, xr.DataArray):
            return {value.name: value}
        return {v: value[v] for v in value.data_vars}

    @staticmethod
    def _acquisition_order(batch, who='to_dataset') -> list:
        """THE BURSTS IN ACQUISITION ORDER, earliest first: the one order of every merge
        of bursts, to_dataset() and fit1d_network()'s seams, where the MOST RECENT burst wins.

        Read from each burst's OWN startTime variable, the one
        a stack loads per date and pairs() gives per pair (the earlier of its two
        dates): a burst comes at its earliest startTime. S1 stores keep its fraction
        (since 2026-10-01: the subswaths of one burst number start within a second);
        equal times, in older whole-second stores, keep the fullBurstID order. NISAR
        keeps whole seconds, its scenes being about 35 s apart. A batch without startTime -- a
        transform grid or a Batch of DataArrays, by design -- is
        ordered by the fullBurstID numbers: within a track they count the
        acquisition cycles along the orbit, and the subswaths of a cycle are
        acquired IW1, IW2, IW3. The scene names of the other preprocessors are
        ordered the same way, by their numbers: track and frame, the frame counting
        along the orbit (NISAR 113_079, ALOS-2 129_4450_F4, ALOS-1 216_0680_343,
        Envisat and ERS ENV_399_2781_IS2, ERS_399_2781_IS2). The frame numbering
        restarts along the orbit (frames 0 to 7199 of the cycle, 7199 followed by 0):
        where the frame numbers of one track span more than half the cycle, the
        low numbers, below half the cycle, come after the high ones. Bursts only some of
        which carry startTime, or names of no such form, are ordered so with a WARNING."""
        import re
        import dask
        keys = list(batch.keys())
        # the frame numbers of one cycle along the orbit, restarting at 0 after the last
        cycle = 7200

        def natural(key):
            return [(0, int(p), '') if p.isdigit() else (1, 0, p) for p in re.split(r'(\d+)', str(key)) if p]
        # <track>_<burst or frame>[_<subswath or beam>], with the mission prefix of the ESA scenes
        form = r'([A-Z]+_)?(\d+)_(\d+)(_[A-Z]*\d+)?'
        parts = {k: re.fullmatch(form, str(k)) for k in keys}
        # the frames of each track (mission prefix and track): a track whose frames span more than
        # half the cycle crosses the restart, and its low frames are counted one cycle later
        frames = {}
        for k, m in parts.items():
            if m:
                frames.setdefault((m.group(1), int(m.group(2))), []).append(int(m.group(3)))
        wraps = {t for t, f in frames.items() if max(f) - min(f) > cycle // 2}

        def along_orbit(key):
            m = parts[key]
            if not m or (m.group(1), int(m.group(2))) not in wraps or int(m.group(3)) >= cycle // 2:
                return natural(key)
            return natural(f'{m.group(1) or ""}{m.group(2)}_{int(m.group(3)) + cycle}{m.group(4) or ""}')
        by_name = sorted(keys, key=along_orbit)
        if len(keys) < 2:
            return by_name
        timed = [isinstance(v, xr.Dataset) and 'startTime' in v.data_vars for v in (dict.__getitem__(batch, k) for k in keys)]
        if all(timed):
            # an opened store's startTime is lazy: every burst's in ONE compute
            starts = dask.compute(*[dict.__getitem__(batch, k)['startTime'].data for k in keys])
            first = {k: np.min(np.asarray(s, dtype='datetime64[us]')) for k, s in zip(keys, starts)}
            rank = {k: i for i, k in enumerate(by_name)}
            return sorted(keys, key=lambda k: (first[k], rank[k]))
        other = [str(k) for k in keys if not parts[k]]
        if other:
            print(f"WARNING: {who}(): {', '.join(other[:3])}{', ...' if len(other) > 3 else ''} "
                  f"{'is not a fullBurstID' if len(other) == 1 else 'are not fullBurstIDs'}: bursts ordered by name.")
        elif any(timed):
            print(f"WARNING: {who}(): {timed.count(False)} of {len(keys)} bursts carry no startTime: "
                  f"bursts ordered by fullBurstID.")
        return by_name

    def _start_from(self, source):
        """THIS BATCH WITH EACH BURST'S startTime FROM `source`: plot()'s own selection of the
        grids it draws drops it, and it is the burst order of the merge (_acquisition_order).
        The class and the grids stay as they are; a burst or a source without startTime is
        left as it is. Not for a transform's grids: they carry no time by design and merge
        in the fullBurstID order, and a startTime there collides with a scalar date
        coordinate of the data (a fit1d_network model's)."""
        out = {}
        for k, v in dict.items(self):
            s = dict.get(source, k)
            if isinstance(v, xr.Dataset) and isinstance(s, xr.Dataset) and 'startTime' in s.data_vars:
                v = v.assign(startTime=s['startTime'])
            out[k] = v
        return self._view(out)

    @staticmethod
    def _grids_of(value) -> dict:
        """{name: DataArray} of the (y, x) grids of one burst (_vars_of, grids only)."""
        return {n: a for n, a in BatchCore._vars_of(value).items() if BatchCore._is_grid(a)}

    @staticmethod
    def _form(value, out_vars, **dataset_kwargs):
        """A burst's result in its input's form: a DataArray burst gives its one
        output variable back as a DataArray, named as the output is; a Dataset burst gives
        xr.Dataset(out_vars, **dataset_kwargs). No Dataset is built for a DataArray.
        A DataArray with no output -- no (y, x) grid, or not one the method takes -- RAISES."""
        if isinstance(value, xr.DataArray):
            if not out_vars:
                if not BatchCore._is_grid(value):
                    raise BatchCore._no_grid_error(value)
                raise TypeError(f"ERROR: x['{value.name}'] ({value.dtype}, dims {tuple(value.dims)}) "
                                f"is not a grid this method takes.")
            (name, res), = out_vars.items()
            return res.rename(name)
        return xr.Dataset(out_vars, **dataset_kwargs)

    @staticmethod
    def _no_grid_error(value, who='x'):
        """THE ERROR FOR A BURST WITHOUT ANY (y, x) GRID, _form's text: a DataArray
        names itself and its dims, a Dataset lists its variables. `who` names the argument."""
        if isinstance(value, xr.DataArray):
            return TypeError(f"ERROR: {who}['{value.name}'] has no (y, x) grid, dims {tuple(value.dims)}.")
        names = [str(v) for v in value.data_vars]
        listed = ', '.join(names[:8]) + (', ...' if len(names) > 8 else '')
        return TypeError(f"ERROR: {who} has no (y, x) grid ({listed}).")

    @staticmethod
    def _weight_of(w, var):
        """The weight grid of one burst for the data grid `var`: a DataArray weight weights
        every grid as it is; a Dataset weight gives the grid of the same name for a
        Dataset's grid (_weight() matched the names), or its one grid for a DataArray, whose
        name is never compared (_weight() refused a weight with several)."""
        if w is None or isinstance(w, xr.DataArray):
            return w
        if var in w.data_vars:
            return w[var]
        grids = [n for n in w.data_vars if BatchCore._is_grid(w[n])]
        if len(grids) != 1:
            listed = ', '.join(str(n) for n in grids[:8]) + (', ...' if len(grids) > 8 else '')
            raise TypeError(f"ERROR: the weight has {len(grids)} grids ({listed}) for one DataArray. "
                            f"Pick one: weight['{grids[0] if grids else 'name'}'].")
        return w[grids[0]]

    @staticmethod
    def _grid_vars(ds) -> list:
        """The gridded variables of a Dataset; a Dataset without any RAISES."""
        grids = [v for v in ds.data_vars if 'y' in ds[v].dims and 'x' in ds[v].dims]
        if not grids:
            names = [str(v) for v in ds.data_vars]
            if not names:
                raise TypeError('ERROR: no (y, x) variables to operate on: the Dataset has none. '
                                "Select a variable: x['name'].")
            pick = next((v for v in names if ds[v].dtype.kind in 'biufc'), names[0])
            listed = ', '.join(names[:8]) + (', ...' if len(names) > 8 else '')
            raise TypeError(f"ERROR: no (y, x) variables to operate on ({listed}). Select one: x['{pick}'].")
        return grids

    @staticmethod
    def _mask_names(mgrids, names, how):
        """THE MASK RULE: a Dataset mask masks each grid `names` holds by its
        grid of the same name (`mgrids`); a grid it lacks RAISES. There is no
        case where one mask grid masks every grid: that is a DataArray mask."""
        for n in names:
            if n not in mgrids:
                raise ValueError(f"ERROR: mask has no variable {n}. Use a DataArray mask to mask every "
                                 f"variable: x.{how}(mask['{mgrids[0]}'])")

    @staticmethod
    def _mask_of_dataarray(mask, da, how, what='mask'):
        """THE VARIABLE OF A DATASET FOR A DATAARRAY: a DataArray is one variable by
        design and compares to a DataArray or to a Dataset of one variable, so its name
        is NEVER compared -- that is a Dataset's rule, which has many. A Dataset (`what`:
        a mask, a merged Dataset) gives its one variable (its one (y, x) grid for a
        gridded DataArray, whatever else rides along); several are ambiguous and RAISE."""
        names = [str(v) for v in mask.data_vars]
        if BatchCore._is_grid(da):
            names = [v for v in names if BatchCore._is_grid(mask[v])] or names
        if len(names) == 1:
            return mask[names[0]]
        if not names:
            raise ValueError(f"ERROR: the {what} has no variables for x.{how}().")
        listed = ', '.join(names[:8]) + (', ...' if len(names) > 8 else '')
        raise ValueError(f"ERROR: the {what} has {len(names)} variables ({listed}) for one DataArray. "
                         f"Pick one: x.{how}({what}['{names[0]}'])")

    @staticmethod
    def _no_grid(what, value):
        """THE ERROR FOR A MASK OR A WEIGHT WITHOUT (y, x) on Dataset data: it
        RAISES, never broadcasts -- such a mask is commonly a reduction,
        arr.mean(), that dropped y and x, and broadcast it is very hard to find."""
        if isinstance(value, xr.Dataset):
            names = list(value.data_vars)
            value = value[next((v for v in names if value[v].dtype.kind in 'biufc'), names[0])] if names else None
        name = getattr(value, 'name', None)
        dims = tuple(getattr(value, 'dims', ()))
        return TypeError(f"ERROR: {what} '{name}' has no (y, x) grid, dims {dims}: "
                         f"a reduction such as .mean() may have dropped y and x.")

    @staticmethod
    def _mask_grid(mask):
        """THE MASK RULE: a DataArray mask masks every grid of a Dataset; a
        mask without (y, x) RAISES there, as a Dataset mask without grids does. (A
        Batch of DataArrays takes its mask directly, as in xarray.)"""
        if isinstance(mask, xr.DataArray) and not BatchCore._is_grid(mask):
            raise BatchCore._no_grid('mask', mask)
        return mask

    @staticmethod
    def _mask_dataset(mask):
        """A Dataset mask needs (y, x) grids: one without any RAISES (_no_grid)."""
        if not any(BatchCore._is_grid(mask[v]) for v in mask.data_vars):
            raise BatchCore._no_grid('mask', mask)
        return BatchCore._grid_vars(mask)

    @staticmethod
    def _mask_extra_dims(mask, data, how):
        """A mask must not add dimensions to the data: xarray broadcasts a mask
        dimension the data lacks (a `pair` mask on a `date` stack) into the
        result without a word, so such a mask RAISES."""
        extra_dims = set(mask.dims) - set(data.dims)
        if extra_dims:
            raise ValueError(
                f"{how}() mask has extra dimensions {extra_dims} not in data. "
                f"Reduce the mask first, e.g. mask.mean() or mask.min() to collapse extra dims."
            )

    @staticmethod
    def _mask_on(mask, data):
        """The mask on the coordinates of the data, False where it says nothing: _mask_on(corr['VV'] > 0.3, phase['VV']).

        mask, data : xr.DataArray, the mask's dims all among the data's. In y and x a position takes the nearest mask
        pixel within 1.5 of the mask's pixels: a coarse mask ends up to one cell before the grid it was made from (the
        incomplete edge cells are trimmed), and farther away there is no mask. A mask of one row or column has no pixel
        size of its own and takes the data's. A pair matches by its ref and rep dates, a date by its exact label.
        """
        return BatchCore._mask_chunks(BatchCore._mask_extent(mask, data), data)

    @staticmethod
    def _mask_extent(mask, data):
        """The mask on the coordinates of the data, by the rule of _mask_on(): _mask_extent(corr['VV'] > 0.3, phase['VV'])."""
        import pandas as pd
        if 'pair' in mask.dims and 'pair' in data.dims and all(c in d.coords for d in (mask, data) for c in ('ref', 'rep')):
            # a pair is its ref and rep dates, as in sel(): the 'pair' label is a counter, equal for unrelated pairs() calls
            own, held = (pd.MultiIndex.from_arrays([d.coords[c].values for c in ('ref', 'rep')]) for d in (data, mask))
            at = held.get_indexer(own)
            found = np.flatnonzero(at >= 0)
            if not np.array_equal(at, np.arange(len(held))):
                mask = mask.isel(pair=at[found])
            mask = mask.assign_coords(pair=data['pair'].values[found])
        # the result's coordinates are the data's: the mask's own (ref and rep of a pair) would be filled with False too
        mask = mask.drop_vars([c for c in mask.coords if c not in mask.dims])
        for d in ('y', 'x'):
            if d in mask.indexes and d in data.indexes and not mask.indexes[d].equals(data.indexes[d]):
                c = next((c for c in (mask[d].values, data[d].values) if c.size > 1), None)
                pixel = 0.0 if c is None else abs(float(c[-1]) - float(c[0])) / (c.size - 1)
                mask = mask.reindex({d: data[d]}, method='nearest', tolerance=1.5 * pixel, fill_value=False)
        return mask.reindex_like(data, fill_value=False)

    @staticmethod
    def _mask_chunks(mask, data):
        """The mask in the (y, x) chunks of the data it masks: _mask_chunks(land, phase['VV']).

        mask, data : xr.DataArray on the same y and x. dask cuts both operands of where() at the chunk borders of
        either, so the mask is rechunked and the data never is. Data without dask leaves the mask as it is.
        """
        if data.chunks is None:
            return mask
        sizes = dict(zip(data.dims, data.chunks))
        # the values only: DataArray.chunk() would turn the coordinates into dask arrays too
        return mask.copy(data=mask.variable.chunk({d: sizes[d] for d in ('y', 'x') if d in mask.dims and d in sizes}).data)

    def _mask_bursts(self, mask):
        """A batch mask has the data's bursts, or RAISES naming the first that differs: ph._mask_bursts(corr > 0.3)."""
        lack = [k for k in self.keys() if not dict.__contains__(mask, k)]
        extra = [k for k in mask.keys() if not dict.__contains__(self, k)]
        if lack or extra:
            raise ValueError(f"ERROR: the mask has no burst {lack[0]}." if lack else
                             f"ERROR: the mask has burst {extra[0]}, which the data lacks.")

    def _same_bursts(self, other):
        """The other batch of an operator has every burst of this one, on the same y and x, or RAISES naming the first
        that differs: phase._same_bursts(trend).

        other : BatchCore, or a plain dict of per-burst values (align()'s coefficients), which may leave bursts out and
        is not checked. xarray keeps only the common pixels of two grids, so one cropped batch would cut some bursts of
        the result and leave the others whole.
        """
        if not isinstance(other, BatchCore):
            return
        for k, ds in self.items():
            if not dict.__contains__(other, k):
                raise ValueError(f"ERROR: the other batch has no burst {k}.")
            a, b = ds.indexes, dict.__getitem__(other, k).indexes
            if any(d in a and d in b and not a[d].equals(b[d]) for d in ('y', 'x')):
                raise ValueError(f"ERROR: the other batch has another extent of burst {k}.")

    @staticmethod
    def _weight(weight, data=None, name='weight', required=False, by_name=True):
        """A WEIGHT IS A BATCHUNIT, checked where a function starts.

        None is no weight. Anything but a BatchUnit RAISES: the Batches methods
        took their second element only when it was a BatchUnit and dropped any
        other without a word, and the rest took any dict and failed later, or
        not at all. Given `data` (the batch the weight applies to), every burst
        of it needs a weight -- one missing was skipped, unweighted -- and a
        BatchUnit of (y, x) DataArrays, BatchUnit(corr['VV']) or corr['VV'],
        weights every grid of its burst. The weight comes back as it is, never
        converted: _weight_of(weight[key], var) gives the grid for `var`.

        A DATASET WEIGHT MATCHES BY NAME, as a Dataset mask does: each grid of
        `data` is weighted by the weight's grid of the same name, and a grid it
        lacks RAISES -- gaussian() smoothed such a grid
        unweighted and rmse() took the weight's first grid instead, without a
        word. by_name=False skips the match for a caller that weights every grid
        by one grid of the weight (Batches.coherent()). required=True raises for
        None too, where the weight is not optional (goldstein()). A Batch of
        DATAARRAYS is one variable per burst by design: no name is compared, it
        takes the Dataset weight's one grid, and a weight with several raises,
        to be picked (weight['VV']) -- as a DataArray takes a Dataset mask.
        """
        import xarray as xr
        from .BatchUnit import BatchUnit
        if weight is None and not required:
            return None
        if not isinstance(weight, BatchUnit):
            # a boolean or integer weight is not a unit and BatchUnit() refuses it:
            # the hint converts it, instead of sending the caller back and forth
            m = weight if isinstance(weight, dict) else (
                {'': weight} if isinstance(weight, (xr.Dataset, xr.DataArray)) else {})
            cast = any(dt.kind != 'f' for _, dt in BatchCore._named_dtypes(m))
            hint = f"BatchUnit({name}.astype('float32'))" if cast else f'BatchUnit({name})'
            raise TypeError(f'ERROR: {name} must be a BatchUnit, got {type(weight).__name__}. Use {hint}.')
        if data is None:
            return weight
        missing = [k for k in data.keys() if not dict.__contains__(weight, k)]
        if missing:
            more = f' and {len(missing) - 1} more' if len(missing) > 1 else ''
            raise ValueError(f'ERROR: {name} has no burst {missing[0]}{more}. '
                             f'Give a {name} for every burst.')
        for k in data.keys():
            wv = dict.get(weight, k)
            # a Dataset weight without (y, x) grids RAISES: it broadcast, or
            # failed deep in the kernel on a shape
            if isinstance(wv, xr.Dataset) and not any(BatchCore._is_grid(wv[n]) for n in wv.data_vars):
                raise BatchCore._no_grid(name, wv)
        if by_name:
            for k in data.keys():
                wv = dict.get(weight, k)
                if not isinstance(wv, xr.Dataset):
                    continue
                d = dict.get(data, k)
                if isinstance(d, xr.Dataset):
                    names = [n for n in d.data_vars if BatchCore._is_grid(d[n])]
                else:
                    # A DATAARRAY IS ONE VARIABLE by design: no name is compared, it takes the
                    # weight's one grid (_weight_of), and a weight with several is ambiguous
                    names = []
                    grids = [str(n) for n in wv.data_vars if BatchCore._is_grid(wv[n])]
                    if isinstance(d, xr.DataArray) and BatchCore._is_grid(d) and len(grids) > 1:
                        listed = ', '.join(grids[:8]) + (', ...' if len(grids) > 8 else '')
                        raise ValueError(f"ERROR: {name} has {len(grids)} grids ({listed}) for one DataArray. "
                                         f"Pick one: {name}['{grids[0]}'].")
                lack = [n for n in names if n not in wv.data_vars]
                if lack:
                    have = [n for n in wv.data_vars if BatchCore._is_grid(wv[n])]
                    form = f"{name}['{have[0]}']" if have else f"{name}['name']"
                    raise ValueError(f'ERROR: {name} has no variable {lack[0]}. Use a DataArray {name} '
                                     f'to weight every variable: {form}.')
                flat = [n for n in names if not BatchCore._is_grid(wv[n])]
                if flat:
                    raise BatchCore._no_grid(name, wv[flat[0]])
        for v in dict.values(weight):
            # a DataArray weight without (y, x) RAISES too; one with them is taken as it
            # is, no Dataset built: _weight_of() gives it for every grid
            if isinstance(v, xr.DataArray) and not BatchCore._is_grid(v):
                raise BatchCore._no_grid(name, v)
        return weight

    @staticmethod
    def _no_common_grids(grids, ogrids):
        """RAISES the one-line TypeError of two Datasets with no gridded variable name in common, naming both sides."""
        raise TypeError(f"ERROR: no common (y, x) variables to operate on: {[str(v) for v in grids]} "
                        f"and {[str(v) for v in ogrids]}. Select one: y['{ogrids[0]}'].")

    @staticmethod
    def _binary_vars(ds, other, op):
        """`op(ds, other)` by THE OPERATOR RULE, for every operator on a burst.

        A Dataset is a container of GRIDS: an operator acts on its gridded
        variables -- those carrying both y and x -- and every other variable
        (numeric or string, any dims: burst ids, radar metadata, per-date
        polynomials, a 'residual') passes through from the Dataset unchanged,
        always. There is no second mode: a Dataset with no gridded variable
        raises, naming its variables, and the caller selects the one it means
        as a DataArray, x['HH'] / 2, where the operation is unambiguous.

        A DataArray takes the operator directly. Against a Dataset it applies to
        each gridded variable of the Dataset, and the Dataset's other variables
        pass through, in either order.

        Dataset op Dataset pairs the two by gridded variable name, as xarray
        does; with no name in common it raises instead of returning nothing.
        A field that applies to every polarisation is a DataArray, x * w['VV'].
        """
        if isinstance(ds, xr.DataArray):
            if isinstance(other, xr.Dataset):
                return BatchCore._binary_vars(other, ds, lambda a, b: op(b, a))
            return op(ds, other)
        # a grid of bytes is not a number (fit3d_network fit): it passes through too
        grids = [v for v in BatchCore._grid_vars(ds) if ds[v].dtype.kind != 'V']
        rhs = other
        if isinstance(other, xr.Dataset):
            ogrids = [v for v in BatchCore._grid_vars(other) if other[v].dtype.kind != 'V']
            if not set(grids) & set(ogrids):
                BatchCore._no_common_grids(grids, ogrids)
            rhs = other[ogrids]
        res = op(ds[grids], rhs)
        for v in ds.data_vars:
            if v not in grids:
                res[v] = ds[v]
        res.attrs = ds.attrs
        return res

    def __add__(self, other):
        if not BatchCore._is_operand(other):
            return NotImplemented
        # scalar + batch. Routed through _binary_vars like the Dataset case:
        # a bare `v + other` hits the string metadata and raises UFuncTypeError
        if isinstance(other, _RULE_OPERANDS):
            import operator as _operator
            return self._result({k: BatchCore._binary_vars(v, other, _operator.add)
                               for k, v in self.items()})
        self._same_bursts(other)
        keys = self.keys()
        import operator as _operator
        return self._result({k: (BatchCore._binary_vars(self[k], other[k], _operator.add)
                              if k in other else self[k]) for k in keys})

    def __radd__(self, other):
        # scalar + batch → same as batch + scalar
        return self.__add__(other)

    @staticmethod
    def _on_pair_chunks(correction, grid):
        """The lazy per-pair `correction` on the pair chunks of `grid`: it is built pair by pair, and an operator would cut the grid
        into one chunk per pair to match it."""
        if not correction.chunks or 'pair' not in correction.dims or correction.sizes['pair'] != grid.sizes.get('pair'):
            return correction
        chunks = grid.data.chunks[grid.get_axis_num('pair')] if grid.chunks else -1
        return correction.chunk({'pair': chunks})

    def _sub_coeffs(self, k, ds, val):
        """`ds - val` for one burst, where `val` may be per-pair polynomial
        coefficients from align(): [[ramp, off], ...] (degree 1), [off, ...]
        (degree 0) or [ramp, offset] (one pair). The correction is a DataArray
        (polyval), so it subtracts from every grid by the operator rule."""
        import operator as _operator
        if not isinstance(val, (list, tuple)) or len(val) == 0:
            return BatchCore._binary_vars(ds, val, _operator.sub)
        sample_da = ds if isinstance(ds, xr.DataArray) else ds[BatchCore._grid_vars(ds)[0]]
        has_pair_dim = 'pair' in sample_da.dims
        n_pairs = sample_da.sizes.get('pair', 1)
        if isinstance(val[0], (list, tuple)):
            # multi-pair degree=1: [[ramp0, off0], [ramp1, off1], ...]
            return BatchCore._binary_vars(ds, self._view({k: ds}).polyval({k: val})[k], _operator.sub)
        if has_pair_dim and len(val) == n_pairs:
            # multi-pair degree=0: [off0, off1, ...], concrete scalars or dask 0-d arrays
            if any(hasattr(v, 'dask') for v in val):
                import dask.array as _da
                offsets = BatchCore._on_pair_chunks(xr.DataArray(_da.stack(val), dims=['pair']), sample_da)
            else:
                offsets = xr.DataArray(val, dims=['pair'])
            return BatchCore._binary_vars(ds, offsets, _operator.sub)
        if len(val) == 1:
            # a single value wrapped in a list: [offset]
            return BatchCore._binary_vars(ds, val[0], _operator.sub)
        # single pair degree=1: [ramp, offset]
        return BatchCore._binary_vars(ds, self._view({k: ds}).polyval({k: val})[k], _operator.sub)

    def __sub__(self, other):
        if not BatchCore._is_operand(other):
            return NotImplemented
        # batch - scalar
        if isinstance(other, _RULE_OPERANDS):
            import operator as _operator
            return self._result({k: BatchCore._binary_vars(v, other, _operator.sub)
                               for k, v in self.items()})
        # THE LISTS SUBTRACT FROM THE GRIDS, as every operator does: a
        # whole-Dataset `ds - offsets` reached the per-pair metadata too, so
        # align() on an unwrapped phase shifted radar_wavelength by the burst's
        # offset, for fit1d() and predict() to read, and raised TypeError on the
        # burst strings. _binary_vars is the one place that rule lives.
        self._same_bursts(other)
        return self._result({k: (self._sub_coeffs(k, self[k], other[k]) if k in other else self[k])
                           for k in self.keys()})

    def __rsub__(self, other):
        # scalar - batch: the operand order is flipped, the metadata rule is not
        if isinstance(other, _RULE_OPERANDS):
            return self._result({k: BatchCore._binary_vars(v, other, lambda a, b: b - a)
                               for k, v in self.items()})
        return NotImplemented

    def __mul__(self, other):
        if not BatchCore._is_operand(other):
            return NotImplemented
        # batch * scalar
        if isinstance(other, _RULE_OPERANDS):
            import operator as _operator
            return self._result({k: BatchCore._binary_vars(v, other, _operator.mul)
                               for k, v in self.items()})
        self._same_bursts(other)
        keys = self.keys()
        import operator as _operator
        return self._result({k: (BatchCore._binary_vars(self[k], other[k], _operator.mul)
                              if k in other else self[k]) for k in keys})

    def __rmul__(self, other):
        if not isinstance(other, _RULE_OPERANDS):
            return NotImplemented
        # scalar * batch
        return self._result({k: BatchCore._binary_vars(v, other, lambda a, b: b * a)
                           for k, v in self.items()})

    def __truediv__(self, other):
        if not BatchCore._is_operand(other):
            return NotImplemented
        # batch / scalar
        if isinstance(other, _RULE_OPERANDS):
            import operator as _operator
            return self._result({k: BatchCore._binary_vars(v, other, _operator.truediv)
                               for k, v in self.items()})
        self._same_bursts(other)
        keys = self.keys()
        import operator as _operator
        return self._result({k: (BatchCore._binary_vars(self[k], other[k], _operator.truediv)
                              if k in other else self[k]) for k in keys})

    def __rtruediv__(self, other):
        # scalar / batch: flipped operands, same metadata rule
        if isinstance(other, _RULE_OPERANDS):
            return self._result({k: BatchCore._binary_vars(v, other, lambda a, b: b / a)
                               for k, v in self.items()})
        return NotImplemented

    def __neg__(self):
        # -batch: the grids negated, the rest carried
        return self._result({k: BatchCore._binary_vars(v, None, lambda a, _: -a) for k, v in self.items()})

    def __abs__(self):
        # abs(batch) is batch.abs(): the grids' magnitude, the rest carried (a
        # BatchComplex gives a real Batch); Python had no abs() for a batch at all
        return self.abs()

    @staticmethod
    def _is_operand(other):
        """The other operand of a binary operator, by type: a scalar or an array of the operator rule, or a dict -- a
        BatchCore is one, and align() passes its per-burst coefficients as a plain dict. Any other object, a Stack or a list,
        is not an operand: the operator returns NotImplemented and Python raises its own TypeError."""
        return isinstance(other, _RULE_OPERANDS + (dict,))

    def _binop(self, other, op):
        """
        generic helper for any binary operator `op(ds, other)` or `op(ds, other_ds)`

        A comparison or a logical operator follows the operator rule
        (_binary_vars): it acts on the grids and carries the metadata through --
        numpy raises UFuncTypeError comparing the burst strings with a number,
        so `corr >= 0.3` failed on any Batch carrying them. A MASK IS NOT A
        CONSTRUCTION, and not a phase or a unit either: a boolean result of any
        class is a plain Batch (_as_class), never wrapped into floats.
        """
        if isinstance(other, _RULE_OPERANDS):
            return self._result({k: BatchCore._binary_vars(ds, other, op) for k, ds in self.items()}, view=True)
        elif isinstance(other, BatchCore):
            self._same_bursts(other)
            return self._result({k: BatchCore._binary_vars(self[k], other[k], op) for k in self}, view=True)
        else:
            return NotImplemented

    def __gt__(self, other):   return self._binop(other, operator.gt)
    def __lt__(self, other):   return self._binop(other, operator.lt)
    def __ge__(self, other):   return self._binop(other, operator.ge)
    def __le__(self, other):   return self._binop(other, operator.le)
    def __eq__(self, other):   return self._binop(other, operator.eq)
    def __ne__(self, other):   return self._binop(other, operator.ne)

    @staticmethod
    def _bitwise_grids(sym, *operands):
        """`&`, `|` and `~` are bitwise: numpy defines them on boolean and integer arrays only and raises its own ufunc
        error on a float or complex one. The grids of every batch or array operand are checked by dtype, which is
        metadata (nothing is computed), before the operator runs; a scalar operand is left to numpy, and an object that
        is not an operand still gets NotImplemented from _binop()."""
        for obj in operands:
            if isinstance(obj, BatchCore):
                items = obj.values()
            elif isinstance(obj, (xr.Dataset, xr.DataArray)):
                items = (obj,)
            else:
                continue
            for ds in items:
                arrays = [ds] if isinstance(ds, xr.DataArray) else \
                    [ds[v] for v in ds.data_vars if 'y' in ds[v].dims and 'x' in ds[v].dims]
                for da in arrays:
                    if da.dtype.kind not in 'biu':
                        raise TypeError(f"ERROR: {sym} needs boolean or integer grids, got {da.dtype} '{da.name}'.")

    def __and__(self, other):
        if isinstance(other, _RULE_OPERANDS + (BatchCore,)):
            BatchCore._bitwise_grids('&', self, other)
        return self._binop(other, operator.and_)

    def __or__(self, other):
        if isinstance(other, _RULE_OPERANDS + (BatchCore,)):
            BatchCore._bitwise_grids('|', self, other)
        return self._binop(other, operator.or_)

    def __ior__(self, other):
        # the inherited dict.__ior__ is an update: it would replace the mask, in place and for every name bound to it
        return self | other

    # the mask a comparison made carries its metadata unchanged, and numpy has no ~ for a string or a float
    def __invert__(self):
        BatchCore._bitwise_grids('~', self)
        return self._result({k: BatchCore._binary_vars(v, None, lambda a, _: ~a)
                             for k, v in self.items()}, view=True)

    # reversed ops
    __rgt__ = __gt__
    __rlt__ = __lt__
    __rand__ = __and__
    __ror__ = __or__

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        """
        Support numpy ufuncs on Batch objects, e.g.:
        - np.exp(-1j * intfs)
        - np.isfinite(weight)
        - np.abs(batch)
        """
        # only handle the normal call
        if method != "__call__":
            return NotImplemented

        # find the first Batch among inputs
        batch = next((x for x in inputs if isinstance(x, BatchCore)), None)
        if batch is None:
            return NotImplemented

        for inp in inputs:
            batch._same_bursts(inp)

        # THE OPERATOR RULE (_binary_vars): a Dataset argument gives the ufunc its
        # grids, and the first Dataset's other variables pass through; a
        # DataArray is taken directly
        result = {}
        for k in batch.keys():
            # build the argument list for this key
            args = [
                inp[k] if isinstance(inp, BatchCore) else inp
                for inp in inputs
            ]
            carrier = next((a for a in args if isinstance(a, xr.Dataset)), None)
            args = [a[BatchCore._grid_vars(a)] if isinstance(a, xr.Dataset) else a for a in args]
            res = ufunc(*args, **kwargs)
            if carrier is not None and isinstance(res, xr.Dataset):
                for v in carrier.data_vars:
                    if not BatchCore._is_grid(carrier[v]):
                        res[v] = carrier[v]
                res.attrs = carrier.attrs
            result[k] = res

        return self._result(result)

    # def iexp(self):
    #     """
    #     np.exp(-1j * intfs)
    #     """
    #     import numpy as np
    #     return np.exp(1j * self)

    # def conj(self) -> BatchWrap:
    #     """
    #     Return a new BatchWrap in which each complex dataset has been
    #     replaced with its complex conjugate.

    #     Example:
    #     intfs.iexp().conj() for np.exp(-1j * intfs)
    #     """
    #     return type(self)({
    #         k: ds.conj()
    #         for k, ds in self.items()
    #     })

    def _map_grids(self, func, _numeric_only=True, **kwargs) -> dict:
        """func(DataArray) -> DataArray on the GRIDS of every burst, by the operator
        rule (_binary_vars): every other variable -- numeric or string, any dims
        -- passes through unchanged, a Dataset without grids raises and a
        DataArray takes func directly. A plain dict, for the caller's class.
        _numeric_only=False applies func to every grid whatever its dtype (a
        boolean mask too), as astype() needs."""
        def apply(ds):
            if isinstance(ds, xr.DataArray):
                return func(ds, **kwargs)
            grids = BatchCore._grid_vars(ds)
            result_vars = {}
            for var in ds.data_vars:
                da = ds[var]
                # the grids only, and of those the numeric ones, as before
                if var in grids and (not _numeric_only or np.issubdtype(da.dtype, np.number)):
                    result_vars[var] = func(da, **kwargs)
                else:
                    result_vars[var] = da
            result = xr.Dataset(result_vars)
            result.attrs = ds.attrs
            return result

        return {k: apply(ds) for k, ds in self.items()}

    def map_da(self, func, **kwargs):
        """Apply func(DataArray) → DataArray to the gridded variables of every
        dataset, or to every DataArray of a Batch of DataArrays.

        THE OPERATOR RULE: the (y, x) variables are the data; every other
        variable passes through unchanged -- the radar metadata was converted
        before, clip() set near_range to 1.0 and ** squared radar_wavelength.
        A Dataset without (y, x) variables raises.
        """
        return self._result(self._map_grids(func, **kwargs))

    def astype(self, dtype, **kwargs):
        # EVERY grid is converted, whatever its dtype: the numeric-only map helpers
        # pass a boolean grid through, so (ph > 0).astype('float32') stayed boolean
        # while the DataArray form (ph['VV'] > 0).astype('float32') converted
        return self._result(self._map_grids(lambda da: da.astype(dtype), _numeric_only=False, **kwargs))
    
    def abs(self, **kwargs):
        return self.map_da(lambda da: xr.ufuncs.abs(da), **kwargs)

    def square(self, **kwargs):
        return self.map_da(lambda da: xr.ufuncs.square(da), **kwargs)

    def sqrt(self, **kwargs):
        return self.map_da(lambda da: xr.ufuncs.sqrt(da), **kwargs)

    def log10(self, **kwargs):
        return self.map_da(lambda da: xr.ufuncs.log10(da), **kwargs)

    def multiply(self, value, **kwargs):
        return self.map_da(lambda da: da * value, **kwargs)

    def divide(self, value, **kwargs):
        return self.map_da(lambda da: da / value, **kwargs)

    def clip(self, min=None, max=None, **kwargs):
        return self.map_da(lambda da: da.clip(min=min, max=max), **kwargs)

    def isfinite(self, **kwargs):
        return self.map_da(lambda da: xr.ufuncs.isfinite(da), **kwargs)

    def fillna(self, value=0, **kwargs):
        """Replace NaN with `value`, e.g. `velocity.fillna(0)`.

        The twin of `where()`: that one makes holes, this one closes them. It
        is what a plot or an export wants, where NaN is drawn as nothing and a
        reader cannot tell an unsolved pixel from a missing one -- and nothing
        the analysis wants, since a filled pixel then carries a number no
        measurement produced.

        NUMERIC VARIABLES ONLY, as every elementwise method here works:
        map_da() passes strings and objects through untouched, so the burst id
        and the rest of the metadata that rides along in each dataset are not
        candidates for filling.
        """
        return self.map_da(lambda da: da.fillna(value), **kwargs)

    # def where(self, cond, other=0):
    #     # cond can be a BatchWrap of booleans
    #     if isinstance(cond, BatchWrap):
    #         return type(self)({
    #             k: ds.where(cond[k], other)
    #             for k, ds in self.items()
    #         })
    #     else:
    #         return self.map_da(lambda da: da.where(cond, other), keep_attrs=True)

    # def where(self, cond, other=0, **kwargs):
    #     """
    #     Batch‐wise .where:
        
    #     - if `cond` is a Batch (or BatchWrap) with exactly the same keys:
    #         * when other==0 → do ds * mask  (very fast, no alignment)
    #         * otherwise   → ds.where(mask, other, **kwargs)
    #     - else:
    #         broadcast a single mask or scalar/DataArray
    #         into every var via `map_da(lambda da: da.where(cond, other, **kwargs))`.
    #     """
    #     # per‐burst mask
    #     if hasattr(cond, 'keys') and set(cond.keys()) == set(self.keys()):
    #         print ('X')
    #         out = {}
    #         for k, ds in self.items():
    #             mask = cond[k]
    #             # if mask coords don't exactly match ds, you can
    #             # uncomment the next line to reindex first:
    #             # mask = mask.reindex_like(ds, method='nearest')
                
    #             if other == 0:
    #                 # blaze past .where with a simple multiply
    #                 out[k] = ds * mask
    #             else:
    #                 out[k] = ds.where(mask, other, **kwargs)
    #         return type(self)(out)

    #     # single‐mask/scalar-broadcast case:
    #     return self.map_da(lambda da: da.where(cond, other, **kwargs), **kwargs)


    # def where(self, cond, other=0, **kwargs):
    #     """
    #     Batch-wise .where: if cond is another Batch with exactly the same keys,
    #     do each ds.where(mask, other), otherwise fall back to per-DataArray broadcast.
    #     """
    #     # 1) fast path: cond is a Batch with the same bursts
    #     if isinstance(cond, Batch) and set(cond.keys()) == set(self.keys()):
    #         return type(self)({
    #             k: ds.where(cond[k], other, **kwargs)
    #             for k, ds in self.items()
    #         })

    #     # 2) broadcast a single mask/scalar to every var
    #     return self.map_da(lambda da: da.where(cond, other, **kwargs), **kwargs)

    def where(self, cond, other=xr.core.dtypes.NA, **kwargs):
        """
        Batch-wise .where: keep the values where `cond` is True, `other` elsewhere.

        `other` defaults to xarray's missing value (xarray.core.dtypes.NA), as
        xarray's own where(): NaN in the grid's dtype for float and complex
        grids, and an integer or bool grid promoted to the float dtype xarray
        picks for it.

        `cond` is a Batch with the same bursts (a mask per burst, a coarser one
        too: each pixel takes the nearest mask pixel), or a scalar or a
        DataArray applied to every grid by map_da(). A Batch mask acts within
        its own extent plus 1.5 of its pixels in y and x and on its own dates
        and pairs, a pair being its ref and rep dates; outside them the data
        are masked.

        keep_attrs=True argument can be used to preserve attributes of the original data.

        Examples
        --------
        >>> ph.where(corr > 0.3)          # VV by corr's VV (and VH by VH)
        >>> ph.where(corr['VV'] > 0.3)    # every grid by corr's VV

        THE MASK RULE: only the (y, x) variables are masked, everything
        else passes through, and the mask's own metadata plays no part. A
        DATASET mask (corr > 0.3) masks each grid by its grid of the SAME NAME
        -- VV by VV, VH by VH -- and a grid it lacks raises; a DATAARRAY mask
        (corr['VV'] > 0.3) masks every grid. A Dataset, or a mask for Datasets,
        without (y, x) variables raises for a Batch of Datasets, whose
        operators apply to the (y, x) grids only, as in mask(). A BATCH OF
        DATAARRAYS NEEDS NO GRID: it takes its mask directly, as in xarray --
        a DataArray mask as it is, a Dataset mask's ONE variable -- with or
        without (y, x) (w['BPR'].where(...)). A DataArray is one variable by
        design, so no name is compared: ele.where(adi < 0.4) takes adi's VV;
        a mask with several variables raises, to be picked (mask['VV']).
        """
        if isinstance(cond, BatchCore):
            self._mask_bursts(cond)
        # detect same key Batch-like mask
        if hasattr(cond, 'keys') and set(cond.keys()) == set(self.keys()):
            out = {}
            for k, ds in self.items():
                mask_obj = cond[k]
                if isinstance(mask_obj, xr.Dataset) and isinstance(ds, xr.DataArray):
                    # a DataArray takes the mask's one variable directly, grid or not: no name compared
                    mask_da = BatchCore._mask_of_dataarray(mask_obj, ds, 'where')
                elif isinstance(mask_obj, xr.Dataset):
                    mgrids = BatchCore._mask_dataset(mask_obj)
                    names = BatchCore._grid_vars(ds)
                    BatchCore._mask_names(mgrids, names, 'where')
                    # every grid by the mask grid of its own name
                    new_ds = ds.copy()
                    for var in names:
                        mask_da = mask_obj[var]
                        BatchCore._mask_extra_dims(mask_da, ds[var], 'where')
                        mask_da = BatchCore._mask_on(mask_da, ds[var])
                        new_ds[var] = _where(ds[var], mask_da, other, **kwargs)
                    out[k] = new_ds
                    continue
                elif isinstance(ds, xr.Dataset):
                    # a DataArray mask masks every grid of a Dataset
                    mask_da = BatchCore._mask_grid(mask_obj)
                else:
                    # a DataArray takes its mask directly, as in xarray (w['BPR'].where(...))
                    mask_da = mask_obj

                # Get reference DataArray from ds for the dimensions check (use spatial variable)
                if isinstance(ds, xr.Dataset):
                    ref_da = ds[BatchCore._grid_vars(ds)[0]]
                else:
                    ref_da = ds

                # Deny broadcasting: mask must not add dimensions to data
                BatchCore._mask_extra_dims(mask_da, ref_da, 'where')

                if isinstance(ds, xr.Dataset):
                    # Mask ONLY spatial variables. Dataset.where broadcasts the
                    # (y, x) mask into EVERY variable, silently inflating
                    # non-spatial ones -- e.g. BPR (date,) becomes a
                    # (date, y, x) NaN cube, which then breaks pairs() when it
                    # assigns BPR as a per-pair coordinate.
                    new_ds = ds.copy()
                    for var in ds.data_vars:
                        if 'y' in ds[var].dims and 'x' in ds[var].dims:
                            new_ds[var] = _where(ds[var], BatchCore._mask_on(mask_da, ds[var]), other, **kwargs)
                    out[k] = new_ds
                else:
                    out[k] = ds.where(BatchCore._mask_on(mask_da, ds), other, **kwargs)
            return type(self)(out)

        # A PLAIN XARRAY MASK without (y, x) RAISES for a Batch of Datasets, as mask() raises
        # for it: their operators apply to the (y, x) grids only, and such a
        # mask is commonly a reduction, arr.mean(), that dropped y and x, and broadcast it is
        # very hard to find. A Batch of DataArrays takes it directly, as xarray does
        if not BatchCore._is_dataarray_batch(self):
            if isinstance(cond, xr.DataArray):
                BatchCore._mask_grid(cond)
            elif isinstance(cond, xr.Dataset):
                BatchCore._mask_dataset(cond)
        elif isinstance(cond, xr.Dataset):
            # a Dataset mask gives each DataArray its one variable, grid or not, as mask() takes
            # it: no name compared (_mask_of_dataarray); several variables RAISE
            for da_ in self.values():
                BatchCore._mask_of_dataarray(cond, da_, 'where')
            return self.map_da(lambda da: _where(da, BatchCore._mask_of_dataarray(cond, da, 'where'),
                                                 other, **kwargs), **kwargs)
        # fallback: single scalar or DataArray broadcast
        # DataArray case seems not usefull because Batch datasets differ in shape
        # EVERY grid is masked, whatever its dtype, as a Batch mask masks it: the numeric-only map
        # helpers pass a boolean grid through, so it came back unmasked
        return self._result(self._map_grids(lambda da: _where(da, cond, other, **kwargs), _numeric_only=False, **kwargs))

    def combine_first(self, other: 'BatchCore') -> 'BatchCore':
        """
        Combine two Batches, using values from self where valid, filling with other.

        For each pixel: use self's value if finite, otherwise use other's value.
        This is useful for merging results processed with different parameters
        (e.g., dense vs sparse regions) on the same grid.

        Parameters
        ----------
        other : BatchCore
            Batch to fill gaps from. Must have same keys and same grid as self.

        Returns
        -------
        BatchCore
            Combined result with same type as self.

        Raises
        ------
        ValueError
            If keys don't match or grids differ between self and other.

        Examples
        --------
        >>> # Filter dense and sparse regions separately (same grid)
        >>> dense = phase.where(dense_mask).gaussian(100)
        >>> sparse = phase.where(sparse_mask).gaussian(400)
        >>> # Merge: use dense where available, fill with sparse
        >>> merged = dense.combine_first(sparse)
        """
        if set(self.keys()) != set(other.keys()):
            raise ValueError(
                f"combine_first: keys must match. "
                f"self has {set(self.keys())}, other has {set(other.keys())}"
            )

        out = {}
        for k, ds_self in self.items():
            ds_other = other[k]

            if isinstance(ds_self, xr.Dataset):
                combined_vars = {}
                for var in ds_self.data_vars:
                    da_self = ds_self[var]
                    if var in ds_other.data_vars:
                        da_other = ds_other[var]
                        # Check grids match
                        if da_self.shape != da_other.shape:
                            raise ValueError(
                                f"combine_first: grid shapes must match for '{k}/{var}'. "
                                f"self has {da_self.shape}, other has {da_other.shape}"
                            )
                        # Use xarray's combine_first
                        combined_vars[var] = da_self.combine_first(da_other)
                    else:
                        combined_vars[var] = da_self
                out[k] = xr.Dataset(combined_vars, attrs=ds_self.attrs)
            else:
                # DataArray case
                if ds_self.shape != ds_other.shape:
                    raise ValueError(
                        f"combine_first: grid shapes must match for '{k}'. "
                        f"self has {ds_self.shape}, other has {ds_other.shape}"
                    )
                out[k] = ds_self.combine_first(ds_other)

        return type(self)(out)

    def mask(self, mask, other=xr.core.dtypes.NA):
        """
        Apply a mask to each burst.

        This is memory-efficient for large masks (e.g., landmask, DEM) as it
        reindexes the mask to each burst's coordinates using nearest-neighbor
        interpolation instead of broadcasting the full mask.

        Parameters
        ----------
        mask : Batch, xr.DataArray, xr.Dataset, or GeoDataFrame
            The mask to apply. Can be:
            - Batch with the same bursts (adi < 0.4): each burst by its own
              mask, by the rules below, as where() takes it; a pair is masked
              by the mask of the same ref and rep dates
            - xr.DataArray: boolean (y, x) mask reindexed to each burst's
              coordinates; it masks every grid
            - xr.Dataset: its (y, x) variables mask the grids of their own
              names, as where() takes them, and a grid without one raises
              (mask it with a DataArray: x.mask(land['VV'])); the other
              variables play no part
            - GeoDataFrame: polygon(s) to mask by - pixels inside polygons are kept; a burst the
              polygons do not reach is left out, and no burst left raises ValueError
            A Batch of DataArrays needs no (y, x) grid: it takes the mask
            directly, as where() does -- a Dataset mask's one variable, no
            name compared -- with or without (y, x). A mask with a dimension
            the grid lacks (a `pair` mask on a `date` stack) raises ValueError,
            as in where(): it is never broadcast into the grid.
        other : scalar, optional
            Value to use for masked elements. Default is xarray's missing
            value (xarray.core.dtypes.NA), as in where(): NaN in the grid's
            dtype for float and complex grids, and an integer or bool grid
            promoted to the float dtype xarray picks for it.

        Returns
        -------
        Batch
            Masked batch with same type as self.

        Examples
        --------
        # Apply binary land mask, downloaded as tiles with a VRT index by Tiles().download_landmask(AOI, 'land.vrt')
        from insardev_toolkit import Tiles
        land = np.isfinite(Tiles().open('land.vrt', crs=intf.crs))
        masked_intf = intf.mask(land)

        # Mask by AOI polygon
        AOI = gpd.read_file('aoi.geojson')
        masked_velocity = velocity.mask(AOI)
        """
        import geopandas as gpd
        from shapely import Geometry
        import rioxarray

        # Handle GeoDataFrame/GeoSeries/Geometry masking
        if isinstance(mask, (gpd.GeoDataFrame, gpd.GeoSeries, Geometry)):
            import dask.array as da
            import shapely
            # the polygons, in the batch CRS
            if isinstance(mask, gpd.GeoDataFrame):
                geoms, mask_crs = list(mask.geometry), mask.crs
            elif isinstance(mask, gpd.GeoSeries):
                geoms, mask_crs = list(mask), mask.crs
            else:
                # Shapely Geometry - no CRS info
                geoms, mask_crs = [mask], None
            crs = self.crs
            if crs is not None and mask_crs is not None and mask_crs != crs:
                geoms = list(gpd.GeoSeries(geoms, crs=mask_crs).to_crs(crs))
            geoms = [g for g in geoms if g is not None and not g.is_empty]
            if not geoms:
                raise ValueError("ERROR: no burst intersects the mask.")
            bounds = np.array([g.bounds for g in geoms])
            minx, miny = bounds[:, :2].min(axis=0)
            maxx, maxy = bounds[:, 2:].max(axis=0)

            out = {}
            for key, ds in self.items():
                # coordinates only: a burst whose extent does not meet the polygons is left out
                xs, ys = ds.x.values, ds.y.values
                if xs.size == 0 or ys.size == 0:
                    continue
                # one row or column has no step: any size serves the test of its pixel centres, and zero has no transform
                rx = (float(xs[-1]) - float(xs[0])) / (xs.size - 1) if xs.size > 1 else 1.0
                ry = (float(ys[-1]) - float(ys[0])) / (ys.size - 1) if ys.size > 1 else 1.0
                extent = shapely.box(float(xs.min()) - abs(rx) / 2, float(ys.min()) - abs(ry) / 2,
                                     float(xs.max()) + abs(rx) / 2, float(ys.max()) + abs(ry) / 2)
                if not any(shapely.intersects(extent, g) for g in geoms):
                    continue

                # crop by coordinates to the bounding box of the polygons (label slices, as crop())
                y_asc = ys.size < 2 or ys[1] > ys[0]
                x_asc = xs.size < 2 or xs[1] > xs[0]
                ds = ds.sel(y=slice(miny, maxy) if y_asc else slice(maxy, miny),
                            x=slice(minx, maxx) if x_asc else slice(maxx, minx))
                if ds.sizes['y'] == 0 or ds.sizes['x'] == 0:
                    continue
                ny, nx = ds.sizes['y'], ds.sizes['x']
                yv, xv = ds.y.values.astype(np.float64), ds.x.values.astype(np.float64)

                # the polygon test per block of the cropped burst, lazy for dask variables: one mask per distinct
                # chunking, so each variable keeps its own chunks (a numpy variable takes the one numpy mask)
                masks = {}

                def inside_of(var):
                    chunks = dict(zip(var.dims, var.chunks)) if isinstance(var.data, da.Array) else None
                    key = None if chunks is None else (chunks['y'], chunks['x'])
                    if key not in masks:
                        if key is None:
                            masks[key] = _geometry_mask_block(None, y=yv, x=xv, geoms=geoms, res=(rx, ry),
                                                              block_info={None: {'array-location': ((0, ny), (0, nx))}})
                        else:
                            masks[key] = da.zeros((ny, nx), chunks=key, dtype=bool).map_blocks(
                                _geometry_mask_block, y=yv, x=xv, geoms=geoms, res=(rx, ry), dtype=bool)
                    return xr.DataArray(masks[key], dims=('y', 'x'), coords={'y': ds.y, 'x': ds.x})

                # the values outside the polygons are `other`; the other variables pass unchanged
                if isinstance(ds, xr.DataArray):
                    ds = ds.where(inside_of(ds), other)
                else:
                    ds = ds.assign({name: _where(var, inside_of(var), other) for name, var in ds.data_vars.items()
                                    if 'y' in var.dims and 'x' in var.dims})
                out[key] = ds
            if not out:
                raise ValueError("ERROR: no burst intersects the mask.")
            return type(self)(out)

        # A BATCH MASK (adi < 0.4), as where() takes it: each burst by the mask of the same
        # burst, under the rules below; a mask whose bursts are not the data's RAISES
        if isinstance(mask, BatchCore):
            self._mask_bursts(mask)
            out = {}
            for key, ds in self.items():
                m = dict.__getitem__(mask, key)
                # its grids act within their own extent, as in where()
                m = (BatchCore._mask_extent(m, ds) if isinstance(m, xr.DataArray) else
                     m[BatchCore._grid_vars(m)].map(BatchCore._mask_extent, data=ds) if BatchCore._grid_vars(m) else m)
                out[key] = dict.__getitem__(BatchCore.mask(type(self)({key: ds}), m, other), key)
            return type(self)(out)

        # Handle xarray mask by THE MASK RULE, as where() takes it: a Dataset
        # mask masks each grid by its grid of the same name, and a grid it lacks
        # raises; a DataArray mask masks every grid; the mask's other variables
        # play no part (its first variable was taken before, and a metadata
        # variable first raised "must be ... of boolean type" on a valid mask)
        # -- for a Batch of Datasets, whose mask needs (y, x). A BATCH OF DATAARRAYS NEEDS
        # NO GRID: it takes its mask directly, as where() does, with or without (y, x),
        # a Dataset mask's one variable: a DataArray is one variable, no name is compared
        das = BatchCore._is_dataarray_batch(self)
        by_name = isinstance(mask, xr.Dataset)
        # the mask's variables, for the error that names what it lacks
        mask_vars = [str(v) for v in mask.data_vars] if by_name else []
        if by_name and das:
            # a DataArray takes the mask's one variable, no name compared (_mask_of_dataarray)
            masks = {ds.name: BatchCore._mask_of_dataarray(mask, ds, 'mask') for ds in self.values()}
        elif by_name:
            masks = {v: mask[v] for v in BatchCore._mask_dataset(mask)}
        else:
            masks = {None: mask if das else BatchCore._mask_grid(mask)}

        def _on(m, ds):
            """the mask on the grid's own y and x, as far as both have them, and in its (y, x) chunks"""
            dims = {d: ds[d] for d in ('y', 'x') if d in m.dims and d in ds.dims}
            return BatchCore._mask_chunks(m.reindex(dims, method='nearest'), ds) if dims else m

        for m in masks.values():
            if not np.issubdtype(m.dtype, np.bool_):
                raise ValueError('Batch.mask: mask must be a Dataset or DataArray of boolean type, or a GeoDataFrame')

        # auto-chunk if not already chunked to avoid high memory usage
        masks = {v: (m if m.chunks else m.chunk('auto')) for v, m in masks.items()}
        mask = masks.get(None)

        out = {}
        for key, ds in self.items():
            # a mask dimension the data lacks RAISES, as in where(): xarray would broadcast it into the grid
            if by_name:
                if isinstance(ds, xr.DataArray):
                    BatchCore._mask_extra_dims(masks[ds.name], ds, 'mask')
                    out[key] = ds.where(_on(masks[ds.name], ds), other)
                    continue
                names = BatchCore._grid_vars(ds)
                BatchCore._mask_names(list(masks) or mask_vars or ['name'], names, 'mask')
                masked = ds.copy()
                for v in names:
                    BatchCore._mask_extra_dims(masks[v], ds[v], 'mask')
                    masked[v] = _where(ds[v], _on(masks[v], ds[v]), other)
                out[key] = masked
                continue
            if isinstance(ds, xr.DataArray):
                BatchCore._mask_extra_dims(mask, ds, 'mask')
                out[key] = ds.where(_on(mask, ds), other)
                continue
            # THE GRIDS ONLY, as downsample() does it. Dataset.where() broadcasts
            # EVERY variable against the mask's (y, x), so the 1-D radar metadata
            # that rides along -- `burst` is a STRING -- comes back as a (y, x)
            # raster of strings. Nothing downstream survives that: plot() takes
            # any variable ending in (y, x) for a polarization and dies on it
            # with "can only concatenate str to str", and a mask says nothing
            # about the burst a grid was measured in anyway.
            _grids = BatchCore._grid_vars(ds)
            for v in _grids:
                BatchCore._mask_extra_dims(mask, ds[v], 'mask')
            # each grid keeps its own chunks: the mask takes them
            out[key] = ds.assign({v: _where(ds[v], _on(mask, ds[v]), other) for v in _grids})
        return type(self)(out)



    def crop(self, geometry):
        """
        Crop each burst to the bounding rectangle of a geometry.

        A geometry in another CRS is projected edge by edge (every edge densified), so the rectangle is that of the
        projected geometry, not of its projected lon/lat bounding box.

        Unlike mask() which clips to the exact geometry shape, crop() selects
        the bounding box (rectangular extent) of the geometry.

        Parameters
        ----------
        geometry : GeoDataFrame, GeoSeries, or Shapely Geometry
            Geometry whose bounding box defines the crop extent. A Shapely
            Geometry carries no CRS: it is in the batch CRS.

        Returns
        -------
        Batch
            Cropped batch with same type as self; a burst with no pixel in
            the rectangle is left out.

        Raises
        ------
        ValueError
            No burst intersects the geometry (e.g. a lon/lat Shapely Geometry
            on a projected batch).

        Examples
        --------
        # Crop to AOI bounding box
        cropped = velocity.crop(AOI.buffer(500))

        # Compare with mask (exact geometry)
        masked = velocity.mask(AOI.buffer(500))  # clips to exact shape
        cropped = velocity.crop(AOI.buffer(500))  # crops to bounding rectangle
        """
        import geopandas as gpd
        from shapely import Geometry

        # Extract bounds from geometry
        if isinstance(geometry, gpd.GeoDataFrame):
            bounds = geometry.total_bounds  # (minx, miny, maxx, maxy)
            geoms = geometry.geometry.values
            geom_crs = geometry.crs
        elif isinstance(geometry, gpd.GeoSeries):
            bounds = geometry.total_bounds
            geoms = geometry.values
            geom_crs = geometry.crs
        elif isinstance(geometry, Geometry):
            bounds = geometry.bounds  # (minx, miny, maxx, maxy)
            geoms = [geometry]
            geom_crs = None
        else:
            raise TypeError(f"geometry must be GeoDataFrame, GeoSeries, or Shapely Geometry, got {type(geometry).__name__}")

        minx, miny, maxx, maxy = bounds

        # Reproject to batch CRS if needed: EVERY EDGE of the geometry, densely (BBOX_EDGE_POINTS each, as the
        # preprocessors' bbox_grid_bounds()), not its vertices nor its lon/lat bounding box. A lon/lat edge is
        # curved in the batch CRS, and its extreme x/y can lie inside it: a parallel across a UTM central meridian
        # bulges south of both its corners, and the corners alone lost that strip (50 m for the Mexico City notebook
        # AOI). A box gives the points of reproject_bbox; a polygon its own extent; each point is projected on its own.
        crs = self.crs
        if crs is not None and geom_crs is not None and geom_crs != crs:
            from . import utils_geometry as ug
            minx, miny, maxx, maxy = ug.reproject_bounds(geoms, geom_crs, crs, BBOX_EDGE_POINTS)

        out = {}
        for key, ds in self.items():
            # Determine coordinate order (ascending or descending)
            y_asc = len(ds.y) < 2 or float(ds.y[1]) > float(ds.y[0])
            x_asc = len(ds.x) < 2 or float(ds.x[1]) > float(ds.x[0])

            # Create slices based on coordinate order
            y_slice = slice(miny, maxy) if y_asc else slice(maxy, miny)
            x_slice = slice(minx, maxx) if x_asc else slice(maxx, minx)

            clipped = ds.sel(y=y_slice, x=x_slice)
            if clipped.y.size > 0 and clipped.x.size > 0:
                out[key] = clipped

        # no burst left RAISES, as in mask(): an empty batch looks like a valid result
        if not out:
            raise ValueError("ERROR: no burst intersects the geometry.")
        return type(self)(out)

    def __pow__(self, exponent, **kwargs):
        if not BatchCore._is_operand(exponent):
            return NotImplemented
        return self.map_da(lambda da: da**exponent, **kwargs)

    def power(self, **kwargs):
        """ element-wise |x|², i.e. signal intensity """
        return self.map_da(lambda da: utils_complex.abs_squared(da), **kwargs)

    # def abs(self):
    #     """ element-wise absolute value """
    #     return type(self)({k: ds.map(lambda da: da.abs()) for k, ds in self.items()})

    # def sqrt(self):
    #     """ element-wise square-root """
    #     return type(self)({k: ds.map(lambda da: da.sqrt()) for k, ds in self.items()})

    # def square(self):
    #     """ element-wise square """
    #     return type(self)({k: ds.map(lambda da: da**2) for k, ds in self.items()})

    # def clip(self, min_, max_):
    #     """ element-wise clip to [min_, max_] """
    #     return type(self)({k: ds.map(lambda da: da.clip(min_, max_)) for k, ds in self.items()})

    # def where(self, cond, other=np.nan):
    #     """
    #     like xarray.where: keep ds where cond is True, else fill with other.
    #     `cond` may be a scalar, a DataArray, or another Batch with the same keys.
    #     """
    #     if isinstance(cond, Batch):
    #         return type(self)({
    #             k: ds.where(cond[k], other)
    #             for k, ds in self.items()
    #         })
    #     else:
    #         return type(self)({
    #             k: ds.where(cond, other)
    #             for k, ds in self.items()
    #         })

    # def isfinite(self):
    #     """ element-wise finite mask """
    #     return type(self)({k: ds.map(lambda da: np.isfinite(da)) for k, ds in self.items()})

    # def sel(self, keys: dict|list|str):
    #     if isinstance(keys, str):
    #         keys = [keys]
    #     return type(self)({k: self[k] for k in (keys if isinstance(keys, list) else keys.keys())})

    @staticmethod
    def _burst_indexer(value, key, dim, func='sel'):
        """One burst's indexer out of a per-burst object.

        An indexer's value may be a Batch -- what `batch.coherence > 0.5` or
        any other batch expression returns -- and then EACH BURST IS INDEXED
        BY ITS OWN: the mask a burst was measured on is the mask it is
        selected by. A burst carrying a different number of dates, or a
        different verdict on the same date, is the normal case, and one
        shared mask cannot express it. Anything else is passed through
        untouched, the same indexer for every burst.
        """
        if not isinstance(value, BatchCore):
            return value
        if key not in value:
            raise KeyError(
                f"{func}(): the '{dim}' indexer has no burst '{key}'.")
        v = value[key]
        if isinstance(v, xr.Dataset):
            names = list(v.data_vars)
            if len(names) != 1:
                raise ValueError(
                    f"{func}(): the '{dim}' indexer of burst '{key}' carries "
                    f"{len(names)} variables {names}, it must carry one.")
            v = v[names[0]]
        return v

    @staticmethod
    def _drop_empty(mapping):
        """Bursts left holding no samples are DROPPED, not returned empty.

        A selection that misses a burst says so by the burst's ABSENCE: a
        batch whose count changed is visible at a glance, where a burst
        carrying a zero-length dimension reads as data right up until
        something computes over its pixels -- save(), coarsen(), chunk2d()
        and mask() all raise on one. crop() has always dropped them.

        A dimension indexed down to nothing is the only way a selector makes
        one, so this never removes a burst the caller still holds data for.
        """
        return {k: ds for k, ds in mapping.items()
                if not any(n == 0 for n in getattr(ds, 'sizes', {}).values())}

    def sel(self, keys: dict|list|str|pd.DataFrame|None = None, **indexers):
        """
        Select data by burst keys or coordinate values.

        Parameters
        ----------
        keys : str, list, dict, DataFrame, or None
            - str: Single burst key to select
            - list: List of burst keys to select
            - dict/Batch: The bursts of the given batch, each with the pairs
              its own burst holds there, matched by ref and rep and in that
              order. A pair this batch does not hold raises KeyError
            - DataFrame: Complex filtering by dates/polarizations
            - None: Use only keyword indexers
        **indexers : slice, value, mask or Batch
            Coordinate-based selection applied to each dataset.
            Example: x=slice(650_000, 700_000), y=slice(4_100_000, 4_150_000)
            A date slice takes strings as xarray does: a partial date is its
            whole month or year, date=slice('2019-07-01', '2019-08')
            A Batch indexes EACH BURST BY ITS OWN, so a per-burst boolean
            mask selects per burst: date=trend.coherence > 0.5

        Returns
        -------
        Batch
            New Batch with selected data. A burst whose selection came back
            EMPTY IS DROPPED, so the batch's own count reports what the
            window reached, as crop() does.

        Examples
        --------
        Select by burst keys:
        >>> subset = batch.sel(['burst1', 'burst2'])

        Select by spatial coordinates:
        >>> subset = batch.sel(x=slice(650_000, 700_000))
        >>> subset = batch.sel(x=slice(650_000, 700_000), y=slice(4_100_000, 4_150_000))

        Combine both:
        >>> subset = batch.sel(['burst1'], x=slice(650_000, 700_000))

        Select a period:
        >>> subset = stack.sel(date=slice('2019-07-01', '2019-08'))

        Keep the pairs of another batch:
        >>> subset = intf.sel(corr.isel(pair=slice(5, None)))

        Keep the dates a per-burst mask marks, each burst by its own:
        >>> trend = trend.sel(date=trend.coherence > 0.5)
        """
        import pandas as pd
        import numpy as np

        # Handle coordinate-based selection via keyword indexers
        if indexers:
            result = self if keys is None else self
            # First apply key selection if provided
            if keys is not None:
                result = result.sel(keys)

            # Convert slices to index-based selection (fast, order-agnostic)
            def select_with_slices(ds, indexers, key):
                for dim, idx in indexers.items():
                    if dim not in ds.coords:
                        continue
                    idx = self._burst_indexer(idx, key, dim)
                    if isinstance(idx, slice):
                        coord_vals = ds.coords[dim].values
                        if np.issubdtype(coord_vals.dtype, np.datetime64):
                            # The pandas index reads the bounds: a date string names its whole day, month or year
                            start, stop = idx.start, idx.stop
                            # reversed bounds: the start is after the END of the period the stop names ('2019-06' to '2019' is not)
                            if start is not None and stop is not None and pd.Timestamp(start) > (
                                    pd.Period(stop).end_time if isinstance(stop, str) else pd.Timestamp(stop)):
                                start, stop = stop, start
                            dates = pd.DatetimeIndex(coord_vals).sort_values()
                            mask = np.isin(coord_vals, dates[dates.slice_indexer(start, stop)].values)
                        else:
                            # Get bounds from slice, use coord min/max as defaults
                            start = idx.start if idx.start is not None else coord_vals.min()
                            stop = idx.stop if idx.stop is not None else coord_vals.max()
                            min_val, max_val = min(start, stop), max(start, stop)
                            # Find indices within range (order-agnostic)
                            mask = (coord_vals >= min_val) & (coord_vals <= max_val)
                        indices = np.where(mask)[0]
                        if len(indices) > 0:
                            # Use isel with index slice (fast)
                            ds = ds.isel({dim: slice(indices[0], indices[-1] + 1)})
                        else:
                            # No matching coordinates - return empty
                            ds = ds.isel({dim: slice(0, 0)})
                    else:
                        # Non-slice indexer (exact value, list, etc.)
                        ds = ds.sel({dim: idx})
                return ds

            # EVERY BURST IS SELECTED ON ITS OWN COORDINATES, and nothing
            # here reindexes one onto another's grid. Bursts carry independent
            # extents and independent lattice phases: one overlapping the
            # window part way returns that part, and one that does not reach
            # the window returns the EMPTY selection -- its own coordinates,
            # zero samples. Reindexing it onto whichever burst happened to be
            # selected first invented a raster at coordinates that burst never
            # had, and an all-NaN raster reads downstream like observed
            # no-data rather than like nothing at all.
            return type(result)(self._drop_empty(
                {k: select_with_slices(ds, indexers, k)
                 for k, ds in result.items()}))

        # Original key-based selection logic
        if keys is None:
            return self

        if not isinstance(keys, pd.DataFrame):
            if isinstance(keys, str):
                keys = [keys]
            if isinstance(keys, list):
                return type(self)({k: self[k] for k in keys})

            # keys is dict-like (e.g., BatchWrap, BatchUnit)
            # Select matching burst IDs and, per burst, the pairs of the given batch
            result = {}
            for k in keys.keys():
                if k not in self:
                    continue
                ds = self[k]
                other_ds = keys[k]

                # A pair is its ref and rep dates: the 'pair' label is a counter, equal for unrelated pairs() calls
                # (a batch of one pair, isel(pair=0), holds it as a coordinate without the dimension)
                if 'pair' in (*getattr(other_ds, 'dims', ()), *getattr(other_ds, 'coords', ())) and 'pair' in getattr(ds, 'dims', ()):
                    own, other = (pd.MultiIndex.from_arrays([np.atleast_1d(d.coords[c].values) for c in ('ref', 'rep')])
                                  for d in (ds, other_ds))
                    indices = own.get_indexer(other)
                    if (indices < 0).any():
                        ref, rep = other[int(np.argmin(indices))]
                        raise KeyError(f"sel(): burst '{k}' has no pair {ref.date()} {rep.date()}.")
                    if not np.array_equal(indices, np.arange(len(own))):
                        ds = ds.isel(pair=indices)

                result[k] = ds
            return type(self)(result)

        dss = {}
        # iterate all burst groups (fullBurstID is the first index level)
        for id in keys.index.get_level_values(0).unique():
            if id not in self:
                continue
            # select all records for the current burst group
            records = keys[keys.index.get_level_values(0)==id]
            ds = self[id]
            
            # Detect dimension type: date for Stack-like, pair for Batch-like
            if 'date' in ds.dims:
                # Stack-like: filter by dates
                dates = records.startTime.values.astype(str)
                ds = ds.sel(date=dates)
            # For pair-based data, we just select the burst if it exists
            # (pair filtering is handled elsewhere or not needed for simple selection)
            
            # filter polarizations
            pols = records.polarization.unique()
            if len(pols) > 1:
                raise ValueError(f'ERROR: Inconsistent polarizations found for the same burst: {id}')
            elif len(pols) == 0:
                raise ValueError(f'ERROR: No polarizations found for the burst: {id}')
            pols = pols[0]
            if ',' in pols:
                pols = pols.split(',')
            if isinstance(pols, str):
                pols = [pols]
            count = 0
            if np.unique(pols).size < len(pols):
                raise ValueError(f'ERROR: defined polarizations {pols} are not unique.')
            if len([pol for pol in pols if pol in ds.data_vars]) < len(pols):
                raise ValueError(f'ERROR: defined polarizations {pols} are not available in the dataset: {id}')
            for pol in [pol for pol in ['VV', 'VH', 'HH', 'HV'] if pol in ds.data_vars]:
                if pol not in pols:
                    ds = ds.drop(pol)
                else:
                    count += 1
            if count == 0:
                raise ValueError(f'ERROR: No valid polarizations found for the burst: {id}')
            dss[id] = ds
        return type(self)(dss)

    # def isel(self, indices):
    #     """Select by integer locations (like xarray .isel)."""
    #     import numpy as np

    #     keys = list(self.keys())
    #     # allow a single integer, a list of ints, or a slice
    #     if isinstance(indices, (int, np.integer)):
    #         idxs = [indices]
    #     elif isinstance(indices, slice):
    #         idxs = list(range(*indices.indices(len(keys))))
    #     else:
    #         idxs = list(indices)
    #     selected = {keys[i]: self[keys[i]] for i in idxs }
    #     return type(self)(selected)

    # def isel(self, indices=None, **indexers):
    #     """
    #     Select by integer locations, either by a single positional index/slice
    #     (applied over the *keys* of the batch) OR by keyword dimension selectors
    #     (delegated to each xarray.Dataset.isel).
    #     """
    #     # xarray‐style keyword isel
    #     if indexers:
    #         return type(self)({
    #             k: ds.isel(**indexers)
    #             for k, ds in self.items()
    #         })

    #     # positional isel over the batch keys (old behavior)
    #     import numpy as np
    #     keys = list(self.keys())
    #     if indices is None:
    #         return type(self)(dict(self))  # no selection
    #     if isinstance(indices, (int, np.integer)):
    #         idxs = [indices]
    #     elif isinstance(indices, slice):
    #         idxs = list(range(*indices.indices(len(keys))))
    #     else:
    #         idxs = list(indices)
    #     return type(self)({
    #         keys[i]: self[keys[i]]
    #         for i in idxs
    #     })

    def isel(self, indices=None, **indexers):
        """
        Select by integer locations, either by:
        keyword dimension selectors (delegated to each xarray.Dataset.isel)
        a single positional index/slice/list over the *keys* of the batch
        (NEW) a single dict positional argument of dimension indexers

        A burst indexed down to nothing is DROPPED, not returned empty.
        """
        import numpy as np

        # dict as a keyword indexers
        if isinstance(indices, dict):
            indexers = indices
            indices = None

        # xarray‐style keyword isel (including dict-via-positional)
        if indexers:
            return type(self)(self._drop_empty({
                k: ds.isel(**{d: self._burst_indexer(v, k, d, 'isel')
                              for d, v in indexers.items()})
                for k, ds in self.items()
            }))

        # fallback: positional isel over the batch keys (old behavior)
        keys = list(self.keys())
        if indices is None:
            # no selection, cast to dict to prevent special logic in the class constructor
            return type(self)(dict(self))
        if isinstance(indices, (int, np.integer)):
            idxs = [indices]
        elif isinstance(indices, slice):
            idxs = list(range(*indices.indices(len(keys))))
        else:
            idxs = list(indices)

        return type(self)({
            keys[i]: self[keys[i]]
            for i in idxs
        })

    def drop_sel(self, keys: dict|list|str|None = None, errors='raise', **indexers):
        """
        Drop bursts by key and/or drop coordinate labels from every dataset.

        The inverse of sel(): burst keys listed here are removed from the batch,
        and dimension indexers are passed to each xarray.Dataset.drop_sel(), which
        drops the named labels (not slices) along that dimension.

        Parameters
        ----------
        keys : str, list, dict, or None
            - str: Single burst key to drop
            - list: Burst keys to drop
            - dict/Batch: Drop the bursts named by its keys
            - None: Use only keyword indexers
        errors : {'raise', 'ignore'}
            'raise' reports burst keys or coordinate labels that are not present,
            'ignore' silently skips them.
        **indexers : label, list of labels, mask or Batch
            Coordinate labels dropped from each dataset.
            Example: date=['2021-01-01'], pair=[('2021-01-01', '2021-01-13')]
            A boolean mask marks WHAT TO DROP, and a Batch of masks drops
            per burst: date=trend.coherence < 0.5

        Returns
        -------
        Batch
            New Batch without the dropped bursts and labels. A burst left
            holding nothing is dropped too.

        Examples
        --------
        Drop bursts by key:
        >>> subset = batch.drop_sel('burst1')
        >>> subset = batch.drop_sel(['burst1', 'burst2'])

        Drop dates from every burst:
        >>> subset = stack.drop_sel(date=['2021-01-01', '2021-01-13'])

        Combine both:
        >>> subset = stack.drop_sel('burst1', date='2021-01-01')

        Drop the dates a per-burst mask marks, each burst by its own:
        >>> trend = trend.drop_sel(date=trend.coherence < 0.5)
        """
        if keys is None and not indexers:
            # no selection, cast to dict to prevent special logic in the class constructor
            return type(self)(dict(self))

        result = self
        if keys is not None:
            if isinstance(keys, str):
                keys = [keys]
            elif isinstance(keys, Mapping):
                keys = list(keys.keys())
            keys = list(keys)
            if errors == 'raise':
                missing = [k for k in keys if k not in result]
                if missing:
                    raise KeyError(f'ERROR: bursts are not available in the batch: {missing}')
            dropped = set(keys)
            result = type(self)({k: ds for k, ds in result.items() if k not in dropped})

        if indexers:
            out = {}
            for k, ds in result.items():
                idx = {}
                for dim, v in indexers.items():
                    v = self._burst_indexer(v, k, dim, 'drop_sel')
                    _v = np.asarray(v.values if isinstance(v, (xr.DataArray, xr.Variable)) else v)
                    if _v.dtype == bool and _v.ndim == 1:
                        # a MASK MARKS WHAT TO DROP here, the mirror of sel():
                        # the labels it stands for, so xarray sees labels
                        v = np.asarray(ds.coords[dim].values)[_v]
                    idx[dim] = v
                out[k] = ds.drop_sel(idx, errors=errors)
            result = type(self)(self._drop_empty(out))

        return result

    def drop_isel(self, indices=None, **indexers):
        """
        Drop by integer locations, either by:
        keyword dimension indexers (delegated to each xarray.Dataset.drop_isel)
        a single positional index/slice/list over the *keys* of the batch
        a single dict positional argument of dimension indexers

        Like isel(), dimension indexers take precedence: when they are given the
        positional argument is not applied to the batch keys. A burst left
        holding nothing is dropped.

        Examples
        --------
        Drop bursts by position:
        >>> subset = batch.drop_isel(0)
        >>> subset = batch.drop_isel([0, -1])
        >>> subset = batch.drop_isel(slice(2, None))

        Drop dates from every burst:
        >>> subset = stack.drop_isel(date=[0, 1])

        A boolean mask marks what to drop, a Batch of masks drops per burst:
        >>> trend = trend.drop_isel(date=trend.coherence < 0.5)
        """
        import numpy as np

        # dict as a keyword indexers
        if isinstance(indices, dict):
            indexers = indices
            indices = None

        # xarray-style keyword drop_isel (including dict-via-positional)
        if indexers:
            out = {}
            for k, ds in self.items():
                idx = {}
                for dim, v in indexers.items():
                    v = self._burst_indexer(v, k, dim, 'drop_isel')
                    _v = np.asarray(v.values if isinstance(v, (xr.DataArray, xr.Variable)) else v)
                    if _v.dtype == bool and _v.ndim == 1:
                        # a MASK MARKS WHAT TO DROP: the positions it stands for
                        v = np.flatnonzero(_v)
                    idx[dim] = v
                out[k] = ds.drop_isel(**idx)
            return type(self)(self._drop_empty(out))

        # fallback: positional drop over the batch keys
        keys = list(self.keys())
        if indices is None:
            # no selection, cast to dict to prevent special logic in the class constructor
            return type(self)(dict(self))
        if isinstance(indices, (int, np.integer)):
            idxs = [indices]
        elif isinstance(indices, slice):
            idxs = list(range(*indices.indices(len(keys))))
        else:
            idxs = list(indices)

        dropped = {keys[i] for i in idxs}
        return type(self)({
            k: ds for k, ds in self.items() if k not in dropped
        })

    @property
    def dims(self):
        return {k: self[k].dims for k in self.keys()}
    
    @property
    def coords(self):
        """Return a Batch of Coordinates for each dataset."""
        return type(self)({k: ds.coords.to_dataset() for k, ds in self.items()})

    def assign_coords(self, coords=None, **coords_kwargs):
        """
        Assign new coordinates to each dataset in the batch.
        Works like xarray.Dataset.assign_coords but handles batch operations.
        
        Parameters
        ----------
        coords : dict-like or Batch, optional
            Dictionary of coordinates to assign or Batch of coordinates
        **coords_kwargs : optional
            Coordinates to assign, specified as keyword arguments
        
        Returns
        -------
        Batch
            New batch with assigned coordinates
        """
        if coords is None:
            coords = {}
        coords = dict(coords, **coords_kwargs)
        
        # Check if any coord is a BatchCore - if so, we need per-burst assignment
        batch_coords = {name: coord for name, coord in coords.items() 
                       if isinstance(coord, tuple) and len(coord) == 2 
                       and isinstance(coord[1], BatchCore)}
        
        if batch_coords:
            def _results(ds, value):
                """{name: DataArray} of the result variables of one burst of a Batch coordinate. THE OPERATOR RULE
                carries a burst's non-grid variables (its radar metadata) through every operation and reduction
                unchanged, so in a Dataset value the target burst's own non-grid variables are not results; a
                DataArray is its own one result. A Dataset of such variables only gives them all."""
                variables = BatchCore._vars_of(value)
                if isinstance(value, xr.DataArray) or not isinstance(ds, xr.Dataset):
                    return variables
                carried = {v for v in ds.data_vars if not BatchCore._is_grid(ds[v])}
                results = {v: a for v, a in variables.items() if v not in carried}
                return results or variables

            # a Batch coordinate gives one result variable per burst, whose values are placed on the given dims by
            # position (the dims names of the variable do not matter, its number of dims does): checked on the
            # metadata of every burst before any value is computed below
            for name, (dims, batch) in batch_coords.items():
                want = (dims,) if isinstance(dims, str) else tuple(dims)
                for key, ds in self.items():
                    if key not in batch:
                        continue
                    variables = _results(ds, batch[key])
                    if len(variables) != 1:
                        raise ValueError(f"ERROR: assign_coords(): '{name}' takes one result variable per burst, burst "
                                         f"'{key}' has {len(variables)}: {[str(v) for v in variables]}.")
                    v, var = next(iter(variables.items()))
                    if var.ndim != len(want):
                        raise ValueError(f"ERROR: assign_coords(): '{name}' takes {len(want)}-D values for dims {want}, "
                                         f"burst '{key}' variable '{v}' is {var.ndim}-D {tuple(var.dims)}.")
            # Per-burst coordinate assignment
            result = {}
            for key, ds in self.items():
                ds_coords = {}
                for name, coord in coords.items():
                    if name in batch_coords:
                        dims, batch = coord
                        # this burst's values from the batch: its one result variable (checked above)
                        data = next(iter(_results(ds, batch[key]).values()))
                        # Compute lazy arrays - coordinates should never be lazy
                        values = data.compute().values if hasattr(data.data, 'compute') else data.values
                        ds_coords[name] = (dims, values)
                    else:
                        ds_coords[name] = coord
                result[key] = ds.assign_coords(ds_coords)
            return type(self)(result)
        
        def process_coord(coord):
            if not isinstance(coord, tuple) or len(coord) != 2:
                return coord
                
            dims, data = coord
            
            # Handle DataArray directly
            if isinstance(data, xr.DataArray):
                values = data.values
                return xr.DataArray(values if data.ndim > 0 else np.array([values]), dims=dims)

            # Handle objects with values attribute
            if hasattr(data, 'values'):
                values = data.values() if callable(data.values) else data.values
                if hasattr(values, '__iter__'):
                    values = next(iter(values))
                    if isinstance(values, xr.DataArray):
                        values = values.values
                values = np.asarray(values)
                return xr.DataArray(values if values.ndim > 0 else np.array([values]), dims=dims)
            
            # Handle array-like inputs
            values = np.asarray(data)
            return xr.DataArray(values if values.ndim > 0 else np.array([values]), dims=dims)
        
        # Get target dimension size from first dataset
        first_ds = next(iter(self.values()))
        target_size = first_ds.sizes[list(coords.values())[0][0]]
        
        # Process coordinates
        processed_coords = {name: process_coord(coord) for name, coord in coords.items()}
        
        # Ensure consistent dimension sizes
        for name, coord in processed_coords.items():
            if coord.size != target_size:
                if coord.size == 1 and target_size == 2:
                    processed_coords[name] = xr.DataArray([coord.values[0], coord.values[0]], dims=coord.dims)
                else:
                    raise ValueError(f"Coordinate {name} has size {coord.size} but expected size {target_size}")
        
        return type(self)({
            k: ds.assign_coords(processed_coords)
            for k, ds in self.items()
        })

    def set_index(self, indexes=None, **indexes_kwargs):
        """
        Set Dataset index(es) for each dataset in the batch.
        Works like xarray.Dataset.set_index but handles batch operations.
        
        Parameters
        ----------
        indexes : dict-like or Batch, optional
            Dictionary of indexes to set or Batch of indexes
        **indexes_kwargs : optional
            Indexes to set, specified as keyword arguments
        
        Returns
        -------
        Batch
            New batch with set indexes
        """
        if indexes is None:
            indexes = {}
        indexes = dict(indexes, **indexes_kwargs)
        
        # Handle both dict and Batch inputs
        if isinstance(indexes, type(self)):
            return type(self)({
                k: ds.set_index(indexes[k])
                for k, ds in self.items()
                if k in indexes
            })
        else:
            return type(self)({
                k: ds.set_index(indexes)
                for k, ds in self.items()
            })

    def expand_dims(self, *args, **kw):
        return type(self)({k: ds.expand_dims(*args, **kw) for k, ds in self.items()})

    @staticmethod
    def _assign_value(name, value, key, ds):
        """Resolve one assign() value for one burst."""
        if callable(value):
            value = value(ds)
        # a Batch (or any mapping keyed by burst id) carries a different value
        # per burst -- that is what batch arithmetic returns
        if isinstance(value, Mapping):
            if key not in value:
                raise KeyError(f"assign(): value for '{name}' has no entry for burst '{key}'")
            value = value[key]
        if isinstance(value, xr.Dataset):
            # BATCH ARITHMETIC RETURNS DATASETS, NOT DATAARRAYS. Their single
            # variable is named for the source (a polarization, or the variable
            # the caller selected), never for the assignment target, so unwrap
            # it here; assigning the Dataset itself would add its own name
            # instead of `name`.
            names = list(value.data_vars)
            if name in names:
                value = value[name]
            elif len(names) == 1:
                value = value[names[0]]
            else:
                raise ValueError(
                    f"assign(): value for '{name}' has {len(names)} variables {names} "
                    f"for burst '{key}'; select one, e.g. batch[['{names[0]}']]"
                )
        return value

    def assign(self, variables=None, **variables_kwargs):
        """
        Add or replace data variables in every burst, returning a new Batch.

        Works like xarray.Dataset.assign, with one addition: a value may be a
        Batch (or any mapping keyed by burst id), and then each burst takes its
        own entry from it. Batch arithmetic returns exactly that, so the result
        of an expression over this Batch can be assigned straight back.

        The original Batch is not modified, and neither are its Datasets.

        Parameters
        ----------
        variables : dict-like, optional
            Mapping of variable name to value. A value may be a Batch or
            mapping keyed by burst id, an xr.Dataset holding a single variable,
            an xr.DataArray, a (dims, data) tuple, a scalar, or a callable
            invoked with each burst's Dataset.
        **variables_kwargs : optional
            The same, as keyword arguments. These take precedence over
            `variables` on a name collision, as in xarray.

        Returns
        -------
        BatchCore
            A new Batch of the same class, with the variables added or
            replaced. Names already present are overwritten.

        Examples
        --------
        >>> model = model.assign(velocity=model[['velocity']] - DATUM_OFFSET)
        >>> model = model.assign(velocity=velocity_los['velocity'], rmse=rmse)
        >>> model = model.assign(velocity_mm=lambda ds: -4.4138 * ds.velocity)
        """
        if variables is None:
            variables = {}
        variables = dict(variables, **variables_kwargs)
        if not variables:
            return type(self)(dict(self))

        return type(self)({
            key: ds.assign({name: self._assign_value(name, value, key, ds)
                            for name, value in variables.items()})
            for key, ds in self.items()
        })

    def drop_vars(self, names, errors='raise'):
        """Return a new Batch with those data-vars removed from each dataset."""
        if isinstance(names, str):
            names = [names]
        return type(self)({
            k: ds.drop_vars(names, errors=errors)
            for k, ds in self.items()
        })

    def rename_vars(self, **kw):
        return type(self)({k: ds.rename_vars(**kw) for k, ds in self.items()})
    
    def rename(self, *args, **kw):
        """xarray's rename per burst; a Batch of DataArrays takes a new name, x.rename('phase')."""
        return type(self)({k: ds.rename(*args, **kw) for k, ds in self.items()})

    def merge(self, other: 'BatchCore') -> 'Batch':
        """Merge variables from another Batch into this one (per burst xr.merge).

        Both Batches must share the same burst keys and compatible coordinates.
        Use rename() first to avoid variable name conflicts.
        Always returns Batch (plain real-valued) since mixed types should not
        support specialized operations (e.g., wrapped phase arithmetic).

        Parameters
        ----------
        other : BatchCore
            Batch with additional variables to merge.

        Returns
        -------
        Batch
            Merged batch containing variables from both.

        Examples
        --------
        >>> corr_mean = mcorr.mean('pair').rename(VV='VV_cor')
        >>> combined = corr_mean.merge(rmse_mm.rename(VV='VV_rmse_mm'))
        >>> df = combined.to_dataframe()
        """
        import xarray as xr
        from .Batch import Batch
        # 'no_conflicts' STATED, and deliberately not the 'override' xarray is
        # moving to. This merges two products a caller built separately, so a
        # variable carrying the same name in both is a mistake worth hearing
        # about -- 'override' would silently keep the first and drop the other.
        return Batch({k: xr.merge([ds, other[k]], compat='no_conflicts')
                      for k, ds in self.items() if k in other})

    def reindex(self, **kw):
        def fill(ds):
            # a grid of bytes takes its own nodata, as in where(); every other variable the call's fill_value
            given = kw.get('fill_value', xr.core.dtypes.NA)
            if isinstance(ds, xr.DataArray):
                return _nodata_of(ds.dtype) if ds.dtype.kind == 'V' else given
            own = {v: _nodata_of(ds[v].dtype) for v in ds.data_vars if ds[v].dtype.kind == 'V'}
            return {**(given if isinstance(given, dict) else {v: given for v in ds.variables}), **own} if own else given
        return type(self)({k: ds.reindex(**{**kw, 'fill_value': fill(ds)}) for k, ds in self.items()})

    def interp(self, **kw):
        """xarray's interp() of every burst, the interpolated dims first merged into one chunk (the merge xarray's
        allow_rechunk makes, without its split of the other dims), so every other dim keeps its chunks:
        >>> half = batch.interp(y=batch[key].y.values[::2])"""
        import dask.array as da
        opts = ('coords', 'method', 'assume_sorted', 'kwargs', 'method_non_numeric')
        dims = {*(kw.get('coords') or {}), *(k for k in kw if k not in opts)}

        def merged(burst):
            new = {}
            for name, a in BatchCore._vars_of(burst).items():
                axes = {a.dims.index(d): -1 for d in dims if d in a.dims}
                if axes and isinstance(a.data, da.Array):
                    new[name] = a.copy(data=a.data.rechunk(axes))
            if isinstance(burst, xr.DataArray):
                return new.get(burst.name, burst)
            return burst.assign(new) if new else burst

        return type(self)({k: merged(ds).interp(**kw) for k, ds in self.items()})

    def reindex_like(self, other: Batch, **reindex_kwargs):
        return type(self)({k: ds.reindex_like(other[k], **reindex_kwargs) for k, ds in self.items() if k in other})

    def transpose(self, *dims, **kw):
        return type(self)({k: ds.transpose(*dims, **kw) for k, ds in self.items()})

    def _restored(self, out: dict):
        """The results `out` of a reduction of this batch, each burst given back its OWN exact input chunks: along every dim
        its result keeps, a variable has the chunk tuple of the same variable of that burst's input (a stored edge block stays
        the stored one, so a later mix with the input's grid needs no rechunk). A result that already has them gets no
        rechunk. The dims of a coarsen() window are not given back: that result is in coarse units and already in the blocks
        of whole windows coarsen() made, the input's blocks scaled by the window. The reference is each burst's own input,
        never the first burst's: a burst of ten blocks was cut into hundreds by a small first one.
        The results are built by _like(): a BatchWrap keeps them as they are (the wrap is done by the reduction, not here)."""
        batch = self._like(out)
        restored = {}
        for key, res in dict.items(batch):
            obj = dict.__getitem__(self, key)
            # a coarsen() object holds the burst in its .obj
            coarsened = not isinstance(obj, (xr.Dataset, xr.DataArray))
            windows = obj.windows if coarsened else ()
            inputs = BatchCore._vars_of(obj.obj if coarsened else obj)
            fixed = {}
            for name, var in BatchCore._vars_of(res).items():
                have, want = var.variable.chunksizes, inputs[name].variable.chunksizes if name in inputs else {}
                # the dims the variable keeps, in the blocks of its input
                chunks = {d: want[d] for d in have if d in want and d not in windows and want[d] != have[d]}
                if chunks:
                    fixed[name] = var.chunk(chunks)
            if not fixed:
                restored[key] = res
            elif isinstance(res, xr.DataArray):
                restored[key] = next(iter(fixed.values()))
            else:
                restored[key] = res.assign(fixed)
        return self._view(restored)

    def _agg(self, name: str, dim=None, **kwargs):
        """
        Internal helper for aggregation methods.
        If the target object's .<name>() accepts a `dim=` arg, we pass dim, otherwise we just call it without.
        """
        import inspect
        out = {}
        for key, obj in self.items():
            # THE OPERATOR RULE: the grids are reduced, every other variable
            # passes through unchanged -- a per-pair BPR keeps its pairs after
            # mean('pair'), and a burst id is not averaged
            carry = {}
            src = obj
            if isinstance(obj, xr.Dataset):
                grids = BatchCore._grid_vars(obj)
                carry = {v: obj[v] for v in obj.data_vars if v not in grids}
                src = obj[grids]
            fn = getattr(src, name)
            sig = inspect.signature(fn)
            if name == 'median':
                # dask's nanmedian reduces a subset of the axes only, and xarray hands it axis=None for every reduction
                # over all the dims, so median() of a grid raised NotImplementedError (a Batch keeps dask arrays, even
                # after compute()): a size-1 leading dim makes every reduction a subset, with numpy's nanmedian values
                dims = list(src.dims) if dim is None else ([dim] if isinstance(dim, str) else list(dim))
                out[key] = src.expand_dims('_median').median(dim=dims, **kwargs).squeeze('_median', drop=True)
            elif "dim" in sig.parameters:
                out[key] = fn(dim=dim, **kwargs)
            else:
                out[key] = fn(**kwargs)
            for v, da_ in carry.items():
                out[key][v] = da_
            # Preserve attrs (xarray aggregations drop them by default)
            if hasattr(obj, 'attrs') and hasattr(out[key], 'attrs'):
                out[key].attrs = obj.attrs

        # each burst back in its own chunks, along the dims its result still has
        return self._restored(out)

    def mean(self, dim=None, **kwargs):
        return self._agg("mean", dim=dim, **kwargs)

    def sum(self, dim=None, **kwargs):
        return self._agg("sum", dim=dim, **kwargs)

    def min(self, dim=None, **kwargs):
        return self._agg("min", dim=dim, **kwargs)

    def max(self, dim=None, **kwargs):
        return self._agg("max", dim=dim, **kwargs)

    def median(self, dim=None, **kwargs):
        return self._agg("median", dim=dim, **kwargs)

    def std(self, dim=None, **kwargs):
        return self._agg("std", dim=dim, **kwargs)

    def var(self, dim=None, **kwargs):
        return self._agg("var", dim=dim, **kwargs)

    def rmse(self, solution, weight=None):
        """RMSE: self (pairs/dates) vs solution (pairs, dates, or velocity).

        A Batch of Datasets compares its (y, x) grids; a Batch of DataArrays
        is compared as it is, with or without (y, x), broadcast against the
        solution's grid as xarray broadcasts it. The solution needs a (y, x)
        grid: it gives the form and the pixels of the result.

        The observed, the solution and the weight join in ONE task per (y, x)
        chunk, the output keeps the chunks of the input. A solution or weight in
        other (y, x) chunks is rechunked to the observed's, with one WARNING per
        call; other pair chunks raise one line. A date-based solution keeps its
        own date chunks.

        The residual is wrapped for a BatchWrap and is an angle for a
        BatchComplex. A pair whose residual or weight is NaN is skipped in the
        pixel; a pixel without a valid pair is NaN.

        Parameters
        ----------
        solution : Batch or BatchWrap
            If pair-based: direct comparison.
            If date-based: pairs reconstructed as sol[rep] - sol[ref].
            If spatial-only (y, x): interpreted as yearly rate and
                reconstructed per pair (velocity * dt_years) or per date.
            Grids of the same polarization are compared, and a polarization
            the solution lacks is left out; a rate without a polarization
            name (velocity) is compared with every grid.
        weight : BatchUnit, optional
            Per-pair/date weights (e.g., correlation).

        Returns
        -------
        Batch
            Per-pixel RMSE on (y, x) grid.

        Raises
        ------
        ValueError
            The solution or the weight has other y or x coordinates, or another
            number of pairs or dates, than the observed; or the solution has none
            of the observed polarizations.
        KeyError
            A date-based solution lacks a date of a pair; the error names it.
        """
        import numpy as np
        import xarray as xr
        from .Batch import Batch
        from .BatchComplex import BatchComplex
        from .BatchWrap import BatchWrap

        # a BatchUnit, for every burst this computes: those of both self and solution
        weight = BatchCore._weight(weight, {k: dict.__getitem__(self, k) for k in self if k in solution})
        from .utils_dask import warn_secondary
        moved = []

        # Detect solution type: pair-based, date-based, or velocity (spatial-only).
        # Every burst's variables through _vars_of: a DataArray is its own one
        vars_of = BatchCore._vars_of

        def obs_vars_of(value):
            """The observed variables compared: a Dataset's grids (its operators apply to the
            grids only), a DataArray AS IT IS, with or without (y, x) -- broadcast against the
            solution's grid, as xarray does (a Batch of DataArrays needs no grid)."""
            return {v: a for v, a in vars_of(value).items() if isinstance(value, xr.DataArray) or 'y' in a.dims}
        def check(key, obs, other, name, tdim=None):
            """The values join by position: `other` lies on the grid of the observed, and along tdim it has as many slices."""
            for d in ('y', 'x'):
                if d in obs.indexes and d in other.indexes and not obs.indexes[d].equals(other.indexes[d]):
                    raise ValueError(f'ERROR: rmse(): the {name} of burst {key} has other {d} coordinates.')
            if tdim in other.dims and other.sizes[tdim] != obs.sizes[tdim]:
                raise ValueError(f'ERROR: rmse(): the {name} of burst {key} has {other.sizes[tdim]} {tdim}s, '
                                 f'the observed {obs.sizes[tdim]}.')
        # THE SOLUTION NEEDS A (y, x) GRID: it gives the form (pairs, dates or a rate) and the
        # pixels of the result -- _form's short error, not an IndexError below
        sol_first = next(iter(solution.values()))
        sol_sample = vars_of(sol_first)
        spatial_vars = [v for v, a in sol_sample.items() if 'y' in a.dims]
        if not spatial_vars:
            raise BatchCore._no_grid_error(sol_first, 'solution')
        sample_sol_dims = sol_sample[spatial_vars[0]].dims
        is_date_based = 'date' in sample_sol_dims
        is_pair_based = 'pair' in sample_sol_dims
        is_velocity = not is_date_based and not is_pair_based
        is_complex = isinstance(self, BatchComplex)
        mode = 'circular' if is_complex else ('wrap' if isinstance(self, BatchWrap) else 'plain')

        if is_velocity:
            # One blockwise task per (y, x) chunk: the residuals against vel * dt, the weight and the rms
            out = {}
            for key in self:
                if key not in solution:
                    continue
                obs_ds = self[key]
                obs_vars = vars_of(obs_ds)
                sol_vars = vars_of(solution[key])
                rmse_vars = {}
                obs_names = list(obs_vars_of(obs_ds))
                # rates named by polarization are compared with the same polarization; a rate without one ('velocity') with every grid
                sol_names = [v for v, a in sol_vars.items() if 'y' in a.dims]
                by_name = (isinstance(obs_ds, xr.Dataset) and isinstance(solution[key], xr.Dataset)
                           and bool({'VV', 'VH', 'HV', 'HH'} & set(sol_names)))
                if by_name and not set(obs_names) & set(sol_names):
                    BatchCore._no_common_grids(obs_names, sol_names)
                for var in obs_names:
                    sol_var = var if var in sol_vars else None if by_name else spatial_vars[0]
                    if sol_var not in sol_vars:
                        continue
                    obs_da = obs_vars[var]
                    vel_da = sol_vars[sol_var].transpose('y', 'x')
                    if not BatchCore._is_grid(obs_da):
                        # a DataArray without (y, x): on the rate's grid, as xarray broadcasts it
                        obs_da = obs_da.broadcast_like(vel_da).transpose(..., *vel_da.dims)

                    if 'pair' in obs_da.dims:
                        tdim = 'pair'
                        refs = obs_ds['ref'].values.astype('datetime64[ns]').astype(np.int64)
                        reps = obs_ds['rep'].values.astype('datetime64[ns]').astype(np.int64)
                        dt_np = utils_stats.years_between(refs, reps)
                    elif 'date' in obs_da.dims:
                        tdim = 'date'
                        dates = obs_da.coords['date'].values.astype('datetime64[ns]').astype(np.int64)
                        dt_np = utils_stats.years_between(dates[0], dates)
                    else:
                        continue

                    obs_da = obs_da.transpose(tdim, 'y', 'x')

                    w_dask = None
                    if weight is not None and key in weight:
                        # the grid of the same name: _weight() raised for one it lacks
                        w_da = BatchCore._weight_of(weight[key], var).transpose(tdim, 'y', 'x')
                        check(key, obs_da, w_da, 'weight', tdim)
                        w_dask = w_da.data
                    check(key, obs_da, vel_da, 'solution')

                    rmse_dask = utils_stats.rmse_pairs(obs_da.data, vel_da.data, w_dask, mode=mode, dt=dt_np, moved=moved)
                    coords = {k: v for k, v in obs_da.coords.items()
                              if k in ('y', 'x', 'spatial_ref')}
                    rmse_vars[var] = xr.DataArray(
                        rmse_dask, dims=('y', 'x'), coords=coords)

                if isinstance(obs_ds, xr.DataArray) and not rmse_vars:
                    continue
                # a DataArray in, a DataArray out
                out[key] = BatchCore._form(obs_ds, rmse_vars, attrs=obs_ds.attrs)
            warn_secondary('rmse', moved)
            graph_check('rmse', out, [self, solution, weight])
            return Batch(out)

        # Pair-based or date-based solution: the observed, the solution and the weight in ONE task per (y, x) chunk
        out = {}
        for key in self:
            if key not in solution:
                continue
            obs_ds = self[key]
            obs_vars = vars_of(obs_ds)
            sol_vars = vars_of(solution[key])
            rmse_vars = {}
            obs_names = list(obs_vars_of(obs_ds))
            sol_names = [v for v, a in sol_vars.items() if 'y' in a.dims]
            # a Dataset of a real pair compares its grids of the same name: no common name RAISES, as before the fusion
            by_name = isinstance(obs_ds, xr.Dataset) and not is_complex
            if by_name and not set(obs_names) & set(sol_names):
                BatchCore._no_common_grids(obs_names, sol_names)
            # a real DataArray observation against a Dataset solution gives a Dataset keyed by the solution's grids, as the
            # difference of the two did before the fusion (measured on HEAD); every other form is keyed by the observed variables
            split = isinstance(obs_ds, xr.DataArray) and not is_complex and is_pair_based
            for var in obs_names:
                if split:
                    targets = [(sv, sv) for sv in sol_names]
                else:
                    if var in sol_vars:
                        sol_var = var
                    elif by_name:
                        # a grid the solution lacks is left out, as the Dataset operator leaves it
                        sol_var = None
                    else:
                        sol_var = next(iter(sol_names), None)
                    targets = [] if sol_var is None else [(var, sol_var)]
                for out_var, sol_var in targets:
                    obs_da = obs_vars[var]
                    sol_da = sol_vars[sol_var]
                    if not BatchCore._is_grid(obs_da):
                        obs_da = obs_da.broadcast_like(sol_da.isel(date=0, drop=True) if is_date_based else sol_da)
                    obs_da = obs_da.transpose('pair', 'y', 'x')
                    sol_da = sol_da.transpose('date' if is_date_based else 'pair', 'y', 'x')
                    ref = rep = None
                    if is_date_based:
                        # the positions of the pairs' dates in this burst's solution; a date it lacks RAISES
                        index = sol_da.indexes['date']
                        ref, rep = ([index.get_loc(t) for t in obs_ds[d].values] for d in ('ref', 'rep'))
                    w_data = None
                    if weight is not None and key in weight:
                        # the grid of the same name: _weight() raised for one it lacks
                        w_da = BatchCore._weight_of(weight[key], out_var).transpose('pair', 'y', 'x')
                        check(key, obs_da, w_da, 'weight', 'pair')
                        w_data = w_da.data
                    check(key, obs_da, sol_da, 'solution', 'pair')
                    rmse_dask = utils_stats.rmse_pairs(obs_da.data, sol_da.data, w_data, mode=mode, ref=ref, rep=rep, moved=moved)
                    coords = {k: v for k, v in obs_da.coords.items()
                              if k in ('y', 'x', 'spatial_ref')}
                    rmse_vars[out_var] = xr.DataArray(
                        rmse_dask, dims=('y', 'x'), coords=coords)
            if isinstance(obs_ds, xr.DataArray) and not rmse_vars:
                continue
            if split:
                out[key] = xr.Dataset(rmse_vars, attrs=self[key].attrs)
            else:
                # a DataArray in, a DataArray out
                out[key] = BatchCore._form(obs_ds, rmse_vars, attrs=self[key].attrs)
        warn_secondary('rmse', moved)
        graph_check('rmse', out, [self, solution, weight])
        return Batch(out)

    def polyval(self, coeffs: dict[str, list | xr.DataArray], dim: str = 'x') -> BatchCore:
        """
        Evaluate polynomial coefficients for each burst.

        Applies xarray.polyval to evaluate polynomial corrections at each position
        along the specified dimension. Designed to work with polynomial coefficients
        returned by Stack.burst_polyfit.

        Parameters
        ----------
        coeffs : dict[str, list | xr.DataArray]
            Polynomial coefficients per burst. Can be either:
            - list[float]: [ramp, offset] for linear polynomial ramp*x + offset (single pair)
            - list[list[float]]: [[ramp0, offset0], [ramp1, offset1], ...] (multiple pairs)
            - list[float]: [offset0, offset1, ...] for degree=0 with multiple pairs
            - xr.DataArray: with 'degree' dimension [1, 0] (xarray.polyfit format)
            Following xarray.polyfit convention: highest degree first.
        dim : str, optional
            Coordinate dimension to evaluate polynomial on. Default is 'x' for range
            direction corrections.

        Returns
        -------
        BatchCore (or subclass)
            A Batch of DataArrays, of this batch's class unconverted: the
            polynomial evaluated along `dim` (per pair when the coefficients are
            per pair), named after the first gridded variable. A DataArray, so
            it applies to every grid of the batch it is combined with.

        Examples
        --------
        >>> # Single pair: Estimate offsets and ramps
        >>> coeffs = Stack.burst_polyfit(intfs, degree=1)
        >>> corrections = intfs.polyval(coeffs, dim='x')
        >>> intfs_aligned = intfs - corrections

        >>> # Multiple pairs: coefficients are lists per pair
        >>> offsets = Stack.burst_polyfit(intfs_multi, degree=0)
        >>> # offsets = {'burst1': [off0, off1], 'burst2': [off0, off1]}
        >>> intfs_aligned = intfs_multi - offsets

        See Also
        --------
        xarray.polyval : Underlying polynomial evaluation function
        Stack.burst_polyfit : Function that produces compatible coefficients
        """
        result = {}
        for bid, ds in self.items():
            # Get a spatial variable (with y, x dims)
            sample_var = ds.name if isinstance(ds, xr.DataArray) else BatchCore._grid_vars(ds)[0]
            sample_da = ds if isinstance(ds, xr.DataArray) else ds[sample_var]

            if bid not in coeffs:
                # No coefficients for this burst - zero correction
                result[bid] = xr.zeros_like(sample_da).rename(sample_var)
                continue

            # Get coordinate for evaluation
            coord = ds.coords[dim]

            coeff = coeffs[bid]

            # Check if we have per-pair coefficients (list of lists or list of scalars for multiple pairs)
            has_pair_dim = 'pair' in sample_da.dims
            n_pairs = sample_da.sizes.get('pair', 1)

            if isinstance(coeff, (list, tuple)) and len(coeff) > 0:
                first_elem = coeff[0]

                # Detect format:
                # - Single pair degree=1: [ramp, offset] where both are scalars
                # - Single pair degree=0: scalar (but wrapped in list by caller)
                # - Multi pair degree=0: [off0, off1, ...] list of scalars
                # - Multi pair degree=1: [[ramp0, off0], [ramp1, off1], ...] list of lists

                if isinstance(first_elem, (list, tuple)):
                    # Multi-pair degree=1: [[ramp0, off0], [ramp1, off1], ...]
                    corrections = []
                    for pair_coeff in coeff:
                        corr = utils_align.ramp(coord, pair_coeff[0], pair_coeff[1])
                        corrections.append(corr)
                    # Stack along pair dimension
                    correction = xr.concat(corrections, dim='pair')

                elif has_pair_dim and len(coeff) == n_pairs and not isinstance(first_elem, (list, tuple)):
                    # Multi-pair degree=0: [off0, off1, ...] - all scalars matching pair count
                    # Check if it looks like [ramp, offset] for single pair (2 elements, no pair dim wouldn't reach here)
                    if len(coeff) == 2 and not has_pair_dim:
                        # Single pair degree=1: [ramp, offset]
                        correction = utils_align.ramp(coord, coeff[0], coeff[1])
                    else:
                        # Multi-pair degree=0
                        corrections = [xr.full_like(coord, off, dtype=float) for off in coeff]
                        correction = xr.concat(corrections, dim='pair')

                else:
                    # Single pair degree=1: [ramp, offset]
                    correction = utils_align.ramp(coord, coeff[0], coeff[1])

            elif isinstance(coeff, xr.DataArray):
                # General case using xr.polyval
                correction = xr.polyval(coord, coeff)
            else:
                # Single scalar (degree=0, single pair)
                correction = xr.full_like(coord, float(coeff), dtype=float)

            result[bid] = BatchCore._on_pair_chunks(correction, sample_da).rename(sample_var)

        # a correction is a polynomial, never re-converted: a BatchWrap does not wrap it
        return self._view(result)

    # def coarsen(self, window: dict[str,int], **kwargs):
    #     """
    #     intfs.coarsen({'y':2, 'x':8}, boundary='trim').mean().isel(0)
    #     """
    #     return type(self)({
    #         k: ds.coarsen(window, **kwargs)
    #         for k, ds in self.items()
    #     })

    @staticmethod
    def _largest_blocks(ds, dims, grids=False) -> dict[str, tuple[int, int]]:
        """{dim: (largest block, most blocks)} of ONE burst, over its dask variables that have the dim (grids=True: its (y, x)
        grids only, not the per-pair or per-date metadata next to them).

        The reference of a burst is its OWN blocks: bursts of one batch have different chunks (a crop leaves each
        a different partial first block) and the variables of one burst can be chunked differently, so neither the
        first burst nor ds.chunksizes (it raises on inconsistent chunks) can be the reference."""
        out = {}
        for var in BatchCore._vars_of(ds).values():
            if grids and not BatchCore._is_grid(var):
                continue
            # the variable's own data: DataArray.chunksizes reads its coordinates too and raises on inconsistent ones
            for dim, blocks in var.variable.chunksizes.items():
                if dim in dims:
                    largest, count = out.get(dim, (0, 0))
                    out[dim] = (max(largest, max(blocks)), max(count, len(blocks)))
        return out

    @staticmethod
    def _window_chunks(ds, window: dict[str, int]) -> dict[str, tuple]:
        """{dim: block sizes} for coarsen() of one burst: the burst's OWN blocks of each coarsened dimension that has more
        than one block, their boundaries moved up to whole windows (the input's blocks, scaled by the window, and no
        more of them). The blocks of a dimension are the ones of its variable with the most blocks (_largest_blocks says how
        many); a block that is not whole windows made dask split it again for xarray's reshape. The first block starts at
        the window grid (coarsen() trims to it first), so every boundary is a multiple of the window or the end; two blocks
        smaller than a window merge. A dimension in one block keeps it."""
        sizes = {}
        from . import utils_dask
        for dim, (_, count) in BatchCore._largest_blocks(ds, window).items():
            if count < 2:
                continue
            blocks = next(b for v in BatchCore._vars_of(ds).values() for d, b in v.variable.chunksizes.items()
                          if d == dim and len(b) == count)
            inner = utils_dask.coarsen_chunks(blocks, window[dim])
            if inner is not None:
                sizes[dim] = inner
        return sizes

    def coarsen(self, window: dict[str, int], **kwargs) -> Batch:
        """
        Coarsen each DataSet in the batch by integer factors and align the 
        blocks so that they fall on "nice" grid boundaries.

        Parameters
        ----------
        window : dict[str,int]
            e.g. {'y': 2, 'x': 8}
        **kwargs
            extra args forwarded into the reduction, e.g. skipna=True.

        Returns
        -------
        Batch
            A new Batch where each Dataset has been sliced for alignment,
            coarsened by `window`, then reduced by `.mean()` (or whichever
            `func` you chose).
        """
        out = {}
        for key, ds in self.items():
            # align each dimension to the coarse grid
            for dim, factor in window.items():
                start = utils_xarray.coarsen_start(ds, dim, factor)
                if start is not None:
                    ds = ds.isel({dim: slice(start, None)})
            # a burst with fewer samples than a window along a dimension has no full cell: it is dropped, as
            # _drop_empty() drops one a selection left without samples (coarsened, it raised in dask)
            if any(ds.sizes.get(dim, factor) < factor for dim, factor in window.items()):
                continue
            # BLOCKS OF WHOLE WINDOWS, sized from the burst's OWN largest block: each block coarsens on its own. Rechunked
            # to the first burst's first block -- partial after a sel() -- every variable of every burst went into small
            # blocks, and a block that was not whole windows made dask split it again for xarray's reshape (Mexico City's
            # downsample(100) of 28 pairs: 98,616 tasks)
            sizes = BatchCore._window_chunks(ds, window)
            if sizes:
                ds = ds.chunk(sizes)
            out[key] = ds.coarsen(window, **kwargs)

        return type(self)(out)

    def chunk(self, chunks):
        """
        Rechunk the data in each burst dataset.

        Parameters
        ----------
        chunks : dict, int or 'auto'
            Chunk specification. If 'auto', uses chunk size 1 for first dimension
            (date/pair) and uniform chunking for spatial dimensions (y, x). An int
            is one size for every dim, as in xarray: -1 is one chunk.

        Returns
        -------
        BatchCore
            New batch with rechunked data.

        Examples
        --------
        >>> # Explicit chunks
        >>> batch.chunk({'y': 2048, 'x': 2048})

        >>> # Auto: date=1, y/x=uniform based on dask.config['array.chunk-size']
        >>> batch.chunk('auto')
        """
        from .utils_dask import rechunk2d, warn_floor
        floors = []

        def rechunk(arr, dims):
            """one spatial variable rechunked; `dims` are the dims of its burst"""
            if chunks == 'auto':
                # Use rechunk2d for uniform chunk sizes
                y_size, x_size = arr.shape[-2], arr.shape[-1]
                element_bytes = arr.dtype.itemsize
                in_chunks = (arr.data.chunks[-2], arr.data.chunks[-1]) if hasattr(arr.data, 'chunks') else None
                optimal = rechunk2d((y_size, x_size), element_bytes, input_chunks=in_chunks, floors=floors)
                if arr.ndim == 3:
                    var_chunks = {arr.dims[0]: 1, 'y': optimal['y'], 'x': optimal['x']}
                else:
                    var_chunks = {'y': optimal['y'], 'x': optimal['x']}
            elif not isinstance(chunks, dict):
                # one size for every dim, as xarray's .chunk(-1): the dict branch
                # below failed on it with "'int' object is not a mapping"
                var_chunks = {d: chunks for d in arr.dims}
            else:
                # Explicit chunks - add first dim=1 for 3D
                if arr.ndim == 3:
                    var_chunks = {arr.dims[0]: 1, **chunks}
                else:
                    var_chunks = chunks
                # a dim of the burst this variable lacks -- the 'pair' of the
                # metadata a reduction carried past a (y, x) grid -- is not its to chunk
                var_chunks = {d: c for d, c in var_chunks.items() if d in arr.dims or d not in dims}
            return arr.chunk(var_chunks)

        # Only chunk spatial variables (y, x dims), leave non-spatial as-is
        result = {}
        for k, ds in self.items():
            if isinstance(ds, xr.DataArray):
                # a Batch of DataArrays: the DataArray itself, when it is spatial
                spatial = ds.ndim in (2, 3) and ds.dims[-2:] == ('y', 'x')
                result[k] = rechunk(ds, ds.dims) if spatial else ds
                continue
            rechunked_vars = {}
            for var in ds.data_vars:
                arr = ds[var]
                # Only touch spatial variables
                if not (arr.ndim in (2, 3) and arr.dims[-2:] == ('y', 'x')):
                    continue
                rechunked_vars[var] = rechunk(arr, ds.dims)
            if rechunked_vars:
                ds = ds.assign(rechunked_vars)
            result[k] = ds
        chunked = type(self)(result)
        warn_floor('chunk', floors)
        return chunked

    def chunk2d(self, budget=None, chunks=1):
        """
        Rechunk for pair-based (2D) processing: dim-0=chunks, spatial dims sized to budget.

        Computes spatial chunk sizes close to the memory budget for each 2D slice (one pair/date):
        the budget is a target, a chunk is at most 1.2 times it (27 KiB or more per date).
        Prints one WARNING line per call when a data variable's output has more than 2000 chunks.

        Parameters
        ----------
        budget : str or None
            Target memory per chunk, e.g. '128MiB', '256MB', '1GiB' (MB is read as MiB, GB as GiB).
            If None (default), uses dask.config['array.chunk-size'].
        chunks : int
            Chunk size for the first (pair/date) dimension. Default 1.
            Use -1 to merge all into one chunk.

        Returns
        -------
        BatchCore
            New batch with rechunked data.

        Examples
        --------
        >>> stack = Stack().load(zarr_path).chunk2d('128MiB')
        >>> intf, corr = stack.pairs(pairs).interferogram(200)
        >>> # Partial merge for faster snapshot + read:
        >>> intfcorr2d.chunk2d('5MB', 20).snapshot('intfcorr2d')
        """
        import dask
        from .utils_dask import rechunk2d, get_dask_chunk_size_mb, warn_floor

        target_mb = _parse_budget(budget) if budget is not None else get_dask_chunk_size_mb()

        # the tasks rechunk: under a client, dask picks p2p for a large one by itself
        ctx = dask.config.set({"array.rechunk.method": "tasks"})

        with ctx:
            result = {}
            floors = []
            for k, ds in self.items():
                # Compute spatial chunks once per burst using 8 bytes (complex64)
                # so all variables get identical spatial chunks.
                # y, x ARE THE SPATIAL AXES AND WHAT LEADS THEM -- date or pair --
                # IS THE STACK, on whichever variable carries it: the stack
                # length is read off every (stack, y, x) variable and the
                # spatial chunks off a stack variable when there is one, picked
                # by name -- never off whichever variable happens to come first
                # (a DataArray is its own one variable)
                vars_ = BatchCore._vars_of(ds)
                rasters = [v for v, a in vars_.items()
                           if a.ndim in (2, 3) and a.dims[-2:] == ('y', 'x')]
                stacks = [v for v in rasters if vars_[v].ndim == 3]
                n_stack = max((vars_[v].shape[0] for v in stacks), default=0)
                picked = sorted(stacks or rasters, key=str)
                sample = vars_[picked[0]] if picked else None
                if sample is None:
                    result[k] = ds
                    continue
                # the budget is per chunk: a chunk of `chunks` dates gives each date budget / chunks
                dim0 = chunks if chunks != -1 else (n_stack if n_stack > 0 else 1)
                per_slice_mb = target_mb / dim0
                y_size, x_size = sample.shape[-2], sample.shape[-1]
                in_chunks = (sample.data.chunks[-2], sample.data.chunks[-1]) if hasattr(sample.data, 'chunks') else None
                optimal = rechunk2d((y_size, x_size), element_bytes=8,
                                   input_chunks=in_chunks, target_mb=per_slice_mb, merge=True, floors=floors)
                rechunked_vars = {}
                for var, arr in vars_.items():
                    if not (arr.ndim in (2, 3) and arr.dims[-2:] == ('y', 'x')):
                        continue
                    if arr.ndim == 3:
                        var_chunks = {arr.dims[0]: chunks, 'y': optimal['y'], 'x': optimal['x']}
                    else:
                        var_chunks = {'y': optimal['y'], 'x': optimal['x']}
                    rechunked_vars[var] = arr.chunk(var_chunks)
                if isinstance(ds, xr.DataArray):
                    ds = rechunked_vars[ds.name]
                elif rechunked_vars:
                    ds = ds.assign(rechunked_vars)
                result[k] = ds
        warn_floor('chunk2d', floors)
        return type(self)(result)

    def chunk1d(self, budget=None, chunks=-1):
        """
        Rechunk for date-based (1D) processing: dim-0=chunks, spatial dims sized to budget.

        Computes spatial chunk sizes so that the date/pair stack of a spatial tile is close to the
        memory budget: a target, a tile is at most 1.2 times it (27 KiB or more per date).

        Parameters
        ----------
        budget : str or None
            Target memory per chunk, e.g. '128MiB', '256MB', '1GiB' (MB is read as MiB, GB as GiB).
            If None (default), uses dask.config['array.chunk-size'].
        chunks : int
            Chunk size for the first (pair/date) dimension. Default -1 (all).
            Use e.g. 20 for partial merge — much faster rechunk/snapshot
            while still grouping pairs for efficient sequential reads.

        Returns
        -------
        BatchCore
            New batch with rechunked data.

        Examples
        --------
        >>> data = Stack().snapshot('detrend').chunk1d('128MiB')
        >>> model = data.fit1d(weight=corr)
        >>> # Partial merge for faster snapshot:
        >>> intfcorr2d.chunk1d('1GB', 20).snapshot('intfcorr')
        """
        import dask
        from .utils_dask import rechunk2d, get_dask_chunk_size_mb, warn_floor

        target_mb = _parse_budget(budget) if budget is not None else get_dask_chunk_size_mb()

        # the tasks rechunk: under a client, dask picks p2p for a large one by itself
        ctx = dask.config.set({"array.rechunk.method": "tasks"})

        with ctx:
            result = {}
            floors = []
            for k, ds in self.items():
                # Find the largest dim-0 among 3D variables (a DataArray is its own one)
                vars_ = BatchCore._vars_of(ds)
                n_stack = 0
                sample = None
                for var, arr in vars_.items():
                    if arr.ndim == 3 and arr.dims[-2:] == ('y', 'x'):
                        if arr.shape[0] > n_stack:
                            n_stack = arr.shape[0]
                            sample = arr
                if sample is None:
                    result[k] = ds
                    continue
                # Resolve chunks: -1 means all pairs/dates in one chunk
                dim0 = n_stack if chunks == -1 else chunks
                # Divide budget by dim0 to get per-slice budget,
                # then use rechunk2d (a 2D function) with per-slice element_bytes=8.
                per_slice_mb = target_mb / dim0
                y_size, x_size = sample.shape[1], sample.shape[2]
                in_chunks = (sample.data.chunks[1], sample.data.chunks[2]) if hasattr(sample.data, 'chunks') else None
                optimal = rechunk2d((y_size, x_size), element_bytes=8,
                                   input_chunks=in_chunks, target_mb=per_slice_mb, merge=True, floors=floors)
                rechunked_vars = {}
                for var, arr in vars_.items():
                    if not (arr.ndim in (2, 3) and arr.dims[-2:] == ('y', 'x')):
                        continue
                    if arr.ndim == 3:
                        var_chunks = {arr.dims[0]: chunks, 'y': optimal['y'], 'x': optimal['x']}
                    else:
                        var_chunks = {'y': optimal['y'], 'x': optimal['x']}
                    rechunked_vars[var] = arr.chunk(var_chunks)
                if isinstance(ds, xr.DataArray):
                    ds = rechunked_vars[ds.name]
                elif rechunked_vars:
                    ds = ds.assign(rechunked_vars)
                result[k] = ds
        warn_floor('chunk1d', floors)
        return type(self)(result)

    def pipe(self, func, *args, **kwargs):
        return func(self, *args, **kwargs)

    def map(self, func, *args, **kwargs):
        # a result the class does not keep (a mask of a BatchWrap) is a plain Batch
        return self._result({k: func(ds, *args, **kwargs) for k, ds in self.items()})

    def to_dict(self) -> dict:
        """
        Extract data variables as a dictionary of {burst_key: {var_name: values}}.

        Returns
        -------
        dict
            Dictionary mapping burst keys to dictionaries of variable names to numpy arrays.

        Examples
        --------
        >>> # the per-date BPR, a Batch of DataArrays (stack.BPR is stack['BPR'])
        >>> stack.BPR.to_dict()
        {'123_262885_IW2': {'BPR': array([   0.  , -166.47])},
         '123_262886_IW2': {'BPR': array([   0.  , -166.34])},
         '123_262887_IW2': {'BPR': array([   0.  , -166.2 ])}}
        """
        result = {}
        for key, ds in self.items():
            # a DataArray is its own one variable
            result[key] = {var: arr.values for var, arr in BatchCore._vars_of(ds).items()}
        return result

    def compute(self):
        """
        Compute lazy data in the batch.

        Persists all bursts at once via dask.persist(). Data stays in
        distributed worker memory (not pulled to client), letting the scheduler
        optimize across the full graph. Rechunks results to match input chunk
        structure. For memory-constrained sequential processing, use snapshot().
        Lazy products of the result (e.g. dissolve()) keep its data in worker
        memory while they exist, so chains like x.compute().dissolve().compute()
        work without holding the intermediate result.

        A Batch of DataArrays is computed as the DataArrays it holds: no
        Dataset, no temporary name. A batch with nothing lazy comes back as it is.

        Returns
        -------
        BatchCore
            New batch with computed data, rechunked to match input.

        Raises
        ------
        RuntimeError
            The batch needs data the cluster no longer holds (e.g. after client.restart()).
        """
        import dask
        from .utils_dask import progress_persisted

        # NOTHING LAZY, NOTHING TO COMPUTE: the batch as it is (no constructor rerun)
        if not BatchCore._is_lazy_any(self):
            return self

        # Save input chunk structure per burst
        all_input_chunks = {key: BatchCore._input_chunks(v) for key, v in self.items()}

        # Persist all bursts at once — single scheduler submission
        # progress_persisted extracts futures and blocks until completion
        result = dask.persist(dict(self))[0]
        progress_persisted(result, desc='Computing Batch...'.ljust(25))

        # Finalize: materialize coordinates, hold the futures, rechunk to match input
        return type(self)({key: BatchCore._persisted(v, all_input_chunks[key]) for key, v in result.items()})

    def __dask_graph__(self):
        """
        The refusal of dask.compute(), dask.persist() and Client.persist() on a lazy batch: dask searches lists, tuples and
        plain dicts only, so it would hand the batch back lazy without a message. Not a dask collection instead: dask
        optimizes each object it is given apart and renames the tasks they share, so a shared calculation would run once
        for each. None (nothing for dask) when nothing is lazy.
        """
        if BatchCore._is_lazy_any(self):
            raise TypeError(f'ERROR: dask cannot compute a {type(self).__name__}: use its compute(), or Stack().compute(a, b) for several')

    @staticmethod
    def _is_lazy_any(batch) -> bool:
        """Whether any burst of `batch` holds dask data (a variable or a coordinate), for compute()."""
        import dask
        return any(dask.is_dask_collection(v) for v in dict.values(batch))

    @staticmethod
    def _input_chunks(value) -> dict:
        """The chunks of every dask variable of one burst, for compute() to restore:
        {name: {dim: chunks}} of a Dataset, {None: {dim: chunks}} of a DataArray."""
        if isinstance(value, xr.DataArray):
            return {None: dict(zip(value.dims, value.data.chunks))} if hasattr(value.data, 'chunks') else {}
        return {v: dict(zip(value[v].dims, value[v].data.chunks))
                for v in value.data_vars if hasattr(value[v].data, 'chunks')}

    @staticmethod
    def _persisted(value, input_chunks):
        """One burst of a persist, a Dataset or a DataArray taken as it is: the
        lazy coordinates materialised, every dask variable holding its cluster data
        (hold_persisted) and put back on its input chunks (_input_chunks)."""
        import dask.array as da
        from .utils_dask import hold_persisted

        new_coords = {name: (coord.dims, coord.compute().values) for name, coord in value.coords.items()
                      if hasattr(coord, 'data') and hasattr(coord.data, 'compute')}
        if new_coords:
            value = value.assign_coords(new_coords)

        def finish(arr, chunks):
            """(the variable held and rechunked, whether it changed)"""
            # products of this batch keep its cluster data alive, even after the batch is freed
            held = isinstance(arr.data, da.Array)
            if held:
                arr = arr.copy(data=hold_persisted(arr.data))
            if chunks is not None:
                if isinstance(arr.data, np.ndarray):
                    arr = arr.chunk(chunks)
                elif hasattr(arr.data, 'chunks') and dict(zip(arr.dims, arr.data.chunks)) != chunks:
                    arr = arr.chunk(chunks)
            return arr, held or chunks is not None

        if isinstance(value, xr.DataArray):
            return finish(value, input_chunks.get(None))[0]
        rechunked_vars = {}
        for var_name in value.data_vars:
            arr, changed = finish(value[var_name], input_chunks.get(var_name))
            if changed:
                rechunked_vars[var_name] = arr
        return value.assign(rechunked_vars) if rechunked_vars else value

    def to_dataframe(self,
                     crs: str | int | None = 'auto',
                     debug: bool = False) -> pd.DataFrame:
        """
        Return a Pandas/GeoPandas DataFrame for all Batch scenes.
        
        Extracts attributes from each Dataset in the Batch (from .attrs or dim-indexed data vars)
        and combines them into a single DataFrame, matching the Stack.to_dataframe format
        with additional ref/rep columns for pair information.

        Parameters
        ----------
        crs : str | int | None, optional
            Coordinate reference system for the output GeoDataFrame.
            If 'auto', uses CRS from the data. If None, returns without CRS conversion.
        debug : bool, optional
            Print the burst and row counts and the timing. Default is False.

        Returns
        -------
        pandas.DataFrame or geopandas.GeoDataFrame
            The DataFrame containing Batch scenes with their attributes.
            Index is (fullBurstID, burst) when the Datasets carry both in .attrs, else the default
            RangeIndex; Stack.to_dataframe() indexes by (fullBurstID, startTime).
            For pair-based data, ref and rep columns are added after the index.

        Examples
        --------
        >>> df = batch.to_dataframe()
        >>> df = batch.to_dataframe(crs=4326)
        """
        import time
        import geopandas as gpd
        from shapely import wkt
        import pandas as pd

        t0 = time.monotonic()
        if not self:
            return pd.DataFrame()

        # Detect native CRS from data
        sample = next(iter(self.values()))
        native_crs = self.crs
        if native_crs is None:
            raise ValueError('Batch has no CRS. Check the processing pipeline that produced this Batch.')
        if crs is not None and isinstance(crs, str) and crs == 'auto':
            crs = native_crs

        # Detect spatial data variables: the GRIDS (the operator rule), not the
        # per-pair or per-date metadata carried beside them
        spatial_vars = [v for v in sample.data_vars if BatchCore._is_grid(sample[v])]
        ndims = {sample[v].ndim for v in spatial_vars}
        if len(ndims) > 1:
            raise ValueError(f'Mixed 2D and 3D variables not supported: {{{", ".join(f"{v}: {sample[v].ndim}D" for v in spatial_vars)}}}')

        # Detect dimension: 'date' for BatchComplex, 'pair' for others, None for spatial-only.
        # Read off the grids: after mean('pair') the metadata still carries its pairs.
        grid_dims = set().union(*(sample[v].dims for v in spatial_vars)) if spatial_vars else set(sample.dims)
        if 'date' in grid_dims:
            dim = 'date'
        elif 'pair' in grid_dims:
            dim = 'pair'
        else:
            dim = None

        # Define the attribute order matching Stack.to_dataframe
        attr_order = ['fullBurstID', 'burst', 'startTime', 'polarization', 'flightDirection',
                      'pathNumber', 'subswath', 'mission', 'beamModeType', 'BPR']

        # Spatial-only data (e.g., RMSE, elevation): one row per pixel with data values
        if dim is None:
            frames = []
            for key, ds in self.items():
                # Get spatial data variables (the grids)
                spatial_vars = [v for v in ds.data_vars if BatchCore._is_grid(ds[v])]
                if not spatial_vars:
                    continue
                df_burst = ds[spatial_vars].to_dataframe().reset_index()
                # Drop all-NaN rows
                df_burst = df_burst.dropna(subset=spatial_vars, how='all')
                # Add burst metadata from attrs
                for attr_name in attr_order:
                    if attr_name in ds.attrs:
                        value = ds.attrs[attr_name]
                        if attr_name == 'startTime':
                            value = pd.Timestamp(value)
                        df_burst[attr_name] = value
                frames.append(df_burst)

            if not frames:
                return pd.DataFrame()
            df = pd.concat(frames, ignore_index=True)

            # Create Point geometry in data's native CRS
            df['geometry'] = gpd.points_from_xy(df['x'], df['y'])
            df = gpd.GeoDataFrame(df, crs=native_crs)

            # Reorder: burst metadata first, then data, then geometry
            meta_cols = [c for c in attr_order if c in df.columns]
            data_cols = ['y', 'x'] + spatial_vars
            ordered = meta_cols + data_cols + ['geometry']
            df = df[[c for c in ordered if c in df.columns]]

            if 'fullBurstID' in df.columns and 'burst' in df.columns:
                df = df.sort_values(by=['fullBurstID', 'burst']).set_index(['fullBurstID', 'burst'])
            if debug:
                print(f'DEBUG: to_dataframe(): {len(self)} burst(s), {len(df):,} row(s)'
                      f'   {time.monotonic() - t0:.1f}s', flush=True)

            if crs is not None and crs != native_crs:
                df = df.to_crs(crs)
            return df

        # Date/pair-based data: one row per pixel per date/pair with data values
        spatial_vars = [v for v in sample.data_vars
                       if 'y' in sample[v].dims and 'x' in sample[v].dims]
        frames = []
        for key, ds in self.items():
            for idx in range(ds.sizes[dim]):
                # Extract 2D slice for this date/pair
                ds_slice = ds[spatial_vars].isel({dim: idx})
                df_slice = ds_slice.to_dataframe().reset_index()
                # Drop all-NaN rows
                df_slice = df_slice.dropna(subset=spatial_vars, how='all')

                # Add date/pair info
                if dim == 'pair':
                    if 'ref' in ds.coords:
                        df_slice['ref'] = pd.Timestamp(ds['ref'].values[idx])
                    if 'rep' in ds.coords:
                        df_slice['rep'] = pd.Timestamp(ds['rep'].values[idx])
                elif dim == 'date':
                    df_slice['date'] = pd.Timestamp(ds[dim].values[idx])

                # Add burst metadata from attrs
                for attr_name in attr_order:
                    if attr_name in ds.attrs:
                        value = ds.attrs[attr_name]
                        if attr_name == 'startTime':
                            value = pd.Timestamp(value)
                        df_slice[attr_name] = value

                frames.append(df_slice)

        if not frames:
            return pd.DataFrame()
        df = pd.concat(frames, ignore_index=True)

        # Create Point geometry in data's native CRS
        df['geometry'] = gpd.points_from_xy(df['x'], df['y'])
        df = gpd.GeoDataFrame(df, crs=native_crs)

        # Reorder columns: burst metadata, date/pair info, coordinates, data, geometry
        if dim == 'pair':
            time_cols = ['ref', 'rep']
        else:
            time_cols = ['date']
        meta_cols = [c for c in attr_order if c in df.columns]
        time_cols = [c for c in time_cols if c in df.columns]
        data_cols = ['y', 'x'] + spatial_vars
        ordered = meta_cols + time_cols + data_cols + ['geometry']
        df = df[[c for c in ordered if c in df.columns]]

        if 'fullBurstID' in df.columns and 'burst' in df.columns:
            df = df.sort_values(by=['fullBurstID', 'burst']).set_index(['fullBurstID', 'burst'])
        if debug:
            print(f'DEBUG: to_dataframe(): {len(self)} burst(s), {len(df):,} row(s)'
                  f'   {time.monotonic() - t0:.1f}s', flush=True)

        if crs is not None and crs != native_crs:
            df = df.to_crs(crs)
        return df

    @property
    def spacing(self) -> tuple[float, float]:
        """Return the (y, x) grid spacing."""
        sample = next(iter(self.values()))
        return sample.y.diff('y').item(0), sample.x.diff('x').item(0)
    
    def downsample(self, new_spacing: tuple[float, float] | float | int, debug: bool = False):
        """
        Update the Batch data onto a grid with the given (y, x) spacing.
        Like to coarsening but with cell size in meters instead of pixels:
        intfs.downsample(60)
        intfs.coarsen({'y':2, 'x':2}, boundary='trim').mean()

        If the requested spacing rounds to one pixel per axis -- the data is
        already at, or coarser than, it -- returns the input unchanged. A burst
        with fewer pixels than one cell along y or x has no full cell and is
        left out of the result, as sel() leaves out a burst it emptied.

        A variable along y or x alone (the `northing` and `easting` of
        stack.transform()) takes the mean of the same windows along its axis.
        """
        if isinstance(new_spacing, (int, float)):
            new_spacing = (new_spacing, new_spacing)
        dy, dx = self.spacing
        # the ratio of two sizes: the step of a descending axis is negative, here and in another batch's spacing
        yscale, xscale = max(1, int(np.round(abs(new_spacing[0]/dy)))), max(1, int(np.round(abs(new_spacing[1]/dx))))
        # If both scale factors are 1, no downsampling needed - return as is
        if yscale == 1 and xscale == 1:
            return self
        packed = sorted({str(v) for ds in self.values() for v, a in BatchCore._grids_of(ds).items() if a.dtype.kind == 'V'})
        if packed:
            raise TypeError(f"ERROR: downsample(): {', '.join(packed)} has no mean: use drop_vars({packed}).")
        if debug:
            print (f'DEBUG: cell size in meters: y={dy:.1f}, x={dx:.1f} -> y={new_spacing[0]:.1f}, x={new_spacing[1]:.1f}')

        # Coarsen the (y, x) planes only. .mean() over the whole Dataset would
        # also hit the 1D radar metadata -- and 'burst' is a STRING, so it dies
        # with "could not convert string to float". The metadata is re-attached
        # unchanged afterwards: downsampling a grid says nothing about the
        # wavelength that grid was measured at.
        meta_keys = {}
        spatial = {}
        lines = {}   # the variables along one of the grid's axes: they are on the grid, not metadata
        for key, ds in self.items():
            if isinstance(ds, xr.DataArray):
                # a DataArray is its own grid and carries no metadata
                meta_keys[key] = None
                spatial[key] = ds
                continue
            m = [v for v in ds.data_vars
                 if not (ds[v].ndim >= 2 and tuple(ds[v].dims[-2:]) == ('y', 'x'))]
            lines[key] = [v for v in m if ds[v].dims in (('y',), ('x',))]
            meta = [v for v in m if v not in lines[key]]
            meta_keys[key] = ds[meta] if meta else None
            # the axes stay when no (y, x) plane is there to bring them
            spatial[key] = ds[[v for v in ds.data_vars if v not in m]].assign_coords(y=ds['y'], x=ds['x'])
        # coarsen() leaves out a burst smaller than one cell; when every burst is, there is nothing to return
        if all(ds.sizes['y'] < yscale or ds.sizes['x'] < xscale for ds in self.values()):
            raise ValueError(f'ERROR: downsample({new_spacing[0]:g}, {new_spacing[1]:g}): every burst is smaller than one '
                             f'cell of {yscale} x {xscale} pixels. Use a smaller spacing.')
        from .BatchWrap import BatchWrap

        def mean64(a, axis, **kwargs):
            # the window mean with a float64 (complex128) accumulator, back in the input's dtype
            acc = np.complex128 if a.dtype.kind == 'c' else np.float64
            return np.nanmean(a, axis=axis, dtype=acc).astype(a.dtype) if a.dtype.kind in 'fc' else np.mean(a, axis=axis, dtype=acc)
        coarse = self._like(spatial).coarsen({'y': yscale, 'x': xscale}, boundary='trim')
        # wrapped phase keeps its circular mean (BatchWrap._agg)
        result = coarse.mean() if isinstance(self, BatchWrap) else coarse._agg('reduce', func=mean64)
        for key in list(result.keys()):
            md = meta_keys.get(key)
            if md is not None and len(md.data_vars):
                attrs = result[key].attrs
                result[key] = result[key].assign(
                    {v: md[v] for v in md.data_vars})
                result[key].attrs = attrs
            for v in lines.get(key, ()):
                line = self[key][v]
                dim, = line.dims
                scale = {'y': yscale, 'x': xscale}[dim]
                # the windows of the planes: from the coarse grid's first whole cell, the incomplete one trimmed
                start = utils_xarray.coarsen_start(line, dim, scale)
                line = line.isel({dim: slice(start, None)}).coarsen({dim: scale}, boundary='trim').reduce(mean64)
                result[key] = result[key].assign({v: line.variable})

        # THE OUTPUT CHUNKS ARE coarsen()'s: each burst's own input chunks scaled by the window, whole windows. They
        # used to be rechunked here to a budget, and a size no chunk divides evenly (a prime) fell to 64-px chunks,
        # many times more of them than the input had
        return result

    def save(self, store: str, storage_options: dict[str, str] | None = None,
                caption: str | None = 'Saving...', debug=False):
        return utils_io.save(self, store=store, storage_options=storage_options, caption=caption, debug=debug)

    def open(self, store: str, storage_options: dict[str, str] | None = None, n_jobs: int = -1, debug=False):
        data = utils_io.open(store=store, storage_options=storage_options, n_jobs=n_jobs, debug=debug)
        if not isinstance(data, dict):
            raise ValueError(f'ERROR: open() returns multiple datasets, you need to use Stack class to open them.')
        return data
    
    def snapshot(self, store: str | None = None, storage_options: dict[str, str] | None = None,
                caption: str | None = 'Snapshotting...',
                debug=False, overwrite: bool = True, **kwargs):
        # Only save if this batch has data; otherwise just open existing store. overwrite=False keeps a complete store.
        if len(self) > 0 and utils_io.write_wanted(store, storage_options, overwrite):
            utils_io._save(self, store=store, storage_options=storage_options, caption=caption,
                           debug=debug, compressors=utils_io._SNAPSHOT_COMPRESSOR)
        return utils_io.open(store=store, storage_options=storage_options,
                            n_jobs=-1, debug=debug)

    def to_dataset(self, polarization=None, chunks='auto', compute: bool = False, debug: bool = False):
        """
        Merge multiple burst DataArrays into a single unified grid.

        This function efficiently combines bursts using dask operations for lazy
        evaluation. For each output chunk, it selects the minimal set of input
        bursts needed and lays them in ACQUISITION ORDER (_acquisition_order(),
        by each burst's startTime): where bursts overlap, the MOST RECENT burst's
        valid value wins; a burst's nodata never hides an earlier burst's valid
        value; pixels no burst covers hold the nodata value.

        THE STACK DIMENSION (date or pair) IS COMBINED BY POSITION: the n-th
        slice of every burst goes into the n-th slice of the output, and the
        output keeps the labels of the earliest burst (its dates or pairs, ref
        and rep). Bursts of different paths, whose labels differ, are combined
        so too. The bursts must have equal counts of slices.

        THE NODATA VALUE IS SET BY THE DTYPE: NaN for float and complex grids,
        -1 for signed integers (fit1d_network level and conncomp), 0 for unsigned
        integers (unwrap2d conncomp) and False for bool; every grid keeps its
        own dtype. Integer or bool grids, of one burst or many, print one
        WARNING naming them: replace the nodata value or convert the dtype
        first where that value is wrong. plot(), to_geojson() and to_vtk()
        skip the same nodata.

        For best results with overlapping bursts, call .dissolve() first to average
        values in overlap regions, then call .to_dataset() to merge into a single grid.

        Parameters
        ----------
        polarization : str, optional
            Specific (y, x) variable to merge. If None, merges every (y, x) variable.
        chunks : str, int, or tuple, optional
            Spatial chunk size for processing. Options:
            - 'auto' (default): the output blocks follow the input blocks: a boundary where every burst has a block
              boundary, joined up to the dask chunk size, all the dates of a stack chunk counted; where the bursts disagree,
              blocks of at most max(the chunk size, twice the largest input block) per side, split at a burst's block boundary
            - int: use same chunk size for both y and x dimensions
            - tuple (y_chunk, x_chunk): explicit chunk sizes for each dimension
            Note: Only 2D spatial chunks are supported. The stack dimension
            (date/pair) keeps the first burst's chunks.
        compute : bool, optional
            Whether to compute the result immediately. Default is False (lazy).
        debug : bool, optional
            Print debugging/profiling information. Default is False.

        Returns
        -------
        xr.Dataset
            Merged data on a unified grid: ALWAYS a Dataset, for one burst
            or many and for a Batch of Datasets or of DataArrays, holding the
            (y, x) variables only -- every one, or the one `polarization` names.
            A burst's other variables have no place on a merged grid. Every
            grid keeps its dtype, for one burst or many.

        Raises
        ------
        ValueError
            Nothing to merge: the batch has no bursts, or every burst is empty
            (e.g. after a spatial sel()). Empty bursts next to others are skipped.
            Or the bursts have different counts of dates or pairs.

        Examples
        --------
        >>> # Merge bursts into single grid (the most recent burst wins overlaps)
        >>> merged = batch.to_dataset()
        >>> vv = batch.to_dataset(polarization='VV')['VV']
        >>>
        >>> # With explicit chunk size for memory-constrained environments
        >>> merged = batch.to_dataset(chunks=1024)
        >>>
        >>> # With different y/x chunk sizes
        >>> merged = batch.to_dataset(chunks=(512, 2048))
        >>>
        >>> # For smooth overlaps, dissolve first then merge
        >>> merged = batch.dissolve().to_dataset()
        >>>
        >>> # Debug mode to see chunk sizes and burst distribution
        >>> merged = batch.to_dataset(debug=True)
        """
        import xarray as xr
        import numpy as np
        import dask
        import dask.array as da
        from insardev_toolkit import datagrid

        # NOTHING TO MERGE RAISES: a None result is no input to any next step
        if not len(self):
            raise ValueError('ERROR: to_dataset(): the batch has no bursts. Nothing to merge.')

        sample = next(iter(self.values()))
        # A BATCH OF DATAARRAYS merges as it is: each burst's grid is the DataArray
        # itself, named as the DataArray in the Dataset returned, as for any batch
        if isinstance(sample, xr.DataArray) and sample.name is None:
            raise TypeError("ERROR: to_dataset() needs a named DataArray batch. Name it: x.rename('name').")
        # THE (y, x) VARIABLES ONLY, the same for one burst or many: a burst's metadata
        # (BPR, radar_wavelength, burst strings) has no place on a merged grid
        grids = list(BatchCore._grids_of(sample))
        if not grids:
            names = ', '.join(str(v) for v in BatchCore._vars_of(sample))
            raise TypeError(f'ERROR: to_dataset(): the batch has no (y, x) grid ({names}).')
        if polarization is None:
            polarizations = grids
        elif polarization in grids:
            polarizations = [polarization]
        else:
            raise KeyError(f"ERROR: to_dataset(): no (y, x) variable '{polarization}'; the batch has "
                           f"{', '.join(str(v) for v in grids)}.")
        # every burst empty (e.g. after a spatial sel()) RAISES too; an empty burst next
        # to others is skipped below
        if not any(v.sizes.get('y', 0) and v.sizes.get('x', 0) for v in self.values()):
            raise ValueError(f"ERROR: to_dataset(): {'the burst is' if len(self) == 1 else 'every burst is'} "
                             f"empty (0 pixels), e.g. after a spatial sel(). Nothing to merge.")

        if len(self) == 1:
            if debug:
                print(f"=== to_dataset() debug ===")
                print(f"Single burst - returning directly (no merge needed)")
                print(f"Burst key: {next(iter(self.keys()))}")
                # Get spatial vars
                for var, da in list(BatchCore._grids_of(sample).items())[:3]:  # Show first 3 spatial vars
                    print(f"  {var}: shape={da.shape}, dtype={da.dtype}")
            if isinstance(sample, xr.DataArray):
                # the Dataset of the one grid, named as the DataArray
                sample = xr.Dataset({sample.name: sample})
            else:
                sample = sample[polarizations]
            # the nodata by dtype holds for one burst too: the exports skip it (_skip_nodata)
            _warn_int_nodata('to_dataset', {v: sample[v].dtype for v in sample.data_vars})
            if compute:
                from .utils_dask import progress_persisted
                progress_persisted(sample := sample.persist(), desc=f'Compute Dataset'.ljust(25))
                return sample
            return sample

        # Build data dictionary: {pol: [burst0_data, burst1_data, ...]}, THE EARLIEST BURST
        # FIRST: laid in this order, the most recent burst wins the overlaps
        burst_keys = BatchCore._acquisition_order(self)
        datas_by_pol = {pol: [self[k] if isinstance(self[k], xr.DataArray) and self[k].name == pol
                              else self[k][pol] for k in burst_keys] for pol in polarizations}

        # Get grid info from first polarization (all pols have same grid)
        first_pol = polarizations[0]
        first_datas = datas_by_pol[first_pol]

        # Filter out empty bursts (e.g., after spatial .sel() subsetting)
        # (not all of them: that raised above)
        nonempty_indices = [i for i, ds in enumerate(first_datas) if ds.y.size > 0 and ds.x.size > 0]
        if len(nonempty_indices) < len(first_datas):
            burst_keys = [burst_keys[i] for i in nonempty_indices]
            for pol in polarizations:
                datas_by_pol[pol] = [datas_by_pol[pol][i] for i in nonempty_indices]
            first_datas = datas_by_pol[first_pol]

        # Handle stack dimension - preserve original coordinate values. EACH VARIABLE ITS
        # OWN: a Stack's grids differ -- VV (date, y, x), ele (y, x) -- and the first
        # one's stack dimension indexed a 2-D grid as 3-D; a 2-D grid is one 'fake' slice
        # (read as its own 2-D blocks below: no expand_dims layer on the input)
        stack_of = {}
        for pol in polarizations:
            pdims = datas_by_pol[pol][0].dims
            if datas_by_pol[pol][0].dtype.kind == 'V' and len({str(d.attrs.get('dates')) for d in datas_by_pol[pol]}) > 1:
                # the bytes of a pixel are read on the dates of their own stack: one grid cannot hold two stacks'
                raise ValueError(f'ERROR: to_dataset(): {pol} is on different dates in the bursts: use drop_vars({pol!r}).')
            if len(pdims) > 2:
                stack_of[pol] = (pdims[0], datas_by_pol[pol][0][pdims[0]].values)
                # combined by position: a burst with fewer or more slices has no place for them
                by_count = {}
                for k, d in zip(burst_keys, datas_by_pol[pol]):
                    by_count.setdefault(d.sizes[pdims[0]], []).append(str(k))
                if len(by_count) > 1:
                    counts = '; '.join(f"{n} in {', '.join(ks) if len(ks) <= 3 else f'{len(ks)} bursts'}"
                                       for n, ks in by_count.items())
                    raise ValueError(f'ERROR: to_dataset(): {pol} has different {pdims[0]} counts: {counts}.')
            else:
                stack_of[pol] = ('fake', [0])
        stackvar, stackval = stack_of[first_pol]

        n_stack = len(stackval)

        # THE PLAN OF THE OUTPUT GRID (utils_xarray.mosaic_plan): the signed spacing of the first burst,
        # the union axes, the output blocks and the bursts of each block, from the coordinates and the input blocks
        dy = float(first_datas[0].y.diff('y').values[0])  # Signed spacing
        dx = float(first_datas[0].x.diff('x').values[0])
        # each burst's merged grids' (y, x) input blocks: the 'auto' output blocks follow them
        yx_chunks = [[tuple((datas_by_pol[pol][i].chunks or tuple((s,) for s in datas_by_pol[pol][i].shape))[-2:])
                      for pol in polarizations] for i in range(len(first_datas))]
        # an output block holds all the dates of a stack chunk: the bytes of one pixel of the largest grid (at least one
        # complex128 value, the budget of the blocks of one date)
        pixel_bytes = max([16] + [(max(d.chunks[0]) if d.chunks else d.shape[0]) * d.dtype.itemsize
                                  for d in (datas_by_pol[pol][0] for pol in polarizations) if d.ndim > 2])
        plan = utils_xarray.mosaic_plan([d.y.values for d in first_datas], [d.x.values for d in first_datas],
                                        dy, dx, chunks, yx_chunks=yx_chunks, pixel_bytes=pixel_bytes)
        ys, xs = plan['ys'], plan['xs']
        y_sizes, x_sizes = plan['y_sizes'], plan['x_sizes']
        n_y_chunks, n_x_chunks = plan['n_y_chunks'], plan['n_x_chunks']
        burst_info = plan['burst_info']
        chunk_index = plan['chunk_index']

        fill_dtype = first_datas[0].dtype

        # Debug output
        if debug:
            print(f"=== to_dataset() debug ===")
            print(f"Number of bursts: {len(first_datas)}")
            print(f"Output grid: y={ys.size}, x={xs.size} (total {ys.size * xs.size:,} pixels)")
            print(f"Largest block: y={max(y_sizes)}, x={max(x_sizes)} ({max(y_sizes) * max(x_sizes):,} pixels)")
            print(f"Number of chunks: {n_y_chunks} y × {n_x_chunks} x = {n_y_chunks * n_x_chunks} total")
            print(f"Stack dimension: {stackvar}={n_stack} slices")
            print(f"Data type: {fill_dtype} ({np.dtype(fill_dtype).itemsize} bytes/pixel)")

            # Memory estimate per chunk
            chunk_mem_mb = max(y_sizes) * max(x_sizes) * np.dtype(fill_dtype).itemsize / 1024 / 1024
            print(f"Memory per chunk: ~{chunk_mem_mb:.1f} MB")

            # Burst distribution across chunks
            bursts_per_chunk = [len(chunk_index.get((yi, xi), []))
                               for yi in range(n_y_chunks) for xi in range(n_x_chunks)]
            if bursts_per_chunk:
                # Show distribution histogram
                from collections import Counter
                dist = Counter(bursts_per_chunk)
                dist_str = ", ".join(f"{k} bursts: {v}" for k, v in sorted(dist.items()))
                print(f"Chunk distribution: {dist_str}")

            # Burst extents
            print(f"Burst extents:")
            for idx, info in enumerate(burst_info):
                by = info['y_coords']
                bx = info['x_coords']
                print(f"  [{idx}] y=[{by.min():.1f}, {by.max():.1f}] "
                      f"x=[{bx.min():.1f}, {bx.max():.1f}] ({len(by)}×{len(bx)} pixels)")

        # Build result for each polarization: ONE TASK PER OUTPUT BLOCK, and one per input-block piece it
        # cuts (the dates of its stack chunk in one task); a whole input block is read as itself. The merge
        # functions are module level
        # (_tile_for_dask, _merge_stack_for_dask). THE STACK CHUNKS ARE THE INPUT'S:
        # a block of the output holds the dates of one input stack chunk, looped inside its task.
        from dask.base import tokenize
        from dask._task_spec import Task, TaskRef
        from dask.highlevelgraph import HighLevelGraph

        results = {}
        # AN INTEGER OR BOOLEAN GRID KEEPS ITS DTYPE: no NaN, so its nodata value
        # is set by the dtype (_nodata_of: -1 signed, 0 unsigned, False bool), transparent
        # in overlaps and filling the pixels no burst covers -- ONE WARNING names them all
        nodata_of = {pol: _nodata_of(datas_by_pol[pol][0].dtype) for pol in polarizations}
        _warn_int_nodata('to_dataset', {pol: datas_by_pol[pol][0].dtype for pol in polarizations})
        for pol in polarizations:
            datas = datas_by_pol[pol]
            # this variable's own stack dimension and dtype (a Stack's grids differ)
            stackvar, stackval = stack_of[pol]
            n_stack = len(stackval)
            fill_dtype = np.dtype(datas[0].dtype)
            nodata = nodata_of[pol]

            # each burst's grid as it is: dask (numpy as one block), 3-D (stack, y, x) or 2-D
            arrays = [d.data if isinstance(d.data, da.Array) else da.from_array(d.data, chunks=d.data.shape)
                      for d in datas]
            edges = [[np.cumsum((0,) + tuple(c)).tolist() for c in a.chunks] for a in arrays]
            # the output's stack chunks: the first burst's (a 2-D grid is one 'fake' slice)
            stack_chunks = tuple(arrays[0].chunks[0]) if stackvar != 'fake' else (1,)
            s_edges = np.cumsum((0,) + stack_chunks).tolist()
            # the same merge of the same inputs on the same grid is the same keys
            token = tokenize(pol, stackvar, n_stack, stack_chunks, ys, xs, y_sizes, x_sizes, str(fill_dtype),
                             str(nodata),
                             [(a.name, a.chunks, info['y_coords'], info['x_coords'])
                              for a, info in zip(arrays, burst_info)])
            name = f'to_dataset-{token}'
            tname = f'to_dataset-tile-{token}'
            layer = {}

            yx_edges = [(e[-2], e[-1]) for e in edges]
            for yi in range(n_y_chunks):
                for xi in range(n_x_chunks):
                    out_shape, tiles = utils_xarray.mosaic_tiles(plan, yi, xi, yx_edges)
                    offsets = tuple((off_y, off_x) for *_, off_y, off_x in tiles)
                    for sb, (s0, s1) in enumerate(zip(s_edges[:-1], s_edges[1:])):
                        # per tile and stack chunk: the input block itself when the tile is the whole block, else one cut
                        args, index, picks = [], {}, [[None] * len(tiles) for _ in range(s1 - s0)]
                        for j, (burst_idx, iy, py0, py1, ix, px0, px1, _, _) in enumerate(tiles):
                            arr = arrays[burst_idx]
                            ey, ex = edges[burst_idx][-2], edges[burst_idx][-1]
                            whole = (py0, py1, px0, px1) == (0, ey[iy + 1] - ey[iy], 0, ex[ix + 1] - ex[ix])
                            for s_idx in range(s0, s1):
                                if arr.ndim == 3:
                                    es = edges[burst_idx][0]
                                    sc = int(np.searchsorted(es, s_idx, 'right')) - 1
                                    lo, hi = max(s0, es[sc]) - es[sc], min(s1, es[sc + 1]) - es[sc]
                                    src, full = (arr.name, sc, iy, ix), whole and lo == 0 and hi == es[sc + 1] - es[sc]
                                else:
                                    sc, lo, hi = None, None, None
                                    src, full = (arr.name, iy, ix), whole
                                if (j, sc) not in index:
                                    index[(j, sc)] = len(args)
                                    if full:
                                        args.append(TaskRef(src))
                                    else:
                                        key = (tname, sb, yi, xi, j, -1 if sc is None else sc)
                                        layer[key] = Task(key, _tile_for_dask, TaskRef(src), lo, hi, py0, py1, px0, px1)
                                        args.append(TaskRef(key))
                                picks[s_idx - s0][j] = (index[(j, sc)], None if sc is None else s_idx - es[sc] - lo)
                        key = (name, sb, yi, xi)
                        layer[key] = Task(key, _merge_stack_for_dask, offsets, tuple(tuple(p) for p in picks), out_shape,
                                          fill_dtype, nodata, s1 - s0, *args)

            graph = HighLevelGraph.from_collections(name, layer, dependencies=arrays)
            data = da.Array(graph, name, chunks=(stack_chunks, y_sizes, x_sizes), dtype=fill_dtype,
                            meta=np.empty((0, 0, 0), dtype=fill_dtype))

            result = xr.DataArray(data, coords={stackvar: stackval, 'y': ys, 'x': xs})\
                .rename(pol)\
                .assign_attrs(datas[0].attrs)
            # Preserve ref/rep coordinates along pair dimension
            if stackvar == 'pair':
                if 'ref' in datas[0].coords:
                    result = result.assign_coords(ref=(stackvar, datas[0].coords['ref'].values))
                if 'rep' in datas[0].coords:
                    result = result.assign_coords(rep=(stackvar, datas[0].coords['rep'].values))
            result = datagrid.spatial_ref(result, datas)
            # the 'coordinates' attribute spatial_ref() sets conflicts with xarray's zarr serialization of the non-dimension
            # coordinates (ref, rep, BPR): a result split back from this merge by from_dataset() (unwrap2d(union=True) of two or
            # more bursts) carried it, and its snapshot reopened them as data variables (TODATTR; as interferogram2 in
            # insardev_polsar drops it)
            result.attrs.pop('coordinates', None)
            if stackvar == 'fake':
                # a 2-D grid: no scalar 'fake' coordinate left on it
                result = result.isel({stackvar: 0}, drop=True)
            results[pol] = result

        # ALWAYS A DATASET, of the one polarization requested or of all of them
        #
        # BOTH KWARGS STATED, not left to the default. Every DataArray here
        # was built from the SAME `ys` and `xs` (each with its own stack
        # dimension) -- the grid is
        # read once from the first polarization, above -- and the names are
        # the polarizations, so nothing overlaps and nothing needs
        # reconciling. `compat='override'` says exactly that and skips the
        # comparison; it is also the default xarray is moving to, so the
        # result cannot change under us. `join='exact'` turns the shared
        # grid from an assumption into a check: if two polarizations ever
        # arrive on different axes this raises, where the default outer
        # join would quietly pad the union with NaN.
        output = xr.merge(list(results.values()),
                          compat='override', join='exact')

        if compute:
            from .utils_dask import progress_persisted
            progress_persisted(output := output.persist(), desc=f'Computing Dataset...'.ljust(25))
        return output

    @staticmethod
    def _gpkg_block(blocks, yv, xv, decimals):
        """One spatial block reduced to its FINITE pixels, where it lives.

        `blocks` are the block's OWN arrays -- nothing of the scene's graph
        travels with them -- so what comes back is the sparse points rather
        than the raster they came from.
        """
        return utils_export.gpkg_block(blocks, yv, xv, decimals)

    def to_geopackage(self, filename: str, crs: str | int | None = None,
                      decimals: int = 3, overwrite: bool = True,
                      debug: bool = False) -> None:
        """
        Write the batch to a GeoPackage, ONE LAYER PER BURST named for it.

        Every pixel holding a value becomes a point in its burst's layer,
        carrying the batch's variables as attributes. Pixels where every
        variable is NaN are not written -- a fit1d_network() model is mostly unsolved,
        and those rows would multiply the file by the coverage it does not
        have. A third dimension becomes COLUMNS, one per date (`YYYYMMDD`) or
        pair (`YYYYMMDD_YYYYMMDD`, its ref and rep dates), which
        is how a time series is carried in a vector table. A complex variable
        becomes `<name>_amp` and `<name>_phase` (degrees) -- the form the
        quantity is read in, and lossless, where `real`/`imag` are the fit's
        own basis and neither means anything alone.

        EACH VARIABLE'S OWN date or pair dimension becomes its labelled
        columns, so the order of the variables does not change them.

        MATERIALISED BLOCK BY BLOCK, NOT ALL AT ONCE. `compute()` persists the
        whole batch into cluster memory, which is right when the result is a
        raster the caller keeps; here the result is a FILE, and a scene of a
        few hundred million pixels never has to exist in memory. Each block is
        reduced to its finite points ON THE WORKER -- the same shape as
        `snapshot()`'s batched writes -- and only those points travel. The
        blocks of all bursts are one graph: a step they share (a fit or a
        trend of the whole burst) is computed once, and at most two blocks
        per worker thread are computed or wait for the write, so the cluster
        stays busy while the peak stays at that many sparse tables.

        THE BLOCKS ARE PASSED AS DELAYED BLOCKS, not as the dataset sliced
        inside the task: handing a dask-backed object to every task copies the
        whole scene's graph into every one of them, and the task would then
        have to compute inside a worker.

        THE WRITE IS SERIAL because a GeoPackage is a SQLite file with exactly
        one writer. Parallelism belongs on the extraction, which is where the
        work is; appending the tables is IO the cluster cannot help with.

        Parameters
        ----------
        filename : str
            Path to the output GeoPackage. Created if absent. The `.gpkg`
            extension is added when missing -- GDAL writes the file either
            way but warns that a nameless extension does not conform, and
            nothing else opens it by that name.
        crs : str | int | None, optional
            Reproject the points to this CRS. Default None keeps the batch's own.
        decimals : int, optional
            Round float attributes to this many decimals. Default 3 --
            millimetre precision for velocities in mm/yr and heights in
            metres, which is already below what the estimates resolve.
        overwrite : bool, optional
            Replace an existing file. Default True. When False the layers are
            added to whatever is already there.
        debug : bool, optional
            Print per-burst counts and timings.

        Returns
        -------
        None
            Nothing, so a notebook cell ending on this call stays silent
            instead of echoing the filename back.

        Examples
        --------
        >>> model.to_geopackage('model.gpkg')
        >>> model.to_geopackage('model')            # writes model.gpkg
        >>> model.to_geopackage('model_wgs84.gpkg', crs=4326)
        """
        import os
        import time
        import numpy as np
        import pandas as pd
        import geopandas as gpd
        import dask
        import dask.array as da
        from tqdm.auto import tqdm
        from .utils_dask import results_in_order

        if not self:
            raise ValueError('to_geopackage(): the batch is empty')
        if not filename.lower().endswith('.gpkg'):
            filename = filename + '.gpkg'
        native_crs = self.crs
        if native_crs is None:
            raise ValueError('to_geopackage(): the batch has no CRS. Check the '
                             'pipeline that produced it.')
        if overwrite and os.path.exists(filename):
            os.remove(filename)

        # the tasks of every block of every burst, and what the writer needs to name their columns
        tasks, layers = [], []
        for key, ds in self.items():
            names = [v for v in ds.data_vars
                     if ds[v].ndim >= 2 and ds[v].dims[-2:] == ('y', 'x')]
            if not names:
                continue
            # the labels of the date or pair dimension of EACH variable that has one
            labels_of = {}
            for name in names:
                dim, labels = utils_xarray.stack_labels(ds[name])
                if dim is not None:
                    labels_of[name] = labels

            yv = np.asarray(ds['y'].values)
            xv = np.asarray(ds['x'].values)
            # THE DATA'S OWN CHUNKING is the block grid: a chunk is a unit the
            # pipeline already sized for memory. A dimension that is not
            # chunked is one block.
            dl, grid = {}, None
            for name in names:
                arr = ds[name]
                d = arr.data
                if not hasattr(d, 'to_delayed'):
                    d = da.from_array(np.asarray(d), chunks=d.shape)
                # every dimension before (y, x) is one block, date, pair or any other: a task
                # receives all its layers, so each of its columns is written
                if arr.ndim > 2:
                    d = d.rechunk({axis: -1 for axis in range(arr.ndim - 2)})
                dl[name] = d.to_delayed()
                g = dl[name].shape[-2:]
                grid = g if grid is None else grid
                if g != grid:
                    raise ValueError(
                        f'to_geopackage(): {key!r} variable {name!r} is chunked '
                        f'{g} against {grid} for {names[0]!r}; rechunk the batch '
                        'so its variables share one block grid.')
            ychunks = ds[names[0]].chunks
            if ychunks is None:
                ysz, xsz = [len(yv)], [len(xv)]
            else:
                dims = ds[names[0]].dims
                ysz = list(ychunks[dims.index('y')])
                xsz = list(ychunks[dims.index('x')])
            yb = np.r_[0, np.cumsum(ysz)]
            xb = np.r_[0, np.cumsum(xsz)]
            for i in range(len(ysz)):
                for j in range(len(xsz)):
                    blocks = {n: (v[i, j] if v.ndim == 2 else v[0, i, j])
                              for n, v in dl.items()}
                    tasks.append(dask.delayed(BatchCore._gpkg_block)(
                        blocks, yv[yb[i]:yb[i + 1]], xv[xb[j]:xb[j + 1]],
                        decimals))
            layers.append((key, len(names), labels_of, len(ysz) * len(xsz)))

        written = 0
        pbar = tqdm(desc='GeoPackage...'.ljust(25), total=len(self))
        pbar.update(len(self) - len(layers))
        # one graph of all blocks, written in their order
        results = results_in_order(tasks)
        for key, nvars, labels_of, nblocks in layers:
            t0 = time.monotonic()
            mode, rows = ('w' if overwrite else 'a'), 0
            for _ in range(nblocks):
                out = next(results)
                if out is None:
                    continue
                cols = {}
                for c, v in out.items():
                    if c in ('y', 'x'):
                        continue
                    # the trailing #i is the date/pair index, named here
                    # where the labels of its own variable are known
                    base, _, idx = c.rpartition('#')
                    if base in labels_of:
                        suf = idx.split('_', 1)
                        lab = labels_of[base][int(suf[0])]
                        c = (f'{base}_{lab}' if nvars > 1 else lab)
                        if len(suf) > 1:
                            c = f'{c}_{suf[1]}'
                    cols[c] = v
                gdf = gpd.GeoDataFrame(
                    pd.DataFrame(cols),
                    geometry=gpd.points_from_xy(out['x'], out['y']),
                    crs=native_crs)
                if crs is not None:
                    gdf = gdf.to_crs(crs)
                # ONE WRITER AT A TIME: append as the blocks arrive, so the
                # file grows and the client never holds the whole layer
                gdf.to_file(filename, layer=str(key), driver='GPKG',
                            mode=mode)
                mode = 'a'
                rows += len(gdf)
                del gdf, cols, out
            written += rows
            if debug:
                print(f'DEBUG: {key}  {rows:,} points from {nblocks} block(s)'
                      f'   {time.monotonic() - t0:.1f}s', flush=True)
            pbar.update(1)
        pbar.close()
        if debug:
            print(f'DEBUG: {filename}: {len(self)} layer(s), {written:,} points',
                  flush=True)

    def to_geojson(self, filename: str = None, crs: str = None, decimals: int = 3) -> str:
        """
        Convert batch data to GeoJSON with pixel rectangles.

        Creates a GeoJSON FeatureCollection where each pixel is represented
        as a polygon rectangle. All data variables (VV, VH, etc.) are preserved
        as properties in each feature. Coordinates are rounded to 6 digits.

        A date or pair dimension becomes PROPERTIES, one per date (`YYYYMMDD`)
        or pair (`YYYYMMDD_YYYYMMDD`, its ref and rep dates), after the name of
        the variable when there are several, as in to_geopackage().

        A pixel with a NaN in ANY variable without dates or pairs is dropped
        (unlike to_geopackage(), which keeps a pixel where any variable holds a
        value), and so is a pixel without a value at any date or pair; a date
        or pair without a value at a kept pixel is null.

        Parameters
        ----------
        filename : str, optional
            Path to save the GeoJSON file. If None (default), returns the
            GeoJSON string.
        crs : str, optional
            Target CRS (e.g., 'EPSG:4326'). If None (default), uses the data's
            original CRS.
        decimals : int, optional
            Number of decimal places for rounding values. Default is 3.

        Returns
        -------
        str or None
            GeoJSON string if filename is None, otherwise None (saves to file).

        Examples
        --------
        Save to file in WGS84:

        >>> velocity.to_geojson('velocity.geojson', crs='EPSG:4326')

        Save in original CRS:

        >>> velocity.to_geojson('velocity.geojson')

        Read from file:

        >>> import geopandas as gpd
        >>> gdf = gpd.read_file('velocity.geojson')

        Or get as string:

        >>> geojson_str = velocity.to_geojson()

        Or create GeoDataFrame from string:

        >>> import geopandas as gpd
        >>> gdf = gpd.read_file(velocity.to_geojson(), driver='GeoJSON')

        Or parse to dict:

        >>> import json
        >>> geojson = json.loads(velocity.to_geojson())
        """
        import geopandas as gpd
        import shapely.geometry

        # Merge to single dataset; an integer grid's nodata is left out, as to_dataset() sets it
        ds = _skip_nodata(self.to_dataset())

        # Get spatial data variables (with y, x dims) - excludes converted attributes
        data_vars = [v for v in ds.data_vars
                    if 'y' in ds[v].dims and 'x' in ds[v].dims]

        # ONE COLUMN PER DATE OR PAIR, named as to_geopackage() names it: one row, and one feature, per pixel
        grids, stacked = {}, []
        for v in data_vars:
            dim, labels = utils_xarray.stack_labels(ds[v])
            if dim is None:
                grids[v] = ds[v].reset_coords(drop=True)
            for i, label in enumerate(labels):
                name = f'{v}_{label}' if len(data_vars) > 1 else label
                grids[name] = ds[v].isel({dim: i}).reset_coords(drop=True)
                stacked.append(name)

        # Convert to dataframe (one compute of all columns) and drop NaN rows
        df = xr.Dataset(grids).compute().to_dataframe()
        df = df.dropna(subset=[c for c in grids if c not in stacked])
        if stacked:
            df = df.dropna(subset=stacked, how='all')
        df = df.reset_index()

        if df.empty:
            return None

        # Get pixel spacing
        dy, dx = self.spacing

        rectangles = utils_export.pixel_rectangles(df['x'].values, df['y'].values, abs(dx)/2, abs(dy)/2,
                                                   dtype=df[['y', 'x']].values.dtype)

        # Build GeoDataFrame with rectangles
        gdf = gpd.GeoDataFrame(
            df[['y', 'x'] + list(grids)],
            geometry=[shapely.geometry.Polygon(r) for r in rectangles],
            crs=self.crs
        )

        # Drop projected x, y columns and ensure column names are plain strings
        gdf = gdf.drop(columns=['x', 'y'])
        gdf.columns = [str(c) for c in gdf.columns]

        # Reproject if CRS specified, round values to 3 digits and coordinates to 6 digits
        if crs is not None:
            gdf = gdf.to_crs(crs)
        for col in gdf.columns.drop('geometry'):
            gdf[col] = utils_export.rounded(gdf[col], decimals)
        gdf.geometry = utils_export.snap_geometry(gdf.geometry)

        # Add CRS for GIS software compatibility
        crs_urn = gdf.crs.to_string().replace(':', '::')
        crs_str = f'"crs": {{"type": "name", "properties": {{"name": "urn:ogc:def:crs:{crs_urn}"}}}}, '
        geojson = gdf.to_json(drop_id=True).replace('"type": "FeatureCollection", ', '"type": "FeatureCollection", ' + crs_str)

        if filename is not None:
            with open(filename, 'w') as f:
                f.write(geojson)
            return
        return geojson

    def to_vtk(self, path: str, transform: 'BatchCore | Stack | None' = None,
               overlay: "xr.DataArray | None" = None, mask: bool = True):
        """Export to VTK.

        Merges bursts using to_dataset() and exports one VTK file per data variable
        (e.g., VV.vtk). Within each file, pairs become separate VTK arrays named
        by date (e.g., 20190708_20190702).

        Parameters
        ----------
        path : str
            Output directory/filename for VTK files.
        transform : BatchCore, Stack, or None, optional
            Optional transform Batch providing topography (``ele`` or ``z``),
            or a Stack (will call .transform() internally).
        overlay : xarray.DataArray | None, optional
            Optional overlay (e.g., imagery). If it lacks a ``band`` dim, one is added.
        mask : bool, optional
            If True, mask topography by valid data pixels.

        Notes
        -----
        The topography is the NEAREST pixel of the transform's ``ele``: a given or the default transform is decimated to the
        data grid by nearest index; with ``data=None`` and an ``overlay``, each overlay node takes the nearest pixel of each
        burst (the first burst with a value gives it; overlapping bursts share the DEM). With an overlay on the data, the
        topography of the data grid is interpolated linearly to the overlay grid, and takes the nearest pixel where the linear
        stencil reaches a gap. For more precision downsample the transform's ``ele`` to the grid of the data or of the overlay.

        With an overlay the data are interpolated linearly to its nodes: a wrapped phase by its phasor, so no value between
        two pixels crosses the wrap, and an integer or boolean grid by the nearest pixel.

        Examples
        --------
        >>> velocity.to_vtk('velocity', transform=stack)
        >>> velocity.to_vtk('velocity', transform=stack.transform())
        >>> velocity.to_vtk('velocity', transform=stack, overlay=gmap)
        """
        import os
        import numpy as np
        from tqdm.auto import tqdm
        from vtk import vtkStructuredGridWriter, VTK_BINARY
        from .utils_vtk import as_vtk
        from .Batch import Batch
        from .BatchWrap import BatchWrap
        from .Stack import Stack

        # If Stack passed, get transform from it
        if isinstance(transform, Stack):
            transform = transform.transform()

        # Handle overlay-only case (export just overlay on topography)
        if not self and overlay is not None and transform is not None:
            tfm = transform if isinstance(transform, BatchCore) else Batch(transform)
            bursts = [ds['ele'] for ds in tfm.values() if 'ele' in ds]
            if not bursts:
                raise ValueError("transform must contain 'ele' variable")

            ov = overlay
            if 'band' not in ov.dims:
                ov = ov.expand_dims('band')
            # the elevation at the overlay nodes: each burst's nearest pixel, burst by burst (the first burst with a value gives it)
            z = utils_xarray.overlay_height(ov.y.values, ov.x.values, bursts)
            topo_da = xr.DataArray(z, coords={'y': ov.y.values, 'x': ov.x.values}, dims=('y', 'x'), name='ele')

            if mask:
                topo_da = topo_da.where(np.isfinite(ov.isel(band=0)))

            layers = [topo_da.rename('z'), ov.rename('colors')]
            ds_out = xr.merge(layers, compat='override', join='left')
            vtk_grid = as_vtk(ds_out)

            if path.endswith('.vtk'):
                filename = path
            else:
                filename = f'{path}.vtk'
            os.makedirs(os.path.dirname(filename) or '.', exist_ok=True)

            writer = vtkStructuredGridWriter()
            writer.SetFileName(filename)
            writer.SetInputData(vtk_grid)
            writer.SetFileType(VTK_BINARY)
            writer.Write()
            return

        if not self:
            return

        tfm = transform if transform is None or isinstance(transform, BatchCore) else Batch(transform)

        def _format_pair(da, idx):
            if 'ref' in da.coords and 'rep' in da.coords:
                ref_val = da.coords['ref'].values[idx]
                rep_val = da.coords['rep'].values[idx]
                return f"{utils_xarray.format_date(ref_val)}_{utils_xarray.format_date(rep_val)}"
            return str(idx)

        os.makedirs(path, exist_ok=True)

        # Merge bursts into unified dataset(s) per variable.
        # Compute eagerly — VTK export needs all data in memory anyway,
        # and computing here avoids dask graph issues (stale rechunk keys
        # when downsample/coarsen layers are combined with to_dataset mosaic).
        # the (y, x) variables only, a Dataset for one burst or many (to_dataset())
        merged = self.to_dataset(compute=True)
        # the integer and boolean grids, float below with their nodata as NaN
        discrete = {v for v in merged.data_vars if merged[v].dtype.kind in 'biu'}
        merged = _skip_nodata(merged)

        # Get transform elevation merged via to_dataset()
        topo_merged = None
        if tfm is not None:
            # Decimate each burst's transform to match corresponding input burst
            decimated = {}
            for k in self.keys():
                if k not in tfm:
                    continue
                tfm_ds = tfm[k][['ele']]
                tgt_ds = self[k]
                y_idx = utils_xarray.nearest_indices(tfm_ds.y.values, tgt_ds.y.values)
                x_idx = utils_xarray.nearest_indices(tfm_ds.x.values, tgt_ds.x.values)
                selected = tfm_ds.isel(y=y_idx, x=x_idx)
                selected = selected.assign_coords(y=tgt_ds.y, x=tgt_ds.x)
                decimated[k] = selected
            # a transform without any of the bursts RAISES: it gave no topography, silently
            if not decimated:
                raise ValueError(f"ERROR: to_vtk(): the transform has none of the bursts "
                                 f"({', '.join(list(self.keys())[:3])}). Pass their transform.")
            topo_merged = Batch(decimated).to_dataset(compute=True)

        data_vars = list(merged.data_vars)

        with tqdm(total=len(data_vars), desc='Exporting VTK') as pbar:
            for data_var in data_vars:
                da = merged[data_var]

                # ONE LAYER PER SLICE of the stack dimension, named by what it is: a pair by its two dates, a date by itself
                # (as_vtk() takes (y, x) or (band, y, x), not a whole date dimension)
                stackdim = 'pair' if 'pair' in da.dims else 'date' if 'date' in da.dims else None
                if stackdim is not None:
                    export_items = []
                    for i in range(da.sizes[stackdim]):
                        da_slice = da.isel({stackdim: i})
                        if stackdim in da_slice.dims:
                            da_slice = da_slice.squeeze(stackdim, drop=True)
                        label = _format_pair(da, i) if stackdim == 'pair' else utils_xarray.format_date(da['date'].values[i])
                        export_items.append((label, da_slice))
                else:
                    export_items = [(None, da)]

                if not export_items:
                    pbar.update(1)
                    continue

                ref_da = export_items[0][1]
                layers = []

                ov = utils_xarray.overlay_crop(overlay, ref_da) if overlay is not None else None

                target_y = ov.y if ov is not None else ref_da.y
                target_x = ov.x if ov is not None else ref_da.x

                if topo_merged is not None:
                    topo_da = topo_merged['ele'] if 'ele' in topo_merged else None
                    if topo_da is not None:
                        if ov is None:
                            # the merged topography is on the data grid already: each node takes its own pixel, since a
                            # linear interpolation at a node next to a gap takes the gap's NaN with a zero weight; the
                            # node is matched within a quarter step, as grids merged from other bursts can start at
                            # another origin and their coordinates differ by float rounding
                            steps = [float(np.abs(np.diff(topo_da[d].values)).min()) for d in ('y', 'x') if topo_da[d].size > 1]
                            topo_da = topo_da.reindex(y=target_y, x=target_x, method='nearest',
                                                      tolerance=0.25 * min(steps) if steps else 0.0)
                        else:
                            # the overlay grid: linear, and the nearest pixel where the linear stencil reaches a gap
                            topo_lin = topo_da.interp(y=target_y, x=target_x, method='linear')
                            topo_near = topo_da.interp(y=target_y, x=target_x, method='nearest')
                            topo_da = topo_lin.where(np.isfinite(topo_lin), topo_near)
                        if mask:
                            ref_for_mask = ref_da.interp(y=target_y, x=target_x, method='nearest') if ov is not None else ref_da
                            topo_da = topo_da.where(np.isfinite(ref_for_mask))
                        layers.append(topo_da.rename('z'))

                if ov is not None:
                    layers.append(ov.rename('colors'))

                for pair_label, da_item in export_items:
                    var_name = pair_label if pair_label is not None else data_var
                    if ov is not None:
                        da_item = utils_xarray.overlay_values(da_item, target_y, target_x, wrap=isinstance(self, BatchWrap),
                                                              discrete=data_var in discrete)
                    layers.append(da_item.rename(var_name))

                ds_out = xr.merge(layers, compat='override', join='left')
                vtk_grid = as_vtk(ds_out)

                filename = os.path.join(path, f"{data_var}.vtk")

                writer = vtkStructuredGridWriter()
                writer.SetFileName(filename)
                writer.SetInputData(vtk_grid)
                writer.SetFileType(VTK_BINARY)
                writer.Write()

                pbar.update(1)

    def to_vtm(self, path: str, transform: 'BatchCore | Stack | None' = None,
               overlay: "xr.DataArray | None" = None, mask: bool = True):
        """Export to a seamless multiblock VTK tree for data larger than memory.

        Writes, per variable, ``<path>/<var>.vtm`` (the index: one block per burst, one dataset per dask block) and
        ``<path>/<var>/<burst>_<ci>_<cj>.vts``, one structured-grid piece per dask block, written inside the task of its block.
        Each piece has the shared one-pixel edge of its neighbours and the to_dataset() value of every pixel (the most recent
        burst wins). z is the transform's ``ele`` by nearest pixel, as in ``to_vtk()``. ``to_vtk()`` stays the in-memory export.

        Parameters
        ----------
        path : str
            Output directory of the VTK tree.
        transform : BatchCore, Stack, or None, optional
            Topography (``ele``), or a Stack (its ``transform()``). Without it, z is zero.
        overlay : None
            Not built: raises. Use ``to_vtk()`` for an overlay.
        mask : bool, optional
            If True, z is NaN where the first pair has no data.

        Examples
        --------
        >>> velocity.to_vtm('velocity', transform=stack)
        """
        from .utils_vtk import write_vtm
        from .Batch import Batch
        from .Stack import Stack

        if overlay is not None:
            raise ValueError("ERROR: to_vtm(): an overlay is not built; use to_vtk() for an overlay")
        if isinstance(transform, Stack):
            transform = transform.transform()
        if not self:
            return
        tfm = transform if transform is None or isinstance(transform, BatchCore) else Batch(transform)
        write_vtm(self, path, transform=tfm, mask=mask)

    def to_vtks(self, path: str, transform: 'BatchCore | Stack | None' = None,
                overlay: "xr.DataArray | None" = None, mask: bool = True):
        """Export to VTK per-burst (separate file per burst).

        A grid with a stack dimension writes one file per slice: ``<burst>_<refYYYYMMDD>_<repYYYYMMDD>.vtk`` per pair,
        ``<burst>_<YYYYMMDD>.vtk`` per date; a grid without one writes ``<burst>.vtk``.

        Parameters
        ----------
        path : str
            Output directory for VTK files.
        transform : BatchCore, Stack, or None, optional
            Optional transform Batch providing topography (`ele`),
            or a Stack (will call .transform() internally).
        overlay : xarray.DataArray | None, optional
            Optional overlay (e.g., imagery). If it lacks a ``band`` dim, one is added.
        mask : bool, optional
            If True, mask topography by valid data pixels.

        Examples
        --------
        >>> velocity.to_vtks('vtk', transform=stack)
        >>> velocity.to_vtks('vtk', transform=stack.transform())
        """
        import os
        import numpy as np
        from tqdm.auto import tqdm
        from vtk import vtkStructuredGridWriter, VTK_BINARY
        from .utils_vtk import as_vtk
        from .Batch import Batch
        from .Stack import Stack

        # If Stack passed, get transform from it
        if isinstance(transform, Stack):
            transform = transform.transform()

        tfm = transform if transform is None or isinstance(transform, BatchCore) else Batch(transform)

        if not self:
            return

        def _interp_to_grid(source: xr.DataArray, target_da: xr.DataArray) -> xr.DataArray:
            if {'y', 'x'}.issubset(source.dims):
                return source.interp(y=target_da.y, x=target_da.x, method='linear')
            if {'lat', 'lon'}.issubset(source.dims):
                if {'lat', 'lon'}.issubset(target_da.coords):
                    return source.interp(lat=target_da.lat, lon=target_da.lon, method='linear')
                return source.rename({'lat': 'y', 'lon': 'x'}).interp(y=target_da.y, x=target_da.x, method='linear')
            return source

        def _format_pair(ds, idx):
            # a pair is named by its own two dates, as in to_vtk(); the pair coordinate is only its index
            if 'ref' in ds.coords and 'rep' in ds.coords:
                ref_val = ds.coords['ref'].values[idx]
                rep_val = ds.coords['rep'].values[idx]
                return f"{utils_xarray.format_date(ref_val)}_{utils_xarray.format_date(rep_val)}"
            return str(idx)

        os.makedirs(path, exist_ok=True)

        # the one exported grid of each burst: its integer nodata is not drawn, ONE WARNING
        _first = BatchCore._grids_of(next(iter(self.values())))
        if _first:
            _warn_int_nodata('to_vtks', dict([next((n, a.dtype) for n, a in _first.items())]))
        with tqdm(total=len(self), desc='Exporting VTK') as pbar:
            for burst, ds in self.items():
                if not ds.data_vars:
                    pbar.update(1)
                    continue

                # THE GRID is exported, and its own dims say whether there are pairs:
                # after mean('pair') the carried metadata still has its pairs, and
                # reading them off the Dataset wrote <burst>_19700101.vtk once per pair
                data_var = BatchCore._grid_vars(ds)[0]
                base_da = ds[data_var]

                # ONE FILE PER SLICE of the grid's stack dimension, named by what it is: a pair by its two dates,
                # a date by itself; a grid without one is one file
                stackdim = 'pair' if 'pair' in base_da.dims else 'date' if 'date' in base_da.dims else None
                if stackdim is not None:
                    export_items = []
                    for i in range(base_da.sizes[stackdim]):
                        ds_slice = ds.isel({stackdim: i})
                        if stackdim in ds_slice.dims:
                            ds_slice = ds_slice.squeeze(stackdim, drop=True)
                        else:
                            ds_slice = ds_slice.squeeze(drop=True)
                        label = _format_pair(ds, i) if stackdim == 'pair' else utils_xarray.format_date(ds['date'].values[i])
                        export_items.append((label, ds_slice))
                else:
                    export_items = [(None, ds)]

                for label, ds_item in export_items:
                    # an integer grid's nodata is not drawn, as to_dataset() sets it (_skip_nodata)
                    base_da_item = _skip_nodata(ds_item[data_var])
                    layers = [base_da_item.rename(data_var)]

                    if tfm is not None and burst in tfm:
                        tfm_ds = tfm[burst]
                        topo_da = tfm_ds.get('ele') if 'ele' in tfm_ds else tfm_ds.get('z') if 'z' in tfm_ds else None
                        if topo_da is not None:
                            topo_da = _interp_to_grid(topo_da, base_da_item)
                            if mask:
                                topo_da = topo_da.where(np.isfinite(base_da_item))
                            layers.append(topo_da.rename('z'))

                    if overlay is not None:
                        if not isinstance(overlay, xr.DataArray):
                            raise TypeError("overlay must be an xarray.DataArray")
                        ov = overlay if 'band' in overlay.dims else overlay.expand_dims('band')
                        # not cut to the burst: a pixel at its edge can lie between a node inside and one outside
                        ov = _interp_to_grid(ov, base_da_item).compute()
                        if ov.notnull().any():
                            layers.append(ov.rename('colors'))

                    ds_out = xr.merge(layers, compat='override', join='left')
                    vtk_grid = as_vtk(ds_out)

                    suffix = f"_{label}" if label is not None else ''
                    filename = os.path.join(path, f"{burst}{suffix}.vtk")

                    writer = vtkStructuredGridWriter()
                    writer.SetFileName(filename)
                    writer.SetInputData(vtk_grid)
                    writer.SetFileType(VTK_BINARY)
                    writer.Write()

                pbar.update(1)

    def plot(self,
            cmap: matplotlib.colors.Colormap | str | None = 'viridis',
            alpha: float = 0.7,
            vmin: float | None = None,
            vmax: float | None = None,
            quantile: float | None = None,
            symmetrical: bool = False,
            caption: str = '',
            cols: int = 4,
            rows: int = 4,
            size: float = 4,
            nbins: int = 5,
            aspect: float = 1.02,
            y: float = 1.05,
            flip: bool = False,
            extent: tuple[int, int] = (8000, 4000),
            composite: bool = False,
            gamma: float = 1.0,
            brightness: float = 2.0,
            ):
        """
        Plot batch data as images.

        Parameters
        ----------
        cmap : str or Colormap, optional
            Colormap for single-polarization plots. Default 'viridis'.
        alpha : float, optional
            Transparency. Default 0.7.
        vmin, vmax : float, optional
            Value range for colormap. Mutually exclusive with quantile.
        quantile : float or list, optional
            Quantile(s) for automatic range, e.g., [0.02, 0.98].
        symmetrical : bool, optional
            Center colormap at zero. Default False.
        caption : str, optional
            Title caption.
        cols, rows : int, optional
            Max columns/rows for subplots. Default 4.
        size : float, optional
            Figure size multiplier. Default 4.
        nbins : int, optional
            Number of axis tick bins. Default 5.
        aspect : float, optional
            Figure aspect ratio. Default 1.02.
        y : float, optional
            Suptitle y position. Default 1.05.
        flip : bool, optional
            Flip y-axis (north up). Default False.
        extent : tuple, optional
            Target display extent in pixels. Default (8000, 4000).
        composite : bool, optional
            Enable RGB composite mode for dual-pol data. Default False.
            R=co-pol, G=cross-pol, B=co-pol produces:
            - Magenta/pink: surface scattering (high co-pol)
            - Green: volume scattering (vegetation, high cross-pol)
            - White/gray: mixed scattering
            Requires exactly 2 polarizations (e.g., HH+HV or VV+VH).
            For best results: the linear sigma0 stack (not decibels), speckle-filtered before the call.
        gamma : float, optional
            Gamma correction for composite tone curve. Default 1.0.
            Values > 1 brighten dark areas, < 1 increase contrast.
            Note: gamma changes color ratios; use brightness for uniform scaling.
        brightness : float, optional
            Linear brightness multiplier for composite mode. Default 2.0.
            Values > 1 brighten the image, < 1 darken it.
            Preserves color ratios (unlike gamma).

        Returns
        -------
        list
            List of FacetGrid (non-composite) or Figure (composite).
            Always returns a list for consistent handling.

        Examples
        --------
        sigma0 is the stack of calibrated sigma0 values computed before the call (linear for the composite).

        >>> # Single polarization plot
        >>> sigma0[['VV']].plot(quantile=[0.02, 0.98])

        >>> # Dual-pol RGB composite (recommended)
        >>> sigma0[['HH', 'HV']].plot(
        ...     composite=True)  # default brightness=2.0

        >>> # Adjust brightness while preserving colors
        >>> sigma0[['HH', 'HV']].plot(
        ...     composite=True, brightness=2.5)
        """
        import xarray as xr
        import numpy as np
        import pandas as pd
        import matplotlib.ticker as mticker
        from matplotlib.ticker import FuncFormatter
        import matplotlib.pyplot as plt
        from .BatchWrap import BatchWrap

        # no data means no plot and no error
        if not len(self):
            return

        wrap = True if type(self) == BatchWrap else False

        # use outer variables
        def plot_polarization(polarization):
            stackvar = list(sample[polarization].dims)[0] if len(sample[polarization].dims) > 2 else None

            # Calculate decimation factors from batch extent (without materializing full grid)
            batch = self[[polarization]]._start_from(self)
            if stackvar is not None:
                batch = batch.isel({stackvar: slice(0, rows*cols)})
            # Estimate merged grid size from coordinate ranges
            y_coords = np.concatenate([np.asarray(ds[polarization].y) for ds in batch.values()])
            x_coords = np.concatenate([np.asarray(ds[polarization].x) for ds in batch.values()])
            dy, dx = self.spacing
            size_y = int((y_coords.max() - y_coords.min()) / abs(dy)) + 1
            size_x = int((x_coords.max() - x_coords.min()) / abs(dx)) + 1
            factor_y = max(1, int(np.round(size_y / (extent[1] / rows))))
            factor_x = max(1, int(np.round(size_x / (extent[0] / cols))))

            # Decimate batches BEFORE to_dataset() - much more memory efficient - every burst on
            # one lattice of the display spacing, so to_dataset() places each where it is
            batch_decimated = _decimate_on_lattice(batch, polarization, factor_y, factor_x, dy, dx)
            # an integer grid's nodata is not drawn, as to_dataset() sets it
            da = _skip_nodata(batch_decimated.to_dataset()[polarization])
            if stackvar is None:
                stackvar = 'fake'
                da = da.expand_dims({stackvar: [0]})

            # materialize for all the calculations and plotting
            from .utils_dask import progress_persisted
            progress_persisted(da := da.persist(), desc=f'Computing {polarization} Plot'.ljust(25))

            # calculate min, max when needed
            if quantile is not None:
                q = np.nanquantile(da.values, quantile)
                # Handle edge cases: all NaN data returns scalar, empty data, etc.
                if np.ndim(q) == 0:
                    _vmin = _vmax = float(q)
                else:
                    _vmin, _vmax = q[0], q[-1]
            else:
                _vmin, _vmax = vmin, vmax
            # define symmetrical boundaries
            if symmetrical is True and _vmax > 0:
                minmax = max(abs(_vmin), _vmax)
                _vmin = -minmax
                _vmax =  minmax
            
            # note: multi-plots ineffective for linked lazy data
            # Convert coordinates to kilometers for cleaner display
            da_plot = (self.wrap(da) if wrap else da)
            fg = da_plot.plot.imshow(
                col=stackvar,
                col_wrap=min(cols, da[stackvar].size), size=size, aspect=aspect,
                vmin=_vmin, vmax=_vmax,
                cmap=cmap, alpha=alpha,
                interpolation='none',
                cbar_kwargs={'label': caption or polarization},
            )
            fg.set_axis_labels('easting [km]', 'northing [km]')
            fg.set_ticks(max_xticks=nbins, max_yticks=nbins)
            fg.fig.suptitle(f'{polarization} {caption or ""}'.strip(), y=y)

            # fg is the FacetGrid returned by xarray.plot.imshow
            # Get original limits from first axis before any modifications
            if flip:
                first_ax = fg.axs.flatten()[0]
                orig_xlim = first_ax.get_xlim()
                orig_ylim = first_ax.get_ylim()
                # Ensure we flip to reversed order (max, min)
                flipped_xlim = (max(orig_xlim), min(orig_xlim))
                flipped_ylim = (max(orig_ylim), min(orig_ylim))

            for idx, ax in enumerate(fg.axs.flatten()):
                # flip axes if requested (force consistent flipped limits)
                if flip:
                    ax.set_xlim(flipped_xlim)
                    ax.set_ylim(flipped_ylim)
                # format tick labels in km
                km_formatter = FuncFormatter(lambda v, _: f'{v/1000:.0f}')
                ax.xaxis.set_major_formatter(km_formatter)
                ax.yaxis.set_major_formatter(km_formatter)
                if stackvar == 'fake':
                    # remove 'fake = 0' title
                    ax.set_title('')
                elif stackvar in ('pair', 'date') and idx < da[stackvar].size:
                    # Format pair/date titles nicely
                    if stackvar == 'pair':
                        # Get ref/rep from non-dimension coordinates
                        if 'ref' in da.coords and 'rep' in da.coords:
                            ref_val = da.coords['ref'].values[idx]
                            rep_val = da.coords['rep'].values[idx]
                            ref_str = pd.Timestamp(ref_val).strftime('%Y-%m-%d')
                            rep_str = pd.Timestamp(rep_val).strftime('%Y-%m-%d')
                            ax.set_title(f'{ref_str} {rep_str}')
                        else:
                            ax.set_title(f'pair={idx}')
                    elif stackvar == 'date':
                        coord_val = da[stackvar].values[idx]
                        if hasattr(coord_val, 'strftime'):
                            ax.set_title(f'date={coord_val.strftime("%Y-%m-%d")}')
                        else:
                            ax.set_title(f'date={pd.Timestamp(coord_val).strftime("%Y-%m-%d")}')

            return fg

        def plot_composite(pol1, pol2):
            """
            Plot RGB composite using ASF HyP3 decomposition formula.

            Based on: https://github.com/ASFHyP3/hyp3-lib/blob/develop/docs/rgb_decomposition.md
            - Red: Surface scattering (co-pol dominant areas)
            - Green: Volume scattering (cross-pol, vegetation/ice)
            - Blue: Surface scattering with low volume
            """
            # Get stack variable from first polarization
            stackvar = list(sample[pol1].dims)[0] if len(sample[pol1].dims) > 2 else None

            # Calculate decimation factors
            batch = self[[pol1, pol2]]._start_from(self)
            if stackvar is not None:
                batch = batch.isel({stackvar: slice(0, rows*cols)})
            y_coords = np.concatenate([np.asarray(ds[pol1].y) for ds in batch.values()])
            x_coords = np.concatenate([np.asarray(ds[pol1].x) for ds in batch.values()])
            dy, dx = self.spacing
            size_y = int((y_coords.max() - y_coords.min()) / abs(dy)) + 1
            size_x = int((x_coords.max() - x_coords.min()) / abs(dx)) + 1
            factor_y = max(1, int(np.round(size_y / (extent[1] / rows))))
            factor_x = max(1, int(np.round(size_x / (extent[0] / cols))))

            # Decimate and convert to dataset: every burst on one lattice of the display spacing
            batch_decimated = _decimate_on_lattice(batch, pol1, factor_y, factor_x, dy, dx)
            ds_merged = batch_decimated.to_dataset()
            da_copol = ds_merged[pol1]   # Co-pol (HH or VV)
            da_xpol = ds_merged[pol2]    # Cross-pol (HV or VH)

            if stackvar is None:
                stackvar = 'fake'
                da_copol = da_copol.expand_dims({stackvar: [0]})
                da_xpol = da_xpol.expand_dims({stackvar: [0]})

            # Materialize both polarizations together
            import dask
            da_copol, da_xpol = dask.persist(da_copol, da_xpol)
            from .utils_dask import progress_persisted
            progress_persisted([da_copol, da_xpol], desc='Computing RGB composite'.ljust(25))

            # Compute RGB using shared method from Batch
            from .Batch import Batch
            copol = da_copol.values
            xpol = da_xpol.values
            rgb_float = Batch._compute_rgb(copol, xpol, gamma=gamma,
                                           brightness=brightness, quantile=quantile)

            # Add alpha channel for transparent NaN pixels
            nan_mask = ~np.isfinite(copol) | ~np.isfinite(xpol)
            alpha_channel = np.where(nan_mask, 0.0, 1.0)
            rgba_array = np.concatenate([rgb_float, alpha_channel[..., np.newaxis]], axis=-1)

            # Create figure with subplots
            n_panels = rgba_array.shape[0]
            n_cols = min(cols, n_panels)
            n_rows = int(np.ceil(n_panels / n_cols))
            fig, axes = plt.subplots(n_rows, n_cols, figsize=(size * n_cols * aspect, size * n_rows),
                                     squeeze=False)
            axes = axes.flatten()

            # The image extent for imshow: the PIXEL EDGES, the outer centres -/+ half the displayed
            # spacing (factor * spacing), as xarray's imshow draws plot() -- the centres as the
            # extent squeezed the image by one pixel
            half_y, half_x = 0.5 * factor_y * abs(dy), 0.5 * factor_x * abs(dx)
            y_min, y_max = float(da_copol.y.min()) - half_y, float(da_copol.y.max()) + half_y
            x_min, x_max = float(da_copol.x.min()) - half_x, float(da_copol.x.max()) + half_x
            img_extent = [x_min, x_max, y_max, y_min] if flip else [x_min, x_max, y_min, y_max]

            km_formatter = FuncFormatter(lambda v, _: f'{v/1000:.0f}')

            for idx in range(len(axes)):
                ax = axes[idx]
                if idx < n_panels:
                    ax.imshow(rgba_array[idx], extent=img_extent, aspect='auto',
                              origin='upper' if flip else 'lower', alpha=alpha)
                    ax.xaxis.set_major_formatter(km_formatter)
                    ax.yaxis.set_major_formatter(km_formatter)
                    ax.xaxis.set_major_locator(mticker.MaxNLocator(nbins))
                    ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins))
                    ax.set_xlabel('easting [km]')
                    ax.set_ylabel('northing [km]')

                    # Set title
                    if stackvar == 'fake':
                        ax.set_title('')
                    elif stackvar in ('pair', 'date') and idx < da_copol[stackvar].size:
                        if stackvar == 'pair':
                            if 'ref' in da_copol.coords and 'rep' in da_copol.coords:
                                ref_val = da_copol.coords['ref'].values[idx]
                                rep_val = da_copol.coords['rep'].values[idx]
                                ref_str = pd.Timestamp(ref_val).strftime('%Y-%m-%d')
                                rep_str = pd.Timestamp(rep_val).strftime('%Y-%m-%d')
                                ax.set_title(f'{ref_str} {rep_str}')
                            else:
                                ax.set_title(f'pair={idx}')
                        elif stackvar == 'date':
                            coord_val = da_copol[stackvar].values[idx]
                            if hasattr(coord_val, 'strftime'):
                                ax.set_title(f'date={coord_val.strftime("%Y-%m-%d")}')
                            else:
                                ax.set_title(f'date={pd.Timestamp(coord_val).strftime("%Y-%m-%d")}')
                else:
                    ax.set_visible(False)

            # Add suptitle with RGB assignment
            fig.suptitle(f'{caption or "RGB Composite"} (R={pol1}, G={pol2}, B={pol1})', y=y)
            plt.tight_layout()

            return fig

        if quantile is not None:
            assert vmin is None and vmax is None, "ERROR: arguments 'quantile' and 'vmin', 'vmax' cannot be used together"

        sample = next(iter(self.values()))
        # Only plot spatial variables (with y, x dims), skip 1D coords like ref/rep/BPR
        polarizations = [v for v in sample.data_vars
                         if sample[v].ndim >= 2 and sample[v].dims[-2:] == ('y', 'x')]
        #print ('polarizations', polarizations)

        # Handle composite mode
        if composite:
            if len(polarizations) < 2:
                raise ValueError(f"Composite mode requires exactly 2 polarizations, found {len(polarizations)}: {polarizations}")
            if len(polarizations) > 2:
                raise ValueError(f"Composite mode requires exactly 2 polarizations, found {len(polarizations)}: {polarizations}. "
                               "Pre-select polarizations using batch[[pol1, pol2]].plot(composite=True)")

            from .Batch import Batch
            pol1, pol2 = Batch._copol_first(polarizations)
            fg = plot_composite(pol1, pol2)
            return [fg]

        # process polarizations one by one
        fgs = []
        for pol in polarizations:
            fg = plot_polarization(polarization=pol)
            fgs.append(fg)
        return fgs

    def gaussian(
        self,
        wavelength: float,
        weight: BatchUnit | None = None,
        threshold: float = 0.5,
        debug: bool = False
    ) -> Batch:
        """
        2D (yx) Gaussian kernel smoothing (multilook) on each dataset in this Batch.

        A wavelength long against the pixels is filtered through a decimated grid (utils_gaussian.decimation_plan):
        cells of at most a sixteenth of the wavelength reached in steps of 2, the weights carried through, interpolated
        back bilinearly, so that any wavelength costs about one pass over the data. The cells sit at multiples of the cell
        counted from pixel 0 of each burst's grid and every block is computed from the window of input it needs, so the
        result depends on the wavelength and on the burst's grid, and does not depend on the dask chunks. It does depend
        on cropping the burst: a crop starts its own decimation grid. With a weight, a pixel whose 4 sigma neighbourhood
        has no weight is NaN directly, while the decimated filter, which reaches a little farther, gives it the weighted
        mean of its far tail.

        Parameters
        ----------
        wavelength : float
            The filter, in metres: the sigma follows from it by the 5.3 cutoff
            formula. FIRST AND REQUIRED, as multilook() takes it -- it is the
            only argument that decides what this does, and it used to sit
            second behind an optional weight, so `gaussian(200)` bound 200 to
            the weight and every caller had to write `wavelength=`. Omitted, it
            once left sigma None and the kernel returned the input untouched:
            a filter that silently did nothing, by default. A filter that
            reaches farther than a burst is long raises ValueError, at the call.
        weight : BatchUnit or None
            A Batch of 2D DataArrays, one per key, matching this Batch's keys.
            If None, no weighting is applied.
        threshold : float
            Drop-off threshold for the kernel.
        debug : bool
            Print sigma values if True.

        Returns
        -------
        Batch
            A new Batch with the same keys, each smoothed by its corresponding weight.
        """
        import xarray as xr
        from .BatchUnit import BatchUnit
        # the cutoff defines half-gain at filter_wavelength
        from .utils_gaussian import GAUSSIAN_CUTOFF, gaussian_dask, sigma_of_wavelength

        # A WEIGHT WHERE THE WAVELENGTH GOES is the old argument order, and it
        # would otherwise reach the `wavelength <= 0` test and fail there with
        # something unrelated to what the caller wrote.
        if isinstance(wavelength, BatchUnit):
            raise TypeError(
                'gaussian() takes the wavelength first now, as multilook() does. '
                'Pass the weight by name: gaussian(wavelength, weight=...)')

        # AN INHERENTLY SPATIAL FILTER: a burst without a (y, x) grid -- a point's series, an
        # area mean -- raises the short error; it raised AttributeError 'spacing' or came
        # back unfiltered
        for ds in self.values():
            if not BatchCore._grids_of(ds):
                raise BatchCore._no_grid_error(ds)

        # validate weight if provided: a BatchUnit, a DataArray one weighting every grid,
        # a Dataset one naming every grid; a burst or a grid it lacks raises (_weight)
        weight = BatchCore._weight(weight, self)

        # Validate lazy data
        BatchCore._require_lazy(self, 'gaussian')

        # precompute pixel sizes for decimation
        dy, dx = self.spacing

        # REQUIRED, NOT OPTIONAL. It used to accept None and pass sigma=None to
        # the kernel, whose first line is `if sigma is None: return data_np` --
        # so the filter returned its input untouched and said nothing.
        if wavelength is None or wavelength <= 0:
            raise ValueError(
                f'gaussian() needs a positive wavelength in metres, got {wavelength!r}')
        # THE REACH OF THE FILTER (pixels, y and x; gaussian_dask truncates at 4 sigmas). A filter that reaches farther
        # than a burst is long has no room in it: the crop is too small
        truncate = 4.0
        sigmas, (depth_y, depth_x) = sigma_of_wavelength(wavelength, dy, dx, GAUSSIAN_CUTOFF, truncate)
        if debug:
            print(f'DEBUG: multilooking sigmas ({sigmas[0]:.2f}, {sigmas[1]:.2f}), wavelength {wavelength:.1f}')
        for key, ds in self.items():
            if depth_y > ds.sizes['y'] or depth_x > ds.sizes['x']:
                raise ValueError(
                    f"gaussian() wavelength {wavelength:g} m reaches {depth_y} x {depth_x} pixels, farther than burst {key} "
                    f"of {ds.sizes['y']} x {ds.sizes['x']} pixels: crop a larger area or use a shorter wavelength")

        from .utils_dask import align_secondary, warn_secondary
        moved = []
        out = {}
        # loop over each key
        for key, ds in self.items():
            # weight is BatchUnit (dict of Datasets) - get Dataset for this burst
            w = weight[key] if weight is not None else None

            new_vars = {}
            # a Dataset's variables, or a DataArray as its own one
            for var, data_arr in BatchCore._vars_of(ds).items():
                # Non-spatial variables are CARRIED, not dropped. They are the
                # radar metadata -- radar_wavelength, near_range, earth_radius,
                # SC_height_start, rng_samp_rate, BPR -- and dropping them here
                # stranded every downstream unit conversion and ele2phase build.
                # Smoothing does not apply to them; passing them through does.
                if not (data_arr.ndim in (2, 3) and data_arr.dims[-2:] == ('y', 'x')):
                    new_vars[var] = data_arr
                    continue

                # Get weight dask array for this variable: the grid of the same name (_weight)
                weight_dask = BatchCore._weight_of(w, var).data if w is not None else None

                # the chunks as they are: a block loops over its dates in numpy (gaussian_dask), no rechunk here
                dask_data = data_arr.data

                # a SECONDARY weight: a 2-D weight on 3-D data is shared by every item; its (y, x) chunks go to the
                # data's (one WARNING per call), a weight with other date chunks raises one line (align_secondary)
                if weight_dask is not None:
                    if weight_dask.ndim != dask_data.ndim and not (weight_dask.ndim == 2 and dask_data.ndim == 3):
                        raise ValueError(f"gaussian(): the weight has {weight_dask.ndim} dimensions, the data {dask_data.ndim}")
                    if data_arr.ndim == 3 and weight_dask.ndim == 3 and weight_dask.shape != dask_data.shape:
                        raise ValueError(
                            f"gaussian() weight shape {weight_dask.shape} "
                            f"must match data shape {dask_data.shape}")
                    weight_dask, changed = align_secondary(dask_data, weight_dask, 'gaussian', 'weight')
                    if changed:
                        moved.append('weight')

                if debug:
                    print(f'DEBUG: gaussian depth=({depth_y}, {depth_x}), '
                          f'n_chunks={(len(dask_data.chunks[-2]), len(dask_data.chunks[-1]))}')

                result_dask = gaussian_dask(dask_data, weight_dask, sigmas, (dy, dx), threshold=threshold,
                                            truncate=truncate)

                # the variable's own attrs go with its values (the smoothed trend keeps its ele range for polynomial())
                new_vars[var] = xr.DataArray(
                    result_dask,
                    dims=data_arr.dims,
                    coords=data_arr.coords,
                    attrs=data_arr.attrs
                )

            if isinstance(ds, xr.DataArray):
                # a DataArray in, a DataArray out
                res = new_vars[ds.name].rename(ds.name)
                res.attrs = ds.attrs
                out[key] = res
                continue
            new_ds = xr.Dataset(new_vars)
            new_ds.attrs = ds.attrs
            out[key] = new_ds

        warn_secondary('gaussian', moved)
        graph_check('gaussian', out, self)
        return type(self)(out)

    @staticmethod
    def _path_subswath(bid: str) -> tuple[str, str]:
        """The path and the subswath of a burst or scene name 'path_burst_subswath' ('123_262883_IW2'); the path of an ESA
        scene has its prefix ('ENV_399_2781_IS2': 'ENV_399'). A name without the third part is of a mission
        without subswaths ('113_079', NISAR track_frame): the subswath is '', the same for all its scenes, so the scenes of one
        path count as one swath.

        >>> BatchCore._path_subswath('ENV_399_2781_IS2')
        ('ENV_399', 'IS2')
        """
        import re
        found = re.match(r'(?:[A-Z]+\d*_)?[A-Z]?\d+(?=_)', bid)
        path = found.group() if found else bid
        parts = bid[len(path):].split('_')
        return path, parts[2] if len(parts) > 2 else ''

    def residuals(self, polarization: str | None = None, debug: bool = False) -> float | list[float]:
        """
        Measure phase offset discrepancy across all burst overlaps.

        Computes the weighted mean of absolute median phase differences
        across all overlapping regions. After offset correction with align(),
        these median differences should be close to zero.

        Parameters
        ----------
        polarization : str, optional
            Polarization to use for residual computation. Auto-detected if
            only one variable exists, otherwise defaults to 'VV'.
        debug : bool, optional
            Print debug information for each overlap. Default is False.

        Returns
        -------
        float or list[float]
            Single pair: Weighted mean absolute median phase discrepancy in radians.
            Multiple pairs: List of discrepancies, one per pair.
            0.0 = perfect alignment, π = maximum discrepancy (for wrapped phase).
            NaN = the bursts overlap by their extents, but no overlap of the pair has a valid pixel.

            Practical interpretation:

            - < 0.1 rad: Excellent alignment
            - 0.1 - 0.5 rad: Good alignment
            - 0.5 - 1.0 rad: Moderate misalignment
            - > 1.0 rad: Poor alignment

        Examples
        --------
        >>> # Compare before and after alignment
        >>> before = intfs.residuals()
        >>> aligned = intfs.align()
        >>> after = aligned.residuals()
        >>> print(f'Discrepancy reduced from {before} to {after}')
        """
        from .Batch import Batch
        from .BatchWrap import BatchWrap
        import uuid
        from dask._task_spec import Task
        from dask.delayed import Delayed
        from dask.highlevelgraph import HighLevelGraph

        # Determine if we need circular statistics based on class type
        if isinstance(self, BatchWrap):
            use_circular = True
        elif isinstance(self, Batch):
            use_circular = False
        else:
            raise TypeError(f"residuals() only works with Batch (unwrapped) or BatchWrap (wrapped) phase data, not {type(self).__name__}")

        # Collect burst extents and detect pair dimension
        ids = sorted(self.keys())

        # Auto-detect polarization if not specified
        # (a Dataset's variables, or a DataArray as its own one)
        sample_vars = BatchCore._vars_of(self[ids[0]])
        # Filter for spatial variables (with y, x dims) - excludes converted attributes like 'num_valid_az'
        available_pols = [v for v, a in sample_vars.items()
                         if 'y' in a.dims and 'x' in a.dims]
        if polarization is None:
            polarization = available_pols[0]
        if polarization not in available_pols:
            raise ValueError(f"Polarization '{polarization}' not found. Available: {available_pols}")

        sample_da = sample_vars[polarization]
        if 'date' in sample_da.dims:
            raise ValueError("ERROR: residuals() compares the bursts of interferograms, and this data has dates instead of pairs.")
        n_pairs = sample_da.sizes.get('pair', 1)
        has_pair_dim = 'pair' in sample_da.dims

        # pathNumber + subswath for detailed debug output: "123IW2", or "113" for a mission without subswaths
        burst_track = {bid: ''.join(BatchCore._path_subswath(bid)) for bid in ids}

        extents = {}
        for bid in ids:
            ds = self[bid]
            da = BatchCore._vars_of(ds)[polarization]
            if 'pair' in da.dims:
                da = da.isel(pair=0)
            # Get coordinates from Dataset if not on DataArray
            y_coords = da.coords['y'].values if 'y' in da.coords else ds.coords['y'].values
            x_coords = da.coords['x'].values if 'x' in da.coords else ds.coords['x'].values
            extents[bid] = utils_align.extent(y_coords, x_coords)

        # Find all overlapping burst pairs
        overlap_pairs = [(ids[i], ids[j]) for i, j in utils_align.overlap_pairs([extents[bid] for bid in ids])]

        if not overlap_pairs:
            return [0.0] * n_pairs if has_pair_dim else 0.0

        if debug:
            print(f'residuals: found {len(overlap_pairs)} overlap pairs, {n_pairs} pair(s)', flush=True)

        # one task per overlap and pair chunk, which returns its terms only
        name = f'residuals-{uuid.uuid4().hex}'
        refs, layer, arrays = self._overlap_tasks(name, polarization, overlap_pairs, utils_align.overlap_terms,
                                                  lambda id1, id2, first_pair: (id1, id2, first_pair, use_circular, None))
        layer[name] = Task(name, utils_align.join_terms, *refs)
        if debug:
            print(f'Computing {len(overlap_pairs) * n_pairs} phase differences...', flush=True)
        results = Delayed(name, needed_tasks(HighLevelGraph.from_collections(name, layer, dependencies=arrays), [name])).compute()

        discrepancies = utils_align.residual_mean([(r[0], r[1], r[2]) for r in results], n_pairs)

        if debug:
            utils_align.residual_report(results, burst_track, n_pairs, discrepancies)

        # Return single value for single pair, list for multiple
        if n_pairs == 1 and not has_pair_dim:
            return discrepancies[0]
        return discrepancies

    def _overlap_tasks(self, name: str, polarization: str, overlap_pairs: list, func, args) -> tuple:
        """
        The tasks over the burst overlaps for _align_coeffs() and residuals(): one per overlap and pair chunk.

        A task takes the stored blocks its two overlap windows cross (the chunks as they are, no rechunk layer) and returns
        only scalars, so no task and no client holds the overlaps of all bursts or of all pairs. All tasks are entries of
        ONE graph layer: a layer per task would be merged again into the graph of every coefficient.

        Parameters
        ----------
        name : str
            The name of the graph layer, unique per call; the keys are derived from it.
        polarization : str
            The variable to read.
        overlap_pairs : list
            The overlapping bursts (id1, id2).
        func : callable
            The kernel: func(coords1, coords2, boxes, plans, *args, *blocks), see utils_align.overlap_offsets().
        args : callable
            args(id1, id2, first_pair) gives the kernel's own arguments, first_pair the index of the chunk's first pair.

        Returns
        -------
        tuple
            (refs, layer, arrays): the references of the tasks, the pair chunks in order within each overlap; the layer's
            entries; the bursts' arrays it depends on.

        Examples
        --------
        >>> refs, layer, arrays = intfs._overlap_tasks('offsets-1', 'VV', [(id1, id2)], utils_align.overlap_offsets,
        ...                                            lambda id1, id2, first_pair: (0, 'median', True))
        """
        import dask.array as da
        from dask._task_spec import DataNode, Task, TaskRef

        prefix, _, token = name.partition('-')
        refs, layer, arrays, coords = [], {}, {}, {}
        for bid in sorted({bid for pair in overlap_pairs for bid in pair}):
            grid = BatchCore._vars_of(self[bid])[polarization].transpose(..., 'y', 'x')
            arrays[bid] = grid.data if isinstance(grid.data, da.Array) else da.from_array(grid.data, chunks=grid.shape)
            coords[bid] = (grid.y.values, grid.x.values)
            # the coordinates of a burst are one entry its tasks share, not a copy in each of them
            key = (f'{prefix}-coords-{token}', bid)
            layer[key] = DataNode(key, coords[bid])

        # every burst is counted, also one that overlaps none: the caller takes the number of pairs from the first
        counts = {bid: BatchCore._vars_of(ds)[polarization].isel(y=0, x=0).size for bid, ds in self.items()
                  if polarization in BatchCore._vars_of(ds)}
        if len(set(counts.values())) > 1:
            raise ValueError(f'ERROR: the bursts have different numbers of pairs: {counts}.')

        for k, (id1, id2) in enumerate(overlap_pairs):
            (y1, x1), (y2, x2) = coords[id1], coords[id2]
            rows, cols = utils_align.overlap_window(y1, y2, x1, x2)
            spans = [None]
            if arrays[id1].ndim > 2:
                edges = np.cumsum((0,) + arrays[id1].chunks[0]).tolist()
                spans = list(zip(edges[:-1], edges[1:]))
            boxes, windows = [], []
            for bid in (id1, id2):
                y, x = coords[bid]
                box = utils_align.window_span(y, rows.start, rows.stop) + utils_align.window_span(x, cols.start, cols.stop)
                boxes.append(box)
                windows.append(window_blocks(arrays[bid], spans, box[:2], box[2:]))
            for c, (span, (refs1, plan1), (refs2, plan2)) in enumerate(zip(spans, *windows)):
                key = (f'{prefix}-overlap-{token}', k, c)
                layer[key] = Task(key, func, TaskRef((f'{prefix}-coords-{token}', id1)), TaskRef((f'{prefix}-coords-{token}', id2)),
                                  tuple(boxes), (plan1, plan2), *args(id1, id2, span[0] if span else 0), *refs1, *refs2)
                refs.append(TaskRef(key))
        return refs, layer, list(arrays.values())

    def _align_coeffs(self,
            degree: int = 0,
            method: str = 'median',
            polarization: str | None = None,
            debug: bool = False,
            return_residuals: bool = False,
            lazy_residual: bool = False):
        """
        Estimate per-burst polynomial coefficients using overlap-based least-squares.

        Fits polynomial corrections (offset or offset+ramp) to each burst by analyzing
        phase differences in overlapping regions. Uses global least-squares optimization
        to find consistent coefficients across all bursts.

        Parameters
        ----------
        degree : int, optional
            Polynomial degree:
            - 0 (default): Estimate offsets only.
            - 1: Estimate linear ramp (in x/range direction).
        method : str, optional
            Estimation method: 'median' (robust) or 'mean' (faster).
        polarization : str, optional
            Polarization to use for coefficient estimation. Auto-detected if
            only one variable exists, otherwise defaults to 'VV'.
        debug : bool, optional
            Print debug information. Default is False.
        return_residuals : bool, optional
            If True, also return input residuals (before correction). Default is False.
        lazy_residual : bool, optional
            degree=0 only. If True, also return the residual AFTER subtracting the offsets, by the measure of
            residuals(), as a lazy float32 dask array (pair,) (0-d without a pair dimension). It is taken by one
            more task per overlap and pair chunk, after the solve, from the same blocks. Default is False.

        Returns
        -------
        dict or tuple
            If return_residuals is False:
                For single pair (no pair dimension):
                    degree=0: {burst_id: offset}
                    degree=1: {burst_id: [ramp, intercept]}
                For multiple pairs:
                    degree=0: {burst_id: [offset_pair0, offset_pair1, ...]}
                    degree=1: {burst_id: [[ramp0, intercept0], [ramp1, intercept1], ...]}
            If return_residuals is True:
                (coefficients_dict, residuals) where residuals is float or list[float]
            If lazy_residual is True, the lazy residual after the correction is appended last:
                (coefficients_dict, residual) or (coefficients_dict, residuals, residual)

        Examples
        --------
        >>> # 3-step alignment for best results (0.028 rad discrepancy):
        >>> # Step 1: Estimate offsets
        >>> offsets1 = intfs._align_coeffs(degree=0)
        >>> intfs1 = intfs - offsets1
        >>> # Step 2: Estimate ramps
        >>> ramps = intfs1._align_coeffs(degree=1)
        >>> intfs2 = intfs1 - intfs1.polyval(ramps)
        >>> # Step 3: Re-estimate offsets
        >>> offsets2 = intfs2._align_coeffs(degree=0)
        >>> # Combine coefficients (for single pair)
        >>> coeffs = {b: [ramps[b][0], ramps[b][1] + offsets1[b] + offsets2[b]] for b in offsets1}
        >>> aligned = intfs - intfs.polyval(coeffs)
        """
        from .Batch import Batch
        from .BatchWrap import BatchWrap
        import uuid
        import dask.array as _da
        from dask._task_spec import Task, TaskRef
        from dask.delayed import Delayed
        from dask.highlevelgraph import HighLevelGraph

        # Determine if we need circular statistics based on class type
        if isinstance(self, BatchWrap):
            use_circular = True
        elif isinstance(self, Batch):
            use_circular = False
        else:
            raise TypeError(f"_align_coeffs() only works with Batch (unwrapped) or BatchWrap (wrapped) phase data, not {type(self).__name__}")
        if lazy_residual and degree != 0:
            raise ValueError(f'_align_coeffs(): lazy_residual needs degree=0, got degree={degree}')

        # Collect burst extents and x-centers
        ids = sorted(self.keys())
        n_bursts = len(ids)

        # Auto-detect polarization if not specified
        sample_ds = self[ids[0]]
        # Filter for spatial variables (with y, x dims) - excludes converted attributes like 'num_valid_az'
        available_pols = [v for v in sample_ds.data_vars
                         if 'y' in sample_ds[v].dims and 'x' in sample_ds[v].dims]
        if polarization is None:
            polarization = available_pols[0]
        if polarization not in available_pols:
            raise ValueError(f"Polarization '{polarization}' not found. Available: {available_pols}")

        # Detect number of pairs
        sample_da = sample_ds[polarization]
        n_pairs = sample_da.sizes.get('pair', 1)
        has_pair_dim = 'pair' in sample_da.dims

        if debug:
            print(f'_align_coeffs(degree={degree}): {n_bursts} bursts, {n_pairs} pair(s), pol={polarization}', flush=True)

        # Extract pathNumber and subswath from burst ID ("123_262883_IW2", "ENV_399_2781_IS2", or "113_079" without a subswath)
        # A ramp is not measured in same-path different-subswath overlaps (small x-extent, diagonal connection),
        # but in cross-path overlaps, which can have large x-extent with significant iono ramps
        burst_path = {}  # pathNumber (e.g., '33')
        burst_subswath = {}  # subswath (e.g., 'IW3'), '' for a mission without subswaths
        for bid in ids:
            if degree == 1:
                burst_path[bid], burst_subswath[bid] = BatchCore._path_subswath(bid)

        def across_subswaths(id1, id2):
            return burst_path[id1] == burst_path[id2] and burst_subswath[id1] != burst_subswath[id2]

        extents = {}
        x_centers = {}

        for bid in ids:
            ds = self[bid]
            da = ds[polarization]
            if 'pair' in da.dims:
                da = da.isel(pair=0)
            # Get coordinates from Dataset if not on DataArray
            y_coords = da.coords['y'].values if 'y' in da.coords else ds.coords['y'].values
            x_coords = da.coords['x'].values if 'x' in da.coords else ds.coords['x'].values
            extents[bid] = utils_align.extent(y_coords, x_coords)
            x_centers[bid] = utils_align.x_centre(x_coords)

        # Detect coordinate ordering for .sel() slicing
        _sample_y = self[ids[0]].coords['y'].values
        _y_descending = len(_sample_y) > 1 and _sample_y[0] > _sample_y[-1]

        # Find overlapping burst pairs
        # For degree=1 (ramp), same-path cross-subswath overlaps (small x-extent, diagonal) show no ramp: they give the
        # offset and tie the ramps of their bursts
        all_overlap_pairs = [(ids[i], ids[j]) for i, j in utils_align.overlap_pairs([extents[bid] for bid in ids])]

        if debug:
            print(f'Found {len(all_overlap_pairs)} overlapping burst pairs', flush=True)

        if debug:
            print(f'Building lazy graph for {len(all_overlap_pairs)} overlap pairs, {len(ids)} bursts...', flush=True)

        # One task per overlap and pair chunk returns the overlap's offset, ramp, centre and weight; one small task
        # solves all pairs from these scalars. The keys are unique per call.
        name = f'align-{uuid.uuid4().hex}'
        refs, layer, arrays = self._overlap_tasks(
            name, polarization, all_overlap_pairs, utils_align.overlap_offsets,
            lambda id1, id2, first_pair: (0 if degree == 1 and across_subswaths(id1, id2) else degree, method, use_circular))
        one_path = [degree == 1 and burst_path[id1] == burst_path[id2] for id1, id2 in all_overlap_pairs]
        layer[name] = Task(name, utils_align.solve_coefficients, ids, all_overlap_pairs, one_path, n_pairs, has_pair_dim, degree,
                           use_circular, x_centers, return_residuals, lazy_residual, *refs)
        solve_result = Delayed(name, HighLevelGraph.from_collections(name, layer, dependencies=arrays))

        # Extract per-burst dask 0-d arrays from delayed solve result
        offsets_part = solve_result['offsets']

        if n_pairs == 1 and not has_pair_dim:
            if degree == 0:
                coeffs = {bid: _da.from_delayed(offsets_part[bid],
                          shape=(), dtype=np.float32) for bid in ids}
            else:
                coeffs = {bid: [
                    _da.from_delayed(offsets_part[bid][0], shape=(), dtype=np.float32),
                    _da.from_delayed(offsets_part[bid][1], shape=(), dtype=np.float32),
                ] for bid in ids}
        else:
            if degree == 0:
                coeffs = {bid: [
                    _da.from_delayed(offsets_part[bid][p], shape=(), dtype=np.float32)
                    for p in range(n_pairs)
                ] for bid in ids}
            else:
                coeffs = {bid: [
                    [_da.from_delayed(offsets_part[bid][p][0], shape=(), dtype=np.float32),
                     _da.from_delayed(offsets_part[bid][p][1], shape=(), dtype=np.float32)]
                    for p in range(n_pairs)
                ] for bid in ids}

        out = (coeffs,)
        if return_residuals:
            # Residuals require concrete values — triggers the solve chain
            print('_align_coeffs(return_residuals=True): computing residuals breaks lazy chain, use for diagnostics only', flush=True)
            residuals_out = solve_result['residuals'].compute()
            if debug:
                print(f'Input residuals: {residuals_out}', flush=True)
            out += (residuals_out,)
        if lazy_residual:
            # the median of the wrapped difference depends on the offset taken out, so the terms need the solution
            name = f'align_residual-{uuid.uuid4().hex}'
            refs, layer, arrays = self._overlap_tasks(name, polarization, all_overlap_pairs, utils_align.overlap_terms,
                                                      lambda id1, id2, first_pair: (id1, id2, first_pair, use_circular,
                                                                                    TaskRef(solve_result.key)))
            layer[name] = Task(name, utils_align.residual_after, n_pairs, has_pair_dim, *refs)
            graph = HighLevelGraph.from_collections(name, layer, dependencies=arrays + [solve_result])
            out += (_da.from_delayed(Delayed(name, graph), shape=(n_pairs,) if has_pair_dim else (), dtype=np.float32),)

        return out[0] if len(out) == 1 else out

    def align(self,
              degree: int = 0,
              method: str = 'median',
              polarization: str | None = None,
              debug: bool = False,
              return_residuals: bool = False):
        """
        PAIRWISE alignment: align the bursts of each interferogram (the 'pair'
        dimension) by removing phase offsets and optionally ionospheric ramps.

        .. deprecated::
            Use Stack.align() on the stack, before its interferograms are formed:
            it solves one offset per burst and date, so every pair of the stack is
            consistent. For bursts unwrapped one by one use
            unwrap2d(..., union=True). The ramps of degree=1 have no counterpart.

        The DATEWISE alignment of a complex SLC stack (the 'date' dimension)
        is Stack.align(); a complex input without a 'pair' dimension raises.

        Input: unwrapped phase (Batch), wrapped phase (BatchWrap) or a complex
        interferogram (BatchComplex with a 'pair' dimension, e.g. before angle()).
        For complex input the coefficients are estimated on its phase, the angle
        computed lazily, with the wrapped-phase statistics, and applied as a
        phase rotation, multiplying by exp(-1j * correction): the magnitude is
        unchanged and the result is a BatchComplex.

        Uses a multi-step approach for optimal alignment:
        - degree=0: Single-step offset correction
        - degree=1: 3-step correction (offset → ramp → re-offset) for ionospheric ramp removal

        The 3-step approach produces consistent fringes across bursts by removing
        per-track ionospheric ramps, which is essential for deformation analysis.

        Lazy: nothing is computed at call time (return_residuals and debug excepted).
        Every burst's output carries a 'residual' variable (pair,): the residual
        after the alignment per pair, the measure of residuals(), lazy, taken
        from the same blocks as the solve, NaN for a pair whose overlaps hold no
        valid pixel. No warning is printed for a
        pair whose residual rose; select on the variable instead, e.g.
        aligned.sel(pair=aligned.residual < 0.5).

        Parameters
        ----------
        degree : int, optional
            Correction degree:
            - 0 (default): Offset-only correction (faster, good overlap alignment)
            - 1: Offset + linear ramp correction (better fringe continuity). It needs
              overlapping paths: an x ramp is taken from an overlap that is at a given y
              at least a quarter as wide as the narrower burst. The overlaps inside one
              path are thin tilted strips and give no such ramp: the bursts and subswaths
              of a path that overlap share the ramp found where the paths overlap, and a
              single path gets the result of degree=0.
        method : str, optional
            Estimation method: 'median' (robust, default) or 'mean' (faster).
        polarization : str, optional
            Polarization to use for coefficient estimation. Auto-detected if
            only one variable exists, otherwise defaults to 'VV'.
            Corrections are applied to all polarizations since phase offsets
            are the same for all polarizations (same geometry).
        debug : bool, optional
            Print debug information. Default is False.
        return_residuals : bool, optional
            If True, also return final residuals. Default is False.

        Returns
        -------
        BatchCore or tuple
            If return_residuals is False:
                Aligned interferograms with phase corrections applied, of the
                input's class, each burst with the 'residual' variable (pair,).
            If return_residuals is True:
                (aligned_intfs, residuals) where residuals is float or list[float]

        Examples
        --------
        >>> # Simple offset-only alignment (default)
        >>> aligned = intfs.align()
        >>>
        >>> # Alignment with ramp correction
        >>> aligned = intfs.align(degree=1)
        >>>
        >>> # Use VH polarization for estimation
        >>> aligned = intfs.align(polarization='VH')
        >>>
        >>> # With coherence filtering
        >>> aligned = intfs.where(corr >= 0.3).align()
        >>>
        >>> # Complex interferogram: the phase rotates, the magnitude stays
        >>> aligned = (ref * rep.conj()).align()
        >>>
        >>> # Skip the pairs the alignment left inconsistent
        >>> aligned = aligned.sel(pair=aligned.residual < 0.5)
        >>>
        >>> # Get alignment quality with result
        >>> aligned, res = intfs.align(return_residuals=True)
        >>> print('Residuals:', res)

        Notes
        -----
        For degree=1, the function performs:
        1. Estimate and remove offsets
        2. Estimate and remove ramps (using along-track and cross-path overlaps)
        3. Re-estimate offsets on ramp-corrected data
        4. Combine into final [ramp, offset] coefficients

        Ramp estimation uses:
        - Cross-path overlaps (can have large x-extent with significant iono ramps)
        - Same-path, same-subswath overlaps (along-track, y-direction), only those
          wide enough at a given y; the bursts of the thinner ones share one ramp

        Same-path, cross-subswath overlaps (diagonal, small x-extent) give no ramp:
        their bursts share one.

        This 3-step approach achieves better fringe continuity than single-step
        methods because it separates the offset and ramp estimation, avoiding
        cross-contamination between the two.
        """
        import warnings
        warnings.warn('align() of interferograms is deprecated: use Stack.align() before the interferograms are formed, '
                      'and unwrap2d(..., union=True) for bursts unwrapped one by one', DeprecationWarning, stacklevel=2)
        from .Batch import Batch
        from .BatchWrap import BatchWrap
        from .BatchComplex import BatchComplex

        # Validate class type
        is_complex = isinstance(self, BatchComplex)
        if is_complex:
            # pairwise only: a complex stack of dates is aligned by Stack.align()
            sample_ds = next(iter(self.values()))
            grids = [v for v in sample_ds.data_vars if 'y' in sample_ds[v].dims and 'x' in sample_ds[v].dims]
            if not grids or 'pair' not in sample_ds[grids[0]].dims:
                raise ValueError("align() is pairwise: this complex data has no 'pair' dimension. "
                                 "For a date stack, use Stack.align().")
        elif not isinstance(self, (Batch, BatchWrap)):
            raise TypeError(f"align() only works with Batch (unwrapped), BatchWrap (wrapped) or complex "
                            f"interferograms (BatchComplex with a 'pair' dimension), not {type(self).__name__}")

        # the phase the coefficients are estimated on: a complex input's angle, lazy
        phase = self.angle() if is_complex else self
        # the phase of a result, for its residuals()
        phase_of = (lambda b: b.angle()) if is_complex else (lambda b: b)

        # Auto-detect polarization if not specified
        if polarization is None:
            ids = list(phase.keys())
            sample_ds = phase[ids[0]]
            # Filter for spatial variables (with y, x dims) - excludes converted attributes like 'num_valid_az'
            available_pols = [v for v in sample_ds.data_vars
                             if 'y' in sample_ds[v].dims and 'x' in sample_ds[v].dims]
            polarization = available_pols[0]

        def rotate(coeffs):
            """The complex input times exp(-1j * polyval(coeffs)) on every complex grid: the phase is corrected
            as the real-valued branches subtract it, the magnitude is unchanged. The rotation is utils_rotate's
            one numba pass per block, the same as detrend's; each grid keeps its own dtype."""
            # polyval() returns DataArrays: the phase is rotated per burst, grid by grid
            phi = phase.polyval(coeffs)

            out = {}
            for k, ds in self.items():
                if k not in phi:
                    out[k] = ds
                    continue
                # each grid by utils_rotate.rotate_grid: lazy for dask, its own dtype, the attributes of the old v * p
                out[k] = BatchCore._binary_vars(ds, phi[k], lambda g, p: xr.Dataset(
                    {v: utils_rotate.rotate_grid(g[v], p) for v in g.data_vars}))
            return type(self)(out)

        def with_residual(batch, residual):
            """Every burst of `batch` with the lazy 'residual' variable; the grids untouched (no re-wrap)."""
            dims = ('pair',) if residual.ndim else ()
            out = {k: ds.assign(residual=xr.DataArray(residual, dims=dims)) for k, ds in batch.items()}
            return BatchWrap(out, wrap=False) if isinstance(batch, BatchWrap) else type(batch)(out)

        if degree == 0:
            # Single-step offset correction
            if debug:
                print('align(degree=0): single-step offset correction', flush=True)
                res_in = phase.residuals(polarization=polarization)
                print(f'Input residuals: {res_in}', flush=True)

            offsets, residual = phase._align_coeffs(degree=0, method=method, polarization=polarization, debug=debug,
                                                    lazy_residual=True)
            if is_complex:
                # the offsets as [[0, offset], ...] per pair: polyval evaluates them lazily
                aligned = rotate({b: [[0.0, o] for o in offsets[b]] for b in offsets})
            else:
                aligned = self - offsets

            if debug or return_residuals:
                res_out = phase_of(aligned).residuals(polarization=polarization)
                if debug:
                    print(f'Output residuals: {res_out}', flush=True)

            aligned = with_residual(aligned, residual)
            graph_check('align', aligned, self)
            if return_residuals:
                return aligned, res_out
            return aligned

        elif degree == 1:
            # 3-step offset-ramp-offset correction
            if debug:
                print('align(degree=1): 3-step offset-ramp-offset correction', flush=True)
                res_in = phase.residuals(polarization=polarization)
                print(f'Input residuals: {res_in}', flush=True)

            # Step 1: Estimate offsets
            if debug:
                print('\nStep 1: Estimate offsets...', flush=True)
            offsets1 = phase._align_coeffs(degree=0, method=method, polarization=polarization, debug=debug)
            intfs1 = phase - offsets1
            if debug:
                res1 = intfs1.residuals(polarization=polarization)
                print(f'Residuals after step 1: {res1}', flush=True)

            # Step 2: Estimate ramps (uses same-track overlaps only)
            if debug:
                print('\nStep 2: Estimate ramps...', flush=True)
            ramps = intfs1._align_coeffs(degree=1, method=method, polarization=polarization, debug=debug)
            intfs2 = intfs1 - intfs1.polyval(ramps)
            if debug:
                res2 = intfs2.residuals(polarization=polarization)
                print(f'Residuals after step 2: {res2}', flush=True)

            # Step 3: Re-estimate offsets
            if debug:
                print('\nStep 3: Re-estimate offsets...', flush=True)
            offsets2, residual = intfs2._align_coeffs(degree=0, method=method, polarization=polarization,
                                                      debug=debug, lazy_residual=True)

            # Combine coefficients: [ramp, offset1 + ramp_intercept + offset2]
            # Detect if multi-pair
            sample_bid = list(offsets1.keys())[0]
            is_multi_pair = isinstance(offsets1[sample_bid], list)

            if is_multi_pair:
                coeffs = utils_align.combine_coefficients(ramps, offsets1, offsets2, len(offsets1[sample_bid]))
            else:
                coeffs = utils_align.combine_coefficients(ramps, offsets1, offsets2, None)

            aligned = rotate(coeffs) if is_complex else self - self.polyval(coeffs)

            if debug or return_residuals:
                res_out = phase_of(aligned).residuals(polarization=polarization)
                if debug:
                    print(f'Final residuals: {res_out}', flush=True)

            aligned = with_residual(aligned, residual)
            graph_check('align', aligned, self)
            if return_residuals:
                return aligned, res_out
            return aligned

        else:
            raise ValueError(f"degree must be 0 or 1, got {degree}")

    def dissolve(self, extend: bool = False, weight: float = None, debug: bool = False):
        """
        Dissolve burst boundaries by averaging overlapping regions.

        For each burst, this method computes a merged product covering that burst's
        extent, averaging values from all overlapping bursts.

        For wrapped phase data (BatchWrap), circular mean is used.
        For unwrapped phase or other data (Batch, BatchUnit), arithmetic mean is used.

        The stack dimension (date or pair) is combined by position: the n-th
        slice of each overlapping burst is averaged into the n-th slice of the
        current burst, which keeps its own labels. Bursts of different paths,
        whose labels differ, are combined so too.

        Parameters
        ----------
        extend : bool, optional
            If True, NaN areas in current burst can be filled by overlapping
            bursts. Good for unwrapping consistency between bursts.
            If False (default), only pixels valid in the current burst are kept (NaN areas remain NaN).
            Better for performance when you don't want to process same pixels in multiple bursts.
        weight : float, optional
            Normalized weight of the current burst in range [0, 1]. Default is None.
            weight=None: equal weights for all bursts (simple average)
            weight=1: only current burst used, overlapping bursts ignored
            weight=0: only overlapping bursts used, current burst ignored
            weight=0.5: current burst has same weight as sum of all overlapping bursts
        debug : bool, optional
            Print debug information. Default is False.

        Returns
        -------
        BatchCore
            New batch with dissolved (averaged) overlap regions (lazy).

        Examples
        --------
        >>> # Dissolve with equal weights (default)
        >>> intfs_dissolved = intfs.dissolve()
        >>>
        >>> # Dissolve without extension (keep original burst footprint)
        >>> intfs_dissolved = intfs.dissolve(extend=False)
        >>>
        >>> # Dissolve with current burst having 70% weight
        >>> intfs_dissolved = intfs.dissolve(weight=0.7)

        Notes
        -----
        - For BatchWrap (wrapped phase): uses circular mean via exp(1j*phase)
        - For Batch/BatchUnit (unwrapped phase, correlation): uses arithmetic mean
        - Returns lazy data, processes per burst replacing polarization variables
        - The output keeps the input's pair (date) chunks: one task per pair chunk and burst
        """
        import uuid
        import dask.array as da
        from dask._task_spec import Task
        from dask.highlevelgraph import HighLevelGraph
        from .BatchWrap import BatchWrap

        if len(self) <= 1:
            return type(self)(self)

        wrap = isinstance(self, BatchWrap)
        burst_ids = list(self.keys())
        # a Dataset's variables, or a DataArray as its own one
        vars_of = {bid: BatchCore._vars_of(self[bid]) for bid in burst_ids}
        sample = vars_of[burst_ids[0]]
        # Filter for spatial variables (with y, x dims) - excludes converted attributes
        polarizations = [v for v, a in sample.items()
                        if 'y' in a.dims and 'x' in a.dims]

        if debug:
            import time
            t0 = time.time()
            print(f'dissolve: {len(self)} bursts, wrap={wrap}, extend={extend}, weight={weight}', flush=True)

        # Build STRtree for fast spatial queries
        first_pol = polarizations[0]
        burst_extents = tuple(
            (float(vars_of[bid][first_pol].y.min()), float(vars_of[bid][first_pol].y.max()),
             float(vars_of[bid][first_pol].x.min()), float(vars_of[bid][first_pol].x.max()))
            for bid in burst_ids
        )
        overlapping_map = utils_xarray.burst_overlaps(burst_extents)

        if debug:
            total_overlaps = sum(len(v) for v in overlapping_map.values())
            print(f'dissolve: STRtree found {total_overlaps} burst overlaps', flush=True)

        # Build output: one task per burst, per pol and per input pair (date) chunk: the output keeps the input's pair chunks.
        # A task depends on the stored blocks it reads by their keys in the input's own graph (utils_dask.window_blocks), so
        # the tasks of neighbouring bursts share them and the upstream runs once. An array handed to dask.delayed is
        # optimised and renamed alone for every task instead, and each task then runs the upstream again.
        output = {}
        for burst_idx, bid in enumerate(burst_ids):
            overlapping_indices = overlapping_map[burst_idx]
            ds_current = self[bid]

            if not overlapping_indices:
                output[bid] = ds_current
                continue

            ds_others = [vars_of[burst_ids[idx]] for idx in overlapping_indices]

            # a DataArray in, a DataArray out
            is_array = isinstance(ds_current, xr.DataArray)
            new_ds = None if is_array else ds_current.copy()
            for pol in polarizations:
                da_current = vars_of[bid][pol]
                das_others = [ds[pol] for ds in ds_others]

                counts = {burst_ids[idx]: d.shape[0] if d.ndim > 2 else 1
                          for idx, d in zip((burst_idx, *overlapping_indices), [da_current] + das_others)}
                if len(set(counts.values())) > 1:
                    raise ValueError(f'ERROR: the bursts have different numbers of pairs: {counts}.')

                # the current burst whole, and of every other burst the rows and columns inside the current burst's box
                current_y, current_x = da_current.y.values, da_current.x.values
                y_min, y_max, x_min, x_max = utils_align.extent(current_y, current_x)
                arrays, ys, xs, windows = [], [], [], []
                spans = [None]
                for d in [da_current] + das_others:
                    arr = d.data if isinstance(d.data, da.Array) else da.from_array(d.data, chunks=d.shape)
                    if not arrays and arr.ndim > 2:
                        # a stack (pair axis) gets one task per pair chunk of the current burst; a 2-D variable one task
                        edges = np.cumsum((0,) + arr.chunks[0]).tolist()
                        spans = list(zip(edges[:-1], edges[1:]))
                    y, x = d.y.values, d.x.values
                    rows, cols = utils_align.window_span(y, y_min, y_max), utils_align.window_span(x, x_min, x_max)
                    arrays.append(arr)
                    ys.append(y[slice(*rows)])
                    xs.append(x[slice(*cols)])
                    windows.append(window_blocks(arr, spans, rows, cols))

                name = f'dissolve-{uuid.uuid4().hex}'
                layer = {}
                for p, parts in enumerate(zip(*windows)):
                    key = (name, 0, 0) if spans[0] is None else (name, p, 0, 0)
                    layer[key] = Task(key, _dissolve_blocks_for_dask, [plan for _, plan in parts], ys, xs, wrap, extend, weight,
                                      *[ref for refs, _ in parts for ref in refs])
                chunks = arrays[0].chunks[:-2] + tuple((n,) for n in da_current.shape[-2:])
                delayed_array = da.Array(HighLevelGraph.from_collections(name, layer, dependencies=arrays), name,
                                         chunks=chunks, dtype=da_current.dtype)
                if is_array:
                    new_ds = da_current.copy(data=delayed_array)
                else:
                    new_ds[pol] = da_current.copy(data=delayed_array)

            output[bid] = new_ds

        if debug:
            print(f'dissolve: preparation done in {time.time() - t0:.1f}s', flush=True)

        return type(self)(output)
