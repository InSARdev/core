# ----------------------------------------------------------------------------
# insardev_pygmtsar
#
# This file is part of the InSARdev project: https://github.com/AlexeyPechnikov/InSARdev
#
# Copyright (c) 2025, Alexey Pechnikov
#
# See the LICENSE file in the insardev_pygmtsar directory for license terms.
# ----------------------------------------------------------------------------
from insardev_toolkit import progressbar_joblib
from insardev_toolkit import datagrid

# Degrees of latitude about a footprint of the ellipsoid that can hold the image of its scene: a point of height h lies
# h / tan(incidence) farther from the ground track than its range on the ellipsoid, 33 km for 9000 m at 15 degrees
FOOTPRINT_MARGIN = 0.3


class Satellite(progressbar_joblib, datagrid):
    """Abstract base class for satellite processing with common utilities.

    Provides shared functionality for S1 (Sentinel-1) and NISAR processing.
    Subclasses must have a `df` attribute (GeoDataFrame) with MultiIndex.
    """
    import geopandas as gpd
    import xarray as xr
    import pandas as pd

    def __repr__(self):
        return 'Object %s %d items\n%r' % (self.__class__.__name__, len(self.df), self.df)

    def _repr_html_(self) -> str:
        """Render the records as a table in a notebook, the way the records themselves render.

        Defined explicitly because __getattr__ refuses private names, so this cannot be reached
        by delegation, and without it a notebook falls back to the plain text __repr__.
        """
        return 'Object %s %d items%s' % (self.__class__.__name__, len(self.df), self.df._repr_html_())

    def __len__(self) -> int:
        """Number of records."""
        return len(self.df)

    def __contains__(self, key) -> bool:
        """Whether a column exists, as for the records."""
        return key in self.df

    def __iter__(self):
        """Iterate the column names, as the records do."""
        return iter(self.df)

    def __getattr__(self, name: str):
        """Attribute access to the records, so that s1.mission is the mission column.

        Only reached when the attribute is defined neither on the object nor on its class, so
        it never shadows a method. Private and dunder names are refused: the copy and pickle
        protocols look their hooks up with getattr, and answering those from the records would
        copy and pickle the records instead of this object, which transform() sends to the
        joblib workers.
        """
        if name.startswith('_'):
            raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")
        df = self.__dict__.get('df')
        if df is None:
            raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")
        try:
            return getattr(df, name)
        except AttributeError:
            raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'") from None

    def __getitem__(self, key):
        """Select records or columns, as for the records themselves.

        Selecting records returns an object of the same kind, so the result is still ready for
        processing, e.g. s1 = s1[s1.mission == 'S1A']. Selecting a column returns the column.
        """
        records = self.df[key]
        if isinstance(records, self.gpd.GeoDataFrame) and records.index.names == self.df.index.names:
            return self.with_records(records)
        return records

    def with_records(self, records) -> 'Satellite':
        """Return this object holding the given records, without scanning the data again."""
        import copy
        obj = copy.copy(self)
        obj.df = records
        return obj

    def baselines(self, debug: bool = False):
        """Perpendicular baseline of every record in meters.

        A baseline is orbit geometry, so it needs neither the images nor a DEM nor a
        transform, and the reference date can be chosen before any processing. The value is
        measured from the first date of the group, which is only the origin of the scale: a
        pair baseline is a difference of two of them, so the origin cancels.

        THIS ORIGIN IS NOT THE STACK'S REFERENCE. Only `transform(ref=...)` knows which
        date the stack is referenced to, and it measures each burst from that one, so a
        stored stack has BPR == 0 exactly at its reference; a value from here must never
        overwrite it. The origin is
        reported for every group, because a value on its own means nothing without it, and it
        is always the first date: any date would do, so a baseline that cannot be solved is
        reported as an error rather than worked around by choosing another origin.

        Sentinel-1 reads the orbit the download stored in each burst (ASF.download, CDSE.download,
        ASF.update, CDSE.update); separate orbit files are not read. When a date of a burst ID has
        none, the baselines of all the dates of that burst ID are undefined until its orbit is
        stored and the data directory is scanned again. Nisar carries the orbit inside the scene.

        Parameters
        ----------
        debug : bool, optional
            Print debug information. Default is False.

        Returns
        -------
        pandas.Series
            Perpendicular baseline per record, NaN where it cannot be computed.

        Raises
        ------
        OSError
            An input file that cannot be read: empty (utils_files.EmptyFileError), missing, or
            unreadable. Any other error reading the inputs raises too. Only a baseline that the
            orbits do not solve (ValueError or IndexError of SAT_baseline) is reported as an
            ERROR and left NaN.
        FileNotFoundError
            A closest approach of the repeat orbit outside its search window (satellite_baseline): the records
            do not overlap along track or the orbits do not match; the error names the group and the date and
            the window used. For Sentinel-1 the window is half the duration of the repeat burst (num_patches x
            num_valid_az / PRF / 2 of its PRM); for the stripmap missions (Envisat, ERS, ALOS-1, ALOS-2: their
            records hold their orbit file) the whole duration of the repeat record (num_patches x num_valid_az /
            PRF, stripmap_record_half_window); Nisar: half the duration of the repeat granule (granule_duration of
            its PRM).
        ValueError
            An orbit that cannot be used: a Sentinel-1 stored orbit that does not cover its burst or
            holds a state vector that is not finite, or a baseline that is not finite.
        """
        import numpy as np
        import pandas as pd
        from tqdm.auto import tqdm
        from .utils_satellite import s1_burst_half_window, stripmap_record_half_window, nisar_granule_half_window, short_id_list

        BPRs = pd.Series(np.nan, index=self.df.index, name='BPR')
        if 'orbit' in self.df.columns and self.df.orbit.isnull().all():
            print('NOTE: Orbits are not found, baselines are undefined. Store the orbits in the bursts with '
                  'ASF().update(datadir) or CDSE().update(datadir), and scan the data directory again.')
            return BPRs

        # bursts are keyed by fullBurstID and burst, scenes by sceneId and scene
        group_level, record_level = self.df.index.names[0], self.df.index.names[2]
        unit = 'scenes' if group_level.lower().startswith('scene') else 'bursts'
        # the groups to compute and the groups without orbits, found first: one progress bar over all the groups
        # and one NOTE per call (a line per group only for an error)
        todo, missing = [], []
        for group, records in self.df.groupby(level=group_level):
            # the records in date order, so the origin below is the first date: the scene names need not sort by date (an ERS group
            # holds ER1_ names before ER2_ ones, an ESA slot folder off-grid scenes coded with their own frame)
            records = records.sort_values('startTime', kind='stable')
            dates = records.startTime.dt.date
            # the polarizations share the acquisition, so one record per date is enough
            firsts = records[~dates.duplicated()]
            if 'orbit' in firsts.columns and firsts.orbit.isnull().any():
                missing.append(group)
                continue
            names = list(firsts.index.get_level_values(record_level))
            name_dates = list(dates[~dates.duplicated()])
            # the source of the orbit of each record: the orbit file its stored orbit was taken from (Sentinel-1) or
            # the scene (Nisar)
            sources = dict(zip(names, firsts['orbit' if 'orbit' in firsts.columns else 'path']))
            todo.append((group, records, dates, names, name_dates, sources))
        if missing:
            print(f'NOTE: {len(missing)} of {len(missing) + len(todo)} {unit} miss orbits, '
                  f'their baselines are undefined: {short_id_list(missing)}.')

        origins = {}
        if todo:
            with tqdm(desc='Computing Baselines'.ljust(25), total=sum(len(t[3]) for t in todo)) as pbar:
                for group, records, dates, names, name_dates, sources in todo:
                    prms = {}
                    def prm_of(name):
                        if name not in prms:
                            prms[name], _, _ = self.align_ref(name, debug=debug, return_slc=False)
                        return prms[name]

                    # the origin is the first date and never moves: it only shifts the whole scale,
                    # so moving it would hide a defect instead of reporting one
                    origin, origin_date = names[0], name_dates[0]
                    # the closest-approach search half window per mission, as the transforms use it: Sentinel-1 (bursts)
                    # half the repeat burst's duration from its PRM; the stripmap scenes with an orbit column (Envisat,
                    # ERS, ALOS-1, ALOS-2) the whole duration of the repeat record from its PRM; the scenes without
                    # (NISAR) half the repeat granule's duration (granule_duration of its PRM)
                    if unit == 'bursts':
                        half_window = s1_burst_half_window
                    elif 'orbit' in records.columns:
                        half_window = stripmap_record_half_window
                    else:
                        half_window = nisar_granule_half_window
                    origins.setdefault(origin_date, []).append(group)
                    values = {}
                    for name, date in zip(names, name_dates):
                        if name == origin:
                            values[date] = 0.0
                        else:
                            # the inputs are read outside the try: an empty or missing file (EmptyFileError,
                            # FileNotFoundError, any OSError) or any other read error raises, it is no unsolved baseline
                            prm_origin, prm_name = prm_of(origin), prm_of(name)
                            try:
                                window = {'search_half_window': half_window(prm_name)}
                                value = float(prm_origin.SAT_baseline(prm_name, **window).get('B_perpendicular'))
                            except FileNotFoundError as e:
                                # the repeat orbit has no closest approach inside its search window (satellite_baseline):
                                # an error for this group and date, not an unsolved baseline, so it is not caught below
                                raise FileNotFoundError(f'ERROR: {group} baseline of {date}: {e}') from e
                            except (ValueError, IndexError) as e:
                                # the orbits do not solve it: SAT_baseline raises ValueError for a missing orbit or a
                                # repeat orbit that does not cover the reference, IndexError for an orbit without state
                                # vectors. Every date is a valid reference, so an unsolved baseline is a
                                # defect and not a property of the data. Only this one is left out.
                                print(f'ERROR: {group} baseline of {date} is unsolved: {e}')
                            else:
                                # an invalid value (an orbit with NaN state vectors gives NaN) raises
                                if not np.isfinite(value):
                                    raise ValueError(f'ERROR: {group} baseline of {date} is {value}. Check the orbits in '
                                                     f'{sources[origin]} and {sources[name]}, and download the '
                                                     f'invalid file again.')
                                values[date] = value
                        pbar.update(1)
                    BPRs[records.index] = [values.get(date, np.nan) for date in dates]

        if len(origins) == 1:
            print(f'NOTE: baselines are measured from {next(iter(origins))}.')
        elif origins:
            parts = '; '.join(f'{date} ({short_id_list(groups)})' for date, groups in sorted(origins.items()))
            print(f'NOTE: baselines are measured from the first date of each {unit[:-1]}: {parts}.')

        return BPRs

    def _check_orbits(self, refreps: list, target: str, overwrite: bool, append: bool):
        """Check the orbit of every record a transform processes, as the processing reads it, before the
        transform removes or writes anything: an orbit that cannot be used raises there, not after the earlier
        records are written. Each orbit file is read once for all the records that use it (the mission's
        _orbit_file and _check_orbit_file). A completed target that the transform keeps (neither overwrite nor
        append) is not processed and needs no check.

        Parameters
        ----------
        refreps : list
            (reference records, repeat records) per group, the values of get_repref().
        target, overwrite, append
            The transform's arguments.

        Raises
        ------
        FileNotFoundError
            A record without its stored orbit (Sentinel-1).
        ValueError
            An orbit that does not cover its record, has a gap or a state vector that is not finite
            (utils_satellite.orbit_defect).
        """
        import os
        from tqdm.auto import tqdm

        if not (overwrite or append) and os.path.isfile(os.path.join(target, 'zarr.json')):
            return
        records = [record[-1] for refs, reps in refreps for record in refs + reps]
        by_file = {}
        for record in records:
            by_file.setdefault(self._orbit_file(record, self.get_record(record)), []).append(record)
        for orbit_file, group in tqdm(by_file.items(), desc='Checking Orbits'.ljust(25)):
            self._check_orbit_file(orbit_file, group)

    def to_dataframe(self, crs: int = 4326, ref: str = None) -> pd.DataFrame:
        """
        Return a Pandas DataFrame for all records.

        Parameters
        ----------
        crs : int
            Coordinate reference system EPSG code. Default is 4326 (WGS84).
        ref : str, optional
            Reference date (YYYY-MM-DD) to filter by. If provided, only records
            with matching ref_ids are returned.

        Returns
        -------
        pandas.DataFrame
            The DataFrame containing records, reprojected to the specified CRS.

        Examples
        --------
        >>> df = stack.to_dataframe()
        >>> df_ref = stack.to_dataframe(ref='2023-01-15')
        """
        if ref is None:
            df = self.df
        else:
            # Get ref_ids from reference date and filter all records by them
            ref_ids = self.df[self.df.startTime.dt.date.astype(str) == ref].index.get_level_values(0).unique()
            if len(ref_ids) == 0:
                raise ValueError(f"Reference date '{ref}' not found in the data")
            df = self.df[self.df.index.get_level_values(0).isin(ref_ids)]
        # the records are WGS84 already, so return them as they are and reproject only when
        # another projection is asked for. Without a reference date this is the records object
        # itself, so that a selection assigned to it is not silently lost on a copy.
        if crs == 4326:
            return df
        return df.to_crs(crs)

    def get_record(self, record_id: str) -> pd.DataFrame:
        """
        Return dataframe record for a given identifier.

        Parameters
        ----------
        record_id : str
            Record identifier (can be full ID at level 2 or ref_id at level 0).

        Returns
        -------
        pd.DataFrame
            The DataFrame containing the record.

        Raises
        ------
        AssertionError
            If no record is found for the given identifier.
        """
        df = self.df[self.df.index.get_level_values(2) == record_id]
        if len(df) == 0:
            df = self.df[self.df.index.get_level_values(0) == record_id]
        assert len(df) > 0, f'Record not found: {record_id}'
        return df

    def fullBurstId(self, record_id: str) -> str:
        """Get the fullBurstId/sceneId (level 0 index) for a record.

        Parameters
        ----------
        record_id : str
            Record identifier (burst or scene).

        Returns
        -------
        str
            The fullBurstId/sceneId (level 0 index value).
        """
        df = self.get_record(record_id)
        return df.index.get_level_values(0)[0]

    def sceneId(self, record_id: str) -> str:
        """Alias for fullBurstId() - get the sceneId (level 0 index) for a record."""
        return self.fullBurstId(record_id)

    def plot(self, ref: str = None,
             alpha: float = 0.7, caption: str = 'Estimated Footprint',
             cmap: str = 'turbo', aspect: float = None, _size: tuple[int, int] = None,
             ax=None):
        """
        Plot scene/burst footprints on a map.

        Parameters
        ----------
        ref : str, optional
            Reference date to filter records.
        alpha : float, optional
            Transparency of the DEM overlay.
        caption : str, optional
            Plot title.
        cmap : str, optional
            Colormap for scene colors.
        aspect : float, optional
            Aspect ratio for the plot.
        _size : tuple[int, int], optional
            Screen size in pixels for decimation.
        ax : matplotlib.axes.Axes, optional
            Axes to plot on. If None, creates a new figure.
        """
        import numpy as np
        import matplotlib.pyplot as plt
        import matplotlib

        if _size is None:
            _size = (2000, 1000)

        records = self.to_dataframe(ref=ref)

        if ax is None:
            plt.figure()
            ax = plt.gca()
        if self.DEM is not None:
            dem = self.get_dem()
            size_y, size_x = dem.shape
            factor_y = int(np.round(size_y / _size[1]))
            factor_x = int(np.round(size_x / _size[0]))
            dem = dem[::max(1, factor_y), ::max(1, factor_x)]
            dem.plot.imshow(cmap='gray', alpha=alpha, add_colorbar=True, ax=ax)
            # the map frame is the DEM: no autoscale margin (a footprint vertex a fraction of a DEM pixel outside the image opens an empty 5 % strip)
            ax.margins(0)

        cmap_obj = matplotlib.colormaps[cmap]
        colors = dict([(v, cmap_obj(k)) for k, v in enumerate(records.index.unique())])

        # Calculate overlaps
        overlap_count = [sum(1 for geom2 in records.geometry if geom1.intersects(geom2))
                         for geom1 in records.geometry]
        _alpha = max(1 / max(overlap_count), 0.002)
        _alpha = min(_alpha, alpha / 2)

        records.reset_index().plot(color=[colors[k] for k in records.index],
                                   alpha=_alpha, edgecolor='black', ax=ax)
        if aspect is not None:
            ax.set_aspect(aspect)
        ax.set_title(caption)

    def consolidate_metadata(self, target: str, record_id: str = None):
        """
        Consolidate zarr metadata for a given target directory.

        Parameters
        ----------
        target : str
            The output directory where the results are saved.
        record_id : str, optional
            The scene/burst identifier. If provided, consolidates metadata
            for that specific record's subdirectory.
        """
        import zarr
        import os

        root_dir = target
        if record_id:
            root_dir = os.path.join(target, self.fullBurstId(record_id))
        root_store = zarr.storage.LocalStore(root_dir)
        zarr.group(store=root_store, zarr_format=3, overwrite=False)
        import warnings
        # Suppress zarr v3 consolidated metadata warnings: the same narrow filter as S1_transform.py:45-46 and :576-577,
        # which document this warning as suppressed; scoped to this call only (no process-wide filter)
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='.*Consolidated metadata.*', category=UserWarning)
            zarr.consolidate_metadata(root_store)

    def get_repref(self, ref: str) -> dict:
        """
        Get the reference and repeat records for a given reference date.

        A group (burst or scene) without a record at the reference date is left out, and one NOTE names
        the first of them.

        Parameters
        ----------
        ref : str
            The reference date (YYYY-MM-DD).

        Returns
        -------
        dict
            A dictionary mapping ref_id -> (ref_list, rep_list) where each list
            contains tuples of record indices: every group with records at the
            reference date, its rep_list empty when the group has no other date
            (a scan of one date gives the reference alone).

        Raises
        ------
        ValueError
            No record has the reference date.
        """
        if not (self.df.startTime.dt.date.astype(str) == ref).any():
            raise ValueError(f'ERROR: no record at the reference date {ref}.')
        records = self.to_dataframe(ref=ref)

        recs_ref = records[records.startTime.dt.date.astype(str) == ref]
        refs_dict = {}
        for rec in recs_ref.itertuples():
            refs_dict.setdefault(rec.Index[0], []).append(rec.Index)

        recs_rep = records[records.startTime.dt.date.astype(str) != ref]
        reps_dict = {}
        for rec in recs_rep.itertuples():
            reps_dict.setdefault(rec.Index[0], []).append(rec.Index)

        # every group with reference records, its repeat records possibly none (the reference alone)
        pairs = {key: (refs_dict[key], reps_dict.get(key, [])) for key in refs_dict}

        # to_dataframe(ref) keeps only the groups with a reference record: the others are found in all the records
        groups = self.df.index.get_level_values(0).unique()
        left_out = [str(key) for key in groups if key not in refs_dict]
        if left_out:
            print(f'NOTE: {len(left_out)} of {len(groups)} groups have no record on the reference date {ref} and are '
                  f'left out: {", ".join(left_out[:5])}{", ..." if len(left_out) > 5 else ""}')

        return pairs

    def _alignment_refs(self, refs: list, reps: list) -> dict:
        """
        The reference record every repeat record of a group (burst or scene) is processed on.

        The polarizations of a date share one geometry: the records of a date are grouped by the mission's _date_groups,
        and every record of a date group takes the reference record of the group's defining polarization (the co-pol; a
        cross-pol alone on its date defines its own group). So a polarization that the reference date lacks is processed on
        the reference date's co-pol record. A transform calls it before it touches the target.

        Parameters
        ----------
        refs, reps : list of tuple
            The reference and the repeat records of the group, a value of get_repref().

        Returns
        -------
        dict
            The reference record of each repeat record.

        Raises
        ------
        ValueError
            The reference date has no record of a repeat date's defining polarization.

        Examples
        --------
        >>> refs, reps = s1.get_repref('2024-07-03')['095_202699_IW2']
        >>> s1._alignment_refs(refs, reps)[reps[0]]
        """
        from .utils_satellite import short_id_list

        def date_of(item):
            """The date of a record.

            >>> date_of(refs[0])
            """
            return str(self.get_record(item[-1]).startTime.iloc[0].date())

        ref_of_pol = {}
        for ref in refs:
            ref_of_pol.setdefault(ref[1], ref)
        out, missing = {}, {}
        for group in self._date_groups(reps, self.df.loc[[refs[0][0]]]):
            pol = group[0][1]
            if pol in ref_of_pol:
                out.update({item: ref_of_pol[pol] for item in group})
            else:
                missing.setdefault(pol, set()).add(date_of(group[0]))
        if missing:
            pol, dates = next(iter(missing.items()))
            raise ValueError(f'ERROR: {refs[0][0]}: the reference date {date_of(refs[0])} has no {pol} record for the repeat '
                             f'dates {short_id_list(sorted(dates))}.')
        return out

    def _bbox_groups(self, refrep_dict: dict, footprints: list, bbox: tuple, bbox_given, margin: float = 0.0,
                     debug: bool = False) -> dict:
        """
        The groups (bursts or scenes) whose footprint meets the bbox. A transform calls it before it touches the target, so a
        wrong bbox removes no results.

        One frame: the footprints are read in one window (footprint_window on the set), and each is moved by whole turns next
        to the bbox's centre (unwrap_lon of its own centre).

        Parameters
        ----------
        refrep_dict : dict
            The groups of get_repref().
        footprints : list
            The footprint polygon of the reference record of each group, in the order of refrep_dict.
        bbox : tuple
            The bbox in its canonical frame (insardev_toolkit.utils_grid.normalize_bbox).
        bbox_given : list or tuple
            The bbox as the user wrote it, for the error text.
        margin : float, optional
            The distance in degrees of latitude up to which a footprint beside the bbox meets it. Default is 0.
        debug : bool, optional
            Print a NOTE with the groups left out. Default is False.

        Returns
        -------
        dict
            The groups of refrep_dict that the bbox meets.

        Raises
        ------
        ValueError
            The bbox meets no footprint.

        Examples
        --------
        >>> refreps = s1.get_repref('2024-07-03')
        >>> footprints = [s1.get_record(refs[0][-1]).geometry.iloc[0] for refs, _ in refreps.values()]
        >>> s1._bbox_groups(refreps, footprints, (13.0, 47.0, 13.2, 47.1), [13.0, 47.0, 13.2, 47.1])
        """
        import numpy as np
        from shapely import affinity
        from shapely.geometry import box
        from insardev_toolkit.utils_grid import footprint_window, unwrap_lon

        unit = 'scenes' if self.df.index.names[0].lower().startswith('scene') else 'bursts'
        # the same distance in longitude at the bbox's latitude farthest from the equator
        dx = margin / np.cos(np.radians(min(max(abs(bbox[1]), abs(bbox[3])), 85.0)))
        area = box(bbox[0] - dx, bbox[1] - margin, bbox[2] + dx, bbox[3] + margin)
        centre = 0.5 * (bbox[0] + bbox[2])
        skipped = []
        for key, footprint in zip(refrep_dict, footprint_window(footprints)):
            middle = 0.5 * (footprint.bounds[0] + footprint.bounds[2])
            turns = round((unwrap_lon(middle, centre) - middle) / 360.0)
            if not affinity.translate(footprint, xoff=360.0 * turns).intersects(area):
                skipped.append(key)
        if len(skipped) == len(refrep_dict):
            raise ValueError(f'ERROR: bbox {bbox_given} does not overlap any of the {len(refrep_dict)} {unit}.')
        if skipped and debug:
            print(f'NOTE: bbox does not overlap {len(skipped)} of {len(refrep_dict)} {unit}, skipped: {", ".join(skipped)}.')
        return {key: value for key, value in refrep_dict.items() if key not in skipped}

    def _record_key(self, item: tuple) -> str:
        """'date polarization' of a record of get_repref(): what a stack holds once.

        >>> s1._record_key(refs[0])
        """
        return f'{self.get_record(item[-1]).startTime.iloc[0].date()} {item[1]}'

    @staticmethod
    def _complete_metadata(folder: str) -> dict | None:
        """
        The metadata of a date folder, or None when it is incomplete: its zarr.json is consolidated after its data is written.

        >>> Satellite._complete_metadata('stack/095_202699_IW2/S1A_IW2_SLC__1SDV_20240703')
        """
        import json
        import os

        metafile = os.path.join(folder, 'zarr.json')
        if not os.path.exists(metafile):
            return None
        with open(metafile) as f:
            metadata = json.load(f)
        return metadata if metadata.get('consolidated_metadata') else None

    @staticmethod
    def _stored_records(group_dir: str) -> dict:
        """
        The folders of the complete records in a group directory, by 'date polarization' (_record_key).

        Parameters
        ----------
        group_dir : str
            The directory of a group (burst or scene), finished or not.

        Returns
        -------
        dict
            The folder name of every record.

        Examples
        --------
        >>> s1._stored_records('stack/095_202699_IW2')
        """
        import os

        out = {}
        for name in sorted(entry.name for entry in os.scandir(group_dir) if entry.is_dir()):
            if name in ('transform', 'conversion'):
                continue
            metadata = Satellite._complete_metadata(os.path.join(group_dir, name))
            if metadata is None:
                continue
            out[f"{metadata['attributes']['startTime'][:10]} {metadata['attributes']['polarization']}"] = name
        return out

    def _missing_records(self, refreps: list, target: str) -> list:
        """
        The records of every group (burst or scene) that the target does not hold, in the order of reps + refs.

        A record is a date and a polarization: a product processed again under another name is the same record. A finished
        group (its folder holds zarr.json) holds the records that have a folder in it, and only the others are missing; of a group
        that is not finished every record is. Nothing else of the target is read. One NOTE counts the finished groups and the
        records they lack.

        Parameters
        ----------
        refreps : list
            (reference records, repeat records) per group, the values of get_repref().
        target : str
            The output directory.

        Returns
        -------
        list of tuple
            (reference records, repeat records, missing records) per group.

        Raises
        ------
        ValueError
            The metadata file of a group is empty.

        Examples
        --------
        >>> s1._missing_records(list(s1.get_repref('2024-07-03').values()), 'stack')
        """
        import os
        from insardev_toolkit.utils_files import exists

        out, finished, lacking = [], 0, 0
        for refs, reps in refreps:
            missing = reps + refs
            group_dir = os.path.join(target, refs[0][0])
            metafile = os.path.join(group_dir, 'zarr.json')
            if exists(metafile, again='run the processing'):
                held = self._stored_records(group_dir)
                missing = [item for item in missing if self._record_key(item) not in held]
                finished += 1
                lacking += len(missing)
            out.append((refs, reps, missing))
        if finished:
            print(f'NOTE: {finished} finished group(s) kept, {lacking} missing record(s) to add to them.')
        return out

    def _group_outdir(self, group: str, missing: list, target: str) -> str:
        """
        The directory a transform writes the missing records of a group to, without what a stopped call left incomplete.

        A group without zarr.json is removed, and processed as a new one. In a finished group a date folder without its final
        zarr.json is removed (_complete_metadata).

        Parameters
        ----------
        group : str
            The name of the group.
        missing : list of tuple
            Its missing records (_missing_records).
        target : str
            The output directory.

        Returns
        -------
        str or None
            The directory; None: the group is finished and holds every record.

        Examples
        --------
        >>> s1._group_outdir('095_202699_IW2', missing, 'stack')
        """
        import json
        import os
        import shutil

        group_dir = os.path.join(target, group)
        if not os.path.exists(group_dir):
            return group_dir
        assert os.path.isdir(group_dir), f'ERROR: {group} exists but is not a directory'
        metafile = os.path.join(group_dir, 'zarr.json')
        if not os.path.exists(metafile):
            print(f'NOTE: {group} incomplete. Removing...')
            shutil.rmtree(group_dir)
            return group_dir
        folders = {entry.name for entry in os.scandir(group_dir) if entry.is_dir()}
        for name in sorted(folders - {'transform'}):
            if self._complete_metadata(os.path.join(group_dir, name)) is None:
                print(f'NOTE: {group}/{name} incomplete. Removing...')
                shutil.rmtree(os.path.join(group_dir, name))
                folders.remove(name)
        if missing:
            return group_dir
        # the metadata of the group lists its folders: written again when a stopped call or the user changed them
        with open(metafile) as f:
            listed = json.load(f).get('consolidated_metadata', {}).get('metadata', {})
        if {name for name in listed if '/' not in name} != folders:
            self.consolidate_metadata(group_dir)
        return None

    def _clean_other_groups(self, refreps: list, target: str):
        """
        Remove the dates that a stopped call left incomplete in the finished groups that this call does not process: the
        metadata of the target, written again at the end of the call, would list them. Only a zarr group without its
        consolidated metadata is such a date; every other folder stays, as the arrays of a burst that insardev saved.

        Parameters
        ----------
        refreps : list
            The groups of the call (_missing_records).
        target : str
            The output directory.

        Examples
        --------
        >>> s1._clean_other_groups(refreps, 'stack')
        """
        import json
        import os
        import shutil
        from glob import escape, glob

        groups = {refs[0][0] for refs, *_ in refreps}
        for metafile in sorted(glob(os.path.join(escape(target), '*', '*', 'zarr.json'))):
            folder = os.path.dirname(metafile)
            group_dir, name = os.path.split(folder)
            group = os.path.basename(group_dir)
            if group in groups or not os.path.exists(os.path.join(group_dir, 'zarr.json')):
                continue
            with open(metafile) as f:
                metadata = json.load(f)
            if metadata['node_type'] == 'group' and not metadata.get('consolidated_metadata'):
                print(f'NOTE: {group}/{name} incomplete. Removing...')
                shutil.rmtree(folder)
                self.consolidate_metadata(group_dir)

    def _skip_group(self, outdir: str, missing: list) -> bool:
        """
        Remove what a call wrote for a group without a valid output cell: all of a new group, only the call's records of a
        finished one.

        Parameters
        ----------
        outdir : str
            The directory of the group.
        missing : list of tuple
            The records of the call (_missing_records).

        Returns
        -------
        bool
            Whether the group stays in the target: it was finished before.

        Examples
        --------
        >>> s1._skip_group('stack/095_202699_IW2', missing)
        """
        import os
        import shutil

        finished = os.path.exists(os.path.join(outdir, 'zarr.json'))
        folders = [os.path.join(outdir, os.path.basename(item[-1])) for item in missing] if finished else [outdir]
        for folder in folders:
            if os.path.isdir(folder):
                shutil.rmtree(folder)
        return finished

    def julian_to_datetime(self, julian_timestamp: float) -> pd.Timestamp:
        """
        Convert Julian timestamp to datetime.

        Parameters
        ----------
        julian_timestamp : float
            Timestamp in format YYYYDOY.FRACTION, e.g., 2023040.1484139557
            where YYYY is year, DOY is day of year, and FRACTION is fractional day.

        Returns
        -------
        pd.Timestamp
            Converted datetime.

        Examples
        --------
        >>> stack.julian_to_datetime(2023040.5)
        Timestamp('2023-02-10 12:00:00')
        """
        import pandas as pd

        year = int(julian_timestamp / 1000)
        doy = int(julian_timestamp % 1000)
        fraction = julian_timestamp - int(julian_timestamp)

        base_date = pd.Timestamp(f"{year}-01-01")
        date = base_date + pd.Timedelta(days=doy) + pd.Timedelta(days=fraction)

        return date

    def dem_datum(self) -> str:
        """
        Get the vertical datum of the DEM: 'EGM2008', 'EGM96' or 'ellipsoid'.

        Resolved once per DEM by insardev_toolkit utils_geoid.dem_datum(): the datum the DEM declares, the tile names
        of older toolkit downloads, otherwise EGM2008 with a warning. The DEM height plus the geoid height of this
        datum is the WGS84 ellipsoidal height of the processing.

        Returns
        -------
        str
            The vertical datum.
        """
        if self.DEM is None:
            raise ValueError('ERROR: DEM is not specified.')
        cached = getattr(self, '_dem_datum', None)
        if cached is None or cached[0] is not self.DEM:
            from insardev_toolkit import utils_geoid
            self._dem_datum = cached = (self.DEM, utils_geoid.dem_datum(self.DEM))
        return cached[1]

    def get_geoid(self, grid: xr.DataArray | xr.Dataset = None) -> xr.DataArray:
        """
        Get the geoid heights of the DEM's vertical datum (dem_datum()).

        Parameters
        ----------
        grid : xarray array or dataset, optional
            Interpolate geoid heights on the grid (its lat and lon coordinates). Default is the DEM grid (get_dem()).

        Returns
        -------
        xr.DataArray
            Geoid heights in meters.

        Notes
        -----
        The NGA EGM2008 and EGM96 grids of insardev_toolkit, cubic B-spline (utils_geoid.geoid_height()).
        """
        import xarray as xr
        from insardev_toolkit import utils_geoid
        if grid is None:
            grid = self.get_dem()
        lat, lon = grid.lat.values, grid.lon.values
        values = utils_geoid.geoid_height(lat, lon, self.dem_datum(), grid=True)
        return xr.DataArray(values, coords={'lat': lat, 'lon': lon}, dims=('lat', 'lon'), name='geoid')

    def get_dem(self, geometry: gpd.GeoDataFrame = None, buffer_degrees: float = 0):
        """
        Load and preprocess digital elevation model (DEM) data.

        The geometry is one continuous geometry: with none, the footprints of the records as one set
        (insardev_toolkit.utils_grid.footprint_window), so a scan across 180 degrees is one window; a given geometry in its
        canonical frame (utils_grid.normalize_geometry: a split at 180 joined, continuous longitudes as written; a geometry
        in a projected CRS as it is). The buffer is added to that geometry, and the crop reads its bounds in the DEM's frame
        (-180..180 or 0..360).

        Parameters
        ----------
        geometry : geopandas.GeoDataFrame, optional
            The geometry of the area to crop the DEM.
        buffer_degrees : float, optional
            The buffer in degrees to add to the geometry.

        Returns
        -------
        xarray.DataArray
            The DEM data array, its longitudes in the DEM's frame.
        """
        import xarray as xr
        import numpy as np
        import pandas as pd
        import os

        from insardev_toolkit import utils_grid

        if self.DEM is None:
            raise ValueError('ERROR: DEM is not specified.')

        # one continuous geometry: the records of the scan as ONE set, read in the window (-180..180 or 0..360) in which it
        # does not wrap; a given lon/lat geometry in its canonical frame (a split at 180 joined, continuous longitudes as
        # written); a geometry in a projected CRS is continuous by construction and goes to get_bounds as it is
        if geometry is None:
            geometry = utils_grid.footprint_window(self.df.geometry)
        elif not getattr(getattr(geometry, 'crs', None), 'is_projected', False):
            geometry = utils_grid.normalize_geometry(geometry)

        if isinstance(self.DEM, xr.Dataset):
            ortho = self.DEM[list(self.DEM.data_vars)[0]]
        elif isinstance(self.DEM, xr.DataArray):
            ortho = self.DEM
        elif isinstance(self.DEM, str):
            # NetCDF4 grid or VRT of NetCDF4 tiles, opened lazily through h5py
            from insardev_toolkit import utils_tiles
            ortho = utils_tiles.open_dem(self.DEM)
        else:
            raise ValueError('ERROR: argument is not an Xarray object and it is not a file name')
        ortho = ortho.transpose('lat', 'lon')

        # Unique indices required for interpolation
        lat_index = pd.Index(ortho.coords['lat'])
        lon_index = pd.Index(ortho.coords['lon'])
        duplicates = lat_index[lat_index.duplicated()].tolist() + lon_index[lon_index.duplicated()].tolist()
        assert len(duplicates) == 0, 'ERROR: DEM grid includes duplicated coordinates'

        # Crop to the geometry extent. The buffer is in degrees on purpose, so silence the
        # warning about buffering a geographic CRS.
        import warnings
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='.*geographic CRS.*')
            bounds = self.get_bounds(geometry.buffer(buffer_degrees))
        # the bounds in the canonical frame of the continuous geometry; the crop reads them in the DEM's frame (-180..180
        # or 0..360). The same crop rule as the window readers: a bound on a pixel centre keeps that pixel
        from insardev_toolkit import utils_tiles
        ortho = utils_tiles.crop(ortho, (bounds[0], bounds[1], bounds[2], bounds[3]))

        ds = ortho.astype(np.float32).transpose('lat', 'lon').rename("dem")
        return self.spatial_ref(ds, 4326)

    def get_dem_wgs84ellipsoid(self, geometry: gpd.GeoDataFrame = None, buffer_degrees: float = 0.04):
        """
        Load DEM with the geoid correction of its vertical datum (heights relative to WGS84 ellipsoid).

        Parameters
        ----------
        geometry : geopandas.GeoDataFrame, optional
            The geometry of the area to crop the DEM.
        buffer_degrees : float, optional
            The buffer in degrees to add to the geometry.

        Returns
        -------
        xarray.DataArray
            WGS84 ellipsoid DEM data array (insardev_toolkit utils_geoid.ellipsoidal_height()).
        """
        from insardev_toolkit import utils_geoid
        ortho = self.get_dem(geometry, buffer_degrees)
        ds = utils_geoid.ellipsoidal_height(ortho, self.dem_datum()).rename("dem")
        return self.spatial_ref(ds, 4326)

    def _get_topo_llt(self, record_id: str, degrees: float, debug: bool = False):
        """
        Get the topography coordinates (lon, lat, z) for decimated DEM.

        Memory-efficient version reading the decimated window through h5py - never loads full DEM.
        Supports 200GB+ global DEMs referenced for all scenes/bursts, merged or as a VRT of tiles.

        Parameters
        ----------
        record_id : str
            Scene or burst identifier.
        degrees : float
            Number of degrees for decimation.
        debug : bool, optional
            Enable debug mode. Default is False.

        Returns
        -------
        numpy.ndarray
            Array containing the topography coordinates (lon, lat, z), NaN filtered. The longitudes are in the frame of the
            record's footprint (unwrap_lon about its centre), whatever the frame of the DEM.
        """
        import numpy as np

        from insardev_toolkit import utils_grid

        record = self.get_record(record_id)
        # the record's footprint, continuous (its rows read as one set in the window where they do not wrap)
        geometry = utils_grid.footprint_window(record.geometry)

        # Get bounds with buffer. The buffer is in degrees on purpose, so silence the
        # warning about buffering a geographic CRS.
        import warnings
        buffer_degrees = 0.04
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='.*geographic CRS.*')
            bounds = geometry.buffer(buffer_degrees).total_bounds  # [minx, miny, maxx, maxy]
        lon_min, lat_min, lon_max, lat_max = bounds
        # the centre of the footprint: the points are returned in its frame
        west, _, east, _ = geometry.total_bounds
        centre = 0.5 * (float(west) + float(east))

        # Open DEM file directly (never loads full array!); a missing file is reported by the reader
        dem_path = self.DEM
        if not isinstance(dem_path, str):
            raise ValueError(f'DEM path must be a file name: {dem_path}')
        from insardev_toolkit import utils_tiles

        # Compute decimation factor
        dem_res = utils_tiles.dem_step(dem_path)[0]
        dec_factor = max(1, int(np.round(degrees / dem_res)))

        # Strided read: only keeps every dec_factor-th point (decimated read - memory efficient!)
        window = utils_tiles.read_dem(dem_path, (lon_min, lat_min, lon_max, lat_max), stride=dec_factor)
        if window is None:
            raise ValueError(f'DEM does not cover bounds: {bounds}')
        z_vals, lat_vals, lon_vals = window
        # the window is read in the DEM's frame (-180..180 or 0..360): its longitudes moved by whole turns into the record's
        # frame, so that every consumer (the ECEF conversion, the footprint tests) sees one frame
        lon_vals = utils_grid.unwrap_lon(lon_vals, centre)

        if debug:
            print(f'DEBUG: DEM decimation factor={dec_factor}, decimated region={z_vals.shape[0]}x{z_vals.shape[1]}')

        # DEM heights -> WGS84 ellipsoid: the geoid of the DEM's vertical datum at the points (no DEM-size geoid array);
        # the dtype is the one utils_geoid.ellipsoidal_height() gives the heights
        from .utils_satellite import _dem_plus_geoid
        lon_grid, lat_grid = np.meshgrid(lon_vals, lat_vals)
        dtype = np.result_type(z_vals.dtype, np.float32) if np.issubdtype(z_vals.dtype, np.floating) else np.float32
        z_wgs84 = _dem_plus_geoid(np.array(z_vals, dtype=dtype), lat_grid, lon_grid, self.dem_datum()).ravel()

        # Build topo_llt array
        topo_llt = np.column_stack([
            lon_grid.ravel(),
            lat_grid.ravel(),
            z_wgs84
        ])
        del lon_grid, lat_grid, z_vals, z_wgs84, lat_vals, lon_vals

        # Filter out NaN elevation values
        valid_mask = ~np.isnan(topo_llt[:, 2])
        result = topo_llt[valid_mask].astype(np.float64)
        del topo_llt, valid_mask

        if debug:
            print(f'DEBUG: topo_llt points={len(result)}')

        return result

    def geocode(self, transform: xr.Dataset, data: xr.DataArray,
                resolution: tuple[float, float] = None) -> xr.DataArray:
        """
        Perform geocoding from radar to projected coordinates using inverse transform.

        The inverse transform has coords (y, x) and vars (rng, azi, ele).
        Uses cv2.remap with Lanczos interpolation directly on the inverse maps.

        Parameters
        ----------
        transform : xarray.Dataset
            The inverse transform with coords (y, x) and vars (rng, azi, ele).
        data : xarray.DataArray
            Grid(s) in radar coordinates (a, r).
        resolution : tuple[float, float], optional
            Output resolution (dy, dx) in meters. If None, uses transform resolution.

        Returns
        -------
        xarray.DataArray
            The geocoded grid(s) in projected coordinates (y, x).
        """
        import cv2
        import xarray as xr
        import numpy as np

        # get transform arrays - inverse transform has coords (y, x), vars (azi, rng)
        trans_azi = transform.azi.values  # 2D: (n_y, n_x)
        trans_rng = transform.rng.values  # 2D: (n_y, n_x)
        out_y = transform.y.values  # 1D
        out_x = transform.x.values  # 1D

        # get data arrays - data is in radar coords (a, r)
        data_vals = data.values
        coord_a = data.a.values
        coord_r = data.r.values

        # Convert transform azi/rng to fractional radar indices
        # inv_map_a[i,j] = row index in radar data, inv_map_r[i,j] = col index
        inv_map_a = ((trans_azi - coord_a[0]) / (coord_a[1] - coord_a[0])).astype(np.float32)
        inv_map_r = ((trans_rng - coord_r[0]) / (coord_r[1] - coord_r[0])).astype(np.float32)

        n_y, n_x = inv_map_a.shape
        OPENCV_MAX = 32766  # cv2.remap requires dimensions < 32767

        # Use cv2.remap with Lanczos to sample radar data at inverse map coordinates
        # map_r is x (column), map_a is y (row) in source image
        if n_x <= OPENCV_MAX:
            # Direct remap - no chunking needed
            if np.iscomplexobj(data_vals):
                grid_proj_re = cv2.remap(data_vals.real.astype(np.float32), inv_map_r, inv_map_a,
                                         interpolation=cv2.INTER_LANCZOS4,
                                         borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
                grid_proj_im = cv2.remap(data_vals.imag.astype(np.float32), inv_map_r, inv_map_a,
                                         interpolation=cv2.INTER_LANCZOS4,
                                         borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
                grid_proj = (grid_proj_re + 1j * grid_proj_im).astype(data.dtype)
            else:
                grid_proj = cv2.remap(data_vals.astype(np.float32), inv_map_r, inv_map_a,
                                      interpolation=cv2.INTER_LANCZOS4,
                                      borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
        else:
            # Chunked remap - split x dimension into minimal equal chunks
            n_chunks = (n_x + OPENCV_MAX - 1) // OPENCV_MAX
            x_indices = np.arange(n_x)
            chunk_indices = np.array_split(x_indices, n_chunks)

            if np.iscomplexobj(data_vals):
                grid_proj = np.empty((n_y, n_x), dtype=data.dtype)
                data_re = data_vals.real.astype(np.float32)
                data_im = data_vals.imag.astype(np.float32)
                for idx in chunk_indices:
                    x_slice = slice(idx[0], idx[-1] + 1)
                    re_chunk = cv2.remap(data_re, inv_map_r[:, x_slice], inv_map_a[:, x_slice],
                                         interpolation=cv2.INTER_LANCZOS4,
                                         borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
                    im_chunk = cv2.remap(data_im, inv_map_r[:, x_slice], inv_map_a[:, x_slice],
                                         interpolation=cv2.INTER_LANCZOS4,
                                         borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
                    grid_proj[:, x_slice] = (re_chunk + 1j * im_chunk).astype(data.dtype)
                del data_re, data_im
            else:
                grid_proj = np.empty((n_y, n_x), dtype=np.float32)
                data_f32 = data_vals.astype(np.float32)
                for idx in chunk_indices:
                    x_slice = slice(idx[0], idx[-1] + 1)
                    grid_proj[:, x_slice] = cv2.remap(data_f32, inv_map_r[:, x_slice], inv_map_a[:, x_slice],
                                                      interpolation=cv2.INTER_LANCZOS4,
                                                      borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
                del data_f32

        coords = {'y': out_y, 'x': out_x}
        return xr.DataArray(grid_proj, coords=coords, dims=['y', 'x']).rename(data.name)

    def get_transform(self, outdir: str, scene: str = None) -> xr.Dataset:
        """
        Retrieve the inverse transform data.

        The inverse transform has coords (y, x) and vars (rng, azi, ele, look_E, look_N, look_U).
        For each projected pixel, stores the corresponding radar coordinates and look vectors.

        Parameters
        ----------
        outdir : str
            Output directory containing transform zarr.
        scene : str, optional
            Scene/burst name (not used, kept for API compatibility).

        Returns
        -------
        xarray.Dataset
            An xarray dataset with the transform data.
        """
        import xarray as xr
        import numpy as np
        import os

        ds = xr.open_zarr(store=os.path.join(outdir, 'transform'),
                         consolidated=True,
                         zarr_format=3,
                         chunks='auto')
        # variables are stored as int32 with _FillValue and scale_factor
        # inverse transform has vars (rng, azi, ele)
        for v in ('rng', 'azi', 'ele'):
            if v not in ds:
                continue
            fill_value = ds[v].attrs.get('_FillValue')
            scale_factor = ds[v].attrs.get('scale_factor', 1.0)
            if fill_value is not None:
                # xarray didn't decode - apply manually
                data = ds[v].astype('float32')
                data = data.where(ds[v] != fill_value)
                ds[v] = data * scale_factor
            else:
                # xarray already decoded - ensure float32 and mask extreme values
                data = ds[v].astype('float32')
                ds[v] = data.where(np.abs(data) < 1e8)
        return ds
