# ----------------------------------------------------------------------------
# insardev_pygmtsar
#
# This file is part of the InSARdev project: https://github.com/AlexeyPechnikov/InSARdev
#
# Copyright (c) 2026, Alexey Pechnikov
#
# See the LICENSE file in the insardev_pygmtsar directory for license terms.
# ----------------------------------------------------------------------------
from .Satellite import Satellite


class Esa_slc(Satellite):
    """
    Envisat-format SLC data manager (Envisat ASAR IMS, and ERS-1 / ERS-2 SAR IMS) - scans a directory for the crops that
    insardev_toolkit `ESA.download` stores. The mission class (Envisat or Ers) sets the folder and file patterns and the
    label.
    """
    import xarray as xr

    # set by the mission class: the folder pattern (e.g. ENV_399_2781_IS2; a tuple when the mission's folders have several
    # forms, Ers), the file pattern inside it, and the mission name of the NOTE and the refusal
    pattern_prefix: str | tuple
    pattern_file: str
    _label: str

    def __init__(self, datadir: str, DEM: str | xr.DataArray | xr.Dataset | None = None):
        """
        Scan a directory for Envisat-format crops and build the records.

        The layout is the one insardev_toolkit `ESA.download` stores: `<folder>/<code>.<N1|E1|E2>`, the folder such as
        `ENV_399_2781_IS2` and the code `<ENV|ER1|ER2>_<track>_<frame>_<swath>_<yyyymmdd>_<pol>` (utils_esa). One record per file
        (date and polarization); the precise orbit is embedded in the crop, so the record's 'orbit' is the file itself. The
        column 'pathNumber' is the track, 'frameNumber' the frame, 'subswath' the swath (such as IS2), 'frequency' the range
        bandwidth in whole MHz (|chirp slope| x pulse duration, rounded), 'doppler' the date's Doppler centroid at mid swath in
        Hz (the DOP CENTROID COEFFS ADS, utils_esa.esa_doppler; the image is focused at zero Doppler, the centroid is that of its
        azimuth spectrum), 'doppler_bandwidth' the processed azimuth (Doppler) bandwidth of the focused product in Hz (the MAIN
        PROCESSING PARAMS ADS, utils_esa.esa_azimuth_bandwidth; the range bandwidth is 'frequency'), and the geometry the footprint of the crop's GEOLOCATION GRID tie points (utils_esa.esa_footprint).
        The column 'mission' is the record's own, from the file: ENVISAT (.N1), ERS-1 (.E1) or ERS-2 (.E2), so one ERS group
        holds both satellites. The ERS-2 records from 2001-01-15 (the gyroscope failures, decision D-E) are accepted and
        counted in one WARNING line: their Doppler centroid is large and their alignment to other dates may fail.

        Parameters
        ----------
        datadir : str
            Directory containing the crops in subdirectories like ENV_399_2781_IS2/.
        DEM : str or xarray, optional
            Path to DEM file or DEM DataArray.

        Raises
        ------
        ValueError
            No crop files.

        Examples
        --------
        >>> Envisat('raw/esa_envisat_wells', DEM='raw/esa_envisat_wells/dem.vrt')
        """
        import os
        from glob import glob
        from datetime import timedelta
        import pandas as pd
        import geopandas as gpd
        from insardev_toolkit.utils_files import exists
        from .utils_esa import esa_prm, esa_timing, esa_doppler, esa_azimuth_bandwidth, esa_footprint

        self.datadir = datadir
        # a DEM file name is resolved here once: a dem.nc that the downloader replaced by dem.vrt is read from
        # the VRT, and the note about it prints in this process, not in every worker
        if isinstance(DEM, str):
            from insardev_toolkit import utils_tiles
            DEM = utils_tiles.resolve(DEM)
        self.DEM = DEM
        # its vertical datum as well (dem_datum()): a DEM without one warns here, and a DEM of a vertical datum that
        # is not supported, or mixing providers, raises before any processing
        if DEM is not None:
            self.dem_datum()

        patterns = (self.pattern_prefix,) if isinstance(self.pattern_prefix, str) else tuple(self.pattern_prefix)
        files = []
        for prefix in sorted({prefix for pattern in patterns for prefix in glob(pattern, root_dir=self.datadir)}):
            for name in sorted(glob(self.pattern_file, root_dir=os.path.join(self.datadir, prefix))):
                files.append((prefix, os.path.join(self.datadir, prefix, name)))
        if len(files) == 0:
            raise ValueError(f'No {self._label} files found in {datadir} subdirectories matching '
                             + ' or '.join(f'{pattern}/{self.pattern_file}' for pattern in patterns))
        # an empty file raises before any file is read
        for _, path in files:
            exists(path)

        # the mission of a record from its file (utils_esa: the scene index's code)
        missions = {'.N1': 'ENVISAT', '.E1': 'ERS-1', '.E2': 'ERS-2'}
        records = []
        for prefix, path in files:
            prm = esa_prm(path)
            timing = esa_timing(path)
            records.append({
                'sceneId': prefix,
                'polarization': prm['polarization'],
                'scene': os.path.splitext(os.path.basename(path))[0],
                # the first line's time, to the whole second
                'startTime': timing['day'] + timedelta(seconds=int(timing['start'])),
                'path': path,
                # the precise orbit is embedded in the crop
                'orbit': path,
                'pathNumber': int(prm['track']),
                'frameNumber': int(prm['frame']),
                'subswath': prm['subswath'],
                'flightDirection': prm['orbdir'],
                'lookDirection': prm['lookdir'],
                'mission': missions[os.path.splitext(path)[1]],
                'band': 'C',
                'frequency': int(round(abs(prm['chirp_slope']) * prm['pulse_dur'] / 1e6)),
                # the ADS centroid at mid swath (sample num_rng_bins // 2), Hz
                'doppler': float(esa_doppler(path, [prm['num_rng_bins'] // 2])['centroid'][0]),
                # the processed azimuth bandwidth of the focused product, Hz (MAIN PROCESSING PARAMS ADS)
                'doppler_bandwidth': esa_azimuth_bandwidth(path),
                'geometry': esa_footprint(path)
            })

        df = pd.DataFrame(records)
        df = gpd.GeoDataFrame(df, geometry='geometry', crs=4326) \
            .sort_values(by=['sceneId', 'polarization', 'scene']) \
            .set_index(['sceneId', 'polarization', 'scene'])

        print(f'NOTE: Loaded {len(df)} {self._label} records.')
        # the ERS-2 records from the gyroscope failures (decision D-E): accepted, counted once per scan
        gyro = (df.mission == 'ERS-2') & (df.startTime >= pd.Timestamp('2001-01-15'))
        if gyro.any():
            print(f'WARNING: ERS-2 dates from 2001-01-15 (gyroscope failures): {int(gyro.sum())} of {len(df)} records; '
                  f'their Doppler centroid is large and their alignment to other dates may fail')
        self.df = df
        # a record attribute, placed before the geometry, which is kept last as the long field
        self.df.insert(self.df.columns.get_loc('geometry'), 'BPR', self.baselines())

    def _orbit_file(self, scene: str, record) -> str:
        """
        Return the file that holds the orbit of a scene from its record: the crop itself (its precise orbit is embedded).

        Parameters
        ----------
        scene : str
            Scene identifier.
        record : pandas.DataFrame
            The record of the scene (get_record).

        Returns
        -------
        str
            Path to the crop.

        Examples
        --------
        >>> envisat._orbit_file('ENV_399_2781_IS2_20070813_VV', envisat.get_record('ENV_399_2781_IS2_20070813_VV'))
        """
        return record['orbit'].iloc[0]

    def _check_orbit_file(self, path: str, scenes: list):
        """
        Check the orbit of a crop as the processing reads it (utils_esa.esa_orbit: the embedded precise orbit densified,
        which raises on an orbit that cannot be used).

        Parameters
        ----------
        path : str
            Path to the crop.
        scenes : list
            The scene identifiers of the records that use it.

        Raises
        ------
        ValueError
            No precise-orbit data set, or an orbit that does not cover the crop, has a gap or a state vector that is not finite.

        Examples
        --------
        >>> envisat._check_orbit_file('ENV_399_2781_IS2/ENV_399_2781_IS2_20070813_VV.N1', ['ENV_399_2781_IS2_20070813_VV'])
        """
        from .utils_esa import esa_orbit
        from insardev_toolkit.utils_files import exists

        # a crop emptied after the scan raises (utils_files.exists)
        exists(path)
        esa_orbit(path)

    def _make_scene(self, scene: str, mode: int = 2, debug: bool = False):
        """
        Extract PRM, orbit, and optionally SLC data for an Envisat-format crop.

        Parameters
        ----------
        scene : str
            Scene identifier.
        mode : int
            0 = PRM only, 2 = PRM + SLC data
        debug : bool
            Enable debug output.

        Returns
        -------
        tuple
            (PRM with orbit_df, orbit_df) if mode=0
            (prm_dict, orbit_df, slc_data, None) if mode=2
            Note: reramp_params is always None (no TOPS deramp)

        Examples
        --------
        >>> envisat._make_scene('ENV_399_2781_IS2_20070813_VV', mode=0)
        """
        from .utils_esa import esa_prm, esa_orbit, esa_slc
        from .PRM import PRM
        from insardev_toolkit.utils_files import exists

        record = self.get_record(scene)
        path = record['path'].iloc[0]
        # a scene file emptied after the scan raises (utils_files.exists)
        exists(path)

        prm_dict = esa_prm(path)
        orbit_df = esa_orbit(path)

        if mode == 0:
            prm = PRM()
            prm.set(**prm_dict)
            prm.orbit_df = orbit_df
            return prm, orbit_df

        slc_data = esa_slc(path)
        return prm_dict, orbit_df, slc_data, None
