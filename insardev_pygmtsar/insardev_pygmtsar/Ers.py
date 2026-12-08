# ----------------------------------------------------------------------------
# insardev_pygmtsar
#
# This file is part of the InSARdev project: https://github.com/AlexeyPechnikov/InSARdev
#
# Copyright (c) 2026, Alexey Pechnikov
#
# See the LICENSE file in the insardev_pygmtsar directory for license terms.
# ----------------------------------------------------------------------------
from .Esa_transform import Esa_transform


class Ers(Esa_transform):
    """
    ERS-1 and ERS-2 SAR IMS (SLC, Envisat format) data manager and preprocessor.

    Scans the crops that insardev_toolkit `ESA.download` stores (`ERS_<track>_<slot>_<swath>/ER1_*_<pol>.E1` and
    `ER2_*_<pol>.E2`, the slot the one that holds the scene's frame, 18 x (frame // 18) + 9; the precise orbit embedded; the
    ERS-1 and ERS-2 dates of a 35-day track share the folder, so one group holds both; the scenes of the other phases lie in
    their satellite's own folder, `ER1_<phase><track>_<slot>_<swath>` or `ER2_<phase><track>_<slot>_<swath>`) into records,
    one per date and polarization, with their mission, baselines and Doppler centroids, and transforms them to the geocoded
    zarr stack (transform): each date from its zero-Doppler image geometry, demodulated about its Doppler centroid for the
    interpolation.

    Usage
    -----
    >>> from insardev_pygmtsar import Ers
    >>> ers = Ers('/path/to/data', DEM='/path/to/dem.vrt')
    >>> ers.to_dataframe()
    >>> ers.plot()
    >>> ers.transform('/path/to/stack', ref='1995-10-29')
    """
    import pandas as pd
    import xarray as xr

    # Class variables
    datadir: str | None = None
    DEM: str | xr.DataArray | xr.Dataset | None = None
    df: pd.DataFrame | None = None

    # the folders (ESA._path), the slot the one that holds the scene's frame, 18 x (frame // 18) + 9:
    # ERS_<track>_<slot>_<swath> of the 35-day phases, shared by both satellites (e.g. ERS_399_2781_IS2), and the satellite's
    # own ER1_<phase><track>_<slot>_<swath> or ER2_<phase><track>_<slot>_<swath> of the other phases, a phase letter before a
    # 4-digit track (e.g. ER2_B0022_2673_IS2)
    pattern_prefix: tuple = ('ERS_[0-9][0-9][0-9]_[0-9][0-9][0-9][0-9]_IS[1-7]',
                             'ER[12]_[A-Z][0-9][0-9][0-9][0-9]_[0-9][0-9][0-9][0-9]_IS[1-7]')
    # the files: ER1_..._<pol>.E1 and ER2_..._<pol>.E2, the codes of the scene index (ESA._parse_code)
    pattern_file: str = 'ER[12]_*_[HV][HV].E[12]'
    _label: str = 'ERS'
    # the fallback: the records carry each date's mission (ERS-1 or ERS-2)
    _mission: str = 'ERS'

    def info(self) -> dict:
        """
        Get summary information about the ERS dataset.

        Returns
        -------
        dict
            Dataset information: number of records and dates, the date range, the tracks and the polarizations.

        Examples
        --------
        >>> ers.info()
        """
        if self.df is None or len(self.df) == 0:
            return {'error': 'No data loaded'}

        dates = self.df.startTime.dt.date.unique()
        paths = self.df.pathNumber.unique() if 'pathNumber' in self.df.columns else []
        pols = self.df.index.get_level_values(1).unique().tolist()

        return {
            'n_scenes': len(self.df),
            'n_dates': len(dates),
            'date_range': (str(min(dates)), str(max(dates))),
            'paths': list(paths),
            'polarizations': pols,
        }
