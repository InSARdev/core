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


class Envisat(Esa_transform):
    """
    Envisat ASAR IMS (SLC) data manager and preprocessor.

    Scans the crops that insardev_toolkit `ESA.download` stores (`ENV_<track>_<slot>_<swath>/ENV_*_<pol>.N1`, the slot the
    one that holds the scene's frame, 18 x (frame // 18) + 9; the precise orbit embedded) into records, one per date and
    polarization, with their baselines and Doppler centroids, and transforms them to the geocoded zarr stack (transform): each
    date from its zero-Doppler image geometry, demodulated about its Doppler centroid for the interpolation.

    Usage
    -----
    >>> from insardev_pygmtsar import Envisat
    >>> envisat = Envisat('/path/to/data', DEM='/path/to/dem.vrt')
    >>> envisat.to_dataframe()
    >>> envisat.plot()
    >>> envisat.transform('/path/to/stack', ref='2007-08-13')
    """
    import pandas as pd
    import xarray as xr

    # Class variables
    datadir: str | None = None
    DEM: str | xr.DataArray | xr.Dataset | None = None
    df: pd.DataFrame | None = None

    # the folders: ENV_<track>_<slot>_<swath>, the slot that holds the scene's frame, 18 x (frame // 18) + 9
    # (e.g. ENV_399_2781_IS2, ESA._path)
    pattern_prefix: str = 'ENV_[0-9][0-9][0-9]_[0-9][0-9][0-9][0-9]_IS[1-7]'
    # the files: ENV_<track>_<frame>_<swath>_<yyyymmdd>_<pol>.N1, the code of the scene index (ESA._parse_code)
    pattern_file: str = 'ENV_*_[HV][HV].N1'
    _label: str = 'Envisat'
    _mission: str = 'ENVISAT'

    def info(self) -> dict:
        """
        Get summary information about the Envisat dataset.

        Returns
        -------
        dict
            Dataset information: number of records and dates, the date range, the tracks and the polarizations.

        Examples
        --------
        >>> envisat.info()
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
