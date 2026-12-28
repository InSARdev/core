# ----------------------------------------------------------------------------
# insardev_pygmtsar
#
# This file is part of the InSARdev project: https://github.com/AlexeyPechnikov/InSARdev
#
# Copyright (c) 2025, Alexey Pechnikov
#
# See the LICENSE file in the insardev_pygmtsar directory for license terms.
# ----------------------------------------------------------------------------
from .S1_gmtsar import S1_gmtsar
from .PRM import PRM
from insardev_toolkit.utils_pool import release_workers
import numpy as np


class S1_align(S1_gmtsar):
    import numpy as np
    import xarray as xr
    import pandas as pd

    def align_ref(self, burst: str, debug: bool = False, return_slc: bool = True,
                  box: tuple | None = None) -> tuple:
        """
        Process reference burst - extract PRM, orbit, and optionally deramped SLC.

        All data is returned in-memory, no files are written.

        Parameters
        ----------
        burst : str
            Burst identifier.
        debug : bool, optional
            Enable debug mode. Default is False.
        return_slc : bool, optional
            If True, load and return deramped SLC data. If False, only return PRM.
            Default is True.
        box : tuple, optional
            The radar coordinates the output reads (utils_satellite.transform_radar_box()): only their window of the
            SLC is read. Default is the whole burst.

        Returns
        -------
        tuple
            (prm, slc_deramped, reramp_params) or (prm, None, None) if return_slc=False
        """
        if return_slc:
            from .PRM import PRM
            prm_dict, orbit_df, slc_data, reramp_params = self._make_burst(burst, mode=2, box=box)
            prm = PRM()
            prm.set(**prm_dict)
            prm.orbit_df = orbit_df
            prm.calc_dop_orb(inplace=True, debug=debug)
            return prm, slc_data, reramp_params

        prm, orbit_df = self._make_burst(burst, mode=0, debug=debug)
        prm.calc_dop_orb(inplace=True, debug=debug)
        return prm, None, None

    def align_rep(self, burst_rep: str, burst_ref: str, prm_ref: "PRM",
                  degrees: float = 12.0/3600, debug: bool = False,
                  topo_llt: "np.ndarray | None" = None,
                  n_jobs: int | None = None, box: tuple | None = None) -> tuple:
        """
        Process and align secondary burst to reference.

        Returns deramped SLC (no alignment shift, no reramp) with alignment
        offsets stored in the PRM. The alignment and geocoding interpolations
        are merged into a single remap step during the transform phase,
        avoiding double interpolation.

        All data is returned in-memory, no files are written.

        Parameters
        ----------
        burst_rep : str
            Secondary burst identifier.
        burst_ref : str
            Reference burst identifier (used for DEM geometry).
        prm_ref : PRM
            Reference PRM object (from align_ref) with Doppler parameters.
        degrees : float, optional
            Degrees per pixel resolution for the coarse DEM. Default is 12.0/3600.
        debug : bool, optional
            Enable debug mode. Default is False.
        topo_llt : numpy.ndarray or None, optional
            Coarse DEM points (lon, lat, z) of the reference burst, to share them between the dates of one reference burst.
            None (default): they are read from the DEM at the degrees resolution.
        n_jobs : int or None, optional
            Number of parallel workers of the geometry offsets (SAT_llt2rat). None or -1 (default): all cores.
        box : tuple, optional
            The reference radar coordinates the output reads (utils_satellite.transform_radar_box()): only their window
            of the SLC, moved by the alignment offsets, is read. Default is the whole burst.

        Returns
        -------
        tuple
            (prm, slc_data, reramp_params) where:
            - prm: PRM object with orbit_df attached, alignment, and Doppler parameters
            - slc_data: Deramped SLC window as complex64 numpy array (no shift, no reramp)
            - reramp_params: dict with parameters for analytical reramp phase computation

        Examples
        --------
        >>> prm_ref, slc_ref, _ = stack.align_ref(burst_ref)
        >>> prm_rep, slc_rep, reramp_params = stack.align_rep(burst_rep, burst_ref, prm_ref)
        """
        import numpy as np

        # Get reference earth_radius
        earth_radius = prm_ref.get('earth_radius')

        # Prepare coarse DEM for alignment using REFERENCE burst geometry
        # (12 arc seconds is enough for SRTM 90m)
        if topo_llt is None:
            topo_llt = self._get_topo_llt(burst_ref, degrees=degrees)

        # PRM and orbit; the SLC is read below, when the offsets give its window
        prm_rep, _ = self._make_burst(burst_rep, mode=0, debug=debug)

        # Compute time difference between frames
        t1, prf = prm_rep.get('clock_start', 'PRF')
        t2 = prm_rep.get('clock_start')
        nl = int((t2 - t1) * prf * 86400.0 + 0.2)

        # Create shifted reference PRM for SAT_llt2rat
        prm_ref_shifted = PRM(prm_ref)
        prm_ref_shifted.orbit_df = prm_ref.orbit_df
        prm_ref_shifted.set(
            prm_ref.sel('clock_start', 'clock_stop')
            + nl / prf / 86400.0
        )
        prm_ref_shifted.calc_dop_orb(earth_radius, inplace=True, debug=debug)

        # Compute offset from reference to secondary
        tmpm_dat = prm_ref_shifted.SAT_llt2rat(coords=topo_llt, precise=1, n_jobs=n_jobs, debug=debug)

        prm_rep.calc_dop_orb(earth_radius, inplace=True, debug=debug)
        tmp1_dat = prm_rep.SAT_llt2rat(coords=topo_llt, precise=1, n_jobs=n_jobs, debug=debug)

        # Compute r, dr, a, da, SNR table for fitoffset (vectorized)
        offset_dat0 = np.hstack([tmpm_dat, tmp1_dat])
        offset_dat = np.column_stack([
            offset_dat0[:, 0],                      # r_ref
            offset_dat0[:, 5] - offset_dat0[:, 0],  # dr = r_rep - r_ref
            offset_dat0[:, 1],                      # a_ref
            offset_dat0[:, 6] - offset_dat0[:, 1],  # da = a_rep - a_ref
            np.full(len(offset_dat0), 100.0)        # SNR
        ])

        # The extent of the reference image: the mask below is applied to the reference coordinates
        rmax = prm_ref.get('num_rng_bins')
        amax = prm_ref.get('num_lines')

        # Filter to points inside valid radar extent, with a finite offset
        from .utils_satellite import offset_valid_mask
        valid_mask = offset_valid_mask(offset_dat, rmax, amax)
        offset_dat_valid = offset_dat[valid_mask]

        # Prepare offset parameters for fitoffset
        par_tmp = offset_dat_valid.copy()
        par_tmp[:, 2] += nl

        # Apply fitoffset parameters (bilinear offset model stored in PRM)
        offsets = PRM.fitoffset(3, 3, par_tmp)
        prm_rep.set(offsets)

        # Recompute Doppler with earth_radius
        prm_rep.calc_dop_orb(earth_radius, inplace=True, debug=debug)

        # the idle joblib workers of the SAT_llt2rat calls keep their memory: stop them
        release_workers()

        # the deramped SLC window of the output and its reramp parameters
        _, _, slc_data, reramp_params = self._make_burst(burst_rep, mode=2, box=box, offsets=offsets)

        return prm_rep, slc_data, reramp_params
