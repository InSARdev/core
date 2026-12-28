# ----------------------------------------------------------------------------
# insardev_pygmtsar
#
# This file is part of the InSARdev project: https://github.com/AlexeyPechnikov/InSARdev
#
# Copyright (c) 2026, Alexey Pechnikov
#
# See the LICENSE file in the insardev_pygmtsar directory for license terms.
# ----------------------------------------------------------------------------
from .Stripmap_transform import Stripmap_transform
from .Alos2_align import Alos2_align


class Alos2_transform(Stripmap_transform, Alos2_align):
    """
    ALOS-2 transform: the ScanSAR subswath geocoded as stripmap (no reramp), the polarizations of a date on one alignment.

    The stripmap transform (Stripmap_transform) with the ALOS-2 hooks and the default resolution of its transform.
    """

    # value = int16 x 2.0 (measured, m5: |I|, |Q| median 636 HH and 347 HV, max 123029; about 590 and 330 quanta of the
    # median amplitude, and 1.7e-5 of the samples above the int16 range at a scale of 1.0)
    _int16_scale = 2.0
    # the stack attributes: pathNumber from the PRM key 'path', the band and the mission
    _path_attr = 'path'
    _band = 'L'
    _mission = 'ALOS-2'

    def transform(self,
                  target: str,
                  ref: str,
                  epsg: str | int | None = 'auto',
                  resolution: tuple[int, int] = (4, 16),
                  chunk: tuple[int, int] | None = None,
                  remove_topo_phase: bool = True,
                  remove_tidal_phase: bool = True,
                  reference_height: float | None = None,
                  dem_vertical_accuracy: float = 0.5,
                  alignment_spacing: float = 12.0 / 3600,
                  xcorr: tuple | int | None = (256, 256),
                  bbox: list | tuple | None = None,
                  overwrite: bool = True,
                  append: bool = False,
                  n_jobs: int | None = None,
                  scheduler: str | None = None,
                  tmpdir: str | None = None,
                  debug: bool = False):
        """
        Transform ALOS-2 ScanSAR subswath SLC data to geographic coordinates.

        The polarizations of a date share ONE alignment: the co-pol (HH) defines the date's alignment (geometry, xcorr,
        tide) and the cross-pol (HV) is resampled on it, both in one pass over the date's chunks. A cross-pol without its
        co-pol on that date forms its own group and aligns itself. The closest-approach search of the baselines spans the
        whole duration of the repeat record (a crop does not carry its scene's duration), so every pair whose
        records overlap along track is solved (utils_satellite.stripmap_record_half_window).

        Parameters
        ----------
        target : str
            The output directory where the results are saved.
        ref : str
            The reference scene date (YYYY-MM-DD).
            A scan of one date, or a scene with no repeat date, gives the reference date alone (no alignment runs).
        epsg : str|int|None, optional
            The EPSG code to use for the output data. Use 'auto' for automatic.
            With None, each scene uses the UTM zone of its own centroid.
            Geocoding is always enabled: epsg=0 (radar coordinates) is not supported and raises ValueError.
        resolution : tuple[int, int], optional
            The resolution to use in meters per pixel (y, x). Default (4, 16): the data's own posting on the 4 m lattice
            of the other missions, about 2.6-3.1 m per line along track (close to the y axis) and 12-17 m per
            ground-range sample across (close to the x axis); the single-look resolution is about 26 m along track and
            17 m across on the ground. Corner-reflector (point-target) analysis uses twice the precision, (2, 8): a
            full-aperture ScanSAR reflector response needs about 2-3 m along track and at most 8 m across, and coarser
            grids sample its along-track fringes so that a side fringe can be picked instead of the centre.
        chunk : None, optional
            Not used, kept for backward compatibility (a WARNING is printed when it is set). The stored chunks
            are those of the S1 rule and a worker processes 2 x 2 of them; rechunk a loaded stack with chunk2d().
        remove_topo_phase : bool, optional
            Remove the topographic phase from SLC data for interferometric processing. Set to False
            when creating a DEM from interferograms so the topo phase remains: the flat-earth phase of the
            WGS84 ellipsoid at reference_height (and the tide) is removed instead, like Sentinel-1.
        remove_tidal_phase : bool, optional
            Remove solid Earth tidal displacement phase.
        reference_height : float or None, optional
            Reference height (meters above WGS84 ellipsoid) for flat-earth phase removal.
            All scenes use this same value.
            Set to the elevation of your area of interest for best precision and fewer fringes.
            Default is None (sea level, i.e. 0). Only used when remove_topo_phase=False.
            Raises ValueError if set when remove_topo_phase=True.
        dem_vertical_accuracy : float, optional
            The DEM vertical accuracy in meters.
        alignment_spacing : float, optional
            The alignment spacing in decimal degrees.
        xcorr : tuple | int | None, optional
            Xcorr window (square patch) in pixels, as (height, width) or one int; the height sets the size.
            Default (256, 256). The grid covers the whole reference IMG file, every other window on each axis; each
            accepted patch is re-centred 3 times, and a patch whose re-centring stops early is skipped. The correction
            is a constant shift (rank 1). When that area is too small for the window (fewer than 8 patches inside both
            SLCs, or fewer than 8 accepted), the call stops with a RuntimeError naming the scene, the date and the counts:
            use input files covering a larger area, a smaller xcorr window (xcorr=192 or xcorr=128), or leave this date
            out. None disables the refinement: the geometry alone.
        bbox : list | tuple | None, optional
            Bounding box [lon_min, lat_min, lon_max, lat_max] in WGS84 to crop
            output grid. Useful when input data was downloaded for a subregion.
            Raises ValueError if it overlaps no scene footprint.
        overwrite : bool, optional
            Overwrite existing results. Default True: a completed target is removed and processed again, with a NOTE;
            overwrite=False keeps the completed target.
        append : bool, optional
            Append new scenes to existing results. Requires overwrite=True: the existing target is kept and extended
            (the consolidated zarr.json is written again). Every scene, date and polarization of the call that
            the target lacks is processed and added, the ones it holds are not processed again.
            Only what has no folder in the target is added, and nothing stored is replaced or compared: ref, bbox, resolution,
            epsg, DEM and the processing settings can differ between calls. What is added to a stored scene is on the grid of
            this call, and the scene keeps its transform; without a valid output cell in this call it stays as it is, with a NOTE.
            With overwrite=False an existing target is never modified and the call skips it, with or without append.
        n_jobs : int, optional
            Number of parallel workers of every internal step: the geocoding tiles, the alignment
            (SAT_llt2rat and xcorr) and the SLC chunks. None or -1 (default): all cores.
            Each chunk worker holds one processing chunk of every polarization, 2 x 2 zarr chunks of at most 32 MiB of
            complex64 each (the S1 rule): lower n_jobs to use less RAM.
        scheduler : str, optional
            Not used for ALOS-2 (kept for API compatibility).
        tmpdir : str, optional
            Not used for ALOS-2 (kept for API compatibility).
        debug : bool, optional
            Whether to print debug information.

        Examples
        --------
        >>> alos2.transform('stack', ref='2015-04-04', bbox=(-72.86, -41.51, -72.36, -41.15))
        """
        return super().transform(target, ref, resolution=resolution, epsg=epsg, chunk=chunk,
                                 remove_topo_phase=remove_topo_phase, remove_tidal_phase=remove_tidal_phase,
                                 reference_height=reference_height, dem_vertical_accuracy=dem_vertical_accuracy,
                                 alignment_spacing=alignment_spacing, xcorr=xcorr, bbox=bbox, overwrite=overwrite,
                                 append=append, n_jobs=n_jobs, scheduler=scheduler, tmpdir=tmpdir, debug=debug)
