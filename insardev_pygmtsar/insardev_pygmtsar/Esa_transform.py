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
from .Esa_align import Esa_align


class Esa_transform(Stripmap_transform, Esa_align):
    """
    Envisat-format transform: the zero-Doppler IMS SLC geocoded as stripmap, demodulated about the date's Doppler centroid for
    the interpolation.

    The stripmap transform (Stripmap_transform) with the Envisat-format hooks and the default resolution of its transform.
    """

    # value = int16 x 0.25 (measured, by the ALOS-2 rule: the round scale whose
    # clipped fraction of |I| or |Q| is well below 1e-5; it clips at most 3.6e-6 of the samples (Naples) and 0 at Wells, and
    # puts the median amplitude at 206-526 quanta; the source is int16 with a quantum of 1)
    _int16_scale = 0.25
    # the stack attributes: pathNumber from the PRM key 'track', the band; the mission is set by the mission class
    _path_attr = 'track'
    _band = 'C'
    _mission: str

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
        Transform Envisat ASAR IMS or ERS-1 / ERS-2 SAR IMS SLC data to geographic coordinates.

        The image of a date is focused at zero Doppler (utils_esa): each output pixel is mapped into it by the zero-Doppler
        geometry of the embedded precise orbit, and the SLC is demodulated about the date's ADS Doppler centroid at mid swath
        for the interpolation (_doppler_centroid; Envisat -0.39 cycles per line at Naples, +0.10 at Wells; ERS +0.06 .. +0.24
        at Wells, and +3.87 on the ERS-2 date of 2002-01-21, after the gyroscope failures, whose ADS centroid carries its
        ambiguity number). Two geometry corrections are applied, measured on the corner reflectors of Rosamond: the bistatic azimuth
        term R / c x PRF lines at each range, in the geocoding (_native_geometry, utils_esa.esa_native_geometry), and a range
        constant per product suffix added to the annotated near range (utils_esa.ESA_RANGE_BIAS); GMTSAR's range and time biases
        are not used. An Envisat date also gets the local oscillator drift correction, a phase term exp(i x range_phase_rate x R)
        linear in the slant range R that removes the apparent displacement towards the satellite of utils_esa.ESA_LOD_RATE (+4.47e-7
        per year, measured on whole frames over Rosamond) x the years since utils_esa.ESA_LOD_EPOCH x R (esa_native_geometry); ERS
        has none. The per-date azimuth offsets of the image against its zero-Doppler geometry, measured at -2.78 .. +0.18
        line between Envisat dates and up to 18.4 lines between ERS dates, are absorbed by the rank-1 xcorr shift. The stack
        attribute 'mission' is the record's own (ENVISAT, ERS-1 or ERS-2). The closest-approach search of
        the baselines spans the whole duration of the repeat record (a crop does not carry its scene's duration), so
        every pair whose records overlap along track is solved (utils_satellite.stripmap_record_half_window).

        What cannot be used is skipped with a NOTE, as Sentinel-1 skips a burst (scene and crop footprints vary between
        dates): a scene whose reference misses the bbox (its footprint or its output grid) is skipped; a date with no valid
        output cell in the bbox (its radar data is NaN there) is removed; a scene with no date left is removed. Raises
        ValueError if no scene is left. A repeat date too little overlapping the reference to align (fewer xcorr patches
        than the fit needs) is not skipped: the call stops with a RuntimeError (see xcorr).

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
            The resolution to use in meters per pixel (y, x). Default (4, 16): Envisat's azimuth pixel spacing
            is 4.045 m (ground speed 6,685 m/s over the PRF 1,652.4 Hz) and the IS2 ground range 23.9 m at near, 19.8 m at
            mid and 17.5 m at far swath (slant range spacing 7.80 m at 19.21 MHz range sampling, incidence 19.0 .. 26.5 deg);
            ERS's 3.98 m (6,682 m/s over 1,679.9 Hz) and 23.3, 19.7 and 17.6 m (7.90 m at 18.96 MHz, incidence 19.3 .. 26.4
            deg at the tie points of the ERS products, which lie at 0 m); from the headers and the embedded orbits of
            raw/esa_envisat_wells and raw/esa_ers_wells, at the terrain height 1,900 m. A multiple of 4 m as the grids of
            the other missions.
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
            Default (256, 256). The grid covers the whole reference crop, every other window on each axis; each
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
            Not used for Envisat and ERS (kept for API compatibility).
        tmpdir : str, optional
            Not used for Envisat and ERS (kept for API compatibility).
        debug : bool, optional
            Whether to print debug information.

        Examples
        --------
        >>> envisat.transform('stack', ref='2007-08-13')
        >>> ers.transform('stack', ref='1995-10-29')
        """
        return super().transform(target, ref, resolution=resolution, epsg=epsg, chunk=chunk,
                                 remove_topo_phase=remove_topo_phase, remove_tidal_phase=remove_tidal_phase,
                                 reference_height=reference_height, dem_vertical_accuracy=dem_vertical_accuracy,
                                 alignment_spacing=alignment_spacing, xcorr=xcorr, bbox=bbox, overwrite=overwrite,
                                 append=append, n_jobs=n_jobs, scheduler=scheduler, tmpdir=tmpdir, debug=debug)
