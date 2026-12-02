# ----------------------------------------------------------------------------
# insardev_pygmtsar
#
# This file is part of the InSARdev project: https://github.com/AlexeyPechnikov/InSARdev
#
# Copyright (c) 2026, Alexey Pechnikov
#
# See the LICENSE file in the insardev_pygmtsar directory for license terms.
# ----------------------------------------------------------------------------
from .Stripmap_align import Stripmap_align
from .Esa_slc import Esa_slc


def _esa_slc_box(path: str, row_slice: slice, col_slice: slice):
    """
    The box reader of an Envisat-format crop (the stripmap hook _slc_box): utils_esa.esa_slc.

    One byte range per line through a memmap of the MDS1 records (the samples after the 17-byte record header, I and Q as
    big-endian int16), complex64. A top-level function: the xcorr and chunk workers receive it.

    Parameters
    ----------
    path : str
        Path to the crop.
    row_slice : slice
        0-based lines.
    col_slice : slice
        0-based range samples.

    Returns
    -------
    numpy.ndarray
        complex64 (lines, samples) of the box.

    Examples
    --------
    >>> _esa_slc_box('ENV_399_2781_IS2/ENV_399_2781_IS2_20070813_VV.N1', slice(0, 64), slice(0, 64))
    """
    from .utils_esa import esa_slc
    return esa_slc(path, row_slice=row_slice, col_slice=col_slice)


def _esa_slc_shape(path: str) -> tuple:
    """
    (lines, samples) of an Envisat-format crop (the stripmap hook _slc_shape), from its header (utils_esa.esa_header), without
    reading pixels.

    Parameters
    ----------
    path : str
        Path to the crop.

    Returns
    -------
    tuple
        (lines, samples).

    Examples
    --------
    >>> _esa_slc_shape('ENV_399_2781_IS2/ENV_399_2781_IS2_20070813_VV.N1')
    """
    from .utils_esa import esa_header
    main = esa_header(path)['main']
    return main['lines'], main['samples']


class Esa_align(Stripmap_align, Esa_slc):
    """
    Envisat-format alignment: the reference scene (align_ref) and the repeat scenes (align_rep, the geometry plus the xcorr
    refinement).

    The IMS image is a zero-Doppler stripmap SLC (utils_esa): the stripmap alignment (Stripmap_align) with the Envisat-format
    hooks; the native geometry is the bistatic azimuth term R / c x PRF (_native_geometry, utils_esa.esa_native_geometry: the
    Doppler terms are 0, the base's None would leave the term out), and the azimuth spectrum is centred at the date's Doppler
    centroid (_doppler_centroid).
    """

    # utils_esa.esa_slc: the samples of the MDS1 records
    _slc_box = staticmethod(_esa_slc_box)
    _slc_shape = staticmethod(_esa_slc_shape)

    def _native_geometry(self, prm) -> dict:
        """
        The native-geometry parameters of an Envisat-format date (utils_esa.esa_native_geometry): zero Doppler plus the bistatic
        azimuth term R / c x PRF lines at each range.

        The alignment and the transform's chunk workers turn the zero-Doppler lines into image lines with them
        (utils_satellite.native_doppler_shift), and the output extent follows the reference image
        (utils_satellite.native_doppler_lines); the native-geometry phase is 0 (the image is focused at zero Doppler).

        Parameters
        ----------
        prm : PRM
            The PRM of the date, with its orbit (orbit_df).

        Returns
        -------
        dict
            The parameters (plain values).

        Examples
        --------
        >>> envisat._native_geometry(prm_ref)
        """
        from .utils_esa import esa_native_geometry
        return esa_native_geometry(prm)

    def _doppler_centroid(self, prm) -> float:
        """
        The Doppler centroid of a date in cycles per line: the crop's DOP CENTROID COEFFS ADS (utils_esa.esa_doppler) at mid
        swath, sample num_rng_bins // 2, divided by the PRF.

        The image is focused at zero Doppler, but its azimuth spectrum is centred at that centroid (-0.39 cycles per line at
        Naples, +0.10 at Wells, measured): the xcorr re-centring places the band about it, and the transform's chunk workers
        demodulate the SLC with it before the LANCZOS4 remap and restore the carrier after it (the stripmap demodulation pair).

        Parameters
        ----------
        prm : PRM
            The PRM of the date (input_file, num_rng_bins and PRF are read).

        Returns
        -------
        float
            The centroid in cycles per line.

        Examples
        --------
        >>> envisat._doppler_centroid(prm_ref)
        """
        from .utils_esa import esa_doppler
        centroid = esa_doppler(prm.get('input_file'), [int(prm.get('num_rng_bins')) // 2])['centroid'][0]
        return float(centroid) / float(prm.get('PRF'))
