# InSAR.dev: Python Ecosystem for Interferometric Synthetic Aperture Radar

Process SLC and RAW SAR imagery and perform SAR and InSAR analysis using interactive Jupyter notebooks or Python scripts. Run locally, on servers, or on Google Colab. InSAR.dev provides **pure Python, cross-platform libraries** with **high performance and low memory usage**, using Numba’s LLVM-based just-in-time compilation **without requiring external binaries**.

Supported missions: **ALOS-1, ALOS-2, ENVISAT, ERS-1, ERS-2, NISAR, SAOCOM, and Sentinel-1.** Support for SAOCOM and RAW data is available only in InSAR.dev Premium.

## Features

- Geocoded SLC processing - works with the geocoded Zarr stacks of insardev_pygmtsar (ALOS-1, ALOS-2, ENVISAT, ERS-1, ERS-2, NISAR, Sentinel-1)
- Interferogram and correlation generation - core InSAR products
- Phase Goldstein filtering - noise reduction
- Phase multilooking - resolution/noise tradeoff
- Phase detrending - atmospheric/orbital corrections
- Troposphere (ERA5, VMF3) and ionosphere (IONEX) phase of the stores - `troposphere_phase()` and `ionosphere_phase()`
- Phase aligning between bursts - burst stitching
- Phase unwrapping - 2D unwrapping
- Time series analysis - SBAS/PSI, `fit1d()` and `fit1d_network()` on the phase of every date, STL decomposition

## License

This software is released under the **InSAR.dev Source-Available License**.
See [LICENSE](https://github.com/InSARdev/core/blob/main/insardev/LICENSE) for full terms.

**Free for:**
- Students, educators, and classroom teaching
- Personal learning and hobby projects
- Unfunded academic coursework, thesis, or dissertation work
- Non-commercial workshops and community education

**Subscription required for:**
- University or institutional research (including grant-funded)
- Business, consulting, or professional use
- Government or corporate projects

See [SUBSCRIBE](https://github.com/InSARdev/core/blob/main/insardev/SUBSCRIBE) for subscription options.

## Contact

- Author: Aleksei Pechnikov
- Email: alexey@pechnikov.dev
- ORCID: https://orcid.org/0000-0001-9626-8615

## Bug Reports

Bug reports and suggestions are welcome via the project's issue tracker.
