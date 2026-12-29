# InSAR.dev Toolkit: Python Ecosystem for Interferometric Synthetic Aperture Radar

Process SLC and RAW SAR imagery and perform SAR and InSAR analysis using interactive Jupyter notebooks or Python scripts. Run locally, on servers, or on Google Colab. InSAR.dev provides **pure Python, cross-platform libraries** with **high performance and low memory usage**, using Numba’s LLVM-based just-in-time compilation **without requiring external binaries**.

Supported missions: **ALOS-1, ALOS-2, ENVISAT, ERS-1, ERS-2, NISAR, SAOCOM, and Sentinel-1.** The toolkit downloads SAOCOM and RAW data; processing them requires InSAR.dev Premium.

## Features

- DEM downloading (Copernicus GLO-30/GLO-90, NASA SRTM, JAXA ALOS) and land mask downloading
- Sentinel-1 burst downloads store each burst's orbit in the burst (the SLC burst's annotation, the RAW burst's manifest), the precise orbit (POEORB) once published, else the newest restituted orbit (RESORB); no orbit file is written and the processing reads only the stored orbit; `update` rewrites it when a more precise or newer orbit is published, and stores it in bursts downloaded without one (`EOF().download` does nothing now)
- SAR downloading from ASF (Alaska Satellite Facility) with `ASF.search` and `ASF.download`: Sentinel-1 bursts, Sentinel-1 RAW (level-0) bursts, NISAR RSLC granules, NISAR raw (L0B RRSD) frames, ALOS-2 PALSAR-2 ScanSAR L1.1 subswaths, ALOS-1 PALSAR L1.1 (SLC) and L1.0 (raw) products; NISAR, ALOS-2 and ALOS-1 optionally cropped to a bbox
- Sentinel-1 burst downloading from the Copernicus Data Space Ecosystem (`CDSE`), the same burst IDs as ASF
- Envisat ASAR and ERS-1/ERS-2 SAR IMS (SLC) downloading from the ESA (A)SAR Online Dissemination service with `ESA.search` and `ESA.download`, cropped to a bbox with the precise orbit embedded; without an ESA account through the insar.dev cache proxy
- Local Sentinel-1 SAFE archives translated into the per-burst layout of `ASF.download`, with the orbit stored in each burst (`PyGMTSAR().safeload`)
- SAOCOM-1 L1A stripmap products delivered by CONAE: listed and downloaded from CONAE's FTP server with the account of the delivery emails (`CONAE.search`, `CONAE.download`), whole or only the part of a bbox, and translated into one file per polarization, cropped to a bbox (`CONAE().safeload`), also from the page of CONAE's test products
- Map tile downloading (XYZ, OpenStreetMap, Google Maps)
- ERA5 pressure-level downloading: the ECMWF reanalysis on 37 pressure levels from the Google ARCO v3 copy (ERA5T for the latest hours), cut to 1-degree tiles
- VMF3 tropospheric grid downloading (TU Wien): 6-hourly grids cut to 1-degree tiles by byte ranges, node heights kept
- IONEX global ionosphere maps downloading (CODE final, NASA CDDIS): one file per UTC day, stored and read as published
- Tropospheric and ionospheric phase of the stores through one evaluator (`utils_atmosphere.py`, with the tables of `utils_tropo.py` and `utils_iono.py`)
- Progress bars with parallel processing support
- NetCDF and xarray data grid operations
- 3D visualization export (VTK format)
- HTTP utilities for downloading and extraction

## License

This software is released under the **BSD 3-Clause License**.
See [LICENSE](https://github.com/InSARdev/core/blob/main/insardev_toolkit/LICENSE) for full terms.

## Contact

- Author: Aleksei Pechnikov
- Email: alexey@pechnikov.dev
- ORCID: https://orcid.org/0000-0001-9626-8615

## Bug Reports

Bug reports and suggestions are welcome via the project's issue tracker.
