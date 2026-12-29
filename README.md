[![View on GitHub](https://img.shields.io/badge/GitHub-View%20on%20GitHub-blue)](https://github.com/InSARdev/core)
[![Available on pypi](https://img.shields.io/pypi/v/insardev.svg)](https://pypi.org/search/?q=insardev)

## Python Ecosystem for Interferometric Synthetic Aperture Radar

Process SLC and RAW SAR imagery and perform SAR and InSAR analysis using interactive Jupyter notebooks or Python scripts. Run locally, on servers, or on Google Colab. InSAR.dev provides **pure Python, cross-platform libraries** with **high performance and low memory usage**, using Numba’s LLVM-based just-in-time compilation **without requiring external binaries**.

Supported missions: **ALOS-1, ALOS-2, ENVISAT, ERS-1, ERS-2, NISAR, SAOCOM, and Sentinel-1.** Support for SAOCOM and RAW data is available only in InSAR.dev Premium.

## Interactive Examples on Google Colab

All examples can run on free Google Colab runtimes (2 vCPUs, 12 GB RAM), while free sessions may disconnect before processing finishes. Paid runtimes can substantially reduce processing time. **Last manually verified on free Google Colab runtimes on 4 December 2026 using InSAR.dev v2026.12.3 from PyPI.**

Most example notebooks are freely accessible and can be shared for research, teaching, and collaboration. **Selected notebooks are available for purchase and must not be redistributed.** Results from either can be shared publicly or privately.

### ALOS-1

[![Shop · pechnikov.dev](https://img.shields.io/badge/Shop-pechnikov.dev-007ec6?style=flat)](https://pechnikov.dev/posts/insar-dev-alos-1-176351385) **Sierra Negra Caldera Uplift, Ecuador (2007–2011).** Map line-of-sight (LOS) uplift in the Galápagos by combining two frames and two acquisition modes in one stack. The 2007-07-18 to 2010-10-26 displacement is compared with the time series published by Yunjun, Fattahi & Amelung (2019) on 1,347 blocks of 1 km (r = 0.997).

Processes 13 ALOS-1 PALSAR HH acquisitions from ascending path 133, frames 7160 and 7170: 12 FBD acquisitions and one FBS acquisition on a common 8 × 16 m grid. The two frames are merged and unwrapped as one area, using 78 interferograms with ERA5 and IONEX atmospheric corrections. Downloads only the HH data lines covering the area of interest.

<img src="assets/ALOS1_SierraNegra_2007_2011.jpg" />

### ALOS-2

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1ptfI7thylL2ILOGpB5mrDH1Cx8Nc2h3a?usp=sharing) **Puyehue-Cordón Caulle Uplift, Chile (2015–2017).** Map LOS uplift velocity and track changes between quiet and uplift phases. The velocity map, time series, and phase-specific rates are compared with Fig. 6 of [Euillades et al. (2017)](https://doi.org/10.1016/j.jvolgeores.2017.06.023) on 500 m cells (r = 0.89 within 12 km of the uplift). Repeatability is checked using two independent halves of the interferometric pairs.

Processes 18 ALOS-2 PALSAR-2 ScanSAR HH acquisitions from February 2015 to February 2017 (descending path 129, frame 4450, subswath F4). The 143 interferograms are corrected with ERA5 and IONEX, unwrapped, corrected for the orbital ramp, and inverted using `fit1d()`. Downloads only the data lines covering the area of interest in one subswath and polarization: 15 GB instead of 1.15 TB of full scenes. The figure compares the resulting velocity map with the paper's Fig. 6a and shows their difference.

<img src="assets/PuyehueCordonCaulle_Uplift_2015_2017.jpg" />

### ENVISAT

[![Shop · pechnikov.dev](https://img.shields.io/badge/Shop-pechnikov.dev-007ec6?style=flat)](https://pechnikov.dev/shop) **Yazd-Ardakan Subsidence, Iran (2003–2010).** Map LOS velocity and estimate vertical subsidence across the Yazd-Ardakan plain using ascending and descending ENVISAT observations. The vertical rate derived from the two tracks is compared with the MintPy results published by Mirzadeh, Jin, Parizi & Chaussard (2021) on 229 blocks of 1 km within 9 km of the subsidence maximum (r = 0.999, RMS difference 1.6 mm/year).

Processes 40 ENVISAT ASAR VV acquisitions: 17 from ascending track 99 and 23 from descending track 20, on 80 m grids. Interferometric pairs span at most one year, with ERA5 atmospheric correction. Downloads only crops covering the area of interest.

<img src="assets/ENVISAT_Yazd_2003_2010.jpg" />

### ERS-1 and ERS-2

[![Shop · pechnikov.dev](https://img.shields.io/badge/Shop-pechnikov.dev-007ec6?style=flat)](https://pechnikov.dev/shop) **Campi Flegrei Caldera Deformation, Italy (1992–2002).** Map LOS subsidence velocity and derive vertical rates from ascending and descending ERS-1/ERS-2 observations, following the INGV time-series processing of Polcari et al. (2022). The vertical rate is compared with the paper's levelling line from Capo Miseno to Naples: RMSE 1.5 mm/year across 15 benchmarks (r = 0.996), compared with the paper's reported 4.4 mm/year for its ERS product.

Processes 44 acquisitions and 118 interferograms from ascending track 129, and 52 acquisitions and 146 interferograms from descending track 36, with perpendicular baselines up to 250 m. Downloads only crops covering the area of interest.

<img src="assets/ERS_CampiFlegrei_1992_2002.jpg" />

### NISAR

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1Sl0gUW693FNRuyZlePR-gy3IFaybmMlX?usp=sharing) **Mexico City Subsidence.** Analyse NISAR L-band HH time series using frequencies A and B and split-spectrum analysis to investigate subsidence.

<img src="assets/NisarL_Mexico_City_Subsidence.jpg" />

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1QREa6Edg-yV79jDYHx6IBlegNjP6iDsU?usp=sharing) **NISAR L-band Amplitude and Phase Analysis.** Generate an HH/HV RGB composite, an HH interferogram, and an unwrapped phase map.

<img src="assets/NisarLB.jpg" />

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1v_XQmHI2ox2LHRDLY3kxFK97IKQUKWZI?usp=sharing) **Anak Krakatau Eruption, Indonesia (2026).** Visualise the Krakatau archipelago through the ash plume and clouds of the 4–8 September eruption using an animated NISAR L-band frequency B HH/HV composite (R = HH, G = HV, B = HH/HV).

Uses nine ascending acquisitions from 26 June to 12 October 2026, with multi-temporal speckle filtering. Daily animation frames are interpolated in time using PCHIP. Downloads only a 22 × 22 km crop per acquisition: 0.65 GB for the entire series.

<img src="assets/Krakatau_Eruption_2026.webp" />

### Sentinel-1

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1iIvllZPzzZQFdLoTw3PI51nYjTS83LxZ?usp=sharing) **Gastein Valley, Austria (2023–2026).** Map persistent and distributed scatterer (PS/DS) LOS velocity around Bad Gastein and export the results to GeoPackage.

Processes 91 Sentinel-1A VV acquisitions from descending path 95, using one IW2 burst geocoded at full resolution on an 8 × 2 m grid. Solves a PS network and attaches DS to it. The figure shows LOS velocities for three reference areas over a satellite basemap.

<img src="assets/Gastein_Valley_PSDS_Velocity.jpg" />

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1vM7nVEFRUs9XvSFsrTmAQdYOG9bnd-AZ?usp=sharing) **Lake Sarez Landslides, Tajikistan (2017).** Estimate landslide LOS velocity directly from the phase of each acquisition, without forming interferogram pairs or unwrapping phase. Results are compared with the velocity map, time series, and velocity ranges of [Nardini et al. (2024)](https://doi.org/10.1007/s10346-024-02214-y).

Processes 19 Sentinel-1A VV acquisitions from May to December 2017 (descending path 5, two IW2 bursts), using `fit1d()` per pixel and `fit1d_network()` on a network of persistent and distributed scatterers. The figure shows both velocity maps in 3D over a satellite basemap draped on the DEM.

<img src="assets/Lake_Sarez_Landslides_2017.jpg" />

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1WEutnqPzsYno4qC9EDP_8rohqugZrGji?usp=sharing) **Iran–Iraq Earthquake (2017).** Process Sentinel-1 observations of the earthquake and compare the results with outputs from GMTSAR, SNAP, and GAMMA. Demonstrates burst searches by area, date, and attributes.

<img src="assets/Iran–Iraq_Earthquake_2017.jpg" />

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/17h8OdohGO9XuHUY_jkwSFu2IrD7uUsPU?usp=sharing) **Central Türkiye Earthquakes (2023).** Generate a Sentinel-1 interferogram spanning two consecutive scenes and 56 bursts.

<img src="assets/Türkiye_Earthquakes_2023_intf.jpg" />

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1X6xZIvtNdRYUMAOo5ESFLr3wdl1lQm0j?usp=sharing) **La Cumbre Volcano Eruption, Galápagos, Ecuador (2020).** Map deformation of Fernandina Island caused by the 12–13 January 2020 fissure eruption. Compare the resulting LOS displacement map with the map published by the Instituto Geofísico, Escuela Politécnica Nacional (IG-EPN).

Uses a single descending Sentinel-1 interferogram from 2020-01-10 (S1B) and 2020-01-16 (S1A), covering eight bursts. Unwraps the interferogram, converts it to LOS displacement of tens of centimetres, and displays the result in 3D on the DEM.

<img src="assets/La_Cumbre_Volcano_Eruption_2020.jpg" />

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1mJXzvMokjRPTX9bZxBgEI5YYcTqUGM-q?usp=sharing) **Pico do Fogo Volcano Eruption, Cape Verde (2014).** Map deformation caused by the eruption that began on 23 November 2014, reproducing one of the first Sentinel-1 TOPS interferograms of a volcanic eruption. Compare the result with the interferogram published by [González et al. (2015)](https://doi.org/10.1002/2015GL066003).

Uses a descending pair from 2014-11-08 and 2014-12-02, with two bursts per acquisition. Unwraps the interferogram, converts it to LOS displacement, and displays the result in 3D on the DEM.

<img src="assets/Pico_do_Fogo_Volcano_Eruption_2014.jpg" />

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1jDdGWlNUI4upclLKDsezcVjLjIuD-rkK?usp=sharing) **Imperial Valley Subsidence, California, USA (2015).** Generate an SBAS velocity map from a Sentinel-1 time-series stack and explore the [interactive result](https://pygmtsar.dev/ui/Imperial_Valley_2015_ipyleaflet.html). Uses the same bursts as the GMTSAR ['Sentinel-1 TOPS Time Series' example](http://topex.ucsd.edu/gmtsar/tar/S1A_Stack_CPGF_T173.tar.gz).

<img src="assets/Imperial_Valley_Subsidence.jpg" />

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1ip5PEHo4ZWCQWkHRFHGzpLcEHzk_Wala?usp=sharing) **Golden Valley Subsidence, California, USA (2021).** Map subsidence exceeding 5 cm/year near Antelope Valley Freeway in Santa Clarita using Sentinel-1 SBAS analysis. Reproduces results from the EarthDaily [Sentinel-1 Technical Series](https://earthdaily.com/blog/sentinel-1-targeted-analysis).

<img src="assets/Golden_Valley_Subsidence.jpg" />

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1Jh3VQ7JqL7dTP0130fjxImL3dVj5Uw42?usp=sharing) **Erzincan Elevation, Türkiye (2019).** Generate a DEM from a single Sentinel-1 interferometric pair, reproducing the ESA tutorial [DEM generation with Sentinel-1 IW](https://step.esa.int/docs/tutorials/S1TBX%20DEM%20generation%20with%20Sentinel-1%20IW%20Tutorial.pdf).

<img src="assets/Türkiye_Elevation_2019_ele.jpg" />

## InSAR.dev Premium

InSAR.dev Premium modules extend the core platform with precise Time-Domain Backprojection (TDBP) focusing in ECEF coordinates for RAW and SLC scenes, PolSAR amplitude and phase optimization, advanced per-date atmospheric trends, and more.

SLC data originally focused at zero elevation, such as ALOS-2 and SAOCOM products, are refocused to enable the same precise processing. Geolocation and phase corrections not published by the operators are measured using corner-reflector arrays for each satellite, orbit, and subswath. Hardcoded tropospheric and ionospheric corrections are undone before applying corrections calculated from atmospheric models.

Geolocation is accurate to a few decimetres for Sentinel-1, to between a few decimetres and a few metres for NISAR, ALOS-2 and SAOCOM, and to between a few metres and a couple of dozen metres for historical missions. Sentinel-1’s median offsets in range and azimuth are from a few centimetres to a few decimetres. NISAR is expected to achieve accuracy of a few decimetres once all scenes have been reprocessed to production-ready quality. InSAR time-series accuracy is sub-millimetre for Sentinel-1, close to a millimetre for the other C-band missions, and about a centimetre for L-band missions.

The example notebooks are freely available to view on Google Colab. **Running them requires an active InSAR.dev Premium subscription.** See [pechnikov.dev](https://pechnikov.dev/).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1JMY9ocwgyajLVTXfd_5YsfEk-OEgrShf?usp=sharing) **RAW Sentinel-1 Gastein Valley, Austria (2023–2026).** Map PS/DS LOS velocity using dual-polarization observations with PolSAR phase optimization. The result includes 7,950 PS and 178,418 DS, including power-line pylons hidden in vegetation, from 91 acquisition dates.

<img src="assets/InSARdevPremium_GasteinValley.jpg" />

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/12TNEvOq4SpVR1fsCtLsfpx26wGWx4fOf?usp=sharing) **Surat Basin, Queensland: Corner Reflectors of FRM4SAR TN-200 (2016).** Reproduce FRM4SAR TN-200 Issue 1.4, Appendix 2 using the precise ECEF preprocessor and 40 trihedral corner reflectors surveyed by Geoscience Australia.

Geocodes a Sentinel-1A IW SLC scene with and without ERA5 tropospheric and CODE ionospheric corrections, then measures the residual between each reflector peak and its expected position. Compares CR11 with TN-200 Table 17.

<img src="assets/InSARdevPremium_TN200CR.jpg" />

## Geolocation Accuracy: Corner Reflectors

The plot shows, per mission, site and track, the median offset of the corner-reflector peak from its GNSS-surveyed position in range (samples) and azimuth (lines), and the RMSE of the horizontal ground distance in metres. `insardev_ecef` removes the troposphere (ERA5) and the ionosphere (IONEX) in the transform; `insardev_pygmtsar` leaves the atmosphere to the analysis. The table with the dates and the published values: [CR.md](https://github.com/InSARdev/core/blob/main/CR.md).

<img src="assets/CR.jpg" />

## Projects and Publications Using InSAR.dev and PyGMTSAR

Publications, conference contributions, theses, and research reports citing or using InSAR.dev and its predecessor PyGMTSAR (Sentinel-1 only), often cited as “InSAR.dev (formerly PyGMTSAR)”. The list includes only publications with directly accessible full text; most publications are therefore not listed. [Explore the bibliography](https://github.com/AlexeyPechnikov/pygmtsar/tree/pygmtsar2/pubs)

<img src="assets/PyGMTSAR-InSARdev-publications.png" width="50%"/>


## Features

- **Large-scale processing** — decade-long stacks and seamless mosaics over millions of square kilometres
- **Independent frame processing** — frames, bursts, and subswaths processed on a common geocoded grid without frame stitching
- **Precise coregistration** — geometric alignment refined by cross-correlation, with differential topographic phase correction
- **SBAS and PSI time series** — displacement and velocity estimation, least-squares fitting, and STL decomposition
- **Direct phase analysis** — persistent-scatterer analysis and phase linking using complex phasors without forming interferograms
- **Fast parallel processing** — multi-core interferogram generation, filtering, detrending, and phase unwrapping
- **Dual-polarization analysis** — separate or combined VV/VH and HH/HV processing, with PolSAR amplitude and phase optimization in Premium
- **Displacement decomposition** — ascending and descending observations on a common grid for vertical and east–west motion analysis
- **Per-pixel geometry** — elevation-aware incidence angles, with precise ECEF geometry in Premium
- **Integrated data access** — satellite imagery cropped to the area of interest, plus DEMs, precise orbits, land masks, and basemaps
- **Atmospheric corrections** — ERA5 and VMF3 tropospheric models and IONEX ionospheric models for geolocation and phase corrections
- **Portable storage and execution** — reusable Zarr v3 stacks on local or cloud storage; processing on macOS, Linux, Windows, Google Colab, servers, and Raspberry Pi

## Components

| Package | Description | License |
| --- | --- | --- |
| [insardev](./insardev/) | SAR amplitude analysis; interferograms and coherence; phase unwrapping and phase linking; SBAS and PSI time series; LOS, vertical, and east–west displacement and velocity; InSAR DEM generation; ERA5 and IONEX phase corrections | InSARdev-SAL-1.0 |
| [insardev_pygmtsar](./insardev_pygmtsar/) | SLC preprocessing for ALOS-1, ALOS-2, ENVISAT, ERS-1, ERS-2, NISAR, and Sentinel-1 | BSD 3-Clause |
| [insardev_toolkit](./insardev_toolkit/) | Scene catalog searches and SLC and RAW downloads for ALOS-1, ALOS-2, ENVISAT, ERS-1, ERS-2, NISAR, SAOCOM, and Sentinel-1; precise orbits; Copernicus, SRTM, and ALOS DEMs; ERA5, VMF3, and IONEX atmospheric models; basemap tiles | BSD 3-Clause |

For funded academic, institutional, or professional use of **insardev**, see [subscription options](https://pechnikov.dev/membership). The BSD-licensed **insardev_pygmtsar** and **insardev_toolkit** do not require a subscription.

## API Services

The optional Cache APIs at InSAR.dev enable fast, credential-free downloads from NASA ASF, ESA Copernicus, and ESA ENVISAT/ERS datasets, with cloud defragmentation. You can instead download directly from the providers using your own credentials.

The Cache APIs are free for non-commercial use; funded academic, institutional, or professional use requires a license, see [subscription options](https://pechnikov.dev/membership). 

Other InSAR.dev cloud services, including DEM and orbit downloads and scene catalogs, are free of charge.

## Contact

- Author: Aleksei (Alexey) Pechnikov
- Website: [pechnikov.dev](https://pechnikov.dev)
- Email: [alexey@pechnikov.dev](mailto:alexey@pechnikov.dev)
- ORCID: https://orcid.org/0000-0001-9626-8615

## Bug Reports

- Bug reports and suggestions: [GitHub Issues](https://github.com/InSARdev/core/issues)