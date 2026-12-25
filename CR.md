# Geolocation accuracy: corner reflectors

![Corner-reflector geolocation accuracy](assets/CR.jpg)

Measured by the InSARdev verification suite on GNSS-surveyed corner reflectors (final records of the development versions,
dated in the last line). Three numbers per row, over the judged reflector-dates (the reflectors that face the sensor, with a valid surveyed position):

- **Range, samples** and **Azimuth, lines**: the median offset of the reflector peak from its surveyed position, in samples
  and lines of the provider's SLC of the scene, for the RAW rows too (range at the surveyed height). Range is positive away from the sensor, azimuth positive in the flight direction.
- **RMSE, m (ground)**: the root mean square of the horizontal distance between the peak and the surveyed position on the ground,
  sqrt(mean(d_range^2 + d_azimuth^2)): d_range is the range offset in samples times the ground metres per sample, d_azimuth the
  azimuth offset in lines times the metres per line, both at the surveyed height (the surveyed height in place of the DEM height,
  as for the range); the same definition for every mission. The plot shows the median d_range and d_azimuth beside it.
- **Published**: the value of the held source beside the measurement, never used as an expected value. A published horizontal
  statistic (JAXA, ESA) is one ground-metre number and is shown in metres as published, to compare with the RMSE; a published range or
  azimuth offset (Gisinger et al. 2021) is converted to pixels with the held spacings (footnote). The footnotes give source and page.

`insardev_ecef` removes the troposphere (ERA5) and the ionosphere (IONEX) in the transform; `insardev_pygmtsar` leaves the
atmosphere to the analysis. NISAR is shown for both frequencies; its values are from the newest products NASA has released
(date below), which NASA still reprocesses. Its `ecef (RAW)` rows: `insardev_ecef` focuses the level-0 (RRSD) echoes of the same acquisitions itself, by
backprojection inside the transform (no RSLC), with the same atmosphere and reflector grids as `ecef`. The range
timing of the RRSD echoes is one constant per bandwidth, measured on the Rosamond reflectors of these same dates, so the mean range offset of the Rosamond RAW
rows is their own calibration; their scatter and their azimuth are not, and the rows of the other sites are independent of it.

The ALOS-1 `ecef (RAW)` row: `insardev_ecef` focuses the level 1.0 echoes itself, by backprojection. ALOS-1 ranges
have one average atmosphere delay of the data put back before the models are applied, and one offset of the 28 MHz mode is corrected:
constants measured on the Rosamond reflectors, so the range of these rows is partly their own calibration (no JAXA document at hand
states them).

ALOS-2 `ecef` rows: `insardev_ecef` turns JAXA's SLC back into pulses and focuses them on the terrain. ALOS-2 ranges have one average
atmosphere delay of the product put back before the models are applied (a measured constant: no JAXA document at hand states it).

A reflector in ALOS-2 ScanSAR is a row of nearly equal peaks along track, about 15 m apart, and it is the peak at the centre of the row.
On track 167 desc another strong return on the same range line disturbs the rows of the reflectors #16 and #19 (for #19 a larger
reflector 248 m away), so the image does not decide which peak is theirs. It is a limit of this viewing geometry: such a reflector-date has no
position and is left out. On the other track every judged reflector is decided. With the strongest peak taken for each of them the RMSE of track 167 desc is
6.3 m (`ecef`) and 6.5 m (`pygmtsar`).

SAOCOM rows are per satellite and beam, `insardev_ecef` only (the agency's SLC, turned back into pulses and focused on the terrain); the
line times are placed on the pulse clock of the instrument, and one range constant per satellite and beam is applied. It is measured on
these reflectors, so the range of these rows is partly their own calibration (no CONAE document at hand states it). Dates without a published
ionosphere map are left out.

Sentinel-1 rows are per satellite unit (the unit of each date from the held scene manifest); no published per-unit calibration
constant is applied (the UZH guide, section 4.7.4, gives the instrument timing term without a value; registry
`tests/shared/corrections.json`, id `uzh.instr.az`). Both preprocessors come from the site tests (`t_oklahoma_cr.py`,
`t_queensland_cr.py`, `t_rosamond_cr.py`), on the same reflector-dates: those of the array design of the track (the expected
reflectors that face the sensor and are installed at the date, minus the investigated exclusions) whose store position is measured
(range samples, azimuth lines and horizontal distance, not blocked) for both preprocessors.

Sentinel-1 `ecef (RAW)` rows: `insardev_ecef` focuses the level-0 (RAW) bursts of the same acquisitions itself, by backprojection
inside the transform (no ESA SLC), with the same atmosphere (ERA5, IONEX) and the same reflector grid as `ecef`; each is measured on
the reflector-dates of its row group that its RAW store also measures (the dates of the row), on the burst of the `ecef` row (a
RAW store keeps both bursts of an overlap).

| Mission | Site (track) | Dates | Number of dates | Preprocessor | Range, samples (median) | Azimuth, lines (median) | RMSE, m (ground) | Published |
|---|---|---|---|---|---|---|---|---|
| ALOS-1 FBD | Rosamond (216 asc) | 2007-07-03 – 2007-10-03 | 3 | pygmtsar | −0.06 | +0.36 | 2.15 | JAXA: RMS 9.3 m [1] |
|  |  |  |  | ecef (RAW) | 0.00 | −0.60 | 1.79 |  |
| ALOS-2 ScanSAR | Rosamond (167 desc) | 2017-08-27 – 2018-11-04 | 2 | ecef | −0.03 | −0.16 | 1.27 |  |
|  |  |  |  | pygmtsar | −0.02 | −0.17 | 2.01 | JAXA: maximum 60.77 m [2] |
| ALOS-2 ScanSAR | Rosamond (67 asc) | 2021-12-02 – 2022-12-15 | 2 | ecef | −0.03 | −0.88 | 2.72 |  |
|  |  |  |  | pygmtsar | −0.32 | −0.91 | 4.82 | JAXA: maximum 60.77 m [2] |
| Envisat ASAR IS2 | Rosamond (120 asc) | 2007-07-25 – 2007-10-03 | 3 | pygmtsar | +0.34 | −0.22 | 7.68 | ESA: below 10 m [3] |
| ERS-2 SAR | Rosamond (120 asc) | 2007-10-03 – 2007-12-12 | 3 | pygmtsar | +0.32 | +2.57 | 16.51 | ESA: mean 25.5 m [4] |
| NISAR L-band, frequency A | Alaska (15 desc) | 2026-06-27 – 2026-07-21 | 3 | ecef | −0.05 | +0.46 | 3.89 |  |
|  |  |  |  | pygmtsar | +1.23 | −0.14 | 7.71 |  |
|  |  |  |  | ecef (RAW) | +0.26 | +0.44 | 4.00 |  |
| NISAR L-band, frequency B | Alaska (15 desc) | 2026-06-27 – 2026-07-21 | 3 | ecef | +0.05 | +0.34 | 6.50 |  |
|  |  |  |  | pygmtsar | +0.16 | +0.52 | 13.45 |  |
|  |  |  |  | ecef (RAW) | +0.14 | +0.32 | 7.33 |  |
| NISAR L-band, frequency A | Oklahoma (142 desc) | 2026-06-24 – 2026-07-18 | 3 | ecef | −0.16 | +0.15 | 1.23 |  |
|  |  |  |  | pygmtsar | every visible reflector saturated |  |  |  |
|  |  | 2026-06-24 – 2026-07-18 | 3 | ecef (RAW) | +0.16 | +0.13 | 1.42 |  |
| NISAR L-band, frequency B | Oklahoma (142 desc) | 2026-06-24 – 2026-07-18 | 3 | ecef | +0.01 | +0.11 | 1.29 |  |
|  |  | 2026-07-18 | 1 | pygmtsar | +0.56 | +0.11 | 21.95 |  |
|  |  | 2026-06-24 – 2026-07-18 | 3 | ecef (RAW) | +0.02 | +0.09 | 1.44 |  |
| NISAR L-band, frequency A | Queensland (117 desc) | 2026-06-22 – 2026-07-16 | 3 | ecef | −0.03 | −0.07 | 0.63 |  |
|  |  |  |  | pygmtsar | +0.69 | −0.06 | 8.91 |  |
| NISAR L-band, frequency B | Queensland (117 desc) | 2026-06-22 – 2026-07-16 | 3 | ecef | −0.01 | −0.09 | 2.50 |  |
|  |  |  |  | pygmtsar | +0.19 | −0.10 | 9.08 |  |
| NISAR L-band, frequency A | Rosamond (34 asc) | 2026-06-28 – 2026-07-22 | 3 | ecef | −0.31 | −0.03 | 1.69 |  |
|  |  |  |  | pygmtsar | +0.92 | −0.01 | 4.81 |  |
|  |  |  |  | ecef (RAW) | +0.01 | −0.04 | 0.31 |  |
| NISAR L-band, frequency B | Rosamond (34 asc) | 2026-06-28 – 2026-07-22 | 3 | ecef | −0.01 | −0.04 | 0.68 |  |
|  |  |  |  | pygmtsar | +0.07 | −0.06 | 7.50 |  |
|  |  |  |  | ecef (RAW) | 0.00 | −0.06 | 0.76 |  |
| SAOCOM-1A StripMap S4 | CASLEO (41 asc) | 2026-01-24 – 2026-11-08 | 3 | ecef | +0.06 | −0.23 | 1.96 |  |
| SAOCOM-1B StripMap S4 | CASLEO (41 asc) | 2026-01-16 – 2026-06-09 | 2 | ecef | −0.01 | −0.03 | 1.13 |  |
| SAOCOM-1A StripMap S3 | El Sosneado (152 desc) | 2026-01-13 – 2026-07-24 | 2 | ecef | −0.02 | −0.85 | 3.79 |  |
| SAOCOM-1B StripMap S3 | El Sosneado (152 desc) | 2026-02-06 – 2026-11-21 | 3 | ecef | +0.05 | −1.45 | 4.30 |  |
| SAOCOM-1A StripMap S5 | El Sosneado (42 asc) | 2026-02-04 – 2026-11-19 | 3 | ecef | +0.03 | +0.10 | 1.96 |  |
| SAOCOM-1B StripMap S5 | El Sosneado (42 asc) | 2026-01-27 – 2026-11-11 | 3 | ecef | −0.09 | −0.25 | 1.79 |  |
| Sentinel-1D IW | Oklahoma (107 asc) | 2026-07-25 – 2026-09-23 | 6 | ecef | +0.01 | −0.01 | 0.20 |  |
|  |  |  |  | pygmtsar | +1.63 | −0.10 | 6.45 |  |
|  |  |  |  | ecef (RAW) | +0.01 | −0.01 | 0.16 |  |
| Sentinel-1D IW | Oklahoma (34 asc) | 2026-07-20 – 2026-09-18 | 6 | ecef | 0.00 | 0.00 | 0.13 |  |
|  |  |  |  | pygmtsar | +1.41 | −0.12 | 6.86 |  |
|  |  |  |  | ecef (RAW) | 0.00 | 0.00 | 0.13 |  |
| Sentinel-1A IW | Queensland (111 asc) | 2016-05-11 – 2020-01-03 | 4 | ecef | +0.08 | +0.01 | 0.44 |  |
|  |  |  |  | pygmtsar | +1.42 | −0.12 | 6.96 |  |
|  |  |  |  | ecef (RAW) | +0.05 | 0.00 | 0.32 |  |
| Sentinel-1B IW | Queensland (111 asc) | 2019-12-04 – 2019-12-28 | 3 | ecef | +0.01 | −0.02 | 0.31 | Gisinger et al.: mean +0.01 samples / −0.01 lines [5] |
|  |  |  |  | pygmtsar | +1.31 | −0.14 | 6.59 |  |
|  |  |  |  | ecef (RAW) | +0.01 | 0.00 | 0.19 |  |
| Sentinel-1A IW | Queensland (9 asc) | 2019-12-15 – 2020-02-13 | 6 | ecef | +0.05 | +0.01 | 0.31 |  |
|  |  |  |  | pygmtsar | +1.57 | −0.02 | 5.71 |  |
|  |  |  |  | ecef (RAW) | +0.01 | 0.00 | 0.25 |  |
| Sentinel-1A IW | Rosamond (64 asc) | 2022-10-16 | 1 | ecef | +0.04 | 0.00 | 0.35 |  |
|  |  |  |  | pygmtsar | +1.38 | −0.07 | 6.09 |  |
|  |  |  |  | ecef (RAW) | −0.01 | 0.00 | 0.35 |  |
| Sentinel-1C IW | Rosamond (64 asc) | 2026-07-28 – 2026-08-21 | 2 | ecef | +0.01 | +0.01 | 0.32 |  |
|  |  |  |  | pygmtsar | +1.41 | −0.06 | 6.36 |  |
|  |  |  |  | ecef (RAW) | +0.01 | +0.01 | 0.29 |  |
| Sentinel-1D IW | Rosamond (64 asc) | 2026-07-22 – 2026-08-27 | 4 | ecef | −0.01 | +0.01 | 0.39 |  |
|  |  |  |  | pygmtsar | +1.37 | −0.07 | 5.99 |  |
|  |  |  |  | ecef (RAW) | −0.01 | +0.01 | 0.45 |  |
| Sentinel-1C IW | Rosamond (71 desc) | 2026-07-28 – 2026-08-21 | 3 | ecef | 0.00 | −0.01 | 0.14 |  |
|  |  |  |  | pygmtsar | +1.36 | −0.22 | 5.78 |  |
|  |  |  |  | ecef (RAW) | 0.00 | −0.01 | 0.16 |  |
| Sentinel-1D IW | Rosamond (71 desc) | 2026-07-22 – 2026-08-15 | 3 | ecef | −0.01 | −0.01 | 0.14 |  |
|  |  |  |  | pygmtsar | +1.41 | −0.20 | 5.75 |  |
|  |  |  |  | ecef (RAW) | 0.00 | 0.00 | 0.11 |  |

[1] JAXA, 9.3 m RMS, SCV13 Table 2: 'Geometric 9.3m(RMS): Strip mode', 615 data, specification 100 m, page 4.
[2] JAXA, 60.77 m maximum, page 2.
[3] ESA, Miranda et al. 2013: below 10 m, PDF page 13 of 17 (running text of the geolocation section; the file has no printed page numbers on that page).
[4] ESA (Meadows et al. 2010): 25.5 m mean (1995–1999), PDF page 13 of 15 (section 'Image localisation', Fig. 15).
[5] Gisinger et al. 2021, Table VIII, row IW (Sentinel-1B), TUM/DLR processing: range +0.03 m, azimuth −0.18 m (means), page 22; the paper's sign convention for this table is not stated by the document. Converted to pixels with 2.330 m per sample (slant range spacing) and 14.067 m per line (spacing source: the median over the 67 held Sentinel-1B annotations of Queensland track 111 (imageInformation: rangePixelSpacing 2.329562 to 2.329562 m, azimuthPixelSpacing 14.06643 to 14.06846 m)).

- Envisat and ERS-2 include the ESA geolocation corrections (the transmit-to-receive azimuth term R / c, the measured range constants and,
  for Envisat, the oscillator rate correction). ERS-2 had gyroscope failures, so its azimuth varies from date to date.

Processors: git core 8006333c7c8c / 933fe150d724 / ba09bba990cd, modules 1fa4fd79910f / 32cb8e41c9f2 / dc195765693f (dirty). 2026-12-25
