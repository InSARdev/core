# Geolocation accuracy: corner reflectors

![Corner-reflector geolocation accuracy](assets/CR.jpg)

Measured by the InSARdev verification suite on GNSS-surveyed corner reflectors (final records of the development versions,
2026-12-02). Three numbers per row, over the judged reflector-dates (the reflectors that face the sensor, with a valid surveyed position):

- **Range, samples** and **Azimuth, lines**: the median offset of the reflector peak from its surveyed position, in pixels of the
  stored transform (range at the surveyed height). Range is positive away from the sensor, azimuth positive in the flight direction.
- **RMSE, m (ground)**: the root mean square of the horizontal distance between the peak and the surveyed position in the geocoded
  output, sqrt(mean(d_east^2 + d_north^2)); the same definition for every mission.
- **Published**: the value of the held source beside the measurement, never used as an expected value. A published horizontal
  statistic (JAXA, ESA) is one ground-metre number and is shown in metres as published, to compare with the RMSE; a published range or
  azimuth offset (Gisinger et al. 2021) is converted to pixels with the held spacings (footnote). The footnotes give source and page.

`insardev_ecef` removes the troposphere (ERA5) and the ionosphere (IONEX) in the transform; `insardev_pygmtsar` leaves the
atmosphere to the analysis. NISAR is shown for both frequencies (A and B) on the 4 x 4 m grid; its values are from provisional
pre-release products, accepted as they are.

| Mission | Site (track) | Dates | Number of dates | Preprocessor | Range, samples (median) | Azimuth, lines (median) | RMSE, m (ground) | Published |
|---|---|---|---|---|---|---|---|---|
| ALOS-1 FBD | Rosamond (216 asc) | 2007-07-03 – 2007-10-03 | 3 | pygmtsar | −0.13 | +0.23 | 2.18 | JAXA: RMS 9.3 m [1] |
| ALOS-2 ScanSAR WBS | Rosamond (167 desc) | 2017-08-27 – 2018-11-04 | 2 | pygmtsar | −0.01 | +0.07 | 6.48 | JAXA: maximum 60.77 m [2] |
| Envisat ASAR IS2 | Rosamond (120 asc) | 2007-07-25 – 2007-10-03 | 3 | pygmtsar | +0.34 | −0.22 | 7.89 | ESA: below 10 m [3] |
| ERS-2 SAR | Rosamond (120 asc) | 2007-10-03 – 2007-12-12 | 3 | pygmtsar | +0.33 | +2.56 | 16.40 | ESA: mean 25.5 m [4] |
| NISAR L-band, frequency A | Alaska (15 desc) | 2026-06-27 – 2026-07-21 | 3 | ecef | +0.08 | −1.04 | 4.44 |  |
|  |  |  |  | pygmtsar | +1.04 | −1.06 | 6.74 |  |
| NISAR L-band, frequency B | Alaska (15 desc) | 2026-06-27 – 2026-07-21 | 3 | ecef | +0.07 | −1.02 | 5.12 |  |
|  |  |  |  | pygmtsar | every visible reflector saturated |  |  |  |
| NISAR L-band, frequency A | Oklahoma (142 desc) | 2026-06-24 – 2026-07-18 | 3 | ecef | +0.03 | +0.40 | 1.69 |  |
|  |  |  |  | pygmtsar | every visible reflector saturated |  |  |  |
| NISAR L-band, frequency B | Oklahoma (142 desc) | 2026-06-24 – 2026-07-18 | 3 | ecef | +0.09 | +0.29 | 4.14 |  |
|  |  | 2026-07-18 | 1 | pygmtsar | +0.06 | +0.32 | 2.34 |  |
| NISAR L-band, frequency A | Queensland (117 desc) | 2026-06-22 – 2026-07-16 | 3 | ecef | −0.04 | −0.01 | 1.44 |  |
|  |  |  |  | pygmtsar | +1.37 | −0.01 | 12.18 |  |
| NISAR L-band, frequency B | Queensland (117 desc) | 2026-06-22 – 2026-07-16 | 3 | ecef | −0.06 | −0.03 | 5.45 |  |
|  |  |  |  | pygmtsar | +0.31 | −0.02 | 12.11 |  |
| NISAR L-band, frequency A | Rosamond (34 asc) | 2026-06-28 – 2026-07-22 | 3 | ecef | −0.32 | 0.00 | 1.78 |  |
|  |  |  |  | pygmtsar | +0.72 | +0.01 | 3.53 |  |
| NISAR L-band, frequency B | Rosamond (34 asc) | 2026-06-28 – 2026-07-22 | 3 | ecef | +0.06 | +0.01 | 3.56 |  |
|  |  |  |  | pygmtsar | +0.09 | +0.01 | 4.38 |  |
| Sentinel-1 IW | Oklahoma (107 asc) | 2026-07-25 – 2026-09-23 | 6 | ecef | +0.01 | −0.01 | 0.33 |  |
|  |  |  |  | pygmtsar | +1.63 | −0.11 | 5.97 |  |
| Sentinel-1 IW | Oklahoma (34 asc) | 2026-07-20 – 2026-09-18 | 6 | ecef | 0.00 | 0.00 | 0.28 |  |
|  |  |  |  | pygmtsar | +1.42 | −0.17 | 6.13 |  |
| Sentinel-1 IW | Queensland (111 asc) | 2016-05-11 – 2019-12-16 | 4 | ecef | +0.05 | −0.01 | 1.17 | Gisinger et al.: mean +0.01 samples / −0.01 lines [5] |
|  |  |  |  | pygmtsar | +1.33 | −0.21 | 5.13 |  |
| Sentinel-1 IW | Rosamond (64 asc) | 2022-10-16 – 2026-08-27 | 7 | ecef | +0.01 | +0.01 | 0.90 |  |
|  |  |  |  | pygmtsar | +1.39 | −0.08 | 5.97 |  |
| Sentinel-1 IW | Rosamond (71 desc) | 2026-07-22 – 2026-08-21 | 6 | ecef | −0.01 | −0.01 | 0.72 |  |
|  |  |  |  | pygmtsar | +1.31 | −0.22 | 5.23 |  |

[1] JAXA, 9.3 m RMS, SCV13 Table 2: 'Geometric 9.3m(RMS): Strip mode', 615 data, specification 100 m, page 4.
[2] JAXA, 60.77 m maximum, page 2.
[3] ESA, Miranda et al. 2013: below 10 m, PDF page 13 of 17 (running text of the geolocation section; the file has no printed page numbers on that page).
[4] ESA (Meadows et al. 2010): 25.5 m mean (1995–1999), PDF page 13 of 15 (section 'Image localisation', Fig. 15).
[5] Gisinger et al. 2021, Table VIII, row IW (Sentinel-1B), TUM/DLR processing: range +0.03 m, azimuth −0.18 m (means), page 22; the paper's sign convention for this table is not stated by the document. Converted to pixels with 2.330 m per sample (slant range spacing) and 14.071 m per line (spacing source: the S1-TD1A rows of Queensland (quantity text "one radar pixel (m_per_sample .. m)", "(m_per_line .. m)")).

- Envisat and ERS-2 include the ESA geolocation corrections (the transmit-to-receive azimuth term R / c, the measured range constants and,
  for Envisat, the oscillator rate correction). ERS-2 had gyroscope failures, so its azimuth varies from date to date.
- Sentinel-1 insardev_ecef reproduces ESA's worked example (FRM4SAR TN-200, reflector CR11, 2016-05-11) within 2 mm of its published error budget.

Processors: git core e199aa678471, modules 130193e68421 (dirty). 2026-12-02
