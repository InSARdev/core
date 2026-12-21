# Sentinel-1 instrument calibration constants

The calibration constants of Sentinel-1 RAW focusing, per unit and validity interval, from every AUX_INS (instrument
auxiliary) and AUX_ITC (instrument timing calibration) product of the SAR Mission Performance Cluster (SAR-MPC)
archive. The per-datatake internal delay is not here: it is measured from each datatake's own PG calibration pulses,
selected and combined as `pgPccParamsList` says.

| File | Source | Layout | Bytes | SHA-256 |
|---|---|---|---|---|
| `s1cal.json` | https://sar-mpc.eu/api/v1/?product_type=AUX_CAL, fetched 2026-12-18: 131 AUX_CAL products | `units`: per unit the intervals, each from `start` until the next one, mapping each TOPS swath (IW1-IW3, EW1-EW5) and polarisation to the keys of its patterns and its two constants; `patterns`: each distinct pattern once; `checksums`: MD5 of every product zip | 5770525 | `71fa7b15af105cbd0090064097de77dd45232c8329bdf43f8b5c01105960a648` |
| `s1aux.json` | https://sar-mpc.eu/api/v1/?product_type=AUX_INS and AUX_ITC, fetched 2026-12-21: 100 AUX_INS and 12 AUX_ITC products | `units`: per unit (S1A..S1D) the intervals, each from `start` until the next one; `ins_timing`: per AUX_INS product name the `swstBias` and `azimuthTimeBias` (null where the product lacks it); `ins_timing_unlisted`: per AUX_INS that SLC manifests name but the archive no longer lists, `timing_of` (the listed product whose timing it carries), `source` and `reason` (`s1aux_table.py` item 5); `checksums`: MD5 of every product zip, null for an AUX_INS of `ins_timing_unlisted` | 173629 | `6abf9978bd8fdea52233552a27c9caa43547bfd507254f20e257082ce5b19c80` |
| `s1pp1.json` | https://sar-mpc.eu/api/v1/?product_type=AUX_PP1, fetched 2026-12-21: 175 AUX_PP1 products | `units`: per unit the applicable products, each row from `start` until `stop` with the product's name `aux_pp1` and `generation`, and `gains`: per TOPS swath (IW1-IW3, EW1-EW5) and polarisation (HH, HV, VV, VH) the SLC processing gain; `checksums`: MD5 of every product zip | 36972 | `664af965703b52e2185710f079c48937ea7f7c142464694096f6a1eea1152979` |

Each interval keeps the source's decimal strings (seconds): AUX_INS `swstBias`, `azimuthTimeBias`, `deltaTGuard1`,
`deltaTSuppr`, `deltaTXLatch` (one value over all swaths and polarisations), `pgPccParamsList` per polarisation
(one list over all swaths) and `pgReference` per polarisation and swath ([re, im], the PG product of reference ESA's L1
divides the measured PG product by: real for a co-pol; a cross-pol's phase is the phase between its receive channel and
the co-pol's, -2.217 rad for VH of S1A, -1.773 of S1C, -1.729 of S1D IW1); `rxVariation` per swath and receive
polarisation (H, V): [gainTrendCoefficients, gainOvershootCoefficients] of rxVariationCorrectionParams, the receiver gain
across the receive window (dB, t in us from the window start: a exp(-b t) sin(d t + phi) + c plus
(p4 t'^4 + ... + p0) / (q2 t'^2 + q1 t' + q0) at t' = t + SWST - TXPL; Remote Sens. 2025, 17, 3474, Appendix A); AUX_ITC `rangeCalibration`, `azimuthCalibration` (instrumentTimingCalibrationReference)
and `itc_offsets_nonzero`, the count of nonzero per-swath offsets (0 in every product); `itc_applied`, whether the
AUX_ITC values count (below); `aux_ins` and `aux_itc` name the applicable products. `null`: no applicable AUX_ITC or no such field.

Applicable product at time t (the selection of the SAR-MPC API documentation, https://sar-mpc.eu/doc/api/): of the
products of the unit with validity_start <= t < validity_stop, the newest generation (the G time of the name).

| Unit | Start | swstBias (s) | azimuthTimeBias (s) | ITC range (s) | ITC azimuth (s) | ITC applied | Range total (ns) | Azimuth total (us) |
|---|---|---|---|---|---|---|---|---|
| S1A | 2014-04-02T00:00:00 | `0` | `None` | `None` | `None` | no | +0.0000 | +0.000 |
| S1A | 2014-04-06T13:30:00 | `-8.2256909e-009` | `0` | `None` | `None` | no | -8.2257 | +0.000 |
| S1A | 2016-06-27T00:00:00 | `-8.2256909e-009` | `0` | `7.4103e-10` | `6.3522e-06` | yes | -7.4847 | +6.352 |
| S1B | 2016-04-22T00:00:00 | `-7.509862e-009` | `0` | `-1.2855e-10` | `-3.5523e-05` | yes | -7.6384 | -35.523 |
| S1C | 2024-12-04T00:00:00 | `-5.9341056e-009` | `-1.9685e-05` | `0.0` | `0.0` | no | -5.9341 | -19.685 |
| S1C | 2025-03-26T00:00:00 | `-5.9341056e-009` | `-1.9685e-05` | `2.2916e-09` | `-1.9685e-05` | no | -5.9341 | -19.685 |
| S1C | 2025-05-19T09:48:46 | `-5.9341056e-009` | `-1.9685e-05` | `0.0` | `0.0` | no | -5.9341 | -19.685 |
| S1D | 2025-11-04T00:00:00 | `-8.2256909e-009` | `0` | `0.0` | `0.0` | yes | -8.2257 | +0.000 |
| S1D | 2025-11-10T00:00:00 | `-6.4576909e-009` | `-6.6299000e-005` | `0.0` | `0.0` | no | -6.4577 | -66.299 |

Range total = swstBias + ITC rangeCalibration; azimuth total = azimuthTimeBias + ITC azimuthCalibration; the ITC terms only
where `itc_applied`. The timing calibration is the AUX_INS one when that carries it (a nonzero azimuthTimeBias: S1C, S1D),
else the AUX_ITC one (S1A, S1B), never both.

Notes from the products and the measurements:
- S1C: AUX_ITC V20250326 (G20250512) carries rangeCalibration 2.2916e-09 and azimuthCalibration -1.9685e-05. The AUX_INS
  generations of 2025-05 onwards moved the same values into AUX_INS (swstBias -8.2256909e-09 -> -5.9341056e-09, a change of
  2.2916e-09; azimuthTimeBias 0 -> -1.9685e-05), for validities from 2024-12-04, while AUX_ITC V20250326 stays applicable by
  the selection rule until V20250519T094846: taken literally, the published products count the S1C calibration twice from
  2025-03-26 to 2025-05-19T09:48:46 (range -3.6425 ns, azimuth -39.370 us). Measured on the Rosamond reflectors (track 64,
  IW1 and IW2, 2025-04-21 to 2025-07-02, ESA's SLC minus the RAW backprojection with the single values, paired per reflector
  and date): ESA's original SLCs of the window carry no S1C calibration at all (range +0.341 / +0.342 m against the later
  dates, the 0.344 m of the old swstBias; along-track -0.08 / -0.16 m, the 0.135 m of the azimuth bias; S1A of the same
  weeks +0.031 / +0.005 m and -0.004 / +0.021 m), and the RAW backprojection with -5.9341 ns and -19.685 us is consistent in
  and out of the window. The instrument did not change: the table gives the single values throughout (itc_applied no).
- S1A before 2014-04-06T13:30 and S1D from 2025-11-04 to 2025-11-10 (commissioning) have the uncalibrated values.
- Superseded generations carry other values (S1A and S1B AUX_ITC G20230330: 1.1281e-09 / 1.2873e-05 and
  6.4566e-11 / -4.9701e-05; S1A 2014 AUX_INS generations with swstBias 0); the newest generation replaces them.
- deltaTGuard1, deltaTSuppr, deltaTXLatch have one value in every applicable product of every unit.
- ESA's IPF applies swstBias to the SLC range start (slantRangeTime = receive window start - swstBias, exact to 0.3 ps on
  S1A to S1D); the AUX_ITC range and azimuth constants are not applied to the SLC timing (they are ETAD's).

Licence: Copernicus Sentinel data licence (rev. 1), https://cds.climate.copernicus.eu/licences/ec-sentinel; see
`LICENSE`. `s1aux.json`, `s1cal.json` and `s1pp1.json` carry the notice it requires for modified data in their `notice` field.

`s1pp1.json` keeps the source's decimal strings: the `gain` of slcProcParams/swathParamsList/swathParams of the products
IW_SLC__1 (IW1-IW3) and EW_SLC__1 (EW1-EW5), four values in the order HH HV VV VH (S1-RS-MDA-52-7443 Table 4-14,
slcSwathParamsType: the gain applied to each output sample in the azimuth processing; the procGain of DI-MPC-IPFDPM
6.3.4.1.2 step 10, an amplitude). The S1A products generated in 2014 hold one gain per swath without a count, taken for
every polarisation; none of them is applicable. A row starts at a validity start where the applicable product changes;
`stop` is the next row's start, or the product's validity stop for the last row. The selection rule is the one above.
ESA balances the level of each unit's AUX_CAL elevation antenna pattern with this gain: S1A's IW gains are about 1e6
(every applicable S1A product from 2014-04-06T13:30 on has the same gains), S1B's 1.0e6 to 1.1e6, and S1C's and S1D's about
1e7, with patterns about 100 to 180 times S1A's (measured 2026-12-21).

`s1cal.json` keeps the source's decimal strings: per swath and polarisation the `elevationAntennaPattern`
(`beamNominalNearRange`, `beamNominalFarRange`, `elevationAngleIncrement`, `count` and `values`; `form` `iq`: I Q pairs of
`count` complex values about the boresight, `(k - (count - 1) / 2) elevationAngleIncrement` degrees; `real`: `count` real values,
the first S1A product of 2014-04-02 only), the `azimuthAntennaPattern` and `azimuthAntennaElementPattern`
(`azimuthAngleIncrement`, `count`, `values`), `absoluteCalibrationConstant` and `noiseCalibrationFactor`. The API's validity
times are compared as datetimes (some carry a `Z`). Measured against ESA's SLC annotation (Rosamond, track 64, 2026-07-22 S1D
and 2026-07-28 S1C, IW1 and IW2 VV): the pattern of the applicable product at the annotated `elevationAngle - roll` equals the
annotated `elevationPattern` exactly on S1C, and within 0.001 rad (sd 0.011 rad) on S1D.

## Conversion

`s1aux_table.py` downloads every product the API lists into a download folder (kept files are reused, each zip's
MD5 checked against the listing), reads each `data/s1?-aux-ins.xml` or `s1?-aux-itc.xml` and writes `s1aux.json`:

    python3.13 -I s1aux_table.py <download folder>

`units` keeps only the applicable (newest) generation per interval; `ins_timing` keeps the two timing biases of
every listed AUX_INS generation and the documented unlisted ones of `ins_timing_unlisted` (s1aux_table.py item 5), so
the timing an SLC's IPF applied is read from the AUX_INS its manifest names.

`s1cal_table.py` does the same for AUX_CAL (`data/s1?-aux-cal.xml`) and writes `s1cal.json`:

    python3.13 -I s1cal_table.py <download folder>

`s1pp1_table.py` does the same for AUX_PP1 (`data/s1?-aux-pp1.xml`) and writes `s1pp1.json`:

    python3.13 -I s1pp1_table.py <download folder>

A new product (a new validity or a new generation) appears in the listing: rerunning the script and comparing the
`units` of the new `s1aux.json` with this one shows whether a constant changed. The API gives some validity times with a `Z` and some without (all UTC): the
script keeps them as naive UTC times.
