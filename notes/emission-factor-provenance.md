# Emission-factor provenance (CUAD-STLF carbon intensity)

This documents where each of the eight lifecycle emission factors in
`code/src/cuad/carbon/factors.py` comes from, and the case for the one genuinely
discretionary choice (OTH). **No numeric value is being changed here** -- this is
attribution only. All values are gCO2-equivalent per kWh, lifecycle.

Why this note exists: the values were introduced in a single commit (`d87baa8`,
2026-07-15) whose message recorded no provenance, so the module docstring was the
sole record of where the numbers came from -- and it was only partly accurate
(it attributed all eight to AR5 and cited IPCC SRREN for oil). That single point
of partly-wrong truth is why this note and the corrected docstring were needed.

## Provenance table

| EIA code | Value | Source | AR5 range (min/med/max) |
|---|---|---|---|
| COL | 820 | IPCC AR5 WGIII Annex III Table A.III.2, coal-PC median | 740 / 820 / 910 |
| NG  | 490 | IPCC AR5 Annex III, gas combined-cycle median | 410 / 490 / 650 |
| NUC | 12  | IPCC AR5 Annex III, nuclear median | - |
| SUN | 48  | IPCC AR5 Annex III, utility-scale solar PV median | - |
| WAT | 24  | IPCC AR5 Annex III, hydropower median | - |
| WND | 11  | IPCC AR5 Annex III, onshore wind median | - |
| OIL | 650 | **Not AR5** (AR5 has no oil). Carbon Explorer Table 2; CarbonCast Table 1 (650 lifecycle / 406 direct) | n/a |
| OTH | 230 | **Not a published value for this bucket.** AR5 dedicated-biomass median used as a proxy (our modeling choice) | 130 / 230 / 420 |

References:
- IPCC AR5, WGIII (2014), Annex III, Table A.III.2. https://www.ipcc.ch/report/ar5/wg3/
- Carbon Explorer: Acun et al., ASPLOS '23, DOI 10.1145/3575693.3575754 (Table 2:
  Wind 11, Solar 41, Water 24, Oil 650, Natural Gas 490, Coal 820, Nuclear 12,
  Other/Biofuels 230).
- CarbonCast: Maji et al., BuildSys '22, DOI 10.1145/3563357.3564079 (Table 1:
  Oil 650 lifecycle / 406 direct; and, as SEPARATE categories, Other 700 and
  Biomass 230).

Two provenance points worth keeping straight:
- **AR5 has no oil.** The earlier docstring attributed OIL 650 to "IPCC SRREN
  2011 / IEA"; that attribution was removed. 650 traces cleanly to Carbon
  Explorer and CarbonCast, which both list exactly 650 for oil.
- **This table is not a copy of Carbon Explorer.** Our SUN = 48 is the AR5
  utility-scale PV median, whereas Carbon Explorer uses 41 (rooftop). Seven of
  our eight values coincide with Carbon Explorer's Table 2, but SUN does not.

## The OTH choice: 230 vs CarbonCast's 700

EIA's fuel-type-data feed reports generation under exactly eight codes
(COL, NG, NUC, OIL, OTH, SUN, WAT, WND). **OTH is a single aggregated bucket:
the feed carries only a total MWh for it, with no sub-fuel breakdown.** In
EIA-930 terms "Other" is a residual category (biomass/wood, refuse/MSW, landfill
gas, and miscellaneous sources not in the named fuels). For the July 2019 week
files used here, OTH is:

- **ISO-NE (ISNE): ~4.95% of generation** -- not negligible.
- **CAISO (CISO): ~0.04% of generation** -- negligible.

**Case for 230.** For ISO-NE the "other" bucket is dominated by biomass, wood,
refuse, and landfill gas -- i.e. it behaves much more like CarbonCast's
"Biomass" category (230) than its higher "Other" category (700, which captures
higher-emitting unspecified/fossil residuals). Mapping EIA OTH to the AR5
biomass median (230) is therefore a defensible mid-range choice for a
biomass/refuse-dominated bucket, and it keeps OTH consistent with the AR5
methodology used for the other renewables.

**Honest caveat.** Refuse/MSW combustion is more carbon-intensive than dedicated
biomass (its non-biogenic fraction burns like a fossil fuel). If ISO-NE's "other"
is substantially refuse rather than wood/biomass, the true factor is higher than
230, trending toward CarbonCast's 700 for the refuse portion. **We cannot
resolve the split from the data we have:** the EIA feed does not decompose OTH,
and EIA publishes no fixed per-balancing-authority composition for it. So the
"correct" factor for this bucket is **unresolvable from public data available to
us**; 230 is a documented low-to-mid-range modeling choice, not a measured value.

**Sensitivity (computed, values unchanged here).** Sweeping OTH across the AR5
biomass range moves the HVAC flex-6 capped-savings headline from **7.24%
(OTH=130) to 6.17% (OTH=420)** on ISO-NE -- about a 1.1 pp spread around the
6.86%-era baseline, so the OTH choice is load-bearing for ISO-NE. On CAISO the
effect is negligible because OTH is ~0.04% of generation. The AR5 range (130-420)
brackets plausible *biomass* values but not CarbonCast's 700 "Other" (refuse-
heavy) case, which sits well outside it: at **OTH=700 the ISO-NE HVAC flex-6
headline falls to 5.26%** (-1.60 pp vs the 6.86% no-floor baseline; equivalently
7.22% -> 5.69%, -1.53 pp, under the current floored scheduler). The EV headline
is insensitive to OTH at any value (delta < 0.04 pp both grids). So if ISO-NE's
"other" is genuinely refuse-dominated, the HVAC headline does NOT survive intact
-- another reason the 230-vs-700 choice must be stated, not buried.

**Bottom line.** OTH = 230 is the one value in the table that is a modeling
decision rather than a citation. It is defensible for a biomass-dominated
"other" bucket and is the AR5-consistent choice, but the underlying composition
is not determinable from the public data we have, and a refuse-heavy reading
would justify a higher value. This is worth stating plainly rather than
implying 230 is authoritative for the category.
