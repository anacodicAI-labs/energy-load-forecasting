"""Lifecycle greenhouse-gas emission factors by EIA fuel type code.

Values are gCO2-equivalent per kWh, lifecycle (not just combustion).

Primary source: IPCC AR5, WG3 (2014), Annex III, Table A.III.2 - median
lifecycle GHG emissions of electricity generation technologies.
    https://www.ipcc.ch/report/ar5/wg3/  (Annex III, Table A.III.2)

Per-code notes:
    COL 820  coal (AR5 median).
    NG  490  gas combined cycle (AR5 median).
    NUC  12  nuclear (AR5 median).
    SUN  48  utility-scale solar PV (AR5 median).
    WAT  24  hydropower (AR5 median).
    WND  11  onshore wind (AR5 median).
    OIL 650  petroleum is not in the AR5 headline median table; 650 is a
             commonly cited lifecycle estimate for oil-fired generation
             (IPCC SRREN 2011 / IEA), used here as a documented value.
    OTH 230  ISO-NE "other" is a mix of refuse, biomass, and landfill gas.
             AR5's dedicated biomass median (230) is used as a documented
             mid-range proxy; refuse/MSW would push this higher, so 230 is
             a conservative midpoint for the blended category.
"""
from __future__ import annotations

# EIA fuel type code -> lifecycle emission factor (gCO2eq/kWh).
FACTORS: dict[str, float] = {
    "COL": 820.0,
    "NG": 490.0,
    "NUC": 12.0,
    "OIL": 650.0,
    "SUN": 48.0,
    "WAT": 24.0,
    "WND": 11.0,
    "OTH": 230.0,
}

# Fallback code for unknown / blended fuel types.
OTHER_CODE: str = "OTH"
