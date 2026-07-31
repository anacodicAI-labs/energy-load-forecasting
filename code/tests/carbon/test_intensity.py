from __future__ import annotations

import pandas as pd
import pytest

from cuad.carbon.factors import FACTORS, OTHER_CODE
from cuad.carbon.intensity import carbon_intensity


def _mix(rows: list[tuple[str, float]], ts: str = "2024-01-01T00") -> pd.DataFrame:
    stamp = pd.Timestamp(ts, tz="UTC")
    return pd.DataFrame(
        [{"timestamp": stamp, "fueltype": ft, "gen_mwh": g} for ft, g in rows]
    )


def test_weighted_average_basic():
    df = _mix([("NG", 100), ("WND", 100)])
    out = carbon_intensity(df)
    expected = (100 * FACTORS["NG"] + 100 * FACTORS["WND"]) / 200
    assert out.iloc[0] == pytest.approx(expected)


def test_negative_gen_is_clipped():
    df = _mix([("NG", 100), ("WAT", -20)])
    out = carbon_intensity(df)
    # WAT is clipped to 0, so only NG contributes.
    assert out.iloc[0] == pytest.approx(FACTORS["NG"])


def test_unknown_code_warns_and_uses_other():
    df = _mix([("XYZ", 50), ("NG", 50)])
    with pytest.warns(UserWarning):
        out = carbon_intensity(df)
    expected = (50 * FACTORS[OTHER_CODE] + 50 * FACTORS["NG"]) / 100
    assert out.iloc[0] == pytest.approx(expected)


def test_unknown_code_never_crashes():
    df = _mix([("ZZZ", 10)])
    with pytest.warns(UserWarning):
        out = carbon_intensity(df)
    # Single unknown fuel -> intensity equals the OTH factor.
    assert out.iloc[0] == pytest.approx(FACTORS[OTHER_CODE])


def test_zero_total_generation_is_nan():
    df = _mix([("WAT", -5), ("WND", 0)])
    out = carbon_intensity(df)
    assert pd.isna(out.iloc[0])


def test_multiple_hours_sorted():
    df = pd.concat(
        [
            _mix([("NG", 100)], ts="2024-01-01T01"),
            _mix([("WND", 100)], ts="2024-01-01T00"),
        ],
        ignore_index=True,
    )
    out = carbon_intensity(df)
    assert list(out.index) == sorted(out.index)
    assert out.iloc[0] == pytest.approx(FACTORS["WND"])
    assert out.iloc[1] == pytest.approx(FACTORS["NG"])


def test_factors_cover_all_isne_codes():
    for code in ["COL", "NG", "NUC", "OIL", "OTH", "SUN", "WAT", "WND"]:
        assert code in FACTORS and FACTORS[code] > 0
