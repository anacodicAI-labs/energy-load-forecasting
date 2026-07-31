from __future__ import annotations

from datetime import date

from cuad.data.sources import eia_fuel_mix
from cuad.data.sources.eia_fuel_mix import _PAGE_SIZE, FUELTYPES, fetch_eia_fuel_mix


class _FakeResp:
    def __init__(self, data: list[dict]) -> None:
        self._data = data

    def raise_for_status(self) -> None:
        pass

    def json(self) -> dict:
        return {"response": {"data": self._data}}


def _row(period: str, fueltype: str, value: str) -> dict:
    return {"period": period, "respondent": "ISNE", "fueltype": fueltype, "value": value}


def test_synthetic_fallback_schema(tmp_path):
    df = fetch_eia_fuel_mix(
        date(2024, 1, 1), date(2024, 1, 2), region="ISO-NE",
        raw_dir=tmp_path, api_key="", use_synthetic_if_missing=True,
    )
    assert list(df.columns) == ["timestamp", "fueltype", "gen_mwh"]
    assert len(df) > 0
    assert str(df["timestamp"].dt.tz) == "UTC"
    assert (df["gen_mwh"] >= 0).all()
    assert set(df["fueltype"]).issubset(set(FUELTYPES))


def test_mocked_api_parses_rows(tmp_path, monkeypatch):
    data = [
        _row("2024-01-01T00", "NG", "5000"),
        _row("2024-01-01T00", "NUC", "3200"),
        _row("2024-01-01T01", "NG", "4800"),
    ]

    def fake_get(*args, **kwargs):
        offset = kwargs["params"]["offset"]
        return _FakeResp(data if offset == 0 else [])

    monkeypatch.setattr(eia_fuel_mix.requests, "get", fake_get)

    df = fetch_eia_fuel_mix(
        date(2024, 1, 1), date(2024, 1, 1), region="ISO-NE",
        raw_dir=tmp_path, api_key="KEY",
    )
    assert list(df.columns) == ["timestamp", "fueltype", "gen_mwh"]
    assert str(df["timestamp"].dt.tz) == "UTC"
    # sorted by [timestamp, fueltype]: (00 NG), (00 NUC), (01 NG)
    assert df["gen_mwh"].tolist() == [5000.0, 3200.0, 4800.0]


def test_pagination_follows_offset(tmp_path, monkeypatch):
    page0 = [_row("2024-01-01T00", "NG", "1") for _ in range(_PAGE_SIZE)]
    page1 = [_row("2024-01-01T01", "NG", "2"), _row("2024-01-01T02", "NG", "3")]
    calls = {"n": 0}

    def fake_get(*args, **kwargs):
        calls["n"] += 1
        offset = kwargs["params"]["offset"]
        if offset == 0:
            return _FakeResp(page0)
        if offset == _PAGE_SIZE:
            return _FakeResp(page1)
        return _FakeResp([])

    monkeypatch.setattr(eia_fuel_mix.requests, "get", fake_get)

    df = fetch_eia_fuel_mix(
        date(2024, 1, 1), date(2024, 1, 1), region="ISO-NE",
        raw_dir=tmp_path, api_key="KEY",
    )
    # full first page -> keep going; short second page -> stop. Two calls total.
    assert calls["n"] == 2
    assert len(df) == _PAGE_SIZE + 2


def test_cache_round_trip(tmp_path, monkeypatch):
    data = [_row("2024-01-01T00", "WND", "700")]

    def fake_get(*args, **kwargs):
        offset = kwargs["params"]["offset"]
        return _FakeResp(data if offset == 0 else [])

    monkeypatch.setattr(eia_fuel_mix.requests, "get", fake_get)

    first = fetch_eia_fuel_mix(
        date(2024, 1, 1), date(2024, 1, 1), region="ISO-NE",
        raw_dir=tmp_path, api_key="KEY",
    )
    # Second call must read the CSV cache, not the API (which would now raise).
    def boom(*args, **kwargs):
        raise AssertionError("cache miss: API should not be called")

    monkeypatch.setattr(eia_fuel_mix.requests, "get", boom)
    second = fetch_eia_fuel_mix(
        date(2024, 1, 1), date(2024, 1, 1), region="ISO-NE",
        raw_dir=tmp_path, api_key="KEY",
    )
    assert list(second.columns) == ["timestamp", "fueltype", "gen_mwh"]
    assert second["gen_mwh"].tolist() == first["gen_mwh"].tolist()
    assert str(second["timestamp"].dt.tz) == "UTC"
