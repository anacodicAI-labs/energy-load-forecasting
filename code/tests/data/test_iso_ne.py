from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import pytest

from cuad.data.sources import iso_ne
from cuad.data.sources.calendar import LOCAL_TZ


def _day_rows(day: date) -> list[dict]:
    hours = pd.date_range(pd.Timestamp(day), periods=24, freq="h", tz=LOCAL_TZ)
    return [{"BeginDate": h.isoformat(), "Load": 12_000.0 + h.hour} for h in hours]


class _Resp:
    def __init__(self, status: int, payload: dict | None = None) -> None:
        self.status_code = status
        self._payload = payload or {}

    def json(self) -> dict:
        return self._payload


class _FakeSession:
    """Stands in for requests.Session: serves one local day per URL."""

    calls: list[str] = []
    fail_days: set[str] = set()

    def __init__(self) -> None:
        self.auth = None

    def mount(self, *args, **kwargs) -> None:
        pass

    def get(self, url: str, **kwargs) -> _Resp:
        day_str = url.rsplit("/", 1)[-1]
        _FakeSession.calls.append(day_str)
        if day_str in _FakeSession.fail_days:
            return _Resp(500)
        day = date(int(day_str[:4]), int(day_str[4:6]), int(day_str[6:]))
        return _Resp(200, {"HourlySystemLoads": {"HourlySystemLoad": _day_rows(day)}})


@pytest.fixture
def fake_api(monkeypatch):
    _FakeSession.calls = []
    _FakeSession.fail_days = set()
    monkeypatch.setattr(iso_ne.requests, "Session", _FakeSession)
    return _FakeSession


def _write_cache(raw_dir, first: date, last: date) -> None:
    rows = [r for d in pd.date_range(first, last, freq="D") for r in _day_rows(d.date())]
    df = iso_ne._normalize_load_df(pd.DataFrame(rows)).assign(region="ISO-NE")
    path = raw_dir / "iso_ne" / f"load_{first}_{last}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def _fetch(raw_dir, start: date, end: date, **kw):
    return iso_ne.fetch_iso_ne_load(start, end, raw_dir=raw_dir, username="u", password="p", **kw)


def test_year_chunks():
    assert iso_ne._year_chunks(date(2019, 6, 1), date(2021, 2, 1)) == [
        (date(2019, 6, 1), date(2019, 12, 31)),
        (date(2020, 1, 1), date(2020, 12, 31)),
        (date(2021, 1, 1), date(2021, 2, 1)),
    ]


def test_covering_cache_is_reused_and_only_new_years_fetched(tmp_path, fake_api):
    # An older multi-year cache covers 2021; only the 2020 days need the API.
    _write_cache(tmp_path, date(2021, 1, 1), date(2021, 1, 5))
    df = _fetch(tmp_path, date(2020, 12, 30), date(2021, 1, 2))

    assert fake_api.calls == ["20201230", "20201231"]
    assert len(df) == 4 * 24
    local_days = sorted(set(df["timestamp"].dt.tz_convert(LOCAL_TZ).dt.date))
    assert local_days == [date(2020, 12, 30), date(2020, 12, 31), date(2021, 1, 1), date(2021, 1, 2)]
    # Per-year chunks and the full range are cached for next time.
    assert (tmp_path / "iso_ne" / "load_2020-12-30_2020-12-31.csv").is_file()
    assert (tmp_path / "iso_ne" / "load_2020-12-30_2021-01-02.csv").is_file()


def test_second_call_needs_no_api_or_credentials(tmp_path, fake_api):
    _fetch(tmp_path, date(2020, 12, 30), date(2021, 1, 2))
    fake_api.calls = []
    df = iso_ne.fetch_iso_ne_load(date(2020, 12, 30), date(2021, 1, 2), raw_dir=tmp_path)
    assert fake_api.calls == []
    assert len(df) == 4 * 24


def test_year_with_a_failed_day_is_returned_but_not_cached(tmp_path, fake_api, capsys):
    fake_api.fail_days = {"20201231"}
    df = _fetch(tmp_path, date(2020, 12, 30), date(2021, 1, 1))

    assert len(df) == 2 * 24  # 2020-12-30 and 2021-01-01; the failed day is a gap
    assert "WARNING" in capsys.readouterr().out
    assert not (tmp_path / "iso_ne" / "load_2020-12-30_2020-12-31.csv").exists()
    assert (tmp_path / "iso_ne" / "load_2021-01-01_2021-01-01.csv").is_file()
    assert not (tmp_path / "iso_ne" / "load_2020-12-30_2021-01-01.csv").exists()

    # Next run retries only the year that had the failure.
    fake_api.fail_days = set()
    fake_api.calls = []
    df = _fetch(tmp_path, date(2020, 12, 30), date(2021, 1, 1))
    assert fake_api.calls == ["20201230", "20201231"]
    assert len(df) == 3 * 24


def test_missing_credentials_raise_only_when_a_fetch_is_needed(tmp_path, fake_api):
    with pytest.raises(RuntimeError, match="credentials missing"):
        iso_ne.fetch_iso_ne_load(date(2021, 1, 1), date(2021, 1, 2), raw_dir=tmp_path)


def test_empty_days_are_reported_as_a_gap_not_a_failure(tmp_path, fake_api, monkeypatch, capsys):
    """HTTP 200 with no rows (the API's answer for days before 2019-06) is a gap, not a success."""
    real_get = _FakeSession.get

    def get(self, url, **kwargs):
        if url.endswith("20201230"):
            _FakeSession.calls.append("20201230")
            return _Resp(200, {"HourlySystemLoads": {}})
        return real_get(self, url, **kwargs)

    monkeypatch.setattr(_FakeSession, "get", get)
    df = _fetch(tmp_path, date(2020, 12, 30), date(2021, 1, 1))
    out = capsys.readouterr().out
    assert len(df) == 2 * 24
    assert "[iso-ne] GAP" in out and "2020-12-30" in out
    assert "WARNING" not in out  # nothing failed: the day is simply empty


def _local_day_hours(d: date) -> list[pd.Timestamp]:
    a = pd.Timestamp(d).tz_localize(LOCAL_TZ)
    b = pd.Timestamp(d + timedelta(days=1)).tz_localize(LOCAL_TZ)
    return list(pd.date_range(a, b, freq="h", inclusive="left").tz_convert("UTC"))


def test_day_coverage_knows_dst_and_flags_short_and_empty_days():
    # 2021-03-14 springs forward (23 h) and is complete; 2021-03-15 has 20 of 24 h; 03-13 is missing
    ts = _local_day_hours(date(2021, 3, 14)) + _local_day_hours(date(2021, 3, 15))[:20]
    empty, partial = iso_ne.day_coverage(pd.DataFrame({"timestamp": pd.DatetimeIndex(ts)}), date(2021, 3, 13), date(2021, 3, 15))
    assert empty == [date(2021, 3, 13)]
    assert partial == [(date(2021, 3, 15), 20, 24)]
    # 2021-11-07 falls back (25 h): complete, so nothing to report
    fall = pd.DataFrame({"timestamp": pd.DatetimeIndex(_local_day_hours(date(2021, 11, 7)))})
    assert len(fall) == 25 and iso_ne.day_coverage(fall, date(2021, 11, 7), date(2021, 11, 7)) == ([], [])
