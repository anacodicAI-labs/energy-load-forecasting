from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

from cuad.data.cache import load_cached_csv, save_cached_csv
from cuad.data.sources.calendar import LOCAL_TZ

_BASE = "https://webservices.iso-ne.com/api/v1.1"


def _normalize_load_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    ts_col = next((c for c in ["BeginDate", "timestamp", "Date", "date"] if c in out.columns), None)
    load_col = next(
        (c for c in ["LoadMw", "Load", "load_mw", "GenMw", "Value", "load"] if c in out.columns),
        None,
    )
    if ts_col is None or load_col is None:
        raise ValueError(f"Cannot normalize load columns: {list(out.columns)}")
    out["timestamp"] = pd.to_datetime(out[ts_col], utc=True, errors="coerce")
    out["load_mw"] = pd.to_numeric(out[load_col], errors="coerce")
    out = out.dropna(subset=["timestamp", "load_mw"])
    return out[["timestamp", "load_mw"]].sort_values("timestamp")


def _year_chunks(start: date, end: date) -> list[tuple[date, date]]:
    """[start, end] cut at calendar-year boundaries."""
    chunks = []
    cur = start
    while cur <= end:
        stop = min(date(cur.year, 12, 31), end)
        chunks.append((cur, stop))
        cur = stop + timedelta(days=1)
    return chunks


def _cache_file(cache_dir: Path, start: date, end: date) -> Path:
    return cache_dir / f"load_{start}_{end}.csv"


def _cached_range(cache_dir: Path, start: date, end: date) -> pd.DataFrame | None:
    """Load for local days [start, end] from cache, or None.

    Uses the exact cache file if there is one, otherwise slices any cached
    ``load_<a>_<b>.csv`` whose range covers [start, end]. Each API call is one
    local (US/Eastern) day, so slicing by local date returns exactly the rows
    those calls returned.
    """
    exact = load_cached_csv(_cache_file(cache_dir, start, end))
    if exact is not None and not exact.empty:
        return _normalize_load_df(exact)
    if not cache_dir.is_dir():
        return None
    for path in sorted(cache_dir.glob("load_*_*.csv")):
        try:
            _, a, b = path.stem.split("_")
            covers = date.fromisoformat(a) <= start and date.fromisoformat(b) >= end
        except ValueError:
            continue
        if not covers:
            continue
        cached = load_cached_csv(path)
        if cached is None or cached.empty:
            continue
        df = _normalize_load_df(cached)
        local_day = df["timestamp"].dt.tz_convert(LOCAL_TZ).dt.date
        return df.loc[(local_day >= start) & (local_day <= end)]
    return None


def _session(username: str, password: str) -> requests.Session:
    if not (username and password):
        raise RuntimeError(
            "ISO-NE credentials missing: set ISO_NE_USERNAME and ISO_NE_PASSWORD "
            "to pull real load data (synthetic fallback has been removed)."
        )
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry

    session = requests.Session()
    retries = Retry(total=5, backoff_factor=1, status_forcelist=[500, 502, 503, 504])
    session.mount("https://", HTTPAdapter(max_retries=retries))
    session.auth = (username, password)
    return session


def _fetch_days(session: requests.Session, start: date, end: date) -> tuple[pd.DataFrame, list[str]]:
    """One API call per local day. Returns (normalized load, failed 'YYYYMMDD:status')."""
    rows: list[dict] = []
    failures: list[str] = []
    day = start
    while day <= end:
        day_str = day.strftime("%Y%m%d")
        print(f"\rDownloading ISO-NE load data... {day_str} / {end.strftime('%Y%m%d')}", end="", flush=True)
        resp = session.get(f"{_BASE}/hourlysysload/day/{day_str}", headers={"Accept": "application/json"}, timeout=30)
        if resp.status_code == 200:
            data = resp.json()
            for key in data:
                inner = data[key]
                if isinstance(inner, dict):
                    for sub in inner.values():
                        if isinstance(sub, list):
                            rows.extend(sub)
        else:
            failures.append(f"{day_str}:{resp.status_code}")
        day += timedelta(days=1)
    print()  # end the \r progress line
    df = _normalize_load_df(pd.DataFrame(rows)) if rows else pd.DataFrame(columns=["timestamp", "load_mw"])
    return df, failures


def fetch_iso_ne_load(
    start: date,
    end: date,
    region: str = "ISO-NE",
    *,
    raw_dir: Path,
    username: str = "",
    password: str = "",
) -> pd.DataFrame:
    """Fetch hourly ISO-NE system load for local days [start, end].

    Real data only: this reads from cache or the live API. If credentials are
    missing or the API returns no rows, it raises instead of silently
    fabricating data.

    Downloads one calendar year at a time and caches each year as
    ``iso_ne/load_<first>_<last>.csv``, so an interrupted multi-year pull
    resumes where it stopped and a wider date range reuses years already on
    disk, including any older cache file that covers a whole year. A year in
    which any day failed is returned (the build imputes the gap) but not
    cached, so the next run retries it.
    """
    cache_dir = raw_dir / "iso_ne"
    full = _cached_range(cache_dir, start, end)
    if full is not None and not full.empty:
        report_gaps(full, start, end)
        return full.assign(region=region)

    frames: list[pd.DataFrame] = []
    all_failures: list[str] = []
    session: requests.Session | None = None
    for c_start, c_end in _year_chunks(start, end):
        chunk = _cached_range(cache_dir, c_start, c_end)
        if chunk is not None and not chunk.empty:
            print(f"[iso-ne] {c_start} .. {c_end}: {len(chunk)} h from cache")
            frames.append(chunk)
            continue
        if session is None:
            session = _session(username, password)
        chunk, failures = _fetch_days(session, c_start, c_end)
        if failures:
            all_failures.extend(failures)
            print(
                f"[iso-ne] WARNING {c_start} .. {c_end}: {len(failures)} day(s) failed "
                f"({', '.join(failures[:5])}{' ...' if len(failures) > 5 else ''}). "
                "This year is not cached and will be refetched next run; missing hours are imputed."
            )
        elif not chunk.empty:
            save_cached_csv(chunk, _cache_file(cache_dir, c_start, c_end))
        frames.append(chunk)

    frames = [f for f in frames if not f.empty]
    if not frames:
        raise RuntimeError(
            f"ISO-NE API returned no load data for {start}..{end}. "
            f"Check credentials, date range, and the endpoint. "
            f"Failed days (day:status): {all_failures or 'none'}."
        )
    df = pd.concat(frames, ignore_index=True).drop_duplicates("timestamp").sort_values("timestamp")
    df = df.reset_index(drop=True)
    report_gaps(df, start, end)
    if not all_failures:
        save_cached_csv(df, _cache_file(cache_dir, start, end))
    return df.assign(region=region)


def day_coverage(df: pd.DataFrame, start: date, end: date) -> tuple[list[date], list[tuple[date, int, int]]]:
    """Local days in [start, end] with no load rows, and days with fewer hours than the clock has.

    The API answers HTTP 200 with an empty body for days it does not hold (for
    hourlysysload, everything before 2019-06-01), so a status check alone
    cannot see them. Returns (empty_days, [(day, hours_got, hours_expected)]);
    a DST day expects 23 or 25 hours.
    """
    local_day = df["timestamp"].dt.tz_convert(LOCAL_TZ).dt.date if len(df) else pd.Series([], dtype=object)
    counts = local_day.value_counts().to_dict()
    empty, partial = [], []
    day = start
    while day <= end:
        got = int(counts.get(day, 0))
        midnight = pd.Timestamp(day).tz_localize(LOCAL_TZ)
        expected = int((pd.Timestamp(day + timedelta(days=1)).tz_localize(LOCAL_TZ) - midnight) / pd.Timedelta(hours=1))
        if got == 0:
            empty.append(day)
        elif got < expected:
            partial.append((day, got, expected))
        day += timedelta(days=1)
    return empty, partial


def _runs(days: list[date]) -> list[tuple[date, date]]:
    out: list[tuple[date, date]] = []
    for d in days:
        if out and d == out[-1][1] + timedelta(days=1):
            out[-1] = (out[-1][0], d)
        else:
            out.append((d, d))
    return out


def report_gaps(df: pd.DataFrame, start: date, end: date) -> None:
    """Print one [iso-ne] GAP line if any requested day came back empty or short."""
    empty, partial = day_coverage(df, start, end)
    if not empty and not partial:
        return
    runs = ", ".join(f"{a}..{b}" if a != b else f"{a}" for a, b in _runs(empty)[:4])
    more = " ..." if len(_runs(empty)) > 4 else ""
    short = ", ".join(f"{d} ({g}/{e} h)" for d, g, e in partial[:4]) + (" ..." if len(partial) > 4 else "")
    print(
        f"[iso-ne] GAP {start} .. {end}: {len(empty)} day(s) with no data"
        + (f" ({runs}{more})" if empty else "")
        + (f"; {len(partial)} short day(s): {short}" if partial else "")
        + ". Leading/trailing gaps shorten the series; interior gaps are imputed (see splits 'imputed')."
    )
