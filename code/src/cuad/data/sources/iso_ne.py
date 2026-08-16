from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

from cuad.data.cache import load_cached_csv, save_cached_csv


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


def fetch_iso_ne_load(
    start: date,
    end: date,
    region: str = "ISO-NE",
    *,
    raw_dir: Path,
    username: str = "",
    password: str = "",
) -> pd.DataFrame:
    """Fetch hourly ISO-NE system load from the ISO-NE web services API.

    Real data only: this reads from cache or the live API. If credentials are
    missing or the API returns no rows, it raises instead of silently
    fabricating data.
    """
    cache = raw_dir / "iso_ne" / f"load_{start}_{end}.csv"
    cached = load_cached_csv(cache)
    if cached is not None and not cached.empty:
        cached = _normalize_load_df(cached.assign(region=region) if "region" not in cached.columns else cached)
        return cached.assign(region=region)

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
    base = "https://webservices.iso-ne.com/api/v1.1"
    rows: list[dict] = []
    failures: list[str] = []
    day = start
    while day <= end:
        day_str = day.strftime("%Y%m%d")
        print(f"\rDownloading ISO-NE load data... {day_str} / {end.strftime('%Y%m%d')}", end="", flush=True)
        
        url = f"{base}/hourlysysload/day/{day_str}"
        resp = session.get(url, headers={"Accept": "application/json"}, timeout=30)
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

    if not rows:
        print()  # Reset terminal cursor
        raise RuntimeError(
            f"ISO-NE API returned no load data for {start}..{end}. "
            f"Check credentials, date range, and the endpoint. "
            f"Failed days (day:status): {failures or 'none'}."
        )

    print()  # Reset terminal cursor on success

    df = pd.DataFrame(rows)
    df = _normalize_load_df(df)
    df["region"] = region
    save_cached_csv(df, cache)
    return df
