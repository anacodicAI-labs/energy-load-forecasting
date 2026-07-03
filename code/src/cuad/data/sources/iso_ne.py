from __future__ import annotations

import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

from cuad.data.cache import load_cached_csv, save_cached_csv
from cuad.data.sources.synthetic import generate_synthetic_load

# Optional: reuse grid-shift fetch logic via path
_GRID_SHIFT = Path(__file__).resolve().parents[5] / "grid-shift"
if _GRID_SHIFT.is_dir() and str(_GRID_SHIFT) not in sys.path:
    sys.path.insert(0, str(_GRID_SHIFT))


def _normalize_load_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    ts_col = next((c for c in ["BeginDate", "timestamp", "Date", "date"] if c in out.columns), None)
    load_col = next(
        (c for c in ["LoadMw", "load_mw", "GenMw", "Value", "load"] if c in out.columns),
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
    use_synthetic_if_missing: bool = True,
) -> pd.DataFrame:
    cache = raw_dir / "iso_ne" / f"load_{start}_{end}.csv"
    cached = load_cached_csv(cache)
    if cached is not None and not cached.empty:
        cached = _normalize_load_df(cached.assign(region=region) if "region" not in cached.columns else cached)
        return cached.assign(region=region)

    if username and password:
        session = requests.Session()
        session.auth = (username, password)
        base = "https://webservices.iso-ne.com/api/v1.1"
        rows: list[dict] = []
        day = start
        while day <= end:
            day_str = day.strftime("%Y%m%d")
            url = f"{base}/hourlyload/day/{day_str}/location/.Z.ISONE"
            resp = session.get(url, headers={"Accept": "application/json"}, timeout=30)
            if resp.status_code == 200:
                data = resp.json()
                for key in data:
                    inner = data[key]
                    if isinstance(inner, dict):
                        for sub in inner.values():
                            if isinstance(sub, list):
                                rows.extend(sub)
            day += timedelta(days=1)
        if rows:
            df = pd.DataFrame(rows)
            df = _normalize_load_df(df)
            df["region"] = region
            save_cached_csv(df, cache)
            return df

    if use_synthetic_if_missing:
        hours = int((datetime.combine(end, datetime.min.time()) - datetime.combine(start, datetime.min.time())).total_seconds() // 3600) + 24
        hours = max(hours, 8760)
        start_dt = datetime.combine(start, datetime.min.time(), tzinfo=timezone.utc)
        df = generate_synthetic_load(start_dt, hours=hours, region=region)
        save_cached_csv(df, cache)
        return df

    raise RuntimeError("ISO-NE credentials missing and synthetic fallback disabled")
