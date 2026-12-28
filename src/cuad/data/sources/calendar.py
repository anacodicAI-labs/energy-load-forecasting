from __future__ import annotations

import holidays
import pandas as pd

# Local clock for calendar features, local-day caching and the calendar split.
# ISO New England (and every region's calendar features here) uses US/Eastern.
LOCAL_TZ = "US/Eastern"


def build_calendar(index: pd.DatetimeIndex, country: str = "US") -> pd.DataFrame:
    us_holidays = holidays.country_holidays(country)
    local = index.tz_convert(LOCAL_TZ) if index.tz else index
    return pd.DataFrame(
        {
            "timestamp": index,
            "hour": local.hour,
            "dow": local.dayofweek,
            "month": local.month,
            "is_weekend": local.dayofweek >= 5,
            "is_holiday": [d in us_holidays for d in local.date],
        }
    )
