"""
data/ package
=============
Handles all data loading, fetching (APIs), and preprocessing.
"""

from data.data_loader import (
    fetch_eia_data,
    fetch_noaa_data,
    load_eia_local,
    load_noaa_local,
    load_fred_series,
    load_all_fred,
)
from data.data_preprocessing import (
    process_eia,
    process_noaa,
    build_dataset,
)
