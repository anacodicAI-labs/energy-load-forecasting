"""build_dataset end to end with the network fetchers replaced by synthetic data."""

from __future__ import annotations

from datetime import date, datetime, timezone

import pandas as pd
import pytest

from cuad.config.settings import Settings
from cuad.data import feature_builder as fb
from cuad.data.sources.synthetic import generate_synthetic_load, generate_synthetic_weather
from cuad.data.splits import load_splits


@pytest.fixture
def fake_sources(monkeypatch):
    seen: dict = {}

    def fake_load(start, end, region="ISO-NE", **kwargs):
        seen["load"] = (start, end)
        first = datetime.combine(start, datetime.min.time(), tzinfo=timezone.utc)
        hours = ((end - start).days + 1) * 24
        return generate_synthetic_load(first, hours=hours, region=region)

    def fake_weather(start, end, *, load_index=None, **kwargs):
        seen["weather"] = (start, end)
        return generate_synthetic_weather(load_index)

    monkeypatch.setattr(fb, "fetch_iso_ne_load", fake_load)
    monkeypatch.setattr(fb, "fetch_weather", fake_weather)
    return seen


def _settings(tmp_path, **kw) -> Settings:
    base = dict(
        project_root=tmp_path,
        data_region="ISO-NE",
        data_start=date(2021, 1, 1),
        data_end=date(2021, 4, 30),
        cal_start=date(2021, 3, 1),
        test_start=date(2021, 4, 1),
    )
    return Settings(**{**base, **kw})


def test_calendar_build_uses_study_period_and_local_boundaries(tmp_path, fake_sources):
    s = _settings(tmp_path)
    features, splits = fb.build_dataset(s)

    assert fake_sources["load"] == (date(2021, 1, 1), date(2021, 4, 30))
    assert splits["calibration"]["start"] == "2021-03-01T05:00:00+00:00"  # EST
    assert splits["test"]["start"] == "2021-04-01T04:00:00+00:00"  # EDT
    assert splits["rule"].startswith("calendar_")
    assert set(splits["regime_thresholds"]) == {"heatwave_daily_max_c", "cold_snap_daily_min_c"}
    assert "event_flag" in features.columns

    # Written to the per-region directory, and the saved splits round-trip.
    assert s.features_path == tmp_path / "data" / "processed" / "ISO-NE" / "features.parquet"
    assert s.features_path.is_file()
    assert load_splits(s.splits_path).regime_thresholds == splits["regime_thresholds"]


def test_regime_thresholds_come_from_the_train_split_only(tmp_path, fake_sources):
    s = _settings(tmp_path)
    features, splits = fb.build_dataset(s)
    ts = pd.to_datetime(features["timestamp"], utc=True)
    train = features.loc[ts <= pd.Timestamp(splits["train"]["end"])]
    local_day = pd.to_datetime(train["timestamp"], utc=True).dt.tz_convert("US/Eastern").dt.date
    expected = train["temp_c"].groupby(local_day.to_numpy()).max().quantile(0.95)
    assert splits["regime_thresholds"]["heatwave_daily_max_c"] == pytest.approx(expected)


def test_weather_covers_the_last_local_day(tmp_path, fake_sources):
    # Load ends at local midnight 31 Dec = 05:00 UTC 1 Jan; weather is fetched
    # by UTC day, so it must run one day past the load's last local day.
    fb.build_dataset(_settings(tmp_path))
    assert fake_sources["weather"] == (date(2021, 1, 1), date(2021, 5, 1))


def test_cli_dates_override_settings(tmp_path, fake_sources):
    s = _settings(tmp_path)
    fb.build_dataset(s, start=date(2021, 1, 1), end=date(2021, 4, 15))
    assert fake_sources["load"] == (date(2021, 1, 1), date(2021, 4, 15))


def test_days_and_dates_are_exclusive(tmp_path, fake_sources):
    with pytest.raises(ValueError, match="not both"):
        fb.build_dataset(_settings(tmp_path), days=30, start=date(2021, 1, 1))


def test_short_build_needs_fraction_mode(tmp_path, fake_sources):
    with pytest.raises(ValueError, match="fraction"):
        fb.build_dataset(_settings(tmp_path, data_end=date(2021, 2, 15)))
    features, splits = fb.build_dataset(_settings(tmp_path, data_end=date(2021, 2, 15), split_mode="fraction"))
    assert splits["rule"] == "temporal_only_no_shuffle"
    assert "event_flag" in features.columns


def test_config_hash_changes_with_the_split(tmp_path, fake_sources):
    _, a = fb.build_dataset(_settings(tmp_path))
    _, b = fb.build_dataset(_settings(tmp_path, test_start=date(2021, 4, 10)))
    assert a["config_hash"] != b["config_hash"]


def test_a_fold_builds_into_its_own_folder_and_ends_test_at_test_end(tmp_path, fake_sources):
    main = _settings(tmp_path)
    fold = _settings(
        tmp_path, fold="test_mar",
        cal_start=date(2021, 2, 1), test_start=date(2021, 3, 1), test_end=date(2021, 3, 31),
    )
    _, main_splits = fb.build_dataset(main)
    _, splits = fb.build_dataset(fold)

    assert fold.features_path == tmp_path / "data" / "processed" / "ISO-NE" / "folds" / "test_mar" / "features.parquet"
    assert fold.results_dir == tmp_path / "results" / "folds" / "test_mar"
    assert fold.raw_dir == main.raw_dir  # downloads are shared
    # The main run's files are untouched by the fold build.
    assert load_splits(main.splits_path).model_dump() == main_splits
    assert splits["test"]["start"] == "2021-03-01T05:00:00+00:00"  # EST
    assert splits["test"]["end"] == "2021-04-01T03:00:00+00:00"  # 23:00 EDT on 31 March
    assert splits["train"]["end"] < main_splits["train"]["end"]
    assert splits["config_hash"] != main_splits["config_hash"]


def test_fold_name_must_be_a_plain_name(tmp_path):
    with pytest.raises(ValueError, match="PANELCAST_FOLD"):
        Settings(project_root=tmp_path, fold="../elsewhere")


def test_blank_test_end_means_the_end_of_the_data(tmp_path, monkeypatch):
    monkeypatch.setenv("PANELCAST_DATA_TEST_END", " ")
    monkeypatch.delenv("PANELCAST_FOLD", raising=False)
    s = Settings(project_root=tmp_path)
    assert s.test_end is None
    assert s.results_dir == tmp_path / "results"
