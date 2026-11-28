"""Tests for the ERCOT load pipeline using a generated CSV (no network)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ts_feature_engineering import ercot
from ts_feature_engineering.config import ErcotConfig

HOURS_PER_DAY = 24


@pytest.fixture
def load_csv(tmp_path: Path) -> Path:
    # Ten days of 15-minute readings with a clean daily cycle, written unsorted
    # with one non-numeric value, like a raw export.
    stamps = pd.date_range("2024-12-24", periods=10 * HOURS_PER_DAY * 4, freq="15min")
    hours = stamps.hour + stamps.minute / 60
    values = 200 + 50 * np.sin(2 * np.pi * hours / HOURS_PER_DAY)
    frame = pd.DataFrame({"date": stamps.astype(str), "values": values.astype(object)})
    frame.loc[5, "values"] = "n/a"
    path = tmp_path / "ercot_load_data.csv"
    frame.iloc[::-1].to_csv(path, index=False)
    return path


def test_load_ercot_load_sorts_and_drops_bad_rows(load_csv: Path) -> None:
    frame = ercot.load_ercot_load(load_csv)
    assert frame["date"].is_monotonic_increasing
    assert len(frame) == 10 * HOURS_PER_DAY * 4 - 1
    assert frame["values"].dtype == float


def test_resample_and_split_give_hourly_hold_out(load_csv: Path) -> None:
    hourly = ercot.resample_load(ercot.load_ercot_load(load_csv), "h")
    assert len(hourly) == 10 * HOURS_PER_DAY
    train, hold_out = ercot.split_hold_out(hourly, HOURS_PER_DAY)
    assert len(hold_out) == HOURS_PER_DAY
    assert train["date"].max() < hold_out["date"].min()


def test_run_ercot_forecast_tracks_a_clean_daily_cycle(load_csv: Path) -> None:
    result = ercot.run_ercot_forecast(ErcotConfig(data_source=str(load_csv)))
    assert len(result.hold_out) == HOURS_PER_DAY
    assert result.hold_out["forecast"].notna().all()
    assert result.mape < 0.01
