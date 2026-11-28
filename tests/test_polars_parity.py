"""Parity between the pandas and Polars + DuckDB implementations."""

import numpy as np
import pandas as pd
import polars as pl
import pytest

from ts_feature_engineering import polars_impl, transforms
from ts_feature_engineering.config import PolarsDemoConfig


@pytest.fixture(scope="module")
def energy() -> pl.DataFrame:
    return polars_impl.generate_monthly_energy(PolarsDemoConfig())


@pytest.mark.parametrize("lags", [[1, 2, 3, 12], 6, [12, 1]])
def test_lagged_matrix_parity(energy: pl.DataFrame, lags: int | list[int]) -> None:
    series = energy["energy_mwh"]
    polars_result = polars_impl.build_lagged_matrix(series, lags)
    pandas_result = transforms.build_lagged_matrix(series.to_pandas(), lags)
    assert polars_result.columns == list(pandas_result.columns)
    np.testing.assert_allclose(polars_result.to_numpy(), pandas_result.to_numpy())


def test_supervised_split_parity(energy: pl.DataFrame) -> None:
    series = energy["energy_mwh"]
    x_pl, y_pl = polars_impl.make_supervised_from_series(series, 6)
    x_pd, y_pd = transforms.make_supervised_from_series(series.to_pandas(), 6)
    np.testing.assert_allclose(x_pl.to_numpy(), x_pd.to_numpy())
    np.testing.assert_allclose(y_pl.to_numpy(), y_pd.to_numpy())


def test_calendar_feature_parity() -> None:
    dates = pd.date_range("2024-12-28 05:00", periods=10, freq="13h")
    frame = pd.DataFrame({"date": dates, "x": np.arange(10)})
    pandas_result = transforms.add_calendar_features(frame, "date")
    polars_result = polars_impl.add_calendar_features(pl.from_pandas(frame), "date")
    for column in ("year", "month", "day_of_week", "hour"):
        assert polars_result[column].to_list() == pandas_result[column].tolist(), column


def test_generate_monthly_energy_shape(energy: pl.DataFrame) -> None:
    assert energy.shape == (120, 2)
    assert energy["energy_mwh"].mean() == pytest.approx(1000, abs=10)
