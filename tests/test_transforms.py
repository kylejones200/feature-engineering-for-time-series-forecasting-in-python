"""Tests for the technique-section transforms (known values from the article's examples)."""

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from ts_feature_engineering import transforms


def test_scale_minmax_maps_article_series_to_unit_range() -> None:
    # Article example y = [10, 20, 30, 40, 50] is evenly spaced, so quarters of [0, 1].
    result = transforms.scale_minmax([10, 20, 30, 40, 50])
    np.testing.assert_allclose(result, [0.0, 0.25, 0.5, 0.75, 1.0])


def test_standardize_gives_zero_mean_unit_population_std() -> None:
    result = transforms.standardize([10, 20, 30, 40, 50])
    # Population std of [10..50] is sqrt(200); (10 - 30) / sqrt(200) = -sqrt(2).
    np.testing.assert_allclose(result, np.array([-2, -1, 0, 1, 2]) / np.sqrt(2))


def test_scale_train_test_fits_on_train_only() -> None:
    train = pd.Series([1.0, 2.0, 3.0])
    test = pd.Series([100.0])
    train_scaled, test_scaled = transforms.scale_train_test(train, test, StandardScaler())
    assert train_scaled.mean() == pytest.approx(0.0)
    # Test value scaled with the train mean (2) and population std (sqrt(2/3)).
    assert test_scaled[0] == pytest.approx(98 / np.sqrt(2 / 3))


def test_difference_series_matches_article() -> None:
    # Article: y = [10, 12, 15, 19, 24] -> first difference [2, 3, 4, 5].
    np.testing.assert_allclose(transforms.difference_series([10, 12, 15, 19, 24]), [2, 3, 4, 5])


def test_compute_derivatives_matches_numpy_gradient() -> None:
    first, second = transforms.compute_derivatives([10, 12, 15, 19, 24])
    # Central differences inside, one-sided at the ends.
    np.testing.assert_allclose(first, [2.0, 2.5, 3.5, 4.5, 5.0])
    np.testing.assert_allclose(second, [0.5, 0.75, 1.0, 0.75, 0.5])


def test_simulate_random_walk_reproduces_legacy_seed() -> None:
    np.random.seed(42)
    expected = np.cumsum(np.random.randn(200))
    np.testing.assert_allclose(transforms.simulate_random_walk(200, 42), expected)


def test_build_memory_features_aligns_lags_and_drops_warmup() -> None:
    series = pd.Series([1.0, 2.0, 4.0, 7.0])
    frame = transforms.build_memory_features(series, (1, 2))
    assert list(frame.columns) == ["value", "lag_1", "lag_2", "rate_of_change"]
    assert len(frame) == 2
    assert frame.iloc[0].tolist() == [4.0, 2.0, 1.0, 2.0]


def test_add_shifted_rolling_mean_uses_only_past_values() -> None:
    series = pd.Series([1.0, 2.0, 3.0, 100.0])
    rolling = transforms.add_shifted_rolling_mean(series, 2)
    assert np.isnan(rolling.iloc[0])
    # Element 3 averages elements 1 and 2 only; the spike at t=3 is excluded.
    assert rolling.iloc[3] == pytest.approx(2.5)


def test_decompose_seasonality_recovers_periodic_component() -> None:
    period = 12
    pattern = np.sin(2 * np.pi * np.arange(period) / period)
    series = pd.Series(np.tile(pattern, 4) + np.arange(4 * period) * 0.1)
    seasonal = transforms.decompose_seasonality(series, period)["seasonal"]
    np.testing.assert_allclose(seasonal.to_numpy()[:period], pattern - pattern.mean(), atol=1e-9)


def test_build_month_year_features_month_end_index() -> None:
    frame = transforms.build_month_year_features(14, "2023-01", "ME")
    assert frame["month"].tolist()[:3] == [1, 2, 3]
    assert frame.iloc[-1].tolist() == [2, 2024]


def test_build_lagged_matrix_values_and_shape() -> None:
    lagged = transforms.build_lagged_matrix(pd.Series([1.0, 2.0, 3.0, 4.0, 5.0]), [1, 3])
    assert list(lagged.columns) == ["y", "y_lag_1", "y_lag_3"]
    assert lagged.to_numpy().tolist() == [[4.0, 3.0, 1.0], [5.0, 4.0, 2.0]]


def test_normalize_lags_accepts_int_and_sequence() -> None:
    assert transforms.normalize_lags(3) == [1, 2, 3]
    assert transforms.normalize_lags([7, 1, 1, 0]) == [1, 7]
    with pytest.raises(ValueError):
        transforms.normalize_lags([0, -1])
