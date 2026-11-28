"""Tests for the sliding-window Random Forest example."""

import numpy as np

from ts_feature_engineering import supervised
from ts_feature_engineering.config import TemperatureConfig


def test_create_window_features_single_step_matches_post_loop() -> None:
    series = np.arange(10.0)
    x, y = supervised.create_window_features(series, window_size=3)
    assert x.shape == (7, 3)
    assert y.shape == (7,)
    assert x[0].tolist() == [0.0, 1.0, 2.0]
    assert y[0] == 3.0


def test_create_window_features_multi_step_shape() -> None:
    x, y = supervised.create_window_features(np.arange(10.0), window_size=3, horizon=2)
    assert x.shape == (6, 3)
    assert y.shape == (6, 2)
    assert y[-1].tolist() == [8.0, 9.0]


def test_generate_synthetic_temperature_matches_legacy_seed() -> None:
    np.random.seed(42)
    noise = np.random.randn(1000) * 2
    time = np.arange(1000)
    expected = 20 + 10 * np.sin(2 * np.pi * time / 365) + 0.01 * time + noise
    actual = supervised.generate_synthetic_temperature(TemperatureConfig())
    np.testing.assert_allclose(actual, expected)


def test_run_supervised_example_small_config() -> None:
    config = TemperatureConfig(n_samples=200, n_estimators=10, cv_n_estimators=5, n_jobs=1)
    result = supervised.run_supervised_example(config)
    # 200 - 7 windows, 80 % train.
    assert result.n_train == int(193 * 0.8)
    assert result.n_test == 193 - result.n_train
    assert len(result.horizon_rmse_c) == config.forecast_horizon_days
    assert np.isclose(result.feature_importances.sum(), 1.0)
    # Noise std is 2 °C, so a working model lands near it, far below the 10 °C seasonal swing.
    assert 1.0 < result.test_rmse_c < 5.0
    assert result.train_rmse_c < result.test_rmse_c
