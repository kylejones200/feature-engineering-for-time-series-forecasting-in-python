"""Tests for the synthetic daily feature-engineering example."""

import numpy as np
import pytest

from ts_feature_engineering import synthetic
from ts_feature_engineering.config import SyntheticDailyConfig


@pytest.fixture(scope="module")
def split() -> synthetic.FeatureSplit:
    config = SyntheticDailyConfig()
    frame = synthetic.generate_synthetic_daily(config)
    train, test = synthetic.split_temporal(frame, config.train_fraction)
    return synthetic.engineer_features(train, test, config)


def test_generate_synthetic_daily_matches_post_recipe() -> None:
    config = SyntheticDailyConfig()
    frame = synthetic.generate_synthetic_daily(config)
    # 2023-01-01..2025-10-31 inclusive = 365 + 366 + 304 days.
    assert len(frame) == 1035
    np.random.seed(42)
    noise = np.random.normal(0, 5, len(frame))
    expected = np.linspace(100, 150, len(frame)) + noise
    expected += 10 * np.sin(2 * np.pi * np.arange(len(frame)) / 365.25)
    np.testing.assert_allclose(frame["values"].to_numpy(), expected)


def test_split_sizes_follow_train_fraction(split: synthetic.FeatureSplit) -> None:
    # int(1035 * 0.9) = 931 train rows, 104 test rows (the post prints these counts).
    assert len(split.train) == 931
    assert len(split.test) == 104


def test_feature_matrix_drops_lag_warmup(split: synthetic.FeatureSplit) -> None:
    assert len(split.feature_names) == 9
    # The 7-day lag leaves 7 warm-up rows in each split.
    assert len(split.x_train) == 931 - 7
    assert len(split.x_test) == 104 - 7
    assert not split.x_train.isna().any().any()
    assert split.y_train.index.equals(split.x_train.index)


def test_scaler_is_fitted_on_train_only(split: synthetic.FeatureSplit) -> None:
    assert split.train["scaled"].mean() == pytest.approx(0.0, abs=1e-9)
    assert split.test["scaled"].mean() != pytest.approx(0.0, abs=1e-3)


def test_decomposition_columns_only_on_train(split: synthetic.FeatureSplit) -> None:
    assert {"seasonal", "trend"} <= set(split.train.columns)
    assert "seasonal" not in split.test.columns
