"""Synthetic daily series: apply every transform with a temporal train/test split.

Implements the post's "Using this data, we can apply the transforms" example.
All transforms use only information available at each time step; the scaler
and the seasonal decomposition are fitted on the training split only.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.seasonal import seasonal_decompose

from ts_feature_engineering.config import SyntheticDailyConfig
from ts_feature_engineering.plotting import (
    CONTEXT_ALPHA,
    DATA_COLOR,
    REFERENCE_COLOR,
    STYLE_PATH,
    save_figure,
)
from ts_feature_engineering.transforms import add_shifted_rolling_mean, scale_train_test

VALUES_COLUMN = "values"  # column name used throughout the post
DAILY_FREQ = "D"  # calendar-day frequency
FIGURE_NAME = "feature_engineering_synthetic_data.png"
FIGURE_SIZE_INCHES = (12, 8)


@dataclass(frozen=True)
class FeatureSplit:
    """Train and test frames with engineered features.

    Attributes:
        train: Training frame with every feature column.
        test: Test frame with every feature column (no decomposition columns).
        x_train: Training feature matrix (rows with missing features dropped).
        y_train: Training target aligned with ``x_train``.
        x_test: Test feature matrix (rows with missing features dropped).
        y_test: Test target aligned with ``x_test``.
        feature_names: Columns used as model features.
    """

    train: pd.DataFrame
    test: pd.DataFrame
    x_train: pd.DataFrame
    y_train: pd.Series
    x_test: pd.DataFrame
    y_test: pd.Series
    feature_names: list[str]


def generate_synthetic_daily(config: SyntheticDailyConfig) -> pd.DataFrame:
    """Generate trend + annual sine + Gaussian noise on a daily index.

    Uses ``np.random.RandomState(seed)``, the same stream as the post's
    ``np.random.seed(seed)`` followed by ``np.random.normal``.

    Args:
        config: Dates, trend, seasonality, noise and seed.

    Returns:
        DataFrame with a ``values`` column indexed by date.
    """
    rng = np.random.RandomState(config.seed)
    dates = pd.date_range(config.start_date, config.end_date, freq=DAILY_FREQ)
    n = len(dates)
    trend = np.linspace(config.trend_start, config.trend_end, n)
    seasonal = config.seasonal_amplitude * np.sin(
        2 * np.pi * np.arange(n) / config.seasonal_period_days
    )
    noise = rng.normal(0, config.noise_std, n)
    return pd.DataFrame({VALUES_COLUMN: trend + seasonal + noise}, index=dates)


def split_temporal(frame: pd.DataFrame, train_fraction: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a time-ordered frame into leading train and trailing test parts.

    Args:
        frame: Time-ordered data.
        train_fraction: Share of rows in the training part (0 to 1).

    Returns:
        Tuple ``(train, test)`` of copies.
    """
    split_idx = int(len(frame) * train_fraction)
    return frame.iloc[:split_idx].copy(), frame.iloc[split_idx:].copy()


def add_split_features(frame: pd.DataFrame, config: SyntheticDailyConfig) -> pd.DataFrame:
    """Add the features that each split computes from its own values.

    Args:
        frame: One split with a ``values`` column and a DatetimeIndex.
        config: Rolling window and lags.

    Returns:
        Copy of ``frame`` with diff, gradient, rolling mean, lag and calendar columns.
    """
    values = frame[VALUES_COLUMN]
    out = frame.copy()
    out["diff"] = values.diff()
    out["gradient"] = np.gradient(values)
    out["rolling_mean"] = add_shifted_rolling_mean(values, config.rolling_window_days)
    for lag in config.lags_days:
        out[f"lag_{lag}"] = values.shift(lag)
    out["month"] = out.index.month
    out["dayofweek"] = out.index.dayofweek
    return out


def engineer_features(
    train: pd.DataFrame, test: pd.DataFrame, config: SyntheticDailyConfig
) -> FeatureSplit:
    """Build the post's feature matrix for both splits.

    Args:
        train: Training split with a ``values`` column.
        test: Test split with a ``values`` column.
        config: Feature settings.

    Returns:
        ``FeatureSplit`` with frames, feature matrices and targets.
    """
    train = add_split_features(train, config)
    test = add_split_features(test, config)
    train["scaled"], test["scaled"] = scale_train_test(
        train[VALUES_COLUMN], test[VALUES_COLUMN], StandardScaler()
    )
    decomposition = seasonal_decompose(
        train[VALUES_COLUMN], period=config.decompose_period_days, model="additive"
    )
    train["seasonal"] = decomposition.seasonal
    train["trend"] = decomposition.trend

    feature_names = [
        "scaled",
        "diff",
        "gradient",
        "rolling_mean",
        *(f"lag_{lag}" for lag in config.lags_days),
        "month",
        "dayofweek",
    ]
    x_train = train[feature_names].dropna()
    x_test = test[feature_names].dropna()
    return FeatureSplit(
        train=train,
        test=test,
        x_train=x_train,
        y_train=train.loc[x_train.index, VALUES_COLUMN],
        x_test=x_test,
        y_test=test.loc[x_test.index, VALUES_COLUMN],
        feature_names=feature_names,
    )


def plot_feature_engineering(
    split: FeatureSplit, output_dir: Path, show: bool, rolling_window_days: int
) -> Path:
    """Plot original, standardized and rolling-mean series for both splits.

    Args:
        split: Engineered train and test frames.
        output_dir: Directory for the PNG.
        show: Display the figure after saving.
        rolling_window_days: Window used for the rolling mean (for the legend).

    Returns:
        Path of the saved figure.
    """
    plt.style.use(STYLE_PATH)
    train, test = split.train, split.test
    fig, axes = plt.subplots(3, 1, figsize=FIGURE_SIZE_INCHES, sharex=True)
    panels = [
        (VALUES_COLUMN, "Original Values", "Train", "Test"),
        ("scaled", "Standardized Values", "Train (Scaled)", "Test (Scaled)"),
    ]
    for ax, (column, ylabel, train_label, test_label) in zip(axes[:2], panels, strict=True):
        ax.plot(
            train.index,
            train[column],
            label=train_label,
            color=DATA_COLOR,
            linestyle="-",
            linewidth=1,
        )
        ax.plot(test.index, test[column], label=test_label, color=DATA_COLOR, linestyle="--")
        ax.set_ylabel(ylabel)
    axes[0].set_title("Time Series Feature Engineering")

    ax = axes[2]
    ma_label = f"{rolling_window_days}-day MA"
    for frame, name, style in ((train, "Train", "-"), (test, "Test", "--")):
        ax.plot(
            frame.index, frame[VALUES_COLUMN], color=DATA_COLOR, linestyle="-", alpha=CONTEXT_ALPHA
        )
        ax.plot(
            frame.index,
            frame["rolling_mean"],
            label=f"{name} ({ma_label})",
            color=DATA_COLOR,
            linestyle=style,
        )
    ax.set_ylabel("Values")
    ax.set_xlabel("Date")

    for ax in axes:
        ax.axvline(train.index[-1], color=REFERENCE_COLOR, linestyle="--", linewidth=1)
        ax.legend(loc="upper left")
    return save_figure(fig, output_dir / FIGURE_NAME, show)
