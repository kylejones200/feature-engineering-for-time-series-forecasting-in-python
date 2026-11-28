"""Time series as supervised learning: sliding windows + Random Forest on synthetic temperature.

Implements the post's closing "Example with synthetic data": lagged windows as
features, a chronological train/test split, time series cross-validation and
direct multi-step forecasting.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import TimeSeriesSplit

from ts_feature_engineering.config import TemperatureConfig
from ts_feature_engineering.plotting import (
    DATA_COLOR,
    REFERENCE_COLOR,
    offset_spines,
    save_figure,
)

FORECAST_FIGURE_NAME = "supervised_learning_forecast.png"
IMPORTANCE_FIGURE_NAME = "sliding_window_feature_importance.png"
FORECAST_FIGURE_SIZE_INCHES = (12, 8)
IMPORTANCE_FIGURE_SIZE_INCHES = (10, 5)
SCATTER_ALPHA = 0.5  # opacity of residual points


@dataclass(frozen=True)
class SupervisedResult:
    """Metrics and predictions of the sliding-window Random Forest.

    Attributes:
        n_train: Training windows.
        n_test: Test windows.
        train_rmse_c: In-sample RMSE (degrees Celsius).
        test_rmse_c: Out-of-sample RMSE (degrees Celsius).
        cv_rmse_mean_c: Mean RMSE across TimeSeriesSplit folds (degrees Celsius).
        cv_rmse_std_c: Standard deviation of fold RMSE (degrees Celsius).
        horizon_rmse_c: Test RMSE of the multi-output model per horizon day (degrees Celsius).
        y_test: Actual test targets (degrees Celsius).
        y_pred_test: Predicted test targets (degrees Celsius).
        test_start: Window index of the first test target.
        feature_importances: Random Forest importance of each lag day.
    """

    n_train: int
    n_test: int
    train_rmse_c: float
    test_rmse_c: float
    cv_rmse_mean_c: float
    cv_rmse_std_c: float
    horizon_rmse_c: list[float]
    y_test: np.ndarray
    y_pred_test: np.ndarray
    test_start: int
    feature_importances: np.ndarray


def generate_synthetic_temperature(config: TemperatureConfig) -> np.ndarray:
    """Generate base + annual sine + linear trend + Gaussian noise.

    Uses ``np.random.RandomState(seed)``, the same stream as the post's
    ``np.random.seed(seed)`` followed by ``np.random.randn``.

    Args:
        config: Length, level, seasonality, trend, noise and seed.

    Returns:
        Daily temperature in degrees Celsius.
    """
    rng = np.random.RandomState(config.seed)
    time = np.arange(config.n_samples)
    seasonal = config.seasonal_amplitude_c * np.sin(2 * np.pi * time / config.seasonal_period_days)
    trend = config.trend_c_per_day * time
    noise = rng.randn(config.n_samples) * config.noise_std_c
    return config.base_temp_c + seasonal + trend + noise


def create_window_features(
    series: np.ndarray, window_size: int, horizon: int = 1
) -> tuple[np.ndarray, np.ndarray]:
    """Turn a series into sliding windows of past values and the values that follow.

    Args:
        series: One-dimensional series.
        window_size: Past observations per window.
        horizon: Future observations per target. With ``horizon=1`` the target is
            one-dimensional, as in the post's ``create_features``.

    Returns:
        Tuple ``(X, y)``; ``X`` has shape ``(n, window_size)`` and ``y`` has shape
        ``(n,)`` for ``horizon=1`` or ``(n, horizon)`` otherwise.
    """
    n_windows = len(series) - window_size - horizon + 1
    x = np.array([series[i : i + window_size] for i in range(n_windows)])
    y = np.array([series[i + window_size : i + window_size + horizon] for i in range(n_windows)])
    return x, (y[:, 0] if horizon == 1 else y)


def split_chronological(
    x: np.ndarray, y: np.ndarray, train_fraction: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split arrays into leading train and trailing test parts.

    Args:
        x: Feature windows in time order.
        y: Targets aligned with ``x``.
        train_fraction: Share of rows in the training part (0 to 1).

    Returns:
        Tuple ``(x_train, x_test, y_train, y_test)``.
    """
    train_size = int(len(x) * train_fraction)
    return x[:train_size], x[train_size:], y[:train_size], y[train_size:]


def compute_rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Root mean squared error.

    Args:
        actual: Observed values.
        predicted: Predicted values.

    Returns:
        RMSE in the units of the inputs.
    """
    return float(np.sqrt(mean_squared_error(actual, predicted)))


def build_forest(n_estimators: int, config: TemperatureConfig) -> RandomForestRegressor:
    """Create a seeded Random Forest regressor.

    Args:
        n_estimators: Number of trees.
        config: Supplies ``random_state`` and ``n_jobs``.

    Returns:
        Unfitted regressor.
    """
    return RandomForestRegressor(
        n_estimators=n_estimators, random_state=config.random_state, n_jobs=config.n_jobs
    )


def cross_validate_rmse(
    x_train: np.ndarray, y_train: np.ndarray, config: TemperatureConfig
) -> list[float]:
    """RMSE of each expanding-window ``TimeSeriesSplit`` fold on the training data.

    Args:
        x_train: Training windows.
        y_train: Training targets.
        config: Fold count and cross-validation forest size.

    Returns:
        One RMSE per fold (degrees Celsius).
    """
    scores = []
    for train_idx, val_idx in TimeSeriesSplit(n_splits=config.cv_n_splits).split(x_train):
        model = build_forest(config.cv_n_estimators, config)
        model.fit(x_train[train_idx], y_train[train_idx])
        scores.append(compute_rmse(y_train[val_idx], model.predict(x_train[val_idx])))
    return scores


def evaluate_multi_step(series: np.ndarray, config: TemperatureConfig) -> list[float]:
    """Fit one multi-output forest that predicts the next ``horizon`` days at once.

    Args:
        series: Temperature series.
        config: Window, horizon, split and forest settings.

    Returns:
        Test RMSE for each horizon day (degrees Celsius).
    """
    x, y = create_window_features(series, config.window_size_days, config.forecast_horizon_days)
    x_train, x_test, y_train, y_test = split_chronological(x, y, config.train_fraction)
    model = build_forest(config.n_estimators, config)
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)
    return [compute_rmse(y_test[:, h], y_pred[:, h]) for h in range(config.forecast_horizon_days)]


def run_supervised_example(config: TemperatureConfig) -> SupervisedResult:
    """Run the full sliding-window example: fit, evaluate, cross-validate, multi-step.

    Args:
        config: Example settings.

    Returns:
        ``SupervisedResult`` with every metric the post prints.
    """
    temperature = generate_synthetic_temperature(config)
    # The post's create_features builds range(len - window) windows; that is
    # create_window_features with horizon=1.
    x, y = create_window_features(temperature, config.window_size_days)
    x_train, x_test, y_train, y_test = split_chronological(x, y, config.train_fraction)
    model = build_forest(config.n_estimators, config)
    model.fit(x_train, y_train)
    y_pred_test = model.predict(x_test)
    cv_scores = cross_validate_rmse(x_train, y_train, config)
    return SupervisedResult(
        n_train=len(x_train),
        n_test=len(x_test),
        train_rmse_c=compute_rmse(y_train, model.predict(x_train)),
        test_rmse_c=compute_rmse(y_test, y_pred_test),
        cv_rmse_mean_c=float(np.mean(cv_scores)),
        cv_rmse_std_c=float(np.std(cv_scores)),
        horizon_rmse_c=evaluate_multi_step(temperature, config),
        y_test=y_test,
        y_pred_test=y_pred_test,
        test_start=len(x_train),
        feature_importances=model.feature_importances_,
    )


def plot_forecast_and_residuals(
    result: SupervisedResult, output_dir: Path, dpi: int, show: bool
) -> Path:
    """Plot actual vs predicted test temperature and the residuals.

    Args:
        result: Output of ``run_supervised_example``.
        output_dir: Directory for the PNG.
        dpi: Resolution in dots per inch.
        show: Display the figure after saving.

    Returns:
        Path of the saved figure.
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=FORECAST_FIGURE_SIZE_INCHES)
    test_indices = np.arange(result.test_start, result.test_start + len(result.y_test))
    ax1.plot(test_indices, result.y_test, label="Actual", color=DATA_COLOR)
    ax1.plot(test_indices, result.y_pred_test, label="Predicted", color=DATA_COLOR, linestyle="--")
    ax1.set_ylabel("Temperature (°C)")
    ax1.set_title("Temperature Forecasting: Actual vs Predicted")
    ax1.legend()

    residuals = result.y_test - result.y_pred_test
    ax2.scatter(result.y_pred_test, residuals, color=DATA_COLOR, alpha=SCATTER_ALPHA, s=10)
    ax2.axhline(y=0, color=REFERENCE_COLOR, linestyle="--")
    ax2.set_xlabel("Predicted Temperature (°C)")
    ax2.set_ylabel("Residuals (°C)")
    ax2.set_title("Residual Plot")
    for ax in (ax1, ax2):
        offset_spines(ax)
    return save_figure(fig, output_dir / FORECAST_FIGURE_NAME, dpi, show)


def plot_feature_importance(
    result: SupervisedResult, output_dir: Path, dpi: int, show: bool
) -> Path:
    """Plot Random Forest importance of each lag day.

    Args:
        result: Output of ``run_supervised_example``.
        output_dir: Directory for the PNG.
        dpi: Resolution in dots per inch.
        show: Display the figure after saving.

    Returns:
        Path of the saved figure.
    """
    names = [f"Day-{i + 1}" for i in range(len(result.feature_importances))]
    fig, ax = plt.subplots(figsize=IMPORTANCE_FIGURE_SIZE_INCHES)
    ax.barh(names, result.feature_importances, color=DATA_COLOR)
    ax.set_xlabel("Importance")
    ax.set_title("Feature Importance: Which Days Matter Most?")
    offset_spines(ax)
    return save_figure(fig, output_dir / IMPORTANCE_FIGURE_NAME, dpi, show)
