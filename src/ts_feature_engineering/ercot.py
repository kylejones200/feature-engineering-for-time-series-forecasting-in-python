"""ERCOT electric load: load, resample, hold out, and forecast with Exponential Smoothing.

Implements the post's "Real World Example: ERCOT Electric Load data" section
and the Exponential Smoothing forecast that follows it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import mean_absolute_percentage_error
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from ts_feature_engineering.config import ErcotConfig
from ts_feature_engineering.plotting import DATA_COLOR, STYLE_PATH, save_figure

DATE_COLUMN = "date"  # timestamp column of ercot_load_data.csv
VALUES_COLUMN = "values"  # load column of ercot_load_data.csv
FORECAST_COLUMN = "forecast"
PERCENT = 100  # fraction-to-percent factor
FIGURE_NAME = "forecast_holdout_ercot.png"
FIGURE_SIZE_INCHES = (12, 5)


@dataclass(frozen=True)
class ForecastResult:
    """Hold-out forecast and its error.

    Attributes:
        train: Training rows (``date``, ``values``).
        hold_out: Hold-out rows with an added ``forecast`` column.
        mape: Mean absolute percentage error as a fraction (0.05 = 5 %).
    """

    train: pd.DataFrame
    hold_out: pd.DataFrame
    mape: float


def load_ercot_load(source: str | Path) -> pd.DataFrame:
    """Read the ERCOT load CSV, coerce types, sort, and drop missing rows.

    Args:
        source: URL or path of a CSV with ``date`` and ``values`` columns.

    Returns:
        DataFrame with datetime ``date`` and float ``values``, sorted by date.
    """
    frame = pd.read_csv(source)
    frame[DATE_COLUMN] = pd.to_datetime(frame[DATE_COLUMN])
    frame[VALUES_COLUMN] = pd.to_numeric(frame[VALUES_COLUMN], errors="coerce")
    return frame.sort_values(DATE_COLUMN).dropna()


def resample_load(frame: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Aggregate load to a regular frequency with the mean of each bin.

    Args:
        frame: Output of ``load_ercot_load``.
        rule: pandas resample alias (``"h"`` = hourly).

    Returns:
        DataFrame with ``date`` and ``values`` columns at the new frequency.
    """
    return frame.set_index(DATE_COLUMN).resample(rule).mean().reset_index()


def split_hold_out(frame: pd.DataFrame, hold_out_rows: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep the last ``hold_out_rows`` rows for evaluation.

    Args:
        frame: Time-ordered data.
        hold_out_rows: Rows in the hold-out window (hours for hourly data).

    Returns:
        Tuple ``(train, hold_out)`` of copies.
    """
    return frame.iloc[:-hold_out_rows].copy(), frame.iloc[-hold_out_rows:].copy()


def forecast_exponential_smoothing(
    train: pd.DataFrame, hold_out: pd.DataFrame, config: ErcotConfig
) -> ForecastResult:
    """Fit Holt-Winters Exponential Smoothing on train and forecast the hold-out.

    Args:
        train: Training rows with a ``values`` column.
        hold_out: Hold-out rows with a ``values`` column.
        config: Trend, seasonal component and seasonal period.

    Returns:
        ``ForecastResult`` with the forecast attached to the hold-out rows and its MAPE.
    """
    model = ExponentialSmoothing(
        train[VALUES_COLUMN].to_numpy(),
        trend=config.trend,
        seasonal=config.seasonal,
        seasonal_periods=config.seasonal_periods_hours,
    )
    forecast = model.fit().forecast(steps=len(hold_out))
    hold_out = hold_out.assign(**{FORECAST_COLUMN: forecast})
    mape = mean_absolute_percentage_error(hold_out[VALUES_COLUMN], hold_out[FORECAST_COLUMN])
    return ForecastResult(train=train, hold_out=hold_out, mape=float(mape))


def run_ercot_forecast(config: ErcotConfig) -> ForecastResult:
    """Load, resample, split and forecast the ERCOT load series.

    Args:
        config: Data source and model settings.

    Returns:
        ``ForecastResult`` for the hold-out window.
    """
    hourly = resample_load(load_ercot_load(config.data_source), config.resample_rule)
    train, hold_out = split_hold_out(hourly, config.hold_out_hours)
    return forecast_exponential_smoothing(train, hold_out, config)


def plot_forecast(result: ForecastResult, output_dir: Path, show: bool) -> Path:
    """Plot train, hold-out actuals and the forecast.

    Args:
        result: Output of ``forecast_exponential_smoothing``.
        output_dir: Directory for the PNG.
        show: Display the figure after saving.

    Returns:
        Path of the saved figure.
    """
    plt.style.use(STYLE_PATH)
    train, hold_out = result.train, result.hold_out
    fig, ax = plt.subplots(figsize=FIGURE_SIZE_INCHES)
    ax.plot(
        train[DATE_COLUMN],
        train[VALUES_COLUMN],
        label="Train",
        color=DATA_COLOR,
        linestyle="-",
        linewidth=1,
    )
    ax.plot(
        hold_out[DATE_COLUMN],
        hold_out[VALUES_COLUMN],
        label="Test (Actual)",
        color=DATA_COLOR,
        linestyle="-",
        linewidth=1,
        marker="o",
        markersize=3,
    )
    ax.plot(
        hold_out[DATE_COLUMN],
        hold_out[FORECAST_COLUMN],
        label="Forecast",
        color=DATA_COLOR,
        linestyle="--",
    )
    ax.set_title(f"Exponential Smoothing Forecast (MAPE: {result.mape * PERCENT:.2f}%)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Values")
    ax.legend()
    return save_figure(fig, output_dir / FIGURE_NAME, show)
