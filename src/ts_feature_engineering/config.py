"""Run settings for every example in the article.

Each dataclass groups the settings of one article section. The defaults are the
values printed in the published post, so running the CLI without flags
reproduces the article. Every field is overridable from the command line
(see ``ts_feature_engineering.cli``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# Repository layout: this file is src/ts_feature_engineering/config.py, so the root is two up.
REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_LOG = REPO_ROOT / "output.log"  # copy of every reported line, rewritten each run

ERCOT_LOAD_URL = (
    "https://raw.githubusercontent.com/kylejones200/datasets/main/power/ercot-load/"
    "ercot_load_data.csv"
)  # kylejones200/datasets snapshot, 15-minute ERCOT load, 2024-12-24 to 2025-01-10


@dataclass(frozen=True)
class ToyExampleConfig:
    """Settings for the short examples in the scaling, changes, derivatives and memory sections.

    Attributes:
        scaling_values: Example series for the scaling section (unitless).
        change_values: Example series for the differencing and derivative sections (unitless).
        random_walk_steps: Number of steps in the simulated random walk (observations).
        seed: Seed for the legacy NumPy global generator used by the post (``np.random.seed``).
        memory_lags: Lags embedded as features in the memory section (observations).
        rolling_window: Window of the rolling-mean snippet (observations).
        decompose_period: Seasonal period of the ``seasonal_decompose`` snippet (observations).
        calendar_start: First month of the calendar-feature snippet (ISO ``YYYY-MM``).
        calendar_freq: pandas frequency alias of the calendar-feature snippet (month end).
    """

    scaling_values: tuple[float, ...] = (10, 20, 30, 40, 50)
    change_values: tuple[float, ...] = (10, 12, 15, 19, 24)
    random_walk_steps: int = 200
    seed: int = 42
    memory_lags: tuple[int, ...] = (1, 2)
    rolling_window: int = 7
    decompose_period: int = 12
    calendar_start: str = "2023-01"
    calendar_freq: str = "ME"


@dataclass(frozen=True)
class SyntheticDailyConfig:
    """Settings for the synthetic daily series in the "apply the transforms" example.

    Attributes:
        start_date: First day of the series (ISO date).
        end_date: Last day of the series (ISO date).
        trend_start: Value of the linear trend on ``start_date`` (series units).
        trend_end: Value of the linear trend on ``end_date`` (series units).
        seasonal_amplitude: Amplitude of the annual sine wave (series units).
        seasonal_period_days: Period of the sine wave (days).
        noise_std: Standard deviation of the Gaussian noise (series units).
        seed: Seed for the legacy NumPy global generator used by the post.
        train_fraction: Share of observations in the training split (0 to 1).
        rolling_window_days: Window of the shifted rolling mean (days).
        lags_days: Lags embedded as features (days).
        decompose_period_days: Seasonal period passed to ``seasonal_decompose`` (days).
    """

    start_date: str = "2023-01-01"
    end_date: str = "2025-10-31"
    trend_start: float = 100.0
    trend_end: float = 150.0
    seasonal_amplitude: float = 10.0
    seasonal_period_days: float = 365.25
    noise_std: float = 5.0
    seed: int = 42
    train_fraction: float = 0.9
    rolling_window_days: int = 3
    lags_days: tuple[int, ...] = (1, 2, 7)
    decompose_period_days: int = 365


@dataclass(frozen=True)
class ErcotConfig:
    """Settings for the ERCOT load example and its Exponential Smoothing forecast.

    Attributes:
        data_source: URL or local path of ``ercot_load_data.csv`` (columns ``date``, ``values``).
        resample_rule: pandas resample alias applied before modelling (``"h"`` = hourly mean).
        hold_out_hours: Length of the hold-out window at the end of the series (hours).
        seasonal_periods_hours: Seasonal period of the Holt-Winters model (hours; 24 = daily cycle).
        trend: Holt-Winters trend component (``"additive"`` or ``"multiplicative"``).
        seasonal: Holt-Winters seasonal component (``"additive"`` or ``"multiplicative"``).
    """

    data_source: str = ERCOT_LOAD_URL
    resample_rule: str = "h"
    hold_out_hours: int = 24
    seasonal_periods_hours: int = 24
    trend: str = "additive"
    seasonal: str = "additive"


@dataclass(frozen=True)
class TemperatureConfig:
    """Settings for the sliding-window Random Forest example on synthetic temperature.

    Attributes:
        n_samples: Length of the synthetic series (days).
        base_temp_c: Mean level of the series (degrees Celsius).
        seasonal_amplitude_c: Amplitude of the annual sine wave (degrees Celsius).
        seasonal_period_days: Period of the sine wave (days).
        trend_c_per_day: Linear warming trend (degrees Celsius per day).
        noise_std_c: Standard deviation of the Gaussian noise (degrees Celsius).
        seed: Seed for the legacy NumPy global generator used by the post.
        window_size_days: Number of past days used as features (days).
        train_fraction: Share of windows in the training split (0 to 1).
        n_estimators: Trees in the evaluated Random Forest (count).
        cv_n_estimators: Trees in each cross-validation Random Forest (count).
        cv_n_splits: Folds in ``TimeSeriesSplit`` (count).
        forecast_horizon_days: Days predicted at once by the multi-output model (days).
        random_state: ``random_state`` passed to every Random Forest.
        n_jobs: Parallel jobs for scikit-learn (``-1`` = all cores).
    """

    n_samples: int = 1000
    base_temp_c: float = 20.0
    seasonal_amplitude_c: float = 10.0
    seasonal_period_days: float = 365.0
    trend_c_per_day: float = 0.01
    noise_std_c: float = 2.0
    seed: int = 42
    window_size_days: int = 7
    train_fraction: float = 0.8
    n_estimators: int = 100
    cv_n_estimators: int = 50
    cv_n_splits: int = 5
    forecast_horizon_days: int = 3
    random_state: int = 42
    n_jobs: int = -1


@dataclass(frozen=True)
class PolarsDemoConfig:
    """Settings for the Polars + DuckDB lag-matrix demo (synthetic monthly energy).

    Attributes:
        n_months: Length of the synthetic series (months).
        base_mwh: Mean level of the series (MWh).
        amplitude_mwh: Amplitude of the annual sine wave (MWh).
        period_months: Period of the sine wave (months).
        noise_std_mwh: Standard deviation of the Gaussian noise (MWh).
        seed: Seed for ``numpy.random.default_rng``.
        start_date: Date of the first observation (ISO date).
        step_days: Spacing between observations (days).
        lags: Lags in the saved lag matrix (months).
        supervised_max_lag: Maximum lag of the supervised (X, y) demo (months).
    """

    n_months: int = 120
    base_mwh: float = 1000.0
    amplitude_mwh: float = 50.0
    period_months: float = 12.0
    noise_std_mwh: float = 20.0
    seed: int = 42
    start_date: str = "2015-01-01"
    step_days: int = 30
    lags: tuple[int, ...] = (1, 2, 3, 12)
    supervised_max_lag: int = 6


@dataclass(frozen=True)
class OutputConfig:
    """Where and how generated files are written.

    Attributes:
        output_dir: Directory for figures and CSV outputs.
        show: Open figures in a window after saving them.
    """

    output_dir: Path = Path("figures")
    show: bool = False


@dataclass(frozen=True)
class RunConfig:
    """All settings for one CLI run, one section per article example."""

    toy: ToyExampleConfig = field(default_factory=ToyExampleConfig)
    synthetic: SyntheticDailyConfig = field(default_factory=SyntheticDailyConfig)
    ercot: ErcotConfig = field(default_factory=ErcotConfig)
    temperature: TemperatureConfig = field(default_factory=TemperatureConfig)
    polars: PolarsDemoConfig = field(default_factory=PolarsDemoConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
