"""Feature transforms from the article's technique sections (pandas implementation).

Each function implements one snippet of the post: scaling, differencing,
derivatives, lag embedding, rolling statistics, seasonal decomposition and
calendar features.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from statsmodels.tsa.seasonal import seasonal_decompose

VALUE_COLUMN = "value"  # column name of the random-walk series in the memory section
TARGET_COLUMN = "y"  # target column of the lag design matrix
RATE_OF_CHANGE_COLUMN = "rate_of_change"  # first difference used as a feature


def scale_minmax(values: Sequence[float]) -> np.ndarray:
    """Rescale values to [0, 1] with ``MinMaxScaler``.

    Args:
        values: One-dimensional series.

    Returns:
        Flat array of scaled values.
    """
    column = np.asarray(values, dtype=float).reshape(-1, 1)
    return MinMaxScaler().fit_transform(column).flatten()


def standardize(values: Sequence[float]) -> np.ndarray:
    """Rescale values to mean 0 and standard deviation 1 with ``StandardScaler``.

    Args:
        values: One-dimensional series.

    Returns:
        Flat array of z-scores (population standard deviation, as scikit-learn uses).
    """
    column = np.asarray(values, dtype=float).reshape(-1, 1)
    return StandardScaler().fit_transform(column).flatten()


def scale_train_test(
    train: pd.Series, test: pd.Series, scaler: MinMaxScaler | StandardScaler
) -> tuple[np.ndarray, np.ndarray]:
    """Fit a scaler on training values only and apply it to both splits.

    Fitting on the training split alone keeps test statistics out of the
    transform, which is the leakage rule stated in the scaling section.

    Args:
        train: Training values.
        test: Test values.
        scaler: Unfitted scikit-learn scaler.

    Returns:
        Tuple of flat arrays ``(train_scaled, test_scaled)``.
    """
    train_scaled = scaler.fit_transform(train.to_frame()).flatten()
    test_scaled = scaler.transform(test.to_frame()).flatten()
    return train_scaled, test_scaled


def difference_series(values: Sequence[float]) -> np.ndarray:
    """Return the first difference with the undefined first element dropped.

    Args:
        values: One-dimensional series.

    Returns:
        Array one element shorter than ``values``.
    """
    return pd.Series(values, dtype=float).diff().dropna().to_numpy()


def compute_derivatives(values: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """Compute rate of change and acceleration with ``np.gradient``.

    ``np.gradient`` uses central differences inside the series and one-sided
    differences at the ends, so both outputs keep the input length.

    Args:
        values: One-dimensional series.

    Returns:
        Tuple ``(first_derivative, second_derivative)``.
    """
    first = np.gradient(np.asarray(values, dtype=float))
    return first, np.gradient(first)


def simulate_random_walk(steps: int, seed: int) -> pd.Series:
    """Simulate the cumulative-sum random walk used in the memory section.

    Uses ``np.random.RandomState(seed)``, which draws the same stream as the
    post's ``np.random.seed(seed)`` followed by ``np.random.randn``.

    Args:
        steps: Number of observations.
        seed: Seed of the legacy NumPy generator.

    Returns:
        Random-walk series with a default integer index.
    """
    rng = np.random.RandomState(seed)
    return pd.Series(np.cumsum(rng.randn(steps)))


def build_memory_features(series: pd.Series, lags: Sequence[int]) -> pd.DataFrame:
    """Embed lagged values and the rate of change next to the current value.

    Args:
        series: Univariate series.
        lags: Lags to embed, in observations (the post uses 1 and 2).

    Returns:
        DataFrame with ``value``, ``lag_<k>`` and ``rate_of_change`` columns,
        rows with missing history dropped.
    """
    columns = {VALUE_COLUMN: series}
    columns.update({f"lag_{lag}": series.shift(lag) for lag in lags})
    columns[RATE_OF_CHANGE_COLUMN] = series.diff()
    return pd.DataFrame(columns).dropna()


def add_shifted_rolling_mean(series: pd.Series, window: int) -> pd.Series:
    """Rolling mean of past values only (shifted by one step to avoid leakage).

    Args:
        series: Univariate series.
        window: Window length in observations.

    Returns:
        Series where element t is the mean of up to ``window`` values before t.
    """
    return series.shift(1).rolling(window, min_periods=1).mean()


def decompose_seasonality(series: pd.Series, period: int) -> pd.DataFrame:
    """Split a series into additive trend, seasonal and residual components.

    Args:
        series: Univariate series with at least two full periods.
        period: Seasonal period in observations.

    Returns:
        DataFrame with ``trend``, ``seasonal`` and ``resid`` columns.
    """
    result = seasonal_decompose(series, period=period)
    return pd.DataFrame({"trend": result.trend, "seasonal": result.seasonal, "resid": result.resid})


def build_month_year_features(n_periods: int, start: str, freq: str) -> pd.DataFrame:
    """Calendar features for a regular date index, as in the time-based features snippet.

    Args:
        n_periods: Number of dates to generate.
        start: First period (for example ``"2023-01"``).
        freq: pandas frequency alias (``"ME"`` = month end).

    Returns:
        DataFrame with ``month`` and ``year`` columns.
    """
    index = pd.date_range(start=start, periods=n_periods, freq=freq)
    return pd.DataFrame({"month": index.month, "year": index.year})


def build_lagged_matrix(series: pd.Series, lags: int | Sequence[int]) -> pd.DataFrame:
    """Build a lag design matrix: the target plus one column per lag.

    Args:
        series: Univariate series in time order.
        lags: Maximum lag (uses 1..lags) or an explicit sequence of positive lags.

    Returns:
        DataFrame with ``y`` and ``y_lag_<k>`` columns; warm-up rows dropped.
    """
    lag_list = normalize_lags(lags)
    frame = pd.DataFrame({TARGET_COLUMN: series.to_numpy()})
    for lag in lag_list:
        frame[f"{TARGET_COLUMN}_lag_{lag}"] = frame[TARGET_COLUMN].shift(lag)
    return frame.dropna().reset_index(drop=True)


def make_supervised_from_series(
    series: pd.Series, lags: int | Sequence[int]
) -> tuple[pd.DataFrame, pd.Series]:
    """Split a lag design matrix into features ``X`` and target ``y``.

    Args:
        series: Univariate series in time order.
        lags: Maximum lag or explicit sequence of lags.

    Returns:
        Tuple ``(X, y)``.
    """
    lagged = build_lagged_matrix(series, lags)
    return lagged.drop(columns=[TARGET_COLUMN]), lagged[TARGET_COLUMN]


def add_calendar_features(frame: pd.DataFrame, date_col: str) -> pd.DataFrame:
    """Add year, month, day-of-week (Monday = 0) and hour columns.

    Args:
        frame: DataFrame with a datetime column.
        date_col: Name of that column.

    Returns:
        Copy of ``frame`` with ``year``, ``month``, ``day_of_week`` and ``hour`` added.
    """
    dates = pd.to_datetime(frame[date_col])
    return frame.assign(
        year=dates.dt.year,
        month=dates.dt.month,
        day_of_week=dates.dt.dayofweek,
        hour=dates.dt.hour,
    )


def normalize_lags(lags: int | Sequence[int]) -> list[int]:
    """Turn a maximum lag or a lag sequence into a sorted list of positive lags.

    Args:
        lags: Maximum lag (``3`` means 1, 2, 3) or explicit lags.

    Returns:
        Sorted, de-duplicated list of positive integer lags.

    Raises:
        ValueError: If no positive lag remains.
    """
    candidates = range(1, lags + 1) if isinstance(lags, int) else lags
    lag_list = sorted({int(lag) for lag in candidates if int(lag) > 0})
    if not lag_list:
        raise ValueError(f"no positive lags in {lags!r}")
    return lag_list
