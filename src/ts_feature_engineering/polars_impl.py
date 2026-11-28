"""Time series feature engineering with Polars and DuckDB.

Second implementation of the lag-matrix and calendar-feature steps:
``build_lagged_matrix`` uses DuckDB ``LAG()`` window functions instead of
pandas ``.shift()``, and ``add_calendar_features`` uses DuckDB date functions.
Outputs match the pandas versions in ``ts_feature_engineering.transforms``.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta

import duckdb
import numpy as np
import polars as pl

from ts_feature_engineering.config import PolarsDemoConfig
from ts_feature_engineering.transforms import TARGET_COLUMN, normalize_lags

ORDER_COLUMN = "idx"  # row-order column used by the LAG() window


def build_lagged_matrix(series: pl.Series, lags: int | Sequence[int]) -> pl.DataFrame:
    """Build a lag design matrix via DuckDB ``LAG()`` window functions.

    Each lag becomes one column (``y_lag_1``, ``y_lag_2``, ...). Rows where any
    lag is null (the warm-up period) are dropped, as pandas ``.dropna()`` does.

    Args:
        series: Univariate series in time order.
        lags: Maximum lag (uses 1..lags) or explicit sequence of positive lags.

    Returns:
        Polars DataFrame with ``y`` and ``y_lag_<k>`` columns.
    """
    lag_list = normalize_lags(lags)
    lag_exprs = ", ".join(
        f"LAG({TARGET_COLUMN}, {lag}) OVER (ORDER BY {ORDER_COLUMN}) AS {TARGET_COLUMN}_lag_{lag}"
        for lag in lag_list
    )
    frame = pl.DataFrame(
        {ORDER_COLUMN: np.arange(len(series)), TARGET_COLUMN: series.cast(pl.Float64)}
    )
    with duckdb.connect() as con:
        con.register("frame", frame)
        result = con.sql(
            f"SELECT {TARGET_COLUMN}, {lag_exprs} FROM frame ORDER BY {ORDER_COLUMN}"
        ).pl()
    return result.drop_nulls()


def make_supervised_from_series(
    series: pl.Series, lags: int | Sequence[int]
) -> tuple[pl.DataFrame, pl.Series]:
    """Return ``(X, y)`` for supervised learning from a univariate series.

    Args:
        series: Univariate series in time order.
        lags: Maximum lag or explicit sequence of lags.

    Returns:
        Tuple of lag features and the aligned target.
    """
    lagged = build_lagged_matrix(series, lags)
    return lagged.drop(TARGET_COLUMN), lagged[TARGET_COLUMN]


def add_calendar_features(frame: pl.DataFrame, date_col: str) -> pl.DataFrame:
    """Add year, month, day-of-week (Monday = 0) and hour columns with DuckDB.

    ``ISODOW - 1`` gives Monday = 0, the pandas ``dayofweek`` convention, so
    both implementations return the same values.

    Args:
        frame: Polars DataFrame with a datetime column.
        date_col: Name of that column.

    Returns:
        ``frame`` with ``year``, ``month``, ``day_of_week`` and ``hour`` added.
    """
    with duckdb.connect() as con:
        con.register("frame", frame)
        return con.sql(
            f"""
            SELECT *,
                YEAR("{date_col}")::BIGINT AS year,
                MONTH("{date_col}")::BIGINT AS month,
                (ISODOW("{date_col}") - 1)::BIGINT AS day_of_week,
                HOUR("{date_col}")::BIGINT AS hour
            FROM frame
            """
        ).pl()


def generate_monthly_energy(config: PolarsDemoConfig) -> pl.DataFrame:
    """Generate the synthetic monthly energy series of the Polars demo.

    Args:
        config: Series length, level, seasonality, noise and seed.

    Returns:
        Polars DataFrame with ``date`` and ``energy_mwh`` columns.
    """
    rng = np.random.default_rng(config.seed)
    t = np.arange(config.n_months)
    values = (
        config.base_mwh
        + config.amplitude_mwh * np.sin(2 * np.pi * t / config.period_months)
        + rng.normal(0, config.noise_std_mwh, config.n_months)
    )
    start = datetime.fromisoformat(config.start_date)
    dates = [start + timedelta(days=config.step_days * i) for i in range(config.n_months)]
    return pl.DataFrame({"date": dates, "energy_mwh": values})
