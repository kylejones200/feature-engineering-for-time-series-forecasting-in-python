# Feature Engineering for Time Series Forecasting in Python

Companion code for the Medium post
[Feature Engineering for Time Series Forecasting in Python](https://medium.com/@kyle-t-jones/feature-engineering-for-time-series-forecasting-in-python-7c469f69e260)
(published 2024-12-19).

The post shows how to turn a raw series into model inputs: scaling, differencing,
derivatives, lagged "memory" features, rolling statistics, seasonal decomposition and
calendar features. It applies them to a synthetic daily series, forecasts real ERCOT
electric load with Exponential Smoothing, and closes with a sliding-window Random Forest
on synthetic temperature.

- `article.md` is the post as published, code blocks verbatim.
- `src/ts_feature_engineering/` is the runnable implementation that reproduces it.

## Quick start

```bash
uv sync
uv run python -m ts_feature_engineering
```

This runs every section, prints the numbers the post's code prints, and writes figures to
`figures/`. The ERCOT section downloads its CSV (45 KB) from the datasets repo. Run selected
sections with `--sections`, for example
`uv run python -m ts_feature_engineering --sections toy synthetic temperature` (no network).

Every setting is a flag named `--<section>-<field>`; `--help` lists them with the article
defaults, for example `--ercot-hold-out-hours 48` or `--synthetic-lags-days 1,7,14`.

### Run the article's code as published

The post's ERCOT code reads `ercot_load_data.csv` from the working directory. Write it at the
repo root (downloaded from the datasets repo, SHA-256 checked; the file is git-ignored):

```bash
uv run python -m ts_feature_engineering.article_data
```

Then paste the post's ERCOT block into `uv run python` from the repo root; its
`pd.read_csv("ercot_load_data.csv")` line reads that file.

Tests and lint:

```bash
uv run pytest -q
uv run ruff check . && uv run ruff format --check .
```

## Article section to code

| Article section | Function |
|---|---|
| Scaling Values | `transforms.scale_minmax`, `transforms.standardize`, `transforms.scale_train_test` (fit on train only) |
| Looking at Changes in Values | `transforms.difference_series` |
| Derivatives: Rate of Change and Acceleration | `transforms.compute_derivatives` |
| Embedding Prior Values: Building "Memory" | `transforms.simulate_random_walk`, `transforms.build_memory_features` |
| Rolling Statistics | `transforms.add_shifted_rolling_mean` |
| Extracting Seasonality | `transforms.decompose_seasonality` |
| Time-Based Features | `transforms.build_month_year_features` |
| Real World Example: ERCOT Electric Load data | `ercot.load_ercot_load`, `ercot.resample_load`, `ercot.split_hold_out` |
| Applying the transforms (synthetic daily series) | `synthetic.generate_synthetic_daily`, `synthetic.split_temporal`, `synthetic.engineer_features`, `synthetic.plot_feature_engineering` |
| Exponential Smoothing forecast | `ercot.forecast_exponential_smoothing`, `ercot.plot_forecast` |
| Example with synthetic data (sliding window + Random Forest) | `supervised.create_window_features`, `supervised.run_supervised_example`, `supervised.plot_forecast_and_residuals`, `supervised.plot_feature_importance` |
| Lag matrix and calendar features, Polars + DuckDB | `polars_impl.build_lagged_matrix`, `polars_impl.make_supervised_from_series`, `polars_impl.add_calendar_features` (pandas counterparts in `transforms`) |

The Beehive snippet has no dataset in the post and is not reproduced.

Settings live in `config.py` as frozen dataclasses, one per section; their defaults are the
post's values.

## Two implementations

The lag design matrix and calendar features exist twice: pandas (`transforms.py`) and
Polars + DuckDB window functions (`polars_impl.py`). `tests/test_polars_parity.py` checks that
both return the same values, and the `polars` CLI section prints the comparison. Day of week
is Monday = 0 in both.

## Results

Output of `uv run python -m ts_feature_engineering` (Python 3.12, lock in `uv.lock`). Each
number is identical to running the post's code blocks verbatim on the same data.

The full log of that run is in [`output.log`](output.log) (`--output-log` writes it elsewhere).

| Section | Result |
|---|---|
| Scaling `[10, 20, 30, 40, 50]` | Min-Max `[0, 0.25, 0.5, 0.75, 1]`; z-scores `[-1.414, -0.707, 0, 0.707, 1.414]` |
| Differencing `[10, 12, 15, 19, 24]` | `[2, 3, 4, 5]` |
| Derivatives | first `[2, 2.5, 3.5, 4.5, 5]`; second `[0.5, 0.75, 1, 0.75, 0.5]` |
| Memory features (random walk, seed 42) | 198 rows after dropping the 2-lag warm-up |
| Synthetic daily series | Train 931 / Test 104 samples; 9 features; 924 / 97 complete rows |
| ERCOT Exponential Smoothing, last 24 hours held out | 408 training hours; MAPE 3.63% |
| Sliding-window Random Forest (synthetic temperature) | Train RMSE 0.85°C; Test RMSE 2.20°C; CV RMSE 3.34 ± 1.46°C; multi-step RMSE 2.41 / 2.44 / 2.35°C for days +1 / +2 / +3 |
| Polars + DuckDB lag matrix (lags 1, 2, 3, 12) | 108 × 5, equal to the pandas version |

The forecast figure published in the post (MAPE 2.84%) shows a different series: hourly values
of 4,000 to 7,000 through 2023 with a month-long hold-out. That series is not in the post, so
this repo reports the ERCOT result the post's code produces. statsmodels reports a
ConvergenceWarning for this Holt-Winters fit, as it does for the post's code.

Figures written to `figures/`: `feature_engineering_synthetic_data.png`,
`forecast_holdout_ercot.png`, `supervised_learning_forecast.png`,
`sliding_window_feature_importance.png`, plus `lag_matrix.csv`.

## Data

- ERCOT system load, 15-minute readings, 2024-12-24 to 2025-01-10, from
  [kylejones200/datasets `power/ercot-load`](https://github.com/kylejones200/datasets/tree/main/power/ercot-load)
  (`ercot_load_data.csv`, columns `date`, `values`). Pass `--ercot-data-source <path>` to use a
  local copy.
- The synthetic daily series, the synthetic temperature series and the monthly energy series
  are generated from fixed seeds (42), matching the post.

## Layout

```
article.md                    the post as published
src/ts_feature_engineering/   config, transforms, synthetic, ercot, supervised, polars_impl, cli
tests/                        unit and parity tests (no network)
figures/                      written by the CLI
```

## Disclaimer

Educational/demo code only. Not financial, safety, or engineering advice. Verify results
independently before any production or operational use.

## License

MIT, see [LICENSE](LICENSE).
