"""Command line entry point: reproduce every example in the article.

Run ``python -m ts_feature_engineering`` for all sections, or pass
``--sections`` to choose. Every config field is a flag named
``--<section>-<field>`` (for example ``--ercot-hold-out-hours 48``).
"""

from __future__ import annotations

import argparse
import dataclasses
import typing
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from ts_feature_engineering import ercot, polars_impl, supervised, synthetic, transforms
from ts_feature_engineering.config import RunConfig, ToyExampleConfig
from ts_feature_engineering.plotting import apply_style

SECTIONS = ("toy", "synthetic", "ercot", "temperature", "polars")
CONFIG_SECTIONS = (*SECTIONS, "output")
PERCENT = 100  # fraction-to-percent factor
PREVIEW_ROWS = 5  # rows shown by DataFrame previews, as pandas .head()
LAG_MATRIX_NAME = "lag_matrix.csv"


def parse_bool(text: str) -> bool:
    """Parse ``true/false/1/0/yes/no`` into a bool.

    Args:
        text: Flag value.

    Returns:
        Parsed boolean.

    Raises:
        argparse.ArgumentTypeError: If the text is not a recognised boolean.
    """
    lowered = text.lower()
    if lowered in {"true", "1", "yes"}:
        return True
    if lowered in {"false", "0", "no"}:
        return False
    raise argparse.ArgumentTypeError(f"expected a boolean, got {text!r}")


def build_converter(annotation: object) -> Callable[[str], object]:
    """Return a function that converts a flag string to a config field's type.

    Args:
        annotation: Resolved type hint of the field.

    Returns:
        Converter; tuples are given as comma-separated values (``1,2,7``).
    """
    if typing.get_origin(annotation) is tuple:
        item_type = typing.get_args(annotation)[0]
        return lambda text: tuple(item_type(part) for part in text.split(",") if part)
    if annotation is bool:
        return parse_bool
    if annotation is Path:
        return Path
    return typing.cast(Callable[[str], object], annotation)


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser with one flag per config field.

    Returns:
        Configured parser.
    """
    parser = argparse.ArgumentParser(
        prog="python -m ts_feature_engineering",
        description="Reproduce 'Feature Engineering for Time Series Forecasting in Python'.",
    )
    parser.add_argument(
        "--sections",
        nargs="+",
        choices=SECTIONS,
        default=list(SECTIONS),
        help="article sections to run (default: all)",
    )
    defaults = RunConfig()
    for section in CONFIG_SECTIONS:
        section_config = getattr(defaults, section)
        hints = typing.get_type_hints(type(section_config))
        group = parser.add_argument_group(section)
        for field in dataclasses.fields(section_config):
            default = getattr(section_config, field.name)
            shown = ",".join(map(str, default)) if isinstance(default, tuple) else default
            group.add_argument(
                f"--{section}-{field.name.replace('_', '-')}",
                dest=f"{section}__{field.name}",
                type=build_converter(hints[field.name]),
                default=None,
                metavar=type(default).__name__.upper(),
                help=f"default: {shown}",
            )
    return parser


def build_config(args: argparse.Namespace) -> RunConfig:
    """Apply command line overrides to the default ``RunConfig``.

    Args:
        args: Parsed arguments from ``build_parser``.

    Returns:
        Frozen run configuration.
    """
    defaults = RunConfig()
    sections = {}
    for section in CONFIG_SECTIONS:
        overrides = {
            field.name: value
            for field in dataclasses.fields(getattr(defaults, section))
            if (value := getattr(args, f"{section}__{field.name}")) is not None
        }
        sections[section] = dataclasses.replace(getattr(defaults, section), **overrides)
    return RunConfig(**sections)


def run_toy_examples(config: ToyExampleConfig) -> None:
    """Print the results of the scaling, differencing, derivative and memory snippets.

    Args:
        config: Toy example settings.
    """
    print("== Scaling ==")
    print("Min-Max Scaled:", transforms.scale_minmax(config.scaling_values))
    print("Standardized:", transforms.standardize(config.scaling_values))
    print("== Differencing ==")
    print("First Difference:", transforms.difference_series(config.change_values))
    print("== Derivatives ==")
    first, second = transforms.compute_derivatives(config.change_values)
    print("First Derivative (Rate of Change):", first)
    print("Second Derivative (Acceleration):", second)

    print("== Memory: lagged values and rate of change ==")
    walk = transforms.simulate_random_walk(config.random_walk_steps, config.seed)
    memory = transforms.build_memory_features(walk, config.memory_lags)
    memory["rolling_mean"] = transforms.add_shifted_rolling_mean(
        memory[transforms.VALUE_COLUMN], config.rolling_window
    )
    print(f"Feature frame shape: {memory.shape}")
    print(memory.head(PREVIEW_ROWS).round(4).to_string())
    seasonal = transforms.decompose_seasonality(walk, config.decompose_period)["seasonal"]
    print("Seasonal component (head):", seasonal.head(PREVIEW_ROWS).round(4).tolist())
    calendar = transforms.build_month_year_features(
        len(memory), config.calendar_start, config.calendar_freq
    )
    print(calendar.head(PREVIEW_ROWS).to_string())


def run_synthetic_example(config: RunConfig) -> None:
    """Engineer features on the synthetic daily series and save the figure.

    Args:
        config: Full run configuration.
    """
    print("== Synthetic daily series: feature engineering ==")
    frame = synthetic.generate_synthetic_daily(config.synthetic)
    train, test = synthetic.split_temporal(frame, config.synthetic.train_fraction)
    print(f"Train: {len(train)} samples | Test: {len(test)} samples")
    split = synthetic.engineer_features(train, test, config.synthetic)
    print(
        f"Features: {len(split.feature_names)} | Train: {len(split.x_train)} | "
        f"Test: {len(split.x_test)}"
    )
    path = synthetic.plot_feature_engineering(
        split,
        config.output.output_dir,
        config.output.figure_dpi,
        config.output.show,
        config.synthetic.rolling_window_days,
    )
    print(f"Saved: {path}")


def run_ercot_example(config: RunConfig) -> None:
    """Forecast the ERCOT hold-out window and save the figure.

    Args:
        config: Full run configuration.
    """
    print("== ERCOT load: Exponential Smoothing hold-out forecast ==")
    result = ercot.run_ercot_forecast(config.ercot)
    print(f"Train: {len(result.train)} hours | Hold-out: {len(result.hold_out)} hours")
    print(f"MAPE: {result.mape * PERCENT:.2f}%")
    path = ercot.plot_forecast(
        result, config.output.output_dir, config.output.figure_dpi, config.output.show
    )
    print(f"Saved: {path}")


def run_temperature_example(config: RunConfig) -> None:
    """Run the sliding-window Random Forest example and save both figures.

    Args:
        config: Full run configuration.
    """
    print("== Synthetic temperature: sliding windows + Random Forest ==")
    result = supervised.run_supervised_example(config.temperature)
    print(f"Training samples: {result.n_train}")
    print(f"Test samples: {result.n_test}")
    print(f"Train RMSE: {result.train_rmse_c:.2f}°C")
    print(f"Test RMSE:  {result.test_rmse_c:.2f}°C")
    print(f"CV RMSE: {result.cv_rmse_mean_c:.2f} ± {result.cv_rmse_std_c:.2f}°C")
    print("Multi-step forecasting:")
    for day, rmse in enumerate(result.horizon_rmse_c, start=1):
        print(f"Day +{day} RMSE: {rmse:.2f}°C")
    out = config.output
    for plot in (supervised.plot_forecast_and_residuals, supervised.plot_feature_importance):
        print(f"Saved: {plot(result, out.output_dir, out.figure_dpi, out.show)}")


def run_polars_example(config: RunConfig) -> None:
    """Build the lag matrix and calendar features with Polars + DuckDB and save the matrix.

    Args:
        config: Full run configuration.
    """
    print("== Polars + DuckDB: lag matrix and calendar features ==")
    demo = config.polars
    energy = polars_impl.generate_monthly_energy(demo)
    series = energy["energy_mwh"]
    lagged = polars_impl.build_lagged_matrix(series, demo.lags)
    print(f"Lag matrix shape: {lagged.shape}")
    x, y = polars_impl.make_supervised_from_series(series, demo.supervised_max_lag)
    print(f"X shape: {x.shape} | y length: {y.len()} | columns: {x.columns}")
    calendar = polars_impl.add_calendar_features(energy, "date")
    print(calendar.select("date", "year", "month", "day_of_week").head(PREVIEW_ROWS))
    pandas_lagged = transforms.build_lagged_matrix(series.to_pandas(), demo.lags)
    matches = np.allclose(lagged.to_numpy(), pandas_lagged.to_numpy())
    print(f"Matches pandas implementation: {matches}")
    path = config.output.output_dir / LAG_MATRIX_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    lagged.write_csv(path)
    print(f"Saved: {path}")


def main(argv: Sequence[str] | None = None) -> None:
    """Parse arguments and run the selected article sections.

    Args:
        argv: Command line arguments (defaults to ``sys.argv[1:]``).
    """
    args = build_parser().parse_args(argv)
    config = build_config(args)
    apply_style()
    runners = {
        "toy": lambda: run_toy_examples(config.toy),
        "synthetic": lambda: run_synthetic_example(config),
        "ercot": lambda: run_ercot_example(config),
        "temperature": lambda: run_temperature_example(config),
        "polars": lambda: run_polars_example(config),
    }
    for section in args.sections:
        runners[section]()


if __name__ == "__main__":
    main()
