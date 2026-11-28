"""Command line entry point: reproduce every example in the article.

Run ``python -m ts_feature_engineering`` for all sections, or pass
``--sections`` to choose. Every config field is a flag named
``--<section>-<field>`` (for example ``--ercot-hold-out-hours 48``).
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import sys
import typing
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from ts_feature_engineering import ercot, polars_impl, supervised, synthetic, transforms
from ts_feature_engineering.config import OUTPUT_LOG, RunConfig, ToyExampleConfig

SECTIONS = ("toy", "synthetic", "ercot", "temperature", "polars")
CONFIG_SECTIONS = (*SECTIONS, "output")
PERCENT = 100  # fraction-to-percent factor
PREVIEW_ROWS = 5  # rows shown by DataFrame previews, as pandas .head()
LAG_MATRIX_NAME = "lag_matrix.csv"
LOG_FORMAT = "%(message)s"  # bare report lines, no timestamps, so output.log is reproducible

logger = logging.getLogger(__name__)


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
    parser.add_argument(
        "--output-log",
        type=Path,
        default=OUTPUT_LOG,
        help=f"file that receives a copy of every reported line (default: {OUTPUT_LOG.name})",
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
    """Log the results of the scaling, differencing, derivative and memory snippets.

    Args:
        config: Toy example settings.
    """
    logger.info("== Scaling ==")
    logger.info("Min-Max Scaled: %s", transforms.scale_minmax(config.scaling_values))
    logger.info("Standardized: %s", transforms.standardize(config.scaling_values))
    logger.info("== Differencing ==")
    logger.info("First Difference: %s", transforms.difference_series(config.change_values))
    logger.info("== Derivatives ==")
    first, second = transforms.compute_derivatives(config.change_values)
    logger.info("First Derivative (Rate of Change): %s", first)
    logger.info("Second Derivative (Acceleration): %s", second)

    logger.info("== Memory: lagged values and rate of change ==")
    walk = transforms.simulate_random_walk(config.random_walk_steps, config.seed)
    memory = transforms.build_memory_features(walk, config.memory_lags)
    memory["rolling_mean"] = transforms.add_shifted_rolling_mean(
        memory[transforms.VALUE_COLUMN], config.rolling_window
    )
    logger.info("Feature frame shape: %s", memory.shape)
    logger.info("%s", memory.head(PREVIEW_ROWS).round(4).to_string())
    seasonal = transforms.decompose_seasonality(walk, config.decompose_period)["seasonal"]
    logger.info("Seasonal component (head): %s", seasonal.head(PREVIEW_ROWS).round(4).tolist())
    calendar = transforms.build_month_year_features(
        len(memory), config.calendar_start, config.calendar_freq
    )
    logger.info("%s", calendar.head(PREVIEW_ROWS).to_string())


def run_synthetic_example(config: RunConfig) -> None:
    """Engineer features on the synthetic daily series and save the figure.

    Args:
        config: Full run configuration.
    """
    logger.info("== Synthetic daily series: feature engineering ==")
    frame = synthetic.generate_synthetic_daily(config.synthetic)
    train, test = synthetic.split_temporal(frame, config.synthetic.train_fraction)
    logger.info("Train: %d samples | Test: %d samples", len(train), len(test))
    split = synthetic.engineer_features(train, test, config.synthetic)
    logger.info(
        "Features: %d | Train: %d | Test: %d",
        len(split.feature_names),
        len(split.x_train),
        len(split.x_test),
    )
    path = synthetic.plot_feature_engineering(
        split,
        config.output.output_dir,
        config.output.show,
        config.synthetic.rolling_window_days,
    )
    logger.info("Saved: %s", path)


def run_ercot_example(config: RunConfig) -> None:
    """Forecast the ERCOT hold-out window and save the figure.

    Args:
        config: Full run configuration.
    """
    logger.info("== ERCOT load: Exponential Smoothing hold-out forecast ==")
    result = ercot.run_ercot_forecast(config.ercot)
    logger.info("Train: %d hours | Hold-out: %d hours", len(result.train), len(result.hold_out))
    logger.info("MAPE: %.2f%%", result.mape * PERCENT)
    path = ercot.plot_forecast(result, config.output.output_dir, config.output.show)
    logger.info("Saved: %s", path)


def run_temperature_example(config: RunConfig) -> None:
    """Run the sliding-window Random Forest example and save both figures.

    Args:
        config: Full run configuration.
    """
    logger.info("== Synthetic temperature: sliding windows + Random Forest ==")
    result = supervised.run_supervised_example(config.temperature)
    logger.info("Training samples: %s", result.n_train)
    logger.info("Test samples: %s", result.n_test)
    logger.info("Train RMSE: %.2f°C", result.train_rmse_c)
    logger.info("Test RMSE:  %.2f°C", result.test_rmse_c)
    logger.info("CV RMSE: %.2f ± %.2f°C", result.cv_rmse_mean_c, result.cv_rmse_std_c)
    logger.info("Multi-step forecasting:")
    for day, rmse in enumerate(result.horizon_rmse_c, start=1):
        logger.info("Day +%d RMSE: %.2f°C", day, rmse)
    out = config.output
    for plot in (supervised.plot_forecast_and_residuals, supervised.plot_feature_importance):
        logger.info("Saved: %s", plot(result, out.output_dir, out.show))


def run_polars_example(config: RunConfig) -> None:
    """Build the lag matrix and calendar features with Polars + DuckDB and save the matrix.

    Args:
        config: Full run configuration.
    """
    logger.info("== Polars + DuckDB: lag matrix and calendar features ==")
    demo = config.polars
    energy = polars_impl.generate_monthly_energy(demo)
    series = energy["energy_mwh"]
    lagged = polars_impl.build_lagged_matrix(series, demo.lags)
    logger.info("Lag matrix shape: %s", lagged.shape)
    x, y = polars_impl.make_supervised_from_series(series, demo.supervised_max_lag)
    logger.info("X shape: %s | y length: %s | columns: %s", x.shape, y.len(), x.columns)
    calendar = polars_impl.add_calendar_features(energy, "date")
    logger.info("%s", calendar.select("date", "year", "month", "day_of_week").head(PREVIEW_ROWS))
    pandas_lagged = transforms.build_lagged_matrix(series.to_pandas(), demo.lags)
    matches = np.allclose(lagged.to_numpy(), pandas_lagged.to_numpy())
    logger.info("Matches pandas implementation: %s", matches)
    path = config.output.output_dir / LAG_MATRIX_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    lagged.write_csv(path)
    logger.info("Saved: %s", path)


def main(argv: Sequence[str] | None = None) -> None:
    """Parse arguments and run the selected article sections.

    Args:
        argv: Command line arguments (defaults to ``sys.argv[1:]``).
    """
    args = build_parser().parse_args(argv)
    file_handler = configure_logging(args.output_log)
    try:
        run_sections(args)
    finally:
        logging.getLogger().removeHandler(file_handler)
        file_handler.close()


def configure_logging(output_log: Path) -> logging.FileHandler:
    """Send report lines to stdout and to ``output_log`` (rewritten each run).

    Library warnings use the ``warnings`` module and go to stderr, so they stay
    out of the file.

    Args:
        output_log: File that receives a copy of every reported line.

    Returns:
        The file handler, for the caller to remove and close when the run ends.
    """
    output_log.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(output_log, mode="w", encoding="utf-8")
    file_handler.setFormatter(logging.Formatter(LOG_FORMAT))
    logging.basicConfig(
        level=logging.INFO,
        format=LOG_FORMAT,
        handlers=[logging.StreamHandler(sys.stdout), file_handler],
    )
    root = logging.getLogger()
    if file_handler not in root.handlers:  # basicConfig is a no-op once root has handlers
        root.addHandler(file_handler)
    return file_handler


def run_sections(args: argparse.Namespace) -> None:
    """Run the article sections chosen on the command line.

    Args:
        args: Parsed arguments from ``build_parser``.
    """
    config = build_config(args)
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
