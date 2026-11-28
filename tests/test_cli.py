"""Tests for CLI flag parsing into the frozen run config."""

import logging
from pathlib import Path

from ts_feature_engineering import cli
from ts_feature_engineering.config import RunConfig


def test_defaults_are_article_values() -> None:
    config = cli.build_config(cli.build_parser().parse_args([]))
    assert config == RunConfig()
    assert config.ercot.hold_out_hours == 24
    assert config.synthetic.lags_days == (1, 2, 7)


def test_overrides_parse_each_type() -> None:
    args = cli.build_parser().parse_args(
        [
            "--ercot-hold-out-hours",
            "48",
            "--synthetic-lags-days",
            "1,14",
            "--synthetic-train-fraction",
            "0.75",
            "--output-output-dir",
            "out",
            "--output-show",
            "false",
            "--sections",
            "toy",
        ]
    )
    config = cli.build_config(args)
    assert config.ercot.hold_out_hours == 48
    assert config.synthetic.lags_days == (1, 14)
    assert config.synthetic.train_fraction == 0.75
    assert config.output.output_dir == Path("out")
    assert config.output.show is False
    assert args.sections == ["toy"]


def test_toy_section_logs_article_values(caplog) -> None:
    caplog.set_level(logging.INFO)
    cli.main(["--sections", "toy"])
    out = caplog.text
    assert "First Difference: [2. 3. 4. 5.]" in out
    assert "Min-Max Scaled: [0.   0.25 0.5  0.75 1.  ]" in out
