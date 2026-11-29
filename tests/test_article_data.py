"""Tests for the article data command (no network: downloads are replaced by fixtures)."""

import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ts_feature_engineering import article_data

REPO_ROOT = Path(__file__).resolve().parents[1]
FENCE_PATTERN = re.compile(r"```[^\n]*\n(.*?)```", re.S)


def make_ercot_csv() -> bytes:
    # Three days of 15-minute load readings in the dataset's layout (date, values).
    stamps = pd.date_range("2024-12-24", periods=3 * 24 * 4, freq="15min")
    values = 160 + 20 * np.sin(2 * np.pi * stamps.hour / 24)
    return pd.DataFrame({"date": stamps, "values": values}).to_csv(index=False).encode()


def read_article_fence(needle: str) -> str:
    fences = FENCE_PATTERN.findall((REPO_ROOT / "article.md").read_text(encoding="utf-8"))
    return next(fence for fence in fences if needle in fence)


def test_write_article_data_writes_verified_file(tmp_path: Path) -> None:
    content = make_ercot_csv()
    path = article_data.write_article_data(
        tmp_path,
        sha256=hashlib.sha256(content).hexdigest(),
        fetch=lambda url: content,
    )
    assert path == tmp_path / "ercot_load_data.csv"
    assert path.read_bytes() == content
    assert list(pd.read_csv(path).columns) == ["date", "values"]


def test_checksum_mismatch_writes_nothing(tmp_path: Path) -> None:
    with pytest.raises(article_data.ChecksumMismatchError):
        article_data.write_article_data(tmp_path, sha256="0" * 64, fetch=lambda url: b"x")
    assert not (tmp_path / "ercot_load_data.csv").exists()


def test_article_loading_code_runs_on_written_file(tmp_path: Path, monkeypatch) -> None:
    content = make_ercot_csv()
    article_data.write_article_data(
        tmp_path, sha256=hashlib.sha256(content).hexdigest(), fetch=lambda url: content
    )
    monkeypatch.setenv("MPLBACKEND", "Agg")
    monkeypatch.chdir(tmp_path)
    namespace: dict = {}
    exec(read_article_fence('pd.read_csv("ercot_load_data.csv")'), namespace)
    assert len(namespace["hold_out"]) == 24
    assert len(namespace["train"]) == 3 * 24 - 24
