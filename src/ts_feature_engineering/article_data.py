"""Write the data file the article's code reads: ``ercot_load_data.csv``.

The post's ERCOT example calls ``pd.read_csv("ercot_load_data.csv")`` from the
working directory. Run this from the repo root to download that file from
kylejones200/datasets, check its SHA-256, and write it there:

    uv run python -m ts_feature_engineering.article_data
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import sys
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path

from ts_feature_engineering.config import ERCOT_LOAD_URL

ARTICLE_FILE_NAME = "ercot_load_data.csv"  # the name the post's read_csv call uses
ERCOT_LOAD_SHA256 = "b3791e2dc373bce8123c62d804a2b0608e347044fa40710ab8387da3d71dfd2e"
DOWNLOAD_TIMEOUT_SECONDS = 60
LOG_FORMAT = "%(message)s"

logger = logging.getLogger(__name__)


class ChecksumMismatchError(ValueError):
    """Raised when downloaded bytes do not match the expected SHA-256."""


def download_bytes(url: str) -> bytes:
    """Download ``url`` and return the response body.

    Args:
        url: HTTPS URL of the file.

    Returns:
        Raw bytes of the response.
    """
    with urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response:
        return response.read()


def verify_sha256(content: bytes, expected: str) -> None:
    """Check that ``content`` hashes to ``expected``.

    Args:
        content: Bytes to check.
        expected: Lowercase hex SHA-256.

    Raises:
        ChecksumMismatchError: If the digest differs.
    """
    actual = hashlib.sha256(content).hexdigest()
    if actual != expected:
        raise ChecksumMismatchError(f"SHA-256 {actual} does not match expected {expected}")


def write_article_data(
    dest_dir: Path,
    url: str = ERCOT_LOAD_URL,
    sha256: str = ERCOT_LOAD_SHA256,
    fetch: Callable[[str], bytes] = download_bytes,
) -> Path:
    """Download the ERCOT load CSV, verify it, and write it under the article's file name.

    The file is written only after the checksum passes, so a failed or altered
    download never replaces a good copy.

    Args:
        dest_dir: Directory the article's code runs from (the repo root).
        url: Source URL in kylejones200/datasets.
        sha256: Expected SHA-256 of the file.
        fetch: Function that returns the bytes at a URL (replaced in tests).

    Returns:
        Path of the written file.
    """
    content = fetch(url)
    verify_sha256(content, sha256)
    dest_dir.mkdir(parents=True, exist_ok=True)
    path = dest_dir / ARTICLE_FILE_NAME
    partial = path.with_suffix(".csv.partial")
    partial.write_bytes(content)
    partial.replace(path)
    return path


def main(argv: Sequence[str] | None = None) -> None:
    """Write ``ercot_load_data.csv`` into ``--dest-dir`` (default: current directory).

    Args:
        argv: Command line arguments (defaults to ``sys.argv[1:]``).
    """
    parser = argparse.ArgumentParser(
        prog="python -m ts_feature_engineering.article_data",
        description=f"Write {ARTICLE_FILE_NAME}, the file the article's ERCOT code reads.",
    )
    parser.add_argument(
        "--dest-dir",
        type=Path,
        default=Path("."),
        help="directory to write into; run the article's code from here (default: .)",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, stream=sys.stdout)
    path = write_article_data(args.dest_dir)
    logger.info("Wrote %s (SHA-256 verified) from %s", path, ERCOT_LOAD_URL)


if __name__ == "__main__":
    main()
