"""Shared plot settings: the article style file, black data, gray references."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

DATA_COLOR = "black"  # all data series are black; line style tells them apart
REFERENCE_COLOR = "gray"  # split markers and zero lines
CONTEXT_ALPHA = 0.3  # opacity of raw values drawn behind a smoothed series
STYLE_PATH = Path(__file__).with_name("article.mplstyle")  # shared Medium article style


def save_figure(fig: Figure, path: Path, show: bool) -> Path:
    """Save a figure, then optionally show it, then close it.

    Args:
        fig: Figure to save.
        path: Output file path; parent directories are created.
        show: Display the figure after saving.

    Returns:
        The path written.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path)
    if show:
        plt.show()
    plt.close(fig)
    return path
