"""Shared plot style: serif fonts, minimal spines, black data, gray references."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

DATA_COLOR = "black"  # all data series are black; line style tells them apart
REFERENCE_COLOR = "gray"  # split markers and zero lines
CONTEXT_ALPHA = 0.3  # opacity of raw values drawn behind a smoothed series
SPINE_OFFSET_POINTS = 5  # outward offset of the left and bottom spines (points)
FONT_SIZE_POINTS = 10  # base font size (points)


def apply_style() -> None:
    """Set the serif, minimal-spine matplotlib defaults used by every figure."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": FONT_SIZE_POINTS,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
        }
    )


def offset_spines(ax: Axes) -> None:
    """Move the left and bottom spines outward so data does not touch the axes.

    Args:
        ax: Axes to restyle.
    """
    for side in ("left", "bottom"):
        ax.spines[side].set_position(("outward", SPINE_OFFSET_POINTS))


def save_figure(fig: Figure, path: Path, dpi: int, show: bool) -> Path:
    """Save a figure, then optionally show it, then close it.

    Args:
        fig: Figure to save.
        path: Output file path; parent directories are created.
        dpi: Resolution in dots per inch.
        show: Display the figure after saving.

    Returns:
        The path written.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return path
