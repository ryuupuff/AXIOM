"""Report alternate background hypotheses from ARC grid colour counts."""

import numpy as np

from axiom.data import Grid

from .models import BackgroundCandidates


def _modes(cells: Grid) -> tuple[int, ...]:
    counts = np.bincount(cells.ravel(), minlength=10)
    return tuple(map(int, np.flatnonzero(counts == counts.max())))


def detect_background(grid: Grid) -> BackgroundCandidates:
    """Return the most frequent colours on the border and across the whole grid."""
    if (
        type(grid) is not np.ndarray
        or grid.dtype != np.uint8
        or grid.ndim != 2
        or not all(1 <= size <= 30 for size in grid.shape)
        or grid.max() > 9
    ):
        raise ValueError("Expected a 1–30 by 1–30 ARC grid of uint8 colours 0–9")

    border = np.ones(grid.shape, dtype=bool)
    border[1:-1, 1:-1] = False
    return BackgroundCandidates(border=_modes(grid[border]), whole_grid=_modes(grid))
