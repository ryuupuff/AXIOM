"""Validate ARC JSON values before converting them to NumPy arrays."""

import numpy as np

from .models import Grid


def validate_grid(value: object, location: str = "grid") -> Grid:
    """Return a read-only grid or raise ValueError identifying the bad field."""
    if not isinstance(value, list) or not 1 <= len(value) <= 30:
        raise ValueError(f"{location} must have 1 to 30 rows")

    width = None
    for i, row in enumerate(value):
        if not isinstance(row, list) or not 1 <= len(row) <= 30:
            raise ValueError(f"{location}[{i}] must have 1 to 30 cells")
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise ValueError(f"{location}[{i}] has width {len(row)}, expected {width}")

        for j, cell in enumerate(row):
            # JSON booleans are Python bools, which are also instances of int.
            if type(cell) is not int or not 0 <= cell <= 9:
                raise ValueError(f"{location}[{i}][{j}] must be an integer from 0 to 9")

    grid = np.array(value, dtype=np.uint8)
    grid.setflags(write=False)
    return grid
