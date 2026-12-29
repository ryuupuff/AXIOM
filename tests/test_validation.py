"""Synthetic ARC grids, including values that NumPy could silently coerce."""

import numpy as np
import pytest

from axiom.data.validation import validate_grid


@pytest.mark.parametrize("shape", [(1, 1), (1, 30), (30, 1), (30, 30), (2, 5)])
def test_valid_grid(shape: tuple[int, int]) -> None:
    values = np.arange(shape[0] * shape[1]).reshape(shape) % 10
    grid = validate_grid(values.tolist())
    assert grid.dtype == np.uint8
    assert not grid.flags.writeable
    np.testing.assert_array_equal(grid, values)


@pytest.mark.parametrize(
    "value",
    [True, False, -1, 10, 256, 1.0, 1.5, "2", None, [1], {}],
)
def test_reject_invalid_colors_before_conversion(value: object) -> None:
    with pytest.raises(ValueError, match=r"grid\[0\]\[1\] must be an integer from 0 to 9"):
        validate_grid([[9, value]])


@pytest.mark.parametrize(
    "value",
    [
        None, "grid", [], [[]], [[], []], [[1], []], [1, 2], [[1], "2"],
        [[1], [2, 3]], [[1, 2], [3]], [[0] * 31], [[0]] * 31,
    ],
)
def test_reject_invalid_shapes(value: object) -> None:
    with pytest.raises(ValueError, match="rows|cells|width"):
        validate_grid(value)
