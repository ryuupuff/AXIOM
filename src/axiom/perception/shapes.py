"""Exact recognition, symmetry and matching for extracted ARC components."""

from dataclasses import dataclass
from typing import Literal, NamedTuple, TypeAlias

import numpy as np
from numpy.typing import NDArray

from .models import Component

ShapeKind: TypeAlias = Literal[
    "single_cell", "horizontal_line", "vertical_line", "diagonal_line",
    "square", "rectangle", "rectangular_frame", "irregular",
]
Orientation: TypeAlias = Literal["exact", "rotations", "rotations_and_reflections"]
_Cells: TypeAlias = NDArray[np.bool_] | NDArray[np.uint8]
_EMPTY_COLOUR_CELL = 10


@dataclass(frozen=True, slots=True)
class ShapeSymmetry:
    """Reflections across grid axes and nonidentity counterclockwise rotations."""

    horizontal: bool
    vertical: bool
    main_diagonal: bool
    anti_diagonal: bool
    rotations: tuple[int, ...]


class ShapeSignature(NamedTuple):
    """A reusable exact key containing the matching policy and normalized cells."""

    orientation: Orientation
    colour_aware: bool
    height: int
    width: int
    cells: bytes


def classify_shape(component: Component) -> ShapeKind:
    """Classify a tight object mask using exact occupancy rules."""
    height, width = component.height, component.width
    area = component.area
    mask = component.mask
    if area == 1:
        return "single_cell"
    if area == height * width:
        if height == 1:
            return "horizontal_line"
        if width == 1:
            return "vertical_line"
        return "square" if height == width else "rectangle"
    if height == width == area:
        if mask.diagonal().all() or mask[:, ::-1].diagonal().all():
            return "diagonal_line"
    if (
        height >= 3 and width >= 3 and area == 2 * (height + width) - 4
        and mask[0].all() and mask[-1].all() and mask[:, 0].all() and mask[:, -1].all()
    ):
        return "rectangular_frame"
    return "irregular"


def _cells(component: Component, colour_aware: bool) -> _Cells:
    if not colour_aware:
        return component.mask
    cells = np.full(component.mask.shape, _EMPTY_COLOUR_CELL, dtype=np.uint8)
    cells[component.mask] = component.pixels
    return cells


def shape_symmetry(component: Component, *, colour_aware: bool = False) -> ShapeSymmetry:
    """Check axes and right-angle rotations around the centre of the tight box."""
    cells = _cells(component, colour_aware)
    square = component.height == component.width
    quarter_turn = square and np.array_equal(cells, cells.T[::-1, :])
    half_turn = np.array_equal(cells, cells[::-1, ::-1])
    rotations = tuple(
        angle for angle, matches in ((90, quarter_turn), (180, half_turn), (270, quarter_turn))
        if matches
    )
    return ShapeSymmetry(
        horizontal=np.array_equal(cells, cells[::-1, :]),
        vertical=np.array_equal(cells, cells[:, ::-1]),
        main_diagonal=square and np.array_equal(cells, cells.T),
        anti_diagonal=square and np.array_equal(cells, cells.T[::-1, ::-1]),
        rotations=rotations,
    )


def _encode(cells: _Cells) -> tuple[int, int, bytes]:
    height, width = cells.shape
    return height, width, cells.tobytes(order="C")


def shape_signature(
    component: Component, *, colour_aware: bool = False, orientation: Orientation = "exact",
) -> ShapeSignature:
    """Normalize translation and choose the smallest key over allowed orientations."""
    cells = _cells(component, colour_aware)
    if orientation == "exact":
        return ShapeSignature(orientation, colour_aware, *_encode(cells))
    if orientation not in ("rotations", "rotations_and_reflections"):
        raise ValueError("Orientation must be 'exact', 'rotations', or 'rotations_and_reflections'")

    # These four views represent counterclockwise turns of 0, 90, 180 and 270 degrees.
    rotations = (cells, cells.T[::-1, :], cells[::-1, ::-1], cells.T[:, ::-1])
    key = min(map(_encode, rotations))
    if orientation == "rotations_and_reflections":
        key = min(key, *(_encode(view[:, ::-1]) for view in rotations))
    return ShapeSignature(orientation, colour_aware, *key)


def shapes_match(
    first: Component, second: Component, *, colour_aware: bool = False,
    orientation: Orientation = "exact",
) -> bool:
    """Match two objects with the same exact signature policy."""
    return shape_signature(first, colour_aware=colour_aware, orientation=orientation) == (
        shape_signature(second, colour_aware=colour_aware, orientation=orientation)
    )
