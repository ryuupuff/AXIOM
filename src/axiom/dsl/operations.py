"""The fixed set of typed grid primitives and their parameter contracts."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Literal, TypeAlias

import numpy as np

from axiom.data.models import Grid

ColourMap: TypeAlias = tuple[tuple[int, int], ...]
ParameterValue: TypeAlias = int | str | ColourMap
ReflectionAxis: TypeAlias = Literal["left_right", "top_bottom"]


class ValueType(StrEnum):
    GRID = "grid"


@dataclass(frozen=True, slots=True)
class ParameterSpec:
    name: str
    normalize: Callable[[object], ParameterValue]


@dataclass(frozen=True, slots=True)
class OperationSpec:
    input_type: ValueType
    output_type: ValueType
    parameters: tuple[ParameterSpec, ...]
    apply: Callable[..., Grid]
    check_parameters: Callable[..., None] | None = None


class OperationNotApplicable(ValueError):
    """A valid operation cannot be applied to the current grid."""


def _integer_between(minimum: int, maximum: int) -> Callable[[object], int]:
    def normalize(value: object) -> int:
        if type(value) is not int or not minimum <= value <= maximum:
            raise ValueError(f"must be an integer from {minimum} to {maximum}")
        return value

    return normalize


def _axis(value: object) -> ReflectionAxis:
    if type(value) is str:
        if value == "left_right":
            return "left_right"
        if value == "top_bottom":
            return "top_bottom"
    raise ValueError("must be 'left_right' or 'top_bottom'")


_colour = _integer_between(0, 9)


def _colour_map(value: object) -> ColourMap:
    if type(value) is not list and type(value) is not tuple:
        raise ValueError("must be a sequence of colour pairs")
    if not 1 <= len(value) <= 10:
        raise ValueError("must contain one to ten colour pairs")

    by_source: dict[int, int] = {}
    for pair in value:
        if type(pair) not in (list, tuple) or len(pair) != 2:
            raise ValueError("each entry must be a source and target colour pair")
        source, target = (_colour(cell) for cell in pair)
        if source in by_source:
            raise ValueError(f"source colour {source} is repeated")
        by_source[source] = target
    return tuple(sorted(by_source.items()))


def _rotate(grid: Grid, *, quarter_turns: int) -> Grid:
    return np.rot90(grid, quarter_turns)


def _reflect(grid: Grid, *, axis: ReflectionAxis) -> Grid:
    return np.fliplr(grid) if axis == "left_right" else np.flipud(grid)


def _recolour(grid: Grid, *, mapping: ColourMap) -> Grid:
    unmapped = 10
    lookup = np.full(10, unmapped, dtype=np.uint8)
    for source, target in mapping:
        lookup[source] = target
    result = lookup[grid]
    if np.any(result == unmapped):
        raise OperationNotApplicable("the grid contains an unmapped colour")
    return result


def _check_crop(*, top: int, left: int, bottom: int, right: int) -> None:
    if top >= bottom or left >= right:
        raise ValueError("crop bounds must enclose at least one cell")


def _crop(grid: Grid, *, top: int, left: int, bottom: int, right: int) -> Grid:
    height, width = grid.shape
    if bottom > height or right > width:
        raise OperationNotApplicable("crop bounds exceed the current grid")
    return grid[top:bottom, left:right]


_GRID = ValueType.GRID
_crop_start = _integer_between(0, 29)
_crop_end = _integer_between(1, 30)

OPERATION_REGISTRY: Mapping[str, OperationSpec] = MappingProxyType({
    "identity": OperationSpec(_GRID, _GRID, (), np.copy),
    "rotate": OperationSpec(
        _GRID, _GRID, (ParameterSpec("quarter_turns", _integer_between(0, 3)),), _rotate,
    ),
    "reflect": OperationSpec(_GRID, _GRID, (ParameterSpec("axis", _axis),), _reflect),
    "transpose": OperationSpec(_GRID, _GRID, (), np.transpose),
    "recolour": OperationSpec(
        _GRID, _GRID, (ParameterSpec("mapping", _colour_map),), _recolour,
    ),
    "crop": OperationSpec(
        _GRID,
        _GRID,
        (
            ParameterSpec("top", _crop_start),
            ParameterSpec("left", _crop_start),
            ParameterSpec("bottom", _crop_end),
            ParameterSpec("right", _crop_end),
        ),
        _crop,
        _check_crop,
    ),
})
