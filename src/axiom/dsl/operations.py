"""The fixed set of typed DSL operations and their parameter contracts."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum
from functools import partial
from types import MappingProxyType
from typing import Literal, TypeAlias, get_args

import numpy as np

from axiom.data.models import Grid

from . import objects
from .values import OperationNotApplicable, RuntimeValue, Selection, ValueType

ColourMap: TypeAlias = tuple[tuple[int, int], ...]
ParameterValue: TypeAlias = int | str | ColourMap | objects.Bounds | None
ReflectionAxis: TypeAlias = Literal["left_right", "top_bottom"]


class _MissingDefault(Enum):
    REQUIRED = "required"


REQUIRED = _MissingDefault.REQUIRED


@dataclass(frozen=True, slots=True)
class ParameterSpec:
    name: str
    normalize: Callable[[object], ParameterValue]
    default: ParameterValue | Literal[_MissingDefault.REQUIRED] = REQUIRED


@dataclass(frozen=True, slots=True)
class OperationSpec:
    input_type: ValueType
    output_type: ValueType
    parameters: tuple[ParameterSpec, ...]
    apply: Callable[..., RuntimeValue]
    check_parameters: Callable[..., None] | None = None


def _integer_between(minimum: int, maximum: int) -> Callable[[object], int]:
    def normalize(value: object) -> int:
        if type(value) is not int or not minimum <= value <= maximum:
            raise ValueError(f"must be an integer from {minimum} to {maximum}")
        return value

    return normalize


def _one_of(*choices: str) -> Callable[[object], str]:
    def normalize(value: object) -> str:
        if type(value) is not str or value not in choices:
            raise ValueError(f"must be one of {choices}")
        return value

    return normalize


def _nullable(normalize: Callable[[object], ParameterValue]) -> Callable[[object], ParameterValue]:
    def optional(value: object) -> ParameterValue:
        return None if value is None else normalize(value)

    return optional


def _connectivity(value: object) -> int:
    if type(value) is not int or value not in (4, 8):
        raise ValueError("must be 4 or 8")
    return value


def _shape(value: object) -> str:
    from axiom.perception.shapes import ShapeKind

    return _one_of(*get_args(ShapeKind))(value)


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


def _within(value: object) -> objects.Bounds:
    if (type(value) is not list and type(value) is not tuple) or len(value) != 4:
        raise ValueError("must contain top, left, bottom and right bounds")
    top, left = (_crop_start(edge) for edge in value[:2])
    bottom, right = (_crop_end(edge) for edge in value[2:])
    _check_crop(top=top, left=left, bottom=bottom, right=right)
    return top, left, bottom, right


def _check_selection(*, min_area: int | None, max_area: int | None, **_other: object) -> None:
    if min_area is not None and max_area is not None and min_area > max_area:
        raise ValueError("min_area must not exceed max_area")


def _rotate_objects(selection: Selection, *, quarter_turns: int) -> Grid:
    return objects.orient_objects(selection, partial(_rotate, quarter_turns=quarter_turns))


def _reflect_objects(selection: Selection, *, axis: ReflectionAxis) -> Grid:
    return objects.orient_objects(selection, partial(_reflect, axis=axis))


def _recolour_objects(selection: Selection, *, mapping: ColourMap) -> Grid:
    return objects.recolour_objects(selection, partial(_recolour, mapping=mapping))


_GRID = ValueType.GRID
_SCENE = ValueType.SCENE
_SELECTION = ValueType.SELECTION
_crop_start = _integer_between(0, 29)
_crop_end = _integer_between(1, 30)
_area = _integer_between(1, 900)
_offset = _integer_between(-29, 29)
_offset_parameters = (ParameterSpec("rows", _offset), ParameterSpec("columns", _offset))
_quarter_turns = ParameterSpec("quarter_turns", _integer_between(0, 3))
_reflection_axis = ParameterSpec("axis", _axis)
_mapping = ParameterSpec("mapping", _colour_map)

OPERATION_REGISTRY: Mapping[str, OperationSpec] = MappingProxyType({
    "identity": OperationSpec(_GRID, _GRID, (), np.copy),
    "rotate": OperationSpec(_GRID, _GRID, (_quarter_turns,), _rotate),
    "reflect": OperationSpec(_GRID, _GRID, (_reflection_axis,), _reflect),
    "transpose": OperationSpec(_GRID, _GRID, (), np.transpose),
    "recolour": OperationSpec(_GRID, _GRID, (_mapping,), _recolour),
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
    "extract_objects": OperationSpec(
        _GRID, _SCENE,
        (
            ParameterSpec("background", _colour),
            ParameterSpec("connectivity", _connectivity),
            ParameterSpec("grouping", _one_of("same_colour", "foreground")),
        ),
        objects.extract_objects,
    ),
    "select_objects": OperationSpec(
        _SCENE, _SELECTION,
        (
            ParameterSpec("colour", _nullable(_colour), None),
            ParameterSpec("min_area", _nullable(_area), None),
            ParameterSpec("max_area", _nullable(_area), None),
            ParameterSpec("shape", _nullable(_shape), None),
            ParameterSpec("within", _nullable(_within), None),
            ParameterSpec("rank", _one_of(*get_args(objects.Rank)), "all"),
            ParameterSpec("ties", _one_of(*get_args(objects.TiePolicy)), "all"),
            ParameterSpec("on_empty", _one_of(*get_args(objects.EmptyPolicy)), "error"),
        ),
        objects.select_objects,
        _check_selection,
    ),
    "translate_objects": OperationSpec(_SELECTION, _GRID, _offset_parameters, objects.move_objects),
    "rotate_objects": OperationSpec(_SELECTION, _GRID, (_quarter_turns,), _rotate_objects),
    "reflect_objects": OperationSpec(_SELECTION, _GRID, (_reflection_axis,), _reflect_objects),
    "recolour_objects": OperationSpec(_SELECTION, _GRID, (_mapping,), _recolour_objects),
    "remove_objects": OperationSpec(_SELECTION, _GRID, (), objects.remove_objects),
    "duplicate_objects": OperationSpec(
        _SELECTION, _GRID, _offset_parameters, partial(objects.move_objects, duplicate=True),
    ),
})
