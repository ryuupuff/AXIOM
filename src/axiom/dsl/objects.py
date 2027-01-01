"""Explicit segmentation, selection, and atomic edits of masked objects."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, TypeAlias, TypeGuard

import numpy as np
from numpy.typing import NDArray

from axiom.data.models import Grid

from .values import OperationNotApplicable, Selection, is_arc_grid

if TYPE_CHECKING:
    from axiom.perception import Component, Connectivity, Grouping, Scene, ShapeKind

Bounds: TypeAlias = tuple[int, int, int, int]
Rank: TypeAlias = Literal["all", "largest", "smallest", "topmost", "bottommost", "leftmost", "rightmost"]
TiePolicy: TypeAlias = Literal["all", "first", "error"]
EmptyPolicy: TypeAlias = Literal["error", "keep"]


def extract_objects(grid: Grid, *, background: int, connectivity: Connectivity, grouping: Grouping) -> Scene:
    from axiom.perception import extract_scene

    return extract_scene(grid, background=background, connectivity=connectivity, grouping=grouping)


def _contains(outer: Bounds, inner: Bounds) -> bool:
    top, left, bottom, right = outer
    return top <= inner[0] and left <= inner[1] and inner[2] <= bottom and inner[3] <= right


def _region(grid: NDArray, bounds: Bounds) -> NDArray:
    top, left, bottom, right = bounds
    return grid[top:bottom, left:right]


def is_valid_scene(value: object, source: object) -> TypeGuard[Scene]:
    """Check that the scene's disjoint masks reproduce its source foreground."""
    from axiom.perception.models import Component, Scene

    if type(value) is not Scene or type(source) is not np.ndarray:
        return False
    grid = value.raw_grid
    if (
        not is_arc_grid(grid) or grid.dtype != np.uint8 or grid.flags.writeable
        or type(value.shape) is not tuple or any(type(size) is not int for size in value.shape)
        or value.shape != grid.shape or not np.array_equal(grid, source)
        or type(value.background) is not int or not 0 <= value.background <= 9
        or type(value.connectivity) is not int or value.connectivity not in (4, 8)
        or type(value.grouping) is not str or value.grouping not in ("same_colour", "foreground")
        or type(value.objects) is not tuple or len(value.objects) > grid.size
    ):
        return False

    canvas = (0, 0, *grid.shape)
    occupied = np.zeros(grid.shape, dtype=bool)
    previous_first = (-1, -1)
    for component in value.objects:
        if type(component) is not Component:
            return False
        bounds = component.bbox
        if type(bounds) is not tuple or len(bounds) != 4 or any(type(edge) is not int for edge in bounds):
            return False
        top, left, bottom, right = bounds
        mask, pixels = component.mask, component.pixels
        if (
            not _contains(canvas, bounds) or top >= bottom or left >= right
            or type(mask) is not np.ndarray or mask.dtype != np.bool_ or mask.flags.writeable
            or mask.shape != (bottom - top, right - left)
            or type(pixels) is not np.ndarray or pixels.dtype != np.uint8 or pixels.flags.writeable
            or type(component.area) is not int or component.area <= 0
            or pixels.shape != (component.area,) or component.area != np.count_nonzero(mask)
            or not (mask[0].any() and mask[-1].any() and mask[:, 0].any() and mask[:, -1].any())
        ):
            return False
        first = (top, left + int(mask[0].argmax()))
        covered = _region(occupied, bounds)
        if (
            first <= previous_first or covered[mask].any()
            or not np.array_equal(pixels, _region(grid, bounds)[mask])
        ):
            return False
        counts = np.bincount(pixels, minlength=10)
        if (
            type(component.colours) is not tuple or any(type(colour) is not int for colour in component.colours)
            or tuple(np.flatnonzero(counts)) != component.colours
            or (value.grouping == "same_colour" and len(component.colours) != 1)
        ):
            return False
        previous_first = first
        covered[mask] = True
    return np.array_equal(occupied, grid != value.background)


def is_valid_selection(value: object, source: object) -> TypeGuard[Selection]:
    if type(value) is not Selection or value.scene is not source or type(value.indices) is not tuple:
        return False
    previous = -1
    for index in value.indices:
        if type(index) is not int or not previous < index < len(value.scene.objects):
            return False
        previous = index
    return True


_RANK_KEYS: dict[Rank, Callable[[Component], int]] = {
    "largest": lambda obj: -obj.area,
    "smallest": lambda obj: obj.area,
    "topmost": lambda obj: obj.bbox[0],
    "bottommost": lambda obj: -obj.bbox[2],
    "leftmost": lambda obj: obj.bbox[1],
    "rightmost": lambda obj: -obj.bbox[3],
}


def select_objects(
    scene: Scene, *, colour: int | None, min_area: int | None, max_area: int | None,
    shape: ShapeKind | None, within: Bounds | None, rank: Rank, ties: TiePolicy, on_empty: EmptyPolicy,
) -> Selection:
    candidates = [
        index for index, component in enumerate(scene.objects)
        if (colour is None or colour in component.colours)
        and (min_area is None or min_area <= component.area)
        and (max_area is None or component.area <= max_area)
        and (within is None or _contains(within, component.bbox))
    ]
    if shape is not None and candidates:
        from axiom.perception import classify_shape

        candidates = [index for index in candidates if classify_shape(scene.objects[index]) == shape]
    if not candidates and on_empty == "error":
        raise OperationNotApplicable("object selection is empty", code="empty_selection")
    if candidates and rank != "all":
        key = _RANK_KEYS[rank]
        scores = [key(scene.objects[index]) for index in candidates]
        best = min(scores)
        candidates = [index for index, score in zip(candidates, scores, strict=True) if score == best]
        if len(candidates) > 1 and ties == "error":
            raise OperationNotApplicable("object rank has multiple winners", code="selection_tie")
        if ties == "first":
            candidates = candidates[:1]
    return Selection(scene, tuple(candidates))


@dataclass(frozen=True, slots=True)
class _Placement:
    bounds: Bounds
    mask: NDArray[np.bool_]
    pixels: NDArray[np.uint8]


def _selected(selection: Selection) -> Iterator[Component]:
    return (selection.scene.objects[index] for index in selection.indices)


def _edit(selection: Selection, placements: Iterable[_Placement], *, keep_sources: bool = False) -> Grid:
    scene = selection.scene
    if not selection.indices:
        return scene.raw_grid
    background = scene.background
    assert background is not None  # The scene validator requires an explicit palette colour.

    # Only this private copy is writable. A late placement failure discards it.
    result = scene.raw_grid.copy()
    if not keep_sources:
        for component in _selected(selection):
            _region(result, component.bbox)[component.mask] = background

    occupied = result != background
    canvas = (0, 0, *scene.shape)
    for placement in placements:
        if not _contains(canvas, placement.bounds):
            raise OperationNotApplicable("an object leaves the canvas", code="canvas_boundary")
        local_occupancy = _region(occupied, placement.bounds)
        if local_occupancy[placement.mask].any():
            raise OperationNotApplicable("object destination cells collide", code="object_collision")
        _region(result, placement.bounds)[placement.mask] = placement.pixels
        local_occupancy[placement.mask] = True
    return result


def move_objects(selection: Selection, *, rows: int, columns: int, duplicate: bool = False) -> Grid:
    def placements() -> Iterator[_Placement]:
        for component in _selected(selection):
            top, left, bottom, right = component.bbox
            bounds = (top + rows, left + columns, bottom + rows, right + columns)
            yield _Placement(bounds, component.mask, component.pixels)

    return _edit(selection, placements(), keep_sources=duplicate)


def orient_objects(selection: Selection, transform: Callable[[Grid], Grid]) -> Grid:
    def placements() -> Iterator[_Placement]:
        hole = 10
        for component in _selected(selection):
            raster = np.full(component.mask.shape, hole, dtype=np.uint8)
            raster[component.mask] = component.pixels
            oriented = transform(raster)
            mask = oriented != hole
            top, left, _, _ = component.bbox
            height, width = oriented.shape
            yield _Placement((top, left, top + height, left + width), mask, oriented[mask])

    return _edit(selection, placements())


def recolour_objects(selection: Selection, remap: Callable[[Grid], Grid]) -> Grid:
    return _edit(selection, (
        _Placement(component.bbox, component.mask, remap(component.pixels))
        for component in _selected(selection)
    ))


def remove_objects(selection: Selection) -> Grid:
    return _edit(selection, ())
