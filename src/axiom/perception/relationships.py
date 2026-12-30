"""Exact spatial relationships between components of the same ARC scene."""

from collections.abc import Collection, Iterator
from dataclasses import dataclass
from functools import cache
from math import hypot
from typing import Literal, TypeAlias

import cv2
import numpy as np
from numpy.typing import NDArray

from .models import Component, Scene

_CellIndices: TypeAlias = tuple[NDArray[np.intp], NDArray[np.intp]]
_ALIGNMENT_TOLERANCE = 1e-9


@dataclass(frozen=True, slots=True)
class ObjectRelationship:
    """One pair of scene object indices, in ascending order."""

    first: int
    second: int
    row_offset: float  # Second centroid minus first, in grid cells.
    column_offset: float
    centroid_distance: float
    minimum_manhattan_distance: int
    edge_contact: bool
    diagonal_contact: bool
    first_bbox_contains_second: bool
    second_bbox_contains_first: bool
    first_encloses_second: bool
    second_encloses_first: bool

    @property
    def horizontally_aligned(self) -> bool:
        return abs(self.row_offset) <= _ALIGNMENT_TOLERANCE

    @property
    def vertically_aligned(self) -> bool:
        return abs(self.column_offset) <= _ALIGNMENT_TOLERANCE

    @property
    def row_position(self) -> Literal["above", "aligned", "below"]:
        """Return the second object's row position relative to the first."""
        if self.horizontally_aligned:
            return "aligned"
        return "above" if self.row_offset < 0 else "below"

    @property
    def column_position(self) -> Literal["left", "aligned", "right"]:
        """Return the second object's column position relative to the first."""
        if self.vertically_aligned:
            return "aligned"
        return "left" if self.column_offset < 0 else "right"


def _occupied_cells(component: Component) -> _CellIndices:
    top, left, _, _ = component.bbox
    rows, columns = np.nonzero(component.mask)
    return rows + top, columns + left


def _contains_box(outer: Component, inner: Component) -> bool:
    top, left, bottom, right = outer.bbox
    i_top, i_left, i_bottom, i_right = inner.bbox
    return top <= i_top and left <= i_left and i_bottom <= bottom and i_right <= right


def _hole_labels(component: Component) -> NDArray[np.int32] | None:
    """Label bounded 4-connected regions in the complement of one mask."""
    if min(component.height, component.width) < 3 or component.fill_ratio == 1:
        return None
    free = np.pad(~component.mask, 1, constant_values=True).astype(np.uint8)
    count, labels = cv2.connectedComponents(free, connectivity=4)
    # Label 0 is the object and one region is the padded exterior.
    if count <= 2:
        return None
    interior = labels[1:-1, 1:-1]
    interior[interior == labels[0, 0]] = 0
    return interior


def _pair_contacts(
    shape: tuple[int, int], source_cells: _CellIndices,
    target_cells: _CellIndices, starts: NDArray[np.intp],
) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
    free = np.ones(shape, dtype=np.uint8)
    free[source_cells] = 0
    distances = cv2.distanceTransform(free, cv2.DIST_L1, cv2.DIST_MASK_3)
    occupied = np.pad(free == 0, 1)
    diagonal = (
        occupied[:-2, :-2] | occupied[:-2, 2:] | occupied[2:, :-2] | occupied[2:, 2:]
    )
    # Consecutive blocks in the target arrays hold each object's occupied cells.
    return (
        np.minimum.reduceat(distances[target_cells], starts),
        np.logical_or.reduceat(diagonal[target_cells], starts),
    )


def iter_relationships(
    scene: Scene, *, involving: Collection[int] | None = None,
) -> Iterator[ObjectRelationship]:
    """Yield ordered pairs, optionally restricted to pairs touching selected indices."""
    objects = scene.objects
    if len(objects) < 2 or (involving is not None and not involving):
        return
    selected = None if involving is None else frozenset(involving)
    ordered = () if selected is None else tuple(sorted(selected))
    if ordered and (ordered[0] < 0 or ordered[-1] >= len(objects)):
        raise ValueError("Relationship index is outside the scene")

    cells = tuple(map(_occupied_cells, objects))
    all_rows = np.concatenate([rows for rows, _ in cells])
    all_columns = np.concatenate([columns for _, columns in cells])
    starts = np.cumsum([0, *(obj.area for obj in objects[:-1])], dtype=np.intp)

    @cache
    def holes(index: int) -> NDArray[np.int32] | None:
        return _hole_labels(objects[index])

    def encloses(outer: int, inner: int) -> bool:
        labels = holes(outer)
        if labels is None:
            return False
        top, left, _, _ = objects[outer].bbox
        rows, columns = cells[inner]
        labels_at_object = labels[rows - top, columns - left]
        label = int(labels_at_object[0])
        return label != 0 and bool(np.all(labels_at_object == label))

    for first, source in enumerate(objects[:-1]):
        if selected is None or first in selected:
            seconds = range(first + 1, len(objects))
        else:
            seconds = tuple(index for index in ordered if index > first)
        if not seconds:
            continue
        distances, diagonals = _pair_contacts(scene.shape, cells[first], (all_rows, all_columns), starts)
        for second in seconds:
            target = objects[second]
            row = target.centroid[0] - source.centroid[0]
            column = target.centroid[1] - source.centroid[1]
            distance = int(distances[second])
            first_contains = _contains_box(source, target)
            second_contains = _contains_box(target, source)
            yield ObjectRelationship(
                first=first, second=second, row_offset=row, column_offset=column,
                centroid_distance=hypot(row, column), minimum_manhattan_distance=distance,
                edge_contact=distance == 1, diagonal_contact=bool(diagonals[second]),
                first_bbox_contains_second=first_contains, second_bbox_contains_first=second_contains,
                first_encloses_second=first_contains and encloses(first, second),
                second_encloses_first=second_contains and encloses(second, first),
            )
