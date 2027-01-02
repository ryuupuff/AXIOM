"""Object correspondence hypotheses for two solver-visible demonstration scenes."""

from collections import defaultdict
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .models import Component, Scene
from .relationships import ObjectRelationship, iter_relationships
from .shapes import ShapeSignature, _EMPTY_COLOUR_CELL, shape_signature

_ORIENTATION_POLICY = "rotations_and_reflections"


@dataclass(frozen=True, slots=True)
class OrientedColourMap:
    reflect_lr: bool
    rotation_ccw: int
    colour_map: tuple[tuple[int, int], ...]


@dataclass(frozen=True, slots=True)
class VerifiedTransform:
    """Reflect left–right, rotate counterclockwise, recolour and place."""

    orientation: OrientedColourMap
    offset: tuple[int, int]  # Target minus source bounding-box origin, in (row, column).

    @property
    def recoloured(self) -> bool:
        return any(old != new for old, new in self.orientation.colour_map)

    @property
    def unchanged(self) -> bool:
        return (
            self.offset == (0, 0) and not self.orientation.reflect_lr
            and self.orientation.rotation_ccw == 0
            and not self.recoloured
        )


@dataclass(frozen=True, slots=True)
class VerifiedGroup:
    """Every input/output pair in this group shares the same valid local transforms."""

    inputs: tuple[int, ...]
    outputs: tuple[int, ...]
    orientations: tuple[OrientedColourMap, ...]


@dataclass(frozen=True, slots=True)
class VerifiedCandidate:
    input_index: int
    output_index: int
    transforms: tuple[VerifiedTransform, ...]


@dataclass(frozen=True, slots=True)
class ColourConflict:
    """Equal geometry under a rigid transform with no consistent per-colour map."""

    inputs: tuple[int, ...]
    outputs: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class ShapeChange:
    """A heuristic overlap hypothesis for objects without verified counterparts."""

    input_index: int
    output_index: int
    intersection: int
    union: int

    @property
    def iou(self) -> float:
        return self.intersection / self.union


@dataclass(frozen=True, slots=True)
class AnchorContext:
    """Within-scene relationships to objects with mutually unique verified counterparts."""

    anchors: tuple[tuple[int, int], ...]
    input_relationships: tuple[ObjectRelationship, ...]
    output_relationships: tuple[ObjectRelationship, ...]


@dataclass(frozen=True, slots=True)
class Correspondence:
    input_origins: tuple[tuple[int, int], ...]
    output_origins: tuple[tuple[int, int], ...]
    verified: tuple[VerifiedGroup, ...]
    colour_conflicts: tuple[ColourConflict, ...]
    possible_shape_changes: tuple[ShapeChange, ...]
    possible_additions: tuple[int, ...]
    possible_removals: tuple[int, ...]
    possible_duplication_sources: tuple[int, ...]
    ambiguous_inputs: tuple[int, ...]
    ambiguous_outputs: tuple[int, ...]
    anchor_context: AnchorContext

    @property
    def verified_pairs(self) -> int:
        return sum(len(group.inputs) * len(group.outputs) for group in self.verified)

    @property
    def ambiguous_orientation_pairs(self) -> int:
        return sum(
            len(group.inputs) * len(group.outputs)
            for group in self.verified if len(group.orientations) > 1
        )

    def iter_candidates(
        self, *, input_index: int | None = None, output_index: int | None = None,
    ) -> Iterator[VerifiedCandidate]:
        """Expand verified groups lazily in group order, then input and output order."""
        for group in self.verified:
            if input_index is not None and input_index not in group.inputs:
                continue
            if output_index is not None and output_index not in group.outputs:
                continue
            sources = group.inputs if input_index is None else (input_index,)
            targets = group.outputs if output_index is None else (output_index,)
            for source in sources:
                row, column = self.input_origins[source]
                for target in targets:
                    out_row, out_column = self.output_origins[target]
                    offset = (out_row - row, out_column - column)
                    yield VerifiedCandidate(
                        source, target,
                        tuple(VerifiedTransform(orientation, offset) for orientation in group.orientations),
                    )


def _raster(key: ShapeSignature) -> NDArray[np.uint8]:
    return np.frombuffer(key.cells, dtype=np.uint8).reshape(key.height, key.width)


def _orient(
    cells: NDArray[np.uint8], reflection: bool, rotation_ccw: int,
) -> NDArray[np.uint8]:
    return np.rot90(cells[:, ::-1] if reflection else cells, rotation_ccw // 90)


def replay_transform(
    source: Component, transform: VerifiedTransform,
) -> tuple[tuple[int, int], NDArray[np.bool_], NDArray[np.uint8]]:
    """Replay as a target origin, local occupancy mask and row-major occupied pixels."""
    orientation = transform.orientation
    if orientation.rotation_ccw not in (0, 90, 180, 270):
        raise ValueError("Expected a rotation of 0, 90, 180 or 270 degrees")
    cells = _orient(_raster(shape_signature(source, colour_aware=True)),
                    orientation.reflect_lr, orientation.rotation_ccw)
    mask = cells != _EMPTY_COLOUR_CELL
    mapping = dict(orientation.colour_map)
    if not mapping.keys() >= set(source.colours):
        raise ValueError("The colour map must cover the source object's colours")
    lookup = np.arange(10, dtype=np.uint8)
    for old, new in orientation.colour_map:
        lookup[old] = new
    top, left, _, _ = source.bbox
    dr, dc = transform.offset
    return (top + dr, left + dc), mask, lookup[cells[mask]]


def _index(scene: Scene) -> dict[ShapeSignature, dict[ShapeSignature, list[int]]]:
    groups = defaultdict(lambda: defaultdict(list))
    canonical = {}
    for index, component in enumerate(scene.objects):
        mask = shape_signature(component)
        if mask not in canonical:
            canonical[mask] = shape_signature(component, orientation=_ORIENTATION_POLICY)
        colour = shape_signature(component, colour_aware=True)
        groups[canonical[mask]][colour].append(index)
    return groups


def _orientation_options(
    source: ShapeSignature, targets: dict[ShapeSignature, list[int]],
    before_compare: Callable[[], None] | None = None,
) -> Iterator[tuple[list[int], tuple[OrientedColourMap, ...]]]:
    raster = _raster(source)
    views = []
    for reflect in (False, True):
        for degrees in (0, 90, 180, 270):
            view = _orient(raster, reflect, degrees)
            mask = view != _EMPTY_COLOUR_CELL
            views.append((reflect, degrees, mask, view[mask]))
    for key, indices in targets.items():
        if before_compare is not None:
            before_compare()
        target = _raster(key)
        target_mask = target != _EMPTY_COLOUR_CELL
        target_pixels = target[target_mask]
        options = []
        for reflect, degrees, mask, pixels in views:
            if not np.array_equal(mask, target_mask):
                continue
            pairs = np.unique(10 * pixels + target_pixels)
            source_colours = pairs // 10
            if len(np.unique(source_colours)) == len(pairs):
                mapping = tuple(divmod(int(pair), 10) for pair in pairs)
                options.append(OrientedColourMap(reflect, degrees, mapping))
        yield indices, tuple(options)


def _label_objects(scene: Scene) -> NDArray[np.int32]:
    labels = np.zeros(scene.shape, dtype=np.int32)
    for index, component in enumerate(scene.objects, start=1):
        top, left, bottom, right = component.bbox
        labels[top:bottom, left:right][component.mask] = index
    return labels


def _shape_changes(
    before: Scene, after: Scene, input_counts: list[int], output_counts: list[int],
    conflicts: tuple[ColourConflict, ...],
) -> tuple[ShapeChange, ...]:
    if 0 not in input_counts or 0 not in output_counts:
        return ()
    height, width = map(min, zip(before.shape, after.shape, strict=True))
    a = _label_objects(before)[:height, :width]
    b = _label_objects(after)[:height, :width]
    occupied = (a != 0) & (b != 0)
    stride = len(after.objects) + 1
    overlaps, sizes = np.unique(a[occupied] * stride + b[occupied], return_counts=True)
    conflicts_by_input = defaultdict(list)
    for group in conflicts:
        targets = frozenset(group.outputs)
        for source in group.inputs:
            if input_counts[source] == 0:
                conflicts_by_input[source].append(targets)

    changes = []
    for label, intersection in zip(overlaps, sizes, strict=True):
        source, target = (index - 1 for index in divmod(int(label), stride))
        if input_counts[source] or output_counts[target]:
            continue
        if any(target in targets for targets in conflicts_by_input.get(source, ())):
            continue
        first, second = before.objects[source], after.objects[target]
        overlap = int(intersection)
        union = first.area + second.area - overlap
        if 2 * overlap >= union and not set(first.colours).isdisjoint(second.colours):
            changes.append(ShapeChange(source, target, overlap, union))
    return tuple(changes)


def iter_correspondence_groups(
    before: Scene, after: Scene, *, before_compare: Callable[[], None] | None = None,
) -> Iterator[VerifiedGroup | ColourConflict]:
    """Yield grouped exact comparisons before computing overlaps or spatial context.

    Call ``before_compare`` before each raster-pair comparison, including
    comparisons that produce a colour conflict. The caller can stop iteration
    early or raise from the callback to enforce its own work limit.
    """
    input_index, output_index = _index(before), _index(after)
    for shape, sources in input_index.items():
        targets = output_index.get(shape)
        if not targets:
            continue
        for colour, source_indices in sources.items():
            for target_indices, orientations in _orientation_options(colour, targets, before_compare):
                left, right = tuple(source_indices), tuple(target_indices)
                if orientations:
                    yield VerifiedGroup(left, right, orientations)
                else:
                    yield ColourConflict(left, right)


def correspond_objects(
    before: Scene, after: Scene, *,
    before_compare: Callable[[], None] | None = None,
    include_anchor_relationships: bool = True,
) -> Correspondence:
    """Describe compatible changes, optionally bounding comparisons and deferring spatial context."""
    input_counts = [0] * len(before.objects)
    output_counts = [0] * len(after.objects)
    verified = []
    conflicts = []
    for group in iter_correspondence_groups(before, after, before_compare=before_compare):
        if isinstance(group, ColourConflict):
            conflicts.append(group)
            continue
        verified.append(group)
        for source in group.inputs:
            input_counts[source] += len(group.outputs)
        for target in group.outputs:
            output_counts[target] += len(group.inputs)

    verified.sort(key=lambda group: (group.inputs[0], group.outputs[0]))
    conflicts.sort(key=lambda group: (group.inputs[0], group.outputs[0]))
    changes = _shape_changes(before, after, input_counts, output_counts, tuple(conflicts))
    possible_inputs = input_counts.copy()
    possible_outputs = output_counts.copy()
    for group in conflicts:
        for source in group.inputs:
            possible_inputs[source] += len(group.outputs)
        for target in group.outputs:
            possible_outputs[target] += len(group.inputs)
    for change in changes:
        possible_inputs[change.input_index] += 1
        possible_outputs[change.output_index] += 1

    anchors = tuple(
        (group.inputs[0], group.outputs[0])
        for group in verified
        if len(group.inputs) == len(group.outputs) == 1
        and input_counts[group.inputs[0]] == output_counts[group.outputs[0]] == 1
    )
    context = AnchorContext(
        anchors,
        tuple(iter_relationships(before, involving={source for source, _ in anchors}))
        if include_anchor_relationships else (),
        tuple(iter_relationships(after, involving={target for _, target in anchors}))
        if include_anchor_relationships else (),
    )
    return Correspondence(
        input_origins=tuple(obj.bbox[:2] for obj in before.objects),
        output_origins=tuple(obj.bbox[:2] for obj in after.objects),
        verified=tuple(verified), colour_conflicts=tuple(conflicts), possible_shape_changes=changes,
        possible_additions=tuple(i for i, count in enumerate(possible_outputs) if count == 0),
        possible_removals=tuple(i for i, count in enumerate(possible_inputs) if count == 0),
        possible_duplication_sources=tuple(i for i, count in enumerate(input_counts) if count > 1),
        ambiguous_inputs=tuple(i for i, count in enumerate(possible_inputs) if count > 1),
        ambiguous_outputs=tuple(i for i, count in enumerate(possible_outputs) if count > 1),
        anchor_context=context,
    )
