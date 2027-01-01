"""Bounded, demonstration-only inference for single DSL edits."""

from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, field
from functools import partial
import json
from typing import TypeAlias

import numpy as np

from axiom.data.models import Demonstration, Grid
from axiom.perception.background import detect_background
from axiom.perception.components import extract_scene
from axiom.perception.correspondence import ColourConflict, OrientedColourMap, iter_correspondence_groups
from axiom.perception.models import Component, Connectivity, Grouping, Scene
from axiom.perception.shapes import ShapeKind, classify_shape

from .execution import execute
from .memo import TaskCache
from .objects import Bounds, select_objects
from .operations import ColourMap
from .program import OperationCall, Program
from .values import OperationNotApplicable, is_arc_grid


@dataclass(frozen=True, slots=True)
class CandidateLimits:
    max_candidates: int = 64
    max_scene_settings: int = 4
    max_evidence_checks: int = 4096

    def __post_init__(self) -> None:
        for name in ("max_candidates", "max_scene_settings", "max_evidence_checks"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")


@dataclass(frozen=True, slots=True)
class SceneSettings:
    background: int
    connectivity: Connectivity
    grouping: Grouping

    def extraction(self) -> OperationCall:
        return OperationCall("extract_objects", **asdict(self))


@dataclass(frozen=True, slots=True)
class CandidateEvidence:
    demonstration_index: int
    observation: str
    segmentation: SceneSettings | None = None
    source_object: int | None = None
    target_object: int | None = None
    source_bounds: Bounds | None = None
    target_bounds: Bounds | None = None
    colour_map: ColourMap | None = None


@dataclass(frozen=True, slots=True)
class Candidate:
    program: Program
    evidence: tuple[CandidateEvidence, ...]

    @property
    def supported_demonstrations(self) -> tuple[int, ...]:
        return tuple(sorted({item.demonstration_index for item in self.evidence}))

    def to_dict(self) -> dict[str, object]:
        return {
            "program": json.loads(self.program.to_json()),
            "supported_demonstrations": self.supported_demonstrations,
            "evidence": [asdict(item) for item in self.evidence],
        }


@dataclass(frozen=True, slots=True)
class CandidateBatch:
    candidates: tuple[Candidate, ...]
    evidence_checks: int
    checks_by_kind: tuple[tuple[str, int], ...]
    scene_settings_examined: int
    unique_hypotheses: int
    truncation: tuple[str, ...]

    def to_json(self) -> bytes:
        record = {
            "schema_version": 1,
            "candidates": [candidate.to_dict() for candidate in self.candidates],
            "evidence_checks": self.evidence_checks,
            "checks_by_kind": dict(self.checks_by_kind),
            "scene_settings_examined": self.scene_settings_examined,
            "unique_hypotheses": self.unique_hypotheses,
            "truncation": self.truncation,
        }
        return json.dumps(record, sort_keys=True, separators=(",", ":")).encode("utf-8")


class _WorkLimit(Exception):
    """A deterministic evidence allowance was exhausted."""


@dataclass(slots=True)
class _Budget:
    limit: int
    checkpoint: Callable[[], None] | None = None
    used: int = 0
    truncated: bool = False
    counts: Counter[str] = field(default_factory=Counter)

    def check(self, kind: str, *, ceiling: int | None = None) -> None:
        if self.used >= (self.limit if ceiling is None else ceiling):
            self.truncated = True
            raise _WorkLimit
        if self.checkpoint is not None:
            self.checkpoint()
        self.used += 1
        self.counts[kind] += 1


_Charge: TypeAlias = Callable[[str], None]
_Proposal: TypeAlias = tuple[Program, tuple[CandidateEvidence, ...]]


def _extend_map(mapping: dict[int, int], before: Grid, after: Grid) -> ColourMap | None:
    observed = tuple(divmod(int(pair), 10) for pair in np.unique(10 * before + after))
    for source, target in observed:
        if mapping.setdefault(source, target) != target:
            return None
    return observed


def _crop_origins(source: Grid, target: Grid) -> Iterator[tuple[int, int]]:
    height, width = target.shape
    rows = source.shape[0] - height + 1
    columns = source.shape[1] - width + 1
    if rows <= 0 or columns <= 0:
        return
    colour_counts = np.bincount(source.ravel(), minlength=10)
    anchor_row, anchor_column = divmod(int(colour_counts[target].argmin()), width)
    region = source[anchor_row:anchor_row + rows, anchor_column:anchor_column + columns]
    for row, column in np.argwhere(region == target[anchor_row, anchor_column]):
        yield int(row), int(column)


def _grid_proposals(
    demos: tuple[Demonstration, ...], charge: _Charge, cache: TaskCache | None,
) -> Iterator[_Proposal]:
    orientations = (
        OperationCall("identity"), OperationCall("transpose"),
        *(OperationCall("rotate", quarter_turns=step) for step in (1, 2, 3)),
        *(OperationCall("reflect", axis=axis) for axis in ("left_right", "top_bottom")),
    )
    for operation in orientations:
        program = Program((operation,))
        evidence = []
        for index, demo in enumerate(demos):
            charge("grid_orientation")
            actual = execute(program, demo.input, cache=cache)
            if not isinstance(actual, np.ndarray) or not np.array_equal(actual, demo.output):
                break
            evidence.append(CandidateEvidence(index, "exact_grid_orientation"))
        else:
            yield program, tuple(evidence)

    if all(demo.input.shape == demo.output.shape for demo in demos):
        mapping = {}
        evidence = []
        for index, demo in enumerate(demos):
            charge("grid_colour_map")
            observed = _extend_map(mapping, demo.input, demo.output)
            if observed is None:
                break
            evidence.append(CandidateEvidence(index, "aligned_grid_colours", colour_map=observed))
        else:
            call = OperationCall("recolour", mapping=tuple(sorted(mapping.items())))
            yield Program((call,)), tuple(evidence)

    height, width = demos[0].output.shape
    if any(demo.output.shape != (height, width) for demo in demos):
        return
    for top, left in _crop_origins(demos[0].input, demos[0].output):
        bottom, right = top + height, left + width
        for demo in demos:
            charge("crop_window")
            if not np.array_equal(demo.input[top:bottom, left:right], demo.output):
                break
        else:
            call = OperationCall("crop", top=top, left=left, bottom=bottom, right=right)
            yield Program((call,)), tuple(
                CandidateEvidence(i, "exact_crop_window", source_bounds=(top, left, bottom, right))
                for i in range(len(demos))
            )


def _scene_settings(demos: tuple[Demonstration, ...]) -> tuple[SceneSettings, ...]:
    border: Counter[int] = Counter()
    whole: Counter[int] = Counter()
    for demo in demos:
        background = detect_background(demo.input)
        border.update(background.border)
        whole.update(background.whole_grid)
    colours = sorted(border.keys() | whole.keys(), key=lambda colour: (-border[colour], -whole[colour], colour))
    profiles: tuple[tuple[Connectivity, Grouping], ...] = (
        (4, "same_colour"), (8, "foreground"), (8, "same_colour"), (4, "foreground"),
    )
    return tuple(
        SceneSettings(colour, connectivity, grouping)
        for connectivity, grouping in profiles for colour in colours
    )


@dataclass(frozen=True, order=True, slots=True)
class _Edit:
    operation: str
    parameters: tuple[tuple[str, int | str], ...] = ()

    def call(self, mapping: ColourMap = ()) -> OperationCall:
        if self.operation == "recolour_objects":
            return OperationCall(self.operation, mapping=mapping)
        return OperationCall(self.operation, **dict(self.parameters))


_RECOLOUR = _Edit("recolour_objects")
_REMOVE = _Edit("remove_objects")


def _local_edit(orientation: OrientedColourMap) -> _Edit | None:
    unchanged_colours = all(old == new for old, new in orientation.colour_map)
    if not orientation.reflect_lr and orientation.rotation_ccw == 0:
        return None if unchanged_colours else _RECOLOUR
    if not unchanged_colours:
        return None
    if not orientation.reflect_lr:
        return _Edit("rotate_objects", (("quarter_turns", orientation.rotation_ccw // 90),))
    if orientation.rotation_ccw in (0, 180):
        axis = "left_right" if orientation.rotation_ccw == 0 else "top_bottom"
        return _Edit("reflect_objects", (("axis", axis),))
    return None


def _pixels_at(grid: Grid, component: Component) -> Grid:
    top, left, bottom, right = component.bbox
    return grid[top:bottom, left:right][component.mask]


_ObjectEvidence: TypeAlias = dict[_Edit, dict[int, set[CandidateEvidence]]]


def _observe_objects(
    index: int, settings: SceneSettings, before: Scene, after: Scene, charge: _Charge, evidence: _ObjectEvidence,
) -> None:
    def record(edit: _Edit, source: int, target: int | None, observation: str) -> None:
        by_source = evidence.setdefault(edit, {})
        by_source.setdefault(source, set()).add(CandidateEvidence(
            index, observation, settings, source, target, before.objects[source].bbox,
            after.objects[target].bbox if target is not None else None,
        ))

    charge("object_cell_changes")
    retained = []
    for source, component in enumerate(before.objects):
        pixels = _pixels_at(after.raw_grid, component)
        retained.append(np.array_equal(pixels, component.pixels))
        if np.all(pixels == settings.background):
            charge("object_removal")
            record(_REMOVE, source, None, "source_mask_cleared_to_background")
            record(_RECOLOUR, source, None, "source_mask_recoloured_to_background")

    changed = {
        target for target, component in enumerate(after.objects)
        if not np.array_equal(_pixels_at(before.raw_grid, component), component.pixels)
    }
    if not changed:
        return

    groups = iter_correspondence_groups(before, after, before_compare=partial(charge, "object_raster_pair"))
    for group in groups:
        if isinstance(group, ColourConflict):
            continue
        targets = tuple(target for target in group.outputs if target in changed)
        if not targets:
            continue
        local_edits = tuple(sorted({edit for item in group.orientations if (edit := _local_edit(item)) is not None}))
        can_move = any(
            not item.reflect_lr and item.rotation_ccw == 0 and all(old == new for old, new in item.colour_map)
            for item in group.orientations
        )
        if not (local_edits or can_move):
            continue
        same_origin: dict[tuple[int, int], list[int]] = defaultdict(list)
        for target in targets:
            same_origin[after.objects[target].bbox[:2]].append(target)
        for source in group.inputs:
            origin = before.objects[source].bbox[:2]
            for target in same_origin.get(origin, ()):
                if local_edits:
                    charge("object_pair")
                for edit in local_edits:
                    record(edit, source, target, "grouped_orientation_or_colour_map")
            if can_move:
                for target in targets:
                    out_top, out_left = after.objects[target].bbox[:2]
                    offset = out_top - origin[0], out_left - origin[1]
                    charge("object_pair")
                    if offset != (0, 0):
                        edit = "duplicate_objects" if retained[source] else "translate_objects"
                        observation = (
                            "retained_source_and_offset_copy" if retained[source] else "matching_raster_offset"
                        )
                        record(_Edit(edit, (("rows", offset[0]), ("columns", offset[1]))), source, target, observation)


@dataclass(slots=True)
class _SceneEvidence:
    before: Scene
    after: Scene
    cache: TaskCache | None = None
    edits: _ObjectEvidence = field(default_factory=dict)
    shapes: dict[int, ShapeKind] = field(default_factory=dict)
    selections: dict[OperationCall, tuple[int, ...]] = field(default_factory=dict)

    def shape(self, index: int, charge: _Charge) -> ShapeKind:
        if index not in self.shapes:
            charge("selector_shape")
            classify = self.cache.shape_kind if self.cache is not None else classify_shape
            self.shapes[index] = classify(self.before.objects[index])
        return self.shapes[index]

    def select(self, call: OperationCall, charge: _Charge) -> tuple[int, ...]:
        if call not in self.selections:
            charge("selector_check")
            try:
                self.selections[call] = select_objects(self.before, **dict(call.parameters)).indices
            except OperationNotApplicable:
                self.selections[call] = ()
        return self.selections[call]


def _selectors(
    scene: _SceneEvidence, sources: dict[int, set[CandidateEvidence]], charge: _Charge,
) -> Iterator[OperationCall]:
    objects = [scene.before.objects[index] for index in sorted(sources)]
    yield OperationCall("select_objects")
    for colour in sorted({colour for component in objects for colour in component.colours}):
        yield OperationCall("select_objects", colour=colour)

    sizes = sorted({component.area for component in objects})
    for size in sizes:
        yield OperationCall("select_objects", min_area=size, max_area=size)
    if len(sizes) > 1:
        yield OperationCall("select_objects", min_area=sizes[0], max_area=sizes[-1])
    for rank in ("largest", "smallest", "topmost", "bottommost", "leftmost", "rightmost"):
        yield OperationCall("select_objects", rank=rank)
        yield OperationCall("select_objects", rank=rank, ties="first")

    enclosure: Bounds = (
        min(component.bbox[0] for component in objects), min(component.bbox[1] for component in objects),
        max(component.bbox[2] for component in objects), max(component.bbox[3] for component in objects),
    )
    for bounds in sorted({enclosure, *(component.bbox for component in objects)}):
        yield OperationCall("select_objects", within=bounds)
    for kind in sorted({scene.shape(index, charge) for index in sorted(sources)}):
        yield OperationCall("select_objects", shape=kind)


def _bind_edit(
    edit: _Edit, selector: OperationCall, scenes: list[_SceneEvidence], charge: _Charge,
) -> tuple[OperationCall, tuple[CandidateEvidence, ...]] | None:
    evidence = set()
    mapping: dict[int, int] = {}
    for scene in scenes:
        indices = scene.select(selector, charge)
        if not indices:
            return None
        observed = scene.edits.get(edit, {})
        for index in indices:
            charge("selector_binding")
            evidence.update(observed.get(index, ()))
            if edit == _RECOLOUR:
                component = scene.before.objects[index]
                if _extend_map(mapping, component.pixels, _pixels_at(scene.after.raw_grid, component)) is None:
                    return None
    if not evidence:
        return None
    return edit.call(tuple(sorted(mapping.items()))), tuple(evidence)


def _object_proposals(scenes: list[_SceneEvidence], settings: SceneSettings, charge: _Charge) -> Iterator[_Proposal]:
    counts: Counter[_Edit] = Counter(edit for scene in scenes for edit in scene.edits)
    source_counts: Counter[_Edit] = Counter()
    for scene in scenes:
        source_counts.update({edit: len(sources) for edit, sources in scene.edits.items()})
    extract = settings.extraction()
    for edit in sorted(counts, key=lambda key: (-counts[key], -source_counts[key], key)):
        selectors: Counter[OperationCall] = Counter()
        for scene in scenes:
            sources = scene.edits.get(edit)
            if sources:
                for selector in _selectors(scene, sources, charge):
                    charge("selector_proposal")
                    selectors[selector] += 1

        for selector in sorted(selectors, key=lambda call: -selectors[call]):
            bound = _bind_edit(edit, selector, scenes, charge)
            if bound is not None:
                call, evidence = bound
                yield Program((extract, selector, call)), evidence


def _evidence_order(record: CandidateEvidence) -> tuple[int, str, int, int]:
    return (
        record.demonstration_index, record.observation,
        -1 if record.source_object is None else record.source_object,
        -1 if record.target_object is None else record.target_object,
    )


def _validate_demonstrations(demos: tuple[Demonstration, ...]) -> tuple[Demonstration, ...]:
    if type(demos) is not tuple or any(type(demo) is not Demonstration for demo in demos):
        raise TypeError("candidate generation requires a tuple of Demonstration values")
    if any(not is_arc_grid(demo.input) or not is_arc_grid(demo.output) for demo in demos):
        raise ValueError("candidate generation requires valid ARC demonstration grids")
    return tuple(
        Demonstration(demo.input.astype(np.uint8, copy=False), demo.output.astype(np.uint8, copy=False))
        for demo in demos
    )


def generate_candidates(
    demonstrations: tuple[Demonstration, ...], *, limits: CandidateLimits = CandidateLimits(),
    checkpoint: Callable[[], None] | None = None,
    cache: TaskCache | None = None,
) -> CandidateBatch:
    """Propose single edits, optionally checking a deadline between evidence checks."""
    demos = _validate_demonstrations(demonstrations)
    if not demos or limits.max_candidates == 0:
        return CandidateBatch((), 0, (), 0, 0, ("candidate_limit",) if demos else ())

    budget = _Budget(limits.max_evidence_checks, checkpoint)
    proposals: dict[bytes, tuple[Program, set[CandidateEvidence]]] = {}

    def add(items: Iterator[_Proposal]) -> None:
        for program, evidence in items:
            entry = proposals.setdefault(program.to_json(), (program, set()))
            entry[1].update(evidence)

    try:
        add(_grid_proposals(demos, budget.check, cache))
    except _WorkLimit:
        pass

    settings = _scene_settings(demos) if all(demo.input.shape == demo.output.shape for demo in demos) else ()
    selected_settings = settings[:limits.max_scene_settings]
    extract = cache.scene if cache is not None else extract_scene
    examined = 0
    for order, setting in enumerate(selected_settings):
        remaining = (budget.limit - budget.used) // (len(selected_settings) - order)
        if remaining == 0:
            budget.truncated = True
            break
        ceiling = budget.used + remaining
        scenes = []
        for index, demo in enumerate(demos):
            # Keep evidence work from one dense scene from consuming the selector allowance.
            observation_share = (ceiling - budget.used) // (2 * (len(demos) - index))
            observe = partial(budget.check, ceiling=budget.used + observation_share)
            try:
                observe("scene_pair")
            except _WorkLimit:
                break
            if index == 0:
                examined += 1
            scene = _SceneEvidence(
                extract(demo.input, **asdict(setting)), extract(demo.output, **asdict(setting)), cache,
            )
            scenes.append(scene)
            try:
                _observe_objects(index, setting, scene.before, scene.after, observe, scene.edits)
            except _WorkLimit:
                pass
        if len(scenes) == len(demos):
            try:
                add(_object_proposals(scenes, setting, partial(budget.check, ceiling=ceiling)))
            except _WorkLimit:
                pass

    ranked = [
        (key, Candidate(program, tuple(sorted(evidence, key=_evidence_order))))
        for key, (program, evidence) in proposals.items()
    ]
    ranked.sort(key=lambda item: (-len(item[1].supported_demonstrations), len(item[1].program.steps), item[0]))
    truncation = tuple(reason for reason, reached in (
        ("candidate_limit", len(ranked) > limits.max_candidates),
        ("scene_limit", len(selected_settings) < len(settings)),
        ("evidence_limit", budget.truncated),
    ) if reached)
    return CandidateBatch(
        tuple(candidate for _, candidate in ranked[:limits.max_candidates]), budget.used,
        tuple(sorted(budget.counts.items())), examined, len(ranked), truncation,
    )
