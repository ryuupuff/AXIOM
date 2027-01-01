"""Optional beam guidance and pruning rules with explicit work limits."""

from collections import Counter
from collections.abc import Callable, Hashable, Iterable, Iterator
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import TypeVar

import numpy as np

from axiom.data.models import Demonstration, Grid
from axiom.perception.background import detect_background
from axiom.perception.components import extract_scene
from axiom.perception.correspondence import VerifiedGroup, iter_correspondence_groups
from axiom.perception.models import Component
from axiom.perception.shapes import ShapeSignature, shape_signature

from .candidates import SceneSettings
from .memo import TaskCache, grid_key
from .program import MAX_PROGRAM_STEPS, OperationCall, Program

_Item = TypeVar("_Item", bound=Hashable)


@dataclass(frozen=True, slots=True)
class SearchOptions:
    guidance: bool = False
    caching: bool = False
    sound_pruning: bool = False
    heuristic_pruning: bool = False
    cache_entries: int = 512
    cache_bytes: int = 8 * 1024 * 1024
    shortlist: int = 12
    scene_pairs: int = 24
    shape_checks: int = 128
    spatial_pairs: int = 32
    raster_pairs: int = 64
    anchors: int = 6
    state_quota: int = 1

    def __post_init__(self) -> None:
        for field in ("guidance", "caching", "sound_pruning", "heuristic_pruning"):
            if type(getattr(self, field)) is not bool:
                raise ValueError(f"{field} must be a boolean")
        for field in (
            "cache_entries", "cache_bytes", "shortlist", "scene_pairs",
            "shape_checks", "spatial_pairs", "raster_pairs", "anchors", "state_quota",
        ):
            value = getattr(self, field)
            if type(value) is not int or value < 0 or (field == "state_quota" and value == 0):
                raise ValueError(f"invalid {field} limit")


def sound_key(program: Program) -> tuple[OperationCall, ...]:
    """Normalize only compositions of total grid operations with known inverses."""
    normalized: list[OperationCall] = []
    for step in program.steps:
        if step.operation == "identity":
            continue
        previous = normalized[-1] if normalized else None
        if previous is not None and previous.operation == step.operation == "rotate":
            turns = (int(previous.parameters[0][1]) + int(step.parameters[0][1])) % 4
            normalized.pop()
            if turns:
                normalized.append(OperationCall("rotate", quarter_turns=turns))
        elif previous == step and step.operation in ("reflect", "transpose"):
            normalized.pop()
        else:
            normalized.append(step)
    return tuple(normalized)


def invalid_grid_extension(extension: Program, outputs: tuple[Grid, ...]) -> bool:
    """Check only grid preconditions that make an extension fail on a demonstration."""
    step = extension.steps[0]
    if step.operation == "crop":
        params = dict(step.parameters)
        bottom = int(params["bottom"])
        right = int(params["right"])
        return any(bottom > grid.shape[0] or right > grid.shape[1] for grid in outputs)
    if step.operation == "recolour":
        mapping = dict(step.parameters)["mapping"]
        sources = {source for source, _ in mapping}
        return any(not sources.issuperset(np.unique(grid)) for grid in outputs)
    return False


def state_context(program: Program, depth: int, max_depth: int) -> Hashable:
    settings = tuple(step for step in program.steps if step.operation in ("extract_objects", "select_objects"))
    return max_depth - depth, MAX_PROGRAM_STEPS - len(program.steps), settings


def state_bucket(program: Program, depth: int, max_depth: int, outputs: tuple[Grid, ...]) -> Hashable:
    """Group demo-equivalent states for an explicitly heuristic quota."""
    return state_context(program, depth, max_depth), tuple(grid_key(grid) for grid in outputs)


@dataclass(slots=True)
class GuidanceStats:
    cheap_scores: int = 0
    refined: int = 0
    scene_pairs: int = 0
    shape_checks: int = 0
    spatial_pairs: int = 0
    raster_pairs: int = 0


class _RasterLimit(Exception):
    pass


def _agreement(first: Iterable[_Item], second: Iterable[_Item]) -> Fraction:
    left, right = Counter(first), Counter(second)
    return Fraction(sum((left & right).values()), max(left.total(), right.total(), 1))


def _relative(first: Component, second: Component) -> tuple[int, int]:
    return second.bbox[0] - first.bbox[0], second.bbox[1] - first.bbox[1]


class PerceptionGuide:
    """Deterministic, bounded ranking bonuses for a cutoff shortlist."""

    def __init__(self, demos: tuple[Demonstration, ...], options: SearchOptions, cache: TaskCache | None) -> None:
        self.demos = demos
        self.options = options
        self.cache = cache
        self.stats = GuidanceStats()
        self.target_histograms = tuple(
            np.bincount(demo.output.astype(np.uint8, copy=False).ravel(), minlength=10) for demo in demos
        )

    def cheap(self, outputs: tuple[Grid, ...]) -> Fraction:
        self.stats.cheap_scores += 1
        total = Fraction(0)
        for grid, target in zip(outputs, self.target_histograms, strict=True):
            histogram = np.bincount(grid.ravel(), minlength=10)
            target_area = int(target.sum())
            size = max(grid.size, target_area)
            overlap = int(np.minimum(histogram, target).sum())
            total += Fraction(overlap, 16 * size) + Fraction(min(grid.size, target_area), 32 * size)
        return total / len(outputs)

    def _settings(self, program: Program, target: Grid) -> SceneSettings:
        for step in reversed(program.steps):
            if step.operation == "extract_objects":
                return SceneSettings(**dict(step.parameters))
        return SceneSettings(detect_background(target).border[0], 4, "same_colour")

    def refine(
        self, program: Program, outputs: tuple[Grid, ...], checkpoint: Callable[[], None],
    ) -> tuple[tuple[str, Fraction], ...]:
        if self.options.anchors == 0 or self.options.scene_pairs == 0:
            return ()
        areas = shapes = spatial = correspondence = Fraction(0)
        evaluated = 0
        for grid, demo in zip(outputs, self.demos, strict=True):
            if self.stats.scene_pairs >= self.options.scene_pairs:
                break
            checkpoint()
            self.stats.scene_pairs += 1
            evaluated += 1
            target_grid = demo.output.astype(np.uint8, copy=False)
            settings = self._settings(program, target_grid)
            extract = extract_scene if self.cache is None else self.cache.scene
            params = {
                "background": settings.background, "connectivity": settings.connectivity, "grouping": settings.grouping,
            }
            actual = extract(grid, **params)
            target = extract(target_grid, **params)
            areas += _agreement((obj.area for obj in actual.objects), (obj.area for obj in target.objects))
            anchors = self.options.anchors
            left = tuple(sorted(actual.objects, key=lambda component: -component.area)[:anchors])
            right = tuple(sorted(target.objects, key=lambda component: -component.area)[:anchors])
            if not left or not right:
                continue
            shapes += self._shape_agreement(left, right, checkpoint)
            spatial += self._spatial_agreement(left, right, checkpoint)
            if self.stats.raster_pairs < self.options.raster_pairs:
                seen = set()

                def charge_raster() -> None:
                    if self.stats.raster_pairs >= self.options.raster_pairs:
                        raise _RasterLimit
                    checkpoint()
                    self.stats.raster_pairs += 1

                groups = iter_correspondence_groups(
                    replace(actual, objects=left), replace(target, objects=right), before_compare=charge_raster,
                )
                try:
                    for group in groups:
                        if isinstance(group, VerifiedGroup):
                            seen.update(group.inputs)
                except _RasterLimit:
                    pass  # Incomplete evidence does not receive a correspondence bonus.
                else:
                    correspondence += Fraction(len(seen), max(len(left), len(right)))
        if not evaluated:
            return ()
        self.stats.refined += 1
        return (
            ("area", areas / (32 * len(outputs))),
            ("shape", shapes / (24 * len(outputs))),
            ("spatial", spatial / (48 * len(outputs))),
            ("correspondence", correspondence / (24 * len(outputs))),
        )

    def _shape_agreement(
        self, left: tuple[Component, ...], right: tuple[Component, ...], checkpoint: Callable[[], None],
    ) -> Fraction:
        cost = len(left) + len(right)
        if self.stats.shape_checks + cost > self.options.shape_checks:
            return Fraction(0)
        signature = shape_signature if self.cache is None else self.cache.shape_signature

        def signatures(objects: tuple[Component, ...]) -> Iterator[ShapeSignature]:
            for component in objects:
                checkpoint()
                self.stats.shape_checks += 1
                yield signature(component)

        return _agreement(signatures(left), signatures(right))

    def _spatial_agreement(
        self, left: tuple[Component, ...], right: tuple[Component, ...], checkpoint: Callable[[], None],
    ) -> Fraction:
        pairs = min(len(left), len(right)) - 1
        if pairs <= 0 or self.stats.spatial_pairs + pairs > self.options.spatial_pairs:
            return Fraction(0)
        equal = 0
        for index in range(pairs):
            checkpoint()
            self.stats.spatial_pairs += 1
            equal += _relative(left[index], left[index + 1]) == _relative(right[index], right[index + 1])
        return Fraction(equal, max(len(left), len(right)) - 1)
