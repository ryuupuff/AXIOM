"""Single-step ARC baselines, in the priority fixed in docs/BASELINES.md."""

from collections.abc import Callable

import numpy as np

from .data import Demonstration, Grid, SolverTask
from .evaluation import Predictions

_Rule = Callable[[Grid], Grid | None]
_GEOMETRY: dict[str, tuple[_Rule, ...]] = {
    "identity": (np.copy,),
    "rotation": (np.rot90, lambda g: np.rot90(g, 2), lambda g: np.rot90(g, 3)),
    "reflection": (np.fliplr, np.flipud),
    "transpose": (np.transpose,),
}
FAMILIES = (*_GEOMETRY, "colour_mapping", "combined")


def _colour_rule(demos: tuple[Demonstration, ...]) -> _Rule | None:
    unmapped = 10  # Outside the ARC palette, including background colour 0.
    lookup = np.full(10, unmapped, dtype=np.uint8)
    for demo in demos:
        if demo.input.shape != demo.output.shape:
            return None
        lookup[demo.input] = demo.output

    # Recheck every position after all assignments, including repeated colours.
    # A conflict within or across demonstrations cannot satisfy this check.
    if any(not np.array_equal(lookup[d.input], d.output) for d in demos):
        return None

    def recolour(grid: Grid) -> Grid | None:
        mapped = lookup[grid]
        return None if np.any(mapped == unmapped) else mapped

    return recolour


def _compatible_rules(demos: tuple[Demonstration, ...], family: str) -> list[_Rule]:
    if not demos:
        return []
    rules = []
    for name, transforms in _GEOMETRY.items():
        if family in (name, "combined"):
            for transform in transforms:
                if all(np.array_equal(transform(d.input), d.output) for d in demos):
                    rules.append(transform)
    if family in ("colour_mapping", "combined"):
        recolour = _colour_rule(demos)
        if recolour is not None:
            rules.append(recolour)
    return rules


def _predict(grid: Grid, rules: list[_Rule], k: int) -> tuple[Grid, ...]:
    guesses: list[Grid] = []
    for rule in rules:
        candidate = rule(grid)
        if candidate is None or any(np.array_equal(candidate, g) for g in guesses):
            continue
        guesses.append(candidate)
        if len(guesses) == k:
            break
    return tuple(guesses)


def solve(task: SolverTask, *, k: int = 1, family: str = "combined") -> Predictions:
    """Fit on demonstrations once, then rank distinct guesses per test input."""
    if family not in FAMILIES:
        raise ValueError(f"Unknown baseline family: {family}")
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")
    rules = _compatible_rules(task.demonstrations, family)
    return tuple(_predict(grid, rules, k) for grid in task.test_inputs)
