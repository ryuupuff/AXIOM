"""Synthetic tasks for the fixed, demonstration-only baselines."""

from functools import partial

import numpy as np
import pytest

from axiom.baselines import FAMILIES, solve
from axiom.data import Demonstration, SolverTask
from axiom.data.models import LabeledTask
from axiom.data.validation import validate_grid
from axiom.evaluation import evaluate

RECT = validate_grid([[1, 2, 3], [4, 5, 6]])
CELL = validate_grid([[0]])
SYMMETRIC = Demonstration(CELL, CELL)


@pytest.mark.parametrize(
    ("family", "output"),
    [
        ("identity", [[1, 2, 3], [4, 5, 6]]),
        ("rotation", [[3, 6], [2, 5], [1, 4]]),
        ("rotation", [[6, 5, 4], [3, 2, 1]]),
        ("rotation", [[4, 1], [5, 2], [6, 3]]),
        ("reflection", [[3, 2, 1], [6, 5, 4]]),
        ("reflection", [[4, 5, 6], [1, 2, 3]]),
        ("transpose", [[1, 4], [2, 5], [3, 6]]),
    ],
)
def test_rectangular_geometry(family: str, output: list[list[int]]) -> None:
    demo = Demonstration(RECT, validate_grid(output))
    task = SolverTask((demo,), (RECT,))
    ((guess,),) = solve(task, family=family, k=3)
    np.testing.assert_array_equal(guess, output)
    assert not RECT.flags.writeable


def test_ambiguous_demos_preserve_fixed_priority() -> None:
    task = SolverTask((SYMMETRIC,), (RECT,))
    (guesses,) = solve(task, k=8)
    expected = (
        RECT, np.rot90(RECT), np.rot90(RECT, 2), np.rot90(RECT, 3),
        np.fliplr(RECT), np.flipud(RECT), RECT.T,
    )
    for guess, grid in zip(guesses, expected, strict=True):
        np.testing.assert_array_equal(guess, grid)


@pytest.mark.parametrize("family", FAMILIES)
def test_must_fit_every_demo(family: str) -> None:
    conflicting = Demonstration(CELL, validate_grid([[1]]))
    assert solve(SolverTask((SYMMETRIC, conflicting), (RECT,)), family=family) == ((),)


def test_global_mapping_allows_many_to_one_and_abstains_per_unknown_input() -> None:
    demos = (
        Demonstration(validate_grid([[1, 2]]), validate_grid([[4, 4]])),
        Demonstration(validate_grid([[3]]), validate_grid([[1]])),
    )
    known = validate_grid([[3, 1, 2]])
    unknown = validate_grid([[1, 0]])
    task = SolverTask(demos, (unknown, known))
    empty, (guess,) = solve(task, family="colour_mapping")
    assert empty == ()
    np.testing.assert_array_equal(guess, [[1, 4, 4]])
    assert solve(task, family="combined")[0] == ()


@pytest.mark.parametrize(
    "target", [[[3, 4]], [[3], [3]]],
)
def test_mapping_rejects_conflicting_colours_or_shape_changes(target: list[list[int]]) -> None:
    demo = Demonstration(validate_grid([[1, 1]]), validate_grid(target))
    task = SolverTask((demo,), (validate_grid([[1]]),))
    assert solve(task, family="colour_mapping") == ((),)


def test_unknown_colour_does_not_disqualify_geometry() -> None:
    task = SolverTask((SYMMETRIC,), (RECT,))
    assert solve(task, family="colour_mapping") == ((),)
    np.testing.assert_array_equal(solve(task)[0][0], RECT)


def test_colour_mapping_follows_matching_geometry() -> None:
    demo = Demonstration(validate_grid([[1, 2]]), validate_grid([[2, 1]]))
    task = SolverTask((demo,), (validate_grid([[1, 1, 2, 1]]),))
    ((rotated, recoloured),) = solve(task, k=3)
    np.testing.assert_array_equal(rotated, [[1, 2, 1, 1]])
    np.testing.assert_array_equal(recoloured, [[2, 2, 1, 2]])


@pytest.mark.parametrize("k", [1, 2, 3])
def test_budget_is_independent_and_duplicates_do_not_consume_slots(k: int) -> None:
    symmetric = validate_grid([[1, 2, 3], [3, 2, 1]])
    task = SolverTask((SYMMETRIC,), (CELL, symmetric, RECT))
    first, second, third = solve(task, k=k)
    assert (len(first), len(second), len(third)) == (1, k, k)
    if k == 3:
        # A half turn duplicates the input. The next distinct candidate is a flip.
        np.testing.assert_array_equal(second[2], np.fliplr(symmetric))
    repeated = solve(task, k=k)
    for original, again in zip((first, second, third), repeated, strict=True):
        for a, b in zip(original, again, strict=True):
            np.testing.assert_array_equal(a, b)


def test_pass_at_k_requires_each_input_to_match_within_its_budget() -> None:
    task = SolverTask((SYMMETRIC,), (RECT, RECT))
    records = {"pair": LabeledTask(task, (np.rot90(RECT), np.rot90(RECT, 2)))}
    reports = [evaluate(records, solve, k=k) for k in (1, 2, 3)]
    assert [report.pass_at_k for report in reports] == [0, 0, 1]
    assert reports[2].results[0].first_matches == (2, 3)
    assert all(report.task_accuracy == 0 and report.failure_rate == 0 for report in reports)


def test_abstention_keeps_unanswered_input_in_denominator() -> None:
    task = SolverTask((SYMMETRIC,), (CELL, RECT))
    records = {"partial": LabeledTask(task, (CELL, RECT))}
    report = evaluate(records, partial(solve, family="colour_mapping"), k=3)
    assert report.exact_match_accuracy == 0.5
    assert report.task_accuracy == report.pass_at_k == 0
    assert report.results[0].issue == "abstained"


def test_reject_unknown_family_or_bad_budget() -> None:
    task = SolverTask((SYMMETRIC,), (RECT,))
    with pytest.raises(ValueError, match="family"):
        solve(task, family="unsupported")
    with pytest.raises(ValueError, match="positive integer"):
        solve(task, k=0)
