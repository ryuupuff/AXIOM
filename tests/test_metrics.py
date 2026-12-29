"""Exact task scoring and aggregation on known outcomes."""

import numpy as np
import pytest

from axiom.evaluation.metrics import _score, _summarize
from axiom.evaluation.models import TaskResult

ROW = np.array([[1, 2]], dtype=np.uint8)
COLUMN = ROW.T


@pytest.mark.parametrize(
    ("guess", "correct"),
    [(ROW.copy(), True), (COLUMN, False), (np.array([[1, 3]]), False)],
)
def test_shape_and_every_cell_must_match(guess: np.ndarray, correct: bool) -> None:
    ranks, issue = _score([[guess]], (ROW,), 1)
    assert (ranks == (1,)) is correct
    assert issue is None


@pytest.mark.parametrize(
    "bad",
    [
        [[1, 2]], None, np.array([[True]]), ROW.astype(float), np.array([1, 2]),
        np.array([[1, -1]]), np.array([[10]]), np.zeros((31, 1), dtype=int),
        np.zeros((1, 0), dtype=int), np.array([[1, 2]], dtype=object),
    ],
)
def test_invalid_grid_consumes_attempt_without_coercion(bad: object) -> None:
    assert _score([[bad, ROW]], (ROW,), 2) == ((2,), "invalid_output")


@pytest.mark.parametrize("bad", [[], ROW, [ROW], [[ROW], [COLUMN]], [[ROW, ROW]]])
def test_malformed_or_over_budget_submission_is_rejected(bad: object) -> None:
    assert _score(bad, (ROW,), 1) == ((None,), "invalid_output")


def test_partial_abstention_and_first_match_only() -> None:
    ranks, issue = _score([[ROW, ROW], []], (ROW, COLUMN), 2)
    assert ranks == (1, None)
    assert issue == "abstained"


def test_grid_and_task_denominators_and_latency_percentiles() -> None:
    results = (
        TaskResult("first", 10, (1, 1)),
        TaskResult("second", 20, (2, 1)),
        TaskResult("third", 30, (None,), "timeout"),
        TaskResult("fourth", 40, (None,), "abstained"),
    )
    report = _summarize(results, 2)
    assert report.exact_match_accuracy == 3 / 6
    assert report.task_accuracy == 1 / 4
    assert report.pass_at_k == 2 / 4
    assert report.failure_rate == 1 / 4
    assert report.mean_latency_ms == report.median_latency_ms == 25
    assert report.p95_latency_ms == pytest.approx(38.5)
