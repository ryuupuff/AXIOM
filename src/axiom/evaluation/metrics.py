"""Scoring after submission. No solver calls or feedback here."""

import numpy as np

from axiom.data import Grid

from .models import EvaluationReport, Issue, TaskResult


def _valid_grid(value: object) -> bool:
    # Do not coerce booleans, floats or arbitrary objects during comparison.
    return (
        type(value) is np.ndarray
        and value.ndim == 2
        and all(1 <= size <= 30 for size in value.shape)
        and value.dtype.kind in "iu"
        and value.min() >= 0
        and value.max() <= 9
    )


def _score(
    predictions: object, expected: tuple[Grid, ...], k: int
) -> tuple[tuple[int | None, ...], Issue | None]:
    """Require one list or tuple of candidates per input, in original order."""
    missed = (None,) * len(expected)
    if predictions is None:
        return missed, "abstained"
    if type(predictions) not in (tuple, list) or len(predictions) != len(expected):
        return missed, "invalid_output"

    matches: list[int | None] = []
    issue: Issue | None = None
    for guesses, answer in zip(predictions, expected, strict=True):
        if type(guesses) not in (tuple, list) or len(guesses) > k:
            return missed, "invalid_output"
        if not guesses and issue is None:
            issue = "abstained"
        first = None
        for rank, grid in enumerate(guesses, 1):
            if not _valid_grid(grid):
                issue = "invalid_output"
            elif first is None and np.array_equal(grid, answer):
                first = rank
        matches.append(first)
    return tuple(matches), issue


def _summarize(results: tuple[TaskResult, ...], k: int) -> EvaluationReport:
    if not results:
        raise ValueError("Cannot evaluate an empty set of tasks")
    ranks = [rank for result in results for rank in result.first_matches]
    latencies = [result.latency_ms for result in results]
    failures = sum(r.issue in ("solver_error", "timeout", "invalid_output") for r in results)
    return EvaluationReport(
        k=k,
        results=results,
        exact_match_accuracy=ranks.count(1) / len(ranks),
        task_accuracy=sum(r.solved for r in results) / len(results),
        pass_at_k=sum(r.passed for r in results) / len(results),
        failure_rate=failures / len(results),
        mean_latency_ms=float(np.mean(latencies)),
        median_latency_ms=float(np.median(latencies)),
        p95_latency_ms=float(np.percentile(latencies, 95)),
    )
