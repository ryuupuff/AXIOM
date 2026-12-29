"""Synthetic solvers exercise the evaluator without using ARC answers."""

import json
import pickle
from pathlib import Path
from time import sleep

import numpy as np
import pytest

from axiom.data import SolverTask
from axiom.data.loader import _parse_labeled_task
from axiom.data.models import LabeledTask
from axiom.evaluation import Predictions, evaluate, evaluate_split, evaluator


def _record(*answers: int) -> LabeledTask:
    return _parse_labeled_task({
        "train": [{"input": [[0]], "output": [[1]]}],
        "test": [{"input": [[2]], "output": [[answer]]} for answer in answers],
    })


def _ranked(task: SolverTask, *, k: int) -> Predictions:
    return [[np.array([[i]], dtype=np.uint8) for i in range(k)] for _ in task.test_inputs]


@pytest.mark.parametrize(("k", "passed"), [(1, 0), (2, 1 / 3), (3, 2 / 3)])
def test_each_input_can_match_at_a_different_rank(k: int, passed: float) -> None:
    tasks = {"a": _record(0, 1), "b": _record(1, 2), "c": _record(0, 9)}
    report = evaluate(tasks, _ranked, k=k)
    assert report.k == k
    assert report.exact_match_accuracy == 2 / 6
    assert report.task_accuracy == 0
    assert report.pass_at_k == passed
    assert report.failure_rate == 0


@pytest.mark.parametrize(("color", "accuracy"), [(0, 1.0), (9, 0.0)])
def test_perfect_and_incorrect_submissions(color: int, accuracy: float) -> None:
    report = evaluate({"a": _record(color, color), "b": _record(color)}, _ranked)
    assert report.exact_match_accuracy == report.task_accuracy == report.pass_at_k == accuracy


def test_errors_abstention_and_invalid_submissions_do_not_stop_run() -> None:
    actions = iter([RuntimeError("private"), TimeoutError(), None, [], _ranked])

    def solver(task: SolverTask, *, k: int) -> Predictions | None:
        action = next(actions)
        if isinstance(action, Exception):
            raise action
        return action(task, k=k) if callable(action) else action

    report = evaluate({str(i): _record(0) for i in range(5)}, solver)
    assert [r.issue for r in report.results] == [
        "solver_error", "timeout", "abstained", "invalid_output", None,
    ]
    assert all(r.latency_ms >= 0 for r in report.results)
    assert report.task_accuracy == report.pass_at_k == report.exact_match_accuracy == 0.2
    assert report.failure_rate == 0.6
    assert "private" not in repr(report)


def _slow_first(task: SolverTask, *, k: int) -> Predictions:
    if len(task.test_inputs) == 1:
        sleep(10)
    return _ranked(task, k=k)


def test_timeout_stops_slow_worker_and_continues() -> None:
    report = evaluate({"a": _record(0), "b": _record(0, 0)}, _slow_first, timeout_s=0.5)
    slow, fast = report.results
    assert slow.issue == "timeout" and not slow.passed
    assert slow.latency_ms < 5000
    assert fast.issue is None and fast.solved
    assert report.task_accuracy == report.failure_rate == 0.5


def test_manifest_runner_keeps_labels_private_and_times_only_solver(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    files = {}
    for key, color in [("correct", 0), ("incorrect", 9)]:
        path = tmp_path / f"{key}.json"
        path.write_text(json.dumps({
            "train": [{"input": [[0]], "output": [[1]]}],
            "test": [{"input": [[2]], "output": [[color]]}],
        }), encoding="utf-8")
        files[key] = path

    def split_files(root: Path, split: str) -> dict[str, Path]:
        assert (root, split) == (tmp_path, "validation")
        return files

    seen = []
    events = []
    clock = iter((1.0, 1.25, 2.0, 2.5))

    def tick() -> float:
        events.append("clock")
        return next(clock)

    def solver(task: SolverTask, *, k: int) -> Predictions:
        events.append("solver")
        assert type(task) is SolverTask
        assert not hasattr(task, "expected_outputs")
        seen.append(pickle.dumps(task))
        return _ranked(task, k=k)

    monkeypatch.setattr(evaluator, "_split_files", split_files)
    monkeypatch.setattr(evaluator, "perf_counter", tick)
    report = evaluate_split(tmp_path, "validation", solver, k=3)
    assert events == ["clock", "solver", "clock"] * 2
    assert len(seen) == 2 and seen[0] == seen[1]
    assert [r.latency_ms for r in report.results] == [250, 500]
    assert [r.solved for r in report.results] == [True, False]
    assert "array(" not in repr(report)


@pytest.mark.parametrize("k", [0, -1, 1.5, True])
def test_bad_attempt_limit(k: object) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        evaluate({"a": _record(0)}, _ranked, k=k)


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan"), True])
def test_bad_timeout(timeout: float) -> None:
    with pytest.raises(ValueError, match="positive and finite"):
        evaluate({"a": _record(0)}, _ranked, timeout_s=timeout)


def test_invalid_evaluator_data_is_not_a_solver_failure(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="empty"):
        evaluate({}, _ranked)
    with pytest.raises(ValueError, match="one answer"):
        evaluate({"a": LabeledTask(_record(0).task, ())}, _ranked)
    with pytest.raises(ValueError, match="development.*validation"):
        evaluate_split(tmp_path, "evaluation", _ranked)
