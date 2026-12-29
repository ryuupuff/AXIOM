"""Run a solver once per task and score its finalized submission."""

import math
import multiprocessing as mp
from collections.abc import Mapping
from multiprocessing.connection import Connection
from pathlib import Path
from time import perf_counter

from axiom.data import SolverTask
from axiom.data.loader import _read_labeled_file
from axiom.data.models import LabeledTask
from axiom.data.splits import Split, _split_files

from .metrics import _score, _summarize
from .models import EvaluationReport, Issue, Predictions, Solver, TaskResult


def _invoke(
    solver: Solver, task: SolverTask, k: int
) -> tuple[Predictions | None, float, Issue | None]:
    start = perf_counter()
    try:
        guesses = solver(task, k=k)
    except TimeoutError:
        return None, perf_counter() - start, "timeout"
    except Exception:
        # Do not publish arbitrary solver exceptions in the report.
        return None, perf_counter() - start, "solver_error"
    return guesses, perf_counter() - start, None


def _worker(send: Connection, solver: Solver, task: SolverTask, k: int) -> None:
    with send:
        send.send(perf_counter())
        guesses, elapsed, issue = _invoke(solver, task, k)
        # Separate the solver deadline from the cost of serializing its output.
        send.send(elapsed)
        send.send((guesses, issue))


def _timed_invoke(
    solver: Solver, task: SolverTask, k: int, timeout_s: float
) -> tuple[Predictions | None, float, Issue | None]:
    """Spawn only when a hard timeout is requested. Never send labels to the worker."""
    ctx = mp.get_context("spawn")
    receive, send = ctx.Pipe(duplex=False)
    worker = ctx.Process(target=_worker, args=(send, solver, task, k))
    with receive, send:
        worker.start()
        send.close()
        start = perf_counter()
        try:
            # Start the inference clock after Windows has imported the worker.
            start = receive.recv()
            remaining = timeout_s - (perf_counter() - start)
            if not receive.poll(max(0, remaining)):
                return None, perf_counter() - start, "timeout"
            elapsed = receive.recv()
            if elapsed > timeout_s:
                return None, elapsed, "timeout"
            guesses, issue = receive.recv()
            return guesses, elapsed, issue
        except (EOFError, OSError):
            return None, perf_counter() - start, "solver_error"
        finally:
            if worker.is_alive():
                worker.terminate()
            worker.join()
            worker.close()


def evaluate(
    tasks: Mapping[str, LabeledTask],
    solver: Solver,
    *,
    k: int = 1,
    timeout_s: float | None = None,
) -> EvaluationReport:
    """Evaluate trusted local solvers on evaluator-owned tasks, including failures."""
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")
    if timeout_s is not None and (
        type(timeout_s) not in (int, float) or not math.isfinite(timeout_s) or timeout_s <= 0
    ):
        raise ValueError("timeout_s must be positive and finite")

    results = []
    for task_id, record in tasks.items():
        expected = record.expected_outputs
        if not expected or len(expected) != len(record.task.test_inputs):
            raise ValueError(f"{task_id} must have one answer per test input")

        if timeout_s is None:
            guesses, elapsed, issue = _invoke(solver, record.task, k)
        else:
            guesses, elapsed, issue = _timed_invoke(solver, record.task, k, timeout_s)

        if issue is None:
            result = _score(guesses, expected, k, task_id=task_id, latency_ms=elapsed * 1000)
        else:
            result = TaskResult(task_id, elapsed * 1000, (None,) * len(expected), issue)
        results.append(result)
    return _summarize(tuple(results), k)


def evaluate_split(
    dataset_root: Path,
    split: Split,
    solver: Solver,
    *,
    k: int = 1,
    timeout_s: float | None = None,
) -> EvaluationReport:
    """Evaluate a verified development or validation partition of ARC training."""
    files = _split_files(dataset_root, split)
    tasks = {task_id: _read_labeled_file(path) for task_id, path in files.items()}
    return evaluate(tasks, solver, k=k, timeout_s=timeout_s)
