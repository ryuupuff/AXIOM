"""Verify a supplied program on demonstrations and submit it to the evaluator."""

from collections.abc import Callable
from dataclasses import asdict, dataclass, field
import json
from time import perf_counter_ns
from typing import Literal, TypeAlias

import numpy as np

from axiom.data.models import Demonstration, Grid, SolverTask

from .execution import DispatchStats, ExecutionLimits, ExecutionRun, run_program
from .memo import TaskCache
from .program import Program, ProgramComplexity
from .tracing import ExecutionTrace, check_trace_events
from .values import ExecutionFailure, is_arc_grid

RejectionReason: TypeAlias = Literal[
    "invalid_program", "no_demonstrations", "invalid_demonstration",
    "execution_failure", "shape_mismatch", "cell_mismatch", "budget_exhausted",
]
DemonstrationStatus: TypeAlias = Literal["match"] | RejectionReason


@dataclass(frozen=True, slots=True)
class VerificationLimits:
    execution: ExecutionLimits = ExecutionLimits()
    max_total_steps: int | None = None

    def __post_init__(self) -> None:
        if type(self.execution) is not ExecutionLimits:
            raise TypeError("execution must be an ExecutionLimits value")
        cap = self.max_total_steps
        if cap is not None and (type(cap) is not int or cap < 0):
            raise ValueError("max_total_steps must be a nonnegative integer or None")


@dataclass(frozen=True, slots=True)
class DemonstrationResult:
    demonstration_index: int
    status: DemonstrationStatus
    attempted_steps: int = 0
    elapsed_ns: int | None = None
    expected_shape: tuple[int, int] | None = None
    actual_shape: tuple[int, int] | None = None
    mismatched_cells: int | None = None
    failure: ExecutionFailure | None = None
    trace: ExecutionTrace | None = None
    output: Grid | None = field(default=None, repr=False, compare=False)

    def to_dict(self, *, include_timing: bool) -> dict[str, object]:
        result: dict[str, object] = {
            "demonstration_index": self.demonstration_index,
            "status": self.status,
            "attempted_steps": self.attempted_steps,
            "expected_shape": self.expected_shape,
            "actual_shape": self.actual_shape,
            "mismatched_cells": self.mismatched_cells,
            "failure": asdict(self.failure) if self.failure is not None else None,
            "trace": self.trace.to_dict(include_timing=include_timing) if self.trace is not None else None,
        }
        if include_timing:
            result["elapsed_ns"] = self.elapsed_ns
        return result


@dataclass(frozen=True, slots=True)
class VerificationResult:
    rejection_reason: RejectionReason | None
    complexity: ProgramComplexity | None
    limits: VerificationLimits
    demonstrations: tuple[DemonstrationResult, ...]
    attempted_steps: int
    elapsed_ns: int

    @property
    def accepted(self) -> bool:
        return self.rejection_reason is None

    def to_json(self, *, include_timing: bool = True) -> bytes:
        record = {
            "schema_version": 1,
            "rejection_reason": self.rejection_reason,
            "complexity": asdict(self.complexity) if self.complexity is not None else None,
            "limits": asdict(self.limits),
            "demonstrations": [demo.to_dict(include_timing=include_timing) for demo in self.demonstrations],
            "attempted_steps": self.attempted_steps,
        }
        if include_timing:
            record["elapsed_ns"] = self.elapsed_ns
        return json.dumps(record, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _verify_demonstration(
    index: int, program: Program, demo: Demonstration, limits: ExecutionLimits, trace_events: int | None,
    retain_outputs: bool, cache: TaskCache | None, dispatch: DispatchStats | None,
) -> DemonstrationResult:
    if type(demo) is not Demonstration or not is_arc_grid(demo.output):
        return DemonstrationResult(index, "invalid_demonstration")

    start = perf_counter_ns()
    run = run_program(program, demo.input, limits=limits, trace_events=trace_events, cache=cache, dispatch=dispatch)
    outcome = run.outcome
    expected_shape = (demo.output.shape[0], demo.output.shape[1])
    if isinstance(outcome, ExecutionFailure):
        return DemonstrationResult(
            index, "execution_failure", run.attempted_steps, perf_counter_ns() - start,
            expected_shape=expected_shape, failure=outcome, trace=run.trace,
        )

    actual_shape = (outcome.shape[0], outcome.shape[1])
    status: DemonstrationStatus
    mismatched_cells = None
    if actual_shape != expected_shape:
        status = "shape_mismatch"
    elif np.array_equal(outcome, demo.output):
        status = "match"
        mismatched_cells = 0
    else:
        status = "cell_mismatch"
        mismatched_cells = int(np.count_nonzero(outcome != demo.output))
    return DemonstrationResult(
        index, status, run.attempted_steps, perf_counter_ns() - start,
        expected_shape, actual_shape, mismatched_cells, trace=run.trace,
        output=outcome if retain_outputs else None,
    )


def verify_program(
    program: Program, demonstrations: tuple[Demonstration, ...], *,
    limits: VerificationLimits = VerificationLimits(), trace_events: int | None = None,
    retain_outputs: bool = False, checkpoint: Callable[[], None] | None = None,
    cache: TaskCache | None = None, dispatch: DispatchStats | None = None,
) -> VerificationResult:
    """Check each demonstration and optionally retain validated execution outputs."""
    check_trace_events(trace_events)
    start = perf_counter_ns()
    if type(program) is not Program:
        return VerificationResult("invalid_program", None, limits, (), 0, perf_counter_ns() - start)
    complexity = program.complexity()
    if not demonstrations:
        return VerificationResult("no_demonstrations", complexity, limits, (), 0, perf_counter_ns() - start)

    results = []
    attempted = 0
    rejection = None
    for index, demo in enumerate(demonstrations):
        if checkpoint is not None:
            checkpoint()
        if (
            limits.max_total_steps is not None
            and complexity.steps <= limits.execution.max_steps
            and attempted + complexity.steps > limits.max_total_steps
        ):
            result = DemonstrationResult(index, "budget_exhausted")
        else:
            result = _verify_demonstration(
                index, program, demo, limits.execution, trace_events, retain_outputs, cache, dispatch,
            )
        attempted += result.attempted_steps
        results.append(result)
        if rejection is None and result.status != "match":
            rejection = result.status
    return VerificationResult(rejection, complexity, limits, tuple(results), attempted, perf_counter_ns() - start)


@dataclass(frozen=True, slots=True, eq=False)
class ProgramPrediction:
    verification: VerificationResult
    test_runs: tuple[ExecutionRun, ...]

    @property
    def predictions(self) -> tuple[tuple[Grid, ...], ...] | None:
        if not self.verification.accepted or not self.test_runs:
            return None
        candidates = []
        for run in self.test_runs:
            if isinstance(run.outcome, ExecutionFailure):
                return None
            candidates.append((run.outcome,))
        return tuple(candidates)


@dataclass(frozen=True, slots=True)
class FixedProgramSolver:
    """An evaluator-compatible solver that uses exactly one caller-supplied program."""

    program: Program
    limits: VerificationLimits = VerificationLimits()

    def predict(self, task: SolverTask, *, trace_events: int | None = None) -> ProgramPrediction:
        if type(task) is not SolverTask:
            raise TypeError("prediction requires a SolverTask")
        verification = verify_program(
            self.program, task.demonstrations, limits=self.limits, trace_events=trace_events,
        )
        runs = []
        if verification.accepted:
            for grid in task.test_inputs:
                run = run_program(self.program, grid, limits=self.limits.execution, trace_events=trace_events)
                runs.append(run)
                if isinstance(run.outcome, ExecutionFailure):
                    break
        return ProgramPrediction(verification, tuple(runs))

    def __call__(self, task: SolverTask, *, k: int) -> tuple[tuple[Grid, ...], ...] | None:
        if type(k) is not int or k < 1:
            raise ValueError("k must be a positive integer")
        return self.predict(task).predictions
