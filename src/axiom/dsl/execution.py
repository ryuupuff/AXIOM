"""Execute a prevalidated program against one ARC grid."""

from dataclasses import dataclass, field
from collections.abc import Hashable
import json
from time import perf_counter_ns
from typing import cast

import numpy as np

from axiom.data.models import Grid
from axiom.data.validation import validate_grid

from .memo import TaskCache, grid_key, scene_key
from .objects import is_valid_scene, is_valid_selection
from .operations import OPERATION_REGISTRY
from .program import MAX_PROGRAM_STEPS, OperationCall, Program
from .tracing import TRACE_SCHEMA_VERSION, ExecutionTrace, GridSnapshot, StepTrace, check_trace_events, snapshot
from .values import (
    ExecutionFailure,
    IntermediateErrorCode,
    OperationNotApplicable,
    RuntimeValue,
    ValueType,
    is_arc_grid,
)

_INTERMEDIATE_ERRORS: dict[ValueType, IntermediateErrorCode] = {
    ValueType.GRID: "invalid_intermediate_grid",
    ValueType.SCENE: "invalid_intermediate_scene",
    ValueType.SELECTION: "invalid_intermediate_selection",
}
_MAX_REPLAY_BYTES = 256 * 1024


@dataclass(frozen=True, slots=True)
class ExecutionLimits:
    max_steps: int = MAX_PROGRAM_STEPS

    def __post_init__(self) -> None:
        if type(self.max_steps) is not int or not 0 <= self.max_steps <= MAX_PROGRAM_STEPS:
            raise ValueError(f"max_steps must be an integer from 0 to {MAX_PROGRAM_STEPS}")


@dataclass(frozen=True, slots=True, eq=False)
class ExecutionRun:
    outcome: Grid | ExecutionFailure
    attempted_steps: int
    trace: ExecutionTrace | None = None


@dataclass(slots=True)
class DispatchStats:
    programs: int = 0
    operations: int = 0


@dataclass(slots=True)
class _TraceCapture:
    limit: int
    input_grid: GridSnapshot | None = None
    events: list[StepTrace] = field(default_factory=list)


def _apply_step(current: RuntimeValue, step: OperationCall, index: int) -> RuntimeValue | ExecutionFailure:
    spec = OPERATION_REGISTRY[step.operation]
    try:
        output = spec.apply(current, **dict(step.parameters))
    except OperationNotApplicable as error:
        return ExecutionFailure(error.code, str(error), index, step.operation)
    except Exception:
        return ExecutionFailure("operation_error", "operation raised an unexpected error", index, step.operation)

    if spec.output_type == ValueType.GRID and is_arc_grid(output):
        grid = output.astype(np.uint8, copy=False)
        grid.setflags(write=False)
        return grid
    if spec.output_type == ValueType.SCENE and is_valid_scene(output, current):
        return output
    if spec.output_type == ValueType.SELECTION and is_valid_selection(output, current):
        return output
    return ExecutionFailure(
        _INTERMEDIATE_ERRORS[spec.output_type], f"operation produced an invalid {spec.output_type}",
        index, step.operation,
    )


def _memo_address(current: RuntimeValue, step: OperationCall) -> tuple[str, Hashable] | None:
    if not isinstance(current, np.ndarray):
        return None
    if step.operation == "extract_objects":
        return "scene", scene_key(current, **dict(step.parameters))
    if OPERATION_REGISTRY[step.operation].output_type == ValueType.GRID:
        return "operation", (grid_key(current), step)
    return None


def _interpret(
    program: Program, grid: Grid, limits: ExecutionLimits, capture: _TraceCapture | None,
    cache: TaskCache | None, dispatch: DispatchStats | None,
) -> tuple[Grid | ExecutionFailure, int]:
    if type(program) is not Program:
        return ExecutionFailure("invalid_program", "execution requires a validated Program"), 0
    if not is_arc_grid(grid):
        return ExecutionFailure("invalid_input_grid", "input must be a valid ARC grid"), 0

    if capture is not None:
        capture.input_grid = snapshot(grid)
    if len(program.steps) > limits.max_steps:
        return ExecutionFailure(
            "step_limit", "program exceeds the configured step limit",
            limits.max_steps, program.steps[limits.max_steps].operation,
        ), 0

    source = np.array(grid, dtype=np.uint8, copy=True)
    source.setflags(write=False)
    current: RuntimeValue = source
    # Step traces require every intermediate. Search traces do not request these snapshots.
    if capture is not None:
        cache = None
    start_index = 0
    prefix_origin = (grid_key(source), limits.max_steps) if cache is not None else None
    if cache is not None:
        for end in range(len(program.steps), 1, -1):
            if OPERATION_REGISTRY[program.steps[end - 1].operation].output_type != ValueType.GRID:
                continue
            cached_prefix = cache.get("prefix", (prefix_origin, program.steps[:end]))
            if is_arc_grid(cached_prefix):
                current = cast(Grid, cached_prefix)
                start_index = end
                break
    dispatched = False
    for index in range(start_index, len(program.steps)):
        step = program.steps[index]
        start = perf_counter_ns() if capture is not None and index < capture.limit else None
        address = _memo_address(current, step) if cache is not None else None
        cached = cache.get(*address) if cache is not None and address is not None else None
        if cached is not None and address is not None and address[0] == "scene" and not is_valid_scene(cached, current):
            cached = None
        if cached is None:
            if dispatch is not None:
                dispatch.operations += 1
                if not dispatched:
                    dispatch.programs += 1
                    dispatched = True
            output = _apply_step(current, step, index)
            if cache is not None and address is not None and not isinstance(output, ExecutionFailure):
                cache.put(*address, output)
        else:
            output = cast(RuntimeValue, cached)
        if capture is not None and start is not None:
            elapsed = perf_counter_ns() - start
            output_type = OPERATION_REGISTRY[step.operation].output_type
            capture.events.append(StepTrace.record(index, step, output_type, elapsed, output))
        if isinstance(output, ExecutionFailure):
            return output, index + 1
        current = output
        if cache is not None and index > 0 and isinstance(current, np.ndarray):
            cache.put("prefix", (prefix_origin, program.steps[:index + 1]), current)

    # Program preflight requires its final value to be a grid.
    return cast(Grid, current), len(program.steps)


def execute(
    program: Program, grid: Grid, *, limits: ExecutionLimits = ExecutionLimits(), cache: TaskCache | None = None,
) -> Grid | ExecutionFailure:
    """Return a read-only uint8 grid or the first execution failure."""
    return _interpret(program, grid, limits, None, cache, None)[0]


def run_program(
    program: Program, grid: Grid, *, limits: ExecutionLimits = ExecutionLimits(), trace_events: int | None = None,
    cache: TaskCache | None = None, dispatch: DispatchStats | None = None,
) -> ExecutionRun:
    """Count dispatches and optionally retain a bounded prefix of step events."""
    if trace_events is None:
        outcome, attempted = _interpret(program, grid, limits, None, cache, dispatch)
        return ExecutionRun(outcome, attempted)
    check_trace_events(trace_events)
    capture = _TraceCapture(trace_events)
    start = perf_counter_ns()
    outcome, attempted = _interpret(program, grid, limits, capture, cache, dispatch)
    output_grid = snapshot(outcome) if isinstance(outcome, np.ndarray) else None
    trace = ExecutionTrace(
        program=program if type(program) is Program else None,
        input_grid=capture.input_grid,
        max_steps=limits.max_steps,
        event_limit=capture.limit,
        events=tuple(capture.events),
        attempted_steps=attempted,
        output_grid=output_grid,
        failure=outcome if isinstance(outcome, ExecutionFailure) else None,
        elapsed_ns=perf_counter_ns() - start,
    )
    return ExecutionRun(outcome, attempted, trace)


def replay_trace(payload: str | bytes) -> ExecutionTrace:
    """Rerun the recorded input, program, and limits, measuring fresh timings."""
    if type(payload) not in (str, bytes) or len(payload) > _MAX_REPLAY_BYTES:
        raise ValueError("trace must be UTF-8 JSON within the replay size limit")
    try:
        encoded = payload.encode("utf-8") if isinstance(payload, str) else payload
        if len(encoded) > _MAX_REPLAY_BYTES:
            raise ValueError("trace exceeds the replay size limit")
        record = json.loads(encoded.decode("utf-8"))
    except (ValueError, RecursionError) as error:
        raise ValueError("invalid trace JSON") from error

    required = {"schema_version", "program", "input_grid", "max_steps", "event_limit"}
    if not isinstance(record, dict) or not required <= record.keys():
        raise ValueError("trace is missing replay inputs")
    if type(record["schema_version"]) is not int or record["schema_version"] != TRACE_SCHEMA_VERSION:
        raise ValueError("unsupported trace schema version")
    program = Program.from_json(json.dumps(record["program"]))
    grid = validate_grid(record["input_grid"], "trace.input_grid")
    limits = ExecutionLimits(max_steps=record["max_steps"])
    trace_events = record["event_limit"]
    if trace_events is None:
        raise ValueError("trace requires an event limit")
    trace = run_program(program, grid, limits=limits, trace_events=trace_events).trace
    assert trace is not None
    return trace
