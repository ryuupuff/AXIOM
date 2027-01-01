"""Serializable snapshots of validated interpreter states."""

from dataclasses import asdict, dataclass
import json
from typing import TypeAlias

import numpy as np

from axiom.data.models import Grid

from .program import MAX_PROGRAM_STEPS, OperationCall, Program
from .values import ExecutionFailure, RuntimeValue, Selection, ValueType

TRACE_SCHEMA_VERSION = 1
GridSnapshot: TypeAlias = tuple[tuple[int, ...], ...]


def snapshot(grid: Grid) -> GridSnapshot:
    return tuple(map(tuple, grid.tolist()))


def check_trace_events(limit: int | None) -> None:
    if limit is not None and (type(limit) is not int or not 0 <= limit <= MAX_PROGRAM_STEPS):
        raise ValueError(f"trace_events must be an integer from 0 to {MAX_PROGRAM_STEPS}")


@dataclass(frozen=True, slots=True)
class StepTrace:
    step_index: int
    call: OperationCall
    output_type: ValueType
    elapsed_ns: int
    grid: GridSnapshot | None = None
    object_count: int | None = None
    selected_indices: tuple[int, ...] | None = None
    failure: ExecutionFailure | None = None

    @classmethod
    def record(
        cls, index: int, call: OperationCall, output_type: ValueType, elapsed_ns: int,
        value: RuntimeValue | ExecutionFailure,
    ) -> "StepTrace":
        fields = (index, call, output_type, elapsed_ns)
        if isinstance(value, ExecutionFailure):
            return cls(*fields, failure=value)
        if isinstance(value, np.ndarray):
            return cls(*fields, grid=snapshot(value))
        if isinstance(value, Selection):
            return cls(*fields, selected_indices=value.indices)
        return cls(*fields, object_count=len(value.objects))

    def to_dict(self, *, include_timing: bool) -> dict[str, object]:
        result: dict[str, object] = {
            "step_index": self.step_index,
            "operation": self.call.operation,
            "parameters": dict(self.call.parameters),
            "output_type": self.output_type.value,
            "grid": self.grid,
            "object_count": self.object_count,
            "selected_indices": self.selected_indices,
            "failure": asdict(self.failure) if self.failure is not None else None,
        }
        if include_timing:
            result["elapsed_ns"] = self.elapsed_ns
        return result


@dataclass(frozen=True, slots=True)
class ExecutionTrace:
    program: Program | None
    input_grid: GridSnapshot | None
    max_steps: int
    event_limit: int
    events: tuple[StepTrace, ...]
    attempted_steps: int
    output_grid: GridSnapshot | None
    failure: ExecutionFailure | None
    elapsed_ns: int

    @property
    def truncated(self) -> bool:
        return len(self.events) < self.attempted_steps

    def to_dict(self, *, include_timing: bool = True) -> dict[str, object]:
        result: dict[str, object] = {
            "schema_version": TRACE_SCHEMA_VERSION,
            "program": json.loads(self.program.to_json()) if self.program is not None else None,
            "input_grid": self.input_grid,
            "max_steps": self.max_steps,
            "event_limit": self.event_limit,
            "events": [event.to_dict(include_timing=include_timing) for event in self.events],
            "attempted_steps": self.attempted_steps,
            "truncated": self.truncated,
            "output_grid": self.output_grid,
            "failure": asdict(self.failure) if self.failure is not None else None,
        }
        if include_timing:
            result["elapsed_ns"] = self.elapsed_ns
        return result

    def to_json(self, *, include_timing: bool = True) -> bytes:
        record = self.to_dict(include_timing=include_timing)
        return json.dumps(record, sort_keys=True, separators=(",", ":")).encode("utf-8")
