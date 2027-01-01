"""Execute a prevalidated program against one ARC grid."""

from dataclasses import dataclass
from typing import Literal, TypeGuard

import numpy as np
from numpy.typing import NDArray

from axiom.data.models import Grid

from .operations import OPERATION_REGISTRY, OperationNotApplicable
from .program import Program

ExecutionErrorCode = Literal[
    "invalid_program", "invalid_input_grid", "operation_not_applicable", "invalid_intermediate_grid",
]


@dataclass(frozen=True, slots=True)
class ExecutionFailure:
    code: ExecutionErrorCode
    message: str
    step_index: int | None = None
    operation: str | None = None


def _is_arc_grid(value: object) -> TypeGuard[NDArray[np.integer]]:
    return (
        type(value) is np.ndarray
        and value.ndim == 2
        and all(1 <= size <= 30 for size in value.shape)
        and value.dtype.kind in "iu"
        and value.min() >= 0
        and value.max() <= 9
    )


def execute(program: Program, grid: Grid) -> Grid | ExecutionFailure:
    """Return a read-only uint8 grid or the first execution failure."""
    if type(program) is not Program:
        return ExecutionFailure("invalid_program", "execution requires a validated Program")
    if not _is_arc_grid(grid):
        return ExecutionFailure("invalid_input_grid", "input must be a valid ARC grid")

    current = np.array(grid, dtype=np.uint8, copy=True)
    current.setflags(write=False)
    for index, step in enumerate(program.steps):
        spec = OPERATION_REGISTRY[step.operation]
        try:
            output = spec.apply(current, **dict(step.parameters))
        except OperationNotApplicable as error:
            return ExecutionFailure("operation_not_applicable", str(error), index, step.operation)
        if not _is_arc_grid(output):
            return ExecutionFailure(
                "invalid_intermediate_grid", "operation produced an invalid ARC grid",
                index, step.operation,
            )
        current = output.astype(np.uint8, copy=False)
        current.setflags(write=False)
    return current
