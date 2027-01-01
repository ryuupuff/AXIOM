"""Execute a prevalidated program against one ARC grid."""

from dataclasses import dataclass
from typing import Literal, TypeAlias, cast

import numpy as np

from axiom.data.models import Grid

from .objects import is_valid_scene, is_valid_selection
from .operations import OPERATION_REGISTRY
from .program import Program
from .values import OperationErrorCode, OperationNotApplicable, RuntimeValue, ValueType, is_arc_grid

IntermediateErrorCode: TypeAlias = Literal[
    "invalid_intermediate_grid", "invalid_intermediate_scene", "invalid_intermediate_selection",
]
ExecutionErrorCode: TypeAlias = (
    Literal["invalid_program", "invalid_input_grid"] | OperationErrorCode | IntermediateErrorCode
)
_INTERMEDIATE_ERRORS: dict[ValueType, IntermediateErrorCode] = {
    ValueType.GRID: "invalid_intermediate_grid",
    ValueType.SCENE: "invalid_intermediate_scene",
    ValueType.SELECTION: "invalid_intermediate_selection",
}


@dataclass(frozen=True, slots=True)
class ExecutionFailure:
    code: ExecutionErrorCode
    message: str
    step_index: int | None = None
    operation: str | None = None


def execute(program: Program, grid: Grid) -> Grid | ExecutionFailure:
    """Return a read-only uint8 grid or the first execution failure."""
    if type(program) is not Program:
        return ExecutionFailure("invalid_program", "execution requires a validated Program")
    if not is_arc_grid(grid):
        return ExecutionFailure("invalid_input_grid", "input must be a valid ARC grid")

    source = np.array(grid, dtype=np.uint8, copy=True)
    source.setflags(write=False)
    current: RuntimeValue = source
    for index, step in enumerate(program.steps):
        spec = OPERATION_REGISTRY[step.operation]
        try:
            output = spec.apply(current, **dict(step.parameters))
        except OperationNotApplicable as error:
            return ExecutionFailure(error.code, str(error), index, step.operation)
        if spec.output_type == ValueType.GRID and is_arc_grid(output):
            current = output.astype(np.uint8, copy=False)
            current.setflags(write=False)
        elif spec.output_type == ValueType.SCENE and is_valid_scene(output, current):
            current = output
        elif spec.output_type == ValueType.SELECTION and is_valid_selection(output, current):
            current = output
        else:
            return ExecutionFailure(
                _INTERMEDIATE_ERRORS[spec.output_type], f"operation produced an invalid {spec.output_type}",
                index, step.operation,
            )
    # Program preflight requires its final value to be a grid.
    return cast(Grid, current)
