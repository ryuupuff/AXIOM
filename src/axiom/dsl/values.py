"""Runtime values and failure codes for the typed DSL."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Literal, TypeAlias, TypeGuard, Union

import numpy as np
from numpy.typing import NDArray

from axiom.data.models import Grid

if TYPE_CHECKING:
    from axiom.perception.models import Scene


class ValueType(StrEnum):
    GRID = "grid"
    SCENE = "scene"
    SELECTION = "selection"


@dataclass(frozen=True, slots=True, eq=False)
class Selection:
    scene: Scene
    indices: tuple[int, ...]


RuntimeValue: TypeAlias = Union[Grid, "Scene", Selection]
OperationErrorCode: TypeAlias = Literal[
    "operation_not_applicable", "empty_selection", "selection_tie", "object_collision", "canvas_boundary",
]
IntermediateErrorCode: TypeAlias = Literal[
    "invalid_intermediate_grid", "invalid_intermediate_scene", "invalid_intermediate_selection",
]
ExecutionErrorCode: TypeAlias = (
    Literal["invalid_program", "invalid_input_grid", "step_limit", "operation_error"]
    | OperationErrorCode | IntermediateErrorCode
)


@dataclass(frozen=True, slots=True)
class ExecutionFailure:
    code: ExecutionErrorCode
    message: str
    step_index: int | None = None
    operation: str | None = None


class OperationNotApplicable(ValueError):
    """A valid operation cannot be applied to the current value."""

    def __init__(self, message: str, *, code: OperationErrorCode = "operation_not_applicable") -> None:
        super().__init__(message)
        self.code = code


def is_arc_grid(value: object) -> TypeGuard[NDArray[np.integer]]:
    return (
        type(value) is np.ndarray
        and value.ndim == 2
        and all(1 <= size <= 30 for size in value.shape)
        and value.dtype.kind in "iu"
        and 0 <= value.min()
        and value.max() <= 9
    )
