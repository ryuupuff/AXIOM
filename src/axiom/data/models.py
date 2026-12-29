"""Separate solver inputs from the labeled records used during ingestion."""

from dataclasses import dataclass, field
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

Grid: TypeAlias = NDArray[np.uint8]


@dataclass(frozen=True, slots=True, eq=False)
class Demonstration:
    input: Grid
    output: Grid


@dataclass(frozen=True, slots=True, eq=False)
class SolverTask:
    demonstrations: tuple[Demonstration, ...]
    test_inputs: tuple[Grid, ...]


@dataclass(frozen=True, slots=True, eq=False)
class LabeledTask:
    """Evaluator-side record. Only the nested task may reach a solver."""

    task: SolverTask
    expected_outputs: tuple[Grid, ...] = field(repr=False)
