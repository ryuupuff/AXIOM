"""Common solver contract and answer-free evaluation results."""

from dataclasses import dataclass
from typing import Literal, Protocol, TypeAlias

from axiom.data import Grid, SolverTask

RankedGrids: TypeAlias = list[Grid] | tuple[Grid, ...]
Predictions: TypeAlias = list[RankedGrids] | tuple[RankedGrids, ...]
Issue: TypeAlias = Literal["invalid_output", "timeout", "solver_error", "abstained"]


class Solver(Protocol):
    def __call__(self, task: SolverTask, *, k: int) -> Predictions | None:
        """Submit up to k ranked grids per test input, or None to abstain."""
        ...


@dataclass(frozen=True, slots=True)
class TaskResult:
    task_id: str
    latency_ms: float
    # One-based first exact match per input. None means no match within budget.
    first_matches: tuple[int | None, ...]
    issue: Issue | None = None
    valid_candidates: tuple[int, ...] = ()
    abstained: bool = False

    @property
    def covered(self) -> bool:
        return bool(self.valid_candidates) and all(self.valid_candidates)

    @property
    def solved(self) -> bool:
        return all(rank == 1 for rank in self.first_matches)

    @property
    def passed(self) -> bool:
        return all(rank is not None for rank in self.first_matches)


@dataclass(frozen=True, slots=True)
class EvaluationReport:
    k: int
    results: tuple[TaskResult, ...]
    exact_match_accuracy: float
    task_accuracy: float
    pass_at_k: float
    failure_rate: float
    mean_latency_ms: float
    median_latency_ms: float
    p95_latency_ms: float
