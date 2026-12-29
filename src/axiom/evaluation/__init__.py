"""Exact-match evaluation for ARC solvers."""

from .evaluator import evaluate, evaluate_split
from .models import EvaluationReport, Predictions, Solver, TaskResult

__all__ = [
    "EvaluationReport", "Predictions", "Solver", "TaskResult", "evaluate", "evaluate_split",
]
