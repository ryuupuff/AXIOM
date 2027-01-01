"""Composable deterministic programs and demonstration verification for ARC."""

from .execution import ExecutionLimits, ExecutionRun, execute, replay_trace, run_program
from .operations import OPERATION_REGISTRY
from .program import OperationCall, Program, ProgramComplexity, ProgramError
from .tracing import ExecutionTrace
from .values import ExecutionFailure, ValueType
from .verification import FixedProgramSolver, VerificationLimits, VerificationResult, verify_program

__all__ = [
    "OPERATION_REGISTRY",
    "ExecutionFailure",
    "ExecutionLimits",
    "ExecutionRun",
    "ExecutionTrace",
    "FixedProgramSolver",
    "OperationCall",
    "Program",
    "ProgramComplexity",
    "ProgramError",
    "ValueType",
    "VerificationLimits",
    "VerificationResult",
    "execute",
    "replay_trace",
    "run_program",
    "verify_program",
]
