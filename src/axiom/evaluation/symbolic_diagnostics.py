"""Bounded development diagnostics using only solver-visible grids."""

from collections import Counter
from dataclasses import asdict, replace
import json
from pathlib import Path

from axiom.data.models import Demonstration, SolverTask
from axiom.data.splits import load_split
from axiom.dsl.candidates import CandidateLimits, generate_candidates
from axiom.dsl.execution import execute, run_program
from axiom.dsl.operations import OPERATION_REGISTRY
from axiom.dsl.program import Program
from axiom.dsl.search import _GEOMETRY, BeamSearchSolver, SearchPrediction
from axiom.dsl.values import ExecutionFailure, ValueType
from axiom.dsl.verification import verify_program

from .reporting import Record
from .symbolic_benchmark import SCHEMA_VERSION, Budget, solver_for


def first_missing_extension(
    witness: Program, demos: tuple[Demonstration, ...], limits: CandidateLimits,
) -> Record | None:
    """Check one verified decomposition against the original expansion policy."""
    if not verify_program(witness, demos).accepted:
        raise ValueError("candidate diagnostics require a demonstration-verified witness")
    residual = demos
    start = 0
    for end, step in enumerate(witness.steps, 1):
        if OPERATION_REGISTRY[step.operation].output_type is not ValueType.GRID:
            continue
        block = Program(witness.steps[start:end])
        if block not in _GEOMETRY:
            batch = generate_candidates(residual, limits=limits)
            if all(candidate.program != block for candidate in batch.candidates):
                return {
                    "step_offset": start, "extension": json.loads(block.to_json()),
                    "inferred_candidates": len(batch.candidates), "truncation": batch.truncation,
                }
        updated = []
        for demo in residual:
            output = execute(block, demo.input)
            if isinstance(output, ExecutionFailure):
                raise ValueError("verified witness failed during block replay")
            updated.append(Demonstration(output, demo.output))
        residual = tuple(updated)
        start = end
    return None


def _probe(task: SolverTask, solver: BeamSearchSolver) -> Record:
    limits = solver.limits
    inference = limits.candidate_limits
    expanded = replace(inference, max_candidates=48, max_evidence_checks=2048)
    candidate_search = BeamSearchSolver(replace(limits, candidate_limits=expanded)).predict(task)
    for solution in candidate_search.search.verified:
        gap = first_missing_extension(solution.program, task.demonstrations, inference)
        if gap is not None:
            return {
                "finding": "candidate_generation_limitation", "candidate_limits": asdict(expanded),
                "witness": json.loads(solution.program.to_json()), "first_missing_extension": gap,
                "scope": "one verified decomposition is absent under the original expansion policy",
            }

    wider = replace(
        limits, beam_width=24, max_depth=4, max_evaluations=512,
    )
    search = BeamSearchSolver(wider).predict(task).search
    return {
        "finding": "recovered_with_search_budget" if search.verified else "unresolved_under_probes",
        "scope": "demonstration verification only",
        "candidate_probe": {"limits": asdict(expanded), "stats": asdict(candidate_search.search.stats),
                            "verified": len(candidate_search.search.verified)},
        "search_probe": {"limits": asdict(wider), "stats": asdict(search.stats),
                         "witness": json.loads(search.verified[0].program.to_json()) if search.verified else None},
    }


def representative_trace(task: SolverTask, prediction: SearchPrediction) -> Record:
    search = prediction.search.trace
    if search is None:
        raise ValueError("diagnostics require a search trace")
    candidates = [event for event in search.events if event.score is not None and event.key is not None]
    if prediction.submitted:
        program = prediction.submitted[0].program
    elif prediction.search.verified:
        program = prediction.search.verified[0].program
    elif candidates:
        best = min(candidates, key=lambda event: (-event.score, event.key))
        program = Program.from_json(best.key)
    else:
        program = Program(())
    verification = verify_program(program, task.demonstrations, trace_events=64)
    test_replay = []
    for grid in task.test_inputs:
        run = run_program(program, grid, trace_events=64)
        if run.trace is None:
            raise ValueError("missing test execution trace")
        test_replay.append(json.loads(run.trace.to_json()))
    return {"program": json.loads(program.to_json()), "search": json.loads(search.to_json()),
            "demonstration_verification": json.loads(verification.to_json()), "test_execution": test_replay}


def development_diagnostics(dataset: Path, schedule: Record, budget: Budget, case: Record) -> Record:
    if case["split"] != "development" or case["mode"] != "off" or case["k"] != 3:
        raise ValueError("diagnostics require the unoptimized k=3 development case")
    solver = solver_for(budget, schedule, "off", None)
    counts: Counter[str] = Counter()
    examples = []
    tasks = load_split(dataset, "development")
    for row in sorted(case["rows"], key=lambda item: item["task_id"]):
        outcome = row["outcome"]
        category = outcome["category"]
        if counts[category] >= schedule["examples_per_category"]:
            continue
        counts[category] += 1
        task_id = row["task_id"]
        task = tasks[task_id]
        prediction = solver.predict(task, k=case["k"], trace_events=schedule["trace_events"])
        example = {"task_id": task_id, "outcome": outcome, **representative_trace(task, prediction)}
        if category in ("search_exhaustion", "unresolved"):
            example["probe"] = _probe(task, solver)
        examples.append(example)
    return {"schema_version": SCHEMA_VERSION, "split": "development", "budget": budget.name,
            "k": case["k"], "counts": case["outcomes"], "examples": examples}
