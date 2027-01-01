"""Measure candidate coverage and latency on synthetic and pinned development tasks."""

import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns
from uuid import uuid4

import cv2
import numpy as np

from axiom.data.models import Demonstration, Grid, SolverTask
from axiom.dsl import ExecutionFailure, OperationCall, Program, execute, verify_program
from axiom.dsl.candidates import CandidateLimits, generate_candidates
from axiom.evaluation import evaluate_split
from axiom.evaluation.reporting import Record, configuration, summarize


def _assess(
    demos: tuple[Demonstration, ...], limits: CandidateLimits,
) -> tuple[Record, tuple[Program, ...], Program | None]:
    start = perf_counter_ns()
    batch = generate_candidates(demos, limits=limits)
    generation_ns = perf_counter_ns() - start
    start = perf_counter_ns()
    verdicts = tuple(verify_program(candidate.program, demos) for candidate in batch.candidates)
    verification_ns = perf_counter_ns() - start

    programs = tuple(candidate.program for candidate in batch.candidates)
    accepted = [program for program, result in zip(programs, verdicts, strict=True) if result.accepted]
    row = {
        "generated": len(batch.candidates), "verified": len(accepted),
        "unique_hypotheses": batch.unique_hypotheses, "scene_settings": batch.scene_settings_examined,
        "evidence_checks": batch.evidence_checks, "checks_by_kind": dict(batch.checks_by_kind),
        "truncation": batch.truncation, "candidate_sha256": hashlib.sha256(batch.to_json()).hexdigest(),
        "generation_ns": generation_ns, "verification_ns": verification_ns,
        "rejections": dict(Counter(verdict.rejection_reason for verdict in verdicts if not verdict.accepted)),
        "generated_families": dict(Counter(program.steps[-1].operation for program in programs)),
        "verified_families": dict(Counter(program.steps[-1].operation for program in accepted)),
    }
    return row, programs, accepted[0] if accepted else None


def _synthetic_fixtures() -> tuple[tuple[str, tuple[Demonstration, ...], Program | None], ...]:
    crop = Demonstration(
        np.array([[3, 0, 4], [1, 2, 5], [8, 7, 6]], dtype=np.uint8), np.array([[1, 2]], dtype=np.uint8),
    )
    grid = np.zeros((8, 8), dtype=np.uint8)
    grid[1:3, 1:3] = [[1, 0], [1, 1]]
    grid[6, 6] = 3
    moved = np.zeros_like(grid)
    moved[2:4, 2:4] = [[1, 0], [1, 1]]
    moved[6, 6] = 3
    translate = Demonstration(grid, moved)
    dense = np.zeros((30, 30), dtype=np.uint8)
    dense[::2, ::2] = 1
    shifted = np.zeros_like(dense)
    shifted[::2, 1::2] = 1
    object_program = Program((
        OperationCall("extract_objects", background=0, connectivity=4, grouping="same_colour"),
        OperationCall("select_objects", colour=1), OperationCall("translate_objects", rows=1, columns=1),
    ))
    return (
        ("crop", (crop,), Program((OperationCall("crop", top=1, left=0, bottom=2, right=2),))),
        ("object_translation", (translate,), object_program),
        ("dense", (Demonstration(dense, shifted),), None),
    )


def _synthetic(limits: CandidateLimits) -> Record:
    rows = []
    for name, demos, expected in _synthetic_fixtures():
        row, programs, _ = _assess(demos, limits)
        expected_present = expected in programs if expected is not None else None
        rows.append({"case": name, "expected_present": expected_present, **row})
    coverage = {
        "expected_cases": sum(row["expected_present"] is not None for row in rows),
        "expected_present": sum(row["expected_present"] is True for row in rows),
    }
    return {"coverage": coverage, "cases": rows}


def _latency(rows: list[Record], key: str) -> Record:
    median, p95 = np.percentile([row[key] for row in rows], [50, 95], method="linear") / 1000
    return {"median_us": float(median), "p95_us": float(p95)}


def _development(dataset: Path, limits: CandidateLimits) -> Record:
    rows = []

    def solve(task: SolverTask, *, k: int) -> tuple[tuple[Grid, ...], ...] | None:
        row, _, first = _assess(task.demonstrations, limits)
        rows.append(row)
        if first is None:
            return None
        predictions = []
        for grid in task.test_inputs:
            outcome = execute(first, grid)
            if isinstance(outcome, ExecutionFailure):
                row["prediction_failure"] = outcome.code
                return None
            predictions.append((outcome,))
        return tuple(predictions)

    evaluation = evaluate_split(dataset, "development", solve, k=1)
    if len(rows) != 320 or len(evaluation.results) != 320:
        raise ValueError("expected one candidate profile per task in the 320-task development split")
    for row, result in zip(rows, evaluation.results, strict=True):
        row["task_id"] = result.task_id

    score = summarize("development", "single_edit_candidates", evaluation, resources={})
    nonempty = [row for row in rows if row["generated"] > 0]
    return {
        "tasks": len(rows),
        "tasks_with_candidates": len(nonempty),
        "tasks_with_verified_candidates": sum(row["verified"] > 0 for row in rows),
        "generated_candidates": sum(row["generated"] for row in rows),
        "verified_candidates": sum(row["verified"] for row in rows),
        "truncated_tasks": dict(Counter(reason for row in rows for reason in row["truncation"])),
        "generation_latency": _latency(rows, "generation_ns"),
        "verification_latency": _latency(rows, "verification_ns"),
        "verification_latency_with_candidates": _latency(nonempty, "verification_ns") if nonempty else None,
        "scoring": {"counts": score["counts"], "rates": score["rates"], "k": evaluation.k},
        "runs": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("datasets/ARC-AGI"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/dsl_candidates"))
    parser.add_argument("--synthetic-only", action="store_true")
    parser.add_argument("--max-candidates", type=int, default=CandidateLimits().max_candidates)
    parser.add_argument("--max-scene-settings", type=int, default=CandidateLimits().max_scene_settings)
    parser.add_argument("--max-evidence-checks", type=int, default=CandidateLimits().max_evidence_checks)
    args = parser.parse_args()
    limits = CandidateLimits(args.max_candidates, args.max_scene_settings, args.max_evidence_checks)

    cv2.setNumThreads(1)
    provenance = configuration(
        solver={"program_family": "single_edit", "test_submission": "first_demo_verified", "k": 1},
        execution={
            "split": "synthetic" if args.synthetic_only else "development",
            "opencv": cv2.__version__, "opencv_threads": cv2.getNumThreads(),
            "clock": "perf_counter_ns", "percentile_method": "NumPy linear", "passes": 1,
        },
        budgets=asdict(limits),
    )
    if args.synthetic_only:
        del provenance["data"]
    synthetic = _synthetic(limits)
    development = None if args.synthetic_only else _development(args.dataset_root, limits)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid4().hex[:12]
    report = {
        "schema_version": 1, "run_id": run_id, "provenance": provenance,
        "synthetic": synthetic, "development": development,
    }
    destination = args.output_dir / run_id
    destination.mkdir(parents=True, exist_ok=False)
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    (destination / "results.json").write_text(payload, encoding="utf-8")
    print(f"Synthetic coverage: {synthetic['coverage']}")
    if development is not None:
        print(json.dumps({key: value for key, value in development.items() if key != "runs"}, indent=2))
    print(f"Saved report in {destination}")


if __name__ == "__main__":
    main()
