"""Measure bounded DSL beam search against the Phase 1 development baseline."""

import argparse
from collections import Counter
from dataclasses import asdict, replace
from datetime import datetime, timezone
from functools import partial
import json
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

from axiom.baselines import solve as baseline_solve
from axiom.data.models import Demonstration, Grid, SolverTask
from axiom.dsl.candidates import CandidateLimits
from axiom.dsl.search import BeamSearchSolver, SearchLimits, search_programs
from axiom.evaluation import evaluate_split
from axiom.evaluation.models import EvaluationReport
from axiom.evaluation.reporting import Record, configuration, summarize


def _synthetic() -> Record:
    grid = np.array([[0, 0, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0]], dtype=np.uint8)
    demos = (Demonstration(grid, 1 - np.rot90(grid)),)
    limits = SearchLimits(max_depth=2, timeout_s=None)
    first = search_programs(demos, limits=limits, trace_events=512)
    second = search_programs(demos, limits=limits, trace_events=512)
    if first.trace is None or second.trace is None:
        raise ValueError("missing synthetic search trace")
    return {"cases": [{
        "fixture": "rotate_then_recolour",
        "solved": bool(first.verified),
        "reproducible": first.trace.to_json(include_timing=False) == second.trace.to_json(include_timing=False),
        "stats": asdict(first.stats),
    }]}


def _percentiles(values: list[int], *, scale: int = 1) -> dict[str, float]:
    median, p95 = np.percentile(values, [50, 95], method="linear") / scale
    return {"median": float(median), "p95": float(p95)}


def _score(report: EvaluationReport, name: str) -> Record:
    summary = summarize("development", name, report, resources={})
    return {key: summary[key] for key in ("k", "counts", "rates", "latency_us")}


def _development(dataset: Path, limits: SearchLimits) -> Record:
    solver = BeamSearchSolver(limits)
    rows: list[Record] = []

    def solve(task: SolverTask, *, k: int) -> tuple[tuple[Grid, ...], ...] | None:
        result = solver.predict(task, k=k)
        rows.append({
            **asdict(result.search.stats),
            "verified": len(result.search.verified),
            "submitted": len(result.submitted),
            "submission_rejections": dict(Counter(failure.code for _, failure in result.rejected)),
            "submitted_depths": [solution.depth for solution in result.submitted],
        })
        return result.predictions

    print("Measuring the combined Phase 1 baseline on development", flush=True)
    baseline = evaluate_split(dataset, "development", partial(baseline_solve, family="combined"), k=1)
    print("Measuring beam search on development", flush=True)
    search = evaluate_split(dataset, "development", solve, k=1)
    if len(rows) != 320 or len(search.results) != 320 or len(baseline.results) != 320:
        raise ValueError("expected both solvers and search diagnostics for all 320 development tasks")

    paired = {"both_solved": 0, "beam_only": 0, "baseline_only": 0, "neither_solved": 0}
    for row, beam_task, baseline_task in zip(rows, search.results, baseline.results, strict=True):
        if beam_task.task_id != baseline_task.task_id:
            raise ValueError("evaluation task order changed between runs")
        row["task_id"] = beam_task.task_id
        row["beam_solved"] = beam_task.solved
        row["baseline_solved"] = baseline_task.solved
        if beam_task.solved and baseline_task.solved:
            paired["both_solved"] += 1
        elif beam_task.solved:
            paired["beam_only"] += 1
        elif baseline_task.solved:
            paired["baseline_only"] += 1
        else:
            paired["neither_solved"] += 1

    explored = [row["evaluated"] for row in rows]
    depths = [row["max_depth_reached"] for row in rows]
    return {
        "tasks": len(rows),
        "beam": _score(search, "dsl_beam"),
        "phase1_combined": _score(baseline, "phase1_combined"),
        "paired": paired,
        "search_latency_ms": _percentiles([row["elapsed_ns"] for row in rows], scale=1_000_000),
        "explored_candidates": {**_percentiles(explored), "total": sum(explored), "max": max(explored)},
        "depth": {"max": max(depths), "counts": dict(sorted(Counter(depths).items()))},
        "termination_counts": dict(Counter(row["termination"] for row in rows)),
        "tasks_with_verified": sum(row["verified"] > 0 for row in rows),
        "tasks_with_multi_edit_submission": sum(any(depth > 1 for depth in row["submitted_depths"]) for row in rows),
        "runs": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    defaults = SearchLimits()
    parser.add_argument("--dataset-root", type=Path, default=Path("datasets/ARC-AGI"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/dsl_search"))
    parser.add_argument("--synthetic-only", action="store_true")
    parser.add_argument("--beam-width", type=int, default=defaults.beam_width)
    parser.add_argument("--max-depth", type=int, default=defaults.max_depth)
    parser.add_argument("--max-evaluations", type=int, default=defaults.max_evaluations)
    deadlines = parser.add_mutually_exclusive_group()
    deadlines.add_argument("--timeout-s", type=float, default=defaults.timeout_s)
    deadlines.add_argument("--no-timeout", action="store_true")
    parser.add_argument("--max-expansion-candidates", type=int, default=defaults.candidate_limits.max_candidates)
    parser.add_argument("--max-scene-settings", type=int, default=defaults.candidate_limits.max_scene_settings)
    parser.add_argument("--max-evidence-checks", type=int, default=defaults.candidate_limits.max_evidence_checks)
    args = parser.parse_args()
    limits = replace(
        defaults, beam_width=args.beam_width, max_depth=args.max_depth, max_evaluations=args.max_evaluations,
        timeout_s=None if args.no_timeout else args.timeout_s,
        candidate_limits=CandidateLimits(args.max_expansion_candidates, args.max_scene_settings, args.max_evidence_checks),
    )

    cv2.setNumThreads(1)
    provenance = configuration(
        solver={"strategy": "deterministic_beam", "heuristic": "top_left_union_similarity", "k": 1},
        execution={
            "split": "synthetic" if args.synthetic_only else "development",
            "opencv": cv2.__version__, "opencv_threads": cv2.getNumThreads(),
            "clock": "perf_counter_ns", "percentile_method": "NumPy linear", "passes": 1,
            "development_trace_capture": False, "deadline_scope": "demonstration search",
        },
        budgets=asdict(limits),
    )
    if args.synthetic_only:
        del provenance["data"]
    synthetic = _synthetic()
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
    if development is not None:
        print(json.dumps({key: value for key, value in development.items() if key != "runs"}, indent=2))
    print(f"Saved report in {destination}")


if __name__ == "__main__":
    main()
