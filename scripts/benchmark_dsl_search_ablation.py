"""Compare optional beam search optimizations on pinned ARC development tasks."""

import argparse
from collections import Counter
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import tracemalloc
from uuid import uuid4

import cv2
import numpy as np

from axiom.data.models import Demonstration, Grid, SolverTask
from axiom.data.splits import load_split
from axiom.dsl.search import BeamSearchSolver, SearchLimits, search_programs
from axiom.dsl.search_tuning import SearchOptions
from axiom.evaluation import evaluate_split
from axiom.evaluation.reporting import Record, configuration, summarize


def profiles() -> dict[str, SearchOptions]:
    combined = SearchOptions(guidance=True, caching=True, sound_pruning=True)
    return {
        "off": SearchOptions(),
        "guidance": SearchOptions(guidance=True),
        "cache": SearchOptions(caching=True),
        "sound": SearchOptions(sound_pruning=True),
        "quota": SearchOptions(heuristic_pruning=True),
        "combined": combined,
        "combined_quota": replace(combined, heuristic_pruning=True),
    }


def _synthetic(options: SearchOptions) -> Record:
    grid = np.array([[0, 0, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0]], dtype=np.uint8)
    demos = (Demonstration(grid, 1 - np.rot90(grid)),)
    limits = SearchLimits(max_depth=2, timeout_s=None)
    first = search_programs(demos, limits=limits, options=options, trace_events=500)
    second = search_programs(demos, limits=limits, options=options, trace_events=500)
    if first.trace is None or second.trace is None:
        raise ValueError("missing ablation trace")
    return {
        "solved": bool(first.verified),
        "reproducible": first.trace.to_json(include_timing=False) == second.trace.to_json(include_timing=False),
        "stats": asdict(first.stats),
    }


def _percentiles(samples: list[int], divisor: int = 1) -> Record:
    median, p95 = np.percentile(samples, [50, 95], method="linear") / divisor
    return {"median": float(median), "p95": float(p95), "max": max(samples) / divisor}


def _development(dataset: Path, name: str, limits: SearchLimits, options: SearchOptions) -> Record:
    solver = BeamSearchSolver(limits, options)
    rows = []

    def solve(task: SolverTask, *, k: int) -> tuple[tuple[Grid, ...], ...] | None:
        result = solver.predict(task, k=k)
        rows.append({
            **asdict(result.search.stats),
            "verified": len(result.search.verified),
            "submitted": [hashlib.sha256(item.program.to_json()).hexdigest() for item in result.submitted],
        })
        return result.predictions

    print(f"Measuring {name} on the pinned development split", flush=True)
    evaluation = evaluate_split(dataset, "development", solve, k=1)
    if len(rows) != 320 or len(evaluation.results) != 320:
        raise ValueError(f"expected one {name} search result for each of 320 development tasks")
    for row, outcome in zip(rows, evaluation.results, strict=True):
        row["task_id"] = outcome.task_id
        row["solved"] = outcome.solved

    score = summarize("development", name, evaluation, resources={})
    caches = [row["cache"] for row in rows if row["cache"] is not None]
    hits: Counter[str] = Counter()
    misses: Counter[str] = Counter()
    for cache in caches:
        hits.update(cache["hits"])
        misses.update(cache["misses"])
    total_hits, total_misses = hits.total(), misses.total()
    cache_report = {
        "hits": dict(hits), "misses": dict(misses),
        "hit_rate": total_hits / (total_hits + total_misses) if total_hits + total_misses else None,
        "evictions": sum(cache["evictions"] for cache in caches),
        "uncached": sum(cache["uncached"] for cache in caches),
        "peak_entries": max((cache["peak_entries"] for cache in caches), default=0),
        "peak_bytes": _percentiles([cache["peak_bytes"] for cache in caches]) if caches else None,
    }
    return {
        "scoring": {key: score[key] for key in ("counts", "rates", "latency_us")},
        "search_latency_ms": _percentiles([row["elapsed_ns"] for row in rows], 1_000_000),
        "candidate_evaluations": {**_percentiles([row["evaluated"] for row in rows]),
                                  "total": sum(row["evaluated"] for row in rows)},
        "executed_programs": sum(row["executed_programs"] for row in rows),
        "executed_operations": sum(row["executed_operations"] for row in rows),
        "pruned": {"beam": sum(row["pruned"] for row in rows), "sound": sum(row["sound_pruned"] for row in rows),
                   "heuristic": sum(row["heuristic_pruned"] for row in rows)},
        "termination": dict(Counter(row["termination"] for row in rows)),
        "cache": cache_report,
        "runs": rows,
    }


def _compare(reference: Record, report: Record) -> Record:
    pairs = Counter()
    for baseline, current in zip(reference["runs"], report["runs"], strict=True):
        if baseline["task_id"] != current["task_id"]:
            raise ValueError("development task order changed between ablations")
        pairs[baseline["solved"], current["solved"]] += 1
    return {
        "both_solved": pairs[True, True], "optimized_only": pairs[False, True],
        "reference_only": pairs[True, False], "neither_solved": pairs[False, False],
    }


def _memory(dataset: Path, limits: SearchLimits, modes: dict[str, SearchOptions], count: int) -> Record:
    tasks = tuple(load_split(dataset, "development").items())
    indices = np.linspace(0, len(tasks) - 1, count, dtype=int)
    sample = [tasks[index] for index in indices]
    work_only = replace(limits, timeout_s=None)
    measurements = {}
    for name, options in modes.items():
        print(f"Profiling Python-tracked memory for {name}", flush=True)
        solver = BeamSearchSolver(work_only, options)
        peaks = []
        for _, task in sample:
            tracemalloc.start()
            try:
                result = solver.predict(task)
                _, peak = tracemalloc.get_traced_memory()
                peaks.append(peak)
            finally:
                tracemalloc.stop()
            del result
        measurements[name] = _percentiles(peaks)
    return {
        "task_ids": [task_id for task_id, _ in sample],
        "scope": "Python-tracked allocations per solver call, excluding task loading",
        "deadline": None, "peak_bytes": measurements,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("datasets/ARC-AGI"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/dsl_search_ablation"))
    parser.add_argument("--memory-sample", type=int, default=12)
    parser.add_argument("--synthetic-only", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.memory_sample <= 320:
        parser.error("memory sample must be between 0 and 320")

    cv2.setNumThreads(1)
    limits = SearchLimits()
    modes = profiles()
    provenance = configuration(
        solver={"strategy": "deterministic_beam_ablation", "k": 1, "profiles": {k: asdict(v) for k, v in modes.items()}},
        execution={
            "split": "synthetic" if args.synthetic_only else "development",
            "opencv": cv2.__version__, "opencv_threads": cv2.getNumThreads(),
            "clock": "perf_counter_ns", "percentile_method": "NumPy linear",
            "passes": 1, "trace_capture": False, "deadline_scope": "demonstration search",
        },
        budgets=asdict(limits),
    )
    synthetic = {name: _synthetic(options) for name, options in modes.items()}
    development = None
    memory = None
    if args.synthetic_only:
        del provenance["data"]
    else:
        development = {name: _development(args.dataset_root, name, limits, options) for name, options in modes.items()}
        for report in development.values():
            report["paired_vs_off"] = _compare(development["off"], report)
        if args.memory_sample:
            memory = _memory(args.dataset_root, limits, modes, args.memory_sample)

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid4().hex[:12]
    report = {
        "schema_version": 1, "run_id": run_id, "provenance": provenance,
        "synthetic": synthetic, "development": development, "memory": memory,
    }
    destination = args.output_dir / run_id
    destination.mkdir(parents=True, exist_ok=False)
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    (destination / "results.json").write_text(payload, encoding="utf-8")
    if development is not None:
        for name, result in development.items():
            latency = result["search_latency_ms"]
            solved = result["scoring"]["counts"]["task_accuracy"]
            print(f"{name}: {solved}/320, search median {latency['median']:.2f} ms, P95 {latency['p95']:.2f} ms")
    print(f"Saved report in {destination}")


if __name__ == "__main__":
    main()
