"""Measurement and freeze protocol for the fixed Phase 3 symbolic solver."""

from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns, process_time_ns
from typing import Literal

import numpy as np

from axiom.baselines import solve as baseline_solve
from axiom.data.models import Grid, SolverTask
from axiom.data.splits import Split
from axiom.dsl.candidates import CandidateLimits
from axiom.dsl.search import BeamSearchSolver, SearchLimits, SearchPrediction
from axiom.dsl.search_tuning import SearchOptions

from .evaluator import evaluate_split
from .models import TaskResult
from .reporting import Record, summarize

SCHEMA_VERSION = 1
Mode = Literal["baseline", "off", "cache"]
SELECTION_RULE = "max_off_task_pass_at_1_then_min_total_evaluations_then_budget_order"


def digest(record: object) -> str:
    payload = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def write_json(path: Path, record: Record) -> None:
    payload = json.dumps(record, indent=2, allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8", newline="\n") as output:
        output.write(payload)


@dataclass(frozen=True, slots=True)
class Budget:
    name: str
    width: int
    depth: int
    evaluations: int

    def limits(self, schedule: Record, timeout_s: float | None) -> SearchLimits:
        return SearchLimits(
            beam_width=self.width, max_depth=self.depth, max_evaluations=self.evaluations,
            timeout_s=timeout_s, candidate_limits=CandidateLimits(**schedule["expansion"]),
        )


def read_schedule(path: Path) -> Record:
    schedule = json.loads(path.read_text(encoding="utf-8"))
    if schedule["schema_version"] != SCHEMA_VERSION:
        raise ValueError("unsupported symbolic benchmark schedule")
    budgets = [Budget(**item) for item in schedule["budgets"]]
    names = {budget.name for budget in budgets}
    if len(names) != len(budgets) or schedule["reference"] not in names:
        raise ValueError("budget names must be unique and include the reference")
    if schedule["attempts"] != [1, 3] or schedule["fixed_work_timeout_s"] is not None:
        raise ValueError("the Phase 3 protocol requires separate k=1 and k=3 runs and fixed-work sweeps")
    if schedule["timing_timeout_s"] is None:
        raise ValueError("the repeated timing runs require a deadline")
    if schedule["timing_order"] != [["off", "cache"], ["cache", "off"]] * 2:
        raise ValueError("the timing protocol requires four counterbalanced pairs")
    for budget in budgets:
        budget.limits(schedule, schedule["fixed_work_timeout_s"])
        budget.limits(schedule, schedule["timing_timeout_s"])
    search_options(schedule, "cache")
    if any(type(schedule[name]) is not int or schedule[name] < 1 for name in (
        "opencv_threads", "trace_events", "examples_per_category",
    )):
        raise ValueError("thread and trace limits must be positive integers")
    return schedule


def search_options(schedule: Record, mode: Mode) -> SearchOptions:
    return SearchOptions(
        caching=mode == "cache", cache_entries=schedule["cache"]["entries"],
        cache_bytes=schedule["cache"]["accounted_bytes"],
    )


def solver_for(budget: Budget, schedule: Record, mode: Mode, timeout_s: float | None) -> BeamSearchSolver:
    return BeamSearchSolver(budget.limits(schedule, timeout_s), search_options(schedule, mode))


def predicted_fingerprint(predictions: tuple[tuple[Grid, ...], ...] | None) -> str | None:
    if predictions is None:
        return None
    return digest([[(list(grid.shape), grid.tobytes().hex()) for grid in group] for group in predictions])


def categorize(result: TaskResult, signals: Record) -> Record:
    """Use evaluator outcomes and solver-visible evidence, in a fixed priority order."""
    if result.solved:
        return {"category": "solved", "evidence": "all first-ranked test grids match"}
    if result.issue in ("timeout", "solver_error", "invalid_output"):
        return {"category": "execution_failure", "evidence": result.issue}
    if result.passed:
        return {"category": "ranked_match", "evidence": "all inputs match within k at least one after rank one"}
    if result.covered:
        return {
            "category": "incorrect_generalization" if signals["search"] is not None else "incorrect_prediction",
            "evidence": "complete submission without an exact match for every input",
        }
    if signals["area_growth_demos"]:
        return {"category": "dsl_area_limit", "evidence": "demonstration requires a larger output canvas",
                "demonstration_indices": signals["area_growth_demos"]}
    if signals["verified_programs"]:
        return {"category": "no_valid_submission", "evidence": "verified programs failed to produce test predictions",
                "rejection_codes": signals["prediction_rejections"]}
    stats = signals["search"]
    if stats is not None and stats["termination"] in ("depth_limit", "evaluation_limit", "timeout"):
        return {"category": "search_exhaustion", "evidence": stats["termination"], "cause_established": False}
    if stats is None:
        return {"category": "baseline_abstention", "evidence": "no prediction from the Phase 1 rules"}
    return {"category": "unresolved", "evidence": stats["termination"]}


def distribution(values: list[int | float], divisor: int = 1) -> Record:
    median, p95 = np.percentile(values, [50, 95], method="linear") / divisor
    return {"mean": float(np.mean(values) / divisor), "median": float(median), "p95": float(p95)}


def _rates(rows: list[Record]) -> Record:
    hits: Counter[str] = Counter()
    misses: Counter[str] = Counter()
    caches = [row["search"]["cache"] for row in rows if row["search"] is not None and row["search"]["cache"] is not None]
    for cache in caches:
        hits.update(cache["hits"])
        misses.update(cache["misses"])
    requests = hits.total() + misses.total()
    return {
        "hits": dict(hits), "misses": dict(misses), "hit_rate": hits.total() / requests if requests else None,
        "evictions": sum(cache["evictions"] for cache in caches),
        "peak_accounted_bytes": max((cache["peak_bytes"] for cache in caches), default=None),
        "peak_entries": max((cache["peak_entries"] for cache in caches), default=None),
    }


def run_case(
    dataset: Path, split: Split, mode: Mode, k: int, schedule: Record,
    budget: Budget | None = None, timeout_s: float | None = None,
) -> Record:
    """Measure solver calls; evaluator alone opens labels and scores submissions."""
    beam = solver_for(budget, schedule, mode, timeout_s) if budget is not None else None
    if (mode == "baseline") != (beam is None):
        raise ValueError("symbolic modes require exactly one search budget")
    observations: list[Record] = []

    def solve(task: SolverTask, *, k: int) -> tuple[tuple[Grid, ...], ...] | None:
        prediction: SearchPrediction | None = None
        grids = None
        wall = perf_counter_ns()
        cpu = process_time_ns()
        try:
            if beam is None:
                grids = baseline_solve(task, k=k, family="combined")
            else:
                prediction = beam.predict(task, k=k)
                grids = prediction.predictions
            return grids
        finally:
            cpu_ns = process_time_ns() - cpu
            wall_ns = perf_counter_ns() - wall
            observations.append({
                "cpu_ns": cpu_ns, "wall_ns": wall_ns,
                "area_growth_demos": [i for i, demo in enumerate(task.demonstrations)
                                      if demo.output.size > demo.input.size],
                "prediction_fingerprint": predicted_fingerprint(grids),
                "verified_programs": len(prediction.search.verified) if prediction is not None else 0,
                "prediction_rejections": [reason.code for _, reason in prediction.rejected]
                if prediction is not None else [],
                "search": asdict(prediction.search.stats) if prediction is not None else None,
            })

    evaluation = evaluate_split(dataset, split, solve, k=k)
    expected = {"development": 320, "validation": 80}[split]
    if len(evaluation.results) != expected or len(observations) != expected:
        raise ValueError(f"expected one observation per task for all {expected} {split} tasks")
    rows = [{**asdict(result), **signals, "outcome": categorize(result, signals)}
            for result, signals in zip(evaluation.results, observations, strict=True)]
    scored = summarize(split, mode, evaluation, resources={})
    searches = [row["search"] for row in rows if row["search"] is not None]
    work = {
        name: sum(search[name] for search in searches) if searches else None
        for name in ("evaluated", "executed_programs", "executed_operations", "evidence_checks")
    }
    return {
        "split": split, "mode": mode, "k": k,
        "budget": budget.name if budget is not None else None, "timeout_s": timeout_s,
        "tasks": expected, "counts": scored["counts"], "rates": scored["rates"],
        "wall_ms": distribution([row["wall_ns"] for row in rows], 1_000_000),
        "cpu_ms": distribution([row["cpu_ns"] for row in rows], 1_000_000),
        "work": work, "cache": _rates(rows),
        "termination": dict(Counter(search["termination"] for search in searches)),
        "outcomes": dict(Counter(row["outcome"]["category"] for row in rows)),
        "rows": rows,
    }


def check_cache_equivalence(off: Record, cached: Record) -> None:
    """Fixed-work runs must preserve outputs, scoring, and logical search work."""
    fields = ("termination", "evaluated", "generated", "duplicates", "pruned", "evidence_checks", "max_depth_reached")
    for left, right in zip(off["rows"], cached["rows"], strict=True):
        left_choice = (left["task_id"], left["prediction_fingerprint"], left["first_matches"], left["issue"])
        right_choice = (right["task_id"], right["prediction_fingerprint"], right["first_matches"], right["issue"])
        if left_choice != right_choice or any(left["search"][key] != right["search"][key] for key in fields):
            raise ValueError(f"cache mode changed fixed-work search for {left['task_id']}")


def select_budget(sweep: dict[str, Record], schedule: Record) -> Budget:
    budgets = [Budget(**record) for record in schedule["budgets"]]
    if sweep.keys() != {budget.name for budget in budgets}:
        raise ValueError("development sweep does not match the scheduled budgets")

    def rank(budget: Budget) -> tuple[int, int]:
        result = sweep[budget.name]["off"]
        if result["split"] != "development" or result["k"] != 1 or result["tasks"] != 320:
            raise ValueError("budget selection requires complete k=1 development results")
        return -result["counts"]["task_accuracy"], result["work"]["evaluated"]

    return min(budgets, key=rank)


def freeze_record(schedule: Record, provenance: Record, development: Record) -> Record:
    if (
        development["schema_version"] != SCHEMA_VERSION or development["stage"] != "development"
        or development["schedule_sha256"] != digest(schedule)
        or development["provenance"]["data"] != provenance["data"]
        or development["provenance"]["git"]["source_sha256"] != provenance["git"]["source_sha256"]
        or development["provenance"]["execution"] != provenance["execution"]
    ):
        raise ValueError("development results do not match the schedule, dataset, or benchmark source")
    selected = select_budget(development["sweep"], schedule)
    if development["selected_budget"] != selected.name:
        raise ValueError("stored budget selection does not match the development rule")
    return {
        "schema_version": SCHEMA_VERSION, "selection_rule": SELECTION_RULE,
        "schedule_sha256": digest(schedule), "development_sha256": digest(development),
        "source_sha256": provenance["git"]["source_sha256"], "data": provenance["data"],
        "execution": provenance["execution"],
        "selected": asdict(selected), "attempts": schedule["attempts"],
        "modes": ["baseline", "off", "cache"],
    }


def validate_frozen(
    dataset: Path, schedule: Record, provenance: Record, development: Record, frozen: Record,
) -> Record:
    """Reject drift before asking the evaluator to open validation files."""
    if frozen != freeze_record(schedule, provenance, development):
        raise ValueError("freeze record differs from the development selection or current protocol")
    budget = Budget(**frozen["selected"])
    results = {}
    for k in frozen["attempts"]:
        cases = {
            "baseline": run_case(dataset, "validation", "baseline", k, schedule),
            "off": run_case(dataset, "validation", "off", k, schedule, budget),
            "cache": run_case(dataset, "validation", "cache", k, schedule, budget),
        }
        check_cache_equivalence(cases["off"], cases["cache"])
        results[str(k)] = cases
    return {"schema_version": SCHEMA_VERSION, "stage": "validation", "freeze_sha256": digest(frozen),
            "selected_budget": budget.name, "results": results}
