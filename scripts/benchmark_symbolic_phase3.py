"""Run the documented Phase 3 protocol in separate development and validation stages."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from uuid import uuid4

import cv2
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from axiom.evaluation.reporting import ROOT, Record, configuration
from axiom.evaluation.symbolic_benchmark import (
    SCHEMA_VERSION, Budget, Mode, check_cache_equivalence, digest, freeze_record,
    read_schedule, run_case, select_budget, validate_frozen, write_json,
)
from axiom.evaluation.symbolic_diagnostics import development_diagnostics


def _development_case(
    dataset: Path, schedule: Record, mode: Mode, k: int, budget: Budget | None = None,
    *, timeout_s: float | None = None,
) -> Record:
    name = budget.name if budget is not None else "phase1"
    print(f"Measuring development {name} {mode} k={k} deadline={timeout_s}", flush=True)
    result = run_case(dataset, "development", mode, k, schedule, budget, timeout_s)
    print(f"Completed {name} {mode} k={k}: {result['counts']['pass_at_k']}/{result['tasks']}, "
          f"median {result['wall_ms']['median']:.2f} ms", flush=True)
    return result


def _curves(directory: Path, schedule: Record, report: Record) -> None:
    figure = Figure(figsize=(13, 4), constrained_layout=True)
    FigureCanvasAgg(figure)
    budgets = [Budget(**item) for item in schedule["budgets"]]
    reference = next(budget for budget in budgets if budget.name == schedule["reference"])
    baseline = report["baseline"]["1"]
    for axis, (field, title) in zip(figure.subplots(ncols=3), (
        ("width", "Beam width"), ("depth", "Maximum depth"), ("evaluations", "Candidate evaluation cap"),
    ), strict=True):
        points = sorted(
            (budget for budget in budgets if sum(
                getattr(budget, other) != getattr(reference, other)
                for other in ("width", "depth", "evaluations") if other != field
            ) == 0),
            key=lambda budget: getattr(budget, field),
        )
        for mode, marker, color in (("off", "o", "#345995"), ("cache", "s", "#007b65")):
            measurements = [report["sweep"][budget.name][mode] for budget in points]
            x = [row["cpu_ms"]["mean"] for row in measurements]
            y = [100 * row["rates"]["task_accuracy"] for row in measurements]
            axis.plot(x, y, marker=marker, color=color, label=mode, linewidth=1.2)
            if mode == "off":
                for budget, xx, yy in zip(points, x, y, strict=True):
                    axis.annotate(str(getattr(budget, field)), (xx, yy), xytext=(0, 6),
                                  textcoords="offset points", ha="center", fontsize=8)
        axis.axhline(100 * baseline["rates"]["task_accuracy"], linestyle="--", color="#6b7280",
                     label="Phase 1 pass@1")
        axis.set(title=title, xlabel="Mean solver CPU per task (ms)", ylabel="Development task pass@1 (%)",
                 ylim=(0, 100 * max(case["off"]["rates"]["task_accuracy"] for case in report["sweep"].values()) + 1))
        axis.grid(alpha=0.18)
    figure.axes[0].legend(loc="lower right", fontsize=8)
    figure.savefig(directory / "accuracy_vs_compute.png", dpi=160)


def _development(dataset: Path, output: Path, schedule: Record, provenance: Record) -> None:
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid4().hex[:12]
    directory = output / run_id
    directory.mkdir(parents=True)
    print(f"Writing Phase 3 benchmark to {directory}", flush=True)
    budgets = [Budget(**item) for item in schedule["budgets"]]
    reference = next(budget for budget in budgets if budget.name == schedule["reference"])
    baseline = {
        str(k): _development_case(dataset, schedule, "baseline", k) for k in schedule["attempts"]
    }
    sweep = {}
    for budget in budgets:
        off = _development_case(dataset, schedule, "off", 1, budget)
        cached = _development_case(dataset, schedule, "cache", 1, budget)
        check_cache_equivalence(off, cached)
        sweep[budget.name] = {"off": off, "cache": cached}
    selected = select_budget(sweep, schedule)
    print(f"Development selected {selected.name} at {selected.width}/{selected.depth}/{selected.evaluations}",
          flush=True)
    top_k = {}
    for budget in dict.fromkeys((reference, selected)):
        off = _development_case(dataset, schedule, "off", 3, budget)
        cached = _development_case(dataset, schedule, "cache", 3, budget)
        check_cache_equivalence(off, cached)
        top_k[budget.name] = {"off": off, "cache": cached}
    timing = []
    for index, order in enumerate(schedule["timing_order"], 1):
        print(f"Timing pair {index} of {len(schedule['timing_order'])}", flush=True)
        cases = {mode: _development_case(dataset, schedule, mode, 1, reference,
                                         timeout_s=schedule["timing_timeout_s"]) for mode in order}
        timing.append({"pair": index, "order": order, "cases": cases})
    report = {
        "schema_version": SCHEMA_VERSION, "stage": "development", "run_id": run_id,
        "schedule_sha256": digest(schedule), "provenance": provenance, "baseline": baseline,
        "sweep": sweep, "selected_budget": selected.name, "pass_at_3": top_k, "timing_pairs": timing,
    }
    _curves(directory, schedule, report)
    diagnostics = development_diagnostics(dataset, schedule, selected, top_k[selected.name]["off"])
    write_json(directory / "failure_traces.json", diagnostics)
    write_json(directory / "development.json", report)
    write_json(directory / "freeze.json", freeze_record(schedule, provenance, report))
    print(f"Frozen development configuration at {directory}", flush=True)


def _validation(dataset: Path, directory: Path, schedule: Record, provenance: Record) -> None:
    output = directory / "validation.json"
    if output.exists():
        raise FileExistsError(f"validation was already recorded at {output}")
    development = json.loads((directory / "development.json").read_text(encoding="utf-8"))
    frozen = json.loads((directory / "freeze.json").read_text(encoding="utf-8"))
    report = validate_frozen(dataset, schedule, provenance, development, frozen)
    write_json(output, {"run_id": development["run_id"], "provenance": provenance, **report})
    print(f"Recorded frozen validation results at {output}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("development", "validation"), required=True)
    parser.add_argument("--dataset-root", type=Path, default=ROOT / "datasets" / "ARC-AGI")
    parser.add_argument("--schedule", type=Path, default=ROOT / "configs" / "benchmarks" / "symbolic_phase3.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs" / "symbolic_phase3")
    parser.add_argument("--run-dir", type=Path)
    args = parser.parse_args()
    if (args.stage == "validation") != (args.run_dir is not None):
        parser.error("--run-dir is required for validation and reserved for that stage")
    schedule = read_schedule(args.schedule)
    cv2.setNumThreads(schedule["opencv_threads"])
    provenance = configuration(
        {"baseline": "combined", "symbolic": "typed DSL beam search", "modes": ["off", "cache"]},
        {"opencv": cv2.__version__, "opencv_threads": cv2.getNumThreads(),
         "wall_clock": "perf_counter_ns", "cpu_clock": "process_time_ns"},
        schedule,
    )
    if args.stage == "development":
        _development(args.dataset_root, args.output_dir, schedule, provenance)
    else:
        _validation(args.dataset_root, args.run_dir, schedule, provenance)


if __name__ == "__main__":
    main()
