"""Benchmark complete Phase 2 perception on the pinned development split."""

import argparse
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
from itertools import product
import json
from pathlib import Path
from time import perf_counter_ns
import tracemalloc
from typing import TypeVar
from uuid import uuid4

import cv2
import numpy as np

from axiom.data import Grid, load_split
from axiom.evaluation.reporting import configuration
from axiom.perception import (
    Connectivity, Grouping, Scene, correspond_objects, detect_background, extract_scene,
    iter_relationships, scene_to_dict,
)
from benchmark_correspondence import _counts, _summarize
from benchmark_perception import REPETITIONS, _analyze_shapes
from phase2_checks import audit_case

GRID_STAGES = (
    "background_detection", "component_extraction", "object_properties", "shape_analysis",
    "spatial_relationships", "scene_serialization",
)
T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class Case:
    identity: str
    grids: tuple[Grid, ...]


@dataclass(frozen=True, slots=True)
class Settings:
    background: str
    connectivity: Connectivity
    grouping: Grouping

    @property
    def name(self) -> str:
        return f"{self.background}/{self.connectivity}/{self.grouping}"


def _segment(grid: Grid, settings: Settings, candidates) -> Scene:
    background = candidates.border[0] if settings.background == "border" and len(candidates.border) == 1 else None
    return extract_scene(grid, background=background, connectivity=settings.connectivity, grouping=settings.grouping)


def _scene(grid: Grid, settings: Settings) -> Scene:
    return _segment(grid, settings, detect_background(grid))


def _read_properties(scene: Scene) -> None:
    # Extraction already measured the eager descriptors. Read both stored and
    # derived properties to represent a consumer requesting the complete record.
    for obj in scene.objects:
        _ = (obj.bbox, obj.area, obj.centroid, obj.colour_counts, obj.dominant_colours,
             obj.height, obj.width, obj.aspect_ratio, obj.fill_ratio)


def _relationship_view(scene: Scene) -> tuple:
    # Visit the full graph, keeping only links to the first object for export.
    return tuple(pair for pair in iter_relationships(scene) if pair.first == 0)


def _encode(scene: Scene, relationships: tuple, correspondence) -> str:
    return json.dumps(scene_to_dict(
        scene, relationships=relationships, correspondence=correspondence,
    ), allow_nan=False, separators=(",", ":"))


def _timed(
    durations: dict[str, list[int]], stage: str, fn: Callable[..., T], *args,
) -> T:
    start = perf_counter_ns()
    value = fn(*args)
    elapsed = perf_counter_ns() - start
    durations[stage].append(elapsed)
    return value


def _run(case: Case, settings: Settings) -> tuple[dict[str, list[int]], dict]:
    durations = defaultdict(list)
    scenes, views = [], []
    start = perf_counter_ns()
    for grid in case.grids:
        hints = _timed(durations, "background_detection", detect_background, grid)
        scene = _timed(durations, "component_extraction", _segment, grid, settings, hints)
        _timed(durations, "object_properties", _read_properties, scene)
        _timed(durations, "shape_analysis", _analyze_shapes, scene)
        views.append(_timed(durations, "spatial_relationships", _relationship_view, scene))
        scenes.append(scene)

    result = _timed(durations, "correspondence", correspond_objects, *scenes) if len(scenes) == 2 else None
    payloads = [
        _timed(durations, "scene_serialization", _encode, scene, views[side], result if side == 1 else None)
        for side, scene in enumerate(scenes)
    ]
    elapsed = perf_counter_ns() - start
    end_to_end = "demonstration_end_to_end" if len(scenes) == 2 else "single_grid_end_to_end"
    durations[end_to_end].append(elapsed)
    counts = _counts(result) if result is not None else {}
    objects = [len(scene.objects) for scene in scenes]
    return durations, {
        "case": case.identity,
        "shapes": [list(scene.shape) for scene in scenes],
        "objects_per_grid": objects,
        "relationship_pairs": sum(n * (n - 1) // 2 for n in objects),
        "candidate_pairs": counts.get("candidate_pairs", 0),
        "verified_transform_variants": counts.get("verified_transform_variants", 0),
        "json_bytes": sum(len(payload) for payload in payloads),  # Compact JSON contains only ASCII.
    }


def measure(cases: list[Case], settings: Settings) -> dict:
    # Warm every case with exactly the same call sequence as the timed passes.
    for case in cases:
        _run(case, settings)
    samples: dict[str, list[int]] = defaultdict(list)
    worst: dict[str, dict] = {}
    workload_maxima: dict[str, dict] = {}
    for trial in range(1, REPETITIONS + 1):
        for case in cases:
            durations, details = _run(case, settings)
            for stage, values in durations.items():
                samples[stage].extend(values)
                for index, elapsed in enumerate(values):
                    if stage not in worst or elapsed > worst[stage]["elapsed_ns"]:
                        worst[stage] = {
                            **details, "elapsed_ns": elapsed, "timed_pass": trial,
                            "grid_side": index if stage in GRID_STAGES else None,
                        }
            for key in ("candidate_pairs", "verified_transform_variants", "relationship_pairs", "json_bytes"):
                if key not in workload_maxima or details[key] > workload_maxima[key][key]:
                    workload_maxima[key] = details
    return {
        "latency": {stage: {"samples": len(values), **_summarize(values)} for stage, values in samples.items()},
        "worst_samples": worst, "largest_workloads": workload_maxima,
    }


def audit(cases: list[Case], settings: Settings) -> dict:
    totals: Counter[str] = Counter()
    candidates: Counter[str] = Counter()
    digest = hashlib.sha256()
    for case in cases:
        scenes = tuple(_scene(grid, settings) for grid in case.grids)
        repeated = tuple(_scene(grid, settings) for grid in case.grids)
        result = correspond_objects(*scenes) if len(scenes) == 2 else None
        repeated_result = correspond_objects(*repeated) if len(repeated) == 2 else None
        try:
            checks, fingerprint = audit_case(case.grids, scenes, repeated, result, repeated_result)
        except AssertionError as error:
            raise AssertionError(f"{settings.name} / {case.identity}: {error}") from error
        totals.update(checks)
        digest.update(f"{case.identity}/{fingerprint}\n".encode("ascii"))
        if result is not None:
            candidates.update(_counts(result))
            totals["demonstrations_checked"] += 1
    demonstrations = totals["demonstrations_checked"]
    rates = {
        key: candidates[key] / demonstrations
        for key in ("ambiguous_demos", "demos_with_multiple_counterparts", "demos_with_orientation_ambiguity")
    } if demonstrations else {}
    return {
        "correctness": dict(totals), "deterministic_json_sha256": digest.hexdigest(),
        "correspondence_counts": dict(candidates), "ambiguity_rates": rates,
    }


def development_cases(tasks) -> list[Case]:
    cases = []
    for key, task in tasks.items():
        cases.extend(
            Case(f"{key}/demo-{i}", (demo.input, demo.output))
            for i, demo in enumerate(task.demonstrations, 1)
        )
        cases.extend(Case(f"{key}/test-input-{i}", (grid,)) for i, grid in enumerate(task.test_inputs, 1))
    return cases


def scaling_cases() -> list[Case]:
    cases = []
    # The shared 30x30, 16-object case belongs to both sweeps.
    for side, count in ((8, 16), (16, 16), (24, 16), (30, 1), (30, 16), (30, 64), (30, 225)):
        source = np.zeros((side, side), dtype=np.uint8)
        coordinates = list(product(range(0, side, 2), repeat=2))
        indices = np.linspace(0, len(coordinates) - 1, count, dtype=int)
        for index in indices:
            source[coordinates[index]] = 1
        target = np.ascontiguousarray(np.fliplr(source) * 2)
        cases.append(Case(f"synthetic/{side}x{side}/{count}-objects", (source, target)))
    return cases


def peak_python_allocations(case: Case, settings: Settings) -> int:
    # A separate pass keeps instrumentation overhead out of latency samples.
    tracemalloc.start()
    try:
        baseline = tracemalloc.get_traced_memory()[0]
        tracemalloc.reset_peak()
        _run(case, settings)
        return tracemalloc.get_traced_memory()[1] - baseline
    finally:
        tracemalloc.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/phase2"))
    parser.add_argument("--synthetic-only", action="store_true", help="Run the scaling suite without opening ARC data")
    args = parser.parse_args()

    cv2.setNumThreads(1)
    provenance = configuration(
        solver={},
        execution={
            "split": "synthetic" if args.synthetic_only else "development",
            "opencv": cv2.__version__, "opencv_threads": cv2.getNumThreads(),
            "warmup_passes": 1, "measured_passes": REPETITIONS, "clock": "perf_counter_ns",
            "percentile_method": "NumPy linear",
            "serialization": "compact JSON, first object's relations, grouped demo correspondence on output",
            "memory_scope": "tracemalloc peak incremental Python-tracked bytes, separate synthetic pass",
        },
        budgets={},
    )
    report = {
        "schema_version": 1,
        "provenance": {key: provenance[key] for key in ("data", "git", "hardware", "execution")},
        "development": [],
        "scaling": [],
    }
    if not args.synthetic_only:
        tasks = load_split(Path("datasets/ARC-AGI"), "development")
        cases = development_cases(tasks)
        grids = sum(len(case.grids) for case in cases)
        demos = sum(len(case.grids) == 2 for case in cases)
        if (len(tasks), grids, demos) != (320, 2399, 1034):
            raise ValueError("Unexpected development corpus size")
        report["corpus"] = {"tasks": len(tasks), "grids": grids, "demonstrations": demos}
        for background, connectivity, grouping in product(("border", "none"), (4, 8), ("same_colour", "foreground")):
            settings = Settings(background, connectivity, grouping)
            print(f"Measuring {settings.name}", flush=True)
            timings = measure(cases, settings)
            print(f"Checking {settings.name}", flush=True)
            report["development"].append({
                "settings": asdict(settings), "configuration": settings.name,
                **timings, **audit(cases, settings),
            })

    fixed = Settings("border", 4, "same_colour")
    for case in scaling_cases():
        report["scaling"].append({
            "case": case.identity, "settings": asdict(fixed),
            **measure([case], fixed), **audit([case], fixed),
            "peak_python_tracked_bytes": peak_python_allocations(case, fixed),
        })
    run = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid4().hex[:12]
    report["run_id"] = run
    path = args.output_dir / run
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    path.mkdir(parents=True, exist_ok=False)
    (path / "results.json").write_text(payload, encoding="utf-8")
    (path / "summary.md").write_text(markdown(report), encoding="utf-8")
    print(f"Saved report in {path}")


def markdown(report: dict) -> str:
    lines = ["# Phase 2 perception benchmark", "", f"Run `{report['run_id']}`.", ""]
    lines += [
        "## End-to-end latency on pinned development tasks", "",
        "| Configuration | Demo median / P95 (ms) | Test-input median / P95 (ms) | Candidate pairs | Ambiguous demos |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in report["development"]:
        demo = row["latency"]["demonstration_end_to_end"]
        single = row["latency"]["single_grid_end_to_end"]
        lines.append(
            f"| {row['configuration']} | {demo['median_us']/1000:.2f} / {demo['p95_us']/1000:.2f} "
            f"| {single['median_us']/1000:.2f} / {single['p95_us']/1000:.2f} "
            f"| {row['correspondence_counts']['candidate_pairs']:,} | {row['ambiguity_rates']['ambiguous_demos']:.1%} |"
        )
    if report["development"]:
        lines.extend(["", "## Individual stage latency", ""])
        stages = (*GRID_STAGES, "correspondence")
        lines.extend([
            "| Configuration | " + " | ".join(stage.replace("_", " ") for stage in stages) + " |",
            "| --- | " + " | ".join(["---:"] * len(stages)) + " |",
        ])
        for row in report["development"]:
            durations = [row["latency"][stage] for stage in stages]
            cells = " | ".join(f"{value['median_us']:.1f} / {value['p95_us']:.1f}" for value in durations)
            lines.append(f"| {row['configuration']} | {cells} |")
        lines += ["", "Stage figures are median / P95 in microseconds.", "", "## Largest observed cases", ""]
        for stage in ("demonstration_end_to_end", "single_grid_end_to_end", "spatial_relationships", "correspondence"):
            row = max(report["development"], key=lambda entry: entry["worst_samples"][stage]["elapsed_ns"])
            top = row["worst_samples"][stage]
            lines.append(
                f"- **{stage.replace('_', ' ')}** {top['case']} under {row['configuration']} took "
                f"{top['elapsed_ns']/1e6:.2f} ms with object counts {top['objects_per_grid']}, "
                f"{top['relationship_pairs']:,} relationship pairs and {top['candidate_pairs']:,} candidates."
            )
        largest = max(report["development"], key=lambda row: row["largest_workloads"]["candidate_pairs"]["candidate_pairs"])
        item = largest["largest_workloads"]["candidate_pairs"]
        lines.append(
            f"- **Largest candidate graph** {item['case']} under {largest['configuration']} produced "
            f"{item['candidate_pairs']:,} candidates and {item['verified_transform_variants']:,} "
            "verified transform variants in a grouped representation."
        )
    lines += [
        "", "## Synthetic scaling", "",
        "| Case | Demo median / P95 (ms) | Relationship pairs | Candidate pairs | Peak Python-tracked bytes |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in report["scaling"]:
        timing = row["latency"]["demonstration_end_to_end"]
        workload = row["largest_workloads"]["relationship_pairs"]
        lines.append(
            f"| {row['case']} | {timing['median_us']/1000:.2f} / {timing['p95_us']/1000:.2f} "
            f"| {workload['relationship_pairs']:,} | {workload['candidate_pairs']:,} "
            f"| {row['peak_python_tracked_bytes']:,} |"
        )
    lines += [
        "", "The correctness gates checked representation fidelity and transform replay. "
        "Semantic object accuracy requires separate annotations.",
        "", "Synthetic P95 uses three timings per case. Python-tracked allocation peaks cover a "
        "separate synthetic pass. Native memory and process RSS are unmeasured.",
        "", "The JSON includes provenance, sample counts, correctness totals, and worst samples per stage.", "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
