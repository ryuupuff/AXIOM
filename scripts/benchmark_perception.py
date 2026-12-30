"""Measure extraction and optional scene analysis on the pinned development partition."""

import argparse
import json
from collections import deque
from collections.abc import Callable
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

from axiom.data import Grid, load_split
from axiom.evaluation.reporting import configuration
from axiom.perception import (
    Connectivity, Grouping, Scene, classify_shape, detect_background, extract_scene, iter_relationships,
    shape_signature, shape_symmetry,
)

REPETITIONS = 3


def measure(
    cases: list[tuple[Grid, int | None]], connectivity: Connectivity, grouping: Grouping,
) -> dict[str, float | int | str]:
    for grid, background in cases:
        extract_scene(grid, background=background, connectivity=connectivity, grouping=grouping)

    samples_ns = []
    for _ in range(REPETITIONS):
        for grid, background in cases:
            start = perf_counter_ns()
            scene = extract_scene(
                grid, background=background, connectivity=connectivity, grouping=grouping,
            )
            elapsed = perf_counter_ns() - start
            samples_ns.append(elapsed)
            del scene

    return _summarize(samples_ns, connectivity, grouping)


def _summarize(
    samples_ns: list[int], connectivity: Connectivity, grouping: Grouping,
) -> dict[str, float | int | str]:
    samples_us = np.asarray(samples_ns) / 1_000
    return {
        "connectivity": connectivity,
        "grouping": grouping,
        "samples": len(samples_ns),
        "median_us": float(np.median(samples_us)),
        "p95_us": float(np.percentile(samples_us, 95)),
    }


def _analyze_shapes(scene: Scene) -> None:
    for component in scene.objects:
        classify_shape(component)
        for colour_aware in (False, True):
            shape_symmetry(component, colour_aware=colour_aware)
            shape_signature(
                component, colour_aware=colour_aware, orientation="rotations_and_reflections",
            )


def _analyze_relationships(scene: Scene) -> None:
    deque(iter_relationships(scene), maxlen=0)


def measure_analysis(
    cases: list[tuple[Grid, int | None]], connectivity: Connectivity, grouping: Grouping,
    analyze: Callable[[Scene], None],
) -> dict[str, float | int | str]:
    samples_ns = []
    for pass_index in range(REPETITIONS + 1):
        for grid, background in cases:
            scene = extract_scene(
                grid, background=background, connectivity=connectivity, grouping=grouping,
            )
            if pass_index == 0:
                analyze(scene)
                continue
            start = perf_counter_ns()
            analyze(scene)
            samples_ns.append(perf_counter_ns() - start)
    return _summarize(samples_ns, connectivity, grouping)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shapes", action="store_true", help="Also time shape analysis per scene")
    parser.add_argument("--relationships", action="store_true", help="Also time all object pairs per scene")
    args = parser.parse_args()

    tasks = load_split(Path("datasets/ARC-AGI"), "development")
    grids = []
    for task in tasks.values():
        grids.extend(grid for demo in task.demonstrations for grid in (demo.input, demo.output))
        grids.extend(task.test_inputs)

    cases = []
    for grid in grids:
        candidates = detect_background(grid)
        colours = sorted(set(candidates.border) | set(candidates.whole_grid))
        cases.extend((grid, background) for background in (None, *colours))

    cv2.setNumThreads(1)
    config = configuration(
        solver={},
        execution={
            "split": "development",
            "background_policy": "None plus distinct border and whole-grid candidates",
            "opencv": cv2.__version__,
            "opencv_threads": cv2.getNumThreads(),
            "warmup_passes": 1,
            "measured_passes": REPETITIONS,
            "clock": "perf_counter_ns",
            "latency_scope": "extract_scene",
        },
        budgets={},
    )
    report = {key: config[key] for key in ("data", "git", "hardware", "execution")}
    report["tasks"] = len(tasks)
    report["grids"] = len(grids)
    report["grid_background_pairs"] = len(cases)
    report["results"] = [
        measure(cases, connectivity, grouping)
        for connectivity in (4, 8)
        for grouping in ("same_colour", "foreground")
    ]
    if args.shapes:
        report["shape_analysis"] = {
            "scope": "per scene, excluding extraction",
            "workload": "classify, then symmetry and full canonical signature in both colour modes",
            "results": [
                measure_analysis(cases, connectivity, grouping, _analyze_shapes)
                for connectivity in (4, 8)
                for grouping in ("same_colour", "foreground")
            ],
        }
    if args.relationships:
        report["relationship_analysis"] = {
            "scope": "per scene, excluding extraction",
            "workload": "consume every pairwise relationship without retaining the records",
            "results": [
                measure_analysis(cases, connectivity, grouping, _analyze_relationships)
                for connectivity in (4, 8)
                for grouping in ("same_colour", "foreground")
            ],
        }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
