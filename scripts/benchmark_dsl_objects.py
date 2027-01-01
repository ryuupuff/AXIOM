"""Measure DSL execution latency on deterministic synthetic ARC grids."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter_ns
from uuid import uuid4

import cv2
import numpy as np

from axiom.data.models import Grid
from axiom.dsl import ExecutionFailure, OperationCall, Program, execute
from axiom.evaluation.reporting import configuration
from axiom.perception import extract_scene

WARMUP = 20
SAMPLES = 100
SEGMENTATION = {"background": 0, "connectivity": 4, "grouping": "same_colour"}


def fixtures() -> tuple[tuple[str, Grid, int], ...]:
    sparse = np.zeros((30, 30), dtype=np.uint8)
    sparse[0:3, 0:3] = [[2, 2, 2], [2, 0, 2], [2, 2, 2]]
    sparse[20, 10:13] = 2
    for cell in ((4, 4), (10, 12), (16, 20), (24, 4)):
        sparse[cell] = 1

    dense = np.zeros_like(sparse)
    dense[::2, ::2] = 1
    return ("sparse", sparse, 6), ("dense", dense, 225)


def cases(grid: Grid) -> tuple[tuple[str, Program, Grid], ...]:
    extract = OperationCall("extract_objects", **SEGMENTATION)
    remove = OperationCall("remove_objects")
    removed = grid.copy()
    removed[removed == 1] = 0
    moved = np.zeros_like(grid)
    moved[:, 1:] = grid[:, :-1]
    return (
        ("grid_only", Program((OperationCall("rotate", quarter_turns=1),)), np.rot90(grid)),
        ("cheap_selector", Program((extract, OperationCall("select_objects", colour=1), remove)), removed),
        (
            "shape_selector",
            Program((extract, OperationCall("select_objects", colour=1, shape="single_cell"), remove)),
            removed,
        ),
        (
            "translate_objects",
            Program((
                extract, OperationCall("select_objects"), OperationCall("translate_objects", rows=0, columns=1),
            )),
            moved,
        ),
    )


def measure(program: Program, grid: Grid, expected: Grid) -> tuple[float, float]:
    for _ in range(WARMUP):
        result = execute(program, grid)
        if not isinstance(result, np.ndarray) or not np.array_equal(result, expected):
            raise ValueError(f"unexpected synthetic warm-up result: {result}")

    durations = []
    for _ in range(SAMPLES):
        start = perf_counter_ns()
        result = execute(program, grid)
        durations.append(perf_counter_ns() - start)
        if isinstance(result, ExecutionFailure) or not np.array_equal(result, expected):
            raise ValueError(f"unexpected synthetic result: {result}")
    median, p95 = np.percentile(durations, [50, 95], method="linear") / 1000
    return float(median), float(p95)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/dsl_objects"))
    args = parser.parse_args()

    cv2.setNumThreads(1)
    provenance = configuration(
        solver={"dsl_schema": 1, "segmentation": SEGMENTATION},
        execution={
            "split": "synthetic", "opencv": cv2.__version__, "opencv_threads": cv2.getNumThreads(),
            "warmup": WARMUP, "samples": SAMPLES, "clock": "perf_counter_ns", "percentile_method": "NumPy linear",
            "scope": "execute only, including intermediate validation and any requested perception",
        },
        budgets={},
    )
    del provenance["data"]  # The synthetic program suite does not use an ARC split.

    rows = []
    for fixture, grid, object_count in fixtures():
        scene = extract_scene(grid, **SEGMENTATION)
        if len(scene.objects) != object_count:
            raise ValueError(f"unexpected object count in {fixture} fixture")
        for pipeline, program, expected in cases(grid):
            median, p95 = measure(program, grid, expected)
            rows.append({
                "fixture": fixture, "grid_shape": grid.shape, "object_count": object_count,
                "pipeline": pipeline, "program": json.loads(program.to_json()), "samples": SAMPLES,
                "median_us": median, "p95_us": p95,
            })
            print(f"{fixture:>6}  {pipeline:<18}  median {median:9.2f} us  P95 {p95:9.2f} us")

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid4().hex[:12]
    report = {"schema_version": 1, "run_id": run_id, "provenance": provenance, "results": rows}
    destination = args.output_dir / run_id
    destination.mkdir(parents=True, exist_ok=False)
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    (destination / "results.json").write_text(payload, encoding="utf-8")
    print(f"Saved report in {destination}")


if __name__ == "__main__":
    main()
