"""Measure synthetic program execution and verification with optional trace capture."""

import argparse
from collections.abc import Callable
from datetime import datetime, timezone
from functools import partial
from itertools import product
import json
from pathlib import Path
from time import perf_counter_ns
from uuid import uuid4

import cv2
import numpy as np

from axiom.data.models import Demonstration, Grid
from axiom.dsl import (
    ExecutionRun, OperationCall, Program, VerificationResult, run_program, verify_program,
)
from axiom.dsl.program import MAX_PROGRAM_STEPS, SCHEMA_VERSION
from axiom.dsl.tracing import TRACE_SCHEMA_VERSION
from axiom.evaluation.reporting import configuration

WARMUP = 20
SAMPLES = 100


def fixtures() -> dict[str, tuple[Program, tuple[Demonstration, ...]]]:
    transpose = OperationCall("transpose")
    reflect = OperationCall("reflect", axis="left_right")
    grid_program = Program((transpose, reflect))
    mixed_program = Program((
        transpose,
        OperationCall("extract_objects", background=0, connectivity=4, grouping="same_colour"),
        OperationCall("select_objects", colour=1, shape="single_cell"),
        OperationCall("translate_objects", rows=0, columns=1),
        reflect,
    ))
    grid_demos = []
    mixed_demos = []
    for side, single_cells in ((12, 4), (20, 10), (30, 25)):
        grid = np.zeros((side, side - 2), dtype=np.uint8)
        coordinates = tuple(product(range(1, side - 2, 2), range(1, side - 3, 2)))
        for cell in coordinates[:single_cells]:
            grid[cell] = 1
        grid[-1, -1] = 2
        grid_demos.append(Demonstration(grid, np.fliplr(grid.T)))

        transposed = grid.T
        moved = transposed.copy()
        rows, columns = np.nonzero(transposed == 1)
        moved[rows, columns] = 0
        moved[rows, columns + 1] = 1
        mixed_demos.append(Demonstration(grid, np.fliplr(moved)))
    return {"grid_only": (grid_program, tuple(grid_demos)), "mixed": (mixed_program, tuple(mixed_demos))}


def measure(
    run: Callable[[], ExecutionRun | VerificationResult], expected: Grid, expected_steps: int,
) -> tuple[float, float]:
    durations = []
    for iteration in range(WARMUP + SAMPLES):
        start = perf_counter_ns()
        result = run()
        elapsed = perf_counter_ns() - start
        if result.attempted_steps != expected_steps:
            raise ValueError("synthetic program dispatched an unexpected number of steps")
        if isinstance(result, ExecutionRun):
            if not isinstance(result.outcome, np.ndarray) or not np.array_equal(result.outcome, expected):
                raise ValueError("synthetic execution did not match the fixture output")
        elif not result.accepted:
            raise ValueError(f"synthetic verification failed with {result.rejection_reason}")
        if iteration >= WARMUP:
            durations.append(elapsed)
    median, p95 = np.percentile(durations, [50, 95], method="linear") / 1000
    return float(median), float(p95)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/dsl_verification"))
    args = parser.parse_args()

    cv2.setNumThreads(1)
    provenance = configuration(
        solver={"program_schema": SCHEMA_VERSION, "trace_schema": TRACE_SCHEMA_VERSION},
        execution={
            "split": "synthetic", "opencv": cv2.__version__, "opencv_threads": cv2.getNumThreads(),
            "warmup": WARMUP, "samples": SAMPLES, "clock": "perf_counter_ns", "percentile_method": "NumPy linear",
            "scope": "execution or verification, including trace capture where enabled",
            "excluded": ["fixture creation", "JSON export", "benchmark result checks"],
        },
        budgets={"max_steps": MAX_PROGRAM_STEPS, "max_total_steps": None, "trace_event_limit": MAX_PROGRAM_STEPS},
    )
    del provenance["data"]

    rows = []
    workloads = {}
    for name, (program, demos) in fixtures().items():
        demo = demos[0]
        workloads[name] = {
            "program": json.loads(program.to_json()),
            "input_shapes": [item.input.shape for item in demos],
            "verification_demonstrations": len(demos),
        }
        for trace_events in (None, MAX_PROGRAM_STEPS):
            cases = (
                ("execution", partial(run_program, program, demo.input, trace_events=trace_events), 1),
                ("verification", partial(verify_program, program, demos, trace_events=trace_events), len(demos)),
            )
            for mode, run, grids in cases:
                steps = grids * len(program.steps)
                median, p95 = measure(run, demo.output, steps)
                tracing = trace_events is not None
                rows.append({
                    "workload": name, "mode": mode, "tracing": tracing, "grids": grids,
                    "attempted_steps": steps, "samples": SAMPLES, "median_us": median, "p95_us": p95,
                })
                print(f"{name:>9}  {mode:<12}  trace={tracing!s:<5}  median {median:8.2f} us  P95 {p95:8.2f} us")

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid4().hex[:12]
    report = {
        "schema_version": 1, "run_id": run_id, "provenance": provenance, "workloads": workloads, "results": rows,
    }
    destination = args.output_dir / run_id
    destination.mkdir(parents=True, exist_ok=False)
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    (destination / "results.json").write_text(payload, encoding="utf-8")
    print(f"Saved report in {destination}")


if __name__ == "__main__":
    main()
