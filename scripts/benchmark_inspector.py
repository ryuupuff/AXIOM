"""Time the rendered Inspector and its lazy analyses on pinned development tasks."""

import json
from pathlib import Path
from time import perf_counter_ns

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from axiom.data import load_split
from axiom.evaluation.reporting import configuration
from axiom.explorer import DatasetExplorer

SAMPLE_TASKS = 24


def _stats(values: list[int]) -> dict[str, int | float]:
    milliseconds = np.asarray(values) / 1_000_000
    return {
        "samples": len(values), "median_ms": float(np.median(milliseconds)),
        "p95_ms": float(np.percentile(milliseconds, 95)),
    }


def _time(values: list[int], action, *args) -> None:
    start = perf_counter_ns()
    action(*args)
    values.append(perf_counter_ns() - start)


def main() -> None:
    plt.switch_backend("Agg")
    tasks = load_split(Path("datasets/ARC-AGI"), "development")
    selected = {key: tasks[key] for key in sorted(tasks)[:SAMPLE_TASKS]}
    explorer = DatasetExplorer(selected, inspect=True)
    inspector = explorer.inspector
    assert inspector is not None
    samples = {key: [] for key in (
        "first_display", "cached_redraw", "selected_relationships", "demonstration_correspondence",
    )}
    for key, task in selected.items():
        # Agg draw_idle draws synchronously. Use the first demonstration of each task.
        _time(samples["first_display"], inspector.set_task, key, task)
        _time(samples["cached_redraw"], inspector.redraw)
        if inspector.scenes[0].objects:
            _time(samples["selected_relationships"], inspector._relationships, (0, 0))
        if len(inspector.scenes) == 2:
            _time(samples["demonstration_correspondence"], inspector._correspondence)
    cfg = configuration(
        solver={},
        execution={
            "split": "development", "sample": "first demonstration of the first 24 sorted tasks",
            "backend": mpl.get_backend(), "canvas_pixels": list(explorer.figure.canvas.get_width_height()),
            "matplotlib": mpl.__version__, "connectivity": 4, "grouping": "same_colour",
            "background": "unique border mode, ties include every cell", "initial_overlays": ["boxes"],
        },
        budgets={},
    )
    report = {key: cfg[key] for key in ("data", "git", "hardware", "execution")}
    report["results"] = {key: _stats(values) for key, values in samples.items()}
    print(json.dumps(report, indent=2, allow_nan=False))
    plt.close(explorer.figure)


if __name__ == "__main__":
    main()
