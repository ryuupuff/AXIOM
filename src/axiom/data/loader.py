"""Read ARC-AGI-1 training records and expose only solver-visible data."""

import json
from pathlib import Path

from .models import Demonstration, Grid, LabeledTask, SolverTask
from .validation import validate_grid


def _parse_pairs(value: object, section: str) -> list[tuple[Grid, Grid]]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{section} must be a nonempty list")

    pairs = []
    for index, pair in enumerate(value):
        location = f"{section}[{index}]"
        if not isinstance(pair, dict) or pair.keys() != {"input", "output"}:
            raise ValueError(f"{location} must contain exactly input and output")
        source = validate_grid(pair["input"], f"{location}.input")
        target = validate_grid(pair["output"], f"{location}.output")
        pairs.append((source, target))
    return pairs


def _parse_labeled_task(record: object) -> LabeledTask:
    if not isinstance(record, dict) or not {"train", "test"} <= record.keys():
        raise ValueError("task must contain train and test")
    # Two ARC-AGI-1 training records include a name. Never pass it to the solver.
    if record.keys() - {"train", "test", "name"}:
        raise ValueError("unexpected task field")
    if "name" in record and not isinstance(record["name"], str):
        raise ValueError("task name must be a string")

    train = _parse_pairs(record["train"], "train")
    test = _parse_pairs(record["test"], "test")
    task = SolverTask(
        demonstrations=tuple(Demonstration(x, y) for x, y in train),
        test_inputs=tuple(x for x, _ in test),
    )
    return LabeledTask(task, tuple(y for _, y in test))


def load_training_tasks(dataset_root: Path) -> dict[str, SolverTask]:
    """Load data/training under the ARC repository root, in task ID order."""
    training = dataset_root / "data" / "training"
    if not training.is_dir():
        raise FileNotFoundError(f"Missing ARC training directory: {training}")

    tasks = {}
    for path in sorted(training.glob("*.json"), key=lambda item: item.stem):
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Expected a regular training file: {path.name}")
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            tasks[path.stem] = _parse_labeled_task(record).task
        except ValueError as error:
            raise ValueError(f"{path.name}: {error}") from error

    if not tasks:
        raise ValueError(f"No training JSON files found in {training}")
    return tasks
