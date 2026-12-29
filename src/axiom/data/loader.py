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


def _training_files(dataset_root: Path) -> dict[str, Path]:
    """Index training files without reading any task contents."""
    training = dataset_root / "data" / "training"
    if training.resolve() != dataset_root.resolve() / "data" / "training":
        raise ValueError("Training directory must not redirect to another location")
    if not training.is_dir():
        raise FileNotFoundError(f"Missing ARC training directory: {training}")

    files = {}
    for path in sorted(training.glob("*.json"), key=lambda item: item.stem):
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Expected a regular training file: {path.name}")
        files[path.stem] = path

    if not files:
        raise ValueError(f"No training JSON files found in {training}")
    return files


def _read_labeled_file(path: Path) -> LabeledTask:
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        return _parse_labeled_task(record)
    except ValueError as error:
        raise ValueError(f"{path.name}: {error}") from error


def _load_training_file(path: Path) -> SolverTask:
    return _read_labeled_file(path).task


def load_training_tasks(dataset_root: Path) -> dict[str, SolverTask]:
    """Load the entire training set for inspection. Use load_split for experiments."""
    files = _training_files(dataset_root)
    return {key: _load_training_file(path) for key, path in files.items()}
