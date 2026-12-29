"""Exercise the training interface with small, synthetic labeled records."""

import json
import pickle
from dataclasses import fields
from pathlib import Path

import numpy as np
import pytest

from axiom.data import SolverTask, load_training_tasks
from axiom.data.loader import _parse_labeled_task


def _record() -> dict[str, object]:
    return {
        "train": [{"input": [[0, 1]], "output": [[1], [0]]}],
        "test": [
            {"input": [[2, 3]], "output": [[8], [9]]},
            {"input": [[4]], "output": [[7]]},
        ],
    }


@pytest.fixture
def training(tmp_path: Path) -> Path:
    directory = tmp_path / "data" / "training"
    directory.mkdir(parents=True)
    return directory


def test_training_order_and_multiple_inputs(training: Path, tmp_path: Path) -> None:
    for name in ("bbb", "aaa"):
        (training / f"{name}.json").write_text(json.dumps(_record()), encoding="utf-8")
    (training / "ignore.txt").write_text("invalid", encoding="utf-8")
    (training.parent / "outside.json").write_text("invalid", encoding="utf-8")

    tasks = load_training_tasks(tmp_path)
    assert list(tasks) == ["aaa", "bbb"]
    assert list(load_training_tasks(tmp_path)) == list(tasks)
    task = tasks["aaa"]
    assert isinstance(task, SolverTask)
    (demo,) = task.demonstrations
    np.testing.assert_array_equal(demo.input, [[0, 1]])
    np.testing.assert_array_equal(demo.output, [[1], [0]])
    first, second = task.test_inputs
    np.testing.assert_array_equal(first, [[2, 3]])
    np.testing.assert_array_equal(second, [[4]])


def test_answers_are_only_on_the_labeled_record() -> None:
    labeled = _parse_labeled_task(_record())
    first, second = labeled.expected_outputs
    np.testing.assert_array_equal(first, [[8], [9]])
    np.testing.assert_array_equal(second, [[7]])
    assert "expected_outputs" not in repr(labeled)
    for grid in labeled.task.test_inputs:
        assert not any(np.shares_memory(grid, answer) for answer in labeled.expected_outputs)


def test_solver_view_excludes_answers_and_metadata(training: Path, tmp_path: Path) -> None:
    path = training / "sample.json"
    path.write_text(json.dumps(_record()), encoding="utf-8")
    original = load_training_tasks(tmp_path)["sample"]
    changed = _record()
    changed["name"] = "private hint"
    changed["test"] = [
        {"input": [[2, 3]], "output": [[5]]},
        {"input": [[4]], "output": [[6, 6]]},
    ]
    path.write_text(json.dumps(changed), encoding="utf-8")
    task = load_training_tasks(tmp_path)["sample"]

    assert {field.name for field in fields(task)} == {"demonstrations", "test_inputs"}
    assert not hasattr(task, "expected_outputs")
    assert not hasattr(task, "name")
    assert not hasattr(task, "__dict__")
    assert all(type(grid) is np.ndarray for grid in task.test_inputs)
    assert repr(task) == repr(original)
    # Include even fields that a dataclass could hide from its string representation.
    assert pickle.dumps(task) == pickle.dumps(original)
    for before, after in zip(original.test_inputs, task.test_inputs, strict=True):
        np.testing.assert_array_equal(before, after)


@pytest.mark.parametrize(
    ("record", "message"),
    [
        (None, "train and test"),
        ({"train": []}, "train and test"),
        (_record() | {"extra": 0}, "unexpected task field"),
        (_record() | {"name": 0}, "name must be a string"),
        (_record() | {"train": []}, "train must be a nonempty list"),
        (_record() | {"test": []}, "test must be a nonempty list"),
        (_record() | {"test": {}}, "test must be a nonempty list"),
        (_record() | {"train": [None]}, "train[0]"),
        (_record() | {"test": [{"input": [[1]]}]}, "test[0]"),
        (_record() | {"train": [{"input": [], "output": [[1]]}]}, "train[0].input"),
        (_record() | {"test": [{"input": [[1]], "output": [[False]]}]}, "test[0].output"),
    ],
)
def test_invalid_record_reports_location(
    training: Path, tmp_path: Path, record: object, message: str
) -> None:
    (training / "bad.json").write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError) as error:
        load_training_tasks(tmp_path)
    assert str(error.value).startswith("bad.json: ")
    assert message in str(error.value)


def test_invalid_json(training: Path, tmp_path: Path) -> None:
    (training / "broken.json").write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match=r"broken\.json: .*line 1"):
        load_training_tasks(tmp_path)


def test_missing_or_empty_training_directory(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Missing ARC training directory"):
        load_training_tasks(tmp_path)
    (tmp_path / "data" / "training").mkdir(parents=True)
    with pytest.raises(ValueError, match="No training JSON files"):
        load_training_tasks(tmp_path)
