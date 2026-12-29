"""Audit the published split without requiring an ARC checkout."""

import json
import random
from pathlib import Path

import pytest

from axiom.data import SolverTask, load_split, splits

MANIFEST = Path(__file__).resolve().parents[1] / "configs/splits/arc_agi_1.json"
REVISION = "399030444e0ab0cc8b4e199870fb20b863846f34"


def test_manifest_reproduces_approved_partition() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert manifest["dataset"] == "ARC-AGI-1"
    assert manifest["dataset_revision"] == REVISION
    assert manifest["seed"] == 42
    assert manifest["development_ratio"] == 0.8
    development, validation = manifest["development"], manifest["validation"]
    assert len(development) == len(set(development)) == 320
    assert len(validation) == len(set(validation)) == 80
    assert set(development).isdisjoint(validation)

    # Reproduce the initial selection for auditing only. Loaders never shuffle.
    ids = sorted(development + validation)
    random.Random(manifest["seed"]).shuffle(ids)
    assert development == sorted(ids[:320])
    assert validation == sorted(ids[320:])


@pytest.mark.parametrize("split", ["development", "validation"])
def test_load_only_selected_files(
    split: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = MANIFEST.read_bytes()
    manifest = json.loads(before)
    selected = manifest[split]
    # Only the requested partition has readable synthetic data.
    record = tmp_path / "sample.json"
    record.write_text(json.dumps({
        "train": [{"input": [[1]], "output": [[2]]}],
        "test": [{"input": [[3]], "output": [[4]]}],
    }), encoding="utf-8")
    files = dict.fromkeys(manifest["validation"] + manifest["development"], tmp_path / "missing")
    files.update(dict.fromkeys(selected, record))
    monkeypatch.setattr(splits, "_training_files", lambda root: files)

    def git(root: Path, *args: str) -> str:
        assert root == tmp_path
        if args == ("rev-parse", "--show-toplevel", "HEAD"):
            return f"{root}\n{REVISION}"
        assert args == ("diff", "--name-only", "HEAD", "--", "data/training")
        return ""

    monkeypatch.setattr(splits, "_git", git)
    tasks = load_split(tmp_path, split)
    assert list(tasks) == selected
    assert all(isinstance(task, SolverTask) for task in tasks.values())
    assert all(not hasattr(task, "expected_outputs") for task in tasks.values())
    tasks.clear()
    assert list(load_split(tmp_path, split)) == selected
    assert MANIFEST.read_bytes() == before


def test_missing_manifest_is_not_regenerated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    missing = tmp_path / "absent.json"
    monkeypatch.setattr(splits, "_MANIFEST", missing)
    with pytest.raises(FileNotFoundError):
        load_split(tmp_path, "development")
    assert not missing.exists()


def test_reject_even_a_balanced_id_swap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    dev, val = manifest["development"], manifest["validation"]
    dev[0], val[0] = val[0], dev[0]
    changed = tmp_path / "changed.json"
    changed.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    monkeypatch.setattr(splits, "_MANIFEST", changed)
    before = changed.read_bytes()
    with pytest.raises(ValueError, match="manifest changed"):
        load_split(tmp_path, "validation")
    assert changed.read_bytes() == before


def test_invalid_split_fails_before_file_access(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="development.*validation"):
        load_split(tmp_path, "evaluation")


def test_wrong_revision_fails_before_parsing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(splits, "_training_files", lambda root: {})
    monkeypatch.setattr(splits, "_git", lambda root, *args: f"{root}\n{'0' * 40}")
    with pytest.raises(ValueError, match=f"revision mismatch: expected {REVISION}"):
        load_split(tmp_path, "development")


def test_reject_changed_training_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    responses = iter([f"{tmp_path}\n{REVISION}", "data/training/changed.json"])
    monkeypatch.setattr(splits, "_git", lambda *args: next(responses))
    with pytest.raises(ValueError, match="Training files differ"):
        splits._verify_checkout(tmp_path, REVISION)


def test_reject_incomplete_training_inventory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    training = tmp_path / "data" / "training"
    training.mkdir(parents=True)
    (training / "unexpected.json").write_text("invalid", encoding="utf-8")
    monkeypatch.setattr(splits, "_verify_checkout", lambda *args: None)
    with pytest.raises(ValueError, match="IDs do not match"):
        load_split(tmp_path, "validation")
