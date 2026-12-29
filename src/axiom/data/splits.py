"""Read the fixed ARC-AGI-1 experiment partitions. Never generate them on load."""

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Literal

from .loader import _load_training_file, _training_files
from .models import SolverTask

_MANIFEST = Path(__file__).resolve().parents[3] / "configs/splits/arc_agi_1.json"
# Pin the reviewed file, including its metadata. read_text normalizes Git's CRLF.
_MANIFEST_SHA256 = "b24753c74033f921861b66a85e689d8a716b5cb4c9b760ccd2462c72bf3b0f3d"
Split = Literal["development", "validation"]


def _git(root: Path, *args: str) -> str:
    try:
        result = subprocess.run(
            ["git", "--no-optional-locks", "-C", str(root), *args],
            check=True, capture_output=True, text=True, encoding="utf-8",
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError(
            f"Cannot verify dataset at {root}. Check Git and the checkout."
        ) from error
    return result.stdout.strip()


def _verify_checkout(root: Path, expected: str) -> None:
    repo, actual = _git(root, "rev-parse", "--show-toplevel", "HEAD").splitlines()
    if Path(repo) != root.resolve():
        raise ValueError(f"Expected an independent dataset Git checkout at {root}")
    if actual != expected:
        raise ValueError(f"Dataset revision mismatch: expected {expected}, found {actual}")
    if _git(root, "diff", "--name-only", "HEAD", "--", "data/training"):
        raise ValueError("Training files differ from the dataset Git revision")


def _read_manifest() -> dict:
    text = _MANIFEST.read_text(encoding="utf-8")
    if hashlib.sha256(text.encode("utf-8")).hexdigest() != _MANIFEST_SHA256:
        raise ValueError("Split manifest changed. Restore the reviewed file before running.")
    return json.loads(text)


def split_metadata() -> dict[str, str | int]:
    """Identify the reviewed partitions without copying task data into reports."""
    manifest = _read_manifest()
    return {
        "dataset": manifest["dataset"],
        "revision": manifest["dataset_revision"],
        "manifest_sha256": _MANIFEST_SHA256,
        "split_seed": manifest["seed"],
    }


def _split_files(dataset_root: Path, split: Split) -> dict[str, Path]:
    """Apply the same manifest and checkout checks for inspection and scoring."""
    if split not in ("development", "validation"):
        raise ValueError("Choose 'development' or 'validation'")

    manifest = _read_manifest()
    files = _training_files(dataset_root)
    _verify_checkout(dataset_root, manifest["dataset_revision"])
    expected_ids = set(manifest["development"]) | set(manifest["validation"])
    if files.keys() != expected_ids:
        raise ValueError("Training task IDs do not match the split manifest")

    return {key: files[key] for key in manifest[split]}


def load_split(dataset_root: Path, split: Split) -> dict[str, SolverTask]:
    """Return only solver-visible data, in manifest order."""
    files = _split_files(dataset_root, split)
    return {key: _load_training_file(path) for key, path in files.items()}
