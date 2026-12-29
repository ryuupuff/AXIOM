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


def load_split(
    dataset_root: Path, split: Literal["development", "validation"]
) -> dict[str, SolverTask]:
    """Verify the checkout and parse only the requested partition, in manifest order."""
    if split not in ("development", "validation"):
        raise ValueError("Choose 'development' or 'validation'")

    text = _MANIFEST.read_text(encoding="utf-8")
    if hashlib.sha256(text.encode("utf-8")).hexdigest() != _MANIFEST_SHA256:
        raise ValueError("Split manifest changed. Restore the reviewed file before running.")
    manifest = json.loads(text)
    files = _training_files(dataset_root)
    _verify_checkout(dataset_root, manifest["dataset_revision"])
    expected_ids = set(manifest["development"]) | set(manifest["validation"])
    if files.keys() != expected_ids:
        raise ValueError("Training task IDs do not match the split manifest")

    return {key: _load_training_file(files[key]) for key in manifest[split]}
