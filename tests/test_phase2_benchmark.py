"""Exercise the benchmark entry point with no dataset access."""

import json
from pathlib import Path
import subprocess
import sys


def test_phase2_synthetic_report_has_scaling_correctness_and_provenance(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    subprocess.run([
        sys.executable, "-B", str(root / "scripts/benchmark_phase2.py"),
        "--synthetic-only", "--output-dir", str(tmp_path),
    ], cwd=root, check=True, capture_output=True, text=True, timeout=120)
    path, = tmp_path.iterdir()
    report = json.loads((path / "results.json").read_text(encoding="utf-8"))
    assert report["schema_version"] == 1 and report["development"] == []
    assert report["provenance"]["execution"]["split"] == "synthetic"
    assert report["provenance"]["execution"]["warmup_passes"] == 1
    assert len(report["scaling"]) == 7
    assert "Synthetic scaling" in (path / "summary.md").read_text(encoding="utf-8")
    for row in report["scaling"]:
        assert row["correctness"]["scenes_checked"] == 2
        assert row["correctness"]["demonstrations_checked"] == 1
        assert row["correctness"]["failures"] == 0
        assert row["latency"]["demonstration_end_to_end"]["samples"] == 3
        assert row["peak_python_tracked_bytes"] > 0
    largest = report["scaling"][-1]
    assert largest["case"].endswith("225-objects")
    assert largest["correctness"]["relationship_pairs_checked"] == 225 * 224
    assert largest["correspondence_counts"]["candidate_pairs"] == 225**2
