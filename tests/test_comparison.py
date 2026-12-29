"""Audit the historical transcription and guard comparisons between runs."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from axiom.data.splits import split_metadata
from axiom.evaluation.comparison import compare
from axiom.evaluation.reporting import markdown, score_row

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def reference() -> dict:
    path = ROOT / "benchmarks/references/milestone_1_6.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_milestone_1_6_round_trips_every_published_row(reference: dict) -> None:
    doc = (ROOT / "docs/BASELINES.md").read_text(encoding="utf-8")
    assert reference["config"]["data"] == split_metadata()
    assert reference["config"]["solver"]["git_blob"] in doc
    assert all(value is None for value in reference["config"]["git"].values())
    assert reference["run_id"] is reference["experiment_id"] is None
    assert len(reference["rows"]) == 36
    for split in ("development", "validation"):
        section = doc.split(f"### {split.title()}\n")[1].split("### ")[0]
        original = [line for line in section.splitlines() if line.startswith("| ")][2:]
        rows = [row for row in reference["rows"] if row["split"] == split]
        assert len(rows) == 18 and [score_row(row, compact=True) for row in rows] == original
        for row in rows:
            assert row["results"] is None and not row["resources"]
            assert row["counts"]["failure"] == 0
            assert row["counts"]["coverage"] == row["tasks"] - row["counts"]["abstention"]


def test_order_independent_and_missing_timing_metadata_flagged(reference: dict) -> None:
    del reference["config"]["execution"]["os_version"]
    current = deepcopy(reference)
    current["rows"].reverse()
    result = compare(current, reference)
    assert "Execution" in result["warnings"][0]
    assert len(result["deltas"]) == 36
    for delta in result["deltas"]:
        assert not any(delta["pp"].values()) and not any(delta["latency_us"].values())


def test_explicit_cross_solver_deltas_and_markdown(reference: dict) -> None:
    reference["config"]["execution"]["os_version"] = "test"
    reference["run_id"] = "previous"
    current = deepcopy(reference)
    current["rows"] = [current["rows"][0]]
    current["rows"][0]["solver"] = "future_solver"
    current["rows"][0]["latency_us"]["median"] = 40.40
    comparison = compare(current, reference, reference_solver="combined")
    assert not comparison["warnings"]
    assert comparison["reference"] == "previous"
    delta, = comparison["deltas"]
    assert delta["pp"]["task_accuracy"] == -2.5
    assert delta["pp"]["abstention"] == pytest.approx(2.5)
    assert delta["latency_us"]["median"] == pytest.approx(5)
    current["comparison"] = comparison
    assert "| future_solver | combined | 1 | -2.42 | -2.50 |" in markdown(current)


@pytest.mark.parametrize(("group", "name", "value"), [
    ("hardware", "cpu", "another cpu"), ("hardware", "cpu", None),
    ("execution", "workers", 2), ("execution", "cache", True),
    ("execution", "numpy", "other"), ("execution", "device", "gpu"),
])
def test_latency_warnings_are_present_in_json_and_markdown(reference, group, name, value):
    reference["config"]["execution"]["os_version"] = "test"
    current = deepcopy(reference)
    current["config"][group][name] = value
    current["comparison"] = compare(current, reference)
    warning, = current["comparison"]["warnings"]
    assert group.title() in warning and warning in markdown(current)


@pytest.mark.parametrize(("path", "value"), [
    (("schema_version",), 2),
    (("config", "data", "revision"), "other"),
    (("config", "data", "manifest_sha256"), "other"),
    (("config", "budgets", "timeout_s"), 30),
    (("rows", 0, "split"), "different"),
    (("rows", 0, "k"), 4),
    (("rows", 0, "solver"), "new"),
    (("rows", 0, "grids"), 100),
    (("rows", 0, "rates", "coverage"), 1),
    (("rows", 0, "latency_us", "mean"), float("nan")),
])
def test_incompatible_or_invalid_reports_rejected(reference, path, value):
    current = deepcopy(reference)
    node = current
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    with pytest.raises(ValueError):
        compare(current, reference)
