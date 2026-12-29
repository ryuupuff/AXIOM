"""Report generation requires only synthetic task data and the reviewed manifest."""

import json
from pathlib import Path

import numpy as np
import pytest

from axiom.data.loader import _parse_labeled_task
from axiom.evaluation import evaluate, reporting
from axiom.evaluation.reporting import configuration, make_report, markdown, summarize, write_report


def _row() -> dict:
    record = _parse_labeled_task({
        "train": [{"input": [[2]], "output": [[4]]}],
        "test": [{"input": [[1]], "output": [[7]]}, {"input": [[3]], "output": [[8]]}],
    })
    a, b = np.array([[7]]), np.array([[8]])
    actions = iter([
        [[a], [b]], [[b, a], [b]], [[a], [a]], [[a], []],
        [[None, a], [b]], [[None], []], None, RuntimeError("private message"),
    ])

    def solver(task, *, k):
        action = next(actions)
        if isinstance(action, Exception):
            raise action
        return action

    result = evaluate({str(i): record for i in range(8)}, solver, k=2)
    return summarize("validation", "demo", result, resources={"search_nodes": 12, "cost_usd": None})


def test_partial_abstention_failure_and_coverage_are_distinct() -> None:
    row = _row()
    assert row["grids"] == 16 and row["tasks"] == 8
    assert row["counts"] == {
        "grid_accuracy": 6, "task_accuracy": 1, "pass_at_k": 3,
        "coverage": 4, "abstention": 3, "failure": 3,
    }
    assert row["rates"]["grid_accuracy"] == 6 / 16
    assert row["rates"]["coverage"] == 0.5
    assert row["resources"]["valid_candidates"] == 10
    assert row["results"][4]["first_matches"] == (2, 1)
    assert row["results"][5]["issue"] == "invalid_output" and row["results"][5]["abstained"]


def test_artifacts_round_trip_and_never_overwrite(tmp_path: Path) -> None:
    report = make_report({}, [_row()])
    directory = write_report(report, tmp_path)
    assert directory == tmp_path / report["experiment_id"] / report["run_id"]
    raw = (directory / "results.json").read_text(encoding="utf-8")
    saved = json.loads(raw)
    assert saved["schema_version"] == 1
    assert set(saved["rows"][0]["results"][0]) == {
        "task_id", "latency_ms", "issue", "first_matches", "valid_candidates", "abstained",
    }
    summary = (directory / "summary.md").read_text(encoding="utf-8")
    assert summary == markdown(saved)
    assert "private message" not in raw + summary
    assert "search_nodes" in summary and "cost_usd" in summary
    assert "| - | 12 | 10 |" in summary
    assert "1/8 (12.50%)" in summary and "4/8 (50.00%)" in summary
    assert "solver_error 7" in summary and "miss 2" in summary and "abstained 3" in summary
    with pytest.raises(FileExistsError):
        write_report(report, tmp_path)
    assert (directory / "results.json").read_text(encoding="utf-8") == raw


@pytest.mark.parametrize("status", ["", " M tracked.py", "?? untracked.py"])
def test_git_provenance_and_experiment_identity(monkeypatch, status: str) -> None:
    monkeypatch.setattr(reporting, "_git", lambda *args: "rev" if args[0] == "rev-parse" else status)
    config = configuration({"seed": 42}, {"workers": 1}, {"timeout_s": None})
    assert config["git"]["revision"] == "rev"
    assert config["git"]["working_tree"] == ("dirty" if status else "clean")
    assert len(config["git"]["source_sha256"]) == 64
    assert "tracked.py" not in repr(config)
    row = _row()
    original = make_report(config, [row])
    repeat = make_report(dict(reversed(config.items())), [_row()])
    assert original["experiment_id"] == repeat["experiment_id"]
    assert original["run_id"] != repeat["run_id"]
    for key, value in (("k", 3), ("solver", "other"), ("split", "development")):
        assert make_report(config, [{**row, key: value}])["experiment_id"] != original["experiment_id"]
    changed = {**config, "solver": {"seed": 43}}
    assert make_report(changed, [row])["experiment_id"] != original["experiment_id"]


def test_invalid_reports_do_not_leave_artifacts(tmp_path: Path) -> None:
    row = _row()
    with pytest.raises(ValueError):
        make_report({}, [row, row])
    row["resources"]["cost_usd"] = float("nan")
    with pytest.raises(ValueError):
        write_report(make_report({}, [row]), tmp_path)
    assert not list(tmp_path.iterdir())
