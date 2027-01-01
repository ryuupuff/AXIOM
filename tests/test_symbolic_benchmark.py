"""Phase 3 benchmark protocol, evidence categories and answer isolation."""

from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pytest

from axiom.data.models import Demonstration, Grid, LabeledTask, SolverTask
from axiom.dsl.candidates import CandidateLimits
from axiom.dsl.execution import replay_trace
from axiom.dsl.program import OperationCall, Program
from axiom.evaluation import evaluate
from axiom.evaluation.models import TaskResult
from axiom.evaluation import symbolic_benchmark as benchmark
from axiom.evaluation.reporting import ROOT, Record
from axiom.evaluation.symbolic_diagnostics import first_missing_extension, representative_trace


def _grid(rows: list[list[int]]) -> Grid:
    return np.array(rows, dtype=np.uint8)


def _signals(**overrides: object) -> Record:
    return {"search": {"termination": "evaluation_limit"}, "area_growth_demos": [],
            "verified_programs": 0, "prediction_rejections": [], **overrides}


@pytest.fixture
def schedule() -> Record:
    return benchmark.read_schedule(ROOT / "configs" / "benchmarks" / "symbolic_phase3.json")


@pytest.fixture
def task() -> SolverTask:
    pattern = _grid([[1, 2], [2, 1]])
    return SolverTask((Demonstration(pattern, _grid([[2, 1], [1, 2]])),),
                      (_grid([[1, 1, 2], [2, 1, 1]]), _grid([[1, 2]])))


def test_task_pass_at_k_requires_all_inputs_and_preserves_independent_ranks(task: SolverTask) -> None:
    a, b = task.test_inputs
    second = _grid([[7]])
    seen = []

    def submit(inputs: SolverTask, *, k: int):
        assert inputs is task and not hasattr(inputs, "expected_outputs")
        seen.append(k)
        return ((a, second), (b,)) if k == 3 else ((a,), (b,))

    labeled = {"multi": LabeledTask(task, (second, b))}
    k3, = evaluate(labeled, submit, k=3).results
    k1, = evaluate(labeled, submit, k=1).results
    assert seen == [3, 1] and k3.first_matches == (2, 1)
    assert k3.passed and not k3.solved and k3.covered
    assert k1.first_matches == (None, 1) and not k1.passed and k1.covered
    assert benchmark.categorize(k3, _signals())["category"] == "ranked_match"
    assert benchmark.categorize(k1, _signals())["category"] == "incorrect_generalization"


def test_failure_categories_keep_evidence_distinct() -> None:
    abstained = TaskResult("id", 0.0, (None,), "abstained", (0,), True)
    assert benchmark.categorize(abstained, _signals()) == {
        "category": "search_exhaustion", "evidence": "evaluation_limit", "cause_established": False,
    }
    assert benchmark.categorize(abstained, _signals(area_growth_demos=[1]))["category"] == "dsl_area_limit"
    rejection = benchmark.categorize(
        abstained, _signals(verified_programs=1, prediction_rejections=["out_of_bounds"]),
    )
    assert rejection["category"] == "no_valid_submission" and rejection["rejection_codes"] == ["out_of_bounds"]
    unresolved = benchmark.categorize(abstained, _signals(search={"termination": "frontier_exhausted"}))
    assert unresolved["category"] == "unresolved"
    result = TaskResult("broken", 0.0, (None,), "solver_error")
    assert benchmark.categorize(result, _signals(area_growth_demos=[0]))["category"] == "execution_failure"


def test_candidate_gap_requires_a_verified_witness() -> None:
    grid = _grid([[1, 2, 3], [4, 5, 6]])
    target = _grid([[5, 6]])
    demos = (Demonstration(grid, target),)
    crop = Program((OperationCall("crop", top=1, left=1, bottom=2, right=3),))
    gap = first_missing_extension(crop, demos, CandidateLimits(max_candidates=0))
    assert gap is not None and gap["step_offset"] == 0
    assert Program.from_json(json.dumps(gap["extension"])) == crop
    assert first_missing_extension(crop, demos, CandidateLimits()) is None
    with pytest.raises(ValueError, match="verified witness"):
        first_missing_extension(Program(()), demos, CandidateLimits())


def test_fixed_work_cache_parity_and_trace_replay(task: SolverTask, schedule: Record) -> None:
    budget = benchmark.Budget("test", 6, 1, 128)
    predictions = {}
    for mode in ("off", "cache"):
        solver = benchmark.solver_for(budget, schedule, mode, None)
        prediction = solver.predict(task, k=3, trace_events=200)
        predictions[mode] = prediction
    assert predictions["off"].predictions is not None
    outcomes = []
    for expected in ((task.test_inputs[0], task.test_inputs[1]), (_grid([[9, 9, 9]]), _grid([[9, 9, 9]]))):
        rows = {}
        for mode, prediction in predictions.items():
            result, = evaluate({"id": LabeledTask(task, expected)}, lambda task, k: prediction.predictions, k=3).results
            rows[mode] = {"rows": [{**asdict(result), "search": asdict(prediction.search.stats),
                                    "prediction_fingerprint": benchmark.predicted_fingerprint(prediction.predictions)}]}
        benchmark.check_cache_equivalence(rows["off"], rows["cache"])
        outcomes.append(rows["off"]["rows"][0]["first_matches"])
    assert outcomes[0] != outcomes[1]
    rows["cache"]["rows"][0]["prediction_fingerprint"] = "mismatch"
    with pytest.raises(ValueError, match="changed fixed-work search"):
        benchmark.check_cache_equivalence(rows["off"], rows["cache"])
    trace = representative_trace(task, predictions["off"])
    assert not any(key in json.dumps(trace) for key in ("expected_outputs", "first_matches", "[9, 9, 9]"))
    for execution in trace["test_execution"]:
        replay = replay_trace(json.dumps(execution))
        assert json.loads(replay.to_json(include_timing=False))["output_grid"] == execution["output_grid"]


def _development(schedule: Record) -> tuple[Record, Record]:
    provenance = {"data": {"revision": "pinned"}, "git": {"source_sha256": "source"},
                  "execution": {"python": "3.11"}}
    sweep = {
        budget["name"]: {"off": {"split": "development", "k": 1, "tasks": 320,
                                 "counts": {"task_accuracy": 8}, "work": {"evaluated": 100}}}
        for budget in schedule["budgets"]
    }
    sweep["width_2"]["off"]["counts"]["task_accuracy"] = 9
    sweep["depth_1"]["off"]["counts"]["task_accuracy"] = 9
    sweep["width_2"]["off"]["work"]["evaluated"] = 99
    report = {"schema_version": 1, "stage": "development", "schedule_sha256": benchmark.digest(schedule),
              "provenance": deepcopy(provenance), "selected_budget": "width_2", "sweep": sweep}
    return provenance, report


@pytest.mark.parametrize("drift", ["source", "data", "execution", "policy", "results", "freeze"])
def test_freeze_rejects_drift_before_any_validation_load(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, schedule: Record, drift: str,
) -> None:
    provenance, report = _development(schedule)
    frozen = benchmark.freeze_record(schedule, provenance, report)
    assert frozen["selected"]["name"] == report["selected_budget"]
    if drift == "source":
        provenance["git"]["source_sha256"] = "changed"
    elif drift == "data":
        provenance["data"]["revision"] = "changed"
    elif drift == "execution":
        provenance["execution"]["python"] = "changed"
    elif drift == "policy":
        schedule["cache"]["entries"] += 1
    elif drift == "results":
        report["sweep"]["depth_1"]["off"]["work"]["evaluated"] += 1
    else:
        frozen["attempts"] = [1]

    def unexpected(*args, **kwargs):
        pytest.fail("opened validation before the freeze matched")

    monkeypatch.setattr(benchmark, "run_case", unexpected)
    with pytest.raises(ValueError):
        benchmark.validate_frozen(tmp_path, schedule, provenance, report, frozen)


def test_freeze_reuses_one_budget_for_all_validation_modes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, schedule: Record,
) -> None:
    provenance, report = _development(schedule)
    report["sweep"]["depth_1"]["off"]["work"]["evaluated"] = 99
    frozen = benchmark.freeze_record(schedule, provenance, report)
    calls = []

    def recorded(dataset, split, mode, k, schedule, budget=None):
        calls.append((split, mode, k, budget.name if budget else None))
        return {"rows": []}

    monkeypatch.setattr(benchmark, "run_case", recorded)
    validated = benchmark.validate_frozen(tmp_path, schedule, provenance, report, frozen)
    assert calls == [
        ("validation", mode, k, None if mode == "baseline" else "width_2")
        for k in (1, 3) for mode in ("baseline", "off", "cache")
    ]
    assert validated["freeze_sha256"] == benchmark.digest(frozen)


def test_json_artifacts_are_exclusive(tmp_path: Path) -> None:
    path = tmp_path / "frozen.json"
    benchmark.write_json(path, {"version": 1})
    with pytest.raises(FileExistsError):
        benchmark.write_json(path, {"version": 2})
    assert json.loads(path.read_text()) == {"version": 1}
