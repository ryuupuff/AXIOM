"""Synthetic composition, replay, execution limits, and evaluator integration."""

from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from axiom.data.models import Demonstration, Grid, LabeledTask, SolverTask
from axiom.dsl import (
    OPERATION_REGISTRY,
    ExecutionFailure,
    ExecutionLimits,
    FixedProgramSolver,
    OperationCall,
    Program,
    ProgramComplexity,
    VerificationLimits,
    execute,
    replay_trace,
    run_program,
    verify_program,
)
import axiom.dsl.execution as execution
from axiom.evaluation import evaluate


def _grid(rows: list[list[int]]) -> Grid:
    return np.array(rows, dtype=np.uint8)


@pytest.fixture
def mixed() -> tuple[Program, Grid, Grid]:
    program = Program((
        OperationCall("transpose"),
        OperationCall("extract_objects", background=0, connectivity=4, grouping="same_colour"),
        OperationCall("select_objects", colour=1, shape="single_cell"),
        OperationCall("translate_objects", rows=0, columns=1),
        OperationCall("reflect", axis="left_right"),
    ))
    return program, _grid([[0, 1, 0, 0], [2, 0, 1, 0], [0, 0, 0, 0]]), _grid([
        [0, 2, 0], [0, 1, 0], [1, 0, 0], [0, 0, 0],
    ])


def test_mixed_program_complexity_and_validated_trace_replay(mixed: tuple[Program, Grid, Grid]) -> None:
    program, grid, expected = mixed
    canonical = program.to_json()
    assert program.complexity() == ProgramComplexity(5, len(canonical), 1, 1)
    assert Program.from_json(canonical).to_json() == canonical
    np.testing.assert_array_equal(execute(program, grid), expected)

    run = run_program(program, grid, trace_events=5)
    assert isinstance(run.outcome, np.ndarray) and not run.outcome.flags.writeable
    assert run.attempted_steps == 5
    np.testing.assert_array_equal(run.outcome, expected)
    trace = run.trace
    assert trace is not None and not trace.truncated
    record = json.loads(trace.to_json())
    assert record["schema_version"] == 1
    assert record["input_grid"] == grid.tolist()
    assert record["output_grid"] == expected.tolist()
    steps = record["events"]
    assert [event["step_index"] for event in steps] == [0, 1, 2, 3, 4]
    assert [event["output_type"] for event in steps] == ["grid", "scene", "selection", "grid", "grid"]
    assert steps[0]["grid"] == grid.T.tolist()
    assert steps[1]["object_count"] == 3
    assert steps[2]["selected_indices"] == [1, 2]
    assert steps[3]["parameters"] == {"columns": 1, "rows": 0}
    assert steps[4]["grid"] == expected.tolist()
    assert all(event["elapsed_ns"] >= 0 and event["failure"] is None for event in steps)
    assert record["elapsed_ns"] >= sum(event["elapsed_ns"] for event in steps)

    round_trip = json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
    assert round_trip == trace.to_json()
    grid[:, :] = 9  # Captured values must survive caller-side mutation.
    replayed = replay_trace(round_trip)
    assert trace.to_json(include_timing=False) == replayed.to_json(include_timing=False)


@pytest.mark.parametrize("event_limit", [0, 1, 4])
def test_trace_limit_preserves_terminal_failure(event_limit: int, mixed: tuple[Program, Grid, Grid]) -> None:
    program, grid, _ = mixed
    move = OperationCall("translate_objects", rows=0, columns=3)
    broken = Program((*program.steps[:3], move, *program.steps[4:]))
    run = run_program(broken, grid, trace_events=event_limit)
    assert isinstance(run.outcome, ExecutionFailure) and run.outcome.code == "canvas_boundary"
    assert run.attempted_steps == 4
    trace = run.trace
    assert trace is not None and trace.failure == run.outcome and trace.output_grid is None
    assert trace.truncated == (event_limit < 4)
    assert len(trace.events) == event_limit
    if event_limit == 4:
        assert trace.events[-1].failure == run.outcome and trace.events[-1].grid is None
    assert replay_trace(trace.to_json()).to_json(include_timing=False) == trace.to_json(include_timing=False)


def test_per_program_limit_previews_first_disallowed_step(mixed: tuple[Program, Grid, Grid]) -> None:
    program, grid, expected = mixed
    np.testing.assert_array_equal(execute(program, grid, limits=ExecutionLimits(5)), expected)
    run = run_program(program, grid, limits=ExecutionLimits(4), trace_events=64)
    assert isinstance(run.outcome, ExecutionFailure)
    assert (run.outcome.code, run.outcome.step_index, run.outcome.operation) == ("step_limit", 4, "reflect")
    assert run.attempted_steps == 0
    assert run.trace is not None and run.trace.events == () and not run.trace.truncated
    assert replay_trace(run.trace.to_json()).failure == run.outcome
    np.testing.assert_array_equal(execute(Program(), grid, limits=ExecutionLimits(0)), grid)


@pytest.mark.parametrize("value", [-1, 65, True, 1.0])
def test_bad_step_and_trace_limits_are_rejected(value: object) -> None:
    with pytest.raises(ValueError, match="max_steps"):
        ExecutionLimits(value)
    with pytest.raises(ValueError, match="trace_events"):
        run_program(Program(), _grid([[1]]), trace_events=value)
    with pytest.raises(ValueError, match="trace_events"):
        verify_program(Program(), (), trace_events=value)


@pytest.mark.parametrize("value", [-1, True, 1.0])
def test_bad_total_budget_is_rejected(value: object) -> None:
    with pytest.raises(ValueError, match="max_total_steps"):
        VerificationLimits(max_total_steps=value)


@pytest.mark.parametrize("output_kind", ["invalid_grid", "raised"])
def test_execution_failure_traces_only_publish_validated_values(
    monkeypatch: pytest.MonkeyPatch, output_kind: str,
) -> None:
    program = Program((OperationCall("identity"), OperationCall("transpose")))

    def faulty_operation(grid: Grid) -> Grid:
        if output_kind == "raised":
            raise RuntimeError("private exception detail")
        return np.array([[256]], dtype=np.uint16)

    def must_not_run(grid: Grid) -> Grid:
        pytest.fail("interpreter dispatched a step after a failure")

    registry = dict(OPERATION_REGISTRY)
    registry["identity"] = replace(registry["identity"], apply=faulty_operation)
    registry["transpose"] = replace(registry["transpose"], apply=must_not_run)
    monkeypatch.setattr(execution, "OPERATION_REGISTRY", registry)
    run = run_program(program, _grid([[1]]), trace_events=2)
    assert isinstance(run.outcome, ExecutionFailure)
    expected_code = "operation_error" if output_kind == "raised" else "invalid_intermediate_grid"
    assert (run.outcome.code, run.outcome.step_index, run.attempted_steps) == (expected_code, 0, 1)
    assert run.trace is not None and run.trace.events[0].grid is None
    assert run.trace.output_grid is None
    assert b"private exception detail" not in run.trace.to_json()


@pytest.mark.parametrize("payload", [b"\xff", b"{}", b'{"schema_version":1}', b"[" * 1500, b" " * 262145])
def test_malformed_replay_inputs_are_rejected(payload: bytes) -> None:
    with pytest.raises(ValueError):
        replay_trace(payload)


def test_verifier_visits_all_demonstrations_and_classifies_mismatches() -> None:
    program = Program((OperationCall("transpose"),))
    grid = _grid([[1, 2, 3]])
    demos = (
        Demonstration(grid, grid),
        Demonstration(grid, grid.T),
        Demonstration(grid, _grid([[1], [4], [3]])),
    )
    result = verify_program(program, demos, trace_events=1)
    assert not result.accepted and result.rejection_reason == "shape_mismatch"
    assert result.attempted_steps == 3
    assert [demo.status for demo in result.demonstrations] == ["shape_mismatch", "match", "cell_mismatch"]
    assert result.demonstrations[0].expected_shape == (1, 3)
    assert result.demonstrations[0].actual_shape == (3, 1)
    assert result.demonstrations[2].mismatched_cells == 1
    assert all(demo.trace is not None and demo.elapsed_ns is not None for demo in result.demonstrations)
    late = verify_program(program, demos[1:])
    assert late.rejection_reason == "cell_mismatch" and late.attempted_steps == 2
    assert not verify_program(program, ()).accepted


def test_every_demo_must_match_at_the_exact_budget_boundary(mixed: tuple[Program, Grid, Grid]) -> None:
    program, grid, expected = mixed
    demos = (Demonstration(grid, expected),) * 2
    exact = verify_program(program, demos, limits=VerificationLimits(max_total_steps=10))
    assert exact.accepted and exact.attempted_steps == 10
    short = verify_program(program, demos, limits=VerificationLimits(max_total_steps=9), trace_events=0)
    assert short.rejection_reason == "budget_exhausted" and short.attempted_steps == 5
    assert [demo.status for demo in short.demonstrations] == ["match", "budget_exhausted"]
    assert short.demonstrations[1].trace is None


def test_failed_demonstration_charges_actual_steps_and_preserves_later_verification() -> None:
    program = Program((OperationCall("recolour", mapping=((1, 2),)), OperationCall("identity")))
    demos = (Demonstration(_grid([[0]]), _grid([[2]])), Demonstration(_grid([[1]]), _grid([[2]])))
    result = verify_program(program, demos, limits=VerificationLimits(max_total_steps=3))
    assert result.rejection_reason == "execution_failure"
    assert result.attempted_steps == 3
    assert [demo.status for demo in result.demonstrations] == ["execution_failure", "match"]
    assert [demo.attempted_steps for demo in result.demonstrations] == [1, 2]
    assert result.demonstrations[0].failure == ExecutionFailure(
        "operation_not_applicable", "the grid contains an unmapped colour", 0, "recolour",
    )


def test_private_answers_affect_only_the_existing_evaluator(mixed: tuple[Program, Grid, Grid]) -> None:
    program, grid, expected = mixed
    task = SolverTask((Demonstration(grid, expected),) * 2, (grid, grid))
    records = {
        "matching": LabeledTask(task, (expected, expected)),
        "different": LabeledTask(task, (expected, np.zeros_like(expected))),
    }
    solver = FixedProgramSolver(program)
    runs = [solver.predict(record.task, trace_events=5) for record in records.values()]
    for run in runs:
        predictions = run.predictions
        assert predictions is not None and len(predictions) == 2
        for candidates in predictions:
            assert len(candidates) == 1
            np.testing.assert_array_equal(candidates[0], expected)
    assert runs[0].verification.to_json(include_timing=False) == runs[1].verification.to_json(include_timing=False)
    for first, second in zip(runs[0].test_runs, runs[1].test_runs, strict=True):
        assert first.trace is not None and second.trace is not None
        assert first.trace.to_json(include_timing=False) == second.trace.to_json(include_timing=False)

    report = evaluate(records, solver, k=2)
    assert [result.solved for result in report.results] == [True, False]
    assert report.task_accuracy == 0.5
    with pytest.raises(TypeError, match="SolverTask"):
        solver.predict(records["matching"])


def test_rejected_demo_or_failed_test_causes_abstention() -> None:
    program = Program((OperationCall("recolour", mapping=((1, 2),)),))
    solver = FixedProgramSolver(program)
    bad_demo = SolverTask((Demonstration(_grid([[1]]), _grid([[3]])),), (_grid([[1]]),))
    rejected = solver.predict(bad_demo, trace_events=1)
    assert rejected.predictions is None and rejected.test_runs == ()

    bad_test = SolverTask((Demonstration(_grid([[1]]), _grid([[2]])),), (_grid([[1]]), _grid([[0]])))
    prediction = solver.predict(bad_test, trace_events=1)
    assert prediction.verification.accepted and prediction.predictions is None
    assert isinstance(prediction.test_runs[-1].outcome, ExecutionFailure)
    assert evaluate({"task": LabeledTask(bad_test, (_grid([[2]]), _grid([[0]])))}, solver).results[0].abstained


def test_verification_benchmark_entry_point(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    subprocess.run(
        [sys.executable, "-B", str(root / "scripts/benchmark_dsl_verification.py"), "--output-dir", str(tmp_path)],
        cwd=root, check=True, capture_output=True, text=True, timeout=60,
    )
    path, = tmp_path.glob("*/results.json")
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["schema_version"] == 1 and report["provenance"]["execution"]["split"] == "synthetic"
    assert len(report["results"]) == 8
    assert {(row["workload"], row["mode"], row["tracing"]) for row in report["results"]} == {
        (program, mode, tracing)
        for program in ("grid_only", "mixed")
        for mode in ("execution", "verification")
        for tracing in (False, True)
    }
    for row in report["results"]:
        assert row["samples"] == 100 and row["p95_us"] >= row["median_us"] > 0
        assert row["grids"] == (3 if row["mode"] == "verification" else 1)
