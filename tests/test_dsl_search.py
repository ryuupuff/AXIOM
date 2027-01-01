"""Synthetic beam search, deterministic budgets and evaluator isolation."""

from dataclasses import replace
from fractions import Fraction
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from axiom.data.models import Demonstration, Grid, LabeledTask, SolverTask
from axiom.dsl import OperationCall, Program, verify_program
from axiom.dsl.candidates import Candidate, CandidateBatch, CandidateLimits
import axiom.dsl.search as search
from axiom.dsl.search import BeamSearchSolver, SearchLimits, grid_similarity, search_programs
from axiom.evaluation import evaluate


def _grid(rows: list[list[int]]) -> Grid:
    return np.array(rows, dtype=np.uint8)


def _rotate_and_recolour() -> tuple[tuple[Demonstration, ...], Program]:
    first = _grid([[0, 0, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0]])
    second = _grid([[1, 0, 0, 0], [1, 1, 0, 0], [0, 0, 1, 0]])
    demos = tuple(Demonstration(grid, 1 - np.rot90(grid)) for grid in (first, second))
    program = Program((
        OperationCall("rotate", quarter_turns=1),
        OperationCall("recolour", mapping=((0, 1), (1, 0))),
    ))
    return demos, program


def test_similarity_penalizes_nonoverlapping_dimensions() -> None:
    target = _grid([[1, 2], [3, 4]])
    assert grid_similarity(target, target) == 1
    assert grid_similarity(_grid([[1, 2, 0]]), target) == Fraction(2, 5)
    assert grid_similarity(_grid([[9], [3], [7]]), target) == Fraction(1, 5)
    assert grid_similarity(_grid([[0, 0], [0, 0]]), target) == 0


def test_beam_can_solve_after_a_step_that_worsens_the_score() -> None:
    demos, expected = _rotate_and_recolour()
    for demo in demos:
        assert grid_similarity(np.rot90(demo.input), demo.output) < grid_similarity(demo.input, demo.output)

    limits = SearchLimits(beam_width=6, max_depth=2, timeout_s=None)
    full = search_programs(demos, limits=limits, trace_events=600)
    assert expected in [solution.program for solution in full.verified]
    assert all(solution.depth == 2 and verify_program(solution.program, demos).accepted for solution in full.verified)
    assert full.stats.max_depth_reached == 2
    greedy = search_programs(demos, limits=replace(limits, beam_width=1), trace_events=600)
    assert not greedy.verified
    assert greedy.stats.pruned > 0


def test_search_infers_an_object_edit_from_intermediate_grids() -> None:
    before = _grid([[0, 1, 0, 0, 0, 0], [0, 1, 1, 0, 0, 0], [0, 0, 0, 0, 3, 0], [0, 0, 0, 0, 0, 0]])
    after = _grid([[0, 0, 0, 0], [0, 1, 1, 0], [0, 0, 1, 0], [0, 0, 0, 0], [0, 0, 3, 0], [0, 0, 0, 0]])
    demos = (Demonstration(before, after),)
    result = search_programs(demos, limits=SearchLimits(max_depth=2, timeout_s=None))
    assert any(
        solution.depth == 2
        and solution.program.steps[0].operation == "transpose"
        and solution.program.steps[-1].operation == "translate_objects"
        for solution in result.verified
    )


def test_verifier_retains_validated_outputs_without_changing_its_json() -> None:
    demos, expected = _rotate_and_recolour()
    partial = Program(expected.steps[:1])
    unretained = verify_program(partial, demos)
    retained = verify_program(partial, demos, retain_outputs=True)
    assert not retained.accepted and not unretained.accepted
    assert all(demo.output is None for demo in unretained.demonstrations)
    assert all(demo.output is not None and not demo.output.flags.writeable for demo in retained.demonstrations)
    assert retained.to_json(include_timing=False) == unretained.to_json(include_timing=False)


def test_depth_zero_and_evaluation_limits() -> None:
    demos, _ = _rotate_and_recolour()
    zero = search_programs(demos, limits=SearchLimits(max_evaluations=0, timeout_s=None), trace_events=5)
    assert zero.stats.termination == "evaluation_limit" and zero.stats.evaluated == 0
    assert zero.trace is not None and zero.trace.events == ()
    root = search_programs(demos, limits=SearchLimits(max_depth=0, timeout_s=None))
    assert root.stats.termination == "depth_limit" and root.stats.evaluated == 1 and not root.verified
    short = search_programs(demos, limits=SearchLimits(max_evaluations=2, timeout_s=None))
    assert short.stats.termination == "evaluation_limit" and short.stats.evaluated == 2
    assert short.stats.max_depth_reached == 1


def test_failed_verification_spends_one_evaluation(monkeypatch: pytest.MonkeyPatch) -> None:
    demos, _ = _rotate_and_recolour()
    crop = Program((OperationCall("crop", top=0, left=0, bottom=30, right=30),))

    def generate(*args: object, **kwargs: object) -> CandidateBatch:
        return CandidateBatch((Candidate(crop, ()),), 0, (), 0, 1, ())

    monkeypatch.setattr(search, "generate_candidates", generate)
    result = search_programs(demos, limits=SearchLimits(max_evaluations=2, timeout_s=None), trace_events=10)
    assert result.stats.termination == "evaluation_limit"
    assert (result.stats.evaluated, result.stats.failed) == (2, 1)
    assert result.trace is not None
    event, = (event for event in result.trace.events if event.action == "rejected")
    assert event.reason == "execution_failure" and event.demonstration_status == ("execution_failure",) * 2


@pytest.mark.parametrize(
    "kwargs",
    [
        {"beam_width": 0}, {"beam_width": True}, {"max_depth": 65}, {"max_depth": -1},
        {"max_evaluations": -1}, {"max_evaluations": True}, {"timeout_s": float("inf")},
        {"timeout_s": float("nan")}, {"timeout_s": 0},
    ],
)
def test_limits_require_finite_valid_settings(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        SearchLimits(**kwargs)


def test_fake_deadline_interrupts_expansion_before_evaluating_a_child(monkeypatch: pytest.MonkeyPatch) -> None:
    demos, _ = _rotate_and_recolour()
    clock_ns = 0
    generate = search.generate_candidates

    def advance(*args: object, **kwargs: object) -> CandidateBatch:
        nonlocal clock_ns
        clock_ns = 1_000_000_000
        return generate(*args, **kwargs)

    monkeypatch.setattr(search, "generate_candidates", advance)
    result = search_programs(demos, trace_events=10, clock=lambda: clock_ns)
    assert result.stats.termination == "timeout"
    assert result.stats.evaluated == 1 and result.stats.expanded == 1
    assert result.stats.evidence_checks == 0 and not result.verified
    assert result.trace is not None
    assert [event.action for event in result.trace.events] == ["scored", "expansion_interrupted"]


def test_fake_deadline_rejects_an_exact_result_completed_after_the_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    demo = Demonstration(_grid([[1]]), _grid([[1]]))
    clock_ns = 0
    verify = search.verify_program

    def advance(*args: object, **kwargs: object):
        nonlocal clock_ns
        verdict = verify(*args, **kwargs)
        assert verdict.accepted
        clock_ns = 1_000_000_001
        return verdict

    monkeypatch.setattr(search, "verify_program", advance)
    result = search_programs((demo,), trace_events=3, clock=lambda: clock_ns)
    assert result.stats.termination == "timeout" and not result.verified
    assert result.stats.evaluated == 1
    assert result.trace is not None and result.trace.events[0].action == "interrupted"


def test_canonical_dedup_ranked_predictions_and_deterministic_trace() -> None:
    demo = Demonstration(_grid([[1, 2], [2, 1]]), _grid([[2, 1], [1, 2]]))
    task = SolverTask((demo,), (_grid([[1, 1, 2], [2, 1, 1]]), _grid([[1, 2]])))
    solver = BeamSearchSolver(SearchLimits(max_depth=1, timeout_s=None))
    first = solver.predict(task, k=3, trace_events=200)
    second = solver.predict(task, k=3, trace_events=200)
    assert first.search.verified == second.search.verified
    assert first.search.stats.duplicates > 0
    assert all(verify_program(solution.program, task.demonstrations).accepted for solution in first.submitted)
    keys = [solution.program.to_json() for solution in first.search.verified]
    assert keys == sorted(set(keys))
    assert first.predictions is not None and [len(values) for values in first.predictions] == [3, 3]
    assert second.predictions is not None
    expected = [tuple(candidate.tobytes() for candidate in values) for values in first.predictions]
    actual = [tuple(candidate.tobytes() for candidate in values) for values in second.predictions]
    assert expected == actual
    assert first.search.trace is not None and second.search.trace is not None
    assert first.search.trace.to_json(include_timing=False) == second.search.trace.to_json(include_timing=False)
    trace = json.loads(first.search.trace.to_json())
    assert trace["schema_version"] == 1 and "termination" in trace["stats"]
    assert any(event["reason"] == "canonical_duplicate" and event["parent_id"] for event in trace["events"])


def test_trace_limit_does_not_change_search_and_empty_demo_abstains() -> None:
    demos, _ = _rotate_and_recolour()
    limits = SearchLimits(max_depth=2, timeout_s=None)
    traced = search_programs(demos, limits=limits, trace_events=1)
    quiet = search_programs(demos, limits=limits)
    assert traced.verified == quiet.verified and traced.stats.evaluated == quiet.stats.evaluated
    assert traced.trace is not None and traced.trace.omitted_events > 0 and len(traced.trace.events) == 1
    solver = BeamSearchSolver(limits)
    empty = solver.predict(SolverTask((), (_grid([[1]]),)))
    assert empty.search.stats.termination == "no_demonstrations" and empty.predictions is None


def test_program_that_fails_on_test_inputs_is_not_submitted() -> None:
    demo = Demonstration(_grid([[1, 1]]), _grid([[2, 2]]))
    solver = BeamSearchSolver(SearchLimits(max_depth=1, timeout_s=None))
    result = solver.predict(SolverTask((demo,), (_grid([[1]]), _grid([[3]]))))
    assert result.search.verified and result.predictions is None and not result.submitted
    assert result.rejected[0][1].code == "operation_not_applicable"


def test_real_candidate_expansion_obeys_the_separate_generation_cap() -> None:
    demos, _ = _rotate_and_recolour()
    limits = SearchLimits(max_depth=1, timeout_s=None, candidate_limits=CandidateLimits(max_evidence_checks=1))
    result = search_programs(demos, limits=limits, trace_events=50)
    assert result.stats.expanded == 1 and result.stats.evidence_checks == 1
    assert result.trace is not None
    expanded, = (event for event in result.trace.events if event.action == "expanded")
    assert "evidence_limit" in expanded.generation_truncation


def test_expected_test_answers_do_not_change_search_or_predictions() -> None:
    demos, _ = _rotate_and_recolour()
    task = SolverTask(demos, (demos[0].input,))
    records = {
        "match": LabeledTask(task, (demos[0].output,)),
        "different": LabeledTask(task, (np.full_like(demos[0].output, 8),)),
    }
    solver = BeamSearchSolver(SearchLimits(max_depth=2, timeout_s=None))
    first, second = (solver.predict(record.task, trace_events=250) for record in records.values())
    assert first.search.trace is not None and second.search.trace is not None
    assert first.search.trace.to_json(include_timing=False) == second.search.trace.to_json(include_timing=False)
    assert first.predictions is not None and second.predictions is not None
    np.testing.assert_array_equal(first.predictions[0][0], second.predictions[0][0])
    report = evaluate(records, solver, k=1)
    assert [result.solved for result in report.results] == [True, False]
    with pytest.raises(TypeError, match="SolverTask"):
        solver.predict(records["match"])


def test_search_benchmark_entry_point(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    subprocess.run(
        [sys.executable, "-B", str(root / "scripts/benchmark_dsl_search.py"),
         "--synthetic-only", "--output-dir", str(tmp_path)],
        cwd=root, check=True, capture_output=True, text=True, timeout=60,
    )
    path, = tmp_path.glob("*/results.json")
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["schema_version"] == 1 and report["development"] is None
    fixture, = report["synthetic"]["cases"]
    assert fixture["solved"] and fixture["reproducible"] and fixture["stats"]["max_depth_reached"] >= 2
