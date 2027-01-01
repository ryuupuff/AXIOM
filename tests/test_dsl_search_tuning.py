"""Optional search optimizations, memory bounds, and evaluator isolation."""

from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from axiom.data.models import Demonstration, Grid, LabeledTask, SolverTask
from axiom.dsl import ExecutionFailure, ExecutionLimits, OperationCall, Program, execute, run_program
from axiom.dsl.candidates import Candidate, CandidateBatch, generate_candidates
from axiom.dsl.execution import DispatchStats
from axiom.dsl.memo import TaskCache, grid_key
from axiom.dsl.search import BeamSearchSolver, SearchLimits, search_programs
from axiom.dsl.search_tuning import PerceptionGuide, SearchOptions, sound_key, state_bucket
from axiom.evaluation import evaluate
from axiom.perception import correspondence, relationships


def _grid(rows: list[list[int]]) -> Grid:
    return np.array(rows, dtype=np.uint8)


def _mixed() -> tuple[Demonstration, ...]:
    grid = _grid([[0, 0, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0]])
    return (Demonstration(grid, 1 - np.rot90(grid)),)


def test_lru_order_and_byte_limits_and_immutable_values() -> None:
    grid = _grid([[1, 2], [3, 4]])
    cache = TaskCache(2, 4096)
    cache.put("test", 1, grid)
    cache.put("test", 2, grid)
    restored = cache.get("test", 1)
    assert isinstance(restored, np.ndarray)
    grid[0, 0] = 9
    np.testing.assert_array_equal(restored, [[1, 2], [3, 4]])
    with pytest.raises(ValueError):
        restored.setflags(write=True)
    cache.put("test", 3, grid)
    assert cache.get("test", 2) is None and cache.get("test", 1) is restored
    assert cache.report().peak_entries == 2 and cache.report().evictions == 1

    one = TaskCache(5, 4096)
    one.put("test", 1, grid)
    single = one.report().peak_bytes
    byte_limited = TaskCache(5, single)
    byte_limited.put("test", 1, grid)
    byte_limited.put("test", 2, grid)
    byte_limited.put("test", 3, np.zeros((30, 30), dtype=np.uint8))
    assert byte_limited.get("test", 1) is None and byte_limited.get("test", 2) is not None
    report = byte_limited.report()
    assert report.peak_entries == 1 and report.peak_bytes == single
    assert report.evictions == report.uncached == 1


def test_scene_keys_include_grid_shape_and_segmentation_and_task_scope() -> None:
    row = _grid([[1, 0]])
    col = row.T.copy()
    assert row.tobytes() == col.tobytes() and grid_key(row) != grid_key(col)
    cache = TaskCache(512, 8 * 1024 * 1024)
    scene = cache.scene(row, background=0, connectivity=4, grouping="same_colour")
    assert cache.scene(row.copy(), background=0, connectivity=4, grouping="same_colour") is scene
    assert cache.scene(col, background=0, connectivity=4, grouping="same_colour") is not scene
    assert cache.scene(row, background=1, connectivity=8, grouping="foreground") is not scene
    assert cache.report().hits == {"scene": 1}
    assert cache.report().misses == {"scene": 3}
    cold = TaskCache(512, 8 * 1024 * 1024)
    assert cold.scene(row, background=0, connectivity=4, grouping="same_colour") is not scene
    assert cold.report().hits == {}


def test_prefix_reuse_preserves_validation_failures_and_execution_limits() -> None:
    cache = TaskCache(512, 8 * 1024 * 1024)
    grid = _grid([[1, 0, 2], [3, 0, 4]])
    prefix = (OperationCall("transpose"), OperationCall("reflect", axis="top_bottom"))
    first = run_program(Program(prefix), grid, cache=cache)
    assert first.attempted_steps == 2
    dispatch = DispatchStats()
    extended = Program((*prefix, OperationCall("crop", top=0, left=0, bottom=30, right=30)))
    expected = run_program(extended, grid)
    actual = run_program(extended, grid, cache=cache, dispatch=dispatch)
    assert isinstance(actual.outcome, ExecutionFailure) and actual.outcome == expected.outcome
    assert actual.outcome.step_index == 2 and actual.attempted_steps == expected.attempted_steps == 3
    assert dispatch.operations == 1 and cache.report().hits["prefix"] == 1
    blocked = run_program(Program(prefix), grid, cache=cache, limits=ExecutionLimits(max_steps=1))
    assert isinstance(blocked.outcome, ExecutionFailure) and blocked.outcome.code == "step_limit"
    assert blocked.attempted_steps == 0


def test_guarded_grid_operations_reuse_results_without_skipping_logical_steps() -> None:
    grid = _grid([[1, 0], [2, 3]])
    rotate = OperationCall("rotate", quarter_turns=1)
    reflect = OperationCall("reflect", axis="left_right")
    cache = TaskCache(512, 8 * 1024 * 1024)
    run_program(Program((rotate,)), grid, cache=cache)
    dispatch = DispatchStats()
    program = Program((rotate, reflect))
    expected = run_program(program, grid)
    actual = run_program(program, grid, cache=cache, dispatch=dispatch)
    np.testing.assert_array_equal(actual.outcome, expected.outcome)
    assert actual.attempted_steps == 2 and dispatch.operations == 1
    assert cache.report().hits["operation"] == 1
    traced = run_program(program, grid, cache=cache, trace_events=2)
    assert traced.trace is not None and len(traced.trace.events) == 2


def test_cache_only_preserves_candidate_generation_and_beam_decisions() -> None:
    demos = _mixed()
    limits = SearchLimits(max_depth=2, timeout_s=None)
    plain = search_programs(demos, limits=limits, trace_events=500)
    cached = search_programs(demos, limits=limits, options=SearchOptions(caching=True), trace_events=500)
    assert plain.verified == cached.verified and plain.stats.evaluated == cached.stats.evaluated
    assert plain.trace is not None and cached.trace is not None and plain.trace.events == cached.trace.events
    assert cached.stats.executed_operations < plain.stats.executed_operations
    assert cached.stats.cache is not None and cached.stats.cache.hits["scene"] > 0
    fresh = search_programs(demos, limits=limits, options=SearchOptions(caching=True), trace_events=500)
    assert fresh.trace is not None
    assert fresh.trace.to_json(include_timing=False) == cached.trace.to_json(include_timing=False)
    batch = generate_candidates(demos)
    memoized = generate_candidates(demos, cache=TaskCache(512, 8 * 1024 * 1024))
    assert batch.to_json() == memoized.to_json()


def test_sound_rewrites_preserve_values_and_failure_domains() -> None:
    program = Program((
        OperationCall("rotate", quarter_turns=1), OperationCall("identity"),
        OperationCall("rotate", quarter_turns=3), OperationCall("transpose"), OperationCall("transpose"),
        OperationCall("reflect", axis="top_bottom"), OperationCall("reflect", axis="top_bottom"),
        OperationCall("recolour", mapping=((1, 2),)),
    ))
    reduced = Program(sound_key(program))
    assert reduced.steps == program.steps[-1:]
    for cells in product(range(2), repeat=4):
        grid = np.array(cells, dtype=np.uint8).reshape(1, 4)
        first, second = execute(program, grid), execute(reduced, grid)
        if isinstance(first, ExecutionFailure):
            assert isinstance(second, ExecutionFailure) and first.code == second.code
        else:
            np.testing.assert_array_equal(first, second)


def test_sound_pruning_counts_redundancy_and_preserves_test_distinct_solutions() -> None:
    opts = SearchOptions(sound_pruning=True)
    limits = SearchLimits(beam_width=10, max_depth=2, timeout_s=None)
    source = _grid([[1, 2, 3], [4, 5, 6]])
    unreachable = Demonstration(source, np.full((4, 3), 9, dtype=np.uint8))
    result = search_programs((unreachable,), limits=limits, options=opts, trace_events=500)
    assert result.stats.sound_pruned > 0 and result.stats.heuristic_pruned == 0
    assert result.trace is not None
    assert any(event.reason == "equivalent_total_grid_rewrite" for event in result.trace.events)

    demo = Demonstration(_grid([[1, 2, 3]]), _grid([[3, 2, 1]]))
    result = search_programs((demo,), limits=limits, options=opts)
    left_right = Program((OperationCall("reflect", axis="left_right"),))
    half_turn = Program((OperationCall("rotate", quarter_turns=2),))
    assert {left_right, half_turn} <= {item.program for item in result.verified}
    assert not np.array_equal(execute(left_right, source), execute(half_turn, source))


def test_sound_pruning_rejects_an_invalid_extension_before_execution(monkeypatch: pytest.MonkeyPatch) -> None:
    import axiom.dsl.search as module

    invalid = Program((OperationCall("crop", top=0, left=0, bottom=30, right=30),))
    monkeypatch.setattr(module, "generate_candidates", lambda *a, **k: CandidateBatch(
        (Candidate(invalid, ()),), 0, (), 0, 1, (),
    ))
    result = search_programs(_mixed(), limits=SearchLimits(max_depth=1, timeout_s=None),
                             options=SearchOptions(sound_pruning=True), trace_events=30)
    assert result.stats.sound_pruned >= 1 and result.stats.failed == 0
    assert result.trace is not None
    assert any(event.reason == "invalid_grid_precondition" for event in result.trace.events)


def test_heuristic_dedup_is_opt_in_and_distinguishes_perception_context() -> None:
    def program(connectivity: int) -> Program:
        return Program((
            OperationCall("extract_objects", background=0, connectivity=connectivity, grouping="foreground"),
            OperationCall("select_objects"),
            OperationCall("translate_objects", rows=0, columns=0),
        ))

    grid = _grid([[1, 1]])
    assert state_bucket(program(4), 1, 3, (grid,)) != state_bucket(program(8), 1, 3, (grid,))
    assert state_bucket(program(4), 1, 3, (grid,)) != state_bucket(program(4), 2, 3, (grid,))
    demo = Demonstration(grid, _grid([[2], [2]]))
    limits = SearchLimits(max_depth=2, timeout_s=None)
    off = search_programs((demo,), limits=limits)
    on = search_programs((demo,), limits=limits, options=SearchOptions(heuristic_pruning=True), trace_events=300)
    assert off.stats.heuristic_pruned == 0 < on.stats.heuristic_pruned
    assert on.trace is not None and any(event.reason == "state_quota" for event in on.trace.events)


def test_guidance_is_lazy_bounded_and_never_requests_all_pairs(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected(*args: object, **kwargs: object) -> None:
        pytest.fail("guidance requested full spatial analysis")

    monkeypatch.setattr(relationships, "iter_relationships", unexpected)
    monkeypatch.setattr(correspondence, "iter_relationships", unexpected)
    dense = np.zeros((30, 30), dtype=np.uint8)
    dense[::2, ::2] = 1
    target = np.roll(dense, 1, axis=1)
    options = SearchOptions(guidance=True, scene_pairs=1, anchors=3, shape_checks=6, spatial_pairs=2, raster_pairs=1)
    guide = PerceptionGuide((Demonstration(dense, target),), options, None)
    assert guide.cheap((dense,)) > 0
    assert guide.stats.scene_pairs == guide.stats.shape_checks == 0
    scores = dict(guide.refine(Program(), (dense,), lambda: None))
    assert scores["shape"] > 0 and scores["spatial"] > 0
    assert (guide.stats.scene_pairs, guide.stats.shape_checks, guide.stats.spatial_pairs, guide.stats.raster_pairs) == (
        1, 6, 2, 1,
    )
    assert guide.refine(Program(), (dense,), lambda: None) == ()
    lazy = search_programs(_mixed(), options=SearchOptions(guidance=True, shortlist=0))
    assert lazy.stats.guidance is not None
    assert lazy.stats.guidance.cheap_scores > 0 and lazy.stats.guidance.scene_pairs == 0


def test_optimized_evaluator_isolation_and_deterministic_guidance() -> None:
    options = SearchOptions(guidance=True, caching=True, sound_pruning=True, heuristic_pruning=True)
    solver = BeamSearchSolver(SearchLimits(max_depth=2, timeout_s=None), options)
    demos = _mixed()
    task = SolverTask(demos, (demos[0].input,))
    records = {
        "matching": LabeledTask(task, (demos[0].output,)),
        "other": LabeledTask(task, (np.full_like(demos[0].output, 8),)),
    }
    first, second = (solver.predict(record.task, trace_events=400) for record in records.values())
    assert first.search.trace is not None and second.search.trace is not None
    assert first.search.trace.to_json(include_timing=False) == second.search.trace.to_json(include_timing=False)
    assert any(event.ranking_features for event in first.search.trace.events)
    assert first.predictions is not None and second.predictions is not None
    np.testing.assert_array_equal(first.predictions[0][0], second.predictions[0][0])
    scored = evaluate(records, solver, k=1)
    assert [result.solved for result in scored.results] == [True, False]


def test_search_ablation_benchmark_entry_point(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    subprocess.run(
        [sys.executable, "-B", str(root / "scripts/benchmark_dsl_search_ablation.py"),
         "--synthetic-only", "--output-dir", str(tmp_path)],
        cwd=root, check=True, capture_output=True, text=True, timeout=60,
    )
    path, = tmp_path.glob("*/results.json")
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["schema_version"] == 1 and report["development"] is None
    assert report["synthetic"]["off"]["solved"] and report["synthetic"]["combined_quota"]["reproducible"]
