"""Synthetic evidence, ambiguity and bounded work for DSL candidates."""

import json
from pathlib import Path
import subprocess
import sys
from collections.abc import Callable

import numpy as np
import pytest

from axiom.data.models import Demonstration, Grid, LabeledTask, SolverTask
from axiom.dsl import OperationCall, Program, verify_program
from axiom.dsl.candidates import CandidateLimits, generate_candidates
import axiom.perception.correspondence as correspondence
from axiom.perception.components import extract_scene


_GRID_ONLY = CandidateLimits(max_scene_settings=0)


def _grid(rows: list[list[int]]) -> Grid:
    return np.array(rows, dtype=np.uint8)


def _op(name: str, **params: object) -> Program:
    return Program((OperationCall(name, **params),))


def _object_program(edit: str, selector: dict[str, object], **params: object) -> Program:
    return Program((
        OperationCall("extract_objects", background=0, connectivity=4, grouping="same_colour"),
        OperationCall("select_objects", **selector), OperationCall(edit, **params),
    ))


def _find(demos: tuple[Demonstration, ...], expected: Program, limits: CandidateLimits = CandidateLimits()) -> None:
    batch = generate_candidates(demos, limits=limits)
    matches = [candidate for candidate in batch.candidates if candidate.program == expected]
    assert len(matches) == 1
    assert matches[0].supported_demonstrations == tuple(range(len(demos)))
    assert verify_program(matches[0].program, demos).accepted


@pytest.mark.parametrize(
    ("name", "params", "transform"),
    [
        ("identity", {}, np.copy),
        ("rotate", {"quarter_turns": 1}, np.rot90),
        ("reflect", {"axis": "left_right"}, np.fliplr),
        ("reflect", {"axis": "top_bottom"}, np.flipud),
        ("transpose", {}, np.transpose),
    ],
)
def test_exact_grid_orientation_inference(
    name: str, params: dict[str, object], transform: Callable[[Grid], Grid],
) -> None:
    first = _grid([[0, 1, 2], [3, 4, 5]])
    second = _grid([[6, 7], [1, 2], [3, 2]])
    demos = tuple(Demonstration(grid, transform(grid)) for grid in (first, second))
    _find(demos, _op(name, **params), _GRID_ONLY)


def test_grid_colour_bindings_merge_and_conflicts_are_rejected() -> None:
    first = Demonstration(_grid([[1, 1, 2]]), _grid([[3, 3, 3]]))
    second = Demonstration(_grid([[2, 4]]), _grid([[3, 5]]))
    program = _op("recolour", mapping=((1, 3), (2, 3), (4, 5)))
    _find((first, second), program, _GRID_ONLY)
    batch = generate_candidates((first, second), limits=_GRID_ONLY)
    evidence = next(candidate.evidence for candidate in batch.candidates if candidate.program == program)
    assert [item.colour_map for item in evidence] == [((1, 3), (2, 3)), ((2, 3), (4, 5))]
    for conflicting in (
        Demonstration(_grid([[1, 2]]), _grid([[4, 3]])),
        Demonstration(_grid([[4, 4]]), _grid([[3, 5]])),
    ):
        candidates = generate_candidates((first, conflicting), limits=_GRID_ONLY).candidates
        assert all(candidate.program.steps[0].operation != "recolour" for candidate in candidates)


def test_target_sized_crop_locations_preserve_ambiguity_then_intersect() -> None:
    target = _grid([[1, 2]])
    first = Demonstration(_grid([[0, 1, 2, 0, 1, 2]]), target)
    second = Demonstration(_grid([[0, 0, 2, 0, 1, 2]]), target)
    left = _op("crop", top=0, left=1, bottom=1, right=3)
    right = _op("crop", top=0, left=4, bottom=1, right=6)
    for crop in (left, right):
        _find((first,), crop, _GRID_ONLY)
    _find((first, second), right, _GRID_ONLY)
    assert left not in [item.program for item in generate_candidates((first, second), limits=_GRID_ONLY).candidates]


def test_symmetry_keeps_distinct_canonical_programs_and_merges_duplicate_proposals() -> None:
    square = _grid([[2, 2], [2, 2]])
    demos = (Demonstration(square, square),) * 2
    batch = generate_candidates(demos, limits=_GRID_ONLY)
    programs = {candidate.program for candidate in batch.candidates}
    assert {_op("rotate", quarter_turns=1), _op("rotate", quarter_turns=2), _op("rotate", quarter_turns=3)} <= programs
    assert {_op("identity"), _op("reflect", axis="top_bottom"), _op("reflect", axis="left_right")} <= programs
    assert len(programs) == len(batch.candidates)
    assert all(candidate.supported_demonstrations == (0, 1) for candidate in batch.candidates)
    assert generate_candidates(demos, limits=_GRID_ONLY).to_json() == batch.to_json()


_SHAPE = _grid([[1, 0, 0], [1, 1, 1]])


def _object_demo(name: str, colour: int = 1, target: int = 2, top: int = 1, left: int = 1) -> Demonstration:
    source = np.zeros((8, 8), dtype=np.uint8)
    pixels = _SHAPE * colour
    source[top:top + 2, left:left + 3] = pixels
    source[7, 6] = 3
    output = source.copy()
    if name != "duplicate_objects":
        output[top:top + 2, left:left + 3] = 0
    if name == "translate_objects":
        output[top + 1:top + 3, left + 1:left + 4] = pixels
    elif name == "duplicate_objects":
        output[top + 3:top + 5, left + 1:left + 4] = pixels
    elif name == "rotate_objects":
        output[top:top + 3, left:left + 2] = np.rot90(pixels)
    elif name == "reflect_objects":
        output[top:top + 2, left:left + 3] = np.fliplr(pixels)
    elif name == "recolour_objects":
        output[top:top + 2, left:left + 3] = _SHAPE * target
    return Demonstration(source, output)


@pytest.mark.parametrize(
    ("name", "params"),
    [
        ("translate_objects", {"rows": 1, "columns": 1}),
        ("duplicate_objects", {"rows": 3, "columns": 1}),
        ("rotate_objects", {"quarter_turns": 1}),
        ("reflect_objects", {"axis": "left_right"}),
        ("recolour_objects", {"mapping": ((1, 2),)}),
        ("remove_objects", {}),
    ],
)
def test_candidate_coverage_for_supported_object_edits(name: str, params: dict[str, object]) -> None:
    demos = (_object_demo(name), _object_demo(name, top=2, left=2))
    _find(demos, _object_program(name, {"colour": 1}, **params))


@pytest.mark.parametrize(
    "selector",
    [
        {"min_area": 4, "max_area": 4}, {"rank": "largest"}, {"rank": "leftmost"},
        {"shape": "irregular"}, {"within": (1, 1, 3, 4)},
    ],
)
def test_object_selector_coverage(selector: dict[str, object]) -> None:
    demos = (_object_demo("remove_objects"),)
    _find(demos, _object_program("remove_objects", selector))


def test_object_colour_map_aggregates_selected_pixels_across_demonstrations() -> None:
    demos = (_object_demo("recolour_objects"), _object_demo("recolour_objects", colour=5, target=4))
    expected = _object_program("recolour_objects", {"rank": "largest"}, mapping=((1, 2), (5, 4)))
    _find(demos, expected)
    conflict = (_object_demo("recolour_objects"), _object_demo("recolour_objects", target=4))
    for candidate in generate_candidates(conflict).candidates:
        steps = candidate.program.steps
        assert steps[-1].operation != "recolour_objects" or steps[1] != expected.steps[1]


def test_repeated_objects_keep_alternative_copy_sources() -> None:
    source = _grid([[0, 1, 0, 1, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0]])
    output = source.copy()
    output[0, 5] = 1
    demos = (Demonstration(source, output),)
    for rank, offset in (("leftmost", 4), ("rightmost", 2)):
        _find(demos, _object_program("duplicate_objects", {"rank": rank}, rows=0, columns=offset))


def test_provenance_retains_scene_and_object_links_and_serializes_deterministically() -> None:
    demos = (_object_demo("translate_objects"), _object_demo("translate_objects", top=2))
    expected = _object_program("translate_objects", {"colour": 1}, rows=1, columns=1)
    batch = generate_candidates(demos)
    evidence = next(candidate.evidence for candidate in batch.candidates if candidate.program == expected)
    assert [(item.demonstration_index, item.source_object, item.target_object) for item in evidence] == [
        (0, 0, 0), (1, 0, 0),
    ]
    assert all(item.observation == "matching_raster_offset" and item.segmentation.background == 0 for item in evidence)
    assert json.loads(batch.to_json())["schema_version"] == 1
    assert generate_candidates(demos).to_json() == batch.to_json()


@pytest.mark.parametrize("work", [0, 1, 32, 64])
def test_dense_generation_respects_limits_without_eager_spatial_work(
    monkeypatch: pytest.MonkeyPatch, work: int,
) -> None:
    def unexpected(*args: object, **kwargs: object) -> None:
        pytest.fail("generation requested eager spatial or heuristic correspondence")

    monkeypatch.setattr(correspondence, "iter_relationships", unexpected)
    monkeypatch.setattr(correspondence, "_shape_changes", unexpected)
    grid = np.zeros((30, 30), dtype=np.uint8)
    grid[::2, ::2] = 1
    output = np.zeros_like(grid)
    output[::2, 1::2] = 1
    demos = (Demonstration(grid, output),)
    limits = CandidateLimits(max_candidates=1, max_scene_settings=1, max_evidence_checks=work)
    batch = generate_candidates(demos, limits=limits)
    assert batch.evidence_checks <= work
    assert sum(count for _, count in batch.checks_by_kind) == batch.evidence_checks
    assert batch.scene_settings_examined <= 1 and len(batch.candidates) <= 1
    assert "evidence_limit" in batch.truncation
    assert batch.to_json() == generate_candidates(demos, limits=limits).to_json()


def test_zero_and_one_candidate_limits_and_invalid_configuration() -> None:
    demos = (Demonstration(_grid([[1]]), _grid([[1]])),)
    none = generate_candidates(demos, limits=CandidateLimits(max_candidates=0))
    assert none.candidates == () and none.evidence_checks == 0 and none.truncation == ("candidate_limit",)
    full = generate_candidates(demos, limits=_GRID_ONLY)
    one = generate_candidates(demos, limits=CandidateLimits(max_candidates=1, max_scene_settings=0))
    assert one.candidates == full.candidates[:1] and "candidate_limit" in one.truncation
    for params in ({"max_candidates": -1}, {"max_scene_settings": True}, {"max_evidence_checks": 1.5}):
        with pytest.raises(ValueError):
            CandidateLimits(**params)


def test_group_comparison_callback_observes_conflicts_without_spatial_context() -> None:
    before = extract_scene(_grid([[1, 1]]), background=0)
    after = extract_scene(_grid([[2, 3]]), background=0, grouping="foreground")
    calls = []
    matches = list(correspondence.iter_correspondence_groups(before, after, before_compare=lambda: calls.append(1)))
    assert len(calls) == len(matches) == 1
    assert isinstance(matches[0], correspondence.ColourConflict)


def test_expected_test_outputs_and_test_inputs_are_outside_generation() -> None:
    demos = (_object_demo("translate_objects"),)
    first = LabeledTask(SolverTask(demos, (_grid([[0]]),)), (_grid([[6]]),))
    second = LabeledTask(SolverTask(demos, (_grid([[9]]),)), (_grid([[8]]),))
    first_batch = generate_candidates(first.task.demonstrations)
    second_batch = generate_candidates(second.task.demonstrations)
    assert first_batch.to_json() == second_batch.to_json()
    with pytest.raises(TypeError, match="Demonstration"):
        generate_candidates(first)


def test_synthetic_candidate_benchmark_entry_point(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    subprocess.run(
        [sys.executable, "-B", str(root / "scripts/benchmark_dsl_candidates.py"),
         "--synthetic-only", "--output-dir", str(tmp_path)],
        cwd=root, check=True, capture_output=True, text=True, timeout=60,
    )
    path, = tmp_path.glob("*/results.json")
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["schema_version"] == 1 and report["development"] is None
    assert report["synthetic"]["coverage"]["expected_present"] == report["synthetic"]["coverage"]["expected_cases"]
    assert {case["case"] for case in report["synthetic"]["cases"]} == {"crop", "object_translation", "dense"}
