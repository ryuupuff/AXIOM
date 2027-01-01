"""Synthetic checks for typed selection and masked ARC edits."""

from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from axiom import perception
from axiom.data.models import LabeledTask, SolverTask
from axiom.dsl import (
    OPERATION_REGISTRY,
    ExecutionFailure,
    OperationCall,
    Program,
    ProgramError,
    ValueType,
    execute,
)
import axiom.dsl.execution as execution
from axiom.dsl.values import Selection


def _extract(background: int = 0, connectivity: int = 4, grouping: str = "same_colour") -> OperationCall:
    return OperationCall("extract_objects", background=background, connectivity=connectivity, grouping=grouping)


def _pipeline(
    edit: OperationCall, *, extract: OperationCall | None = None, **filters: object,
) -> Program:
    return Program((extract or _extract(), OperationCall("select_objects", **filters), edit))


_REMOVE = OperationCall("remove_objects")


def test_object_registry_types_and_program_preflight() -> None:
    assert OPERATION_REGISTRY["extract_objects"].output_type is ValueType.SCENE
    assert OPERATION_REGISTRY["select_objects"].input_type is ValueType.SCENE
    assert OPERATION_REGISTRY["select_objects"].output_type is ValueType.SELECTION
    for name in ("translate", "rotate", "reflect", "recolour", "remove", "duplicate"):
        spec = OPERATION_REGISTRY[f"{name}_objects"]
        assert (spec.input_type, spec.output_type) == (ValueType.SELECTION, ValueType.GRID)

    select = OperationCall("select_objects")
    for steps, index in (
        ((select, _REMOVE), 0),
        ((_extract(), OperationCall("identity")), 1),
        ((_extract(), select, _extract()), 2),
        ((_extract(), select), None),
    ):
        with pytest.raises(ProgramError) as raised:
            Program(steps)
        assert (raised.value.code, raised.value.step_index) == ("type_mismatch", index)


@pytest.mark.parametrize(
    ("op", "parameters"),
    [
        ("extract_objects", {"background": None, "connectivity": 4, "grouping": "same_colour"}),
        ("extract_objects", {"background": 0, "connectivity": 6, "grouping": "foreground"}),
        ("extract_objects", {"background": 0, "connectivity": 4, "grouping": "auto"}),
        ("select_objects", {"min_area": 3, "max_area": 2}),
        ("select_objects", {"max_area": 901}),
        ("select_objects", {"colour": True}),
        ("select_objects", {"within": [0, 4, 2, 4]}),
        ("select_objects", {"shape": "circle"}),
        ("select_objects", {"rank": "nearest"}),
        ("select_objects", {"ties": "random"}),
        ("select_objects", {"on_empty": "guess"}),
        ("translate_objects", {"rows": 30, "columns": 0}),
        ("duplicate_objects", {"rows": 1}),
        ("remove_objects", {"unexpected": 1}),
    ],
)
def test_object_parameter_contracts(op: str, parameters: dict[str, object]) -> None:
    with pytest.raises(ProgramError) as raised:
        OperationCall(op, **parameters)
    assert raised.value.code == "invalid_parameters"


def test_canonical_object_serialization_and_grid_compatibility() -> None:
    edit = OperationCall("recolour_objects", mapping=((4, 2), (1, 3)))
    program = _pipeline(edit, within=(0, 0, 2, 4), rank="topmost")
    payload = program.to_json()
    raw = json.loads(payload)
    # Omitted defaults and different JSON key order decode to the same canonical bytes.
    raw["steps"][1]["params"] = {"within": [0, 0, 2, 4], "rank": "topmost"}
    assert Program.from_json(json.dumps(raw)) == program
    assert Program.from_json(json.dumps(raw)).to_json() == payload
    assert Program.from_json(payload).to_json() == payload
    grid_program = b'{"schema_version":1,"steps":[{"op":"rotate","params":{"quarter_turns":1}}]}'
    assert Program.from_json(grid_program).to_json() == grid_program


def test_extract_uses_explicit_connectivity_grouping_and_background() -> None:
    grid = np.array([[0, 5, 5], [5, 2, 5], [5, 5, 5]], dtype=np.uint8)
    # Black is foreground. Only 8-connected foreground grouping joins both colours.
    for connectivity, grouping, expected in (
        (4, "foreground", [[5, 5, 5], [5, 2, 5], [5, 5, 5]]),
        (8, "same_colour", [[5, 5, 5], [5, 2, 5], [5, 5, 5]]),
        (8, "foreground", [[5, 5, 5], [5, 5, 5], [5, 5, 5]]),
    ):
        program = _pipeline(_REMOVE, extract=_extract(5, connectivity, grouping), colour=0)
        np.testing.assert_array_equal(execute(program, grid), expected)


def test_colour_area_shape_and_position_filters_are_conjunctive(monkeypatch: pytest.MonkeyPatch) -> None:
    grid = np.array([[1, 0, 2, 2, 0, 1], [1, 0, 0, 0, 0, 1], [0, 0, 1, 1, 0, 0]], dtype=np.uint8)
    checked: list[tuple[int, ...]] = []
    classify = perception.classify_shape

    def count_shape(component: perception.Component) -> perception.ShapeKind:
        checked.append(component.bbox)
        return classify(component)

    monkeypatch.setattr(perception, "classify_shape", count_shape)
    program = _pipeline(
        _REMOVE, colour=1, min_area=2, max_area=2, shape="vertical_line", within=(0, 0, 3, 5),
    )
    result = execute(program, grid)
    np.testing.assert_array_equal(result, [[0, 0, 2, 2, 0, 1], [0, 0, 0, 0, 0, 1], [0, 0, 1, 1, 0, 0]])
    assert checked == [(0, 0, 2, 1), (2, 2, 3, 4)]
    checked.clear()
    result = execute(_pipeline(_REMOVE, colour=9, shape="square", on_empty="keep"), grid)
    np.testing.assert_array_equal(result, grid)
    assert checked == []


@pytest.mark.parametrize(
    ("rank", "removed"),
    [
        ("largest", [(1, 1), (1, 2), (2, 1)]),
        ("smallest", [(2, 4)]),
        ("topmost", [(0, 3), (0, 4)]),
        ("bottommost", [(1, 1), (1, 2), (2, 1), (2, 4)]),
        ("leftmost", [(1, 1), (1, 2), (2, 1)]),
        ("rightmost", [(0, 3), (0, 4), (2, 4)]),
    ],
)
def test_area_and_position_ranks(rank: str, removed: list[tuple[int, int]]) -> None:
    grid = np.array([[0, 0, 0, 2, 2], [0, 1, 1, 0, 0], [0, 1, 0, 0, 3]], dtype=np.uint8)
    expected = grid.copy()
    for cell in removed:
        expected[cell] = 0
    np.testing.assert_array_equal(execute(_pipeline(_REMOVE, rank=rank), grid), expected)


def test_ties_follow_scene_order_or_report_a_failure() -> None:
    grid = np.array([[2, 0, 1]], dtype=np.uint8)
    for ties, expected in (("all", [[0, 0, 0]]), ("first", [[0, 0, 1]])):
        program = _pipeline(_REMOVE, rank="largest", ties=ties)
        np.testing.assert_array_equal(execute(program, grid), expected)
    program = _pipeline(_REMOVE, rank="largest", ties="error")
    result = execute(program, grid)
    assert result == ExecutionFailure("selection_tie", "object rank has multiple winners", 1, "select_objects")


@pytest.mark.parametrize("edit", [_REMOVE, OperationCall("translate_objects", rows=1, columns=1)])
def test_empty_selection_policies(edit: OperationCall) -> None:
    grid = np.array([[1, 0]], dtype=np.uint8)
    rejected = execute(_pipeline(edit, colour=2), grid)
    assert isinstance(rejected, ExecutionFailure) and rejected.code == "empty_selection"
    kept = execute(_pipeline(edit, colour=2, on_empty="keep"), grid)
    assert isinstance(kept, np.ndarray) and not kept.flags.writeable
    np.testing.assert_array_equal(kept, grid)


@pytest.mark.parametrize(
    ("edit", "expected"),
    [
        (OperationCall("translate_objects", rows=1, columns=1), [[0, 0, 0, 0], [0, 1, 0, 0], [0, 2, 3, 0]]),
        (OperationCall("rotate_objects", quarter_turns=1), [[0, 3, 0, 0], [1, 2, 0, 0], [0, 0, 0, 0]]),
        (OperationCall("reflect_objects", axis="left_right"), [[0, 1, 0, 0], [3, 2, 0, 0], [0, 0, 0, 0]]),
        (OperationCall("reflect_objects", axis="top_bottom"), [[2, 3, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]]),
        (OperationCall("recolour_objects", mapping=((1, 2), (2, 1), (3, 0))), [[2, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]]),
        (_REMOVE, [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]),
        (OperationCall("duplicate_objects", rows=1, columns=2), [[1, 0, 0, 0], [2, 3, 1, 0], [0, 0, 2, 3]]),
    ],
)
def test_masked_edits_preserve_colour_layout_and_input(edit: OperationCall, expected: list[list[int]]) -> None:
    grid = np.array([[1, 0, 0, 0], [2, 3, 0, 0], [0, 0, 0, 0]], dtype=np.uint8)
    original = grid.copy()
    program = _pipeline(edit, extract=_extract(grouping="foreground"))
    for replay in (program, Program.from_json(program.to_json())):
        result = execute(replay, grid)
        assert isinstance(result, np.ndarray) and result.dtype == np.uint8 and not result.flags.writeable
        assert not np.shares_memory(result, grid)
        np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(grid, original)


def test_simultaneous_edits_use_vacated_cells_and_preserve_mask_holes() -> None:
    move = OperationCall("translate_objects", rows=0, columns=1)
    grid = np.array([[1, 2, 0]], dtype=np.uint8)
    np.testing.assert_array_equal(execute(_pipeline(move), grid), [[0, 1, 2]])

    grid = np.zeros((4, 7), dtype=np.uint8)
    frame = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    grid[1:4, :3] = frame
    grid[2, 5] = 2
    expected = np.zeros_like(grid)
    expected[1:4, 4:7] = frame
    expected[2, 5] = 2
    np.testing.assert_array_equal(
        execute(_pipeline(OperationCall("translate_objects", rows=0, columns=4), colour=1), grid), expected,
    )


def test_rectangular_rotation_keeps_the_bounding_box_anchor() -> None:
    grid = np.zeros((4, 5), dtype=np.uint8)
    grid[1:3, 1:4] = [[1, 0, 0], [2, 3, 4]]
    expected = np.zeros_like(grid)
    expected[1:4, 1:3] = [[0, 4], [0, 3], [1, 2]]
    program = _pipeline(OperationCall("rotate_objects", quarter_turns=1), extract=_extract(grouping="foreground"))
    np.testing.assert_array_equal(execute(program, grid), expected)


@pytest.mark.parametrize(
    ("values", "operation", "parameters", "colour", "code"),
    [
        ([[1, 0, 2]], "translate_objects", {"rows": 0, "columns": 2}, 1, "object_collision"),
        ([[1, 1, 1], [2, 2, 2], [0, 0, 0], [0, 0, 0]], "rotate_objects", {"quarter_turns": 1}, None, "object_collision"),
        ([[1, 1, 0]], "duplicate_objects", {"rows": 0, "columns": 1}, None, "object_collision"),
        ([[1, 0, 1]], "translate_objects", {"rows": 0, "columns": 1}, None, "canvas_boundary"),
        ([[1, 0]], "translate_objects", {"rows": -1, "columns": 0}, None, "canvas_boundary"),
        ([[1, 1, 1]], "rotate_objects", {"quarter_turns": 1}, None, "canvas_boundary"),
        ([[1, 0]], "duplicate_objects", {"rows": 0, "columns": 2}, None, "canvas_boundary"),
        ([[1, 2, 0]], "recolour_objects", {"mapping": ((1, 9),)}, None, "operation_not_applicable"),
    ],
)
def test_edit_failures_are_atomic_and_repeatable(
    values: list[list[int]], operation: str, parameters: dict[str, object], colour: int | None, code: str,
) -> None:
    grid = np.array(values, dtype=np.uint8)
    program = _pipeline(OperationCall(operation, **parameters), colour=colour)
    result = execute(program, grid)
    assert isinstance(result, ExecutionFailure)
    assert (result.code, result.step_index, result.operation) == (code, 2, operation)
    assert execute(program, grid) == result
    np.testing.assert_array_equal(grid, values)


def test_edit_composition_reextracts_the_changed_scene() -> None:
    grid = np.array([[1, 0, 2, 0]], dtype=np.uint8)
    program = Program((
        *_pipeline(OperationCall("translate_objects", rows=0, columns=1), colour=1).steps,
        *_pipeline(_REMOVE, within=(0, 1, 1, 2)).steps,
        OperationCall("transpose"),
    ))
    np.testing.assert_array_equal(execute(program, grid), [[0], [0], [2], [0]])


@pytest.mark.parametrize("defect", ["bounds", "mask", "pixels", "overlap", "coverage", "order", "colour"])
def test_invalid_intermediate_scene_stops_execution(monkeypatch: pytest.MonkeyPatch, defect: str) -> None:
    source = np.array([[1, 0, 2]], dtype=np.uint8)
    scene = perception.extract_scene(source, background=0)
    first, second = scene.objects
    bad_pixels = np.array([3], dtype=np.uint8)
    bad_pixels.setflags(write=False)
    objects = {
        "bounds": (replace(first, bbox=(-1, 0, 1, 1)), second),
        "mask": (replace(first, mask=np.zeros_like(first.mask)), second),
        "pixels": (replace(first, pixels=bad_pixels), second),
        "overlap": (first, first, second),
        "coverage": (first,),
        "order": (second, first),
        "colour": (replace(first, colours=(3,)), second),
    }[defect]
    monkeypatch.setattr(perception, "extract_scene", lambda grid, **params: replace(scene, objects=objects))
    result = execute(_pipeline(_REMOVE), source)
    assert isinstance(result, ExecutionFailure)
    assert result.code == "invalid_intermediate_scene"
    assert (result.step_index, result.operation) == (0, "extract_objects")


@pytest.mark.parametrize("indices", [(2,), (0, 0), (1, 0), (True,), [0]])
def test_invalid_intermediate_selection_stops_execution(monkeypatch: pytest.MonkeyPatch, indices: object) -> None:
    registry = dict(OPERATION_REGISTRY)
    registry["select_objects"] = replace(
        registry["select_objects"], apply=lambda scene, **params: Selection(scene, indices),
    )
    monkeypatch.setattr(execution, "OPERATION_REGISTRY", registry)
    result = execute(_pipeline(_REMOVE), np.array([[1, 0, 2]], dtype=np.uint8))
    assert isinstance(result, ExecutionFailure)
    assert result.code == "invalid_intermediate_selection"
    assert (result.step_index, result.operation) == (1, "select_objects")


def test_object_pipelines_never_request_relationships_or_evaluator_data(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected(*args: object, **kwargs: object) -> None:
        pytest.fail("pipeline requested an unnecessary perception analysis")

    for module in (perception, perception.relationships):
        monkeypatch.setattr(module, "iter_relationships", unexpected)
    for module in (perception, perception.correspondence):
        monkeypatch.setattr(module, "correspond_objects", unexpected)
    for module in (perception, perception.shapes):
        monkeypatch.setattr(module, "shape_signature", unexpected)

    grid = np.array([[1, 0, 2]], dtype=np.uint8)
    solver_task = SolverTask((), (grid,))
    programs = (_pipeline(_REMOVE, colour=1, shape="single_cell"), _pipeline(_REMOVE, colour=1))
    for program in programs:
        for answer in (grid, np.zeros_like(grid)):
            record = LabeledTask(solver_task, (answer,))
            rejected = execute(program, record)
            assert isinstance(rejected, ExecutionFailure) and rejected.code == "invalid_input_grid"
            np.testing.assert_array_equal(execute(program, record.task.test_inputs[0]), [[0, 0, 2]])
        monkeypatch.setattr(perception, "classify_shape", unexpected)


def test_object_benchmark_entry_point(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    subprocess.run(
        [sys.executable, "-B", str(root / "scripts/benchmark_dsl_objects.py"), "--output-dir", str(tmp_path)],
        cwd=root, check=True, capture_output=True, text=True, timeout=60,
    )
    path, = tmp_path.glob("*/results.json")
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["schema_version"] == 1 and report["provenance"]["execution"]["split"] == "synthetic"
    assert {(row["fixture"], row["pipeline"]) for row in report["results"]} == {
        (fixture, pipeline)
        for fixture in ("sparse", "dense")
        for pipeline in ("grid_only", "cheap_selector", "shape_selector", "translate_objects")
    }
    assert all(row["samples"] == 100 and row["median_us"] > 0 for row in report["results"])
