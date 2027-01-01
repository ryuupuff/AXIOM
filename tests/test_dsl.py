"""Synthetic correctness and boundary checks for the grid DSL."""

from dataclasses import FrozenInstanceError, replace
import json
import subprocess
import sys

import numpy as np
import pytest

from axiom.data.models import LabeledTask, SolverTask
import axiom.dsl.execution as execution
from axiom.dsl import (
    OPERATION_REGISTRY,
    ExecutionFailure,
    OperationCall,
    Program,
    ProgramError,
    ValueType,
    execute,
)
from axiom.dsl.program import MAX_PROGRAM_BYTES, MAX_PROGRAM_STEPS


@pytest.fixture
def grid() -> np.ndarray:
    return np.array([[0, 1, 2], [3, 4, 5]], dtype=np.uint8)


@pytest.mark.parametrize(
    ("call", "expected"),
    [
        (OperationCall("identity"), [[0, 1, 2], [3, 4, 5]]),
        (OperationCall("rotate", quarter_turns=0), [[0, 1, 2], [3, 4, 5]]),
        (OperationCall("rotate", quarter_turns=1), [[2, 5], [1, 4], [0, 3]]),
        (OperationCall("rotate", quarter_turns=2), [[5, 4, 3], [2, 1, 0]]),
        (OperationCall("rotate", quarter_turns=3), [[3, 0], [4, 1], [5, 2]]),
        (OperationCall("reflect", axis="left_right"), [[2, 1, 0], [5, 4, 3]]),
        (OperationCall("reflect", axis="top_bottom"), [[3, 4, 5], [0, 1, 2]]),
        (OperationCall("transpose"), [[0, 3], [1, 4], [2, 5]]),
        (
            OperationCall("recolour", mapping=((0, 1), (1, 0), (2, 7), (3, 7), (4, 4), (5, 5))),
            [[1, 0, 7], [7, 4, 5]],
        ),
        (OperationCall("crop", top=0, left=1, bottom=2, right=3), [[1, 2], [4, 5]]),
    ],
)
def test_primitive_outputs(call: OperationCall, expected: list[list[int]], grid: np.ndarray) -> None:
    program = Program((call,))
    result = execute(program, grid)
    assert isinstance(result, np.ndarray)
    assert result.dtype == np.uint8 and not result.flags.writeable
    assert not np.shares_memory(result, grid)
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(execute(program, grid), expected)
    np.testing.assert_array_equal(grid, [[0, 1, 2], [3, 4, 5]])
    assert grid.flags.writeable


def test_composition_uses_the_current_grid_and_step_order(grid: np.ndarray) -> None:
    rotate = OperationCall("rotate", quarter_turns=1)
    crop = OperationCall("crop", top=0, left=0, bottom=2, right=2)
    composed = Program((rotate, crop))
    decoded = Program.from_json(composed.to_json())
    np.testing.assert_array_equal(execute(decoded, grid), [[2, 5], [1, 4]])
    np.testing.assert_array_equal(execute(Program((crop, rotate)), grid), [[1, 4], [0, 3]])


def test_empty_program_accepts_valid_integer_grids_and_returns_an_independent_copy() -> None:
    source = np.arange(30, dtype=np.int64).reshape(30, 1) % 10
    result = execute(Program(), source)
    assert isinstance(result, np.ndarray)
    assert result.dtype == np.uint8 and not result.flags.writeable
    np.testing.assert_array_equal(result, source)
    source[0, 0] = 9
    assert result[0, 0] == 0


def test_registry_and_program_values_are_immutable() -> None:
    grid_primitives = {
        name for name, spec in OPERATION_REGISTRY.items()
        if spec.input_type == spec.output_type == ValueType.GRID
    }
    assert grid_primitives == {"identity", "rotate", "reflect", "transpose", "recolour", "crop"}
    pairs = [[9, 0], [0, 9]]
    call = OperationCall("recolour", mapping=pairs)
    program = Program((call,))
    original_hash = hash(program)
    pairs[0][1] = 1
    assert call.parameters == (("mapping", ((0, 9), (9, 0))),)
    assert hash(program) == original_hash
    with pytest.raises(FrozenInstanceError):
        call.operation = "rotate"
    with pytest.raises(FrozenInstanceError):
        program.steps = ()
    with pytest.raises(TypeError):
        OPERATION_REGISTRY["other"] = OPERATION_REGISTRY["identity"]


def test_canonical_json_round_trip() -> None:
    raw = '''{
        "steps": [
            {"params": {"right": 2, "top": 0, "bottom": 1, "left": 0}, "op": "crop"},
            {"params": {"mapping": [[9, 1], [0, 2]]}, "op": "recolour"}
        ],
        "schema_version": 1
    }'''
    canonical = (
        b'{"schema_version":1,"steps":[{"op":"crop","params":{"bottom":1,"left":0,"right":2,"top":0}},'
        b'{"op":"recolour","params":{"mapping":[[0,2],[9,1]]}}]}'
    )
    program = Program.from_json(raw)
    assert program.to_json() == canonical
    assert Program.from_json(canonical) == program
    assert Program.from_json(canonical).to_json() == canonical


@pytest.mark.parametrize(
    ("operation", "parameters", "code"),
    [
        ("__import__", {}, "unknown_operation"),
        ("identity", {"extra": 1}, "invalid_parameters"),
        ("rotate", {}, "invalid_parameters"),
        ("rotate", {"quarter_turns": True}, "invalid_parameters"),
        ("rotate", {"quarter_turns": 1.0}, "invalid_parameters"),
        ("rotate", {"quarter_turns": 4}, "invalid_parameters"),
        ("reflect", {"axis": "diagonal"}, "invalid_parameters"),
        ("crop", {"top": 1, "left": 0, "bottom": 1, "right": 1}, "invalid_parameters"),
        ("crop", {"top": 0, "left": -1, "bottom": 1, "right": 31}, "invalid_parameters"),
        ("recolour", {"mapping": []}, "invalid_parameters"),
        ("recolour", {"mapping": [[1, 2], [1, 3]]}, "invalid_parameters"),
        ("recolour", {"mapping": [[1, 10]]}, "invalid_parameters"),
        ("recolour", {"mapping": [[1, 2, 3]]}, "invalid_parameters"),
    ],
)
def test_operation_contracts(operation: str, parameters: dict[str, object], code: str) -> None:
    with pytest.raises(ProgramError) as raised:
        OperationCall(operation, **parameters)
    assert raised.value.code == code


@pytest.mark.parametrize(
    ("payload", "code", "step_index"),
    [
        (b"\xff", "invalid_json", None),
        (b"[", "invalid_json", None),
        ("[" * 1500 + "]" * 1500, "invalid_json", None),
        ('{"schema_version":NaN,"steps":[]}', "invalid_json", None),
        ('{"schema_version":1,"schema_version":1,"steps":[]}', "invalid_json", None),
        (
            '{"schema_version":1,"steps":[{"op":"rotate","params":{"quarter_turns":1,"quarter_turns":2}}]}',
            "invalid_json", None,
        ),
        ('{"schema_version":1,"steps":[],"extra":0}', "invalid_program", None),
        ('{"schema_version":true,"steps":[]}', "unsupported_version", None),
        ('{"schema_version":2,"steps":[]}', "unsupported_version", None),
        ('{"schema_version":1,"steps":{}}', "invalid_program", None),
        ('{"schema_version":1,"steps":[{"op":"identity"}]}', "invalid_program", 0),
        ('{"schema_version":1,"steps":[{"op":"identity","params":[]}]}', "invalid_parameters", 0),
        (
            '{"schema_version":1,"steps":[{"op":"identity","params":{}},{"op":"eval","params":{}}]}',
            "unknown_operation", 1,
        ),
    ],
)
def test_malformed_json_has_stable_error_codes(
    payload: str | bytes, code: str, step_index: int | None,
) -> None:
    with pytest.raises(ProgramError) as raised:
        Program.from_json(payload)
    assert (raised.value.code, raised.value.step_index) == (code, step_index)


def test_program_limits_include_the_boundaries(grid: np.ndarray) -> None:
    identity = OperationCall("identity")
    program = Program((identity,) * MAX_PROGRAM_STEPS)
    assert Program.from_json(program.to_json()) == program
    np.testing.assert_array_equal(execute(program, grid), grid)

    with pytest.raises(ProgramError) as raised:
        Program((identity,) * (MAX_PROGRAM_STEPS + 1))
    assert raised.value.code == "step_limit"
    oversized_steps = {"schema_version": 1, "steps": [{"op": "identity", "params": {}}] * 65}
    with pytest.raises(ProgramError) as raised:
        Program.from_json(json.dumps(oversized_steps))
    assert raised.value.code == "step_limit"

    empty_json = Program().to_json()
    padded = empty_json.ljust(MAX_PROGRAM_BYTES, b" ")
    assert Program.from_json(padded) == Program()
    with pytest.raises(ProgramError) as raised:
        Program.from_json(padded + b" ")
    assert raised.value.code == "program_too_large"
    with pytest.raises(ProgramError) as raised:
        Program.from_json("é" * (MAX_PROGRAM_BYTES // 2 + 1))
    assert raised.value.code == "program_too_large"


@pytest.mark.parametrize("steps", [[OperationCall("identity")], ("identity",)])
def test_constructor_rejects_unvalidated_steps(steps: object) -> None:
    with pytest.raises(ProgramError) as raised:
        Program(steps)
    assert raised.value.code == "invalid_program"


@pytest.mark.parametrize(
    "grid",
    [
        [[1]], np.array([1]), np.zeros((1, 1, 1)), np.zeros((0, 1)), np.zeros((1, 31)),
        np.array([[True]]), np.array([[1.0]]), np.array([[1]], dtype=object),
        np.array([[-1]]), np.array([[256]], dtype=np.uint16),
    ],
)
def test_invalid_input_is_rejected_before_conversion(grid: object) -> None:
    result = execute(Program(), grid)
    assert isinstance(result, ExecutionFailure)
    assert result.code == "invalid_input_grid"
    assert result.step_index is None and result.operation is None


@pytest.mark.parametrize(
    "call",
    [
        OperationCall("crop", top=0, left=0, bottom=3, right=2),
        OperationCall("recolour", mapping=((0, 1),)),
    ],
)
def test_inapplicable_operation_reports_failing_step(call: OperationCall, grid: np.ndarray) -> None:
    # The same crop would fit after a transpose, which cannot run after a failure.
    program = Program((OperationCall("identity"), call, OperationCall("transpose")))
    result = execute(program, grid)
    assert isinstance(result, ExecutionFailure)
    assert result.code == "operation_not_applicable"
    assert (result.step_index, result.operation) == (1, call.operation)
    assert execute(program, grid) == result


def test_invalid_intermediate_stops_before_next_operation(
    monkeypatch: pytest.MonkeyPatch, grid: np.ndarray,
) -> None:
    program = Program((OperationCall("identity"), OperationCall("rotate", quarter_turns=1)))

    def invalid_output(current: np.ndarray) -> np.ndarray:
        assert not current.flags.writeable
        return np.array([[256]], dtype=np.uint16)

    def unexpected_call(current: np.ndarray, *, quarter_turns: int) -> np.ndarray:
        pytest.fail("a later operation ran after an invalid intermediate grid")

    registry = dict(OPERATION_REGISTRY)
    registry["identity"] = replace(registry["identity"], apply=invalid_output)
    registry["rotate"] = replace(registry["rotate"], apply=unexpected_call)
    monkeypatch.setattr(execution, "OPERATION_REGISTRY", registry)
    result = execute(program, grid)
    assert isinstance(result, ExecutionFailure)
    assert (result.code, result.step_index, result.operation) == ("invalid_intermediate_grid", 0, "identity")


def test_execution_requires_a_validated_program(grid: np.ndarray) -> None:
    result = execute({"steps": []}, grid)
    assert isinstance(result, ExecutionFailure) and result.code == "invalid_program"


def test_execution_accepts_a_grid_from_the_solver_view(grid: np.ndarray) -> None:
    program = Program((OperationCall("transpose"),))
    solver_task = SolverTask((), (grid,))
    records = [LabeledTask(solver_task, (answer,)) for answer in (grid.T, np.zeros_like(grid.T))]
    for record in records:
        rejected = execute(program, record)
        assert isinstance(rejected, ExecutionFailure) and rejected.code == "invalid_input_grid"
        np.testing.assert_array_equal(execute(program, record.task.test_inputs[0]), [[0, 3], [1, 4], [2, 5]])


def test_grid_execution_does_not_load_perception_or_the_evaluator() -> None:
    subprocess.run(
        [
            sys.executable, "-B", "-c",
            """
import sys
from importlib.abc import MetaPathFinder

class RejectImport(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(('axiom.perception', 'axiom.evaluation')):
            raise AssertionError(f'unexpected import {fullname}')

sys.meta_path.insert(0, RejectImport())
import numpy as np
from axiom.dsl import OperationCall, Program, execute

program = Program((OperationCall('transpose'), OperationCall('rotate', quarter_turns=2)))
grid = np.arange(6, dtype=np.uint8).reshape(2, 3)
result = execute(Program.from_json(program.to_json()), grid)
assert result.tolist() == [[5, 2], [4, 1], [3, 0]]
""",
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
