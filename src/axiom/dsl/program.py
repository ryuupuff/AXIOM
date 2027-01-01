"""Immutable DSL programs and their schema-versioned JSON representation."""

from dataclasses import dataclass
import json
from typing import Literal, NoReturn

from .operations import OPERATION_REGISTRY, REQUIRED, ParameterValue
from .values import ValueType

SCHEMA_VERSION = 1
MAX_PROGRAM_STEPS = 64
MAX_PROGRAM_BYTES = 16 * 1024

ProgramErrorCode = Literal[
    "invalid_json", "program_too_large", "invalid_program", "unsupported_version",
    "step_limit", "unknown_operation", "invalid_parameters", "type_mismatch",
]


class ProgramError(ValueError):
    """A program could not be constructed, decoded, or encoded."""

    def __init__(
        self, code: ProgramErrorCode, message: str, *, step_index: int | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.step_index = step_index


@dataclass(frozen=True, slots=True, init=False)
class OperationCall:
    operation: str
    parameters: tuple[tuple[str, ParameterValue], ...]

    def __init__(self, operation: str, /, **parameters: object) -> None:
        if type(operation) is not str or operation not in OPERATION_REGISTRY:
            raise ProgramError("unknown_operation", "operation ID is not in the DSL registry")
        spec = OPERATION_REGISTRY[operation]
        expected = {parameter.name for parameter in spec.parameters}
        required = {parameter.name for parameter in spec.parameters if parameter.default is REQUIRED}
        if not required <= parameters.keys() <= expected:
            raise ProgramError(
                "invalid_parameters", f"{operation} requires {sorted(required)} and allows {sorted(expected)}",
            )

        normalized = []
        for parameter in spec.parameters:
            try:
                value = parameter.normalize(parameters.get(parameter.name, parameter.default))
            except ValueError as error:
                raise ProgramError("invalid_parameters", f"{parameter.name} {error}") from error
            normalized.append((parameter.name, value))
        if spec.check_parameters is not None:
            try:
                spec.check_parameters(**dict(normalized))
            except ValueError as error:
                raise ProgramError("invalid_parameters", str(error)) from error

        object.__setattr__(self, "operation", operation)
        object.__setattr__(self, "parameters", tuple(normalized))


@dataclass(frozen=True, slots=True)
class ProgramComplexity:
    steps: int
    serialized_bytes: int
    scene_extractions: int
    shape_selectors: int


def _check_step_count(count: int) -> None:
    if count > MAX_PROGRAM_STEPS:
        raise ProgramError("step_limit", f"program exceeds {MAX_PROGRAM_STEPS} steps")


def _check_byte_count(count: int) -> None:
    if count > MAX_PROGRAM_BYTES:
        raise ProgramError("program_too_large", f"program JSON exceeds {MAX_PROGRAM_BYTES} bytes")


def _unique_json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ProgramError("invalid_json", "JSON objects must have unique keys")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> NoReturn:
    raise ProgramError("invalid_json", f"{value} is not a JSON value")


@dataclass(frozen=True, slots=True)
class Program:
    """A validated grid-to-grid pipeline. The empty pipeline is the identity."""

    steps: tuple[OperationCall, ...] = ()

    def __post_init__(self) -> None:
        if type(self.steps) is not tuple:
            raise ProgramError("invalid_program", "program steps must be a tuple")
        _check_step_count(len(self.steps))
        current_type = ValueType.GRID
        for index, step in enumerate(self.steps):
            if type(step) is not OperationCall:
                raise ProgramError(
                    "invalid_program", "expected an OperationCall", step_index=index,
                )
            spec = OPERATION_REGISTRY[step.operation]
            if current_type != spec.input_type:
                raise ProgramError(
                    "type_mismatch", f"{step.operation} requires {spec.input_type}", step_index=index,
                )
            current_type = spec.output_type
        if current_type != ValueType.GRID:
            raise ProgramError("type_mismatch", "program must produce a grid")

    def complexity(self) -> ProgramComplexity:
        """Describe static program size and potential perception requests."""
        return ProgramComplexity(
            steps=len(self.steps),
            serialized_bytes=len(self.to_json()),
            scene_extractions=sum(step.operation == "extract_objects" for step in self.steps),
            shape_selectors=sum(
                step.operation == "select_objects" and dict(step.parameters)["shape"] is not None
                for step in self.steps
            ),
        )

    def to_json(self) -> bytes:
        """Return compact canonical UTF-8 JSON."""
        payload = json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "steps": [
                    {"op": step.operation, "params": dict(step.parameters)} for step in self.steps
                ],
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        _check_byte_count(len(payload))
        return payload

    @classmethod
    def from_json(cls, payload: str | bytes) -> "Program":
        """Decode strict UTF-8 JSON and validate all steps before execution."""
        if type(payload) is not str and type(payload) is not bytes:
            raise ProgramError("invalid_json", "program JSON must be UTF-8 text or bytes")
        _check_byte_count(len(payload))
        try:
            encoded = payload.encode("utf-8") if type(payload) is str else payload
            _check_byte_count(len(encoded))
            value = json.loads(
                encoded.decode("utf-8"),
                object_pairs_hook=_unique_json_object,
                parse_constant=_reject_json_constant,
            )
        except ProgramError:
            raise
        except (ValueError, RecursionError) as error:
            raise ProgramError("invalid_json", "program is not valid UTF-8 JSON") from error

        if type(value) is not dict or value.keys() != {"schema_version", "steps"}:
            raise ProgramError("invalid_program", "expected schema_version and steps")
        version = value["schema_version"]
        if type(version) is not int or version != SCHEMA_VERSION:
            raise ProgramError("unsupported_version", f"expected schema version {SCHEMA_VERSION}")
        raw_steps = value["steps"]
        if type(raw_steps) is not list:
            raise ProgramError("invalid_program", "expected a JSON array of steps")
        _check_step_count(len(raw_steps))

        steps = []
        for index, step in enumerate(raw_steps):
            if type(step) is not dict or step.keys() != {"op", "params"}:
                raise ProgramError("invalid_program", "expected op and params", step_index=index)
            if type(step["params"]) is not dict:
                raise ProgramError("invalid_parameters", "expected a parameter object", step_index=index)
            try:
                call = OperationCall(step["op"], **step["params"])
            except ProgramError as error:
                raise ProgramError(error.code, str(error), step_index=index) from error
            steps.append(call)
        return cls(tuple(steps))
