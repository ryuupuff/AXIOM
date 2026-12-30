"""Exact shape semantics on small, solver-visible ARC fixtures."""

from itertools import product

import numpy as np
import pytest

from axiom.data import Grid
from axiom.data.loader import _parse_labeled_task
from axiom.perception import (
    Component, ShapeKind, ShapeSymmetry, classify_shape, extract_scene, shape_signature,
    shape_symmetry, shapes_match,
)


def _grid(rows: tuple[str, ...]) -> Grid:
    return np.array([
        [9 if value == "." else int(value) for value in row]
        for row in rows
    ], dtype=np.uint8)


def _object(grid: Grid) -> Component:
    obj, = extract_scene(grid, background=9, connectivity=8, grouping="foreground").objects
    return obj


@pytest.mark.parametrize(("rows", "expected"), [
    (("7",), "single_cell"),
    (("120",), "horizontal_line"),
    (("1", "2", "3"), "vertical_line"),
    (("1..", ".1.", "..1"), "diagonal_line"),
    (("..1", ".1.", "1.."), "diagonal_line"),
    (("11", "11"), "square"),
    (("111", "111"), "rectangle"),
    (("1111", "1..1", "1111"), "rectangular_frame"),
    (("1111", "11.1", "1111"), "irregular"),
    (("11.", ".11"), "irregular"),
])
def test_exact_shape_classification(rows: tuple[str, ...], expected: ShapeKind) -> None:
    assert classify_shape(_object(_grid(rows))) == expected


@pytest.mark.parametrize(("rows", "expected"), [
    (("0",), ShapeSymmetry(True, True, True, True, (90, 180, 270))),
    (("111", "111"), ShapeSymmetry(True, True, False, False, (180,))),
    (("1..", ".1.", "..1"), ShapeSymmetry(False, False, True, True, (180,))),
    (("11", "1."), ShapeSymmetry(False, False, True, False, ())),
    (("11", ".1"), ShapeSymmetry(False, False, False, True, ())),
    ((".11", "11."), ShapeSymmetry(False, False, False, False, (180,))),
    (("111", "1.."), ShapeSymmetry(False, False, False, False, ())),
    (("111", "1.1", "111"), ShapeSymmetry(True, True, True, True, (90, 180, 270))),
    (("1.1", "111"), ShapeSymmetry(False, True, False, False, ())),
    ((".1", "11", ".1"), ShapeSymmetry(True, False, False, False, ())),
])
def test_exact_symmetry_axes(rows: tuple[str, ...], expected: ShapeSymmetry) -> None:
    assert shape_symmetry(_object(_grid(rows))) == expected


def test_colour_aware_symmetry_checks_spatial_colours() -> None:
    obj = _object(_grid(("12", "34")))
    assert shape_symmetry(obj) == ShapeSymmetry(True, True, True, True, (90, 180, 270))
    assert shape_symmetry(obj, colour_aware=True) == ShapeSymmetry(False, False, False, False, ())


@pytest.mark.parametrize("colour_aware", [False, True])
def test_translation_normalization_and_determinism(colour_aware: bool) -> None:
    grid = _grid(("10", "1."))
    obj = _object(grid)
    shifted = _object(np.pad(grid, ((2, 0), (3, 1)), constant_values=9))
    assert obj.bbox != shifted.bbox
    key = shape_signature(obj, colour_aware=colour_aware)
    assert (key.height, key.width) == (2, 2)
    assert key == shape_signature(shifted, colour_aware=colour_aware)
    assert key == shape_signature(_object(grid), colour_aware=colour_aware)
    assert len({key}) == 1


def test_colour_aware_keys_keep_black_distinct_from_missing_cells() -> None:
    obj = _object(_grid(("10", "1.")))
    key = shape_signature(obj, colour_aware=True)
    assert key.cells == bytes([1, 0, 1, 10])
    assert shape_signature(obj).cells == bytes([1, 1, 1, 0])
    assert not shapes_match(obj, _object(_grid(("1.", "10"))), colour_aware=True)


def test_colour_aware_matching_distinguishes_arrangements_with_equal_counts() -> None:
    first = _object(_grid(("12", "23")))
    second = _object(_grid(("12", "32")))
    assert first.colour_counts == second.colour_counts
    assert shapes_match(first, second)
    assert not shapes_match(
        first, second, colour_aware=True, orientation="rotations_and_reflections",
    )


def test_matching_respects_allowed_orientation() -> None:
    grid = _grid(("1.", "1.", "11"))
    original = _object(grid)
    turned = _object(np.rot90(grid))
    mirrored = _object(np.fliplr(grid))
    assert not shapes_match(original, turned)
    assert shapes_match(original, turned, orientation="rotations")
    assert not shapes_match(original, mirrored, orientation="rotations")
    assert shapes_match(original, mirrored, orientation="rotations_and_reflections")
    assert shape_signature(original) != shape_signature(original, orientation="rotations")


@pytest.mark.parametrize("colour_aware", [False, True])
def test_canonical_key_agrees_with_minimum_over_allowed_transforms(colour_aware: bool) -> None:
    grid = _grid(("1.", "2.", "30"))
    obj = _object(grid)
    rotations = [np.rot90(grid, turns) for turns in range(4)]
    all_orientations = rotations + [np.fliplr(rotated) for rotated in rotations]
    for policy, views in (("rotations", rotations), ("rotations_and_reflections", all_orientations)):
        key = shape_signature(obj, colour_aware=colour_aware, orientation=policy)
        exact = [shape_signature(_object(view), colour_aware=colour_aware) for view in views]
        assert key[2:] == min(item[2:] for item in exact)
        for view in views:
            assert key == shape_signature(_object(view), colour_aware=colour_aware, orientation=policy)


@pytest.mark.parametrize("colour_aware,reflect", list(product((False, True), repeat=2)))
def test_signatures_distinguish_scale_and_holes(colour_aware: bool, reflect: bool) -> None:
    policy = "rotations_and_reflections" if reflect else "exact"
    ring = _object(_grid(("111", "1.1", "111")))
    filled = _object(_grid(("111", "111", "111")))
    enlarged = _object(np.full((4, 4), 1, dtype=np.uint8))
    assert not shapes_match(ring, filled, colour_aware=colour_aware, orientation=policy)
    assert not shapes_match(enlarged, filled, colour_aware=colour_aware, orientation=policy)


def test_invalid_orientation_rejected() -> None:
    with pytest.raises(ValueError, match="Orientation"):
        shape_signature(_object(_grid(("1",))), orientation="arbitrary")


def test_test_input_shape_analysis_is_answer_independent() -> None:
    results = []
    for answer in ([[0]], [[0, 2], [4, 4]]):
        record = _parse_labeled_task({
            "train": [{"input": [[2]], "output": [[1]]}],
            "test": [{"input": [[1, 9], [2, 0]], "output": answer}],
        })
        obj = _object(record.task.test_inputs[0])
        results.append((
            classify_shape(obj), shape_symmetry(obj, colour_aware=True),
            shape_signature(obj, colour_aware=True, orientation="rotations_and_reflections"),
        ))
    assert results[0] == results[1]
