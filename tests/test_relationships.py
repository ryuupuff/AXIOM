"""Spatial predicates on synthetic ARC scenes."""

import json
from dataclasses import asdict, FrozenInstanceError
from math import sqrt

import numpy as np
import pytest

from axiom.data import Grid
from axiom.data.loader import _parse_labeled_task
from axiom.perception import (
    Connectivity, ObjectRelationship, extract_scene, iter_relationships,
)


def _grid(*rows: str) -> Grid:
    return np.array([
        [0 if cell == "." else int(cell) for cell in row] for row in rows
    ], dtype=np.uint8)


def _relationship(*rows: str, connectivity: Connectivity = 4) -> ObjectRelationship:
    scene = extract_scene(_grid(*rows), background=0, connectivity=connectivity)
    pair, = iter_relationships(scene)
    return pair


@pytest.mark.parametrize(("rows", "edge", "diagonal", "distance"), [
    (("12",), True, False, 1),
    (("1.", ".2"), False, True, 2),
    (("12", "12"), True, True, 1),
    (("1.2",), False, False, 2),
    (("1..", "...", "..2"), False, False, 4),
    (("1.", "2."), True, False, 1),
])
@pytest.mark.parametrize("connectivity", [4, 8])
def test_contact_and_cell_distance(rows, edge, diagonal, distance, connectivity) -> None:
    pair = _relationship(*rows, connectivity=connectivity)
    assert (pair.edge_contact, pair.diagonal_contact) == (edge, diagonal)
    assert pair.minimum_manhattan_distance == distance


def test_row_alignment_uses_fractional_centroids() -> None:
    pair = _relationship("1..2", "1..2")
    assert (pair.row_offset, pair.column_offset) == (0, 3)
    assert pair.horizontally_aligned and pair.row_position == "aligned"
    assert not pair.vertically_aligned and pair.column_position == "right"
    assert pair.centroid_distance == pair.minimum_manhattan_distance == 3


def test_column_alignment_uses_fractional_centroids() -> None:
    pair = _relationship(".11.", "....", ".22.")
    assert (pair.row_offset, pair.column_offset) == (2, 0)
    assert pair.centroid_distance == 2
    assert pair.vertically_aligned and pair.column_position == "aligned"
    assert not pair.horizontally_aligned and pair.row_position == "below"


def test_relative_position_uses_centroids_even_when_boxes_overlap() -> None:
    above = _relationship("1..2", "1...", "1...")
    assert (above.row_offset, above.column_offset) == (-1, 3)
    assert above.row_position == "above" and above.column_position == "right"
    assert above.centroid_distance == sqrt(10)
    left = _relationship("..1", "...", "2..")
    assert left.row_position == "below" and left.column_position == "left"


def test_closed_ring_encloses_without_contact() -> None:
    pair = _relationship("11111", "1...1", "1.2.1", "1...1", "11111")
    assert pair.first_bbox_contains_second and pair.first_encloses_second
    assert not pair.second_bbox_contains_first and not pair.second_encloses_first
    assert pair.minimum_manhattan_distance == 2 and pair.centroid_distance == 0
    assert pair.horizontally_aligned and pair.vertically_aligned
    assert not pair.edge_contact and not pair.diagonal_contact


@pytest.mark.parametrize("connectivity", [4, 8])
def test_enclosure_uses_four_neighbour_escape_independently_of_extraction(connectivity) -> None:
    open_side = _relationship("1.1", "121", "111", connectivity=connectivity)
    open_corner = _relationship(".11", "121", "111", connectivity=connectivity)
    assert open_side.first_bbox_contains_second and not open_side.first_encloses_second
    assert open_corner.first_bbox_contains_second and open_corner.first_encloses_second


def test_the_entire_object_must_fit_inside_one_hole() -> None:
    pair = _relationship("1111", "1211", "1121", "1111", connectivity=8)
    assert pair.first_bbox_contains_second and not pair.first_encloses_second


def test_box_containment_is_inclusive_and_directional() -> None:
    shared_edge = _relationship(".21", "..1", "111")
    assert not shared_edge.first_bbox_contains_second and shared_edge.second_bbox_contains_first
    assert not shared_edge.second_encloses_first
    equal_boxes = _relationship("12", "21", connectivity=8)
    assert equal_boxes.first_bbox_contains_second and equal_boxes.second_bbox_contains_first
    assert not equal_boxes.first_encloses_second and not equal_boxes.second_encloses_first


@pytest.mark.parametrize("grid", [_grid("."), _grid("1")])
def test_scenes_with_fewer_than_two_objects_have_no_pairs(grid: Grid) -> None:
    assert tuple(iter_relationships(extract_scene(grid, background=0))) == ()


def test_pair_records_follow_scene_order_and_are_immutable() -> None:
    grid = _grid("1.2", ".3.", "4.5")
    scene = extract_scene(grid, background=0)
    pairs = tuple(iter_relationships(scene))
    assert [(pair.first, pair.second) for pair in pairs] == [
        (i, j) for i in range(5) for j in range(i + 1, 5)
    ]
    assert pairs == tuple(iter_relationships(scene))
    assert json.loads(json.dumps(asdict(pairs[0])))["edge_contact"] is False
    with pytest.raises(FrozenInstanceError):
        pairs[0].first = 3
    np.testing.assert_array_equal(scene.reconstruct(), grid)


def test_relationships_from_test_inputs_are_answer_independent() -> None:
    pairs = []
    for answer in ([[0]], [[1, 2], [3, 4]]):
        record = _parse_labeled_task({
            "train": [{"input": [[0]], "output": [[1]]}],
            "test": [{"input": [[1, 2], [0, 3]], "output": answer}],
        })
        scene = extract_scene(record.task.test_inputs[0], background=0)
        pairs.append(tuple(iter_relationships(scene)))
    assert pairs[0] == pairs[1] and len(pairs[0]) == 3


def test_relationship_filter_keeps_order_and_both_endpoint_directions() -> None:
    scene = extract_scene(_grid("1.2", ".3.", "4.5"), background=0)
    expected = tuple(
        pair for pair in iter_relationships(scene) if {pair.first, pair.second} & {1, 3}
    )
    assert tuple(iter_relationships(scene, involving={3, 1})) == expected
    assert tuple(iter_relationships(scene, involving=set())) == ()
