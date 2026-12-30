"""Replay and ambiguity checks for demonstration object correspondence."""

import numpy as np
import pytest

from axiom.data.loader import _parse_labeled_task
from axiom.perception import (
    ColourConflict, Grouping, OrientedColourMap, Scene, ShapeChange, VerifiedTransform, correspond_objects,
    extract_scene, replay_transform,
)


def _scene(*rows: str, grouping: Grouping = "foreground") -> Scene:
    grid = np.array([
        [9 if value == "." else int(value) for value in row] for row in rows
    ], dtype=np.uint8)
    return extract_scene(grid, background=9, grouping=grouping)


def _assert_replay(before: Scene, after: Scene) -> None:
    result = correspond_objects(before, after)
    for candidate in result.iter_candidates():
        source = before.objects[candidate.input_index]
        target = after.objects[candidate.output_index]
        for transform in candidate.transforms:
            origin, mask, pixels = replay_transform(source, transform)
            assert origin == target.bbox[:2]
            np.testing.assert_array_equal(mask, target.mask)
            np.testing.assert_array_equal(pixels, target.pixels)


def test_combined_transform_replays_across_different_canvas_sizes() -> None:
    before = _scene(".....", ".....", ".1...", ".2...", ".30..", ".....")
    after = _scene("..567.", "....4.", "......")
    assert before.shape == (6, 5) and after.shape == (3, 6)
    result = correspond_objects(before, after)
    pair, = result.iter_candidates()
    assert pair.transforms == (
        VerifiedTransform(OrientedColourMap(True, 90, ((0, 4), (1, 5), (2, 6), (3, 7))), (-2, 1)),
    )
    assert pair.transforms[0].recoloured
    assert not pair.transforms[0].unchanged
    assert result.possible_additions == result.possible_removals == ()
    _assert_replay(before, after)


@pytest.mark.parametrize(("rows", "reflected", "degrees"), [
    (("1.", "2.", "30"), False, 0),
    (("..0", "123"), False, 90),
    ((".1", ".2", "03"), True, 0),
])
def test_translation_rotation_and_reflection_have_distinct_descriptors(rows, reflected, degrees) -> None:
    before = _scene("1.", "2.", "30")
    after = _scene(*("." + row for row in rows))
    pair, = correspond_objects(before, after).iter_candidates()
    transform, = pair.transforms
    assert transform.offset == (0, 1)
    assert transform.orientation.reflect_lr is reflected
    assert transform.orientation.rotation_ccw == degrees
    assert not transform.recoloured and not transform.unchanged
    _assert_replay(before, after)


def test_unchanged_and_all_symmetric_orientations_are_preserved() -> None:
    scene = _scene(".4.")
    result = correspond_objects(scene, scene)
    pair, = result.iter_candidates()
    assert len(pair.transforms) == 8 and result.ambiguous_orientation_pairs == 1
    assert sum(transform.unchanged for transform in pair.transforms) == 1
    _assert_replay(scene, scene)


def test_many_colours_can_map_to_the_same_target_colour() -> None:
    before, after = _scene("12", "3."), _scene("44", "4.")
    pair, = correspond_objects(before, after).iter_candidates()
    assert any(transform.orientation.colour_map == ((1, 4), (2, 4), (3, 4))
               for transform in pair.transforms)
    _assert_replay(before, after)


def test_conflicting_recolour_is_geometry_evidence_only() -> None:
    before, after = _scene("11", "1."), _scene("12", "3.")
    result = correspond_objects(before, after)
    assert result.verified == ()
    assert result.colour_conflicts == (ColourConflict((0,), (0,)),)
    assert result.possible_shape_changes == result.possible_additions == result.possible_removals == ()


def test_additions_and_removals_are_possible_without_a_candidate() -> None:
    before, after = _scene("1...."), _scene("...22")
    result = correspond_objects(before, after)
    assert result.verified == result.colour_conflicts == result.possible_shape_changes == ()
    assert result.possible_additions == result.possible_removals == (0,)


@pytest.mark.parametrize(("before", "after", "added", "removed"), [
    (("....",), ("....",), (), ()),
    (("....",), ("..1.",), (0,), ()),
    (("..1.",), ("....",), (), (0,)),
])
def test_empty_scenes(before, after, added, removed) -> None:
    result = correspond_objects(_scene(*before), _scene(*after))
    assert result.verified == ()
    assert result.possible_additions == added and result.possible_removals == removed
    assert result.anchor_context.anchors == ()


def test_shape_change_is_separate_from_verified_transforms() -> None:
    result = correspond_objects(_scene("11.", "..."), _scene("11.", "1.."))
    assert result.verified == ()
    assert result.possible_shape_changes == (ShapeChange(0, 0, 2, 3),)
    assert result.possible_additions == result.possible_removals == ()


@pytest.mark.parametrize("rows", [("22.", "2.."), (".11", "..1")])
def test_shape_change_requires_a_shared_colour_and_half_iou(rows) -> None:
    result = correspond_objects(_scene("11.", "..."), _scene(*rows))
    assert result.possible_shape_changes == ()
    assert result.possible_additions == result.possible_removals == (0,)


def test_one_to_many_is_possible_duplication() -> None:
    result = correspond_objects(_scene("1..."), _scene("1..1"))
    group, = result.verified
    assert group.inputs == (0,) and group.outputs == (0, 1)
    assert result.possible_duplication_sources == result.ambiguous_inputs == (0,)
    assert result.ambiguous_outputs == result.possible_additions == ()


def test_repeated_identical_objects_keep_the_complete_candidate_graph() -> None:
    before, after = _scene("1..1"), _scene(".1..1")
    result = correspond_objects(before, after)
    group, = result.verified
    assert group.inputs == group.outputs == (0, 1)
    assert result.verified_pairs == result.ambiguous_orientation_pairs == 4
    assert result.ambiguous_inputs == result.ambiguous_outputs == (0, 1)
    pairs = [(c.input_index, c.output_index) for c in result.iter_candidates()]
    assert pairs == [(0, 0), (0, 1), (1, 0), (1, 1)]
    assert result.anchor_context.anchors == ()
    assert result == correspond_objects(before, after)
    _assert_replay(before, after)


def test_unique_anchors_supply_spatial_context_on_both_sides() -> None:
    result = correspond_objects(
        _scene("1..2", "...2", grouping="same_colour"),
        _scene("12..", ".2..", grouping="same_colour"),
    )
    context = result.anchor_context
    assert context.anchors == ((0, 0), (1, 1))
    before, = context.input_relationships
    after, = context.output_relationships
    assert not before.edge_contact and after.edge_contact
    assert before.minimum_manhattan_distance == 3
    assert after.minimum_manhattan_distance == 1


def test_demonstration_correspondence_is_independent_of_expected_test_grids() -> None:
    results = []
    for answer in ([[9]], [[3, 2], [1, 0]]):
        task = _parse_labeled_task({
            "train": [{"input": [[1, 9]], "output": [[9, 2]]}],
            "test": [{"input": [[2, 9]], "output": answer}],
        }).task
        demo, = task.demonstrations
        results.append(correspond_objects(extract_scene(demo.input, background=9),
                                          extract_scene(demo.output, background=9)))
    assert results[0] == results[1] and results[0].verified_pairs == 1
