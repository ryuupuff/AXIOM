"""Synthetic grids exercise perception without opening the dataset."""

import pickle
from dataclasses import replace

import numpy as np
import pytest

from axiom.data.loader import _parse_labeled_task
from axiom.perception import BackgroundCandidates, detect_background, extract_scene


def test_background_ties_and_disagreement_remain_available() -> None:
    grid = np.array([
        [7, 9, 7, 9, 7],
        [9, 2, 2, 2, 9],
        [7, 2, 2, 2, 7],
        [9, 2, 2, 2, 9],
        [7, 9, 7, 9, 7],
    ], dtype=np.uint8)
    hypotheses = BackgroundCandidates(border=(7, 9), whole_grid=(2,))
    assert detect_background(grid) == hypotheses
    for background in (None, 7, 9, 2, 0):
        scene = extract_scene(grid, background=background)
        assert scene.background_candidates == hypotheses
        assert scene.background == background
        expected_area = grid.size if background is None else np.count_nonzero(grid != background)
        assert sum(obj.area for obj in scene.objects) == expected_area
        np.testing.assert_array_equal(scene.reconstruct(), grid)


@pytest.mark.parametrize("values", [[[4, 5, 4], [5, 5, 4]], [[4, 5]], [[4], [5]]])
def test_border_counts_each_cell_once(values: list[list[int]]) -> None:
    grid = np.array(values, dtype=np.uint8)
    assert detect_background(grid) == BackgroundCandidates((4, 5), (4, 5))


@pytest.mark.parametrize(("connectivity", "areas"), [(4, [1, 1]), (8, [2])])
@pytest.mark.parametrize("grouping", ["same_colour", "foreground"])
def test_diagonal_connectivity(connectivity, areas, grouping) -> None:
    grid = np.array([[2, 7], [7, 2]], dtype=np.uint8)
    scene = extract_scene(grid, background=7, connectivity=connectivity, grouping=grouping)
    assert scene.connectivity == connectivity
    assert [obj.area for obj in scene.objects] == areas
    np.testing.assert_array_equal(scene.reconstruct(), grid)


def test_grouping_retains_colours_masks_and_geometry() -> None:
    grid = np.array([[7, 5, 7, 3], [7, 3, 0, 7], [1, 7, 7, 7]], dtype=np.uint8)
    monochrome = extract_scene(grid, background=7, grouping="same_colour")
    multicolour = extract_scene(grid, background=7, grouping="foreground")
    assert [obj.colours for obj in monochrome.objects] == [(5,), (3,), (3,), (0,), (1,)]
    assert [obj.colours for obj in multicolour.objects] == [(0, 3, 5), (3,), (1,)]
    obj = multicolour.objects[0]
    assert obj.bbox == (0, 1, 2, 3)
    assert obj.area == 3
    assert obj.centroid == pytest.approx((2 / 3, 4 / 3))
    assert obj.fill_ratio == 3 / 4
    assert obj.colour_counts == (1, 0, 0, 1, 0, 1, 0, 0, 0, 0)
    assert obj.dominant_colours == (0, 3, 5)
    assert not obj.mask.flags.writeable and not obj.pixels.flags.writeable
    np.testing.assert_array_equal(obj.mask, [[True, False], [True, True]])
    np.testing.assert_array_equal(obj.pixels, [5, 3, 0])
    np.testing.assert_array_equal(monochrome.reconstruct(), grid)
    # The reconstruction still works when the stored raw image is unavailable.
    without_raw = replace(multicolour, raw_grid=np.empty((0, 0), dtype=np.uint8))
    np.testing.assert_array_equal(without_raw.reconstruct(), grid)


@pytest.mark.parametrize("shape", [(1, 1), (1, 5), (5, 1), (3, 4)])
def test_uniform_grids_allow_empty_or_single_object_scenes(shape: tuple[int, int]) -> None:
    grid = np.full(shape, 6, dtype=np.uint8)
    empty = extract_scene(grid, background=6)
    foreground = extract_scene(grid)
    assert empty.background_candidates == BackgroundCandidates((6,), (6,))
    assert empty.objects == ()
    assert len(foreground.objects) == 1 and foreground.objects[0].area == grid.size
    np.testing.assert_array_equal(empty.reconstruct(), grid)
    np.testing.assert_array_equal(foreground.reconstruct(), grid)
    obj = foreground.objects[0]
    height, width = shape
    assert (obj.height, obj.width) == shape
    assert obj.aspect_ratio == width / height
    assert obj.fill_ratio == 1
    assert obj.centroid == ((height - 1) / 2, (width - 1) / 2)
    assert obj.colour_counts == (0, 0, 0, 0, 0, 0, grid.size, 0, 0, 0)
    assert obj.dominant_colours == (6,)


def test_ring_descriptors_include_a_centroid_inside_the_hole() -> None:
    grid = np.full((5, 6), 7, dtype=np.uint8)
    grid[1:4, 2:5] = 4
    grid[2, 3] = 7
    scene = extract_scene(grid, background=7)
    obj, = scene.objects
    assert obj.centroid == (2.0, 3.0)
    assert (obj.height, obj.width) == (3, 3)
    assert obj.aspect_ratio == 1
    assert obj.fill_ratio == 8 / 9
    assert obj.colour_counts[4] == obj.area == 8
    np.testing.assert_array_equal(scene.reconstruct(), grid)


def test_centroid_and_aspect_ratio_use_row_column_axes() -> None:
    grid = np.array([[7, 7, 7, 7, 7], [7, 7, 2, 2, 2]], dtype=np.uint8)
    obj, = extract_scene(grid, background=7).objects
    assert (obj.height, obj.width) == (1, 3)
    assert obj.aspect_ratio == 3
    assert obj.centroid == (1.0, 3.0)


@pytest.mark.parametrize(("pixels", "expected"), [
    ([9, 3, 9, 0, 3], (3, 9)),
    ([0, 0, 9], (0,)),
])
def test_dominant_colours_use_frequency_and_keep_ties(
    pixels: list[int], expected: tuple[int, ...],
) -> None:
    grid = np.array([pixels], dtype=np.uint8)
    obj, = extract_scene(grid, grouping="foreground").objects
    assert obj.colour_counts == tuple(pixels.count(colour) for colour in range(10))
    assert sum(obj.colour_counts) == obj.area
    assert obj.dominant_colours == expected


def test_order_uses_first_occupied_cell_and_raw_grid_is_a_snapshot() -> None:
    grid = np.array([[0, 9, 0, 1], [0, 0, 0, 1], [1, 1, 1, 1]], dtype=np.uint8)
    grid = grid.T.copy().T  # An ARC grid need not be C-contiguous.
    expected = grid.copy()
    first = extract_scene(grid, background=0)
    second = extract_scene(grid, background=0)
    assert pickle.dumps(first) == pickle.dumps(second)
    assert [obj.colours for obj in first.objects] == [(9,), (1,)]
    assert first.objects[1].bbox == (0, 0, 3, 4)
    assert not first.raw_grid.flags.writeable
    np.testing.assert_array_equal(grid, expected)
    grid.fill(4)
    np.testing.assert_array_equal(first.raw_grid, expected)
    np.testing.assert_array_equal(first.reconstruct(), expected)


@pytest.mark.parametrize("grid", [
    np.array([0], dtype=np.uint8), np.empty((0, 1), dtype=np.uint8),
    np.zeros((31, 1), dtype=np.uint8), np.array([[10]], dtype=np.uint8),
    np.array([[True]]), np.array([[1.0]]),
])
def test_invalid_grids_rejected_before_opencv(grid: np.ndarray) -> None:
    with pytest.raises(ValueError, match="ARC grid"):
        extract_scene(grid)


@pytest.mark.parametrize("options", [
    {"background": True}, {"background": 10},
    {"connectivity": 6}, {"connectivity": 4.0}, {"grouping": "other"},
])
def test_invalid_segmentation_settings_rejected(options: dict) -> None:
    with pytest.raises(ValueError):
        extract_scene(np.array([[0]], dtype=np.uint8), **options)


def test_test_input_scenes_do_not_depend_on_expected_answers() -> None:
    def make_record(answer: list[list[int]]):
        return _parse_labeled_task({
            "train": [{"input": [[0]], "output": [[1]]}],
            "test": [{"input": [[7, 3]], "output": answer}],
        })

    first, second = make_record([[2]]), make_record([[5, 6], [8, 9]])
    assert first.expected_outputs[0].shape != second.expected_outputs[0].shape
    scenes = [extract_scene(item.task.test_inputs[0]) for item in (first, second)]
    assert pickle.dumps(scenes[0]) == pickle.dumps(scenes[1])
    with pytest.raises(ValueError, match="ARC grid"):
        extract_scene(first)
