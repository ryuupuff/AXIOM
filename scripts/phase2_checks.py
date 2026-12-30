"""Correctness gates for the Phase 2 corpus benchmark."""

import hashlib
import json
from itertools import combinations
from math import hypot, isclose

import numpy as np

from axiom.data import Grid
from axiom.perception import (
    Scene, classify_shape, iter_relationships, scene_to_dict, shape_signature, shape_symmetry,
)
from benchmark_correspondence import _verify


def _descriptor(obj) -> tuple:
    return (
        classify_shape(obj), shape_symmetry(obj), shape_symmetry(obj, colour_aware=True),
        shape_signature(obj, orientation="rotations_and_reflections"),
        shape_signature(obj, colour_aware=True, orientation="rotations_and_reflections"),
    )


def _geometry(scene: Scene, repeated: Scene, source: Grid) -> None:
    assert (scene.shape, scene.background, scene.background_candidates, scene.connectivity, scene.grouping) == (
        repeated.shape, repeated.background, repeated.background_candidates, repeated.connectivity, repeated.grouping,
    )
    np.testing.assert_array_equal(scene.raw_grid, source)
    np.testing.assert_array_equal(scene.reconstruct(), source)
    coverage = np.zeros(scene.shape, dtype=np.uint16)
    previous = (-1, -1)
    for obj, other in zip(scene.objects, repeated.objects, strict=True):
        top, left, bottom, right = obj.bbox
        assert 0 <= top < bottom <= scene.shape[0] and 0 <= left < right <= scene.shape[1]
        assert obj.mask.shape == (bottom - top, right - left)
        rows, columns = np.nonzero(obj.mask)
        assert obj.area == len(rows) == len(obj.pixels) > 0
        assert rows.min() == columns.min() == 0
        assert rows.max() == obj.height - 1 and columns.max() == obj.width - 1
        first = (top + int(rows[0]), left + int(columns[0]))
        assert first > previous
        previous = first
        np.testing.assert_array_equal(obj.pixels, source[top + rows, left + columns])
        assert obj.colour_counts == tuple(map(int, np.bincount(obj.pixels, minlength=10)))
        assert obj.colours == tuple(i for i, count in enumerate(obj.colour_counts) if count)
        assert obj.aspect_ratio == obj.width / obj.height
        assert obj.fill_ratio == len(rows) / obj.mask.size
        for measured, reference in zip(obj.centroid, (top + rows.mean(), left + columns.mean()), strict=True):
            assert isclose(measured, reference, abs_tol=1e-12, rel_tol=0)
        assert _descriptor(obj) == _descriptor(other)
        coverage[top:bottom, left:right] += obj.mask
    expected = np.ones(scene.shape, dtype=bool) if scene.background is None else source != scene.background
    np.testing.assert_array_equal(coverage, expected)


def _relations(scene: Scene, repeated: Scene) -> tuple[tuple, tuple, int]:
    first, second = [], []
    pairs = 0
    expected_indices = combinations(range(len(scene.objects)), 2)
    for indices, a, b in zip(expected_indices, iter_relationships(scene), iter_relationships(repeated), strict=True):
        assert (a.first, a.second) == indices
        assert a == b
        assert a.minimum_manhattan_distance >= 1
        assert a.edge_contact == (a.minimum_manhattan_distance == 1)
        r1, c1 = scene.objects[a.first].centroid
        r2, c2 = scene.objects[a.second].centroid
        assert a.row_offset == r2 - r1 and a.column_offset == c2 - c1
        assert a.centroid_distance == hypot(r2 - r1, c2 - c1)
        assert not a.first_encloses_second or a.first_bbox_contains_second
        assert not a.second_encloses_first or a.second_bbox_contains_first
        if a.first == 0:
            first.append(a)
            second.append(b)
        pairs += 1
    return tuple(first), tuple(second), pairs


def _serialized_reconstruction(payload: str, source: Grid) -> None:
    record = json.loads(payload)
    background = record["segmentation"]["background"]
    rebuilt = np.full(record["shape"], 0 if background is None else background, dtype=np.uint8)
    for index, obj in enumerate(record["objects"]):
        assert obj["id"] == index
        top, left, bottom, right = obj["bbox"]
        rebuilt[top:bottom, left:right][np.array(obj["mask"], dtype=bool)] = obj["pixels"]
    np.testing.assert_array_equal(rebuilt, source)


def audit_case(
    sources: tuple[Grid, ...], scenes: tuple[Scene, ...], repeated: tuple[Scene, ...],
    correspondence, repeated_correspondence,
) -> tuple[dict[str, int], str]:
    """Compare two extractions and replay the verified groups of a demonstration."""
    replays = 0
    if correspondence is not None:
        assert correspondence == repeated_correspondence
        replays = _verify(scenes[0], scenes[1], correspondence)

    digest = hashlib.sha256()
    relationships = 0
    for side, (source, scene, repeat) in enumerate(zip(sources, scenes, repeated, strict=True)):
        _geometry(scene, repeat, source)
        first, second, count = _relations(scene, repeat)
        relationships += count
        payload = json.dumps(scene_to_dict(
            scene, relationships=first, correspondence=correspondence if side == 1 else None,
        ), allow_nan=False, separators=(",", ":"))
        repeated_payload = json.dumps(scene_to_dict(
            repeat, relationships=second, correspondence=repeated_correspondence if side == 1 else None,
        ), allow_nan=False, separators=(",", ":"))
        assert payload == repeated_payload
        _serialized_reconstruction(payload, source)
        digest.update(payload.encode("utf-8") + b"\n")
    return {
        "scenes_checked": len(scenes), "relationship_pairs_checked": relationships,
        "replayed_group_orientations": replays, "failures": 0,
    }, digest.hexdigest()
