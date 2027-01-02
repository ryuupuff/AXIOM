"""Check separation, laziness, and bounded perception on solver-visible data."""

import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from httpx import ASGITransport, AsyncClient

from axiom.data import splits
from axiom.perception import ObjectRelationship, extract_scene, replay_transform
from axiom.perception.correspondence import OrientedColourMap, VerifiedTransform
from backend.axiom_api.main import DEFAULT_DATASET_ROOT, create_app
from backend.axiom_api.v1 import perception as api

TASK_ID = "deadbeef"
ROOT = f"/api/v1/tasks/{TASK_ID}"
INPUT = f"{ROOT}/scenes/demo-input/0"
OUTPUT = f"{ROOT}/scenes/demo-output/0"
TEST_INPUT = f"{ROOT}/scenes/test-input/0"
BEFORE = [[0, 1, 0, 2], [0, 1, 0, 0], [0, 0, 0, 0]]
AFTER = [[0, 0, 0, 0], [3, 3, 0, 4], [0, 0, 0, 0]]


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def task_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / f"{TASK_ID}.json"
    path.write_text(json.dumps({
        "train": [
            {"input": BEFORE, "output": AFTER},
            {"input": [[1, 1, 0], [1, 0, 0]], "output": [[1, 2, 0], [3, 0, 0]]},
            {"input": [[1, 1, 0], [0, 0, 0]], "output": [[1, 1, 0], [1, 0, 0]]},
        ],
        "test": [{"input": [[0, 7], [7, 0]], "output": [[9, 9, 9]]}],
    }), encoding="utf-8")

    def development(root: Path, split: str) -> dict[str, Path]:
        assert root == tmp_path and split == "development"
        return {TASK_ID: path}

    monkeypatch.setattr(splits, "_split_files", development)
    return path


def _client(root: Path) -> AsyncClient:
    return AsyncClient(transport=ASGITransport(app=create_app(root)), base_url="http://localhost")


async def _get(client: AsyncClient, path: str, **params):
    response = await client.get(path, params=params)
    assert response.status_code == 200, response.text
    return response.json()


@pytest.mark.anyio
async def test_initial_scenes_and_exports_defer_heavy_work(task_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    extract = api.extract_scene

    def capture(*args, **kwargs):
        calls.append(kwargs)
        return extract(*args, **kwargs)

    def unexpected(*_args, **_kwargs):
        pytest.fail("Scene and export routes must not trigger downstream analysis")

    monkeypatch.setattr(api, "extract_scene", capture)
    monkeypatch.setattr(api, "classify_shape", unexpected)
    monkeypatch.setattr(api, "iter_relationships", unexpected)
    monkeypatch.setattr(api, "correspond_objects", unexpected)
    async with _client(task_file.parent) as client:
        scene = await _get(client, INPUT)
        assert await _get(client, INPUT) == scene
        assert scene["background"] == 0 and scene["shape"] == [3, 4]
        assert scene["objects"][0] == {
            "id": 0, "bbox": [0, 1, 2, 2], "centroid": [0.5, 1.0], "cells": [[0, 1], [1, 1]],
        }
        export = await client.get(f"{INPUT}/export")
        assert export.status_code == 200 and 'filename="deadbeef-demo-input-1.json"' in export.headers["content-disposition"]
        data = export.json()
        assert data["schema_version"] == 1
        assert data["inspection"] == {"task_id": TASK_ID, "role": "demo-input", "entry": 0, "background_choice": "border"}
        expected = np.zeros(data["shape"], dtype=np.uint8)
        for obj in data["objects"]:
            top, left, bottom, right = obj["bbox"]
            expected[top:bottom, left:right][np.array(obj["mask"])] = obj["pixels"]
        np.testing.assert_array_equal(expected, BEFORE)
        assert "relationships" not in data and "correspondence" not in data
        await _get(client, INPUT, connectivity=8, grouping="foreground", background="none")
    assert calls == [
        {"background": 0, "connectivity": 4, "grouping": "same_colour"},
        {"background": None, "connectivity": 8, "grouping": "foreground"},
    ]


@pytest.mark.anyio
async def test_properties_relationships_and_connectivity(task_file: Path) -> None:
    async with _client(task_file.parent) as client:
        obj = await _get(client, f"{INPUT}/objects/0")
        assert obj["shape_kind"] == "vertical_line"
        assert obj["area"] == 2 and obj["colour_counts"][1] == 2 and obj["dominant_colours"] == [1]
        assert obj["symmetry"]["rotations"] == [180]
        pairs = await _get(client, f"{INPUT}/objects/0/relationships")
        assert pairs["total"] == 1 and pairs["page_size"] == 24
        pair, = pairs["items"]
        assert (pair["first"], pair["second"], pair["minimum_manhattan_distance"]) == (0, 1, 2)
        assert (await _get(client, f"{INPUT}/objects/0/relationships", page=2))["items"] == []
        four = await _get(client, TEST_INPUT, background="0", connectivity=4)
        eight = await _get(client, TEST_INPUT, background="0", connectivity=8)
        assert len(four["objects"]) == 2 and len(eight["objects"]) == 1


@pytest.mark.anyio
async def test_verified_transforms_replay_and_heuristics_stay_separate(task_file: Path) -> None:
    async with _client(task_file.parent) as client:
        result = await _get(client, f"{ROOT}/demonstrations/0/correspondence", side="input", object_id=0)
        match, = result["items"]
        assert (match["kind"], match["input_id"], match["output_id"]) == ("verified", 0, 0)
        assert len(match["transforms"]) > 1 and result["raster_comparisons"] <= api.COMPARISON_LIMIT
        source = extract_scene(np.array(BEFORE, dtype=np.uint8), background=0).objects[0]
        target = extract_scene(np.array(AFTER, dtype=np.uint8), background=0).objects[0]
        for value in match["transforms"]:
            orientation = value["orientation"]
            origin, mask, pixels = replay_transform(source, VerifiedTransform(
                OrientedColourMap(orientation["reflect_lr"], orientation["rotation_ccw"],
                                  tuple(tuple(pair) for pair in orientation["colour_map"])),
                tuple(value["offset"]),
            ))
            assert origin == target.bbox[:2]
            np.testing.assert_array_equal(mask, target.mask)
            np.testing.assert_array_equal(pixels, target.pixels)
        mirrored = await _get(client, f"{ROOT}/demonstrations/0/correspondence", side="output", object_id=0)
        assert mirrored == result
        for entry, kind in [(1, "colour_conflict"), (2, "shape_change")]:
            heuristic = await _get(client, f"{ROOT}/demonstrations/{entry}/correspondence",
                                   side="input", object_id=0, grouping="foreground",
                                   input_background="0", output_background="0")
            hypothesis, = heuristic["items"]
            assert hypothesis["kind"] == kind and hypothesis["transforms"] == []
            if kind == "shape_change":
                assert hypothesis["iou"] == pytest.approx(2 / 3)


@pytest.mark.anyio
async def test_test_scenes_are_independent_of_labels_and_restrict_scope(task_file: Path) -> None:
    async with _client(task_file.parent) as client:
        original = await _get(client, TEST_INPUT)
        exported = await _get(client, f"{TEST_INPUT}/export")
        assert exported["grid"] == [[0, 7], [7, 0]]
        for path in (INPUT, f"{INPUT}/objects/0", f"{INPUT}/objects/0/relationships", f"{INPUT}/export"):
            assert (await client.get(path.replace(TASK_ID, "ffffffff"))).status_code == 404
            assert (await client.get(path, params={"split": "validation"})).status_code == 422
        assert (await client.get(TEST_INPUT.replace("test-input", "test-output"))).status_code == 422
        assert (await client.get(f"{ROOT}/scenes/test-input/1")).status_code == 404
        assert (await client.get(f"{INPUT}/objects/80")).status_code == 404
        assert (await client.get(INPUT, params={"connectivity": "6"})).status_code == 422
    edited = json.loads(task_file.read_text(encoding="utf-8"))
    edited["test"][0]["output"] = [[8], [8]]
    task_file.write_text(json.dumps(edited), encoding="utf-8")
    async with _client(task_file.parent) as client:
        assert await _get(client, TEST_INPUT) == original
        assert await _get(client, f"{TEST_INPUT}/export") == exported


@pytest.mark.anyio
async def test_comparison_budget_failure_is_explicit_and_never_cached(
    task_file: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(api, "COMPARISON_LIMIT", 1)
    async with _client(task_file.parent) as client:
        path = f"{ROOT}/demonstrations/0/correspondence"
        response = await client.get(path, params={"side": "input", "object_id": 0})
        assert response.status_code == 422
        assert response.json()["detail"]["code"] == "comparison_limit"
        assert response.json()["detail"]["limit"] == 1
        monkeypatch.setattr(api, "COMPARISON_LIMIT", 2048)
        assert (await _get(client, path, side="input", object_id=0))["total"] == 1


@pytest.mark.anyio
async def test_dense_development_scene_uses_selected_and_paged_analysis(monkeypatch: pytest.MonkeyPatch) -> None:
    if not (DEFAULT_DATASET_ROOT / ".git").exists():
        pytest.skip("pinned ARC checkout absent")
    import axiom.perception.correspondence as engine

    def forbidden(*_args, **_kwargs):
        pytest.fail("Web correspondence must not compute anchor relationships")

    monkeypatch.setattr(engine, "iter_relationships", forbidden)
    generated = []
    relationship_iterator = api.iter_relationships

    def track(scene, *, involving=None) -> Iterator[ObjectRelationship]:
        assert involving == {0}
        for record in relationship_iterator(scene, involving=involving):
            generated.append(record)
            yield record

    monkeypatch.setattr(api, "iter_relationships", track)
    dense = "/api/v1/tasks/484b58aa"
    async with _client(DEFAULT_DATASET_ROOT) as client:
        source = await _get(client, f"{dense}/scenes/demo-input/0", background="none")
        target = await _get(client, f"{dense}/scenes/demo-output/0", background="none")
        assert (len(source["objects"]), len(target["objects"])) == (785, 841)
        assert sum(len(obj["cells"]) for obj in target["objects"]) == 29 * 29
        assert generated == []
        path = f"{dense}/scenes/demo-output/0/objects/0/relationships"
        page = await _get(client, path, background="none")
        assert page["total"] == len(generated) == 840 and len(page["items"]) == 24
        next_page = await _get(client, path, background="none", page=2)
        assert len(next_page["items"]) == 24 and len(generated) == 840
        candidate_ids = []
        for number in (1, 2):
            matches = await _get(client, f"{dense}/demonstrations/0/correspondence",
                                 side="input", object_id=0, input_background="none", output_background="none", page=number)
            assert matches["total"] == 841 and len(matches["items"]) == 24
            assert matches["raster_comparisons"] <= 2048
            candidate_ids.extend(candidate["output_id"] for candidate in matches["items"])
        assert len(set(candidate_ids)) == 48
