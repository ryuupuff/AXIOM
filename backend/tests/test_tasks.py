"""Verify the Explorer contract and exercise the development-only loader."""

import json
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from axiom.data import SolverTask, splits
from backend.axiom_api.main import create_app
from backend.axiom_api.v1 import tasks as tasks_api

ROOT = Path(__file__).resolve().parents[2]
TASKS_PATH = "/api/v1/tasks"
IDS = ("001234ab", "abcd0000", "deadbeef")


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def local_tasks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    files = {}
    for index, task_id in enumerate(IDS):
        path = tmp_path / f"{task_id}.json"
        record = {
            "train": [{"input": [[0, 1]], "output": [[2], [3]]}] * (index + 1),
            "test": [{"input": [[index]], "output": [[9, 9, 9]]}] * (2 if index == 1 else 1),
        }
        path.write_text(json.dumps(record), encoding="utf-8")
        files[task_id] = path

    def split_files(root: Path, split: str) -> dict[str, Path]:
        assert root == tmp_path and split == "development"
        return files

    monkeypatch.setattr(splits, "_split_files", split_files)
    return files


def _client(root: Path) -> AsyncClient:
    return AsyncClient(transport=ASGITransport(app=create_app(root)), base_url="http://localhost")


@pytest.mark.anyio
async def test_list_paginates_searches_and_filters(tmp_path: Path, local_tasks: dict[str, Path]) -> None:
    async with _client(tmp_path) as client:
        first = (await client.get(TASKS_PATH, params={"page_size": 2})).json()
        second = (await client.get(TASKS_PATH, params={"page": 2, "page_size": 2})).json()
        assert first == {
            "split": "development", "page": 1, "page_size": 2, "total": 3,
            "items": [
                {"id": IDS[0], "demonstration_count": 1, "test_input_count": 1},
                {"id": IDS[1], "demonstration_count": 2, "test_input_count": 2},
            ],
        }
        assert [item["id"] for item in second["items"]] == [IDS[2]]
        filtered = await client.get(TASKS_PATH, params={
            "q": " ABCD ", "min_demonstrations": 2, "test_inputs": "multiple",
        })
        assert filtered.json()["items"] == [first["items"][1]]
        assert (await client.get(TASKS_PATH, params={"q": "no such puzzle"})).json()["total"] == 0
        assert (await client.get(TASKS_PATH, params={"page": 99})).json()["items"] == []


@pytest.mark.anyio
async def test_detail_is_independent_of_expected_test_outputs(
    tmp_path: Path, local_tasks: dict[str, Path],
) -> None:
    task_path = f"{TASKS_PATH}/{IDS[1].upper()}"
    async with _client(tmp_path) as client:
        original = await client.get(task_path)
    record_path = local_tasks[IDS[1]]
    record = json.loads(record_path.read_text(encoding="utf-8"))
    for pair in record["test"]:
        pair["output"] = [[8], [8]]
    record_path.write_text(json.dumps(record), encoding="utf-8")

    async with _client(tmp_path) as client:
        replaced = await client.get(task_path)
        first = await client.get(f"{TASKS_PATH}/{IDS[0]}")
        last = await client.get(f"{TASKS_PATH}/{IDS[2]}")
    assert original.status_code == replaced.status_code == 200
    assert original.json() == replaced.json() == {
        "id": IDS[1], "split": "development", "position": 2, "total": 3,
        "previous_id": IDS[0], "next_id": IDS[2],
        "demonstrations": [{"input": [[0, 1]], "output": [[2], [3]]}] * 2,
        "test_inputs": [[[1]], [[1]]],
    }
    assert first.json()["previous_id"] is None
    assert last.json()["next_id"] is None


@pytest.mark.anyio
async def test_rejects_invalid_queries_and_task_ids(tmp_path: Path, local_tasks: dict[str, Path]) -> None:
    async with _client(tmp_path) as client:
        for params in (
            {"page": 0}, {"page_size": 101}, {"q": "a" * 33}, {"min_demonstrations": 0},
            {"test_inputs": "none"}, {"split": "validation"}, {"split": "evaluation"},
        ):
            assert (await client.get(TASKS_PATH, params=params)).status_code == 422
        assert (await client.get(f"{TASKS_PATH}/not-a-task")).status_code == 422
        assert (await client.get(f"{TASKS_PATH}/ffffffff")).status_code == 404
        assert (await client.get(f"{TASKS_PATH}/{IDS[0]}", params={"split": "validation"})).status_code == 422
        assert (await client.get(f"{TASKS_PATH}/{IDS[0]}", params={"split": "evaluation"})).status_code == 422
        assert (await client.get("/api/v1/datasets/evaluation")).status_code == 404


@pytest.mark.anyio
async def test_unavailable_dataset_does_not_break_health_or_cache_the_failure(
    tmp_path: Path, local_tasks: dict[str, Path], monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(*_args: object) -> None:
        raise ValueError("private checkout path")

    async with _client(tmp_path) as client:
        with monkeypatch.context() as broken:
            broken.setattr(tasks_api, "load_split", fail)
            response = await client.get(TASKS_PATH)
            assert response.status_code == 503
            assert response.json() == {"detail": "ARC development dataset is unavailable"}
            assert (await client.get("/api/v1/health")).status_code == 200
        assert (await client.get(TASKS_PATH)).json()["total"] == len(local_tasks)


@pytest.mark.anyio
async def test_pinned_checkout_exposes_exactly_the_development_manifest(monkeypatch: pytest.MonkeyPatch) -> None:
    dataset = ROOT / "datasets" / "ARC-AGI"
    if not (dataset / ".git").exists():
        pytest.skip("pinned ARC checkout absent")
    manifest = json.loads((ROOT / "configs" / "splits" / "arc_agi_1.json").read_text(encoding="utf-8"))
    opened: list[str] = []
    read_task = splits._load_training_file

    def record_read(path: Path) -> SolverTask:
        assert path.parent == dataset / "data" / "training"
        opened.append(path.stem)
        return read_task(path)

    monkeypatch.setattr(splits, "_load_training_file", record_read)
    async with _client(dataset) as client:
        collected = []
        for page in range(1, 5):
            response = await client.get(TASKS_PATH, params={"page": page, "page_size": 100})
            assert response.status_code == 200
            payload = response.json()
            assert payload["total"] == 320
            collected.extend(item["id"] for item in payload["items"])
        held_back = manifest["validation"][0]
        assert (await client.get(f"{TASKS_PATH}/{held_back}")).status_code == 404
    assert collected == opened == manifest["development"]
    assert len(set(collected)) == 320
