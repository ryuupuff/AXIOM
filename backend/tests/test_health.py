"""Check the versioned API surface without a dataset checkout."""

import asyncio
from importlib.metadata import version
from pathlib import Path
from typing import NoReturn

from httpx import ASGITransport, AsyncClient
import pytest

from backend.axiom_api.main import create_app


def test_health_reports_the_installed_engine_without_loading_tasks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    def unexpected_read(*_args: object, **_kwargs: object) -> NoReturn:
        pytest.fail("Health must work without loading ARC records")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("axiom.data.loader._read_labeled_file", unexpected_read)
    monkeypatch.setattr("axiom.data.splits._split_files", unexpected_read)

    async def check() -> None:
        async with AsyncClient(transport=ASGITransport(app=create_app()), base_url="http://localhost") as client:
            response = await client.get("/api/v1/health")
            assert response.status_code == 200
            assert response.headers["cache-control"] == "no-store"
            assert response.json() == {
                "status": "ok",
                "api_version": "v1",
                "engine_version": version("axiom-arc"),
            }

    asyncio.run(check())


def test_versioned_openapi_and_no_raw_dataset_routes() -> None:
    async def check() -> None:
        async with AsyncClient(transport=ASGITransport(app=create_app()), base_url="http://localhost") as client:
            contract = (await client.get("/api/v1/openapi.json")).json()
            scenes = "/api/v1/tasks/{task_id}/scenes/{role}/{entry}"
            assert set(contract["paths"]) == {
                "/api/v1/health", "/api/v1/tasks", "/api/v1/tasks/{task_id}", scenes,
                f"{scenes}/objects/{{object_id}}", f"{scenes}/objects/{{object_id}}/relationships",
                f"{scenes}/export", "/api/v1/tasks/{task_id}/demonstrations/{entry}/correspondence",
            }
            schema = contract["components"]["schemas"]["HealthResponse"]
            assert set(schema["properties"]) == {"status", "api_version", "engine_version"}
            assert set(schema["required"]) == set(schema["properties"])
            for path in ("/api/health", "/api/v1/datasets/validation", "/data/evaluation"):
                assert (await client.get(path)).status_code == 404

    asyncio.run(check())
