"""Run with Uvicorn on the loopback interface."""

from importlib import import_module
import os
from pathlib import Path

from fastapi import FastAPI

from .v1.health import router as health_router
from .v1.perception import perception_router
from .v1.tasks import development_catalog, task_router

DEFAULT_DATASET_ROOT = Path(__file__).resolve().parents[2] / "datasets" / "ARC-AGI"


def create_app(dataset_root: Path | None = None) -> FastAPI:
    # Complete the symbolic engine import before the API starts serving requests.
    import_module("axiom.dsl")
    application = FastAPI(
        title="AXIOM Reasoning Observatory",
        version="1.0.0",
        openapi_url="/api/v1/openapi.json",
        docs_url=None,
        redoc_url=None,
    )
    if dataset_root is None:
        dataset_root = Path(os.getenv("AXIOM_DATASET_ROOT") or DEFAULT_DATASET_ROOT)
    load_catalog = development_catalog(dataset_root)
    application.include_router(health_router)
    application.include_router(task_router(load_catalog))
    application.include_router(perception_router(load_catalog))
    return application


app = create_app()
