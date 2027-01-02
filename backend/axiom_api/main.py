"""Run with Uvicorn on the loopback interface."""

from importlib import import_module

from fastapi import FastAPI

from .v1.health import router


def create_app() -> FastAPI:
    # Complete the symbolic engine import before the API starts serving requests.
    import_module("axiom.dsl")
    application = FastAPI(
        title="AXIOM Reasoning Observatory",
        version="1.0.0",
        openapi_url="/api/v1/openapi.json",
        docs_url=None,
        redoc_url=None,
    )
    application.include_router(router)
    return application


app = create_app()
