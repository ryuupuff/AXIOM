"""Publish Observatory health and engine version without loading task data."""

from importlib.metadata import version
from typing import Literal

from fastapi import APIRouter, Response
from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: Literal["ok"]
    api_version: Literal["v1"]
    engine_version: str


router = APIRouter(prefix="/api/v1")


@router.get("/health")
def health(response: Response) -> HealthResponse:
    response.headers["Cache-Control"] = "no-store"
    return HealthResponse(status="ok", api_version="v1", engine_version=version("axiom-arc"))
