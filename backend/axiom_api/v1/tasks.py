"""Expose only solver-visible tasks from the pinned ARC development split."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Path as PathParameter, Query, Request
from pydantic import BaseModel, ConfigDict, Field

from axiom.data import SolverTask, load_split

GridResponse = list[list[int]]
TaskId = Annotated[str, PathParameter(pattern=r"^[0-9a-fA-F]{8}$")]


class TaskListQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    q: str = Field(default="", max_length=32)
    page: int = Field(default=1, ge=1)
    page_size: int = Field(default=10, ge=1, le=100)
    min_demonstrations: int | None = Field(default=None, ge=1)
    test_inputs: Literal["single", "multiple"] | None = None


class TaskSummary(BaseModel):
    id: str
    demonstration_count: int
    test_input_count: int


class TaskPage(BaseModel):
    split: Literal["development"]
    page: int
    page_size: int
    total: int
    items: list[TaskSummary]


class DemonstrationResponse(BaseModel):
    input: GridResponse
    output: GridResponse


class TaskDetail(BaseModel):
    id: str
    split: Literal["development"]
    position: int
    total: int
    previous_id: str | None
    next_id: str | None
    demonstrations: list[DemonstrationResponse]
    test_inputs: list[GridResponse]


@dataclass(frozen=True, slots=True)
class TaskCatalog:
    tasks: dict[str, SolverTask]
    summaries: tuple[TaskSummary, ...]
    positions: dict[str, int]

    def task(self, task_id: str) -> SolverTask:
        task = self.tasks.get(task_id)
        if task is None:
            raise HTTPException(404, "Task not found")
        return task


def development_catalog(dataset_root: Path) -> Callable[[], TaskCatalog]:
    catalog: TaskCatalog | None = None
    lock = Lock()

    def load_catalog() -> TaskCatalog:
        nonlocal catalog
        with lock:
            if catalog is None:
                try:
                    tasks = load_split(dataset_root, "development")
                except (OSError, RuntimeError, ValueError):
                    raise HTTPException(503, "ARC development dataset is unavailable") from None
                catalog = TaskCatalog(
                    tasks=tasks,
                    summaries=tuple(
                        TaskSummary(
                            id=task_id,
                            demonstration_count=len(task.demonstrations),
                            test_input_count=len(task.test_inputs),
                        )
                        for task_id, task in tasks.items()
                    ),
                    positions={task_id: index for index, task_id in enumerate(tasks)},
                )
            return catalog

    return load_catalog


def task_router(load_catalog: Callable[[], TaskCatalog]) -> APIRouter:
    router = APIRouter(prefix="/api/v1")

    @router.get("/tasks")
    def list_tasks(query: Annotated[TaskListQuery, Query()]) -> TaskPage:
        needle = query.q.strip().casefold()
        matches = [
            summary
            for summary in load_catalog().summaries
            if needle in summary.id
            and summary.demonstration_count >= (query.min_demonstrations or 1)
            and (query.test_inputs != "single" or summary.test_input_count == 1)
            and (query.test_inputs != "multiple" or summary.test_input_count > 1)
        ]
        start = (query.page - 1) * query.page_size
        return TaskPage(
            split="development",
            page=query.page,
            page_size=query.page_size,
            total=len(matches),
            items=matches[start:start + query.page_size],
        )

    @router.get("/tasks/{task_id}")
    def task_detail(
        task_id: TaskId,
        request: Request,
    ) -> TaskDetail:
        if request.query_params:
            raise HTTPException(422, "Task detail accepts no query parameters")
        dataset = load_catalog()
        task_id = task_id.lower()
        task = dataset.task(task_id)
        index = dataset.positions[task_id]
        return TaskDetail(
            id=task_id,
            split="development",
            position=index + 1,
            total=len(dataset.summaries),
            previous_id=dataset.summaries[index - 1].id if index > 0 else None,
            next_id=dataset.summaries[index + 1].id if index + 1 < len(dataset.summaries) else None,
            demonstrations=[
                DemonstrationResponse(input=demo.input.tolist(), output=demo.output.tolist())
                for demo in task.demonstrations
            ],
            test_inputs=[grid.tolist() for grid in task.test_inputs],
        )

    return router
