"""Inspect solver-visible ARC grids with bounded, on-demand perception."""

from collections.abc import Callable
from functools import lru_cache
from threading import Lock
from typing import Annotated, NamedTuple

from fastapi import APIRouter, HTTPException, Path, Query
from fastapi.responses import JSONResponse

from axiom.data import Grid
from axiom.perception import (
    Component, Correspondence, Grouping, ObjectRelationship, Scene, classify_shape, correspond_objects, detect_background,
    extract_scene, iter_relationships, scene_to_dict, shape_symmetry,
)

from .perception_models import (
    COMPARISON_LIMIT, PAGE_SIZE, Background, CorrespondenceQuery, MatchKind, MatchPage, MatchResponse,
    ObjectResponse, OverlayObject, RelationshipPage, RelationshipQuery, Role, SceneQuery, SceneResponse, Side,
)
from .tasks import TaskCatalog, TaskId

Index = Annotated[int, Path(ge=0)]


class _SceneKey(NamedTuple):
    task_id: str
    role: Role
    entry: int
    background: Background
    connectivity: str
    grouping: Grouping


def _scene_key(task_id: str, role: Role, entry: int, query: SceneQuery) -> _SceneKey:
    return _SceneKey(task_id.lower(), role, entry, query.background, query.connectivity, query.grouping)


def _background(grid: Grid, choice: Background) -> int | None:
    if choice == "none":
        return None
    if choice in ("border", "whole"):
        candidates = detect_background(grid)
        modes = candidates.border if choice == "border" else candidates.whole_grid
        return modes[0] if len(modes) == 1 else None
    return int(choice)


def _object(scene: Scene, object_id: int) -> Component:
    if object_id >= len(scene.objects):
        raise HTTPException(404, "Object not found in this scene")
    return scene.objects[object_id]


def _offset(page: int) -> int:
    return (page - 1) * PAGE_SIZE


def _matches(result: Correspondence, side: Side, object_id: int, page: int) -> tuple[int, list[MatchResponse]]:
    selected_input = side == "input"
    entries: list[tuple[MatchKind, int, int, float | None]] = []
    for kind, groups in (("verified", result.verified), ("colour_conflict", result.colour_conflicts)):
        for group in groups:
            current, partners = (group.inputs, group.outputs) if selected_input else (group.outputs, group.inputs)
            if object_id in current:
                entries.extend(
                    (
                        kind, object_id if selected_input else partner,
                        partner if selected_input else object_id, None,
                    )
                    for partner in partners
                )
    entries.extend(
        ("shape_change", item.input_index, item.output_index, item.iou)
        for item in result.possible_shape_changes
        if object_id == (item.input_index if selected_input else item.output_index)
    )
    start = _offset(page)
    items = []
    for kind, input_id, output_id, iou in entries[start:start + PAGE_SIZE]:
        transforms = (
            next(result.iter_candidates(input_index=input_id, output_index=output_id)).transforms
            if kind == "verified" else ()
        )
        items.append(MatchResponse(kind=kind, input_id=input_id, output_id=output_id, transforms=transforms, iou=iou))
    return len(entries), items


def perception_router(load_catalog: Callable[[], TaskCatalog]) -> APIRouter:
    router = APIRouter(prefix="/api/v1/tasks/{task_id}")
    analysis_lock = Lock()

    # The app catalog pins the revision for this cache's lifetime.
    @lru_cache(maxsize=32)
    def scene(key: _SceneKey) -> Scene:
        task = load_catalog().task(key.task_id)
        if key.role == "test-input":
            if key.entry >= len(task.test_inputs):
                raise HTTPException(404, "Test input not found")
            grid = task.test_inputs[key.entry]
        else:
            if key.entry >= len(task.demonstrations):
                raise HTTPException(404, "Demonstration not found")
            demo = task.demonstrations[key.entry]
            grid = demo.input if key.role == "demo-input" else demo.output
        return extract_scene(
            grid, background=_background(grid, key.background),
            connectivity=4 if key.connectivity == "4" else 8,
            grouping=key.grouping,
        )

    @lru_cache(maxsize=12)
    def relationships(key: _SceneKey, object_id: int) -> tuple[ObjectRelationship, ...]:
        current = scene(key)
        _object(current, object_id)
        return tuple(iter_relationships(current, involving={object_id}))

    @lru_cache(maxsize=8)
    def correspondence(before: _SceneKey, after: _SceneKey) -> tuple[Correspondence, int]:
        comparisons = 0

        def count() -> None:
            nonlocal comparisons
            if comparisons == COMPARISON_LIMIT:
                raise HTTPException(422, {
                    "code": "comparison_limit", "limit": COMPARISON_LIMIT,
                    "message": "The correspondence comparison limit was reached. Change the segmentation and try again.",
                })
            comparisons += 1

        result = correspond_objects(
            scene(before), scene(after), before_compare=count, include_anchor_relationships=False,
        )
        return result, comparisons

    @router.get("/scenes/{role}/{entry}")
    def read_scene(task_id: TaskId, role: Role, entry: Index, query: Annotated[SceneQuery, Query()]) -> SceneResponse:
        current = scene(_scene_key(task_id, role, entry, query))
        objects = []
        for index, obj in enumerate(current.objects):
            top, left, _, _ = obj.bbox
            rows, columns = obj.mask.nonzero()
            cells = list(zip((rows + top).tolist(), (columns + left).tolist(), strict=True))
            objects.append(OverlayObject(id=index, bbox=obj.bbox, centroid=obj.centroid, cells=cells))
        return SceneResponse(
            shape=current.shape, background=current.background, background_candidates=current.background_candidates,
            connectivity=current.connectivity, grouping=current.grouping, objects=objects,
        )

    @router.get("/scenes/{role}/{entry}/objects/{object_id}")
    def read_object(
        task_id: TaskId, role: Role, entry: Index, object_id: Index, query: Annotated[SceneQuery, Query()],
    ) -> ObjectResponse:
        obj = _object(scene(_scene_key(task_id, role, entry, query)), object_id)
        return ObjectResponse(
            id=object_id, bbox=obj.bbox, centroid=obj.centroid, area=obj.area, height=obj.height,
            width=obj.width, aspect_ratio=obj.aspect_ratio, fill_ratio=obj.fill_ratio,
            colours=obj.colours, colour_counts=obj.colour_counts, dominant_colours=obj.dominant_colours,
            shape_kind=classify_shape(obj), symmetry=shape_symmetry(obj),
        )

    @router.get("/scenes/{role}/{entry}/objects/{object_id}/relationships")
    def read_relationships(
        task_id: TaskId, role: Role, entry: Index, object_id: Index, query: Annotated[RelationshipQuery, Query()],
    ) -> RelationshipPage:
        with analysis_lock:
            pairs = relationships(_scene_key(task_id, role, entry, query), object_id)
        start = _offset(query.page)
        return RelationshipPage(page=query.page, total=len(pairs), items=pairs[start:start + PAGE_SIZE])

    @router.get("/demonstrations/{entry}/correspondence")
    def read_correspondence(
        task_id: TaskId, entry: Index, query: Annotated[CorrespondenceQuery, Query()],
    ) -> MatchPage:
        task_id = task_id.lower()
        before = _SceneKey(task_id, "demo-input", entry, query.input_background, query.connectivity, query.grouping)
        after = _SceneKey(task_id, "demo-output", entry, query.output_background, query.connectivity, query.grouping)
        _object(scene(before if query.side == "input" else after), query.object_id)
        with analysis_lock:
            result, comparisons = correspondence(before, after)
        total, matches = _matches(result, query.side, query.object_id, query.page)
        return MatchPage(page=query.page, total=total, raster_comparisons=comparisons, items=matches)

    @router.get("/scenes/{role}/{entry}/export", response_class=JSONResponse)
    def export_scene(
        task_id: TaskId, role: Role, entry: Index, query: Annotated[SceneQuery, Query()],
    ) -> JSONResponse:
        key = _scene_key(task_id, role, entry, query)
        payload = scene_to_dict(scene(key))
        payload["inspection"] = {
            "task_id": key.task_id, "role": role, "entry": entry, "background_choice": query.background,
        }
        return JSONResponse(payload, headers={
            "Content-Disposition": f'attachment; filename="{key.task_id}-{role}-{entry + 1}.json"',
        })

    return router
