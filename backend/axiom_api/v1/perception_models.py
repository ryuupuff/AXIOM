"""Inspector request and response contracts."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from axiom.perception import (
    BackgroundCandidates, Connectivity, Grouping, ObjectRelationship, ShapeKind, ShapeSymmetry, VerifiedTransform,
)

Role = Literal["demo-input", "demo-output", "test-input"]
Side = Literal["input", "output"]
Background = Literal["border", "whole", "none", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]
MatchKind = Literal["verified", "colour_conflict", "shape_change"]
PAGE_SIZE = 24
COMPARISON_LIMIT = 2048


class SegmentationQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    connectivity: Literal["4", "8"] = "4"
    grouping: Grouping = "same_colour"


class SceneQuery(SegmentationQuery):
    background: Background = "border"


class RelationshipQuery(SceneQuery):
    page: int = Field(default=1, ge=1)


class CorrespondenceQuery(SegmentationQuery):
    side: Side
    object_id: int = Field(ge=0)
    input_background: Background = "border"
    output_background: Background = "border"
    page: int = Field(default=1, ge=1)


class ObjectGeometry(BaseModel):
    id: int
    bbox: tuple[int, int, int, int]
    centroid: tuple[float, float]


class OverlayObject(ObjectGeometry):
    cells: list[tuple[int, int]]


class SceneResponse(BaseModel):
    shape: tuple[int, int]
    background: int | None
    background_candidates: BackgroundCandidates
    connectivity: Connectivity
    grouping: Grouping
    objects: list[OverlayObject]


class ObjectResponse(ObjectGeometry):
    area: int
    height: int
    width: int
    aspect_ratio: float
    fill_ratio: float
    colours: tuple[int, ...]
    colour_counts: tuple[int, ...]
    dominant_colours: tuple[int, ...]
    shape_kind: ShapeKind
    symmetry: ShapeSymmetry


class RelationshipPage(BaseModel):
    page: int
    page_size: int = PAGE_SIZE
    total: int
    items: tuple[ObjectRelationship, ...]


class MatchResponse(BaseModel):
    kind: MatchKind
    input_id: int
    output_id: int
    transforms: tuple[VerifiedTransform, ...] = ()
    iou: float | None = None


class MatchPage(BaseModel):
    page: int
    page_size: int = PAGE_SIZE
    total: int
    raster_comparisons: int
    items: list[MatchResponse]
