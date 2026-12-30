"""Object-centric interpretations of solver-visible ARC grids."""

from .background import detect_background
from .components import extract_scene
from .correspondence import (
    AnchorContext, ColourConflict, Correspondence, OrientedColourMap, ShapeChange,
    VerifiedCandidate, VerifiedGroup, VerifiedTransform, correspond_objects, replay_transform,
)
from .models import BackgroundCandidates, Component, Connectivity, Grouping, Scene
from .relationships import ObjectRelationship, iter_relationships
from .serialization import scene_to_dict
from .shapes import (
    Orientation, ShapeKind, ShapeSignature, ShapeSymmetry, classify_shape, shape_signature,
    shape_symmetry, shapes_match,
)

__all__ = [
    "BackgroundCandidates", "Component", "Connectivity", "Grouping", "Scene",
    "ObjectRelationship", "Orientation", "ShapeKind", "ShapeSignature", "ShapeSymmetry",
    "AnchorContext", "ColourConflict", "Correspondence", "OrientedColourMap", "ShapeChange",
    "VerifiedCandidate", "VerifiedGroup", "VerifiedTransform", "correspond_objects", "replay_transform",
    "classify_shape", "detect_background", "extract_scene", "iter_relationships", "shape_signature",
    "shape_symmetry", "shapes_match",
    "scene_to_dict",
]
