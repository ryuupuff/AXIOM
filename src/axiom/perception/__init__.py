"""Object-centric interpretations of solver-visible ARC grids."""

from .background import detect_background
from .components import extract_scene
from .models import BackgroundCandidates, Component, Connectivity, Grouping, Scene
from .shapes import (
    Orientation, ShapeKind, ShapeSignature, ShapeSymmetry, classify_shape, shape_signature,
    shape_symmetry, shapes_match,
)

__all__ = [
    "BackgroundCandidates", "Component", "Connectivity", "Grouping", "Scene",
    "Orientation", "ShapeKind", "ShapeSignature", "ShapeSymmetry",
    "classify_shape", "detect_background", "extract_scene", "shape_signature",
    "shape_symmetry", "shapes_match",
]
