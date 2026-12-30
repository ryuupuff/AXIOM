"""Object-centric interpretations of solver-visible ARC grids."""

from .background import detect_background
from .components import extract_scene
from .models import BackgroundCandidates, Component, Connectivity, Grouping, Scene

__all__ = [
    "BackgroundCandidates", "Component", "Connectivity", "Grouping", "Scene",
    "detect_background", "extract_scene",
]
