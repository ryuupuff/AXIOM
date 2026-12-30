"""Grid geometry and the data needed to reconstruct a scene."""

from dataclasses import dataclass
from typing import Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray

from axiom.data import Grid

Connectivity: TypeAlias = Literal[4, 8]
Grouping: TypeAlias = Literal["same_colour", "foreground"]


@dataclass(frozen=True, slots=True)
class BackgroundCandidates:
    """All most-frequent colours for each region, ordered by colour."""

    border: tuple[int, ...]
    whole_grid: tuple[int, ...]


@dataclass(frozen=True, slots=True, eq=False)
class Component:
    """A bounding-box-local mask and the original colours at its true cells."""

    bbox: tuple[int, int, int, int]  # Top and left inclusive. Bottom and right exclusive.
    mask: NDArray[np.bool_]
    pixels: NDArray[np.uint8]  # One colour per true mask cell, in row-major order.
    colours: tuple[int, ...]
    area: int


@dataclass(frozen=True, slots=True, eq=False)
class Scene:
    """An object interpretation of one ARC grid under explicit settings."""

    raw_grid: Grid
    shape: tuple[int, int]
    background_candidates: BackgroundCandidates
    background: int | None
    connectivity: Connectivity
    grouping: Grouping
    objects: tuple[Component, ...]

    def reconstruct(self) -> Grid:
        """Paint the canvas from the selected background and object pixels."""
        if self.background is None:
            # In this mode every canvas cell belongs to a component.
            grid = np.zeros(self.shape, dtype=np.uint8)
        else:
            grid = np.full(self.shape, self.background, dtype=np.uint8)
        for component in self.objects:
            top, left, bottom, right = component.bbox
            region = grid[top:bottom, left:right]
            region[component.mask] = component.pixels
        return grid
