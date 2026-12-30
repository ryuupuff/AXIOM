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
    centroid: tuple[float, float]  # Row and column in the original grid.
    colour_counts: tuple[int, ...]  # Indexed by ARC colour 0–9.

    @property
    def height(self) -> int:
        top, _, bottom, _ = self.bbox
        return bottom - top

    @property
    def width(self) -> int:
        _, left, _, right = self.bbox
        return right - left

    @property
    def aspect_ratio(self) -> float:
        """Return bounding box width divided by height."""
        return self.width / self.height

    @property
    def fill_ratio(self) -> float:
        """Return the fraction of the bounding box occupied by this object."""
        return self.area / (self.width * self.height)

    @property
    def dominant_colours(self) -> tuple[int, ...]:
        """Return all most frequent colours, in ascending order."""
        maximum = max(self.colour_counts)
        return tuple(colour for colour in self.colours if self.colour_counts[colour] == maximum)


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
