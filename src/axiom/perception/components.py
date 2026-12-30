"""Extract connected objects from caller-selected foreground masks."""

from collections.abc import Iterator

import cv2
import numpy as np
from numpy.typing import NDArray

from axiom.data import Grid

from .background import detect_background
from .models import Component, Connectivity, Grouping, Scene


def _components(
    grid: Grid, foreground: NDArray[np.bool_], connectivity: Connectivity,
) -> Iterator[Component]:
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        foreground.astype(np.uint8), connectivity=connectivity,
    )
    for label in range(1, count):
        left, top, width, height, area = map(int, stats[label])
        bottom, right = top + height, left + width
        mask = labels[top:bottom, left:right] == label
        pixels = grid[top:bottom, left:right][mask]
        colour_counts = tuple(map(int, np.bincount(pixels, minlength=10)))
        colours = tuple(colour for colour, frequency in enumerate(colour_counts) if frequency)
        column, row = map(float, centroids[label])
        mask.setflags(write=False)
        pixels.setflags(write=False)
        yield Component(
            bbox=(top, left, bottom, right), mask=mask, pixels=pixels,
            colours=colours, area=area, centroid=(row, column), colour_counts=colour_counts,
        )


def _first_cell(component: Component) -> tuple[int, int]:
    top, left, _, _ = component.bbox
    return top, left + int(component.mask[0].argmax())


def extract_scene(
    grid: Grid, *, background: int | None = None, connectivity: Connectivity = 4,
    grouping: Grouping = "same_colour",
) -> Scene:
    """Keep the raw grid and extract one of its possible object interpretations."""
    if type(connectivity) is not int or connectivity not in (4, 8):
        raise ValueError("Connectivity must be 4 or 8")
    if grouping not in ("same_colour", "foreground"):
        raise ValueError("Grouping must be 'same_colour' or 'foreground'")
    if background is not None and (type(background) is not int or not 0 <= background <= 9):
        raise ValueError("Background must be an ARC colour 0–9 or None")

    candidates = detect_background(grid)
    raw = grid.copy()
    raw.setflags(write=False)
    foreground = np.ones(raw.shape, dtype=bool) if background is None else raw != background
    if grouping == "same_colour":
        objects = [
            component
            for colour in np.unique(raw[foreground])
            for component in _components(raw, raw == colour, connectivity)
        ]
    else:
        objects = list(_components(raw, foreground, connectivity))
    objects.sort(key=_first_cell)
    return Scene(
        raw_grid=raw, shape=(raw.shape[0], raw.shape[1]), background_candidates=candidates,
        background=background, connectivity=connectivity, grouping=grouping, objects=tuple(objects),
    )
