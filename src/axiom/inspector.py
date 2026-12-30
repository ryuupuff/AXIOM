"""Focused Matplotlib inspection of the solver-visible grids in a task."""

import json
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.patches import ConnectionPatch, Rectangle
from matplotlib.widgets import Button, CheckButtons, RadioButtons, TextBox

from .data import SolverTask
from .perception import (
    Component, Connectivity, Correspondence, Grouping, ObjectRelationship, Scene,
    VerifiedCandidate, classify_shape, correspond_objects, detect_background, extract_scene,
    iter_relationships, scene_to_dict, shape_symmetry,
)
from .visualization import _ACCENT, _INK, _MUTED, _dimensions, _draw_grid, _task_pairs

_SIDES = ("Input", "Output")
_OVERLAYS = ("Masks", "Boxes", "Centroids", "Relations", "Matches")
_SELECTED = "#E69A13"
_VERIFIED = "#08775B"
_HEURISTIC = "#AD5517"
_MAX_RELATION_LINES = 16


@dataclass(frozen=True, slots=True)
class _Link:
    other: int
    label: str
    candidate: VerifiedCandidate | None = None


def _find_object(scene: Scene, row: int, column: int) -> int | None:
    for index, obj in enumerate(scene.objects):
        top, left, bottom, right = obj.bbox
        if top <= row < bottom and left <= column < right and obj.mask[row - top, column - left]:
            return index
    return None


def _centre(obj: Component) -> tuple[float, float]:
    row, column = obj.centroid
    return column + 0.5, row + 0.5


def _box(obj: Component, **style) -> Rectangle:
    top, left, _, _ = obj.bbox
    return Rectangle((left, top), obj.width, obj.height, fill=False, **style)


class PerceptionInspector:
    """Reuse the explorer window, with one active demonstration or test input."""

    def __init__(self, panel: Axes, export_dir: Path) -> None:
        self.panel = panel
        self.panel.set_position([0.024, 0.225, 0.708, 0.555])
        self.figure = panel.figure
        self.export_dir = export_dir
        self.connectivity: Connectivity = 4
        self.grouping: Grouping = "same_colour"
        self.background_choices = ["border", "border"]
        self.active_side = 0
        self.entry_index = 0
        self.selection: tuple[int, int] | None = None
        self.scenes: tuple[Scene, ...] = ()
        self.axes: list[Axes] = []
        self._artists = []
        self._scene_cache = {}
        self._invalidate_analysis()

        fig = self.figure
        self.previous_entry = Button(fig.add_axes([0.024, 0.795, 0.096, 0.042]), "‹ Entry")
        self.next_entry = Button(fig.add_axes([0.602, 0.795, 0.096, 0.042]), "Entry ›")
        self.entry_label = fig.text(0.138, 0.815, "", va="center", color=_INK, weight="bold")
        self.reset_button = Button(fig.add_axes([0.80, 0.795, 0.169, 0.042]), "Reset settings")
        self.side_button = Button(fig.add_axes([0.758, 0.739, 0.216, 0.039]), "Editing input")
        self.background_box = TextBox(fig.add_axes([0.853, 0.681, 0.121, 0.039]), "Background ", initial="border")
        self.background_info = fig.text(0.758, 0.662, "", va="top", color=_MUTED, fontsize=9)
        fig.text(0.758, 0.543, "Connectivity", color=_INK, fontsize=8.5, weight="bold")
        fig.text(0.868, 0.543, "Grouping", color=_INK, fontsize=8.5, weight="bold")
        self.connectivity_control = RadioButtons(fig.add_axes([0.758, 0.451, 0.075, 0.081]), ("4", "8"))
        self.grouping_control = RadioButtons(
            fig.add_axes([0.847, 0.451, 0.127, 0.081]), ("By colour", "Foreground"),
        )
        for label in self.grouping_control.labels:
            label.set_fontsize(9)
        self.overlays = CheckButtons(
            fig.add_axes([0.758, 0.263, 0.216, 0.170]), _OVERLAYS, (False, True, False, False, False),
        )
        self.export_button = Button(fig.add_axes([0.758, 0.201, 0.216, 0.044]), "Export scene JSON",
                                    color=_ACCENT, hovercolor="#005457")
        fig.text(0.758, 0.180, "Click a cell to inspect it.", color=_MUTED, fontsize=9)
        fig.text(0.758, 0.150, "—  Verified match", color=_VERIFIED, fontsize=9, weight="bold")
        fig.text(0.758, 0.125, "- -  Heuristic hypothesis", color=_HEURISTIC, fontsize=9, weight="bold")
        self.properties = fig.text(0.024, 0.207, "", va="top", color=_INK, fontsize=9.5)
        self.match_info = fig.text(0.024, 0.109, "", va="top", color=_MUTED, fontsize=9)
        self.previous_match = Button(fig.add_axes([0.024, 0.026, 0.092, 0.042]), "‹ Match")
        self.next_match = Button(fig.add_axes([0.126, 0.026, 0.092, 0.042]), "Match ›")
        self.next_transform = Button(fig.add_axes([0.228, 0.026, 0.124, 0.042]), "Transform ›")
        self.status = fig.text(0.366, 0.046, "", va="center", color=_MUTED, fontsize=9)
        for button in (self.previous_entry, self.next_entry, self.reset_button, self.side_button,
                       self.previous_match, self.next_match, self.next_transform):
            button.color = "white"
            button.hovercolor = "#E4F5F2"
            button.ax.set_facecolor(button.color)
            button.label.set_color(_INK)
            button.label.set_fontsize(9)
        self.export_button.label.set_color("white")
        self.export_button.label.set_fontsize(9)
        for widget in (self.previous_entry, self.next_entry, self.reset_button, self.side_button,
                       self.previous_match, self.next_match, self.next_transform,
                       self.background_box, self.connectivity_control, self.grouping_control,
                       self.overlays, self.export_button):
            for spine in widget.ax.spines.values():
                spine.set_color("#B9C9D9")

        self.previous_entry.on_clicked(lambda _: self.show_entry(self.entry_index - 1))
        self.next_entry.on_clicked(lambda _: self.show_entry(self.entry_index + 1))
        self.reset_button.on_clicked(lambda _: self.reset_settings())
        self.side_button.on_clicked(lambda _: self._select_side(1 - self.active_side))
        self.background_box.on_submit(self._change_background)
        self.connectivity_control.on_clicked(self._change_connectivity)
        self.grouping_control.on_clicked(self._change_grouping)
        self.overlays.on_clicked(lambda _: self.redraw())
        self.export_button.on_clicked(lambda _: self._export_clicked())
        self.previous_match.on_clicked(lambda _: self.move_match(-1))
        self.next_match.on_clicked(lambda _: self.move_match(1))
        self.next_transform.on_clicked(lambda _: self._advance_transform())
        fig.canvas.mpl_connect("button_press_event", self._on_click)

    def _invalidate_analysis(self) -> None:
        self._relations: dict[tuple[int, int], tuple[ObjectRelationship, ...]] = {}
        self._shapes: dict[tuple[int, int], tuple[str, tuple[int, ...]]] = {}
        self._matches: Correspondence | None = None
        self._links: dict[tuple[int, int], tuple[_Link, ...]] = {}
        self.match_index = 0
        self.transform_index = 0

    def set_task(self, task_id: str, task: SolverTask) -> None:
        self.task_id = task_id
        self.entries = _task_pairs(task)
        self.show_entry(0)

    def show_entry(self, index: int) -> None:
        self.entry_index = index % len(self.entries)
        name, source, target = self.entries[self.entry_index]
        self.grids = (source,) if target is None else (source, target)
        self.candidates = tuple(detect_background(grid) for grid in self.grids)
        self.selection = None
        self.active_side = 0
        self._scene_cache.clear()
        self.status.set_text("")
        self.entry_label.set_text(f"{name}  ·  {self.entry_index + 1} of {len(self.entries)}")
        self._draw_base()
        self._refresh_scenes()

    def _draw_base(self) -> None:
        self._artists.clear()
        self.panel.clear()
        self.panel.set_axis_off()
        self.axes = []
        max_height = max(grid.shape[0] for grid in self.grids)
        max_width = max(grid.shape[1] for grid in self.grids)
        for side, grid in enumerate(self.grids):
            middle = 0.245 if side == 0 else 0.755
            width = 0.46 * grid.shape[1] / max_width
            height = 0.83 * grid.shape[0] / max_height
            ax = self.panel.inset_axes([middle - width / 2, 0.46 - height / 2, width, height])
            self.axes.append(ax)
            _draw_grid(ax, grid)
            self.panel.text(middle, 0.94, f"{_SIDES[side]}  ·  {_dimensions(grid)}",
                            ha="center", color=_INK, weight="bold")
        if len(self.grids) == 1:
            self.panel.text(0.755, 0.48, "?\nTest output hidden", ha="center", va="center",
                            color=_MUTED, fontsize=14)

    @staticmethod
    def _set_widget(widget, setter, value) -> None:
        events, draw = widget.eventson, widget.drawon
        widget.eventson = widget.drawon = False
        try:
            setter(value)
        finally:
            widget.eventson, widget.drawon = events, draw

    def reset_settings(self) -> None:
        self.background_choices[:] = ("border", "border")
        self.connectivity = 4
        self.grouping = "same_colour"
        self._set_widget(self.connectivity_control, self.connectivity_control.set_active, 0)
        self._set_widget(self.grouping_control, self.grouping_control.set_active, 0)
        self._refresh_scenes()
        self.status.set_text("Default segmentation restored")
        self.figure.canvas.draw_idle()

    def _change_connectivity(self, label: str) -> None:
        self.connectivity = 4 if label == "4" else 8
        self._refresh_scenes()

    def _change_grouping(self, label: str) -> None:
        self.grouping = "same_colour" if label == "By colour" else "foreground"
        self._refresh_scenes()

    def _change_background(self, text: str) -> None:
        choice = text.strip().casefold()
        if choice not in ("border", "whole", "none") and choice not in tuple(map(str, range(10))):
            self._sync_side()
            self.status.set_text("Background accepts border, whole, none, or a colour 0–9")
            self.figure.canvas.draw_idle()
            return
        self.background_choices[self.active_side] = choice
        self.status.set_text("")
        self._refresh_scenes()

    def _background(self, side: int) -> int | None:
        choice = self.background_choices[side]
        if choice == "none":
            return None
        if choice in ("border", "whole"):
            hints = self.candidates[side]
            values = hints.border if choice == "border" else hints.whole_grid
            return values[0] if len(values) == 1 else None
        return int(choice)

    def _sync_side(self) -> None:
        side = self.active_side
        self.side_button.label.set_text(f"Editing {_SIDES[side].lower()}")
        self.side_button.set_active(len(self.scenes) == 2)
        choice = self.background_choices[side]
        if self.background_box.text != choice:
            self._set_widget(self.background_box, self.background_box.set_val, choice)
        hints = self.candidates[side]
        bg = self.scenes[side].background
        border = ", ".join(map(str, hints.border))
        whole = ", ".join(map(str, hints.whole_grid))
        self.background_info.set_text(
            f"Border {border}   ·   Whole {whole}\nUsing {bg if bg is not None else 'no background'}"
        )

    def _refresh_scenes(self) -> None:
        scenes = []
        for side, grid in enumerate(self.grids):
            bg = self._background(side)
            key = bg, self.connectivity, self.grouping
            cached = self._scene_cache.get(side)
            if cached is None or cached[0] != key:
                scene = extract_scene(grid, background=bg, connectivity=self.connectivity, grouping=self.grouping)
                cached = key, scene
                self._scene_cache[side] = cached
            scenes.append(cached[1])
        if self.scenes != tuple(scenes):
            self.scenes = tuple(scenes)
            self.selection = None
            self._invalidate_analysis()
        self._sync_side()
        self.redraw()

    def _select_side(self, side: int) -> None:
        if side >= len(self.scenes):
            return
        self.active_side = side
        if self.selection is not None and self.selection[0] != side:
            self.selection = None
        self._sync_side()
        self.redraw()

    def _on_click(self, event) -> None:
        if event.button != 1:
            return
        for side, ax in enumerate(self.axes):
            if not ax.bbox.contains(event.x, event.y):
                continue
            column, row = ax.transData.inverted().transform((event.x, event.y))
            height, width = self.scenes[side].shape
            if 0 <= row < height and 0 <= column < width:
                self.active_side = side
                index = _find_object(self.scenes[side], int(row), int(column))
                self.selection = None if index is None else (side, index)
                self.match_index = self.transform_index = 0
                self._sync_side()
                self.redraw()
                return

    def _showing(self, overlay: str) -> bool:
        return self.overlays.get_status()[_OVERLAYS.index(overlay)]

    def _relationships(self, selection: tuple[int, int]) -> tuple[ObjectRelationship, ...]:
        if selection not in self._relations:
            side, index = selection
            # Keep the most recent selection rather than accumulating a full scene graph.
            self._relations = {selection: tuple(iter_relationships(self.scenes[side], involving={index}))}
        return self._relations[selection]

    def _correspondence(self) -> Correspondence:
        if self._matches is None:
            self._matches = correspond_objects(*self.scenes)
        return self._matches

    def _match_links(self) -> tuple[_Link, ...]:
        if self.selection is None or len(self.scenes) < 2 or not self._showing("Matches"):
            return ()
        if self.selection in self._links:
            return self._links[self.selection]
        result = self._correspondence()
        side, index = self.selection
        filters = {"input_index" if side == 0 else "output_index": index}
        links = [
            _Link(candidate.output_index if side == 0 else candidate.input_index, "Verified match", candidate)
            for candidate in result.iter_candidates(**filters)
        ]
        for group in result.colour_conflicts:
            current, others = (group.inputs, group.outputs) if side == 0 else (group.outputs, group.inputs)
            if index in current:
                links.extend(_Link(other, "Heuristic · colour conflict") for other in others)
        for change in result.possible_shape_changes:
            current, other = (
                (change.input_index, change.output_index) if side == 0 else (change.output_index, change.input_index)
            )
            if current == index:
                links.append(_Link(other, f"Heuristic · shape change (IoU {change.iou:.2f})"))
        self._links = {self.selection: tuple(links)}
        return self._links[self.selection]

    def move_match(self, step: int) -> None:
        links = self._match_links()
        if links:
            self.match_index = (self.match_index + step) % len(links)
            self.transform_index = 0
            self.redraw()

    def _advance_transform(self) -> None:
        links = self._match_links()
        if links and (candidate := links[self.match_index].candidate) is not None:
            self.transform_index = (self.transform_index + 1) % len(candidate.transforms)
            self.redraw()

    def _draw_overlays(self, side: int, scene: Scene) -> None:
        ax = self.axes[side]
        if self._showing("Masks") and scene.objects:
            highlight = np.zeros((*scene.shape, 4), dtype=float)
            for obj in scene.objects:
                top, left, bottom, right = obj.bbox
                highlight[top:bottom, left:right][obj.mask] = (0.1, 0.78, 0.70, 0.34)
            height, width = scene.shape
            self._artists.append(ax.imshow(highlight, extent=(0, width, height, 0),
                                           interpolation="nearest", zorder=2))
        if self._showing("Boxes") and scene.objects:
            collection = PatchCollection([_box(obj) for obj in scene.objects], facecolor="none",
                                         edgecolor="#2F9BA9", linewidth=0.95, zorder=3)
            ax.add_collection(collection)
            self._artists.append(collection)
        if self._showing("Centroids") and scene.objects:
            x, y = zip(*map(_centre, scene.objects))
            self._artists.append(ax.scatter(x, y, c="white", edgecolors=_INK, s=24, zorder=5))

    def _draw_selection(self, selection: tuple[int, int]) -> str:
        side, index = selection
        scene = self.scenes[side]
        obj = scene.objects[index]
        outline = _box(obj, edgecolor=_SELECTED, linewidth=2.4, zorder=8)
        self.axes[side].add_patch(outline)
        self._artists.append(outline)
        if selection not in self._shapes:
            self._shapes[selection] = classify_shape(obj), shape_symmetry(obj).rotations
        kind, rotations = self._shapes[selection]
        row, column = obj.centroid
        shapes = f"{kind.replace('_', ' ')} · rotational symmetry {', '.join(map(str, rotations)) or 'none'}"
        detail = (
            f"{_SIDES[side]} #{index}  ·  {shapes}\n"
            f"Area {obj.area}   Box {obj.bbox}   Centre ({row:.2f}, {column:.2f})   Fill {obj.fill_ratio:.2f}\n"
            f"Colours {', '.join(f'{c} ({obj.colour_counts[c]})' for c in obj.colours)}"
        )
        if self._showing("Relations"):
            pairs = self._relationships(selection)
            ordered = sorted(pairs, key=lambda pair: (pair.minimum_manhattan_distance, pair.first, pair.second))
            segments = [
                (_centre(scene.objects[pair.first]), _centre(scene.objects[pair.second]))
                for pair in ordered[:_MAX_RELATION_LINES]
            ]
            lines = LineCollection(segments, colors="#245BBC", linewidths=1.35, linestyles=":",
                                   zorder=6, alpha=0.85)
            self.axes[side].add_collection(lines)
            self._artists.append(lines)
            detail += f"   ·   Relations {len(segments)} of {len(pairs)} shown"
        return detail

    def _draw_match(self, links: tuple[_Link, ...]) -> tuple[str, str]:
        side, index = self.selection
        link = links[self.match_index]
        other_side = 1 - side
        here = self.scenes[side].objects[index]
        other = self.scenes[other_side].objects[link.other]
        color = _VERIFIED if link.candidate is not None else _HEURISTIC
        style = "-" if link.candidate is not None else "--"
        patch = _box(other, edgecolor=color, linestyle=style, linewidth=2.2, zorder=7)
        self.axes[other_side].add_patch(patch)
        connector = ConnectionPatch(
            _centre(here), _centre(other), "data", "data",
            axesA=self.axes[side], axesB=self.axes[other_side],
            color=color, linestyle=style, linewidth=1.8, alpha=0.9, zorder=10, clip_on=False,
        )
        self.panel.add_artist(connector)
        self._artists.extend((patch, connector))
        text = f"{link.label}   ·   Match {self.match_index + 1}/{len(links)}   ·   {_SIDES[other_side]} #{link.other}"
        if link.candidate is not None:
            transform = link.candidate.transforms[self.transform_index]
            orient = transform.orientation
            colours = ", ".join(f"{a}→{b}" for a, b in orient.colour_map if a != b)
            text += (
                f"\nTransform {self.transform_index + 1}/{len(link.candidate.transforms)}"
                f"   ·   {'LR flip, ' if orient.reflect_lr else ''}{orient.rotation_ccw}° CCW"
                f"   ·   Offset {transform.offset}   ·   {colours or 'colours unchanged'}"
            )
        return text, color

    def redraw(self) -> None:
        for artist in self._artists:
            artist.remove()
        self._artists.clear()
        for side, scene in enumerate(self.scenes):
            self._draw_overlays(side, scene)
        detail = "  ·  ".join(f"{_SIDES[i]} {len(scene.objects)} objects" for i, scene in enumerate(self.scenes))
        if self.selection is None:
            self.properties.set_text(f"{detail}\nClick an occupied cell to inspect its object.")
        else:
            self.properties.set_text(self._draw_selection(self.selection))

        links = self._match_links()
        result = None
        if self._showing("Matches") and len(self.scenes) == 2:
            result = self._correspondence()
        if links:
            text, color = self._draw_match(links)
        elif result is not None:
            heuristic = sum(len(g.inputs) * len(g.outputs) for g in result.colour_conflicts)
            heuristic += len(result.possible_shape_changes)
            text = f"{result.verified_pairs} verified pairs  ·  {heuristic} heuristic pairs"
            text += "\nSelect an object to browse its matches." if self.selection is None else "\nNo partners for this object."
            color = _MUTED
        elif self._showing("Matches"):
            text, color = "Matches use demonstration pairs.", _MUTED
        else:
            text, color = "", _MUTED
        self.match_info.set_text(text)
        self.match_info.set_color(color)
        self.previous_match.set_active(len(links) > 1)
        self.next_match.set_active(len(links) > 1)
        candidate = links[self.match_index].candidate if links else None
        self.next_transform.set_active(candidate is not None and len(candidate.transforms) > 1)
        self.figure.canvas.draw_idle()

    def export_current(self) -> Path:
        """Write the active grid and enabled analyses to a new local JSON file."""
        relationships = None
        if self._showing("Relations") and self.selection is not None:
            relationships = self._relationships(self.selection)
        matches = None
        if self._showing("Matches") and len(self.scenes) == 2:
            matches = self._correspondence()
        scene = self.scenes[self.active_side]
        payload = scene_to_dict(scene, relationships=relationships, correspondence=matches, include_shapes=True)
        side = _SIDES[self.active_side].lower()
        payload["inspection"] = {
            "task_id": self.task_id, "entry": self.entries[self.entry_index][0], "side": side,
            "role": "demonstration" if len(self.scenes) == 2 else "test_input",
        }
        self.export_dir.mkdir(parents=True, exist_ok=True)
        # Use a generated name so values from task metadata cannot affect the path.
        path = self.export_dir / f"scene-{uuid4().hex[:12]}.json"
        with path.open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, allow_nan=False)
            stream.write("\n")
        return path

    def _export_clicked(self) -> None:
        try:
            path = self.export_current()
        except OSError as error:
            self.status.set_text(f"Export failed · {error.strerror or error}")
        else:
            self.status.set_text(f"Saved {path}")
        self.figure.canvas.draw_idle()
