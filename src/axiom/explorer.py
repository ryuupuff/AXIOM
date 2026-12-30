"""Browse or inspect ARC-AGI-1 training tasks with python -m axiom.explorer."""

import argparse
from math import ceil
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.patches import Rectangle
from matplotlib.widgets import Button, TextBox

from .data import SolverTask, load_training_tasks
from .inspector import PerceptionInspector
from .visualization import (
    _ACCENT, _INK, _MUTED, _PAPER, _dimensions, _draw_grid, _task_pairs,
)


def _draw_cards(panel: Axes, task: SolverTask) -> None:
    """Replace the puzzle area without recreating the window or its controls."""
    pairs = _task_pairs(task)
    columns = min(len(pairs), 2 if len(pairs) <= 6 else 3)
    rows = ceil(len(pairs) / columns)
    panel.clear()
    panel.set_axis_off()

    for index, (name, source, target) in enumerate(pairs):
        row, col = divmod(index, columns)
        x, y = col / columns + 0.006, 1 - (row + 1) / rows + 0.012
        w, h = 1 / columns - 0.012, 1 / rows - 0.024
        color = _ACCENT if target is None else _INK
        panel.add_patch(Rectangle(
            (x, y), w, h, facecolor="white" if target is not None else "#E4F5F2",
            edgecolor="#D7DFEA", linewidth=0.8,
        ))
        panel.text(x + 0.012, y + h - 0.026, name, color=color, weight="bold",
                   va="center", fontsize=10)
        center = y + h / 2
        panel.text(x + w / 2, center, "→", color=_MUTED, ha="center", va="center",
                   fontsize=15)

        # Scale both axes against the same bounding grid, even after resizing.
        grids = (source,) if target is None else (source, target)
        max_rows = max(grid.shape[0] for grid in grids)
        max_cols = max(grid.shape[1] for grid in grids)
        for side, grid in enumerate(grids):
            cx = x + (0.25 + side * 0.5) * w
            gw = 0.39 * w * grid.shape[1] / max_cols
            gh = (h - 0.105) * grid.shape[0] / max_rows
            ax = panel.inset_axes([cx - gw / 2, center - gh / 2, gw, gh])
            _draw_grid(ax, grid)
            role = "Input" if side == 0 else "Output"
            panel.text(cx, y + 0.026, f"{role}  {_dimensions(grid)}", color=_MUTED,
                       ha="center", va="center", fontsize=9)
        if target is None:
            panel.text(x + 0.75 * w, center, "?", color=_ACCENT, fontsize=22,
                       weight="bold", ha="center", va="center")


class DatasetExplorer:
    """Keep the widgets and current position together for the window lifetime."""

    def __init__(
        self, tasks: dict[str, SolverTask], *, inspect: bool = False,
        export_dir: Path = Path("runs/inspector"),
    ) -> None:
        if not tasks:
            raise ValueError("No training tasks to browse")
        if not all(isinstance(task, SolverTask) for task in tasks.values()):
            raise TypeError("Expected only SolverTask objects")
        self._tasks = tasks
        self._ids = sorted(tasks)
        self.index = 0
        with plt.rc_context({"toolbar": "None"}):
            self.figure = plt.figure(figsize=(13.2, 8.0) if inspect else (11.6, 6.6), facecolor=_PAPER)
        fig = self.figure
        title = "Perception Inspector" if inspect else "ARC Dataset Explorer"
        fig.canvas.manager.set_window_title(f"AXIOM · {title}")
        fig.text(0.025, 0.938, "AXIOM", color=_ACCENT, fontsize=14, weight="bold")
        fig.text(0.12, 0.94, "ARC-AGI-1   /   Training", color=_MUTED, fontsize=11)
        self.heading = fig.text(0.025, 0.867, "", color=_INK, fontsize=14, weight="bold")
        self.details = fig.text(0.16, 0.87, "", color=_MUTED, fontsize=10)
        self.panel = fig.add_axes([0.018, 0.016, 0.964, 0.826])

        self.search = TextBox(fig.add_axes([0.525, 0.918, 0.16, 0.055]), "Task ID ")
        self.search.label.set_color(_MUTED)
        self.search.text_disp.set_parse_math(False)
        self.search.text_disp.set_clip_on(True)
        self.message = fig.text(0.525, 0.87, "", fontsize=9)
        self.previous = Button(fig.add_axes([0.723, 0.918, 0.118, 0.055]),
                               "Previous", color="white", hovercolor="#E4F5F2")
        self.next = Button(fig.add_axes([0.853, 0.918, 0.122, 0.055]),
                           "Next", color=_ACCENT, hovercolor="#005457")
        self.previous.label.set_color(_INK)
        self.next.label.set_color("white")
        for widget in (self.search, self.previous, self.next):
            for spine in widget.ax.spines.values():
                spine.set_color("#B9C9D9")
        self.previous.on_clicked(lambda event: self._show(self.index - 1))
        self.next.on_clicked(lambda event: self._show(self.index + 1))
        self.search.on_submit(self._select)
        self.inspector = PerceptionInspector(self.panel, export_dir) if inspect else None
        self._show(0)

    def _show(self, index: int) -> None:
        self.index = index % len(self._ids)
        task_id = self._ids[self.index]
        task = self._tasks[task_id]
        self.heading.set_text(task_id)
        count = len(task.demonstrations)
        self.details.set_text(
            f"Task {self.index + 1} of {len(self._ids)}    ·    "
            f"{count} demonstration{'s' if count != 1 else ''}"
        )
        self.message.set_text("Type an ID and press Enter")
        self.message.set_color(_MUTED)
        if self.inspector is None:
            _draw_cards(self.panel, task)
        else:
            self.inspector.set_task(task_id, task)
        self.figure.canvas.draw_idle()

    def _select(self, text: str) -> None:
        if not text:
            return
        task_id = text.strip().lower()
        # Clear the field so losing focus cannot resubmit a previous lookup.
        self.search.cursor_index = 0
        self.search.set_val("")
        self.search.cursor.set_visible(self.search.capturekeystrokes)
        if task_id in self._tasks:
            self._show(self._ids.index(task_id))
        else:
            self.message.set_text("Unknown task ID. Try again.")
            self.message.set_color("#A62F26")
            self.figure.canvas.draw_idle()


def main() -> None:
    """Launch from the repository root using the training directory only."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect", action="store_true", help="Open the Perception Inspector")
    args = parser.parse_args()
    try:
        tasks = load_training_tasks(Path("datasets/ARC-AGI"))
    except (OSError, ValueError) as error:
        raise SystemExit(f"{error}. Run from the AXIOM root with ARC-AGI-1 installed.") from error
    # Matplotlib keeps weak references to callbacks. Keep the widgets alive here.
    explorer = DatasetExplorer(tasks, inspect=args.inspect)
    plt.show(block=True)


if __name__ == "__main__":
    main()
