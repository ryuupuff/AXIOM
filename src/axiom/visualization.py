"""Plot ARC grids and solver-visible training tasks with Matplotlib."""

from math import ceil

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.colors import ListedColormap, NoNorm
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from .data import Grid, SolverTask
from .data.validation import validate_grid

# Indexed by symbol, using the ARC-AGI-1 interface's .symbol_0 through .symbol_9.
_COLORS = ListedColormap([
    "#000000", "#0074D9", "#FF4136", "#2ECC40", "#FFDC00",
    "#AAAAAA", "#F012BE", "#FF851B", "#7FDBFF", "#870C25",
])
_PAPER = "#F7F9FC"
_INK = "#172840"
_MUTED = "#506681"
_ACCENT = "#006C70"


def _draw_grid(ax: Axes, grid: Grid) -> None:
    height, width = grid.shape
    # Integer indices must keep their palette entries even in a one-color grid.
    ax.pcolormesh(
        grid, cmap=_COLORS, norm=NoNorm(), shading="flat",
        edgecolors="#74829988", linewidth=0.45,
    )
    ax.set(xlim=(0, width), ylim=(height, 0), aspect="equal")
    ax.set_axis_off()


def _dimensions(grid: Grid) -> str:
    return f"{grid.shape[0]} × {grid.shape[1]}"


def plot_grid(grid: Grid) -> Figure:
    """Return one grid with its dimensions in rows × columns."""
    grid = validate_grid(grid.tolist())
    rows, cols = grid.shape
    cell = 3.6 / max(rows, cols)
    fig, ax = plt.subplots(
        figsize=(max(1.5, cols * cell + 0.4), rows * cell + 0.7),
        facecolor=_PAPER, layout="constrained",
    )
    _draw_grid(ax, grid)
    ax.set_title(_dimensions(grid), color=_INK, pad=10)
    return fig


def _task_pairs(task: SolverTask) -> list[tuple[str, Grid, Grid | None]]:
    """Keep static plots and the explorer on the same solver-only interface."""
    if not isinstance(task, SolverTask):
        raise TypeError("Expected a SolverTask")

    pairs: list[tuple[str, Grid, Grid | None]] = [
        (f"Example {i}", demo.input, demo.output)
        for i, demo in enumerate(task.demonstrations, 1)
    ]
    pairs.extend((f"Test {i}", grid, None) for i, grid in enumerate(task.test_inputs, 1))
    if not pairs:
        raise ValueError("No grids to display")
    return pairs


def plot_task(task: SolverTask, *, task_id: str = "") -> Figure:
    """Show demonstrations and test inputs. Test outputs have no grid or shape."""
    pairs = _task_pairs(task)

    # Lay out the sheet in inches. Long tasks continue in a second column.
    columns = 2 if len(pairs) > 6 else 1
    rows = ceil(len(pairs) / columns)
    column_width, row_height, header = 6.4, 2.2, 0.72
    width, height = column_width * columns, header + row_height * rows
    fig = plt.figure(figsize=(width, height), facecolor=_PAPER)

    def label(
        x: float, y: float, text: str, color: str, size: int, bold: bool = False
    ) -> None:
        fig.text(
            x / width, 1 - y / height, text, ha="center", va="center",
            fontsize=size, color=color, weight="bold" if bold else "normal",
            parse_math=False,
        )

    for index, (name, source, target) in enumerate(pairs):
        column, row = divmod(index, rows)
        left = column * column_width
        top = header + row * row_height
        input_x, output_x = left + 2.44, left + 5.12
        if row == 0:
            label(left + 0.76, 0.27, "AXIOM", _INK, 12, True)
            label(left + 0.76, 0.49, task_id, _MUTED, 9)
            label(input_x, 0.38, "Input", _INK, 11, True)
            label(output_x, 0.38, "Output", _INK, 11, True)

        fig.add_artist(Line2D(
            [(left + 0.20) / width, (left + 6.2) / width], [1 - top / height] * 2,
            color="#D7DFEA", linewidth=0.8,
        ))
        center = top + 0.98
        color = _ACCENT if target is None else _MUTED
        label(left + 0.76, center, name, color, 10, True)
        label(left + 3.78, center, "→", color, 16)

        # A shared cell size makes changes in dimensions visible within a pair.
        grids = [source] if target is None else [source, target]
        cell = min(
            0.54,
            1.64 / max(g.shape[0] for g in grids),
            2.12 / max(g.shape[1] for g in grids),
        )
        for x, grid in zip((input_x, output_x), grids):
            h, w = grid.shape[0] * cell, grid.shape[1] * cell
            ax = fig.add_axes([
                (x - w / 2) / width, 1 - (center + h / 2) / height,
                w / width, h / height,
            ])
            _draw_grid(ax, grid)
            label(x, top + 1.98, _dimensions(grid), _MUTED, 9)
        if target is None:
            label(output_x, center, "?", _ACCENT, 24, True)

    return fig
