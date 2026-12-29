"""Check actual rendered pixels and solver-visible content without a display."""

from collections.abc import Iterator

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.colors import to_hex

from axiom.data import Demonstration, SolverTask
from axiom.data.models import LabeledTask
from axiom.data.validation import validate_grid
from axiom.visualization import plot_grid, plot_task


@pytest.fixture(autouse=True, scope="module")
def headless() -> Iterator[None]:
    previous = plt.get_backend()
    plt.switch_backend("Agg")
    yield
    plt.switch_backend(previous)


@pytest.fixture(autouse=True)
def close_figures() -> Iterator[None]:
    yield
    plt.close("all")


def _cell_size(ax: Axes) -> float:
    width = ax.bbox.width / ax.get_xlim()[1]
    height = ax.bbox.height / ax.get_ylim()[0]
    assert width == pytest.approx(height)
    return width


def test_palette_and_orientation_at_rendered_cell_centers() -> None:
    grid = validate_grid([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]])
    fig = plot_grid(grid)
    fig.canvas.draw()
    ax = fig.axes[0]
    assert ax.get_title() == "2 × 5"
    cell = _cell_size(ax)
    pixels = np.asarray(fig.canvas.buffer_rgba())
    colors = []
    for row, col in np.ndindex(grid.shape):
        x = int(ax.bbox.x0 + (col + 0.5) * cell)
        y = int(pixels.shape[0] - ax.bbox.y1 + (row + 0.5) * cell)
        colors.append(to_hex(pixels[y, x, :3] / 255))
    assert colors == [
        "#000000", "#0074d9", "#ff4136", "#2ecc40", "#ffdc00",
        "#aaaaaa", "#f012be", "#ff851b", "#7fdbff", "#870c25",
    ]


@pytest.mark.parametrize("shape", [(1, 1), (1, 30), (30, 1), (30, 30)])
def test_single_color_keeps_its_index_and_shape(shape: tuple[int, int]) -> None:
    grid = np.full(shape, 7, dtype=np.uint8)
    fig = plot_grid(grid)
    fig.canvas.draw()
    ax = fig.axes[0]
    assert ax.get_xlim() == (0, shape[1])
    assert ax.get_ylim() == (shape[0], 0)
    assert _cell_size(ax) > 0
    assert to_hex(ax.collections[0].get_facecolors()[0]) == "#ff851b"


@pytest.mark.parametrize("examples", [1, 7])
def test_task_preserves_order_scale_and_test_placeholders(examples: int) -> None:
    demos = tuple(
        Demonstration(validate_grid([[i, 0, 1]]), validate_grid([[i], [2]]))
        for i in range(examples)
    )
    inputs = (validate_grid([[4]]), validate_grid([[5, 6]]))
    fig = plot_task(SolverTask(demos, inputs), task_id="synthetic")
    fig.canvas.draw()

    expected = [g for demo in demos for g in (demo.input, demo.output)]
    expected.extend(inputs)
    assert len(fig.axes) == len(expected)
    for ax, grid in zip(fig.axes, expected, strict=True):
        np.testing.assert_array_equal(ax.collections[0].get_array(), grid)
    for index in range(0, 2 * examples, 2):
        left, right = fig.axes[index:index + 2]
        assert left.bbox.x1 < right.bbox.x0
        assert _cell_size(left) == pytest.approx(_cell_size(right))
    labels = [text.get_text() for text in fig.texts]
    assert labels.count("?") == 2
    assert labels.count("1 × 3") == labels.count("2 × 1") == examples
    assert "Test 1" in labels and "Test 2" in labels


def test_reject_labeled_records_and_keep_render_independent_of_answers() -> None:
    grid = validate_grid([[1]])
    task = SolverTask((Demonstration(grid, grid),), (grid,))
    renders = []
    for answer in ([[9]], [[8, 8], [7, 7]]):
        record = LabeledTask(task, (validate_grid(answer),))
        with pytest.raises(TypeError, match="SolverTask"):
            plot_task(record)
        fig = plot_task(record.task)
        fig.canvas.draw()
        renders.append(bytes(fig.canvas.buffer_rgba()))
    assert renders[0] == renders[1]
