"""Exercise the Matplotlib controls using synthetic training tasks."""

from collections.abc import Iterator

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.backend_bases import KeyEvent, MouseEvent
from matplotlib.widgets import Button, TextBox

from axiom.data import Demonstration, SolverTask
from axiom.data.models import LabeledTask
from axiom.data.validation import validate_grid
from axiom.explorer import DatasetExplorer


@pytest.fixture(autouse=True, scope="module")
def headless() -> Iterator[None]:
    previous = plt.get_backend()
    plt.switch_backend("Agg")
    yield
    plt.switch_backend(previous)


@pytest.fixture
def explorer() -> Iterator[DatasetExplorer]:
    demo = Demonstration(validate_grid([[0, 1]]), validate_grid([[2], [3]]))
    grid = validate_grid([[4]])
    other = validate_grid([[5, 6, 7]])
    viewer = DatasetExplorer({
        "deadbeef": SolverTask((demo,) * 7, (grid, other)),
        "001234ab": SolverTask((demo,), (other,)),
    })
    yield viewer
    plt.close(viewer.figure)


def _click(widget: Button | TextBox) -> None:
    canvas = widget.ax.figure.canvas
    x, y = widget.ax.transAxes.transform((0.5, 0.5))
    for name in ("button_press_event", "button_release_event"):
        canvas.callbacks.process(name, MouseEvent(name, canvas, x, y, button=1))


def test_navigation_wraps_and_replaces_old_grids(explorer: DatasetExplorer) -> None:
    assert explorer.heading.get_text() == "001234ab"
    assert "Task 1 of 2" in explorer.details.get_text()
    _click(explorer.previous)
    assert explorer.heading.get_text() == "deadbeef"
    assert "Task 2 of 2" in explorer.details.get_text()
    assert "7 demonstrations" in explorer.details.get_text()
    labels = [text.get_text() for text in explorer.panel.texts]
    assert labels.count("?") == 2
    assert "Input  1 × 3" in labels and "Output  2 × 1" in labels
    assert len(explorer.panel.child_axes) == 16
    _click(explorer.next)
    assert explorer.heading.get_text() == "001234ab"
    assert len(explorer.panel.child_axes) == 3
    assert len(plt.get_fignums()) == 1
    for ax, expected in zip(
        explorer.panel.child_axes, ([[0, 1]], [[2], [3]], [[5, 6, 7]]), strict=True
    ):
        np.testing.assert_array_equal(ax.collections[0].get_array(), expected)


def test_keyboard_jump_then_navigation(explorer: DatasetExplorer) -> None:
    _click(explorer.search)
    canvas = explorer.figure.canvas
    for key in [*"deadbeef", "enter"]:
        canvas.callbacks.process("key_press_event", KeyEvent("key_press_event", canvas, key))
    assert explorer.heading.get_text() == "deadbeef"
    _click(explorer.previous)
    assert explorer.heading.get_text() == "001234ab"
    explorer.search.set_val(" DEADBEEF ")
    assert explorer.heading.get_text() == "deadbeef"


def test_unknown_id_preserves_current_task(explorer: DatasetExplorer) -> None:
    explorer.search.set_val("ffffffff")
    assert "Unknown" in explorer.message.get_text()
    assert explorer.index == 0
    assert explorer.heading.get_text() == "001234ab"
    _click(explorer.next)
    assert "Unknown" not in explorer.message.get_text()
    assert explorer.heading.get_text() == "deadbeef"


def test_explorer_rejects_empty_and_labeled_data() -> None:
    with pytest.raises(ValueError, match="No training tasks"):
        DatasetExplorer({})
    grid = validate_grid([[0]])
    task = SolverTask((Demonstration(grid, grid),), (grid,))
    with pytest.raises(TypeError, match="SolverTask"):
        DatasetExplorer({"private": LabeledTask(task, (validate_grid([[9]]),))})
