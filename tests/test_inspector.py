"""Test the Inspector through Matplotlib callbacks without a desktop."""

import json
from collections.abc import Iterator
from pathlib import Path

import matplotlib.pyplot as plt
import pytest
from matplotlib.backend_bases import MouseEvent
from matplotlib.patches import ConnectionPatch

import axiom.inspector as inspector_module
from axiom.data import Demonstration, SolverTask
from axiom.data.models import LabeledTask
from axiom.data.validation import validate_grid
from axiom.explorer import DatasetExplorer
from axiom.inspector import PerceptionInspector


def _grid(rows):
    return validate_grid(rows)


@pytest.fixture(autouse=True)
def headless():
    previous = plt.get_backend()
    plt.switch_backend("Agg")
    yield
    plt.close("all")
    plt.switch_backend(previous)


@pytest.fixture
def inspector(tmp_path: Path) -> Iterator[PerceptionInspector]:
    first = _grid([[0, 1, 0, 1], [0, 0, 0, 0]])
    target = _grid([[0, 1], [0, 0], [1, 0]])
    heuristic_input = _grid([[0, 0, 0], [0, 1, 1], [0, 0, 0]])
    heuristic_output = _grid([[0, 0, 0], [0, 1, 1], [0, 1, 0]])
    task = SolverTask(
        (Demonstration(first, target), Demonstration(heuristic_input, heuristic_output)),
        (_grid([[8, 0], [0, 0]]), _grid([[6]])),
    )
    viewer = DatasetExplorer({"demo": task}, inspect=True, export_dir=tmp_path)
    assert viewer.inspector is not None
    yield viewer.inspector


def _click(canvas, x, y):
    for kind in ("button_press_event", "button_release_event"):
        canvas.callbacks.process(kind, MouseEvent(kind, canvas, x, y, button=1))


def _pick(inspector, side, row, column):
    ax = inspector.axes[side]
    _click(inspector.figure.canvas, *ax.transData.transform((column + 0.5, row + 0.5)))


def _button(widget):
    _click(widget.ax.figure.canvas, *widget.ax.transAxes.transform((0.5, 0.5)))


def test_select_replays_candidates_and_styles_heuristics(inspector) -> None:
    _pick(inspector, 0, 0, 1)
    assert inspector.selection == (0, 0)
    assert "Input #0" in inspector.properties.get_text()
    inspector.overlays.set_active(4)
    assert "Verified match" in inspector.match_info.get_text()
    assert "Match 1/2" in inspector.match_info.get_text()
    assert "Transform 1/8" in inspector.match_info.get_text()
    _button(inspector.next_match)
    _button(inspector.next_transform)
    assert "Match 2/2" in inspector.match_info.get_text()
    assert "Transform 2/8" in inspector.match_info.get_text()
    verified, = [item for item in inspector.panel.patches if isinstance(item, ConnectionPatch)]
    assert verified.get_linestyle() == "-"
    _button(inspector.next_entry)
    _pick(inspector, 0, 1, 1)
    assert "Heuristic · shape change" in inspector.match_info.get_text()
    hypothesis, = [item for item in inspector.panel.patches if isinstance(item, ConnectionPatch)]
    assert hypothesis.get_linestyle() == "--"
    assert hypothesis.get_edgecolor() != verified.get_edgecolor()


def test_overlays_and_expensive_analyses_are_lazy(inspector, monkeypatch) -> None:
    calls = {"scenes": 0, "relations": 0, "matches": 0}

    def counted(name, original):
        def run(*args, **kwargs):
            calls[name] += 1
            return original(*args, **kwargs)
        return run

    for name, function in [
        ("scenes", "extract_scene"), ("relations", "iter_relationships"), ("matches", "correspond_objects"),
    ]:
        monkeypatch.setattr(inspector_module, function, counted(name, getattr(inspector_module, function)))
    _pick(inspector, 0, 0, 1)
    assert calls == {"scenes": 0, "relations": 0, "matches": 0}
    inspector.overlays.set_active(0)
    assert len(inspector.axes[0].images) == 1
    inspector.overlays.set_active(0)
    assert len(inspector.axes[0].images) == 0
    inspector.overlays.set_active(2)
    assert len(inspector.axes[0].collections) == 3  # Grid, boxes, centroids.
    inspector.overlays.set_active(3)
    inspector.overlays.set_active(4)
    inspector.redraw()
    inspector.redraw()
    assert calls == {"scenes": 0, "relations": 1, "matches": 1}
    assert "Relations 1 of 1 shown" in inspector.properties.get_text()
    inspector.background_box.set_val("none")
    assert calls["scenes"] == 1  # Changing the input keeps the output extraction.
    assert calls["matches"] == 2
    assert inspector.selection is None


def test_background_controls_and_reset_restore_both_sides(inspector) -> None:
    _pick(inspector, 1, 0, 1)
    assert inspector.active_side == 1
    inspector.background_box.set_val("1")
    inspector.connectivity_control.set_active(1)
    inspector.grouping_control.set_active(1)
    assert [scene.background for scene in inspector.scenes] == [0, 1]
    assert all(scene.connectivity == 8 and scene.grouping == "foreground" for scene in inspector.scenes)
    inspector.background_box.set_val("invalid")
    assert inspector.background_box.text == "1"
    assert "accepts" in inspector.status.get_text()
    _button(inspector.reset_button)
    assert inspector.background_box.text == "border"
    assert [scene.background for scene in inspector.scenes] == [0, 0]
    assert all(scene.connectivity == 4 and scene.grouping == "same_colour" for scene in inspector.scenes)
    assert inspector.connectivity_control.value_selected == "4"
    assert inspector.grouping_control.value_selected == "By colour"


def test_test_input_exports_only_visible_data_and_never_matches(inspector, monkeypatch, tmp_path) -> None:
    def reject(*_args, **_kwargs):
        pytest.fail("Correspondence must not run on a test input")

    monkeypatch.setattr(inspector_module, "correspond_objects", reject)
    inspector.show_entry(2)
    inspector.overlays.set_active(4)
    _pick(inspector, 0, 0, 0)
    assert len(inspector.axes) == 1
    assert any("Test output hidden" in text.get_text() for text in inspector.panel.texts)
    assert "demonstration" in inspector.match_info.get_text()
    _button(inspector.export_button)
    path, = tmp_path.glob("scene-*.json")
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["grid"] == [[8, 0], [0, 0]]
    assert record["inspection"]["role"] == "test_input"
    assert "correspondence" not in record and "relationships" not in record
    assert "Saved" in inspector.status.get_text()
    _button(inspector.next_entry)
    assert inspector.entry_label.get_text().startswith("Test 2")
    assert inspector.export_current() != path


def test_demo_export_includes_enabled_analyses_and_active_side(inspector) -> None:
    _pick(inspector, 1, 0, 1)
    inspector.overlays.set_active(3)
    inspector.overlays.set_active(4)
    payload = json.loads(inspector.export_current().read_text(encoding="utf-8"))
    assert payload["shape"] == [3, 2]
    assert payload["inspection"]["side"] == "output"
    assert len(payload["relationships"]) == 1
    assert payload["correspondence"]["verified"]
    assert payload["objects"][0]["shape_kind"] == "single_cell"


def test_labeled_records_are_rejected_by_inspector_mode() -> None:
    grid = _grid([[1]])
    task = SolverTask((Demonstration(grid, grid),), (grid,))
    with pytest.raises(TypeError, match="SolverTask"):
        DatasetExplorer({"private": LabeledTask(task, (_grid([[9]]),))}, inspect=True)
