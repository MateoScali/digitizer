"""Run app.py top to bottom with a stand-in for Streamlit and drive it like a user.

Streamlit's own widgets are not tested here (that is Streamlit's job); this
checks that our page code, callbacks and state handling work together.
"""
import csv
import io
import runpy
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

APP = Path(__file__).resolve().parents[1] / "app.py"


class State(dict):
    __getattr__ = dict.get

    def __setattr__(self, key, value):
        self[key] = value


class FakeStreamlit(types.ModuleType):
    """Just enough of the Streamlit API for app.py: widgets return their session value."""

    def __init__(self):
        super().__init__("streamlit")
        self.session_state = State()
        self.shown = []
        self.edit = None  # function(frame) -> edited frame, for the data editor
        self.column_config = types.SimpleNamespace(
            TextColumn=lambda label: label, NumberColumn=lambda label: label)

    # layout
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def columns(self, spec, **kwargs):
        return [self] * (spec if isinstance(spec, int) else len(spec))

    def container(self, **kwargs):
        return self

    def popover(self, *args, **kwargs):
        return self

    expander = popover

    def tabs(self, labels, **kwargs):
        return [self] * len(labels)

    # caching: plain pass-through
    def cache_data(self, *args, **kwargs):
        return lambda f: f

    cache_resource = cache_data

    # widgets
    def _value(self, key, default=None):
        if key is None:
            return default
        return self.session_state.setdefault(key, default)

    def text_input(self, label, value="", key=None, **kwargs):
        return self._value(key, value)

    def selectbox(self, label, options, key=None, **kwargs):
        return self._value(key, list(options)[0])

    def multiselect(self, label, options, default=None, **kwargs):
        return default or []

    def number_input(self, label, min_value=None, max_value=None, value=0.0, step=None, key=None, **kwargs):
        return self._value(key, value)

    def slider(self, label, *args, key=None, **kwargs):
        return self._value(key, args[0] if args else None)

    def toggle(self, label, key=None, **kwargs):
        return self._value(key, False)

    def pills(self, label, options, key=None, **kwargs):
        return self._value(key)

    def button(self, *args, on_click=None, **kwargs):
        # Like Streamlit: a callback must really be a function.
        assert on_click is None or callable(on_click) or on_click in ("rerun", "ignore"), on_click
        return False

    download_button = button

    def file_uploader(self, label, key=None, **kwargs):
        self.shown.append(("file_uploader", (label,)))
        return self._value(key)

    def data_editor(self, frame, **kwargs):
        self.shown.append(("table", frame))
        editing = self.edit and kwargs.get("key", "").endswith("-0")  # edits go to the first table
        return self.edit(frame.copy()) if editing else frame

    def rerun(self):
        raise RerunRequested

    def __getattr__(self, name):  # title, caption, metric, image, info, warning, toast, ...
        def show(*args, **kwargs):
            self.shown.append((name, args))
        return show


class RerunRequested(Exception):
    pass


@pytest.fixture
def app(monkeypatch):
    fake = FakeStreamlit()
    clicks = types.ModuleType("streamlit_image_coordinates")
    clicks.streamlit_image_coordinates = lambda image, **kwargs: fake.shown.append(("canvas", image))
    monkeypatch.setitem(sys.modules, "streamlit", fake)
    monkeypatch.setitem(sys.modules, "streamlit_image_coordinates", clicks)

    def run():
        fake.shown.clear()
        try:
            return runpy.run_path(str(APP))
        except RerunRequested:
            return runpy.run_path(str(APP))

    return fake, run


def click(fake, page, pixel):
    """Click the on-screen image at a full-size image pixel (screen shown at half size)."""
    view = fake.session_state.view
    x = (pixel[0] - view["box"][0]) * view["scale"] / 2
    y = (pixel[1] - view["box"][1]) * view["scale"] / 2
    fake.session_state.canvas = {"x": x, "y": y, "width": view["width"] / 2}
    page["handle_click"]()


def calibrated_sample(fake, run):
    page = run()
    page["load_sample"]()
    page = run()
    ss = fake.session_state
    truth = page["it"].detect_axes(ss.image)["points"]
    ss.mode = "Calibrate"
    for name in ("X1", "X2", "Y1", "Y2"):
        click(fake, page, truth[name])
    return page, truth


def test_first_run_without_image(app):
    fake, run = app
    run()
    labels = [args[0] for name, args in fake.shown if name == "file_uploader"]
    assert labels.count("Graph image (png, jpg, gif, tiff)") == 2  # header and welcome card


def test_full_workflow(app):
    fake, run = app
    page, truth = calibrated_sample(fake, run)
    ss = fake.session_state
    assert all(ss.cal_px.values()) and ss.cal_target == "X1"
    # The sample graph's end ticks: read them off our own graph module.
    _, marks = page["graphing"].plot_series(page["graphing"].sample_series(), "t", "T")
    for name in ("X1", "X2", "Y1", "Y2"):
        ss[name] = f"{marks[name][1]:g}"
    page = run()
    calibration, problem = page["current_calibration"]()
    assert problem is None

    # Click two points whose values we know.
    ss.mode = "Add point"
    targets = calibration.to_pixels([2.0, 6.0], [3.0, 1.5])
    for p in targets:
        click(fake, page, p)
    assert len(ss.datasets[0].points) == 2

    # A second dataset gets its own clicks.
    ss.new_name = "Heating"
    page["add_dataset"]()
    for t in (2.5, 5.0, 7.5):
        click(fake, page, calibration.to_pixels([t], [0.08 * t**2 + 1])[0])
    assert ss.active == 1 and len(ss.datasets[1].points) == 3
    tx, ty = calibration.to_data(ss.datasets[1].points)
    assert np.allclose(ty, 0.08 * tx**2 + 1)

    # Export follows the handout layout.
    rows = list(csv.reader(io.StringIO(page["cal"].export_csv(ss.datasets, calibration))))
    assert rows[0] == ["Dataset 1", "", "Heating", ""]
    assert rows[1] == ["x", "y", "x", "y"]
    assert [float(v) for v in rows[2][:2]] == pytest.approx([2.0, 3.0], abs=0.05)

    # Editing the live table moves the mark.
    ss.active = 0
    before = list(ss.datasets[0].points)

    def edit(frame):
        frame.loc[0, "y"] = 5.0
        return frame

    fake.edit = edit
    page = run()
    fake.edit = None
    assert ss.datasets[0].points[1] == before[1]  # untouched row keeps its exact pixel
    _, y = calibration.to_data([ss.datasets[0].points[0]])
    assert y[0] == pytest.approx(5.0)

    # Undo brings back the point before the table edit, then delete the set.
    page["undo"]()
    assert ss.datasets[0].points == before
    page["delete_dataset"]()
    assert len(ss.datasets) == 1 and ss.datasets[0].name == "Heating"


def test_default_values_warning(app):
    fake, run = app
    calibrated_sample(fake, run)
    run()
    warnings = [args[0] for name, args in fake.shown if name == "warning"]
    assert any("still have the starting values" in w for w in warnings)


def test_misplaced_x1_is_flagged(app):
    """Like the user's screenshot: X1 clicked on a curve instead of an x-axis tick."""
    fake, run = app
    page, truth = calibrated_sample(fake, run)
    ss = fake.session_state
    for name, value in (("X1", "0"), ("X2", "10"), ("Y1", "0"), ("Y2", "8")):
        ss[name] = value
    ss.cal_px["X1"] = (440.0, 200.0)  # up on the graph, not on the axis
    run()
    warnings = [args[0] for name, args in fake.shown if name == "warning"]
    assert any("not about 90°" in w for w in warnings)


def test_zoom_maps_clicks_correctly(app):
    fake, run = app
    page = run()
    page["load_sample"]()
    ss = fake.session_state
    ss.zoom, ss.centre = 4.0, (300.0, 200.0)
    page = run()
    ss.mode = "Add point"
    click(fake, page, (310.5, 190.25))
    assert ss.datasets[0].points[-1] == pytest.approx((310.5, 190.25))


def test_image_fixes_clear_points(app):
    fake, run = app
    page, _ = calibrated_sample(fake, run)
    ss = fake.session_state
    ss.manual_angle = 10.0
    page["manual_rotate"]()
    assert not any(ss.cal_px.values())
    assert ss.image.size != ss.original.size
    page["auto_straighten"]()
    page["undo_fixes"]()
    assert ss.image is ss.original
    ss.mode = "Fix angle"
    page = run()
    w, h = ss.image.size
    for corner in [(80, 40), (w - 60, 50), (w - 50, h - 60), (70, h - 40)]:
        click(fake, page, corner)
    assert ss.corners == [] and ss.image is not ss.original


def test_csv_graph_opens_calibrated(app):
    fake, run = app
    table = pd.DataFrame({"t": [1, 2, 3, 4], "a": [1, 4, 9, 16], "b": [2, 3, 4, 5]})
    data = table.to_csv(index=False).encode()
    fake.session_state.csv_file = types.SimpleNamespace(getvalue=lambda: data, name="d.csv")
    page = run()
    page["keep_csv"]()  # what the uploader's on_change does
    page = run()
    images = [args for name, args in fake.shown if name == "image"]
    assert images, "graph should be drawn"
    series = (("a", (1, 2, 3, 4), (1, 4, 9, 16)),)
    png, marks = page["make_graph"](series, "t", "a", False, False, "Lines")
    page["send_to_digitizer"](png, marks, "t", "a", False, False)
    calibration, problem = page["current_calibration"]()
    assert problem is None and fake.session_state.mode == "Add point"
    x, y = calibration.to_data([marks["X2"][0]])
    assert x[0] == pytest.approx(marks["X2"][1])


def test_csv_download_works_without_session_state(app, monkeypatch):
    """Streamlit builds deferred downloads on another thread with no session state."""
    fake, run = app
    page, truth = calibrated_sample(fake, run)
    downloads = []
    record = lambda label, data, **kw: downloads.append(data)  # noqa: E731
    monkeypatch.setattr(fake, "download_button", record, raising=False)
    fake.session_state.mode = "Add point"
    run()
    saved = dict(fake.session_state)
    fake.session_state.clear()  # what the download thread sees
    text = downloads[-1]()
    fake.session_state.update(saved)
    assert text.splitlines()[0] == "Dataset 1,"


def test_upload_shows_immediately(app):
    fake, run = app
    page = run()
    png, _ = page["graphing"].plot_series(page["graphing"].sample_series(), "t", "T")
    fake.session_state["graph_file-welcome"] = types.SimpleNamespace(getvalue=lambda: png, name="g.png")
    page["load_uploaded_image"]("graph_file-welcome")  # Streamlit runs this callback before the page is drawn
    run()
    assert any(name == "canvas" for name, _ in fake.shown)


def test_new_graph_starts_calibrating_and_undo_works(app):
    fake, run = app
    page = run()
    page["load_sample"]()
    ss = fake.session_state
    assert ss.mode == "Calibrate"
    page = run()
    ss.mode = "Add point"
    for pixel in [(300, 200), (400, 250)]:
        click(fake, page, pixel)
    assert ss.datasets[0].points == [(300, 200), (400, 250)]
    page["undo"]()
    assert ss.datasets[0].points == [(300, 200)]
    page["clear_all_points"]()
    page["undo"]()
    assert ss.datasets[0].points == [(300, 200)]


def test_drag_moves_the_zoomed_view(app):
    fake, run = app
    page = run()
    page["load_sample"]()
    ss = fake.session_state
    ss.zoom, ss.centre, ss.mode = 4.0, (440.0, 275.0), "Move view"
    page = run()
    width = ss.view["width"]
    # Drag 100 screen px left on a view shown at full width: the view moves right.
    ss.canvas = {"x1": 300, "y1": 200, "x2": 200, "y2": 200, "width": width}
    page["handle_click"]()
    step = 100 / ss.view["scale"]
    assert ss.centre == pytest.approx((440.0 + step, 275.0))
    # Dragging far past the edge stops at the edge.
    page = run()
    ss.canvas = {"x1": 900, "y1": 200, "x2": 0, "y2": 200, "width": width}
    for _ in range(10):
        page["handle_click"]()
        page = run()
    assert ss.view["box"][2] == pytest.approx(ss.image.width)
    # A click without dragging zooms in on that spot.
    ss.canvas = {"x1": 10, "y1": 10, "x2": 11, "y2": 10, "width": width}
    page["handle_click"]()
    assert ss.centre == pytest.approx((ss.view["box"][0] + 10 / ss.view["scale"],
                                       ss.view["box"][1] + 10 / ss.view["scale"]))


def test_calibration_locks_and_needs_edit_to_change(app):
    fake, run = app
    page, truth = calibrated_sample(fake, run)
    ss = fake.session_state
    for name, value in (("X1", "0"), ("X2", "10"), ("Y1", "0"), ("Y2", "8")):
        ss[name] = value
    page = run()
    page["set_mode"]("Add point")  # leaving Calibrate with a finished calibration locks it
    assert ss.cal_locked and ss.mode == "Add point"
    before = dict(ss.cal_px)
    ss.mode = "Calibrate"  # even if the mode were Calibrate, clicks change nothing while locked
    click(fake, page, (100, 100))
    assert ss.cal_px == before
    page["unlock_calibration"]()
    assert not ss.cal_locked and ss.mode == "Calibrate"
    click(fake, page, (100, 100))
    assert ss.cal_px != before


def test_unfinished_calibration_does_not_lock(app):
    fake, run = app
    page, _ = calibrated_sample(fake, run)  # values still the defaults 0 and 1
    page["set_mode"]("Add point")
    assert not fake.session_state.cal_locked


def test_lock_only_when_moving_on_to_add_point(app):
    fake, run = app
    page, _ = calibrated_sample(fake, run)
    ss = fake.session_state
    for name, value in (("X1", "0"), ("X2", "10"), ("Y1", "0"), ("Y2", "8")):
        ss[name] = value
    page = run()
    for mode in ("Move view", "Fix angle"):
        ss.mode = "Calibrate"
        page["set_mode"](mode)
        assert not ss.cal_locked, mode  # zooming or fixing the image mid-calibration doesn't lock
    ss.mode = "Fix angle"
    page["lock_calibration"]()  # the Lock button from Fix angle moves you to Add point
    assert ss.cal_locked and ss.mode == "Add point"
    ss.mode = "Fix angle"  # even if Fix angle were somehow active, clicks can't wipe a locked calibration
    for corner in [(80, 40), (800, 50), (810, 490), (70, 500)]:
        click(fake, page, corner)
    assert ss.cal_locked and all(ss.cal_px.values())


def test_skewed_calibration_does_not_lock(app):
    fake, run = app
    page, _ = calibrated_sample(fake, run)
    ss = fake.session_state
    for name, value in (("X1", "0"), ("X2", "10"), ("Y1", "0"), ("Y2", "8")):
        ss[name] = value
    ss.cal_px["X1"] = (440.0, 200.0)  # X1 up on a curve
    page = run()
    page["set_mode"]("Add point")
    assert not ss.cal_locked
