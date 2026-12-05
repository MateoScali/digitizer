"""Tests for the calibration maths, image tools and graphing (no Streamlit needed)."""
import csv
import io

import numpy as np
import pandas as pd
import pytest
from PIL import Image, ImageDraw

import calibration as cal
import graphing
import image_tools as it


def make_calibration(x_scale="Linear", y_scale="Linear", angle=0.0, skew=0.0):
    """Calibration for a plot whose axes are rotated by `angle` and sheared by `skew` degrees."""
    a, s = np.radians(angle), np.radians(skew)
    origin = np.array([100.0, 400.0])
    x_dir = np.array([np.cos(a), -np.sin(a)])
    y_dir = np.array([-np.sin(a + s), -np.cos(a + s)])
    x_vals = (1.0, 100.0) if x_scale == "Log" else (0.0, 10.0)
    y_vals = (1.0, 1000.0) if y_scale == "Log" else (0.0, 5.0)
    x_axis = cal.Axis("time", x_scale, x_vals, (tuple(origin + 50 * x_dir), tuple(origin + 350 * x_dir)))
    y_axis = cal.Axis("temp", y_scale, y_vals, (tuple(origin + 20 * y_dir), tuple(origin + 320 * y_dir)))
    return cal.Calibration(x_axis, y_axis)


SCALE_PAIRS = [("Linear", "Linear"), ("Log", "Linear"), ("Linear", "Log"), ("Log", "Log")]


@pytest.mark.parametrize("angle, skew", [(0, 0), (12, 0), (-30, 0), (5, 8)])
@pytest.mark.parametrize("scales", SCALE_PAIRS)
def test_round_trip_rotated_and_skewed(angle, skew, scales):
    c = make_calibration(*scales, angle=angle, skew=skew)
    x = np.array([2.0, 5.0, 30.0]) if scales[0] == "Log" else np.array([1.0, 4.5, 9.0])
    y = np.array([3.0, 70.0, 500.0]) if scales[1] == "Log" else np.array([0.5, 2.0, 4.9])
    pixels = c.to_pixels(x, y)
    x2, y2 = c.to_data(pixels)
    assert np.allclose(x2, x) and np.allclose(y2, y)


def test_calibration_points_give_typed_values():
    c = make_calibration(angle=20, skew=5)
    x, _ = c.to_data([c.x.pixels[0], c.x.pixels[1]])
    _, y = c.to_data([c.y.pixels[0], c.y.pixels[1]])
    assert np.allclose(x, c.x.values) and np.allclose(y, c.y.values)


@pytest.mark.parametrize("scale, values", [
    ("Reciprocal (1/v)", (1.0, 4.0)), ("Square root", (0.0, 16.0)), ("Squared", (1.0, 3.0)),
])
def test_other_scales_round_trip(scale, values):
    axis = cal.Axis("v", scale, values, ((0, 0), (100, 0)))
    middle = np.array([1.5, 2.5])
    assert np.allclose(axis.from_fraction(axis.to_fraction(middle)), middle)


def test_date_axis_parsing_and_format():
    seconds = cal.parse_value("2024-03-01", cal.DATE)
    assert cal.format_values([seconds], cal.DATE)[0].startswith("2024-03-01")


@pytest.mark.parametrize("axis, message", [
    (cal.Axis("x", "Log", (0.0, 10.0), ((0, 0), (1, 0))), "above 0"),
    (cal.Axis("x", "Linear", (1.0, 1.0), ((0, 0), (1, 0))), "different values"),
    (cal.Axis("x", "Linear", (0.0, 1.0), ((0, 0), None)), "Click both"),
    (cal.Axis("x", "Linear", (0.0, 1.0), ((5, 5), (5, 5))), "same pixel"),
])
def test_axis_check_messages(axis, message):
    with pytest.raises(ValueError, match=message):
        axis.check("X")


def test_parallel_axes_rejected():
    x_axis = cal.Axis("x", "Linear", (0, 1), ((0, 0), (100, 0)))
    y_axis = cal.Axis("y", "Linear", (0, 1), ((0, 10), (100, 11)))
    with pytest.raises(ValueError, match="parallel"):
        cal.Calibration(x_axis, y_axis)


def test_rounding_matches_pixel_resolution():
    c = make_calibration()  # 10 units over 300 px -> about 0.03 per pixel
    x, y = c.rounded_data([[200.123, 300.456]])
    assert x[0] == round(x[0], 2) and y[0] == round(y[0], 2)


def test_csv_layout_matches_handout():
    c = make_calibration()
    a = cal.Dataset("A", "#fff", [tuple(p) for p in c.to_pixels([1, 2, 3], [1, 2, 3])])
    b = cal.Dataset("B", "#fff", [tuple(p) for p in c.to_pixels([4], [4])])
    rows = list(csv.reader(io.StringIO(cal.export_csv([a, b], c))))
    assert rows[0] == ["A", "", "B", ""]
    assert rows[1] == ["time", "temp", "time", "temp"]
    assert [float(v) for v in rows[2]] == [1, 1, 4, 4]
    assert rows[3][2:] == ["", ""] and len(rows) == 5


def test_csv_reads_back():
    c = make_calibration()
    a = cal.Dataset("A", "#fff", [tuple(p) for p in c.to_pixels([1, 2], [3, 4])])
    raw = pd.read_csv(io.StringIO(cal.export_csv([a], c)), header=None, dtype=str, keep_default_na=False)
    (name, xl, yl, x, y), = cal.read_digitizer_csv(raw)
    assert (name, xl, yl) == ("A", "time", "temp") and np.allclose(x, [1, 2]) and np.allclose(y, [3, 4])


# ------------------------------------------------------------------ images


def grid_image(size=600):
    image = Image.new("RGB", (size, size), "white")
    draw = ImageDraw.Draw(image)
    for k in range(50, size, 50):
        draw.line((k, 0, k, size), fill="black", width=2)
        draw.line((0, k, size, k), fill="black", width=2)
    return image


@pytest.mark.parametrize("angle", [-30, -7, 0, 4, 20, 40])
def test_detect_skew_undoes_tilt(angle):
    tilted = grid_image().rotate(angle, Image.Resampling.BICUBIC, fillcolor="white")
    assert it.detect_skew(tilted) == pytest.approx(-angle, abs=0.6)


def test_detect_skew_with_uneven_lighting():
    tilted = np.asarray(grid_image().rotate(10, fillcolor="white"), float)
    shade = np.linspace(0.35, 1.0, tilted.shape[1])[None, :, None]
    photo = Image.fromarray((tilted * shade).astype(np.uint8))
    assert it.detect_skew(photo) == pytest.approx(-10, abs=0.8)


def test_load_image_formats():
    base = grid_image(120)
    for mode, fmt in [("RGB", "PNG"), ("L", "JPEG"), ("P", "GIF"), ("RGBA", "TIFF"), ("I;16", "TIFF")]:
        image = base.convert("L").point(lambda v: v * 200) if mode == "I;16" else base.convert(mode)
        if mode == "I;16":
            image = Image.fromarray((np.asarray(base.convert("L"), np.uint16) * 200))
        buffer = io.BytesIO()
        image.save(buffer, format=fmt)
        loaded = it.load_image(buffer.getvalue())
        assert loaded.mode == "RGB" and loaded.size == (120, 120)


def test_perspective_fix_makes_rectangle_square():
    image = Image.new("RGB", (500, 400), "white")
    quad = [(120, 80), (420, 110), (400, 330), (90, 300)]
    ImageDraw.Draw(image).polygon(quad, outline="black", width=3)
    fixed = it.fix_perspective(image, [quad[2], quad[0], quad[3], quad[1]], margin=0.1)
    dark = np.asarray(fixed.convert("L")) < 128
    rows = np.flatnonzero(dark.mean(axis=1) > 0.5)
    cols = np.flatnonzero(dark.mean(axis=0) > 0.5)
    assert len(rows) >= 2 and len(cols) >= 2  # straight top/bottom and left/right edges


def test_perspective_rejects_bad_corners():
    with pytest.raises(ValueError):
        it.fix_perspective(grid_image(), [(10, 10), (12, 10), (12, 12), (10, 12)])


def matplotlib_graph(**kwargs):
    png, calibration = graphing.plot_series(graphing.sample_series(), "t", "T", **kwargs)
    return it.load_image(png), calibration


def test_axis_detection_on_clean_graph():
    image, truth = matplotlib_graph()
    found = it.detect_axes(image)
    for name in ("X1", "X2", "Y1", "Y2"):
        assert np.allclose(found["points"][name], truth[name][0], atol=3), name


def test_axis_detection_refuses_noise():
    noise = np.random.default_rng(0).integers(0, 255, (400, 500, 3), dtype=np.uint8)
    with pytest.raises(it.DetectionError):
        it.detect_axes(Image.fromarray(noise))


def test_graph_calibration_reads_back_its_own_data():
    image, truth = matplotlib_graph(y_log=True)
    axes = [cal.Axis(n, s, (truth[f"{k}1"][1], truth[f"{k}2"][1]), (truth[f"{k}1"][0], truth[f"{k}2"][0]))
            for n, s, k in (("t", "Linear", "X"), ("T", "Log", "Y"))]
    c = cal.Calibration(*axes)
    x, y = c.to_data([truth["X2"][0], truth["Y2"][0]])
    assert x[0] == pytest.approx(truth["X2"][1]) and y[1] == pytest.approx(truth["Y2"][1])


def test_trace_curve_follows_sine():
    image = Image.new("RGB", (400, 300), "white")
    xs = np.arange(20, 380)
    ys = 150 + 80 * np.sin(xs / 50)
    ImageDraw.Draw(image).line(list(zip(xs, ys)), fill=(30, 90, 250), width=3)
    ImageDraw.Draw(image).line((10, 290, 390, 290), fill="black", width=2)  # an axis
    points = it.trace_curve(np.asarray(image), 100, 150 + 80 * np.sin(2), n_points=30)
    assert 25 <= len(points) <= 30
    px, py = np.array(points).T
    assert np.allclose(py, 150 + 80 * np.sin(px / 50), atol=2.5)


def test_trace_refuses_empty_click():
    with pytest.raises(it.DetectionError):
        it.trace_curve(np.full((100, 100, 3), 255, np.uint8), 50, 50)


def test_crop_box_stays_inside():
    assert it.crop_box((400, 300), 2, (390, 5)) == (200, 0, 400, 150)


def test_order_corners():
    ordered = it.order_corners([(10, 90), (90, 10), (10, 10), (90, 90)])
    assert ordered.tolist() == [[10, 10], [90, 10], [90, 90], [10, 90]]


# ------------------------------------------------------------------ regressions found in review


def test_squared_scale_keeps_sign():
    axis = cal.Axis("v", "Squared", (-2.0, -1.0), ((0, 0), (100, 0)))
    assert axis.from_fraction(axis.to_fraction([-1.58])) == pytest.approx([-1.58])


def test_export_keeps_full_precision():
    x_axis = cal.Axis("x", "Linear", (1_000_000, 1_001_000), ((0, 0), (1000, 0)))
    y_axis = cal.Axis("y", "Linear", (0, 1), ((0, 100), (0, 0)))
    c = cal.Calibration(x_axis, y_axis)
    rows = list(csv.reader(io.StringIO(cal.export_csv([cal.Dataset("A", "#fff", [(523, 50)])], c))))
    assert float(rows[2][0]) == 1_000_523


def test_rounding_survives_infinite_neighbour():
    x_axis = cal.Axis("x", "Reciprocal (1/v)", (1.0, 2.0), ((0, 0), (100, 0)))
    y_axis = cal.Axis("y", "Linear", (0, 1), ((0, 100), (0, 0)))
    x, _ = cal.Calibration(x_axis, y_axis).rounded_data([[199, 50], [50, 50]])
    assert x[1] == pytest.approx(4 / 3, abs=0.01)


def test_short_log_axis_still_calibrates():
    _, marks = graphing.plot_series([("s", (1, 2, 3), (2, 5, 8))], "x", "y", y_log=True)
    assert marks["Y1"][0] != marks["Y2"][0]


@pytest.mark.parametrize("corners", [
    [(0, 0), (100, 0), (100, 100), (50, 50)],
    [(0, 0), (100, 0), (0, 100), (1, 99)],
])
def test_perspective_rejects_folded_quads(corners):
    with pytest.raises(ValueError):
        it.fix_perspective(grid_image(), corners)


def test_nice_step():
    assert [cal.nice_step(s) for s in (10, 8, 100, 0.3)] == [2, 2, 20, 0.05]


def test_grid_lines_follow_calibration():
    c = make_calibration(angle=10)  # x: 0..10 over 300 px, y: 0..5 over 300 px
    lines = c.grid((800, 600), x_step=2)
    xs = [line for line in lines if line[3] == "x"]
    assert "4" in [label for *_, label, _ in xs]
    start, end, label, _ = next(line for line in xs if line[2] == "4")
    x_values, _ = c.to_data([start, end])
    assert np.allclose(x_values, 4)  # every point of the line reads x = 4


def test_grid_on_log_axis_uses_powers_of_ten():
    c = make_calibration("Log", "Linear")
    labels = [label for *_, label, axis in c.grid((800, 600)) if axis == "x"]
    assert {"1", "10", "100"} <= set(labels)


def test_grid_refuses_tiny_interval():
    c = make_calibration()
    assert [line for line in c.grid((800, 600), x_step=0.001) if line[3] == "x"] == []


def test_grid_survives_reciprocal_pole_and_sqrt():
    rec = cal.Calibration(cal.Axis("x", "Reciprocal (1/v)", (1, 10), ((150, 400), (450, 400))),
                          cal.Axis("y", "Linear", (0, 1), ((100, 500), (100, 100))))
    for start, end, *_ in rec.grid((800, 600)):
        assert np.all(np.isfinite(start + end))
    sq = cal.Calibration(cal.Axis("x", "Square root", (0, 4), ((150, 400), (450, 400))),
                         cal.Axis("y", "Linear", (0, 1), ((100, 500), (100, 100))))
    assert "0" in [label for *_, label, axis in sq.grid((800, 600)) if axis == "x"]


def test_auto_grid_ignores_how_close_the_ticks_were():
    close = cal.Calibration(cal.Axis("x", "Linear", (0, 1), ((150, 400), (180, 400))),
                            cal.Axis("y", "Linear", (0, 1), ((100, 500), (100, 100))))
    assert 3 <= len([line for line in close.grid((800, 600)) if line[3] == "x"]) <= 15


def test_grid_labels_only_where_lines_cross_the_view():
    assert it.label_spot((50, 0), (50, 300), "x", (400, 300)) == (50, 294)
    assert it.label_spot((500, 0), (500, 300), "x", (400, 300)) is None  # off to the right
    assert it.label_spot((0, 80), (400, 80), "y", (400, 300)) == (6, 80)
