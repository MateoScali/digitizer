"""Plot Digitizer - NE111 term project.

Turn any graph into data you can use. Run locally with:  streamlit run app.py
The maths lives in calibration.py, the image work in image_tools.py and the
CSV graphs in graphing.py; this file only builds the page.
"""
import io
import uuid

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from streamlit_image_coordinates import streamlit_image_coordinates

import calibration as cal
import graphing
import image_tools as it

st.set_page_config(page_title="Plot Digitizer", page_icon="📈", layout="wide")

VIEW_WIDTH = 1100  # pixels of the drawn view; the browser scales it to fit
CAL_NAMES = ("X1", "X2", "Y1", "Y2")
MODES = ["Add points", "Auto-trace", "Calibrate", "Perspective", "Zoom centre"]
ss = st.session_state


# ------------------------------------------------------------------ state


def init_state():
    defaults = {
        "image": None, "original": None, "pixels": None, "image_id": "", "upload_id": None,
        "datasets": [cal.Dataset("Dataset 1", graphing.colour(0))], "active": 0,
        "cal_px": dict.fromkeys(CAL_NAMES), "cal_target": "X1", "corners": [], "ticks": None,
        "mode": MODES[0], "zoom": 1.0, "centre": None, "view": None, "version": 0, "messages": [],
        "x_name": "x", "y_name": "y", "x_scale": "Linear", "y_scale": "Linear",
        "snap": True, "rounding": True, "trace_tol": 45, "trace_n": 40, "new_name": "",
        **cal.DEFAULT_VALUES,
    }
    for key, value in defaults.items():
        ss.setdefault(key, value)


def say(kind, text):
    """Queue a message (shown at the top of the next run, so callbacks can use it)."""
    ss.messages.append((kind, text))


def show_messages():
    for kind, text in ss.messages:
        if kind == "warning":
            st.warning(text)
        else:
            st.toast(text, icon="✅" if kind == "success" else "ℹ️")
    ss.messages = []


def active_dataset():
    return ss.datasets[ss.active]


def replace_image(image, note=None):
    """Use a new working image. Pixel positions no longer match, so clear them."""
    had_points = any(d.points for d in ss.datasets) or any(ss.cal_px.values())
    image.thumbnail((it.MAX_SIDE, it.MAX_SIDE))  # repeated rotations must not keep growing it
    ss.image, ss.pixels = image, np.asarray(image)
    ss.image_id = uuid.uuid4().hex  # unique across sessions (the view cache is shared)
    ss.cal_px = dict.fromkeys(CAL_NAMES)
    ss.cal_target, ss.corners, ss.ticks = "X1", [], None
    ss.zoom, ss.centre = 1.0, None
    for dataset in ss.datasets:
        dataset.points = []
    ss.version += 1
    if note:
        say("success", note + (" Points and calibration were cleared." if had_points else ""))


def set_image(image, note):
    ss.original = image
    replace_image(image, note)


# ------------------------------------------------------------------ cached work


@st.cache_data(show_spinner=False, max_entries=8)
def load_upload(data):
    return it.load_image(data)


@st.cache_resource(show_spinner=False, max_entries=12)
def zoomed_view(image_id, box, width, _image):
    """Resized part of the image shown on screen (overlay is drawn on a copy)."""
    height = round((box[3] - box[1]) * width / (box[2] - box[0]))
    return _image.resize((width, height), Image.Resampling.LANCZOS, box=box)


@st.cache_data(show_spinner=False, max_entries=8)
def read_csv(data):
    """Read an uploaded CSV both as plain strings and with a header row (Excel files often use latin-1)."""
    try:
        text = data.decode("utf-8-sig")  # -sig drops the marker Excel puts at the start
    except UnicodeDecodeError:
        text = data.decode("latin-1")  # older Excel files; never fails
    raw = pd.read_csv(io.StringIO(text), header=None, dtype=str, keep_default_na=False)
    return raw, pd.read_csv(io.StringIO(text))


@st.cache_data(show_spinner=False, max_entries=16)
def make_graph(series, x_label, y_label, x_log, y_log, style):
    return graphing.plot_series(series, x_label, y_label, x_log, y_log, style)


# ------------------------------------------------------------------ callbacks


def snap_radius():
    return max(8, round(0.012 * max(ss.image.size)))


def handle_click():
    """Runs when the image is clicked: convert screen position to image pixels."""
    click, view = ss.get("canvas"), ss.view
    if not click or view is None:
        return
    k = view["width"] / click.get("width", view["width"]) / view["scale"]
    x, y = view["box"][0] + click["x"] * k, view["box"][1] + click["y"] * k
    mode = ss.mode or MODES[0]
    dataset = active_dataset()
    if mode == "Add points":
        if ss.snap:
            x, y = it.snap_to_marker(ss.pixels, x, y, snap_radius())
        dataset.points.append((float(x), float(y)))
        ss.version += 1
    elif mode == "Auto-trace":
        try:
            found = it.trace_curve(ss.pixels, x, y, ss.trace_tol, ss.trace_n)
        except it.DetectionError as error:
            say("warning", str(error))
            return
        dataset.points += found
        ss.version += 1
        say("success", f"Traced {len(found)} points into '{dataset.name}'.")
    elif mode == "Calibrate":
        name = ss.cal_target or "X1"
        ss.cal_px[name] = tuple(map(float, it.snap_to_tick((x, y), ss.ticks, name[0])))
        missing = [n for n in CAL_NAMES if ss.cal_px[n] is None]
        ss.cal_target = missing[0] if missing else CAL_NAMES[(CAL_NAMES.index(name) + 1) % 4]
    elif mode == "Perspective":
        ss.corners.append((x, y))
        if len(ss.corners) == 4:
            try:
                replace_image(it.fix_perspective(ss.image, ss.corners), "Perspective fixed.")
            except ValueError as error:
                ss.corners = []
                say("warning", str(error))
    else:  # Zoom centre
        ss.centre = (x, y)
        ss.zoom = max(ss.zoom, 2.0)


def load_sample():
    png, _ = graphing.plot_series(graphing.sample_series(), "Time (min)", "Temperature (°C)")
    set_image(it.load_image(png), "Sample graph loaded. Calibrate it, then click the points.")


def auto_straighten():
    angle = it.detect_skew(ss.image)
    if abs(angle) < 0.05:
        say("info", "The image already looks straight.")
    else:
        replace_image(it.rotate(ss.image, angle), f"Straightened by {angle:.1f}°.")


def manual_rotate():
    if ss.manual_angle:
        replace_image(it.rotate(ss.image, ss.manual_angle), f"Rotated by {ss.manual_angle:g}°.")


def undo_fixes():
    replace_image(ss.original, "Back to the original image.")


def auto_detect_axes():
    try:
        ss.ticks = it.detect_axes(ss.image)
    except it.DetectionError as error:
        ss.ticks = None
        say("warning", f"Auto-detect refused: {error}")
        return
    ss.cal_px.update(ss.ticks["points"])
    say("success", "Axes found and X1-Y2 placed on the end ticks. Type the values of those ticks.")


def clear_calibration():
    ss.cal_px = dict.fromkeys(CAL_NAMES)
    ss.cal_target, ss.ticks, ss.corners = "X1", None, []


def pick_target():
    ss.cal_target = ss.cal_pick or ss.cal_target


def mode_changed():
    ss.corners = []  # half-finished perspective corners would surprise the user later


def add_dataset():
    names = [d.name for d in ss.datasets]
    name = ss.new_name.strip() or f"Dataset {len(names) + 1}"
    if name in names:
        say("warning", f"There is already a dataset called '{name}'.")
        return
    ss.datasets.append(cal.Dataset(name, graphing.colour(len(names))))
    ss.active, ss.new_name = len(ss.datasets) - 1, ""
    ss.version += 1


def undo_point():
    if active_dataset().points:
        active_dataset().points.pop()
        ss.version += 1


def delete_dataset():
    if len(ss.datasets) == 1:
        active_dataset().points = []
    else:
        ss.datasets.pop(ss.active)
        ss.active = min(ss.active, len(ss.datasets) - 1)
    ss.version += 1


def send_to_digitizer(png, calibration_points, x_label, y_label, x_log, y_log):
    set_image(it.load_image(png), "Graph sent to the Digitizer tab, already calibrated.")
    for name, (pixel, value) in calibration_points.items():
        ss.cal_px[name], ss[name] = pixel, f"{value:.15g}"
    ss.x_name, ss.y_name = x_label, y_label
    ss.x_scale, ss.y_scale = ("Log" if x_log else "Linear"), ("Log" if y_log else "Linear")
    ss.tab = "Digitizer"


# ------------------------------------------------------------------ calibration


def current_calibration():
    """Build the Calibration from the widgets, or return (None, reason)."""
    axes = []
    for axis in ("x", "y"):
        scale, labels = ss[f"{axis}_scale"], [f"{axis.upper()}{i}" for i in (1, 2)]
        try:
            values = tuple(cal.parse_value(ss[label], scale) for label in labels)
        except ValueError:
            hint = "a date like 2024-03-01" if scale == cal.DATE else "a number"
            return None, f"{labels[0]} and {labels[1]} must each be {hint}."
        pixels = tuple(ss.cal_px[label] for label in labels)
        axes.append(cal.Axis(ss[f"{axis}_name"], scale, values, pixels))
    try:
        return cal.Calibration(*axes), None
    except ValueError as error:
        return None, str(error)


def using_defaults():
    return all(ss[name].strip() == value for name, value in cal.DEFAULT_VALUES.items())


# ------------------------------------------------------------------ page sections


def sidebar():
    with st.sidebar:
        st.subheader("1 · Image")
        upload = st.file_uploader(
            "Graph image", type=["png", "jpg", "jpeg", "gif", "tif", "tiff"],
            help="Colour or greyscale. Big photos are shrunk to 2400 px to stay fast.",
        )
        if upload is not None and upload.file_id != ss.upload_id:
            ss.upload_id = upload.file_id
            set_image(load_upload(upload.getvalue()), f"Loaded {upload.name}.")
        st.button("Try a sample graph", on_click=load_sample, width="stretch")
        if ss.image is None:
            return

        st.subheader("2 · Straighten")
        st.button("Auto-straighten", on_click=auto_straighten, width="stretch",
                  help="Finds tilts up to 45°, even on unevenly lit photos.")
        left, right = st.columns([3, 2], vertical_alignment="bottom")
        left.number_input("Rotate by (°)", -45.0, 45.0, 0.0, 0.5, key="manual_angle", persist_state="page")
        right.button("Rotate", on_click=manual_rotate, width="stretch")
        st.caption("Photo taken at an angle? Choose the Perspective click mode and click the "
                   "four corners of any rectangle (e.g. the plot frame).")
        st.button("Undo all fixes", on_click=undo_fixes, width="stretch")

        st.subheader("3 · Axes")
        left, right = st.columns(2)
        left.text_input("X axis name", key="x_name", persist_state="page")
        right.text_input("Y axis name", key="y_name", persist_state="page")
        left.selectbox("X scale", list(cal.SCALES), key="x_scale", persist_state="page")
        right.selectbox("Y scale", list(cal.SCALES), key="y_scale", persist_state="page")
        for column, names in zip((left, right), (("X1", "X2"), ("Y1", "Y2"))):
            for name in names:
                column.text_input(f"{name} value", key=name, persist_state="page")
        status = "  ".join(f"{n} {'✓' if ss.cal_px[n] else '–'}" for n in CAL_NAMES)
        st.caption(f"Clicked: {status}")
        st.button("Auto-detect axes and ticks", on_click=auto_detect_axes, width="stretch")
        st.button("Clear calibration", on_click=clear_calibration, width="stretch")


def metrics_row(calibration):
    placed = sum(p is not None for p in ss.cal_px.values())
    cards = [
        ("Datasets", len(ss.datasets)),
        ("Points", sum(len(d.points) for d in ss.datasets)),
        ("Calibration", "Ready" if calibration else f"{placed} of 4"),
        ("Zoom", f"{ss.zoom:g}×"),
    ]
    for column, (label, value) in zip(st.columns(len(cards)), cards):
        column.metric(label, value, border=True)


def canvas():
    """Draw the (zoomed) image with every mark on it and listen for clicks."""
    image = ss.image
    box = it.crop_box(image.size, ss.zoom, ss.centre or (image.width / 2, image.height / 2))
    view = zoomed_view(ss.image_id, box, VIEW_WIDTH, image).copy()
    scale = view.width / (box[2] - box[0])
    it.draw_overlay(view, box, scale, ss.datasets, ss.active, ss.cal_px, ss.corners)
    ss.view = {"box": box, "scale": scale, "width": view.width}
    streamlit_image_coordinates(
        view, key="canvas", width="stretch", on_click=handle_click,
        image_format="JPEG", jpeg_quality=90, cursor="crosshair",
    )


def live_table(calibration):
    """Editable table of the active dataset; edits move the marks on the image."""
    dataset = active_dataset()
    if calibration is None:
        st.caption(f"{len(dataset.points)} points clicked. Finish calibrating to see their values.")
        return
    x, y = cal.dataset_values(dataset, calibration, ss.rounding)
    dates = [ss[f"{a}_scale"] == cal.DATE for a in ("x", "y")]
    columns = [cal.format_values(vals, cal.DATE) if is_date else vals for vals, is_date in zip((x, y), dates)]
    frame = pd.DataFrame({"x": columns[0], "y": columns[1]})
    config = {
        key: (st.column_config.TextColumn if is_date else st.column_config.NumberColumn)(label)
        for key, label, is_date in zip(("x", "y"), (ss.x_name, ss.y_name), dates)
    }
    edited = st.data_editor(frame, key=f"table-{ss.version}-{ss.active}", num_rows="dynamic",
                            column_config=config, width="stretch")
    if edited.equals(frame):
        return
    old = frame.reindex(edited.index)  # rows the user added come back as blanks
    changed = (edited != old).any(axis=1)
    if edited[changed].isna().any(axis=None):
        st.caption("Fill in both values of the new row to place it.")
        return
    points = []
    for (index, row), moved in zip(edited.iterrows(), changed):
        if not moved:
            points.append(dataset.points[index])  # untouched row: keep exact pixel
            continue
        try:
            xv = cal.parse_value(row["x"], ss.x_scale)
            yv = cal.parse_value(row["y"], ss.y_scale)
            pixel = calibration.to_pixels([xv], [yv])[0]
        except ValueError:
            st.error(f"Row {index}: could not read '{row['x']}', '{row['y']}'.")
            return
        if not np.all(np.isfinite(pixel)):
            st.error(f"Row {index}: that value does not fit this axis scale.")
            return
        points.append(tuple(map(float, pixel)))
    dataset.points = points
    ss.version += 1
    st.rerun()


def dataset_panel():
    with st.container(border=True):
        st.markdown("**Datasets**")
        st.selectbox("Active dataset", range(len(ss.datasets)), key="active", persist_state="page",
                     format_func=lambda i: ss.datasets[i].name)
        st.caption(f"{len(active_dataset().points)} points in this dataset")
        left, right = st.columns([3, 2], vertical_alignment="bottom")
        left.text_input("New dataset name", key="new_name", persist_state="page",
                        placeholder=f"Dataset {len(ss.datasets) + 1}")
        right.button("Add", on_click=add_dataset, width="stretch", type="primary")
        left, right = st.columns(2)
        left.button("Undo point", on_click=undo_point, width="stretch", icon=":material/undo:")
        right.button("Delete set", on_click=delete_dataset, width="stretch", icon=":material/delete:")
    with st.container(border=True):
        st.markdown("**Clicking**")
        st.toggle("Snap to marker centres", key="snap", persist_state="page")
        st.toggle("Round to pixel precision", key="rounding", persist_state="page")
        st.slider("Trace colour tolerance", 10, 150, key="trace_tol", persist_state="page")
        st.slider("Points per trace", 5, 200, key="trace_n", persist_state="page")


def export_panel(calibration, problem):
    with st.container(border=True):
        st.markdown("**Export**")
        if calibration is None:
            st.caption(problem)
            return
        if using_defaults():
            st.warning("Calibration values are still the defaults (0, 1, 0, 1). Type the real tick values.")
        # The file is built only when clicked, on another thread with no session
        # state, so hand it plain values now.
        datasets, rounding = list(ss.datasets), ss.rounding
        st.download_button(
            "Download CSV", lambda: cal.export_csv(datasets, calibration, rounding),
            file_name="digitized_data.csv", mime="text/csv", type="primary",
            width="stretch", icon=":material/download:", on_click="ignore",
        )


def digitizer_tab():
    show_messages()
    if ss.image is None:
        st.info("Upload a graph in the sidebar, try the sample graph, or make one in the CSV tab.")
        return
    calibration, problem = current_calibration()
    metrics_row(calibration)
    main, side = st.columns([3, 1.15], gap="medium")
    with main:
        with st.container(border=True):
            left, right = st.columns([3, 2], vertical_alignment="bottom")
            left.segmented_control("Click to", MODES, key="mode", on_change=mode_changed,
                                   persist_state="page")
            right.slider("Zoom", 1.0, 8.0, step=0.5, key="zoom", persist_state="page")
            if ss.mode == "Calibrate":
                ss.cal_pick = ss.cal_target  # the widget only mirrors the stored target
                st.pills("Next calibration point", CAL_NAMES, key="cal_pick", on_change=pick_target)
            elif ss.mode == "Perspective":
                st.caption(f"Corners clicked: {len(ss.corners)} of 4")
            elif ss.mode == "Zoom centre":
                st.caption("Click where you want the zoom centred.")
            canvas()
        with st.container(border=True):
            st.markdown(f"**Live table · {active_dataset().name}**")
            live_table(calibration)
    with side:
        dataset_panel()
        export_panel(calibration, problem)


def csv_tab():
    data = st.file_uploader("Upload a CSV", type=["csv"], key="csv_file")
    if data is None:
        st.info("Upload any CSV with numeric columns, or a CSV exported from the digitizer.")
        return
    try:
        raw, table = read_csv(data.getvalue())
    except (ValueError, pd.errors.ParserError) as error:  # EmptyDataError is a ValueError
        st.error(f"Could not read that CSV: {error}")
        return
    exported = cal.read_digitizer_csv(raw)
    left, right = st.columns([1, 2], gap="medium")
    with left, st.container(border=True):
        if exported:
            st.success(f"Digitizer export with {len(exported)} datasets.")
            series = tuple((name, tuple(x), tuple(y)) for name, _, _, x, y in exported)
            x_default, y_default = exported[0][1], exported[0][2]
        else:
            numeric = table.select_dtypes("number").columns.tolist()
            if len(numeric) < 2:
                st.error("The CSV needs at least two numeric columns.")
                return
            x_col = st.selectbox("X column", numeric)
            y_cols = st.multiselect("Y columns", [c for c in numeric if c != x_col],
                                    default=[c for c in numeric if c != x_col][:1])
            if not y_cols:
                return
            clean = table[[x_col, *y_cols]].dropna()
            series = tuple((c, tuple(clean[x_col]), tuple(clean[c])) for c in y_cols)
            x_default, y_default = x_col, y_cols[0] if len(y_cols) == 1 else "Value"
        x_label = st.text_input("X label", x_default)
        y_label = st.text_input("Y label", y_default)
        style = st.radio("Style", ["Lines and markers", "Lines", "Markers"], horizontal=True)
        x_log, y_log = st.toggle("Log x axis"), st.toggle("Log y axis")
    png, calibration_points = make_graph(series, x_label, y_label, x_log, y_log, style)
    with right, st.container(border=True):
        st.image(png, width="stretch")
        a, b = st.columns(2)
        a.download_button("Download PNG", png, "graph.png", "image/png", width="stretch", on_click="ignore")
        b.button("Send to digitizer", type="primary", width="stretch", on_click=send_to_digitizer,
                 args=(png, calibration_points, x_label, y_label, x_log, y_log))


HELP = """
1. **Load a graph** in the sidebar (png, jpg, gif or tiff), or try the sample graph.
2. **Straighten** a tilted scan with Auto-straighten, or fix a photo taken at an angle with the
   Perspective click mode (click the four corners of the plot frame).
3. **Calibrate**: choose the Calibrate click mode and click X1, X2 (two ticks on the x axis) and
   Y1, Y2 (two ticks on the y axis). Type their values in the sidebar and pick each axis scale.
   Auto-detect can place the four points for you on clean graphs.
4. **Digitize**: pick or add a dataset, then click points (they snap to marker centres), or use
   Auto-trace and click once on a coloured curve.
5. **Check** the live table: edit a value and the mark moves on the image. Zoom in for accuracy.
6. **Export** the CSV: row 1 has dataset names, row 2 the axis names, then x, y pairs.

The CSV to graph tab turns a CSV into a graph, and can send it here already calibrated, which is a
quick way to check the digitizer's accuracy.
"""


init_state()
sidebar()
st.title("Plot Digitizer")
st.caption("Turn any graph into data you can use")
# on_change="rerun" makes only the open tab's code run, and lets code switch tabs.
TAB_NAMES = ["Digitizer", "CSV to graph", "How to use"]
digitize, from_csv, how_to = st.tabs(TAB_NAMES, key="tab", on_change="rerun")
for tab, build in ((digitize, digitizer_tab), (from_csv, csv_tab), (how_to, lambda: st.markdown(HELP))):
    if tab.open is not False:  # None means an older Streamlit: just build every tab
        with tab:
            build()
