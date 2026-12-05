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
# Tool rail: name -> (icon, what a click on the graph does)
TOOLS = {
    "Add point": (":material/add_circle:", "Click a point on the graph to add it to"),
    "Calibrate": (":material/my_location:", "Click the axis tick for"),
    "Fix angle": (":material/crop_rotate:", "Click the four corners of any rectangle (e.g. the plot frame)."),
    "Move view": (":material/pan_tool:",
                  "Drag the graph to move around when zoomed in, or click a spot to zoom in on it."),
}
ss = st.session_state


# ------------------------------------------------------------------ state


def init_state():
    defaults = {
        "image": None, "original": None, "pixels": None, "image_id": "", "csv": None,
        "datasets": [cal.Dataset("Dataset 1", graphing.colour(0))], "active": 0,
        "cal_px": dict.fromkeys(CAL_NAMES), "cal_target": "X1", "corners": [], "ticks": None,
        "mode": "Add point", "history": [], "zoom": 1.0, "centre": None, "view": None, "version": 0,
        "messages": [],
        "x_name": "x", "y_name": "y", "x_scale": "Linear", "y_scale": "Linear",
        "rounding": True, "new_name": "",
        "show_grid": True, "grid_x": None, "grid_y": None, "cal_locked": False,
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


def remember():
    """Save the datasets before a change so Undo can bring them back (last 30 changes)."""
    copy = [cal.Dataset(d.name, d.colour, list(d.points)) for d in ss.datasets]
    ss.history = [*ss.history[-29:], (copy, ss.active)]


def undo():
    if ss.history:
        ss.datasets, ss.active = ss.history.pop()
        ss.version += 1


def replace_image(image, note=None):
    """Use a new working image. Pixel positions no longer match, so clear them."""
    had_points = any(d.points for d in ss.datasets) or any(ss.cal_px.values())
    image.thumbnail((it.MAX_SIDE, it.MAX_SIDE))  # repeated rotations must not keep growing it
    ss.image, ss.pixels = image, np.asarray(image)
    ss.image_id = uuid.uuid4().hex  # unique across sessions (the view cache is shared)
    ss.cal_px = dict.fromkeys(CAL_NAMES)
    ss.cal_target, ss.corners, ss.ticks = "X1", [], None
    ss.cal_locked = False
    ss.zoom, ss.centre = 1.0, None
    for dataset in ss.datasets:
        dataset.points = []
    ss.history = []  # old pixel positions mean nothing on the new image
    ss.version += 1
    if note:
        say("success", note + (" Points and calibration were cleared." if had_points else ""))


def set_image(image, note):
    ss.original = image
    replace_image(image, note)
    ss.mode = "Calibrate"  # the first thing to do with a new graph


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


def handle_click():
    """Runs when the image is clicked: convert screen position to image pixels."""
    click, view = ss.get("canvas"), ss.view
    if not click or view is None:
        return
    k = view["width"] / click.get("width", view["width"]) / view["scale"]  # screen px -> image px
    if "x1" in click:  # Move view reports a drag: where the mouse went down and came up
        drag = (click["x2"] - click["x1"], click["y2"] - click["y1"])
        if abs(drag[0]) + abs(drag[1]) > 4:
            pan(-drag[0] * k, -drag[1] * k)
            return
        click = {"x": click["x1"], "y": click["y1"]}  # a plain click: zoom in on that spot
    x, y = view["box"][0] + click["x"] * k, view["box"][1] + click["y"] * k
    mode = ss.mode
    dataset = active_dataset()
    if mode == "Add point":
        remember()
        dataset.points.append((float(x), float(y)))
        ss.version += 1
    elif mode == "Calibrate":
        if ss.cal_locked:
            return
        name = ss.cal_target or "X1"
        ss.cal_px[name] = tuple(map(float, it.snap_to_tick((x, y), ss.ticks, name[0])))
        missing = [n for n in CAL_NAMES if ss.cal_px[n] is None]
        ss.cal_target = missing[0] if missing else CAL_NAMES[(CAL_NAMES.index(name) + 1) % 4]
    elif mode == "Fix angle":
        if ss.cal_locked:
            return
        ss.corners.append((x, y))
        if len(ss.corners) == 4:
            try:
                replace_image(it.fix_perspective(ss.image, ss.corners), "Angle fixed.")
            except ValueError as error:
                ss.corners = []
                say("warning", str(error))
    else:  # Move view
        ss.centre = (x, y)
        ss.zoom = max(ss.zoom, 2.0)


def pan(dx, dy):
    """Move the zoomed view by (dx, dy) image pixels, keeping it inside the image."""
    left, top, right, bottom = ss.view["box"]
    centre = ((left + right) / 2 + dx, (top + bottom) / 2 + dy)
    box = it.crop_box(ss.image.size, ss.zoom, centre)
    ss.centre = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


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


def load_uploaded_image(key):
    upload = ss[key]
    if upload is not None:
        set_image(load_upload(upload.getvalue()), f"Loaded {upload.name}.")


def keep_csv():
    """Remember the CSV so it is still there when its section is closed."""
    upload = ss.csv_file
    if upload is not None:
        ss.csv = (upload.name, upload.getvalue())


def set_mode(mode):
    if ss.mode == "Calibrate" and mode == "Add point" and calibration_ready():
        lock_calibration()  # moving on to adding points locks a finished calibration
    ss.mode = mode
    ss.corners = []  # half-finished perspective corners would surprise the user later


def calibration_ready():
    calibration, _ = current_calibration()
    return calibration is not None and not default_axes() and abs(calibration.axis_angle - 90) <= 15


def lock_calibration():
    ss.cal_locked = True
    if ss.mode in ("Calibrate", "Fix angle"):
        ss.mode = "Add point"
    say("success", "Calibration locked. Press Edit calibration under Axes to change it.")


def unlock_calibration():
    ss.cal_locked = False
    ss.mode = "Calibrate"


def clear_all_points():
    remember()
    for dataset in ss.datasets:
        dataset.points = []
    ss.version += 1
    say("success", "Every point was deleted.")


def add_dataset():
    names = [d.name for d in ss.datasets]
    name = ss.new_name.strip() or f"Dataset {len(names) + 1}"
    if name in names:
        say("warning", f"There is already a dataset called '{name}'.")
        return
    remember()
    ss.datasets.append(cal.Dataset(name, graphing.colour(len(names))))
    ss.active, ss.new_name = len(ss.datasets) - 1, ""
    ss.version += 1


def delete_dataset():
    remember()
    if len(ss.datasets) == 1:
        active_dataset().points = []
    else:
        ss.datasets.pop(ss.active)
        ss.active = min(ss.active, len(ss.datasets) - 1)
    ss.version += 1


def send_to_digitizer(png, calibration_points, x_label, y_label, x_log, y_log):
    set_image(it.load_image(png), "Graph loaded and already calibrated: start adding points.")
    for name, (pixel, value) in calibration_points.items():
        ss.cal_px[name], ss[name] = pixel, f"{value:.15g}"
    ss.x_name, ss.y_name = x_label, y_label
    ss.x_scale, ss.y_scale = ("Log" if x_log else "Linear"), ("Log" if y_log else "Linear")
    ss.mode = "Add point"
    ss.cal_locked = True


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


def default_axes():
    """Axes whose two values are still exactly the starting 0 and 1."""
    return [axis for axis in ("X", "Y")
            if all(ss[f"{axis}{i}"].strip() == cal.DEFAULT_VALUES[f"{axis}{i}"] for i in (1, 2))]


# ------------------------------------------------------------------ page: a workbench
#
# Header (undo / open / export) on top, then three columns: the tool rail,
# the graph with its table drawer, and a settings panel of collapsible sections.


def header(calibration, problem):
    title, actions = st.columns([3, 2], vertical_alignment="center")
    title.markdown("### :primary[Plot Digitizer]")
    name = f"{ss.image.width} × {ss.image.height} px" if ss.image is not None else "no graph open yet"
    title.caption(f"Turn any graph into data you can use · {name}")
    undo_col, open_col, export_col = actions.columns(3)
    undo_col.button("Undo", icon=":material/undo:", on_click=undo, width="stretch", disabled=not ss.history,
                    help="Undoes the last change to your points or datasets.")
    with open_col.popover("Open", icon=":material/folder_open:", width="stretch"):
        open_controls("header")
    if calibration is None:
        export_col.button("Export CSV", icon=":material/download:", disabled=True, width="stretch",
                          help=problem)
    else:
        # The file is built only when clicked, on another thread with no session
        # state, so hand it plain values now.
        datasets, rounding = list(ss.datasets), ss.rounding
        export_col.download_button(
            "Export CSV", lambda: cal.export_csv(datasets, calibration, rounding),
            file_name="digitized_data.csv", mime="text/csv", type="primary",
            width="stretch", icon=":material/download:", on_click="ignore",
        )


def open_controls(place):
    """Uploader + sample button. `place` keeps the widget keys unique (header and welcome card)."""
    # Loading happens in the callback, before the page is drawn, so the new
    # image shows straight away.
    key = f"graph_file-{place}"
    st.file_uploader(
        "Graph image (png, jpg, gif, tiff)", type=["png", "jpg", "jpeg", "gif", "tif", "tiff"],
        key=key, on_change=load_uploaded_image, args=(key,),
        help="Colour or greyscale. Big photos are shrunk to 2400 px to stay fast.",
    )
    st.button("Use the sample graph", icon=":material/science:", on_click=load_sample, width="stretch",
              key=f"sample-{place}")


def tool_rail():
    locked_tools = ("Calibrate", "Fix angle") if ss.cal_locked else ()
    for name, (icon, _) in TOOLS.items():
        st.button(name, icon=icon, key=f"tool-{name}", width="stretch", on_click=set_mode, args=(name,),
                  type="primary" if ss.mode == name else "secondary",
                  disabled=ss.image is None or name in locked_tools,
                  help="Locked: press Edit calibration under Axes." if name in locked_tools else None)


def tool_hint():
    """One line saying exactly what the next click on the graph will do."""
    hint = TOOLS[ss.mode][1]
    if ss.mode == "Add point":
        dataset = active_dataset()
        st.markdown(f"**{ss.mode}** · {hint} {graphing.dot(dataset.colour)} **{dataset.name}**")
    elif ss.mode == "Calibrate":
        st.markdown(f"**Calibrate** · {hint} **{ss.cal_target}**, then type its value under Axes.")
        ss.cal_pick = ss.cal_target  # the widget only mirrors the stored target
        st.pills("Next calibration point", CAL_NAMES, key="cal_pick", on_change=pick_target,
                 label_visibility="collapsed")
    elif ss.mode == "Fix angle":
        st.markdown(f"**Fix angle** · {hint} Corners clicked: {len(ss.corners)} of 4")
    else:
        st.markdown(f"**Move view** · {hint}")


def graph_card(calibration):
    """The graph with every mark on it; a click does whatever the chosen tool does."""
    with st.container(border=True):
        if ss.image is None:
            st.markdown("#### Open a graph to start")
            st.caption("A scan, a screenshot or a phone photo of a plot. You can also make one "
                       "from a CSV in the panel on the right.")
            open_controls("welcome")
            return
        hint, zoom = st.columns([3, 1], vertical_alignment="center")
        with hint:
            tool_hint()
        zoom.slider("Zoom", 1.0, 8.0, step=0.5, key="zoom")
        image = ss.image
        box = it.crop_box(image.size, ss.zoom, ss.centre or (image.width / 2, image.height / 2))
        view = zoomed_view(ss.image_id, box, VIEW_WIDTH, image).copy()
        scale = view.width / (box[2] - box[0])
        grid = []
        if calibration is not None and ss.show_grid and not default_axes():
            grid = calibration.grid(image.size, ss.grid_x or None, ss.grid_y or None)
        it.draw_overlay(view, box, scale, ss.datasets, ss.active, ss.cal_px, ss.corners, grid)
        ss.view = {"box": box, "scale": scale, "width": view.width}
        moving = ss.mode == "Move view"
        streamlit_image_coordinates(
            view, key="canvas", width="stretch", on_click=handle_click, click_and_drag=moving,
            image_format="JPEG", jpeg_quality=90, cursor="grab" if moving else "crosshair",
        )


def table_drawer(calibration):
    """One editable table per dataset (a tab each); edits move the marks on the image."""
    if ss.image is None:
        return
    with st.container(border=True):
        st.markdown("**Table**")
        if calibration is None:
            counts = ", ".join(f"{d.name}: {len(d.points)}" for d in ss.datasets)
            st.caption(f"Points clicked ({counts}). Calibrate the axes to see their values.")
            return
        st.caption("Edit a value and the point moves on the graph. Add or delete rows too.")
        labels = [f"{graphing.dot(d.colour)} {d.name}" for d in ss.datasets]
        for i, (tab, dataset) in enumerate(zip(st.tabs(labels, default=labels[ss.active]), ss.datasets)):
            with tab:
                dataset_table(i, dataset, calibration)


def dataset_table(i, dataset, calibration):
    x, y = cal.dataset_values(dataset, calibration, ss.rounding)
    dates = [ss[f"{a}_scale"] == cal.DATE for a in ("x", "y")]
    columns = [cal.format_values(v, cal.DATE) if is_date else v for v, is_date in zip((x, y), dates)]
    frame = pd.DataFrame({"x": columns[0], "y": columns[1]})
    config = {
        key: (st.column_config.TextColumn if is_date else st.column_config.NumberColumn)(label)
        for key, label, is_date in zip(("x", "y"), (ss.x_name, ss.y_name), dates)
    }
    edited = st.data_editor(frame, key=f"table-{ss.version}-{i}", num_rows="dynamic",
                            column_config=config, width="stretch", height=250)
    if not edited.equals(frame):
        apply_table_edits(dataset, calibration, frame, edited)


def apply_table_edits(dataset, calibration, frame, edited):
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
    remember()
    dataset.points = points
    ss.version += 1
    st.rerun()


# ------------------------------------------------------------------ settings panel


def image_section():
    locked = ss.cal_locked  # changing the image would throw the calibration away
    with st.expander("Image", icon=":material/image:", key="panel-image"):
        if locked:
            st.caption("Image fixes are off while the calibration is locked.")
        st.button("Auto-straighten", icon=":material/straighten:", on_click=auto_straighten, width="stretch",
                  help="Finds tilts up to 45°, even on unevenly lit photos.", disabled=locked)
        left, right = st.columns([3, 2], vertical_alignment="bottom")
        left.number_input("Rotate by (°)", -45.0, 45.0, 0.0, 0.5, key="manual_angle", disabled=locked)
        right.button("Rotate", on_click=manual_rotate, width="stretch", disabled=locked)
        if not locked:
            st.caption("Photo taken at an angle? Use the Fix angle tool.")
        st.button("Undo all image fixes", on_click=undo_fixes, width="stretch", disabled=locked)


def axes_section(calibration):
    placed = sum(p is not None for p in ss.cal_px.values())
    status = "locked 🔒" if ss.cal_locked else "calibrated ✓" if calibration else f"{placed} of 4 points"
    locked = ss.cal_locked
    with st.expander(f"Axes · {status}", icon=":material/square_foot:", key="panel-axes", expanded=True):
        if locked:
            st.button("Edit calibration", icon=":material/lock_open:", on_click=unlock_calibration,
                      width="stretch")
        elif calibration_ready():
            st.button("Lock calibration", icon=":material/lock:", on_click=lock_calibration, width="stretch",
                      type="primary", help="Stops the calibration being changed by accident.")
        left, right = st.columns(2)
        for column, axis in zip((left, right), ("x", "y")):
            column.text_input(f"{axis.upper()} axis name", key=f"{axis}_name")  # names don't move points
            column.selectbox(f"{axis.upper()} scale", list(cal.SCALES), key=f"{axis}_scale", disabled=locked)
            for name in (f"{axis.upper()}1", f"{axis.upper()}2"):
                mark = "✓" if ss.cal_px[name] else "·"
                column.text_input(f"{name} value {mark}", key=name, disabled=locked)
        if not locked:
            st.caption("✓ = clicked on the graph. Use the Calibrate tool to click them.")
        st.toggle("Show estimated grid", key="show_grid",
                  help="Grid lines from your calibration. If they sit on the graph's own grid, it's right.")
        left, right = st.columns(2)
        left.number_input("X grid every", min_value=0.0, key="grid_x", placeholder="auto", format="%g",
                          help="e.g. 10 or 20. Leave empty (or 0) for automatic.")
        right.number_input("Y grid every", min_value=0.0, key="grid_y", placeholder="auto", format="%g")
        if not locked:
            st.button("Find the axes for me", icon=":material/auto_fix_high:", on_click=auto_detect_axes,
                      width="stretch")
            st.button("Clear calibration", on_click=clear_calibration, width="stretch")


def datasets_section():
    with st.expander(f"Datasets · {len(ss.datasets)}", icon=":material/scatter_plot:", key="panel-sets",
                     expanded=True):
        for dataset in ss.datasets:
            st.markdown(f"{graphing.dot(dataset.colour)} **{dataset.name}** · {len(dataset.points)} pts")
        st.selectbox("Clicks go into", range(len(ss.datasets)), key="active",
                     format_func=lambda i: f"{graphing.dot(ss.datasets[i].colour)} {ss.datasets[i].name}")
        left, right = st.columns([3, 2], vertical_alignment="bottom")
        left.text_input("New dataset", key="new_name",
                        placeholder=f"Dataset {len(ss.datasets) + 1}")
        right.button("Add", on_click=add_dataset, width="stretch", type="primary")
        left, right = st.columns(2)
        left.button("Delete set", icon=":material/delete:", on_click=delete_dataset, width="stretch")
        right.button("Clear all", icon=":material/layers_clear:", on_click=clear_all_points, width="stretch")
        st.toggle("Round values to pixel precision", key="rounding",
                  help="Rounds each value to what one pixel on the graph can really tell apart.")


def csv_section():
    """Turn a CSV into a graph and open it here, already calibrated."""
    with st.expander("Graph from CSV", icon=":material/table_chart:", key="panel-csv"):
        st.file_uploader("CSV file", type=["csv"], key="csv_file", on_change=keep_csv)
        if ss.csv is None:
            st.caption("Any CSV with numeric columns, or one exported from here.")
            return
        name, data = ss.csv
        st.caption(f"Using {name}")
        try:
            raw, table = read_csv(data)
        except (ValueError, pd.errors.ParserError) as error:  # EmptyDataError is a ValueError
            st.error(f"Could not read that CSV: {error}")
            return
        exported = cal.read_digitizer_csv(raw)
        if exported:
            series = tuple((name, tuple(x), tuple(y)) for name, _, _, x, y in exported)
            x_default, y_default = exported[0][1], exported[0][2]
        else:
            numeric = table.select_dtypes("number").columns.tolist()
            if len(numeric) < 2:
                st.error("The CSV needs at least two numeric columns.")
                return
            x_col = st.selectbox("X column", numeric, key="csv_x", persist_state="page")
            others = [c for c in numeric if c != x_col]
            y_cols = st.multiselect("Y columns", others, default=others[:1], key=f"csv_y-{x_col}",
                                    persist_state="page")  # keeps the choice while the panel is closed
            if not y_cols:
                return
            clean = table[[x_col, *y_cols]].dropna()
            series = tuple((c, tuple(clean[x_col]), tuple(clean[c])) for c in y_cols)
            x_default, y_default = x_col, y_cols[0] if len(y_cols) == 1 else "Value"
        x_label = st.text_input("X label", x_default)
        y_label = st.text_input("Y label", y_default)
        style = st.selectbox("Style", ["Lines and markers", "Lines", "Markers"])
        x_log, y_log = st.toggle("Log x axis"), st.toggle("Log y axis")
        png, calibration_points = make_graph(series, x_label, y_label, x_log, y_log, style)
        st.image(png, width="stretch")
        st.button("Open this graph here", type="primary", width="stretch", icon=":material/input:",
                  on_click=send_to_digitizer,
                  args=(png, calibration_points, x_label, y_label, x_log, y_log))
        st.download_button("Save graph.png", png, "graph.png", "image/png", width="stretch",
                           on_click="ignore")


def status_box(calibration, problem):
    points = sum(len(d.points) for d in ss.datasets)
    if ss.image is None:
        st.info("Step 1: open a graph.")
    elif calibration is None:
        st.info(f"Step 2: with the Calibrate tool click X1, X2, Y1 and Y2, then type their values. {problem}")
    elif default_axes():
        names = " and ".join(f"{a}1/{a}2" for a in default_axes())
        st.warning(f"{names} still have the starting values 0 and 1. Type the values of the ticks you "
                   "clicked (if they really are 0 and 1, type 0.0 and 1.0). The grid appears after that.")
    elif abs(calibration.axis_angle - 90) > 15:
        fix = " Press Edit calibration under Axes to fix it." if ss.cal_locked else ""
        st.warning(f"The X1–X2 line and the Y1–Y2 line are {calibration.axis_angle:.0f}° apart, not about "
                   "90°. Check that X1 and X2 are ticks on the x axis and Y1 and Y2 are ticks on the y axis."
                   f"{fix}")
    elif not ss.cal_locked:
        st.info("Calibration looks done. Press Lock calibration under Axes (or just pick Add point).")
    elif points == 0:
        st.info("Step 3: pick Add point and click the points on the graph.")
    else:
        st.success(f"Ready to export: {len(ss.datasets)} datasets, {points} points.")


def settings_panel(calibration, problem):
    status_box(calibration, problem)
    if ss.image is not None:
        image_section()
        axes_section(calibration)
        datasets_section()
    csv_section()
    with st.expander("Help", icon=":material/help:", key="panel-help"):
        st.markdown(HELP)


HELP = """
1. **Open** a graph (png, jpg, gif or tiff) from the header, or use the sample.
2. **Straighten** a tilted scan in Image, or use the **Fix angle** tool on a photo taken at an angle.
3. **Calibrate**: with the Calibrate tool click X1, X2 (two x ticks) and Y1, Y2 (two y ticks),
   then type their values in Axes. "Find the axes for me" works on clean graphs. Then press
   **Lock calibration** (or pick Add point): it stays fixed until you press **Edit calibration**.
4. **Add point** puts a point exactly where you click, into the dataset chosen in Datasets;
5. **Table**: edit a value and the point moves. Zoom in and drag with **Move view** for accuracy.
6. **Export CSV**: row 1 dataset names, row 2 axis names, then x, y pairs.
"""


def main():
    init_state()
    calibration, problem = current_calibration()
    header(calibration, problem)
    show_messages()
    rail, centre, panel = st.columns([0.62, 4, 1.65], gap="medium")
    with rail:
        tool_rail()
    with centre:
        graph_card(calibration)
        table_drawer(calibration)
    with panel:
        settings_panel(calibration, problem)


main()
