"""Image loading, clean-up and detection tools for the Plot Digitizer.

Everything here works on PIL images or NumPy arrays and knows nothing about
Streamlit, so it can be tested on its own.
"""
import io

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scipy import ndimage

MAX_SIDE = 2400  # big phone photos are shrunk to this to keep clicks fast


class DetectionError(ValueError):
    """Raised when automatic detection is not confident enough to give an answer."""


# ---------------------------------------------------------------- loading


def load_image(data):
    """Bytes of a png/jpg/gif/tiff (colour or greyscale) -> RGB PIL image."""
    image = Image.open(io.BytesIO(data))
    image.seek(0)  # first frame of an animated gif or multi-page tiff
    image = ImageOps.exif_transpose(image)
    if image.mode in ("I", "I;16", "I;16B", "I;16L", "F"):
        # 16-bit / float greyscale: stretch to 0-255 before converting.
        values = np.asarray(image, dtype=float)
        low, high = np.percentile(values, [0.5, 99.5])
        values = np.clip((values - low) / max(high - low, 1e-9), 0, 1) * 255
        image = Image.fromarray(values.astype(np.uint8))
    if image.mode != "RGB":
        rgba = image.convert("RGBA")
        image = Image.new("RGB", rgba.size, "white")
        image.paste(rgba, mask=rgba.getchannel("A"))
    image.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
    return image


def grey(image, max_side=None):
    """Greyscale float array (0-255), optionally shrunk. Returns (array, scale)."""
    small = image.convert("L")
    scale = 1.0
    if max_side and max(small.size) > max_side:
        scale = max_side / max(small.size)
        small = small.resize((round(small.width * scale), round(small.height * scale)))
    return np.asarray(small, dtype=float), scale


# ---------------------------------------------------------------- straighten / perspective


def detect_skew(image):
    """Angle (degrees, -45 to 45) to pass to rotate() so the plot lines run square.

    The ink is separated from the paper with a local-average filter, which
    removes uneven lighting. The ink is then turned through trial angles; the
    angle where it stacks into the sharpest rows and columns wins.
    """
    g, _ = grey(image, max_side=400)
    ink = np.clip(ndimage.uniform_filter(g, 21) - g, 0, None)
    if ink.max() < 10:
        return 0.0
    side = int(np.ceil(np.hypot(*ink.shape)))
    padded = np.zeros((side, side), np.float32)
    top, left = (side - ink.shape[0]) // 2, (side - ink.shape[1]) // 2
    padded[top : top + ink.shape[0], left : left + ink.shape[1]] = ink
    canvas = Image.fromarray(padded, mode="F")

    def sharpness(angle):
        turned = np.asarray(canvas.rotate(angle, Image.Resampling.BILINEAR))
        return turned.sum(axis=1).var() + turned.sum(axis=0).var()

    coarse = np.arange(-45, 45.1, 1.0)
    best = coarse[np.argmax([sharpness(a) for a in coarse])]
    fine = np.arange(best - 1, best + 1.01, 0.1)
    best = fine[np.argmax([sharpness(a) for a in fine])]
    return float(np.clip(best, -45, 45))


def rotate(image, angle):
    """Rotate anticlockwise by `angle` degrees, growing the canvas with white."""
    return image.rotate(angle, Image.Resampling.BICUBIC, expand=True, fillcolor="white")


def order_corners(points):
    """Sort four clicked corners into top-left, top-right, bottom-right, bottom-left."""
    p = np.asarray(points, float)
    centre = p.mean(axis=0)
    p = p[np.argsort(np.arctan2(p[:, 1] - centre[1], p[:, 0] - centre[0]))]
    start = np.argmin(p.sum(axis=1))  # top-left has the smallest x + y
    return np.roll(p, -start, axis=0)


def homography(source, target):
    """8 coefficients of the projective map taking `source` points to `target` points."""
    rows, rhs = [], []
    for (x, y), (u, v) in zip(source, target):
        rows += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
        rhs += [u, v]
    return np.linalg.solve(np.array(rows, float), np.array(rhs, float))


def fix_perspective(image, corners, margin=0.15):
    """Warp so the clicked quadrilateral becomes a rectangle seen square-on.

    A margin around the rectangle is kept so tick labels stay visible.
    """
    tl, tr, br, bl = quad = order_corners(corners)
    edges = np.roll(quad, -1, axis=0) - quad
    turns = edges[:, 0] * np.roll(edges, -1, axis=0)[:, 1] - edges[:, 1] * np.roll(edges, -1, axis=0)[:, 0]
    convex = np.all(turns > 0) or np.all(turns < 0)
    if not convex or np.linalg.norm(edges, axis=1).min() < 10:
        raise ValueError("Those four corners do not make a clear rectangle; try again.")
    width = (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2
    height = (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2
    mx, my = margin * width, margin * height
    target = [(mx, my), (mx + width, my), (mx + width, my + height), (mx, my + height)]
    size = (round(width + 2 * mx), round(height + 2 * my))
    coefficients = homography(target, quad)  # PIL wants output -> input
    return image.transform(
        size, Image.Transform.PERSPECTIVE, tuple(coefficients),
        Image.Resampling.BICUBIC, fillcolor="white",
    )


# ---------------------------------------------------------------- axis and tick detection


def otsu_threshold(g):
    """Grey level that best splits the image into dark ink and light paper."""
    counts, edges = np.histogram(g, bins=256, range=(0, 256))
    p = counts / counts.sum()
    w0 = np.cumsum(p)
    mu = np.cumsum(p * edges[:-1])
    between = (mu[-1] * w0 - mu) ** 2 / np.maximum(w0 * (1 - w0), 1e-12)
    return edges[np.argmax(between)]


def longest_runs(mask):
    """For each row of a boolean array: (length, start column) of its longest True run."""
    lengths = np.zeros(mask.shape[0], int)
    starts = np.zeros(mask.shape[0], int)
    for i, row in enumerate(mask):
        edges = np.diff(np.concatenate(([0], row.astype(np.int8), [0])))
        run_starts, run_ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
        if len(run_starts):
            best = np.argmax(run_ends - run_starts)
            lengths[i], starts[i] = run_ends[best] - run_starts[best], run_starts[best]
    return lengths, starts


def find_line(lengths, minimum, from_end):
    """(first, last) index of a thick line: the last long run if from_end, else the first."""
    candidates = np.flatnonzero(lengths >= minimum)
    if len(candidates) == 0:
        return None
    first = last = candidates[-1] if from_end else candidates[0]
    while first > 0 and lengths[first - 1] >= minimum:
        first -= 1
    while last < len(lengths) - 1 and lengths[last + 1] >= minimum:
        last += 1
    return (first, last)


def tick_centres(band, span):
    """Centres of tick marks crossing a thin strip of pixels next to an axis."""
    hits = band.mean(axis=0) >= 0.66
    labels, n = ndimage.label(hits)
    if n == 0:
        return []
    sizes = ndimage.sum_labels(hits, labels, range(1, n + 1))
    centres = ndimage.center_of_mass(hits, labels, range(1, n + 1))
    return [c[0] + span[0] for c, size in zip(centres, sizes) if size <= 0.03 * band.shape[1] + 3]


def detect_axes(image):
    """Find the x and y axis lines and their tick marks.

    Returns a dict with the axis row/column and tick positions in full-size
    pixels plus suggested X1, X2, Y1, Y2 points. Raises DetectionError rather
    than guessing when the picture is not clean enough.
    """
    g, scale = grey(image, max_side=1200)
    dark = g < otsu_threshold(g)
    h, w = dark.shape
    if dark.mean() > 0.25 or g.std() < 15:
        raise DetectionError("The image is too dark, busy or low-contrast to find the axes safely.")
    row_len, row_start = longest_runs(dark)
    col_len, col_start = longest_runs(dark.T)
    x_rows = find_line(row_len, 0.4 * w, from_end=True)  # lowest long horizontal line
    y_cols = find_line(col_len, 0.4 * h, from_end=False)  # left-most long vertical line
    if x_rows is None or y_cols is None:
        raise DetectionError("No long, straight axis lines found. Try straightening the image first.")
    x_row, y_col = x_rows[1], y_cols[0]
    tol_x, tol_y = 0.03 * w + 3, 0.03 * h + 3
    y_axis_bottom = col_start[y_col] + col_len[y_col] - 1
    meets = abs(row_start[x_row] - y_col) < tol_x and abs(y_axis_bottom - x_row) < tol_y
    if not meets:
        raise DetectionError("The lines found do not meet at a corner, so they may not be axes.")

    tick = 3  # ticks are at least 3 px long; text labels sit further out
    x_span = (row_start[x_row], row_start[x_row] + row_len[x_row])
    y_span = (col_start[y_col], col_start[y_col] + col_len[y_col])
    # Prefer ticks outside the plot (below / left); fall back to inside ticks.
    x_ticks = tick_centres(dark[x_row + 1 : x_row + 1 + tick, slice(*x_span)], x_span)
    if len(x_ticks) < 2:
        x_ticks = tick_centres(dark[max(x_rows[0] - tick, 0) : x_rows[0], slice(*x_span)], x_span)
    y_ticks = tick_centres(dark[slice(*y_span), max(y_col - tick, 0) : y_col].T, y_span)
    if len(y_ticks) < 2:
        y_ticks = tick_centres(dark[slice(*y_span), y_cols[1] + 1 : y_cols[1] + 1 + tick].T, y_span)
    # Ticks sitting on the other axis (the corner) are not useful.
    x_ticks = [t for t in x_ticks if abs(t - sum(y_cols) / 2) > 2]
    y_ticks = [t for t in y_ticks if abs(t - sum(x_rows) / 2) > 2]
    if len(x_ticks) < 2 or len(y_ticks) < 2:
        raise DetectionError("Axes found, but not two clear tick marks on each. Click X1-Y2 yourself.")

    axis_row, axis_col = sum(x_rows) / 2 / scale, sum(y_cols) / 2 / scale
    x_ticks = [t / scale for t in x_ticks]
    y_ticks = [t / scale for t in y_ticks]
    return {
        "x_ticks": x_ticks,
        "y_ticks": y_ticks,
        "axis_row": axis_row,
        "axis_col": axis_col,
        "points": {
            "X1": (x_ticks[0], axis_row),
            "X2": (x_ticks[-1], axis_row),
            "Y1": (axis_col, y_ticks[-1]),  # bottom tick
            "Y2": (axis_col, y_ticks[0]),  # top tick
        },
    }


def snap_to_tick(point, ticks, axis, tolerance=12):
    """Move a calibration click onto the nearest detected tick (if one is close)."""
    if ticks is None:
        return point
    x, y = point
    if axis == "X":
        near = min(ticks["x_ticks"], key=lambda t: abs(t - x))
        if abs(near - x) <= tolerance and abs(y - ticks["axis_row"]) <= 3 * tolerance:
            return (near, ticks["axis_row"])
    else:
        near = min(ticks["y_ticks"], key=lambda t: abs(t - y))
        if abs(near - y) <= tolerance and abs(x - ticks["axis_col"]) <= 3 * tolerance:
            return (ticks["axis_col"], near)
    return point


# ---------------------------------------------------------------- tracing


def nearest_true(mask, x, y, radius):
    """(x, y) of the True pixel in `mask` closest to (x, y), or None if none nearby."""
    x0, y0 = max(int(x) - radius, 0), max(int(y) - radius, 0)
    ys, xs = np.nonzero(mask[y0 : int(y) + radius + 1, x0 : int(x) + radius + 1])
    if len(xs) == 0:
        return None
    i = np.argmin((xs + x0 - x) ** 2 + (ys + y0 - y) ** 2)
    return xs[i] + x0, ys[i] + y0


def trace_curve(pixels, x, y, tolerance=45, n_points=40):
    """Follow the coloured curve under a click and return evenly spaced points on it.

    Pixels close in colour to the clicked one are joined into connected
    pieces; the piece under the click is averaged column by column.
    """
    h, w, _ = pixels.shape
    xi, yi = int(np.clip(x, 1, w - 2)), int(np.clip(y, 1, h - 2))
    colour = pixels[yi - 1 : yi + 2, xi - 1 : xi + 2].reshape(-1, 3).mean(axis=0).round().astype(np.int32)
    difference = pixels.astype(np.int32) - colour  # int32 is much faster than floats here
    mask = (difference**2).sum(axis=2) < tolerance**2
    hit = nearest_true(mask, x, y, 6)
    if hit is None:
        raise DetectionError("No curve found under the click. Click right on the line.")
    labels, _ = ndimage.label(mask, structure=np.ones((3, 3)))
    ys, xs = np.nonzero(labels == labels[hit[1], hit[0]])
    columns = np.unique(xs)
    if len(columns) < 10:
        raise DetectionError("That piece of curve is too short to trace.")
    groups, index = xs + 1, columns + 1  # ndimage treats label 0 as background
    top = ndimage.minimum(ys, labels=groups, index=index)
    bottom = ndimage.maximum(ys, labels=groups, index=index)
    if np.median(bottom - top) > 0.1 * h:
        raise DetectionError(
            "That colour joins onto the axes or text. Pick a coloured curve, or lower the tolerance."
        )
    mean_y = ndimage.mean(ys, labels=groups, index=index)
    picks = np.unique(np.linspace(0, len(columns) - 1, n_points).round().astype(int))
    return [(float(columns[i]), float(mean_y[i])) for i in picks]


# ---------------------------------------------------------------- drawing


def crop_box(size, zoom, centre):
    """Box (left, top, right, bottom) of the zoomed view, kept inside the image."""
    w, h = size
    view_w, view_h = w / zoom, h / zoom
    left = float(np.clip(centre[0] - view_w / 2, 0, w - view_w))
    top = float(np.clip(centre[1] - view_h / 2, 0, h - view_h))
    return (left, top, left + view_w, top + view_h)


def label_spot(a, b, axis, size, inset=6):
    """Where a grid line crosses the bottom edge (x lines) or left edge (y lines) of the view.

    Returns None if it doesn't cross inside the view, so off-screen lines get no label.
    """
    w, h = size
    i, edge, other_size = (1, h - inset, w) if axis == "x" else (0, inset, h)
    if a[i] == b[i]:
        return None  # line runs along the edge
    k = (edge - a[i]) / (b[i] - a[i])
    other = a[1 - i] + k * (b[1 - i] - a[1 - i])
    if not 0 <= k <= 1 or not inset <= other <= other_size - inset:
        return None
    return (other, edge) if axis == "x" else (edge, other)


def draw_overlay(view, box, scale, datasets, active, cal_points, corners, grid=()):
    """Draw the grid, datasets, calibration points and perspective corners onto a view image."""
    draw = ImageDraw.Draw(view)
    font = ImageFont.load_default(size=15)

    def to_view(p):
        return ((p[0] - box[0]) * scale, (p[1] - box[1]) * scale)

    for start, end, label, axis in grid:
        a, b = to_view(start), to_view(end)
        draw.line((*a, *b), fill="#9fb8ec", width=1)
        spot = label_spot(a, b, axis, view.size)
        if spot is not None:
            draw.text(spot, label, fill="#2d5bb8", font=font, stroke_width=3, stroke_fill="white",
                      anchor="mb" if axis == "x" else "lm")

    for i, dataset in enumerate(datasets):
        r = 6 if i == active else 4
        for p in dataset.points:
            vx, vy = to_view(p)
            draw.ellipse((vx - r, vy - r, vx + r, vy + r), fill=dataset.colour, outline="#2d2b3e", width=2)
    for name, p in cal_points.items():
        if p is None:
            continue
        vx, vy = to_view(p)
        colour = "#e0364b" if name.startswith("X") else "#3f72d9"
        draw.line((vx - 10, vy, vx + 10, vy), fill=colour, width=2)
        draw.line((vx, vy - 10, vx, vy + 10), fill=colour, width=2)
        draw.text((vx + 6, vy - 22), name, fill=colour, font=font, stroke_width=2, stroke_fill="white")
    for p in corners:
        vx, vy = to_view(p)
        draw.rectangle((vx - 6, vy - 6, vx + 6, vy + 6), outline="#2d2b3e", width=3)
    return view
