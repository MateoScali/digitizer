"""Turn data into graph images with matplotlib (Graph from CSV panel and sample graph).

Because we draw the graph ourselves we know exactly where its ticks are, so
a graph sent to the digitizer arrives already calibrated.
"""
import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Style-guide colours, with a matching emoji dot for each (used in the dataset lists).
PALETTE = ["#3f72d9", "#e8388f", "#23a26a", "#ffc12e", "#e0364b", "#8e44ad", "#2d2b3e", "#a0643c"]
DOTS = ["🔵", "🩷", "🟢", "🟡", "🔴", "🟣", "⚫", "🟤"]
PAPER = "#ffffff"
DPI = 110


def colour(i):
    """Colour for the i-th dataset (the palette repeats)."""
    return PALETTE[i % len(PALETTE)]


def dot(hex_colour):
    """Emoji dot that matches a palette colour."""
    return DOTS[PALETTE.index(hex_colour)] if hex_colour in PALETTE else "⚪"


def plot_series(series, x_label, y_label, x_log=False, y_log=False, style="Lines and markers"):
    """Draw [(name, x, y), ...] on one graph.

    Returns (png bytes, calibration) where calibration maps "X1".."Y2" to
    (pixel, value) for the outermost ticks, ready for the digitizer.
    """
    fig, ax = plt.subplots(figsize=(8, 5), dpi=DPI, facecolor=PAPER)
    ax.set_facecolor(PAPER)
    line = {"Lines": "-", "Markers": "none", "Lines and markers": "-"}[style]
    marker = None if style == "Lines" else "o"
    for i, (name, x, y) in enumerate(series):
        ax.plot(x, y, linestyle=line, marker=marker, markersize=5, color=colour(i), label=name)
    ax.set_xscale("log" if x_log else "linear")
    ax.set_yscale("log" if y_log else "linear")
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    if len(series) > 1:
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.canvas.draw()  # fixes tick positions before we measure them
    height = fig.bbox.height

    def ticks_inside(ticks, limits):
        low, high = sorted(limits)
        return [t for t in ticks if low <= t <= high]

    # Use the outermost ticks; on a short log axis use the axis ends instead.
    x_ticks = ticks_inside(ax.get_xticks(), ax.get_xlim())
    y_ticks = ticks_inside(ax.get_yticks(), ax.get_ylim())
    if len(x_ticks) < 2:
        x_ticks = sorted(ax.get_xlim())
    if len(y_ticks) < 2:
        y_ticks = sorted(ax.get_ylim())
    # Put the calibration marks on the axis lines (bottom and left edges).
    x_edge, y_edge = min(ax.get_xlim()), min(ax.get_ylim())
    calibration = {}
    for name, x, y, value in (
        ("X1", x_ticks[0], y_edge, x_ticks[0]),
        ("X2", x_ticks[-1], y_edge, x_ticks[-1]),
        ("Y1", x_edge, y_ticks[0], y_ticks[0]),
        ("Y2", x_edge, y_ticks[-1], y_ticks[-1]),
    ):
        px, py = ax.transData.transform((x, y))
        calibration[name] = ((float(px), float(height - py)), float(value))

    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=DPI, facecolor=PAPER)
    plt.close(fig)
    return buffer.getvalue(), calibration


def sample_series(seed=1):
    """Two made-up datasets for trying the app without a file."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 10, 25)
    decay = 8 * np.exp(-0.3 * t) + rng.normal(0, 0.15, t.size)
    growth = 0.08 * t**2 + 1
    return [("Cooling", t, decay), ("Heating", t, growth)]
