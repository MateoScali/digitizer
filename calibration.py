"""Axis scales, calibration maths and CSV export for the Plot Digitizer.

Points are always stored in image pixels. A Calibration turns pixels into
data values (and back), so the same maths drives clicking, the live table
and the CSV export.
"""
import csv
import io
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

DATE = "Date/time"

# Each scale is (forward, inverse). Forward turns a typed value into a
# coordinate that changes linearly with distance along the axis.
SCALES = {
    "Linear": (lambda v: v, lambda u: u),
    "Log": (np.log10, lambda u: 10.0**u),
    "Reciprocal (1/v)": (np.reciprocal, np.reciprocal),
    "Square root": (np.sqrt, np.square),
    "Squared": (lambda v: np.sign(v) * np.square(v), lambda u: np.sign(u) * np.sqrt(np.abs(u))),
    DATE: (lambda v: v, lambda u: u),  # dates are stored as seconds since 1970
}

# Values each scale cannot handle, with the message shown to the user.
DOMAIN = {
    "Log": (lambda v: v > 0, "log axes need values above 0"),
    "Reciprocal (1/v)": (lambda v: v != 0, "reciprocal axes cannot use 0"),
    "Square root": (lambda v: v >= 0, "square-root axes need values of 0 or more"),
}

DEFAULT_VALUES = {"X1": "0", "X2": "1", "Y1": "0", "Y2": "1"}


def parse_value(text, scale):
    """Turn what the user typed into a float (dates become seconds)."""
    text = str(text).strip()
    if scale == DATE:
        return pd.Timestamp(text).timestamp()
    return float(text)


def format_values(values, scale):
    """Show values the way the user would type them (all at once: fast for dates)."""
    if scale == DATE:
        return list(pd.to_datetime(np.asarray(values, float), unit="s").strftime("%Y-%m-%d %H:%M:%S"))
    return [f"{v:.15g}" for v in values]  # 15 digits: never loses precision


@dataclass
class Axis:
    """One calibrated axis: its name, scale, two typed values and two clicked pixels."""

    name: str = "x"
    scale: str = "Linear"
    values: tuple = (0.0, 1.0)
    pixels: tuple = (None, None)

    def check(self, label):
        """Raise ValueError with a readable message if the axis cannot be used."""
        p1, p2 = self.pixels
        if p1 is None or p2 is None:
            raise ValueError(f"Click both {label}1 and {label}2 on the image.")
        if np.allclose(p1, p2):
            raise ValueError(f"{label}1 and {label}2 are on the same pixel.")
        if self.values[0] == self.values[1]:
            raise ValueError(f"{label}1 and {label}2 need different values.")
        if self.scale in DOMAIN:
            ok, message = DOMAIN[self.scale]
            if not all(ok(v) for v in self.values):
                raise ValueError(f"{self.name}: {message}.")

    def to_fraction(self, values):
        """Data values -> fraction of the way from point 1 to point 2."""
        forward = SCALES[self.scale][0]
        u1, u2 = forward(np.asarray(self.values, float))
        return (forward(np.asarray(values, float)) - u1) / (u2 - u1)

    def value_range(self, fractions):
        """(low, high) data values covered by a range of fractions, or None if the
        range runs past what the scale allows (e.g. through 0 on a reciprocal axis)."""
        forward, inverse = SCALES[self.scale]
        u1, u2 = forward(np.asarray(self.values, float))
        low, high = sorted(u1 + np.asarray(fractions, float) * (u2 - u1))
        if self.scale == "Square root":
            low = max(low, 0.0)  # square roots are never negative
        if (self.scale == "Reciprocal (1/v)" and low <= 0 <= high) or high < low:
            return None
        values = sorted(inverse(np.array([low, high])))
        return tuple(values) if np.all(np.isfinite(values)) else None

    def from_fraction(self, fraction):
        """Fraction of the way from point 1 to point 2 -> data values."""
        forward, inverse = SCALES[self.scale]
        u1, u2 = forward(np.asarray(self.values, float))
        with np.errstate(divide="ignore", invalid="ignore"):  # off-scale points become inf/nan
            return inverse(u1 + np.asarray(fraction, float) * (u2 - u1))


class Calibration:
    """Maps image pixels to data values for rotated, skewed or ordinary axes.

    The x direction is the line X1 -> X2 and the y direction is Y1 -> Y2,
    so the axes do not need to be horizontal, vertical or even square.
    """

    def __init__(self, x_axis, y_axis):
        x_axis.check("X")
        y_axis.check("Y")
        self.x, self.y = x_axis, y_axis
        a = np.subtract(x_axis.pixels[1], x_axis.pixels[0])
        b = np.subtract(y_axis.pixels[1], y_axis.pixels[0])
        self.matrix = np.column_stack([a, b])
        sin_angle = np.linalg.det(self.matrix) / (np.linalg.norm(a) * np.linalg.norm(b))
        if abs(sin_angle) < 0.05:
            raise ValueError("The X and Y calibration lines are (nearly) parallel.")
        # Angle between the X1->X2 and Y1->Y2 lines: about 90 degrees on a real graph.
        cos_angle = abs(np.dot(a, b)) / (np.linalg.norm(a) * np.linalg.norm(b))
        self.axis_angle = float(np.degrees(np.arccos(min(cos_angle, 1.0))))
        self.inverse = np.linalg.inv(self.matrix)
        self.origin = np.asarray(x_axis.pixels[0], float)
        # Y fractions are measured from Y1, not X1, so remember the offset.
        self.y_offset = (self.inverse @ (self.origin - np.asarray(y_axis.pixels[0], float)))[1]

    def to_data(self, pixels):
        """(N, 2) pixel array -> (x values, y values)."""
        st = (np.asarray(pixels, float).reshape(-1, 2) - self.origin) @ self.inverse.T
        return self.x.from_fraction(st[:, 0]), self.y.from_fraction(st[:, 1] + self.y_offset)

    def to_pixels(self, x_values, y_values):
        """Data values -> (N, 2) pixel array (used when the table is edited)."""
        s = self.x.to_fraction(x_values)
        t = self.y.to_fraction(y_values) - self.y_offset
        return self.origin + np.column_stack([s, t]) @ self.matrix.T

    def grid(self, size, x_step=None, y_step=None):
        """Estimated grid lines over an image of `size` (w, h).

        Returns [(start pixel, end pixel, label, "x" or "y"), ...]. Lines are
        worked out in fraction space (0 at point 1, 1 at point 2), so they
        follow rotated, skewed and log axes. Date axes get no grid.
        """
        w, h = size
        corners = np.array([(0, 0), (w, 0), (0, h), (w, h)], float)
        st = (corners - self.origin) @ self.inverse.T
        s_range = (st[:, 0].min(), st[:, 0].max())
        t_range = (st[:, 1].min() + self.y_offset, st[:, 1].max() + self.y_offset)

        def pixel(s, t):
            return tuple(self.origin + self.matrix @ np.array([s, t - self.y_offset]))

        lines = []
        for axis, step, frac_range, name in ((self.x, x_step, s_range, "x"), (self.y, y_step, t_range, "y")):
            value_range = None if axis.scale == DATE else axis.value_range(frac_range)
            if value_range is None:
                continue
            for value in grid_values(axis, *value_range, step):
                with np.errstate(divide="ignore", invalid="ignore"):
                    f = float(axis.to_fraction(value))
                if not np.isfinite(f):
                    continue
                if name == "x":
                    lines.append((pixel(f, t_range[0]), pixel(f, t_range[1]), f"{value:g}", name))
                else:
                    lines.append((pixel(s_range[0], f), pixel(s_range[1], f), f"{value:g}", name))
        return lines

    def rounded_data(self, pixels):
        """Like to_data, but rounded to what one pixel can actually resolve."""
        pixels = np.asarray(pixels, float).reshape(-1, 2)
        x, y = self.to_data(pixels)
        steps = [self.to_data(pixels + shift) for shift in ((1, 0), (0, 1))]
        results = []
        for values, axis, i in ((x, self.x, 0), (y, self.y, 1)):
            if axis.scale == DATE:
                results.append(np.round(values))
                continue
            change = np.maximum(*(np.abs(step[i] - values) for step in steps))
            with np.errstate(divide="ignore", invalid="ignore"):
                good = np.isfinite(change) & (change > 0)
                digits = np.where(good, -np.floor(np.log10(np.where(good, change, 1))), 6).astype(int)
            results.append(np.array([round(v, d) if np.isfinite(v) else v for v, d in zip(values, digits)]))
        return results[0], results[1]


def nice_step(span, lines=6):
    """A round grid interval (1, 2 or 5 times a power of ten) giving about `lines` lines."""
    raw = abs(span) / lines
    power = 10.0 ** np.floor(np.log10(raw))
    return next(m * power for m in (1, 2, 5, 10) if raw <= m * power * (1 + 1e-9))


def grid_values(axis, low, high, step=None, most=200):
    """Values between low and high where grid lines go.

    Log axes use powers of ten (if at least two fit); otherwise the step is the
    one typed in, or a round number that gives about six lines.
    """
    if axis.scale == "Log" and not step:
        powers = np.arange(np.ceil(np.log10(low)), np.floor(np.log10(high)) + 1)
        if len(powers) >= 2:
            return [float(v) for v in 10.0**powers[:most]]
    step = step or nice_step(high - low)
    first = np.ceil(low / step - 1e-9) * step
    count = int(np.floor((high - first) / step + 1e-9)) + 1
    if count > most:
        return []  # interval too small for this graph: no grid rather than a mess
    return [float(v) for v in first + step * np.arange(max(count, 0))]


@dataclass
class Dataset:
    """A named set of clicked points (stored in image pixels)."""

    name: str
    colour: str
    points: list = field(default_factory=list)


def dataset_values(dataset, calibration, rounding=True):
    """Data values for one dataset as two arrays (empty arrays if no points)."""
    if not dataset.points:
        return np.array([]), np.array([])
    convert = calibration.rounded_data if rounding else calibration.to_data
    return convert(dataset.points)


def export_csv(datasets, calibration, rounding=True):
    """Build the CSV the course asks for.

    Row 1: dataset names (name, blank, name, blank, ...)
    Row 2: axis names for each dataset (x, y, x, y, ...)
    Then the x, y pairs side by side; shorter datasets are padded with blanks.
    """
    x_axis, y_axis = calibration.x, calibration.y
    names, labels, columns = [], [], []
    for dataset in datasets:
        xs, ys = dataset_values(dataset, calibration, rounding)
        names += [dataset.name, ""]
        labels += [x_axis.name, y_axis.name]
        columns += [format_values(xs, x_axis.scale), format_values(ys, y_axis.scale)]
    n_rows = max((len(c) for c in columns), default=0)
    rows = [[c[i] if i < len(c) else "" for c in columns] for i in range(n_rows)]
    buffer = io.StringIO()
    csv.writer(buffer, lineterminator="\n").writerows([names, labels, *rows])
    return buffer.getvalue()


def read_digitizer_csv(raw):
    """Read a CSV made by export_csv back into [(name, x_label, y_label, x, y), ...].

    `raw` is a DataFrame of strings read with header=None. Returns None if the
    file does not look like a digitizer export.
    """
    if raw.shape[0] < 3 or raw.shape[1] % 2:
        return None
    names, labels = raw.iloc[0].tolist(), raw.iloc[1].tolist()
    if any(names[1::2]) or not all(names[0::2]):
        return None
    series = []
    for i in range(0, raw.shape[1], 2):
        pair = raw.iloc[2:, i : i + 2].replace("", np.nan).dropna()
        x = pd.to_numeric(pair.iloc[:, 0], errors="coerce")
        y = pd.to_numeric(pair.iloc[:, 1], errors="coerce")
        if x.isna().any() or y.isna().any():
            return None
        series.append((names[i], labels[i], labels[i + 1], x.to_numpy(), y.to_numpy()))
    return series
