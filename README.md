# Plot Digitizer

Turn any graph into data you can use. An NE111 term project, built with Streamlit.

## What it does

- Upload png, jpg, gif or tiff graphs, colour or greyscale.
- Calibrate with two known points per axis (X1, X2, Y1, Y2). Supported scales: linear, log (so semi-log
  and log-log), reciprocal, square root, squared and date/time.
- Works on rotated or skewed scans. The two axes don't have to be horizontal, vertical or square to each other.
- Click points into as many named datasets as you need. Each dataset has its own colour on the image.
- Undo changes, delete datasets, zoom in, and edit the live table (editing a value moves its mark).
- Export a CSV: row 1 has the dataset names, row 2 the axis names, then x, y pairs side by side.

Extra features:

- **Auto-straighten:** fixes tilts up to 45°, even on unevenly lit photos.
- **Fix angle:** click the four corners of any rectangle in a photo taken at an angle.
- **Auto-detect axes and ticks:** refuses with a clear message instead of guessing on messy photos.
- **Estimated grid:** after calibrating, grid lines with their values are drawn on the graph
  (automatic spacing, or type your own like 10 or 20), so you can see the calibration is right.
- **Tick snapping and rounding:** calibration clicks snap to detected ticks, and values are
  rounded to what one pixel can actually resolve.
- **Calibration lock:** once calibrated it can't change by accident until you press Edit calibration.
- **Default-value warning:** you're warned if the calibration values are still the defaults.
- **Graph from CSV panel:** turns a CSV into a graph and can send it to the digitizer already calibrated.

## Files

| File | Purpose |
| --- | --- |
| `app.py` | The single Streamlit page |
| `calibration.py` | Axis scales, pixel to data maths, CSV export |
| `image_tools.py` | Loading, straightening, perspective, axis detection, drawing |
| `graphing.py` | matplotlib graphs for the Graph from CSV panel and the sample graph |
| `.streamlit/config.toml` | Theme (style-guide look, Lato) |
| `tests/` | pytest tests for the maths and an end-to-end run of the page |

## Run locally

```
pip install -r requirements.txt
streamlit run app.py
pytest
```
