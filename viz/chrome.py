"""Chrome for the raster targets: group separators, the focus marker, axis ticks.

Deliberately NOT in the shader.  The pixel-agreement contract is over the FIELD
render -- one encoding, two targets, same pixels -- and chrome is the part that
legitimately differs between a terminal and a browser (the browser draws it in
canvas2d and DOM, the terminal draws it here and in text).  Putting a separator
hairline inside the shader would also put it inside the area-average, where it is
the first thing to die on downsample.

Everything here is >= 2px and drawn in chrome ink, never in a series colour.
"""

import numpy as np

from . import palette


def _ink(name, dark):
    tbl = {"axis": palette.AXIS, "grid": palette.GRIDLINE,
           "primary": palette.INK_PRIMARY, "secondary": palette.INK_SECONDARY}
    v = tbl[name]
    return np.array(palette.hex_to_rgb255(v["dark" if dark else "light"]),
                    dtype=np.uint8)


def group_separators(img, fieldobj, dark=1, focus=(), width=2):
    """Draw a rule at every group boundary; thicker + primary ink at a focus group.

    Without this the depth axis is unreadable -- 64 rows of tensors with no
    indication of where decoder_borrowed stops and decoder_other starts.
    """
    h = img.shape[0]
    n = len(fieldobj.row_groups)
    if n == 0:
        return img
    out = img.copy()
    prev = None
    for i, g in enumerate(fieldobj.row_groups):
        if prev is not None and g != prev:
            y = int(round(i / n * h))
            hot = (g in focus) or (prev in focus)
            w = width + 1 if hot else width
            c = _ink("primary" if hot else "axis", dark)
            out[max(0, y - w // 2):min(h, y + (w + 1) // 2), :] = c
        prev = g
    return out


def focus_bar(img, fieldobj, dark=1, focus=(), width=3):
    """A solid bar down the left edge marking the focus groups' row span.

    The secondary encoding for "this is the experiment": it is a position cue,
    not a colour cue, so it survives greyscale, CVD, and a 40-row terminal.
    """
    h = img.shape[0]
    n = len(fieldobj.row_groups)
    out = img.copy()
    c = _ink("primary", dark)
    for i, g in enumerate(fieldobj.row_groups):
        if g in focus:
            y0 = int(round(i / n * h))
            y1 = max(y0 + 1, int(round((i + 1) / n * h)))
            out[y0:y1, :width] = c
    return out


def step_ticks(img, fieldobj, dark=1, view=(0.0, 1.0), n_ticks=6, height=3):
    """Tick marks along the bottom edge at round training steps."""
    h, w = img.shape[:2]
    out = img.copy()
    c = _ink("axis", dark)
    cols = np.asarray(fieldobj.col_values, dtype=float)
    if cols.size < 2:
        return out
    for k in range(n_ticks + 1):
        f = k / n_ticks
        x = int(round((view[0] + f * (view[1] - view[0])) * (w - 1)))
        x = min(max(x, 0), w - 2)
        out[h - height:h, x:x + 2] = c
    return out


def compose(img, fieldobj, dark=1, focus=(), ticks=True, view=(0.0, 1.0)):
    out = group_separators(img, fieldobj, dark=dark, focus=focus)
    out = focus_bar(out, fieldobj, dark=dark, focus=focus)
    if ticks:
        out = step_ticks(out, fieldobj, dark=dark, view=view)
    return out


def tick_labels(fieldobj, width, n_ticks=6, view=(0.0, 1.0)):
    """The text row that goes under a terminal panel: '  0    500   1000 ...'."""
    cols = np.asarray(fieldobj.col_values, dtype=float)
    if cols.size == 0:
        return ""
    line = [" "] * width
    for k in range(n_ticks + 1):
        f = view[0] + (k / n_ticks) * (view[1] - view[0])
        idx = int(round(f * (len(cols) - 1)))
        idx = min(max(idx, 0), len(cols) - 1)
        s = f"{int(cols[idx])}"
        x = int(round(f * (width - 1))) - (0 if k == 0 else len(s) // 2)
        x = min(max(x, 0), width - len(s))
        for j, ch in enumerate(s):
            line[x + j] = ch
    return "".join(line)
