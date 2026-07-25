"""Draw a treemap: ONE field, ONE shader program, one viewport per cell.

This is the only new rendering concept in the treemap view, and it is deliberately
small.  A tile is a (pixel rectangle, field viewport) pair.  Every renderer draws a
tile with the SAME uniforms it already accepts -- `u_outSize` becomes the tile's size
and `u_view` becomes the cell's band -- so the encoding, the box filter and the
palette are untouched.  Nothing about a cell is special-cased: a cell that got 400 px
and a cell that got 4 differ only in what the shader's area-average leaves of them.

The gap between cells is SURFACE, not a line.  The dataviz rule is a 2 px surface gap
between adjacent fills, and a gap has a property a drawn border does not: it cannot be
mistaken for data, and when a cell gets too few pixels to afford it the gap simply
closes instead of eating the cell.  Group boundaries get a real 2 px rule on top,
because the group partition IS structure the reader needs and it is drawn in chrome
ink like every other separator in this package.
"""

import numpy as np

from . import palette


def tiles_for(view, out_w, out_h, xview=(0.0, 1.0), gap=1):
    """-> [(px_rect, field_view, cell)] for a views.TreemapView at this size.

    `gap` is applied only where the cell can afford it (>= 2*gap + 2 px on the axis),
    so a small cell keeps its pixels and a large one gets its separation.
    """
    out = []
    for c in view.cells:
        x0, y0, x1, y1 = c.px_rect(out_w, out_h)
        if x1 - x0 >= 2 * gap + 2:
            x0, x1 = x0 + gap, x1 - gap
        if y1 - y0 >= 2 * gap + 2:
            y0, y1 = y0 + gap, y1 - gap
        out.append(((x0, y0, x1, y1), view.band_view(c, xview[0], xview[1]), c))
    return out


def surface_canvas(out_w, out_h, dark=1):
    img = np.zeros((out_h, out_w, 3), np.uint8)
    img[:, :] = palette.hex_to_rgb255(palette.SURFACE_DARK if dark
                                      else palette.SURFACE_LIGHT)
    return img


def render_tiles(rend, field, norm, tiles, out_w, out_h, dark=None):
    """Composite one field into many viewports.  -> (out_h, out_w, 3) uint8.

    `rend` is viz.render_gl or viz.render_cpu.  If the renderer offers a
    `render_tiles` of its own it is used (headless GL uploads the texture once and
    moves the viewport, which is the difference between one upload and one per
    cell); otherwise this loops, which is what the numpy reference does.  Both
    produce the same pixels -- that is asserted in tests/test_viz.py.
    """
    dark = int(norm.dark if dark is None else dark)
    canvas = surface_canvas(out_w, out_h, dark=dark)
    if hasattr(rend, "render_tiles"):
        return rend.render_tiles(field, norm, tiles, out_w, out_h, canvas)
    for (x0, y0, x1, y1), view, _ in tiles:
        w, h = x1 - x0, y1 - y0
        if w <= 0 or h <= 0:
            continue
        canvas[y0:y1, x0:x1] = rend.render(field, norm, w, h, view=view)
    return canvas


# ==================================================================================
#  chrome  (never inside the shader, never thinner than 2px -- viz/chrome.py's rule)
# ==================================================================================
def _ink(name, dark):
    tbl = {"axis": palette.AXIS, "primary": palette.INK_PRIMARY,
           "muted": {"light": palette.INK_MUTED, "dark": palette.INK_MUTED}}
    return np.array(palette.hex_to_rgb255(tbl[name]["dark" if dark else "light"]),
                    dtype=np.uint8)


def group_rules(img, view, dark=1, focus=(), width=2):
    """A rule around each group's bounding box, thicker and in primary ink for the
    focus groups.  Without it a treemap is a mosaic with no legible partition."""
    from .treemap import group_rects
    h, w = img.shape[:2]
    out = img.copy()
    for g, (x0, y0, x1, y1) in group_rects(view.cells):
        hot = g in focus
        c = _ink("primary" if hot else "axis", dark)
        t = width + 1 if hot else width
        px0, py0 = int(round(x0 * w)), int(round(y0 * h))
        px1, py1 = int(round(x1 * w)), int(round(y1 * h))
        px1, py1 = min(px1, w), min(py1, h)
        if px1 - px0 < 2 * t or py1 - py0 < 2 * t:
            continue                      # too small to outline without erasing it
        out[py0:py0 + t, px0:px1] = c
        out[py1 - t:py1, px0:px1] = c
        out[py0:py1, px0:px0 + t] = c
        out[py0:py1, px1 - t:px1] = c
    return out


def focus_marks(img, view, dark=1, focus=(), width=3):
    """A solid bar down the left edge of each focus group's box: a POSITION cue for
    "this is the experiment", so it survives greyscale, CVD and a terminal."""
    h, w = img.shape[:2]
    out = img.copy()
    from .treemap import group_rects
    c = _ink("primary", dark)
    for g, (x0, y0, x1, y1) in group_rects(view.cells):
        if g not in focus:
            continue
        px0 = int(round(x0 * w))
        py0, py1 = int(round(y0 * h)), min(int(round(y1 * h)), h)
        out[py0:py1, px0:min(px0 + width, w)] = c
    return out


def compose(img, view, dark=1, focus=()):
    return focus_marks(group_rules(img, view, dark=dark, focus=focus),
                       view, dark=dark, focus=focus)


def cell_at(view, out_w, out_h, px, py):
    """Hit test, for the terminal's readout and for parity with the page's hover."""
    for (x0, y0, x1, y1), _, c in tiles_for(view, out_w, out_h, gap=0):
        if x0 <= px < x1 and y0 <= py < y1:
            return c
    return None
