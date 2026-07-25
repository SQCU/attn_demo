"""Line geometry rasteriser for the sketch-trajectory view.

The trajectory is NOT a field, so it deliberately does not go through
encoding.glsl -- forcing a path through a texture sampler would mean binning it,
and the whole point is that it is a continuous curve.  It is therefore the one
view whose two targets are not pixel-compared: the terminal draws it here in
numpy, the HTML draws it with canvas2d.  Both consume `views.sketch_trajectory`,
so the GEOMETRY has a single source even though the rasteriser does not.

Everything is drawn thick (>= 2px) and there is no hatching, per the low-res
rule.
"""

import numpy as np

from . import palette


def _ramp_rgb(ramp, t, dark):
    """t in [0,1] -> uint8 rgb, walking the one-hue ramp away from the surface."""
    stops = np.array([palette.hex_to_rgb(h) for h in ramp])
    u = np.clip(1.0 - t if dark else t, 0.0, 1.0) * (len(stops) - 1)
    i = int(min(np.floor(u), len(stops) - 2))
    f = u - i
    return np.clip((stops[i] * (1 - f) + stops[i + 1] * f) * 255 + 0.5,
                   0, 255).astype(np.uint8)


def new_canvas(w, h, dark=1):
    surf = palette.hex_to_rgb255(palette.SURFACE_DARK if dark else palette.SURFACE_LIGHT)
    img = np.empty((h, w, 3), dtype=np.uint8)
    img[:, :] = surf
    return img


def _disc(img, cx, cy, r, rgb):
    h, w = img.shape[:2]
    x0, x1 = max(0, int(cx - r)), min(w - 1, int(cx + r))
    y0, y1 = max(0, int(cy - r)), min(h - 1, int(cy + r))
    if x1 < x0 or y1 < y0:
        return
    yy, xx = np.mgrid[y0:y1 + 1, x0:x1 + 1]
    m = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
    img[y0:y1 + 1, x0:x1 + 1][m] = rgb


def _segment(img, p0, p1, r, rgb):
    n = int(max(2, np.hypot(p1[0] - p0[0], p1[1] - p0[1]) * 2 + 2))
    for t in np.linspace(0.0, 1.0, n):
        _disc(img, p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t, r, rgb)


def draw_trajectory(traj, w, h, dark=1, width_px=2.0):
    """views.sketch_trajectory(...) -> (h, w, 3) uint8.

    Arm identity is hue (blue = with-MTP, orange = without-MTP, the two documented
    categorical slots); training step is ramp position within that arm's own
    one-hue ramp.  Two channels, so neither the hue-blind nor the
    lightness-crushed reader loses the plot -- and the endpoint of each arm is
    marked with a filled disc twice the line width, which is the secondary
    encoding that survives a 30x60 terminal.
    """
    img = new_canvas(w, h, dark=dark)
    x0, y0, x1, y1 = traj["bounds"]
    sx = (w - 1) / max(x1 - x0, 1e-12)
    sy = (h - 1) / max(y1 - y0, 1e-12)

    def to_px(xy):
        px = (xy[:, 0] - x0) * sx
        py = (h - 1) - (xy[:, 1] - y0) * sy       # y up
        return np.stack([px, py], axis=1)

    r = max(1.0, width_px / 2.0)
    for key, ramp in (("with", palette.BLUE_RAMP), ("without", palette.ORANGE_RAMP)):
        pts = to_px(traj[key]["xy"])
        n = len(pts)
        for i in range(n - 1):
            t = i / max(n - 2, 1)
            _segment(img, pts[i], pts[i + 1], r, _ramp_rgb(ramp, t, dark))
        _disc(img, pts[-1][0], pts[-1][1], r * 2.2, _ramp_rgb(ramp, 1.0, dark))
    return img
