"""Numpy reference of the encoding -- a deliberate SECOND implementation.

It exists for one reason: the terminal target must work on a box with no GL at
all (ssh, a container, a CI runner), and refusing to draw there would defeat the
point of the terminal target.

Because it is a second implementation, it is the thing most likely to drift from
the shader, so test_viz.py pixel-compares it against render_gl (the real
compiled shader) and against WebGL2 in a browser on every run.  Any edit to
encoding.glsl that is not mirrored here fails that test.  The line-by-line
correspondence to the GLSL is kept intentionally literal, including the box
filter's stride fallback, at the cost of some numpy elegance.
"""

import numpy as np

from . import palette
from .shader import MODE_DIVERGING

MAX_TAPS = 64

_BLUE = np.array([palette.hex_to_rgb(h) for h in palette.BLUE_RAMP])
_RED = np.array([palette.hex_to_rgb(h) for h in palette.RED_RAMP])
_NEUTRAL = {0: np.array(palette.hex_to_rgb(palette.NEUTRAL_LIGHT)),
            1: np.array(palette.hex_to_rgb(palette.NEUTRAL_DARK))}
_SURFACE = {0: np.array(palette.hex_to_rgb(palette.SURFACE_LIGHT)),
            1: np.array(palette.hex_to_rgb(palette.SURFACE_DARK))}
_CONTOUR = {0: np.array(palette.hex_to_rgb(palette.CONTOUR_INK["light"])),
            1: np.array(palette.hex_to_rgb(palette.CONTOUR_INK["dark"]))}
RAMP_N = palette.RAMP_STEPS
ARM_N = RAMP_N + 1


def _box_fetch(tex, field_size, view, out_size, px, py):
    """Vectorised port of boxFetch().  px, py are (H, W) fragment-centre arrays.

    tex is (rows, cols, 2) in GL bottom-up order, exactly what the driver sees.
    Returns (value, coverage), both (H, W).
    """
    cols, rows = int(field_size[0]), int(field_size[1])
    vlo = np.array(view[:2], dtype=np.float64)
    vhi = np.array(view[2:], dtype=np.float64)
    span = vhi - vlo
    ow, oh = out_size

    f0x = vlo[0] + span[0] * ((px - 0.5) / ow)
    f1x = vlo[0] + span[0] * ((px + 0.5) / ow)
    f0y = vlo[1] + span[1] * ((py - 0.5) / oh)
    f1y = vlo[1] + span[1] * ((py + 0.5) / oh)

    t0x = np.clip(f0x * cols, 0.0, cols)
    t1x = np.clip(f1x * cols, 0.0, cols)
    t0y = np.clip(f0y * rows, 0.0, rows)
    t1y = np.clip(f1y * rows, 0.0, rows)

    gx = np.minimum(1.0 / 512.0, 0.25 * (t1x - t0x))     # see EDGE GUARD in the GLSL
    gy = np.minimum(1.0 / 512.0, 0.25 * (t1y - t0y))
    t0x, t1x = t0x + gx, t1x - gx
    t0y, t1y = t0y + gy, t1y - gy

    i0x = np.clip(np.floor(t0x).astype(np.int64), 0, cols - 1)
    i1x = np.clip(np.ceil(t1x).astype(np.int64) - 1, i0x, cols - 1)
    i0y = np.clip(np.floor(t0y).astype(np.int64), 0, rows - 1)
    i1y = np.clip(np.ceil(t1y).astype(np.int64) - 1, i0y, rows - 1)

    nx = i1x - i0x + 1
    ny = i1y - i0y + 1
    sx = np.where(nx > MAX_TAPS, (nx + MAX_TAPS - 1) // MAX_TAPS, 1)
    sy = np.where(ny > MAX_TAPS, (ny + MAX_TAPS - 1) // MAX_TAPS, 1)

    acc = np.zeros(px.shape)
    msum = np.zeros(px.shape)
    wsum = np.zeros(px.shape)

    max_jj = int(min(MAX_TAPS, max(1, int(np.max(np.ceil(ny / sy))))))
    max_ii = int(min(MAX_TAPS, max(1, int(np.max(np.ceil(nx / sx))))))

    for jj in range(max_jj):
        ty = i0y + jj * sy
        oky = ty <= i1y
        wy = np.clip(np.minimum(t1y, ty + 1.0) - np.maximum(t0y, ty), 0.0, None)
        wy = np.where(sy > 1, 1.0, wy)
        tyc = np.clip(ty, 0, rows - 1)
        for ii in range(max_ii):
            tx = i0x + ii * sx
            ok = oky & (tx <= i1x)
            wx = np.clip(np.minimum(t1x, tx + 1.0) - np.maximum(t0x, tx), 0.0, None)
            wx = np.where(sx > 1, 1.0, wx)
            txc = np.clip(tx, 0, cols - 1)
            w = np.where(ok, wx * wy, 0.0)
            s = tex[tyc, txc]
            acc += w * s[..., 0]
            msum += w * s[..., 1]
            wsum += w

    good = (wsum > 0) & (msum > 0)
    value = np.where(good, acc / np.where(msum > 0, msum, 1.0), 0.0)
    cover = np.where(good, msum / np.where(wsum > 0, wsum, 1.0), 0.0)
    return value, cover


def _sequential_color(t, dark):
    u = np.clip(1.0 - t if dark else t, 0.0, 1.0) * (RAMP_N - 1)
    i = np.minimum(np.floor(u).astype(np.int64), RAMP_N - 2)
    f = (u - i)[..., None]
    return _BLUE[i] * (1 - f) + _BLUE[i + 1] * f


def _arm_stop(i, red, dark):
    """i: int array >= 0.  red: bool array.  -> (..., 3)"""
    j = (RAMP_N - i) if dark else (i - 1)
    j = np.clip(j, 0, RAMP_N - 1)
    c = np.where(red[..., None], _RED[j], _BLUE[j])
    return np.where((i <= 0)[..., None], _NEUTRAL[dark], c)


def _diverging_color(t, dark):
    red = t > 0.0
    u = np.clip(np.abs(t), 0.0, 1.0) * (ARM_N - 1)
    i = np.minimum(np.floor(u).astype(np.int64), ARM_N - 2)
    f = (u - i)[..., None]
    return _arm_stop(i, red, dark) * (1 - f) + _arm_stop(i + 1, red, dark) * f


def render(field, norm, out_w, out_h, view=(0.0, 0.0, 1.0, 1.0)):
    """-> (out_h, out_w, 3) uint8, row 0 at the TOP.  Same signature as render_gl."""
    tex = field.texture_rg().astype(np.float64)
    n_rows, n_cols = field.shape
    x0, y0, x1, y1 = view
    gl_view = (x0, 1.0 - y1, x1, 1.0 - y0)

    xs = np.arange(out_w) + 0.5
    ys = np.arange(out_h) + 0.5
    px, py = np.meshgrid(xs, ys)                 # (out_h, out_w), py bottom-up

    fs = (float(n_cols), float(n_rows))
    os_ = (float(out_w), float(out_h))
    value, cover = _box_fetch(tex, fs, gl_view, os_, px, py)

    dark = int(norm.dark)
    if norm.mode == MODE_DIVERGING:
        a = np.abs(value) / max(norm.linthresh, 1e-30)
        denom = np.log2(1.0 + norm.hi / max(norm.linthresh, 1e-30))
        s = np.log2(1.0 + a) / max(denom, 1e-9)
        t = np.clip(np.sign(value) * s, -1.0, 1.0)
        rgb = _diverging_color(t, dark)
    else:
        lv = np.log2(np.maximum(np.abs(value), norm.floor))
        t = np.clip((lv - norm.lo) / max(norm.hi - norm.lo, 1e-9), 0.0, 1.0)
        rgb = _sequential_color(t, dark)

    if norm.mode == MODE_DIVERGING and norm.contour and norm.contour_px > 0:
        r = float(norm.contour_px)
        zero_eps = norm.hi * 1e-6          # see the dead band in the GLSL
        s0 = np.sign(value)
        crossing = np.zeros(value.shape, dtype=bool)
        for dx, dy in ((r, 0.0), (-r, 0.0), (0.0, r), (0.0, -r)):
            v2, c2 = _box_fetch(tex, fs, gl_view, os_, px + dx, py + dy)
            crossing |= (c2 > 0) & (np.abs(v2) > zero_eps) & (np.sign(v2) != s0)
        crossing &= np.abs(value) > zero_eps
        rgb = np.where(crossing[..., None], _CONTOUR[dark], rgb)

    surf = _SURFACE[dark]
    rgb = np.where((cover <= 0)[..., None], surf,
                   surf + (rgb - surf) * np.clip(cover, 0.0, 1.0)[..., None])
    out = np.clip(rgb * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(out[::-1])       # bottom-up -> top-down
