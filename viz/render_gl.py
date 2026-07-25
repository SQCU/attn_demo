"""Offline target: run the ACTUAL shader, headless, and read back RGB8.

`moderngl.create_standalone_context()` brings up a CGL/Metal context with no
window and no display server on this machine (reports "GL 4.1 Metal - 90.5"), and
EGL elsewhere.  There is no GLFW, no pyglet, no window toolkit in the dependency
set.

If GL is not available at all -- the SSH-into-a-headless-box case -- the caller
falls back to viz/render_cpu.py, which test_viz.py pins to this renderer.
"""

import numpy as np

from .shader import fragment_source, vertex_source

_CTX = None
_PROG = None
_VAO = None


class GLUnavailable(RuntimeError):
    pass


def available():
    try:
        _context()
        return True
    except Exception:
        return False


def _context():
    global _CTX, _PROG, _VAO
    if _CTX is not None:
        return _CTX
    try:
        import moderngl
    except Exception as exc:                                  # pragma: no cover
        raise GLUnavailable(f"moderngl not importable: {exc}") from exc
    try:
        ctx = moderngl.create_standalone_context()
    except Exception as exc:                                  # pragma: no cover
        raise GLUnavailable(f"no headless GL context: {exc}") from exc
    prog = ctx.program(vertex_shader=vertex_source("gl410"),
                       fragment_shader=fragment_source("gl410"))
    _CTX, _PROG = ctx, prog
    _VAO = ctx.vertex_array(prog, [])
    _VAO.vertices = 3
    return _CTX


def render_tiles(field, norm, tiles, out_w, out_h, canvas):
    """Many viewports, ONE texture upload.  -> (out_h, out_w, 3) uint8.

    The treemap draws one tile per parameter tensor, and re-uploading the whole
    field per tile is the difference between one upload and several hundred.  The
    per-tile state is exactly what a single render sets -- `u_outSize`, `u_view`,
    the GL viewport -- so a tile is bit-identical to rendering that cell alone at
    that size, which is what the agreement test checks.

    The scissor is belt-and-braces: NDC clipping already confines the fullscreen
    triangle to the viewport rectangle, but relying on that across three drivers to
    keep one cell out of its neighbour is not a thing to leave implicit.
    """
    import moderngl
    ctx = _context()
    tex_data = field.texture_rg()
    n_rows, n_cols = field.shape
    tex = ctx.texture((n_cols, n_rows), 2, tex_data.tobytes(), dtype="f4")
    tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
    tex.repeat_x = tex.repeat_y = False
    tex.use(0)

    fbo = ctx.simple_framebuffer((out_w, out_h), components=3)
    fbo.use()
    surf = canvas[0, 0] / 255.0
    fbo.clear(float(surf[0]), float(surf[1]), float(surf[2]), 1.0)
    for k, v in norm.uniforms().items():
        if k in _PROG:
            _PROG[k].value = v
    if "u_field" in _PROG:
        _PROG["u_field"].value = 0
    _PROG["u_fieldSize"].value = (float(n_cols), float(n_rows))
    try:
        for (x0, y0, x1, y1), (vx0, vy0, vx1, vy1), _ in tiles:
            w, h = x1 - x0, y1 - y0
            if w <= 0 or h <= 0:
                continue
            gy = out_h - y1                       # top-down px -> GL bottom-up
            ctx.viewport = (x0, gy, w, h)
            ctx.scissor = (x0, gy, w, h)
            _PROG["u_outSize"].value = (float(w), float(h))
            _PROG["u_view"].value = (float(vx0), float(1.0 - vy1),
                                     float(vx1), float(1.0 - vy0))
            _VAO.render(moderngl.TRIANGLES, vertices=3)
        raw = fbo.read(components=3, dtype="f1")
    finally:
        ctx.scissor = None
        fbo.release()
        tex.release()
    img = np.frombuffer(raw, dtype=np.uint8).reshape(out_h, out_w, 3)
    return np.ascontiguousarray(img[::-1])


def render(field, norm, out_w, out_h, view=(0.0, 0.0, 1.0, 1.0)):
    """-> (out_h, out_w, 3) uint8, row 0 at the TOP.

    `view` is (x0, y0, x1, y1) in normalised field coords with y measured from
    the TOP, matching Field's row-0-is-top convention; it is flipped into GL's
    bottom-up space here so callers never have to think about it.
    """
    import moderngl
    ctx = _context()
    tex_data = field.texture_rg()
    n_rows, n_cols = field.shape
    tex = ctx.texture((n_cols, n_rows), 2, tex_data.tobytes(), dtype="f4")
    tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
    tex.repeat_x = tex.repeat_y = False
    tex.use(0)

    fbo = ctx.simple_framebuffer((out_w, out_h), components=3)
    fbo.use()
    ctx.viewport = (0, 0, out_w, out_h)

    x0, y0, x1, y1 = view
    uni = dict(norm.uniforms())
    uni["u_fieldSize"] = (float(n_cols), float(n_rows))
    uni["u_outSize"] = (float(out_w), float(out_h))
    uni["u_view"] = (float(x0), float(1.0 - y1), float(x1), float(1.0 - y0))
    for k, v in uni.items():
        if k in _PROG:
            _PROG[k].value = v
    if "u_field" in _PROG:
        _PROG["u_field"].value = 0

    fbo.clear(0.0, 0.0, 0.0, 1.0)
    _VAO.render(moderngl.TRIANGLES, vertices=3)
    raw = fbo.read(components=3, dtype="f1")
    img = np.frombuffer(raw, dtype=np.uint8).reshape(out_h, out_w, 3)
    fbo.release()
    tex.release()
    return np.ascontiguousarray(img[::-1])       # GL bottom-up -> top-down
