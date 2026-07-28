"""Load viz/encoding.glsl once and emit it in the two dialects that compile it.

Why GLSL and not WGSL
---------------------
The interactive target is a self-contained HTML file with no external requests.
That rules out anything needing a runtime library shipped alongside (wgpu-py's
WGSL path is native-only; WebGPU in a browser is still behind flags in enough
places that a "must open anywhere, no network" file cannot rely on it).  WebGL2
consumes GLSL ES 3.00 directly, with zero bytes of library.  So GLSL ES 3.00 is
the source language, and the offline path adapts to it rather than the reverse.

Why moderngl and not a numpy reimplementation as the primary
------------------------------------------------------------
A numpy port of the encoding is a SECOND implementation, and second
implementations drift.  moderngl gives the offline path the actual shader,
compiled by the actual driver: on this machine `create_standalone_context()`
comes up headless on CGL/Metal as GL 4.1 core, no window, no display server.
A numpy reference exists too (viz/render_cpu.py) because the terminal path has
to work over SSH on a box with no GL at all -- but it is held in lockstep by
test_viz.py, which pixel-compares all three renderers.

The dialect adapter
-------------------
GLSL ES 3.00 and GLSL 4.10 core differ, for this shader, in exactly two lines:
the `#version` directive and the `precision` statements (required in ES,
accepted-and-ignored since GLSL 1.30 on desktop).  Everything below the preamble
is byte-identical in both targets -- asserted in test_viz.py.
"""

import os

from . import palette

_HERE = os.path.dirname(os.path.abspath(__file__))
GLSL_PATH = os.path.join(_HERE, "encoding.glsl")

VERTEX_BODY = """
out vec2 v_uv;
void main() {
    // fullscreen triangle, no vertex buffer
    vec2 p = vec2((gl_VertexID == 2) ? 3.0 : -1.0,
                  (gl_VertexID == 1) ? 3.0 : -1.0);
    v_uv = 0.5 * (p + 1.0);
    gl_Position = vec4(p, 0.0, 1.0);
}
"""

_ES300_PREAMBLE = "#version 300 es\nprecision highp float;\nprecision highp int;\nprecision highp sampler2D;\n"
_GL410_PREAMBLE = "#version 410 core\n"

# the vertex shader has no `out vec2 v_uv` in the fragment stage's sense; the
# fragment stage declares it as `in`.  Both preambles are the same idea.
_ES300_VS_PREAMBLE = "#version 300 es\nprecision highp float;\n"
_GL410_VS_PREAMBLE = "#version 410 core\n"

_SUBS = {
    "%%BLUE_RAMP%%": palette.glsl_vec3_array("BLUE", palette.BLUE_RAMP),
    "%%RED_RAMP%%": palette.glsl_vec3_array("RED", palette.RED_RAMP),
    "%%NEUTRAL_LIGHT%%": palette.glsl_vec3(palette.NEUTRAL_LIGHT),
    "%%NEUTRAL_DARK%%": palette.glsl_vec3(palette.NEUTRAL_DARK),
    "%%SURFACE_LIGHT%%": palette.glsl_vec3(palette.SURFACE_LIGHT),
    "%%SURFACE_DARK%%": palette.glsl_vec3(palette.SURFACE_DARK),
    "%%CONTOUR_LIGHT%%": palette.glsl_vec3(palette.CONTOUR_INK["light"]),
    "%%CONTOUR_DARK%%": palette.glsl_vec3(palette.CONTOUR_INK["dark"]),
    "%%RAMP_STEPS%%": str(palette.RAMP_STEPS),
}


def encoding_body():
    """The dialect-independent shader body, palette substituted. THE single source."""
    with open(GLSL_PATH, "r") as fh:
        src = fh.read()
    for k, v in _SUBS.items():
        src = src.replace(k, v)
    assert "%%" not in src, \
        f"unsubstituted placeholder in encoding.glsl: {src.split('%%')[1]!r}"
    return src


def fragment_source(dialect):
    """dialect in {'es300', 'gl410'} -> compilable fragment shader."""
    pre = {"es300": _ES300_PREAMBLE, "gl410": _GL410_PREAMBLE}[dialect]
    return pre + encoding_body()


def vertex_source(dialect):
    pre = {"es300": _ES300_VS_PREAMBLE, "gl410": _GL410_VS_PREAMBLE}[dialect]
    return pre + VERTEX_BODY


# --- the uniform contract, in one place so all three renderers agree ---------------

UNIFORM_DEFAULTS = {
    "u_fieldSize": (1.0, 1.0),
    "u_view": (0.0, 0.0, 1.0, 1.0),
    "u_outSize": (1.0, 1.0),
    "u_mode": 0,
    "u_lo": -30.0,
    "u_hi": 4.0,
    "u_linthresh": 1e-6,
    "u_floor": 1e-30,
    "u_dark": 1,
    "u_contour": 0,
    "u_contourPx": 1.0,
}

MODE_SEQUENTIAL = 0
MODE_DIVERGING = 1
