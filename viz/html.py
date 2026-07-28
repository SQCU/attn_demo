"""Target (b): one self-contained HTML file, WebGL2, zero external requests.

Everything is inlined: the shader (the SAME encoding.glsl, preambled for
ES 3.00), the field data (base64 Float32Array / Uint8Array), the palette, the
CSS, the JS.  `assert_no_external_refs` is run over the output on every build and
in the test suite -- a page that phones home is a page that does not open on the
plane, in the SCIF, or after the CDN dies.

Determinism: no timestamps, no run ids, no random ordering.  Building twice from
the same telemetry produces byte-identical HTML, so committing the file does not
churn the diff.

The page exposes `window.__vizRenderField(...)` -- an offscreen render of one
field at an exact size with an exact uniform set, returned as base64 RGB.  That
hook is what the pixel-agreement test drives, and it is deliberately the SAME
code path the visible panels use.
"""

import base64
import json
import re

import numpy as np

from . import palette
from .shader import encoding_body, _ES300_PREAMBLE, _ES300_VS_PREAMBLE, VERTEX_BODY

_ALLOWED_URI_RE = re.compile(r"""(?:src|href|url\(|@import|fetch\(|XMLHttpRequest|
                                  WebSocket|EventSource|importScripts|
                                  integrity=)""", re.X | re.I)
_EXTERNAL_RE = re.compile(r"""(?:https?:)?//[^\s"'>)]+|\bdata:text/html""", re.I)


def assert_no_external_refs(html):
    """Hard gate: the page must not be able to make a network request."""
    bad = []
    for m in _EXTERNAL_RE.finditer(html):
        s = m.group(0)
        # "//" inside a JS line comment or a protocol-relative-looking string in
        # prose is fine; anything that looks like a host is not.
        if re.match(r"^(?:https?:)?//[\w.-]+\.[a-z]{2,}", s, re.I):
            bad.append(s)
    for tok in ("fetch(", "XMLHttpRequest", "WebSocket", "EventSource",
                "importScripts", "navigator.sendBeacon", "@import"):
        if tok in html:
            bad.append(tok)
    assert not bad, f"self-contained HTML target made an external reference: {bad}"
    for tag in re.finditer(r"<(?:script|link|img|iframe|source)\b[^>]*>", html, re.I):
        t = tag.group(0)
        if re.search(r"\b(?:src|href)\s*=", t, re.I):
            raise AssertionError(f"external-capable tag in output: {t[:120]}")
    return True


def _b64(arr):
    return base64.b64encode(np.ascontiguousarray(arr).tobytes()).decode("ascii")


def _pack_field(f):
    return {
        "rows": int(f.shape[0]), "cols": int(f.shape[1]),
        "data": _b64(np.where(f.mask, np.nan_to_num(f.values, nan=0.0, posinf=0.0,
                                                    neginf=0.0), 0.0).astype(np.float32)),
        "mask": _b64(f.mask.astype(np.uint8)),
        "rowLabels": list(f.row_labels),
        "rowGroups": list(f.row_groups),
        "colValues": [float(v) for v in np.asarray(f.col_values).ravel()],
        "title": f.title, "metric": f.metric,
    }


def _pack_norm(n):
    return {"mode": int(n.mode), "lo": float(n.lo), "hi": float(n.hi),
            "linthresh": float(n.linthresh), "floor": float(n.floor),
            "dark": int(n.dark), "contour": int(n.contour),
            "contourPx": float(n.contour_px)}


def _pack_cell_table(tv, panel_index):
    from .views import treemap_cell_table
    rows = treemap_cell_table(tv, panel_index)
    for r in rows:
        if not np.isfinite(r["value"]):
            r["value"] = None
    return rows


def build_payload(triptychs, hists, trajectories, group_order, focus_groups,
                  meta=None, treemaps=()):
    """triptychs: [(metric, (fa, fb, fd), seq_norm, div_norm)]
    hists:      [(group, stat, (fa, fb, fd), seq_norm, div_norm)]
    trajectories: [views.sketch_trajectory(...) dicts]
    treemaps:   [views.TreemapView]
    """
    fields, norms, views = {}, {}, []

    def put_field(key, f):
        fields[key] = _pack_field(f)
        return key

    def put_norm(key, n):
        norms[key] = _pack_norm(n)
        return key

    for metric, (fa, fb, fd), seq, div in triptychs:
        keys = [put_field(f"{metric}::with", fa),
                put_field(f"{metric}::without", fb),
                put_field(f"{metric}::diff", fd)]
        views.append({"kind": "triptych", "id": f"depth::{metric}",
                      "label": f"depth x step · {metric}", "metric": metric,
                      "panels": keys,
                      "seqNorm": put_norm(f"{metric}::seq", seq),
                      "divNorm": put_norm(f"{metric}::div", div)})
    for group, stat, (fa, fb, fd), seq, div in hists:
        base = f"hist::{group}::{stat}"
        keys = [put_field(base + "::with", fa), put_field(base + "::without", fb),
                put_field(base + "::diff", fd)]
        views.append({"kind": "triptych", "id": base,
                      "label": f"distribution · {group} · |{stat}|",
                      "metric": f"hist:{stat}", "panels": keys,
                      "seqNorm": put_norm(base + "::seq", seq),
                      "divNorm": put_norm(base + "::div", div)})
    for tv in (treemaps or ()):
        base = f"treemap::{tv.spec}"
        panels = []
        for i, (rname, f) in enumerate(tv.panels):
            panels.append({"name": rname, "field": put_field(f"{base}::{i}", f),
                           "table": _pack_cell_table(tv, i)})
        views.append({
            "kind": "treemap", "id": base,
            "label": f"treemap (area = parameters) · {tv.spec}",
            "spec": tv.spec, "metric": tv.spec, "bandRows": int(tv.band_rows),
            "panels": panels,
            "norm": put_norm(f"{base}::norm", tv.norm),
            "isRows": bool(tv.is_rows),
            "minAreaFrac": float(tv.min_area_frac),
            "totalNumel": int(tv.total_numel),
            "nPooled": int(tv.n_pooled),
            "cells": [{"key": c.key, "label": c.label, "group": c.group,
                       "numel": int(c.numel), "members": list(c.members),
                       "rect": [float(v) for v in c.rect], "band": int(c.band)}
                      for c in tv.cells],
        })
    trajs = []
    for t in trajectories:
        trajs.append({
            "id": f"sketch::{t['group']}::{t['stat']}",
            "label": f"sketch trajectory · {t['group']} · {t['stat']}",
            "group": t["group"], "stat": t["stat"], "bounds": list(t["bounds"]),
            "with": {"name": t["with"]["name"],
                     "xy": [[float(x), float(y)] for x, y in t["with"]["xy"]],
                     "step": [int(s) for s in t["with"]["step"]]},
            "without": {"name": t["without"]["name"],
                        "xy": [[float(x), float(y)] for x, y in t["without"]["xy"]],
                        "step": [int(s) for s in t["without"]["step"]]},
            "separation": float(t["separation"]),
            "separationSeries": [float(v) for v in t["separation_series"]],
        })
    views.append({"kind": "trajectories", "id": "sketch",
                  "label": "sketch-space trajectory", "items": [t["id"] for t in trajs]})
    return {
        "fields": fields, "norms": norms, "views": views, "trajectories": trajs,
        "groupOrder": list(group_order), "focusGroups": list(focus_groups),
        "palette": {
            "blue": list(palette.BLUE_RAMP), "red": list(palette.RED_RAMP),
            "orange": list(palette.ORANGE_RAMP),
            "neutralLight": palette.NEUTRAL_LIGHT, "neutralDark": palette.NEUTRAL_DARK,
            "surfaceLight": palette.SURFACE_LIGHT, "surfaceDark": palette.SURFACE_DARK,
            "series": palette.SERIES, "inkMuted": palette.INK_MUTED,
            "gridline": palette.GRIDLINE, "axis": palette.AXIS,
            "inkPrimary": palette.INK_PRIMARY, "inkSecondary": palette.INK_SECONDARY,
        },
        "meta": meta or {},
    }


_CSS = """
:root { color-scheme: light dark; }
.viz-root {
  --surface-1: %SURF_L%; --page: #f9f9f7;
  --text-primary: %INK_PL%; --text-secondary: %INK_SL%; --muted: %MUTED%;
  --grid: %GRID_L%; --axis: %AXIS_L%;
  --series-with: %SW_L%; --series-without: %SWO_L%;
}
@media (prefers-color-scheme: dark) {
  :root:where(:not([data-theme="light"])) .viz-root {
    --surface-1: %SURF_D%; --page: #0d0d0d;
    --text-primary: %INK_PD%; --text-secondary: %INK_SD%;
    --grid: %GRID_D%; --axis: %AXIS_D%;
    --series-with: %SW_D%; --series-without: %SWO_D%;
  }
}
:root[data-theme="dark"] .viz-root {
  --surface-1: %SURF_D%; --page: #0d0d0d;
  --text-primary: %INK_PD%; --text-secondary: %INK_SD%;
  --grid: %GRID_D%; --axis: %AXIS_D%;
  --series-with: %SW_D%; --series-without: %SWO_D%;
}
body { margin: 0; background: var(--page); color: var(--text-primary);
  font: 13px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; }
.viz-root { padding: 18px 20px 60px; max-width: 1500px; margin: 0 auto; }
h1 { font-size: 19px; margin: 0 0 2px; font-weight: 600; letter-spacing: -0.01em; }
h2 { font-size: 14px; margin: 22px 0 8px; font-weight: 600; }
.sub { color: var(--text-secondary); margin: 0 0 16px; max-width: 76ch; }
.controls { display: flex; flex-wrap: wrap; gap: 10px 18px; align-items: center;
  padding: 10px 12px; background: var(--surface-1); border-radius: 8px;
  border: 1px solid rgba(128,128,128,0.18); margin-bottom: 14px; }
.controls label { color: var(--text-secondary); display: inline-flex; gap: 5px;
  align-items: center; }
select, button { font: inherit; padding: 3px 7px; border-radius: 5px;
  border: 1px solid rgba(128,128,128,0.35); background: var(--surface-1);
  color: var(--text-primary); }
button { cursor: pointer; }
.panels { display: grid; grid-template-columns: 1fr 1fr 1.25fr; gap: 12px; }
.panels.tm { grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); }
.timebox { display: inline-flex; gap: 8px; align-items: center; }
.timebox input[type=range] { width: 190px; }
@media (max-width: 1050px) { .panels { grid-template-columns: 1fr; } }
.panel { background: var(--surface-1); border: 1px solid rgba(128,128,128,0.18);
  border-radius: 8px; padding: 8px 10px 10px; min-width: 0; }
.panel h3 { font-size: 12px; margin: 0 0 6px; font-weight: 600;
  color: var(--text-secondary); display: flex; justify-content: space-between; }
.panel.headline { outline: 2px solid var(--axis); }
.cwrap { position: relative; }
canvas { display: block; width: 100%; height: auto; image-rendering: pixelated;
  border-radius: 3px; cursor: crosshair; }
.rowruler { position: absolute; left: 0; right: 0; height: 0;
  border-top: 2px solid var(--text-primary); pointer-events: none; opacity: 0; }
.brush { position: absolute; top: 0; bottom: 0; background: rgba(128,128,128,0.28);
  border-left: 2px solid var(--text-primary); border-right: 2px solid var(--text-primary);
  pointer-events: none; display: none; }
.legend { display: flex; align-items: center; gap: 8px; margin-top: 6px;
  color: var(--text-secondary); font-size: 11px; }
.legend canvas { width: 150px; height: 10px; border-radius: 2px; }
.readout { margin-top: 10px; padding: 8px 10px; background: var(--surface-1);
  border: 1px solid rgba(128,128,128,0.18); border-radius: 8px; min-height: 44px;
  font-variant-numeric: tabular-nums; }
.readout b { font-weight: 600; }
.groups { display: flex; flex-wrap: wrap; gap: 4px 12px; }
.groups label { font-size: 12px; }
.groups label.focus { color: var(--text-primary); font-weight: 600; }
table.tv { border-collapse: collapse; font-size: 12px; margin-top: 10px;
  font-variant-numeric: tabular-nums; }
table.tv th, table.tv td { text-align: right; padding: 2px 10px 2px 0;
  border-bottom: 1px solid var(--grid); }
table.tv th:first-child, table.tv td:first-child { text-align: left; }
.swatch { display: inline-block; width: 10px; height: 10px; border-radius: 2px;
  vertical-align: -1px; margin-right: 5px; }
.note { color: var(--text-secondary); font-size: 12px; max-width: 84ch; }
"""


def _css():
    c = _CSS
    for k, v in {
        "%SURF_L%": palette.SURFACE_LIGHT, "%SURF_D%": palette.SURFACE_DARK,
        "%INK_PL%": palette.INK_PRIMARY["light"], "%INK_PD%": palette.INK_PRIMARY["dark"],
        "%INK_SL%": palette.INK_SECONDARY["light"], "%INK_SD%": palette.INK_SECONDARY["dark"],
        "%MUTED%": palette.INK_MUTED,
        "%GRID_L%": palette.GRIDLINE["light"], "%GRID_D%": palette.GRIDLINE["dark"],
        "%AXIS_L%": palette.AXIS["light"], "%AXIS_D%": palette.AXIS["dark"],
        "%SW_L%": palette.SERIES["with"]["light"], "%SW_D%": palette.SERIES["with"]["dark"],
        "%SWO_L%": palette.SERIES["without"]["light"],
        "%SWO_D%": palette.SERIES["without"]["dark"],
    }.items():
        c = c.replace(k, v)
    return c


_JS = r"""
const P = window.__VIZ_PAYLOAD__;
const VS = window.__VIZ_VS__, FS = window.__VIZ_FS__;
const dec = (b64) => { const s = atob(b64), a = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) a[i] = s.charCodeAt(i); return a; };

/* ---- one GL context, shared by every panel and by the offscreen hook -------- */
const glCanvas = document.createElement('canvas');
const gl = glCanvas.getContext('webgl2', {preserveDrawingBuffer: true,
  antialias: false, premultipliedAlpha: false, alpha: false});
if (!gl) { document.getElementById('nogl').style.display = 'block'; }
let prog = null, uni = {}, tex = null;
if (gl) {
  const mk = (type, src) => { const s = gl.createShader(type);
    gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS))
      throw new Error(gl.getShaderInfoLog(s)); return s; };
  prog = gl.createProgram();
  gl.attachShader(prog, mk(gl.VERTEX_SHADER, VS));
  gl.attachShader(prog, mk(gl.FRAGMENT_SHADER, FS));
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS))
    throw new Error(gl.getProgramInfoLog(prog));
  gl.useProgram(prog);
  for (const n of ['u_field','u_fieldSize','u_view','u_outSize','u_mode','u_lo',
                   'u_hi','u_linthresh','u_floor','u_dark','u_contour','u_contourPx'])
    uni[n] = gl.getUniformLocation(prog, n);
  tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER])
    gl.texParameteri(gl.TEXTURE_2D, p, gl.NEAREST);
  for (const p of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T])
    gl.texParameteri(gl.TEXTURE_2D, p, gl.CLAMP_TO_EDGE);
  gl.uniform1i(uni.u_field, 0);
  gl.bindVertexArray(gl.createVertexArray());
}

/* ---- field -> the RG texture the shader expects (bottom-up), row subset ----- */
const fieldCache = new Map();
function fieldValues(key) {
  let f = fieldCache.get(key);
  if (!f) {
    const src = P.fields[key];
    f = Object.assign({}, src);
    f.values = new Float32Array(dec(src.data).buffer);
    f.maskArr = dec(src.mask);
    fieldCache.set(key, f);
  }
  return f;
}
function packTexture(key, rows) {
  const f = fieldValues(key), C = f.cols, R = rows.length;
  const out = new Float32Array(R * C * 2);
  for (let r = 0; r < R; r++) {
    const sr = rows[r], dr = R - 1 - r;              /* flip to GL bottom-up */
    for (let c = 0; c < C; c++) {
      const m = f.maskArr[sr * C + c] ? 1 : 0;
      out[(dr * C + c) * 2] = f.values[sr * C + c] * m;
      out[(dr * C + c) * 2 + 1] = m;
    }
  }
  return {data: out, rows: R, cols: C};
}
function uploadField(packed) {
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RG32F, packed.cols, packed.rows, 0,
                gl.RG, gl.FLOAT, packed.data);
  gl.uniform2f(uni.u_fieldSize, packed.cols, packed.rows);
}
/* one tile: `vp` is the GL viewport [x, y, w, h] with y measured from the BOTTOM.
   The treemap draws one of these per parameter tensor after a single upload --
   the same split viz/render_gl.py:render_tiles() makes offline. */
function drawTile(norm, view, vp) {
  gl.viewport(vp[0], vp[1], vp[2], vp[3]);
  gl.uniform2f(uni.u_outSize, vp[2], vp[3]);
  /* view arrives with y measured from the TOP; the shader wants GL bottom-up */
  gl.uniform4f(uni.u_view, view[0], 1 - view[3], view[2], 1 - view[1]);
  gl.uniform1i(uni.u_mode, norm.mode);
  gl.uniform1f(uni.u_lo, norm.lo);
  gl.uniform1f(uni.u_hi, norm.hi);
  gl.uniform1f(uni.u_linthresh, norm.linthresh);
  gl.uniform1f(uni.u_floor, norm.floor);
  gl.uniform1i(uni.u_dark, norm.dark);
  gl.uniform1i(uni.u_contour, norm.contour);
  gl.uniform1f(uni.u_contourPx, norm.contourPx);
  gl.drawArrays(gl.TRIANGLES, 0, 3);
}
function uploadAndDraw(packed, norm, w, h, view) {
  uploadField(packed);
  drawTile(norm, view, [0, 0, w, h]);
}
function surfaceRGB(dark) {
  const hex = dark ? P.palette.surfaceDark : P.palette.surfaceLight;
  return [parseInt(hex.slice(1, 3), 16) / 255, parseInt(hex.slice(3, 5), 16) / 255,
          parseInt(hex.slice(5, 7), 16) / 255];
}
/* THE TREEMAP.  One field, one upload, one viewport per cell -- mirrors
   viz/mosaic.py:tiles_for() + render_tiles() exactly, including the gap rule. */
function treemapTiles(v, w, h, gap, xlo, xhi) {
  const out = [];
  const n = v.cells.length;
  for (const c of v.cells) {
    let x0 = Math.round(c.rect[0] * w), y0 = Math.round(c.rect[1] * h);
    let x1 = Math.max(x0 + 1, Math.round(c.rect[2] * w));
    let y1 = Math.max(y0 + 1, Math.round(c.rect[3] * h));
    x0 = Math.min(x0, w - 1); y0 = Math.min(y0, h - 1);
    x1 = Math.min(x1, w); y1 = Math.min(y1, h);
    let a0 = x0, a1 = x1, b0 = y0, b1 = y1;
    if (x1 - x0 >= 2 * gap + 2) { a0 = x0 + gap; a1 = x1 - gap; }
    if (y1 - y0 >= 2 * gap + 2) { b0 = y0 + gap; b1 = y1 - gap; }
    out.push({cell: c, px: [a0, b0, a1, b1], hit: [x0, y0, x1, y1],
              view: [xlo, c.band / n, xhi, (c.band + 1) / n]});
  }
  return out;
}
function drawTreemapGL(v, key, norm, w, h, gap, xlo, xhi) {
  glCanvas.width = w; glCanvas.height = h;
  const s = surfaceRGB(norm.dark);
  gl.disable(gl.SCISSOR_TEST);
  gl.viewport(0, 0, w, h);
  gl.clearColor(s[0], s[1], s[2], 1); gl.clear(gl.COLOR_BUFFER_BIT);
  const f = fieldValues(key);
  uploadField(packTexture(key, Array.from({length: f.rows}, (_, i) => i)));
  gl.enable(gl.SCISSOR_TEST);
  for (const t of treemapTiles(v, w, h, gap, xlo, xhi)) {
    const tw = t.px[2] - t.px[0], th = t.px[3] - t.px[1];
    if (tw <= 0 || th <= 0) continue;
    const gy = h - t.px[3];
    gl.scissor(t.px[0], gy, tw, th);
    drawTile(norm, t.view, [t.px[0], gy, tw, th]);
  }
  gl.disable(gl.SCISSOR_TEST);
}

/* ---- THE PIXEL-AGREEMENT HOOK ---------------------------------------------
   Same program, same uniforms, same packing as the visible panels. Returns
   base64 RGB, top row first, so the python side can diff it against the
   headless GL and numpy renderers byte for byte.                             */
window.__vizRenderField = function (key, normOverride, w, h, view, rowSubset) {
  const f = fieldValues(key);
  const rows = rowSubset || Array.from({length: f.rows}, (_, i) => i);
  glCanvas.width = w; glCanvas.height = h;
  const packed = packTexture(key, rows);
  uploadAndDraw(packed, normOverride, w, h, view || [0, 0, 1, 1]);
  const buf = new Uint8Array(w * h * 4);
  gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, buf);
  const out = new Uint8Array(w * h * 3);
  for (let y = 0; y < h; y++) {                       /* GL bottom-up -> top-down */
    const sy = h - 1 - y;
    for (let x = 0; x < w; x++) {
      out[(y * w + x) * 3]     = buf[(sy * w + x) * 4];
      out[(y * w + x) * 3 + 1] = buf[(sy * w + x) * 4 + 1];
      out[(y * w + x) * 3 + 2] = buf[(sy * w + x) * 4 + 2];
    }
  }
  let s = ''; for (let i = 0; i < out.length; i++) s += String.fromCharCode(out[i]);
  return btoa(s);
};

function readbackRGB(w, h) {
  const buf = new Uint8Array(w * h * 4);
  gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, buf);
  const out = new Uint8Array(w * h * 3);
  for (let y = 0; y < h; y++) {
    const sy = h - 1 - y;
    for (let x = 0; x < w; x++) {
      out[(y * w + x) * 3]     = buf[(sy * w + x) * 4];
      out[(y * w + x) * 3 + 1] = buf[(sy * w + x) * 4 + 1];
      out[(y * w + x) * 3 + 2] = buf[(sy * w + x) * 4 + 2];
    }
  }
  let s = ''; for (let i = 0; i < out.length; i++) s += String.fromCharCode(out[i]);
  return btoa(s);
}

/* the treemap's half of the agreement hook: same cells, same gap rule, same
   surface fill as viz/mosaic.py, so the two targets are compared on the composite
   and not just on one cell. */
window.__vizRenderTreemap = function (viewId, panelIndex, normOverride, w, h,
                                      xview, gap) {
  const v = P.views.find(x => x.id === viewId);
  drawTreemapGL(v, v.panels[panelIndex].field, normOverride, w, h,
                gap === undefined ? 1 : gap,
                xview ? xview[0] : 0, xview ? xview[1] : 1);
  return readbackRGB(w, h);
};

/* ---- state ----------------------------------------------------------------- */
const S = {
  viewId: P.views[0].id,
  xlo: 0, xhi: 1,
  groups: new Set(P.groupOrder),
  contour: false,
  dark: matchMedia('(prefers-color-scheme: dark)').matches,
  hoverRow: -1, hoverCol: -1,
  hoverCell: null,
  playing: false, playTimer: null,
};

function currentView() { return P.views.find(v => v.id === S.viewId); }
function rowsFor(key) {
  const f = P.fields[key];
  const out = [];
  for (let i = 0; i < f.rows; i++) {
    const g = f.rowGroups[i];
    if (!P.groupOrder.includes(g) || S.groups.has(g)) out.push(i);
  }
  return out.length ? out : [0];
}

/* ---- chrome ---------------------------------------------------------------- */
function css(n) { return getComputedStyle(document.querySelector('.viz-root'))
  .getPropertyValue(n).trim(); }

function drawPanel(panelEl, key, normKey, isDiff) {
  const cv = panelEl.querySelector('canvas.field');
  const rows = rowsFor(key);
  const w = Math.max(120, Math.floor(cv.clientWidth * (window.devicePixelRatio || 1)));
  const h = Math.max(40, Math.min(560, rows.length * 6 + 40));
  cv.width = w; cv.height = h;
  const norm = Object.assign({}, P.norms[normKey],
    {dark: S.dark ? 1 : 0, contour: (isDiff && S.contour) ? 1 : 0});
  if (!gl) return;
  glCanvas.width = w; glCanvas.height = h;
  uploadAndDraw(packTexture(key, rows), norm, w, h, [S.xlo, 0, S.xhi, 1]);
  const ctx = cv.getContext('2d');
  ctx.drawImage(glCanvas, 0, 0);
  /* group separators, drawn in chrome ink -- NOT in the shader, because a
     hairline inside the field would be the first thing to die on downsample */
  const f = P.fields[key];
  ctx.save();
  let prev = null;
  rows.forEach((sr, i) => {
    const g = f.rowGroups[sr];
    if (prev !== null && g !== prev) {
      const hot = P.focusGroups.includes(g) || P.focusGroups.includes(prev);
      ctx.strokeStyle = hot ? css('--text-primary') : css('--axis');
      ctx.lineWidth = hot ? 3 : 2;
      const y = Math.round(i / rows.length * h) + 0.5;
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
    }
    prev = g;
  });
  /* focus bar: a POSITION cue for "this is the experiment", so it survives
     greyscale, CVD, and a 40-row terminal.  Mirrors viz/chrome.py. */
  ctx.fillStyle = css('--text-primary');
  rows.forEach((sr, i) => {
    if (!P.focusGroups.includes(f.rowGroups[sr])) return;
    const y0 = Math.round(i / rows.length * h);
    const y1 = Math.max(y0 + 1, Math.round((i + 1) / rows.length * h));
    ctx.fillRect(0, y0, 3, y1 - y0);
  });
  ctx.restore();
}

function drawLegend(cv, normKey, isDiff) {
  const norm = Object.assign({}, P.norms[normKey], {dark: S.dark ? 1 : 0, contour: 0});
  const w = 150, h = 10;
  cv.width = w; cv.height = h;
  const rows = 1, cols = w;
  const data = new Float32Array(cols * 2);
  for (let i = 0; i < cols; i++) {
    const t = i / (cols - 1);
    let v;
    if (norm.mode === 1) {
      const s = 2 * t - 1;
      v = Math.sign(s) * norm.linthresh * (Math.pow(2,
        Math.abs(s) * Math.log2(1 + norm.hi / norm.linthresh)) - 1);
    } else { v = Math.pow(2, norm.lo + t * (norm.hi - norm.lo)); }
    data[i * 2] = v; data[i * 2 + 1] = 1;
  }
  if (!gl) return;
  glCanvas.width = w; glCanvas.height = h;
  uploadAndDraw({data, rows, cols}, norm, w, h, [0, 0, 1, 1]);
  cv.getContext('2d').drawImage(glCanvas, 0, 0);
}

function fmt(v) {
  if (v === null || v === undefined || !isFinite(v)) return '--';
  if (v === 0) return '0';
  const a = Math.abs(v);
  return (a < 1e-3 || a >= 1e5) ? v.toExponential(3) : v.toPrecision(5);
}

function renderReadout() {
  const v = currentView();
  const el = document.getElementById('readout');
  if (v.kind !== 'triptych') { el.innerHTML =
    '<span class="note">sketch trajectories: hover is not applicable; ' +
    'the separation series under each plot is the number.</span>'; return; }
  if (S.hoverRow < 0) {
    el.innerHTML = '<span class="note">hover a row to identify the tensor and ' +
      'read all three values at that step. drag horizontally to brush the step ' +
      'axis; double-click to reset.</span>';
    return;
  }
  const keys = v.panels;
  const rows = rowsFor(keys[0]);
  const sr = rows[Math.min(S.hoverRow, rows.length - 1)];
  const f0 = P.fields[keys[0]];
  const c = Math.min(f0.cols - 1, Math.max(0, S.hoverCol));
  const val = (k) => { const f = fieldValues(k);
    return f.maskArr[sr * f.cols + c] ? f.values[sr * f.cols + c] : null; };
  const names = ['with-MTP', 'without-MTP', 'difference'];
  const sw = [css('--series-with'), css('--series-without'), css('--axis')];
  el.innerHTML = '<b>' + f0.rowLabels[sr] + '</b> &nbsp;<span class="note">' +
    f0.rowGroups[sr] + ' · step ' + f0.colValues[c] + '</span><br>' +
    keys.map((k, i) => '<span class="swatch" style="background:' + sw[i] +
      '"></span>' + names[i] + ' <b>' + fmt(val(k)) + '</b>').join(' &nbsp; ');
}

function drawTrajectory(cv, t) {
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(240, Math.floor(cv.clientWidth * dpr)), h = Math.floor(300 * dpr);
  cv.width = w; cv.height = h;
  const ctx = cv.getContext('2d');
  ctx.fillStyle = S.dark ? P.palette.surfaceDark : P.palette.surfaceLight;
  ctx.fillRect(0, 0, w, h);
  const [x0, y0, x1, y1] = t.bounds;
  const px = (p) => [(p[0] - x0) / (x1 - x0) * (w - 20) + 10,
                     h - 10 - (p[1] - y0) / (y1 - y0) * (h - 20)];
  const ramp = (arr, u) => {
    const n = arr.length, s = Math.max(0, Math.min(1, S.dark ? 1 - u : u)) * (n - 1);
    return arr[Math.round(s)];
  };
  for (const [k, arr] of [['with', P.palette.blue], ['without', P.palette.orange]]) {
    const pts = t[k].xy.map(px);
    ctx.lineWidth = 2 * dpr; ctx.lineCap = 'round'; ctx.lineJoin = 'round';
    for (let i = 0; i < pts.length - 1; i++) {
      ctx.strokeStyle = ramp(arr, i / Math.max(pts.length - 2, 1));
      ctx.beginPath(); ctx.moveTo(pts[i][0], pts[i][1]);
      ctx.lineTo(pts[i + 1][0], pts[i + 1][1]); ctx.stroke();
    }
    const e = pts[pts.length - 1];
    ctx.fillStyle = ramp(arr, 1); ctx.beginPath();
    ctx.arc(e[0], e[1], 5 * dpr, 0, 6.284); ctx.fill();
    ctx.fillStyle = S.dark ? P.palette.inkPrimary.dark : P.palette.inkPrimary.light;
    ctx.font = (12 * dpr) + 'px system-ui, sans-serif';
    ctx.fillText(t[k].name, e[0] + 9 * dpr, e[1] + 4 * dpr);
  }
}

/* ---- the treemap panel ------------------------------------------------------ */
function drawTreemapPanel(panelEl, v, panelIndex) {
  const cv = panelEl.querySelector('canvas.field');
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(160, Math.floor(cv.clientWidth * dpr));
  const h = Math.max(120, Math.floor(w * 0.62));
  cv.width = w; cv.height = h;
  const norm = Object.assign({}, P.norms[v.norm], {dark: S.dark ? 1 : 0, contour: 0});
  if (!gl) return;
  drawTreemapGL(v, v.panels[panelIndex].field, norm, w, h, Math.max(1, Math.round(dpr)),
                S.xlo, S.xhi);
  const ctx = cv.getContext('2d');
  ctx.drawImage(glCanvas, 0, 0);
  /* chrome: group rules + the focus position cue.  Mirrors viz/mosaic.py, and it
     is drawn OUTSIDE the shader for the same reason as everywhere else -- a line
     inside the field is the first thing the area-average destroys. */
  const boxes = {};
  for (const c of v.cells) {
    const b = boxes[c.group] || (boxes[c.group] = [1, 1, 0, 0]);
    b[0] = Math.min(b[0], c.rect[0]); b[1] = Math.min(b[1], c.rect[1]);
    b[2] = Math.max(b[2], c.rect[2]); b[3] = Math.max(b[3], c.rect[3]);
  }
  ctx.save();
  for (const g of Object.keys(boxes)) {
    const b = boxes[g], hot = P.focusGroups.includes(g);
    const t = hot ? 3 : 2;
    const x0 = Math.round(b[0] * w), y0 = Math.round(b[1] * h);
    const x1 = Math.round(b[2] * w), y1 = Math.round(b[3] * h);
    if (x1 - x0 < 2 * t || y1 - y0 < 2 * t) continue;
    ctx.fillStyle = hot ? css('--text-primary') : css('--axis');
    ctx.fillRect(x0, y0, x1 - x0, t); ctx.fillRect(x0, y1 - t, x1 - x0, t);
    ctx.fillRect(x0, y0, t, y1 - y0); ctx.fillRect(x1 - t, y0, t, y1 - y0);
    if (hot) { ctx.fillStyle = css('--text-primary');
               ctx.fillRect(x0, y0, 3, y1 - y0); }
  }
  if (S.hoverCell) {
    const c = v.cells.find(x => x.key === S.hoverCell);
    if (c) {
      ctx.strokeStyle = css('--text-primary'); ctx.lineWidth = 2;
      ctx.strokeRect(Math.round(c.rect[0] * w) + 1, Math.round(c.rect[1] * h) + 1,
                     Math.max(2, Math.round((c.rect[2] - c.rect[0]) * w) - 2),
                     Math.max(2, Math.round((c.rect[3] - c.rect[1]) * h) - 2));
    }
  }
  ctx.restore();
}

function wireTreemap(panelEl, v) {
  const cv = panelEl.querySelector('canvas.field');
  cv.addEventListener('mousemove', (ev) => {
    const r = cv.getBoundingClientRect();
    const fx = (ev.clientX - r.left) / r.width, fy = (ev.clientY - r.top) / r.height;
    const hit = v.cells.find(c => fx >= c.rect[0] && fx < c.rect[2] &&
                                  fy >= c.rect[1] && fy < c.rect[3]);
    S.hoverCell = hit ? hit.key : null;
    render();
  });
  cv.addEventListener('mouseleave', () => { S.hoverCell = null; render(); });
}

function treemapReadout(v) {
  const el = document.getElementById('readout');
  const pooledNote = v.nPooled + ' pooled cell(s); tensors below ' +
    (v.minAreaFrac * 100).toFixed(3) + '% of the parameter vector are drawn as one ' +
    '"n small tensors" cell per group, so no parameter leaves the picture.';
  if (!S.hoverCell) {
    el.innerHTML = '<span class="note">area = parameter count. ' +
      'Each arm is its OWN object: no cross-run difference is computed, because ' +
      'under different initialisations the learned features permute. ' + pooledNote +
      '</span>';
    return;
  }
  const c = v.cells.find(x => x.key === S.hoverCell);
  const rows = v.panels.map(p => (p.table.find(t => t.key === c.key) || {}).value);
  const label = (v.panels[0].table.find(t => t.key === c.key) || {}).value_label || '';
  el.innerHTML = '<b>' + c.label + '</b> <span class="note">' + c.group + ' · ' +
    c.numel.toLocaleString() + ' parameters · ' +
    (100 * c.numel / v.totalNumel).toFixed(3) + '% of the model' +
    (c.members.length > 1 ? ' · pooled from ' + c.members.length + ' tensors' : '') +
    '</span><br>' + v.panels.map((p, i) =>
      p.name + ' ' + label + ' <b>' +
      (rows[i] === null || rows[i] === undefined ? '--' : fmt(rows[i])) + '</b>')
      .join(' &nbsp; ');
}

/* ---- layout ---------------------------------------------------------------- */
function render() {
  const host = document.getElementById('panels');
  const v = currentView();
  host.innerHTML = '';
  document.getElementById('groupbox').style.display =
    (v.kind === 'triptych' && v.id.startsWith('depth::')) ? '' : 'none';
  document.getElementById('timebox').style.display =
    (v.kind === 'treemap') ? '' : 'none';
  if (v.kind === 'treemap') {
    host.className = 'panels tm';
    v.panels.forEach((p, i) => {
      const d = document.createElement('div');
      d.className = 'panel';
      d.innerHTML = '<h3><span>' + p.name + '</span><span class="note">' +
        (v.isRows ? 'cumulative row fraction' : 'log2, shared scale') + '</span></h3>' +
        '<div class="cwrap"><canvas class="field"></canvas></div>' +
        '<div class="legend"><canvas class="lg"></canvas><span class="lgtxt"></span></div>';
      host.appendChild(d);
      drawTreemapPanel(d, v, i);
      drawLegend(d.querySelector('canvas.lg'), v.norm, false);
      const n = P.norms[v.norm];
      d.querySelector('.lgtxt').textContent = v.isRows
        ? ('2^' + n.lo.toFixed(0) + ' … 1  of rows at or below this row norm')
        : ('2^' + n.lo.toFixed(1) + ' … 2^' + n.hi.toFixed(1));
      wireTreemap(d, v);
    });
    treemapReadout(v);
    renderTable();
    return;
  }
  if (v.kind === 'triptych') {
    host.className = 'panels';
    const titles = ['with-MTP', 'without-MTP',
                    'difference  (with − without)'];
    v.panels.forEach((key, i) => {
      const isDiff = i === 2;
      const d = document.createElement('div');
      d.className = 'panel' + (isDiff ? ' headline' : '');
      d.innerHTML = '<h3><span>' + titles[i] + '</span><span class="note">' +
        (isDiff ? 'symlog, zero = neutral' : 'log2, shared scale') + '</span></h3>' +
        '<div class="cwrap"><canvas class="field"></canvas>' +
        '<div class="brush"></div></div>' +
        '<div class="legend"><canvas class="lg"></canvas><span class="lgtxt"></span></div>';
      host.appendChild(d);
      const normKey = isDiff ? v.divNorm : v.seqNorm;
      drawPanel(d, key, normKey, isDiff);
      drawLegend(d.querySelector('canvas.lg'), normKey, isDiff);
      const n = P.norms[normKey];
      d.querySelector('.lgtxt').textContent = n.mode === 1
        ? ('−' + n.hi.toExponential(2) + ' … 0 … +' + n.hi.toExponential(2))
        : ('2^' + n.lo.toFixed(1) + ' … 2^' + n.hi.toFixed(1));
      wire(d, key, i);
    });
  } else {
    host.className = '';
    P.trajectories.forEach(t => {
      const d = document.createElement('div');
      d.className = 'panel';
      d.style.marginBottom = '12px';
      d.innerHTML = '<h3><span>' + t.label + '</span><span class="note">' +
        'colour = training step; endpoint marked</span></h3>' +
        '<canvas class="traj" style="height:300px"></canvas>' +
        '<div class="note">final separation in the shared 2D projection: <b>' +
        t.separation.toPrecision(4) + '</b></div>';
      host.appendChild(d);
      drawTrajectory(d.querySelector('canvas.traj'), t);
    });
  }
  renderReadout();
  renderTable();
}

function wire(panelEl, key, idx) {
  const cv = panelEl.querySelector('canvas.field');
  const brush = panelEl.querySelector('.brush');
  let dragging = null;
  const frac = (ev) => {
    const r = cv.getBoundingClientRect();
    return Math.max(0, Math.min(1, (ev.clientX - r.left) / r.width));
  };
  cv.addEventListener('mousemove', (ev) => {
    const r = cv.getBoundingClientRect();
    const rows = rowsFor(key);
    S.hoverRow = Math.floor((ev.clientY - r.top) / r.height * rows.length);
    const f = P.fields[key];
    const fx = S.xlo + frac(ev) * (S.xhi - S.xlo);
    S.hoverCol = Math.floor(fx * f.cols);
    if (dragging !== null) {
      const a = Math.min(dragging, frac(ev)), b = Math.max(dragging, frac(ev));
      brush.style.display = 'block';
      brush.style.left = (a * 100) + '%'; brush.style.width = ((b - a) * 100) + '%';
    }
    renderReadout();
  });
  cv.addEventListener('mouseleave', () => { S.hoverRow = -1; renderReadout(); });
  cv.addEventListener('mousedown', (ev) => { dragging = frac(ev); });
  window.addEventListener('mouseup', (ev) => {
    if (dragging === null) return;
    const a = Math.min(dragging, frac(ev)), b = Math.max(dragging, frac(ev));
    dragging = null; brush.style.display = 'none';
    if (b - a > 0.01) {
      const span = S.xhi - S.xlo;
      S.xhi = S.xlo + b * span; S.xlo = S.xlo + a * span;
      render();
    }
  });
  cv.addEventListener('dblclick', () => { S.xlo = 0; S.xhi = 1; render(); });
}

/* ---- the table view: identity is never colour-alone ------------------------ */
function renderTable() {
  const v = currentView(), el = document.getElementById('tableview');
  if (!document.getElementById('showtable').checked) { el.innerHTML = ''; return; }
  if (v.kind === 'treemap') {
    const t0 = v.panels[0].table;
    let h = '<table class="tv"><thead><tr><th>cell</th><th>group</th>' +
      '<th>parameters</th><th>% of model</th>' +
      v.panels.map(p => '<th>' + p.name + '</th>').join('') + '</tr></thead><tbody>';
    for (let i = 0; i < t0.length; i++) {
      h += '<tr><td>' + t0[i].key + '</td><td>' + t0[i].group + '</td><td>' +
        t0[i].numel.toLocaleString() + '</td><td>' +
        (100 * t0[i].area_frac).toFixed(3) + '</td>' +
        v.panels.map(p => '<td>' + (p.table[i].value === null ? '--'
                                    : fmt(p.table[i].value)) + '</td>').join('') +
        '</tr>';
    }
    el.innerHTML = h + '</tbody></table><div class="note">' +
      t0[0].value_label + ', at the last step in view. Sorted by group, then by ' +
      'parameter count.</div>';
    return;
  }
  if (v.kind !== 'triptych') { el.innerHTML = ''; return; }
  const keys = v.panels, f0 = P.fields[keys[0]], rows = rowsFor(keys[0]);
  const c = f0.cols - 1;
  const get = (k, sr) => { const f = fieldValues(k);
    return f.maskArr[sr * f.cols + c] ? f.values[sr * f.cols + c] : null; };
  let h = '<table class="tv"><thead><tr><th>tensor</th><th>group</th>' +
    '<th>with-MTP</th><th>without-MTP</th><th>difference</th></tr></thead><tbody>';
  for (const sr of rows) {
    h += '<tr><td>' + f0.rowLabels[sr] + '</td><td>' + f0.rowGroups[sr] + '</td>' +
      keys.map(k => '<td>' + fmt(get(k, sr)) + '</td>').join('') + '</tr>';
  }
  el.innerHTML = h + '</tbody></table><div class="note">values at the last step ' +
    'in view.</div>';
}

/* ---- controls -------------------------------------------------------------- */
(function init() {
  const sel = document.getElementById('viewsel');
  P.views.forEach(v => { const o = document.createElement('option');
    o.value = v.id; o.textContent = v.label; sel.appendChild(o); });
  sel.value = S.viewId;
  sel.addEventListener('change', () => { S.viewId = sel.value; S.xlo = 0; S.xhi = 1;
    render(); });
  const gb = document.getElementById('groups');
  const gOrder = P.focusGroups.concat(P.groupOrder.filter(g => !P.focusGroups.includes(g)));
  gOrder.forEach(g => {
    const focus = P.focusGroups.includes(g);
    const l = document.createElement('label');
    if (focus) l.className = 'focus';
    l.innerHTML = '<input type="checkbox" checked> ' + g +
      (focus ? ' ★' : '');
    l.querySelector('input').addEventListener('change', (e) => {
      if (e.target.checked) S.groups.add(g); else S.groups.delete(g);
      render();
    });
    gb.appendChild(l);
  });
  document.getElementById('contour').addEventListener('change', (e) => {
    S.contour = e.target.checked; render(); });
  document.getElementById('showtable').addEventListener('change', renderTable);
  document.getElementById('theme').addEventListener('change', (e) => {
    S.dark = e.target.value === 'dark';
    document.documentElement.setAttribute('data-theme', e.target.value);
    render();
  });
  document.getElementById('reset').addEventListener('click', () => {
    S.xlo = 0; S.xhi = 1; stopPlay();
    document.getElementById('tslider').value = 100;
    document.getElementById('twindow').checked = false; render(); });

  /* ---- the training axis, for the treemap ----------------------------------
     ONE control, two readings.  Unchecked, the slider sets the RIGHT edge and
     every cell shows training up to that step -- the cell's own x axis is time,
     and the shader area-averages it into whatever width the cell got.  Checked,
     the window narrows to a single recorded step and the slider scrubs it, which
     is the "chosen step" reading the terminal target gives.  Play sweeps it. */
  const tslider = document.getElementById('tslider');
  const twindow = document.getElementById('twindow');
  function applyTime() {
    const v = currentView();
    const key = v.kind === 'treemap' ? v.panels[0].field : null;
    const cols = key ? P.fields[key].colValues : [];
    const n = Math.max(cols.length, 1);
    const t = Math.max(0, Math.min(n - 1, Math.round(tslider.value / 100 * (n - 1))));
    if (twindow.checked) { S.xlo = t / n; S.xhi = (t + 1) / n; }
    else { S.xlo = 0; S.xhi = Math.max(1 / n, (t + 1) / n); }
    document.getElementById('tlabel').textContent =
      cols.length ? ('step ' + cols[t] + (twindow.checked ? '' : ' (cumulative)')) : '';
    render();
  }
  function stopPlay() {
    if (S.playTimer) { clearInterval(S.playTimer); S.playTimer = null; }
    S.playing = false;
    const b = document.getElementById('tplay'); if (b) b.textContent = 'play';
  }
  tslider.addEventListener('input', () => { stopPlay(); applyTime(); });
  twindow.addEventListener('change', applyTime);
  document.getElementById('tplay').addEventListener('click', (e) => {
    if (S.playing) { stopPlay(); return; }
    S.playing = true; e.target.textContent = 'stop';
    S.playTimer = setInterval(() => {
      const nv = (Number(tslider.value) + 4) % 104;
      tslider.value = Math.min(100, nv);
      applyTime();
    }, 120);
  });
  window.addEventListener('resize', () => render());
  document.documentElement.setAttribute('data-theme', S.dark ? 'dark' : 'light');
  document.getElementById('theme').value = S.dark ? 'dark' : 'light';
  render();
})();
"""


def build_html(payload, title="MTP instrumentation · parameter treemap + depth × step"):
    fs = _ES300_PREAMBLE + encoding_body()
    vs = _ES300_VS_PREAMBLE + VERTEX_BODY
    data = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      allow_nan=False)
    parts = [
        f"<title>{title}</title>",
        "<style>", _css(), "</style>",
        '<div class="viz-root">',
        f"<h1>{title}</h1>",
        '<p class="sub">One shader source, two targets. This page and the '
        'terminal renderer draw the identical encoding; the difference panel is '
        'the headline, because the question is <b>with-MTP minus without-MTP</b>, '
        'not two magnitudes side by side. <b>decoder_borrowed</b> is where the '
        'MTP gradient arrives <em>directly</em>; it also reaches '
        '<b>decoder_other</b> through the residual stream, so that group is a '
        'control, not a null.</p>',
        '<p class="sub">The <b>treemap</b> views are the area-proportional ones: '
        'one cell per parameter tensor, <b>cell area = parameter count</b>, so a '
        '590k-element weight matrix dominates a 768-element norm because it does '
        'numerically. Each arm is drawn as its own object side by side and '
        '<b>no cross-run difference is computed</b> — under different '
        'initialisations the learned features permute, so θ<sub>A</sub> − '
        'θ<sub>B</sub> is not a meaningful object even where it is computable. '
        'A cell\'s interior is its row-norm distribution, cumulative from the '
        'starved end; a blank cell is a tensor that arm does not have.</p>',
        '<div id="nogl" style="display:none;color:#d03b3b">This browser has no '
        'WebGL2; the field panels cannot be drawn.</div>',
        '<div class="controls">',
        '<label>view <select id="viewsel"></select></label>',
        '<label>theme <select id="theme"><option value="light">light</option>'
        '<option value="dark">dark</option></select></label>',
        '<label><input type="checkbox" id="contour"> zero contour</label>',
        '<label><input type="checkbox" id="showtable"> table view</label>',
        '<button id="reset">reset step range</button>',
        '<span id="timebox" class="timebox" style="display:none">'
        '<label>step <input type="range" id="tslider" min="0" max="100" '
        'value="100"></label><span id="tlabel" class="note"></span>'
        '<label><input type="checkbox" id="twindow"> single step</label>'
        '<button id="tplay">play</button></span>',
        '<span id="groupbox" class="groups" style="display:flex">'
        '<span class="note">groups:</span><span id="groups" class="groups"></span>'
        '</span>',
        "</div>",
        '<div id="panels" class="panels"></div>',
        '<div id="readout" class="readout"></div>',
        '<div id="tableview"></div>',
        "</div>",
        "<script>window.__VIZ_VS__=", json.dumps(vs), ";",
        "window.__VIZ_FS__=", json.dumps(fs), ";",
        "window.__VIZ_PAYLOAD__=", data, ";</script>",
        "<script>", _JS, "</script>",
    ]
    html = "\n".join(parts) + "\n"
    assert_no_external_refs(html)
    return html


def write_html(path, payload, title="MTP instrumentation · parameter treemap + depth × step"):
    html = build_html(payload, title=title)
    with open(path, "w") as fh:
        fh.write(html)
    return path
