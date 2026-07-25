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


def build_payload(triptychs, hists, trajectories, group_order, focus_groups,
                  meta=None):
    """triptychs: [(metric, (fa, fb, fd), seq_norm, div_norm)]
    hists:      [(group, stat, (fa, fb, fd), seq_norm, div_norm)]
    trajectories: [views.sketch_trajectory(...) dicts]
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
function uploadAndDraw(packed, norm, w, h, view) {
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RG32F, packed.cols, packed.rows, 0,
                gl.RG, gl.FLOAT, packed.data);
  gl.viewport(0, 0, w, h);
  gl.uniform2f(uni.u_fieldSize, packed.cols, packed.rows);
  gl.uniform2f(uni.u_outSize, w, h);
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

/* ---- state ----------------------------------------------------------------- */
const S = {
  viewId: P.views[0].id,
  xlo: 0, xhi: 1,
  groups: new Set(P.groupOrder),
  contour: false,
  dark: matchMedia('(prefers-color-scheme: dark)').matches,
  hoverRow: -1, hoverCol: -1,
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

/* ---- layout ---------------------------------------------------------------- */
function render() {
  const host = document.getElementById('panels');
  const v = currentView();
  host.innerHTML = '';
  document.getElementById('groupbox').style.display =
    (v.kind === 'triptych' && v.id.startsWith('depth::')) ? '' : 'none';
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
  if (v.kind !== 'triptych' || !document.getElementById('showtable').checked) {
    el.innerHTML = ''; return;
  }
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
    S.xlo = 0; S.xhi = 1; render(); });
  window.addEventListener('resize', () => render());
  document.documentElement.setAttribute('data-theme', S.dark ? 'dark' : 'light');
  document.getElementById('theme').value = S.dark ? 'dark' : 'light';
  render();
})();
"""


def build_html(payload, title="MTP instrumentation · depth × step"):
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
        '<div id="nogl" style="display:none;color:#d03b3b">This browser has no '
        'WebGL2; the field panels cannot be drawn.</div>',
        '<div class="controls">',
        '<label>view <select id="viewsel"></select></label>',
        '<label>theme <select id="theme"><option value="light">light</option>'
        '<option value="dark">dark</option></select></label>',
        '<label><input type="checkbox" id="contour"> zero contour</label>',
        '<label><input type="checkbox" id="showtable"> table view</label>',
        '<button id="reset">reset step range</button>',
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


def write_html(path, payload, title="MTP instrumentation · depth × step"):
    html = build_html(payload, title=title)
    with open(path, "w") as fh:
        fh.write(html)
    return path
