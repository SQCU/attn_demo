"""Drive the HTML target's WebGL2 renderer from python, for the agreement test.

This is test/inspection infrastructure, not part of the visualisation.  It exists
because the claim "the two targets produce the same image" is only worth
something if it is CHECKED against a real browser running the real page, rather
than against a mock.

Playwright ships its own chromium; if the exact build it wants is absent, any
chromium on the machine is accepted via $VIZ_CHROMIUM or the ms-playwright cache,
because the thing under test is the shader, not the browser build number.  Every
launch is --headless with SwiftShader allowed, so this works with no display.
"""

import base64
import glob
import os

import numpy as np

_LAUNCH_ARGS = ["--use-gl=angle", "--enable-unsafe-swiftshader",
                "--disable-lcd-text", "--force-device-scale-factor=1"]


class BrowserUnavailable(RuntimeError):
    pass


def find_chromium():
    p = os.environ.get("VIZ_CHROMIUM")
    if p and os.path.exists(p):
        return p
    try:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as pw:
            want = pw.chromium.executable_path
        if os.path.exists(want):
            return want
    except Exception:
        pass
    roots = [os.path.expanduser("~/Library/Caches/ms-playwright"),
             os.path.expanduser("~/.cache/ms-playwright")]
    cands = []
    for r in roots:
        cands += glob.glob(os.path.join(r, "chromium-*/chrome-*/*.app/Contents/MacOS/*"))
        cands += glob.glob(os.path.join(r, "chromium-*/chrome-*/chrome"))
        cands += glob.glob(os.path.join(r, "chromium_headless_shell-*/*/headless_shell"))
    cands = [c for c in cands if os.path.isfile(c) and os.access(c, os.X_OK)]
    if not cands:
        raise BrowserUnavailable(
            "no chromium found; set $VIZ_CHROMIUM or run "
            "`/tmp/torchvenv/bin/python -m playwright install chromium`")
    return sorted(cands)[-1]


class HtmlTarget:
    """Open a built HTML file and render fields through ITS WebGL2 path."""

    def __init__(self, html_path, exe=None):
        from playwright.sync_api import sync_playwright
        self._pw = sync_playwright().start()
        self._browser = self._pw.chromium.launch(
            executable_path=exe or find_chromium(), args=_LAUNCH_ARGS)
        self._page = self._browser.new_page()
        self._errors = []
        self._page.on("pageerror", lambda e: self._errors.append(str(e)))
        self._requests = []
        self._page.on("request", lambda r: self._requests.append(r.url))
        self._page.goto("file://" + os.path.abspath(html_path))
        self._page.wait_for_function("window.__vizRenderField !== undefined",
                                     timeout=20000)
        assert not self._errors, f"page errors on load: {self._errors}"

    @property
    def requests(self):
        """Every URL the page asked for.  Should be exactly the file:// itself."""
        return list(self._requests)

    @property
    def errors(self):
        return list(self._errors)

    def webgl_info(self):
        return self._page.evaluate(
            "() => {const c=document.createElement('canvas');"
            "const g=c.getContext('webgl2');"
            "return g ? [g.getParameter(g.VERSION), g.getParameter(g.RENDERER)] : null;}")

    def render_field(self, key, norm, w, h, view=(0.0, 0.0, 1.0, 1.0), rows=None):
        """-> (h, w, 3) uint8, row 0 at the TOP.  Same contract as render_gl."""
        payload = {"mode": int(norm.mode), "lo": float(norm.lo), "hi": float(norm.hi),
                   "linthresh": float(norm.linthresh), "floor": float(norm.floor),
                   "dark": int(norm.dark), "contour": int(norm.contour),
                   "contourPx": float(norm.contour_px)}
        b64 = self._page.evaluate(
            "([k,n,w,h,v,r]) => window.__vizRenderField(k,n,w,h,v,r)",
            [key, payload, int(w), int(h), list(view), rows])
        assert not self._errors, f"page errors while rendering: {self._errors}"
        buf = np.frombuffer(base64.b64decode(b64), dtype=np.uint8)
        return buf.reshape(int(h), int(w), 3)

    def render_treemap(self, view_id, panel_index, norm, w, h, xview=(0.0, 1.0),
                       gap=1):
        """-> (h, w, 3) uint8.  The COMPOSITE, not one cell: same layout, same gap
        rule, same surface fill as viz/mosaic.py, so the agreement claim covers the
        whole picture and not just the shader."""
        payload = {"mode": int(norm.mode), "lo": float(norm.lo), "hi": float(norm.hi),
                   "linthresh": float(norm.linthresh), "floor": float(norm.floor),
                   "dark": int(norm.dark), "contour": int(norm.contour),
                   "contourPx": float(norm.contour_px)}
        b64 = self._page.evaluate(
            "([v,i,n,w,h,x,g]) => window.__vizRenderTreemap(v,i,n,w,h,x,g)",
            [view_id, int(panel_index), payload, int(w), int(h),
             [float(xview[0]), float(xview[1])], int(gap)])
        assert not self._errors, f"page errors while rendering: {self._errors}"
        buf = np.frombuffer(base64.b64decode(b64), dtype=np.uint8)
        return buf.reshape(int(h), int(w), 3)

    def close(self):
        try:
            self._browser.close()
        finally:
            self._pw.stop()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def compare(a, b):
    """-> dict of the agreement numbers the report quotes."""
    a = a.astype(np.int32)
    b = b.astype(np.int32)
    assert a.shape == b.shape, f"{a.shape} vs {b.shape}"
    d = np.abs(a - b)
    return {"max": int(d.max()), "mean": float(d.mean()),
            "frac_gt_1": float((d > 1).mean()), "frac_gt_2": float((d > 2).mean()),
            "n_px": int(a.shape[0] * a.shape[1])}
