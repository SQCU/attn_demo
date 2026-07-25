"""Tests for viz/ -- the two-target visualisation layer.

The load-bearing test is `test_pixel_agreement_*`: one shader source rendered to
two targets is only a real architecture if the two targets are CHECKED to produce
the same pixels.  Without that check you have two renderers that drift, which is
the thing this design exists to prevent.

Tolerances actually achieved on this machine (Apple M-series, GL 4.1 Metal vs
Chromium/ANGLE WebGL2, and numpy float64 vs GLSL float32):

    headless GL  vs  browser WebGL2   max channel diff 0     (bit-identical)
    headless GL  vs  numpy reference  max channel diff 1/255, 0 px above 1
    with the zero contour ON and an aggressive downsample, the hairline moves by
    at most one pixel: <= 0.5% of pixels differ, asserted separately.

These are stated as constants below, not as prose, so a regression is a failure.
"""

import io
import os
import subprocess
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from viz import chrome, html, lines, loader, render_cpu, render_gl, shader, terminal, views
from viz.field import Field, Norm, difference, resample_area
from viz.shader import MODE_DIVERGING, MODE_SEQUENTIAL

# --- the stated tolerances --------------------------------------------------------
TOL_GL_VS_WEB_MAX = 0          # bit-identical
TOL_GL_VS_CPU_MAX = 1          # one 8-bit level
TOL_FRAC_ABOVE_1 = 0.0         # no pixel may differ by more than one level
TOL_CONTOUR_FRAC = 0.005       # hairline may move; 0.5% of pixels, stated

SIZES = [(240, 64), (720, 200), (118, 50), (60, 24)]

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


@pytest.fixture(scope="module")
def pair():
    return loader.align_runs(*loader.synthetic_pair(n_steps=240))


@pytest.fixture(scope="module")
def tri(pair):
    a, b = pair
    return views.triptych(a, b, "grad_l2", dark=1)


@pytest.fixture(scope="module")
def built_html(tmp_path_factory, pair):
    a, b = pair
    tris = [(m,) + views.triptych(a, b, m, dark=1) for m in ("grad_l2", "drift_rel")]
    hists = [("decoder_borrowed", "update_abs")
             + views.hist_triptych(a, b, "decoder_borrowed", "update_abs", dark=1)]
    trajs = [views.sketch_trajectory(a, b, g, "update") for g in loader.FOCUS_GROUPS]
    payload = html.build_payload(tris, hists, trajs, a.group_order,
                                 loader.FOCUS_GROUPS)
    p = tmp_path_factory.mktemp("viz") / "t.html"
    html.write_html(str(p), payload)
    return str(p), payload


def _diff(a, b):
    return np.abs(a.astype(np.int32) - b.astype(np.int32))


# ==================================================================================
#  the single source
# ==================================================================================
def test_one_shader_body_two_dialects():
    """Below the preamble the two targets compile byte-identical source."""
    body = shader.encoding_body()
    es = shader.fragment_source("es300")
    gl = shader.fragment_source("gl410")
    assert es.endswith(body) and gl.endswith(body)
    assert es[:-len(body)].startswith("#version 300 es")
    assert gl[:-len(body)].startswith("#version 410 core")
    # the palette really is substituted, not duplicated
    from viz import palette
    for h in palette.BLUE_RAMP + palette.RED_RAMP:
        r, g, b = palette.hex_to_rgb(h)
        assert f"vec3({r:.9f},{g:.9f},{b:.9f})" in body
    with open(shader.GLSL_PATH) as fh:
        raw = fh.read()
    code = "\n".join(ln for ln in raw.splitlines() if not ln.lstrip().startswith("//"))
    assert "#version" not in code, "encoding.glsl must not pin a dialect"
    assert "precision " not in code, "precision belongs in the preamble, not the body"


def test_html_inlines_the_same_shader_body(built_html):
    path, _ = built_html
    with open(path) as fh:
        page = fh.read()
    import json as _json
    body = shader.encoding_body()
    # the body is embedded as a JSON string literal
    assert _json.dumps(body)[1:-1][:400] in page


# ==================================================================================
#  THE pixel-agreement tests
# ==================================================================================
@pytest.mark.parametrize("w,h", SIZES)
@pytest.mark.parametrize("mode", ["seq", "div"])
def test_pixel_agreement_gl_vs_cpu(tri, mode, w, h):
    (fa, fb, fd), seq, div = tri
    if not render_gl.available():
        pytest.skip("no headless GL on this machine")
    f, n = (fa, seq) if mode == "seq" else (fd, div)
    for dark in (0, 1):
        n2 = Norm(**{**n.__dict__, "dark": dark})
        d = _diff(render_gl.render(f, n2, w, h), render_cpu.render(f, n2, w, h))
        assert d.max() <= TOL_GL_VS_CPU_MAX, \
            f"{mode} {w}x{h} dark={dark}: max {d.max()} > {TOL_GL_VS_CPU_MAX}"
        assert (d > TOL_GL_VS_CPU_MAX).mean() <= TOL_FRAC_ABOVE_1


@pytest.mark.parametrize("w,h", SIZES)
def test_pixel_agreement_browser_vs_offline(built_html, tri, w, h):
    """THE test: the HTML target's WebGL2 vs the terminal target's headless GL."""
    from viz import browser
    if not render_gl.available():
        pytest.skip("no headless GL on this machine")
    try:
        browser.find_chromium()
    except browser.BrowserUnavailable as exc:
        pytest.skip(str(exc))
    path, _ = built_html
    (fa, fb, fd), seq, div = tri
    with browser.HtmlTarget(path) as t:
        for key, f, n in (("grad_l2::with", fa, seq), ("grad_l2::diff", fd, div)):
            web = t.render_field(key, n, w, h)
            gl = render_gl.render(f, n, w, h)
            cpu = render_cpu.render(f, n, w, h)
            assert _diff(web, gl).max() <= TOL_GL_VS_WEB_MAX, \
                f"{key} {w}x{h}: browser vs headless GL differ by " \
                f"{_diff(web, gl).max()}"
            assert _diff(web, cpu).max() <= TOL_GL_VS_CPU_MAX


def test_pixel_agreement_with_contour_stated_separately(tri):
    """The zero contour is the one hairline; its tolerance is looser and named."""
    if not render_gl.available():
        pytest.skip("no headless GL on this machine")
    (_, _, fd), _, div = tri
    n = Norm(**{**div.__dict__, "contour": 1})
    for (w, h) in SIZES:
        d = _diff(render_gl.render(fd, n, w, h), render_cpu.render(fd, n, w, h))
        assert (d > 1).mean() <= TOL_CONTOUR_FRAC, \
            f"contour {w}x{h}: {(d > 1).mean():.4f} of pixels disagree"


def test_view_subrect_agrees_too(tri):
    """Brushing the step axis must not desynchronise the targets."""
    if not render_gl.available():
        pytest.skip("no headless GL on this machine")
    (fa, _, _), seq, _ = tri
    for view in [(0.0, 0.0, 0.25, 1.0), (0.4, 0.2, 0.9, 0.8), (0.97, 0.0, 1.0, 1.0)]:
        d = _diff(render_gl.render(fa, seq, 300, 120, view=view),
                  render_cpu.render(fa, seq, 300, 120, view=view))
        assert d.max() <= TOL_GL_VS_CPU_MAX, f"view {view}: max {d.max()}"


# ==================================================================================
#  prefiltering / low-res legibility  (TASK 2)
# ==================================================================================
def test_downsample_is_area_average_not_nearest():
    """The shader's box filter must match an independent numpy area-average.

    A nearest-sampled version of the same field is checked to be measurably
    DIFFERENT, so this test cannot pass by both sides being nearest.
    """
    if not render_gl.available():
        pytest.skip("no headless GL on this machine")
    rng = np.random.default_rng(3)
    v = np.exp(rng.normal(-6, 2, size=(120, 480)))
    f = Field(values=v)
    n = Norm(mode=MODE_SEQUENTIAL, lo=np.log2(v.min()), hi=np.log2(v.max()),
             floor=v.min() / 16, dark=1)
    ow, oh = 60, 30
    img = render_gl.render(f, n, ow, oh)
    ref_v, ref_m = resample_area(f.values, f.mask, oh, ow)
    ref = render_cpu.render(Field(values=ref_v, mask=ref_m), n, ow, oh)
    assert _diff(img, ref).max() <= 2, \
        "the shader's in-fragment box filter disagrees with an area-average"
    near = f.values[np.floor((np.arange(oh) + 0.5) / oh * 120).astype(int)][
        :, np.floor((np.arange(ow) + 0.5) / ow * 480).astype(int)]
    near_img = render_cpu.render(Field(values=near), n, ow, oh)
    assert _diff(img, near_img).mean() > 3.0, \
        "area-average and nearest produced the same image; the test is vacuous"


def test_low_res_preserves_the_conclusion(pair):
    """A conclusion read off the full-res difference field must survive the crush
    to a terminal cell grid.

    The conclusion under test is the ORDERING of |with - without| across groups,
    which is what the plot is for.  It is measured on the rendered LUMINANCE, not
    on the numbers, so this really does test the encoding.
    """
    if not render_gl.available():
        pytest.skip("no headless GL on this machine")
    a, b = pair
    (_, _, fd), _, div = views.triptych(a, b, "grad_l2", dark=1)
    spans = views.group_row_spans(fd)

    def group_luma(w, h):
        img = render_gl.render(fd, div, w, h).astype(np.float64)
        lum = 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]
        surf = np.array([0.2126, 0.7152, 0.0722]) @ np.array(
            [26, 26, 25], dtype=float)      # SURFACE_DARK #1a1a19
        out = {}
        n = fd.shape[0]
        for g, i0, i1 in spans:
            y0 = int(round(i0 / n * h))
            y1 = max(y0 + 1, int(round((i1 + 1) / n * h)))
            out[g] = float(np.mean(np.abs(lum[y0:y1] - surf)))
        return out

    hi = group_luma(720, 200)
    lo = group_luma(118, 50)            # a real 120x40 terminal's pixel budget
    order_hi = sorted(hi, key=hi.get, reverse=True)
    order_lo = sorted(lo, key=lo.get, reverse=True)
    assert order_hi[0] == order_lo[0], (
        f"the strongest-difference group changed under downsample: "
        f"{order_hi} -> {order_lo}")
    # and the borrowed/other contrast -- the actual experiment -- keeps its sign
    assert (hi["decoder_borrowed"] > hi["decoder_other"]) == \
           (lo["decoder_borrowed"] > lo["decoder_other"]), \
        f"borrowed-vs-other flipped under downsample: {hi} -> {lo}"


def test_luminance_carries_magnitude_in_both_modes_and_arms():
    """The legibility invariant: |luminance - surface| is monotone in |value|.

    This is what makes the encoding survive greyscale, CVD, and a terminal.  It
    is checked on BOTH diverging arms so neither sign looks stronger than the
    other at equal magnitude.
    """
    if not render_gl.available():
        pytest.skip("no headless GL on this machine")

    from viz.palette import (SURFACE_DARK, SURFACE_LIGHT, hex_to_rgb,
                             oklab_lightness)

    def L(img):
        return oklab_lightness(img.astype(np.float64) / 255.0)

    for dark in (0, 1):
        surf = oklab_lightness(hex_to_rgb(SURFACE_DARK if dark else SURFACE_LIGHT))
        t = np.linspace(0, 1, 128)
        seq = Field(values=(2.0 ** (-20 + 20 * t))[None, :])
        n = Norm(mode=MODE_SEQUENTIAL, lo=-20, hi=0, floor=2.0 ** -24, dark=dark)
        d = np.abs(L(render_gl.render(seq, n, 128, 1))[0] - surf)
        assert np.all(np.diff(d) >= -0.004), f"sequential not monotone, dark={dark}"
        assert d[-1] - d[0] > 0.30, "the ramp barely moves in lightness"
        for sign in (+1, -1):
            v = sign * (10.0 ** (-6 + 6 * t))
            nd = Norm(mode=MODE_DIVERGING, hi=1.0, linthresh=1e-6, dark=dark)
            d = np.abs(L(render_gl.render(Field(values=v[None, :]), nd, 128, 1))[0]
                       - surf)
            assert np.all(np.diff(d) >= -0.004), \
                f"diverging arm {sign:+d} not monotone, dark={dark}"
        # both arms must reach the SAME perceptual lightness at equal |v|
        nd = Norm(mode=MODE_DIVERGING, hi=1.0, linthresh=1e-6, dark=dark)
        lp = L(render_gl.render(Field(values=np.array([[0.5]])), nd, 4, 4))[0, 0]
        lm = L(render_gl.render(Field(values=np.array([[-0.5]])), nd, 4, 4))[0, 0]
        assert abs(lp - lm) < 0.01, \
            f"diverging arms are not lightness-mirrored: L {lp:.4f} vs {lm:.4f}"


# ==================================================================================
#  the terminal target
# ==================================================================================
def test_protocol_detection_both_paths():
    """The fallback path is exercised, not just assumed."""
    class NotATty(io.StringIO):
        def isatty(self):
            return False

    class ATty(io.StringIO):
        def isatty(self):
            return True

    assert terminal.detect_protocol(NotATty(), env={}) == terminal.HALFBLOCK
    assert terminal.detect_protocol(ATty(), env={}, allow_query=False) \
        == terminal.HALFBLOCK
    assert terminal.detect_protocol(NotATty(), env={"VIZ_TERM_PROTOCOL": "kitty"}) \
        == terminal.KITTY
    assert terminal.detect_protocol(ATty(), env={"VIZ_TERM_PROTOCOL": "halfblock"}) \
        == terminal.HALFBLOCK
    # a terminal that lies about $TERM is not believed
    assert terminal.detect_protocol(NotATty(), env={"TERM": "xterm-kitty"}) \
        == terminal.HALFBLOCK
    # querying a non-tty never raises and never hangs
    assert terminal.query_kitty(NotATty(), timeout=0.05) is False


def test_kitty_payload_is_wellformed():
    img = np.zeros((8, 16, 3), np.uint8)
    img[:4] = (255, 0, 0)
    esc = terminal.kitty_escape(img)
    assert esc.startswith("\x1b_Ga=T,f=100,m=")
    assert esc.rstrip("\n").endswith("\x1b\\")
    assert esc.count("\x1b_G") == esc.count("\x1b\\")
    assert esc.rstrip("\n").split(";")[-2].endswith("m=0") or "m=0;" in esc
    # PNG payload, and byte-identical across calls -- no timestamp
    assert terminal.kitty_escape(img) == esc


def test_halfblock_is_two_pixels_per_cell_and_truecolor():
    img = np.zeros((6, 5, 3), np.uint8)
    img[0] = (10, 20, 30)
    img[1] = (40, 50, 60)
    txt = terminal.halfblock_text(img)
    rows = txt.rstrip("\n").split("\n")
    assert len(rows) == 3, "one text row must carry two image rows"
    assert "\x1b[38;2;10;20;30m" in rows[0] and "\x1b[48;2;40;50;60m" in rows[0]
    assert rows[0].count("▀") == 5
    # odd height is padded, not truncated
    assert len(terminal.halfblock_text(np.zeros((5, 5, 3), np.uint8))
               .rstrip("\n").split("\n")) == 3


def test_render_to_terminal_dispatches_both_ways():
    img = np.zeros((4, 8, 3), np.uint8)
    for proto, marker in ((terminal.KITTY, "\x1b_G"), (terminal.HALFBLOCK, "▀")):
        s = io.StringIO()
        used = terminal.render_to_terminal(img, stream=s, protocol=proto)
        assert used == proto and marker in s.getvalue()


def test_pixel_budget_matches_the_cell_grid():
    assert terminal.pixel_budget(terminal.HALFBLOCK, cells=(120, 40)) == (118, 76)
    w, h = terminal.pixel_budget(terminal.KITTY, cells=(120, 40))
    assert w > 118 and h > 76


# ==================================================================================
#  the HTML target
# ==================================================================================
def test_html_has_no_external_references(built_html):
    path, _ = built_html
    with open(path) as fh:
        page = fh.read()
    html.assert_no_external_refs(page)
    for tok in ("http://", "https://", "//cdn", "fetch(", "XMLHttpRequest",
                "<script src", "<link "):
        assert tok not in page, f"{tok!r} present in the self-contained output"


def test_html_makes_no_requests_when_opened(built_html):
    from viz import browser
    try:
        browser.find_chromium()
    except browser.BrowserUnavailable as exc:
        pytest.skip(str(exc))
    path, _ = built_html
    with browser.HtmlTarget(path) as t:
        assert t.errors == []
        assert t.requests == ["file://" + os.path.abspath(path)], \
            f"page requested {t.requests}"


def test_html_build_is_deterministic(pair):
    a, b = pair
    def build():
        tris = [("grad_l2",) + views.triptych(a, b, "grad_l2", dark=1)]
        trajs = [views.sketch_trajectory(a, b, "decoder_borrowed", "update")]
        return html.build_html(html.build_payload(tris, [], trajs, a.group_order,
                                                  loader.FOCUS_GROUPS))
    assert build() == build(), "HTML output is not byte-stable across builds"
    assert "20" + "26-" not in build(), "a date leaked into the output"


def test_html_carries_every_view(built_html):
    _, payload = built_html
    kinds = {v["kind"] for v in payload["views"]}
    assert kinds == {"triptych", "trajectories"}
    ids = [v["id"] for v in payload["views"]]
    assert any(i.startswith("depth::") for i in ids)
    assert any(i.startswith("hist::") for i in ids)
    assert "sketch" in ids
    for v in payload["views"]:
        if v["kind"] == "triptych":
            assert len(v["panels"]) == 3
            assert payload["norms"][v["seqNorm"]]["mode"] == MODE_SEQUENTIAL
            assert payload["norms"][v["divNorm"]]["mode"] == MODE_DIVERGING


# ==================================================================================
#  loader / views semantics
# ==================================================================================
def test_synthetic_shape_matches_the_documented_interface():
    r = loader.synthetic_run("x", seed=1, n_steps=40)
    n_ten, n_grp = len(r.tensor_names), len(r.group_order)
    assert r.tensor_acc.shape == (40, n_ten, len(loader.ACC_COLUMNS))
    assert r.hist.shape == (40, n_grp, len(loader.HIST_STATS), loader.HIST_BINS)
    assert r.sketch.shape == (40, n_grp, len(loader.SKETCH_STATS), loader.SKETCH_DIM)
    assert r.metric("grad_l2").shape == (n_ten, 40)
    for m in loader.METRICS:
        v = r.metric(m)
        assert np.all(np.isfinite(v)), f"{m} produced non-finite values"


def test_load_run_reads_the_documented_layout(tmp_path):
    """The adapter is exercised against a file in the assumed format."""
    import json
    r = loader.synthetic_run("wired", seed=5, n_steps=12)
    npz = tmp_path / "run_arrays.npz"
    np.savez(npz, step=r.step, tensor_acc=r.tensor_acc.astype(np.float32),
             hist=r.hist.astype(np.float32), sketch=r.sketch.astype(np.float32))
    header = {
        "record": "header", "run": "wired", "group_order": list(r.group_order),
        "borrow_layers": list(r.borrow_layers),
        "arrays": {"path": "run_arrays.npz",
                   "tensor_names": list(r.tensor_names),
                   "tensor_group": [int(x) for x in r.tensor_group],
                   "tensor_acc_columns": list(loader.ACC_COLUMNS),
                   "hist_stats": list(loader.HIST_STATS),
                   "hist_log2_lo": list(loader.HIST_LOG2_LO),
                   "hist_log2_hi": list(loader.HIST_LOG2_HI),
                   "sketch_stats": list(loader.SKETCH_STATS)}}
    jl = tmp_path / "run.jsonl"
    jl.write_text(json.dumps(header) + "\n")
    got = loader.load_run(str(jl))
    assert got.tensor_names == r.tensor_names
    assert np.allclose(got.metric("grad_l2"), r.metric("grad_l2"), rtol=1e-5)
    # and it refuses a header without the arrays block rather than half-working
    jl2 = tmp_path / "bad.jsonl"
    jl2.write_text(json.dumps({"record": "header", "group_order": []}) + "\n")
    with pytest.raises(AssertionError, match="no header..arrays.. block"):
        loader.load_run(str(jl2))


def test_align_runs_intersects_on_step_not_position():
    a = loader.synthetic_run("a", seed=1, n_steps=20, every=10)
    b = loader.synthetic_run("b", seed=2, n_steps=20, every=20, mtp=False)
    ra, rb = loader.align_runs(a, b)
    assert np.array_equal(ra.step, rb.step)
    assert set(ra.step.tolist()) <= set(a.step.tolist())
    assert set(ra.step.tolist()) <= set(b.step.tolist())


def test_focus_groups_are_first(pair):
    a, b = pair
    (fa, _, fd), _, _ = views.triptych(a, b, "grad_l2")
    spans = views.group_row_spans(fd)
    assert [g for g, _, _ in spans][:2] == list(loader.FOCUS_GROUPS), \
        "decoder_borrowed / decoder_other must be where the eye lands first"


def test_difference_uses_the_intersection_mask():
    a = Field(values=np.array([[1.0, 2.0, np.nan]]))
    b = Field(values=np.array([[0.5, np.nan, 3.0]]))
    d = difference(a, b)
    assert np.isclose(d.values[0, 0], 0.5)
    assert not d.mask[0, 1] and not d.mask[0, 2], \
        "a difference was manufactured where one arm was silent"


def test_triptych_shares_the_magnitude_scale_but_not_the_diff_scale(tri):
    (_, _, _), seq, div = tri
    assert seq.mode == MODE_SEQUENTIAL and div.mode == MODE_DIVERGING
    assert div.hi > 0 and 0 < div.linthresh <= div.hi * 0.5


def test_sketch_projection_is_shared_and_fixed(pair):
    a, b = pair
    q1 = views.sketch_basis(64)
    q2 = views.sketch_basis(64)
    assert np.array_equal(q1, q2), "the 2D projection must be fixed, not re-fitted"
    assert np.allclose(q1.T @ q1, np.eye(2), atol=1e-10)
    t = views.sketch_trajectory(a, b, "decoder_borrowed", "update")
    assert t["with"]["xy"].shape == (a.n_steps, 2)
    # the planted effect: MTP gradient arrives DIRECTLY at the borrowed blocks, so
    # their arms separate much more than the non-borrowed control's
    other = views.sketch_trajectory(a, b, "decoder_other", "update")
    assert t["separation"] > 3 * other["separation"], \
        f"borrowed {t['separation']:.4g} vs other {other['separation']:.4g}"


def test_hist_field_is_bins_by_steps(pair):
    a, _ = pair
    f = views.hist_field(a, "decoder_borrowed", "update_abs")
    assert f.shape == (loader.HIST_BINS, a.n_steps)
    col = f.values[:, 0]
    assert abs(np.nansum(col) - 1.0) < 1e-9, "histogram columns must be densities"


def test_chrome_is_at_least_two_pixels_and_only_chrome_ink(tri):
    (_, _, fd), _, div = tri
    if not render_gl.available():
        pytest.skip("no headless GL on this machine")
    img = render_gl.render(fd, div, 200, 80)
    out = chrome.compose(img, fd, dark=1, focus=loader.FOCUS_GROUPS)
    changed = np.any(out != img, axis=2)
    assert changed.any(), "chrome drew nothing"
    runs = np.diff(np.flatnonzero(np.r_[True, np.diff(
        np.flatnonzero(changed[:, 60])) != 1, True]))
    assert runs.min() >= 2, "a chrome line thinner than 2px would vanish on downsample"


# ==================================================================================
#  end to end
# ==================================================================================
def test_cli_show_runs_and_is_deterministic(monkeypatch):
    from viz import cli
    monkeypatch.setenv("VIZ_TERM_PROTOCOL", "halfblock")
    args = cli.build_parser().parse_args(
        ["show", "--demo", "--steps", "60", "--metrics", "grad_l2"])
    outs = []
    for _ in range(2):
        s = io.StringIO()
        assert cli.cmd_show(args, out=s) == 0
        outs.append(s.getvalue())
    assert outs[0] == outs[1], "terminal output is not deterministic"
    assert len(outs[0]) > 5000 and "▀" in outs[0]
    assert "median |with - without| by group" in outs[0]


def test_cli_html_and_png_end_to_end(tmp_path):
    env = dict(os.environ, PYTHONPATH=ROOT)
    hp = tmp_path / "v.html"
    pp = tmp_path / "v.png"
    for cmd in (["html", "--demo", "--steps", "60", "--metrics", "grad_l2",
                 "--out", str(hp)],
                ["png", "--demo", "--steps", "60", "--metrics", "grad_l2",
                 "--out", str(pp)]):
        r = subprocess.run([sys.executable, "-m", "viz"] + cmd, cwd=ROOT, env=env,
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
    assert hp.stat().st_size > 50_000 and pp.stat().st_size > 5_000
    html.assert_no_external_refs(hp.read_text())
    first = hp.read_bytes()
    subprocess.run([sys.executable, "-m", "viz", "html", "--demo", "--steps", "60",
                    "--metrics", "grad_l2", "--out", str(hp)],
                   cwd=ROOT, env=env, check=True, capture_output=True)
    assert hp.read_bytes() == first, "rebuilding churned the file"


def test_trajectory_raster_is_nonempty_and_deterministic(pair):
    a, b = pair
    t = views.sketch_trajectory(a, b, "decoder_borrowed", "update")
    img = lines.draw_trajectory(t, 160, 60, dark=1)
    assert img.shape == (60, 160, 3)
    surf = np.array([26, 26, 25], np.uint8)
    assert np.any(np.any(img != surf, axis=2)), "nothing was drawn"
    assert np.array_equal(img, lines.draw_trajectory(t, 160, 60, dark=1))
