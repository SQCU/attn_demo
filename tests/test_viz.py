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


# ==================================================================================
#  THE TREEMAP  (view 5) -- area-proportional layout, one cell per tensor
# ==================================================================================
from viz import mosaic, treemap                                    # noqa: E402

REAL_PAIR = os.path.join(ROOT, "logs", "real-pair-rows")
TM_SIZES = [(480, 300), (240, 150), (118, 73), (60, 38)]


@pytest.fixture(scope="module")
def tmview(pair):
    a, b = pair
    return views.treemap_view([a, b], "rows:drift",
                              min_area_frac=treemap.min_area_frac_for(720, 450, 400))


@pytest.fixture(scope="module")
def tm_html(tmp_path_factory, pair, tmview):
    a, b = pair
    payload = html.build_payload([], [], [], a.group_order, loader.FOCUS_GROUPS,
                                 treemaps=[tmview])
    p = tmp_path_factory.mktemp("viztm") / "tm.html"
    html.write_html(str(p), payload)
    return str(p), payload


def test_squarify_tiles_the_rect_exactly_and_in_proportion():
    rng = np.random.default_rng(11)
    for n in (1, 2, 3, 7, 40, 137):
        areas = np.exp(rng.normal(0, 2.5, size=n))
        rects = treemap.squarify(areas, (0.0, 0.0, 1.0, 1.0))
        got = np.array([(x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in rects])
        want = areas / areas.sum()
        assert abs(got.sum() - 1.0) < 1e-9, f"n={n}: the rects do not tile the rect"
        assert np.allclose(got, want, rtol=1e-6, atol=1e-9), \
            f"n={n}: cell area is not proportional to the weight"
        for i in range(n):                      # no overlap
            for j in range(i + 1, n):
                ax0, ay0, ax1, ay1 = rects[i]
                bx0, by0, bx1, by1 = rects[j]
                ox = min(ax1, bx1) - max(ax0, bx0)
                oy = min(ay1, by1) - max(ay0, by0)
                assert ox <= 1e-9 or oy <= 1e-9, f"cells {i},{j} overlap"


def test_treemap_area_is_the_parameter_count(pair):
    """The whole reason this view exists: a 590k weight matrix must dominate a
    768-element norm by the ratio of their parameter counts, not by one row each."""
    a, b = pair
    names, groups, numel = treemap.union_tensors([a, b])
    cells = treemap.plan(names, groups, numel, loader.GROUP_ORDER,
                         min_area_frac=1.0 / 400.0)
    total = sum(numel)
    assert sum(c.numel for c in cells) == total, "pooling dropped parameters"
    for c in cells:
        area = (c.rect[2] - c.rect[0]) * (c.rect[3] - c.rect[1])
        assert abs(area - c.numel / total) < 1e-6, \
            f"{c.key}: area {area:.6f} != parameter share {c.numel / total:.6f}"
    # and the depth x step view really does NOT have this property -- one row each
    fa = views.depth_step_field(a, "grad_l2")
    assert len(set(fa.row_labels)) == len(fa.row_labels)
    big = max(range(len(names)), key=lambda i: numel[i])
    small = min(range(len(names)), key=lambda i: numel[i])
    assert numel[big] > 100 * numel[small], "the fixture has no size spread to test"


def test_treemap_layout_is_deterministic_and_shared_between_arms(pair):
    a, b = pair
    v1 = views.treemap_view([a, b], "rows:drift")
    v2 = views.treemap_view([b, a], "rows:drift")
    assert [c.key for c in v1.cells] == [c.key for c in v2.cells], \
        "the layout depends on the order the arms were passed in"
    assert [c.rect for c in v1.cells] == [c.rect for c in v2.cells]
    assert [c.band for c in v1.cells] == list(range(len(v1.cells)))


def test_treemap_pools_below_the_floor_and_conserves_parameters(pair):
    a, b = pair
    coarse = views.treemap_view([a, b], "rows:drift", min_area_frac=1.0 / 20.0)
    fine = views.treemap_view([a, b], "rows:drift", min_area_frac=1.0 / 2000.0)
    assert len(coarse.cells) < len(fine.cells), \
        "a coarser floor must summarise more, not identically"
    assert treemap.min_area_frac_for(118, 73, 16) > \
        treemap.min_area_frac_for(720, 450, 16), \
        "the terminal budget must ask for a coarser floor than the browser's"
    for v in (coarse, fine):
        assert sum(c.numel for c in v.cells) == v.total_numel
        pooled = [c for c in v.cells if c.pooled]
        for c in pooled:
            assert c.label.endswith("small tensors")


def test_treemap_row_pooling_is_a_sum_over_counts(pair):
    """A pooled cell is the distribution over ALL the pooled tensors' rows, which
    is a sum of counts -- not an average of per-tensor densities."""
    a, _ = pair
    names, groups, numel = treemap.union_tensors([a])
    cells = treemap.plan(names, groups, numel, loader.GROUP_ORDER,
                         min_area_frac=1.0 / 30.0)
    pooled = [c for c in cells if c.pooled]
    assert pooled, "the fixture produced no pooled cell to test"
    c = pooled[0]
    block, why = views._pool_rows(a, c, "drift")
    assert why is None and block is not None
    idx = {n: i for i, n in enumerate(a.tensor_names)}
    counts = a.row_counts("drift")
    nrows = a.row_stat_column("drift", "n_rows")
    live = [idx[m] for m in c.members if nrows[idx[m], 0] > 0]
    want_tot = counts[live].sum(axis=0)[:, 0].cumsum() / nrows[live, 0].sum()
    assert np.allclose(block[::-1][:, 0], want_tot, rtol=1e-9, atol=1e-12)
    assert abs(block[0, 0] - 1.0) < 1e-9, "the top of a CDF band must be 1"


def test_one_d_parameters_have_no_row_axis_and_are_not_faked(pair):
    """n_rows == 0 means a 1-D parameter, which HAS no row axis.  The cell is left
    as surface rather than given a manufactured one-row histogram."""
    a, _ = pair
    ones = [i for i, s in enumerate(a.tensor_shape) if len(s) < 2]
    assert ones, "the fixture has no 1-D parameter"
    assert not a.row_axis_present("drift")[ones].any()
    c = treemap.Cell(key=a.tensor_names[ones[0]], label="x",
                     group=a.group_of(ones[0]), numel=1,
                     members=(a.tensor_names[ones[0]],), rect=(0, 0, 1, 1), band=0)
    block, why = views._pool_rows(a, c, "drift")
    assert block is None and "1-D" in why
    # but its SCALAR is real, so the scalar mode does show it
    block, why = views._pool_scalar(a, c, "drift_rel")
    assert why is None and np.all(np.isfinite(block))


def test_a_tensor_absent_from_one_arm_leaves_that_cell_blank(pair):
    """A base arm has no mtp_head.  The shared layout still holds its cell; the arm
    that lacks it draws surface, and no value is invented for it."""
    a, b = pair
    drop = [n for n in a.tensor_names if n.startswith("mtp_head")]
    assert drop, "the fixture has no mtp_head to remove"
    keep = [i for i, n in enumerate(b.tensor_names) if n not in drop]
    b2 = loader.RunTelemetry(
        name="no-mtp-head", step=b.step,
        tensor_names=tuple(b.tensor_names[i] for i in keep),
        tensor_group=b.tensor_group[keep], group_order=b.group_order,
        tensor_acc=b.tensor_acc[:, keep], tensor_numel=b.numel()[keep],
        tensor_shape=tuple(b.tensor_shape[i] for i in keep),
        row_acc=b.row_acc[:, keep], row_hist=b.row_hist[:, keep],
        row_step=b.row_step)
    v = views.treemap_view([a, b2], "rows:drift")
    cell = next(c for c in v.cells if c.key in drop)
    y0 = cell.band * v.band_rows
    assert v.panels[0][1].mask[y0:y0 + v.band_rows].any(), "the MTP arm lost its head"
    assert not v.panels[1][1].mask[y0:y0 + v.band_rows].any(), \
        "a value was manufactured for a tensor the arm does not have"


def test_no_cross_run_difference_is_offered(tmview):
    """The owner's constraint, as a test: each arm is its own object.  Under
    different initialisations the learned features permute, so theta_A - theta_B is
    not meaningful even where it is computable."""
    assert len(tmview.panels) == 2
    names = [n for n, _ in tmview.panels]
    assert not any("-" in n and "difference" in n.lower() for n in names)
    with pytest.raises(AssertionError):
        # differencing two treemap fields is refused by the same guard that
        # protects the depth x step view: identical row identity is required, and
        # here it would silently succeed -- so the view simply never builds one.
        from viz.field import difference as _d
        _d(tmview.panels[0][1], Field(values=np.zeros((3, 3))))


# --- the encoding change this view forced ------------------------------------------
def test_a_density_would_be_degenerate_at_one_pixel_but_the_cdf_is_not(pair):
    """WHY THE CELL CARRIES A CDF.  The area-average of a 64-bin density over the
    whole band is 1/64 for every cell in the model, so at the resolution where a
    cell is one pixel -- most of a treemap, all of one in a terminal -- every cell
    would be the same colour.  The cumulative fraction's band mean is an affine
    function of the distribution's mean instead, so it still says something.
    """
    a, _ = pair
    names, groups, numel = treemap.union_tensors([a])
    cells = treemap.plan(names, groups, numel, loader.GROUP_ORDER,
                         min_area_frac=1.0 / 400.0)
    dens_means, cdf_means, starved = [], [], []
    idx = {n: i for i, n in enumerate(a.tensor_names)}
    counts = a.row_counts("drift")
    nrows = a.row_stat_column("drift", "n_rows")
    edges = np.linspace(loader.ROW_HIST_LOG2_LO, loader.ROW_HIST_LOG2_HI,
                        loader.ROW_HIST_BINS + 1)
    thr = int(np.argmin(np.abs(edges[1:] - np.log2(0.2))))
    for c in cells:
        live = [idx[m] for m in c.members if m in idx and nrows[idx[m], -1] > 0]
        if not live:
            continue
        cnt = counts[live].sum(axis=0)[:, -1]
        tot = nrows[live, -1].sum()
        dens_means.append(float((cnt / tot).mean()))
        cdf = cnt.cumsum() / tot
        cdf_means.append(float(cdf.mean()))
        starved.append(float(cdf[thr]))
    dens_means = np.array(dens_means)
    assert np.allclose(dens_means, 1.0 / loader.ROW_HIST_BINS, atol=1e-12), \
        "the premise is wrong: a density's band mean is not constant"
    cdf_means, starved = np.array(cdf_means), np.array(starved)
    assert np.ptp(dens_means) < 1e-15, "a density's band mean carries no signal"
    assert np.ptp(cdf_means) > 0.02, "the CDF's band mean is degenerate too"
    assert np.corrcoef(cdf_means, starved)[0, 1] > 0.8, \
        "a one-pixel cell does not read as its starved fraction"


# --- pixel agreement, for the composite --------------------------------------------
@pytest.mark.parametrize("w,h", TM_SIZES)
def test_treemap_pixel_agreement_gl_vs_cpu(tmview, w, h):
    if not render_gl.available():
        pytest.skip("no headless GL on this machine")
    tiles = mosaic.tiles_for(tmview, w, h)
    for dark in (0, 1):
        n = Norm(**{**tmview.norm.__dict__, "dark": dark})
        for _, f in tmview.panels:
            g = mosaic.render_tiles(render_gl, f, n, tiles, w, h)
            c = mosaic.render_tiles(render_cpu, f, n, tiles, w, h)
            d = _diff(g, c)
            assert d.max() <= TOL_GL_VS_CPU_MAX, f"{w}x{h} dark={dark}: {d.max()}"
            assert (d > TOL_GL_VS_CPU_MAX).mean() <= TOL_FRAC_ABOVE_1


@pytest.mark.parametrize("w,h", TM_SIZES)
def test_treemap_pixel_agreement_browser_vs_offline(tm_html, tmview, w, h):
    """One field, one shader, one viewport per cell -- in both targets."""
    from viz import browser
    if not render_gl.available():
        pytest.skip("no headless GL on this machine")
    try:
        browser.find_chromium()
    except browser.BrowserUnavailable as exc:
        pytest.skip(str(exc))
    path, _ = tm_html
    tiles = mosaic.tiles_for(tmview, w, h)
    with browser.HtmlTarget(path) as t:
        for i, (_, f) in enumerate(tmview.panels):
            web = t.render_treemap("treemap::rows:drift", i, tmview.norm, w, h)
            gl = mosaic.render_tiles(render_gl, f, tmview.norm, tiles, w, h)
            assert _diff(web, gl).max() <= TOL_GL_VS_WEB_MAX, \
                f"panel {i} at {w}x{h}: browser vs headless GL differ by " \
                f"{_diff(web, gl).max()}"


def test_treemap_low_res_preserves_the_conclusion(pair):
    """THE HARD CASE.  The conclusion is the per-group ordering of the starved
    population, read off the RENDERED LUMINANCE of each group's cells -- so this
    tests the encoding, not the numbers.  It must survive the crush from a browser
    panel to a real terminal's pixel budget.
    """
    if not render_gl.available():
        pytest.skip("no headless GL on this machine")
    a, b = pair

    def group_luma(w, h, min_px):
        v = views.treemap_view([a, b], "rows:drift",
                               min_area_frac=treemap.min_area_frac_for(w, h, min_px))
        tiles = mosaic.tiles_for(v, w, h)
        img = mosaic.render_tiles(render_gl, v.panels[0][1], v.norm,
                                  tiles, w, h).astype(np.float64)
        lum = 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]
        surf = np.array([0.2126, 0.7152, 0.0722]) @ np.array([26, 26, 25], float)
        out = {}
        # the TILE, not the cell rect: the inter-cell gap is surface by design, and
        # including it would measure the gap policy instead of the encoding.
        for (x0, y0, x1, y1), _, c in tiles:
            out.setdefault(c.group, []).append(
                (c.numel, float(np.mean(np.abs(lum[y0:y1, x0:x1] - surf)))))
        return {g: float(np.average([l for _, l in vs],
                                    weights=[n for n, _ in vs]))
                for g, vs in out.items()}

    hi = group_luma(720, 450, 400)
    lo = group_luma(118, 73, 16)                # a real 120x40 terminal
    common = sorted(set(hi) & set(lo))
    assert len(common) >= 4
    order_hi = sorted(common, key=hi.get, reverse=True)
    order_lo = sorted(common, key=lo.get, reverse=True)
    assert order_hi[0] == order_lo[0], \
        f"the brightest (most starved) group changed under downsample: " \
        f"{order_hi} -> {order_lo}"
    assert (hi["encoder"] > hi["decoder_borrowed"]) == \
           (lo["encoder"] > lo["decoder_borrowed"]), \
        f"the planted encoder-vs-borrowed contrast flipped: {hi} -> {lo}"
    # and the cells really did get smaller, so the test is not vacuous
    assert lo["decoder_borrowed"] != hi["decoder_borrowed"]


def test_treemap_chrome_is_at_least_two_pixels(tmview):
    if not render_gl.available():
        pytest.skip("no headless GL on this machine")
    w, h = 480, 300
    img = mosaic.render_tiles(render_gl, tmview.panels[0][1], tmview.norm,
                              mosaic.tiles_for(tmview, w, h), w, h)
    out = mosaic.compose(img, tmview, dark=1, focus=loader.FOCUS_GROUPS)
    changed = np.any(out != img, axis=2)
    assert changed.any(), "treemap chrome drew nothing"
    col = changed[:, 2]
    runs = np.diff(np.flatnonzero(np.r_[True, np.diff(np.flatnonzero(col)) != 1, True]))
    assert runs.min() >= 2, "a chrome line thinner than 2px would vanish on downsample"


# --- the row family in the loader ---------------------------------------------------
def test_row_family_has_its_own_step_axis(pair):
    a, _ = pair
    assert a.has_rows and a.row_step is not None
    assert len(a.row_step) != len(a.step), \
        "the fixture must exercise a row interval that differs from tensor_acc's"
    assert set(a.row_step.tolist()) <= set(a.step.tolist())
    assert a.row_hist.shape == (len(a.row_step), len(a.tensor_names),
                                len(loader.ROW_STATS), loader.ROW_HIST_BINS)
    assert a.noise.shape[0] == len(a.noise_step) != len(a.step)


def test_align_runs_intersects_each_family_on_its_own_axis():
    a = loader.synthetic_run("a", seed=1, n_steps=40, every=10)
    b = loader.synthetic_run("b", seed=2, n_steps=20, every=10, mtp=False)
    ra, rb = loader.align_runs(a, b)
    assert np.array_equal(ra.step, rb.step)
    assert np.array_equal(ra.row_step, rb.row_step)
    assert set(ra.row_step.tolist()) <= set(a.row_step.tolist())
    assert set(ra.row_step.tolist()) <= set(b.row_step.tolist())
    assert ra.row_hist.shape[0] == len(ra.row_step)
    # two arms whose ROW records never coincide get no row family, rather than a
    # row family aligned by position -- which would compare different steps.
    c = loader.synthetic_run("c", seed=4, n_steps=20, every=20, mtp=False)
    _, rc = loader.align_runs(a, c)
    assert rc.row_step is None and rc.row_hist is None


def test_a_run_without_a_family_is_none_not_zeros(tmp_path):
    """The tinystories pair on disk has no hist, no sketch and no row family.  A
    missing family must be None -- a zero array is a measurement of zero."""
    import json as _json
    r = loader.synthetic_run("bare", seed=3, n_steps=8)
    npz = tmp_path / "b_arrays.npz"
    np.savez(npz, step=r.step, tensor_acc=r.tensor_acc.astype(np.float32))
    jl = tmp_path / "b.jsonl"
    jl.write_text(_json.dumps({
        "record": "header", "run": "bare", "group_order": list(r.group_order),
        "arrays": {"path": "b_arrays.npz", "tensor_names": list(r.tensor_names),
                   "tensor_group": [int(x) for x in r.tensor_group],
                   "tensor_numel": [int(x) for x in r.numel()],
                   "tensor_acc_columns": list(loader.ACC_COLUMNS)}}) + "\n")
    got = loader.load_run(str(jl))
    assert got.hist is None and got.sketch is None and got.row_hist is None
    assert not got.has_rows
    with pytest.raises(AssertionError, match="no row_hist"):
        got.row_counts("drift")
    with pytest.raises(AssertionError, match="no per-group histogram"):
        got.hist_field("encoder", "update_abs")
    # ... but the treemap's scalar mode works on it, which is the point
    v = views.treemap_view([got], "grad_l2")
    assert v.panels[0][1].mask.any()


def test_viz_row_constants_match_the_emitter():
    """viz/loader.py mirrors mtp_instrumentation's row constants; if the emitter
    moves a bin edge this fails here rather than mislabelling the axis."""
    try:
        import mtp_instrumentation as mi
    except Exception as exc:                    # torch not importable in this env
        pytest.skip(f"mtp_instrumentation not importable: {exc}")
    assert loader.ROW_STATS == mi.ROW_STATS
    assert loader.ROW_ACC_COLUMNS == mi.ROW_ACC_COLUMNS
    assert loader.ROW_HIST_BINS == mi.ROW_HIST_BINS
    assert loader.ROW_HIST_LOG2_LO == mi.ROW_HIST_LO
    assert loader.ROW_HIST_LOG2_HI == mi.ROW_HIST_HI
    assert loader.ROW_STARVED_FRACTION == mi.ROW_STARVED_FRACTION


# --- the HTML target ----------------------------------------------------------------
def test_treemap_html_is_self_contained_and_deterministic(tm_html, pair, tmview):
    path, payload = tm_html
    page = open(path).read()
    html.assert_no_external_refs(page)
    v = next(x for x in payload["views"] if x["kind"] == "treemap")
    assert len(v["cells"]) == len(tmview.cells)
    assert len(v["panels"]) == 2
    assert v["panels"][0]["table"][0]["value_label"] == "starved row fraction"
    a, b = pair
    def build():
        return html.build_html(html.build_payload(
            [], [], [], a.group_order, loader.FOCUS_GROUPS,
            treemaps=[views.treemap_view([a, b], "rows:drift")]))
    assert build() == build(), "the treemap page is not byte-stable"


def test_treemap_html_makes_no_requests(tm_html):
    from viz import browser
    try:
        browser.find_chromium()
    except browser.BrowserUnavailable as exc:
        pytest.skip(str(exc))
    path, _ = tm_html
    with browser.HtmlTarget(path) as t:
        assert t.errors == []
        assert t.requests == ["file://" + os.path.abspath(path)]


def test_cli_treemap_terminal_and_png(tmp_path, monkeypatch):
    from viz import cli
    monkeypatch.setenv("VIZ_TERM_PROTOCOL", "halfblock")
    args = cli.build_parser().parse_args(
        ["treemap", "--demo", "--steps", "40", "--top", "5"])
    outs = []
    for _ in range(2):
        s = io.StringIO()
        assert cli.cmd_treemap(args, out=s) == 0
        outs.append(s.getvalue())
    assert outs[0] == outs[1], "terminal treemap output is not deterministic"
    assert "area = parameter count" in outs[0] and "▀" in outs[0]
    assert "% model" in outs[0]
    env = dict(os.environ, PYTHONPATH=ROOT)
    pp = tmp_path / "tm.png"
    r = subprocess.run([sys.executable, "-m", "viz", "png", "--demo", "--steps", "40",
                        "--treemap-evidence", "--out", str(pp)],
                       cwd=ROOT, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert pp.stat().st_size > 5_000


# --- the real pair (present only when it has been fetched) --------------------------
@pytest.mark.skipif(not os.path.isdir(REAL_PAIR),
                    reason="the real tinystories pair is not on this machine; "
                           "fetch it and run viz/rows_from_checkpoints.py")
def test_real_pair_lays_out_and_the_arms_differ_in_tensor_set():
    import glob
    base = loader.load_run(glob.glob(REAL_PAIR + "/*base*/grad_groups.jsonl")[0],
                           name="base")
    mtp = loader.load_run(glob.glob(REAL_PAIR + "/*mtp*/grad_groups.jsonl")[0],
                          name="mtp")
    assert len(mtp.tensor_names) != len(base.tensor_names), \
        "the arms are supposed to differ: only the MTP arm has an mtp_head"
    v = views.treemap_view([mtp, base], "rows:drift",
                           min_area_frac=treemap.min_area_frac_for(720, 450, 400))
    assert sum(c.numel for c in v.cells) == v.total_numel
    head = [c for c in v.cells if c.group == "mtp_head"]
    assert head, "the shared layout dropped the group only one arm has"
    y0 = head[0].band * v.band_rows
    assert v.panels[0][1].mask[y0:y0 + v.band_rows].any()
    assert not v.panels[1][1].mask[y0:y0 + v.band_rows].any()
    # the committed ground truth this instrument reproduces: a real run has a
    # starved row population, and it is not the same in every group
    tab = views.treemap_cell_table(v, 0)
    frac = {r["key"]: r["value"] for r in tab if np.isfinite(r["value"])}
    assert max(frac.values()) > 0.05, \
        "no starved population anywhere in a real run is not credible"
