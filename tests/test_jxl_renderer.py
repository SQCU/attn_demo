"""degeneracy guard for the JPEG XL image corpus (data/prepare_tinystories_jxl.py).

WHAT THIS EXISTS TO CATCH. the first version of the renderer this replaces typeset every
snippet with one rigid layout -- 6pt cmtt, 7pt leading, origin pinned to the top of a
128x30pt page. measured over 10000 real samples that produced:

    rows 0-5, 11-12, 18-19, 25-29   blank in 100.00% of samples   (15 of 30 rows)
    fraction of image tokens == 0   0.7659
    per-page ink fraction           mean 0.0959, std 0.0034   (effectively a constant)

three quarters of the decoder target was one constant token on a fixed vertical template,
and a downstream auxiliary-objective study anchored on rows that are blank in every sample
-- so it measured nothing. nothing noticed, because every assertion in the prepare script
was about the MEAN ink fraction, which was healthy.

WHAT CHANGED, AND WHAT DID NOT. the corpus is now continuous-tone RGB at 256x128, JPEG XL
at quality 90, and the q90 decode is the image. so the checks are on the TEXT COVERAGE
(recorded as `text_row_ink`), not on the final pixels. that is deliberate and it is the
only way the check keeps its teeth: with a full-bleed checkerboard under the glyphs every
raster row carries signal trivially, so a row-variance check on the decoded image would
pass a corpus whose text was pinned to a fixed template. the row check must be a statement
about the GLYPHS.

  * MAX_ROW_BLANK_FRAC -- no raster row may be textless in more than this fraction of a
    stratum's samples. this is the check with teeth: the old corpus scored 1.0000 on 15
    rows.
  * MIN_INK_STD -- per-page mean coverage must be a distribution, not a constant.
  * STRATIFIED BY BOTH ARM AND TYPEFACE, never pooled-only. a pooled number cannot see a
    stratum that is itself rigid: three healthy strata average a fourth rigid one into
    invisibility. the specification asks for "no row blank in 100% of samples, within each
    arm and each typeface, not merely pooled", and that is what is asserted.
  * when the npz carries decoded pixels, each stratum is additionally checked for actual
    tonal content, which is what catches an arm that composites to a flat page.

no fixture is committed and no render box is required: the tests build synthetic corpora,
one degenerate and one healthy, and assert the checker separates them. to run the
identical check against a real npz:

    python tests/test_jxl_renderer.py data/tinystories_jxl/pairs.npz

or set TS_PAIRS_NPZ=<path> and the pytest run will include it.
"""
import importlib.util
import json
import os
import pathlib
import sys

import numpy as np
import pytest

REPO = pathlib.Path(__file__).resolve().parent.parent
PAGE_W, PAGE_H = 256, 128

# ---- the stated thresholds ----------------------------------------------------------
MAX_ROW_BLANK_FRAC = 0.95   # measured on the current corpus: 0.63 pooled, 0.84 worst
                            # typeface/row, 0.67 worst arm/row. the old corpus: 1.000 on
                            # 15 of 30 rows.
MIN_INK_STD = 0.008         # per-page mean glyph coverage. measured 0.016 (worst
                            # typeface) to 0.061 (per arm). NOTE the units changed with
                            # the pipeline: coverage is fractional now, where the old
                            # 1-bit raster counted a half-covered pixel as a whole one, so
                            # the numbers are ~2x smaller than the old 0.0514 for the same
                            # amount of layout variety. the old DEGENERATE corpus scored
                            # 0.0034.
MIN_STRATUM_N = 24          # below this a stratum's row statistics are noise, not a
                            # measurement; the checker says so instead of failing.
MIN_LUM_STD = 2.0           # 8-bit code values, per stratum, when pixels are present
MIN_DISTINCT_VALUES = 64    # of 256, per stratum, when pixels are present


def degeneracy_report(row_ink, ink_fraction, strata=None, img=None):
    """row_ink [N,H] bool (True = that raster row carries glyph coverage),
    ink_fraction [N] float, strata {name: (codes [N], labels)}
    -> (report dict, list of failure strings). pure numpy, no torch, no TeX, no codec."""
    row_ink = np.asarray(row_ink, bool)
    ink = np.asarray(ink_fraction, float)
    n, h = row_ink.shape
    blank = 1.0 - row_ink.mean(axis=0)
    rep = {
        "n": n, "page_rows": h,
        "row_blank_frac": blank,
        "max_row_blank_frac": float(blank.max()),
        "n_rows_always_blank": int((blank == 1.0).sum()),
        "ink_mean": float(ink.mean()), "ink_std": float(ink.std()),
    }
    fails = []
    if rep["max_row_blank_frac"] > MAX_ROW_BLANK_FRAC:
        bad = np.nonzero(blank > MAX_ROW_BLANK_FRAC)[0]
        fails.append(f"pooled: rows {bad.tolist()} are textless in more than "
                     f"{MAX_ROW_BLANK_FRAC:.0%} of samples "
                     f"(worst {rep['max_row_blank_frac']:.4f})")
    if rep["ink_std"] < MIN_INK_STD:
        fails.append(f"pooled: per-page coverage std {rep['ink_std']:.4f} < {MIN_INK_STD} "
                     f"(the pages are all the same density)")

    rep["strata"] = {}
    for sname, (codes, labels) in (strata or {}).items():
        codes = np.asarray(codes)
        rep["strata"][sname] = {}
        for ci, lab in enumerate(labels):
            m = codes == ci
            if not m.any():
                continue
            b = 1.0 - row_ink[m].mean(axis=0)
            sub = {"n": int(m.sum()), "max_row_blank_frac": float(b.max()),
                   "worst_row": int(b.argmax()),
                   "n_rows_always_blank": int((b == 1.0).sum()),
                   "ink_mean": float(ink[m].mean()), "ink_std": float(ink[m].std())}
            if img is not None:
                sel = img[m][: min(int(m.sum()), 512)]
                lum = sel.astype(np.float32).mean(-1)
                sub["lum_std"] = float(lum.reshape(len(sel), -1).std(axis=1).mean())
                sub["distinct_values"] = int(len(np.unique(sel)))
            rep["strata"][sname][str(lab)] = sub
            if sub["n"] < MIN_STRATUM_N:
                sub["note"] = "too few samples to judge"
                continue
            if sub["max_row_blank_frac"] > MAX_ROW_BLANK_FRAC:
                fails.append(
                    f"{sname} {lab}: row {sub['worst_row']} textless in "
                    f"{sub['max_row_blank_frac']:.4f} of its samples "
                    f"(a per-{sname} template that the pooled number hides)")
            if sub["ink_std"] < MIN_INK_STD:
                fails.append(f"{sname} {lab}: coverage std {sub['ink_std']:.4f} < "
                             f"{MIN_INK_STD}")
            if img is not None and sub["lum_std"] < MIN_LUM_STD:
                fails.append(f"{sname} {lab}: decoded pages are near-flat "
                             f"(mean per-page luminance std {sub['lum_std']:.2f})")
            if img is not None and sub["distinct_values"] < MIN_DISTINCT_VALUES:
                fails.append(f"{sname} {lab}: only {sub['distinct_values']} distinct "
                             f"8-bit values in the decoded pages")
    return rep, fails


def check_npz(path):
    d = np.load(path, allow_pickle=False)
    strata = {}
    if "arm" in d.files:
        strata["arm"] = (d["arm"], [str(x) for x in d["arm_names"]])
    if "font_family" in d.files:
        strata["typeface"] = (d["font_family"], [str(x) for x in d["font_family_names"]])
    return degeneracy_report(d["text_row_ink"], d["ink_fraction"], strata,
                             d["img"] if "img" in d.files else None)


# ---- synthetic corpora ---------------------------------------------------------------
def degenerate_corpus(n=512, seed=0, h=PAGE_H):
    """the OLD renderer's failure mode, reproduced at the new page height: text bands at a
    fixed pitch, every other row textless in every sample, density near-constant."""
    rng = np.random.default_rng(seed)
    ink = np.zeros((n, h), bool)
    for band in range(24, 104, 28):
        ink[:, band : band + 14] = True
    frac = 0.0959 + 0.0034 * rng.standard_normal(n)
    return ink, frac


def healthy_corpus(n=512, seed=0, h=PAGE_H):
    """a text block of random height and vertical origin per sample -- the property the
    renderer is supposed to have."""
    rng = np.random.default_rng(seed)
    ink = np.zeros((n, h), bool)
    for i in range(n):
        blk = int(rng.integers(10, h + 30))
        y = int(rng.integers(-blk // 3, h))
        y0, y1 = max(0, y), min(h, y + blk)
        if y1 > y0:
            ink[i, y0:y1] = rng.random(y1 - y0) < 0.75
    frac = np.clip(0.05 + 0.05 * rng.standard_normal(n), 0.002, None)
    return ink, frac


# ---- tests: the guard ----------------------------------------------------------------
def test_guard_rejects_the_historical_defect():
    """the whole point: this check must FAIL on the corpus that shipped."""
    rep, fails = degeneracy_report(*degenerate_corpus())
    assert rep["n_rows_always_blank"] >= 40, rep["n_rows_always_blank"]
    assert fails, "the guard passed a fixed-template corpus; it has no teeth"
    assert any("textless in more than" in f for f in fails), fails
    assert any("coverage std" in f for f in fails), fails


def test_guard_accepts_a_sampled_layout():
    rep, fails = degeneracy_report(*healthy_corpus())
    assert not fails, fails
    assert rep["n_rows_always_blank"] == 0
    assert rep["ink_std"] > MIN_INK_STD


@pytest.mark.parametrize("sname", ["arm", "typeface"])
def test_guard_catches_a_stratum_template_hidden_by_pooling(sname):
    """three healthy strata plus one rigid one. pooled, the rigid stratum is invisible;
    the stratified check is what finds it. this is asserted for BOTH stratifications
    because the specification requires both and one implemented stratum is not two."""
    gi, gf = healthy_corpus(600, seed=1)
    bi, bf = degenerate_corpus(120, seed=2)
    ink = np.concatenate([gi, bi])
    frac = np.concatenate([gf, bf])
    codes = np.concatenate([np.arange(600) % 3, np.full(120, 3)])
    pooled, pooled_fails = degeneracy_report(ink, frac)
    assert pooled["max_row_blank_frac"] <= MAX_ROW_BLANK_FRAC, \
        "this fixture is meant to be invisible when pooled"
    assert not pooled_fails, pooled_fails
    _, fails = degeneracy_report(ink, frac, {sname: (codes, ["a", "b", "c", "rigid"])})
    assert any(f"{sname} rigid" in f for f in fails), fails


def test_guard_catches_a_flat_arm_when_pixels_are_present():
    """an arm that silently composites to a constant page -- e.g. a dragon field that got
    zeroed by its own occupancy cap -- has perfectly healthy TEXT statistics. only the
    pixels can catch it, and only per stratum."""
    ink, frac = healthy_corpus(300, seed=5)
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (300, 16, 16, 3), dtype=np.uint8)
    codes = np.arange(300) % 3
    img[codes == 2] = 200                       # arm 2 renders a flat page
    _, fails = degeneracy_report(ink, frac, {"arm": (codes, ["a", "b", "flat"])}, img)
    assert any("arm flat" in f and "near-flat" in f for f in fails), fails
    # the control: the same corpus with no flat stratum must not trip the check, or the
    # check is just "pixels exist" and would fire on healthy data too
    img2 = rng.integers(0, 255, (300, 16, 16, 3), dtype=np.uint8)
    _, ok = degeneracy_report(ink, frac, {"arm": (codes, ["a", "b", "c"])}, img2)
    assert not any("near-flat" in f for f in ok), ok


def test_guard_does_not_judge_a_stratum_too_small_to_measure():
    ink, frac = healthy_corpus(400, seed=6)
    bi, bf = degenerate_corpus(4, seed=7)
    codes = np.concatenate([np.zeros(400, int), np.ones(4, int)])
    rep, fails = degeneracy_report(np.concatenate([ink, bi]),
                                   np.concatenate([frac, bf]),
                                   {"arm": (codes, ["big", "tiny"])})
    assert not any("arm tiny" in f for f in fails), fails
    assert rep["strata"]["arm"]["tiny"]["note"] == "too few samples to judge"


# ---- the renderer module -------------------------------------------------------------
def _load_prep():
    """import data/prepare_tinystories_jxl.py by path -- data/ is a directory of scripts,
    not a package, so a plain import does not reach it."""
    path = REPO / "data" / "prepare_tinystories_jxl.py"
    spec = importlib.util.spec_from_file_location("prepare_tinystories_jxl", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


prep = _load_prep()


def test_the_lossless_raster_pipeline_is_gone():
    """the specification, as an executable assertion. the previous renderer bit-packed a
    1-bit PBM into 480 image tokens; that is a lossless raster encoding and there is no
    deprecation path, no compatibility shim, and no ablation against it."""
    assert not (REPO / "data" / "prepare_tinystories_latex.py").exists()
    assert not (REPO / "tests" / "test_latex_renderer.py").exists()
    src = (REPO / "data" / "prepare_tinystories_jxl.py").read_text()
    body = src[src.index("import argparse"):]
    for banned in ("pbm", "-mono", "packbits", "unpackbits", "IMG_TOKEN_BASE",
                   "ink_pos_weight", "img_tokens"):
        assert banned not in body, f"{banned!r} is still reachable in the pipeline"
    assert "-gray" in body and "cjxl" in prep.A.CJXL + src


def test_geometry_invariants():
    assert (prep.PAGE_W, prep.PAGE_H) == (256, 128)
    assert (prep.RENDER_W, prep.RENDER_H) == (768, 128)
    assert prep.SNIPPET_CHARS <= prep.ENC_LEN == 96
    assert prep.A.JXL_QUALITY == 90


def test_layout_draw_is_a_pure_function_of_the_seed():
    """workers must never draw: a resumed run, a different --workers, or a re-render of
    one batch has to reproduce the same layout for document i."""
    a = prep.sample_layout(2000, 20260725)
    b = prep.sample_layout(2000, 20260725)
    c = prep.sample_layout(2000, 20260726)
    for k in a:
        assert np.array_equal(a[k], b[k]), k
    assert not np.array_equal(a["y_offset"], c["y_offset"])


def test_layout_draw_spans_its_documented_ranges():
    p = prep.sample_layout(20000, 7)
    fam = p["font_family"]
    assert set(np.unique(fam)) == set(range(len(prep.FAMILIES)))
    for fi, name in enumerate(prep.FAMILIES):
        m = fam == fi
        assert m.mean() > 0.10, (name, m.mean())
        assert set(np.unique(p["font_size"][m])) == set(prep.FONT_SIZES[name])
        ser = {prep.SERIES_CODES[i] for i in np.unique(p["font_series"][m])}
        shp = {prep.SHAPE_CODES[i] for i in np.unique(p["font_shape"][m])}
        assert ser == {v[0] for v in prep.FAMILY_VARIANTS[name]}, name
        assert shp == {v[1] for v in prep.FAMILY_VARIANTS[name]}, name
    assert prep.LEADING_LO <= p["leading_ratio"].min()
    assert p["leading_ratio"].max() <= prep.LEADING_HI
    assert prep.ASPECT_FLOOR <= p["aspect_scale"].min()
    assert p["aspect_scale"].max() <= 1.0
    assert p["n_chars"].min() >= prep.N_CHARS_LO
    assert p["n_chars"].max() <= prep.SNIPPET_CHARS <= prep.ENC_LEN
    # the vertical origin must reach BOTH edges of the page, or some row is textless by
    # construction no matter what the text does
    assert p["y_offset"].min() < 0, "no block ever hangs off the top -> row 0 is blank"
    assert p["y_offset"].max() > prep.PAGE_H - 20, \
        "no block ever starts near the bottom -> the last rows are blank"
    assert (p["column_w"] >= prep.MIN_COLUMN_W).all()


def test_point_sizes_were_rescaled_with_the_page():
    """the page went from 128x30 to 256x128 -- 8.5x the area. leaving 5-9pt type on it
    would have made the text a small island and quietly re-created the blank-row defect at
    the top and bottom of every page."""
    for f in ("cmr", "cmss", "cmtt"):
        assert min(prep.FONT_SIZES[f]) >= 12 and max(prep.FONT_SIZES[f]) >= 24
    assert min(prep.FONT_SIZES["tall"]) >= 18
    # the largest draws must be able to overflow the page, which is what puts ink on the
    # bottom rows and what makes clipping a recorded phenomenon rather than an accident
    p = prep.sample_layout(20000, 3)
    assert (p["block_h_est"] > prep.PAGE_H).mean() > 0.05
    assert (p["block_h_est"] < prep.PAGE_H / 2).mean() > 0.05


def test_recorded_arrays_are_compact_and_fixed_width():
    p = prep.sample_layout(64, 11)
    assert set(p) == set(prep.PARAM_DTYPES)
    for k, v in p.items():
        assert v.shape == (64,), k
        assert np.dtype(prep.PARAM_DTYPES[k]).itemsize <= 4, k


def test_page_body_emits_one_page_per_snippet_and_cannot_overflow():
    """the zero-height \\raisebox is what guarantees exactly one page per snippet even
    when the text is taller than the paper. if that ever changes, the page-count check in
    _render_pages starts failing at random and the bisect drops good snippets."""
    p = prep.sample_layout(40, 5)
    rows = [{k: v[i].item() for k, v in p.items()} for i in range(40)]
    for r in rows:
        body = prep.page_body("hello world", r)
        assert "[0pt][0pt]" in body
        assert "\\newpage" not in body and "\\clearpage" not in body
        assert "\\scalebox" in body
    doc = "\n\\newpage\n".join(prep.page_body("x", r) for r in rows)
    assert doc.count("\\newpage") == len(rows) - 1


def test_coverage_measurement_agrees_with_a_hand_computed_page():
    cov = np.zeros((3, prep.PAGE_H, prep.PAGE_W), np.float32)
    cov[0, 5, :4] = 1.0                                  # row 5
    cov[0, 9, :2] = 0.5                                  # row 9, above threshold
    cov[1, 40, 0] = 0.01                                 # below threshold: not text
    m, ink = prep.measure_coverage(cov)
    assert m["first_ink_row"].tolist() == [5, -1, -1]
    assert m["last_ink_row"].tolist() == [9, -1, -1]
    assert m["n_lines"].tolist() == [2, 0, 0]
    assert m["n_ink_rows"].tolist() == [2, 0, 0]
    assert abs(float(m["ink_fraction"][0]) - 5.0 / (prep.PAGE_W * prep.PAGE_H)) < 1e-9
    assert ink[0, 5] and ink[0, 9] and not ink[0, 6] and not ink[1].any()


def test_coverage_of_reads_a_poppler_grayscale_page():
    import tempfile
    g = np.full((prep.RENDER_H, prep.RENDER_W), 255, np.uint8)
    g[10:12, 30:36] = 0
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "p.pgm")
        with open(p, "wb") as fh:
            fh.write(b"P5\n%d %d\n255\n" % (prep.RENDER_W, prep.RENDER_H) + g.tobytes())
        cov = prep.coverage_of(p)
    assert cov.shape == (prep.RENDER_H, prep.RENDER_W)
    assert cov[10, 30] == 1.0 and cov[0, 0] == 0.0


# ---- fault tolerance -----------------------------------------------------------------
# these moved here from tests/test_paired_loader.py with the renderer they test. the
# behaviour is inherited from the pipeline this replaces and is load-bearing: one bad
# snippet anywhere in 400 batches used to raise out of imap_unordered and destroy hours of
# rendering with no checkpoint and no retry -- and the strict page-count assert made that
# a LIKELY path, since any snippet that overflows to a second page trips it.
def _fake_batch(monkeypatch, texts, fail_on=(), page_fail=()):
    """render_batch with TeX and the codec stubbed out, so what is under test is the
    bisection policy and nothing else."""
    calls = []

    def fake_render(items, td, tag, engine, font_dir):
        ts = [t for t, _, _ in items]
        calls.append(len(ts))
        if any(t in fail_on for t in ts):
            raise RuntimeError(f"{tag}: pages != snippets (overflow)")
        out = []
        for t in ts:
            cov = np.zeros((prep.RENDER_H, prep.RENDER_W), np.float32)
            cov[:, : ord(t[0])] = 1.0
            out.append(cov)
        return out

    def fake_page(cov, arm_row):
        if float(cov.sum()) in page_fail:
            raise RuntimeError("codec refused this page")
        n = int(cov[0].sum())
        return (np.zeros((prep.PAGE_H, prep.PAGE_W, 3), np.uint8),
                bytes([n % 251]) * 4,
                {k: np.asarray(1.0, dt) for k, dt in prep.A.ARM_MEASURED_DTYPES.items()})

    monkeypatch.setattr(prep, "_render_pages", fake_render)
    monkeypatch.setattr(prep.A, "render_page", fake_page)
    lay = prep.sample_layout(len(texts), seed=0)
    arm = prep.A.sample_arms(len(texts), seed=0)
    items = [(t, {k: v[i] for k, v in lay.items()}, {k: v[i] for k, v in arm.items()})
             for i, t in enumerate(texts)]
    return prep.render_batch((7, items, None)), calls


def test_render_batch_bisects_around_a_bad_snippet(monkeypatch):
    """only the irreducible bad row is dropped, and it is found by halving rather than by
    retrying every snippet individually."""
    texts = ["a"] * 4 + ["BOOM"] + ["b"] * 3
    # force one engine so the bisection, not the engine partition, is what is measured
    monkeypatch.setattr(prep, "FAMILY_ENGINE", {f: "pdflatex" for f in prep.FAMILIES})
    (bi, blobs, meas, md, row_ink, ok), calls = _fake_batch(monkeypatch, texts,
                                                            fail_on=("BOOM",))
    assert bi == 7
    assert ok.tolist() == [True] * 4 + [False] + [True] * 3
    assert blobs[4] == b"" and blobs[0] and blobs[5]
    assert row_ink[4].sum() == 0 and row_ink[0].all()
    assert md["ink_fraction"][4] == 0
    assert len(calls) <= 8, calls          # log2(8)-ish, not 8 individual retries


def test_render_batch_survives_every_snippet_failing(monkeypatch):
    monkeypatch.setattr(prep, "FAMILY_ENGINE", {f: "pdflatex" for f in prep.FAMILIES})
    (_, blobs, _, md, row_ink, ok), _ = _fake_batch(monkeypatch, ["x"] * 4,
                                                    fail_on=("x",))
    assert not ok.any()
    assert all(b == b"" for b in blobs)
    assert not row_ink.any() and md["ink_fraction"].sum() == 0


def test_render_batch_bisects_a_page_that_typesets_but_will_not_encode(monkeypatch):
    """the failure does not have to come from TeX. a page that rasterises fine but that
    the compositor or the codec chokes on must be isolated the same way, or one bad page
    takes its whole batch down."""
    monkeypatch.setattr(prep, "FAMILY_ENGINE", {f: "pdflatex" for f in prep.FAMILIES})
    bad = float(prep.RENDER_H * ord("Q"))
    (_, _, _, _, _, ok), _ = _fake_batch(monkeypatch, ["a", "b", "Q", "c"],
                                         page_fail=(bad,))
    assert ok.tolist() == [True, True, False, True]


def test_blob_packing_round_trips():
    blobs = [b"", b"\x00\x01", b"abc" * 500]
    data, off = prep._pack_blobs(blobs)
    assert off.tolist() == [0, 0, 2, 1502]
    assert prep._unpack_blobs(data, off) == blobs


def test_tall_face_is_actually_tall():
    """the family exists to make 'a glyph is about one character cell' false. assert the
    DESIGN aspect here; the measured raster aspect is in the render report, since it
    depends on point size and on adjacent glyphs merging."""
    pytest.importorskip("fontTools")
    # the BOUNDING BOX, not the ink box: stroke width and shear both widen a glyph, and an
    # earlier cut of this face was 5:1 in the ink box and 3.1:1 in the bbox.
    xh = ((prep.TALL_BODY + prep.TALL_STEM)
          / ((prep.TALL_X1 - prep.TALL_X0) + prep.TALL_STEM
             + prep.TALL_SLANT * prep.TALL_BODY))
    assert xh >= 5.0, xh
    assert set(map(ord, prep.TALL_CHARS)) == set(range(33, 127))
    import tempfile
    from fontTools.ttLib import TTFont
    with tempfile.TemporaryDirectory() as td:
        path = prep.build_tall_font(os.path.join(td, "t.ttf"))
        f = TTFont(path)
        cmap = f.getBestCmap()
        assert all(c in cmap for c in range(32, 127))
        glyf, hmtx = f["glyf"], f["hmtx"]
        for ch in "abcdefghijklmnopqrstuvwxyz":
            g = glyf[cmap[ord(ch)]]
            assert g.numberOfContours > 0, ch
            assert (g.yMax - g.yMin) / (g.xMax - g.xMin) >= 5.0, ch
            assert hmtx[cmap[ord(ch)]][0] == prep.TALL_ADV
        for ch in "fjlp":
            g = glyf[cmap[ord(ch)]]
            assert (g.yMax - g.yMin) / (g.xMax - g.xMin) >= 8.0, ch


def test_the_recorded_spec_describes_the_whole_draw():
    """a corpus that cannot be reconstructed from its own npz is not reproducible."""
    ls = prep.LAYOUT_SPEC
    assert ls["page_w_px"] == 256 and ls["page_h_px"] == 128
    assert set(ls["font_sizes_pt"]) == set(prep.FAMILIES)
    assert ls["coverage_render"]["w"] == prep.RENDER_W
    arm = json.loads(prep.A.spec_json())
    assert arm["codec"]["quality"] == 90
    assert arm["page_px"] == [256, 128]


# ---- the real corpus -----------------------------------------------------------------
@pytest.mark.skipif(not os.environ.get("TS_PAIRS_NPZ"),
                    reason="set TS_PAIRS_NPZ to check a real prepared corpus")
def test_real_npz_is_not_degenerate():
    rep, fails = check_npz(os.environ["TS_PAIRS_NPZ"])
    print(json.dumps({k: v for k, v in rep.items() if k != "row_blank_frac"},
                     indent=2, default=float))
    assert not fails, fails


@pytest.mark.skipif(not os.environ.get("TS_PAIRS_NPZ"),
                    reason="set TS_PAIRS_NPZ to check a real prepared corpus")
def test_real_npz_records_the_codec_and_stores_no_lossless_raster():
    d = np.load(os.environ["TS_PAIRS_NPZ"], allow_pickle=False)
    assert "cjxl" in str(d["codec_version"])
    assert int(d["jxl_quality"]) == 90
    assert "jxl_data" in d.files and "jxl_offsets" in d.files
    assert "img_tokens" not in d.files
    assert (d["q90_rmse"] > 0).all(), "some page round-tripped losslessly"
    assert d["d_occupancy"][d["arm"] == 0].max() <= 0.50 + 1e-6
    assert d["d_amp_frac"].max() <= 0.10 + 1e-6


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        print("usage: python tests/test_jxl_renderer.py <pairs.npz>")
        raise SystemExit(2)
    rep, fails = check_npz(sys.argv[1])
    rb = rep.pop("row_blank_frac")
    print(json.dumps(rep, indent=2, default=float))
    print("per-row textless fraction: " + " ".join(f"{i}:{v:.3f}"
                                                   for i, v in enumerate(rb)))
    for f in fails:
        print("FAIL: " + f)
    raise SystemExit(1 if fails else 0)
