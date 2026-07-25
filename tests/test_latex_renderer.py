"""degeneracy guard for the latex raster corpus (data/prepare_tinystories_latex.py).

WHAT THIS EXISTS TO CATCH. the first version of that renderer typeset every snippet with
one rigid layout -- 6pt cmtt, 7pt leading, origin pinned to the top of a 128x30pt page.
measured over 10000 real samples that produced:

    rows 0-5, 11-12, 18-19, 25-29   blank in 100.00% of samples   (15 of 30 rows)
    fraction of image tokens == 0   0.7659
    per-page ink fraction           mean 0.0959, std 0.0034   (effectively a constant)

three quarters of the decoder target was one constant token on a fixed vertical
template, and a downstream auxiliary-objective study anchored on rows that are blank in
every sample -- so it measured nothing. nothing in the pipeline noticed, because every
assertion in the prepare script was about the MEAN ink fraction, which was healthy.

the checks below are on the SHAPE of the distribution instead:

  * MAX_ROW_BLANK_FRAC -- no raster row may be entirely blank in more than this fraction
    of samples. this is the check with teeth: the old corpus scored 1.0000 on 15 rows.
  * MAX_ZERO_TOKEN_FRAC -- coarse floor on "the target is one constant token". the old
    corpus scored 0.7659, so this alone would NOT have caught it; it is here to stop a
    much worse regression (e.g. a renderer that silently emits blank pages).
  * MIN_INK_STD -- the per-page ink fraction must actually be a distribution. this is the
    single most discriminating number: 0.0034 old vs 0.0514 now, a 15x difference, and it
    is what "the layout is sampled per document" means in one scalar.
  * when the npz records `font_family`, the row check is repeated WITHIN each family,
    because a pooled number can hide a per-family template (a family that is itself rigid
    is invisible once averaged against three that are not).

no fixture is committed and pdflatex is not required: the tests build synthetic rasters,
one degenerate corpus and one healthy one, and assert the checker separates them. to run
the identical check against a real npz:

    python tests/test_latex_renderer.py data/tinystories_img/pairs.npz

or set TS_PAIRS_NPZ=<path> and the pytest run will include it.
"""
import importlib.util
import json
import os
import pathlib
import sys

import numpy as np
import pytest

PAGE_W, PAGE_H = 128, 30
ROW_BYTES = PAGE_W // 8
IMG_TOKENS = ROW_BYTES * PAGE_H
IMG_TOKEN_BASE = 256

# ---- the stated thresholds --------------------------------------------------------
MAX_ROW_BLANK_FRAC = 0.95   # measured on the current corpus: 0.582 pooled, 0.800 worst
                            # family/row. the old corpus: 1.000 on 15 of 30 rows.
MAX_ZERO_TOKEN_FRAC = 0.80  # measured 0.760 (old 0.766). the 96-token encoder row caps
                            # how much ink a page can carry, so this cannot go much
                            # lower without lengthening enc_tokens.
MIN_INK_STD = 0.010         # measured 0.0514 (old 0.0034).
MIN_DISTINCT_BYTES = 200    # of 256. both corpora score 256; a collapse here would mean
                            # the raster had lost its low-order structure.


def unpack(img_tokens):
    """[N, >=480] decoder rows (token ids) -> [N, 30, 128] uint8 bits, 1 = ink."""
    a = np.asarray(img_tokens)
    if a.shape[1] < IMG_TOKENS:
        raise ValueError(f"decoder row is {a.shape[1]} wide, need >= {IMG_TOKENS}")
    b = a[:, :IMG_TOKENS]
    if b.max() > 255:                       # token ids, not raw bytes
        b = b - IMG_TOKEN_BASE
    if b.min() < 0 or b.max() > 255:
        raise ValueError("image tokens outside [256, 511] once base-corrected")
    return np.unpackbits(b.astype(np.uint8).reshape(-1, PAGE_H, ROW_BYTES), axis=2)


def degeneracy_report(img_tokens, families=None, family_names=None):
    """-> (report dict, list of failure strings). pure numpy, no torch, no pdflatex."""
    bits = unpack(img_tokens)
    n = bits.shape[0]
    byt = np.asarray(img_tokens)[:, :IMG_TOKENS]
    if byt.max() > 255:
        byt = byt - IMG_TOKEN_BASE
    row_blank = (bits.sum(axis=2) == 0)                 # [N, 30]
    ink = bits.reshape(n, -1).mean(axis=1)
    counts = np.bincount(byt.astype(np.uint8).reshape(-1), minlength=256).astype(float)
    p = counts / counts.sum()
    rep = {
        "n": n,
        "row_blank_frac": row_blank.mean(axis=0),
        "max_row_blank_frac": float(row_blank.mean(axis=0).max()),
        "n_rows_always_blank": int((row_blank.mean(axis=0) == 1.0).sum()),
        "zero_token_frac": float((byt == 0).mean()),
        "ink_mean": float(ink.mean()),
        "ink_std": float(ink.std()),
        "distinct_bytes": int((counts > 0).sum()),
        "token_entropy_bits": float(-(p[p > 0] * np.log2(p[p > 0])).sum()),
    }
    fails = []
    if rep["max_row_blank_frac"] > MAX_ROW_BLANK_FRAC:
        bad = np.nonzero(rep["row_blank_frac"] > MAX_ROW_BLANK_FRAC)[0]
        fails.append(f"rows {bad.tolist()} are blank in more than "
                     f"{MAX_ROW_BLANK_FRAC:.0%} of samples "
                     f"(worst {rep['max_row_blank_frac']:.4f})")
    if rep["zero_token_frac"] > MAX_ZERO_TOKEN_FRAC:
        fails.append(f"blank-token fraction {rep['zero_token_frac']:.4f} > "
                     f"{MAX_ZERO_TOKEN_FRAC}")
    if rep["ink_std"] < MIN_INK_STD:
        fails.append(f"per-page ink fraction std {rep['ink_std']:.4f} < {MIN_INK_STD} "
                     f"(the pages are all the same density)")
    if rep["distinct_bytes"] < MIN_DISTINCT_BYTES:
        fails.append(f"only {rep['distinct_bytes']} distinct byte values")

    if families is not None:
        families = np.asarray(families)
        rep["per_family"] = {}
        for fi in np.unique(families):
            m = families == fi
            name = (str(family_names[fi]) if family_names is not None else str(fi))
            rb = row_blank[m].mean(axis=0)
            sub = {"n": int(m.sum()), "max_row_blank_frac": float(rb.max()),
                   "n_rows_always_blank": int((rb == 1.0).sum()),
                   "zero_token_frac": float((byt[m] == 0).mean()),
                   "ink_std": float(ink[m].std())}
            rep["per_family"][name] = sub
            if sub["max_row_blank_frac"] > MAX_ROW_BLANK_FRAC:
                fails.append(f"family {name}: row {int(rb.argmax())} blank in "
                             f"{sub['max_row_blank_frac']:.4f} of its samples "
                             f"(a per-family template hidden by the pooled number)")
    return rep, fails


def check_npz(path):
    """-> (report, fails) for a prepared pairs.npz."""
    d = np.load(path, allow_pickle=False)
    fam = d["font_family"] if "font_family" in d.files else None
    names = d["font_family_names"] if "font_family_names" in d.files else None
    return degeneracy_report(d["img_tokens"], fam, names)


# ---- synthetic corpora ------------------------------------------------------------
def _pack(bits):
    return np.packbits(bits, axis=2).reshape(len(bits), -1).astype(np.int16) \
        + IMG_TOKEN_BASE


def degenerate_corpus(n=512, seed=0):
    """the OLD renderer's failure mode, reproduced: three text bands at a fixed 7-row
    pitch, every other row blank in every sample, ink density near-constant."""
    rng = np.random.default_rng(seed)
    bits = np.zeros((n, PAGE_H, PAGE_W), np.uint8)
    for band in (6, 13, 20):
        for i in range(n):
            # near-constant density, like a fixed font at a fixed size: the ink varies
            # only with how many characters the snippet happened to have.
            w = 108 + (i % 5)
            bits[i, band:band + 4, :w] = (rng.random((4, w)) < 0.45).astype(np.uint8)
    return _pack(bits)


def healthy_corpus(n=512, seed=0):
    """a text block of random height, width and vertical origin per sample -- the
    property the rewritten renderer is supposed to have."""
    rng = np.random.default_rng(seed)
    bits = np.zeros((n, PAGE_H, PAGE_W), np.uint8)
    for i in range(n):
        h = int(rng.integers(4, 26))
        y = int(rng.integers(-2, PAGE_H - 2))
        x = int(rng.integers(0, 20))
        w = int(rng.integers(40, PAGE_W - x + 1))
        y0, y1 = max(0, y), min(PAGE_H, y + h)
        if y1 > y0:
            bits[i, y0:y1, x:x + w] = (
                rng.random((y1 - y0, w)) < rng.uniform(0.1, 0.5)).astype(np.uint8)
    return _pack(bits)


# ---- tests ------------------------------------------------------------------------
def test_guard_rejects_the_historical_defect():
    """the whole point: this check must FAIL on the corpus that shipped."""
    rep, fails = degeneracy_report(degenerate_corpus())
    assert rep["n_rows_always_blank"] >= 10, rep["n_rows_always_blank"]
    assert fails, "the guard passed a fixed-template corpus; it has no teeth"
    assert any("blank in more than" in f for f in fails), fails
    assert any("ink fraction std" in f for f in fails), fails


def test_guard_accepts_a_sampled_layout():
    rep, fails = degeneracy_report(healthy_corpus())
    assert not fails, fails
    assert rep["n_rows_always_blank"] == 0
    assert rep["ink_std"] > MIN_INK_STD


def test_guard_catches_a_per_family_template_hidden_by_pooling():
    """three healthy families plus one rigid one. pooled, the rigid family is invisible;
    the per-family check is what finds it."""
    good = healthy_corpus(384, seed=1)
    bad = degenerate_corpus(128, seed=2)
    img = np.concatenate([good, bad])
    fam = np.concatenate([np.arange(384) % 3, np.full(128, 3)])
    pooled, pooled_fails = degeneracy_report(img)
    assert pooled["max_row_blank_frac"] <= MAX_ROW_BLANK_FRAC, \
        "this fixture is meant to be invisible when pooled"
    assert not any("family" in f for f in pooled_fails)
    _, fails = degeneracy_report(img, fam, np.array(["a", "b", "c", "rigid"]))
    assert any("family rigid" in f for f in fails), fails


def test_unpack_round_trips_token_ids_and_raw_bytes():
    bits = healthy_corpus(8, seed=3)
    a = unpack(bits)
    b = unpack(bits - IMG_TOKEN_BASE)
    assert a.shape == (8, PAGE_H, PAGE_W)
    assert np.array_equal(a, b)


# ---- the renderer's own sampler ---------------------------------------------------
def _load_prep():
    """import data/prepare_tinystories_latex.py by path -- data/ is a directory of
    scripts, not a package, so a plain import does not reach it."""
    path = (pathlib.Path(__file__).resolve().parent.parent
            / "data" / "prepare_tinystories_latex.py")
    spec = importlib.util.spec_from_file_location("prepare_tinystories_latex", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


prep = _load_prep()


def test_layout_draw_is_a_pure_function_of_the_seed():
    """workers must never draw: a resumed run, a different --workers, or a re-render of
    one batch has to reproduce the same layout for document i."""
    a = prep.sample_layout(2000, 20260724)
    b = prep.sample_layout(2000, 20260724)
    c = prep.sample_layout(2000, 20260725)
    for k in a:
        assert np.array_equal(a[k], b[k]), k
    assert not np.array_equal(a["y_offset"], c["y_offset"])


def test_layout_draw_spans_its_documented_ranges():
    p = prep.sample_layout(20000, 7)
    fam = p["font_family"]
    assert set(np.unique(fam)) == set(range(len(prep.FAMILIES)))
    for fi, name in enumerate(prep.FAMILIES):
        m = fam == fi
        # every family is present with real weight, not a token sprinkle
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
    # vertical origin must reach BOTH edges of the page, or some row is blank by
    # construction no matter what the text does
    assert p["y_offset"].min() < 0, "no block ever hangs off the top -> row 0 is blank"
    assert p["y_offset"].max() > prep.PAGE_H - 6, \
        "no block ever starts near the bottom -> the last rows are blank"
    assert (p["column_w"] >= prep.MIN_COLUMN_W).all()


def test_recorded_arrays_are_compact_and_fixed_width():
    p = prep.sample_layout(64, 11)
    assert set(p) == set(prep.PARAM_DTYPES)
    for k, v in p.items():
        assert v.shape == (64,), k
        assert np.dtype(prep.PARAM_DTYPES[k]).itemsize <= 4, k
        assert v.astype(prep.PARAM_DTYPES[k]).dtype == np.dtype(prep.PARAM_DTYPES[k])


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


def test_geometry_invariants_are_untouched():
    assert (prep.PAGE_W, prep.PAGE_H) == (128, 30)
    assert prep.IMG_TOKENS == 480
    assert prep.SNIPPET_CHARS <= prep.ENC_LEN == 96


def test_measure_pages_agrees_with_a_hand_computed_page():
    img = np.zeros((2, IMG_TOKENS), np.uint8)
    img[0, 5 * ROW_BYTES] = 0b11110000          # row 5, 4 px
    img[0, 9 * ROW_BYTES + 3] = 0b00000011      # row 9, 2 px
    m = prep.measure_pages(img)
    assert m["first_ink_row"].tolist() == [5, -1]
    assert m["last_ink_row"].tolist() == [9, -1]
    assert m["n_lines"].tolist() == [2, 0]
    assert m["n_ink_rows"].tolist() == [2, 0]
    assert abs(float(m["ink_fraction"][0]) - 6 / (PAGE_W * PAGE_H)) < 1e-9


def test_tall_face_is_actually_tall():
    """the family exists to make 'a glyph is about one character cell' false. assert the
    DESIGN aspect here; the measured raster aspect is in the render report, since it
    depends on point size and on adjacent glyphs merging."""
    fontTools = pytest.importorskip("fontTools")
    # the BOUNDING BOX, not the ink box: stroke width and shear both widen a glyph, and
    # an earlier cut of this face was 5:1 in the ink box and 3.1:1 in the bbox.
    xh = ((prep.TALL_BODY + prep.TALL_STEM)
          / ((prep.TALL_X1 - prep.TALL_X0) + prep.TALL_STEM
             + prep.TALL_SLANT * prep.TALL_BODY))
    assert xh >= 5.0, xh
    # every printable ascii must be drawable, or snippets silently lose characters
    assert set(map(ord, prep.TALL_CHARS)) == set(range(33, 127))
    import tempfile
    from fontTools.ttLib import TTFont
    with tempfile.TemporaryDirectory() as td:
        path = prep.build_tall_font(os.path.join(td, "t.ttf"))
        f = TTFont(path)
        cmap = f.getBestCmap()
        assert all(c in cmap for c in range(32, 127))
        glyf, hmtx = f["glyf"], f["hmtx"]
        tall = 0
        for ch in "abcdefghijklmnopqrstuvwxyz":
            g = glyf[cmap[ord(ch)]]
            assert g.numberOfContours > 0, ch
            h = g.yMax - g.yMin
            w = g.xMax - g.xMin
            if h / w >= 5.0:
                tall += 1
            assert h / w >= 5.0, (ch, h / w)
            assert hmtx[cmap[ord(ch)]][0] == prep.TALL_ADV
        assert tall == 26, f"only {tall}/26 lowercase glyphs reach 5:1"
        # ascender/descender glyphs are far taller still
        for ch in "fjlp":
            g = glyf[cmap[ord(ch)]]
            assert (g.yMax - g.yMin) / (g.xMax - g.xMin) >= 8.0, ch


@pytest.mark.skipif(not os.environ.get("TS_PAIRS_NPZ"),
                    reason="set TS_PAIRS_NPZ to check a real prepared corpus")
def test_real_npz_is_not_degenerate():
    rep, fails = check_npz(os.environ["TS_PAIRS_NPZ"])
    print(json.dumps({k: v for k, v in rep.items() if k != "row_blank_frac"},
                     indent=2, default=float))
    assert not fails, fails


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        print("usage: python tests/test_latex_renderer.py <pairs.npz>")
        raise SystemExit(2)
    rep, fails = check_npz(sys.argv[1])
    rb = rep.pop("row_blank_frac")
    print(json.dumps(rep, indent=2, default=float))
    print("per-row blank fraction: " + " ".join(f"{i}:{v:.3f}" for i, v in enumerate(rb)))
    for f in fails:
        print("FAIL: " + f)
    raise SystemExit(1 if fails else 0)
