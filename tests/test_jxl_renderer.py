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


# ---- the real corpus -----------------------------------------------------------------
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