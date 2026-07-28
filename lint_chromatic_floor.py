#!/usr/bin/env python
# lint_chromatic_floor.py -- arm 2's ink is legible, and greyscale cannot represent it.
#
# WHAT THIS EXISTS TO STOP.  Two things, and they are the same thing seen from either end.
#
#   1. ARM 2 GOING FAINT AGAIN.  It had no legibility floor at all while arms 0 and 1 both
#      did, and the 400-page shard rendered it as faint ink on a near-identical ground --
#      visible only by opening a page, invisible in every summary statistic the pipeline
#      computed.  image_arms.py now draws arm 2's pair isoluminant and far apart in hue;
#      this lint is what makes that a checkable property of a CORPUS rather than a claim in
#      a comment above a constant.
#   2. THE CORPUS BEING CONSUMED IN GREYSCALE, or on a fixed 16x16 patch grid whose token
#      is one colour.  Both are cheap misimplementations that LOOK like they work: a
#      greyscale pipeline of black-text-on-white pages loses almost nothing, so nothing in
#      a loss curve says the colour was thrown away.  On this corpus it is not cheap, and
#      gloss_grey / gloss_patch are the price, measured per document on the decoded page.
#      This lint asserts the price is being charged.
#
# THE dE00 TRANSCRIPTION CHECK, and why it is here rather than in a test.
# ----------------------------------------------------------------------
# There is no test suite in this repo and one is not coming back.  But delta_e_00() is a
# 30-line formula typed out of a paper, and a version with the RT rotation term dropped or
# the hue-mean branch wrong is off by about a unit -- which is to say it would pass every
# eyeball check, hold every floor, and quietly move where the floor sits.  So the 34
# reference pairs from Sharma, Wu & Dalal (2005), "The CIEDE2000 color-difference formula",
# Color Res. Appl. 30(1), are checked HERE, against the published dE00 values.  A lint that
# checks an implementation against published numbers is not a test of an intuition; it is
# the same kind of object as lint_attention_dtypes.py, and it runs in CI for free.
#
# usage:
#   uv run python lint_chromatic_floor.py                       # formula check only
#   uv run python lint_chromatic_floor.py --npz data/.../pairs.npz
#   uv run python lint_chromatic_floor.py --npz ... --json

import argparse
import json

import numpy as np

import image_arms as A

# (L1,a1,b1, L2,a2,b2, dE00) -- Sharma/Wu/Dalal table 1.  the first eight pairs are the
# ones that separate a correct implementation from a plausible one: they straddle the
# 0/360 hue wrap and the blue rotation term, which is exactly where a transcription
# goes wrong.
SHARMA = [
    (50.0000, 2.6772, -79.7751, 50.0000, 0.0000, -82.7485, 2.0425),
    (50.0000, 3.1571, -77.2803, 50.0000, 0.0000, -82.7485, 2.8615),
    (50.0000, 2.8361, -74.0200, 50.0000, 0.0000, -82.7485, 3.4412),
    (50.0000, -1.3802, -84.2814, 50.0000, 0.0000, -82.7485, 1.0000),
    (50.0000, -1.1848, -84.8006, 50.0000, 0.0000, -82.7485, 1.0000),
    (50.0000, -0.9009, -85.5211, 50.0000, 0.0000, -82.7485, 1.0000),
    (50.0000, 0.0000, 0.0000, 50.0000, -1.0000, 2.0000, 2.3669),
    (50.0000, -1.0000, 2.0000, 50.0000, 0.0000, 0.0000, 2.3669),
    (50.0000, 2.4900, -0.0010, 50.0000, -2.4900, 0.0009, 7.1792),
    (50.0000, 2.4900, -0.0010, 50.0000, -2.4900, 0.0010, 7.1792),
    (50.0000, 2.4900, -0.0010, 50.0000, -2.4900, 0.0011, 7.2195),
    (50.0000, 2.4900, -0.0010, 50.0000, -2.4900, 0.0012, 7.2195),
    (50.0000, -0.0010, 2.4900, 50.0000, 0.0009, -2.4900, 4.8045),
    (50.0000, -0.0010, 2.4900, 50.0000, 0.0010, -2.4900, 4.8045),
    (50.0000, -0.0010, 2.4900, 50.0000, 0.0011, -2.4900, 4.7461),
    (50.0000, 2.5000, 0.0000, 50.0000, 0.0000, -2.5000, 4.3065),
    (50.0000, 2.5000, 0.0000, 73.0000, 25.0000, -18.0000, 27.1492),
    (50.0000, 2.5000, 0.0000, 61.0000, -5.0000, 29.0000, 22.8977),
    (50.0000, 2.5000, 0.0000, 56.0000, -27.0000, -3.0000, 31.9030),
    (50.0000, 2.5000, 0.0000, 58.0000, 24.0000, 15.0000, 19.4535),
    (50.0000, 2.5000, 0.0000, 50.0000, 3.1736, 0.5854, 1.0000),
    (50.0000, 2.5000, 0.0000, 50.0000, 3.2972, 0.0000, 1.0000),
    (50.0000, 2.5000, 0.0000, 50.0000, 1.8634, 0.5757, 1.0000),
    (50.0000, 2.5000, 0.0000, 50.0000, 3.2592, 0.3350, 1.0000),
    (60.2574, -34.0099, 36.2677, 60.4626, -34.1751, 39.4387, 1.2644),
    (63.0109, -31.0961, -5.8663, 62.8187, -29.7946, -4.0864, 1.2630),
    (61.2901, 3.7196, -5.3901, 61.4292, 2.2480, -4.9620, 1.8731),
    (35.0831, -44.1164, 3.7933, 35.0232, -40.0716, 1.5901, 1.8645),
    (22.7233, 20.0904, -46.6940, 23.0331, 14.9730, -42.5619, 2.0373),
    (36.4612, 47.8580, 18.3852, 36.2715, 50.5065, 21.2231, 1.4146),
    (90.8027, -2.0831, 1.4410, 91.1528, -1.6435, 0.0447, 1.4441),
    (90.9257, -0.5406, -0.9208, 88.6381, -0.8985, -0.7239, 1.5381),
    (6.7747, -0.2908, -2.4247, 5.8714, -0.0985, -2.2286, 0.6377),
    (2.0776, 0.0795, -1.1350, 0.9033, -0.0636, -0.5514, 0.9082),
]

# floors a CORPUS must satisfy, as opposed to the draw-time constraints image_arms enforces.
# they are stated here as well as there on purpose: a floor asserted only inside the code
# that produces it cannot catch a corpus built before the floor existed, and this repo has
# npz files on disk that predate every one of them.
#
# PROVENANCE.  Both were first written from the compositor's stand-in coverage map and both
# were WRONG on real pages, which this lint caught on its first run against a 300-page
# build; the numbers below are the measured distributions, and the floors sit clear of the
# observed minimum on purpose.  A floor's job is to catch a regression, not to sit exactly
# on the current value and fire on noise.
#
#   arm 2  gloss_grey   observed 0.754 .. 0.964 .. 1.178   (min .. median .. max)
#   arm 2  gloss_patch  observed 0.187 .. 0.455 .. 0.835
#
# gloss_patch is far lower on real pages than on the stand-in because real pages are mostly
# empty of ink at 16 px scale, and empty is where a patch mean is exact.  That is a true
# statement about this corpus and not a reason to move the metric.
MIN_GLOSS_GREY_ARM2 = 0.60      # a greyscale reconstruction of an arm-2 page must lose at
                                # least 60% of the page's variance.
MIN_GLOSS_PATCH_ARM2 = 0.12     # ... and a per-patch-constant-colour one at least 12%.
# THERE IS NO gloss_grey CEILING FOR ARMS 0 AND 1, and the first cut of this lint had one at
# 0.60 on the theory that a non-isoluminant arm should survive a luma projection.  It fired
# on 31 of 199 documents, and it was the LINT that was wrong: arms 0 and 1 have chromatic
# BACKGROUNDS -- a trichromatic CIELAB ramp and a pair of bright colours -- so a greyscale
# consumer loses a great deal of those pages too, while their TEXT survives perfectly well.
# the property that actually distinguishes them is the one asserted instead: their ink
# clears WCAG AA against its ground, so luma keeps the glyphs.
MIN_WCAG_ARM01 = 4.5


def check_formula(tol=1e-4):
    """delta_e_00 against the 34 published pairs. returns (findings, max_abs_error)."""
    ref = np.array(SHARMA, dtype=np.float64)
    got = A.delta_e_00(ref[:, 0:3], ref[:, 3:6])
    err = np.abs(got - ref[:, 6])
    findings = [("error", f"sharma[{i}]",
                 f"dE00 {got[i]:.4f} != published {ref[i, 6]:.4f} "
                 f"(|err| {err[i]:.5f} > {tol})")
                for i in np.flatnonzero(err > tol)]
    return findings, float(err.max())


def check_draw(n=4000, seed=20260725):
    """the draw itself: every arm-2 document clears the colour contract."""
    a = A.sample_arms(n, seed)
    arm, de, cr = a["arm"], a["text_bg_de00"], a["text_bg_contrast"]
    m = arm == 2
    out = []
    k = int((de[m] < A.SUB_MIN_DE00).sum())
    if k:
        out.append(("error", "draw/de00",
                    f"{k}/{int(m.sum())} arm-2 draws below dE00 {A.SUB_MIN_DE00} "
                    f"(min {de[m].min():.2f}); the resample loop did not converge"))
    k = int((cr[m] > A.SUB_MAX_WCAG).sum())
    if k:
        out.append(("error", "draw/wcag",
                    f"{k}/{int(m.sum())} arm-2 draws above WCAG {A.SUB_MAX_WCAG} "
                    f"(max {cr[m].max():.2f}); the ink is not isoluminant and a greyscale "
                    f"consumer would keep some of it"))
    stats = {"arm2_n": int(m.sum()),
             "arm2_de00_min": float(de[m].min()), "arm2_de00_med": float(np.median(de[m])),
             "arm2_wcag_max": float(cr[m].max())}
    return out, stats


def check_corpus(path):
    """a built npz: the recorded per-document bounds."""
    d = np.load(path, allow_pickle=False)
    out, stats = [], {}
    need = ("arm", "gloss_grey", "gloss_patch", "text_bg_de00", "text_bg_contrast")
    missing = [k for k in need if k not in d]
    if missing:
        return ([("error", "corpus/schema",
                  f"{path} predates the chromatic floor: missing {', '.join(missing)}. "
                  f"it was built before image_arms.py recorded them and CANNOT be checked "
                  f"-- rebuild it rather than exempting it")], stats)
    arm = d["arm"]
    for label, sel, key, lo, hi in (
            ("arm2/gloss_grey", arm == 2, "gloss_grey", MIN_GLOSS_GREY_ARM2, None),
            ("arm2/gloss_patch", arm == 2, "gloss_patch", MIN_GLOSS_PATCH_ARM2, None),
            ("arm01/wcag", arm != 2, "text_bg_contrast", MIN_WCAG_ARM01, None),
            ("arm2/de00", arm == 2, "text_bg_de00", A.SUB_MIN_DE00, None),
            ("arm2/wcag", arm == 2, "text_bg_contrast", None, A.SUB_MAX_WCAG)):
        v = d[key][sel]
        if not v.size:
            continue
        stats[label] = [float(v.min()), float(np.median(v)), float(v.max())]
        bad = (v < lo) if lo is not None else (v > hi)
        if bad.any():
            out.append(("error", label,
                        f"{int(bad.sum())}/{v.size} documents outside "
                        f"[{lo}, {hi}] (min {v.min():.4f}, max {v.max():.4f})"))
    return out, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=None, help="a built pairs.npz to check as well")
    ap.add_argument("--n", type=int, default=4000, help="draws to check the contract on")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()

    findings, ferr = check_formula()
    dfind, dstats = check_draw(a.n)
    findings += dfind
    cstats = {}
    if a.npz:
        cfind, cstats = check_corpus(a.npz)
        findings += cfind

    report = {"dE00_max_abs_error_vs_sharma": ferr, "draw": dstats, "corpus": cstats}
    if a.json:
        print(json.dumps({"findings": findings, "report": report}, indent=2))
    else:
        print(f"dE00 vs 34 Sharma pairs: max |err| {ferr:.2e}")
        print(f"draw: {dstats['arm2_n']} arm-2 documents, dE00 "
              f"{dstats['arm2_de00_min']:.1f} min / {dstats['arm2_de00_med']:.1f} median, "
              f"WCAG max {dstats['arm2_wcag_max']:.2f}")
        for k, v in cstats.items():
            print(f"corpus {k:<18} {v[0]:.4f} .. {v[1]:.4f} .. {v[2]:.4f}")
        if findings:
            print(f"\n{len(findings)} violation(s):")
            for sev, key, msg in findings:
                print(f"  [{sev}] {key}: {msg}")
        else:
            print("\nno violations: arm 2 is legible in colour and absent in luma.")
    return 1 if any(s == "error" for s, _, _ in findings) else 0


if __name__ == "__main__":
    raise SystemExit(main())
