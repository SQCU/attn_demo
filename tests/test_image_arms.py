"""image_arms.py -- the three augmentation arms, and the one structural promise.

these run without a render box: nothing here needs pdflatex or poppler, because the
compositor's only input from TeX is a grayscale coverage map and a synthetic one is just
as good. the tests that need libjxl skip when cjxl/djxl are absent (the mac dev env has
them via homebrew; the render box has the pinned deb).

WHAT SURVIVES HERE, AND WHY. the arms exist to invalidate guessable text-specific
inductive biases, and the corpus must not be degenerate. that gives exactly two claims
worth asserting about the arms themselves:

  * they are a PARTITION with the other arms switched off, which is what makes the
    per-arm stratification in tests/test_jxl_renderer.py a stratification at all;
  * no arm silently composites to a flat page, asserted per arm, because a pooled
    "the corpus has variance" check cannot see one flat arm.

and one structural promise, which is the whole specification in one line: there is no
lossless raster anywhere. the numeric promises each arm carries (occupancy caps,
luminance ranges, WCAG contrast, EDT exactness, subpixel fringing) were asserted here at
length; they are properties of the drawing code with no directive attached to them, and
they are gone.
"""
import shutil

import numpy as np
import pytest

import image_arms as A

HAVE_JXL = bool(shutil.which(A.CJXL) and shutil.which(A.DJXL))
needs_jxl = pytest.mark.skipif(not HAVE_JXL, reason="cjxl/djxl not on PATH")


def synthetic_coverage(h=A.PAGE_H, w=A.RENDER_W, seed=0):
    """a stand-in for a poppler grayscale page: stems, bars and a soft edge, at 3x
    horizontal resolution."""
    rng = np.random.default_rng(seed)
    cov = np.zeros((h, w), np.float32)
    for line in range(4):
        y = 8 + line * 30
        if y + 20 > h:
            break
        for g in range(36):
            x = 20 + g * 20
            if x + 8 > w:
                break
            cov[y : y + 18, x : x + 2 + (g % 4)] = 1.0
        cov[y + 9 : y + 11, 20 : w - 20] = 0.6
    cov += 0.05 * rng.random((h, w)).astype(np.float32)
    return np.clip(cov, 0.0, 1.0)


def test_arms_are_a_partition_with_the_other_arms_switched_off():
    """the arms being a partition is what makes 'per-arm statistics' a clean
    stratification. if a non-dragon document had a nonzero dragon amplitude the strata
    would be confounded and every per-arm number in the report would be a blend."""
    r = A.sample_arms(6000, 2)
    assert set(np.unique(r["arm"])) == set(range(len(A.ARMS)))
    for i, _ in enumerate(A.ARMS):
        assert (r["arm"] == i).mean() > 0.25
    assert (r["d_amp_frac"][r["arm"] != 0] == 0).all()
    assert (r["s_alpha"][r["arm"] != 2] == 0).all()
    assert (r["d_amp_frac"][r["arm"] == 0] > 0).all()
    assert (r["s_alpha"][r["arm"] == 2] > 0).all()


@needs_jxl
def test_no_lossless_raster_survives_render_page():
    """THE specification, as an executable assertion.

    render_page returns the q90 DECODE, the bitstream, and scalar measurements. it must
    not return, and must not be able to be made to return, the pre-encode buffer -- that
    buffer is the only lossless raster that ever exists and the entire point is that no
    downstream metric can reach it. the codec characterisation (q90_rmse etc.) is computed
    inside and leaves only scalars."""
    rows = A.sample_arms(4, 44)
    out = A.render_page(synthetic_coverage(), {k: v[0] for k, v in rows.items()})
    assert len(out) == 3
    dec, blob, meas = out
    assert isinstance(dec, np.ndarray) and dec.dtype == np.uint8
    assert isinstance(blob, (bytes, bytearray))
    assert all(np.ndim(v) == 0 for v in meas.values()), list(meas)
    # the codec characterisation is the ONLY thing the pre-encode buffer is allowed to
    # produce, and it must survive as scalars only -- an array-valued error map would be a
    # lossless-raster reconstruction target wearing a different name
    assert meas["q90_rmse"].shape == () and meas["q90_max_abs"].shape == ()
    # and the returned image really is the decode, not the buffer: it must be a q90 fixed
    # point, i.e. what you get by decoding the bitstream that was actually stored
    assert np.array_equal(dec, A.jxl_decode(blob))


@needs_jxl
@pytest.mark.parametrize("arm", [0, 1, 2])
def test_every_arm_produces_a_page_that_is_not_flat(arm):
    """per-arm, because a pooled 'the corpus has variance' check cannot see one arm that
    silently composites to a constant."""
    rows = A.sample_arms(600, 21)
    i = int(np.nonzero(rows["arm"] == arm)[0][0])
    dec, _, _ = A.render_page(synthetic_coverage(), {k: v[i] for k, v in rows.items()})
    lum = dec.astype(np.float32).mean(-1)
    assert lum.std() > 2.0, (arm, lum.std())
    assert len(np.unique(dec)) > 40, (arm, len(np.unique(dec)))
