"""unit tests for image_arms.py -- the three augmentation arms and the q90 codec path.

these run without a render box: nothing here needs pdflatex or poppler, because the
compositor's only input from TeX is a grayscale coverage map and a synthetic one is just
as good for testing the arms. the tests that need libjxl skip when cjxl/djxl are absent
(the mac dev env has them via homebrew; the render box has the pinned deb).

WHAT THESE ARE FOR. the arms exist to invalidate guessable text-specific inductive biases,
and each one has a specific quantitative promise attached to it:

  * arm 0 promises the field occupies <= 50% of the viewport and moves the tone by <= 10%.
    both are asserted numerically, because both are the kind of bound that is easy to
    write in a docstring and easy to violate by a factor of two in code.
  * arm 1 promises two BRIGHT colours that CONTRAST with the text. "bright" and "contrast"
    are measured (linear luminance, WCAG ratio), not asserted by adjective.
  * arm 2 promises channel-correlated fringing. that is asserted as a channel spread that
    is large at the artifacting end of the draw and zero at the grayscale end -- if the
    subpixel filter were wired up wrong, the most likely failure is a silently achromatic
    result, which is exactly what test_subpixel_spans_grayscale_to_heavy_fringing catches.

and one structural promise, which is the whole specification in one line: there is no
lossless raster anywhere. test_no_lossless_raster_survives_render_page asserts that the
pre-encode buffer is not returned, not stored, and not reachable.
"""
import math
import os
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


# ---- the distance transform ---------------------------------------------------------
def test_edt_is_exact_not_approximate():
    """the dragon SDF is the arm's entire content; an approximate EDT would round off
    exactly the fine boundary structure the fractal exists to provide."""
    rng = np.random.default_rng(0)
    for trial in range(6):
        m = rng.random((11, 19)) < 0.10
        m[0, 0] = True
        got = A.edt(m)
        ys, xs = np.nonzero(m)
        yy, xx = np.mgrid[0 : m.shape[0], 0 : m.shape[1]]
        want = np.sqrt(((yy[..., None] - ys) ** 2 + (xx[..., None] - xs) ** 2).min(-1))
        assert np.allclose(got, want, atol=1e-4), (trial, np.abs(got - want).max())


def test_edt_handles_a_single_seed_and_a_full_mask():
    d = A.edt(np.eye(5, dtype=bool))
    assert d[0, 0] == 0 and abs(d[0, 4] - math.sqrt(8)) < 1e-4
    assert A.edt(np.ones((4, 4), bool)).max() == 0


# ---- arm 0: the dragon --------------------------------------------------------------
def test_dragon_is_the_heighway_dragon():
    for order in (1, 5, 12):
        p = A.dragon_points(order)
        assert p.shape == (2 ** order + 1, 2)
        seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
        # every segment of a Heighway dragon has the same length and is axis-aligned or
        # at 45 deg depending on parity; equal length is the invariant that matters here
        assert np.allclose(seg, seg[0]), order
        # the dragon TOUCHES itself at vertices but never retraces an edge -- that is
        # what makes it a curve with a well-defined interior for the even-odd fill that
        # gives the SDF its sign. duplicate vertices are expected; duplicate edges are not.
        e = np.concatenate([np.round(p[:-1], 6), np.round(p[1:], 6)], axis=1)
        e = np.where((e[:, :2] < e[:, 2:]).all(1, keepdims=True), e,
                     np.concatenate([e[:, 2:], e[:, :2]], axis=1))
        assert len(np.unique(e, axis=0)) == len(e), order
    assert np.array_equal(A.dragon_points(9), A.dragon_points(9))


def _dragon_rows(n=240, seed=3):
    r = A.sample_arms(n, seed)
    return [{k: v[i] for k, v in r.items()} for i in range(n) if r["arm"][i] == 0]


def test_dragon_field_respects_the_fifty_percent_occupancy_cap():
    """the cap is enforced in two stages (silhouette, then halo) precisely because the
    one-stage version has a silent failure mode: a draw whose interior alone exceeds the
    cap cannot be fixed by trimming the halo, and the naive code zeroes the field -- a
    dragon-arm page with no dragon on it. so: never over the cap, and never zero."""
    rows = _dragon_rows()
    assert len(rows) > 40
    occ = []
    for r in rows[:60]:
        f, o = A.dragon_field(r)
        assert o <= A.MAX_OCCUPANCY + 1e-9, o
        assert o > 0.0, "the arm switched itself off"
        assert np.abs(f).max() <= 1.0 + 1e-6
        assert np.abs(f).max() > 0.5, "field was not normalised to its peak"
        occ.append(o)
    # and it must be a DISTRIBUTION, not everything pinned at the cap
    assert np.std(occ) > 0.05, occ


def test_dragon_field_carries_energy_at_every_scale():
    """a fractal is the point. compare the field's power in octave bands: a smooth blob
    would put essentially all of it in the coarsest band."""
    r = _dragon_rows()[0]
    f, _ = A.dragon_field(r)
    power = []
    cur = f.copy()
    for s in (1.0, 2.0, 4.0, 8.0):
        nxt = A.blur(f, s)
        power.append(float(((cur - nxt) ** 2).mean()))
        cur = nxt
    power = np.array(power)
    assert (power > 0).all(), power
    # no single octave may hold more than 90% of the multi-scale energy
    assert power.max() / power.sum() < 0.90, power / power.sum()


def test_dragon_amplitude_never_exceeds_ten_percent_of_the_background_tone():
    """the bound is on TONE, i.e. linear luminance, and it is +-10%. this is the assert
    that would catch someone 'fixing' the arm's visibility by scaling the field up."""
    rows = _dragon_rows()
    cov = np.zeros((A.PAGE_H, A.RENDER_W), np.float32)   # no text: isolate the field
    for r in rows[:12]:
        bg = np.array([r["bg_r"], r["bg_g"], r["bg_b"]], np.float64)
        base = A.luminance(bg)
        f, _ = A.dragon_field(r)
        amp = float(r["d_amp_frac"]) * base
        assert float(r["d_amp_frac"]) <= A.MAX_AMP_FRAC + 1e-9
        lin = np.clip(bg[None, None, :] + amp * f[:, :, None], 0.0, 1.0)
        lum = (lin * A.LUMA).sum(-1)
        assert np.abs(lum - base).max() <= 0.10 * base + 1e-6, \
            (np.abs(lum - base).max(), 0.10 * base)


def test_dragon_field_is_a_pure_function_of_its_row():
    r = _dragon_rows()[1]
    a, oa = A.dragon_field(r)
    b, ob = A.dragon_field(r)
    assert np.array_equal(a, b) and oa == ob


def test_dragon_rotation_and_scale_actually_move_it():
    """'randomly rotated and scaled with respect to the viewport' has to be true of the
    raster, not just of a recorded parameter."""
    r = dict(_dragon_rows()[0])
    base, _ = A.dragon_field(r)
    rot = dict(r); rot["d_theta"] = np.float32(float(r["d_theta"]) + 1.1)
    big = dict(r); big["d_scale"] = np.float32(min(1.5, float(r["d_scale"]) * 1.4))
    assert not np.allclose(base, A.dragon_field(rot)[0], atol=1e-3)
    assert not np.allclose(base, A.dragon_field(big)[0], atol=1e-3)


# ---- arm 1: the checkerboard ---------------------------------------------------------
def _checker_rows(n=240, seed=4):
    r = A.sample_arms(n, seed)
    return [{k: v[i] for k, v in r.items()} for i in range(n) if r["arm"][i] == 1]


def test_checker_colours_are_bright_and_contrast_with_the_text():
    r = A.sample_arms(4000, 9)
    m = r["arm"] == 1
    for pre in ("c1", "c2"):
        col = np.stack([r[f"{pre}_{c}"][m] for c in "rgb"], axis=1)
        lum = (col * A.LUMA).sum(1)
        assert lum.min() >= A.CHECK_MIN_LUM - 1e-3, lum.min()
    assert r["c_contrast_min"][m].min() >= A.CHECK_MIN_CONTRAST - 1e-3
    # ...and the two squares must differ, or the "checkerboard" carries no structure
    assert r["c_separation"][m].min() >= A.CHECK_MIN_SEPARATION - 1e-3


def test_checker_is_a_rotated_checkerboard_of_the_drawn_period():
    """the aliasing stress is real high-frequency structure at an arbitrary angle. assert
    both halves: it is bimodal towards the two colours, and rotating it changes it."""
    r = _checker_rows()[0]
    r = dict(r); r["c_period"] = np.float32(12.0); r["c_theta"] = np.float32(0.0)
    img = A.checkerboard(r, A.PAGE_H, A.RENDER_W)
    c1 = np.array([r["c1_r"], r["c1_g"], r["c1_b"]], np.float32)
    c2 = np.array([r["c2_r"], r["c2_g"], r["c2_b"]], np.float32)
    d1 = np.abs(img - c1).max(-1)
    d2 = np.abs(img - c2).max(-1)
    near = (d1 < 0.02) | (d2 < 0.02)
    assert near.mean() > 0.75, near.mean()          # mostly flat squares, thin AA seams
    assert (d1 < 0.02).mean() > 0.3 and (d2 < 0.02).mean() > 0.3
    rot = dict(r); rot["c_theta"] = np.float32(0.4)
    assert not np.allclose(img, A.checkerboard(rot, A.PAGE_H, A.RENDER_W), atol=1e-3)


def test_checker_period_reaches_past_nyquist_and_is_still_filtered():
    """at the small end of the log-uniform period draw a square is ~1 px. the frame must
    still be a FILTERED signal -- if it were point-sampled the supersampling is wired up
    wrong and the arm degenerates into per-pixel noise."""
    r = dict(_checker_rows()[0])
    r["c_period"] = np.float32(A.CHECK_PERIOD_LO)
    r["c_theta"] = np.float32(0.37)
    img = A.checkerboard(r, A.PAGE_H, A.RENDER_W)
    c1 = np.array([r["c1_r"], r["c1_g"], r["c1_b"]], np.float32)
    c2 = np.array([r["c2_r"], r["c2_g"], r["c2_b"]], np.float32)
    t = ((img - c2) / np.where(np.abs(c1 - c2) < 1e-6, 1.0, c1 - c2))[..., int(
        np.argmax(np.abs(c1 - c2)))]
    assert ((t > 0.15) & (t < 0.85)).mean() > 0.2, "no partial coverage: not filtered"
    assert A.CHECK_PERIOD_LO < 2 * A.SUBPX / A.SUBPX * 2      # past Nyquist by design


# ---- arm 2: subpixel anti-aliasing ---------------------------------------------------
def test_subpixel_spans_grayscale_to_heavy_fringing():
    """the failure mode this exists for: a subpixel filter that is silently achromatic.
    the channel spread must be ~0 at alpha=0 and large at the artifacting end."""
    cov = np.zeros((16, A.RENDER_W), np.float32)
    for x in range(30, A.RENDER_W - 10, 40):
        cov[2:14, x : x + 3] = 1.0

    def spread(alpha, fir, gamma=1.0, order=0):
        r = {"s_alpha": alpha, "s_fir": fir, "s_gamma": gamma, "s_order": order}
        c = A.channel_coverage(cov, r)
        return float((c.max(-1) - c.min(-1)).max())

    assert spread(0.0, 1.0) == 0.0
    narrow = spread(1.0, A.SUB_FIR_LO)
    wide = spread(1.0, A.SUB_FIR_HI)
    assert narrow > 0.5, narrow
    assert wide < narrow / 1.5, (narrow, wide)
    assert 0.0 < spread(0.3, A.SUB_FIR_LO) < narrow


def test_subpixel_stripe_order_flips_the_sign_of_the_fringe():
    """RGB vs BGR must not be cosmetic: if the lanes were not actually reversed the arm
    would only ever teach one chirality of fringe."""
    cov = np.zeros((8, A.RENDER_W), np.float32)
    cov[:, 60:63] = 1.0
    base = {"s_alpha": 1.0, "s_fir": 0.5, "s_gamma": 1.0}
    rgb = A.channel_coverage(cov, {**base, "s_order": 0})
    bgr = A.channel_coverage(cov, {**base, "s_order": 1})
    assert np.allclose(rgb[..., ::-1], bgr, atol=1e-6)
    assert not np.allclose(rgb, bgr, atol=1e-3)


def test_subpixel_gamma_moves_stem_weight():
    cov = np.zeros((8, A.RENDER_W), np.float32)
    cov[:, 60:64] = 0.5
    base = {"s_alpha": 0.0, "s_fir": 1.0, "s_order": 0}
    fat = A.channel_coverage(cov, {**base, "s_gamma": A.SUB_GAMMA_LO}).mean()
    thin = A.channel_coverage(cov, {**base, "s_gamma": A.SUB_GAMMA_HI}).mean()
    assert fat > thin * 1.2, (fat, thin)


# ---- the draw ------------------------------------------------------------------------
def test_arm_draw_is_a_pure_function_of_the_seed():
    a = A.sample_arms(3000, 20260725)
    b = A.sample_arms(3000, 20260725)
    c = A.sample_arms(3000, 20260726)
    for k in a:
        assert np.array_equal(a[k], b[k]), k
    assert not np.array_equal(a["d_theta"], c["d_theta"])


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


def test_arm_draw_spans_its_documented_ranges():
    r = A.sample_arms(20000, 8)
    d, c, s = r["arm"] == 0, r["arm"] == 1, r["arm"] == 2
    assert r["d_order"][d].min() == A.DRAGON_ORDER_LO
    assert r["d_order"][d].max() == A.DRAGON_ORDER_HI
    assert r["d_amp_frac"][d].max() <= A.MAX_AMP_FRAC + 1e-6
    assert r["d_amp_frac"][d].min() >= A.DRAGON_AMP_LO - 1e-6
    assert r["d_theta"].max() > 6.0 and r["d_theta"].min() < 0.3
    assert r["c_period"][c].min() < A.CHECK_PERIOD_LO * 1.05
    assert r["c_period"][c].max() > A.CHECK_PERIOD_HI * 0.95
    assert r["s_alpha"][s].max() > 0.99 and r["s_alpha"][s].min() < 0.30
    assert r["s_fir"][s].min() < A.SUB_FIR_LO * 1.05
    assert r["s_fir"][s].max() > A.SUB_FIR_HI * 0.95
    assert set(np.unique(r["s_order"][s])) == {0, 1}
    # text must be dark and every page must clear the contrast floor against its own
    # background, or the arms are decorating an illegible page
    txt = np.stack([r[f"text_{k}"] for k in "rgb"], 1)
    assert (txt * A.LUMA).sum(1).max() <= A.TEXT_LUM_HI + 1e-3
    assert r["text_bg_contrast"].min() >= 4.5


def test_recorded_arrays_are_compact_and_fixed_width():
    r = A.sample_arms(64, 11)
    assert set(r) == set(A.ARM_DTYPES)
    for k, v in r.items():
        assert v.shape == (64,), k
        assert np.dtype(A.ARM_DTYPES[k]).itemsize <= 4, k


# ---- colour --------------------------------------------------------------------------
def test_srgb_round_trips_every_code_value():
    u = np.arange(256, dtype=np.uint8)
    assert np.array_equal(A.srgb_encode(A.srgb_decode(u)), u)


def test_srgb_is_the_iec_curve_not_a_2_2_power():
    """a plain 2.2 power differs from sRGB by several code values in the toe, which is
    exactly where the +-10% tone field and the dark text both live."""
    lin = np.array([[[0.0, 0.0025, 0.5]]], np.float32)
    got = A.srgb_encode(lin).ravel()
    assert got[0] == 0
    assert got[1] == round(0.0025 * 12.92 * 255)
    assert abs(int(got[2]) - 188) <= 1


def test_contrast_ratio_matches_wcag():
    assert abs(A.contrast_ratio([1, 1, 1], [0, 0, 0]) - 21.0) < 1e-6
    assert abs(A.contrast_ratio([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]) - 1.0) < 1e-9


# ---- PNM -----------------------------------------------------------------------------
def test_parse_pnm_handles_comments_and_both_channel_counts():
    g = np.arange(6, dtype=np.uint8).reshape(2, 3)
    raw = b"P5\n# a comment\n3 2\n255\n" + g.tobytes()
    assert np.array_equal(A.parse_pnm(raw), g)
    c = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
    assert np.array_equal(A.parse_pnm(b"P6\n3  2\n255\n" + c.tobytes()), c)
    with pytest.raises(ValueError):
        A.parse_pnm(b"P4\n3 2\n")


# ---- the codec -----------------------------------------------------------------------
@needs_jxl
def test_q90_round_trip_is_lossy_and_bounded():
    """q90 IS the specification, so this pins its behaviour rather than merely checking a
    round trip: the decode must differ from the input (or the corpus is secretly lossless)
    and must differ by a bounded amount (or the encoder is not at q90)."""
    rows = A.sample_arms(60, 1)
    cov = synthetic_coverage()
    seen = []
    for i in range(6):
        r = {k: v[i] for k, v in rows.items()}
        dec, blob, m = A.render_page(cov, r)
        assert dec.shape == (A.PAGE_H, A.PAGE_W, 3) and dec.dtype == np.uint8
        assert blob[:2] == b"\xff\x0a" or blob[4:12] == b"JXL \r\n\x87\n", blob[:12]
        assert m["q90_rmse"] > 0.0, "the codec is not lossy; this is not q90"
        assert m["q90_rmse"] < 12.0, m["q90_rmse"]
        assert 20.0 < m["q90_psnr"] < 60.0, m["q90_psnr"]
        assert m["jxl_bytes"] < A.PAGE_W * A.PAGE_H * 3, "bigger than raw"
        seen.append(int(m["jxl_bytes"]))
    assert len(set(seen)) > 1, "every page encoded to the same size"


@needs_jxl
def test_decode_is_deterministic_so_the_bitstream_is_a_sufficient_artifact():
    """the npz may store only bitstreams for a large corpus. that is only sound if the
    decode is reproducible, so it is asserted rather than assumed."""
    rows = A.sample_arms(8, 12)
    dec, blob, _ = A.render_page(synthetic_coverage(), {k: v[0] for k, v in rows.items()})
    assert np.array_equal(dec, A.jxl_decode(blob))
    assert np.array_equal(dec, A.jxl_decode(blob))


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
    assert set(meas) == set(A.ARM_MEASURED_DTYPES)
    # the codec characterisation is the ONLY thing the pre-encode buffer is allowed to
    # produce, and it must survive as scalars only -- an array-valued error map would be a
    # lossless-raster reconstruction target wearing a different name
    assert meas["q90_rmse"].shape == () and meas["q90_max_abs"].shape == ()
    # and the returned image really is the decode, not the buffer: it must be a q90 fixed
    # point, i.e. what you get by decoding the bitstream that was actually stored
    assert np.array_equal(dec, A.jxl_decode(blob))


@needs_jxl
def test_codec_version_is_recoverable():
    v = A.codec_version()
    assert "cjxl" in v and "0." in v, v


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


# ---- geometry / tokens ----------------------------------------------------------------
def test_geometry_and_token_arithmetic():
    assert (A.PAGE_W, A.PAGE_H) == (256, 128)
    assert A.RENDER_W == A.PAGE_W * A.SUBPX and A.RENDER_H == A.PAGE_H
    assert A.SUBPX == 3, "subpixel AA needs exactly one sample per RGB emitter"
    assert A.PAGE_W % 8 == 0 and A.PAGE_H % 8 == 0, "whole DCT blocks"
    assert A.PAGE_W <= 256 and A.PAGE_H <= 256, "one JPEG XL group"
    assert A.TOKENS_PER_IMAGE == 128
    assert A.JXL_QUALITY == 90, "there is exactly one codec setting and this is it"


def test_spec_json_is_self_describing():
    import json
    d = json.loads(A.spec_json())
    assert d["codec"]["quality"] == 90
    assert d["arms"] == A.ARMS
    assert d["dragon"]["max_occupancy"] == A.MAX_OCCUPANCY
    assert d["dragon"]["max_amp_frac"] == A.MAX_AMP_FRAC
    assert "lossless" in d["codec"]["note"]
