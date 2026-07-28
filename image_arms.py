"""image_arms.py -- the three augmentation arms, the compositor, and the q90 codec path.

THE DATA IS IMAGES. not text with inductive biases about text bolted on. this module
builds a continuous-tone RGB page out of (a) a grayscale glyph-coverage map produced by
a real TeX engine at 3x horizontal resolution and (b) one of three drawn augmentation
arms, then hands the result to JPEG XL at quality 90. THE q90 DECODE IS THE IMAGE. there
is no other ground truth, and in particular there is no lossless raster anywhere in the
pipeline that a metric could be pointed at: the pre-encode float buffer is a local
variable inside `render_page` and is destroyed when it returns.

WHAT THE PREVIOUS RENDERER DID AND WHY IT IS GONE
-------------------------------------------------
data/prepare_tinystories_latex.py rendered 1-bit PBM via `pdftoppm -mono` and bit-packed
16 bytes/row x 30 rows into 480 tokens at ids 256..511. that is a LOSSLESS RASTER
ENCODING. everything that hung off it -- `ink_pos_weight`, binary BCE, bit-error rate,
ink recall, "exact reconstruction" -- was measuring a bit-packing, not an image. deleted,
not deprecated.

THE THREE ARMS (a partition: each document gets exactly one; see JUDGEMENT CALL 1)
---------------------------------------------------------------------------------
0 "dragon"   -- a TRICHROMATIC field whose value is a function of the signed distance to a
                Heighway dragon curve, randomly rotated/scaled/placed w.r.t. the viewport,
                then blurred by a gaussian whose sigma is itself predicted by that SDF
                (sharp at the curve, smooth away from it). the field's OPACITY comes from
                the SDF; its COLOUR is read off a three-anchor path through CIELAB swept
                across the page by a drawn linear ramp, so the arm traverses a
                perceptually-uniform manifold rather than a tone axis. every anchor clears
                a 15% relative-luminance FLOOR against the background: the arm is plainly
                visible in every single draw. a fractal puts energy at EVERY scale, so a
                codec (or a model) that only works at one scale fails visibly here.
1 "checker"  -- a checkerboard at a drawn rotation and period, in two bright colours that
                both clear a contrast floor against the text colour, drawn BENEATH the
                text. regular near-Nyquist structure at an arbitrary angle is the
                aliasing stress; putting it under the glyphs means foreground and
                background are not separable and no threshold recovers the text.
2 "subpixel" -- apple-style subpixel anti-aliasing, i.e. the 3x horizontal coverage is
                treated as an R,G,B stripe, filtered by a drawn FIR, and blended against
                the grayscale-AA result -- PLUS a chromatic wash: the per-channel
                displacement is a travelling wave at a drawn angle across the page, with
                a drawn number of decaying echo taps behind it. the fringing is therefore
                not a fixed per-glyph property but a field that sweeps the page, and the
                same glyph is distorted differently at the top and the bottom.

WHAT IS NOT HERE, DELIBERATELY
------------------------------
there is no amplitude ceiling, no occupancy cap, no contrast cap, no snippet truncation,
no channel reduction, and no "degenerate draw" fallback that returns a blank field. an
earlier cut of this module had an amplitude CEILING of 10% of background tone on arm 0 and
a 50% occupancy cap enforced by shrinking the draw; both made the rendered task easier to
learn, which is the one thing an augmentation arm must never do. the floor replaced the
ceiling. a draw that is hard stays hard.

GEOMETRY, AND WHY
-----------------
see page.py.
"""

import json
import math
import os
import subprocess

import numpy as np

import page

# ---- geometry --------------------------------------------------------------------
# THE PAGE IS A PAGE: 320 px wide by 960 px tall, i.e. 1:3, portrait. it is fixed, not
# drawn, and nothing in this pipeline sizes it against the text it will hold.
#
# the previous geometry was 256x128 -- landscape, and small enough that a 96-CHARACTER
# SNIPPET had to be cut out of each story to fit. that made the page a function of a
# character budget: the corpus was 96 characters of TinyStories rendered at whatever point
# size kept the ink fraction in range. a whole TinyStory is ~880 characters. a page that
# holds one is 20x the ink, and at 320x960 it holds it at a legible size with room for the
# tall family; a story that still overflows CLIPS, and the clip is the render.
#
# what 320x960 buys the three arms specifically:
#   * 40x120 = 4800 DCT blocks (vs 512), spread over 8 JPEG XL groups of 256x256. the rate
#     allocation is now a real allocation across groups rather than one group's worth of
#     fixed overhead.
#   * the fractal gets log2(960) ~ 9.9 octaves of vertical extent instead of 7.
#   * the arm-2 chromatic wash has somewhere to travel: a wave at an arbitrary angle over a
#     3:1 frame shows several periods on the long axis at wavelengths that are still large
#     compared to a glyph.
# GEOMETRY LIVES IN page.py. `PAGE_W, PAGE_H = 320, 960` used to be here, re-exported by
# page_layout and by the corpus builder and read from 59 sites across the three -- with
# RENDER_W, the mask column width, the LaTeX geometry line and the pdftoppm scale all
# recomputed inline at each one. That shape is what made every render 320x960 while the
# specification said page shapes were drawn: the only way to add a second size was to thread
# two more scalars through 59 call sites. A Page is now passed, and there is no default,
# because a default page size is exactly how the drawn one went missing.
#
# the page is w x h POINTS at 72dpi, so 1 pt == 1 px. the rasteriser is asked for 3x
# horizontal resolution (SUBPX) and 1x vertical, which is precisely the anisotropic sampling
# an RGB-stripe subpixel renderer wants. poppler already antialiases its grayscale output,
# so no vertical supersampling is needed.
SUBPX = page.SUBPX

# COLOUR. all three arms are chromatic -- arm 0 sweeps a CIELAB path, arm 1 specifies two
# bright colours, arm 2 produces channel-correlated fringing and a per-channel wash -- so
# the page is RGB, three channels, everywhere, and there is no grayscale shortcut at any
# point in the pipeline. the compositor works in LINEAR-LIGHT sRGB primaries at float32,
# because (a) subpixel filtering is a physical statement about light emitted by an RGB
# stripe and is only correct in linear light, and (b) "15% relative luminance" is a ratio
# of TONE, which is a linear-light quantity. the buffer is then encoded to 8-bit gamma
# sRGB (IEC 61966-2-1) before it reaches cjxl, because JPEG XL's XYB transform and its
# quality scale are both defined against sRGB-encoded input: handing the encoder
# linear-light samples and calling the result "q90" would be a different codec setting
# wearing the same name.
N_CH = 3

ARMS = ["dragon", "checker", "subpixel"]
ARM_P = [1.0 / 3, 1.0 / 3, 1.0 / 3]

# ---- codec -------------------------------------------------------------------------
# THERE IS EXACTLY ONE CODEC. q90 is not a knob, it is the specification.
JXL_QUALITY = 90
# effort 7 is cjxl's default. it is pinned explicitly because a future default change
# would silently alter every image in the corpus.
JXL_EFFORT = 7
CJXL = os.environ.get("CJXL_BIN", "cjxl")
DJXL = os.environ.get("DJXL_BIN", "djxl")


def codec_version():
    """the exact encoder build, recorded into the npz. the codec IS the specification,
    so its version is part of the data and a corpus without it is not reproducible."""
    out = subprocess.run([CJXL, "--version"], capture_output=True, text=True)
    return (out.stdout + out.stderr).strip().splitlines()[0]


def _ppm(rgb):
    """[H,W,3] uint8 -> binary P6 bytes."""
    h, w = rgb.shape[:2]
    return b"P6\n%d %d\n255\n" % (w, h) + rgb.tobytes()


def parse_pnm(raw):
    """binary P5 (gray) or P6 (rgb) bytes -> uint8 array. pure python/numpy, because the
    only other option is a PIL round-trip that would quietly re-encode."""
    if raw[:2] not in (b"P5", b"P6"):
        raise ValueError(f"not a binary PNM: {raw[:2]!r}")
    ch = 1 if raw[:2] == b"P5" else 3
    fields, i = [], 2
    while len(fields) < 3:
        while i < len(raw) and raw[i : i + 1].isspace():
            i += 1
        if raw[i : i + 1] == b"#":
            while raw[i : i + 1] not in (b"\n", b""):
                i += 1
            continue
        j = i
        while j < len(raw) and not raw[j : j + 1].isspace():
            j += 1
        fields.append(int(raw[i:j]))
        i = j
    w, h, maxv = fields
    if maxv != 255:
        raise ValueError(f"maxval {maxv} != 255")
    a = np.frombuffer(raw[i + 1 : i + 1 + w * h * ch], dtype=np.uint8)
    if a.size != w * h * ch:
        raise ValueError(f"short PNM: {a.size} != {w * h * ch}")
    return a.reshape(h, w) if ch == 1 else a.reshape(h, w, 3)


def jxl_encode(rgb):
    """[H,W,3] uint8 sRGB -> JPEG XL bitstream bytes at quality 90.

    stdin/stdout, no temp files: at ~2 ms of render per page the process spawn is the
    dominant cost and a tempfile round trip would double it."""
    r = subprocess.run(
        [CJXL, "-", "-", "--quality", str(JXL_QUALITY), "--effort", str(JXL_EFFORT),
         "--num_threads", "0", "--quiet"],
        input=_ppm(np.ascontiguousarray(rgb)), capture_output=True)
    if r.returncode != 0 or not r.stdout:
        raise RuntimeError(f"cjxl failed: {r.stderr[-400:].decode(errors='replace')}")
    return r.stdout


def jxl_decode(blob):
    """JPEG XL bitstream -> [H,W,3] uint8 sRGB. THIS is the image."""
    r = subprocess.run([DJXL, "-", "-", "--output_format", "ppm", "--num_threads", "0",
                        "--quiet"], input=blob, capture_output=True)
    if r.returncode != 0 or not r.stdout:
        raise RuntimeError(f"djxl failed: {r.stderr[-400:].decode(errors='replace')}")
    return parse_pnm(r.stdout)


# ---- colour ------------------------------------------------------------------------
LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def srgb_encode(lin):
    """linear-light [0,1] -> 8-bit gamma sRGB. IEC 61966-2-1, including the linear toe."""
    lin = np.clip(lin, 0.0, 1.0)
    out = np.where(lin <= 0.0031308, lin * 12.92,
                   1.055 * np.power(np.maximum(lin, 1e-8), 1 / 2.4) - 0.055)
    return np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8)


def srgb_decode(u8):
    """8-bit gamma sRGB -> linear-light float32 [0,1]."""
    c = np.asarray(u8, dtype=np.float32) / 255.0
    return np.where(c <= 0.04045, c / 12.92,
                    np.power((c + 0.055) / 1.055, 2.4)).astype(np.float32)


def luminance(lin_rgb):
    return float(np.dot(np.asarray(lin_rgb, dtype=np.float64), LUMA))


def contrast_ratio(a, b):
    """WCAG relative-contrast of two LINEAR rgb triples, scalar form. `_contrast_vec` is
    what the draw uses; this is the readable statement of what that vectorised expression
    means, and the two must agree."""
    la, lb = luminance(a), luminance(b)
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


def rel_luminance_contrast(a, bg):
    """|Y(a) - Y(bg)| / Y(bg), i.e. Weber contrast against the background, on LINEAR rgb
    with a trailing colour axis. this is the quantity arm 0's 15% FLOOR is stated in, and
    it is deliberately the same units the deleted 10% CEILING was stated in: the constant
    was inverted in meaning, not replaced by a different measurement."""
    ya = (np.asarray(a, np.float64) * LUMA).sum(axis=-1)
    yb = (np.asarray(bg, np.float64) * LUMA).sum(axis=-1)
    return np.abs(ya - yb) / np.maximum(yb, 1e-6)


# ---- CIELAB ---------------------------------------------------------------------------
# arm 0 interpolates its three anchors along a PERCEPTUALLY-UNIFORM manifold, which means
# CIELAB (D65, sRGB primaries): equal steps in L*a*b* are approximately equal perceptual
# steps, which is exactly false of equal steps in linear rgb (where the same delta is a
# large change near black and invisible near white) and of equal steps in gamma sRGB.
# written out here for the same reason the EDT is: the mac env has no colour library and
# the arms must be drawable without a render box.
_XYZ_FROM_LIN = np.array([[0.4124564, 0.3575761, 0.1804375],
                          [0.2126729, 0.7151522, 0.0721750],
                          [0.0193339, 0.1191920, 0.9503041]], dtype=np.float64)
_LIN_FROM_XYZ = np.linalg.inv(_XYZ_FROM_LIN)
_D65 = np.array([0.9504559, 1.0, 1.0890578], dtype=np.float64)
_LAB_D = 6.0 / 29.0


def _lab_f(t):
    return np.where(t > _LAB_D ** 3, np.cbrt(np.maximum(t, 0.0)),
                    t / (3 * _LAB_D ** 2) + 4.0 / 29.0)


def _lab_finv(t):
    return np.where(t > _LAB_D, t ** 3, 3 * _LAB_D ** 2 * (t - 4.0 / 29.0))


def linear_to_lab(lin):
    """linear-light sRGB [...,3] -> CIE L*a*b* [...,3]."""
    xyz = np.asarray(lin, np.float64) @ _XYZ_FROM_LIN.T / _D65
    fx, fy, fz = _lab_f(xyz[..., 0]), _lab_f(xyz[..., 1]), _lab_f(xyz[..., 2])
    return np.stack([116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)], axis=-1)


def lab_to_linear(lab):
    """CIE L*a*b* [...,3] -> linear-light sRGB [...,3]. MAY BE OUT OF GAMUT; callers
    either clip (pixels) or use lab_to_linear_in_gamut (anchors, where the luminance
    contract must survive)."""
    lab = np.asarray(lab, np.float64)
    fy = (lab[..., 0] + 16) / 116
    fx, fz = fy + lab[..., 1] / 500, fy - lab[..., 2] / 200
    xyz = np.stack([_lab_finv(fx), _lab_finv(fy), _lab_finv(fz)], axis=-1) * _D65
    return xyz @ _LIN_FROM_XYZ.T


def lab_to_linear_in_gamut(lab, steps=16):
    """as lab_to_linear, but chroma is reduced (L* HELD EXACTLY) until the result is inside
    the sRGB cube.

    holding L* is the whole point: arm 0's contrast floor is a statement about luminance,
    and L* determines luminance alone. clipping the rgb triple instead would move Y and
    could drop an anchor back under the floor -- silently, and in the direction that makes
    the arm easier to see through. so the chroma is what gives."""
    lab = np.asarray(lab, np.float64)
    lo = np.zeros(lab.shape[:-1])
    hi = np.ones(lab.shape[:-1])
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        trial = np.stack([lab[..., 0], lab[..., 1] * mid, lab[..., 2] * mid], axis=-1)
        rgb = lab_to_linear(trial)
        ok = (rgb >= -1e-6).all(axis=-1) & (rgb <= 1 + 1e-6).all(axis=-1)
        lo = np.where(ok, mid, lo)
        hi = np.where(ok, hi, mid)
    out = lab_to_linear(np.stack([lab[..., 0], lab[..., 1] * lo, lab[..., 2] * lo],
                                 axis=-1))
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def delta_e_00(lab1, lab2):
    """CIEDE2000 colour difference between two [...,3] L*a*b* arrays.

    WHY THE FULL FORMULA AND NOT EUCLIDEAN dE*ab: the constraint arm 2 needs is "these two
    colours are far apart AND the same lightness". dE*ab in that regime is dominated by the
    chroma difference measured in a space where a blue-yellow step and a red-green step of
    equal euclidean length are not equally visible, so a floor stated in dE*ab is a
    different floor at different hues -- and hue is drawn uniformly here. dE00's SC/SH/RT
    terms exist precisely to flatten that. verified against the 34 Sharma-Wu-Dalal test
    pairs in lint_chromatic_floor.py, which is where the transcription is checked; a
    hand-typed dE00 that is wrong in the RT term is wrong by ~1 unit and nothing else in
    this file would notice."""
    lab1 = np.asarray(lab1, np.float64)
    lab2 = np.asarray(lab2, np.float64)
    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]
    C1, C2 = np.hypot(a1, b1), np.hypot(a2, b2)
    Cb = 0.5 * (C1 + C2)
    Cb7 = Cb ** 7
    G = 0.5 * (1.0 - np.sqrt(Cb7 / (Cb7 + 25.0 ** 7)))
    a1p, a2p = (1 + G) * a1, (1 + G) * a2
    C1p, C2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0
    zero = (C1p * C2p) == 0.0
    dLp = L2 - L1
    dCp = C2p - C1p
    dh = h2p - h1p
    dh = np.where(dh > 180.0, dh - 360.0, np.where(dh < -180.0, dh + 360.0, dh))
    dh = np.where(zero, 0.0, dh)
    dHp = 2.0 * np.sqrt(C1p * C2p) * np.sin(np.radians(dh) / 2.0)
    Lbp = 0.5 * (L1 + L2)
    Cbp = 0.5 * (C1p + C2p)
    hsum = h1p + h2p
    hbp = np.where(zero, hsum,
                   np.where(np.abs(h1p - h2p) <= 180.0, hsum / 2.0,
                            np.where(hsum < 360.0, (hsum + 360.0) / 2.0,
                                     (hsum - 360.0) / 2.0)))
    T = (1.0 - 0.17 * np.cos(np.radians(hbp - 30.0))
         + 0.24 * np.cos(np.radians(2 * hbp))
         + 0.32 * np.cos(np.radians(3 * hbp + 6.0))
         - 0.20 * np.cos(np.radians(4 * hbp - 63.0)))
    dTheta = 30.0 * np.exp(-(((hbp - 275.0) / 25.0) ** 2))
    Cbp7 = Cbp ** 7
    Rc = 2.0 * np.sqrt(Cbp7 / (Cbp7 + 25.0 ** 7))
    SL = 1.0 + 0.015 * (Lbp - 50.0) ** 2 / np.sqrt(20.0 + (Lbp - 50.0) ** 2)
    SC = 1.0 + 0.045 * Cbp
    SH = 1.0 + 0.015 * Cbp * T
    RT = -np.sin(np.radians(2 * dTheta)) * Rc
    return np.sqrt((dLp / SL) ** 2 + (dCp / SC) ** 2 + (dHp / SH) ** 2
                   + RT * (dCp / SC) * (dHp / SH))


# ---- what a misimplementation must lose ---------------------------------------------
# these two numbers are not diagnostics. they are LOWER BOUNDS on the relative squared
# error of two specific wrong implementations of this corpus, computed on the page that was
# actually stored, and they are recorded per document so that "we ran it in greyscale" and
# "we modelled each 16x16 patch as one colour" are both statements that can be priced.
#
#   gloss_grey  -- P is the projection v -> v - (LUMA.v)(1,1,1), i.e. the residual left by
#                  ANY reconstruction that is grey at every pixel. divided by the page's
#                  total variance, so it is the fraction of the page a greyscale model
#                  cannot represent AT ALL, whatever else it gets right. a corpus whose
#                  arm-2 pages have gloss_grey near 1 is a corpus in which a greyscale
#                  implementation loses the text and nothing else.
#   gloss_patch -- the same projection applied to what is left after the per-patch mean is
#                  removed, i.e. the chroma detail that no model whose token is one colour
#                  per patch could carry.
#
# GLOSS_PATCH IS THE METRIC'S OWN SCALE, not the page's. It used to be `PATCH = 16` with a
# companion `TOKENS_PER_IMAGE = (PAGE_W // PATCH) * (PAGE_H // PATCH) = 1200`, described as
# "the EXACT patch grid this repo tokenises on". This repo does not tokenise on a patch grid
# -- it tokenises Morton runs of wavelet coefficients, which have no patch and no fixed count
# per image -- and 1200 was never the token budget. The constant survives only as the window
# this particular garishness statistic averages over.
GLOSS_PATCH = 16


def gloss(img):
    """decoded uint8 sRGB page [h,w,3] -> (gloss_grey, gloss_patch).

    NOT BOUNDED BY 1, and the reason is worth stating rather than normalising away: P is the
    OBLIQUE projection v -> v - (LUMA.v)(1,1,1), because that is literally what a greyscale
    pipeline computes -- take luma, put it in all three channels. an oblique projection can
    lengthen a vector, so a saturated page's luma-replicated reconstruction can be further
    from the page than the page's own mean is, and gloss_grey comes out above 1. measured up
    to 1.37 on a 300-page build. an orthogonal projection would be bounded, but it would be
    the residual of a reconstruction nobody writes."""
    x = np.asarray(img, np.float64)
    tot = float(((x - x.mean(axis=(0, 1))) ** 2).sum(axis=2).mean())
    if tot < 1e-12:
        return 0.0, 0.0

    def _grey_residual(v):
        # SAME ACCELERATE TRAP as the dragon rotation: on macOS/arm64 numpy hands a large
        # matmul to Apple Accelerate, which leaves divide-by-zero/overflow/invalid set in
        # the FPE status register from lanes in its padded SIMD tail, and numpy reports
        # them after a call whose result is exactly correct. Drawn page shapes push this
        # projection past the size threshold where the corpus's fixed page never did.
        # Suppressed and then CHECKED, because a warning that fires on clean data is a
        # warning that cannot report dirty data.
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            r = v - (v @ LUMA.astype(np.float64))[..., None]
        if not np.isfinite(r).all():
            raise FloatingPointError("gloss projection produced non-finite values")
        return float(((r - r.mean(axis=(0, 1))) ** 2).sum(axis=2).mean())

    h, w, _ = x.shape
    k = GLOSS_PATCH
    ph, pw = h // k, w // k
    pm = x[:ph * k, :pw * k].reshape(ph, k, pw, k, N_CH).mean(axis=(1, 3))
    res = x[:ph * k, :pw * k] - np.repeat(np.repeat(pm, k, 0), k, 1)
    return _grey_residual(x) / tot, _grey_residual(res) / tot


# ---- exact euclidean distance transform (Felzenszwalb & Huttenlocher 2012) ----------
# needed for the dragon SDF. written out here rather than imported from scipy because
# scipy is not a dependency of this repo's mac env and the arms must be testable without
# a render box. exact, not an approximation -- verified against brute force in the tests.
_INF = 1e20


def _edt1d(f):
    """[m, n] float -> squared EDT along axis 1, vectorised over axis 0."""
    m, n = f.shape
    rows = np.arange(m)
    v = np.zeros((m, n), np.int64)
    z = np.empty((m, n + 1), np.float64)
    z[:, 0], z[:, 1] = -_INF, _INF
    k = np.zeros(m, np.int64)
    for q in range(1, n):
        while True:
            vk = v[rows, k]
            s = ((f[:, q] + q * q) - (f[rows, vk] + vk * vk)) / (2.0 * (q - vk))
            bad = s <= z[rows, k]
            if not bad.any():
                break
            k[bad] -= 1
        k += 1
        v[rows, k] = q
        z[rows, k] = s
        z[rows, k + 1] = _INF
    out = np.empty((m, n), np.float64)
    k[:] = 0
    for q in range(n):
        while True:
            adv = z[rows, k + 1] < q
            if not adv.any():
                break
            k[adv] += 1
        vk = v[rows, k]
        out[:, q] = (q - vk) ** 2 + f[rows, vk]
    return out


def edt(mask):
    """[H,W] bool -> exact euclidean distance (px) from each pixel to the nearest True."""
    f = np.where(np.asarray(mask, bool), 0.0, _INF)
    f = _edt1d(f)                      # along W
    f = _edt1d(f.T).T                  # along H
    return np.sqrt(np.maximum(f, 0.0)).astype(np.float32)


# ---- separable gaussian blur --------------------------------------------------------
def gauss_kernel(sigma):
    if sigma <= 1e-6:
        return np.array([1.0], np.float32)
    r = max(1, int(math.ceil(3.0 * sigma)))
    x = np.arange(-r, r + 1, dtype=np.float32)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    return (k / k.sum()).astype(np.float32)


def blur(a, sigma):
    """separable gaussian with edge clamping. shift-and-add: for the sigmas used here
    (<= ~12 px, so <= 73 taps on a 320x960 frame) this is a few ms and needs no fft."""
    k = gauss_kernel(sigma)
    if k.size == 1:
        return np.asarray(a, np.float32)
    r = k.size // 2
    out = np.zeros_like(a, dtype=np.float32)
    pad = np.pad(a, ((0, 0), (r, r)), mode="edge")
    for i, w in enumerate(k):
        out += w * pad[:, i : i + a.shape[1]]
    pad = np.pad(out, ((r, r), (0, 0)), mode="edge")
    out = np.zeros_like(out)
    for i, w in enumerate(k):
        out += w * pad[i : i + a.shape[0], :]
    return out


def varblur(a, sigma_map, sigmas):
    """gaussian blur whose MAGNITUDE varies per pixel: `a` is blurred at each level in
    `sigmas` and the levels are interpolated in log2(sigma) by `sigma_map`.

    this is the "gaussian blur whose magnitude is predicted by the SDF" -- the point is
    that the result is sharp where the SDF says the dragon boundary is and smooth where
    it says open space, so the field carries structure at every scale the fractal has
    rather than at one scale chosen by hand."""
    sigmas = np.asarray(sigmas, np.float32)
    levels = np.stack([blur(a, float(s)) for s in sigmas])          # [L,H,W]
    lg = np.log2(np.maximum(sigmas, 1e-3))
    t = np.clip(np.log2(np.maximum(sigma_map, 1e-3)), lg[0], lg[-1])
    i = np.clip(np.searchsorted(lg, t) - 1, 0, len(lg) - 2)
    w = (t - lg[i]) / np.maximum(lg[i + 1] - lg[i], 1e-6)
    hh, ww = np.meshgrid(np.arange(a.shape[0]), np.arange(a.shape[1]), indexing="ij")
    return (levels[i, hh, ww] * (1 - w) + levels[i + 1, hh, ww] * w).astype(np.float32)


# ---- arm 0: the dragon curve --------------------------------------------------------
DRAGON_ORDER_LO, DRAGON_ORDER_HI = 11, 15     # 2^order segments; 15 -> 32768
# the fractal has to be resolved: below order ~11 the "curve" is a handful of visible right
# angles across a 320x960 frame and there is no multi-scale content at all, and above ~15
# consecutive segments land inside one pixel and the extra orders buy nothing but time.
DRAGON_SCALE_LO, DRAGON_SCALE_HI = 0.50, 3.00  # multiple of the page's SHORT SIDE spanned by
                                               # the curve's bounding box. 3.0 spans the
                                               # long axis and overflows the short one.
                                               # NOTHING trims it back: a draw that fills
                                               # the page fills the page.
DRAGON_BAND_LO, DRAGON_BAND_HI = 1.0, 6.0      # px; SDF -> field ramp width
DRAGON_REACH_LO, DRAGON_REACH_HI = 4.0, 40.0   # px; outside falloff of the halo
DRAGON_S0_LO, DRAGON_S0_HI = 0.4, 1.6          # px; blur sigma AT the curve
DRAGON_SK_LO, DRAGON_SK_HI = 0.05, 0.55        # blur sigma growth per px of |SDF|
DRAGON_SIGMA_MAX = 12.0
DRAGON_SIGMA_LEVELS = (0.0, 1.0, 2.5, 6.0, 12.0)

# CONTRAST: A FLOOR, NOT A CEILING.  each of the three CIELAB anchors sits at a Weber
# luminance contrast of at least DRAGON_CONTRAST_FLOOR against the page background, and
# the drawn value goes up to 0.85 -- an anchor that is nearly black on a bright page. the
# previous cut of this file drew the amplitude in [0.02, 0.10] and asserted a 0.10 CEILING,
# which is the same constant with the inequality the wrong way round: it guaranteed the arm
# was always nearly invisible, i.e. it guaranteed the augmentation could be ignored. a
# ceiling on an augmentation's visibility is a rule whose only effect is to make the task
# easier, so it is gone and the floor is what is asserted.
DRAGON_CONTRAST_FLOOR = 0.15
DRAGON_CONTRAST_LO, DRAGON_CONTRAST_HI = 0.15, 0.85
DRAGON_CHROMA_LO, DRAGON_CHROMA_HI = 8.0, 70.0   # CIELAB chroma of the anchors, before
                                                 # the in-gamut chroma reduction
# the ramp that sweeps the three-anchor path across the page. wavelength in px: at 60 px
# the ramp cycles 16 times down the long axis (colour varies within a text line), at 900 px
# barely once (the page has a top colour and a bottom colour).
DRAGON_RAMP_LAM_LO, DRAGON_RAMP_LAM_HI = 60.0, 900.0
DRAGON_LUT = 512          # entries in the Lab->linear ramp LUT, linearly interpolated in
                          # linear light between entries. the whole path is <= ~200 dE, so
                          # a LUT step is <= 0.4 dE -- below a just-noticeable difference,
                          # and the interpolation removes the step entirely.


def dragon_points(order):
    """Heighway dragon of the given order as a [2^order+1, 2] float array.

    construction: the order-n curve is the order-(n-1) curve followed by a copy of itself
    reversed and rotated a quarter turn about its endpoint. exact in integer arithmetic
    if you like, but float is fine at these magnitudes."""
    p = np.array([[0.0, 0.0], [1.0, 0.0]])
    for _ in range(order):
        end = p[-1]
        q = p[:-1][::-1] - end
        q = np.stack([-q[:, 1], q[:, 0]], axis=1) + end       # rotate +90 deg
        p = np.concatenate([p, q])
    return p


def _draw_polyline(pts, h, w):
    """rasterise a polyline into an [h,w] bool mask, 1 px wide, pure numpy.

    every segment is sampled at unit steps along its longer axis. the dragon's segments
    are all the same length by construction, so this is one vectorised pass and not a
    per-segment loop."""
    a, b = pts[:-1], pts[1:]
    n = int(max(2, math.ceil(np.abs(b - a).max()) + 1))
    t = np.linspace(0.0, 1.0, n)[None, :, None]
    q = a[:, None, :] * (1 - t) + b[:, None, :] * t           # [S,n,2]
    xi = np.rint(q[..., 0]).astype(np.int64).ravel()
    yi = np.rint(q[..., 1]).astype(np.int64).ravel()
    keep = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
    m = np.zeros((h, w), bool)
    m[yi[keep], xi[keep]] = True
    return m


_FILL_ROW_CHUNK = 32


def enclosed_region(curve):
    """[h,w] bool curve -> [h,w] bool: the plane a flood fill from the BORDER cannot reach.

    THIS REPLACES AN EVEN-ODD SCANLINE FILL, and the fill was the source of the straight
    lines that hop across every dragon rendered so far. The Heighway dragon is an OPEN,
    self-touching curve; even-odd needs a closed one, so the old code closed it by joining
    the last point back to the first:

        p = np.concatenate([pts, pts[:1]])

    That join is a chord 188-374 px long across a 320 px page, and the parity flips along its
    whole length -- so the field saturated to +1 on one side of a perfectly straight line
    that is not part of the curve. Measured against the honest interior: at order 15 the fill
    called 14.6% of the page "inside" where 3.6% is enclosed, and 14.5% of the page
    disagreed. Three quarters of the interior was the artifact. `dragon_field`'s own
    docstring promises "a fine-grained fractal texture rather than a flat plateau", and the
    chord delivered precisely the flat plateau it disclaims.

    An open curve has no interior, but it does enclose HOLES, and those are well defined
    without choosing a closure: label the complement, find which components touch the frame,
    and everything else is enclosed. No chord exists to leak. It is also 13x cheaper --
    1.64 ms/page against 20.91 -- because it never builds a crossings table."""
    from scipy import ndimage
    free = ~curve
    lab, _ = ndimage.label(free)
    frame = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    return free & ~np.isin(lab, frame[frame > 0])


def dragon_field(row, pg):
    """-> field [h,w] float32 in [-1,1], normalised so its peak magnitude is exactly 1.

    field(x) = varblur( clip(-sdf/band, -1, 1) * exp(-(max(sdf,0)/reach)^2) )

    the magnitude inside the dragon is proportional to the distance to the curve, and for
    an order->12 dragon the curve threads its own interior, so that magnitude is a
    fine-grained fractal texture rather than a flat plateau. outside, a negative halo
    decays over `reach`. the varblur sigma is s0 + sk*|sdf|, i.e. predicted by the SDF.

    THERE IS NO SIZE CAP AND NO FALLBACK. the earlier cut shrank the curve until its
    silhouette covered <= 42% of the page and then trimmed the halo until the field moved
    <= 50%, and returned a ZERO FIELD in three separate places (curve off-page, peak too
    small, trims exhausted) -- i.e. the corpus could contain dragon-arm pages with no
    dragon on them, which is an augmentation arm silently switching itself off. the draw
    is now constructed so the curve always meets the page (see sample_arms) and whatever
    it covers, it covers."""
    h, w = pg.h, pg.w
    order = int(row["d_order"])
    pts = dragon_points(order)
    pts0 = pts - pts.mean(axis=0)
    th = float(row["d_theta"])
    rot = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    # TRAP: on macOS/arm64, numpy 2.x hands matmul to Apple Accelerate above n=1600 rows,
    # and Accelerate leaves divide-by-zero/overflow/invalid set in the FPE status register
    # from lanes in its padded SIMD tail.  numpy reads those flags after the call and warns.
    # `np.ones((1600,2)) @ np.ones((2,2))` reproduces it with an exactly correct result.
    # An order>=11 dragon has 2^order+1 >= 2049 points, so every large draw trips it.
    # Suppressed rather than tolerated, because a warning that fires on clean data is a
    # warning that cannot report dirty data -- hence the explicit check, which is the thing
    # the noise was pretending to be.  Corpus prep, not a hot path.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        pts0 = pts0 @ rot.T
    if not np.isfinite(pts0).all():
        raise FloatingPointError(f"dragon rotation produced non-finite points "
                                 f"(order={order}, theta={th})")
    span = max(float(np.abs(pts0).max()) * 2.0, 1e-6)
    unit = pts0 / span * pg.short_side * float(row["d_scale"])
    centre = np.array([float(row["d_cx"]) * w, float(row["d_cy"]) * h])
    pts = unit + centre
    curve = _draw_polyline(pts, h, w)
    if not curve.any():
        # sample_arms places the centre inside the page and DRAGON_SCALE_LO spans half the
        # short axis, so this cannot happen; it is an assert rather than a zero field
        # because a zero field is the arm switching itself off.
        raise AssertionError(f"dragon curve missed the page entirely "
                             f"(scale={float(row['d_scale'])}, cx={float(row['d_cx'])}, "
                             f"cy={float(row['d_cy'])})")
    inside = enclosed_region(curve)
    d = edt(curve)
    sdf = np.where(inside, -d, d).astype(np.float32)

    band = float(row["d_band"])
    reach = float(row["d_reach"])
    g = np.clip(-sdf / band, -1.0, 1.0)
    g = g * np.exp(-(np.maximum(sdf, 0.0) / reach) ** 2)
    smap = np.clip(float(row["d_s0"]) + float(row["d_sk"]) * np.abs(sdf),
                   0.0, DRAGON_SIGMA_MAX)
    f = varblur(g.astype(np.float32), smap, DRAGON_SIGMA_LEVELS)
    peak = float(np.abs(f).max())
    if peak < 1e-6:
        raise AssertionError(f"dragon field is flat (peak {peak:g}); the curve is on the "
                             f"page, so this is a bug, not a draw")
    return (f / peak).astype(np.float32)


def dragon_ramp_lut(row, bg_lin):
    """the three CIELAB anchors and the [DRAGON_LUT, 3] linear-light ramp between them.

    the anchors are constructed IN LAB from the background's own L*: each is placed at a
    signed L* offset whose corresponding luminance is exactly (1 +- contrast) times the
    background's, with the sign chosen toward whichever side of the background has room,
    and then given a drawn hue at a drawn chroma. the chroma is reduced (never the L*) if
    that lands outside the sRGB cube, so the Weber contrast of every anchor is EXACTLY the
    drawn value and the >= 15% floor holds by construction rather than by rejection."""
    y_bg = float(np.dot(np.asarray(bg_lin, np.float64), LUMA))
    lab_bg = linear_to_lab(np.asarray(bg_lin, np.float64))
    anchors = np.zeros((3, 3), np.float64)
    for i in range(3):
        c = float(row[f"d_contrast{i}"])
        up = y_bg * (1.0 + c) <= 1.0
        # `up` is a GAMUT question, not a visibility one: both signs realise the same |c|.
        y_t = y_bg * (1.0 + c) if up else y_bg * (1.0 - c)
        l_t = 116.0 * _lab_f(y_t) - 16.0
        hue = float(row[f"d_hue{i}"])
        chroma = float(row[f"d_chroma{i}"])
        anchors[i] = [l_t, chroma * math.cos(hue), chroma * math.sin(hue)]
    rgb = lab_to_linear_in_gamut(anchors)                      # [3,3] linear, in gamut
    u = np.linspace(0.0, 1.0, DRAGON_LUT)
    seg = np.where(u < 0.5, 0, 1)
    t = np.where(u < 0.5, u * 2.0, (u - 0.5) * 2.0)[:, None]
    path = anchors[seg] * (1 - t) + anchors[seg + 1] * t       # piecewise-linear IN LAB
    lut = lab_to_linear_in_gamut(path)
    contrasts = rel_luminance_contrast(rgb, np.asarray(bg_lin, np.float64)[None, :])
    return lut.astype(np.float32), rgb, contrasts.astype(np.float64)


def dragon_layer(row, bg_lin, pg):
    """-> (rgb layer [h,w,3] linear, occupancy fraction, min anchor contrast).

    OPACITY is |field|; COLOUR is the CIELAB ramp sampled by a linear spatial ramp at the
    drawn angle, so all three anchors appear on every page (a sine sweeps the whole path)
    and the colour of the fractal is a function of WHERE it is, not of how deep in it you
    are. that separation is deliberate: tying colour to the SDF would put the middle anchor
    exactly where the opacity is zero, i.e. would make a third of the manifold invisible."""
    h, w = pg.h, pg.w
    f = dragon_field(row, pg)
    lut, _anchors, contrasts = dragon_ramp_lut(row, bg_lin)
    yy = np.arange(h, dtype=np.float32)[:, None]
    xx = np.arange(w, dtype=np.float32)[None, :]
    th, lam = float(row["d_ramp_theta"]), float(row["d_ramp_lambda"])
    s = (xx * math.cos(th) + yy * math.sin(th)) * (2 * math.pi / lam) \
        + float(row["d_ramp_phase"])
    u = 0.5 + 0.5 * np.sin(s)                                   # [h,w] in [0,1]
    idx = u * (DRAGON_LUT - 1)
    i0 = np.clip(np.floor(idx).astype(np.int32), 0, DRAGON_LUT - 2)
    fr = (idx - i0)[..., None].astype(np.float32)
    col = lut[i0] * (1 - fr) + lut[i0 + 1] * fr                 # [h,w,3] linear
    a = np.abs(f)[..., None]
    layer = np.asarray(bg_lin, np.float32)[None, None, :] * (1 - a) + col * a
    # OCCUPANCY is MEASURED, not bounded: the fraction of the page where the arm moves at
    # least one 8-bit code value in some channel, compared AFTER the sRGB transfer function
    # because that is where code values live. it is recorded per document so the realised
    # coverage of the arm is auditable; nothing acts on it.
    q_bg = srgb_encode(np.broadcast_to(np.asarray(bg_lin, np.float32), (1, 1, 3)))
    occ = float((np.abs(srgb_encode(layer).astype(np.int16) - q_bg.astype(np.int16))
                 .max(axis=2) >= 1).mean())
    return layer.astype(np.float32), occ, float(contrasts.min())


# ---- arm 1: the rotated checkerboard ------------------------------------------------
# THE PERIOD IS IN X-HEIGHTS, NOT PIXELS, and that change is the same one this repo already
# had to make for leading: a constant expressed in absolute px means one thing against 24 pt
# cmr and something else entirely against 8 pt condensed cmtt, and the draw does not know
# which it got. MEASURED over 300 pages under the absolute draw: the checker cell was a
# median 1.07 x-heights, i.e. the background's own texture ran at the same spatial frequency
# as the letters sitting on it, on every page rather than on a drawn few.
CHECK_PERIOD_XH_LO, CHECK_PERIOD_XH_HI = 0.55, 4.5     # x-heights, log-uniform
CHECK_PERIOD_PX_LO, CHECK_PERIOD_PX_HI = 2.0, 48.0     # absolute backstop, px
CHECK_SS_Y, CHECK_SS_X = 4, 2                  # supersampling used to box-filter it.
                                               # NOT enough to remove the moire -- the
                                               # moire is the content -- but enough that
                                               # the frame is a filtered signal rather
                                               # than a point-sampled one.
CHECK_MIN_LUM = 0.45                           # linear; "bright"
CHECK_SAT_LO, CHECK_SAT_HI = 0.25, 0.85        # "two bright COLOURS", so both squares are
                                               # drawn with real chroma. the previous draw
                                               # was U(0, 0.30), which put a third of the
                                               # arm's pairs within 0.1 of neutral -- two
                                               # bright greys separated by luminance, which
                                               # is a weaker aliasing target than two hues
                                               # and is not what the arm is specified as.
CHECK_MIN_CONTRAST = 4.5                       # vs the text colour, WCAG AA
CHECK_MIN_SEPARATION = 0.30                    # min per-channel linear difference between
                                               # the two squares. without it the pair is
                                               # occasionally near-identical and the
                                               # "checkerboard" carries no high-frequency
                                               # content at all -- the arm would silently
                                               # degrade to a flat background on part of
                                               # its own stratum.


def checkerboard(row, pg):
    """-> [h,w,3] float32 linear-light. `w` is the 3x subpixel grid the compositor uses,
    so the horizontal axis is already 3x; CHECK_SS_* supersamples on top of that.

    the box filter is applied to the PARITY (a scalar) and the two colours are mixed by the
    filtered parity afterwards, which is identical arithmetic to filtering the colour image
    -- the mix is affine -- at a third of the memory. at 960x960x4x2 the colour form is a
    350 MB temporary per page per worker, which is not a thing to allocate 14 times over."""
    h, w = pg.h, pg.render_w
    sy, sx = CHECK_SS_Y, CHECK_SS_X
    # sample positions in PAGE pixel units so `period` is in real px, not subpixels.
    # FLOAT64: the parity below is an integer predicate and u reaches ~64 at the short
    # periods, leaving float32 ~17 bits under the integer -- cell boundaries then land
    # wherever rounding puts them, which made this function disagree with itself by 2.7
    # 8-bit levels between numpy and CUDA. The lattice is one array; double is free here.
    yy = (np.arange(h * sy, dtype=np.float64) + 0.5) / sy
    xx = (np.arange(w * sx, dtype=np.float64) + 0.5) / (sx * SUBPX)
    th = float(row["c_theta"])
    ct, st = math.cos(th), math.sin(th)
    p = float(row["c_period_px"])
    # the phases are FRACTIONS OF A PERIOD, added after the division: the period is resolved
    # from the page's point size, so a phase stored in px would mean a different fraction of
    # the cell on every page and the draw could not say what it was drawing.
    u = (xx[None, :] * ct - yy[:, None] * st) / p + float(row["c_phase_x"])
    v = (xx[None, :] * st + yy[:, None] * ct) / p + float(row["c_phase_y"])
    par = ((np.floor(u).astype(np.int64) + np.floor(v).astype(np.int64)) & 1
           ).astype(np.float32)
    alpha = par.reshape(h, sy, w, sx).mean(axis=(1, 3))[..., None]     # [h,w,1]
    a = np.array([row["c1_r"], row["c1_g"], row["c1_b"]], np.float32)
    b = np.array([row["c2_r"], row["c2_g"], row["c2_b"]], np.float32)
    return (a[None, None, :] * (1.0 - alpha) + b[None, None, :] * alpha).astype(np.float32)


# ---- arm 2: apple-style subpixel anti-aliasing --------------------------------------
# APPLINESS. apple's renderer differed from ClearType in three ways that are all visible
# in the raster, and all three are drawn per document rather than fixed:
#   s_alpha  -- how much of the result is subpixel vs plain grayscale AA. 0 is grayscale,
#               1 is full RGB-stripe. this is "how apple is it".
#   s_fir    -- the width (in SUBPIXELS) of the fringe-suppression FIR. a narrow filter
#               leaves strong chromatic fringes (heavy artifacting), a wide one converges
#               to grayscale. this is "how much artifacting".
#   s_gamma  -- coverage gamma. apple famously did NOT thin stems the way ClearType did;
#               gamma < 1 fattens and darkens, gamma > 1 thins. this is the other half of
#               the look and it interacts with the fringing.
#   s_order  -- RGB vs BGR stripe order, so the sign of the fringe is not a constant.
SUB_ALPHA_LO, SUB_ALPHA_HI = 0.25, 1.0
SUB_FIR_LO, SUB_FIR_HI = 0.40, 2.20       # subpixels. below ~0.4 the FIR is a delta
                                          # and the result is raw stripe sampling rather
                                          # than any renderer's idea of subpixel AA; at
                                          # 2.2 it has converged to grayscale.
SUB_GAMMA_LO, SUB_GAMMA_HI = 0.60, 1.35
SUB_ORDERS = ["rgb", "bgr"]
SUB_FIR_TAPS = 9

# THE WASH. apple's renderer is where arm 2 starts, not where it stops. the per-channel
# displacement is a TRAVELLING WAVE across the page at a drawn angle, with a drawn number
# of decaying echo taps trailing each channel along the wave's direction -- the chromatic
# smear of a badly-keyed lyric video, which is the point: it is a spatially varying,
# channel-correlated distortion, so a model cannot learn ONE fringe profile and apply it
# everywhere, and a codec cannot treat the three channels as independently quantisable.
#   w_theta  -- the wash direction. U(0, 2pi): arbitrary, not axis-aligned.
#   w_lambda -- wavelength in PAGE px. 40 px is roughly a text line, 420 px is a third of
#               the page, so the corpus spans "every line is smeared differently" to "the
#               top of the page and the bottom of the page disagree".
#   w_amp_xh -- peak displacement in X-HEIGHTS. the floor is 0.05, i.e. always a visible
#               fraction of a letter: there is no draw in which the wash does nothing, and
#               no draw in which it moves a channel further than half a letter either.
#   w_chan   -- the phase step between R, G and B. this is what makes the displacement
#               CHROMATIC rather than a plain wobble: at 2pi/3 the channels are maximally
#               out of phase and the smear separates into colour.
#   w_echoes -- ghost taps behind the leading copy, 2..5. never 0: an echo filter that
#               sometimes has no echo is a draw that quietly turns the effect off.
#   w_gain   -- geometric weight decay per tap.
#   w_step   -- displacement multiplier per tap, so echoes are not evenly spaced when it
#               is not 1.
WASH_LAM_LO, WASH_LAM_HI = 40.0, 420.0
# THE AMPLITUDE IS IN X-HEIGHTS. Under the absolute-pixel draw this was the single largest
# cause of illegible pages: MEASURED over 300 pages, the median per-channel displacement was
# 8.5 STEM WIDTHS, and 45% of arm-2 documents displaced the channels FURTHER THAN A LETTER IS
# TALL. That is not a chromatic fringe, it is obliteration, and no recorded floor saw it
# because every floor in this file was a statement about colour and this is a statement about
# geometry. The floor below still guarantees the wash never does nothing -- it is just
# expressed against the thing being washed.
WASH_AMP_XH_LO, WASH_AMP_XH_HI = 0.05, 0.45    # x-heights
WASH_AMP_PX_LO, WASH_AMP_PX_HI = 0.5, 20.0     # absolute backstop, px
WASH_CHAN_LO, WASH_CHAN_HI = 0.35, 2.10
WASH_ECHO_LO, WASH_ECHO_HI = 2, 5
WASH_GAIN_LO, WASH_GAIN_HI = 0.35, 0.85
WASH_STEP_LO, WASH_STEP_HI = 0.6, 1.8

# ---- arm 2's colour contract: LEGIBLE, AND INVISIBLE IN GREYSCALE --------------------
# arm 2 had no legibility floor at all. arm 1 carries WCAG >= 4.5 against the text and arm 0
# has its 15% relative-luminance floor; arm 2's ink was drawn from the same dark-text pool
# as everything else and then WASHED, and looking at figures/pages_real/ the result is faint
# ink on a near-identical ground. the chromatic wash was working correctly. it was washing
# over text that was barely there.
#
# the fix is NOT to copy arm 1's WCAG floor over. a luminance contrast floor makes the text
# survive a greyscale conversion, and the whole claim of this arm is that it is a CHROMATIC
# effect -- subpixel stripes, per-channel displacement, per-channel echo. so arm 2 gets the
# opposite contract, stated as two constraints on the same pair of colours:
#
#   dE00(ink, ground) >= SUB_MIN_DE00     the ink is unmistakably a different colour
#   WCAG(ink, ground) <= SUB_MAX_WCAG     ...at essentially the same lightness
#
# together they say ISOLUMINANT AND FAR APART. the consequences are the point:
#   * the text is plainly visible. dE00 20 is roughly "obviously a different colour" and
#     three times the ~6 unit threshold where two large fields stop looking the same.
#   * ANY greyscale representation of the page loses the text ENTIRELY. not "loses some
#     accuracy": at a contrast ratio under 1.6 the luma difference between ink and ground is
#     a handful of code values, so a model that reduces the page to luminance is modelling a
#     blank page with some noise on it. that is the nonzero loss term, and gloss_grey
#     measures it per document rather than asserting it.
#   * a codec that quantises chroma hard -- which is what every perceptual codec does,
#     because chroma is where the bits are cheap -- pays for it here in a way it does not on
#     a corpus of black text on white paper. that is a property worth having in a corpus
#     whose whole purpose is rate/distortion.
#
# drawn in Lab and gamut-mapped with chroma giving way (L* held exactly), then MEASURED
# after the mapping and resampled on failure, because the gamut map is what decides whether
# a hue can hold the chroma the draw asked for -- and the draw is uniform over hue.
SUB_ISO_L_LO, SUB_ISO_L_HI = 40.0, 82.0   # L* of the ground. mid-range: that is where the
                                          # sRGB cube is widest and a large isoluminant
                                          # chroma excursion is actually reachable.
SUB_ISO_DL = 4.0                          # max |dL*| between ink and ground
SUB_BG_C_LO, SUB_BG_C_HI = 5.0, 34.0      # ground chroma
SUB_TX_C_LO, SUB_TX_C_HI = 26.0, 64.0     # ink chroma
SUB_HUE_SPLAY = 0.7                       # radians the ink's hue may wander off opposite
SUB_MIN_DE00 = 20.0
SUB_MAX_WCAG = 1.60


def subpixel_fir(sigma):
    x = np.arange(SUB_FIR_TAPS, dtype=np.float32) - SUB_FIR_TAPS // 2
    k = np.exp(-0.5 * (x / max(float(sigma), 1e-3)) ** 2)
    return (k / k.sum()).astype(np.float32)


def channel_coverage(cov_hi, row):
    """[H, W*SUBPX] coverage in [0,1] -> [H, W, 3] per-channel coverage.

    the 3x horizontal samples ARE the R, G and B emitters of one pixel. filtering across
    them and then decimating by 3 with a phase offset per channel is the whole of
    subpixel AA; everything else is taste, and the taste is drawn."""
    h, w3 = cov_hi.shape
    w = w3 // SUBPX
    c = np.clip(cov_hi, 0.0, 1.0) ** float(row["s_gamma"])
    gray = c.reshape(h, w, SUBPX).mean(axis=2)
    alpha = float(row["s_alpha"])
    if alpha <= 0.0:
        return np.repeat(gray[:, :, None], N_CH, axis=2).astype(np.float32)
    k = subpixel_fir(row["s_fir"])
    r = k.size // 2
    pad = np.pad(c, ((0, 0), (r, r)), mode="edge")
    f = np.zeros_like(c)
    for i, wt in enumerate(k):
        f += wt * pad[:, i : i + w3]
    lanes = [f[:, j::SUBPX] for j in range(SUBPX)]
    if SUB_ORDERS[int(row["s_order"])] == "bgr":
        lanes = lanes[::-1]
    sub = np.stack(lanes, axis=2)
    return ((1 - alpha) * gray[:, :, None] + alpha * sub).astype(np.float32)


def _sample_bilinear(img, x, y):
    """[h,w] float32 sampled at float coords with edge clamping."""
    h, w = img.shape
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    fx, fy = (x - x0).astype(np.float32), (y - y0).astype(np.float32)
    x0c, x1c = np.clip(x0, 0, w - 1), np.clip(x0 + 1, 0, w - 1)
    y0c, y1c = np.clip(y0, 0, h - 1), np.clip(y0 + 1, 0, h - 1)
    return ((img[y0c, x0c] * (1 - fx) + img[y0c, x1c] * fx) * (1 - fy)
            + (img[y1c, x0c] * (1 - fx) + img[y1c, x1c] * fx) * fy)


def chromatic_wash(cch, row):
    """[h,w,3] per-channel coverage -> the same, displaced and echoed per channel.

    channel c is resampled at p - k*step^k*d_c(p)*dir for k = 0..echoes, weighted g^k and
    renormalised, where d_c(p) = amp * sin(2*pi*<p,dir>/lambda + phase + c*chan). the
    normalisation is what keeps coverage in [0,1]: this is a smear, not a gain, so a glyph
    does not get darker because it acquired ghosts.

    it is applied to the COVERAGE rather than to the finished page so that the wash moves
    the TEXT and leaves the background where it is -- a whole-page warp would be a lens,
    and a lens is invertible in a way a per-channel smear of the ink is not."""
    h, w, _ = cch.shape
    th = float(row["w_theta"])
    dx, dy = math.cos(th), math.sin(th)
    yy = np.arange(h, dtype=np.float32)[:, None]
    xx = np.arange(w, dtype=np.float32)[None, :]
    s = (xx * dx + yy * dy) * (2 * math.pi / float(row["w_lambda"])) \
        + float(row["w_phase"])
    amp, chan = float(row["w_amp_px"]), float(row["w_chan"])
    n_echo, gain, step = int(row["w_echoes"]), float(row["w_gain"]), float(row["w_step"])
    out = np.empty_like(cch)
    for c in range(N_CH):
        d = amp * np.sin(s + c * chan)                       # [h,w] px, signed
        acc = np.zeros((h, w), np.float32)
        wsum = 0.0
        shift = 0.0
        for k in range(n_echo + 1):
            wt = gain ** k
            if k == 0:
                acc += wt * cch[:, :, c]
            else:
                shift += step ** (k - 1)
                acc += wt * _sample_bilinear(cch[:, :, c], xx - shift * d * dx,
                                             yy - shift * d * dy)
            wsum += wt
        out[:, :, c] = acc / wsum
    return np.clip(out, 0.0, 1.0)


# ---- the per-document draw -----------------------------------------------------------
BG_LUM_LO, BG_LUM_HI = 0.45, 0.95      # linear luminance of the page background
BG_SAT_HI = 0.22                       # backgrounds are bright but not always neutral
TEXT_LUM_LO, TEXT_LUM_HI = 0.005, 0.06  # dark text. the ceiling is set by the contrast
                                        # floor: at BG_LUM_LO = 0.45 a text luminance of
                                        # 0.06 is exactly 4.5:1, so EVERY document clears
                                        # WCAG AA against its own background without a
                                        # rejection loop.
TEXT_SAT_HI = 0.35

ARM_RNG_SALT = 2654435761

ARM_DTYPES = {
    "arm": np.int8,
    # page colours, LINEAR light
    "bg_r": np.float32, "bg_g": np.float32, "bg_b": np.float32,
    "text_r": np.float32, "text_g": np.float32, "text_b": np.float32,
    "text_bg_contrast": np.float32, "text_bg_de00": np.float32,
    # arm 0 -- geometry, then the three CIELAB anchors, then the ramp that sweeps them
    "d_order": np.int8, "d_theta": np.float32, "d_scale": np.float32,
    "d_cx": np.float32, "d_cy": np.float32, "d_band": np.float32,
    "d_reach": np.float32, "d_s0": np.float32, "d_sk": np.float32,
    "d_contrast0": np.float32, "d_contrast1": np.float32, "d_contrast2": np.float32,
    "d_hue0": np.float32, "d_hue1": np.float32, "d_hue2": np.float32,
    "d_chroma0": np.float32, "d_chroma1": np.float32, "d_chroma2": np.float32,
    "d_ramp_theta": np.float32, "d_ramp_lambda": np.float32, "d_ramp_phase": np.float32,
    # arm 1
    "c_theta": np.float32, "c_period_xh": np.float32,
    "c_phase_x": np.float32, "c_phase_y": np.float32,
    "c1_r": np.float32, "c1_g": np.float32, "c1_b": np.float32,
    "c2_r": np.float32, "c2_g": np.float32, "c2_b": np.float32,
    "c_contrast_min": np.float32, "c_separation": np.float32,
    # arm 2 -- the apple-style renderer, then the wash that sweeps it across the page
    "s_alpha": np.float32, "s_fir": np.float32, "s_gamma": np.float32,
    "s_order": np.int8,
    "w_theta": np.float32, "w_lambda": np.float32,
    "w_amp_xh": np.float32,
    "w_chan": np.float32, "w_gain": np.float32, "w_step": np.float32,
    "w_phase": np.float32, "w_echoes": np.int8,
}
# measured after the fact, same fixed-width discipline
ARM_MEASURED_DTYPES = {
    "d_occupancy": np.float32,     # realised fraction of the viewport the field moves
    "d_min_contrast": np.float32,  # realised min Weber contrast of the three anchors vs
                                   # the page background. the FLOOR, measured per document
    "jxl_bytes": np.int32,
    "jxl_bpp": np.float32,
    "q90_rmse": np.float32,        # 8-bit code values, decode vs pre-encode buffer
    "q90_max_abs": np.float32,
    "q90_psnr": np.float32,
    # lower bounds on what a greyscale / per-patch-constant-colour implementation loses.
    # see gloss(). measured on the DECODED page, for every arm.
    "gloss_grey": np.float32,
    "gloss_patch": np.float32,
    # the RESOLVED spatial scales. drawn in x-heights, resolved against the page's realised
    # point size, recorded in px so a page's geometry can be read back without redoing the
    # typography.
    "x_height_px": np.float32,
    "c_period_px": np.float32,
    "w_amp_px": np.float32,
}


def _bright_colour(rng, n, lum_lo, lum_hi, sat_hi, sat_lo=0.0):
    """draw n linear-light rgb triples with a target luminance and bounded saturation.

    drawn in (luminance, hue, saturation) and converted, rather than drawn per channel,
    because the constraint that matters -- 'bright', 'dark', 'contrasts with' -- is a
    constraint on luminance, and three independent uniforms put almost no mass at a
    specified luminance."""
    lum = rng.uniform(lum_lo, lum_hi, n)
    hue = rng.uniform(0.0, 2 * np.pi, n)
    sat = rng.uniform(sat_lo, sat_hi, n)
    # an achromatic-plus-chroma basis: two orthogonal directions with zero luma
    d1 = np.array([0.7152 + 0.0722, -0.2126, -0.2126])
    d2 = np.array([0.0, 0.0722, -0.7152])
    d1 = d1 / np.abs(d1).max()
    d2 = d2 / np.abs(d2).max()
    rgb = (lum[:, None] * np.ones(3)[None, :]
           + (sat * np.cos(hue))[:, None] * lum[:, None] * d1[None, :]
           + (sat * np.sin(hue))[:, None] * lum[:, None] * d2[None, :])
    return np.clip(rgb, 0.0, 1.0).astype(np.float32)


def _isoluminant_pair(rng, n):
    """n (ground, ink) linear-rgb pairs meeting arm 2's colour contract, plus their dE00.

    the loop is over the documents that FAILED, so it is vectorised and it terminates: the
    failures are hue-dependent (a saturated yellow ground at L* 45 cannot hold 34 units of
    chroma and comes back desaturated), and a fresh hue draw fixes them. 64 rounds is the
    same budget arm 1's contrast loop uses; the realised dE00 is recorded per document, so
    if the loop ever did fall short the corpus would say so instead of the floor being a
    claim in a comment."""
    L = rng.uniform(SUB_ISO_L_LO, SUB_ISO_L_HI, n)
    hue = rng.uniform(0.0, 2 * np.pi, n)
    cb = rng.uniform(SUB_BG_C_LO, SUB_BG_C_HI, n)
    ct = rng.uniform(SUB_TX_C_LO, SUB_TX_C_HI, n)
    dl = rng.uniform(-SUB_ISO_DL, SUB_ISO_DL, n)
    ht = hue + np.pi + rng.uniform(-SUB_HUE_SPLAY, SUB_HUE_SPLAY, n)

    def build(L, hue, cb, ct, dl, ht):
        g = lab_to_linear_in_gamut(
            np.stack([L, cb * np.cos(hue), cb * np.sin(hue)], axis=-1))
        k = lab_to_linear_in_gamut(
            np.stack([L + dl, ct * np.cos(ht), ct * np.sin(ht)], axis=-1))
        return g, k

    g, k = build(L, hue, cb, ct, dl, ht)
    for _ in range(64):
        de = delta_e_00(linear_to_lab(g), linear_to_lab(k))
        cr = _contrast_vec(g, k)
        bad = (de < SUB_MIN_DE00) | (cr > SUB_MAX_WCAG)
        if not bad.any():
            break
        m = int(bad.sum())
        L[bad] = rng.uniform(SUB_ISO_L_LO, SUB_ISO_L_HI, m)
        hue[bad] = rng.uniform(0.0, 2 * np.pi, m)
        cb[bad] = rng.uniform(SUB_BG_C_LO, SUB_BG_C_HI, m)
        ct[bad] = rng.uniform(SUB_TX_C_LO, SUB_TX_C_HI, m)
        dl[bad] = rng.uniform(-SUB_ISO_DL, SUB_ISO_DL, m)
        ht[bad] = hue[bad] + np.pi + rng.uniform(-SUB_HUE_SPLAY, SUB_HUE_SPLAY, m)
        g[bad], k[bad] = build(L[bad], hue[bad], cb[bad], ct[bad], dl[bad], ht[bad])
    de = delta_e_00(linear_to_lab(g), linear_to_lab(k))
    return g.astype(np.float32), k.astype(np.float32), de.astype(np.float32)


def sample_arms(n, seed):
    """draw n independent arm configurations. pure function of (n, seed): workers never
    touch an rng, so document i's arm does not depend on batching, worker count, or which
    batches were restored from a checkpoint."""
    rng = np.random.default_rng([seed, ARM_RNG_SALT])
    arm = rng.choice(len(ARMS), size=n, p=ARM_P).astype(np.int8)

    bg = _bright_colour(rng, n, BG_LUM_LO, BG_LUM_HI, BG_SAT_HI)
    text = _bright_colour(rng, n, TEXT_LUM_LO, TEXT_LUM_HI, TEXT_SAT_HI)
    # ARM 2's PAIR IS DRAWN FOR EVERY DOCUMENT and substituted for arm-2 rows below, rather
    # than drawn only where it is needed. drawing n of everything and selecting afterwards
    # is what keeps sample_arms a pure function of (n, seed) whose draw order does not
    # depend on the arm assignment -- change that and every document after the first arm-2
    # row gets a different layout when the mixture weights move.
    iso_bg, iso_tx, iso_de = _isoluminant_pair(rng, n)

    d_order = rng.integers(DRAGON_ORDER_LO, DRAGON_ORDER_HI + 1, n).astype(np.int8)
    d_theta = rng.uniform(0.0, 2 * np.pi, n).astype(np.float32)
    d_scale = rng.uniform(DRAGON_SCALE_LO, DRAGON_SCALE_HI, n).astype(np.float32)
    # the centre is INSIDE the page, so the curve -- whose bounding box is at least half
    # the short axis -- always meets it. that is the only reason dragon_field can assert
    # instead of falling back to a blank field.
    d_cx = rng.uniform(0.15, 0.85, n).astype(np.float32)
    d_cy = rng.uniform(0.15, 0.85, n).astype(np.float32)
    d_band = rng.uniform(DRAGON_BAND_LO, DRAGON_BAND_HI, n).astype(np.float32)
    d_reach = rng.uniform(DRAGON_REACH_LO, DRAGON_REACH_HI, n).astype(np.float32)
    d_s0 = rng.uniform(DRAGON_S0_LO, DRAGON_S0_HI, n).astype(np.float32)
    d_sk = rng.uniform(DRAGON_SK_LO, DRAGON_SK_HI, n).astype(np.float32)
    # THE THREE ANCHORS. contrast is drawn from [floor, 0.85] -- a floor, and a wide range
    # above it. the hues are drawn at a fixed 2pi/3 offset from a common rotation so the
    # three anchors are never accidentally the same colour: a trichromatic ramp whose
    # anchors collide is a monochromatic ramp, i.e. the arm degrading itself.
    d_contrast = rng.uniform(DRAGON_CONTRAST_LO, DRAGON_CONTRAST_HI, (n, 3)
                             ).astype(np.float32)
    hue0 = rng.uniform(0.0, 2 * np.pi, n)
    d_hue = ((hue0[:, None] + np.array([0.0, 2, 4]) * np.pi / 3) % (2 * np.pi)
             ).astype(np.float32)
    d_chroma = rng.uniform(DRAGON_CHROMA_LO, DRAGON_CHROMA_HI, (n, 3)).astype(np.float32)
    d_ramp_theta = rng.uniform(0.0, 2 * np.pi, n).astype(np.float32)
    d_ramp_lambda = np.exp(rng.uniform(math.log(DRAGON_RAMP_LAM_LO),
                                       math.log(DRAGON_RAMP_LAM_HI), n)).astype(np.float32)
    d_ramp_phase = rng.uniform(0.0, 2 * np.pi, n).astype(np.float32)

    c_theta = rng.uniform(0.0, np.pi / 2, n).astype(np.float32)   # a checker has 90 deg
                                                                  # symmetry; [0,2pi)
                                                                  # would be four copies
                                                                  # of the same draw
    c_period_xh = np.exp(rng.uniform(math.log(CHECK_PERIOD_XH_LO),
                                     math.log(CHECK_PERIOD_XH_HI), n)).astype(np.float32)
    # the phases are drawn as FRACTIONS of the period, because the period is not known until
    # the page's realised point size is: a phase in px against an unknown period is not a
    # phase.
    c_px = rng.uniform(0, 1, n).astype(np.float32)
    c_py = rng.uniform(0, 1, n).astype(np.float32)
    # the two bright colours. resampled per document until BOTH clear the contrast floor
    # against that document's text colour; the loop is over documents that failed, so it
    # is vectorised and terminates (the floor is reachable for every text colour drawn
    # because TEXT_LUM_HI = 0.12 gives 4.5:1 already at luminance 0.61).
    c1 = _bright_colour(rng, n, CHECK_MIN_LUM, 1.0, CHECK_SAT_HI, CHECK_SAT_LO)
    c2 = _bright_colour(rng, n, CHECK_MIN_LUM, 1.0, CHECK_SAT_HI, CHECK_SAT_LO)
    for _ in range(64):
        cr = np.minimum(_contrast_vec(c1, text), _contrast_vec(c2, text))
        sep = np.abs(c1 - c2).max(axis=1)
        bad = (cr < CHECK_MIN_CONTRAST) | (sep < CHECK_MIN_SEPARATION)
        if not bad.any():
            break
        k = int(bad.sum())
        c1[bad] = _bright_colour(rng, k, CHECK_MIN_LUM, 1.0, CHECK_SAT_HI, CHECK_SAT_LO)
        c2[bad] = _bright_colour(rng, k, CHECK_MIN_LUM, 1.0, CHECK_SAT_HI, CHECK_SAT_LO)
    c_contrast = np.minimum(_contrast_vec(c1, text), _contrast_vec(c2, text))
    c_sep = np.abs(c1 - c2).max(axis=1)

    s_alpha = rng.uniform(SUB_ALPHA_LO, SUB_ALPHA_HI, n).astype(np.float32)
    s_fir = rng.uniform(SUB_FIR_LO, SUB_FIR_HI, n).astype(np.float32)
    s_gamma = rng.uniform(SUB_GAMMA_LO, SUB_GAMMA_HI, n).astype(np.float32)
    s_order = rng.integers(0, len(SUB_ORDERS), n).astype(np.int8)
    w_theta = rng.uniform(0.0, 2 * np.pi, n).astype(np.float32)
    w_lambda = np.exp(rng.uniform(math.log(WASH_LAM_LO), math.log(WASH_LAM_HI), n)
                      ).astype(np.float32)
    w_amp_xh = rng.uniform(WASH_AMP_XH_LO, WASH_AMP_XH_HI, n).astype(np.float32)
    w_chan = rng.uniform(WASH_CHAN_LO, WASH_CHAN_HI, n).astype(np.float32)
    w_gain = rng.uniform(WASH_GAIN_LO, WASH_GAIN_HI, n).astype(np.float32)
    w_step = rng.uniform(WASH_STEP_LO, WASH_STEP_HI, n).astype(np.float32)
    w_phase = rng.uniform(0.0, 2 * np.pi, n).astype(np.float32)
    w_echoes = rng.integers(WASH_ECHO_LO, WASH_ECHO_HI + 1, n).astype(np.int8)
    # the arms are a PARTITION (judgement call 1): a document that is not in arm k has
    # arm k's own amplitude parameter forced to zero, so "arm" is a clean stratifier and
    # the three effects can never be confounded with each other in a per-arm statistic.
    # NOTE this zeroing is a RECORD-KEEPING convention over inactive rows, not a switch:
    # render_page dispatches on `arm` alone and never inspects an amplitude to decide
    # whether to draw. an arm that is on is drawn at its full drawn strength.
    d_contrast = np.where((arm != 0)[:, None], 0.0, d_contrast).astype(np.float32)
    s_alpha = np.where(arm != 2, 0.0, s_alpha).astype(np.float32)
    w_amp_xh = np.where(arm != 2, 0.0, w_amp_xh).astype(np.float32)
    # arm 2 takes the isoluminant pair in place of the shared bright-ground/dark-ink draw.
    # this is a substitution of the COLOURS, not of a strength parameter, so unlike the
    # zeroing above it changes what is rendered -- which is the point: arms 0 and 1 are
    # legible because their ink is dark, and arm 2 is legible because its ink is a different
    # colour at the same lightness.
    is2 = (arm == 2)[:, None]
    bg = np.where(is2, iso_bg, bg).astype(np.float32)
    text = np.where(is2, iso_tx, text).astype(np.float32)

    return {
        "arm": arm,
        "bg_r": bg[:, 0], "bg_g": bg[:, 1], "bg_b": bg[:, 2],
        "text_r": text[:, 0], "text_g": text[:, 1], "text_b": text[:, 2],
        "text_bg_contrast": _contrast_vec(bg, text).astype(np.float32),
        # dE00 for EVERY document, not just arm 2. a floor that is only measured where it is
        # enforced cannot be compared against the arms that do not have it, and "arm 2's ink
        # is further from its ground than arm 0's is" is exactly the comparison that has to
        # be checkable from the npz.
        "text_bg_de00": delta_e_00(linear_to_lab(bg), linear_to_lab(text)).astype(np.float32),
        "d_order": d_order, "d_theta": d_theta, "d_scale": d_scale,
        "d_cx": d_cx, "d_cy": d_cy, "d_band": d_band, "d_reach": d_reach,
        "d_s0": d_s0, "d_sk": d_sk,
        "d_contrast0": d_contrast[:, 0], "d_contrast1": d_contrast[:, 1],
        "d_contrast2": d_contrast[:, 2],
        "d_hue0": d_hue[:, 0], "d_hue1": d_hue[:, 1], "d_hue2": d_hue[:, 2],
        "d_chroma0": d_chroma[:, 0], "d_chroma1": d_chroma[:, 1],
        "d_chroma2": d_chroma[:, 2],
        "d_ramp_theta": d_ramp_theta, "d_ramp_lambda": d_ramp_lambda,
        "d_ramp_phase": d_ramp_phase,
        "c_theta": c_theta, "c_period_xh": c_period_xh,
        "c_phase_x": c_px, "c_phase_y": c_py,
        "c1_r": c1[:, 0], "c1_g": c1[:, 1], "c1_b": c1[:, 2],
        "c2_r": c2[:, 0], "c2_g": c2[:, 1], "c2_b": c2[:, 2],
        "c_contrast_min": c_contrast.astype(np.float32),
        "c_separation": c_sep.astype(np.float32),
        "s_alpha": s_alpha, "s_fir": s_fir, "s_gamma": s_gamma, "s_order": s_order,
        "w_theta": w_theta, "w_lambda": w_lambda, "w_amp_xh": w_amp_xh, "w_chan": w_chan,
        "w_gain": w_gain, "w_step": w_step, "w_phase": w_phase, "w_echoes": w_echoes,
    }


def _contrast_vec(a, b):
    la = (np.asarray(a, np.float64) * LUMA).sum(axis=1)
    lb = (np.asarray(b, np.float64) * LUMA).sum(axis=1)
    return (np.maximum(la, lb) + 0.05) / (np.minimum(la, lb) + 0.05)


# ---- the compositor ------------------------------------------------------------------
# x-height in em, per family, for turning a point size into the length the arms are drawn
# against. the CM families are all ~0.43 em; the synthesized tall face's x-height BAND is
# TALL_BODY/TALL_UPM = 1.9 em, which is the whole reason a shared absolute pixel constant
# could never have been right for both.
X_HEIGHT_EM = {"cmr": 0.43, "cmss": 0.43, "cmtt": 0.43, "tall": 1.9}
DEFAULT_X_HEIGHT_PX = 8.0     # only for callers with no typesetter, e.g. stand_in_coverage


def x_height_px(size_pt, family):
    return float(size_pt) * X_HEIGHT_EM.get(family, 0.43)


def resolve_scales(row, xh):
    """the arm row's x-height-relative draws, resolved to px for a page whose x-height is
    `xh`. returns a dict of the absolute values, which render_page merges over the row.

    SEPARATE FROM THE DRAW because the realised point size is not known when the arms are
    drawn: it comes out of the two-pass typeset fit in the worker. keeping the resolution
    here means sample_arms() stays a pure function of (n, seed) -- if it took the size it
    would take the layout, and the arm draw would stop being independent of it."""
    return {
        "x_height_px": float(xh),
        "c_period_px": float(np.clip(row["c_period_xh"] * xh,
                                     CHECK_PERIOD_PX_LO, CHECK_PERIOD_PX_HI)),
        "w_amp_px": float(np.clip(row["w_amp_xh"] * xh,
                                  WASH_AMP_PX_LO, WASH_AMP_PX_HI)) if row["w_amp_xh"] > 0
        else 0.0,
    }


def render_page(cov_hi, row, pg, size_pt=None, family=None):
    """[pg.h, pg.render_w] uint8/float coverage + one arm row + its Page -> (uint8 sRGB page,
    measurements dict).

    `size_pt`/`family` are the page's REALISED typography, and they are what the arms'
    spatial scales are resolved against. omitted, the default x-height stands in -- which is
    correct only for stand_in_coverage(), and any number taken that way is scoped to it.

    ORDER OF OPERATIONS, and why each step is where it is:
      1. the background is built on the 3x horizontal grid, because arm 1's checkerboard
         has near-Nyquist content that must be filtered on the same grid the text is.
      2. arm 0's trichromatic layer is built at PAGE resolution, because the CIELAB ramp
         and the SDF are both smooth on the page grid and the 3x grid would only cost
         memory. arms 1 and 2 are the ones with near-Nyquist content.
      3. text is composited over the background per channel using the per-channel
         coverage. for arms 0 and 1 the coverage is achromatic; for arm 2 it is
         per-channel and then washed, so neither path loses the coverage/background
         covariance that a naive low-resolution composite would.
      4. linear -> 8-bit sRGB. the float buffer dies with this function: it is never
         stored, so no downstream metric can be pointed at a lossless raster of it."""
    xh = (x_height_px(size_pt, family) if size_pt is not None and family is not None
          else DEFAULT_X_HEIGHT_PX)
    scales = resolve_scales(row, xh)
    row = dict(row, **scales)
    cov = np.asarray(cov_hi, np.float32)
    if cov.dtype != np.float32 or cov.max() > 1.0:
        cov = cov.astype(np.float32) / 255.0
    h, w3, w = pg.h, pg.render_w, pg.w
    if cov.shape != (h, w3):
        raise ValueError(f"coverage {cov.shape} does not match page {pg} "
                         f"(expected {(h, w3)}) -- the raster and the geometry must agree")
    arm = int(row["arm"])

    bg_col = np.array([row["bg_r"], row["bg_g"], row["bg_b"]], np.float32)
    txt = np.array([row["text_r"], row["text_g"], row["text_b"]], np.float32)

    occ, dmin = 0.0, 0.0
    if arm == 1:
        # BENEATH THE TEXT: the checkerboard IS the background layer, and the glyphs are
        # composited over it below. there is no ordering in which it lands on top.
        bg = checkerboard(row, pg).reshape(h, w, SUBPX, 3).mean(axis=2)
    elif arm == 0:
        bg, occ, dmin = dragon_layer(row, bg_col, pg)
        if dmin < DRAGON_CONTRAST_FLOOR - 1e-4:
            raise AssertionError(
                f"dragon anchor contrast {dmin:.4f} < floor {DRAGON_CONTRAST_FLOOR}; the "
                f"arm must be plainly visible in every draw")
    else:
        bg = np.broadcast_to(bg_col, (h, w, 3)).astype(np.float32)

    cch = channel_coverage(cov, row)
    if arm == 2:
        cch = chromatic_wash(cch, row)
    lin = bg * (1.0 - cch) + txt[None, None, :] * cch
    rgb = srgb_encode(lin)

    blob = jxl_encode(rgb)
    dec = jxl_decode(blob)
    err = dec.astype(np.float32) - rgb.astype(np.float32)
    mse = float((err ** 2).mean())
    g_grey, g_patch = gloss(dec)
    meas = {
        "d_occupancy": np.float32(occ),
        "d_min_contrast": np.float32(dmin),
        "jxl_bytes": np.int32(len(blob)),
        "jxl_bpp": np.float32(8.0 * len(blob) / (w * h)),
        "q90_rmse": np.float32(math.sqrt(mse)),
        "q90_max_abs": np.float32(np.abs(err).max()),
        "q90_psnr": np.float32(10.0 * math.log10(255.0 ** 2 / max(mse, 1e-12))),
        "gloss_grey": np.float32(g_grey),
        "gloss_patch": np.float32(g_patch),
        "x_height_px": np.float32(scales["x_height_px"]),
        "c_period_px": np.float32(scales["c_period_px"]),
        "w_amp_px": np.float32(scales["w_amp_px"]),
    }
    return dec, blob, meas


def stand_in_coverage(pg, seed=0):
    """A grayscale coverage map shaped like a poppler page, for the compositor's callers
    that have no render box: stems, bars and a soft edge at 3x horizontal resolution.

    THE CORPUS DOES NOT USE THIS.  data/prepare_tinystories_jxl.py feeds render_page the
    real pdftoppm output.  This exists so that the compositor and the codec can be exercised
    where pdflatex and poppler are not installed, and every number taken through it is
    scoped to it: it stands in for the TEXT, not for the arms, which are drawn in full
    either way."""
    rng = np.random.default_rng(seed)
    h, w = pg.h, pg.render_w
    cov = np.zeros((h, w), np.float32)
    for line in range(64):
        y = 8 + line * 15
        if y + 11 > h:
            break
        for g in range(60):
            x = 18 + g * 15
            if x + 8 > w:
                break
            cov[y : y + 10, x : x + 2 + (g % 4)] = 1.0
        cov[y + 5 : y + 6, 18 : w - 18] = 0.6
    cov += 0.05 * rng.random((h, w)).astype(np.float32)
    return np.clip(cov, 0.0, 1.0)


# ---- the recorded spec ---------------------------------------------------------------
ARM_SPEC = {
    "note": "per-document augmentation draws; the arms are a PARTITION, one per document",
    "arms": ARMS,
    "arm_p": ARM_P,
    "page": {"nominal_px": [page.NOMINAL_W, page.NOMINAL_H],
             "area_range_x_nominal": [page.AREA_LO, page.AREA_HI],
             "ratio_range_w_over_h": [page.RATIO_LO, page.RATIO_HI],
             "ratio_dist": "log-uniform", "min_side_px": page.MIN_SIDE,
             "snapped_to": None,
             "note": "page shape is DRAWN PER DOCUMENT; dimensions are not rounded to any "
                     "multiple, and the subpixel render is w*SUBPX by h"},
    "colourspace": {
        "compositing": "linear-light sRGB primaries, float32",
        "stored": "8-bit gamma sRGB (IEC 61966-2-1)",
        "perceptual": "CIE L*a*b* (D65, sRGB primaries) -- arm 0's anchor path",
        "why": "subpixel filtering and a 15%-of-tone FLOOR are linear-light statements; "
               "'interpolated along a perceptually-uniform manifold' is a CIELAB one; "
               "JPEG XL's XYB transform and its quality scale are defined against "
               "sRGB-encoded input",
    },
    "codec": {"name": "JPEG XL", "quality": JXL_QUALITY, "effort": JXL_EFFORT,
              "note": "the q90 decode IS the image. there is no lossless raster anywhere "
                      "in this pipeline and no metric may reference one."},
    "dragon": {
        "order": [DRAGON_ORDER_LO, DRAGON_ORDER_HI],
        "theta": "U(0, 2pi)", "scale_mult_of_min_dim": [DRAGON_SCALE_LO, DRAGON_SCALE_HI],
        "centre_frac": [0.15, 0.85],
        "band_px": [DRAGON_BAND_LO, DRAGON_BAND_HI],
        "reach_px": [DRAGON_REACH_LO, DRAGON_REACH_HI],
        "sigma0_px": [DRAGON_S0_LO, DRAGON_S0_HI],
        "sigma_per_px_of_sdf": [DRAGON_SK_LO, DRAGON_SK_HI],
        "field": "varblur(clip(-sdf/band,-1,1)*exp(-(max(sdf,0)/reach)^2), "
                 "sigma=s0+sk*|sdf|); opacity = |field| normalised to peak 1",
        "trichromatic": {
            "anchors": 3,
            "manifold": "CIE L*a*b*; the path is piecewise-linear IN LAB through the "
                        "three anchors and is sampled by a LUT of %d entries interpolated "
                        "in linear light" % DRAGON_LUT,
            "weber_contrast_vs_bg": [DRAGON_CONTRAST_LO, DRAGON_CONTRAST_HI],
            "contrast_floor": DRAGON_CONTRAST_FLOOR,
            "contrast_note": "a FLOOR, asserted per page in render_page and recorded as "
                             "d_min_contrast. every anchor differs from the page "
                             "background by at least 15% of its luminance, so the arm is "
                             "plainly visible in every draw. an earlier cut had a 10% "
                             "CEILING here; that is the same constant with the inequality "
                             "reversed and it is gone.",
            "chroma_lab": [DRAGON_CHROMA_LO, DRAGON_CHROMA_HI],
            "hue_offsets": "a common U(0,2pi) rotation plus fixed 2pi/3 steps",
            "gamut": "chroma is reduced, L* held exactly, until the anchor is inside the "
                     "sRGB cube -- so the luminance contract survives gamut mapping",
            "ramp": {"theta": "U(0, 2pi)",
                     "lambda_px": [DRAGON_RAMP_LAM_LO, DRAGON_RAMP_LAM_HI],
                     "lambda_dist": "log-uniform", "phase": "U(0, 2pi)",
                     "u": "0.5 + 0.5*sin(2pi*<p,dir>/lambda + phase)"},
        },
        "caps": "NONE. no amplitude ceiling, no occupancy cap, no silhouette cap, no "
                "blank-field fallback. occupancy is measured and recorded, never enforced.",
    },
    "checker": {
        "theta": "U(0, pi/2)",
        "period_x_heights": [CHECK_PERIOD_XH_LO, CHECK_PERIOD_XH_HI],
        "period_px_clamp": [CHECK_PERIOD_PX_LO, CHECK_PERIOD_PX_HI],
        "period_dist": "log-uniform", "supersample_yx": [CHECK_SS_Y, CHECK_SS_X],
        "min_linear_luminance": CHECK_MIN_LUM,
        "saturation": [CHECK_SAT_LO, CHECK_SAT_HI],
        "min_contrast_vs_text": CHECK_MIN_CONTRAST,
        "min_pair_separation_linear": CHECK_MIN_SEPARATION,
        "layer": "beneath the text",
    },
    "subpixel": {
        "alpha": [SUB_ALPHA_LO, SUB_ALPHA_HI], "fir_sigma_subpx": [SUB_FIR_LO, SUB_FIR_HI],
        "fir_taps": SUB_FIR_TAPS, "coverage_gamma": [SUB_GAMMA_LO, SUB_GAMMA_HI],
        "stripe_orders": SUB_ORDERS,
        "wash": {
            "what": "a travelling-wave per-channel displacement of the COVERAGE, with "
                    "decaying echo taps behind each channel -- the chromatic smear of a "
                    "badly-keyed lyric video",
            "theta": "U(0, 2pi)",
            "lambda_px": [WASH_LAM_LO, WASH_LAM_HI], "lambda_dist": "log-uniform",

            "channel_phase_step": [WASH_CHAN_LO, WASH_CHAN_HI],
            "echo_taps": [WASH_ECHO_LO, WASH_ECHO_HI],
            "echo_gain": [WASH_GAIN_LO, WASH_GAIN_HI],
            "echo_step": [WASH_STEP_LO, WASH_STEP_HI],
            "displacement": "d_c(p) = amp*sin(2pi*<p,dir>/lambda + phase + c*chan); tap k "
                            "samples at p - (sum_{j<k} step^j)*d_c(p)*dir, weight gain^k, "
                            "renormalised",
            "amp_x_heights": [WASH_AMP_XH_LO, WASH_AMP_XH_HI],
            "amp_px_clamp": [WASH_AMP_PX_LO, WASH_AMP_PX_HI],
            "floor_note": "amp >= %.2f x-heights and echoes >= %d: there is no draw in "
                          "which the wash does nothing, and none in which it displaces a "
                          "channel further than %.2f of a letter's height -- which the "
                          "absolute-px draw it replaces did on 45%% of documents"
                          % (WASH_AMP_XH_LO, WASH_ECHO_LO, WASH_AMP_XH_HI),
        },
        "colour_contract": {
            "what": "ISOLUMINANT AND FAR APART. arm 2's ink and ground are drawn in Lab at "
                    "the same L* and opposed hue, gamut-mapped with chroma giving way, and "
                    "resampled until both constraints hold.",
            "min_delta_e_00": SUB_MIN_DE00,
            "max_wcag_contrast": SUB_MAX_WCAG,
            "ground_L_star": [SUB_ISO_L_LO, SUB_ISO_L_HI],
            "max_delta_L_star": SUB_ISO_DL,
            "ground_chroma": [SUB_BG_C_LO, SUB_BG_C_HI],
            "ink_chroma": [SUB_TX_C_LO, SUB_TX_C_HI],
            "hue_splay_rad": SUB_HUE_SPLAY,
            "why": "arms 0 and 1 have legibility floors and arm 2 had none, which rendered "
                   "as faint ink on a near-identical ground. copying arm 1's WCAG floor "
                   "over would make the text survive a luma projection, and the claim of "
                   "this arm is that it is CHROMATIC. so the floor is stated in dE00 and "
                   "the luminance contrast is CAPPED instead: the ink is unmistakable in "
                   "colour and absent in greyscale.",
            "consequence": "any greyscale reconstruction of an arm-2 page loses the text "
                           "entirely, and gloss_grey prices that per document.",
        },
    },
    "colours": {
        "bg_linear_luminance": [BG_LUM_LO, BG_LUM_HI], "bg_max_saturation": BG_SAT_HI,
        "text_linear_luminance": [TEXT_LUM_LO, TEXT_LUM_HI],
        "text_max_saturation": TEXT_SAT_HI,
        "note": "arms 0 and 1 only. arm 2 substitutes the isoluminant pair above.",
    },
    "misimplementation_bounds": {
        "gloss_grey": "mean squared residual of v -> v - (LUMA.v)(1,1,1), over the page's "
                      "total variance: the fraction of the stored page that NO greyscale "
                      "reconstruction can represent.",
        "gloss_patch": "the same projection applied after the per-%dx%d-patch mean is "
                       "removed: the chroma detail no model whose token is one colour per "
                       "patch could carry. the window is this statistic's own scale."
                       % (GLOSS_PATCH, GLOSS_PATCH),
        "measured_on": "the DECODED q90 page, not the float buffer -- a bound computed on "
                       "a buffer nobody stores would be a bound on nothing",
        "note": "these are lower bounds on the relative squared error of two specific "
                "wrong implementations, recorded per document so that 'we ran it in "
                "greyscale' is a statement with a price rather than an unnoticed loss.",
    },
}


def spec_json():
    return json.dumps(ARM_SPEC)
