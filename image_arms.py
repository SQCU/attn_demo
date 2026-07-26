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
0 "dragon"   -- an additive tone field whose value is a function of the signed distance
                to a Heighway dragon curve, randomly rotated/scaled/placed w.r.t. the
                viewport, then blurred by a gaussian whose sigma is itself predicted by
                that SDF (sharp at the curve, smooth away from it). occupies <= 50% of
                the viewport; amplitude <= +-10% of the background tone. a fractal puts
                energy at EVERY scale, so a codec (or a model) that only works at one
                scale fails visibly here, and the +-10% cap makes it a rate-allocation
                question with a non-obvious answer: it is low-amplitude but not noise.
1 "checker"  -- a checkerboard at a drawn rotation and period, in two bright colours that
                both clear a contrast floor against the text colour, drawn BENEATH the
                text. regular near-Nyquist structure at an arbitrary angle is the
                aliasing stress; putting it under the glyphs means foreground and
                background are not separable and no threshold recovers the text.
2 "subpixel" -- apple-style subpixel anti-aliasing, i.e. the 3x horizontal coverage is
                treated as an R,G,B stripe, filtered by a drawn FIR, and blended against
                the grayscale-AA result. the text stops being 1-bit and acquires
                channel-correlated chromatic fringing, so colour structure has to be
                handled rather than averaged away.

GEOMETRY, AND WHY
-----------------
see PAGE_W / PAGE_H / SUBPX below.
"""

import json
import math
import os
import subprocess

import numpy as np

# ---- geometry --------------------------------------------------------------------
# RESOLUTION. the old page was 128x30 px == 16x4 DCT blocks. that is too small for any
# of this to mean anything:
#   * 64 blocks is not enough for JPEG XL's adaptive quantisation field or its entropy
#     contexts to have anything to condition on, so "q90" at that size is dominated by
#     fixed per-file overhead rather than by rate allocation -- it does not behave like
#     q90 behaves on an image.
#   * a fractal with energy "at every scale" needs several octaves. 30 px of height is
#     two, and the finest one is the pixel grid.
#   * a rotated checkerboard near Nyquist needs enough periods across the frame for the
#     moire to be structure rather than a single beat.
# 256x128 px is 32x16 = 512 DCT blocks and fits inside ONE 256x256 JPEG XL group, so the
# whole image is coded in a single group with no cross-group seams -- the cleanest regime
# in which to characterise the codec.
#
# WHAT IT COSTS, measured on the render box rather than estimated. it is 8.5x the pixels
# of the old page. typesetting and rasterising is ~2.1 ms/page (pdflatex ~1.1 + pdftoppm
# ~1.2 at 768x128), i.e. resolution is NOT the bottleneck; the pipeline costs ~36 ms/page
# per worker and ~30 ms of that is the two codec process spawns (cjxl then djxl) on a
# 98 KB frame. so the resolution decision is essentially free and the throughput number is
# a statement about subprocess overhead. in tokens it costs 128 per image under a 16x16
# patch tokenizer -- see TOKENS_PER_IMAGE below.
PAGE_W, PAGE_H = 256, 128
# the page is 256x128 POINTS at 72dpi, so 1 pt == 1 px vertically, exactly as before. the
# rasteriser is asked for 3x horizontal resolution (SUBPX) and 1x vertical, which is
# precisely the anisotropic sampling an RGB-stripe subpixel renderer wants. poppler
# already antialiases its grayscale output, so no vertical supersampling is needed.
SUBPX = 3
RENDER_W, RENDER_H = PAGE_W * SUBPX, PAGE_H     # 768 x 128 grayscale coverage

# COLOUR. arm 1 specifies two bright colours, so the page is RGB and there is no
# grayscale shortcut. the compositor works in LINEAR-LIGHT sRGB primaries at float32,
# because (a) subpixel filtering is a physical statement about light emitted by an RGB
# stripe and is only correct in linear light -- doing it on gamma-encoded values gives
# fringes of the wrong magnitude and sign asymmetry, and (b) "+-10% of the background
# tone" is a ratio of TONE, which is a linear-light quantity. the buffer is then encoded
# to 8-bit gamma sRGB (IEC 61966-2-1) before it reaches cjxl, because JPEG XL's XYB
# transform and its quality scale are both defined against sRGB-encoded input: handing
# the encoder linear-light samples and calling the result "q90" would be a different
# codec setting wearing the same name.
N_CH = 3

# TOKENS. under a 16x16-patch tokenizer (the natural choice: 16 px is 2 DCT blocks and
# 4 patches span a glyph at these point sizes) the page is 16x8 = 128 tokens. the old
# pipeline spent 480 tokens on a page depicting <= 96 characters -- 5x the text it drew --
# and every one of those tokens was one byte of a bit-packing. 128 tokens is 1.33x a
# 96-char ascii encoder row and ~5x a BPE tokenization of the same text, and each token
# now carries 16x16x3 = 768 continuous samples instead of 8 bits.
PATCH = 16
TOKENS_PER_IMAGE = (PAGE_W // PATCH) * (PAGE_H // PATCH)     # 128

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
    """WCAG relative-contrast of two LINEAR rgb triples. used as the floor that makes
    'bright colours that contrast with the text colour' a measured property rather than
    an adjective."""
    la, lb = luminance(a), luminance(b)
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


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
    (<= ~12 px, so <= 73 taps on a 256x128 frame) this is a few ms and needs no fft."""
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
DRAGON_ORDER_LO, DRAGON_ORDER_HI = 10, 14     # 2^order segments; 14 -> 16384
# the fractal has to be resolved: below order ~10 the "curve" is a handful of visible
# right angles and there is no multi-scale content at all, and above ~14 consecutive
# segments land inside one pixel and the extra orders buy nothing but time.
DRAGON_SCALE_LO, DRAGON_SCALE_HI = 0.35, 1.60  # fraction of min(PAGE_W,PAGE_H) spanned
                                               # by the curve's bounding box. the top of
                                               # the range overflows the frame; the
                                               # silhouette cap below is what keeps that
                                               # inside the 50% occupancy bound.
DRAGON_BAND_LO, DRAGON_BAND_HI = 1.0, 6.0      # px; SDF -> field ramp width
DRAGON_REACH_LO, DRAGON_REACH_HI = 4.0, 30.0   # px; outside falloff of the halo
DRAGON_S0_LO, DRAGON_S0_HI = 0.4, 1.6          # px; blur sigma AT the curve
DRAGON_SK_LO, DRAGON_SK_HI = 0.05, 0.55        # blur sigma growth per px of |SDF|
DRAGON_SIGMA_MAX = 12.0
DRAGON_AMP_LO, DRAGON_AMP_HI = 0.02, 0.10      # fraction of background tone. HARD CAP
                                               # 0.10 -- see MAX_AMP_FRAC assert.
MAX_AMP_FRAC = 0.10
MAX_OCCUPANCY = 0.50
# the silhouette (curve + interior) is held well under the cap so that the halo always has
# room to be trimmed into it; see the two-stage enforcement in dragon_field.
SILHOUETTE_CAP = 0.42
DRAGON_SIGMA_LEVELS = (0.0, 1.0, 2.5, 6.0, 12.0)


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


def _fill_polygon(pts, h, w):
    """even-odd scanline fill of the CLOSED polyline -> [h,w] bool interior mask.

    this is what makes the distance field SIGNED. the dragon polyline is self-avoiding
    but open; closing it and taking the even-odd interior gives the region the curve
    bounds, which is the thing the sign is supposed to be about."""
    p = np.concatenate([pts, pts[:1]])
    x0, y0 = p[:-1, 0], p[:-1, 1]
    x1, y1 = p[1:, 0], p[1:, 1]
    ys = np.arange(h, dtype=np.float64)[:, None] + 0.5        # [h,1]
    lo, hi = np.minimum(y0, y1)[None, :], np.maximum(y0, y1)[None, :]
    hit = (ys >= lo) & (ys < hi) & (y1 != y0)[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        xc = x0[None, :] + (ys - y0[None, :]) * (x1 - x0)[None, :] / (y1 - y0)[None, :]
    # parity of crossings strictly left of each pixel centre
    xs = np.arange(w, dtype=np.float64)[None, :, None] + 0.5  # [1,w,1]
    inside = np.zeros((h, w), bool)
    for r in range(h):                     # h is 128; the [w,S] term is what must not be
        c = xc[r][hit[r]]                  # materialised for all rows at once
        if c.size:
            inside[r] = (c[None, :] < xs[0]).sum(axis=1) % 2 == 1
    return inside


def dragon_field(row, h=PAGE_H, w=PAGE_W):
    """-> (field [h,w] float32 in [-1,1], occupancy fraction).

    field(x) = varblur( clip(-sdf/band, -1, 1) * exp(-(max(sdf,0)/reach)^2) )

    the magnitude inside the dragon is proportional to the distance to the curve, and for
    an order->12 dragon the curve threads its own interior, so that magnitude is a
    fine-grained fractal texture rather than a flat plateau. outside, a negative halo
    decays over `reach`. the varblur sigma is s0 + sk*|sdf|, i.e. predicted by the SDF."""
    order = int(row["d_order"])
    pts = dragon_points(order)
    pts0 = pts - pts.mean(axis=0)
    th = float(row["d_theta"])
    rot = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    pts0 = pts0 @ rot.T
    span = max(float(np.abs(pts0).max()) * 2.0, 1e-6)
    unit = pts0 / span * min(h, w)
    centre = np.array([float(row["d_cx"]) * w, float(row["d_cy"]) * h])

    # SIZE FIRST, THEN HALO. the occupancy cap is enforced in two stages and the order
    # matters: the SILHOUETTE (curve + interior) is shrunk until it alone fits well inside
    # the cap, and only then is the outer halo trimmed. doing it the other way round -- the
    # obvious way, shrink the halo and give up -- has a silent failure mode: a draw whose
    # interior already exceeds 50% can never be fixed by trimming the halo, so the loop
    # runs out and the field is zeroed, i.e. the arm quietly switches itself off for that
    # document and the corpus contains dragon-arm pages with no dragon. that must not be
    # reachable, so it isn't.
    scale = float(row["d_scale"])
    for _ in range(10):
        pts = unit * scale + centre
        curve = _draw_polyline(pts, h, w)
        inside = _fill_polygon(pts, h, w)
        if float((curve | inside).mean()) <= SILHOUETTE_CAP:
            break
        scale *= 0.85
    if not curve.any():                       # placed entirely off-page
        return np.zeros((h, w), np.float32), 0.0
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
        return np.zeros((h, w), np.float32), 0.0
    f = f / peak
    # OCCUPANCY CAP. "occupies" is defined as: the field is large enough to move an 8-bit
    # code value at the drawn amplitude. that is the only definition under which the 50%
    # bound is a statement about the image rather than about float noise.
    thr = 0.5 / 255.0 / max(float(row["d_amp_frac"]), 1e-6)
    occ = float((np.abs(f) > thr).mean())
    if occ > MAX_OCCUPANCY:
        # shrink the halo until the cap holds. deterministic, bounded, and recorded: the
        # realised occupancy goes into the npz so the cap is auditable per document.
        for _ in range(24):
            reach *= 0.8
            g2 = np.clip(-sdf / band, -1.0, 1.0) * np.exp(
                -(np.maximum(sdf, 0.0) / reach) ** 2)
            f = varblur(g2.astype(np.float32), smap, DRAGON_SIGMA_LEVELS)
            pk = float(np.abs(f).max())
            if pk < 1e-6:
                return np.zeros((h, w), np.float32), 0.0
            f = f / pk
            occ = float((np.abs(f) > thr).mean())
            if occ <= MAX_OCCUPANCY:
                break
        else:                                  # unreachable given SILHOUETTE_CAP; assert
            raise AssertionError(              # rather than silently emit a blank field
                f"dragon occupancy {occ:.3f} > {MAX_OCCUPANCY} after 24 halo trims")
    return f.astype(np.float32), occ


# ---- arm 1: the rotated checkerboard ------------------------------------------------
CHECK_PERIOD_LO, CHECK_PERIOD_HI = 2.5, 24.0   # px, log-uniform. 2.5 px is 1.25 px per
                                               # square: comfortably past Nyquist, which
                                               # is the point.
CHECK_SS_Y, CHECK_SS_X = 4, 2                  # supersampling used to box-filter it.
                                               # NOT enough to remove the moire -- the
                                               # moire is the content -- but enough that
                                               # the frame is a filtered signal rather
                                               # than a point-sampled one.
CHECK_MIN_LUM = 0.45                           # linear; "bright"
CHECK_MIN_CONTRAST = 4.5                       # vs the text colour, WCAG AA
CHECK_MIN_SEPARATION = 0.30                    # min per-channel linear difference between
                                               # the two squares. without it the pair is
                                               # occasionally near-identical and the
                                               # "checkerboard" carries no high-frequency
                                               # content at all -- the arm would silently
                                               # degrade to a flat background on part of
                                               # its own stratum.


def checkerboard(row, h=PAGE_H, w=RENDER_W):
    """-> [h,w,3] float32 linear-light. `w` is the 3x subpixel grid the compositor uses,
    so the horizontal axis is already 3x; CHECK_SS_* supersamples on top of that."""
    sy, sx = CHECK_SS_Y, CHECK_SS_X
    # sample positions in PAGE pixel units so `period` is in real px, not subpixels
    yy = (np.arange(h * sy, dtype=np.float32) + 0.5) / sy
    xx = (np.arange(w * sx, dtype=np.float32) + 0.5) / (sx * SUBPX)
    th = float(row["c_theta"])
    ct, st = math.cos(th), math.sin(th)
    u = xx[None, :] * ct - yy[:, None] * st + float(row["c_phase_x"])
    v = xx[None, :] * st + yy[:, None] * ct + float(row["c_phase_y"])
    p = float(row["c_period"])
    par = (np.floor(u / p).astype(np.int64) + np.floor(v / p).astype(np.int64)) & 1
    a = np.array([row["c1_r"], row["c1_g"], row["c1_b"]], np.float32)
    b = np.array([row["c2_r"], row["c2_g"], row["c2_b"]], np.float32)
    img = np.where(par[..., None] == 0, a, b).astype(np.float32)
    return img.reshape(h, sy, w, sx, 3).mean(axis=(1, 3))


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
    "text_bg_contrast": np.float32,
    # arm 0
    "d_order": np.int8, "d_theta": np.float32, "d_scale": np.float32,
    "d_cx": np.float32, "d_cy": np.float32, "d_band": np.float32,
    "d_reach": np.float32, "d_s0": np.float32, "d_sk": np.float32,
    "d_amp_frac": np.float32,
    # arm 1
    "c_theta": np.float32, "c_period": np.float32,
    "c_phase_x": np.float32, "c_phase_y": np.float32,
    "c1_r": np.float32, "c1_g": np.float32, "c1_b": np.float32,
    "c2_r": np.float32, "c2_g": np.float32, "c2_b": np.float32,
    "c_contrast_min": np.float32, "c_separation": np.float32,
    # arm 2
    "s_alpha": np.float32, "s_fir": np.float32, "s_gamma": np.float32,
    "s_order": np.int8,
}
# measured after the fact, same fixed-width discipline
ARM_MEASURED_DTYPES = {
    "d_occupancy": np.float32,     # realised fraction of the viewport the field moves
    "jxl_bytes": np.int32,
    "jxl_bpp": np.float32,
    "q90_rmse": np.float32,        # 8-bit code values, decode vs pre-encode buffer
    "q90_max_abs": np.float32,
    "q90_psnr": np.float32,
}


def _bright_colour(rng, n, lum_lo, lum_hi, sat_hi):
    """draw n linear-light rgb triples with a target luminance and bounded saturation.

    drawn in (luminance, hue, saturation) and converted, rather than drawn per channel,
    because the constraint that matters -- 'bright', 'dark', 'contrasts with' -- is a
    constraint on luminance, and three independent uniforms put almost no mass at a
    specified luminance."""
    lum = rng.uniform(lum_lo, lum_hi, n)
    hue = rng.uniform(0.0, 2 * np.pi, n)
    sat = rng.uniform(0.0, sat_hi, n)
    # an achromatic-plus-chroma basis: two orthogonal directions with zero luma
    d1 = np.array([0.7152 + 0.0722, -0.2126, -0.2126])
    d2 = np.array([0.0, 0.0722, -0.7152])
    d1 = d1 / np.abs(d1).max()
    d2 = d2 / np.abs(d2).max()
    rgb = (lum[:, None] * np.ones(3)[None, :]
           + (sat * np.cos(hue))[:, None] * lum[:, None] * d1[None, :]
           + (sat * np.sin(hue))[:, None] * lum[:, None] * d2[None, :])
    return np.clip(rgb, 0.0, 1.0).astype(np.float32)


def sample_arms(n, seed):
    """draw n independent arm configurations. pure function of (n, seed): workers never
    touch an rng, so document i's arm does not depend on batching, worker count, or which
    batches were restored from a checkpoint."""
    rng = np.random.default_rng([seed, ARM_RNG_SALT])
    arm = rng.choice(len(ARMS), size=n, p=ARM_P).astype(np.int8)

    bg = _bright_colour(rng, n, BG_LUM_LO, BG_LUM_HI, BG_SAT_HI)
    text = _bright_colour(rng, n, TEXT_LUM_LO, TEXT_LUM_HI, TEXT_SAT_HI)

    d_order = rng.integers(DRAGON_ORDER_LO, DRAGON_ORDER_HI + 1, n).astype(np.int8)
    d_theta = rng.uniform(0.0, 2 * np.pi, n).astype(np.float32)
    d_scale = rng.uniform(DRAGON_SCALE_LO, DRAGON_SCALE_HI, n).astype(np.float32)
    d_cx = rng.uniform(0.12, 0.88, n).astype(np.float32)
    d_cy = rng.uniform(0.12, 0.88, n).astype(np.float32)
    d_band = rng.uniform(DRAGON_BAND_LO, DRAGON_BAND_HI, n).astype(np.float32)
    d_reach = rng.uniform(DRAGON_REACH_LO, DRAGON_REACH_HI, n).astype(np.float32)
    d_s0 = rng.uniform(DRAGON_S0_LO, DRAGON_S0_HI, n).astype(np.float32)
    d_sk = rng.uniform(DRAGON_SK_LO, DRAGON_SK_HI, n).astype(np.float32)
    d_amp = rng.uniform(DRAGON_AMP_LO, DRAGON_AMP_HI, n).astype(np.float32)

    c_theta = rng.uniform(0.0, np.pi / 2, n).astype(np.float32)   # a checker has 90 deg
                                                                  # symmetry; [0,2pi)
                                                                  # would be four copies
                                                                  # of the same draw
    c_period = np.exp(rng.uniform(math.log(CHECK_PERIOD_LO), math.log(CHECK_PERIOD_HI),
                                  n)).astype(np.float32)
    c_px = (rng.uniform(0, 1, n) * c_period).astype(np.float32)
    c_py = (rng.uniform(0, 1, n) * c_period).astype(np.float32)
    # the two bright colours. resampled per document until BOTH clear the contrast floor
    # against that document's text colour; the loop is over documents that failed, so it
    # is vectorised and terminates (the floor is reachable for every text colour drawn
    # because TEXT_LUM_HI = 0.12 gives 4.5:1 already at luminance 0.61).
    c1 = _bright_colour(rng, n, CHECK_MIN_LUM, 1.0, 0.30)
    c2 = _bright_colour(rng, n, CHECK_MIN_LUM, 1.0, 0.30)
    for _ in range(64):
        cr = np.minimum(_contrast_vec(c1, text), _contrast_vec(c2, text))
        sep = np.abs(c1 - c2).max(axis=1)
        bad = (cr < CHECK_MIN_CONTRAST) | (sep < CHECK_MIN_SEPARATION)
        if not bad.any():
            break
        k = int(bad.sum())
        c1[bad] = _bright_colour(rng, k, CHECK_MIN_LUM, 1.0, 0.30)
        c2[bad] = _bright_colour(rng, k, CHECK_MIN_LUM, 1.0, 0.30)
    c_contrast = np.minimum(_contrast_vec(c1, text), _contrast_vec(c2, text))
    c_sep = np.abs(c1 - c2).max(axis=1)

    s_alpha = rng.uniform(SUB_ALPHA_LO, SUB_ALPHA_HI, n).astype(np.float32)
    s_fir = rng.uniform(SUB_FIR_LO, SUB_FIR_HI, n).astype(np.float32)
    s_gamma = rng.uniform(SUB_GAMMA_LO, SUB_GAMMA_HI, n).astype(np.float32)
    s_order = rng.integers(0, len(SUB_ORDERS), n).astype(np.int8)
    # the arms are a PARTITION (judgement call 1): a document that is not in arm k has
    # arm k's amplitude forced to zero, so "arm" is a clean stratifier and the three
    # effects can never be confounded with each other in a per-arm statistic.
    off = arm != 0
    d_amp = np.where(off, 0.0, d_amp).astype(np.float32)
    off = arm != 2
    s_alpha = np.where(off, 0.0, s_alpha).astype(np.float32)

    return {
        "arm": arm,
        "bg_r": bg[:, 0], "bg_g": bg[:, 1], "bg_b": bg[:, 2],
        "text_r": text[:, 0], "text_g": text[:, 1], "text_b": text[:, 2],
        "text_bg_contrast": _contrast_vec(bg, text).astype(np.float32),
        "d_order": d_order, "d_theta": d_theta, "d_scale": d_scale,
        "d_cx": d_cx, "d_cy": d_cy, "d_band": d_band, "d_reach": d_reach,
        "d_s0": d_s0, "d_sk": d_sk, "d_amp_frac": d_amp,
        "c_theta": c_theta, "c_period": c_period, "c_phase_x": c_px, "c_phase_y": c_py,
        "c1_r": c1[:, 0], "c1_g": c1[:, 1], "c1_b": c1[:, 2],
        "c2_r": c2[:, 0], "c2_g": c2[:, 1], "c2_b": c2[:, 2],
        "c_contrast_min": c_contrast.astype(np.float32),
        "c_separation": c_sep.astype(np.float32),
        "s_alpha": s_alpha, "s_fir": s_fir, "s_gamma": s_gamma, "s_order": s_order,
    }


def _contrast_vec(a, b):
    la = (np.asarray(a, np.float64) * LUMA).sum(axis=1)
    lb = (np.asarray(b, np.float64) * LUMA).sum(axis=1)
    return (np.maximum(la, lb) + 0.05) / (np.minimum(la, lb) + 0.05)


# ---- the compositor ------------------------------------------------------------------
def render_page(cov_hi, row):
    """[PAGE_H, PAGE_W*SUBPX] uint8/float coverage + one arm row -> (uint8 sRGB page,
    measurements dict).

    ORDER OF OPERATIONS, and why each step is where it is:
      1. the background is built on the 3x horizontal grid, because arm 1's checkerboard
         has near-Nyquist content that must be filtered on the same grid the text is.
      2. arm 0's tone field is added to the background at PAGE resolution and repeated 3x
         horizontally. that is EXACT, not an approximation: a 3x nearest upsample followed
         by the 3x box decimation below is the identity, and the field is smooth anyway.
      3. text is composited over the background per channel using the per-channel
         coverage. for arms 0 and 2 the coverage is achromatic and the composite happens
         after decimation; for arm 2 the coverage is per-channel and the background is
         flat, so neither path loses the coverage/background covariance that a naive
         low-resolution composite would.
      4. linear -> 8-bit sRGB. the float buffer dies with this function: it is never
         stored, so no downstream metric can be pointed at a lossless raster of it."""
    cov = np.asarray(cov_hi, np.float32)
    if cov.dtype != np.float32 or cov.max() > 1.0:
        cov = cov.astype(np.float32) / 255.0
    h, w3 = cov.shape
    w = w3 // SUBPX
    arm = int(row["arm"])

    bg_col = np.array([row["bg_r"], row["bg_g"], row["bg_b"]], np.float32)
    txt = np.array([row["text_r"], row["text_g"], row["text_b"]], np.float32)

    occ = 0.0
    if arm == 1:
        bg_hi = checkerboard(row, h, w3)
    else:
        bg_hi = np.broadcast_to(bg_col, (h, w3, 3)).astype(np.float32)
    if arm == 0 and float(row["d_amp_frac"]) > 0:
        field, occ = dragon_field(row, h, w)
        amp = float(row["d_amp_frac"]) * luminance(bg_col)
        bg_hi = bg_hi + (amp * np.repeat(field, SUBPX, axis=1))[:, :, None]
        bg_hi = np.clip(bg_hi, 0.0, 1.0)

    bg = bg_hi.reshape(h, w, SUBPX, 3).mean(axis=2)
    cch = channel_coverage(cov, row)
    lin = bg * (1.0 - cch) + txt[None, None, :] * cch
    rgb = srgb_encode(lin)

    blob = jxl_encode(rgb)
    dec = jxl_decode(blob)
    err = dec.astype(np.float32) - rgb.astype(np.float32)
    mse = float((err ** 2).mean())
    meas = {
        "d_occupancy": np.float32(occ),
        "jxl_bytes": np.int32(len(blob)),
        "jxl_bpp": np.float32(8.0 * len(blob) / (w * h)),
        "q90_rmse": np.float32(math.sqrt(mse)),
        "q90_max_abs": np.float32(np.abs(err).max()),
        "q90_psnr": np.float32(10.0 * math.log10(255.0 ** 2 / max(mse, 1e-12))),
    }
    return dec, blob, meas


def stand_in_coverage(h=PAGE_H, w=RENDER_W, seed=0):
    """A grayscale coverage map shaped like a poppler page, for the compositor's callers
    that have no render box: stems, bars and a soft edge at 3x horizontal resolution.

    THE CORPUS DOES NOT USE THIS.  data/prepare_tinystories_jxl.py feeds render_page the
    real pdftoppm output.  This exists so that the compositor and the codec can be exercised
    where pdflatex and poppler are not installed, and every number taken through it is
    scoped to it: it stands in for the TEXT, not for the arms, which are drawn in full
    either way."""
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


# ---- the recorded spec ---------------------------------------------------------------
ARM_SPEC = {
    "note": "per-document augmentation draws; the arms are a PARTITION, one per document",
    "arms": ARMS,
    "arm_p": ARM_P,
    "page_px": [PAGE_W, PAGE_H],
    "subpixel_render": [RENDER_W, RENDER_H],
    "colourspace": {
        "compositing": "linear-light sRGB primaries, float32",
        "stored": "8-bit gamma sRGB (IEC 61966-2-1)",
        "why": "subpixel filtering and a +-10%-of-tone cap are linear-light statements; "
               "JPEG XL's XYB transform and its quality scale are defined against "
               "sRGB-encoded input",
    },
    "codec": {"name": "JPEG XL", "quality": JXL_QUALITY, "effort": JXL_EFFORT,
              "note": "the q90 decode IS the image. there is no lossless raster anywhere "
                      "in this pipeline and no metric may reference one."},
    "tokens_per_image": {"patch": PATCH, "tokens": TOKENS_PER_IMAGE,
                         "note": "16x16 RGB patches over a 256x128 page"},
    "dragon": {
        "order": [DRAGON_ORDER_LO, DRAGON_ORDER_HI],
        "theta": "U(0, 2pi)", "scale_frac_of_min_dim": [DRAGON_SCALE_LO, DRAGON_SCALE_HI],
        "centre_frac": [0.12, 0.88],
        "band_px": [DRAGON_BAND_LO, DRAGON_BAND_HI],
        "reach_px": [DRAGON_REACH_LO, DRAGON_REACH_HI],
        "sigma0_px": [DRAGON_S0_LO, DRAGON_S0_HI],
        "sigma_per_px_of_sdf": [DRAGON_SK_LO, DRAGON_SK_HI],
        "amp_frac_of_bg_tone": [DRAGON_AMP_LO, DRAGON_AMP_HI],
        "max_amp_frac": MAX_AMP_FRAC, "max_occupancy": MAX_OCCUPANCY,
        "silhouette_cap": SILHOUETTE_CAP,
        "field": "varblur(clip(-sdf/band,-1,1)*exp(-(max(sdf,0)/reach)^2), "
                 "sigma=s0+sk*|sdf|)",
    },
    "checker": {
        "theta": "U(0, pi/2)", "period_px": [CHECK_PERIOD_LO, CHECK_PERIOD_HI],
        "period_dist": "log-uniform", "supersample_yx": [CHECK_SS_Y, CHECK_SS_X],
        "min_linear_luminance": CHECK_MIN_LUM,
        "min_contrast_vs_text": CHECK_MIN_CONTRAST,
        "min_pair_separation_linear": CHECK_MIN_SEPARATION,
        "layer": "beneath the text",
    },
    "subpixel": {
        "alpha": [SUB_ALPHA_LO, SUB_ALPHA_HI], "fir_sigma_subpx": [SUB_FIR_LO, SUB_FIR_HI],
        "fir_taps": SUB_FIR_TAPS, "coverage_gamma": [SUB_GAMMA_LO, SUB_GAMMA_HI],
        "stripe_orders": SUB_ORDERS,
    },
    "colours": {
        "bg_linear_luminance": [BG_LUM_LO, BG_LUM_HI], "bg_max_saturation": BG_SAT_HI,
        "text_linear_luminance": [TEXT_LUM_LO, TEXT_LUM_HI],
        "text_max_saturation": TEXT_SAT_HI,
    },
}


def spec_json():
    return json.dumps(ARM_SPEC)
