# wavelets.py -- the separable 2-D CDF 9/7 discrete wavelet transform by LIFTING, forward
# and inverse, multi-level.
#
# ============================================================================================
# WHY THIS EXISTS
# ============================================================================================
# The codec was specified as
#
#     "given a pre-transformation into wavelet basis function coefficients, use an internal
#      codebook which recovers a sparse subset of ground-truth wavelets, such that the most
#      energy -- and the most image-semantic content -- is recovered at any level of imposed
#      sparsity"
#
# This module is that pre-transformation and NOTHING else.  It does not know what a codebook
# is.  It turns a raster into a scale hierarchy and back again.
#
# The scale hierarchy is the operative word.  Subbands ARE an ordering by construction, so
# `Subbands.round_tensors(r)`, `band_slices` and `level_map` exist specifically so that
# srvq's round r can address "the detail bands at level r" and its rounds can BE the scales.
#
# ============================================================================================
# THE TRANSFORM
# ============================================================================================
# CDF 9/7, the JPEG 2000 lossy-mode filter.  ITU-T Rec. T.800 (08/2002) | ISO/IEC
# 15444-1:2002 offers exactly two transformations (Table A.20: "9-7 irreversible filter" /
# "5-3 reversible filter"); clause 3.4 names the 9-7 pair, and clause 3.52 defines
# irreversible as a process that "disallows lossless recovery ... can only lead to lossy
# compression".  The corpus is lossy (cjxl -q 90), so 9/7 is the filter.
#
# Its forward lifting steps are T.800 F.4.8.2 (1D_FILTD 9-7I) and its four lifting
# parameters and scaling parameter K are Table F.4, verbatim:
#     alpha = -1.586134342059924   d[j] += alpha*(s[j]   + s[j+1])
#     beta  = -0.052980118572961   s[i] += beta *(d[i-1] + d[i])
#     gamma =  0.882911075530934   d[j] += gamma*(s[j]   + s[j+1])
#     delta =  0.443506852043971   s[i] += delta*(d[i-1] + d[i])
#     K     =  1.230174104914001   d *= K ;  s *= 1/K
# Four vanishing moments in the analysis highpass, i.e. it annihilates any cubic.
#
# WHY LIFTING AND NOT CONVOLUTION.  A lifting factorisation is invertible STRUCTURALLY:
# every step adds a function of the other polyphase component to this one, and the inverse
# is the same steps in reverse order with the sign flipped.  9/7's lifting parameters are
# irrational, so the round trip is exact in exact arithmetic and near-exact in float; the
# actual error is a number to be MEASURED, not assumed.
#
# ============================================================================================
# BOUNDARY CONVENTION -- STATED, NOT ASSUMED
# ============================================================================================
# WHOLE-POINT SYMMETRIC extension (period 2N-2: x[-1] = x[1], x[N] = x[N-2]).  This is
# JPEG 2000's, and it is available because the 9/7 filters are linear-phase and symmetric
# about an integer sample.  Folded into the polyphase arrays it reduces to edge
# REPLICATION, which is how it is implemented (see `_left`/`_right`): the neighbour gathers
# become s_right[j] = s[min(j+1, ns-1)], d_left[i] = d[max(i-1, 0)],
# d_right[i] = d[min(i, nd-1)].  Derived, not guessed; the derivation is in `_right`.
#
# CRITICALLY SAMPLED: N input samples -> ceil(N/2) lowpass + floor(N/2) highpass, exactly N
# coefficients, at every level.  pywt is NOT critically sampled in its symmetric modes (it
# emits floor((N+F-1)/2) coefficients per band), which is the main convention difference
# against pywt's `bior4.4`.
#
# ODD AXES.  ceil/floor splitting handles them at every level, on both axes independently.
#
# MAXIMUM `levels`.  `max_levels(h, w)` is structural: an axis must stay >= 2 to be split at
# all.  For the corpus's 960x320 page that is 9, leaving LL_9 at 4x2 -- though the codec
# binds at 6, where every level's input is still even (960 = 2^6*15, 320 = 2^6*5).  Beyond it there is nothing left to halve and `wavedec2` raises.  9/7's
# filter support is 9 taps, so the deepest levels of a decomposition this deep operate on
# arrays shorter than the filter and their coefficients are mostly boundary; that is not
# hidden behind a shallower cap, it is visible as per-round energy in the codec's telemetry.
#
# ============================================================================================
# SHAPES AND COMPILE
# ============================================================================================
# Every shape here is a function of python ints taken from `x.shape`, so a fixed input
# shape gives a fixed graph: no data-dependent control flow, no `.item()`, no host sync,
# nothing to recompile on.  The boundary handling is slicing and `torch.cat` rather than an
# index tensor for the same reason.
#
# ============================================================================================
# WHAT THIS MODULE DOES NOT DO
# ============================================================================================
# It does not quantize, threshold, select a support, or score anything.  "Which coefficients
# survive" is srvq's job, and so is the top-k-by-magnitude null it has to beat.  Keeping
# both OUT of here is deliberate: the transform is the part that has to be exactly right,
# and it is testable in isolation only if it stays alone.
import dataclasses
import math
from typing import Optional, Sequence, Tuple

import torch

__all__ = [
    "CDF97_ALPHA", "CDF97_BETA", "CDF97_GAMMA", "CDF97_DELTA", "CDF97_K",
    "Subbands", "dwt1", "idwt1", "dwt2", "idwt2", "wavedec2", "waverec2",
    "to_mallat", "from_mallat", "level_map", "band_slices", "max_levels",
]

# ITU-T T.800 Annex F, Table F.4.
CDF97_ALPHA = -1.586134342059924
CDF97_BETA = -0.052980118572961
CDF97_GAMMA = 0.882911075530934
CDF97_DELTA = 0.443506852043971
CDF97_K = 1.230174104914001

_SQRT2 = math.sqrt(2.0)

# THE SUBBAND GAINS, one convention, stated once.  Analysis lowpass DC gain sqrt(2) per
# level, highpass scaled reciprocally, which is pywt's `bior4.4` magnitude convention.
# DEVIATION, STATED: T.800 F.3.8.2 steps 5-6 specify 1/K and K, which put the analysis
# lowpass DC gain at 1 -- the image-coding convention where LL is meant to look like the
# image.  Ours is that multiplied by sqrt(2) per level, uniformly.  Divide the level-r
# coefficients by 2^(r/2) to recover the T.800 numbers exactly.  The reason to prefer the
# orthonormal-magnitude convention here is that the codec's objective is ENERGY compaction
# and a per-level gain of 1 would make every level's energy incomparable to every other's.
_GAIN_LO = _SQRT2 / CDF97_K
_GAIN_HI = CDF97_K / _SQRT2


# ============================================================================================
# polyphase helpers.  Everything below operates on the LAST dim.
# ============================================================================================

def _right(a: torch.Tensor, out_len: int) -> torch.Tensor:
    """a[j+1], clamped at the right edge, truncated to `out_len`.

    This is whole-point symmetric extension, folded.  Derivation, for the predict step
    which needs the sample at position 2j+2 while updating d[j]:

      * n even.  nd = ns = n/2.  The last j is nd-1 and 2j+2 = n, off the end.  Mirroring
        about the last sample n-1 gives x[n] = x[n-2], an EVEN position, so it is the
        lowpass sample s[(n-2)/2] = s[ns-1] -- the last one.  Clamp.
      * n odd.  nd = ns-1.  The last j is nd-1 and 2j+2 = n-1, in range.  No clamp needed,
        and the truncation to out_len=nd drops the unused entry.

    Reflection preserves parity (p -> 2c-p with 2c even), which is why an even position can
    only ever mirror to another even position; that is the property that lets a symmetric
    filter fold at all."""
    return torch.cat([a[..., 1:], a[..., -1:]], dim=-1)[..., :out_len]


def _left(a: torch.Tensor, out_len: int) -> torch.Tensor:
    """a[i-1], clamped at the left edge, extended to `out_len`.

    Same derivation at the other end: mirroring about sample 0 gives x[-1] = x[1], an odd
    position, so the detail sample "before the first" is d[0] itself."""
    return torch.cat([a[..., :1], a[..., : out_len - 1]], dim=-1)


def _same(a: torch.Tensor, out_len: int) -> torch.Tensor:
    """a[i], clamped at the right edge, extended to `out_len`.

    For the update step, which needs d[i] while updating s[i]: for n odd there is one more
    lowpass sample than detail sample, and the missing d at position n mirrors to position
    n-2, i.e. d[nd-1].  For n even this is the identity."""
    if a.size(-1) == out_len:
        return a
    return torch.cat([a, a[..., -1:].expand(*a.shape[:-1], out_len - a.size(-1))], dim=-1)


def _split(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """lazy wavelet: even (lowpass-to-be) and odd (highpass-to-be) polyphase components."""
    return x[..., 0::2], x[..., 1::2]


def _interleave(s: torch.Tensor, d: torch.Tensor, n: int) -> torch.Tensor:
    """inverse of `_split`, for ns = ceil(n/2), nd = floor(n/2)."""
    out = torch.zeros(*s.shape[:-1], n, dtype=s.dtype, device=s.device)
    out[..., 0::2] = s
    if d.size(-1):                      # n == 1 has no detail component at all
        out[..., 1::2] = d
    return out


# ============================================================================================
# 1-D lifting, forward and inverse
# ============================================================================================

def dwt1(x: torch.Tensor, normalize: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
    """One level of 1-D analysis along the LAST dim.  Returns (lowpass, highpass).

    n -> ceil(n/2) lowpass + floor(n/2) highpass.  Critically sampled: the two bands
    together have exactly as many coefficients as the input."""
    n = x.size(-1)
    if n < 2:
        raise ValueError(f"cannot transform an axis of length {n}; need >= 2")
    ns, nd = (n + 1) // 2, n // 2
    s, d = _split(x)
    d = d + CDF97_ALPHA * (s[..., :nd] + _right(s, nd))
    s = s + CDF97_BETA * (_left(d, ns) + _same(d, ns))
    d = d + CDF97_GAMMA * (s[..., :nd] + _right(s, nd))
    s = s + CDF97_DELTA * (_left(d, ns) + _same(d, ns))
    return (s * _GAIN_LO, d * _GAIN_HI) if normalize else (s, d)


def idwt1(s: torch.Tensor, d: torch.Tensor, normalize: bool = True,
          n: Optional[int] = None) -> torch.Tensor:
    """Inverse of `dwt1`: the same lifting steps, reverse order, signs flipped."""
    ns, nd = s.size(-1), d.size(-1)
    if n is None:
        n = ns + nd
    if not (ns == (n + 1) // 2 and nd == n // 2):
        raise ValueError(
            f"band lengths ({ns}, {nd}) are not a critically-sampled split of n={n}")
    if normalize:
        s, d = s / _GAIN_LO, d / _GAIN_HI
    s = s - CDF97_DELTA * (_left(d, ns) + _same(d, ns))
    d = d - CDF97_GAMMA * (s[..., :nd] + _right(s, nd))
    s = s - CDF97_BETA * (_left(d, ns) + _same(d, ns))
    d = d - CDF97_ALPHA * (s[..., :nd] + _right(s, nd))
    return _interleave(s, d, n)


# ============================================================================================
# 2-D, one level
#
# NAMING.  The FIRST letter is the filter applied along the HEIGHT axis (dim -2), the SECOND
# along the WIDTH axis (dim -1).  So:
#     LL  low  h, low  w   the approximation
#     LH  low  h, high w   horizontal high frequency -> vertical strokes
#     HL  high h, low  w   vertical high frequency   -> horizontal edges / baselines
#     HH  high h, high w   diagonal
# pywt's dwt2 returns (cA, (cH, cV, cD)); under this naming that is (LL, (HL, LH, HH)).
# ============================================================================================

def dwt2(x: torch.Tensor, normalize: bool = True
         ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """One separable level on the last two dims.  Returns (LL, LH, HL, HH)."""
    lo, hi = dwt1(x, normalize)                       # along width
    ll, hl = dwt1(lo.transpose(-1, -2), normalize)    # along height
    lh, hh = dwt1(hi.transpose(-1, -2), normalize)
    return (ll.transpose(-1, -2), lh.transpose(-1, -2),
            hl.transpose(-1, -2), hh.transpose(-1, -2))


def idwt2(ll, lh, hl, hh, normalize: bool = True,
          shape: Optional[Tuple[int, int]] = None) -> torch.Tensor:
    """Inverse of `dwt2`.  `shape` = the original (H, W); inferred if omitted."""
    h = shape[0] if shape is not None else ll.size(-2) + hl.size(-2)
    w = shape[1] if shape is not None else ll.size(-1) + lh.size(-1)
    lo = idwt1(ll.transpose(-1, -2), hl.transpose(-1, -2), normalize, h)
    hi = idwt1(lh.transpose(-1, -2), hh.transpose(-1, -2), normalize, h)
    return idwt1(lo.transpose(-1, -2), hi.transpose(-1, -2), normalize, w)


# ============================================================================================
# multi-level
# ============================================================================================

@dataclasses.dataclass(frozen=True)
class Subbands:
    """A multi-level separable decomposition, kept as subbands rather than one flat array.

    `details` is ordered COARSE TO FINE: details[0] is the (LH, HL, HH) triple at the
    coarsest scale (the one that sits next to `approx`), details[-1] is the finest, at half
    the input resolution.  That order is deliberate and is the whole point of the module for
    srvq: `round_tensors(r)` walks it directly, coarse first, so round 0 gets LL_n -- few
    coefficients, most energy -- and the last round gets the finest detail.  Truncating
    after round d is then exactly the d-th sparsity level, which is the property
    `prefix_depth_probabilities` was supposed to be truncating and could not, because an
    unordered set has no d-th anything.
    """
    levels: int
    shape: Tuple[int, int]
    approx: torch.Tensor
    details: Tuple[Tuple[torch.Tensor, torch.Tensor, torch.Tensor], ...]
    normalized: bool

    @property
    def n_rounds(self) -> int:
        """levels + 1: one round for the approximation, one per detail scale."""
        return self.levels + 1

    def round_tensors(self, r: int) -> Tuple[torch.Tensor, ...]:
        """Round 0 -> (LL_n,).  Round r >= 1 -> the (LH, HL, HH) triple at scale r,
        coarse to fine."""
        if not 0 <= r <= self.levels:
            raise IndexError(f"round {r} out of range for {self.levels} levels "
                             f"({self.n_rounds} rounds)")
        return (self.approx,) if r == 0 else self.details[r - 1]

    def coefficient_count(self) -> int:
        n = self.approx.shape[-1] * self.approx.shape[-2]
        for trio in self.details:
            n += sum(t.shape[-1] * t.shape[-2] for t in trio)
        return n

    def tensors(self) -> Tuple[torch.Tensor, ...]:
        out = [self.approx]
        for trio in self.details:
            out.extend(trio)
        return tuple(out)


def _level_shapes(h: int, w: int, levels: int) -> Sequence[Tuple[int, int]]:
    """(h, w) of the array entering each level, fine to coarse."""
    shapes = []
    for _ in range(levels):
        shapes.append((h, w))
        h, w = (h + 1) // 2, (w + 1) // 2
    return shapes


def max_levels(h: int, w: int) -> int:
    """The deepest `levels` an (h, w) array admits: an axis must stay >= 2 to be split.

    Purely a function of the shape, and the transform is invertible at every level up to
    it.  For the corpus's 960x320 page it is 9, with LL_9 at 4x2."""
    lv = 0
    while h >= 2 and w >= 2:
        h, w = (h + 1) // 2, (w + 1) // 2
        lv += 1
    return lv


def wavedec2(x: torch.Tensor, levels: int = 1, normalize: bool = True) -> Subbands:
    """Multi-level separable 2-D analysis on the last two dims.

    One level gives LL/LH/HL/HH at half resolution per axis (ceil for odd); recurse on LL.
    Leading dims are batch and are untouched."""
    if x.dim() < 2:
        raise ValueError(f"need at least 2 dims, got {tuple(x.shape)}")
    h, w = int(x.size(-2)), int(x.size(-1))
    # LEVELS=0 IS THE IDENTITY, NOT AN ERROR. An array with an axis below 2 samples -- a
    # 1xN strip, a single pixel -- admits no split, and max_levels correctly returns 0 for
    # it. Refusing that made the transform undefined on exactly the shapes it should handle
    # most trivially: the whole array IS its own approximation band, there are no details,
    # and waverec2 returns it unchanged. A codec that cannot encode a 1x1 image has a size
    # requirement, which is the thing this transform exists to not have.
    if levels < 0:
        raise ValueError(f"levels must be >= 0, got {levels}")
    lim = max_levels(h, w)
    if levels > lim:
        raise ValueError(
            f"levels={levels} exceeds the structural limit {lim} for a {h}x{w} array: an "
            f"axis would drop below 2 samples. max_levels({h}, {w}) == {lim}.")
    cur = x
    details = []
    for _ in range(levels):
        ll, lh, hl, hh = dwt2(cur, normalize)
        details.append((lh, hl, hh))
        cur = ll
    details.reverse()  # coarse -> fine
    return Subbands(levels=levels, shape=(h, w), approx=cur, details=tuple(details),
                    normalized=normalize)


def waverec2(bands: Subbands) -> torch.Tensor:
    """Inverse of `wavedec2`.  Exact in exact arithmetic; in float the round-trip error is
    a number to be measured."""
    cur = bands.approx
    shapes = _level_shapes(bands.shape[0], bands.shape[1], bands.levels)
    for i, (lh, hl, hh) in enumerate(bands.details):   # coarse -> fine, as `details` is
        target = shapes[bands.levels - 1 - i]
        cur = idwt2(cur, lh, hl, hh, bands.normalized, target)
    return cur


# ============================================================================================
# Mallat packing -- the flat [.., H, W] view, and the level addressing that goes with it
# ============================================================================================

def band_slices(h: int, w: int, levels: int):
    """{name: (row slice, col slice)} into the packed [H, W] array.

    Names are 'approx' and ('lh'|'hl'|'hh', level) with level counted COARSE FIRST, i.e.
    matching `Subbands.details` indexing: ('lh', 0) is the coarsest LH."""
    shapes = _level_shapes(h, w, levels)
    out = {}
    for i in range(levels):
        fh, fw = shapes[levels - 1 - i]        # the array entering this level, coarse first
        ch, cw = (fh + 1) // 2, (fw + 1) // 2
        out[("lh", i)] = (slice(0, ch), slice(cw, fw))
        out[("hl", i)] = (slice(ch, fh), slice(0, cw))
        out[("hh", i)] = (slice(ch, fh), slice(cw, fw))
    ch, cw = shapes[-1]
    out["approx"] = (slice(0, (ch + 1) // 2), slice(0, (cw + 1) // 2))
    return out


def to_mallat(bands: Subbands) -> torch.Tensor:
    """Subbands -> the standard [.., H, W] Mallat layout (LL in the top-left corner).

    Same shape as the input raster and the same coefficient count, which is what makes
    "the transform is a change of basis, not a change of size" checkable by inspection."""
    cur = bands.approx
    for (lh, hl, hh) in bands.details:            # coarse -> fine
        top = torch.cat([cur, lh], dim=-1)
        bot = torch.cat([hl, hh], dim=-1)
        cur = torch.cat([top, bot], dim=-2)
    return cur


def from_mallat(a: torch.Tensor, levels: int = 1, normalize: bool = True,
                shape: Optional[Tuple[int, int]] = None) -> Subbands:
    """Inverse of `to_mallat`.  `a` is [.., H, W] packed; returns the Subbands view."""
    h, w = (int(a.size(-2)), int(a.size(-1))) if shape is None else shape
    sl = band_slices(h, w, levels)
    details = []
    for i in range(levels):
        details.append(tuple(a[..., sl[(nm, i)][0], sl[(nm, i)][1]]
                             for nm in ("lh", "hl", "hh")))
    ar, ac = sl["approx"]
    return Subbands(levels=levels, shape=(h, w), approx=a[..., ar, ac],
                    details=tuple(details), normalized=normalize)


def level_map(h: int, w: int, levels: int, device=None) -> torch.Tensor:
    """[H, W] int64: the ROUND index (0 = approx, r = the detail triple at scale r,
    coarse to fine) of every coefficient in the packed Mallat layout.

    This is the addressing srvq needs to make its rounds a scale hierarchy: `level_map ==
    r` is exactly the support round r is allowed to select from, and `level_map <= d` is
    exactly the sparsity level "keep levels 0..d"."""
    m = torch.zeros((h, w), dtype=torch.int64, device=device)
    sl = band_slices(h, w, levels)
    for i in range(levels):
        for nm in ("lh", "hl", "hh"):
            r, c = sl[(nm, i)]
            m[r, c] = i + 1
    return m


# ── THE orthonormal Haar butterfly (single definition, 2026-08-28) ─────────
# Every Haar fold in this repository — the across-block pyramid, the
# per-axis Mallat pack, and the haar source tile — applies exactly these two
# functions. (even+odd)/sqrt(2), (even-odd)/sqrt(2) and its inverse; the
# expression order is part of the definition so folds stay bit-identical.

INVERSE_SQRT2 = 2.0 ** -0.5


def butterfly_fold(even, odd):
    """One unitary Haar butterfly: (smooth, detail) from paired operands."""

    return (even + odd) * INVERSE_SQRT2, (even - odd) * INVERSE_SQRT2


def butterfly_unfold(smooth, detail):
    """Exact inverse of `butterfly_fold`: (even, odd) from (smooth, detail)."""

    return (smooth + detail) * INVERSE_SQRT2, (smooth - detail) * INVERSE_SQRT2
