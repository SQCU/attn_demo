# wavelets.py -- separable 2-D discrete wavelet transforms by LIFTING, forward and inverse,
# multi-level, for the three families the srvq ablation needs.
#
# ============================================================================================
# WHY THIS EXISTS
# ============================================================================================
# docs/wildcard-configs-and-wavelet-srvq.md, part 2.  The codec was specified as
#
#     "given a pre-transformation into wavelet basis function coefficients, use an internal
#      codebook which recovers a sparse subset of ground-truth wavelets, such that the most
#      energy -- and the most image-semantic content -- is recovered at any level of imposed
#      sparsity"
#
# and the shipped `srvq.py` operates on raw pixel tiles: the pre-transformation is simply
# absent.  This module is that missing front end and NOTHING else.  It does not know what a
# codebook is.  It knows how to turn a raster into a scale hierarchy and back again without
# losing a bit.
#
# The scale hierarchy is the operative word.  The measured symptom of the missing transform
# is that srvq's rounds 4-9 are dead in six of six arms -- a depth budget with no gradient of
# importance along it, because every round re-queries the same undifferentiated support.
# Subbands ARE an ordering by construction, so `Subbands.round_tensors(r)` and
# `level_map()` below exist specifically so a caller can address "the detail bands at level
# r" and order its rounds by them.
#
# ============================================================================================
# WHY LIFTING AND NOT CONVOLUTION
# ============================================================================================
# A lifting factorisation is invertible STRUCTURALLY: every step adds a function of the
# other polyphase component to this one, and the inverse is the same steps in reverse order
# with the sign flipped.  That holds whatever the arithmetic, so rounding the update to an
# integer keeps it exactly invertible -- which a convolution + rounding does not.  Haar and
# CDF 5/3 are therefore EXACTLY reversible on integer input here (asserted with
# torch.equal in tests/test_wavelets.py), and CDF 9/7 is exact in exact arithmetic and
# near-exact in float, with the actual error MEASURED rather than assumed.
#
# ============================================================================================
# THE THREE FAMILIES, AND WHERE THE COEFFICIENTS CAME FROM
# ============================================================================================
# haar   integer lifting, orthogonal.  The S-transform:
#            d[j] = x[2j+1] - x[2j]
#            s[i] = x[2i]   + floor(d[i] / 2)
#        This is the classic reversible Haar (Said & Pearlman 1996, "S-transform"); the
#        floor is what makes it integer-exact, and the lifting form is what makes the floor
#        harmless.  With the float scaling below it is exactly orthonormal (W^T W = I,
#        asserted numerically), matching pywt's 'haar'.
#
# cdf53  integer lifting, biorthogonal.  ITU-T T.800 (JPEG2000) Annex F, the REVERSIBLE
#        5/3 filter, verbatim:
#            d[j] = x[2j+1] - floor((x[2j]   + x[2j+2]) / 2)
#            s[i] = x[2i]   + floor((d[i-1]  + d[i] + 2) / 4)
#        Analysis lowpass [-1/8, 1/4, 3/4, 1/4, -1/8], highpass [-1/2, 1, -1/2] before the
#        normalisation constants.  Two vanishing moments in the analysis highpass, i.e. it
#        annihilates any linear ramp -- tested.
#
# cdf97  float lifting, biorthogonal.  ITU-T T.800 Annex F, the IRREVERSIBLE 9/7 filter,
#        its four lifting constants and the scaling constant K verbatim:
#            alpha = -1.586134342059924   d[j] += alpha*(s[j]   + s[j+1])
#            beta  = -0.052980118572961   s[i] += beta *(d[i-1] + d[i])
#            gamma =  0.882911075530934   d[j] += gamma*(s[j]   + s[j+1])
#            delta =  0.443506852043971   s[i] += delta*(d[i-1] + d[i])
#            K     =  1.230174104914001   d *= K ;  s *= 1/K
#        Four vanishing moments in the analysis highpass, i.e. it annihilates any cubic --
#        tested.  Best energy compaction of the three on continuous tone, which is the
#        entire reason it is in the ablation despite not being integer-exact.
#
# ============================================================================================
# BOUNDARY CONVENTION -- STATED, NOT ASSUMED
# ============================================================================================
# Two conventions, one per family class, because the two classes do not admit the same one.
#
#   cdf53 / cdf97:  WHOLE-POINT SYMMETRIC extension (period 2N-2: x[-1] = x[1],
#       x[N] = x[N-2]).  This is JPEG2000's, and it is available to these families
#       precisely because their filters are linear-phase and symmetric about an integer
#       sample.  Folded into the polyphase arrays it reduces to edge REPLICATION, which is
#       how it is implemented (see `_left`/`_right` below): the neighbour gathers become
#       s_right[j] = s[min(j+1, ns-1)], d_left[i] = d[max(i-1, 0)],
#       d_right[i] = d[min(i, nd-1)].  Derived, not guessed; the derivation is in the
#       docstring of `_right`.
#
#   haar:  ZERO-EXTENDED TAIL, i.e. an odd-length axis passes its last sample through
#       untouched.  Haar's highpass is antisymmetric about a HALF-integer point, so
#       whole-point symmetric extension does NOT fold for it -- the mirrored detail
#       coefficient is not +/- any real one.  (Try it: for N odd the extension gives
#       x[N-2] - x[N-1], which is unrelated to any d[j].)  Passing the odd sample through
#       is the standard alternative and, unlike a reflection hack, it keeps the transform
#       exactly orthonormal, which is why the tail sample is also excluded from the sqrt(2)
#       lowpass gain.  Both facts are asserted in the tests.
#
# Both conventions are CRITICALLY SAMPLED: N input samples -> ceil(N/2) lowpass +
# floor(N/2) highpass, exactly N coefficients, at every level.  pywt is NOT critically
# sampled in its symmetric modes (it emits floor((N+F-1)/2) coefficients per band), which
# is the main convention difference in the pywt cross-check; see tests/test_wavelets.py.
#
# ODD AXES.  Our raster is 128x30 and 30 halves to 15, which is odd, so this is not
# hypothetical.  ceil/floor splitting handles it at every level and every family, on both
# axes independently, and the round-trip tests cover odd shapes explicitly.
#
# MAXIMUM SENSIBLE `levels` FOR OUR SHAPES.  Two different ceilings, and they disagree:
#   * structural (`max_levels(..., criterion="invertible")`): an axis must stay >= 2 to be
#     split at all.  30 -> 15 -> 8 -> 4 -> 2 -> 1 is 5 halvings; 128 -> ... -> 1 is 7; the
#     2-D limit is the min, 5, leaving LL_5 at 1x4.  Verified exact at every level up to
#     it, on the real rasters, for both integer families.  Beyond 5 there is nothing left
#     to halve and `wavedec2` raises.
#   * informative (`criterion="informative"`): floor(log2(N / (F-1))) per axis, pywt's
#     `dwt_max_level` rule -- the level past which the filter support outgrows the signal
#     and every coefficient in the band is a boundary artefact.  For 128x30 that is 4 for
#     haar, 2 for cdf53 and 1 for cdf97.  It is a CONSERVATIVE rule for a critically-sampled
#     symmetric implementation like this one (the coefficients past it are still exactly
#     invertible, they are just mostly boundary), which is why it is offered as a second
#     opinion and not as the enforced limit.
# So, for the ablation: levels=1 is the only depth inside every family's informative
# ceiling; levels=2 is cdf53's ceiling and a defensible shared setting, with the caveat
# that 9/7's second level is already past its own; levels=3-5 are legal, tested, and
# increasingly boundary-dominated for the long filters.  The three families MUST share one
# level count or the comparison is confounded by depth.
#
# ============================================================================================
# SHAPES AND COMPILE
# ============================================================================================
# Every shape here is a function of python ints taken from `x.shape`, so a fixed input
# shape gives a fixed graph: no data-dependent control flow, no `.item()`, no host sync,
# nothing to recompile on.  The boundary handling is slicing and `torch.cat` rather than an
# index tensor for the same reason.  `torch.compile(fullgraph=True)` captures forward and
# inverse together and does not recompile on a second identical-shape call; tested.
#
# ============================================================================================
# WHAT THIS MODULE DOES NOT DO
# ============================================================================================
# It does not quantize, threshold, select a support, or score anything.  "Which coefficients
# survive" is srvq's job and the null it has to beat (top-k by magnitude) is one line on top
# of `to_mallat`.  Keeping that line OUT of here is deliberate: the transform is the part
# that has to be exactly right, and it is testable in isolation only if it stays alone.
import dataclasses
import math
from typing import Optional, Sequence, Tuple

import torch

__all__ = [
    "FAMILIES", "FILTER_SUPPORT", "CDF97_ALPHA", "CDF97_BETA", "CDF97_GAMMA",
    "CDF97_DELTA", "CDF97_K",
    "Subbands", "dwt1", "idwt1", "dwt2", "idwt2", "wavedec2", "waverec2",
    "to_mallat", "from_mallat", "level_map", "band_slices", "max_levels",
]

FAMILIES = ("haar", "cdf53", "cdf97")

# analysis filter lengths (max of lowpass/highpass), for the "informative" level ceiling.
FILTER_SUPPORT = {"haar": 2, "cdf53": 5, "cdf97": 9}

# ITU-T T.800 Annex F, Table F.4.
CDF97_ALPHA = -1.586134342059924
CDF97_BETA = -0.052980118572961
CDF97_GAMMA = 0.882911075530934
CDF97_DELTA = 0.443506852043971
CDF97_K = 1.230174104914001

_SQRT2 = math.sqrt(2.0)
_INT_DTYPES = (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)


# ============================================================================================
# polyphase helpers.  Everything below operates on the LAST dim.
# ============================================================================================

def _floor_div(t: torch.Tensor, q: int) -> torch.Tensor:
    """Floor division that means floor for negative values too.

    `//` on tensors has changed meaning inside torch's own history (trunc, then floor
    again).  The lifting steps are only exactly invertible if forward and inverse round the
    SAME way, and JPEG2000 specifies floor, so it is spelled out rather than inherited."""
    return torch.div(t, q, rounding_mode="floor")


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
    filter fold at all, and the one Haar does not have."""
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


def _check_family(family: str) -> str:
    if family not in FAMILIES:
        raise ValueError(f"unknown wavelet family {family!r}; expected one of {FAMILIES}")
    return family


def _is_int(x: torch.Tensor) -> bool:
    return x.dtype in _INT_DTYPES


def _resolve_normalize(x: torch.Tensor, normalize: Optional[bool]) -> bool:
    """Integer lifting cannot carry an irrational gain, so `normalize` is forced False on
    integer input and defaults True on float input.

    This is not a convenience default, it is the whole reason the two arithmetics exist:
    the integer transforms are for EXACTNESS (what srvq needs at full support), the float
    normalised ones are for ENERGY (what an energy-compaction comparison between families
    needs, and it is meaningless if the families carry different subband gains)."""
    if _is_int(x):
        if normalize:
            raise ValueError(
                "normalize=True is not available on integer input: the (bi)orthonormal "
                "gains are irrational and would destroy exact invertibility. Cast to float "
                "for normalised coefficients, or keep integers for the exact transform.")
        return False
    return True if normalize is None else bool(normalize)


def _haar_lo_gain(n: int, dtype, device) -> torch.Tensor:
    """sqrt(2) on every lowpass sample EXCEPT a passed-through odd tail, which gets 1.

    The tail sample is an identity row of the analysis matrix; scaling it would break
    orthonormality on odd axes for the sake of one uniform multiply.  With this vector,
    `W^T W == I` exactly at every length -- tested."""
    ns = (n + 1) // 2
    g = torch.full((ns,), _SQRT2, dtype=dtype, device=device)
    if n % 2:
        g[-1] = 1.0
    return g


# ============================================================================================
# 1-D lifting, forward and inverse, per family
# ============================================================================================

def _same_zero(a: torch.Tensor, out_len: int) -> torch.Tensor:
    """a[i], ZERO past the right edge -- Haar's tail convention (see the module header)."""
    if a.size(-1) == out_len:
        return a
    pad = torch.zeros(*a.shape[:-1], out_len - a.size(-1), dtype=a.dtype, device=a.device)
    return torch.cat([a, pad], dim=-1)


def _haar_fwd(x, ns, nd, integer):
    xe, xo = _split(x)
    d = xo - xe[..., :nd]
    dz = _same_zero(d, ns)
    s = xe + (_floor_div(dz, 2) if integer else dz * 0.5)
    return s, d


def _haar_inv(s, d, ns, nd, integer):
    dz = _same_zero(d, ns)
    xe = s - (_floor_div(dz, 2) if integer else dz * 0.5)
    xo = d + xe[..., :nd]
    return xe, xo


def _cdf53_fwd(x, ns, nd, integer):
    xe, xo = _split(x)
    if integer:
        d = xo - _floor_div(xe[..., :nd] + _right(xe, nd), 2)
        s = xe + _floor_div(_left(d, ns) + _same(d, ns) + 2, 4)
    else:
        d = xo - 0.5 * (xe[..., :nd] + _right(xe, nd))
        s = xe + 0.25 * (_left(d, ns) + _same(d, ns))
    return s, d


def _cdf53_inv(s, d, ns, nd, integer):
    if integer:
        xe = s - _floor_div(_left(d, ns) + _same(d, ns) + 2, 4)
        xo = d + _floor_div(xe[..., :nd] + _right(xe, nd), 2)
    else:
        xe = s - 0.25 * (_left(d, ns) + _same(d, ns))
        xo = d + 0.5 * (xe[..., :nd] + _right(xe, nd))
    return xe, xo


def _cdf97_fwd(x, ns, nd, integer):
    if integer:
        raise ValueError(
            "cdf97 has no integer lifting here: its four lifting constants are irrational, "
            "so an integer version would be a DIFFERENT transform (a rounded approximation "
            "with its own error), not the JPEG2000 9/7. Cast to float. Use cdf53 if you "
            "need an integer-exact biorthogonal transform -- that is what it is for.")
    s, d = _split(x)
    d = d + CDF97_ALPHA * (s[..., :nd] + _right(s, nd))
    s = s + CDF97_BETA * (_left(d, ns) + _same(d, ns))
    d = d + CDF97_GAMMA * (s[..., :nd] + _right(s, nd))
    s = s + CDF97_DELTA * (_left(d, ns) + _same(d, ns))
    return s, d


def _cdf97_inv(s, d, ns, nd, integer):
    s = s - CDF97_DELTA * (_left(d, ns) + _same(d, ns))
    d = d - CDF97_GAMMA * (s[..., :nd] + _right(s, nd))
    s = s - CDF97_BETA * (_left(d, ns) + _same(d, ns))
    d = d - CDF97_ALPHA * (s[..., :nd] + _right(s, nd))
    return s, d


_FWD = {"haar": _haar_fwd, "cdf53": _cdf53_fwd, "cdf97": _cdf97_fwd}
_INV = {"haar": _haar_inv, "cdf53": _cdf53_inv, "cdf97": _cdf97_inv}


def _gains(family, n, dtype, device):
    """(lowpass gain, highpass gain) for the normalised float transform.

    ALL THREE FAMILIES SHARE ONE CONVENTION: analysis lowpass DC gain sqrt(2), highpass
    scaled reciprocally.  That is not cosmetic.  A cross-family energy-compaction curve is
    meaningless if the families put different gains on the same subband -- a family whose
    LL gain is 1 instead of sqrt(2) loses a factor 2 of approximation energy per level and
    would look like it compacts worse for a reason that is pure bookkeeping.  It is also
    pywt's convention for all three, which is what makes the known-answer test a comparison
    of transforms rather than of normalisations.

    haar   sqrt(2) / (1/sqrt(2)) -- exactly orthonormal, tail excluded (see `_haar_lo_gain`).
    cdf53  sqrt(2) / (1/sqrt(2)) -- puts the analysis lowpass at
           sqrt(2)*[-1/8, 1/4, 3/4, 1/4, -1/8], which is pywt's `bior2.2` dec_lo exactly.
    cdf97  sqrt(2)/K and K/sqrt(2).  DEVIATION, STATED: T.800 F.3.8.2 steps 5-6 specify
           1/K and K, which give the analysis lowpass DC gain 1, not sqrt(2) -- the
           image-coding convention where LL is meant to look like the image.  Ours is that
           multiplied by sqrt(2) per level, uniformly, so 9/7 sits on the same scale as the
           other two and matches pywt's `bior4.4` magnitudes.  Divide the level-r
           coefficients by 2^(r/2) to recover the T.800 numbers exactly.
    """
    if family == "haar":
        return _haar_lo_gain(n, dtype, device), 1.0 / _SQRT2
    if family == "cdf53":
        return _SQRT2, 1.0 / _SQRT2
    return _SQRT2 / CDF97_K, CDF97_K / _SQRT2


def dwt1(x: torch.Tensor, family: str = "haar", normalize: Optional[bool] = None
         ) -> Tuple[torch.Tensor, torch.Tensor]:
    """One level of 1-D analysis along the LAST dim.  Returns (lowpass, highpass).

    n -> ceil(n/2) lowpass + floor(n/2) highpass.  Critically sampled: the two bands
    together have exactly as many coefficients as the input."""
    _check_family(family)
    n = x.size(-1)
    if n < 2:
        raise ValueError(f"cannot transform an axis of length {n}; need >= 2")
    ns, nd = (n + 1) // 2, n // 2
    integer = _is_int(x)
    norm = _resolve_normalize(x, normalize)
    s, d = _FWD[family](x, ns, nd, integer)
    if norm:
        glo, ghi = _gains(family, n, s.dtype, s.device)
        s, d = s * glo, d * ghi
    return s, d


def idwt1(s: torch.Tensor, d: torch.Tensor, family: str = "haar",
          normalize: Optional[bool] = None, n: Optional[int] = None) -> torch.Tensor:
    """Inverse of `dwt1`: the same lifting steps, reverse order, signs flipped."""
    _check_family(family)
    ns, nd = s.size(-1), d.size(-1)
    if n is None:
        n = ns + nd
    if not (ns == (n + 1) // 2 and nd == n // 2):
        raise ValueError(
            f"band lengths ({ns}, {nd}) are not a critically-sampled split of n={n}")
    integer = _is_int(s)
    norm = _resolve_normalize(s, normalize)
    if norm:
        glo, ghi = _gains(family, n, s.dtype, s.device)
        s, d = s / glo, d / ghi
    xe, xo = _INV[family](s, d, ns, nd, integer)
    return _interleave(xe, xo, n)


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
# The mapping is verified numerically in tests/test_wavelets.py rather than asserted here.
# ============================================================================================

def dwt2(x: torch.Tensor, family: str = "haar", normalize: Optional[bool] = None
         ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """One separable level on the last two dims.  Returns (LL, LH, HL, HH)."""
    lo, hi = dwt1(x, family, normalize)                       # along width
    ll, hl = dwt1(lo.transpose(-1, -2), family, normalize)    # along height
    lh, hh = dwt1(hi.transpose(-1, -2), family, normalize)
    return (ll.transpose(-1, -2), lh.transpose(-1, -2),
            hl.transpose(-1, -2), hh.transpose(-1, -2))


def idwt2(ll, lh, hl, hh, family: str = "haar", normalize: Optional[bool] = None,
          shape: Optional[Tuple[int, int]] = None) -> torch.Tensor:
    """Inverse of `dwt2`.  `shape` = the original (H, W); inferred if omitted."""
    h = shape[0] if shape is not None else ll.size(-2) + hl.size(-2)
    w = shape[1] if shape is not None else ll.size(-1) + lh.size(-1)
    lo = idwt1(ll.transpose(-1, -2), hl.transpose(-1, -2), family, normalize, h)
    hi = idwt1(lh.transpose(-1, -2), hh.transpose(-1, -2), family, normalize, h)
    return idwt1(lo.transpose(-1, -2), hi.transpose(-1, -2), family, normalize, w)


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
    family: str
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


def max_levels(h: int, w: int, family: str = "haar",
               criterion: str = "invertible") -> int:
    """The deepest `levels` that is meaningful for an (h, w) array.

    criterion="invertible"  -- structural: an axis must stay >= 2 to be split.  Purely a
        function of the shape; the transform is exact at every level up to this.
    criterion="informative" -- floor(log2(N / (F-1))) per axis (pywt's `dwt_max_level`
        rule): the level past which the filter support exceeds the signal and every
        coefficient in the band is boundary.  Family-dependent, and much shallower for the
        longer filters.

    For our 30x128 raster: invertible gives 5 (LL_5 is 1x4); informative gives 4 (haar),
    2 (cdf53), 1 (cdf97).  See the module header for what to do with that."""
    _check_family(family)
    if criterion == "invertible":
        lv = 0
        while h >= 2 and w >= 2:
            h, w = (h + 1) // 2, (w + 1) // 2
            lv += 1
        return lv
    if criterion == "informative":
        f = FILTER_SUPPORT[family]
        if f <= 1:
            raise ValueError(family)
        return max(0, min(int(math.floor(math.log2(max(n, 1) / (f - 1))))
                          for n in (h, w)))
    raise ValueError(f"unknown criterion {criterion!r}; expected 'invertible' or "
                     f"'informative'")


def wavedec2(x: torch.Tensor, family: str = "haar", levels: int = 1,
             normalize: Optional[bool] = None) -> Subbands:
    """Multi-level separable 2-D analysis on the last two dims.

    One level gives LL/LH/HL/HH at half resolution per axis (ceil for odd); recurse on LL.
    Leading dims are batch and are untouched."""
    _check_family(family)
    if x.dim() < 2:
        raise ValueError(f"need at least 2 dims, got {tuple(x.shape)}")
    h, w = int(x.size(-2)), int(x.size(-1))
    if levels < 1:
        raise ValueError(f"levels must be >= 1, got {levels}")
    lim = max_levels(h, w, family, "invertible")
    if levels > lim:
        raise ValueError(
            f"levels={levels} exceeds the structural limit {lim} for a {h}x{w} array: an "
            f"axis would drop below 2 samples. max_levels({h}, {w}) == {lim}.")
    norm = _resolve_normalize(x, normalize)
    cur = x
    details = []
    for _ in range(levels):
        ll, lh, hl, hh = dwt2(cur, family, norm)
        details.append((lh, hl, hh))
        cur = ll
    details.reverse()  # coarse -> fine
    return Subbands(family=family, levels=levels, shape=(h, w), approx=cur,
                    details=tuple(details), normalized=norm)


def waverec2(bands: Subbands) -> torch.Tensor:
    """Inverse of `wavedec2`.  Exact for haar/cdf53 on integer input."""
    cur = bands.approx
    shapes = _level_shapes(bands.shape[0], bands.shape[1], bands.levels)
    for i, (lh, hl, hh) in enumerate(bands.details):   # coarse -> fine, as `details` is
        target = shapes[bands.levels - 1 - i]
        cur = idwt2(cur, lh, hl, hh, bands.family, bands.normalized, target)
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


def from_mallat(a: torch.Tensor, family: str = "haar", levels: int = 1,
                normalize: Optional[bool] = None,
                shape: Optional[Tuple[int, int]] = None) -> Subbands:
    """Inverse of `to_mallat`.  `a` is [.., H, W] packed; returns the Subbands view."""
    _check_family(family)
    h, w = (int(a.size(-2)), int(a.size(-1))) if shape is None else shape
    norm = _resolve_normalize(a, normalize)
    sl = band_slices(h, w, levels)
    details = []
    for i in range(levels):
        details.append(tuple(a[..., sl[(nm, i)][0], sl[(nm, i)][1]]
                             for nm in ("lh", "hl", "hh")))
    ar, ac = sl["approx"]
    return Subbands(family=family, levels=levels, shape=(h, w), approx=a[..., ar, ac],
                    details=tuple(details), normalized=norm)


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
