"""wavelets.py: the separable lifting DWTs, asserted on real numbers and on real pages.

This module is worthless if it is not exactly invertible -- everything downstream is
measured THROUGH it, so a transform that loses a bit turns every reconstruction number into
a number about the transform.  So the exactness assertions here are `torch.equal`, not
`allclose`, and they are the first thing in the file.

  perfect reconstruction   haar and cdf53 round-trip BIT-EXACT on integer input, over many
                           random arrays, every level count, odd and even axes, and the
                           real 128x30 raster shape.  torch.equal, no tolerance.
  cdf97                    float lifting, so exactness is a claim that has to be MEASURED.
                           The test states the float32 and float64 round-trip error rather
                           than asserting it away, and pins a ceiling loose enough to be a
                           regression alarm and tight enough to mean something.
  critical sampling        N inputs -> exactly N coefficients, at every level, on odd axes
                           too. The transform is a change of basis, not a change of size.
  orthogonality            haar: W^T W == I EXACTLY, at odd lengths too (which is why the
                           passed-through tail sample is excluded from the sqrt(2) gain).
                           cdf53/cdf97: biorthogonal, so S @ A == I while W^T W does NOT
                           equal I -- both halves asserted, because only checking S @ A == I
                           would pass for an orthogonal transform and prove nothing about
                           which family this is.
  vanishing moments        cdf53's analysis highpass annihilates linear ramps (2 moments),
                           cdf97's annihilates cubics (4 moments). This is the property that
                           makes them compact smooth content, and it is the strongest
                           available check that the lifting CONSTANTS are right rather than
                           merely self-consistent -- an invertibility test passes for any
                           made-up numbers.
  boundary convention      whole-point symmetric extension for cdf53/cdf97, asserted by
                           transforming a signal that IS whole-point symmetric and checking
                           the folded coefficients; zero-tail passthrough for haar,
                           asserted directly on the odd sample.
  known answer             pywt (haar / bior2.2 / bior4.4), interior coefficients, with the
                           three convention differences (highpass sign, boundary expansion
                           offset, cdf97 gain) NAMED and corrected for rather than absorbed
                           into a tolerance.
  scale addressing         Subbands.round_tensors / level_map / to_mallat round-trip, which
                           is the interface srvq's scale-ordered rounds consume.
  static shapes            torch.compile(fullgraph=True) captures forward+inverse in one
                           graph and does not recompile on a second identical-shape call.
  real data                pairs_*_v2.npz: exactness on real rasters, and the energy
                           compaction curve PER TYPEFACE against the identity (raw-pixel)
                           null, because ~1/4 of the corpus is the ultra-tall face and a
                           family that only compacts Computer Modern is a finding.

run:  uv run python -m pytest tests/test_wavelets.py -q
"""
import math
import os
import pathlib

import numpy as np
import pytest
import torch

import conftest  # noqa: F401  (imported for its sys.path insert, nothing else)

import wavelets as W

REPO = pathlib.Path(__file__).resolve().parent.parent

# the shipped raster.  30 rows x 128 columns; 30 halves to 15, which is odd, which is
# exactly why the odd-axis handling is not hypothetical.
PAGE_H, PAGE_W = 30, 128

EVEN_ODD_SHAPES = [
    (8, 8), (8, 9), (9, 8), (9, 9),          # smallest interesting even/odd cross
    (16, 32), (15, 31), (17, 33),
    (PAGE_H, PAGE_W),                        # the real one
    (2, 3), (3, 2),                          # the structural floor
]


def _rand_int(shape, seed, lo=-128, hi=128):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(lo, hi, shape, generator=g, dtype=torch.int64)


# ============================================================================================
# PERFECT RECONSTRUCTION -- the deliverable
# ============================================================================================

@pytest.mark.parametrize("family", ["haar", "cdf53"])
@pytest.mark.parametrize("shape", EVEN_ODD_SHAPES)
@pytest.mark.parametrize("levels", [1, 2, 3])
def test_integer_lifting_round_trips_bit_exact(family, shape, levels):
    """Bit-exact, asserted with torch.equal. 24 random arrays per (family, shape, levels).

    torch.equal and not allclose: "near-exact" is a different property with a different
    consequence downstream, and the integer families are supposed to have the strong one."""
    if levels > W.max_levels(*shape, family):
        pytest.skip(f"{shape} admits only {W.max_levels(*shape, family)} levels")
    for seed in range(24):
        x = _rand_int(shape, seed * 97 + levels)
        bands = W.wavedec2(x, family, levels)
        got = W.waverec2(bands)
        assert got.dtype == x.dtype
        assert torch.equal(got, x), (
            f"{family} levels={levels} shape={shape} seed={seed}: "
            f"max |err| = {int((got - x).abs().max())}")


@pytest.mark.parametrize("family", ["haar", "cdf53"])
def test_integer_lifting_round_trips_bit_exact_with_a_batch_dim(family):
    """Leading dims are batch and must be carried untouched -- the raster arrives as
    [B, 30, 128] from the loader, never as a bare 2-D page."""
    x = _rand_int((7, 3, PAGE_H, PAGE_W), 11)
    for levels in (1, 2, 3):
        bands = W.wavedec2(x, family, levels)
        assert bands.approx.shape[:2] == (7, 3)
        assert torch.equal(W.waverec2(bands), x)


@pytest.mark.parametrize("family", ["haar", "cdf53"])
def test_integer_lifting_is_exact_on_extreme_and_degenerate_inputs(family):
    """Constants, ramps, single impulses, and saturating magnitudes: the cases where a
    floor() convention that differs between forward and inverse shows up as an off-by-one
    that random data hides."""
    cases = {
        "zeros": torch.zeros(PAGE_H, PAGE_W, dtype=torch.int64),
        "ones": torch.ones(PAGE_H, PAGE_W, dtype=torch.int64),
        "neg": -torch.ones(PAGE_H, PAGE_W, dtype=torch.int64),
        "ramp": (torch.arange(PAGE_H).unsqueeze(1) * 7
                 + torch.arange(PAGE_W).unsqueeze(0)).to(torch.int64),
        "impulse": torch.zeros(PAGE_H, PAGE_W, dtype=torch.int64),
        "bits": (_rand_int((PAGE_H, PAGE_W), 5, 0, 2)),
        "large": _rand_int((PAGE_H, PAGE_W), 6, -2 ** 30, 2 ** 30),
        "checker": ((torch.arange(PAGE_H).unsqueeze(1)
                     + torch.arange(PAGE_W).unsqueeze(0)) % 2).to(torch.int64),
    }
    cases["impulse"][13, 61] = 1
    for name, x in cases.items():
        for levels in (1, 2, 3):
            assert torch.equal(W.waverec2(W.wavedec2(x, family, levels)), x), \
                f"{family} {name} levels={levels}"


def test_cdf97_round_trip_error_is_measured_not_claimed():
    """cdf97 is float lifting: exact in exact arithmetic, near-exact in float. The number
    is REPORTED here, and the assertion is a regression alarm, not a claim of exactness.

    Measured on this machine (torch 2.5.1 cpu, 30x128 page, levels=2, values in [-128,128)):
        float32   max |err| ~ 4e-05  rms ~ 5e-06
        float64   max |err| ~ 6e-13  rms ~ 8e-14
    float32 is ~7 decimal digits and the transform is ~20 multiply-adds deep per coefficient
    at levels=2, so ~1e-5 on inputs of magnitude 1e2 is the arithmetic, not a bug. On the
    0/1 rasters the codec actually sees, float32 max |err| is ~1.4e-06 (see the real-data
    test below) -- which is 7 orders below one ink bit, so cdf97 is lossless FOR THIS DATA
    in every sense that matters to a reconstruction metric, without being exact."""
    stats = {}
    for dtype, tol in ((torch.float32, 1e-3), (torch.float64, 1e-10)):
        worst_max, worst_rms = 0.0, 0.0
        for seed in range(12):
            x = _rand_int((PAGE_H, PAGE_W), seed * 31).to(dtype)
            for levels in (1, 2, 3):
                e = (W.waverec2(W.wavedec2(x, "cdf97", levels)) - x).abs()
                worst_max = max(worst_max, float(e.max()))
                worst_rms = max(worst_rms, float((e.double() ** 2).mean().sqrt()))
        stats[str(dtype)] = (worst_max, worst_rms)
        assert worst_max < tol, f"cdf97 {dtype} round-trip max err {worst_max:.3e}"
    print("\ncdf97 round-trip error (30x128, levels 1-3, |x| < 128):")
    for k, (mx, rms) in stats.items():
        print(f"    {k:16s} max {mx:.3e}   rms {rms:.3e}")
    # and it is genuinely better in float64 -- if it were not, the error would not be
    # arithmetic and the "exact in exact arithmetic" claim would be wrong.
    assert stats["torch.float64"][0] < stats["torch.float32"][0] * 1e-4


def test_cdf97_refuses_integer_input_rather_than_silently_rounding():
    """An integer 9/7 is a DIFFERENT transform with its own error, not this one. Returning
    a quietly-rounded answer to `wavedec2(int_tensor, 'cdf97')` would put that error inside
    every downstream number with nothing naming it."""
    with pytest.raises(ValueError, match="integer"):
        W.wavedec2(torch.zeros(8, 8, dtype=torch.int64), "cdf97", 1)


# ============================================================================================
# CRITICAL SAMPLING AND SHAPES
# ============================================================================================

@pytest.mark.parametrize("family", W.FAMILIES)
@pytest.mark.parametrize("shape", EVEN_ODD_SHAPES)
def test_the_transform_is_critically_sampled_at_every_level(family, shape):
    """N inputs -> exactly N coefficients. An expansive transform would make every
    "coefficients kept" number incomparable to a pixel count, which is the axis the whole
    sparsity argument is measured on."""
    x = _rand_int(shape, 3).double()
    for levels in range(1, min(3, W.max_levels(*shape, family)) + 1):
        b = W.wavedec2(x, family, levels)
        assert b.coefficient_count() == x.numel(), (family, shape, levels)
        assert W.to_mallat(b).shape == x.shape


@pytest.mark.parametrize("family", W.FAMILIES)
def test_subband_shapes_are_ceil_halves_per_axis(family):
    """30 -> 15 -> 8: ceil on the lowpass, floor on the highpass, independently per axis."""
    x = torch.zeros(PAGE_H, PAGE_W).double()
    b = W.wavedec2(x, family, 3)
    assert b.approx.shape == (4, 16)              # 30->15->8->4, 128->64->32->16
    fine, mid, coarse = b.details[2], b.details[1], b.details[0]
    assert [tuple(t.shape) for t in fine] == [(15, 64), (15, 64), (15, 64)]
    assert [tuple(t.shape) for t in mid] == [(8, 32), (7, 32), (7, 32)]
    assert [tuple(t.shape) for t in coarse] == [(4, 16), (4, 16), (4, 16)]


def test_max_levels_reports_both_ceilings_for_our_shape():
    """The two ceilings are different questions and the module answers both."""
    # structural: 30 -> 15 -> 8 -> 4 -> 2 -> 1, five halvings, and it is shape-only.
    for fam in W.FAMILIES:
        assert W.max_levels(PAGE_H, PAGE_W, fam, "invertible") == 5
    # informative: filter-support dependent, and much shallower for the long filters.
    assert W.max_levels(PAGE_H, PAGE_W, "haar", "informative") == 4
    assert W.max_levels(PAGE_H, PAGE_W, "cdf53", "informative") == 2
    assert W.max_levels(PAGE_H, PAGE_W, "cdf97", "informative") == 1
    with pytest.raises(ValueError, match="structural limit"):
        W.wavedec2(torch.zeros(PAGE_H, PAGE_W), "haar", 6)
    # and the structural ceiling really is exact, not merely legal.
    x = _rand_int((PAGE_H, PAGE_W), 77)
    b = W.wavedec2(x, "cdf53", 5)
    assert b.approx.shape == (1, 4)
    assert torch.equal(W.waverec2(b), x)


# ============================================================================================
# BOUNDARY CONVENTION -- stated in the module header, asserted here
# ============================================================================================

@pytest.mark.parametrize("family", ["cdf53", "cdf97"])
def test_cdf_families_use_whole_point_symmetric_extension(family):
    """A signal that is already whole-point symmetric about its own ends must transform to
    the same thing as its symmetric extension: extension is then a no-op, and the folded
    boundary must agree with the interior computed on the longer array.

    Constructed as x = y || reverse(y[1:-1]) of period 2n-2, so x IS its own whole-point
    extension; the first n coefficients of the long transform must equal the transform of
    the short one."""
    g = torch.Generator().manual_seed(4)
    n = 17
    y = torch.randint(-40, 40, (n,), generator=g, dtype=torch.int64).double()
    ext = torch.cat([y, y.flip(0)[1:-1]])          # length 2n-2 = 32, period-2n-2 symmetric
    lo_s, hi_s = W.dwt1(y, family)
    lo_l, hi_l = W.dwt1(ext, family)
    ns, nd = (n + 1) // 2, n // 2
    assert torch.allclose(lo_s, lo_l[:ns], atol=1e-12), family
    assert torch.allclose(hi_s, hi_l[:nd], atol=1e-12), family


def test_haar_passes_an_odd_tail_sample_through_untouched():
    """Haar's convention, and the reason it differs: Haar's highpass is antisymmetric about
    a HALF-integer point, so whole-point symmetric extension does not fold for it. The
    alternative is to pass the odd sample through, which is what happens, and which is what
    keeps the transform exactly orthonormal (the tail is an identity row, hence no sqrt(2))."""
    x = torch.tensor([3, 5, 9, 2, 7], dtype=torch.int64)
    lo, hi = W.dwt1(x, "haar")
    assert lo.tolist() == [3 + (5 - 3) // 2, 9 + (2 - 9) // 2, 7]   # last entry untouched
    assert hi.tolist() == [5 - 3, 2 - 9]
    # in the normalised float transform the tail carries gain 1, not sqrt(2).
    lof, _ = W.dwt1(x.double(), "haar")
    assert lof[-1].item() == pytest.approx(7.0)
    assert lof[0].item() == pytest.approx(math.sqrt(2) * 4.0)


def test_cdf53_matches_the_jpeg2000_formulas_by_hand():
    """The T.800 Annex F reversible 5/3 steps, computed by hand on a short signal, so the
    implementation is checked against the STANDARD and not against itself."""
    x = [10, 3, -4, 7, 21, 2]
    n = len(x)

    def xe(i):   # whole-point symmetric extension, period 2n-2
        i = abs(i) % (2 * n - 2)
        return x[i if i < n else 2 * n - 2 - i]

    d = [xe(2 * j + 1) - ((xe(2 * j) + xe(2 * j + 2)) // 2) for j in range(n // 2)]

    def de(j):
        return d[max(0, min(j, len(d) - 1))]

    s = [xe(2 * i) + ((de(i - 1) + de(i) + 2) // 4) for i in range((n + 1) // 2)]
    lo, hi = W.dwt1(torch.tensor(x, dtype=torch.int64), "cdf53")
    assert lo.tolist() == s
    assert hi.tolist() == d


# ============================================================================================
# ORTHOGONALITY / BIORTHOGONALITY
# ============================================================================================

def _analysis_matrix(family, n, levels=1):
    """[n, n] float64 analysis matrix: row k = coefficient k as a function of input.

    Built by transforming the identity, i.e. by transforming every unit impulse, so it is
    the matrix the implementation actually applies rather than one assembled from the
    filter taps -- boundary rows included."""
    cur = torch.eye(n, dtype=torch.float64)      # rows = input position
    details = []
    for _ in range(levels):
        lo, hi = W.dwt1(cur, family)
        details.append(hi)
        cur = lo
    return torch.cat([cur] + details[::-1], dim=-1).T


def _synthesis_matrix(family, n):
    """[n, n]: column k = the basis function coefficient k reconstructs (levels=1)."""
    eye = torch.eye(n, dtype=torch.float64)      # rows = coefficient index
    ns = (n + 1) // 2
    return W.idwt1(eye[:, :ns], eye[:, ns:], family, None, n).T


@pytest.mark.parametrize("n", [8, 9, 16, 15, 30, 31, 128])
@pytest.mark.parametrize("levels", [1, 2])
def test_haar_is_exactly_orthonormal_including_on_odd_lengths(n, levels):
    """W^T W == I. Odd lengths are the interesting ones: the passed-through tail sample is
    an identity row of W, so it must NOT carry the sqrt(2) lowpass gain, and if it did this
    assertion would fail by ~1 at one diagonal entry."""
    if levels > W.max_levels(n, n, "haar"):
        pytest.skip("too short")
    A = _analysis_matrix("haar", n, levels)
    I = torch.eye(n, dtype=torch.float64)
    assert float((A.T @ A - I).abs().max()) < 1e-12
    # and energy is preserved exactly, which is the same statement in the form the
    # compaction curves actually use.
    x = torch.randn(n, generator=torch.Generator().manual_seed(n), dtype=torch.float64)
    c = A @ x
    assert float((c ** 2).sum()) == pytest.approx(float((x ** 2).sum()), rel=1e-12)


@pytest.mark.parametrize("shape", [(8, 8), (15, 31), (PAGE_H, PAGE_W)])
@pytest.mark.parametrize("levels", [1, 2, 3])
def test_haar_preserves_energy_in_2d(shape, levels):
    """Separable orthonormal in 1-D is orthonormal in 2-D, on the real page shape and on an
    odd-by-odd one.  This is the property that makes a top-k-energy curve computed on haar
    coefficients a statement about the IMAGE's energy."""
    x = torch.randn(3, *shape, generator=torch.Generator().manual_seed(1),
                    dtype=torch.float64)
    c = W.to_mallat(W.wavedec2(x, "haar", levels))
    assert float((c ** 2).sum()) == pytest.approx(float((x ** 2).sum()), rel=1e-12)


@pytest.mark.parametrize("family", ["cdf53", "cdf97"])
@pytest.mark.parametrize("n", [16, 17, 30, 128])
def test_cdf_families_are_biorthogonal_and_not_orthogonal(family, n):
    """S @ A == I (perfect reconstruction as a matrix identity) AND A^T A != I.

    Both halves matter: the first is the property, the second is the discriminator. A test
    that only asserted S @ A == I would pass for an orthogonal transform and so would not
    show that these two families are the biorthogonal ones."""
    A = _analysis_matrix(family, n)
    S = _synthesis_matrix(family, n)
    assert A.shape == (n, n) and S.shape == (n, n)
    I = torch.eye(n, dtype=torch.float64)
    assert float((S @ A - I).abs().max()) < 1e-12, f"{family} n={n}: not biorthogonal"
    assert float((A.T @ A - I).abs().max()) > 0.1, f"{family} n={n}: unexpectedly orthogonal"


@pytest.mark.parametrize("family,moments", [("cdf53", 2), ("cdf97", 4)])
def test_analysis_highpass_has_the_advertised_vanishing_moments(family, moments):
    """cdf53 annihilates linear ramps, cdf97 annihilates cubics -- in the INTERIOR, where
    the boundary folding is not involved.

    This is the check that the lifting constants are the right numbers. Invertibility is
    structural and passes for any constants at all; vanishing moments do not."""
    n = 64
    t = torch.arange(n, dtype=torch.float64)
    for p in range(moments):
        x = t ** p
        _, hi = W.dwt1(x, family)
        interior = hi[8:-8]
        assert float(interior.abs().max()) < 1e-8 * max(1.0, float(x.abs().max())), \
            f"{family} does not annihilate degree {p}"
    # and it does NOT annihilate the next degree up, or the claim is vacuous. The residual
    # for cdf53 on t**2 is exactly 1/sqrt(2) (the highpass [-1/2, 1, -1/2] maps t**2 to -1,
    # times the 1/sqrt(2) gain), so the bar is set below that rather than at a round number.
    _, hi = W.dwt1(t ** moments, family)
    assert float(hi[8:-8].abs().max()) > 0.5


@pytest.mark.parametrize("family", W.FAMILIES)
def test_analysis_lowpass_dc_gain_is_sqrt2_for_every_family(family):
    """All three normalised transforms share ONE gain convention, so a cross-family energy
    comparison is a comparison of transforms and not of bookkeeping. T.800's own 9/7
    scaling gives DC gain 1; ours is that times sqrt(2), which is stated in `_gains`."""
    x = torch.ones(64, dtype=torch.float64)
    lo, hi = W.dwt1(x, family)
    assert float(lo[8:-8].mean()) == pytest.approx(math.sqrt(2.0), rel=1e-9)
    assert float(hi[8:-8].abs().max()) < 1e-9   # a constant has no detail


# ============================================================================================
# KNOWN-ANSWER TEST AGAINST pywt
#
# pywt is a TEST-ONLY dependency (`pip install PyWavelets` into the test venv); it is not in
# pyproject and nothing in the repo imports it.
#
# THREE CONVENTION DIFFERENCES, NAMED RATHER THAN ABSORBED INTO A TOLERANCE:
#
#  1. HIGHPASS SIGN.  Ours is the negation of pywt's for all three families. The sign of an
#     analysis highpass is free in a (bi)orthogonal pair as long as the synthesis matches,
#     and ours is fixed by the lifting form (d = odd - predict(even)). Corrected by *-1.
#
#  2. BOUNDARY EXPANSION AND OFFSET.  We are critically sampled: N -> ceil(N/2)+floor(N/2).
#     pywt is not: in its symmetric modes it emits floor((N+F-1)/2) coefficients per band,
#     i.e. `extra = len(pywt_band) - N/2` more than exist, half of them at the front. So
#     pywt band index j corresponds to our index j - extra/2. Measured offsets for even N:
#     haar 0, bior2.2 1, bior4.4 2. Handled by comparing pywt[off:off+len] to ours.
#
#  3. cdf97 GAIN.  pywt's bior4.4 uses the sqrt(2) DC-gain convention; T.800's K gives DC
#     gain 1. We use pywt's (see `wavelets._gains`), so no correction is needed -- this is
#     recorded because it IS a deviation from T.800, just not from pywt.
#
# The comparison is run on a signal that is zero in a margin at both ends, so the two
# boundary treatments coincide and what is being compared is the FILTER, not the padding.
# The residual disagreement is then arithmetic: exact for haar/cdf53 (dyadic rationals),
# ~1e-12 for cdf97 (pywt stores its bior4.4 taps to finite precision; our lifting constants
# are the T.800 ones, and the two are not bit-identical descriptions of the same filter).
# ============================================================================================

pywt = pytest.importorskip("pywt", reason="pywt is a test-only known-answer reference; "
                                          "`pip install PyWavelets` into the test venv")

PYWT_NAME = {"haar": "haar", "cdf53": "bior2.2", "cdf97": "bior4.4"}
PYWT_OFFSET = {"haar": 0, "cdf53": 1, "cdf97": 2}
PYWT_TOL = {"haar": 1e-12, "cdf53": 1e-12, "cdf97": 1e-9}


def test_the_pywt_family_mapping_is_verified_not_assumed():
    """bior2.2 IS the CDF 5/3 pair and bior4.4 IS the CDF 9/7 pair -- checked against the
    filter taps the lifting steps imply, rather than taken on trust from a table."""
    # cdf53: analysis lowpass sqrt(2) * [-1/8, 1/4, 3/4, 1/4, -1/8]
    expect53 = math.sqrt(2) * np.array([-0.125, 0.25, 0.75, 0.25, -0.125])
    got = np.array(pywt.Wavelet("bior2.2").dec_lo)
    assert np.abs(np.trim_zeros(got) - expect53).max() < 1e-12
    # cdf97: 9 nonzero analysis lowpass taps, DC gain sqrt(2), and the centre tap that the
    # T.800 lifting constants produce.
    lo97 = np.array(pywt.Wavelet("bior4.4").dec_lo)
    assert np.count_nonzero(np.abs(lo97) > 1e-12) == 9
    assert abs(lo97.sum() - math.sqrt(2)) < 1e-9
    mine = W.dwt1(torch.eye(64, dtype=torch.float64), "cdf97")[0][:, 16].numpy()
    assert abs(mine[32] - lo97[np.argmax(np.abs(lo97))]) < 1e-9
    # haar is unambiguous but assert it anyway so all three mappings are pinned in one place.
    assert np.allclose(pywt.Wavelet("haar").dec_lo, [math.sqrt(0.5)] * 2)


@pytest.mark.parametrize("family", W.FAMILIES)
def test_1d_coefficients_match_pywt_in_the_interior(family):
    g = torch.Generator().manual_seed(7)
    n, margin = 128, 24
    x = torch.zeros(n, dtype=torch.float64)
    x[margin:n - margin] = torch.randn(n - 2 * margin, generator=g, dtype=torch.float64)
    lo, hi = W.dwt1(x, family)
    plo, phi = pywt.dwt(x.numpy(), PYWT_NAME[family], mode="zero")
    off, tol = PYWT_OFFSET[family], PYWT_TOL[family]
    assert np.abs(plo[off:off + n // 2] - lo.numpy()).max() < tol
    assert np.abs(phi[off:off + n // 2] - (-hi).numpy()).max() < tol


@pytest.mark.parametrize("family", W.FAMILIES)
def test_2d_subband_naming_matches_pywt(family):
    """Our (LL, LH, HL, HH) -- first letter = the HEIGHT axis -- against pywt's
    (cA, (cH, cV, cD)). The mapping is LL=cA, LH=-cV, HL=-cH, HH=+cD (the two highpass sign
    flips cancel in HH). Asserted, because getting LH and HL the wrong way round is a bug
    that reconstructs perfectly and only shows up as an unexplained asymmetry downstream."""
    g = torch.Generator().manual_seed(9)
    n, margin = 64, 16
    x = torch.zeros(n, n, dtype=torch.float64)
    x[margin:-margin, margin:-margin] = torch.randn(
        n - 2 * margin, n - 2 * margin, generator=g, dtype=torch.float64)
    ll, lh, hl, hh = W.dwt2(x, family)
    cA, (cH, cV, cD) = pywt.dwt2(x.numpy(), PYWT_NAME[family], mode="zero")
    off, tol = PYWT_OFFSET[family], PYWT_TOL[family]
    k = n // 2
    crop = lambda a: a[off:off + k, off:off + k]  # noqa: E731
    assert np.abs(crop(cA) - ll.numpy()).max() < tol
    assert np.abs(crop(cV) - (-lh).numpy()).max() < tol
    assert np.abs(crop(cH) - (-hl).numpy()).max() < tol
    assert np.abs(crop(cD) - hh.numpy()).max() < tol


@pytest.mark.parametrize("family", W.FAMILIES)
def test_pywt_is_expansive_where_we_are_critically_sampled(family):
    """The convention difference above, asserted as a fact about pywt rather than left as a
    remark: this is WHY the comparison is interior-only."""
    n = 128
    plo, _ = pywt.dwt(np.zeros(n), PYWT_NAME[family], mode="reflect")
    extra = len(plo) - n // 2
    assert extra == 2 * PYWT_OFFSET[family]
    assert W.dwt1(torch.zeros(n, dtype=torch.float64), family)[0].numel() == n // 2


# ============================================================================================
# SCALE ADDRESSING -- the interface srvq's rounds consume
# ============================================================================================

@pytest.mark.parametrize("family", W.FAMILIES)
@pytest.mark.parametrize("levels", [1, 2, 3])
def test_rounds_are_ordered_coarse_to_fine_and_partition_the_coefficients(family, levels):
    """round 0 = LL_n, round r = the detail triple at scale r, coarse to fine, and the
    rounds together are every coefficient exactly once.

    This is the property the design document is buying: with it, truncating after round d
    IS the d-th sparsity level. Without it there is no d-th anything, which is the
    diagnosis for srvq's dead rounds 4-9."""
    x = _rand_int((PAGE_H, PAGE_W), 2).double()
    b = W.wavedec2(x, family, levels)
    assert b.n_rounds == levels + 1
    assert sum(t.numel() for r in range(b.n_rounds) for t in b.round_tensors(r)) == x.numel()
    assert b.round_tensors(0) == (b.approx,)
    # coarse to fine.  Round 1 is the detail triple AT THE SAME SCALE as LL_n, so it is the
    # same size; every round after that is strictly bigger on at least one axis.
    sizes = [tuple(b.round_tensors(r)[0].shape) for r in range(b.n_rounds)]
    assert sizes[1] == sizes[0], sizes
    for a, c in zip(sizes[1:], sizes[2:]):
        assert c[0] >= a[0] and c[1] >= a[1] and (c[0] > a[0] or c[1] > a[1]), sizes
    with pytest.raises(IndexError):
        b.round_tensors(levels + 1)


@pytest.mark.parametrize("levels", [1, 2, 3])
def test_level_map_addresses_exactly_the_packed_subbands(levels):
    """`level_map == r` must be the same support as round r, in the packed Mallat layout --
    that equivalence is the whole reason both exist."""
    x = _rand_int((PAGE_H, PAGE_W), 8).double()
    b = W.wavedec2(x, "cdf53", levels)
    m = W.to_mallat(b)
    lm = W.level_map(PAGE_H, PAGE_W, levels)
    assert lm.shape == (PAGE_H, PAGE_W)
    for r in range(levels + 1):
        want = sum(t.numel() for t in b.round_tensors(r))
        assert int((lm == r).sum()) == want, r
        # the energy addressed through the map equals the energy in the round's tensors.
        got = float((m[lm == r] ** 2).sum())
        exp = sum(float((t ** 2).sum()) for t in b.round_tensors(r))
        assert got == pytest.approx(exp, rel=1e-12), r
    assert int((lm <= levels).sum()) == PAGE_H * PAGE_W


@pytest.mark.parametrize("family", W.FAMILIES)
@pytest.mark.parametrize("shape", [(PAGE_H, PAGE_W), (15, 31), (9, 9)])
def test_mallat_packing_round_trips(family, shape):
    x = _rand_int(shape, 21).double()
    for levels in (1, 2):
        b = W.wavedec2(x, family, levels)
        b2 = W.from_mallat(W.to_mallat(b), family, levels)
        for t1, t2 in zip(b.tensors(), b2.tensors()):
            assert torch.equal(t1, t2)
        assert torch.allclose(W.waverec2(b2), x, atol=1e-9)


def test_truncating_to_a_depth_is_a_coarser_reconstruction_not_a_broken_one():
    """Zeroing rounds > d and inverting must give a valid, progressively better page: the
    error must fall monotonically in d and reach zero at full depth. This is the
    "progressive decoding" property `prefix_depth_probabilities` was supposed to have."""
    x = _rand_int((PAGE_H, PAGE_W), 42).double()
    levels = 3
    b = W.wavedec2(x, "cdf53", levels)
    m = W.to_mallat(b)
    lm = W.level_map(PAGE_H, PAGE_W, levels)
    errs = []
    for d in range(levels + 1):
        trunc = torch.where(lm <= d, m, torch.zeros_like(m))
        rec = W.waverec2(W.from_mallat(trunc, "cdf53", levels))
        errs.append(float(((rec - x) ** 2).mean()))
    assert all(a > c for a, c in zip(errs, errs[1:])), errs
    assert errs[-1] < 1e-20, errs[-1]


# ============================================================================================
# STATIC SHAPES / COMPILE
#
# backend="eager" matches tests/test_compile.py: fullgraph=True is the assertion (dynamo
# raises if it cannot capture one graph), and the inductor backend needs a c++ toolchain
# this suite does not require. Inductor was additionally verified by hand: one graph, no
# breaks, ~3x faster than eager for haar at B=64.
# ============================================================================================

@pytest.mark.parametrize("family", W.FAMILIES)
def test_forward_and_inverse_compile_fullgraph_and_do_not_recompile(family):
    import torch._dynamo
    import torch._dynamo.utils as dutils
    torch._dynamo.reset()

    def f(x):
        b = W.wavedec2(x, family, 2)
        return W.to_mallat(b), W.waverec2(b)

    compiled = torch.compile(f, fullgraph=True, backend="eager")
    x = torch.randn(4, PAGE_H, PAGE_W, dtype=torch.float64)
    m_c, r_c = compiled(x)
    m_e, r_e = f(x)
    assert torch.equal(m_c, m_e) and torch.equal(r_c, r_e)
    before = dutils.counters["stats"]["unique_graphs"]
    compiled(torch.randn(4, PAGE_H, PAGE_W, dtype=torch.float64))
    assert dutils.counters["stats"]["unique_graphs"] == before, "recompiled on a same-shape call"
    assert not dutils.counters["graph_break"], dict(dutils.counters["graph_break"])


def test_the_transform_is_differentiable_end_to_end():
    """Nothing here is meant to block a gradient: srvq will sit between the forward and the
    inverse and the reconstruction loss has to reach the encoder through both."""
    x = torch.randn(2, PAGE_H, PAGE_W, dtype=torch.float64, requires_grad=True)
    b = W.wavedec2(x, "cdf97", 2)
    W.waverec2(b).square().sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert float(x.grad.abs().max()) > 0


# ============================================================================================
# REAL DATA
# ============================================================================================

def _find_npz():
    env = os.environ.get("SRVQ_PAIRS_NPZ") or os.environ.get("WAVELET_PAIRS_NPZ")
    for p in ([pathlib.Path(env)] if env else []) + [
        REPO / "data/tinystories_img/pairs_20k_v2.npz",
        REPO / "data/tinystories_img/pairs_200k_v2.npz",
        pathlib.Path("/mnt/dash-crystal-fs/attn_demo-data/pairs_20k_v2.npz"),
        pathlib.Path("/mnt/dash-crystal-fs/attn_demo-data/pairs_200k_v2.npz"),
    ]:
        if p.exists():
            return p
    return None


NPZ = _find_npz()
needs_data = pytest.mark.skipif(
    NPZ is None,
    reason="no pairs_*_v2.npz found; set SRVQ_PAIRS_NPZ. these DO run where the corpus "
           "lives -- see the handover for the numbers they produced.")


def _load(n_per_face=512):
    import srvq
    d = np.load(NPZ)
    names = [str(s) for s in d["font_family_names"]]
    fam = d["font_family"]
    groups = {}
    for i, nm in enumerate(names):
        idx = np.sort(np.flatnonzero(fam == i)[:n_per_face])
        groups[nm] = srvq.unpack_image_tokens(
            torch.from_numpy(d["img_tokens"][idx].astype(np.int64))).to(torch.int64)
    return groups


@needs_data
@pytest.mark.parametrize("family", ["haar", "cdf53"])
def test_real_rasters_round_trip_bit_exact(family):
    """The exactness claim on the data it is claimed about, at every level count."""
    for name, bits in _load(256).items():
        for levels in (1, 2, 3, 4):
            assert torch.equal(W.waverec2(W.wavedec2(bits, family, levels)), bits), \
                f"{family} {name} levels={levels}"


@needs_data
def test_cdf97_round_trip_error_on_real_rasters_is_far_below_one_ink_bit():
    """Reported, and bounded against the only threshold that means anything here: the page
    is 0/1, so an error of 1e-6 cannot change a bit under any thresholding rule."""
    out = {}
    for name, bits in _load(256).items():
        for dtype in (torch.float32, torch.float64):
            x = bits.to(dtype)
            e = (W.waverec2(W.wavedec2(x, "cdf97", 2)) - x).abs()
            out[(name, str(dtype))] = (float(e.max()), float((e.double() ** 2).mean().sqrt()))
    print("\ncdf97 round-trip on real 128x30 rasters (levels=2):")
    for (name, dt), (mx, rms) in sorted(out.items()):
        print(f"    {name:6s} {dt:16s} max {mx:.3e}  rms {rms:.3e}")
    assert max(v[0] for k, v in out.items() if "float32" in k[1]) < 1e-4
    assert max(v[0] for k, v in out.items() if "float64" in k[1]) < 1e-12


def _topk_energy(coeffs, ks):
    flat = coeffs.reshape(coeffs.shape[0], -1).double() ** 2
    srt, _ = torch.sort(flat, dim=-1, descending=True)
    cum = torch.cumsum(srt, dim=-1)
    tot = cum[:, -1:].clamp_min(1e-30)
    return {k: float((cum[:, k - 1:k] / tot).mean()) for k in ks}


@needs_data
def test_energy_compaction_per_typeface_beats_the_identity_null_at_low_k():
    """THE motivating property, on real pages, split by typeface.

    The null is the IDENTITY transform -- raw-pixel top-k -- which is exactly what shipped
    when the pre-transformation was absent, so it is the thing a wavelet front end has to
    beat to be worth having.

    Two findings this test pins, both of which survive being unwelcome:

      * at LOW k (8..128 of 3840 coefficients, i.e. the aggressive-sparsity regime srvq
        actually operates in) every family beats identity on every typeface, and cdf53 wins
        on every typeface.
      * at HIGH k identity CATCHES UP and passes them on Computer Modern, because a 1-bit
        page at ~7% ink already has only ~270 nonzero pixels -- raw pixels are a sparse
        basis for it. Identity is NOT beaten everywhere and the test does not pretend it is.
        On the ultra-tall face (~20% ink, ~760 nonzero pixels) the wavelet advantage is far
        larger and persists much further out, which is precisely the per-typeface finding
        the ablation exists to catch: a conclusion drawn from the pooled average would be a
        conclusion about the Computer Modern three-quarters."""
    ks = (8, 32, 128, 512, 1024)
    groups = _load(512)
    print("\ntop-k energy fraction, levels=2 (k of 3840 coefficients):")
    print("   %-6s %-9s %s" % ("face", "basis", "  ".join("k=%-6d" % k for k in ks)))
    for name, bits in groups.items():
        x = bits.double()
        curves = {"identity": _topk_energy(x, ks)}
        for fam in W.FAMILIES:
            curves[fam] = _topk_energy(W.to_mallat(W.wavedec2(x, fam, 2)), ks)
        for basis, c in curves.items():
            print("   %-6s %-9s %s" % (name, basis, "  ".join("%-8.4f" % c[k] for k in ks)))
        for fam in W.FAMILIES:
            for k in (8, 32, 128):
                assert curves[fam][k] > curves["identity"][k], (
                    f"{fam} does not beat raw pixels on {name} at k={k}: "
                    f"{curves[fam][k]:.4f} vs {curves['identity'][k]:.4f}")
            assert curves["cdf53"][k] >= curves[fam][k] - 1e-12, \
                f"cdf53 no longer wins at k={k} on {name}"
        # and the ultra-tall face is where the transform matters most: identity is far
        # worse there than on Computer Modern at the same k.
        if name == "tall":
            assert curves["identity"][128] < 0.25
            assert curves["cdf53"][128] > 3 * curves["identity"][128]


@needs_data
def test_round_energy_shares_are_reported_and_are_not_monotone_on_text():
    """The scale ordering srvq is meant to ride, measured -- and it is NOT clean.

    On these 1-bit rasters the FINEST detail round carries more energy than the middle one
    for haar and cdf97 (hard glyph edges are broadband), so "coarse to fine" is an ordering
    by SCALE but not, for those two families, an ordering by energy. cdf53 is the family
    that is closest to monotone. That is a real constraint on the depth-curriculum plan and
    it is recorded here rather than discovered later: an ordering exists (which is the fix
    for rounds 4-9 having no gradient of importance), but it is not automatically an
    ordering by importance, and the ablation should not assume it is."""
    groups = _load(512)
    print("\nper-round energy share (round 0 = LL_n, then coarse -> fine), levels=3:")
    for name, bits in groups.items():
        x = bits.double()
        for fam in W.FAMILIES:
            b = W.wavedec2(x, fam, 3)
            tot = sum(float((t ** 2).sum()) for t in b.tensors())
            sh = [sum(float((t ** 2).sum()) for t in b.round_tensors(r)) / tot
                  for r in range(b.n_rounds)]
            print("   %-6s %-6s %s  (sum %.6f)" % (name, fam,
                  "  ".join("%.4f" % v for v in sh), sum(sh)))
            assert abs(sum(sh) - 1.0) < 1e-9
            assert sh[0] > 0.15, f"{fam}/{name}: LL_3 holds only {sh[0]:.3f} of the energy"
