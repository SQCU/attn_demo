#!/usr/bin/env python
# pedalpumper.py -- quality buckets and a band-pass pedal over an existing CodeField.
#
# EXTENDS highdim, DOES NOT REPLACE IT. Every function here takes a CodeField and returns a
# CodeField. The octree, the Morton ordinals, the block transform and the geometry are all
# untouched; what changes is WHICH COEFFICIENTS SURVIVE. That is the whole point of the
# exercise: one object, one camera, one projection, and the size of the representation as a
# free variable.
#
# ============================================================================================
# THE THREE LEVELS OF DESCRIPTION
# ============================================================================================
#
#   1. the DEFINITION      dragonsdf: an SDF. exact, closed form, no samples, no resolution.
#   2. the REPRESENTATION  highdim: an octree of local DCT blocks. finite, sparse, lossy by
#                          a chosen amount. this is what you would hand a draw call.
#   3. the PROJECTION      the 2-D view. fixed camera, fixed geometry.
#
# (2) can vary by an order of magnitude in size while (1) and (3) are held identical.
#
# ============================================================================================
# TWO KNOBS
# ============================================================================================
#
# THE BUCKET is a JPEG-analogous quantization: a step size that GROWS WITH FREQUENCY, scaled
# by a quality number, applied to each block's coefficients. Coefficients that round to zero
# are gone, so the bucket sets HOW MANY survive. The analogy to JPEG is by construction (a
# frequency-weighted quantizer with the same quality->scale rule) and by MEASURED distortion;
# it is not a shared quantization table, because a 3-D block has no standard one and
# inventing a "standard" table would be a claim nobody could check.
#
# THE PEDAL is a band-pass over the same coefficients: keep only those whose radial frequency
# falls inside a window, and sweep that window from the low end to the high end. It sets
# WHICH survive. Sweeping it is a wah pedal across the spectrum of the object: the coarse
# shells first, then their boundaries, then the fractal crinkle on those boundaries -- the
# same volume, decomposed by scale, in the same projection.
#
# DISTORTION IS MEASURED AGAINST THE SDF, NOT AGAINST A GRID. `psnr_against_definition`
# evaluates the closed-form field at random points and compares the octree's answer there.
# There is no reference raster, because a reference raster would be exactly the dense
# materialisation this whole line of work exists to avoid.

import math

import torch

import highdim


# JPEG's own quality->scale rule, which is the part of JPEG that is actually a specification
# rather than a table: above 50 the scale falls linearly to zero, below it rises as 50/q.
BUCKETS = (99, 90, 80)


def quality_scale(quality):
    q = float(max(1.0, min(100.0, quality)))
    return (100.0 - q) / 50.0 if q >= 50.0 else 50.0 / q


def frequency_index(block_shape, dtype=torch.float32):
    """[*block] radial frequency of each DCT coefficient, normalised to [0, 1].

    Index (i, j, k) in a separable DCT is the i-th basis along axis 0 and so on, so the
    radial index sqrt(i^2 + j^2 + k^2) is the natural isotropic frequency of that
    coefficient. Normalised by the corner so the DC term is 0 and the highest coefficient
    is 1, whatever the block's shape."""
    axes = [torch.arange(b, dtype=dtype) for b in block_shape]
    mesh = torch.meshgrid(*axes, indexing="ij")
    r = torch.zeros(block_shape, dtype=dtype)
    for m in mesh:
        r = r + m * m
    corner = math.sqrt(sum((b - 1) ** 2 for b in block_shape)) or 1.0
    return r.sqrt() / corner


def quant_table(block_shape, base, slope, dtype=torch.float32):
    """a frequency-weighted step size, in the spirit of a JPEG luminance table: cheap to
    represent the low frequencies precisely, expensive to represent the high ones."""
    return base * (1.0 + slope * frequency_index(block_shape, dtype))


def bucket(field, quality, base_frac=2.0, slope=26.0):
    """-> a new CodeField quantized at `quality`. Blocks emptied by it are dropped.

    The dropped blocks are the reason this is a structural operation and not a filter: a
    block whose every coefficient rounds to zero leaves the octree entirely, so a coarser
    bucket is a SMALLER TREE, not the same tree holding smaller numbers.

    THE STEP IS CALIBRATED TO THE FIELD, not written down as an absolute. A first cut used a
    fixed base of 0.01 and produced three byte-identical "buckets": the step was orders of
    magnitude below the coefficients it was supposed to be quantizing, so q99, q90 and q80
    all kept 138,339 coefficients and differed in the fourth decimal of PSNR. A quantizer
    stated in absolute units is a quantizer that only works for one signal's amplitude, so
    the base is a fraction of this field's own coefficient RMS."""
    live = field.blocks[field.blocks != 0]
    rms = float(live.pow(2).mean().sqrt()) if live.numel() else 1.0
    step = quant_table(field.block, base_frac * rms * quality_scale(quality), slope,
                       field.blocks.dtype)
    q = torch.round(field.blocks / step) * step
    live = q.reshape(q.shape[0], -1).abs().sum(dim=1) > 0
    return highdim.CodeField(field.k, field.grid, field.block,
                             field.ordinals[live].contiguous(), q[live].contiguous(),
                             field.total_blocks, field.energy_kept)


def band_gain(block_shape, lo, hi, soft=0.06, dtype=torch.float32):
    """[*block] wet/dry gain in [0,1]: 1 inside the band, 0 outside, raised-cosine shoulders.

    THIS IS THE WAH, NOT THE DISTORTION. It selects WHICH coefficients the pedal acts on;
    it does not itself remove anything. Soft-edged because a brick-wall spectral gate rings,
    for the same reason an audio band-pass is not one."""
    w = frequency_index(block_shape, dtype)

    def ramp(x):
        return 0.5 - 0.5 * torch.cos(math.pi * x.clamp(0.0, 1.0))

    if (lo, hi) == HOLD_BAND:
        return torch.ones(block_shape, dtype=dtype)
    return ramp((w - lo) / max(soft, 1e-6)) * ramp((hi - w) / max(soft, 1e-6))


def bandpass(field, lo, hi, soft=0.06):
    """the SELECTOR used as a filter: keep only the band. Kept because the quality-bracket
    measurement uses it, but it is not the distortion -- see `stomp`."""
    q = field.blocks * band_gain(field.block, lo, hi, soft, field.blocks.dtype)
    live = q.reshape(q.shape[0], -1).abs().sum(dim=1) > 1e-12
    return highdim.CodeField(field.k, field.grid, field.block,
                             field.ordinals[live].contiguous(), q[live].contiguous(),
                             field.total_blocks, field.energy_kept)


# ============================================================================================
# THE PEDALS
# ============================================================================================
#
# A DISTORTION PEDAL DOES NOT REMOVE INFORMATION, IT DEFORMS IT. A first cut of this file
# made the "pedal" a band-pass MASK, which is a quality reduction wearing a guitar pedal's
# name: it threw coefficients away and the coefficient count fell with the knob. That is the
# bucket's job, not the pedal's.
#
# What these do instead is take the coefficients that survive quantization and put them
# through a nonlinearity, so the COUNT IS UNCHANGED and the error against a correct lossy
# reconstruction goes up. That is the interesting regime: the representation is the same
# size, addresses the same octree, renders through the same draw call, and is wrong on
# purpose in a structured way.
#
#   overdrive   soft clip. a tube stage: large coefficients compress, small ones pass, and
#               the transfer curve's odd harmonics appear as new structure at other scales.
#   fuzz        hard clip. the same idea past the point of politeness.
#   ringmod     multiply by a carrier indexed by FREQUENCY, so it beats against the block's
#               own spectrum and moves energy to sum and difference bands.
#   echo        a DELAY ALONG THE MORTON ORDINAL. Because Z-order is spatially local, a
#               block mixed with the block `delay` earlier in the ordinal is mixed with a
#               spatial neighbour -- so the object smears along the space-filling curve.
#               This one only exists because the store is Morton-indexed.


def _rms(x):
    live = x[x != 0]
    return float(live.pow(2).mean().sqrt()) if live.numel() else 1.0


def overdrive(c, amount, scale):
    # gain is LOGARITHMIC in the knob, because tanh saturates fast: with a linear
    # 1 + 60*amount the whole usable range sat below amount=0.25 and the knob read the same
    # at 0.25 as at 0.95. A drive control that is already fully on at a quarter turn is a
    # switch, not a control.
    g = 10.0 ** (1.7 * amount)
    return torch.tanh(g * c / scale) * scale / math.tanh(g)


def fuzz(c, amount, scale):
    lim = scale * (1.05 - amount)
    return c.clamp(-lim, lim) / max(1.05 - amount, 1e-3)


def ringmod(c, amount, scale, w, carrier=7.0):
    return c * (1.0 - amount + amount * torch.cos(2.0 * math.pi * carrier * w))


PEDALS = ("overdrive", "fuzz", "ringmod")


def stomp(field, kind, amount, lo, hi, soft=0.06, carrier=7.0):
    """-> a CodeField whose IN-BAND coefficients have been put through `kind`.

    Wet/dry by the band gain, so out-of-band coefficients pass through untouched and the
    support is preserved: this adds error, it does not add sparsity."""
    if amount <= 0.0:
        return field
    g = band_gain(field.block, lo, hi, soft, field.blocks.dtype)
    scale = _rms(field.blocks)
    c = field.blocks
    if kind == "overdrive":
        wet = overdrive(c, amount, scale)
    elif kind == "fuzz":
        wet = fuzz(c, amount, scale)
    elif kind == "ringmod":
        wet = ringmod(c, amount, scale, frequency_index(field.block, c.dtype), carrier)
    else:
        raise ValueError(f"unknown pedal {kind!r}; have {PEDALS}")
    out = c * (1.0 - g) + wet * g
    return highdim.CodeField(field.k, field.grid, field.block, field.ordinals,
                             out.contiguous(), field.total_blocks, field.energy_kept)


def echo(field, delay=3, mix=0.45):
    """mix each block with the block `delay` earlier in the MORTON ordinal.

    Z-order is spatially local, so the earlier ordinal is a spatial neighbour and this is a
    delay line laid along the space-filling curve. It is the one pedal here that could not
    be written against a raster: it is a function of the serialization, not of the grid."""
    if mix <= 0.0 or field.ordinals.numel() == 0:
        return field
    want = field.ordinals - delay
    pos = torch.searchsorted(field.ordinals, want).clamp(max=field.ordinals.numel() - 1)
    hit = field.ordinals[pos] == want
    tap = torch.zeros_like(field.blocks)
    tap[hit] = field.blocks[pos[hit]]
    out = field.blocks * (1.0 - mix) + tap * mix
    return highdim.CodeField(field.k, field.grid, field.block, field.ordinals,
                             out.contiguous(), field.total_blocks, field.energy_kept)


HOLD_BAND = (-1.0, 2.0)     # the sentinel window that passes everything


def pedal(u, width=0.30, hold=0.5):
    """the schedule: flat for the first `hold` of the animation, then sweep low -> high.

    Returns (lo, hi). During the hold the window passes everything, so the first half is the
    object as its bucket actually stores it; the pump is the second half."""
    if u < hold:
        return HOLD_BAND
    # the centre travels 0 -> 1, so the window still straddles real content at both ends.
    # Running the centre to 1 + width/2 instead swept the window off the top of the
    # spectrum and the animation ended on zero coefficients -- a black frame is not the low
    # end or the high end, it is falling off the instrument.
    v = (u - hold) / max(1.0 - hold, 1e-6)
    return v - width * 0.5, v + width * 0.5


def live_coefficients(field):
    return int((field.blocks != 0).sum())


def psnr_against_definition(field, sampler_points, truth, peak=2.0):
    """distortion measured against the CLOSED-FORM SDF at random points.

    No reference raster exists anywhere in this measurement. `truth` is the definition
    evaluated exactly at `sampler_points`; the field is asked for the same points and the
    two are compared. Peak is 2.0 because the texture is a signed coverage in [-1, 1]."""
    got, _ = field.sample(sampler_points)
    mse = float((got - truth).pow(2).mean())
    if mse <= 0:
        return float("inf"), 0.0
    return 10.0 * math.log10(peak * peak / mse), math.sqrt(mse)


def probe_points(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(n, 3, generator=g)


if __name__ == "__main__":
    import dragonsdf

    side, blk = 96, 8
    sheet = dragonsdf.DragonSheet()
    print(f"encoding the definition at {side}^3, {blk}^3 blocks ...")
    full = highdim.encode_sparse(dragonsdf.block_sampler(sheet, side), (side,) * 3, (blk,) * 3,
                          energy_drop=0.004, chunk=64)

    pts = probe_points(120_000)
    world = (pts * 2.0 - 1.0)
    truth = sheet.texture(world)

    print(f"\n{'bucket':>8} {'blocks':>14} {'coefficients':>14} {'of dense':>9} "
          f"{'PSNR vs SDF':>12} {'rmse':>8} {'vs stored':>12}")
    ref = full.summary()
    p, r = psnr_against_definition(full, pts, truth)
    print(f"{'stored':>8} {ref['blocks_stored']:>6,}/{ref['blocks_total']:<7,} "
          f"{live_coefficients(full):>14,} {100 * ref['fraction_of_dense']:>8.2f}% "
          f"{p:>11.2f}dB {r:>8.4f}")
    base_vals, _ = full.sample(pts)
    for q in BUCKETS:
        b = bucket(full, q)
        s = b.summary()
        p, r = psnr_against_definition(b, pts, truth)
        # against the STORED field rather than the definition: isolates what quantization
        # cost, with the discretisation error common to every row divided out.
        got, _ = b.sample(pts)
        mse = float((got - base_vals).pow(2).mean())
        pq = 10.0 * math.log10(4.0 / mse) if mse > 0 else float("inf")
        print(f"{'q' + str(q):>8} {s['blocks_stored']:>6,}/{s['blocks_total']:<7,} "
              f"{live_coefficients(b):>14,} "
              f"{100.0 * live_coefficients(b) / s['dense_values']:>8.2f}% "
              f"{p:>11.2f}dB {r:>8.4f} {pq:>10.2f}dB")

    print(f"\npedal sweep on the q90 bucket (window width 0.30):")
    b90 = bucket(full, 90)
    for u in (0.25, 0.55, 0.70, 0.85, 1.00):
        lo, hi = pedal(u)
        f = bandpass(b90, lo, hi)
        p, r = psnr_against_definition(f, pts, truth)
        band = "all (hold)" if (lo, hi) == HOLD_BAND else \
            f"[{max(lo, 0.0):.2f},{min(hi, 1.0):.2f}]"
        print(f"  u={u:.2f}  band {band:>12}  coefficients {live_coefficients(f):>9,}  "
              f"blocks {f.summary()['blocks_stored']:>5,}  PSNR {p:>6.2f}dB")


# ============================================================================================
# THE META FILTER: CHOREOGRAPH THE SWEEP AGAINST WHAT ACTUALLY RESPONDS
# ============================================================================================
#
# A linear sweep from 0 to 1 spends most of its travel where a quantized bracket has nothing
# left to bend. Measured on q90 and q80, the top half of the sweep produced a PSNR of `inf`
# against the clean reconstruction -- the pedal was engaged, the band was moving, and the
# picture was not changing at all. That is not a subtle effect, it is a dead control.
#
# So the sweep domain is MEASURED FIRST. For each candidate band centre, apply the pedal and
# ask how much the field actually moved:
#
#     response(c) = || stomp(field, band(c)) - field ||_2  /  || field ||_2
#
# AND THAT IS EXACT WITHOUT RENDERING ANYTHING. The block transform is orthonormal, so by
# Parseval the L2 distance between two coefficient sets IS the L2 distance between the fields
# they reconstruct. The response curve is therefore a property of the stored coefficients,
# computed in milliseconds, with no ray cast and no grid.
#
# Two things are then built from it:
#
#   sweep_domain   the interval where the response clears a fraction of its own peak, so the
#                  pedal never travels through a band it cannot affect.
#   choreograph    the inverse CDF of the response, so the band centre moves FAST through
#                  weak regions and SLOW through strong ones. The change per frame is then
#                  roughly constant -- which is what "choreographed" has to mean if it means
#                  anything measurable.


def response_curve(field, kind, drive, width=0.30, samples=64, soft=0.06):
    """-> (centres [n], response [n]) with response the exact relative L2 field change.

    No rendering, no sampling, no grid: Parseval turns a coefficient-space norm into a
    field-space norm, so this is the real effect size and not a proxy for it."""
    base = field.blocks
    denom = float(base.pow(2).sum().sqrt()) or 1.0
    centres = torch.linspace(0.0, 1.0, samples)
    out = torch.zeros(samples)
    for i, c in enumerate(centres):
        lo, hi = float(c) - width * 0.5, float(c) + width * 0.5
        moved = stomp(field, kind, drive, lo, hi, soft).blocks
        out[i] = float((moved - base).pow(2).sum().sqrt()) / denom
    return centres, out


def sweep_domain(centres, response, floor=0.10):
    """-> (lo, hi): the centres where the response clears `floor` of its peak.

    Falls back to the full range if nothing clears it, because a pedal that refuses to move
    is worse than one that travels through a quiet region."""
    peak = float(response.max())
    if peak <= 0:
        return float(centres[0]), float(centres[-1])
    live = (response >= floor * peak).nonzero().flatten()
    if live.numel() == 0:
        return float(centres[0]), float(centres[-1])
    return float(centres[int(live[0])]), float(centres[int(live[-1])])


def choreograph(centres, response, floor=0.10):
    """-> plan(u) mapping u in [0,1] to a band centre, at roughly constant response.

    The band centre follows the inverse CDF of the response, so equal time on the timeline
    buys equal change on the screen. Restricted to the live domain first, so the plan never
    parks the pedal outside the range it measured as responsive."""
    lo, hi = sweep_domain(centres, response, floor)
    keep = (centres >= lo) & (centres <= hi)
    c, r = centres[keep], response[keep].clamp(min=1e-9)
    cdf = torch.cumsum(r, dim=0)
    cdf = (cdf - cdf[0]) / (cdf[-1] - cdf[0]).clamp(min=1e-12)

    def plan(u):
        return _interp(u, cdf, c)

    return plan, (lo, hi)


def _interp(u, xs, ys):
    u = min(max(float(u), 0.0), 1.0)
    i = int(torch.searchsorted(xs, torch.tensor(u)).clamp(1, xs.numel() - 1))
    x0, x1 = float(xs[i - 1]), float(xs[i])
    t = 0.0 if x1 <= x0 else (u - x0) / (x1 - x0)
    return float(ys[i - 1]) + t * (float(ys[i]) - float(ys[i - 1]))


def pedal_planned(u, plan, width=0.30, hold=0.5):
    """the choreographed schedule: hold, then sweep along the plan instead of linearly."""
    if u < hold:
        return HOLD_BAND
    c = plan((u - hold) / max(1.0 - hold, 1e-6))
    return c - width * 0.5, c + width * 0.5


# ============================================================================================
# ONE CLOCK
# ============================================================================================
#
# ROTATION AND PEDAL ARE NOT TWO EVENT SEQUENCES. An earlier cut ran the turntable for the
# first half and then FROZE THE CAMERA while the pedal swept, on the reasoning that a viewer
# could otherwise not separate the two causes. That is the reasoning of an ablation, not of a
# piece, and it encodes a wrong idea: that a camera transform and a coefficient transform are
# different KINDS of thing that have to take turns.
#
# They are not. Both are functions of one parameter. The renderer evaluates a projection of a
# representation, and at frame u the projection is at angle(u) and the representation is
# stomp(field, band(u)). Nothing is sequenced; a schedule is a point in a product space, and
# this function returns that point.
#
# In the k=4 formulation the distinction disappears completely: time is an axis of the field,
# the rotation is a rigid motion along it, and the pedal is an operator on the coefficients
# indexed by it. `block_sampler_4d` already builds that field. This is the 3-D shadow of it.


def schedule(u, turns=1.0, width=0.30, engage=0.5, plan=None):
    """u in [0,1] -> (angle, (lo, hi)). ONE clock, evaluated for both coordinates.

    The rotation runs the WHOLE way through; `engage` is only when the pedal comes in, which
    is what "pumped in the last 50%" meant. `plan` is the choreographed centre map from
    `choreograph`; without it the sweep is linear in the band centre."""
    angle = 2.0 * math.pi * turns * u
    if u < engage:
        return angle, HOLD_BAND
    v = (u - engage) / max(1.0 - engage, 1e-6)
    centre = plan(v) if plan is not None else v
    return angle, (centre - width * 0.5, centre + width * 0.5)
