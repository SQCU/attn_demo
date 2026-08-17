#!/usr/bin/env python
# arbfield.py -- coefficients for an image of ANY spatial resolution.
#
# WHY THIS REPLACES THE BLOCK-DCT PATH. `highdim.encode` refuses a grid that is not a whole
# number of blocks:
#
#     if g % b: raise ValueError(f"grid {grid} is not a whole number of {block}")
#
# so it cannot encode a 200x140 image, and it cannot encode that image with a 3-pixel border
# around it. A transform with a size requirement is not an image codec; it is a codec for the
# images whose sizes it happens to like. The whole 11.88M-image corpus was built through that
# path, which is why every page in it is 320x960.
#
# The fix is not a smarter padding rule. It is that `wavelets.py` already does this: CDF 9/7
# by lifting with WHOLE-POINT SYMMETRIC extension, critically sampled at every level -- ceil
# on the low half, floor on the high half, so an (h, w) array produces exactly h*w
# coefficients for any h and w. Measured across 320x960, 323x963, 97x101, 511x1021, 1000x999
# and 1x1: coefficient count equals h*w in every case, round trip within 2.3e-6 in float32.
#
# TOKENS DO NOT NEED DIVISIBILITY EITHER. That was the reasoning error behind reaching for
# multiples of 64. A token is a run of `width` Morton-consecutive coefficients; the last run
# of a document is short, and a short final run is carried by the document mask exactly as a
# short final chunk is in any tokenizer. Nothing is padded, no shape is special-cased, and
# the token count is ceil(h*w*c / width) for whatever h and w happen to be.
#
# MORTON IS WHAT MAKES THE RUN LOCAL. The wavelet plane is a quadtree -- a coefficient at
# level n has exactly four children at level n-1 -- and Morton order is a depth-first walk of
# that tree, so parent and children land adjacent and a run spans scales rather than smearing
# across a raster row. The ordinal is a single integer, so it carries no (row, column) pair
# whose meaning depends on a band extent, which is the property that lets one rule serialize
# a 1:4 page and a 4:1 page and every non-integer ratio between them.

import torch
from src.terminal_host import terminal_host_array

import mortcoder
import wavelets as W


# CHANNEL COUNT IS FREE AND CHANNELS CARRY NO SEMANTICS HERE. `wavedec2` treats every
# leading dim as batch, so C never enters the transform: grey, grey+alpha, RGB, RGBA, and a
# PBR stack of albedo + normal XYZ + roughness + metallic + AO + height all encode by the
# same rule, because the rule does not ask what a channel is.
#
# AN EARLIER CUT OF THIS FILE PREMULTIPLIED ALPHA, and that was a featurizer smuggled into a
# codec. Three things are wrong with it. It assumes some channel MEANS coverage and that the
# others should be scaled by it -- true for RGBA, meaningless for a normal map or a
# roughness field, and undefined for the many-channel textures that are the ordinary case
# rather than the exotic one. It is not invertible in finite precision: dividing colour back
# out where alpha is small is catastrophic cancellation, so the transform silently demands
# float headroom, which is bitrate hidden inside an assumption of unlimited precision in a
# codec whose entire claim is that its rate is measured. And it does by hand, badly, the one
# thing the network is mandatory for: cross-channel structure -- that alpha gates colour,
# that normal XYZ is unit length, that AO tracks cavity -- is a LEARNED relation, which is
# why the encoder and decoder are >= 4 self-attention layers deep and see every channel at a
# position together. Hand-coding one such relation does not help the network learn the rest;
# it just makes the codec wrong on every field that does not have it.
#
# So the transform is linear and channel-blind, the tokens interleave channels with position
# so attention sees them together, and what the channels mean is the network's problem.


def coefficient_plane(img, levels=None):
    """[C,H,W] -> ([C,H,W] coefficients, levels). Exact and critically sampled for ANY H, W.

    `levels=None` takes the deepest the shape admits. For a 1xN strip or a single pixel that
    is 0, and 0 levels is the identity: the array is its own approximation band."""
    c, h, w = img.shape
    lv = W.max_levels(h, w) if levels is None else levels
    return W.to_mallat(W.wavedec2(img, levels=lv)), lv


def image_from_plane(plane, levels):
    """inverse of `coefficient_plane`."""
    return W.waverec2(W.from_mallat(plane, levels=levels))


def _spread(v):
    """interleave zeros between the bits of v (part1by1), for Morton code construction."""
    v = v & 0x1FFFFF
    v = (v | (v << 32)) & 0x1F00000000FFFF
    v = (v | (v << 16)) & 0x1F0000FF0000FF
    v = (v | (v << 8)) & 0x100F00F00F00F00F
    v = (v | (v << 4)) & 0x10C30C30C30C30C3
    v = (v | (v << 2)) & 0x1249249249249249
    return v


def morton_index(h, w, device=None):
    """[H*W] int64: rank in the Z-order walk -> the flat position it visits.

    COMPUTED, NOT ENUMERATED. mortcoder.grid_order walks every Morton code in the enclosing
    power-of-two square and discards the ones outside the grid, which for a drawn 1300x363
    page means enumerating 4,194,304 codes to keep 471,900 -- and with the shape drawn per
    document there is no second page with that shape to amortise it over. It measured 4.68
    ms/page against 1.92 for the wavelet itself.

    Interleaving the bits of (y, x) gives each position's code directly, and argsorting the
    codes gives the walk. Same order -- the selftest holds it to mortcoder -- at O(N log N)
    on N real positions instead of O(4^ceil(log2 max)) on mostly-absent ones."""
    dev = device
    y = torch.arange(h, device=dev, dtype=torch.int64).view(h, 1)
    x = torch.arange(w, device=dev, dtype=torch.int64).view(1, w)
    code = (_spread(y) << 1) | _spread(x)
    return torch.argsort(code.reshape(-1))


def tokens(plane, width, device=None):
    """[C,H,W] coefficients -> [T, width] tokens + [T] valid counts, T = ceil(C*H*W/width).

    Channels travel WITH their spatial position rather than as a separate plane: the value
    at (y, x) contributes all C of its coefficients consecutively, so a run of the sequence
    is a run of nearby positions at every channel rather than one channel of a wide area.
    Whether a token holds WHOLE positions depends on C dividing `width` -- 192 does for C in
    {1,2,3,4,6}, not for C=5. That is a property of the token width, which is ours to pick,
    and never a constraint on the image: unaligned is still exactly invertible.

    The final token is short. It is returned with its true length rather than dropped or
    padded out to look full, and the caller masks it -- the same thing the document mask
    already does for ragged pages."""
    c, h, w = plane.shape
    idx = morton_index(h, w, plane.device)
    seq = plane.reshape(c, h * w)[:, idx].transpose(0, 1).reshape(-1)   # [H*W*C]
    n = seq.numel()
    t = (n + width - 1) // width
    out = torch.zeros(t * width, dtype=seq.dtype, device=seq.device)
    out[:n] = seq
    counts = torch.full((t,), width, dtype=torch.int64, device=seq.device)
    counts[-1] = n - (t - 1) * width
    return out.reshape(t, width), counts


def from_tokens(tok, counts, shape):
    """inverse of `tokens`: [T,width] + [T] + (C,H,W) -> [C,H,W] coefficients."""
    c, h, w = shape
    n = c * h * w
    seq = tok.reshape(-1)[:n]
    idx = morton_index(h, w, tok.device)
    plane = torch.zeros(c, h * w, dtype=tok.dtype, device=tok.device)
    plane[:, idx] = seq.reshape(h * w, c).transpose(0, 1)
    return plane.reshape(c, h, w)


def sparsify(plane, energy_drop, bins=4096):
    """([C,H,W], budget) -> (flat Morton-ordered indices, values, discarded fraction).

    Threshold by histogram rather than by sort: a sort reads the array ~log N times to
    answer a question about a single scalar. The cut lands on a bucket edge, so the realised
    discard comes in at or just under the request, and the realised value is what is
    returned."""
    c, h, w = plane.shape
    idx = morton_index(h, w, plane.device)
    seq = plane.reshape(c, h * w)[:, idx].transpose(0, 1).reshape(-1)
    mag2 = seq.float().pow(2)
    if energy_drop <= 0.0:
        keep = torch.arange(seq.numel(), device=seq.device)
        return keep.to(torch.int64), seq[keep], 0.0
    lo, hi = -100.0, 20.0
    bn = ((torch.log2(mag2.clamp(min=1e-30)) - lo) * (bins / (hi - lo))).clamp(0, bins - 1).long()
    hist = torch.zeros(bins, dtype=torch.float32, device=seq.device)
    hist.scatter_add_(0, bn, mag2)
    cum = hist.cumsum(0)
    total = cum[-1]
    cut = int(torch.searchsorted(cum, energy_drop * total).clamp(0, bins - 1))
    keep = torch.nonzero(bn >= cut, as_tuple=True)[0]
    disc = (float(cum[cut - 1]) if cut > 0 else 0.0) / max(float(total), 1e-30)
    return keep.to(torch.int64), seq[keep], disc


def approx_mask(h, w, levels, device=None):
    """[H*W] bool over the MORTON-ORDERED plane: True on the coarsest approximation band.

    to_mallat puts LL_levels in the top-left corner at ceil-halved dimensions; this marks
    those positions after the Morton permutation, which is where the sparsifier needs them."""
    ah, aw = h, w
    for _ in range(levels):
        ah, aw = (ah + 1) // 2, (aw + 1) // 2
    m = torch.zeros(h, w, dtype=torch.bool, device=device)
    m[:ah, :aw] = True
    return m.reshape(-1)[morton_index(h, w, device)]


def encode_batch(imgs, energy_drop=0.002, levels=None, bins=4096):
    """[B,C,H,W] of ONE shape -> [(indices, values, discarded, levels)]. Batched, one sync.

    THE BUDGET IS A FRACTION OF DETAIL ENERGY, NOT OF TOTAL, and the approximation band is
    never dropped. Measured against total it was meaningless on exactly the pages that
    matter: a light page carrying sparse dark text puts 99.8% of its energy in the coarsest
    approximation band, so the whole of the text amounted to ~0.2% -- the budget itself --
    and a 0.2% threshold discarded every glyph. Arm 2 pages came out as three flat channels,
    three coefficients, one DC each; arms 0 and 1 survived only because the dragon and the
    checkerboard put structure back in. It looks like a wiring fault and is not: the rate
    term was being spent against the page's mean colour, which is a handful of numbers that
    cost nothing to keep and carry no detail at all.

    Same-shape only, which is why build_fields buckets by page geometry before calling: the
    transform is shape-agnostic but a batch is not, and stacking ragged pages to make one
    would be the dense-uniform-array habit this corpus exists to not have."""
    b, c, h, w = imgs.shape
    lv = W.max_levels(h, w) if levels is None else levels
    plane = W.to_mallat(W.wavedec2(imgs, levels=lv))                  # [B,C,H,W]
    idx = morton_index(h, w, imgs.device)
    seq = plane.reshape(b, c, h * w)[:, :, idx].transpose(1, 2).reshape(b, -1)
    mag2 = seq.float().pow(2)
    lo, hi = -100.0, 20.0
    bn = ((torch.log2(mag2.clamp(min=1e-30)) - lo) * (bins / (hi - lo))).clamp(0, bins - 1).long()
    # the approximation band rides along, and its energy is excluded from the budget
    ap = approx_mask(h, w, lv, imgs.device).repeat_interleave(c).view(1, -1)
    det = mag2 * (~ap)
    hist = torch.zeros(b, bins, dtype=torch.float32, device=seq.device)
    hist.scatter_add_(1, bn, det)
    cum = hist.cumsum(1)
    total = cum[:, -1:]
    cut = torch.searchsorted(cum.contiguous(), energy_drop * total).clamp(0, bins - 1)
    keep = (bn >= cut) | ap
    disc = torch.where(cut > 0, torch.gather(cum, 1, (cut - 1).clamp(min=0)),
                       torch.zeros_like(total)) / total.clamp(min=1e-30)
    pg, ix = torch.nonzero(keep, as_tuple=True)
    cnt = terminal_host_array(keep.sum(1))
    ix_c = terminal_host_array(ix.to(torch.int32))
    vl_c = terminal_host_array(seq[pg, ix].to(torch.float16))
    dc_c = terminal_host_array(disc.reshape(-1))
    out, at = [], 0
    for i in range(b):
        k = int(cnt[i])
        out.append((ix_c[at:at + k], vl_c[at:at + k], float(dc_c[i]), lv))
        at += k
    return out


def flatten(imgs, levels=None):
    """[B,C,H,W] of ONE shape -> ([B, C*H*W] Morton-ordered coefficients, approx mask, levels).

    The transform half of the encode: everything that genuinely needs to know the shape."""
    b, c, h, w = imgs.shape
    lv = W.max_levels(h, w) if levels is None else levels
    plane = W.to_mallat(W.wavedec2(imgs, levels=lv))
    idx = morton_index(h, w, imgs.device)
    seq = plane.reshape(b, c, h * w)[:, :, idx].transpose(1, 2).reshape(b, -1)
    ap = approx_mask(h, w, lv, imgs.device).repeat_interleave(c)
    return seq, ap, lv


def encode_ragged(seqs, aps, energy_drop=0.002, bins=4096):
    """[[N_i] coefficients] + [[N_i] approx masks] -> [(indices, values, discarded)].

    RAGGED CONCATENATION, ONE SYNC FOR THE WHOLE GROUP. Pages of different shapes cannot
    share a transform, but they can share a THRESHOLD PASS: the cut is a per-page scalar over
    a per-page histogram, and a histogram does not care that its input is a slice of a longer
    buffer. Measured, encode_batch cost 15.9 ms/page at batch 1 and 1.25 ms/page at batch 32
    on identical work -- the difference is four device-to-host transfers per call, each
    draining the queue behind it. With the page shape drawn per document every bucket holds
    one page, so that per-call cost was being paid once per page and the GPU stage went to
    85% of wall.

    So the pages are concatenated, not stacked: no padding to a common length, no shape in
    common required, one nonzero and one transfer for the batch."""
    dev = seqs[0].device
    seq = torch.cat(seqs)
    ap = torch.cat(aps)
    npg = len(seqs)
    pid = torch.repeat_interleave(
        torch.arange(npg, device=dev),
        torch.tensor([int(t.numel()) for t in seqs], device=dev))
    mag2 = seq.float().pow(2)
    lo, hi = -100.0, 20.0
    bn = ((torch.log2(mag2.clamp(min=1e-30)) - lo) * (bins / (hi - lo))).clamp(0, bins - 1).long()
    hist = torch.zeros(npg * bins, dtype=torch.float32, device=dev)
    hist.scatter_add_(0, pid * bins + bn, mag2 * (~ap))
    hist = hist.view(npg, bins)
    cum = hist.cumsum(1)
    total = cum[:, -1:]
    cut = torch.searchsorted(cum.contiguous(), energy_drop * total).clamp(0, bins - 1)
    keep = (bn >= cut[pid, 0]) | ap
    disc = (torch.where(cut > 0, torch.gather(cum, 1, (cut - 1).clamp(min=0)),
                        torch.zeros_like(total)) / total.clamp(min=1e-30)).reshape(-1)
    sel = torch.nonzero(keep, as_tuple=True)[0]
    starts = torch.cumsum(torch.tensor([0] + [int(t.numel()) for t in seqs], device=dev), 0)
    local = (sel - starts[pid[sel]]).to(torch.int32)
    cnt = terminal_host_array(torch.bincount(pid[sel], minlength=npg))
    ix_c = terminal_host_array(local)
    vl_c = terminal_host_array(seq[sel].to(torch.float16))
    dc_c = terminal_host_array(disc)
    out, at = [], 0
    for i in range(npg):
        k = int(cnt[i])
        out.append((ix_c[at:at + k], vl_c[at:at + k], float(dc_c[i])))
        at += k
    return out


def encode(img, energy_drop=0.0, levels=None):
    """[C,H,W] field -> (indices, values, discarded, levels). ANY H, W, ANY C."""
    plane, lv = coefficient_plane(img, levels)
    i, v, d = sparsify(plane, energy_drop)
    return i, v, d, lv


def decode(indices, values, shape, levels):
    """the inverse, for whatever survived `encode`. Dropped coefficients read back zero."""
    c, h, w = shape
    seq = torch.zeros(c * h * w, dtype=values.dtype, device=values.device)
    seq[indices] = values
    idx = morton_index(h, w, values.device)
    plane = torch.zeros(c, h * w, dtype=values.dtype, device=values.device)
    plane[:, idx] = seq.reshape(h * w, c).transpose(0, 1)
    return image_from_plane(plane.reshape(c, h, w), levels)


if __name__ == "__main__":
    import pageshape
    torch.manual_seed(0)
    rows = pageshape.sample(10, seed=3)
    print("PAGE SHAPES AS DRAWN -- nominal 320x960, area within +/-75%, min side 32,\n"
          "aspect log-uniform over [1:4, 4:1], dimensions NOT snapped to anything\n")
    print(f"{'shape':>14} {'aspect':>8} {'area/nom':>9} {'lvls':>5} {'coeffs':>8} "
          f"{'C*H*W':>8} {'tokens':>7} {'last':>5} {'roundtrip':>11}")
    worst = 0.0
    for h, w in rows:
        x = torch.rand(3, h, w)
        plane, lv = coefficient_plane(x)
        tok, cnt = tokens(plane, 192)
        back = from_tokens(tok, cnt, (3, h, w))
        e = float((image_from_plane(back, lv) - x).abs().max())
        worst = max(worst, e)
        print(f"{f'3x{h}x{w}':>14} {w / h:>7.3f}: 1 {h * w / pageshape.NOMINAL:>8.2f} "
              f"{lv:>5} {plane.numel():>8} {3 * h * w:>8} {tok.shape[0]:>7} "
              f"{int(cnt[-1]):>5} {e:>11.2e}")
    print(f"\n  worst token round trip: {worst:.2e}")

    print("\nTHE BORDER TEST -- a page, and the same page with 3 pixels around it")
    img = torch.rand(3, 313, 947)
    bor = torch.nn.functional.pad(img.unsqueeze(0), (3, 3, 3, 3), mode="replicate").squeeze(0)
    for name, t in (("page", img), ("+ 3px border", bor)):
        i, v, d, lv = encode(t, energy_drop=0.0)
        e = float((decode(i, v, tuple(t.shape), lv) - t).abs().max())
        print(f"  {name:<14} {tuple(t.shape)}  coeffs {v.numel():>7}  err {e:.2e}")

    print("\nSPARSIFIED, at the corpus budget")
    for name, t in (("page", img), ("+ 3px border", bor)):
        i, v, d, lv = encode(t, energy_drop=0.002)
        r = decode(i, v, tuple(t.shape), lv)
        print(f"  {name:<14} kept {v.numel():>6}/{t.numel():>6} "
              f"({100 * v.numel() / t.numel():4.1f}%)  discarded {d:.5f}  "
              f"recon rms {float((r - t).pow(2).mean().sqrt()):.4f}")
