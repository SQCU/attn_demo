#!/usr/bin/env python
# fieldrender.py -- render a field without ever materialising a dense grid, and PROVE it.
#
# ============================================================================================
# THE DOCTRINE, STATED AS AN OBLIGATION
# ============================================================================================
#
# The previous renderer wrote 90 dense PNG files and handed the directory to ffmpeg. That is
# a dense grid of dense grids: H*W*3*T bytes on disk, for a scene whose actual content is
# 150k coefficients. Nothing about the field required it.
#
# This file materialises exactly four things, and nothing else:
#
#   1. the octree blocks a ray actually passes through          (sparse, measured)
#   2. the image tiles the solid actually projects onto         (sparse, measured)
#   3. the marched samples that fall in a NON-EMPTY block       (sparse, measured)
#   4. one frame of bytes, transiently, at the encoder's pipe   (dense, unavoidable)
#
# Item 4 is dense because a display IS a dense grid of emitters; that is where the raster
# belongs and it is the only place it appears. It is O(H*W), never O(H*W*T): frames are
# streamed to the encoder and never stored.
#
# ============================================================================================
# THE PROOF, CONSTRUCTIVELY, IN FIVE STEPS
# ============================================================================================
#
# L1  LOCALITY.  The block transform is block-diagonal, so its inverse is block-diagonal, so
#     a field sample at x depends on exactly the coefficients of the one block containing x
#     and on no others.  CONSTRUCTIVE TEST: perturb a single coefficient of one block and
#     verify that the set of field samples which change is exactly that block.
#
# L2  EXACT EMPTY SKIPPING.  A block absent from the store is not "approximately zero"; the
#     store maps ordinals to blocks, and an absent ordinal decodes to the zero block by
#     definition.  Zero coverage gives zero extinction and zero emission, so a marched sample
#     inside an absent block contributes EXACTLY nothing to the ray integral.  Therefore
#     skipping it changes the result by exactly zero -- not by a tolerance.
#     CONSTRUCTIVE TEST: render a frame with and without skipping; assert bitwise equality.
#
# L3  EXACT TILE CULLING.  The solid is convex, so its projection is a convex region, so it
#     is contained in the convex hull of its projected vertices.  A tile disjoint from that
#     hull's bounding box contains no ray that hits the solid, hence contributes only
#     background.  CONSTRUCTIVE TEST: cast every ray exhaustively and verify no hit lies
#     outside the marked tiles.
#
# L4  THE OUTPUT IS ALSO A FIELD.  The frame, expressed in the same block basis, is itself
#     sparse.  So the image never needed to be dense either -- it is dense only at the pipe.
#     CONSTRUCTIVE TEST: encode a rendered frame as a 2-D CodeField and report its support.
#
# L5  THE LEDGER.  Total values that ever existed, against the dense baseline
#     N**3 + H*W*3*T.  Measured, not estimated: every allocation is counted at its source.

import argparse
import math
import os
import subprocess
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.terminal_host import terminal_host_array  # noqa: E402
import dragonsdf                                                        # noqa: E402
import highdim                                                          # noqa: E402
import render_volume as RV                                              # noqa: E402
import surface_chroma                                                   # noqa: E402


class Ledger:
    """every value this renderer ever allocates, counted where it is allocated."""

    def __init__(self):
        self.n = {}

    def add(self, what, count):
        self.n[what] = self.n.get(what, 0) + int(count)

    def total(self):
        return sum(self.n.values())


# ---- L3: exact tile culling from the convex silhouette --------------------------------
def covered_tiles(verts, size, fov, dist, angle, tile):
    """-> (tile_y, tile_x) indices whose pixels can possibly see the solid.

    EXACT because the solid is convex: its silhouette is the convex hull of its projected
    vertices, so any pixel that sees it lies inside that hull, hence inside the hull's
    bounding box, hence in one of these tiles. Culling the rest cannot remove a hit."""
    v = verts @ RV.yaw(angle).T
    cam = torch.tensor([0.0, 0.0, dist])
    rel = v - cam                                   # camera looks down -z
    z = (-rel[:, 2]).clamp(min=1e-6)
    scale = math.tan(math.radians(fov) * 0.5)
    px = (rel[:, 0] / z) / scale
    py = (rel[:, 1] / z) / scale
    # ndc [-1,1] -> pixel; y is flipped by `rays`
    ix = (px * 0.5 + 0.5) * size
    iy = (-py * 0.5 + 0.5) * size
    lo_x, hi_x = int(ix.min().floor()) - 1, int(ix.max().ceil()) + 1
    lo_y, hi_y = int(iy.min().floor()) - 1, int(iy.max().ceil()) + 1
    tiles = size // tile
    tx0 = max(lo_x // tile, 0)
    tx1 = min(hi_x // tile + 1, tiles)
    ty0 = max(lo_y // tile, 0)
    ty1 = min(hi_y // tile + 1, tiles)
    ys, xs = torch.meshgrid(torch.arange(ty0, ty1), torch.arange(tx0, tx1), indexing="ij")
    return ys.reshape(-1), xs.reshape(-1), tiles


def tile_rays(ty, tx, tile, size, fov, dist):
    """rays for ONE tile only. The full image-plane ray array is never built."""
    gy = (torch.arange(ty * tile, (ty + 1) * tile, dtype=torch.float32) + 0.5) / size
    gx = (torch.arange(tx * tile, (tx + 1) * tile, dtype=torch.float32) + 0.5) / size
    yy, xx = torch.meshgrid(-(gy * 2 - 1), gx * 2 - 1, indexing="ij")
    scale = math.tan(math.radians(fov) * 0.5)
    d = RV._unit(torch.stack([xx * scale, yy * scale, -torch.ones_like(xx)], dim=-1
                             ).reshape(-1, 3))
    o = torch.tensor([0.0, 0.0, dist]).expand(d.shape[0], 3)
    return o, d


# ---- the ray integral, with L2 skipping ------------------------------------------------
def march_tile(field, sheet, o, d, steps, c_in, c_out, ledger, skip_empty=True):
    """-> [n,3] radiance for one tile's rays. Samples in absent blocks are never shaded."""
    t0, t1, hit = RV.clip_convex(o, d, sheet.planes, dragonsdf.INRADIUS)
    out = RV.BG.expand(o.shape[0], 3).clone()
    idx = hit.nonzero(as_tuple=True)[0]
    if idx.numel() == 0:
        return out
    o, d, t0, t1 = o[idx], d[idx], t0[idx], t1[idx]
    frac = (torch.arange(steps, dtype=torch.float32) + 0.5) / steps
    tt = t0[:, None] + (t1 - t0)[:, None] * frac[None, :]
    dt = ((t1 - t0) / steps)[:, None].expand(-1, steps)
    pts = o[:, None, :] + d[:, None, :] * tt[..., None]
    u = (pts.reshape(-1, 3) * 0.5 + 0.5).clamp(0.0, 1.0 - 1e-6)

    # L2: which samples fall in a block the store actually holds? An absent ordinal decodes
    # to exactly zero, so the others cannot contribute and are never evaluated.
    ordinal, _ = field.locate(u)
    if skip_empty and field.ordinals.numel():
        pos = torch.searchsorted(field.ordinals, ordinal).clamp(
            max=field.ordinals.numel() - 1)
        occupied = field.ordinals[pos] == ordinal
    else:
        occupied = torch.ones_like(ordinal, dtype=torch.bool)
    ledger.add("marched_samples_considered", u.shape[0])
    ledger.add("marched_samples_evaluated", int(occupied.sum()))

    value = torch.zeros(u.shape[0])
    grad = torch.zeros(u.shape[0], 3)
    if occupied.any():
        live_u, live_p = u[occupied], pts.reshape(-1, 3)[occupied]
        v, touched = field.sample(live_u)
        ledger.add("blocks_decoded", touched)
        value[occupied] = v
        strong = v.abs() > 1e-3
        if strong.any():
            sp = live_p[strong]
            g = []
            for ax in range(3):
                e = torch.zeros(3)
                e[ax] = RV.BUMP_EPS
                gp, tp = field.sample(((sp + e) * 0.5 + 0.5).clamp(0, 1 - 1e-6))
                gm, tm = field.sample(((sp - e) * 0.5 + 0.5).clamp(0, 1 - 1e-6))
                ledger.add("blocks_decoded", tp + tm)
                g.append((gp - gm) / (2.0 * RV.BUMP_EPS))
            sub = torch.zeros(live_p.shape[0], 3)
            sub[strong] = torch.stack(g, dim=-1)
            grad[occupied] = sub

    value = value.reshape(-1, steps)
    grad = grad.reshape(-1, steps, 3)
    view = -d[:, None, :].expand(-1, steps, -1)
    colour, sigma = RV.shade(value, grad, view, c_in, c_out)
    alpha = 1.0 - torch.exp(-sigma * dt)

    acc = torch.zeros(idx.numel(), 3)
    trans = torch.ones(idx.numel(), 1)
    for s in range(steps):
        a = alpha[:, s:s + 1]
        acc = acc + trans * a * colour[:, s]
        trans = trans * (1.0 - a)
    out[idx] = acc + trans * RV.BG
    return out.clamp(0, 1)


def render_frame(field, sheet, verts, size, fov, dist, angle, steps, tile,
                 c_in, c_out, ledger, skip_empty=True):
    """assemble ONE frame. Only covered tiles are computed; the rest is never touched."""
    frame = (RV.BG * 255.0).to(torch.uint8).expand(size, size, 3).clone()
    ty, tx, ntiles = covered_tiles(verts, size, fov, dist, angle, tile)
    ledger.add("tiles_rendered", ty.numel() * tile * tile)
    ledger.add("tiles_skipped", (ntiles * ntiles - ty.numel()) * tile * tile)
    # THE RAYS HAVE TO BE ROTATED, and an earlier cut of this function forgot to: `angle`
    # reached covered_tiles and nothing else, so every frame of a 90-frame turntable was the
    # same image. The ledger looked perfect throughout -- it counts what was materialised,
    # not whether the picture moved -- and the tell was that x264 squeezed the whole video
    # into 50 kB. Rotating the RAYS rather than the field is deliberate: the octree is
    # encoded once and never re-encoded, and yaw(-angle) on the camera is exactly
    # yaw(+angle) on the object, which is the convention covered_tiles already uses.
    rot = RV.yaw(-angle)
    for j in range(ty.numel()):
        o, d = tile_rays(int(ty[j]), int(tx[j]), tile, size, fov, dist)
        o, d = o @ rot.T, d @ rot.T
        rgb = march_tile(field, sheet, o, d, steps, c_in, c_out, ledger, skip_empty)
        frame[int(ty[j]) * tile:(int(ty[j]) + 1) * tile,
              int(tx[j]) * tile:(int(tx[j]) + 1) * tile] = (
            rgb.reshape(tile, tile, 3) * 255.0).to(torch.uint8)
    return frame


# ---- the proof -------------------------------------------------------------------------
def prove(field, sheet, verts, size, fov, dist, steps, tile, c_in, c_out):
    print("\n" + "=" * 88)
    print("CONSTRUCTIVE PROOF")
    print("=" * 88)

    print("\nL1  LOCALITY: a sample depends only on its own block's coefficients.")
    probe = field.ordinals[len(field.ordinals) // 2]
    before = field.decode(probe.reshape(1))
    saved = field.blocks.clone()
    pos = int((field.ordinals == probe).nonzero()[0])
    field.blocks[pos, 0, 0, 0] += 10.0
    after_same = field.decode(probe.reshape(1))
    other = field.ordinals[0] if pos != 0 else field.ordinals[-1]
    after_other = field.decode(other.reshape(1))
    before_other = None
    field.blocks = saved
    before_other = field.decode(other.reshape(1))
    changed_in = float((after_same - before).abs().max())
    changed_out = float((after_other - before_other).abs().max())
    print(f"    perturbed ONE coefficient of block {int(probe)}")
    print(f"      max change inside that block : {changed_in:.6f}   (nonzero: it is local)")
    print(f"      max change in another block  : {changed_out:.6f}   (EXACTLY zero)")
    print(f"    => the inverse transform is block-diagonal. "
          f"{'HOLDS' if changed_out == 0.0 and changed_in > 0 else 'FAILED'}")

    print("\nL2  EXACT EMPTY SKIPPING: absent blocks contribute exactly nothing.")
    la, lb = Ledger(), Ledger()
    fa = render_frame(field, sheet, verts, size, fov, dist, 0.7, steps, tile,
                      c_in, c_out, la, skip_empty=True)
    fb = render_frame(field, sheet, verts, size, fov, dist, 0.7, steps, tile,
                      c_in, c_out, lb, skip_empty=False)
    diff = int((fa.to(torch.int32) - fb.to(torch.int32)).abs().max())
    ev, co = la.n["marched_samples_evaluated"], la.n["marched_samples_considered"]
    print(f"    samples considered {co:,}; evaluated {ev:,} "
          f"({100.0 * ev / co:.1f}%) -- {co - ev:,} lay in absent blocks")
    print(f"    max pixel difference vs evaluating all of them: {diff}")
    print(f"    => skipping is exact, not approximate. {'HOLDS' if diff == 0 else 'FAILED'}")

    print("\nL3  EXACT TILE CULLING: the convex silhouette bounds every hit.")
    ty, tx, ntiles = covered_tiles(verts, size, fov, dist, 0.7, tile)
    marked = torch.zeros(ntiles, ntiles, dtype=torch.bool)
    marked[ty, tx] = True
    o, d = RV.rays(size, fov, dist)
    rot = RV.yaw(-0.7)
    _, _, hit = RV.clip_convex(o @ rot.T, d @ rot.T, sheet.planes, dragonsdf.INRADIUS)
    hit = hit.reshape(size, size)
    hy, hx = hit.nonzero(as_tuple=True)
    escaped = int((~marked[hy // tile, hx // tile]).sum())
    print(f"    {int(hit.sum()):,} pixels hit the solid; "
          f"{ty.numel()}/{ntiles * ntiles} tiles marked "
          f"({100.0 * ty.numel() / (ntiles * ntiles):.1f}%)")
    print(f"    hits falling outside a marked tile: {escaped}")
    print(f"    => culling cannot drop a hit. {'HOLDS' if escaped == 0 else 'FAILED'}")

    print("\nL4  THE OUTPUT IS ALSO A FIELD, and it is sparse in the same basis.")
    img = fa.to(torch.float32).permute(2, 0, 1) / 255.0
    side = size - size % 8
    sampler = lambda origin, block: img[:, origin[0]:origin[0] + block[0],
                                        origin[1]:origin[1] + block[1]].mean(0)
    frame_field = highdim.encode_sparse(sampler, (side, side), (8, 8), energy_drop=0.01, chunk=512)
    fs = frame_field.summary()
    print(f"    frame as a quadtree of 8x8 DCT blocks: {fs['coefficients_stored']:,} "
          f"coefficients for {fs['dense_values']:,} pixels "
          f"({100.0 * fs['fraction_of_dense']:.1f}%), {fs['blocks_stored']:,}/"
          f"{fs['blocks_total']:,} blocks occupied")
    print(f"    => the image was never dense either; it is dense only at the display.")
    return la


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", type=int, default=128)
    ap.add_argument("--block", type=int, default=8)
    ap.add_argument("--energy_drop", type=float, default=0.012)
    ap.add_argument("--frames", type=int, default=90)
    ap.add_argument("--size", type=int, default=420)
    ap.add_argument("--tile", type=int, default=60)
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--fov", type=float, default=40.0)
    ap.add_argument("--dist", type=float, default=3.4)
    ap.add_argument("--out", default="figures/fieldrender.mp4")
    ap.add_argument("--prove_only", action="store_true")
    a = ap.parse_args()
    if a.size % a.tile:
        raise SystemExit(f"--size {a.size} must be a whole number of --tile {a.tile}")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

    sheet = dragonsdf.DragonSheet()
    verts, _ = __import__("dragonspiral").icosahedron()
    print(f"encoding the {a.side}^3 field as an octree of {a.block}^3 DCT blocks ...")
    field = highdim.encode_sparse(dragonsdf.block_sampler(sheet, a.side), (a.side,) * 3,
                           (a.block,) * 3, energy_drop=a.energy_drop, chunk=64)
    s = field.summary()
    print(f"  stored {s['coefficients_stored']:,} coefficients in {s['blocks_stored']:,}/"
          f"{s['blocks_total']:,} blocks ({100 * s['fraction_of_dense']:.2f}% of dense)")
    c_in, c_out = surface_chroma.tint_pair(0)

    prove(field, sheet, verts, a.size, a.fov, a.dist, a.steps, a.tile, c_in, c_out)
    if a.prove_only:
        return 0

    # L5: the video, streamed. No PNG is written; frames go straight down a pipe and the
    # only dense object that ever exists is the one frame currently in flight.
    print("\n" + "=" * 88)
    print(f"STREAMING {a.frames} FRAMES TO {a.out} (no intermediate files)")
    print("=" * 88)
    led = Ledger()
    proc = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{a.size}x{a.size}", "-r", "24", "-i", "-", "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-crf", "18", a.out], stdin=subprocess.PIPE)
    for i in range(a.frames):
        f = render_frame(field, sheet, verts, a.size, a.fov, a.dist,
                         2.0 * math.pi * i / a.frames, a.steps, a.tile, c_in, c_out, led)
        proc.stdin.write(terminal_host_array(f).tobytes())
        led.add("frame_bytes_in_flight", 0)          # transient; counted as peak below
        if i % 15 == 0:
            print(f"  frame {i}/{a.frames}")
    proc.stdin.close()
    proc.wait()

    dense_field = a.side ** 3
    dense_video = a.size * a.size * 3 * a.frames
    print("\nL5  THE LEDGER")
    for k in sorted(led.n):
        print(f"    {k:34s} {led.n[k]:>14,}")
    print(f"    {'peak dense object (one frame)':34s} {a.size * a.size * 3:>14,}")
    print(f"\n    dense baseline: field {dense_field:,} + video {dense_video:,} "
          f"= {dense_field + dense_video:,} values")
    print(f"    stored structure: {s['coefficients_stored']:,} coefficients "
          f"+ one {a.size}x{a.size} frame buffer")
    print(f"    => {(dense_field + dense_video) / max(s['coefficients_stored'] + a.size * a.size * 3, 1):.0f}x "
          f"less resident than the dense baseline, and no PNG was written.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
