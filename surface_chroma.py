#!/usr/bin/env python
# surface_chroma.py -- the chroma field on the icosahedron, as WAVELET COEFFICIENTS.
#
# THERE IS NO 3-D RASTER HERE AND THERE CANNOT BE ONE. The tint is a function on a
# 2-manifold -- the icosahedron's surface -- so it is stored as a function on that manifold:
# one CDF 9/7 coefficient plane per face, sparsified to a support. A voxel grid would be a
# 3-D sampling of a 2-D object, which is not how any graphics API has ever presented a view
# into a 3-D scene, and the absurdity only grows for a 2-D view of a 4-D structure (a 3-D
# scene over time): nobody materialises those either.
#
# WHAT IS SAMPLED, exactly: a 2-D (a, b) barycentric grid per face, at authoring time only,
# so the DWT has something to transform. What is KEPT is the sparse coefficient support.
# What is SAMPLED AT RENDER TIME is the 2-D output image -- one grid, at the end, where
# every real renderer puts it.
#
# THE MORTCODER CONNECTION. The Mallat plane is tiled into blocks and those blocks are
# serialized in Morton order. `support_runs()` measures what that buys: the retained support
# forms far fewer contiguous runs under Z-order than under raster order, because a wavelet
# support is spatially clustered and Morton order is the traversal that knows it.

import math

import torch

import dragonspiral as G
import mortcoder
from src.data import wavelets

BAND = 0.10          # the tint reaches this far from the curve, as specified
SOFT = 0.025         # falloff width, so the band edge is not a staircase on the output grid


def tint_pair(index):
    """a contrasting pair per render, in linear RGB. Complementary hues at equal lightness,
    so neither band wins on luminance alone and the distinction survives a greyscale eye
    only as hue -- which is the same contract arm 2 of the page corpus carries."""
    h = (index * 0.61803398875) % 1.0
    a = torch.tensor([0.5 + 0.5 * math.cos(2 * math.pi * h),
                      0.5 + 0.5 * math.cos(2 * math.pi * (h + 1 / 3)),
                      0.5 + 0.5 * math.cos(2 * math.pi * (h + 2 / 3))])
    b = torch.tensor([0.5 + 0.5 * math.cos(2 * math.pi * (h + 0.5)),
                      0.5 + 0.5 * math.cos(2 * math.pi * (h + 0.5 + 1 / 3)),
                      0.5 + 0.5 * math.cos(2 * math.pi * (h + 0.5 + 2 / 3))])
    return a, b


def face_field(v, face, curve, n, colour_in, colour_out):
    """-> [4, n, n] RGBA on one face's (a, b) square. a + b > 1 is outside the triangle."""
    g = (torch.arange(n, dtype=torch.float32) + 0.5) / n
    aa, bb = torch.meshgrid(g, g, indexing="ij")
    inside_tri = (aa + bb) <= 1.0
    pts = G.face_points(v, face, aa.reshape(-1), bb.reshape(-1))
    d, r_near = G.segment_distance(pts, curve)

    # radially INSIDE the curve or radially OUTSIDE it: the two sides of the perimeter.
    radially_inside = pts.norm(dim=1) < r_near
    cover = ((BAND - d) / SOFT).clamp(0.0, 1.0)

    rgb = torch.where(radially_inside[:, None], colour_in[None, :], colour_out[None, :])
    out = torch.cat([rgb, cover[:, None]], dim=1).reshape(n, n, 4).permute(2, 0, 1)
    return out * inside_tri[None, :, :].to(out.dtype)


def encode_face(field, levels, keep, block=(8, 8)):
    """[4,n,n] -> (sparse coefficient record, stats). The record IS the render."""
    bands = wavelets.wavedec2(field, levels=levels)
    plane = wavelets.to_mallat(bands)                       # [4, n, n] coefficient plane

    flat = plane.abs().reshape(-1)
    k = max(1, int(round(keep * flat.numel())))
    thresh = torch.topk(flat, k, largest=True).values.min()
    mask = plane.abs() >= thresh

    # the mortcoder wants the tiled axes leading; channels ride along as a tail.
    hw_first = plane.permute(1, 2, 0).contiguous()          # [n, n, 4]
    blocks, grid = mortcoder.tile(hw_first, block)           # [nb, 8, 8, 4] in Z-order
    mblocks, _ = mortcoder.tile(mask.permute(1, 2, 0).contiguous(), block)

    kept = blocks * mblocks
    rec = {"blocks": kept.to(torch.float32), "grid": grid, "block": block,
           "levels": levels, "shape": tuple(plane.shape)}
    stats = {"coefficients": int(plane.numel()), "retained": int(mask.sum()),
             "blocks": int(blocks.shape[0]),
             "occupied_blocks": int((mblocks.reshape(mblocks.shape[0], -1)
                                     .any(dim=1)).sum())}
    return rec, stats, mask


def decode_face(rec):
    """sparse coefficient record -> [4,n,n] field. The only synthesis in the pipeline."""
    plane = mortcoder.untile(rec["blocks"], rec["grid"], rec["block"])
    plane = plane.permute(2, 0, 1).contiguous()
    bands = wavelets.from_mallat(plane, levels=rec["levels"])
    return wavelets.waverec2(bands)


def support_runs(mask, block=(8, 8)):
    """how many CONTIGUOUS RUNS the retained support forms, raster order vs Morton order.

    This is the whole argument for the mortcoder in one number. A wavelet support is
    spatially clustered; raster order cuts every cluster once per row, Z-order does not."""
    occ2d = mask.any(dim=0)                                  # [n, n]
    raster = occ2d.reshape(-1)
    blocks, grid = mortcoder.tile(occ2d[:, :, None], block)
    morton = blocks.reshape(blocks.shape[0], -1).any(dim=1)

    def runs(x):
        x = x.to(torch.int8)
        return int((x[1:] > x[:-1]).sum() + (x[0] > 0))

    return {"raster_cells": int(raster.numel()), "raster_runs": runs(raster),
            "morton_blocks": int(morton.numel()), "morton_runs": runs(morton)}


def build(n=64, levels=5, keep=0.08, order=11, palette=0, block=(8, 8)):
    """the whole scene as coefficients. Returns (per-face records, stats)."""
    v, f = G.icosahedron()
    curve = G.dragon_spiral(order=order).to(torch.float32)
    c_in, c_out = tint_pair(palette)

    recs, agg = [], {"coefficients": 0, "retained": 0, "blocks": 0, "occupied_blocks": 0}
    run_agg = {"raster_runs": 0, "morton_runs": 0, "raster_cells": 0, "morton_blocks": 0}
    for i in range(f.shape[0]):
        field = face_field(v, f[i], curve, n, c_in, c_out)
        rec, st, mask = encode_face(field, levels, keep, block)
        recs.append(rec)
        for k in agg:
            agg[k] += st[k]
        for k, x in support_runs(mask, block).items():
            run_agg[k] += x
    return {"faces": recs, "vertices": v, "indices": f, "curve": curve,
            "colour_in": c_in, "colour_out": c_out}, agg, run_agg


if __name__ == "__main__":
    scene, agg, runs = build()
    v = scene["vertices"]
    print(f"scene: {scene['indices'].shape[0]} faces, curve of "
          f"{scene['curve'].shape[0]} points")
    print(f"coefficients: {agg['coefficients']:,} total, {agg['retained']:,} retained "
          f"({100.0 * agg['retained'] / agg['coefficients']:.1f}%)")
    print(f"blocks: {agg['occupied_blocks']:,} of {agg['blocks']:,} carry any support "
          f"({100.0 * agg['occupied_blocks'] / agg['blocks']:.1f}%)")
    print(f"\nwhy Morton: the retained support forms")
    print(f"  {runs['raster_runs']:,} runs over {runs['raster_cells']:,} raster cells")
    print(f"  {runs['morton_runs']:,} runs over {runs['morton_blocks']:,} Morton blocks")
    print(f"  -> {runs['raster_runs'] / max(runs['morton_runs'], 1):.1f}x fewer runs to "
          f"address the same support")

    err = []
    for i, rec in enumerate(scene["faces"]):
        field = face_field(v, scene["indices"][i], scene["curve"], 64,
                           scene["colour_in"], scene["colour_out"])
        err.append((decode_face(rec) - field).abs().max())
    print(f"\nsparse round trip: max |err| over 20 faces "
          f"{float(torch.stack(err).max()):.4f} (RGBA in [0,1])")
