#!/usr/bin/env python
# dragonspiral.py -- the Heighway dragon, rolled into a spiral inside the unit sphere, and
# the icosahedron it tints.
#
# GEOMETRY ONLY. This module knows nothing about colour, wavelets or rendering. It produces
# a 3-D polyline and a triangle soup, and both are described by their vertices -- there is
# no grid anywhere in this file and no place one could be introduced. That is the point:
# a 3-D scene is a set of primitives, and the only sampled grid in the entire pipeline is
# the 2-D output image, which is where every real graphics API also puts it.

import math

import torch

PHI = (1.0 + 5.0 ** 0.5) / 2.0


# ---- the dragon ----------------------------------------------------------------------
def dragon_turns(order):
    """the Heighway turn sequence, +1 left / -1 right, for 2**order - 1 turns.

    Derived from the binary trick rather than by string rewriting: for step i, strip the
    low set bit and look at the next bit. Exact, allocation-free, and it does not build the
    2**order-character L-system string that the rewriting form does."""
    n = (1 << order) - 1
    i = torch.arange(1, n + 1, dtype=torch.int64)
    low = i & (-i)                       # lowest set bit
    return torch.where(((i // low) % 4) == 1, 1, -1)


def dragon_points(order):
    """[2**order + 1, 2] float64 vertices of the Heighway dragon, unit-length segments."""
    turns = dragon_turns(order)
    heading = torch.zeros(turns.numel() + 1, dtype=torch.int64)
    heading[1:] = torch.cumsum(turns, dim=0)
    ang = heading.to(torch.float64) * (math.pi / 2.0)
    step = torch.stack([torch.cos(ang), torch.sin(ang)], dim=1)
    pts = torch.zeros(step.shape[0] + 1, 2, dtype=torch.float64)
    pts[1:] = torch.cumsum(step, dim=0)
    return pts


# ---- the roll ------------------------------------------------------------------------
def spiral_roll(pts2, turns=3.5, shell=0.87, amp=0.135, radius=0.999):
    """[n,2] planar dragon -> [n,3] inside the unit sphere, riding a spherical spiral.

    A SWISS ROLL WAS THE FIRST ATTEMPT AND IT WAS WRONG, for a reason worth keeping: rolling
    the plane about z fills the VOLUME, and the icosahedron's surface only occupies the thin
    shell between its inradius (0.795) and its circumradius (1.0). Almost the whole curve
    ended up buried inside, tinting nothing -- measured, the curve spanned radius 0.32..0.95
    against a shell that starts at 0.795.

    So the centreline is a SPHERICAL spiral at radius `shell`, winding `turns` times while
    sweeping pole to pole, and the dragon rides it as a ribbon: the curve's own planar
    coordinates displace it radially and binormally by up to `amp`. The dragon's
    self-similar structure is preserved -- it is a wobble on the ribbon, not a modulation
    that flattens it -- and the whole curve now straddles the shell it is supposed to tint.

    Note the ribbon is parameterised by INDEX along the dragon, not by one of its planar
    axes: the dragon doubles back on itself, so a planar axis is not monotonic in arc length
    and using one would make the curve leap along the spiral instead of travelling it."""
    n = pts2.shape[0]
    s = torch.linspace(0.0, 1.0, n, dtype=torch.float64)

    # the centreline: pole to pole once, around `turns` times.
    phi = s * math.pi
    theta = s * turns * 2.0 * math.pi
    unit = torch.stack([torch.sin(phi) * torch.cos(theta),
                        torch.sin(phi) * torch.sin(theta),
                        torch.cos(phi)], dim=1)
    centre = shell * unit

    # a frame that rides it: radial outward, and the binormal of the travel direction.
    tangent = torch.zeros_like(centre)
    tangent[1:-1] = centre[2:] - centre[:-2]
    tangent[0], tangent[-1] = centre[1] - centre[0], centre[-1] - centre[-2]
    tangent = tangent / tangent.norm(dim=1, keepdim=True).clamp(min=1e-12)
    binormal = torch.cross(tangent, unit, dim=1)
    binormal = binormal / binormal.norm(dim=1, keepdim=True).clamp(min=1e-12)

    # the dragon itself, centred and scaled to [-1, 1] on each planar axis
    d = pts2 - pts2.mean(dim=0)
    d = d / d.abs().max(dim=0).values.clamp(min=1e-12)

    out = centre + amp * (d[:, 0:1] * binormal + d[:, 1:2] * unit)
    far = out.norm(dim=1).max()
    if float(far) > radius:
        out = out * (radius / far)
    assert float(out.norm(dim=1).max()) <= radius + 1e-9, "the curve left the unit sphere"
    return out


def dragon_spiral(order=11, **kw):
    return spiral_roll(dragon_points(order), **kw)


# ---- the icosahedron -----------------------------------------------------------------
def icosahedron():
    """(vertices [12,3] on the unit sphere, faces [20,3] int64) with outward winding."""
    raw = []
    for s1 in (-1.0, 1.0):
        for s2 in (-1.0, 1.0):
            raw += [(0.0, s1, s2 * PHI), (s1, s2 * PHI, 0.0), (s1 * PHI, 0.0, s2)]
    v = torch.tensor(sorted(set(raw)), dtype=torch.float64)
    v = v / v.norm(dim=1, keepdim=True)

    # faces by adjacency: on an icosahedron every vertex has exactly five neighbours at the
    # minimum edge length, and every triangle of mutual neighbours is a face. Deriving them
    # this way means no hand-typed index table can be subtly wrong.
    d = torch.cdist(v, v)
    edge = d[d > 1e-9].min()
    adj = (d < edge * 1.10) & (d > 1e-9)
    faces = []
    for i in range(12):
        for j in range(i + 1, 12):
            if not adj[i, j]:
                continue
            for k in range(j + 1, 12):
                if adj[i, k] and adj[j, k]:
                    tri = torch.stack([v[i], v[j], v[k]])
                    # outward winding: the normal must point away from the origin
                    n = torch.cross(tri[1] - tri[0], tri[2] - tri[0], dim=0)
                    faces.append((i, j, k) if float(n @ tri.mean(0)) > 0 else (i, k, j))
    assert len(faces) == 20, f"expected 20 faces, derived {len(faces)}"
    return v.to(torch.float32), torch.tensor(faces, dtype=torch.int64)


def face_points(v, f, a, b):
    """barycentric (a, b) on face f -> [.., 3] points. a + b <= 1 is inside the triangle."""
    p0, p1, p2 = v[f[0]], v[f[1]], v[f[2]]
    return (p0[None, :] + a[..., None] * (p1 - p0)[None, :]
            + b[..., None] * (p2 - p0)[None, :])


# ---- distance to the curve -----------------------------------------------------------
def segment_distance(points, poly, chunk=4096):
    """[n,3] points, [m,3] polyline -> (distance [n], nearest-point radius [n]).

    Point-to-SEGMENT, not point-to-vertex: a polyline sampled coarsely relative to the band
    width would otherwise show the band beading up around the vertices, and the dragon's
    segments are long compared to a 0.1 band.

    Chunked over points because the full [n, m] pair matrix is the one dense thing this
    pipeline could accidentally allocate, and at 80k points against 2k segments it is 160M
    entries per channel."""
    a, b = poly[:-1], poly[1:]
    ab = b - a
    denom = (ab * ab).sum(dim=1).clamp(min=1e-12)
    best = torch.full((points.shape[0],), float("inf"))
    best_r = torch.zeros(points.shape[0])
    for lo in range(0, points.shape[0], chunk):
        p = points[lo:lo + chunk]
        ap = p[:, None, :] - a[None, :, :]
        t = ((ap * ab[None, :, :]).sum(dim=2) / denom[None, :]).clamp(0.0, 1.0)
        closest = a[None, :, :] + t[..., None] * ab[None, :, :]
        d = (p[:, None, :] - closest).norm(dim=2)
        dmin, idx = d.min(dim=1)
        best[lo:lo + chunk] = dmin
        best_r[lo:lo + chunk] = closest.gather(
            1, idx[:, None, None].expand(-1, 1, 3)).squeeze(1).norm(dim=1)
    return best, best_r


if __name__ == "__main__":
    v, f = icosahedron()
    curve = dragon_spiral(order=11).to(torch.float32)
    print(f"icosahedron: {v.shape[0]} vertices, {f.shape[0]} faces, "
          f"circumradius {float(v.norm(dim=1).mean()):.4f}")
    print(f"dragon spiral: {curve.shape[0]} points, "
          f"radius {float(curve.norm(dim=1).min()):.3f}..{float(curve.norm(dim=1).max()):.3f}")
    seg = (curve[1:] - curve[:-1]).norm(dim=1)
    print(f"segment length: {float(seg.min()):.5f}..{float(seg.max()):.5f} "
          f"(band half-width is 0.1, so segments are short relative to it)")
    d, r = segment_distance(v, curve)
    print(f"vertex-to-curve distance: {float(d.min()):.3f}..{float(d.max()):.3f}")

    # coverage: how much of the icosahedron surface is actually within the 0.1 band?
    import itertools
    g = torch.linspace(0.02, 0.98, 40, dtype=torch.float32)
    aa, bb = torch.meshgrid(g, g, indexing="ij")
    m = (aa + bb) <= 1.0
    pts = torch.cat([face_points(v, f[i], aa[m], bb[m]) for i in range(f.shape[0])])
    dd, rr = segment_distance(pts, curve)
    band = dd < 0.1
    inside = band & (pts.norm(dim=1) < rr)
    print(f"surface radius: {float(pts.norm(dim=1).min()):.3f}"
          f"..{float(pts.norm(dim=1).max()):.3f}   (inradius..circumradius)")
    print(f"surface within the 0.1 band: {100.0 * band.float().mean():.1f}%   "
          f"of which radially inside {100.0 * inside.float().sum() / band.float().sum():.1f}%")
