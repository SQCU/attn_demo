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
