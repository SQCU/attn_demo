#!/usr/bin/env python
# dragonsdf.py -- the SDF that CONSTRUCTS the volumetric texture inside the icosahedron.
#
# ============================================================================================
# THE CONSTRUCTION
# ============================================================================================
#
# The dragon is 2-D LOCALLY: it is a sheet, not a wire. That sheet is the dragon's own plane
# ROLLED ABOUT z -- a swiss roll -- so the manifold spirals and the icosahedron's volume cuts
# it at many depths. The sheet's radius is crinkled by the dragon's own 2-D distance field,
# so the surface carries the fractal rather than merely being a smooth spiral.
#
# (A swiss roll was tried and rejected once, for the CURVE, because it filled the volume.
# For a SHEET filling the volume is the entire point, and rejecting it there was the error.)
#
#     sheet(u, v) : theta = u * turns * 2pi
#                   radius = r0 + (r1 - r0) * u + amp * crinkle(u, v)
#                   z      = height * (v - 1/2)
#
#     sdf(p)      : rho - radius(u*, v)  for the winding u* whose arm is nearest p
#
# THE SIGN IS THE INSIDE/OUTSIDE OF THE PERIMETER. It is one signed field, not two distance
# tests: sdf < 0 is radially within the sheet, sdf > 0 is radially beyond it, and |sdf| < band
# is the shell that gets tinted. Chroma AND the pbr material are both functions of this one
# number, which is what "a signed distance field as a constructor for the volumetric texture"
# means.
#
# INVERSION IS ANALYTIC, not a search. A point's azimuth names its winding up to a multiple
# of 2pi, so there are only `turns`+1 candidate arms and the nearest is picked among them.
# There is no marching and no grid.

import math

import torch

from src.data.sources import dragonspiral as G

BAND = 0.10          # the specified shell half-thickness
SOFT = 0.022         # falloff, so the shell edge is not a staircase at any resolution
TURNS = 2.0
R0, R1 = 0.10, 0.99  # the roll spans nearly the whole radius, so consecutive arms sit
                    # 0.445 apart -- wider than the 0.2-thick shell, so there is
                    # clear glass between them. At 3 turns the arms were 0.24 apart and
                    # 83% of the radial range was tinted: a solid that is almost entirely
                    # shell has no interior to see through, which defeats the translucency.
HEIGHT = 1.70        # z extent of the sheet
AMP = 0.085          # how far the dragon's own field crinkles the arm radius
INRADIUS = 0.7946544722917661        # of a unit-circumradius icosahedron


def _dragon_uv(order=10):
    """the dragon polyline mapped into the unit square, as the sheet's crinkle source."""
    p = G.dragon_points(order).to(torch.float32)
    p = p - p.min(dim=0).values
    return p / p.max(dim=0).values.clamp(min=1e-9)


class DragonSheet:
    def __init__(self, order=10, turns=TURNS, amp=AMP, chunk=200000):
        self.uv = _dragon_uv(order)
        self.seg_a = self.uv[:-1]
        self.seg_b = self.uv[1:]
        self.ab = self.seg_b - self.seg_a
        self.denom = (self.ab * self.ab).sum(dim=1).clamp(min=1e-12)
        self.turns, self.amp, self.chunk = turns, amp, chunk
        v, f = G.icosahedron()
        n = v[f].mean(dim=1)
        self.planes = n / n.norm(dim=1, keepdim=True)     # [20,3] outward face normals

    def crinkle(self, uv):
        """[n,2] in the unit square -> [n] in [-1, 1]: +1 on the dragon, -1 far from it.

        Point-to-segment against the dragon polyline. This is the ONLY place the fractal
        enters, and it enters as a modulation of the sheet's radius -- so the sheet is
        crinkled by the dragon rather than being a smooth spiral with a dragon drawn on it."""
        out = torch.empty(uv.shape[0], device=uv.device)
        for lo in range(0, uv.shape[0], self.chunk):
            p = uv[lo:lo + self.chunk]
            ap = p[:, None, :] - self.seg_a[None, :, :]
            t = ((ap * self.ab[None, :, :]).sum(dim=2) / self.denom[None, :]).clamp(0, 1)
            close = self.seg_a[None, :, :] + t[..., None] * self.ab[None, :, :]
            out[lo:lo + self.chunk] = (p[:, None, :] - close).norm(dim=2).min(dim=1).values
        return 1.0 - 2.0 * (out / 0.045).clamp(0.0, 1.0)

    def sdf(self, p):
        """[n,3] world points -> [n] signed distance to the rolled sheet.

        Negative is radially inside the arm, positive radially outside. The nearest arm is
        chosen among the `turns`+1 windings the azimuth admits -- an exact enumeration, so
        no iteration and no ambiguity about which sheet is 'the' one."""
        rho = p[:, :2].norm(dim=1)
        theta = torch.atan2(p[:, 1], p[:, 0]) % (2.0 * math.pi)
        v = (p[:, 2] / HEIGHT + 0.5).clamp(0.0, 1.0)

        best = torch.full((p.shape[0],), float("inf"), device=p.device)
        for m in range(int(math.ceil(self.turns)) + 1):
            u = (theta + 2.0 * math.pi * m) / (self.turns * 2.0 * math.pi)
            live = (u >= 0.0) & (u <= 1.0)
            if not live.any():
                continue
            uu = u.clamp(0.0, 1.0)
            radius = R0 + (R1 - R0) * uu + self.amp * self.crinkle(
                torch.stack([uu, v], dim=1))
            cand = torch.where(live, rho - radius, torch.full_like(rho, float("inf")))
            best = torch.where(cand.abs() < best.abs(), cand, best)
        return torch.where(torch.isfinite(best), best, rho - R1)

    def inside_solid(self, p):
        """convex-polyhedron test: inside iff on the inner side of all 20 face planes."""
        return ((p @ self.planes.T) <= INRADIUS).all(dim=1)

    def texture(self, p):
        """[n,3] -> [n] the SIGNED COVERAGE in [-1,1]: the whole volumetric texture.

        magnitude = how deep in the shell, sign = which side of the perimeter. One scalar,
        because chroma and roughness are both functions of it and storing them separately
        would be storing the same information three times."""
        s = self.sdf(p)
        cover = ((BAND - s.abs()) / SOFT).clamp(0.0, 1.0)
        return torch.sign(s) * cover * self.inside_solid(p).to(p.dtype)


def block_sampler(sheet, side, extent=1.0):
    """-> sampler(origin, block) for highdim.encode, in world coords over [-extent, extent]^3.

    The grid is a COORDINATE SYSTEM. This closure converts block-local indices to world
    points and evaluates the SDF there; nothing ever holds the whole grid."""
    def sampler(origin, block):
        axes = [(torch.arange(block[d], dtype=torch.float32) + origin[d] + 0.5) / side
                for d in range(3)]
        gz, gy, gx = torch.meshgrid(*axes, indexing="ij")
        p = torch.stack([gz.reshape(-1), gy.reshape(-1), gx.reshape(-1)], dim=1)
        p = (p * 2.0 - 1.0) * extent
        return sheet.texture(p).reshape(*block)
    return sampler


def block_sampler_4d(sheet, side, frames, extent=1.0, spin=1.0):
    """the k=4 case: the same volume over TIME, as one 4-D field.

    Time enters as a rotation of the sheet about z, which is a rigid motion of the same
    fractal -- so the 4-D content is a 3-D moving boundary, and its support should scale
    like N**3 against an N**4 grid."""
    def sampler(origin, block):
        at = [(torch.arange(block[d], dtype=torch.float32) + origin[d] + 0.5)
              for d in range(4)]
        tt, gz, gy, gx = torch.meshgrid(*at, indexing="ij")
        p = torch.stack([gz.reshape(-1) / side, gy.reshape(-1) / side,
                         gx.reshape(-1) / side], dim=1)
        p = (p * 2.0 - 1.0) * extent
        ang = (tt.reshape(-1) / frames) * spin * 2.0 * math.pi
        c, s = torch.cos(ang), torch.sin(ang)
        q = torch.stack([c * p[:, 0] - s * p[:, 1], s * p[:, 0] + c * p[:, 1], p[:, 2]],
                        dim=1)
        return sheet.texture(q).reshape(*block)
    return sampler


if __name__ == "__main__":
    sheet = DragonSheet()
    g = torch.linspace(-1, 1, 48)
    zz, yy, xx = torch.meshgrid(g, g, g, indexing="ij")
    p = torch.stack([zz.reshape(-1), yy.reshape(-1), xx.reshape(-1)], dim=1)
    s = sheet.sdf(p)
    t = sheet.texture(p)
    ins = sheet.inside_solid(p)
    print(f"sdf range        {float(s.min()):+.3f} .. {float(s.max()):+.3f}")
    print(f"inside the solid {100.0 * ins.float().mean():.1f}% of the sampled box")
    shell = (t != 0)
    print(f"tinted shell     {100.0 * shell.float().mean():.1f}% of the box, "
          f"{100.0 * shell.float().sum() / ins.float().sum():.1f}% of the solid")
    print(f"  of the shell: {100.0 * (t < 0).float().sum() / shell.float().sum():.1f}% "
          f"radially inside (one colour), rest outside (the contrasting one)")
