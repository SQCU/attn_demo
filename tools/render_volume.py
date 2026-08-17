#!/usr/bin/env python
# render_volume.py -- a 2-D view of the 3-D volumetric texture, decoded from the octree.
#
# WHAT IS DIFFERENT FROM THE SURFACE RENDER. That one painted 20 flat textures on the shell,
# so a ray met exactly two of them and the "depth" was an occlusion between two layers. Here
# the tint is a REGION OF THE SOLID: a ray enters the icosahedron, marches through the
# interior, and accumulates whatever shells it passes through. A near arm of the spiral
# occludes a far one because it is actually in front of it, and turning the object walks the
# camera through the roll.
#
# NOTHING IS MATERIALISED. The field is an octree of DCT blocks; `CodeField.sample` decodes
# only the blocks the marched points land in, and reports how many that was. The dense grid
# the structure describes is never built -- not to encode it, not to render it. The frame
# prints the count so the claim is checkable rather than decorative.

import argparse
import math
import os
import struct
import subprocess
import sys
import zlib

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.terminal_host import terminal_host_array  # noqa: E402
import dragonsdf                                                        # noqa: E402
import highdim                                                          # noqa: E402
import surface_chroma                                                   # noqa: E402

DENSITY = 17.0       # extinction per unit length at full coverage: low enough that the far
                     # arms of the roll still come through the near ones
ROUGH_TINT = 0.80    # the enhued region is matte
ROUGH_EDGE = 0.16    # ... and its outer skin, where the gradient is strong, is polished
BUMP_EPS = 0.012     # world-space step for the central-difference normal
F0 = 0.06
AMBIENT = 0.16
EXPOSURE = 1.5
BG = torch.tensor([0.028, 0.032, 0.042])
LIGHTS = (
    (torch.tensor([0.42, 0.76, 0.50]), torch.tensor([1.00, 0.96, 0.90]), 1.00),
    (torch.tensor([-0.72, -0.18, -0.32]), torch.tensor([0.40, 0.62, 1.00]), 0.60),
)


def _unit(x, dim=-1):
    return x / x.norm(dim=dim, keepdim=True).clamp(min=1e-9)


def yaw(angle):
    c, s = math.cos(angle), math.sin(angle)
    return torch.tensor([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rays(size, fov_deg, dist):
    g = (torch.arange(size, dtype=torch.float32) + 0.5) / size * 2.0 - 1.0
    yy, xx = torch.meshgrid(-g, g, indexing="ij")
    scale = math.tan(math.radians(fov_deg) * 0.5)
    d = _unit(torch.stack([xx * scale, yy * scale, -torch.ones_like(xx)], dim=-1
                          ).reshape(-1, 3))
    o = torch.tensor([0.0, 0.0, dist]).expand(d.shape[0], 3)
    return o, d


def clip_convex(o, d, planes, offset):
    """entry/exit parameters of a ray against a convex polyhedron -> (t0, t1, hit).

    A convex solid is an intersection of half-spaces, so the entry is the LAST plane the ray
    crosses inward and the exit is the FIRST it crosses outward. No triangle test is needed
    and no ordering of faces has to be maintained."""
    num = offset - o @ planes.T                       # [P, F]
    den = d @ planes.T
    t = num / torch.where(den.abs() < 1e-9, torch.full_like(den, 1e-9), den)
    entering = den < 0
    t0 = torch.where(entering, t, torch.full_like(t, -math.inf)).max(dim=1).values
    t1 = torch.where(~entering, t, torch.full_like(t, math.inf)).min(dim=1).values
    outside = ((num < 0) & (den.abs() < 1e-9)).any(dim=1)
    return t0.clamp(min=0.0), t1, (t1 > t0.clamp(min=0.0)) & ~outside


def shade(value, grad, view, colour_in, colour_out):
    """the SDF's own value and gradient -> lit colour and extinction, per marched sample.

    Chroma comes from the SIGN, roughness from the MAGNITUDE, and the normal from the
    GRADIENT -- all three off one scalar field, which is what makes it a constructor for the
    material rather than a mask that colour was painted through."""
    mag = value.abs()
    albedo = torch.where((value < 0)[..., None], colour_in, colour_out)
    n = _unit(-grad, dim=-1)

    # the shell's skin is where the field changes fastest; its interior is uniform. So the
    # gradient magnitude IS the roughness map: polished at the boundary, matte in the body.
    edge = (grad.norm(dim=-1) / 6.0).clamp(0.0, 1.0)
    rough = (ROUGH_TINT + (ROUGH_EDGE - ROUGH_TINT) * edge).clamp(0.04, 1.0)
    a2 = (rough * rough) ** 2
    nv = (n * view).sum(dim=-1).abs().clamp(min=1e-3)

    lit = torch.zeros_like(albedo)
    for ldir, lcol, gain in LIGHTS:
        L = _unit(ldir)
        H = _unit(L + view, dim=-1)
        nl = (n * L).sum(dim=-1).abs()
        nh = (n * H).sum(dim=-1).clamp(min=0.0)
        vh = (view * H).sum(dim=-1).clamp(min=0.0)
        dterm = a2 / (math.pi * ((nh * nh) * (a2 - 1.0) + 1.0) ** 2).clamp(min=1e-9)
        fterm = F0 + (1.0 - F0) * (1.0 - vh) ** 5
        kg = rough * rough * 0.5
        gterm = (nl / (nl * (1 - kg) + kg).clamp(min=1e-6)) * \
                (nv / (nv * (1 - kg) + kg).clamp(min=1e-6))
        spec = (dterm * fterm * gterm / (4.0 * nl.clamp(min=1e-3) * nv)).clamp(0.0, 6.0)
        lit = lit + gain * lcol * (albedo * nl[..., None] + spec[..., None])
    return (EXPOSURE * (lit + AMBIENT * albedo)).clamp(0.0, 1.0), mag * DENSITY


def render(field, sheet, size, fov, dist, angle, steps, colour_in, colour_out):
    o, d = rays(size, fov, dist)
    rot = yaw(-angle)                       # rotate the RAYS instead of the field, so the
    o, d = o @ rot.T, d @ rot.T             # octree is built once and never re-encoded
    t0, t1, hit = clip_convex(o, d, sheet.planes, dragonsdf.INRADIUS)
    idx = hit.nonzero(as_tuple=True)[0]
    out = BG.expand(o.shape[0], 3).clone()
    if idx.numel() == 0:
        return out.reshape(size, size, 3), 0

    o, d, t0, t1 = o[idx], d[idx], t0[idx], t1[idx]
    frac = (torch.arange(steps, dtype=torch.float32) + 0.5) / steps
    tt = t0[:, None] + (t1 - t0)[:, None] * frac[None, :]
    dt = ((t1 - t0) / steps)[:, None].expand(-1, steps)
    pts = o[:, None, :] + d[:, None, :] * tt[..., None]

    def look(p):
        # world [-1,1]^3 -> the field's unit cube, then sample the octree
        u = (p.reshape(-1, 3) * 0.5 + 0.5).clamp(0.0, 1.0 - 1e-6)
        v, touched = field.sample(u)
        return v.reshape(p.shape[:-1]), touched

    value, touched = look(pts)
    live = value.abs() > 1e-3

    # THE GRADIENT IS ONLY COMPUTED WHERE THERE IS SOMETHING TO SHADE. Six extra samples per
    # marched point would be six times the work for a volume that is 41% shell and mostly
    # empty along any given ray; restricting to live samples is the difference between a
    # frame in seconds and a frame in minutes.
    grad = torch.zeros(*value.shape, 3)
    if live.any():
        lp = pts[live]
        g = []
        for ax in range(3):
            e = torch.zeros(3)
            e[ax] = BUMP_EPS
            gp, _ = look(lp + e)
            gm, _ = look(lp - e)
            g.append((gp - gm) / (2.0 * BUMP_EPS))
        grad[live] = torch.stack(g, dim=-1)

    view = -d[:, None, :].expand(-1, steps, -1)
    colour, sigma = shade(value, grad, view, colour_in, colour_out)
    alpha = 1.0 - torch.exp(-sigma * dt)

    acc = torch.zeros(idx.numel(), 3)
    trans = torch.ones(idx.numel(), 1)
    for s in range(steps):                              # front to back along the ray
        a = alpha[:, s:s + 1]
        acc = acc + trans * a * colour[:, s]
        trans = trans * (1.0 - a)
    out[idx] = acc + trans * BG
    return out.clamp(0, 1).reshape(size, size, 3), touched


def write_png(path, arr):
    h, w, _ = arr.shape
    raw = b"".join(b"\x00" + arr[y].tobytes() for y in range(h))

    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    with open(path, "wb") as fh:
        fh.write(b"\x89PNG\r\n\x1a\n"
                 + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                 + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", type=int, default=128)
    ap.add_argument("--block", type=int, default=8)
    ap.add_argument("--energy_drop", type=float, default=0.02)
    ap.add_argument("--frames", type=int, default=96)
    ap.add_argument("--size", type=int, default=440)
    ap.add_argument("--steps", type=int, default=56)
    ap.add_argument("--fov", type=float, default=40.0)
    ap.add_argument("--dist", type=float, default=3.4)
    ap.add_argument("--palette", type=int, default=0)
    ap.add_argument("--out", default="figures/dragon_volume")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    sheet = dragonsdf.DragonSheet()
    print(f"encoding the {a.side}^3 field as an octree of {a.block}^3 DCT blocks ...")
    field = highdim.encode_sparse(dragonsdf.block_sampler(sheet, a.side),
                           (a.side,) * 3, (a.block,) * 3,
                           energy_drop=a.energy_drop, chunk=64)
    s = field.summary()
    print(f"  dense would be {s['dense_values']:,} values; stored "
          f"{s['coefficients_stored']:,} coefficients in {s['blocks_stored']:,} of "
          f"{s['blocks_total']:,} blocks  ({100 * s['fraction_of_dense']:.2f}% of dense, "
          f"{s['energy_kept']:.3f} energy)")

    c_in, c_out = surface_chroma.tint_pair(a.palette)
    for i in range(a.frames):
        img, touched = render(field, sheet, a.size, a.fov, a.dist,
                              2.0 * math.pi * i / a.frames, a.steps, c_in, c_out)
        write_png(os.path.join(a.out, f"f{i:04d}.png"),
                  terminal_host_array((img * 255.0).to(torch.uint8)))
        if i % 12 == 0:
            print(f"  frame {i}/{a.frames}: decoded {touched:,} of "
                  f"{s['blocks_total']:,} blocks")

    mp4 = os.path.join(a.out, "volume.mp4")
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "24",
                        "-i", os.path.join(a.out, "f%04d.png"),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", mp4])
    print(f"\n{a.frames} frames -> {mp4}" if r.returncode == 0 else "ffmpeg failed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
