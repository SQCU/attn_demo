#!/usr/bin/env python
# render_dragon_icosa.py -- a 2-D view of the tinted icosahedron, turning.
#
# THE ONLY SAMPLED GRID IN THIS PIPELINE IS THE OUTPUT IMAGE. Rays are intersected with 20
# triangles analytically (Moller-Trumbore), and where a ray hits, the chroma is read from
# that face's wavelet coefficients. At no point does a 3-D grid exist -- there is nothing to
# march through and nothing to interpolate between. This is how a view into a 3-D scene is
# actually produced, and it is why "render the volume to a voxel array first" is not a step
# any real graphics API has.
#
# TRANSLUCENCY IS NOT DECORATION. An opaque icosahedron shows at most the near half of the
# dragon's trace; the curve winds pole to pole through the whole shell, so the far side has
# to come through or the spiral reads as disconnected arcs.
#
# EXACTLY TWO LAYERS, ALWAYS. The solid is convex, so a ray that hits it hits precisely two
# faces -- entry and exit -- which was measured, not assumed (mean 2.00, max 2 over a full
# frame). So the depth cue is not a deep stack of overlapping shells; it is the near band
# occluding the far one, and that is why the enhued region has to be near-opaque for the
# rotation to carry any volume at all.
#
# usage:
#   uv run python tools/render_dragon_icosa.py --frames 96 --size 420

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
import surface_chroma                                                   # noqa: E402

# OPACITY AND ROUGHNESS ARE THE DEPTH CUE. With the bands nearly as transparent as the
# glass between them, every layer composited to about the same weight and the rotation
# turned a flat pattern rather than a solid. Making the enhued region strongly occluding
# means a near band HIDES a far one, so which bands are visible is a function of viewing
# angle -- that is the volumetric content the turntable is addressing.
GLASS = 0.040        # untinted facet: nearly clear, so the interior stays legible
STRENGTH = 0.985     # a fully tinted texel is essentially opaque
# ROUGH_GLASS WAS 0.06 AND THAT WAS A BUG, not a taste: GGX's lobe width goes as
# roughness^4 here, so at 0.06 the specular highlight was narrower than one pixel and the
# "polished" shell rendered as if it had no specular at all. 0.20 puts the lobe a few pixels
# across, which is the difference between a highlight that exists and one that is merely
# computed.
ROUGH_GLASS = 0.28   # the untinted shell is polished: a broad, mobile sheen
ROUGH_TINT = 0.78    # the enhued region is matte, so it reads by shape and not by sheen
BUMP = 0.75          # micro-relief driven by the chroma field's own gradient
F0 = 0.055           # dielectric normal-incidence reflectance
# THE SHELL NEEDS A BODY COLOUR. Measured on a frame: 81% of hit texels are untinted, and
# with only a Fresnel rim to show for it the facets between the bands rendered black -- so
# the solid had a silhouette and no interior, and a facet turning through the light did
# nothing. A faint cool albedo gives every facet a diffuse response, which is the term that
# actually varies as the object rotates.
GLASS_ALBEDO = torch.tensor([0.10, 0.13, 0.19])
AMBIENT = 0.13       # hemispheric fill, so a band facing away from every light still reads
EXPOSURE = 2.35
BG = torch.tensor([0.030, 0.034, 0.044])

# two lights, FIXED IN WORLD SPACE. The object rotates through them, so the highlight
# travels across facets instead of being painted onto them -- a stationary highlight is the
# single clearest tell that a "3-D" render is a flat one.
LIGHTS = (
    (torch.tensor([0.45, 0.72, 0.53]), torch.tensor([1.00, 0.97, 0.92]), 1.00),
    (torch.tensor([-0.70, -0.20, -0.35]), torch.tensor([0.42, 0.60, 1.00]), 0.55),
)


def yaw(angle):
    c, s = math.cos(angle), math.sin(angle)
    return torch.tensor([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rays(size, fov_deg, dist):
    """orthographic-ish perspective: origins on the camera plane, directions through it."""
    g = (torch.arange(size, dtype=torch.float32) + 0.5) / size * 2.0 - 1.0
    yy, xx = torch.meshgrid(-g, g, indexing="ij")
    scale = math.tan(math.radians(fov_deg) * 0.5)
    d = torch.stack([xx * scale, yy * scale, -torch.ones_like(xx)], dim=-1).reshape(-1, 3)
    d = d / d.norm(dim=1, keepdim=True)
    o = torch.tensor([0.0, 0.0, dist]).expand(d.shape[0], 3)
    return o, d


def intersect(o, d, tris):
    """Moller-Trumbore over [P,3] rays and [F,3,3] triangles -> (t, a, b, hit) each [P,F].

    `a` and `b` come out as the barycentric pair the face field was authored in, so the
    texture lookup needs no change of coordinates -- the intersection routine and the
    parameterisation agree by construction rather than by a comment."""
    p0, p1, p2 = tris[:, 0], tris[:, 1], tris[:, 2]
    e1, e2 = p1 - p0, p2 - p0
    pv = torch.cross(d[:, None, :], e2[None, :, :], dim=2)
    det = (e1[None, :, :] * pv).sum(dim=2)
    ok = det.abs() > 1e-9
    inv = torch.where(ok, 1.0 / torch.where(ok, det, torch.ones_like(det)),
                      torch.zeros_like(det))
    tv = o[:, None, :] - p0[None, :, :]
    a = (tv * pv).sum(dim=2) * inv
    qv = torch.cross(tv, e1[None, :, :], dim=2)
    b = (d[:, None, :] * qv).sum(dim=2) * inv
    t = (e2[None, :, :] * qv).sum(dim=2) * inv
    hit = ok & (a >= 0) & (b >= 0) & (a + b <= 1) & (t > 1e-4)
    return t, a, b, hit


def gradient_textures(tex):
    """[F,4,n,n] -> [F,6,n,n], appending d(cover)/da and d(cover)/db.

    The relief comes from the COEFFICIENT FIELD'S OWN DERIVATIVE, not from added noise: a
    wavelet detail coefficient IS a local gradient, so the band edges and the reconstruction's
    own ringing are exactly what catches the light. Nothing here invents surface texture that
    the stored representation does not contain."""
    cover = tex[:, 3:4]
    ga = torch.zeros_like(cover)
    gb = torch.zeros_like(cover)
    ga[:, :, 1:-1, :] = (cover[:, :, 2:, :] - cover[:, :, :-2, :]) * 0.5
    gb[:, :, :, 1:-1] = (cover[:, :, :, 2:] - cover[:, :, :, :-2]) * 0.5
    return torch.cat([tex, ga, gb], dim=1)


def sample(tex, a, b):
    """[F,C,n,n] textures at barycentric [P,F] -> [P,F,C], bilinear."""
    f, _, n, _ = tex.shape
    x = (a * n - 0.5).clamp(0, n - 1)
    y = (b * n - 0.5).clamp(0, n - 1)
    x0, y0 = x.floor().long(), y.floor().long()
    x1, y1 = (x0 + 1).clamp(max=n - 1), (y0 + 1).clamp(max=n - 1)
    fx, fy = (x - x0).unsqueeze(-1), (y - y0).unsqueeze(-1)
    idx = torch.arange(f)[None, :].expand_as(x0)
    # texture axis order is (a, b) == (row, col), matching face_field's meshgrid
    g = lambda i, j: tex[idx, :, i, j]
    top = g(x0, y0) * (1 - fy) + g(x0, y1) * fy
    bot = g(x1, y0) * (1 - fy) + g(x1, y1) * fy
    return top * (1 - fx) + bot * fx


def _unit(x, dim=-1):
    return x / x.norm(dim=dim, keepdim=True).clamp(min=1e-9)


def render(tex, verts, faces, size, fov, dist, angle):
    v = verts @ yaw(angle).T
    tris = v[faces]
    o, d = rays(size, fov, dist)
    t, a, b, hit = intersect(o, d, tris)

    smp = sample(tex, a.clamp(0, 1), b.clamp(0, 1))
    cover = smp[..., 3].clamp(0, 1) * hit
    tint = smp[..., :3].clamp(0, 1)
    ga, gb = smp[..., 4], smp[..., 5]

    e1, e2 = tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]
    nrm = _unit(torch.cross(e1, e2, dim=1))
    # an orthonormal frame ON the face, so the bump offset is a tangent-plane vector
    ta = _unit(e1)
    tb = _unit(e2 - (e2 * ta).sum(dim=1, keepdim=True) * ta)

    view = -d                                                    # [P,3]
    n = nrm[None, :, :].expand(view.shape[0], -1, -1)
    # both sides of a translucent shell are lit, so the normal is flipped toward the eye
    n = n * torch.sign((n * view[:, None, :]).sum(dim=2, keepdim=True))
    n = _unit(n + BUMP * (ga[..., None] * ta[None, :, :] + gb[..., None] * tb[None, :, :]),
              dim=2)

    rough = (ROUGH_GLASS + (ROUGH_TINT - ROUGH_GLASS) * cover).clamp(0.03, 1.0)
    a2 = (rough * rough) ** 2
    nv = (n * view[:, None, :]).sum(dim=2).clamp(min=1e-4)

    lit = torch.zeros_like(tint)
    for ldir, lcol, gain in LIGHTS:
        L = _unit(ldir).to(tint.dtype)
        H = _unit(L[None, None, :] + view[:, None, :], dim=2)
        nl = (n * L[None, None, :]).sum(dim=2).clamp(min=0.0)
        nh = (n * H).sum(dim=2).clamp(min=0.0)
        vh = (view[:, None, :] * H).sum(dim=2).clamp(min=0.0)

        # GGX / Trowbridge-Reitz, Schlick Fresnel, Smith-Schlick visibility
        dterm = a2 / (math.pi * ((nh * nh) * (a2 - 1.0) + 1.0) ** 2).clamp(min=1e-9)
        fterm = F0 + (1.0 - F0) * (1.0 - vh) ** 5
        kg = rough * rough * 0.5
        gterm = (nl / (nl * (1 - kg) + kg).clamp(min=1e-6)) * \
                (nv / (nv * (1 - kg) + kg).clamp(min=1e-6))
        spec = (dterm * fterm * gterm / (4.0 * nl.clamp(min=1e-4) * nv)).clamp(0.0, 8.0)

        # the matte band is lit by its albedo; the polished glass is lit by its reflection.
        # the specular is attenuated ON the tint rather than removed, because a rough
        # dielectric still has one -- it is broad and dim, not absent.
        albedo = (tint * cover[..., None]
                  + GLASS_ALBEDO.to(tint.dtype)[None, None, :] * (1.0 - cover)[..., None])
        diffuse = albedo * nl[..., None]
        lit = lit + gain * lcol.to(tint.dtype)[None, None, :] * (
            diffuse + spec[..., None] * (1.0 - 0.55 * cover)[..., None])

    grazing = (1.0 - nv).clamp(0, 1)
    glass = GLASS * (1.0 + 2.2 * grazing)
    alpha = (glass + (1.0 - glass) * cover * STRENGTH) * hit

    # a hemispheric fill keeps a band that faces away from every light from going black,
    # since the chroma IS the signal and losing it to shading would defeat the render. The
    # grazing term is a Fresnel rim on the untinted shell, which is what draws the
    # silhouette of a nearly clear solid.
    ambient = AMBIENT * tint * cover[..., None] + 0.09 * grazing[..., None]
    colour = (EXPOSURE * (lit + ambient)).clamp(0.0, 1.0)

    order = torch.argsort(torch.where(hit, t, torch.full_like(t, float("inf"))), dim=1)
    alpha = torch.gather(alpha, 1, order)
    colour = torch.gather(colour, 1, order[..., None].expand(-1, -1, 3))

    out = BG.expand(alpha.shape[0], 3).clone()
    trans = torch.ones(alpha.shape[0], 1)
    for i in range(alpha.shape[1]):                 # front to back over at most 20 hits
        A = alpha[:, i:i + 1]
        out = out + trans * A * colour[:, i]
        trans = trans * (1.0 - A)
    return out.clamp(0, 1).reshape(size, size, 3)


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
    ap.add_argument("--frames", type=int, default=96)
    ap.add_argument("--size", type=int, default=420)
    ap.add_argument("--texel", type=int, default=64)
    ap.add_argument("--keep", type=float, default=0.08)
    ap.add_argument("--palette", type=int, default=0)
    ap.add_argument("--fov", type=float, default=42.0)
    ap.add_argument("--dist", type=float, default=3.4)
    ap.add_argument("--out", default="figures/dragon_icosa")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    scene, agg, runs = surface_chroma.build(n=a.texel, keep=a.keep, palette=a.palette)
    print(f"coefficients {agg['retained']:,}/{agg['coefficients']:,} retained "
          f"({100.0 * agg['retained'] / agg['coefficients']:.1f}%)   "
          f"Morton runs {runs['morton_runs']} vs raster {runs['raster_runs']}")

    # decode the coefficient records ONCE. This is the only synthesis; it produces 2-D
    # surface textures, which is the representation a GPU would hold too.
    tex = torch.stack([surface_chroma.decode_face(r) for r in scene["faces"]])
    tex = gradient_textures(tex)
    print(f"decoded {tuple(tex.shape)} surface textures from the sparse support "
          f"(RGBA + the field's own da/db gradient, which drives the micro-relief)")

    for i in range(a.frames):
        img = render(tex, scene["vertices"], scene["indices"], a.size, a.fov, a.dist,
                     2.0 * math.pi * i / a.frames)
        write_png(os.path.join(a.out, f"f{i:04d}.png"),
                  terminal_host_array((img * 255.0).to(torch.uint8)))
        if i % 16 == 0:
            print(f"  frame {i}/{a.frames}")

    mp4 = os.path.join(a.out, "turntable.mp4")
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "24",
                        "-i", os.path.join(a.out, "f%04d.png"),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", mp4])
    print(f"\n{a.frames} frames -> {mp4}" if r.returncode == 0 else "ffmpeg failed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
