import torch

import mortcoder


def glyph(n=15):
    """the atom. Crude closed-form shapes, drawn badly on purpose: no vanishing moments,
    no smoothness, no frequency selectivity, no analytical reason to exist. Amplitude is
    normalized so the lifting arithmetic stays finite; nothing else is principled."""
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, n), torch.linspace(-1, 1, n),
                            indexing="ij")

    def disc(cy, cx, r):
        return ((yy - cy) ** 2 + (xx - cx) ** 2 < r * r).float()

    butt = disc(0.35, -0.45, 0.38) + disc(0.35, 0.05, 0.38)
    shaft = ((yy > -0.25) & (yy < 0.15) & (xx > 0.0) & (xx < 0.8)).float()
    tip = disc(-0.05, 0.8, 0.22)
    eye = -2.0 * disc(0.25, -0.25, 0.07)
    g = (butt + shaft + tip + eye).clamp(-1, 2)
    return g / g.abs().sum()


def _filters(n=15, device=None):
    g = glyph(n).to(device)
    return [g[None, None], torch.rot90(g, 1)[None, None], torch.rot90(g, 2)[None, None]]


def _conv(x, k):
    pad = k.shape[-1] // 2
    c = x.shape[1]
    return torch.nn.functional.conv2d(x, k.expand(c, 1, -1, -1), padding=pad, groups=c)


def analyze(img, levels):
    """field -> dickbutt coefficients, by LIFTING, which is what makes an arbitrary atom
    exactly invertible: split into quadrant polyphases, predict the three detail phases
    from the even-even phase by convolving with the glyph (and its rotations -- variety
    without principle), update the even-even phase from the details with the flipped
    glyphs. The SAME filters serve every level on the halved grid -- the atom is scaled
    across levels in exactly the manner of any wavelet. Recurse on the update output."""
    ks = _filters(device=img.device)
    x = img[None] if img.dim() == 3 else img
    out = []
    s = x
    for _ in range(levels):
        ee, eo = s[..., 0::2, 0::2], s[..., 0::2, 1::2]
        oe, oo = s[..., 1::2, 0::2], s[..., 1::2, 1::2]
        d1 = eo - _conv(ee, ks[0])
        d2 = oe - _conv(ee, ks[1])
        d3 = oo - _conv(ee, ks[2])
        s = ee + 0.25 * (_conv(d1, ks[0].flip(-1, -2))
                         + _conv(d2, ks[1].flip(-1, -2))
                         + _conv(d3, ks[2].flip(-1, -2)))
        out.append((d1, d2, d3))
    return s, out


def synthesize(s, details):
    """dickbutt coefficients -> field, the lifting steps reversed. Exact by construction:
    invertibility is a property of the lifting SCHEME, not of the atom's quality."""
    ks = _filters(device=s.device)
    for d1, d2, d3 in reversed(details):
        ee = s - 0.25 * (_conv(d1, ks[0].flip(-1, -2))
                         + _conv(d2, ks[1].flip(-1, -2))
                         + _conv(d3, ks[2].flip(-1, -2)))
        eo = d1 + _conv(ee, ks[0])
        oe = d2 + _conv(ee, ks[1])
        oo = d3 + _conv(ee, ks[2])
        x = s.new_zeros(*s.shape[:-2], s.shape[-2] * 2, s.shape[-1] * 2)
        x[..., 0::2, 0::2] = ee
        x[..., 0::2, 1::2] = eo
        x[..., 1::2, 0::2] = oe
        x[..., 1::2, 1::2] = oo
        s = x
    return s


def pack(s, details):
    """Mallat layout: coarse corner, detail quadrants per level. Returns the plane and
    the band slices so a level span is addressable."""
    lv = len(details)
    h = details[0][0].shape[-2] * 2
    w = details[0][0].shape[-1] * 2
    plane = s.new_zeros(*s.shape[:-2], h, w)
    bands = {}
    for i, (d1, d2, d3) in enumerate(reversed(details)):
        level = lv - i
        hh, ww = d1.shape[-2], d1.shape[-1]
        plane[..., :hh, ww:2 * ww] = d1
        plane[..., hh:2 * hh, :ww] = d2
        plane[..., hh:2 * hh, ww:2 * ww] = d3
        bands[level] = (hh, ww)
    plane[..., :s.shape[-2], :s.shape[-1]] = s
    bands[0] = tuple(s.shape[-2:])
    return plane, bands


def unpack(plane, bands, levels):
    hh, ww = bands[0]
    s = plane[..., :hh, :ww].clone()
    details = []
    for level in range(levels, 0, -1):
        hh, ww = bands[level]
        details.append((plane[..., :hh, ww:2 * ww].clone(),
                        plane[..., hh:2 * hh, :ww].clone(),
                        plane[..., hh:2 * hh, ww:2 * ww].clone()))
    return s, list(reversed(details))


def serialize(plane):
    """Morton walk of the packed plane: the ordinal is a NAME. It carries no claim about
    content, locality, or relevance -- a level span is simply an addressable interval of
    names, which is all the ablation below needs of it."""
    h, w = plane.shape[-2:]
    order, _ = mortcoder.grid_order((h, w))
    coords = mortcoder.grid_coords((h, w))[order]
    idx = coords[:, 0].to(torch.int64) * w + coords[:, 1].to(torch.int64)
    return plane.reshape(*plane.shape[:-2], -1)[..., idx], idx


def levelspan(plane, bands, levels_hit, op, gen=None, sigma=1.0):
    """zero or gaussian an arbitrary set of levels, in place on a copy."""
    p = plane.clone()
    for level in levels_hit:
        hh, ww = bands[level]
        if level == 0:
            region = [(slice(0, hh), slice(0, ww))]
        else:
            region = [(slice(0, hh), slice(ww, 2 * ww)),
                      (slice(hh, 2 * hh), slice(0, ww)),
                      (slice(hh, 2 * hh), slice(ww, 2 * ww))]
        for ry, rx in region:
            if op == "zero":
                p[..., ry, rx] = 0.0
            else:
                p[..., ry, rx] += sigma * torch.randn(
                    p[..., ry, rx].shape, generator=gen)
    return p
