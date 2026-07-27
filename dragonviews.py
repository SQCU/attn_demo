import types

import torch

import mortcoder
import sparsefield
from dragonsdf import DragonSheet


def sheet_to(sheet, device):
    for name, val in vars(sheet).items():
        if isinstance(val, torch.Tensor):
            setattr(sheet, name, val.to(device))
    return sheet


def sheet_pool(n, seed, device):
    """n DragonSheets with drawn (turns, amp). Built once per worker: DragonSheet.__init__
    precomputes the uv distance grid, so sheets are pooled and the per-view diversity comes
    from the slice frame, the in-plane affine, and the chroma draws."""
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        turns = 1.6 + 1.6 * float(torch.rand((), generator=g))
        amp = 0.05 + 0.09 * float(torch.rand((), generator=g))
        out.append(sheet_to(DragonSheet(turns=turns, amp=amp), device))
    return out


def _rotation(g):
    q = torch.randn(4, generator=g)
    q = q / q.norm()
    w, x, y, z = q
    return torch.tensor([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def view(sheets, h, w, seed, device):
    """one (3, h, w) linear-RGB field: an affine-transformed planar slice through the
    dragon sheet inside its icosahedron, with drawn chroma for the two signed sides and a
    drawn background gradient. Pure function of (sheets, seed). The PBR/translucency lever
    is NOT here: the volume renderer is retired with highdim, and a slice carries no
    shading -- that axis is deliberately absent, not approximated."""
    g = torch.Generator().manual_seed(seed)
    sheet = sheets[int(torch.randint(len(sheets), (1,), generator=g))]
    rot = _rotation(g).to(device)
    off = (0.5 * torch.rand((), generator=g) - 0.25).to(device)
    th = 2.0 * torch.pi * torch.rand((), generator=g)
    sc = torch.exp(torch.rand(2, generator=g) * 0.9 - 0.45)
    sh = 0.5 * torch.rand((), generator=g) - 0.25
    tr = 0.7 * torch.rand(2, generator=g) - 0.35
    a2 = torch.tensor([[torch.cos(th) * sc[0], -torch.sin(th) * sc[0] + sh],
                       [torch.sin(th) * sc[1], torch.cos(th) * sc[1]]])
    yy, xx = torch.meshgrid(torch.linspace(-1.0, 1.0, h, device=device),
                            torch.linspace(-1.0, 1.0, w, device=device), indexing="ij")
    plane = torch.stack([xx, yy], -1).reshape(-1, 2) @ a2.T.to(device) + tr.to(device)
    p = torch.cat([plane, torch.zeros(plane.shape[0], 1, device=device)], -1)
    p = p @ rot.T + off * rot[:, 2]
    f = sheet.texture(p).reshape(h, w)

    def colour():
        return torch.rand(3, generator=g).to(device)

    cpos, cneg, cb0, cb1 = colour(), colour(), colour(), colour()
    u = (0.5 + 0.5 * torch.sin(
        2.0 * torch.pi * torch.rand((), generator=g).to(device)
        + xx * float(torch.randn((), generator=g)) + yy * float(torch.randn((), generator=g))))
    bg = cb0[:, None, None] * (1 - u) + cb1[:, None, None] * u
    a = f.abs().clamp(0, 1)
    fg = torch.where(f[None] > 0, cpos[:, None, None], cneg[:, None, None])
    return bg * (1 - a) + fg * a


def fields(sheets, n, h, w, brick, levels, seed, device):
    """n views -> n SparseField-shaped batch entries (bricks in Morton order via
    mortcoder.tile, coefficients via sparsefield.dwtn -- nothing discarded: the fullcoeffs
    imagespace of each view)."""
    out = []
    for i in range(n):
        img = view(sheets, h, w, seed + i, device)
        blocks, _ = mortcoder.tile(img, brick)
        coef = sparsefield.dwtn(blocks, levels, len(brick))
        out.append(types.SimpleNamespace(
            bricks=coef, ordinals=torch.arange(coef.shape[0], device=device)))
    return out
