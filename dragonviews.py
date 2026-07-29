import types

import torch

import serializer
import dragonsdf
from dragonsdf import DragonSheet


_PIXEL_GRIDS = {}


def sheet_to(sheet, device):
    for name, val in vars(sheet).items():
        if isinstance(val, torch.Tensor):
            setattr(sheet, name, val.to(device))
    return sheet


def _grid_crinkle(sheet, res, device):
    """crinkle is a fixed function of (u, v) on [0,1]^2 per sheet. Exact evaluation builds
    a [points, 2^order, 3] segment-distance tensor per call -- measured at ~2.4 GB of
    traffic per chunk per winding, the whole generator cost. Precompute it ONCE on a
    res x res grid with the exact code, then bilinear-sample. The definition keeps one
    home; this is a resolution choice, stated, not a second implementation."""
    uu, vv = torch.meshgrid(torch.linspace(0, 1, res, device=device),
                            torch.linspace(0, 1, res, device=device), indexing="ij")
    grid = sheet.crinkle(torch.stack([uu.reshape(-1), vv.reshape(-1)], dim=1))
    grid = grid.reshape(1, 1, res, res)
    sheet.crinkle_grid = grid

    def fast(uv):
        q = uv * 2.0 - 1.0
        pts = torch.stack([q[:, 1], q[:, 0]], dim=1).reshape(1, 1, -1, 2)
        return torch.nn.functional.grid_sample(
            grid, pts, mode="bilinear", align_corners=True).reshape(-1)

    sheet.crinkle = fast
    return sheet


class DragonSheetPool(list):
    """A sheet family with one shared dragon field and batched scalar geometry.

    ``turns`` and ``amp`` are the only sheet-varying quantities used by the
    renderer.  The dragon crinkle grid and icosahedron planes are identical for
    every member, so evaluating every point through every sheet was six copies
    of the same bandwidth-heavy field lookup followed by a gather.
    """

    def __init__(self, sheets):
        super().__init__(sheets)
        if not sheets:
            raise ValueError("a DragonSheetPool cannot be empty")
        reference = sheets[0]
        self.crinkle = reference.crinkle
        self.planes = reference.planes
        self.turns = torch.tensor(
            [float(sheet.turns) for sheet in sheets],
            dtype=torch.float32,
            device=self.planes.device,
        )
        self.amplitudes = torch.tensor(
            [float(sheet.amp) for sheet in sheets],
            dtype=torch.float32,
            device=self.planes.device,
        )
        self.windings = int(torch.ceil(self.turns).max().item()) + 1

    def texture_selected(
        self,
        points: torch.Tensor,
        sheet_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate only the selected sheet for each ``[batch, point]`` row."""
        if points.ndim != 3 or points.shape[-1] != 3:
            raise ValueError("selected sheet points must have shape [batch, point, 3]")
        if sheet_indices.shape != (points.shape[0],):
            raise ValueError("one selected sheet index is required per batch row")

        indices = sheet_indices.to(device=points.device, dtype=torch.long)
        turns = self.turns.to(device=points.device, dtype=points.dtype)[indices]
        amplitudes = self.amplitudes.to(
            device=points.device,
            dtype=points.dtype,
        )[indices]
        rho = points[..., :2].norm(dim=-1)
        theta = torch.atan2(points[..., 1], points[..., 0]) % (
            2.0 * torch.pi
        )
        v = (
            points[..., 2] / dragonsdf.HEIGHT + 0.5
        ).clamp(0.0, 1.0)
        best = torch.full_like(rho, float("inf"))

        # This loop has a fixed pool-derived trip count and no device-dependent
        # branch.  The previous DragonSheet.sdf path called live.any() once per
        # winding and per sheet, synchronizing the host dozens of times.
        for winding in range(self.windings):
            u = (
                theta + 2.0 * torch.pi * winding
            ) / (
                turns[:, None] * 2.0 * torch.pi
            )
            live = (u >= 0.0) & (u <= 1.0)
            uv = torch.stack((u.clamp(0.0, 1.0), v), dim=-1)
            crinkle = self.crinkle(uv.reshape(-1, 2)).reshape_as(u)
            radius = (
                dragonsdf.R0
                + (dragonsdf.R1 - dragonsdf.R0) * u.clamp(0.0, 1.0)
                + amplitudes[:, None] * crinkle
            )
            candidate = torch.where(
                live,
                rho - radius,
                torch.full_like(rho, float("inf")),
            )
            best = torch.where(
                candidate.abs() < best.abs(),
                candidate,
                best,
            )
        signed_distance = torch.where(
            torch.isfinite(best),
            best,
            rho - dragonsdf.R1,
        )
        cover = (
            (dragonsdf.BAND - signed_distance.abs()) / dragonsdf.SOFT
        ).clamp(0.0, 1.0)
        inside = (
            points.reshape(-1, 3)
            @ self.planes.to(
                device=points.device,
                dtype=points.dtype,
            ).T
            <= dragonsdf.INRADIUS
        ).all(dim=-1).reshape_as(signed_distance)
        return (
            torch.sign(signed_distance)
            * cover
            * inside.to(points.dtype)
        )


def sheet_pool(n, seed, device, crinkle_res=1024):
    """n DragonSheets with drawn (turns, amp), built once per worker, crinkle gridded."""
    g = torch.Generator().manual_seed(seed)
    out = []
    shared_crinkle = None
    shared_grid = None
    for index in range(n):
        turns = 1.6 + 1.6 * float(torch.rand((), generator=g))
        amp = 0.05 + 0.09 * float(torch.rand((), generator=g))
        sheet = sheet_to(DragonSheet(turns=turns, amp=amp), device)
        if index == 0:
            sheet = _grid_crinkle(sheet, crinkle_res, device)
            shared_crinkle = sheet.crinkle
            shared_grid = sheet.crinkle_grid
        else:
            # DragonSheet.crinkle depends only on the common dragon polyline,
            # not on the sampled turns or amplitude.  Share its exact table.
            sheet.crinkle = shared_crinkle
            sheet.crinkle_grid = shared_grid
        out.append(sheet)
    return DragonSheetPool(out)


def _rotation(q):
    q = q / q.norm(dim=-1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        torch.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def draw_params(n, n_sheets, seed):
    """[n, 28] every scalar that defines a view. The drawn parameters ARE the latent
    description; the eval regresses token representations against them."""
    g = torch.Generator().manual_seed(seed)
    si = torch.randint(n_sheets, (n,), generator=g)
    quat = torch.randn(n, 4, generator=g)
    off = 0.5 * torch.rand(n, generator=g) - 0.25
    th = 2.0 * torch.pi * torch.rand(n, generator=g)
    sc = torch.exp(torch.rand(n, 2, generator=g) * 0.9 - 0.45)
    sh = 0.5 * torch.rand(n, generator=g) - 0.25
    tr = 0.7 * torch.rand(n, 2, generator=g) - 0.35
    cols = torch.rand(n, 4, 3, generator=g)          # cpos, cneg, cb0, cb1
    gph = 2.0 * torch.pi * torch.rand(n, generator=g)
    gfx = torch.randn(n, 2, generator=g)

    return torch.cat([si[:, None].float(), quat, off[:, None], th[:, None], sc,
                      sh[:, None], tr, cols.reshape(n, -1), gph[:, None], gfx], dim=1)


PARAM_NAMES = (["sheet"] + [f"quat{i}" for i in range(4)] + ["off", "theta", "sx", "sy",
               "shear", "tx", "ty"] + [f"c{i}" for i in range(12)]
               + ["gphase", "gfx", "gfy"])


def sample_at(sheets, params, xy, device):
    """THE DEFINITION: view values at arbitrary continuous points. params [n,28],
    xy [n,K,2] in [-1,1]^2 -> [n,3,K]. views() renders the pixel grid through this same
    function, so raster and eval share one implementation. PBR/translucency lever
    deliberately absent (volume renderer retired with highdim; a slice has no shading)."""
    params = params.to(device=device)
    n, K = xy.shape[0], xy.shape[1]
    si = params[:, 0].long()
    quat, off = params[:, 1:5], params[:, 5]
    th, sc, sh, tr = params[:, 6], params[:, 7:9], params[:, 9], params[:, 10:12]
    cols = params[:, 12:24].reshape(n, 4, 3).to(device)
    gph = params[:, 24].to(device)
    gfx = params[:, 25].to(device)
    gfy = params[:, 26].to(device)
    rot = _rotation(quat).to(device)
    a2 = torch.stack([
        torch.stack([torch.cos(th) * sc[:, 0], -torch.sin(th) * sc[:, 0] + sh], -1),
        torch.stack([torch.sin(th) * sc[:, 1], torch.cos(th) * sc[:, 1]], -1)], -2).to(device)
    plane = xy @ a2.transpose(-1, -2) + tr.to(device)[:, None, :]
    p3 = torch.cat([plane, torch.zeros(n, K, 1, device=device)], -1)
    p3 = p3 @ rot.transpose(-1, -2) + (off.to(device)[:, None, None] * rot[:, None, :, 2])

    if isinstance(sheets, DragonSheetPool):
        f = sheets.texture_selected(p3, si)
    else:
        # Generic fallback for callers supplying heterogeneous sheet objects.
        flat = p3.reshape(-1, 3)
        all_f = torch.stack(
            [sheet.texture(flat) for sheet in sheets]
        ).reshape(len(sheets), n, K)
        f = all_f.gather(
            0,
            si.to(device)[None, :, None].expand(1, n, K),
        )[0]

    u = 0.5 + 0.5 * torch.sin(gph[:, None] + xy[..., 0] * gfx[:, None]
                              + xy[..., 1] * gfy[:, None])
    bg = cols[:, 2, :, None] * (1 - u[:, None]) + cols[:, 3, :, None] * u[:, None]
    a = f.abs().clamp(0, 1)[:, None]
    fg = torch.where(f[:, None, :] > 0, cols[:, 0, :, None], cols[:, 1, :, None])
    return bg * (1 - a) + fg * a


def views(sheets, n, h, w, seed, device):
    params = draw_params(n, len(sheets), seed)
    return render_params(sheets, params, h, w, device)


def render_params(sheets, params, h, w, device):
    """Render an explicit parameter batch through the continuous definition."""
    n = params.shape[0]
    key = (int(h), int(w), str(device))
    xy = _PIXEL_GRIDS.get(key)
    if xy is None:
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, h, device=device),
            torch.linspace(-1.0, 1.0, w, device=device),
            indexing="ij",
        )
        xy = torch.stack([xx, yy], -1).reshape(1, -1, 2)
        _PIXEL_GRIDS[key] = xy
    xy = xy.expand(n, -1, -1)
    vals = sample_at(sheets, params, xy, device)
    return vals.reshape(n, 3, h, w), params.to(device=device)


def phased_views(sheets, n, h, w, seed, device, phases):
    """Repeated latent views at stratified in-plane and texture phases.

    Random quaternions already cover SO(3). This construction keeps each
    quaternion and the rest of its latent geometry fixed while rotating the
    sampled plane, so every small batch deliberately sees multiple directional
    phases of the same difficult boundary.
    """
    phases = int(phases)
    if phases <= 0 or n % phases:
        raise ValueError("the view count must be divisible by a positive phase count")
    base = draw_params(n // phases, len(sheets), seed)
    params = base[:, None, :].expand(-1, phases, -1).clone()
    offsets = (
        torch.arange(phases, dtype=params.dtype)
        * (2.0 * torch.pi / phases)
    )
    params[:, :, 6] += offsets[None, :]
    # Sweep the background in the opposite direction with a half-bin offset.
    # Unlike a fixed integer permutation, this remains non-degenerate when the
    # requested phase count shares factors with that integer (notably 3).
    background_offsets = -offsets + torch.pi / phases
    params[:, :, 24] += background_offsets[None, :]
    return render_params(
        sheets,
        params.reshape(n, -1),
        h,
        w,
        device,
    )


def encode_views(sheets, params, h, w, levels, device):
    """params -> named coefficient bricks through THE serializer (global CDF 9/7,
    level-Morton walk): budget prefixes are resolution truncations, ancestry is t>>2.
    All tensor ops, no data-dependent shapes."""
    yy, xx = torch.meshgrid(torch.linspace(-1.0, 1.0, h, device=device),
                            torch.linspace(-1.0, 1.0, w, device=device), indexing="ij")
    xy = torch.stack([xx, yy], -1).reshape(1, -1, 2).expand(params.shape[0], -1, -1)
    imgs = sample_at(sheets, params, xy, device).reshape(params.shape[0], 3, h, w)
    return serializer.useful_serializer(imgs, levels), imgs


def fields(sheets, n, h, w, levels, seed, device, with_params=False):
    params = draw_params(n, len(sheets), seed)
    coef, imgs = encode_views(sheets, params, h, w, levels, device)
    per = coef.shape[1]
    ords = torch.arange(per, device=device)
    out = [types.SimpleNamespace(bricks=coef[i], ordinals=ords) for i in range(n)]
    return (out, imgs, params) if with_params else out
