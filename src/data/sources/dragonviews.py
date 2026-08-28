import os
from pathlib import Path

import torch
from src.terminal_host import terminal_host_tensor

from src.data.sources import dragonsdf
from src.data.sources.dragonsdf import DragonSheet


def sheet_to(sheet, device):
    for name, val in vars(sheet).items():
        if isinstance(val, torch.Tensor):
            setattr(sheet, name, val.to(device))
    return sheet


def _grid_crinkle(sheet, res, device, dtype, grid=None):
    """crinkle is a fixed function of (u, v) on [0,1]^2 per sheet. Exact evaluation builds
    a [points, 2^order, 3] segment-distance tensor per call -- measured at ~2.4 GB of
    traffic per chunk per winding, the whole generator cost. Precompute it ONCE on a
    res x res grid with the exact code, then bilinear-sample. The definition keeps one
    home; this is a resolution choice, stated, not a second implementation."""
    if grid is None:
        uu, vv = torch.meshgrid(torch.linspace(0, 1, res, device=device),
                                torch.linspace(0, 1, res, device=device), indexing="ij")
        grid = sheet.crinkle(torch.stack([uu.reshape(-1), vv.reshape(-1)], dim=1))
        grid = grid.reshape(res, res).to(dtype=dtype)
    else:
        grid = grid.to(device=device, dtype=dtype)
    sheet.crinkle_grid = grid

    def fast(uv):
        positions = uv * (res - 1)
        lower = positions.to(torch.int64)
        upper = (lower + 1).clamp_max(res - 1)
        fractions = positions - lower
        row0, column0 = lower.unbind(-1)
        row1, column1 = upper.unbind(-1)
        row_fraction, column_fraction = fractions.unbind(-1)
        flat = grid.view(-1)
        top = (
            flat[row0 * res + column0] * (1.0 - column_fraction)
            + flat[row0 * res + column1] * column_fraction
        )
        bottom = (
            flat[row1 * res + column0] * (1.0 - column_fraction)
            + flat[row1 * res + column1] * column_fraction
        )
        return (
            top * (1.0 - row_fraction)
            + bottom * row_fraction
        )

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
        planes = self.planes.to(
            device=points.device,
            dtype=points.dtype,
        )
        inside = torch.ones(
            signed_distance.shape,
            dtype=torch.bool,
            device=points.device,
        )
        for plane in planes.unbind(0):
            inside = inside & (
                (
                    points[..., 0] * plane[0]
                    + points[..., 1] * plane[1]
                    + points[..., 2] * plane[2]
                )
                <= dragonsdf.INRADIUS
            )
        return (
            torch.sign(signed_distance)
            * cover
            * inside.to(points.dtype)
        )

    def texture_selected_packed(
        self,
        points: torch.Tensor,
        sheet_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate selected sheets over one flat ragged point stream."""

        indices = sheet_indices.to(device=points.device, dtype=torch.long)
        planes = self.planes.to(
            device=points.device,
            dtype=points.dtype,
        )
        inside = torch.ones(
            points.shape[0],
            dtype=torch.bool,
            device=points.device,
        )
        for plane in planes.unbind(0):
            inside = inside & (
                (
                    points[:, 0] * plane[0]
                    + points[:, 1] * plane[1]
                    + points[:, 2] * plane[2]
                )
                <= dragonsdf.INRADIUS
            )
        active = inside.nonzero().flatten()
        active_points = points.index_select(0, active)
        indices = indices.index_select(0, active)
        turns = self.turns.to(
            device=points.device,
            dtype=points.dtype,
        ).index_select(0, indices)
        amplitudes = self.amplitudes.to(
            device=points.device,
            dtype=points.dtype,
        ).index_select(0, indices)
        rho = active_points[:, :2].norm(dim=-1)
        theta = torch.atan2(active_points[:, 1], active_points[:, 0]) % (
            2.0 * torch.pi
        )
        v = (
            active_points[:, 2] / dragonsdf.HEIGHT + 0.5
        ).clamp(0.0, 1.0)
        best = torch.full_like(rho, float("inf"))
        for winding in range(self.windings):
            u = (
                theta + 2.0 * torch.pi * winding
            ) / (
                turns * 2.0 * torch.pi
            )
            live = (u >= 0.0) & (u <= 1.0)
            uv = torch.stack((u.clamp(0.0, 1.0), v), dim=-1)
            crinkle = self.crinkle(uv)
            radius = (
                dragonsdf.R0
                + (dragonsdf.R1 - dragonsdf.R0) * u.clamp(0.0, 1.0)
                + amplitudes * crinkle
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
        active_values = (
            torch.sign(signed_distance)
            * cover
        )
        return torch.zeros(
            points.shape[0],
            dtype=points.dtype,
            device=points.device,
        ).index_copy(0, active, active_values)


def sheet_pool(
    n,
    seed,
    device,
    crinkle_res=1024,
    dtype=torch.float32,
    crinkle_cache_path=None,
):
    """n DragonSheets with drawn (turns, amp), built once per worker, crinkle gridded."""
    g = torch.Generator().manual_seed(seed)
    out = []
    cached_grid = None
    cache_path = (
        None
        if crinkle_cache_path is None
        else Path(crinkle_cache_path).expanduser().resolve()
    )
    if cache_path is not None and cache_path.exists():
        payload = torch.load(cache_path, map_location="cpu", weights_only=True)
        if (
            int(payload["resolution"]) != crinkle_res
            or str(payload["dtype"]) != str(dtype)
        ):
            raise ValueError("dragon crinkle cache metadata does not match the source")
        cached_grid = payload["grid"]
    shared_crinkle = None
    shared_grid = None
    for index in range(n):
        turns = 1.6 + 1.6 * float(torch.rand((), generator=g))
        amp = 0.05 + 0.09 * float(torch.rand((), generator=g))
        sheet = sheet_to(DragonSheet(turns=turns, amp=amp), device)
        if index == 0:
            sheet = _grid_crinkle(
                sheet,
                crinkle_res,
                device,
                dtype,
                grid=cached_grid,
            )
            shared_crinkle = sheet.crinkle
            shared_grid = sheet.crinkle_grid
            if cache_path is not None and cached_grid is None:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                pending = cache_path.with_name(
                    f"{cache_path.name}.pending-{os.getpid()}"
                )
                torch.save(
                    {
                        "resolution": crinkle_res,
                        "dtype": str(dtype),
                        "grid": terminal_host_tensor(shared_grid),
                    },
                    pending,
                )
                os.replace(pending, cache_path)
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


def draw_phased_params(n, n_sheets, seed, phases):
    """Draw source parameters, optionally sharing geometry across phase rotations."""
    phases = int(phases)
    if phases == 1:
        return draw_params(n, n_sheets, seed)
    if phases <= 0 or n % phases:
        raise ValueError(
            "the document count must be divisible by a positive phase count"
        )
    base = draw_params(n // phases, n_sheets, seed)
    parameters = base[:, None, :].expand(-1, phases, -1).clone()
    offsets = (
        torch.arange(phases, dtype=parameters.dtype)
        * (2.0 * torch.pi / phases)
    )
    parameters[:, :, 6] += offsets[None, :]
    parameters[:, :, 24] += (-offsets + torch.pi / phases)[None, :]
    return parameters.reshape(n, -1)


PARAM_NAMES = (["sheet"] + [f"quat{i}" for i in range(4)] + ["off", "theta", "sx", "sy",
               "shear", "tx", "ty"] + [f"c{i}" for i in range(12)]
               + ["gphase", "gfx", "gfy"])


def project_view_plane(xy, *, height, width):
    """Map a rectangular sample lattice onto an undistorted 3-D view plane.

    The view plane keeps constant area while its extents follow the requested
    aspect ratio.  Consequently adjacent samples have the same physical pitch
    on both axes: a landscape document sees farther horizontally and less
    vertically, while a portrait document does the converse.  The underlying
    dragon view is cropped by a different camera gate, never stretched to fit
    a raster rectangle.
    """
    aspect = width / height
    scale = torch.tensor(
        [aspect ** 0.5, aspect ** -0.5],
        dtype=xy.dtype,
        device=xy.device,
    )
    return xy * scale


def sample_at(sheets, params, xy, device):
    """THE DEFINITION: view values at arbitrary continuous points. params [n,28],
    xy [n,K,2] in [-1,1]^2 -> [n,3,K]. Coefficient sources project this function
    directly through streaming lifting; this module has no sampled-grid output.
    PBR/translucency is deliberately absent (a slice has no shading)."""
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
    plane_x = (
        xy[..., 0] * a2[:, None, 0, 0]
        + xy[..., 1] * a2[:, None, 0, 1]
        + tr[:, None, 0]
    )
    plane_y = (
        xy[..., 0] * a2[:, None, 1, 0]
        + xy[..., 1] * a2[:, None, 1, 1]
        + tr[:, None, 1]
    )
    p3 = (
        plane_x[..., None] * rot[:, None, :, 0]
        + plane_y[..., None] * rot[:, None, :, 1]
        + off[:, None, None] * rot[:, None, :, 2]
    )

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


def sample_at_packed(sheets, params, xy, document_ids, device):
    """Evaluate a flat point stream addressed by ragged document IDs."""

    params = params.to(device=device)
    document_ids = document_ids.to(device=device, dtype=torch.long)
    si = params[:, 0].long()
    quat, off = params[:, 1:5], params[:, 5]
    th = params[:, 6]
    sc = params[:, 7:9]
    sh = params[:, 9]
    tr = params[:, 10:12]
    cols = params[:, 12:24].reshape(params.shape[0], 4, 3)
    gph = params[:, 24]
    gfx = params[:, 25]
    gfy = params[:, 26]
    rot = _rotation(quat)
    a2 = torch.stack(
        [
            torch.stack(
                [
                    torch.cos(th) * sc[:, 0],
                    -torch.sin(th) * sc[:, 0] + sh,
                ],
                -1,
            ),
            torch.stack(
                [
                    torch.sin(th) * sc[:, 1],
                    torch.cos(th) * sc[:, 1],
                ],
                -1,
            ),
        ],
        -2,
    )
    selected_a2 = a2.index_select(0, document_ids)
    selected_translation = tr.index_select(0, document_ids)
    plane_x = (
        xy[:, 0] * selected_a2[:, 0, 0]
        + xy[:, 1] * selected_a2[:, 0, 1]
        + selected_translation[:, 0]
    )
    plane_y = (
        xy[:, 0] * selected_a2[:, 1, 0]
        + xy[:, 1] * selected_a2[:, 1, 1]
        + selected_translation[:, 1]
    )
    selected_rotation = rot.index_select(0, document_ids)
    selected_offset = off.index_select(0, document_ids)
    points = (
        plane_x[:, None] * selected_rotation[:, :, 0]
        + plane_y[:, None] * selected_rotation[:, :, 1]
        + selected_offset[:, None] * selected_rotation[:, :, 2]
    )
    selected_sheets = si.index_select(0, document_ids)
    field = sheets.texture_selected_packed(points, selected_sheets)
    selected_xy_phase = (
        gph.index_select(0, document_ids)
        + xy[:, 0] * gfx.index_select(0, document_ids)
        + xy[:, 1] * gfy.index_select(0, document_ids)
    )
    blend = 0.5 + 0.5 * torch.sin(selected_xy_phase)
    selected_colors = cols.index_select(0, document_ids)
    background = (
        selected_colors[:, 2] * (1.0 - blend[:, None])
        + selected_colors[:, 3] * blend[:, None]
    )
    alpha = field.abs().clamp(0.0, 1.0)[:, None]
    foreground = torch.where(
        field[:, None] > 0.0,
        selected_colors[:, 0],
        selected_colors[:, 1],
    )
    return background * (1.0 - alpha) + foreground * alpha
