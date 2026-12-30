"""Device-independent schedule operands, ordinal arithmetic, and block axes."""
from __future__ import annotations

from functools import lru_cache
from importlib.util import find_spec
import math
from typing import NamedTuple
import torch

INVERSE_SQRT2 = 2.0 ** -0.5
TAU = 2.0 * math.pi
CHIRP_RATE_Q16_DENOMINATOR = 1 << 16
CHIRP_RATES: tuple[float, ...] = (0.0, 1.0, -1.0, 3.0, -3.0, 6.0, -6.0, 12.0)


def chirplet_temporal_stage(wt: int) -> int:
    """Return dyadic frequency octave stage for signed frequency ordinal `wt`."""
    return 0 if wt <= 0 else ((int(wt) + 1) >> 1).bit_length()


def periodic_sqrt_hann(
    length: int,
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Exact periodic sqrt-Hann COLA tight-frame window `sin(pi * (n + 1/2) / M)`."""
    n = torch.arange(int(length), dtype=dtype, device=device)
    return torch.sin((math.pi / float(max(1, int(length)))) * (n + 0.5))


def cola_window_frame(
    samples_i16: torch.Tensor,
    *,
    window: int = 32,
    arrival_windows: int = 64,
) -> tuple[torch.Tensor, int]:
    """50%-overlapped periodic sqrt-Hann COLA framing -> `[N_arr * M, B_windows, C]` int16 field."""
    x = samples_i16.to(torch.int16)
    if x.ndim == 1:
        x = x.unsqueeze(-1)
    n_orig, c_ch = int(x.shape[0]), int(x.shape[1])
    m = max(4, min(32, int(window) & ~1))
    hop = m >> 1
    if n_orig == 0:
        return torch.zeros((m, 1, max(1, c_ch)), dtype=torch.int16), 0
    pad_l = hop
    rem = (n_orig + pad_l) % hop
    pad_r = hop + ((hop - rem) % hop)
    xp = torch.nn.functional.pad(x.to(torch.float32).transpose(0, 1), (pad_l, pad_r)).transpose(0, 1)
    wins = xp.unfold(0, m, hop)
    w_tot = int(wins.shape[0])
    b_win = max(1, min(int(arrival_windows), w_tot))
    n_arr = (w_tot + b_win - 1) // b_win
    if n_arr * b_win > w_tot:
        wins = torch.nn.functional.pad(wins, (0, 0, 0, 0, 0, n_arr * b_win - w_tot))
    framed = (wins * periodic_sqrt_hann(m, device=wins.device).reshape(1, 1, m)).round().clamp(-32768, 32767).to(torch.int16)
    return framed.reshape(n_arr, b_win, c_ch, m).permute(0, 3, 1, 2).contiguous().reshape(n_arr * m, b_win, c_ch), n_orig


def cola_window_synthesize(
    frames: torch.Tensor,
    *,
    orig_samples: int = 0,
    window: int = 32,
) -> torch.Tensor:
    """Invert `[N_arr * M, B_windows, C]` COLA frames back to continuous `[N, C]` int16 samples."""
    if frames.numel() == 0:
        return torch.zeros((max(0, orig_samples), 1), dtype=torch.int16)
    m = max(4, min(32, int(window) & ~1))
    hop = m >> 1
    tot_t, b_win, c_ch = int(frames.shape[0]), int(frames.shape[1]), int(frames.shape[2])
    n_arr = tot_t // m
    if n_arr == 0:
        return torch.zeros((max(0, orig_samples), c_ch), dtype=torch.int16)
    wins = frames[:n_arr * m].to(torch.float32).reshape(n_arr, m, b_win, c_ch).permute(0, 2, 1, 3).reshape(n_arr * b_win, m, c_ch)
    weighted = wins * periodic_sqrt_hann(m, device=wins.device).reshape(1, m, 1)
    n_wins = int(weighted.shape[0])
    out_len = (n_wins - 1) * hop + m
    out = torch.zeros((out_len, c_ch), dtype=torch.float32, device=wins.device)
    even = weighted[0::2]
    out[:even.shape[0] * m].add_(even.reshape(-1, c_ch))
    if n_wins > 1:
        odd = weighted[1::2]
        out[hop:hop + odd.shape[0] * m].add_(odd.reshape(-1, c_ch))
    trimmed = out[hop:hop + orig_samples] if orig_samples > 0 else out[hop:max(hop, out_len - hop)]
    return trimmed.round().clamp(-32768, 32767).to(torch.int16)


@lru_cache(maxsize=256)
def unitary_dc_orthogonal_chirp_matrix(m: int, rate_cycles: float) -> torch.Tensor:
    """Construct `[m, m]` complex128 unitary chirplet matrix with pure DC row 0 and zero-sum AC rows `1..m-1`."""
    m = int(m)
    if m <= 1:
        return torch.ones((1, 1), dtype=torch.complex128)
    t = torch.arange(m, dtype=torch.float64).unsqueeze(0)
    u = (t + 0.5) / float(m) - 0.5
    wt = torch.arange(m, dtype=torch.int64)
    q = (wt + 1) >> 1
    k = torch.where((wt & 1) != 0, q, m - q).remainder(m).to(torch.float64).unsqueeze(1)
    ph = TAU * ((k * t) / float(m) + float(rate_cycles) * (u * u))
    cand = torch.polar(torch.full_like(ph, 1.0 / math.sqrt(float(m))), -ph)
    cand[0] = torch.complex(torch.full((m,), 1.0 / math.sqrt(float(m)), dtype=torch.float64), torch.zeros(m, dtype=torch.float64))
    if float(rate_cycles) == 0.0:
        return cand
    q_mat, r_mat = torch.linalg.qr(cand.conj().T, mode="reduced")
    diag = torch.diagonal(r_mat)
    fix = torch.where(diag.abs() > 1e-12, diag / diag.abs(), torch.ones_like(diag))
    return (q_mat * fix.unsqueeze(0)).conj().T.contiguous()


@lru_cache(maxsize=2)
def build_unitary_chirp_q13_table() -> torch.Tensor:
    """Build `(8 * 32 * 32 * 32,)` packed `(cos_q13 | (sin_q13 << 16))` int32 table with exact zero-sum AC rows."""
    tab = torch.zeros((len(CHIRP_RATES), 32, 32, 32), dtype=torch.int32)
    for r_idx, rate in enumerate(CHIRP_RATES):
        for m in range(1, 33):
            umat = unitary_dc_orthogonal_chirp_matrix(m, rate)
            cq = torch.round(8192.0 * umat.real).to(torch.int64)
            sq = torch.round(8192.0 * umat.imag).to(torch.int64)
            sq[0].zero_()
            if m > 1:
                mid = m >> 1
                cq[1:, mid] -= cq[1:].sum(dim=1)
                sq[1:, mid] -= sq[1:].sum(dim=1)
            tab[r_idx, m - 1, :m, :m] = ((cq & 0xFFFF) | ((sq & 0xFFFF) << 16)).to(torch.int32)
    return tab.reshape(-1)


def invert_unitary_chirp_1d(w: torch.Tensor, r_idx: int, s_rank: int) -> torch.Tensor:
    """Exact real unitary dual `U_re^T * re + U_im^T * im` of the Q13 chirplet forward projection."""
    m = int(w.shape[0])
    scale = 1.0 if int(s_rank) == 2 else 16.0
    re = w[..., 0::2].to(torch.float32) * scale
    im = w[..., 1::2].to(torch.float32) * scale
    umat = unitary_dc_orthogonal_chirp_matrix(m, CHIRP_RATES[int(r_idx) & 7])
    u_re = umat.real.to(dtype=torch.float32, device=re.device)
    u_im = umat.imag.to(dtype=torch.float32, device=re.device)
    rec = torch.tensordot(u_re.T, re, dims=([1], [0])) + torch.tensordot(u_im.T, im, dims=([1], [0]))
    return rec.round().to(torch.int32)

_with_triton = find_spec("triton") is not None
if _with_triton:
    import triton
    import triton.language as tl

    @triton.jit
    def _dyadic_product_morton_ranks_kernel(
        coordinates, axis_extents, ranks, row_count,
        coordinate_row_stride: tl.constexpr, coordinate_axis_stride: tl.constexpr,
        extent_row_stride: tl.constexpr, extent_axis_stride: tl.constexpr,
        ROW_EXTENTS: tl.constexpr, AXIS_COUNT: tl.constexpr, AXIS_BLOCK: tl.constexpr, BLOCK: tl.constexpr,
    ):
        rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        live_rows = rows < row_count
        axes = tl.arange(0, AXIS_BLOCK)
        live_axes = axes < AXIS_COUNT
        coords = tl.load(coordinates + rows[:, None] * coordinate_row_stride + axes[None, :] * coordinate_axis_stride,
                         mask=live_rows[:, None] & live_axes[None, :], other=0).to(tl.int64)
        ext_off = rows[:, None] * extent_row_stride if ROW_EXTENTS else 0
        extents = tl.load(axis_extents + ext_off + axes[None, :] * extent_axis_stride,
                          mask=live_rows[:, None] & live_axes[None, :], other=1).to(tl.int64)
        clz = tl.inline_asm_elementwise("clz.b64 $0, $1;", constraints="=r,l",
                                        args=[extents - 1], dtype=tl.int32, is_pure=True, pack=1)
        digit_counts = (64 - clz).to(tl.int64)
        max_digits = tl.max(tl.max(digit_counts, 1), 0)
        prefix_lo = tl.zeros((BLOCK, AXIS_BLOCK), tl.int64)
        compat_axis = extents
        compat_prod = tl.full((BLOCK,), 1, tl.int64)
        for axis in range(AXIS_COUNT):
            compat_prod *= tl.sum(tl.where(axes[None, :] == axis, extents, 0), axis=1)
        morton_ranks = tl.zeros((BLOCK,), tl.int64)
        for digit_ordinal in range(max_digits):
            for axis in range(AXIS_COUNT):
                sel = axes[None, :] == axis
                ext = tl.sum(tl.where(sel, extents, 0), axis=1)
                coord = tl.sum(tl.where(sel, coords, 0), axis=1)
                dc = tl.sum(tl.where(sel, digit_counts, 0), axis=1)
                active = digit_ordinal < dc
                child_ext = 1 << tl.maximum(dc - digit_ordinal - 1, 0)
                digit = (coord // child_ext) & 1
                parent_lo = tl.sum(tl.where(sel, prefix_lo, 0), axis=1)
                child_lo = parent_lo + digit * child_ext
                smaller = tl.maximum(tl.minimum(ext, child_lo) - parent_lo, 0)
                other_prod = compat_prod // tl.sum(tl.where(sel, compat_axis, 0), axis=1)
                morton_ranks += tl.where(active, smaller * other_prod, 0)
                child_axis = tl.maximum(tl.minimum(ext, child_lo + child_ext) - child_lo, 0)
                compat_axis = tl.where(sel & active[:, None], child_axis[:, None], compat_axis)
                prefix_lo = tl.where(sel & active[:, None], child_lo[:, None], prefix_lo)
                compat_prod = tl.where(active, other_prod * child_axis, compat_prod)
        tl.store(ranks + rows, morton_ranks, mask=live_rows)


def exclusive_prefix_offsets(
    counts: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Lower one counted ragged relation to its exclusive prefix offsets."""

    offsets = (
        torch.empty(
            counts.shape[0] + 1,
            dtype=counts.dtype,
            device=counts.device,
        )
        if out is None
        else out
    )
    offsets[:1].zero_()
    torch.cumsum(counts, dim=0, out=offsets[1:])
    return offsets


def run_group_ids(starts: torch.Tensor) -> torch.Tensor:
    """Assign dense 0-based group IDs from boolean or integer run-start flags."""

    return starts.to(torch.int64).cumsum(0) - 1


def positive_int64_bit_lengths(values: torch.Tensor) -> torch.Tensor:
    """Count positive int64 magnitude bits in six batched partition steps."""

    remaining = values
    lengths = torch.zeros_like(values)
    for shift in (32, 16, 8, 4, 2, 1):
        upper = remaining.ge(1 << shift)
        lengths += upper.to(torch.int64) * shift
        remaining = torch.where(
            upper,
            torch.bitwise_right_shift(remaining, shift),
            remaining,
        )
    return lengths + remaining.gt(0).to(torch.int64)


class ProductRefinementSchedule(NamedTuple):
    """One source-declared sequence of product-axis refinement events."""

    axis_extents: torch.Tensor
    temporal_axis_count: torch.Tensor
    stage_event_axis_ids: torch.Tensor
    stage_event_axis_digit_ordinals: torch.Tensor
    stage_event_radices: torch.Tensor
    stage_event_offsets: torch.Tensor


def dyadic_product_schedule(
    axis_extents: torch.Tensor,
    temporal_axis_count: int | torch.Tensor,
) -> ProductRefinementSchedule:
    """Build synchronized MSB-first dyadic stages for arbitrary ``R``/``T``."""

    extents = torch.as_tensor(axis_extents, dtype=torch.int64)
    temporal_count = torch.as_tensor(
        temporal_axis_count,
        dtype=torch.int64,
        device=extents.device,
    )
    maximum_extent = int(
        torch.cat((extents, extents.new_ones(1))).max().to("cpu")
    )
    stage_count = max(maximum_extent - 1, 0).bit_length()
    widths = positive_int64_bit_lengths((extents - 1).clamp_min(0))
    stages = torch.arange(
        stage_count,
        dtype=torch.int64,
        device=extents.device,
    )
    axes = torch.arange(
        extents.shape[0],
        dtype=torch.int64,
        device=extents.device,
    )
    active = stages[:, None] < widths[None, :]
    event_axis_ids = axes[None, :].expand(stage_count, -1)[active]
    event_axis_digit_ordinals = stages[:, None].expand(
        -1,
        extents.shape[0],
    )[active]
    event_counts = active.to(torch.int64).sum(1)
    return ProductRefinementSchedule(
        axis_extents=extents,
        temporal_axis_count=temporal_count,
        stage_event_axis_ids=event_axis_ids,
        stage_event_axis_digit_ordinals=event_axis_digit_ordinals,
        stage_event_radices=torch.full_like(event_axis_ids, 2),
        stage_event_offsets=exclusive_prefix_offsets(event_counts),
    )


def _schedule_event_suffix_divisors(
    schedule: ProductRefinementSchedule,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Resolve one schedule's event operands without a dense child product."""

    axes = schedule.stage_event_axis_ids.to(device)
    radices = schedule.stage_event_radices.to(device)
    divisors = torch.ones_like(radices)
    running = torch.ones(
        schedule.axis_extents.shape[0],
        dtype=torch.int64,
        device=device,
    )
    for event in reversed(range(axes.shape[0])):
        axis = axes[event : event + 1]
        suffix = running.index_select(0, axis)
        divisors[event : event + 1] = suffix
        running.index_copy_(
            0,
            axis,
            suffix * radices[event : event + 1],
        )
    return axes, radices, divisors


def _schedule_digit_relation(
    coordinates: torch.Tensor,
    axes: torch.Tensor,
    radices: torch.Tensor,
    divisors: torch.Tensor,
) -> torch.Tensor:
    return torch.remainder(
        torch.div(
            coordinates[:, axes],
            divisors[None, :],
            rounding_mode="floor",
        ),
        radices[None, :],
    )


def dyadic_product_morton_ranks(coordinates: torch.Tensor, axis_extents: torch.Tensor) -> torch.Tensor:
    """Rank rows in row-varying rectangular dyadic product schedules."""

    if not _with_triton:
        raise RuntimeError("dyadic_product_morton_ranks requires triton")
    values = torch.as_tensor(coordinates, dtype=torch.int64)
    extents = torch.as_tensor(axis_extents, dtype=torch.int64, device=values.device)
    if values.ndim != 2 or values.shape[1] == 0:
        raise TypeError("dyadic product coordinates must have shape [N, R>0]")
    match extents.ndim:
        case 1 if extents.shape == (values.shape[1],): row_ext, ext_rs = False, 0
        case 2 if extents.shape == values.shape: row_ext, ext_rs = True, extents.stride(0)
        case _: raise TypeError("dyadic product extents must have shape [R] or [N, R]")
    ranks = values.new_empty(values.shape[0])
    if values.shape[0] == 0:
        return ranks
    block = 128
    _dyadic_product_morton_ranks_kernel[(triton.cdiv(values.shape[0], block),)](
        values, extents, ranks, values.shape[0],
        coordinate_row_stride=values.stride(0), coordinate_axis_stride=values.stride(1),
        extent_row_stride=ext_rs, extent_axis_stride=extents.stride(-1),
        ROW_EXTENTS=row_ext, AXIS_COUNT=values.shape[1],
        AXIS_BLOCK=triton.next_power_of_2(values.shape[1]), BLOCK=block, num_warps=4,
    )
    return ranks


def schedule_morton_ranks(
    coordinates: torch.Tensor,
    schedule: ProductRefinementSchedule,
) -> torch.Tensor:
    """Rank rows in one finite rectangular generalized-Morton domain.

    The result is the contiguous position among coordinates inside
    ``schedule.axis_extents``, not a packed representation of a graph path.
    At each literal schedule event, the reduction counts only rectangular
    suffixes compatible with the already-fixed prefix.  It therefore handles
    non-power-of-radix extents without enumerating absent children or the
    complete coordinate product.
    """

    values = torch.as_tensor(coordinates, dtype=torch.int64)
    extents = schedule.axis_extents.to(values.device)
    if (
        _with_triton
        and values.is_cuda
        and values.ndim == 2
        and values.shape[1] > 0
        and extents.shape == (values.shape[1],)
        and bool(schedule.stage_event_radices.eq(2).all())
    ):
        return dyadic_product_morton_ranks(values, extents)
    axes, radices, divisors = _schedule_event_suffix_divisors(
        schedule,
        values.device,
    )
    digits = _schedule_digit_relation(values, axes, radices, divisors)
    prefix_lower_bounds = torch.zeros_like(values)
    compatible_axis_counts = extents[None, :].expand_as(values).clone()
    compatible_product_counts = extents.prod().expand(values.shape[0]).clone()
    ranks = values.new_zeros(values.shape[0])
    event_axes = axes.to(device="cpu").tolist()
    for event, axis in enumerate(event_axes):
        parent_lower = prefix_lower_bounds[:, axis]
        child_extent = divisors[event]
        child_lower = (
            parent_lower + digits[:, event] * child_extent
        )
        smaller_axis_count = (
            torch.minimum(extents[axis], child_lower) - parent_lower
        ).clamp_min(0)
        parent_axis_count = compatible_axis_counts[:, axis]
        other_axis_count = torch.div(
            compatible_product_counts,
            parent_axis_count,
            rounding_mode="floor",
        )
        ranks = ranks + smaller_axis_count * other_axis_count
        child_axis_count = (
            torch.minimum(extents[axis], child_lower + child_extent)
            - child_lower
        ).clamp_min(0)
        compatible_axis_counts[:, axis] = child_axis_count
        compatible_product_counts = other_axis_count * child_axis_count
        prefix_lower_bounds[:, axis] = child_lower
    return ranks


def butterfly_fold(
    even: torch.Tensor,
    odd: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One unitary Haar butterfly: paired operands to smooth and detail."""

    return (even + odd) * INVERSE_SQRT2, (even - odd) * INVERSE_SQRT2


def butterfly_unfold(
    smooth: torch.Tensor,
    detail: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Invert one unitary Haar butterfly into its paired operands."""

    return (
        (smooth + detail) * INVERSE_SQRT2,
        (smooth - detail) * INVERSE_SQRT2,
    )


def haar_1d_forward(
    x: torch.Tensor,
    axis: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One unitary odd-tail Haar split along ``axis`` (odd last lane passes through)."""

    axis %= x.ndim
    if x.shape[axis] <= 1:
        return x, x.narrow(axis, 0, 0)
    even = x[(slice(None),) * axis + (slice(0, None, 2),)]
    odd = x[(slice(None),) * axis + (slice(1, None, 2),)]
    pairs = odd.shape[axis]
    smooth_pairs, detail = butterfly_fold(even.narrow(axis, 0, pairs), odd)
    if even.shape[axis] > pairs:
        smooth = torch.cat(
            (smooth_pairs, even.narrow(axis, pairs, even.shape[axis] - pairs)),
            dim=axis,
        )
    else:
        smooth = smooth_pairs
    return smooth, detail


def haar_1d_inverse(
    smooth: torch.Tensor,
    detail: torch.Tensor,
    axis: int,
    target_len: int,
) -> torch.Tensor:
    """Invert one unitary odd-tail Haar split along ``axis``."""

    axis %= smooth.ndim
    pairs = target_len // 2
    if pairs == 0:
        return smooth.narrow(axis, 0, target_len)
    even, odd = butterfly_unfold(
        smooth.narrow(axis, 0, pairs),
        detail.narrow(axis, 0, pairs),
    )
    child_shape = list(even.shape)
    child_shape[axis] = pairs * 2
    out = torch.stack((even, odd), dim=axis + 1).reshape(child_shape)
    if target_len > pairs * 2:
        out = torch.cat(
            (out, smooth.narrow(axis, pairs, target_len - pairs * 2)),
            dim=axis,
        )
    return out


def nd_haar_level_forward(
    x: torch.Tensor,
    n_spatial: int,
) -> tuple[torch.Tensor, torch.Tensor, tuple[int, ...]]:
    """One separable N-D unitary odd-tail Haar level with zero-padded odd detail slots."""

    orig_shape = tuple(x.shape[:n_spatial])
    bands: list[tuple[int, torch.Tensor]] = [(0, x)]
    for ax in range(n_spatial):
        if x.shape[ax] <= 1:
            continue
        next_bands: list[tuple[int, torch.Tensor]] = []
        for mask, arr in bands:
            smooth, detail = haar_1d_forward(arr, ax)
            if smooth.shape[ax] > detail.shape[ax]:
                pad_shape = list(detail.shape)
                pad_shape[ax] = smooth.shape[ax] - detail.shape[ax]
                detail = torch.cat((detail, detail.new_zeros(pad_shape)), dim=ax)
            next_bands.append((mask, smooth))
            next_bands.append((mask | (1 << ax), detail))
        bands = next_bands
    bands.sort(key=lambda pair: pair[0])
    approx = bands[0][1]
    details = (
        torch.stack([b for _, b in bands[1:]], dim=n_spatial)
        if len(bands) > 1
        else approx.new_empty((*approx.shape[:n_spatial], 0, x.shape[-1]))
    )
    return approx, details, orig_shape


def nd_haar_level_inverse(
    approx: torch.Tensor,
    details: torch.Tensor,
    orig_shape: tuple[int, ...],
) -> torch.Tensor:
    """Invert one separable N-D unitary odd-tail Haar level."""

    n_spatial = len(orig_shape)
    active_axes = [ax for ax in range(n_spatial) if orig_shape[ax] > 1]
    if not active_axes:
        return approx
    band_map: dict[int, torch.Tensor] = {0: approx}
    sub_idx = 0
    for m in range(1, 1 << n_spatial):
        if any((m & (1 << ax)) and orig_shape[ax] <= 1 for ax in range(n_spatial)):
            continue
        band_map[m] = details.select(n_spatial, sub_idx)
        sub_idx += 1
    for ax in reversed(active_axes):
        bit = 1 << ax
        band_map = {
            m: haar_1d_inverse(lo, band_map[m | bit], ax, orig_shape[ax])
            for m, lo in band_map.items()
            if not (m & bit)
        }
    return band_map[0]


def dyadic_shapes(
    spatial_shape: tuple[int, ...],
    max_levels: int | None,
) -> tuple[list[tuple[int, ...]], tuple[int, ...]]:
    """Enumerate coarse-downward dyadic shapes and the terminal root shape."""

    shapes: list[tuple[int, ...]] = []
    cur = spatial_shape
    while max(cur) > 1 and (max_levels is None or len(shapes) < max_levels):
        shapes.append(cur)
        cur = tuple((d + 1) // 2 if d > 1 else 1 for d in cur)
    return shapes, cur


def chirp_quadratures(
    phase: torch.Tensor,
    envelope: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(cos(TAU * phase), -sin(TAU * phase))`` optionally scaled by ``envelope``."""

    angle = TAU * phase
    cosine, negative_sine = angle.cos(), -angle.sin()
    if envelope is None:
        return cosine, negative_sine
    return envelope * cosine, envelope * negative_sine


def _chirp_phase(
    block_count: int,
    block_extents: torch.Tensor,
    chirp_rates_q16: torch.Tensor,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    domain_rank = block_extents.shape[0]
    phase = torch.zeros(
        (block_count,) + tuple(int(value) for value in block_extents),
        dtype=dtype,
        device=device,
    )
    rates = chirp_rates_q16.to(dtype) / float(CHIRP_RATE_Q16_DENOMINATOR)
    for axis in range(domain_rank):
        extent = int(block_extents[axis])
        local = (
            torch.arange(extent, dtype=dtype, device=device) + 0.5
        ) / float(extent) - 0.5
        local_shape = [1] * (domain_rank + 1)
        local_shape[axis + 1] = extent
        rate_shape = [block_count] + [1] * domain_rank
        phase = phase + rates[:, axis].reshape(rate_shape) * local.square().reshape(
            local_shape
        )
    return phase


def _modulation(count, extents, rates, dtype, device, sign):
    if isinstance(rates, int):
        n, = extents
        return _one_window(int(n), rates, dtype, device, sign)
    phase = _chirp_phase(count, extents, rates, dtype, device)
    return torch.polar(torch.ones_like(phase), sign * TAU * phase)


@lru_cache(maxsize=64)
def _one_window(n, rate, dtype, device, sign):
    return _modulation(
        1, torch.tensor([n]), torch.tensor([[rate]], device=device), dtype, device, sign
    )


def _axis_haar_forward(tensor: torch.Tensor, axis: int) -> torch.Tensor:
    """Full-depth bounded orthonormal Haar along one axis, Mallat-packed."""

    parts: list[torch.Tensor] = []
    current = tensor
    while current.shape[axis] > 1:
        current, detail = haar_1d_forward(current, axis)
        parts.append(detail)
    return torch.cat([current] + list(reversed(parts)), dim=axis)


def _axis_haar_inverse(tensor: torch.Tensor, axis: int) -> torch.Tensor:
    length = tensor.shape[axis]
    fold_lengths: list[int] = []
    current_length = length
    while current_length > 1:
        fold_lengths.append(current_length)
        current_length -= current_length // 2
    current = tensor.narrow(axis, 0, current_length)
    cursor = current_length
    for target_len in reversed(fold_lengths):
        pairs = target_len // 2
        detail = tensor.narrow(axis, cursor, pairs)
        cursor += pairs
        current = haar_1d_inverse(current, detail, axis, target_len)
    return current


def analyze_spatial_axes(blocks: torch.Tensor, axes: range) -> torch.Tensor:
    """Apply unmodulated Haar analysis, retaining real input precision."""

    for axis in axes:
        blocks = _axis_haar_forward(blocks, axis)
    return blocks


def synthesize_spatial_axes(blocks: torch.Tensor, axes: range) -> torch.Tensor:
    for axis in reversed(axes):
        blocks = _axis_haar_inverse(blocks, axis)
    return blocks


def analyze_blocks(
    blocks: torch.Tensor,
    block_extents: torch.Tensor,
    chirp_rates_q16: torch.Tensor | int,
    temporal_axis_count: int,
    *,
    centered: bool = True,
) -> torch.Tensor:
    """Apply the declared within-block basis to already selected blocks."""

    modulation = _modulation(
        blocks.shape[0], block_extents, chirp_rates_q16, blocks.dtype, blocks.device, -1
    )
    temporal_axes = tuple(range(1, temporal_axis_count + 1))
    coefficients = blocks.to(modulation.dtype) * modulation[..., None]
    if temporal_axes:
        coefficients = torch.fft.fftn(coefficients, dim=temporal_axes, norm="ortho")
        if centered:
            coefficients = torch.fft.fftshift(coefficients, dim=temporal_axes)
    return analyze_spatial_axes(
        coefficients, range(temporal_axis_count + 1, block_extents.shape[0] + 1)
    )


def synthesize_blocks(
    coefficients: torch.Tensor,
    block_extents: torch.Tensor,
    chirp_rates_q16: torch.Tensor | int,
    temporal_axis_count: int,
    *,
    centered: bool = True,
) -> torch.Tensor:
    """Invert the same selected blocks, before cropping or placing the result."""

    coefficients = synthesize_spatial_axes(
        coefficients, range(temporal_axis_count + 1, block_extents.shape[0] + 1)
    )
    temporal_axes = tuple(range(1, temporal_axis_count + 1))
    blocks = coefficients
    if temporal_axes:
        blocks = torch.fft.ifftn(
            torch.fft.ifftshift(coefficients, dim=temporal_axes) if centered else coefficients,
            dim=temporal_axes,
            norm="ortho",
        )
    modulation = _modulation(
        blocks.shape[0], block_extents, chirp_rates_q16, blocks.real.dtype, blocks.device, 1
    )
    return (blocks * modulation[..., None]).real
