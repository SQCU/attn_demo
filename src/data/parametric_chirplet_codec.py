"""Learned parametric chirplet analysis and self-contained finite descriptions.

This is a source analysis/synthesis codec, not a second neural autoencoder.
Every support axis uses the same complex Gaussian/chirp atom family.
"""

from __future__ import annotations

from array import array
import math
import struct
import sys
import time
from typing import NamedTuple

import torch

from .dataset_service import cpu_tensor_byte_view
from .finite_schedule import chirp_quadratures


class ChirpletParameterChart(NamedTuple):
    rank: int
    channels: int
    lower: torch.Tensor
    upper: torch.Tensor


class ChirpletParameterFields(NamedTuple):
    center: torch.Tensor
    log_scale: torch.Tensor
    shear: torch.Tensor
    frequency: torch.Tensor
    quadratic_phase: torch.Tensor
    real_amplitude: torch.Tensor
    imaginary_amplitude: torch.Tensor


class ChirpletParameterFit(NamedTuple):
    normalized_parameters: torch.Tensor
    history: tuple[dict, ...]
    checkpoints: tuple[tuple[int, torch.Tensor], ...]
    wall_seconds: float


class _PreparedChirpletAtoms(NamedTuple):
    fields: ChirpletParameterFields
    inverse_scale: torch.Tensor
    shear: torch.Tensor
    phase_matrix: torch.Tensor


class DecodedChirpletDescription(NamedTuple):
    chart: ChirpletParameterChart
    parameters: torch.Tensor
    extents: tuple[int, ...]
    auxiliary_time_sigma: float
    displayed_time: float


def chirplet_parameter_chart(rank, channels, *, minimum_scale, maximum_scale,
                             frequency_bound, chirp_bound, amplitude_bound,
                             device) -> ChirpletParameterChart:
    groups = [
        (rank, -1.0, 1.0),
        (rank, math.log(minimum_scale), math.log(maximum_scale)),
        (rank * (rank - 1) // 2, -1.5, 1.5),
        (rank, -frequency_bound, frequency_bound),
        (rank * (rank + 1) // 2, -chirp_bound, chirp_bound),
        (channels, -amplitude_bound, amplitude_bound),
        (channels, -amplitude_bound, amplitude_bound),
    ]
    return ChirpletParameterChart(rank, channels,
        torch.tensor([lo for count, lo, _ in groups for _ in range(count)], device=device),
        torch.tensor([hi for count, _, hi in groups for _ in range(count)], device=device))


def chirplet_field_widths(r, c):
    return r, r, r * (r - 1) // 2, r, r * (r + 1) // 2, c, c


def chirplet_parameter_fields(parameters, chart) -> ChirpletParameterFields:
    return ChirpletParameterFields(*parameters.split(
        chirplet_field_widths(chart.rank, chart.channels), dim=-1))


def normalized_chirplet_coordinates(extents, *, device) -> torch.Tensor:
    axes = [(torch.arange(n, device=device, dtype=torch.float32) + 0.5) * (2 / n) - 1
            for n in extents]
    return torch.cartesian_prod(*axes).reshape(-1, len(extents))


def _prepare_chirplet_atoms(parameters, chart):
    fields = chirplet_parameter_fields(parameters, chart)
    r, k = chart.rank, parameters.shape[0]
    shear = torch.eye(r, device=parameters.device).expand(k, r, r).clone()
    rows, columns = torch.tril_indices(r, r, -1, device=parameters.device)
    shear[:, rows, columns] = fields.shear
    phase_matrix = parameters.new_zeros((k, r, r))
    rows, columns = torch.triu_indices(r, r, device=parameters.device)
    phase_matrix[:, rows, columns] = fields.quadratic_phase
    phase_matrix[:, columns, rows] = fields.quadratic_phase
    return _PreparedChirpletAtoms(fields, fields.log_scale.neg().exp(), shear, phase_matrix)


def _chirplet_atom_quadratures(coordinates, atoms):
    delta = coordinates[:, None, :] - atoms.fields.center[None, :, :]
    whitened = torch.einsum("nkr,ksr->nks", delta * atoms.inverse_scale[None], atoms.shear)
    envelope = (-0.5 * whitened.square().sum(-1)).exp()
    phase = (
        (delta * atoms.fields.frequency[None]).sum(-1)
        + 0.5 * torch.einsum("nkr,krs,nks->nk", delta, atoms.phase_matrix, delta))
    return chirp_quadratures(phase, envelope)


def evaluate_parametric_chirplets(coordinates, parameters, chart, *, span=4096):
    atoms = _prepare_chirplet_atoms(parameters, chart)
    outputs = []
    for points in coordinates.split(span):
        real, imaginary = _chirplet_atom_quadratures(points, atoms)
        outputs.append(real @ atoms.fields.real_amplitude + imaginary @ atoms.fields.imaginary_amplitude)
    return torch.cat(outputs)


def quantize_chirplet_coordinates(normalized, bits, residual_bits=0, *, straight_through=False,
                                 return_codes=True):
    levels = (1 << bits) - 1
    base = (normalized * levels).round().clamp(0, levels)
    codes = [base.to(torch.int64)] if return_codes else []
    decoded = base / levels
    if residual_bits:
        residual_levels = (1 << residual_bits) - 1
        residual = ((normalized * levels - base + 0.5) * residual_levels).round().clamp(0, residual_levels)
        if return_codes:
            codes.append(residual.to(torch.int64))
        decoded = ((base + residual / residual_levels - 0.5) / levels).clamp(0, 1)
    if straight_through:
        decoded = normalized + (decoded - normalized).detach()
    return decoded, tuple(codes)


def _initialize_chirplet_amplitudes(design, values, *, iterations, ridge):
    """Fixed-iteration diagonally preconditioned CG; no atom Gram matrix."""
    rhs = design.T @ values / len(values)
    diagonal = design.square().mean(0)[:, None] + ridge
    solution = torch.zeros_like(rhs)
    residual = rhs
    preconditioned = residual / diagonal
    direction = preconditioned
    inner = (residual * preconditioned).sum(0, keepdim=True)
    tiny = torch.finfo(design.dtype).tiny
    for _ in range(iterations):
        applied = design.T @ (design @ direction) / len(values) + ridge * direction
        step = inner / (direction * applied).sum(0, keepdim=True).clamp_min(tiny)
        solution = solution + direction * step
        residual = residual - applied * step
        preconditioned = residual / diagonal
        next_inner = (residual * preconditioned).sum(0, keepdim=True)
        direction = preconditioned + direction * (next_inner / inner.clamp_min(tiny))
        inner = next_inner
    return solution


def fit_parametric_chirplets(coordinates, values, chart, atom_count, *, steps,
                            quantized_steps, quantized_bits, sample_count,
                            learning_rate, amplitude_penalty, seed,
                            initialization_iterations, initialization_ridge,
                            initial_frequency_std=0.03):
    """Per-document gradient analysis; its returned parameters are the code."""
    device = values.device
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.monotonic()
    generator = torch.Generator(device=device).manual_seed(seed)
    r, c = chart.rank, chart.channels
    center = torch.rand((atom_count, r), device=device, generator=generator) * 2 - 1
    scale = values.new_full((atom_count, r), math.log(2 / atom_count ** (1 / r)))
    center[0] = 0
    scale[0] = math.log(3)
    initial = torch.cat((center, scale,
        values.new_zeros((atom_count, r * (r - 1) // 2)),
        torch.randn((atom_count, r), device=device, generator=generator) * initial_frequency_std,
        torch.randn((atom_count, r * (r + 1) // 2), device=device, generator=generator) * 0.01,
        values.new_zeros((atom_count, 2 * c))), dim=-1)
    sample = torch.randint(len(values), (min(sample_count, len(values)),), device=device, generator=generator)
    with torch.no_grad():
        real, imaginary = _chirplet_atom_quadratures(coordinates[sample], _prepare_chirplet_atoms(initial, chart))
        design = torch.cat((real, imaginary), -1)
        amplitudes = _initialize_chirplet_amplitudes(design, values[sample],
            iterations=initialization_iterations, ridge=initialization_ridge)
        initial[:, -2 * c:] = torch.cat((amplitudes[:atom_count], amplitudes[atom_count:]), -1)
    normalized = ((initial - chart.lower) / (chart.upper - chart.lower)).clamp(0.0001, 0.9999)
    raw = torch.nn.Parameter(torch.logit(normalized))
    optimizer = torch.optim.Adam([raw], lr=learning_rate)
    history, checkpoints = [], [(0, normalized.detach().cpu())]
    total_steps = steps + quantized_steps
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    for step in range(total_steps):
        selected = torch.randint(len(values), (sample_count,), device=device, generator=generator)
        normalized = raw.sigmoid()
        encoded = normalized
        if step >= steps:
            encoded, _ = quantize_chirplet_coordinates(normalized, quantized_bits,
                straight_through=True, return_codes=False)
        parameters = chart.lower + encoded * (chart.upper - chart.lower)
        predicted = evaluate_parametric_chirplets(coordinates[selected], parameters, chart)
        amplitudes = parameters[:, -2 * c:]
        loss = (predicted - values[selected]).square().mean() + amplitude_penalty * amplitudes.square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        fraction = (step + 1) / total_steps
        optimizer.param_groups[0]["lr"] = learning_rate * (0.15 + 0.85 * (1 - fraction))
        if step == total_steps // 2 - 1:
            checkpoints.append((step + 1, raw.sigmoid().detach().cpu()))
        if step % 100 == 0 or step == total_steps - 1:
            history.append({"step": step + 1, "sampled_loss": float(loss.detach()),
                            "elapsed_seconds": time.monotonic() - started,
                            "quantized_forward": step >= steps})
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    final = raw.sigmoid().detach()
    checkpoints.append((total_steps, final.cpu()))
    return ChirpletParameterFit(final, tuple(history), tuple(checkpoints), time.monotonic() - started)


_ARRAY_CODES = {8: "B", 16: "H", 32: "I"}
_PACK_DTYPES = {8: torch.uint8, 16: torch.int16, 32: torch.int32}


def _bit_group_layout(bits: int) -> tuple[int, int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    divisor = math.gcd(bits, 8)
    group_symbols, group_bytes = 8 // divisor, bits // divisor
    slots = torch.arange(group_symbols, dtype=torch.int64)
    byte_pos = (slots * bits) // 8
    bit_shift = (slots * bits) % 8
    lane_count = (bit_shift + bits + 7) // 8
    lanes = torch.arange(int(lane_count.max()), dtype=torch.int64)
    return group_symbols, group_bytes, byte_pos, bit_shift, lane_count, lanes


def _tensor_bytes(values: torch.Tensor) -> bytes:
    byte_view = cpu_tensor_byte_view(values.contiguous())
    return bytes(byte_view.view)


def pack_chirplet_unsigned_codes(codes, bits) -> bytes:
    """Little-endian scalar bitstream using byte groups, without bit planes."""
    values = torch.as_tensor(codes, dtype=torch.int64, device="cpu").reshape(-1)
    mask = (1 << bits) - 1
    if bits in _ARRAY_CODES:
        if sys.byteorder == "little" or bits == 8:
            return _tensor_bytes((values & mask).to(_PACK_DTYPES[bits]))
        arr = array(_ARRAY_CODES[bits], (values & mask).tolist())
        arr.byteswap()
        return arr.tobytes()
    orig_len = values.numel()
    if orig_len == 0:
        return b""
    group_symbols, group_bytes, byte_pos, bit_shift, _lane_count, lanes = _bit_group_layout(bits)
    if padding := (-orig_len) % group_symbols:
        values = torch.nn.functional.pad(values, (0, padding))
    words = (values.reshape(-1, group_symbols) & mask) << bit_shift[None, :]
    lane_bytes = (words[:, :, None] >> (8 * lanes[None, None, :])) & 0xFF
    dst = (byte_pos[:, None] + lanes[None, :]).reshape(-1)
    valid = dst < group_bytes
    packed = torch.zeros((words.shape[0], group_bytes), dtype=torch.int64)
    packed.index_add_(1, dst[valid], lane_bytes.reshape(words.shape[0], -1)[:, valid])
    return _tensor_bytes(packed.to(torch.uint8).reshape(-1)[: (orig_len * bits + 7) // 8])


def unpack_chirplet_unsigned_codes(payload, count, bits) -> array:
    if bits in _ARRAY_CODES:
        arr = array(_ARRAY_CODES[bits])
        arr.frombytes(memoryview(payload)[: count * (bits // 8)])
        if sys.byteorder != "little" and bits > 8:
            arr.byteswap()
        return arr
    if count == 0:
        return array("I")
    group_symbols, group_bytes, byte_pos, bit_shift, lane_count, lanes = _bit_group_layout(bits)
    group_count = (count + group_symbols - 1) // group_symbols
    raw_len = (count * bits + 7) // 8
    raw = torch.frombuffer(bytearray(memoryview(payload)[:raw_len]), dtype=torch.uint8)
    if padding := group_count * group_bytes - raw.numel():
        raw = torch.nn.functional.pad(raw, (0, padding))
    packed = raw.reshape(group_count, group_bytes).to(torch.int64)
    byte_idx = (byte_pos[:, None] + lanes[None, :]).clamp_max(group_bytes - 1)
    valid = lanes[None, :] < lane_count[:, None]
    words = ((packed[:, byte_idx] << (8 * lanes[None, None, :])) * valid[None, :, :]).sum(-1)
    values = ((words >> bit_shift[None, :]) & ((1 << bits) - 1)).reshape(-1)[:count]
    out = array("I")
    if sys.byteorder == "little":
        byte_view = cpu_tensor_byte_view(values.to(torch.int32).contiguous())
        out.frombytes(byte_view.view)
    else:
        out.extend(values.tolist())
    return out


CHIRPLET_HEADER = struct.Struct("<4sBBBBIff")


def encode_chirplet_description(normalized, chart, extents, *, bits,
                               residual_bits=0, auxiliary_time_sigma=0.125,
                               displayed_time=0.0):
    _, codes = quantize_chirplet_coordinates(normalized, bits, residual_bits)
    header = CHIRPLET_HEADER.pack(b"CHP1", chart.rank, chart.channels, bits,
                                 residual_bits, len(normalized), auxiliary_time_sigma, displayed_time)
    header += struct.pack(f"<{len(extents)}I", *(int(e) for e in extents))
    bounds = torch.stack((chart.lower, chart.upper)).detach().to(device="cpu", dtype=torch.float32).reshape(-1)
    header += struct.pack(f"<{bounds.numel()}f", *bounds.tolist())
    payloads = [pack_chirplet_unsigned_codes(codes[0], bits)]
    if residual_bits:
        payloads.append(pack_chirplet_unsigned_codes(codes[1], residual_bits))
    return header + b"".join(payloads)


def decode_chirplet_description(payload, *, device) -> DecodedChirpletDescription:
    _, rank, channels, bits, residual_bits, count, sigma, tau = CHIRPLET_HEADER.unpack_from(payload)
    field_count = sum(chirplet_field_widths(rank, channels))
    offset = CHIRPLET_HEADER.size
    extents = struct.unpack_from(f"<{rank}I", payload, offset)
    offset += 4 * rank
    bounds = struct.unpack_from(f"<{2 * field_count}f", payload, offset)
    chart = ChirpletParameterChart(rank, channels, *torch.tensor(bounds, device=device, dtype=torch.float32).reshape(2, field_count).unbind())
    offset += 8 * field_count
    scalar_count = count * field_count
    byte_count = (scalar_count * bits + 7) // 8
    base = torch.tensor(unpack_chirplet_unsigned_codes(payload[offset:offset + byte_count], scalar_count, bits),
                        device=device, dtype=torch.float32).reshape(count, field_count)
    normalized = base / ((1 << bits) - 1)
    if residual_bits:
        offset += byte_count
        residual = torch.tensor(unpack_chirplet_unsigned_codes(payload[offset:], scalar_count, residual_bits),
                                device=device, dtype=torch.float32).reshape(count, field_count)
        normalized = ((base + residual / ((1 << residual_bits) - 1) - 0.5) / ((1 << bits) - 1)).clamp(0, 1)
    return DecodedChirpletDescription(chart, chart.lower + normalized * (chart.upper - chart.lower),
                                     extents, sigma, tau)


def lower_chirplet_description_to_cca2(payload: bytes) -> bytes:
    """Lower a CHP1 chirplet description into 1-byte-marked progressive CCA3 bit-planes."""
    from .ccctok import tokenize_bitplanes

    magic, rank, channels, bits, residual_bits, count, _s, _t = CHIRPLET_HEADER.unpack_from(payload)
    if magic != b"CHP1":
        raise ValueError(f"expected CHP1 payload, got {magic!r}")
    field_count = sum(chirplet_field_widths(rank, channels))
    off = CHIRPLET_HEADER.size + 4 * rank + 8 * field_count
    meta, scalar_count = payload[:off], count * field_count
    byte_count = (scalar_count * bits + 7) // 8
    base = torch.tensor(unpack_chirplet_unsigned_codes(payload[off : off + byte_count], scalar_count, bits), dtype=torch.int64)
    codes = ((base << residual_bits) | torch.tensor(unpack_chirplet_unsigned_codes(payload[off + byte_count :], scalar_count, residual_bits), dtype=torch.int64)) if residual_bits else base
    return tokenize_bitplanes(int.from_bytes(b"CHP1", "little"), meta, codes.tolist())


def restore_chirplet_description_from_cca2(wire: bytes, *, return_info: bool = False) -> bytes | tuple[bytes, dict]:
    """Total decoder over all V* for CCA3 CHP1 chirplet descriptions."""
    from .ccctok import detokenize

    raw = bytes(wire); forest = detokenize(raw)
    def ret(out_b: bytes, status: str):
        return (out_b, {"strict_valid": bool(forest.strict_valid), "pending": bool(forest.pending), "lifted_count": int(forest.lifted_count), "wire_bytes": len(raw), "status": status}) if return_info else out_b
    if not forest.enclosures:
        return ret(b"", "no_enclosures")
    root = forest.enclosures[0]
    if root.meta_lo + 6 > root.meta_hi or root.meta_hi > len(raw) or raw[root.meta_lo : root.meta_lo + 4] != b"CHP1":
        return ret(b"", "invalid_chp1_magic" if root.meta_lo + 6 <= root.meta_hi <= len(raw) else "lifted_root_meta")
    meta = raw[root.meta_lo + 6 : root.meta_hi]
    if len(meta) < CHIRPLET_HEADER.size:
        return ret(b"", "truncated_chp1_meta")
    magic, rank, channels, bits, residual_bits, count, _s, _t = CHIRPLET_HEADER.unpack_from(meta, 0)
    if magic != b"CHP1" or not (1 <= rank <= 16 and 1 <= channels <= 64 and 1 <= bits <= 32 and residual_bits <= 32):
        return ret(b"", "invalid_chp1_geometry")
    field_count = sum(chirplet_field_widths(rank, channels)); scalar_count = count * field_count
    if len(meta) != CHIRPLET_HEADER.size + 4 * rank + 8 * field_count or scalar_count > 64_000_000:
        return ret(b"", "truncated_chp1_chart" if scalar_count <= 64_000_000 else "chp1_extent_overflow")
    try:
        codes = torch.tensor(forest.restore_progressive_dense(0, limit=scalar_count * 8), dtype=torch.int64).reshape(-1)
    except ValueError:
        return ret(b"", "invalid_chp1_extent")
    if codes.numel() != scalar_count and not forest.pending:
        return ret(b"", "invalid_chp1_extent")
    padded = torch.nn.functional.pad(codes, (0, scalar_count - codes.numel())) if codes.numel() < scalar_count else codes[:scalar_count]
    u_codes = padded & ((1 << (bits + residual_bits)) - 1)
    payload = (meta + pack_chirplet_unsigned_codes(u_codes >> residual_bits, bits) + pack_chirplet_unsigned_codes(u_codes & ((1 << residual_bits) - 1), residual_bits)) if residual_bits else (meta + pack_chirplet_unsigned_codes(u_codes, bits))
    return ret(payload, "partial_lifted" if forest.lifted_count else ("pending" if forest.pending else "ok"))
