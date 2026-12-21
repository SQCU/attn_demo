"""Learned parametric chirplet analysis and self-contained finite descriptions.

This is a source analysis/synthesis codec, not a second neural autoencoder.
Every support axis uses the same complex Gaussian/chirp atom family.
"""

from __future__ import annotations

import math
import struct
import time
from typing import NamedTuple

import numpy as np
import torch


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
    phase = 2 * math.pi * (
        (delta * atoms.fields.frequency[None]).sum(-1)
        + 0.5 * torch.einsum("nkr,krs,nks->nk", delta, atoms.phase_matrix, delta))
    return envelope * phase.cos(), -envelope * phase.sin()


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
    torch.cuda.synchronize(device)
    final = raw.sigmoid().detach()
    checkpoints.append((total_steps, final.cpu()))
    return ChirpletParameterFit(final, tuple(history), tuple(checkpoints), time.monotonic() - started)


def pack_chirplet_unsigned_codes(codes, bits) -> bytes:
    """Little-endian scalar bitstream using byte groups, without bit planes."""
    values = np.asarray(codes, dtype=np.uint32).reshape(-1)
    if bits in (8, 16, 32):
        return values.astype(f"<u{bits // 8}", copy=False).tobytes()
    divisor = math.gcd(bits, 8)
    group_symbols, group_bytes = 8 // divisor, bits // divisor
    padding = (-len(values)) % group_symbols
    words = (np.pad(values, (0, padding)) if padding else values).reshape(-1, group_symbols)
    packed = np.zeros((len(words), group_bytes), dtype=np.uint8)
    for slot in range(group_symbols):
        byte, shift = divmod(slot * bits, 8)
        word = (words[:, slot].astype(np.uint64) & np.uint64((1 << bits) - 1)) << shift
        for lane in range((shift + bits + 7) // 8):
            packed[:, byte + lane] |= (word >> (8 * lane)).astype(np.uint8)
    return packed.reshape(-1)[:(len(values) * bits + 7) // 8].tobytes()


def unpack_chirplet_unsigned_codes(payload, count, bits):
    if bits in (8, 16, 32):
        return np.frombuffer(payload, dtype=f"<u{bits // 8}", count=count)
    divisor = math.gcd(bits, 8)
    group_symbols, group_bytes = 8 // divisor, bits // divisor
    group_count = (count + group_symbols - 1) // group_symbols
    raw = np.frombuffer(payload, dtype=np.uint8, count=(count * bits + 7) // 8)
    padding = group_count * group_bytes - len(raw)
    packed = (np.pad(raw, (0, padding)) if padding else raw).reshape(group_count, group_bytes)
    values = np.empty((group_count, group_symbols), dtype=np.uint32)
    for slot in range(group_symbols):
        byte, shift = divmod(slot * bits, 8)
        word = np.zeros(group_count, dtype=np.uint64)
        for lane in range((shift + bits + 7) // 8):
            word |= packed[:, byte + lane].astype(np.uint64) << (8 * lane)
        values[:, slot] = (word >> shift) & np.uint64((1 << bits) - 1)
    return values.reshape(-1)[:count]


CHIRPLET_HEADER = struct.Struct("<4sBBBBIff")


def encode_chirplet_description(normalized, chart, extents, *, bits,
                               residual_bits=0, auxiliary_time_sigma=0.125,
                               displayed_time=0.0):
    _, codes = quantize_chirplet_coordinates(normalized, bits, residual_bits)
    header = CHIRPLET_HEADER.pack(b"CHP1", chart.rank, chart.channels, bits,
                                 residual_bits, len(normalized), auxiliary_time_sigma, displayed_time)
    header += np.asarray(extents, dtype="<u4").tobytes()
    header += torch.stack((chart.lower, chart.upper)).cpu().numpy().astype("<f4").tobytes()
    payloads = [pack_chirplet_unsigned_codes(codes[0].cpu().numpy(), bits)]
    if residual_bits:
        payloads.append(pack_chirplet_unsigned_codes(codes[1].cpu().numpy(), residual_bits))
    return header + b"".join(payloads)


def decode_chirplet_description(payload, *, device) -> DecodedChirpletDescription:
    _, rank, channels, bits, residual_bits, count, sigma, tau = CHIRPLET_HEADER.unpack_from(payload)
    field_count = sum(chirplet_field_widths(rank, channels))
    offset = CHIRPLET_HEADER.size
    extents = tuple(np.frombuffer(payload, dtype="<u4", count=rank, offset=offset).tolist())
    offset += 4 * rank
    bounds = np.frombuffer(payload, dtype="<f4", count=2 * field_count, offset=offset).copy().reshape(2, field_count)
    chart = ChirpletParameterChart(rank, channels, *torch.tensor(bounds, device=device).unbind())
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
