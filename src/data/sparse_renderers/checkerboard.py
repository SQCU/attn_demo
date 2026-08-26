"""Rotated checkerboard sparse renderer for CPU and CUDA tensors."""

import math

import torch
import triton
import triton.language as tl

from src.data.image_pattern_synthesis import ImagePatternShaderBinding
from .common import draw, uniform


@triton.jit
def _mix64(value):
    additive = tl.full(value.shape, -7046029254386353131, tl.int64).to(tl.uint64)
    multiplier_a = tl.full(value.shape, -4658895280553007687, tl.int64).to(tl.uint64)
    multiplier_b = tl.full(value.shape, -7723592293110705685, tl.int64).to(tl.uint64)
    value += additive
    value = ((value ^ (value >> 30)) * multiplier_a)
    value = ((value ^ (value >> 27)) * multiplier_b)
    return value ^ (value >> 31)


@triton.jit
def _checkerboard_kernel(
    sample_ids,
    kind_ids,
    integer_values,
    integer_offsets,
    cycles,
    colors,
    output,
    documents: tl.constexpr,
    cycle_count: tl.constexpr,
    sampling_seed: tl.constexpr,
    text_kind: tl.constexpr,
    block: tl.constexpr,
):
    document = tl.program_id(0) * block + tl.arange(0, block)
    live = document < documents
    kind = tl.load(kind_ids + document, mask=live, other=0)
    offset = tl.load(integer_offsets + document, mask=live, other=0)
    background = tl.load(integer_values + offset, mask=live & (kind == text_kind), other=-1)
    active = live & (kind == text_kind) & (background == 1)
    identity = tl.load(sample_ids + document, mask=active, other=0).to(tl.uint64)
    stream_stride = tl.full(identity.shape, -3335678366873096957, tl.int64).to(tl.uint64)
    angle_bits = _mix64(identity ^ sampling_seed ^ (8 * stream_stride))
    cycle_bits = _mix64(identity ^ sampling_seed ^ (9 * stream_stride))
    parameter = output + document * 27
    for channel in range(3):
        first = tl.load(colors + channel).to(tl.float32) * (1.0 / 255.0)
        second = tl.load(colors + 3 + channel).to(tl.float32) * (1.0 / 255.0)
        tl.store(parameter + 18 + channel, first, mask=active)
        tl.store(parameter + 21 + channel, second, mask=active)
    tl.store(parameter + 24, (angle_bits >> 40).to(tl.float32) * (3.141592653589793 / 16777216.0), mask=active)
    selected = (cycle_bits % cycle_count).to(tl.int64)
    tl.store(parameter + 25, tl.load(cycles + selected, mask=active, other=1.0), mask=active)
    tl.store(parameter + 26, 0.0, mask=active)


def _cpu(
    sample_ids,
    document_kind_ids,
    image_sizes,
    source_bytes,
    source_offsets,
    source_family_ids,
    document_integer_values,
    document_integer_offsets,
    renderer_float_values,
    renderer_integer_values,
    renderer_workspace_values,
    sampling_seed,
    dragon_kind,
    text_kind,
    output_parameters,
    output_artifact_ids,
):
    colors = renderer_integer_values[0].view(2, 3)
    cycles = renderer_float_values[0]
    for document in range(sample_ids.shape[0]):
        if int(document_kind_ids[document]) != text_kind:
            continue
        offset = int(document_integer_offsets[document])
        if int(document_integer_values[offset]) != 1:
            continue
        identity = int(sample_ids[document])
        output_parameters[document, 18:21].copy_(
            colors[0].to(output_parameters.dtype) * (1.0 / 255.0)
        )
        output_parameters[document, 21:24].copy_(
            colors[1].to(output_parameters.dtype) * (1.0 / 255.0)
        )
        output_parameters[document, 24] = math.pi * uniform(
            identity, sampling_seed, 8
        )
        output_parameters[document, 25] = cycles[
            draw(identity, sampling_seed, 9) % cycles.shape[0]
        ]
        output_parameters[document, 26] = 0.0


def _cuda(
    sample_ids,
    document_kind_ids,
    image_sizes,
    source_bytes,
    source_offsets,
    source_family_ids,
    document_integer_values,
    document_integer_offsets,
    renderer_float_values,
    renderer_integer_values,
    renderer_workspace_values,
    sampling_seed,
    dragon_kind,
    text_kind,
    output_parameters,
    output_artifact_ids,
):
    block = 128
    _checkerboard_kernel[(triton.cdiv(sample_ids.shape[0], block),)](
        sample_ids,
        document_kind_ids,
        document_integer_values,
        document_integer_offsets,
        renderer_float_values[0],
        renderer_integer_values[0],
        output_parameters,
        documents=sample_ids.shape[0],
        cycle_count=renderer_float_values[0].shape[0],
        sampling_seed=sampling_seed,
        text_kind=text_kind,
        block=block,
    )


_CPU = torch.library.Library("attn_demo_sparse_renderer", "IMPL", "CPU")
_CPU.impl("checkerboard", _cpu)
_CUDA = torch.library.Library("attn_demo_sparse_renderer", "IMPL", "CUDA")
_CUDA.impl("checkerboard", _cuda)


def binding(
    device: torch.device,
    colors: object,
    cycles: object,
    sampling_seed: int,
) -> ImagePatternShaderBinding:
    return ImagePatternShaderBinding(
        operation=torch.ops.attn_demo_sparse_renderer.checkerboard,
        float_values=(
            torch.tensor(cycles, dtype=torch.float32, device=device),
        ),
        integer_values=(
            torch.tensor(colors, dtype=torch.uint8, device=device),
        ),
        sampling_seed=sampling_seed,
    )


__all__ = ["binding"]
