"""Procedural Dragon parameter renderer for CPU and CUDA tensors."""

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
def _uniform(identity, seed, stream: tl.constexpr):
    stream_stride = tl.full(identity.shape, -3335678366873096957, tl.int64).to(tl.uint64)
    value = _mix64(identity ^ seed ^ (stream * stream_stride))
    return (value >> 40).to(tl.float32) * (1.0 / 16777216.0)


@triton.jit
def _dragon_kernel(
    sample_ids,
    kind_ids,
    renderer_integer_values,
    output,
    documents: tl.constexpr,
    sampling_seed: tl.constexpr,
    dragon_kind: tl.constexpr,
    text_kind: tl.constexpr,
    block: tl.constexpr,
):
    document = tl.program_id(0) * block + tl.arange(0, block)
    live = document < documents
    kind = tl.load(kind_ids + document, mask=live, other=0)
    active = live & ((kind == dragon_kind) | (kind == text_kind))
    identity = tl.load(sample_ids + document, mask=active, other=0).to(tl.uint64)
    sheet_count = tl.load(renderer_integer_values).to(tl.int64)
    parameter = output + document * 27
    u0 = _uniform(identity, sampling_seed, 0)
    tl.store(parameter, (u0 * sheet_count).to(tl.int32), mask=active)
    for index in range(1, 27):
        value = _uniform(identity, sampling_seed, index)
        if index == 1 or index == 3 or index == 25:
            partner = _uniform(identity, sampling_seed, index + 1)
            value = tl.sqrt(-2.0 * tl.log(1.0 - value)) * tl.cos(
                6.283185307179586 * partner
            )
        elif index == 2 or index == 4 or index == 26:
            partner = _uniform(identity, sampling_seed, index - 1)
            value = tl.sqrt(-2.0 * tl.log(1.0 - partner)) * tl.sin(
                6.283185307179586 * value
            )
        elif index == 5:
            value = 0.5 * value - 0.25
        elif index == 6 or index == 24:
            value = 6.283185307179586 * value
        elif index == 7 or index == 8:
            value = tl.exp(0.9 * value - 0.45)
        elif index == 9:
            value = 0.5 * value - 0.25
        elif index == 10 or index == 11:
            value = 0.7 * value - 0.35
        tl.store(parameter + index, value, mask=active)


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
    sheet_count = int(renderer_integer_values[0][0])
    for document in range(sample_ids.shape[0]):
        kind = int(document_kind_ids[document])
        if kind != dragon_kind and kind != text_kind:
            continue
        identity = int(sample_ids[document])
        row = output_parameters[document]
        row[0] = draw(identity, sampling_seed, 0) % sheet_count
        for index in range(1, 27):
            value = uniform(identity, sampling_seed, index)
            if index in (1, 3, 25):
                partner = uniform(identity, sampling_seed, index + 1)
                value = math.sqrt(-2.0 * math.log(1.0 - value)) * math.cos(
                    2.0 * math.pi * partner
                )
            elif index in (2, 4, 26):
                partner = uniform(identity, sampling_seed, index - 1)
                value = math.sqrt(-2.0 * math.log(1.0 - partner)) * math.sin(
                    2.0 * math.pi * value
                )
            elif index == 5:
                value = 0.5 * value - 0.25
            elif index in (6, 24):
                value = 2.0 * math.pi * value
            elif index in (7, 8):
                value = math.exp(0.9 * value - 0.45)
            elif index == 9:
                value = 0.5 * value - 0.25
            elif index in (10, 11):
                value = 0.7 * value - 0.35
            row[index] = value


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
    _dragon_kernel[(triton.cdiv(sample_ids.shape[0], block),)](
        sample_ids,
        document_kind_ids,
        renderer_integer_values[0],
        output_parameters,
        documents=sample_ids.shape[0],
        sampling_seed=sampling_seed,
        dragon_kind=dragon_kind,
        text_kind=text_kind,
        block=block,
    )


_CPU = torch.library.Library("attn_demo_sparse_renderer", "IMPL", "CPU")
_CPU.impl("dragon", _cpu)
_CUDA = torch.library.Library("attn_demo_sparse_renderer", "IMPL", "CUDA")
_CUDA.impl("dragon", _cuda)


def binding(
    device: torch.device,
    sheet_count: int,
    sampling_seed: int,
) -> ImagePatternShaderBinding:
    return ImagePatternShaderBinding(
        operation=torch.ops.attn_demo_sparse_renderer.dragon,
        float_values=(),
        integer_values=(torch.tensor(
            (sheet_count,), dtype=torch.int64, device=device
        ),),
        sampling_seed=sampling_seed,
    )


__all__ = ["binding"]
