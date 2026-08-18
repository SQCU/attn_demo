"""Workspace-backed metadata programs and differentiable scale decoding."""

from typing import NamedTuple

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


_METADATA_MAX_PROGRAMS = 128


class SparseNormalizationMetadataWorkspace(NamedTuple):
    document_capacity: int
    descriptor_width: int
    document_row_offsets: torch.Tensor
    physical_values: torch.Tensor


class SparseScaleDecodeWorkspace(NamedTuple):
    document_capacity: int
    scale_capacity: int
    descriptor_width: int
    output: torch.Tensor
    descriptor_gradient: torch.Tensor


def allocate_sparse_normalization_metadata_workspace(
    reference: torch.Tensor,
    *,
    document_capacity: int,
    descriptor_width: int,
) -> SparseNormalizationMetadataWorkspace:
    device = reference.device
    return SparseNormalizationMetadataWorkspace(
        document_capacity=document_capacity,
        descriptor_width=descriptor_width,
        document_row_offsets=torch.arange(
            document_capacity + 1, dtype=torch.int64, device=device
        ),
        physical_values=torch.empty(
            document_capacity,
            descriptor_width,
            dtype=torch.int64,
            device=device,
        ),
    )


def allocate_sparse_scale_decode_workspace(
    reference: torch.Tensor,
    *,
    document_capacity: int,
    scale_capacity: int,
    descriptor_width: int,
    descriptor_dtype: torch.dtype,
) -> SparseScaleDecodeWorkspace:
    device = reference.device
    return SparseScaleDecodeWorkspace(
        document_capacity=document_capacity,
        scale_capacity=scale_capacity,
        descriptor_width=descriptor_width,
        output=torch.empty(
            document_capacity,
            scale_capacity,
            dtype=torch.float32,
            device=device,
        ),
        descriptor_gradient=torch.empty(
            document_capacity,
            descriptor_width,
            dtype=descriptor_dtype,
            device=device,
        ),
    )


@triton.jit(
    do_not_specialize=[
        "input_document_stride",
        "input_scale_stride",
        "physical_document_stride",
        "quantization",
    ],
    do_not_specialize_on_alignment=[
        "input_document_stride",
        "input_scale_stride",
        "physical_document_stride",
        "quantization",
    ],
)
def _sparse_normalization_metadata_kernel(
    input_scales,
    document_scale_counts,
    physical_values,
    input_document_stride,
    input_scale_stride,
    document_scale_count_stride,
    physical_document_stride,
    quantization,
    ROW_TAG: tl.constexpr,
    DOCUMENTS: tl.constexpr,
    BASIS_WIDTH: tl.constexpr,
    DESCRIPTOR_WIDTH: tl.constexpr,
    SCALE_BLOCK: tl.constexpr,
    BASIS_BLOCK: tl.constexpr,
    ROW_PROGRAMS: tl.constexpr,
):
    document = tl.program_id(0)
    while document < DOCUMENTS:
        scale_count = tl.load(
            document_scale_counts + document * document_scale_count_stride
        ).to(tl.int64)
        basis_count = tl.minimum(scale_count, BASIS_WIDTH)

        descriptor_slots = tl.arange(0, DESCRIPTOR_WIDTH)
        physical_base = document * physical_document_stride
        tl.store(physical_values + physical_base + descriptor_slots, 0)
        tl.store(physical_values + physical_base, ROW_TAG)
        tl.store(physical_values + physical_base + 2, 1)
        tl.store(physical_values + physical_base + 3, basis_count)

        basis = tl.arange(0, BASIS_BLOCK)
        scales = tl.arange(0, SCALE_BLOCK)
        basis_live = basis < basis_count
        scale_live = scales < scale_count
        values = tl.load(
            input_scales
            + document * input_document_stride
            + scales[None, :] * input_scale_stride,
            mask=scale_live[None, :],
            other=1.0,
        ).to(tl.float32)
        angles = (
            3.141592653589793
            * (scales[None, :].to(tl.float32) + 0.5)
            * basis[:, None].to(tl.float32)
            / scale_count.to(tl.float32)
        )
        terms = tl.log2(values) * tl.cos(angles)
        series = tl.sum(
            tl.where(scale_live[None, :], terms, 0.0), axis=1
        )
        series /= scale_count.to(tl.float32)
        series *= tl.where(basis == 0, 1.0, 2.0)
        quantized = libdevice.rint(series * quantization).to(tl.int64)
        tl.store(
            physical_values + physical_base + 4 + basis,
            quantized,
            mask=basis_live,
        )
        document += ROW_PROGRAMS


def prepare_sparse_normalization_metadata_tensors(
    document_scale_input_scales: torch.Tensor,
    document_scale_counts: torch.Tensor,
    *,
    descriptor_width: int,
    row_tag: int,
    fractional_bits: int,
    workspace: SparseNormalizationMetadataWorkspace,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Emit one compact cosine-program descriptor row per document.

    Descriptor width fixes the number of retained cosine coefficients.  A tree
    deeper than that basis is represented by the corresponding truncated cosine
    approximation; it does not increase the public RVQ token count.
    """

    document_count, scale_count = document_scale_input_scales.shape
    if scale_count <= 0 or document_count <= 0:
        raise ValueError("sparse metadata requires documents and scales")
    maximum_basis_count = descriptor_width - 4
    basis_width = maximum_basis_count
    scale_block = triton.next_power_of_2(scale_count)
    basis_block = triton.next_power_of_2(max(1, basis_width))
    document_row_offsets = workspace.document_row_offsets[
        : document_count + 1
    ]
    if torch.compiler.is_compiling():
        # Compile-visible ABI: the kernel writes the first ``document_count``
        # rows of the descriptor arena in place, and Inductor materializes a
        # mutated arena slice as a compact buffer that it then clones through
        # as_strided over the arena's full storage (reading past the buffer).
        # Allocate a fresh compact tensor of exactly the geometry the kernel
        # addresses instead; it is what this function returns, so callers must
        # consume the returned ``physical_values`` rather than re-reading the
        # arena.  Every descriptor slot of every row is stored when the arena
        # width equals ``descriptor_width``; a wider arena keeps its unwritten
        # tail defined with zeros.
        arena = workspace.physical_values
        allocate = (
            torch.empty if arena.shape[1] == descriptor_width else torch.zeros
        )
        physical_values = allocate(
            document_count,
            arena.shape[1],
            dtype=arena.dtype,
            device=arena.device,
        )
    else:
        physical_values = workspace.physical_values[:document_count]
    row_programs = max(1, min(_METADATA_MAX_PROGRAMS, document_count))
    _sparse_normalization_metadata_kernel[(row_programs,)](
        document_scale_input_scales,
        document_scale_counts,
        physical_values,
        document_scale_input_scales.stride(0),
        document_scale_input_scales.stride(1),
        document_scale_counts.stride(0),
        physical_values.stride(0),
        1 << fractional_bits,
        ROW_TAG=row_tag,
        DOCUMENTS=document_count,
        BASIS_WIDTH=basis_width,
        DESCRIPTOR_WIDTH=descriptor_width,
        SCALE_BLOCK=scale_block,
        BASIS_BLOCK=basis_block,
        ROW_PROGRAMS=row_programs,
    )
    return physical_values, document_row_offsets


@triton.jit
def _decode_scale_program_kernel(
    descriptors,
    document_scale_counts,
    output,
    DESCRIPTOR_DOCUMENT_STRIDE: tl.constexpr,
    DESCRIPTOR_COMPONENT_STRIDE: tl.constexpr,
    DOCUMENT_SCALE_COUNT_STRIDE: tl.constexpr,
    OUTPUT_DOCUMENT_STRIDE: tl.constexpr,
    QUANTIZATION: tl.constexpr,
    DOCUMENTS: tl.constexpr,
    SCALES: tl.constexpr,
    DESCRIPTOR_WIDTH: tl.constexpr,
    SCALE_BLOCK: tl.constexpr,
    BASIS_BLOCK: tl.constexpr,
):
    document = tl.program_id(0)
    scale = tl.arange(0, SCALE_BLOCK)
    basis = tl.arange(0, BASIS_BLOCK)
    scale_count = tl.load(
        document_scale_counts + document * DOCUMENT_SCALE_COUNT_STRIDE
    ).to(tl.int64)
    basis_count = tl.minimum(scale_count, DESCRIPTOR_WIDTH - 4)
    live_basis = basis < basis_count
    coefficient = tl.load(
        descriptors
        + document * DESCRIPTOR_DOCUMENT_STRIDE
        + (4 + basis) * DESCRIPTOR_COMPONENT_STRIDE,
        mask=live_basis,
        other=0.0,
    ).to(tl.float32) / QUANTIZATION
    angle = (
        3.141592653589793
        * (scale[None, :].to(tl.float32) + 0.5)
        * basis[:, None].to(tl.float32)
        / scale_count.to(tl.float32)
    )
    reconstructed = tl.sum(
        tl.where(
            live_basis[:, None],
            coefficient[:, None] * tl.cos(angle),
            0.0,
        ),
        axis=0,
    )
    live_scale = scale < tl.minimum(scale_count, SCALES)
    output_values = tl.exp2(reconstructed)
    tl.store(
        output + document * OUTPUT_DOCUMENT_STRIDE + scale,
        output_values,
        mask=live_scale,
    )


@triton.jit
def _decode_scale_program_backward_kernel(
    output,
    output_gradient,
    document_scale_counts,
    descriptor_gradient,
    QUANTIZATION: tl.constexpr,
    DOCUMENTS: tl.constexpr,
    SCALES: tl.constexpr,
    DESCRIPTOR_WIDTH: tl.constexpr,
    DOCUMENT_SCALE_COUNT_STRIDE: tl.constexpr,
    OUTPUT_DOCUMENT_STRIDE: tl.constexpr,
    OUTPUT_GRADIENT_DOCUMENT_STRIDE: tl.constexpr,
    OUTPUT_GRADIENT_SCALE_STRIDE: tl.constexpr,
    SCALE_BLOCK: tl.constexpr,
    DESCRIPTOR_BLOCK: tl.constexpr,
):
    document = tl.program_id(0)
    scales = tl.arange(0, SCALE_BLOCK)
    descriptor = tl.arange(0, DESCRIPTOR_BLOCK)
    basis = descriptor - 4
    scale_count = tl.load(
        document_scale_counts + document * DOCUMENT_SCALE_COUNT_STRIDE
    ).to(tl.int64)
    live_scale = scales < tl.minimum(scale_count, SCALES)
    active = (descriptor < DESCRIPTOR_WIDTH) & (basis >= 0) & (
        basis < tl.minimum(scale_count, DESCRIPTOR_WIDTH - 4)
    )
    value = tl.load(
        output + document * OUTPUT_DOCUMENT_STRIDE + scales,
        mask=live_scale,
        other=0.0,
    )
    gradient = tl.load(
        output_gradient
        + document * OUTPUT_GRADIENT_DOCUMENT_STRIDE
        + scales * OUTPUT_GRADIENT_SCALE_STRIDE,
        mask=live_scale,
        other=0.0,
    ).to(tl.float32)
    angle = (
        3.141592653589793
        * (scales[None, :].to(tl.float32) + 0.5)
        * basis[:, None].to(tl.float32)
        / scale_count.to(tl.float32)
    )
    result = tl.sum(
        tl.where(
            active[:, None] & live_scale[None, :],
            gradient[None, :] * value[None, :] * 0.6931471805599453 * tl.cos(angle),
            0.0,
        ),
        axis=1,
    ) / QUANTIZATION
    tl.store(
        descriptor_gradient + document * DESCRIPTOR_WIDTH + descriptor,
        result,
        mask=descriptor < DESCRIPTOR_WIDTH,
    )


class _SparseScaleProgramDecode(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        descriptors,
        document_scale_counts,
        workspace,
        scale_count,
        fractional_bits,
    ):
        documents = descriptors.shape[0]
        compiling = torch.compiler.is_compiling()
        if compiling:
            # Compile-visible ABI: the decode writes only the live scales of
            # each document, so a fresh zero tensor of the addressed geometry
            # replaces the arena slice (Inductor materializes a mutated arena
            # slice and clones it through as_strided over the arena's full
            # storage, reading past the compact buffer).  The fresh tensor is
            # what is returned and saved for backward; only the arena
            # gradient's dtype/device is recorded so the backward can allocate
            # its own fresh buffer without holding the workspace on ctx.
            output = torch.zeros(
                documents,
                scale_count,
                dtype=workspace.output.dtype,
                device=workspace.output.device,
            )
            ctx.descriptor_gradient_dtype = workspace.descriptor_gradient.dtype
            ctx.descriptor_gradient_device = (
                workspace.descriptor_gradient.device
            )
        else:
            output = workspace.output[:documents, :scale_count]
        scales = scale_count
        _decode_scale_program_kernel[(documents,)](
            descriptors,
            document_scale_counts,
            output,
            DESCRIPTOR_DOCUMENT_STRIDE=descriptors.stride(0),
            DESCRIPTOR_COMPONENT_STRIDE=descriptors.stride(1),
            DOCUMENT_SCALE_COUNT_STRIDE=document_scale_counts.stride(0),
            OUTPUT_DOCUMENT_STRIDE=output.stride(0),
            QUANTIZATION=float(1 << fractional_bits),
            DOCUMENTS=documents,
            SCALES=scales,
            DESCRIPTOR_WIDTH=descriptors.shape[1],
            SCALE_BLOCK=triton.next_power_of_2(scales),
            BASIS_BLOCK=triton.next_power_of_2(descriptors.shape[1] - 4),
        )
        ctx.save_for_backward(document_scale_counts, output)
        ctx.documents = documents
        ctx.descriptor_width = descriptors.shape[1]
        ctx.fractional_bits = fractional_bits
        ctx.descriptor_gradient = (
            None if compiling else workspace.descriptor_gradient
        )
        return output

    @staticmethod
    def backward(ctx, output_gradient):
        document_scale_counts, output = ctx.saved_tensors
        documents = ctx.documents
        descriptor_width = ctx.descriptor_width
        if torch.compiler.is_compiling():
            # Compile-visible ABI: the backward kernel stores every descriptor
            # slot of every document row, so a fresh buffer of exactly that
            # geometry replaces the arena slice (no arena tensor is held on
            # ctx under compile).
            gradient = torch.empty(
                documents,
                descriptor_width,
                dtype=ctx.descriptor_gradient_dtype,
                device=ctx.descriptor_gradient_device,
            )
        else:
            gradient = ctx.descriptor_gradient[:documents]
        _decode_scale_program_backward_kernel[(documents,)](
            output,
            output_gradient,
            document_scale_counts,
            gradient,
            QUANTIZATION=float(1 << ctx.fractional_bits),
            DOCUMENTS=documents,
            SCALES=output.shape[1],
            DESCRIPTOR_WIDTH=descriptor_width,
            DOCUMENT_SCALE_COUNT_STRIDE=document_scale_counts.stride(0),
            OUTPUT_DOCUMENT_STRIDE=output.stride(0),
            OUTPUT_GRADIENT_DOCUMENT_STRIDE=output_gradient.stride(0),
            OUTPUT_GRADIENT_SCALE_STRIDE=output_gradient.stride(1),
            SCALE_BLOCK=triton.next_power_of_2(output.shape[1]),
            DESCRIPTOR_BLOCK=triton.next_power_of_2(descriptor_width),
        )
        return gradient, None, None, None, None


def decode_sparse_scale_program(
    descriptors: torch.Tensor,
    document_scale_counts: torch.Tensor,
    *,
    scale_count: int,
    fractional_bits: int,
    workspace: SparseScaleDecodeWorkspace,
) -> torch.Tensor:
    return _SparseScaleProgramDecode.apply(
        descriptors,
        document_scale_counts,
        workspace,
        scale_count,
        fractional_bits,
    )


__all__ = [
    "SparseNormalizationMetadataWorkspace",
    "SparseScaleDecodeWorkspace",
    "allocate_sparse_normalization_metadata_workspace",
    "allocate_sparse_scale_decode_workspace",
    "decode_sparse_scale_program",
    "prepare_sparse_normalization_metadata_tensors",
]
