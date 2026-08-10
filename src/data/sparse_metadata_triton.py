"""Workspace-backed metadata programs and differentiable scale decoding."""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


_METADATA_MAX_PROGRAMS = 128


@dataclass(slots=True)
class SparseNormalizationMetadataWorkspace:
    document_capacity: int
    descriptor_width: int
    logical_values: torch.Tensor
    row_offsets: torch.Tensor
    document_row_offsets: torch.Tensor
    physical_values: torch.Tensor


@dataclass(slots=True)
class SparseScaleDecodeWorkspace:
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
    logical_width = descriptor_width - 3
    return SparseNormalizationMetadataWorkspace(
        document_capacity=document_capacity,
        descriptor_width=descriptor_width,
        logical_values=torch.empty(
            document_capacity * logical_width,
            dtype=torch.int64,
            device=device,
        ),
        row_offsets=torch.empty(
            document_capacity + 1, dtype=torch.int64, device=device
        ),
        document_row_offsets=torch.empty(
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


@triton.jit
def _sparse_normalization_metadata_offsets_kernel(
    document_scale_counts,
    row_offsets,
    document_row_offsets,
    DOCUMENTS: tl.constexpr,
    BASIS_WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    document = tl.arange(0, BLOCK)
    live = document < DOCUMENTS
    scale_count = tl.load(
        document_scale_counts + document,
        mask=live,
        other=0,
    ).to(tl.int64)
    width = 1 + tl.minimum(scale_count, BASIS_WIDTH)
    prefix = tl.cumsum(width, axis=0) - width
    total = tl.sum(tl.where(live, width, 0), axis=0)
    tl.store(row_offsets + document, prefix, mask=live)
    tl.store(row_offsets + DOCUMENTS, total, mask=document == 0)
    tl.store(document_row_offsets + document, document, mask=live)
    tl.store(
        document_row_offsets + DOCUMENTS,
        DOCUMENTS,
        mask=document == 0,
    )


@triton.jit(
    do_not_specialize=[
        "input_scale_stride",
        "physical_stride",
        "quantization",
    ],
    do_not_specialize_on_alignment=[
        "input_scale_stride",
        "physical_stride",
        "quantization",
    ],
)
def _sparse_normalization_metadata_kernel(
    input_scales,
    document_scale_counts,
    logical_values,
    row_offsets,
    physical_values,
    input_scale_stride,
    physical_stride,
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
        scale_count = tl.load(document_scale_counts + document).to(tl.int64)
        basis_count = tl.minimum(scale_count, BASIS_WIDTH)

        logical_start = tl.load(row_offsets + document)
        tl.store(logical_values + logical_start, ROW_TAG)

        descriptor_slots = tl.arange(0, DESCRIPTOR_WIDTH)
        physical_base = document * physical_stride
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
            + document * input_scale_stride
            + scales[None, :],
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
            logical_values + logical_start + 1 + basis,
            quantized,
            mask=basis_live,
        )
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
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
    logical_count = document_count * (1 + basis_width)
    logical_values = workspace.logical_values[:logical_count]
    row_offsets = workspace.row_offsets[: document_count + 1]
    document_row_offsets = workspace.document_row_offsets[
        : document_count + 1
    ]
    physical_values = workspace.physical_values[:document_count]
    _sparse_normalization_metadata_offsets_kernel[(1,)](
        document_scale_counts,
        row_offsets,
        document_row_offsets,
        DOCUMENTS=document_count,
        BASIS_WIDTH=basis_width,
        BLOCK=triton.next_power_of_2(document_count),
    )
    row_programs = max(1, min(_METADATA_MAX_PROGRAMS, document_count))
    _sparse_normalization_metadata_kernel[(row_programs,)](
        document_scale_input_scales,
        document_scale_counts,
        logical_values,
        row_offsets,
        physical_values,
        document_scale_input_scales.stride(0),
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
    return (
        logical_values,
        row_offsets,
        document_row_offsets,
        physical_values,
    )


@triton.jit
def _decode_scale_program_kernel(
    descriptors,
    document_scale_counts,
    output,
    QUANTIZATION: tl.constexpr,
    DOCUMENTS: tl.constexpr,
    SCALES: tl.constexpr,
    DESCRIPTOR_WIDTH: tl.constexpr,
    ROW_PROGRAMS: tl.constexpr,
    BASIS_BLOCK: tl.constexpr,
):
    index = tl.program_id(0)
    basis = tl.arange(0, BASIS_BLOCK)
    total = DOCUMENTS * SCALES
    while index < total:
        document = index // SCALES
        scale = index % SCALES
        scale_count = tl.load(document_scale_counts + document).to(tl.int64)
        basis_count = tl.minimum(scale_count, DESCRIPTOR_WIDTH - 4)
        live_basis = basis < basis_count
        coefficient = tl.load(
            descriptors + document * DESCRIPTOR_WIDTH + 4 + basis,
            mask=live_basis,
            other=0.0,
        ).to(tl.float32) / QUANTIZATION
        angle = (
            3.141592653589793
            * (scale.to(tl.float32) + 0.5)
            * basis.to(tl.float32)
            / scale_count.to(tl.float32)
        )
        reconstructed = tl.sum(
            tl.where(live_basis, coefficient * tl.cos(angle), 0.0),
            axis=0,
        )
        reconstructed = tl.where(scale < scale_count, reconstructed, 0.0)
        tl.store(output + index, tl.exp2(reconstructed))
        index += ROW_PROGRAMS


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
    OUTPUT_GRADIENT_DOCUMENT_STRIDE: tl.constexpr,
    OUTPUT_GRADIENT_SCALE_STRIDE: tl.constexpr,
    ROW_PROGRAMS: tl.constexpr,
    SCALE_BLOCK: tl.constexpr,
):
    index = tl.program_id(0)
    scales = tl.arange(0, SCALE_BLOCK)
    total = DOCUMENTS * DESCRIPTOR_WIDTH
    while index < total:
        document = index // DESCRIPTOR_WIDTH
        descriptor = index % DESCRIPTOR_WIDTH
        basis = descriptor - 4
        scale_count = tl.load(document_scale_counts + document).to(tl.int64)
        live_scale = scales < tl.minimum(scale_count, SCALES)
        active = (basis >= 0) & (basis < tl.minimum(
            scale_count, DESCRIPTOR_WIDTH - 4
        ))
        value = tl.load(
            output + document * SCALES + scales,
            mask=active & live_scale,
            other=0.0,
        )
        gradient = tl.load(
            output_gradient
            + document * OUTPUT_GRADIENT_DOCUMENT_STRIDE
            + scales * OUTPUT_GRADIENT_SCALE_STRIDE,
            mask=active & live_scale,
            other=0.0,
        ).to(tl.float32)
        angle = (
            3.141592653589793
            * (scales.to(tl.float32) + 0.5)
            * basis.to(tl.float32)
            / scale_count.to(tl.float32)
        )
        result = tl.sum(
            tl.where(
                active & live_scale,
                gradient * value * 0.6931471805599453 * tl.cos(angle),
                0.0,
            ),
            axis=0,
        ) / QUANTIZATION
        tl.store(descriptor_gradient + index, result)
        index += ROW_PROGRAMS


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
        output = workspace.output[:documents, :scale_count]
        scales = scale_count
        programs = max(
            1, min(_METADATA_MAX_PROGRAMS, documents * scales)
        )
        _decode_scale_program_kernel[(programs,)](
            descriptors,
            document_scale_counts,
            output,
            QUANTIZATION=float(1 << fractional_bits),
            DOCUMENTS=documents,
            SCALES=scales,
            DESCRIPTOR_WIDTH=descriptors.shape[1],
            ROW_PROGRAMS=programs,
            BASIS_BLOCK=triton.next_power_of_2(descriptors.shape[1] - 4),
        )
        ctx.save_for_backward(document_scale_counts, output)
        ctx.documents = documents
        ctx.descriptor_width = descriptors.shape[1]
        ctx.fractional_bits = fractional_bits
        ctx.descriptor_gradient = workspace.descriptor_gradient
        return output

    @staticmethod
    def backward(ctx, output_gradient):
        document_scale_counts, output = ctx.saved_tensors
        documents = ctx.documents
        descriptor_width = ctx.descriptor_width
        gradient = ctx.descriptor_gradient[:documents]
        programs = max(
            1,
            min(_METADATA_MAX_PROGRAMS, documents * descriptor_width),
        )
        _decode_scale_program_backward_kernel[(programs,)](
            output,
            output_gradient,
            document_scale_counts,
            gradient,
            QUANTIZATION=float(1 << ctx.fractional_bits),
            DOCUMENTS=documents,
            SCALES=output.shape[1],
            DESCRIPTOR_WIDTH=descriptor_width,
            OUTPUT_GRADIENT_DOCUMENT_STRIDE=output_gradient.stride(0),
            OUTPUT_GRADIENT_SCALE_STRIDE=output_gradient.stride(1),
            ROW_PROGRAMS=programs,
            SCALE_BLOCK=triton.next_power_of_2(output.shape[1]),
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
