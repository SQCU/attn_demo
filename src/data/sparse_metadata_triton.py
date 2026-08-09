"""One-launch metadata rows for sparse multi-LOD normalization programs."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


_SCALE_PROGRAM_CAPACITY = 64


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
    document_row_offsets,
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
):
    document = tl.program_id(0)
    scale_count = tl.load(document_scale_counts + document).to(tl.int64)
    basis_count = tl.minimum(scale_count, BASIS_WIDTH)

    logical_start = document.to(tl.int64) * 0
    for prior in tl.static_range(0, DOCUMENTS):
        prior_count = tl.load(document_scale_counts + prior).to(tl.int64)
        prior_width = 1 + tl.minimum(prior_count, BASIS_WIDTH)
        logical_start += tl.where(prior < document, prior_width, 0)
    tl.store(row_offsets + document, logical_start)
    tl.store(
        row_offsets + DOCUMENTS,
        logical_start + 1 + basis_count,
        mask=document == DOCUMENTS - 1,
    )
    tl.store(document_row_offsets + document, document)
    tl.store(
        document_row_offsets + DOCUMENTS,
        DOCUMENTS,
        mask=document == DOCUMENTS - 1,
    )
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
    series = tl.sum(tl.where(scale_live[None, :], terms, 0.0), axis=1)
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


def prepare_sparse_normalization_metadata_tensors(
    document_scale_input_scales: torch.Tensor,
    document_scale_counts: torch.Tensor,
    *,
    document_scale_count_values: tuple[int, ...],
    descriptor_width: int,
    row_tag: int,
    fractional_bits: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Emit exact logical and physical RVQ descriptor rows in one launch."""

    document_count, scale_count = document_scale_input_scales.shape
    if scale_count <= 0 or document_count <= 0:
        raise ValueError("sparse metadata requires documents and scales")
    if len(document_scale_count_values) != document_count:
        raise ValueError("host scale counts do not match sparse metadata pack")
    maximum_basis_count = descriptor_width - 4
    basis_width = maximum_basis_count
    if scale_count > _SCALE_PROGRAM_CAPACITY:
        raise ValueError(
            "scale count exceeds fixed int64 sparse metadata program ABI"
        )
    if basis_width > _SCALE_PROGRAM_CAPACITY:
        raise ValueError(
            "metadata basis exceeds fixed sparse metadata program ABI"
        )
    logical_count = sum(
        1 + min(count, basis_width)
        for count in document_scale_count_values
    )
    device = document_scale_input_scales.device
    logical_values = torch.empty(
        logical_count, dtype=torch.int64, device=device
    )
    row_offsets = torch.empty(
        document_count + 1, dtype=torch.int64, device=device
    )
    document_row_offsets = torch.empty_like(row_offsets)
    physical_values = torch.empty(
        (document_count, descriptor_width),
        dtype=torch.int64,
        device=device,
    )
    _sparse_normalization_metadata_kernel[(document_count,)](
        document_scale_input_scales,
        document_scale_counts,
        logical_values,
        row_offsets,
        document_row_offsets,
        physical_values,
        document_scale_input_scales.stride(0),
        physical_values.stride(0),
        1 << fractional_bits,
        ROW_TAG=row_tag,
        DOCUMENTS=document_count,
        BASIS_WIDTH=basis_width,
        DESCRIPTOR_WIDTH=descriptor_width,
        SCALE_BLOCK=_SCALE_PROGRAM_CAPACITY,
        BASIS_BLOCK=_SCALE_PROGRAM_CAPACITY,
    )
    return (
        logical_values,
        row_offsets,
        document_row_offsets,
        physical_values,
    )


__all__ = ["prepare_sparse_normalization_metadata_tensors"]
