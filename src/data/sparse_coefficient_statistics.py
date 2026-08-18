"""Energy and nonzero statistics for counted sparse coefficient rows."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _zero_selected_coefficient_statistics_kernel(
    document_energy,
    scale_squared_sums,
    scale_nonzero_counts,
    statistic_count,
    document_count,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(document_energy + index, 0.0, mask=index < document_count)
    tl.store(scale_squared_sums + index, 0.0, mask=index < statistic_count)
    tl.store(scale_nonzero_counts + index, 0, mask=index < statistic_count)


@triton.jit(
    do_not_specialize=["row_capacity", "scale_count"],
    do_not_specialize_on_alignment=["row_capacity", "scale_count"],
)
def _accumulate_selected_coefficient_statistics_kernel(
    document_ids,
    scale_ids,
    values,
    source_positions,
    source_present,
    valid_counts,
    logical_row_count,
    document_energy,
    scale_squared_sums,
    scale_nonzero_counts,
    row_capacity,
    scale_count,
    ROW_WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = (row < row_capacity) & (row < tl.load(logical_row_count))
    document = tl.load(document_ids + row, mask=live, other=0)
    scale = tl.load(scale_ids + row, mask=live, other=0)
    source = tl.load(source_positions + row, mask=live, other=0)
    # A boolean mask operand: dynamo's TTIR parse rejects a load result
    # that is not 1-bit when it feeds ``mask=``, and ``!= 0`` is the same
    # value in eager for bool or integer presence rows.
    present = tl.load(source_present + row, mask=live, other=False) != 0
    valid = tl.load(valid_counts + row, mask=live, other=0).to(tl.int64)
    squared = tl.zeros(row.shape, tl.float32)
    nonzero = tl.zeros(row.shape, tl.int64)
    for column in range(ROW_WIDTH):
        column_live = live & (column < valid)
        value = tl.load(
            values + source * ROW_WIDTH + column,
            mask=column_live & present,
            other=0.0,
        ).to(tl.float32)
        squared += value * value
        nonzero += column_live & (value != 0.0)
    statistic = document * scale_count + scale
    tl.atomic_add(document_energy + document, squared, mask=live)
    tl.atomic_add(scale_squared_sums + statistic, squared, mask=live)
    tl.atomic_add(scale_nonzero_counts + statistic, nonzero, mask=live)


@triton.jit
def _finalize_selected_document_rms_kernel(
    coefficient_layout_geometry,
    document_energy,
    document_rms,
    document_count,
    BLOCK: tl.constexpr,
):
    document = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = document < document_count
    geometry = coefficient_layout_geometry + document * 5
    height = tl.load(geometry, mask=live, other=1)
    width = tl.load(geometry + 1, mask=live, other=1)
    channels = tl.load(geometry + 4, mask=live, other=1)
    energy = tl.load(document_energy + document, mask=live, other=0.0)
    scalar_count = tl.maximum(height * width * channels, 1).to(tl.float32)
    tl.store(document_rms + document, tl.sqrt(energy / scalar_count), mask=live)


def selected_sparse_coefficient_statistics(
    document_ids: torch.Tensor,
    scale_ids: torch.Tensor,
    values: torch.Tensor,
    source_positions: torch.Tensor,
    source_present: torch.Tensor,
    valid_counts: torch.Tensor,
    logical_row_count: torch.Tensor,
    coefficient_layout_geometry: torch.Tensor,
    document_energy: torch.Tensor,
    document_rms: torch.Tensor,
    scale_squared_sums: torch.Tensor,
    scale_nonzero_counts: torch.Tensor,
    *,
    scale_count: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Reduce one coefficient document without reference to its producer.

    Eager execution writes the caller-provided ``document_energy``,
    ``document_rms``, ``scale_squared_sums`` and ``scale_nonzero_counts``
    in place and returns ``None``.  Under ``torch.compile`` those caller
    tensors are arena slices that Inductor would clone through the arena's
    storage geometry, so the compile-visible path ignores them, allocates
    fresh outputs of exactly the counted geometry the kernels address, and
    returns ``(document_rms, scale_squared_sums, scale_nonzero_counts)``;
    the caller must rebind its readers to the returned tensors.
    """

    document_count = coefficient_layout_geometry.shape[0]
    statistic_count = document_count * scale_count
    compiling = torch.compiler.is_compiling()
    if compiling:
        # Compile-visible path: fresh accumulators (atomically accumulated
        # over live rows, so zeros) and a fresh finalized RMS row written
        # for every counted document; the zeroing launch is unnecessary.
        device = coefficient_layout_geometry.device
        document_energy = torch.zeros(
            document_count, dtype=document_energy.dtype, device=device
        )
        scale_squared_sums = torch.zeros(
            document_count,
            scale_count,
            dtype=scale_squared_sums.dtype,
            device=device,
        )
        scale_nonzero_counts = torch.zeros(
            document_count,
            scale_count,
            dtype=scale_nonzero_counts.dtype,
            device=device,
        )
        document_rms = torch.empty(
            document_count, dtype=document_rms.dtype, device=device
        )
    else:
        _zero_selected_coefficient_statistics_kernel[(
            triton.cdiv(max(statistic_count, document_count), 128),
        )](
            document_energy,
            scale_squared_sums,
            scale_nonzero_counts,
            statistic_count,
            document_count,
            BLOCK=128,
        )
    _accumulate_selected_coefficient_statistics_kernel[(
        triton.cdiv(document_ids.shape[0], 128),
    )](
        document_ids,
        scale_ids,
        values,
        source_positions,
        source_present,
        valid_counts,
        logical_row_count,
        document_energy,
        scale_squared_sums,
        scale_nonzero_counts,
        document_ids.shape[0],
        scale_count,
        ROW_WIDTH=values.shape[1],
        BLOCK=128,
    )
    _finalize_selected_document_rms_kernel[(
        triton.cdiv(document_count, 128),
    )](
        coefficient_layout_geometry,
        document_energy,
        document_rms,
        document_count,
        BLOCK=128,
    )
    if compiling:
        return document_rms, scale_squared_sums, scale_nonzero_counts
    return None


__all__ = ["selected_sparse_coefficient_statistics"]
