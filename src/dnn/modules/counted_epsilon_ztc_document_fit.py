"""Per-document epsilon-ZTC field distortion telemetry."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

@triton.jit
def _document_fit_kernel(
    source_locations,
    source_precisions,
    reconstructed_locations,
    reconstructed_precisions,
    document_offsets,
    logical_row_count,
    output,
    DOCUMENTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    document = tl.program_id(0)
    lanes = tl.arange(0, BLOCK)
    terminal = tl.load(logical_row_count).to(tl.int64)
    start = tl.minimum(tl.load(document_offsets + document), terminal)
    stop = tl.minimum(tl.load(document_offsets + document + 1), terminal)
    source_total = 0.0
    error_total = 0.0
    for row_start in tl.range(start, stop, BLOCK):
        rows = row_start + lanes
        live = rows < stop
        for coordinate in tl.static_range(8):
            field_coordinate = coordinate % 4
            if coordinate < 4:
                source_pointer = source_locations + rows * 4 + field_coordinate
                reconstructed_pointer = (
                    reconstructed_locations + rows * 4 + field_coordinate
                )
            else:
                source_pointer = source_precisions + rows * 4 + field_coordinate
                reconstructed_pointer = (
                    reconstructed_precisions + rows * 4 + field_coordinate
                )
            source_value = tl.load(source_pointer, mask=live, other=0.0).to(
                tl.float32
            )
            reconstructed_value = tl.load(
                reconstructed_pointer, mask=live, other=0.0
            ).to(tl.float32)
            source_total += tl.sum(
                tl.where(live, source_value * source_value, 0.0)
            )
            difference = reconstructed_value - source_value
            error_total += tl.sum(tl.where(live, difference * difference, 0.0))
    elements = tl.maximum((stop - start) * 8, 1).to(tl.float32)
    scale = tl.maximum(source_total / elements, 1.0)
    tl.store(output + document, 1.25 * error_total / elements / scale)



def counted_epsilon_ztc_document_field_fit(
    source_locations: torch.Tensor,
    source_precisions: torch.Tensor,
    reconstructed_locations: torch.Tensor,
    reconstructed_precisions: torch.Tensor,
    document_offsets: torch.Tensor,
    logical_row_count: torch.Tensor,
    output: torch.Tensor,
) -> torch.Tensor:
    """Publish one RVQ field distortion per sparse document for telemetry."""

    documents = document_offsets.shape[0] - 1
    _document_fit_kernel[(documents,)](
        source_locations,
        source_precisions,
        reconstructed_locations,
        reconstructed_precisions,
        document_offsets,
        logical_row_count,
        output,
        DOCUMENTS=documents,
        BLOCK=128,
    )
    return output[:documents]

__all__ = ["counted_epsilon_ztc_document_field_fit"]
