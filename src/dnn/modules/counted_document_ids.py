"""Capacity-safe per-row document ids for counted arenas.

``torch.repeat_interleave(arange(D), counts, output_size=rows)`` requires
``rows == counts.sum()`` — it equates a *capacity* with a *logical count*,
which is data-structure-implicitly-as-control-flow.  The counted form maps
every capacity row through the device-side offsets: rows inside a document
get its id, rows past the last offset (the dead tail of a capacity arena)
are clamped onto the final document, whose value is never read because
every consumer masks by the counted prefix.
"""

from __future__ import annotations

import torch


def counted_document_ids(
    document_offsets: torch.Tensor,
    rows_capacity: int,
) -> torch.Tensor:
    """Document id for each of ``rows_capacity`` rows, tail clamped."""

    boundaries = document_offsets[1:].to(torch.int64).contiguous()
    rows = torch.arange(
        rows_capacity, dtype=torch.int64, device=document_offsets.device
    )
    ids = torch.searchsorted(boundaries, rows, right=True)
    return ids.clamp_(max=max(int(boundaries.shape[0]) - 1, 0))


__all__ = ["counted_document_ids"]
