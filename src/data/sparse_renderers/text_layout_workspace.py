"""Scheduler-owned tensor operands for segmented text layout."""

from typing import NamedTuple

import torch


class TextLayoutWorkspace(NamedTuple):
    """Named mutable buffers passed directly to the stages that use them."""

    character_advance_prefix_q6: torch.Tensor
    character_pixel_prefix: torch.Tensor
    character_word_prefix: torch.Tensor
    character_glyph_prefix: torch.Tensor
    word_starts: torch.Tensor
    word_stops: torch.Tensor
    word_widths: torch.Tensor
    word_lines: torch.Tensor
    line_starts: torch.Tensor
    active: torch.Tensor
    styles: torch.Tensor
    line_heights: torch.Tensor
    space_widths: torch.Tensor
    target_widths: torch.Tensor
    coordinate_bases: torch.Tensor
    content_policies: torch.Tensor
    div_widths: torch.Tensor
    div_heights: torch.Tensor
    margins: torch.Tensor
    origin_policies: torch.Tensor
    div_policies: torch.Tensor
    foregrounds: torch.Tensor
    shift_x_q16: torch.Tensor
    shift_y_q16: torch.Tensor
    heights: torch.Tensor
    widths: torch.Tensor
    record_starts: torch.Tensor
    record_stops: torch.Tensor
    maximum_line_widths: torch.Tensor
    line_counts: torch.Tensor
    consumed_terminals: torch.Tensor
    glyph_scales_q16: torch.Tensor
    text_x_q16: torch.Tensor
    text_y_q16: torch.Tensor
    document_word_starts: torch.Tensor
    document_word_stops: torch.Tensor


def allocate_text_layout_workspace(
    record_offsets: torch.Tensor,
    device: torch.device,
) -> TextLayoutWorkspace:
    """Allocate only at the scheduler boundary; layout stages allocate nothing."""

    record_counts = record_offsets.diff().to(device="cpu")
    record_capacity = int(record_counts.sum())
    document_capacity = record_counts.shape[0]
    word_capacity = int(torch.div(
        record_counts + 1,
        2,
        rounding_mode="floor",
    ).sum())

    return TextLayoutWorkspace(
        *(
            torch.empty(record_capacity, dtype=torch.int64, device=device)
            for _ in range(4)
        ),
        *(
            torch.empty(word_capacity, dtype=torch.int64, device=device)
            for _ in range(5)
        ),
        *(
            torch.empty(document_capacity, dtype=torch.int64, device=device)
            for _ in range(27)
        ),
    )


__all__ = [
    "TextLayoutWorkspace",
    "allocate_text_layout_workspace",
]
