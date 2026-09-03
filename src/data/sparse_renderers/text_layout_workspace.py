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


def _text_layout_field_capacities(
    record_capacity: int,
    word_capacity: int,
    document_capacity: int,
) -> tuple[int, ...]:
    return (
        (record_capacity,) * 4
        + (word_capacity,) * 5
        + (document_capacity,) * 27
    )


class TextLayoutArena:
    """Reusable scheduler-owned storage for every text-layout stage."""

    def __init__(self) -> None:
        self.record_capacity = 0
        self.word_capacity = 0
        self.document_capacity = 0
        self.storage: TextLayoutWorkspace | None = None

    def prepare(
        self,
        record_offsets: torch.Tensor,
        device: torch.device,
    ) -> TextLayoutWorkspace:
        """Return exact views while retaining the physical allocation."""

        record_counts = record_offsets.diff().to(device="cpu")
        record_capacity = int(record_counts.sum())
        word_capacity = int(torch.div(
            record_counts + 1,
            2,
            rounding_mode="floor",
        ).sum())
        document_capacity = record_counts.shape[0]
        if (
            self.storage is None
            or record_capacity > self.record_capacity
            or word_capacity > self.word_capacity
            or document_capacity > self.document_capacity
        ):
            self.record_capacity = max(record_capacity, self.record_capacity * 2, 1)
            self.word_capacity = max(word_capacity, self.word_capacity * 2, 1)
            self.document_capacity = max(
                document_capacity,
                self.document_capacity * 2,
                1,
            )
            self.storage = TextLayoutWorkspace._make(
                torch.empty(
                    capacity,
                    dtype=torch.int64,
                    device=device,
                )
                for capacity in _text_layout_field_capacities(
                    self.record_capacity,
                    self.word_capacity,
                    self.document_capacity,
                )
            )
        return TextLayoutWorkspace._make(
            field[:capacity]
            for field, capacity in zip(
                self.storage,
                _text_layout_field_capacities(
                    record_capacity,
                    word_capacity,
                    document_capacity,
                ),
            )
        )


__all__ = [
    "TextLayoutArena",
    "TextLayoutWorkspace",
]
