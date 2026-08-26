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
    backgrounds: torch.Tensor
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
    record_capacity: int,
    document_capacity: int,
    device: torch.device,
) -> TextLayoutWorkspace:
    """Allocate only at the scheduler boundary; layout stages allocate nothing."""

    word_capacity = (record_capacity + 1) // 2

    def records() -> torch.Tensor:
        return torch.empty(record_capacity, dtype=torch.int64, device=device)

    def words() -> torch.Tensor:
        return torch.empty(word_capacity, dtype=torch.int64, device=device)

    def documents() -> torch.Tensor:
        return torch.empty(document_capacity, dtype=torch.int64, device=device)

    return TextLayoutWorkspace(
        records(), records(), records(), records(),
        words(), words(), words(), words(), words(),
        *(documents() for _ in range(28)),
    )


def text_layout_workspace_operands(
    workspace: TextLayoutWorkspace,
) -> list[torch.Tensor]:
    return list(workspace)


def text_layout_workspace_from_operands(
    operands: list[torch.Tensor],
) -> TextLayoutWorkspace:
    match operands:
        case [*values] if len(values) == len(TextLayoutWorkspace._fields):
            return TextLayoutWorkspace(*values)
        case _:
            raise ValueError("text layout workspace operand arity mismatch")


__all__ = [
    "TextLayoutWorkspace",
    "allocate_text_layout_workspace",
    "text_layout_workspace_from_operands",
    "text_layout_workspace_operands",
]
