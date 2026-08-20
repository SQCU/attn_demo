"""Exact critical-field supervision targets for span-frame packets.

Publishes, per span-frame, the operands the continuous epsilon/ZTC field
objective consumes: the exact critical value tau per retained cell
(aligned with the frame's coarsest-first support serialization) and
binary successor labels over each retained parent's child slots (arity 4
for spatial trees, 2 for audio), bounded by arity times retained rows
per the negative-supervision rule.

Exactness on truncated supports: a retained cell is retained because its
maximum-magnitude descendant exceeds the threshold, and that descendant
cell's own critical value then also exceeds the threshold, so it is
retained too.  Maxima computed over retained rows therefore equal the
true descendant maxima for every supervised cell; dropped subtrees
contribute only sub-threshold magnitudes that cannot be the maximum of a
retained cell.  At epsilon zero the published field is exact everywhere.
"""

import importlib.util as _ilu
import math
import sys as _sys
from pathlib import Path as _Path
from typing import NamedTuple

import torch


def _shared(name):
    if name in _sys.modules:
        return _sys.modules[name]
    spec = _ilu.spec_from_file_location(
        name,
        _Path(__file__).resolve().parent / (name + ".py"),
    )
    module = _ilu.module_from_spec(spec)
    _sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


span_frame_types = _shared("span_frame_types")

# FORCED: child arities of the two parse tree families.
SPATIAL_ARITY = 4
AUDIO_ARITY = 2


class FieldTargets(NamedTuple):
    """Field supervision for one span-frame, aligned to its support.

    ``log_tau`` holds log(max retained-descendant magnitude / rms) per
    retained cell, coarsest scale first, matching the frame's support
    order.  ``successor_labels`` holds one arity-wide binary row per
    retained cell whose child scale exists in the document; cells of the
    finest analyzed scale contribute no successor rows (their children
    were not analyzed).  ``successor_parent_indices`` maps each label
    row to its cell's position in the support serialization.
    """

    log_tau: torch.Tensor
    successor_labels: torch.Tensor
    successor_parent_indices: torch.Tensor
    arity: int


def _magnitude_grids_spatial(frame) -> list[torch.Tensor]:
    header = frame.header
    extent_0 = int(header[span_frame_types.HEADER_EXTENT_0].item())
    extent_1 = int(header[span_frame_types.HEADER_EXTENT_1].item())
    depth = int(header[span_frame_types.HEADER_DEPTH].item())
    details = span_frame_types.details_from_sparse_rows(
        frame.support,
        frame.rows,
        extent_0 >> 1,
        extent_1 >> 1,
        depth,
    )
    return [
        torch.maximum(torch.maximum(lh.abs(), hl.abs()), hh.abs())
        for lh, hl, hh in details
    ]


def _magnitude_grids_audio(frame) -> list[torch.Tensor]:
    span_samples = int(
        frame.header[span_frame_types.HEADER_EXTENT_0].item()
    )
    depth = int(frame.header[span_frame_types.HEADER_DEPTH].item())
    grids: list[torch.Tensor] = []
    cursor = 0
    for scale_index, ordinals in enumerate(frame.support):
        cells = span_samples >> (depth - scale_index)
        flat = torch.zeros(cells, dtype=torch.float64)
        block = frame.rows[cursor : cursor + ordinals.shape[0], 0]
        cursor += ordinals.shape[0]
        flat[ordinals] = block.abs()
        grids.append(flat)
    return list(reversed(grids))


def field_targets(frame) -> FieldTargets:
    """Publish exact field supervision for one span-frame."""

    modality = int(
        frame.header[span_frame_types.HEADER_MODALITY].item()
    )
    audio = modality == span_frame_types.MODALITY_AUDIO
    arity = AUDIO_ARITY if audio else SPATIAL_ARITY
    magnitudes = (
        _magnitude_grids_audio(frame)
        if audio
        else _magnitude_grids_spatial(frame)
    )
    running = None
    maxima: list[torch.Tensor] = []
    for magnitude in magnitudes:
        if running is not None:
            if audio:
                pooled = running.view(-1, 2).amax(dim=1)
            else:
                height = running.shape[0] // 2
                width = running.shape[1] // 2
                pooled = running.view(height, 2, width, 2).amax(dim=(1, 3))
            magnitude = torch.maximum(magnitude, pooled)
        running = magnitude
        maxima.append(magnitude)
    maxima = list(reversed(maxima))  # coarsest first, matching support.

    energy = float((frame.approximation * frame.approximation).sum().item())
    count = frame.approximation.numel()
    energy += float((frame.rows * frame.rows).sum().item())
    count += frame.rows.numel()
    rms = math.sqrt(energy / count) if count else 1.0

    tau_blocks: list[torch.Tensor] = []
    label_blocks: list[torch.Tensor] = []
    parent_blocks: list[torch.Tensor] = []
    base = 0
    for scale_index, ordinals in enumerate(frame.support):
        flat = maxima[scale_index].reshape(-1)
        tau_blocks.append(torch.log(flat[ordinals] / rms))
        if scale_index + 1 < len(frame.support):
            child_flat = torch.zeros(
                maxima[scale_index + 1].numel(),
                dtype=torch.bool,
            )
            child_flat[frame.support[scale_index + 1]] = True
            if audio:
                children = torch.stack(
                    (ordinals * 2, ordinals * 2 + 1),
                    dim=-1,
                )
            else:
                width = maxima[scale_index].shape[1]
                child_width = width * 2
                parent_y = torch.div(ordinals, width, rounding_mode="floor")
                parent_x = ordinals.remainder(width)
                base_child = parent_y * 2 * child_width + parent_x * 2
                children = torch.stack(
                    (
                        base_child,
                        base_child + 1,
                        base_child + child_width,
                        base_child + child_width + 1,
                    ),
                    dim=-1,
                )
            label_blocks.append(child_flat[children].to(torch.int8))
            parent_blocks.append(
                base + torch.arange(ordinals.shape[0], dtype=torch.int64)
            )
        base += ordinals.shape[0]
    empty_labels = torch.empty(0, arity, dtype=torch.int8)
    empty_parents = torch.empty(0, dtype=torch.int64)
    return FieldTargets(
        log_tau=(
            torch.cat(tau_blocks)
            if tau_blocks
            else torch.empty(0, dtype=torch.float64)
        ),
        successor_labels=(
            torch.cat(label_blocks) if label_blocks else empty_labels
        ),
        successor_parent_indices=(
            torch.cat(parent_blocks) if parent_blocks else empty_parents
        ),
        arity=arity,
    )
