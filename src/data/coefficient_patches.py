"""One reversible Morton-row to neural-patch relation for every source."""

from typing import NamedTuple

import torch

from .source_sampling import exclusive_prefix_offsets, packed_owner_ids


class PackedCoefficientPatches(NamedTuple):
    """Patch membership in source order; slots survive sparse row selection.

    A patch contains up to K complete-order coefficient locations, with all
    their value lanes. Documents, roots and refinement stages never share a patch.
    Missing locations leave vacant slots; selection never renumbers them.
    """

    row_patch_positions: torch.Tensor
    row_slots: torch.Tensor
    row_offsets: torch.Tensor
    document_ids: torch.Tensor
    document_offsets: torch.Tensor
    projection_family_ids: torch.Tensor
    coefficients_per_patch: int


def prepare_coefficient_patches(
    document_ids: torch.Tensor,
    document_offsets: torch.Tensor,
    complete_row_positions: torch.Tensor,
    projection_family_ids: torch.Tensor,
    root_span_positions: torch.Tensor,
    refinement_stages: torch.Tensor,
    coefficients_per_patch: int,
) -> PackedCoefficientPatches:
    """Group consecutive present rows using their immutable complete ordinals."""

    blocks = complete_row_positions // coefficients_per_patch
    beginnings = torch.cat((
        torch.ones_like(blocks[:1], dtype=torch.bool),
        (document_ids[1:] != document_ids[:-1])
        | (blocks[1:] != blocks[:-1])
        | (projection_family_ids[1:] != projection_family_ids[:-1])
        | (root_span_positions[1:] != root_span_positions[:-1])
        | (refinement_stages[1:] != refinement_stages[:-1]),
    ))
    starts = beginnings.nonzero().flatten()
    row_patches = beginnings.to(torch.int64).cumsum(0) - 1
    owners = document_ids.index_select(0, starts)
    return PackedCoefficientPatches(
        row_patches,
        complete_row_positions % coefficients_per_patch,
        torch.cat((starts, starts.new_tensor((blocks.shape[0],)))),
        owners,
        torch.searchsorted(
            owners, torch.arange(document_offsets.shape[0], device=owners.device),
        ),
        projection_family_ids.index_select(0, starts),
        coefficients_per_patch,
    )


def coefficient_patch_members(
    patches: PackedCoefficientPatches,
    patch_positions: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return source-row positions and local patch owners for requested patches."""

    begins = patches.row_offsets.index_select(0, patch_positions)
    counts = patches.row_offsets.index_select(0, patch_positions + 1) - begins
    offsets = exclusive_prefix_offsets(counts)
    owners = packed_owner_ids(offsets)
    positions = (
        torch.arange(owners.shape[0], device=owners.device)
        - offsets.index_select(0, owners)
        + begins.index_select(0, owners)
    )
    return positions, owners


@torch.compile(fullgraph=True, dynamic=True)
def pack_coefficient_patch_values(
    values: torch.Tensor,
    valid_counts: torch.Tensor,
    row_patch_positions: torch.Tensor,
    row_slots: torch.Tensor,
    patch_count: int,
    coefficients_per_patch: int,
) -> torch.Tensor:
    """Cell-major packing; the inverse uses precisely these same two keys."""

    width = coefficients_per_patch * values.shape[1]
    lanes = torch.arange(values.shape[1], device=values.device)[None, :]
    live = lanes < valid_counts[:, None]
    destinations = (row_patch_positions[:, None] * width
                    + row_slots[:, None] * valid_counts[:, None] + lanes)
    packed = values.new_zeros(patch_count * width)
    packed.scatter_add_(
        0, destinations.flatten(), torch.where(live, values, 0).flatten(),
    )
    return packed.view(patch_count, width)


def unpack_coefficient_patch_values(
    values: torch.Tensor,
    valid_counts: torch.Tensor,
    row_patch_positions: torch.Tensor,
    row_slots: torch.Tensor,
    coefficients_per_patch: int,
) -> torch.Tensor:
    """Recover source rows, including sparse and final partial patches."""

    lanes = torch.arange(values.shape[1] // coefficients_per_patch,
                         device=values.device)[None, :]
    live = lanes < valid_counts[:, None]
    positions = (row_patch_positions[:, None] * values.shape[1]
                 + row_slots[:, None] * valid_counts[:, None] + lanes)
    return torch.where(live, values.flatten()[positions], 0)


__all__ = [
    "PackedCoefficientPatches",
    "coefficient_patch_members",
    "pack_coefficient_patch_values",
    "prepare_coefficient_patches",
    "unpack_coefficient_patch_values",
]
