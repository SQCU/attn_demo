"""Explicit non-scale support policies for audio chirplet rows."""

import math

import torch

from .audio_chirplet_types import (
    AudioChirpletPolicy,
    PackedAudioChirpletDocuments,
)
from .basis_rows import PackedBasisRows
from .source_sampling import exclusive_prefix_offsets


def _rank_within_groups(
    energy: torch.Tensor,
    groups: torch.Tensor,
) -> torch.Tensor:
    order = torch.argsort(energy, descending=True, stable=True)
    order = order[torch.argsort(groups[order], stable=True)]
    ordered_groups = groups[order]
    offsets = exclusive_prefix_offsets(torch.bincount(ordered_groups))
    ranks = torch.arange(energy.shape[0], device=energy.device) - offsets[
        ordered_groups
    ]
    output = torch.empty_like(ranks)
    output[order] = ranks
    return output


def _global_limits(
    documents: PackedAudioChirpletDocuments,
    policy: AudioChirpletPolicy,
) -> tuple[torch.Tensor, torch.Tensor]:
    groups = documents.rows.document_ids
    limits = torch.ceil(
        documents.sample_counts.to(torch.float64)
        * policy.rows_per_second
        / documents.sample_rate
    ).to(torch.int64)
    return groups, limits


def _time_balanced_limits(
    documents: PackedAudioChirpletDocuments,
    policy: AudioChirpletPolicy,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = documents.rows
    block_offsets = documents.program_rows.document_row_offsets
    groups = block_offsets[rows.document_ids] + rows.addresses[:, 0]
    per_block = math.ceil(
        policy.rows_per_second * documents.block_size / documents.sample_rate
    )
    return groups, torch.full(
        (documents.program_rows.values.shape[0],),
        per_block,
        dtype=torch.int64,
        device=rows.values.device,
    )


_POLICY_RELATIONS = {
    "global_magnitude_rows_per_second_v1": _global_limits,
    "time_balanced_magnitude_rows_per_second_v1": _time_balanced_limits,
}


def select_audio_chirplet_policy(
    documents: PackedAudioChirpletDocuments,
    policy: AudioChirpletPolicy,
) -> PackedAudioChirpletDocuments:
    """Apply the source-selected support relation to reference rows."""

    rows = documents.rows
    scalar_live = (
        torch.arange(rows.values.shape[1], device=rows.values.device)[None, :]
        < rows.valid_counts[:, None]
    )
    energy = (rows.values.square() * scalar_live).sum(1)
    groups, limits = _POLICY_RELATIONS[policy.name](documents, policy)
    keep = _rank_within_groups(energy, groups) < limits[groups]
    document_ids = rows.document_ids[keep]
    return documents._replace(
        rows=PackedBasisRows(
            values=rows.values[keep],
            addresses=rows.addresses[keep],
            valid_counts=rows.valid_counts[keep],
            document_ids=document_ids,
            document_offsets=exclusive_prefix_offsets(
                torch.bincount(
                    document_ids,
                    minlength=documents.sample_counts.shape[0],
                )
            ),
        )
    )


__all__ = ["select_audio_chirplet_policy"]
