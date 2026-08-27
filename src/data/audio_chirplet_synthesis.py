"""Block-causal synthesis from selected chirp-gauged lifting rows."""

from __future__ import annotations

import torch

from .audio_chirplet_types import PackedAudioChirpletDocuments
from .audio_media import PackedAudioClips
from .basis_rows import PackedBasisLayout, PackedBasisRows
from .chirp_gauged_lifting import ChirpGaugedPyramid, synthesize_chirp_gauged
from .source_sampling import exclusive_prefix_offsets


def synthesize_audio_chirplets(
    documents: PackedAudioChirpletDocuments,
    coefficient_rows: PackedBasisRows,
    complete_basis_coordinates: PackedBasisRows | PackedBasisLayout,
) -> PackedAudioClips:
    """Invert body rows using the recovered complete gauge field."""

    rows = coefficient_rows
    coefficient_values = rows.values
    complete = complete_basis_coordinates
    approximation_count = (
        documents.root_span_samples >> documents.refinement_depth
    )
    output_by_document = []
    for document in range(documents.sample_counts.shape[0]):
        selected_begin = int(rows.document_offsets[document].to("cpu"))
        selected_end = int(rows.document_offsets[document + 1].to("cpu"))
        selected_addresses = rows.addresses[selected_begin:selected_end]
        selected_values = coefficient_values[selected_begin:selected_end]
        complete_begin = int(complete.document_offsets[document].to("cpu"))
        complete_end = int(complete.document_offsets[document + 1].to("cpu"))
        complete_addresses = complete.addresses[complete_begin:complete_end]
        span_outputs = []
        for span in range(int(documents.span_counts[document].to("cpu"))):
            approximation = selected_values.new_zeros(
                approximation_count,
                documents.channel_capacity,
            )
            approximation_rows = torch.nonzero(
                selected_addresses[:, 0].eq(span)
                & selected_addresses[:, 1].eq(0)
            ).flatten()
            approximation.index_copy_(
                0,
                selected_addresses.index_select(0, approximation_rows)[:, 2],
                selected_values.index_select(0, approximation_rows)[
                    :, : documents.channel_capacity
                ],
            )
            details_coarse = []
            gauges_coarse = []
            for depth in range(documents.refinement_depth):
                cell_count = approximation_count << depth
                detail = selected_values.new_zeros(
                    cell_count,
                    documents.channel_capacity,
                )
                selected_detail = torch.nonzero(
                    selected_addresses[:, 0].eq(span)
                    & selected_addresses[:, 1].eq(depth + 1)
                ).flatten()
                detail.index_copy_(
                    0,
                    selected_addresses.index_select(0, selected_detail)[:, 2],
                    selected_values.index_select(0, selected_detail)[
                        :, : documents.channel_capacity
                    ],
                )
                gauge = torch.zeros(
                    cell_count,
                    dtype=torch.int64,
                    device=selected_values.device,
                )
                complete_detail = torch.nonzero(
                    complete_addresses[:, 0].eq(span)
                    & complete_addresses[:, 1].eq(depth + 1)
                ).flatten()
                complete_detail_addresses = complete_addresses.index_select(
                    0,
                    complete_detail,
                )
                gauge.index_copy_(
                    0,
                    complete_detail_addresses[:, 2],
                    complete_detail_addresses[:, 3],
                )
                details_coarse.append(detail)
                gauges_coarse.append(gauge)
            span_outputs.append(
                synthesize_chirp_gauged(
                    ChirpGaugedPyramid(
                        approximation=approximation,
                        details=tuple(reversed(details_coarse)),
                        gauge_ordinals=tuple(reversed(gauges_coarse)),
                    ),
                    documents.gauge_bin_count,
                )
            )
        output_by_document.append(
            torch.cat(span_outputs)[
                : int(documents.sample_counts[document].to("cpu"))
            ]
        )
    output_offsets = exclusive_prefix_offsets(documents.sample_counts)
    return PackedAudioClips(
        values=torch.cat(output_by_document),
        document_offsets=output_offsets,
        channel_counts=documents.channel_counts,
        sample_rate=documents.sample_rate,
        sample_ids=documents.sample_ids,
        duration_indices=documents.duration_indices,
        media_indices=documents.media_indices,
        media_start_samples=documents.media_start_samples,
        artifact_ids=documents.artifact_ids,
    )


__all__ = ["synthesize_audio_chirplets"]
