"""Exact metadata lowering for block-causal chirp-gauged audio."""

from __future__ import annotations

import math

import torch
from de_fault_transformer.integer_metadata_rvq import PackedIntegerDescriptorRows

from .audio_chirplet_types import AudioChirpletConfig, PackedAudioChirpletDocuments
from .basis_refinement_graph import (
    intrinsic_refinement_field,
    realized_refinement_field,
)
from .basis_rows import BasisRejectionPolicy, PackedBasisLayout
from .model_tensor_packets import BasisEncoderTensorPacket
from .source_sampling import exclusive_prefix_offsets


def audio_chirplet_encoder_packet(
    documents: PackedAudioChirpletDocuments,
    policy: BasisRejectionPolicy,
    *,
    descriptor_width: int,
) -> BasisEncoderTensorPacket:
    """Lower source geometry and graph-aligned metadata before body rows."""

    rows = documents.rows
    complete = documents.complete_rows
    document_count = documents.sample_counts.shape[0]
    device = rows.values.device
    approximation_count = (
        documents.root_span_samples >> documents.refinement_depth
    )
    geometry = torch.zeros(
        document_count,
        descriptor_width,
        dtype=torch.int64,
        device=device,
    )
    geometry[:, 0] = documents.sample_counts
    geometry[:, 1] = documents.sample_rate
    geometry[:, 2] = documents.channel_counts
    geometry[:, 3] = documents.refinement_depth
    geometry[:, 4] = rows.document_offsets.diff()
    geometry[:, 5] = max(documents.refinement_depth - 1, 0)
    geometry[:, 6] = documents.complete_coefficient_counts
    geometry[:, 7] = torch.round(
        torch.log2(documents.coefficient_rms) * (1 << 16)
    ).to(torch.int64)
    geometry[:, 8] = documents.root_span_samples
    geometry[:, 9] = documents.span_counts
    geometry[:, 10] = approximation_count
    geometry[:, 14] = round(math.log2(policy.critical_epsilon) * (1 << 16))
    geometry[:, 15] = round(policy.child_logit_tail_mass * (1 << 16))
    intrinsic = intrinsic_refinement_field(documents.intrinsic_graph)
    return BasisEncoderTensorPacket(
        rows=rows,
        metadata_img_values=geometry,
        metadata_img_document_row_offsets=exclusive_prefix_offsets(
            torch.ones(document_count, dtype=torch.int64, device=device)
        ),
        basis_coordinates=intrinsic._replace(
            values=complete.addresses[:, 3, None].to(torch.float32)
        ),
        intrinsic_sparsity=intrinsic,
        realized_sparsity=realized_refinement_field(
            documents.intrinsic_graph,
            documents.realized_graph,
        ),
    )


def _audio_source_order(
    addresses: torch.Tensor,
    document_ids: torch.Tensor,
    document_count: int,
) -> torch.Tensor:
    """Return span-major, coarse-to-fine order within every document."""

    ordered = []
    for document in range(document_count):
        positions = torch.nonzero(document_ids.eq(document)).flatten()
        local = addresses.index_select(0, positions)
        order = torch.arange(local.shape[0], device=local.device)
        for column in (2, 1, 0):
            order = order.index_select(
                0,
                torch.argsort(
                    local.index_select(0, order)[:, column],
                    stable=True,
                ),
            )
        ordered.append(positions.index_select(0, order))
    return torch.cat(ordered)


def audio_chirplet_layout_from_codes(
    config: AudioChirpletConfig,
    metadata_img: PackedIntegerDescriptorRows,
    tree_ids: torch.Tensor,
    codes: torch.Tensor,
    depths: torch.Tensor,
    document_ids: torch.Tensor,
    gauge_values: torch.Tensor,
) -> PackedBasisLayout:
    """Lower recovered forest nodes and recovered gauges to body coordinates."""

    geometry = metadata_img.values
    approximation_counts = geometry[:, 10].index_select(0, document_ids)
    trees_per_span = approximation_counts * 2
    spans = torch.div(tree_ids, trees_per_span, rounding_mode="floor")
    within_span = torch.remainder(tree_ids, trees_per_span)
    approximation = within_span < approximation_counts
    root_ordinals = torch.where(
        approximation,
        within_span,
        within_span - approximation_counts,
    )
    time_ordinals = torch.bitwise_left_shift(root_ordinals, depths) + codes
    gauges = torch.round(gauge_values[:, 0]).to(torch.int64).clamp(
        0,
        config.gauge_bin_count,
    )
    addresses = torch.stack(
        (
            spans,
            torch.where(approximation, torch.zeros_like(depths), depths + 1),
            time_ordinals,
            torch.where(approximation, torch.zeros_like(gauges), gauges),
        ),
        dim=1,
    )
    span_counts = geometry[:, 9].index_select(0, document_ids)
    maximum_depths = geometry[:, 5].index_select(0, document_ids)
    valid = tree_ids >= 0
    valid &= spans < span_counts
    valid &= torch.where(
        approximation,
        depths.eq(0) & codes.eq(0),
        depths <= maximum_depths,
    )
    addresses = addresses[valid]
    tree_ids = tree_ids[valid]
    codes = codes[valid]
    depths = depths[valid]
    document_ids = document_ids[valid]
    order = _audio_source_order(addresses, document_ids, geometry.shape[0])
    addresses = addresses.index_select(0, order)
    tree_ids = tree_ids.index_select(0, order)
    codes = codes.index_select(0, order)
    depths = depths.index_select(0, order)
    document_ids = document_ids.index_select(0, order)
    document_offsets = exclusive_prefix_offsets(
        torch.bincount(document_ids, minlength=geometry.shape[0])
    )
    return PackedBasisLayout(
        addresses=addresses,
        tree_ids=tree_ids,
        refinement_codes=codes,
        refinement_depths=depths,
        valid_counts=geometry[:, 2].index_select(0, document_ids),
        document_ids=document_ids,
        document_offsets=document_offsets,
        normalization_scales=torch.exp2(
            geometry[:, 7].to(torch.float32) / float(1 << 16)
        ),
    )


__all__ = [
    "audio_chirplet_encoder_packet",
    "audio_chirplet_layout_from_codes",
]
