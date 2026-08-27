"""Literal geometry and graph-field lowering for audio chirplet documents."""

from __future__ import annotations

from .audio_chirplet_types import PackedAudioChirpletDocuments
from .basis_refinement_graph import (
    intrinsic_refinement_field,
    realized_refinement_field,
)
from .model_tensor_packets import BasisEncoderTensorPacket, explicit_basis_layout


def audio_chirplet_encoder_packet(
    documents: PackedAudioChirpletDocuments,
) -> BasisEncoderTensorPacket:
    """Place the packed geometry and both graph fields before body rows."""

    return BasisEncoderTensorPacket(
        rows=documents.rows,
        complete_layout=explicit_basis_layout(
            documents.complete_rows,
            documents.coefficient_rms,
        ),
        metadata_img_values=documents.geometry.values,
        metadata_img_document_row_offsets=(
            documents.geometry.document_row_offsets
        ),
        intrinsic_sparsity=intrinsic_refinement_field(
            documents.intrinsic_graph
        ),
        realized_sparsity=realized_refinement_field(
            documents.intrinsic_graph,
            documents.realized_graph,
        ),
    )


__all__ = ["audio_chirplet_encoder_packet"]
