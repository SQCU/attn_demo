"""Bounded device finalization for mixed analytic source operands."""

import torch
import triton
import triton.language as tl


@triton.jit
def _finalize_mixed_source_operands_kernel(
    kind_ids,
    float_parameters,
    parameter_bytes,
    text_identity_bytes,
    artifact_ids,
    provenance_bytes,
    dragon_kind,
    text_kind,
    DOCUMENTS: tl.constexpr,
    PARAMETER_WIDTH: tl.constexpr,
    TEXT_IDENTITY_WIDTH: tl.constexpr,
    PROVENANCE_WIDTH: tl.constexpr,
    BYTE_BLOCK: tl.constexpr,
    ROW_PROGRAMS: tl.constexpr,
):
    document = tl.program_id(0)
    byte = tl.arange(0, BYTE_BLOCK)
    while document < DOCUMENTS:
        kind = tl.load(kind_ids + document)
        is_dragon = kind == dragon_kind
        is_text = kind == text_kind
        text_artifact = tl.load(artifact_ids + document, mask=is_text, other=0)
        dragon_artifact = tl.load(
            float_parameters + document * PARAMETER_WIDTH,
            mask=is_dragon,
            other=0.0,
        ).to(tl.int64)
        tl.store(
            artifact_ids + document,
            tl.where(is_text, text_artifact, dragon_artifact),
        )
        dragon_value = tl.load(
            parameter_bytes + document * PROVENANCE_WIDTH + byte,
            mask=is_dragon & (byte < PROVENANCE_WIDTH),
            other=0,
        )
        text_value = tl.load(
            text_identity_bytes + document * TEXT_IDENTITY_WIDTH + byte,
            mask=is_text & (byte < TEXT_IDENTITY_WIDTH),
            other=0,
        )
        tl.store(
            provenance_bytes + document * PROVENANCE_WIDTH + byte,
            tl.where(is_text, text_value, dragon_value),
            mask=byte < PROVENANCE_WIDTH,
        )
        document += ROW_PROGRAMS


def finalize_mixed_source_operands(
    kind_ids: torch.Tensor,
    float_parameters: torch.Tensor,
    parameter_bytes: torch.Tensor,
    text_identity_bytes: torch.Tensor,
    artifact_ids: torch.Tensor,
    provenance_bytes: torch.Tensor,
    *,
    dragon_kind: int,
    text_kind: int,
) -> None:
    documents, parameter_width = float_parameters.shape
    text_identity_width = text_identity_bytes.shape[1]
    provenance_width = provenance_bytes.shape[1]
    programs = max(1, min(128, documents))
    _finalize_mixed_source_operands_kernel[(programs,)](
        kind_ids,
        float_parameters,
        parameter_bytes,
        text_identity_bytes,
        artifact_ids,
        provenance_bytes,
        dragon_kind,
        text_kind,
        DOCUMENTS=documents,
        PARAMETER_WIDTH=parameter_width,
        TEXT_IDENTITY_WIDTH=text_identity_width,
        PROVENANCE_WIDTH=provenance_width,
        BYTE_BLOCK=triton.next_power_of_2(provenance_width),
        ROW_PROGRAMS=programs,
    )


__all__ = ["finalize_mixed_source_operands"]
