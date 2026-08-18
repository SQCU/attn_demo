"""Document-scene authors sharing one borrowed tensor ABI.

These operations turn source identities and source records into analytic scene
operands.  They do not traverse coefficient trees, apply Haar transforms, or
construct display rasters.  Those responsibilities belong to the sparse
document synthesizer and terminal viewer modules respectively.
"""

from collections.abc import Callable
from typing import NamedTuple

import torch
import triton
import triton.language as tl

from .analytic_field_program import PackedAnalyticSourceProgram
from .sparse_document_scene import PackedSparseDocumentScene


_SCHEMA = torch.library.Library("attn_demo_sparse_renderer", "DEF")
_RENDERER_SCHEMA = (
    "(Tensor sample_ids, Tensor document_kind_ids, "
    "Tensor image_sizes, Tensor source_bytes, Tensor source_offsets, "
    "Tensor source_family_ids, "
    "Tensor document_integer_values, Tensor document_integer_offsets, "
    "Tensor renderer_float_values, Tensor renderer_integer_values, "
    "int sampling_seed, int dragon_kind, int text_kind, "
    "Tensor(a!) output_parameters, Tensor(b!) output_artifact_ids) -> ()"
)
for _name in ("text", "dragon", "solid", "checkerboard"):
    _SCHEMA.define(_name + _RENDERER_SCHEMA)


class SparseDocumentRendererBinding(NamedTuple):
    operation: Callable[..., None]
    float_values: torch.Tensor
    integer_values: torch.Tensor
    sampling_seed: int


@triton.jit(do_not_specialize=["documents"])
def _schedule_sparse_document_producers_kernel(
    document_kind_ids,
    document_artifact_ids,
    kind_schedule,
    artifact_schedule,
    document_producer_ids,
    producer_document_ids,
    producer_document_counts,
    documents,
    kind_count: tl.constexpr,
    artifact_count: tl.constexpr,
    producer_count: tl.constexpr,
    BLOCK: tl.constexpr,
):
    document = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = document < documents
    kind = tl.load(document_kind_ids + document, mask=live, other=0)
    valid_kind = live & (kind >= 0) & (kind < kind_count)
    mode = tl.load(kind_schedule + kind * 3, mask=valid_kind, other=-1)
    base = tl.load(kind_schedule + kind * 3 + 1, mask=valid_kind, other=-1)
    mask = tl.load(kind_schedule + kind * 3 + 2, mask=valid_kind, other=0)
    artifact = tl.load(
        document_artifact_ids + document, mask=valid_kind, other=0
    )
    artifact_index = base + (artifact & mask)
    indirect = (
        valid_kind
        & (mode != 0)
        & (artifact_index >= 0)
        & (artifact_index < artifact_count)
    )
    indirect_slot = tl.load(
        artifact_schedule + artifact_index, mask=indirect, other=-1
    )
    producer = tl.where(mode == 0, base, indirect_slot)
    scheduled = valid_kind & (producer >= 0) & (producer < producer_count)
    position = tl.atomic_add(
        producer_document_counts + producer,
        1,
        mask=scheduled,
    )
    tl.store(
        producer_document_ids + producer * documents + position,
        document,
        mask=scheduled & (position < documents),
    )
    tl.store(
        document_producer_ids + document,
        tl.where(scheduled, producer, -1),
        mask=live,
    )


def schedule_sparse_document_producers(
    document_kind_ids: torch.Tensor,
    document_artifact_ids: torch.Tensor,
    kind_schedule: torch.Tensor,
    artifact_schedule: torch.Tensor,
    document_producer_ids: torch.Tensor,
    producer_document_ids: torch.Tensor,
    producer_document_counts: torch.Tensor,
) -> None:
    """Compact document indices into configured producer segments."""

    documents = document_kind_ids.shape[0]
    producer_document_counts.zero_()
    _schedule_sparse_document_producers_kernel[
        (triton.cdiv(documents, 128),)
    ](
        document_kind_ids,
        document_artifact_ids,
        kind_schedule,
        artifact_schedule,
        document_producer_ids,
        producer_document_ids,
        producer_document_counts,
        documents,
        kind_count=kind_schedule.shape[0],
        artifact_count=artifact_schedule.shape[0],
        producer_count=producer_document_counts.shape[0],
        BLOCK=128,
    )


def render_sparse_document_scenes(
    bindings: tuple[SparseDocumentRendererBinding, ...],
    coefficient_functionals: tuple[object, ...],
    text_coefficient_functionals: tuple[tuple[int, object], ...],
    sample_ids: torch.Tensor,
    document_kind_ids: torch.Tensor,
    image_sizes: torch.Tensor,
    source_bytes: torch.Tensor,
    source_offsets: torch.Tensor,
    source_family_ids: torch.Tensor,
    document_integer_values: torch.Tensor,
    document_integer_offsets: torch.Tensor,
    document_float_offsets: torch.Tensor,
    artifact_float_values: torch.Tensor,
    artifact_integer_values: torch.Tensor,
    kind_artifact_descriptors: torch.Tensor,
    producer_kind_schedule: torch.Tensor,
    producer_artifact_schedule: torch.Tensor,
    output_parameters: torch.Tensor,
    output_artifact_ids: torch.Tensor,
    output_document_producer_ids: torch.Tensor,
    output_producer_document_ids: torch.Tensor,
    output_producer_document_counts: torch.Tensor,
    *,
    dragon_kind: int,
    text_kind: int,
) -> PackedSparseDocumentScene:
    """Author packed analytic scenes into caller-owned device arenas."""

    for binding in bindings:
        binding.operation(
            sample_ids,
            document_kind_ids,
            image_sizes,
            source_bytes,
            source_offsets,
            source_family_ids,
            document_integer_values,
            document_integer_offsets,
            binding.float_values,
            binding.integer_values,
            binding.sampling_seed,
            dragon_kind,
            text_kind,
            output_parameters,
            output_artifact_ids,
        )
    schedule_sparse_document_producers(
        document_kind_ids,
        output_artifact_ids,
        producer_kind_schedule,
        producer_artifact_schedule,
        output_document_producer_ids,
        output_producer_document_ids,
        output_producer_document_counts,
    )
    return PackedSparseDocumentScene(
        program=PackedAnalyticSourceProgram(
            document_kind_ids=document_kind_ids,
            document_artifact_ids=output_artifact_ids,
            document_float_values=output_parameters.reshape(-1),
            document_float_offsets=document_float_offsets,
            document_integer_values=document_integer_values,
            document_integer_offsets=document_integer_offsets,
            artifact_float_values=artifact_float_values,
            artifact_integer_values=artifact_integer_values,
            kind_artifact_descriptors=kind_artifact_descriptors,
            document_producer_ids=output_document_producer_ids,
            producer_document_ids=output_producer_document_ids,
            producer_document_counts=output_producer_document_counts,
        ),
        coefficient_functionals=coefficient_functionals,
        text_coefficient_functionals=text_coefficient_functionals,
    )


__all__ = [
    "SparseDocumentRendererBinding",
    "render_sparse_document_scenes",
    "schedule_sparse_document_producers",
]
