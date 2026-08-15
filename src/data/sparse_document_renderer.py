"""Document-scene authors sharing one borrowed tensor ABI.

These operations turn source identities and source records into analytic scene
operands.  They do not traverse coefficient trees, apply Haar transforms, or
construct display rasters.  Those responsibilities belong to the sparse
document synthesizer and terminal viewer modules respectively.
"""

from collections.abc import Callable
from dataclasses import dataclass

import torch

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


@dataclass(frozen=True, slots=True)
class SparseDocumentRendererBinding:
    operation: Callable[..., None]
    float_values: torch.Tensor
    integer_values: torch.Tensor
    sampling_seed: int


def render_sparse_document_scenes(
    bindings: tuple[SparseDocumentRendererBinding, ...],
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
    output_parameters: torch.Tensor,
    output_artifact_ids: torch.Tensor,
    *,
    dragon_kind: int,
    text_kind: int,
    contains_text: bool,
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
        ),
        contains_text=contains_text,
    )


__all__ = [
    "SparseDocumentRendererBinding",
    "render_sparse_document_scenes",
]
