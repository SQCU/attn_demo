"""Functionally composed image-pattern authorship over tensor relations.

This is the only source-authorship boundary used by analytic image datasets.
It consumes a construction-time composed shader and publishes an operand-only
pattern stream.  Haar analysis, Morton addressing, zero-tree closure, epsilon
selection, embedding, and viewing are deliberately absent.
"""

from collections.abc import Callable
from functools import reduce
from typing import NamedTuple

import torch
import triton
import triton.language as tl

from .analytic_field_program import PackedAnalyticSourceProgram
from .triton_function_composition import AnalyticMomentFunctional


_SCHEMA = torch.library.Library("attn_demo_sparse_renderer", "FRAGMENT")
_RENDERER_SCHEMA = (
    "(Tensor sample_ids, Tensor document_kind_ids, "
    "Tensor image_sizes, Tensor source_bytes, Tensor source_offsets, "
    "Tensor source_family_ids, "
    "Tensor document_integer_values, Tensor document_integer_offsets, "
    "Tensor[] renderer_float_values, Tensor[] renderer_integer_values, "
    "Tensor(c!)[] renderer_workspace_values, "
    "int sampling_seed, int dragon_kind, int text_kind, "
    "Tensor(a!) output_parameters, Tensor(b!) output_artifact_ids) -> ()"
)
for _name in ("text", "dragon", "solid", "checkerboard"):
    try:
        _SCHEMA.define(_name + _RENDERER_SCHEMA)
    except RuntimeError as error:
        if "already" not in str(error).lower():
            raise


class ImagePatternShaderBinding(NamedTuple):
    """One configured authoring leaf and its immutable tensor operands."""

    operation: Callable[..., None]
    float_values: tuple[torch.Tensor, ...]
    integer_values: tuple[torch.Tensor, ...]
    sampling_seed: int


ImagePatternShader = Callable[..., None]


class ImagePatternScene(NamedTuple):
    """One authored scene plus its source-neutral coefficient functional."""

    program: PackedAnalyticSourceProgram
    coefficient_measure: AnalyticMomentFunctional
    text_artifact: object


class ImagePatternSynthesisContinuation(NamedTuple):
    """Stable output slots that a later source batch may author in place."""

    parameters: torch.Tensor
    artifact_ids: torch.Tensor
    producer_ids: torch.Tensor


@triton.jit(do_not_specialize=["documents"])
def _schedule_image_pattern_measures_kernel(
    document_kind_ids,
    document_artifact_ids,
    kind_schedule,
    artifact_schedule,
    document_producer_ids,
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
    tl.store(
        document_producer_ids + document,
        tl.where(scheduled, producer, -1),
        mask=live,
    )


def _empty_image_pattern_shader(*operands: object) -> None:
    return None


def _prepend_image_pattern_shader(
    continuation: ImagePatternShader,
    binding: ImagePatternShaderBinding,
) -> ImagePatternShader:
    """Prepend one configured leaf to a fixed callable composition."""

    match binding:
        case ImagePatternShaderBinding(
            operation, float_values, integer_values, sampling_seed
        ):
            def author(
                sample_ids,
                document_kind_ids,
                image_sizes,
                source_bytes,
                source_offsets,
                source_family_ids,
                document_integer_values,
                document_integer_offsets,
                renderer_workspace_values,
                dragon_kind,
                text_kind,
                output_parameters,
                output_artifact_ids,
            ) -> None:
                operation(
                    sample_ids,
                    document_kind_ids,
                    image_sizes,
                    source_bytes,
                    source_offsets,
                    source_family_ids,
                    document_integer_values,
                    document_integer_offsets,
                    float_values,
                    integer_values,
                    renderer_workspace_values,
                    sampling_seed,
                    dragon_kind,
                    text_kind,
                    output_parameters,
                    output_artifact_ids,
                )
                continuation(
                    sample_ids,
                    document_kind_ids,
                    image_sizes,
                    source_bytes,
                    source_offsets,
                    source_family_ids,
                    document_integer_values,
                    document_integer_offsets,
                    renderer_workspace_values,
                    dragon_kind,
                    text_kind,
                    output_parameters,
                    output_artifact_ids,
                )

            return author


def compose_image_pattern_shader(
    bindings: tuple[ImagePatternShaderBinding, ...],
) -> ImagePatternShader:
    """Compose configured image authors into one fixed callable.

    Configuration determines the straight-line sequence once.  Document kind,
    source identity, and every authored value remain tensor operands.  CUDA
    graph capture therefore sees a stable call graph rather than a Python
    iterator or a source-name switch in the steady data path.
    """

    return reduce(
        _prepend_image_pattern_shader,
        reversed(bindings),
        _empty_image_pattern_shader,
    )


def author_image_pattern_scene(
    shader: ImagePatternShader,
    coefficient_measure: AnalyticMomentFunctional,
    producer_count: int,
    sample_ids: torch.Tensor,
    document_kind_ids: torch.Tensor,
    image_sizes: torch.Tensor,
    source_bytes: torch.Tensor,
    source_offsets: torch.Tensor,
    source_family_ids: torch.Tensor,
    document_integer_values: torch.Tensor,
    document_integer_offsets: torch.Tensor,
    renderer_workspace_values: list[torch.Tensor],
    text_artifact: object,
    document_float_offsets: torch.Tensor,
    artifact_float_values: torch.Tensor,
    artifact_integer_values: torch.Tensor,
    kind_artifact_descriptors: torch.Tensor,
    producer_kind_schedule: torch.Tensor,
    producer_artifact_schedule: torch.Tensor,
    output_parameters: torch.Tensor,
    output_artifact_ids: torch.Tensor,
    output_document_producer_ids: torch.Tensor,
    *,
    dragon_kind: int,
    text_kind: int,
) -> tuple[ImagePatternScene, ImagePatternSynthesisContinuation]:
    """Author one batch and return only non-owning tensor continuations."""

    shader(
        sample_ids,
        document_kind_ids,
        image_sizes,
        source_bytes,
        source_offsets,
        source_family_ids,
        document_integer_values,
        document_integer_offsets,
        renderer_workspace_values,
        dragon_kind,
        text_kind,
        output_parameters,
        output_artifact_ids,
    )
    documents = document_kind_ids.shape[0]
    _schedule_image_pattern_measures_kernel[(triton.cdiv(documents, 128),)](
        document_kind_ids,
        output_artifact_ids,
        producer_kind_schedule,
        producer_artifact_schedule,
        output_document_producer_ids,
        documents,
        kind_count=producer_kind_schedule.shape[0],
        artifact_count=producer_artifact_schedule.shape[0],
        producer_count=producer_count,
        BLOCK=128,
    )
    scene = ImagePatternScene(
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
        ),
        coefficient_measure=coefficient_measure,
        text_artifact=text_artifact,
    )
    return scene, ImagePatternSynthesisContinuation(
        output_parameters,
        output_artifact_ids,
        output_document_producer_ids,
    )


__all__ = [
    "ImagePatternScene",
    "ImagePatternShader",
    "ImagePatternShaderBinding",
    "ImagePatternSynthesisContinuation",
    "compose_image_pattern_shader",
    "author_image_pattern_scene",
]
