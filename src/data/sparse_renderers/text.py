"""Public text authoring operation composed from layout and BVH leaves."""

import torch
import triton

from .text_bvh_triton import build_text_bvh_out
from .text_layout_triton import author_complete_story_out
from .text_scene_configuration import binding, pack_integer_artifact


def _cuda(
    sample_ids,
    document_kind_ids,
    image_sizes,
    source_bytes,
    source_offsets,
    source_family_ids,
    document_integer_values,
    document_integer_offsets,
    renderer_float_values,
    renderer_integer_values,
    sampling_seed,
    dragon_kind,
    text_kind,
    output_parameters,
    output_artifact_ids,
):
    # One story is one independent authoring transaction.  Packing an entire
    # batch into the vector lanes of one Triton program serialized every
    # variable-length word, line, glyph, and BVH loop behind a single CTA.
    # Give each document its own CTA so the accelerator schedules complete
    # stories in parallel; the kernel body and its output addresses are
    # otherwise identical.
    block = 1
    author_complete_story_out[(triton.cdiv(sample_ids.shape[0], block),)](
        sample_ids,
        document_kind_ids,
        image_sizes,
        source_bytes,
        source_offsets,
        renderer_float_values,
        renderer_integer_values,
        document_integer_values,
        document_integer_offsets,
        output_artifact_ids,
        documents=sample_ids.shape[0],
        output_capacity=document_integer_values.shape[0],
        sampling_seed=sampling_seed,
        text_kind=text_kind,
        block=block,
        num_warps=1,
    )
    build_text_bvh_out[(sample_ids.shape[0],)](
        document_kind_ids,
        renderer_integer_values,
        document_integer_values,
        document_integer_offsets,
        documents=sample_ids.shape[0],
        text_kind=text_kind,
        BLOCK=256,
        num_warps=8,
    )


_CUDA = torch.library.Library("attn_demo_sparse_renderer", "IMPL", "CUDA")
_CUDA.impl("text", _cuda)

__all__ = ["binding", "pack_integer_artifact"]
