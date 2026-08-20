"""HumanSand Q/K/V/O artifacts and executable H3 attention construction."""

from __future__ import annotations

import copy
from functools import partial
from itertools import chain, repeat, starmap
from operator import attrgetter
from typing import NamedTuple

import torch

from codec.minimax_h3_artifact import (
    H3PackedStudentProjection,
    H3StudentProjectionRole,
)
from codec.minimax_h3_attention_compiler import H3AttentionProjectionRefit
from codec.minimax_h3_output_compiler import H3OutputProjectionRefit
from codec.minimax_h3_humansand_linear import (
    ArtifactHumanSandH3Linear,
    H3HumanSandLinearArtifact,
    construct_h3_humansand_linear_artifact,
)
from src.dnn.modules.minimax_h3_sparse_attention import (
    CompiledH3BidirectionalSparseAttention,
    H3SparseAttentionBackend,
)


class H3HumanSandAttentionBlockArtifact(NamedTuple):
    query: H3HumanSandLinearArtifact
    key: H3HumanSandLinearArtifact
    value: H3HumanSandLinearArtifact
    output: H3HumanSandLinearArtifact


class H3HumanSandAttentionArtifact(NamedTuple):
    projections: tuple[H3PackedStudentProjection, ...]
    main: tuple[H3HumanSandAttentionBlockArtifact, ...]
    refiner: tuple[H3HumanSandAttentionBlockArtifact, ...]


class H3HumanSandOutputArtifact(NamedTuple):
    video: H3HumanSandLinearArtifact
    audio: H3HumanSandLinearArtifact

    @property
    def projections(self) -> tuple[H3PackedStudentProjection, ...]:
        return (self.video.projection, self.audio.projection)


def _h3_linear_artifact(
    stack: str,
    block_index: int,
    operation: str,
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> H3HumanSandLinearArtifact:
    role = H3StudentProjectionRole(
        f"{stack}.{block_index}.attention.{operation}",
        stack,
        block_index,
        operation,
        torch.empty(0, device=weight.device, dtype=torch.int64),
        weight.shape[0],
        weight.shape[1],
    )
    return construct_h3_humansand_linear_artifact(
        role,
        weight.transpose(0, 1),
        bias,
    )


def _h3_attention_block_artifact(
    stack: str,
    indexed_refit: tuple[int, H3AttentionProjectionRefit],
) -> H3HumanSandAttentionBlockArtifact:
    block_index, refit = indexed_refit
    return H3HumanSandAttentionBlockArtifact(
        _h3_linear_artifact(
            stack, block_index, "query", refit.query_weight, refit.query_bias
        ),
        _h3_linear_artifact(
            stack, block_index, "key", refit.key_weight, refit.key_bias
        ),
        _h3_linear_artifact(
            stack, block_index, "value", refit.value_weight, refit.value_bias
        ),
        _h3_linear_artifact(
            stack, block_index, "output", refit.output_weight, refit.output_bias
        ),
    )


def construct_h3_humansand_attention_artifact(
    main_refits: tuple[H3AttentionProjectionRefit, ...],
    refiner_refits: tuple[H3AttentionProjectionRefit, ...],
) -> H3HumanSandAttentionArtifact:
    """Pack every transplanted attention projection under one role ordering."""

    main = tuple(
        map(
            partial(_h3_attention_block_artifact, "main"),
            enumerate(main_refits),
        )
    )
    refiner = tuple(
        map(
            partial(_h3_attention_block_artifact, "refiner"),
            enumerate(refiner_refits),
        )
    )
    projections = tuple(
        map(
            attrgetter("projection"),
            chain.from_iterable(main + refiner),
        )
    )
    return H3HumanSandAttentionArtifact(projections, main, refiner)


def construct_h3_humansand_output_artifact(
    refit: H3OutputProjectionRefit,
) -> H3HumanSandOutputArtifact:
    """Pack both AdaLN-free denoiser output projections."""

    return H3HumanSandOutputArtifact(
        _h3_linear_artifact(
            "output", 0, "video", refit.video_weight, refit.video_bias
        ),
        _h3_linear_artifact(
            "output", 0, "audio", refit.audio_weight, refit.audio_bias
        ),
    )


def _construct_h3_humansand_attention_module(
    teacher_block,
    artifact: H3HumanSandAttentionBlockArtifact,
    backend: H3SparseAttentionBackend,
    maximum_rows: int,
) -> CompiledH3BidirectionalSparseAttention:
    return CompiledH3BidirectionalSparseAttention(
        ArtifactHumanSandH3Linear(artifact.query, maximum_rows),
        ArtifactHumanSandH3Linear(artifact.key, maximum_rows),
        ArtifactHumanSandH3Linear(artifact.value, maximum_rows),
        copy.deepcopy(teacher_block.attn.norm_q),
        copy.deepcopy(teacher_block.attn.norm_k),
        ArtifactHumanSandH3Linear(artifact.output, maximum_rows),
        int(teacher_block.attn.heads),
        backend,
    )


def construct_h3_humansand_attention_modules(
    teacher_blocks: tuple[torch.nn.Module, ...],
    artifacts: tuple[H3HumanSandAttentionBlockArtifact, ...],
    backends: tuple[H3SparseAttentionBackend, ...],
    maximum_rows: int,
) -> tuple[CompiledH3BidirectionalSparseAttention, ...]:
    """Construct every packed attention block by strict functional application."""

    return tuple(
        starmap(
            _construct_h3_humansand_attention_module,
            zip(
                teacher_blocks,
                artifacts,
                backends,
                repeat(maximum_rows),
                strict=True,
            ),
        )
    )


__all__ = [
    "H3HumanSandAttentionArtifact",
    "H3HumanSandAttentionBlockArtifact",
    "H3HumanSandOutputArtifact",
    "construct_h3_humansand_attention_artifact",
    "construct_h3_humansand_attention_modules",
    "construct_h3_humansand_output_artifact",
]
