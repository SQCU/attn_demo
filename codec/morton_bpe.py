"""Literal BPE over vector-quantized Morton coefficient-block patches.

The input is the authoritative coefficient document from :mod:`src.data`.
Its physical row axis is already the repository's CDF 9/7 Mallat,
coarse-to-fine Morton stream.  This codec does not compute, reinterpret, or
permute that order.

For one configured granularity ``g`` the algebra is

    consecutive g-brick patches
      -> nearest centroid IDs
      -> ordered adjacent-pair BPE IDs
      -> recursive BPE expansion
      -> centroid embedding
      -> consecutive g-brick patches.

BPE is exactly lossless with respect to the base ID sequence.  All
reconstruction error therefore belongs to the explicit centroid quantizer,
and every centroid starts or ends as a mean of actual coefficient patches.
There is no attention, hidden-state predictor, variational term, commitment
term, EMA, pixel tensor, or independently drifting decoder embedding.
"""

from collections.abc import Sequence
import math
import time
from typing import NamedTuple

import torch

from src.data import (
    CoefficientBatch,
    CoefficientDocument,
    CoefficientLayout,
    pack_documents,
)


class PackedMortonBlockPatches(NamedTuple):
    """Contiguous Morton brick patches with ragged document framing."""

    values: torch.Tensor
    document_offsets: torch.Tensor
    block_counts: tuple[int, ...]
    layouts: tuple[CoefficientLayout, ...]
    source_parameters: tuple[object, ...]


class BPEMergeTable(NamedTuple):
    """Ordered standard BPE rules; row i creates base_vocabulary_size+i."""

    base_vocabulary_size: int
    left: tuple[int, ...]
    right: tuple[int, ...]
    training_occurrences: tuple[int, ...]

    @property
    def vocabulary_size(self) -> int:
        return self.base_vocabulary_size + len(self.left)

    @property
    def bits_per_token(self) -> int:
        return max(1, math.ceil(math.log2(self.vocabulary_size)))


def coefficient_block_patches(
    coefficients: CoefficientBatch,
    blocks_per_patch: int,
) -> PackedMortonBlockPatches:
    """Group the existing physical Morton axis without reserialization."""

    documents = []
    offsets = [0]
    block_counts = []
    for document in range(coefficients.document_count):
        source = coefficients.document(document)
        block_count = source.bricks.shape[0]
        patch_count = -(-block_count // blocks_per_patch)
        padding = patch_count * blocks_per_patch - block_count
        values = torch.cat(
            (
                source.bricks,
                source.bricks.new_zeros(padding, source.bricks.shape[1]),
            )
        ).reshape(patch_count, -1)
        documents.append(values)
        offsets.append(offsets[-1] + patch_count)
        block_counts.append(block_count)
    maximum_width = max(values.shape[-1] for values in documents)
    packed_values = documents[0].new_zeros(
        sum(values.shape[0] for values in documents),
        maximum_width,
    )
    start = 0
    for values in documents:
        stop = start + values.shape[0]
        packed_values[start:stop, : values.shape[-1]].copy_(values)
        start = stop
    return PackedMortonBlockPatches(
        values=packed_values,
        document_offsets=torch.tensor(
            offsets,
            dtype=torch.int64,
            device=coefficients.bricks.device,
        ),
        block_counts=tuple(block_counts),
        layouts=coefficients.layouts,
        source_parameters=coefficients.source_parameters,
    )


def block_patches_to_coefficients(
    values: torch.Tensor,
    framing: PackedMortonBlockPatches,
    blocks_per_patch: int,
) -> CoefficientBatch:
    """Undo only the patch grouping and discard each structural tail pad."""

    documents = []
    for document, layout in enumerate(framing.layouts):
        start = int(framing.document_offsets[document].item())
        stop = int(framing.document_offsets[document + 1].item())
        bricks = values[
            start:stop,
            : blocks_per_patch * layout.brick_width,
        ].reshape(-1, layout.brick_width)
        documents.append(
            CoefficientDocument(
                bricks=bricks[: framing.block_counts[document]],
                layout=layout,
                source_parameters=framing.source_parameters[document],
            )
        )
    return pack_documents(tuple(documents))


def nearest_centroid_ids(
    values: torch.Tensor,
    centroids: torch.Tensor,
    *,
    batch_size: int,
    matmul_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched squared-Euclidean assignment without a distance cube."""

    centroid_values = centroids.to(dtype=matmul_dtype)
    centroid_norm = centroids.float().square().sum(dim=1)
    ids = []
    distortion = values.new_zeros((), dtype=torch.float64)
    for start in range(0, values.shape[0], batch_size):
        chunk = values[start : start + batch_size]
        products = torch.mm(
            chunk.to(dtype=matmul_dtype),
            centroid_values.transpose(0, 1),
        ).float()
        distances = (
            chunk.float().square().sum(dim=1, keepdim=True)
            + centroid_norm.unsqueeze(0)
            - 2.0 * products
        )
        selected = distances.argmin(dim=1)
        ids.append(selected)
        distortion = distortion + distances.gather(
            1, selected.unsqueeze(1)
        ).double().sum()
    return torch.cat(tuple(ids)), distortion / values.numel()


def initialize_centroids_from_patches(
    values: torch.Tensor,
    vocabulary_size: int,
    seed: int,
) -> torch.Tensor:
    """Make checkpoint zero a literal data-supported patch dictionary."""

    generator = torch.Generator(device=values.device).manual_seed(seed)
    indices = torch.randperm(
        values.shape[0],
        generator=generator,
        device=values.device,
    )[:vocabulary_size]
    return values.index_select(0, indices).float().contiguous()


def lloyd_iteration(
    values: torch.Tensor,
    centroids: torch.Tensor,
    *,
    batch_size: int,
    matmul_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """One full-corpus Lloyd update and its mean coordinate distortion."""

    ids, distortion = nearest_centroid_ids(
        values,
        centroids,
        batch_size=batch_size,
        matmul_dtype=matmul_dtype,
    )
    sums = torch.zeros_like(centroids, dtype=torch.float32)
    sums.index_add_(0, ids, values.float())
    counts = torch.bincount(
        ids,
        minlength=centroids.shape[0],
    )
    live = counts > 0
    updated = centroids.clone()
    updated[live] = sums[live] / counts[live, None]
    return updated, distortion, int(live.sum().item())


def ids_to_document_sequences(
    ids: torch.Tensor,
    document_offsets: torch.Tensor,
) -> tuple[list[int], ...]:
    """Move categorical rows to ordinary document-local BPE sequences."""

    host = ids.to(device="cpu", dtype=torch.int64).tolist()
    offsets = document_offsets.to(device="cpu", dtype=torch.int64).tolist()
    return tuple(
        host[offsets[index] : offsets[index + 1]]
        for index in range(len(offsets) - 1)
    )


def _replace_pair(
    sequence: Sequence[int],
    left: int,
    right: int,
    replacement: int,
) -> list[int]:
    output = []
    index = 0
    while index < len(sequence):
        if (
            index + 1 < len(sequence)
            and sequence[index] == left
            and sequence[index + 1] == right
        ):
            output.append(replacement)
            index += 2
        else:
            output.append(sequence[index])
            index += 1
    return output


def learn_bpe_merges(
    sequences: tuple[list[int], ...],
    *,
    base_vocabulary_size: int,
    maximum_merges: int,
    stop_time: float,
) -> tuple[BPEMergeTable, tuple[list[int], ...]]:
    """Greedy, document-bounded byte-pair encoding over categorical IDs."""

    working = tuple(list(sequence) for sequence in sequences)
    left_rules = []
    right_rules = []
    occurrences = []
    for _ in range(maximum_merges):
        if time.perf_counter() >= stop_time:
            break
        counts: dict[tuple[int, int], int] = {}
        for sequence in working:
            for pair in zip(sequence, sequence[1:]):
                counts[pair] = counts.get(pair, 0) + 1
        if not counts:
            break
        pair, count = min(
            counts.items(),
            key=lambda item: (-item[1], item[0][0], item[0][1]),
        )
        if count < 2:
            break
        replacement = base_vocabulary_size + len(left_rules)
        working = tuple(
            _replace_pair(
                sequence,
                pair[0],
                pair[1],
                replacement,
            )
            for sequence in working
        )
        left_rules.append(pair[0])
        right_rules.append(pair[1])
        occurrences.append(count)
    return (
        BPEMergeTable(
            base_vocabulary_size=base_vocabulary_size,
            left=tuple(left_rules),
            right=tuple(right_rules),
            training_occurrences=tuple(occurrences),
        ),
        working,
    )


def apply_bpe_merges(
    sequence: Sequence[int],
    merges: BPEMergeTable,
) -> list[int]:
    """Apply learned merge ranks in their standard greedy order."""

    output = list(sequence)
    for index, (left, right) in enumerate(zip(merges.left, merges.right)):
        output = _replace_pair(
            output,
            left,
            right,
            merges.base_vocabulary_size + index,
        )
    return output


def expand_bpe_ids(
    sequence: Sequence[int],
    merges: BPEMergeTable,
) -> list[int]:
    """Expand every fused symbol back to the exact base-token sequence."""

    expansions: list[tuple[int, ...]] = [
        (token,) for token in range(merges.base_vocabulary_size)
    ]
    for left, right in zip(merges.left, merges.right):
        expansions.append(expansions[left] + expansions[right])
    output = []
    for token in sequence:
        output.extend(expansions[token])
    return output


def encode_bpe_documents(
    ids: torch.Tensor,
    document_offsets: torch.Tensor,
    merges: BPEMergeTable,
) -> tuple[list[int], ...]:
    """Encode packed base IDs without permitting cross-document merges."""

    return tuple(
        apply_bpe_merges(sequence, merges)
        for sequence in ids_to_document_sequences(ids, document_offsets)
    )


def decode_bpe_documents(
    sequences: tuple[list[int], ...],
    merges: BPEMergeTable,
    *,
    device: torch.device | str,
) -> torch.Tensor:
    """Recover the exact packed base-ID row named before BPE."""

    return torch.tensor(
        [
            token
            for sequence in sequences
            for token in expand_bpe_ids(sequence, merges)
        ],
        dtype=torch.int64,
        device=device,
    )


__all__ = [
    "BPEMergeTable",
    "PackedMortonBlockPatches",
    "apply_bpe_merges",
    "block_patches_to_coefficients",
    "coefficient_block_patches",
    "decode_bpe_documents",
    "encode_bpe_documents",
    "expand_bpe_ids",
    "ids_to_document_sequences",
    "initialize_centroids_from_patches",
    "learn_bpe_merges",
    "lloyd_iteration",
    "nearest_centroid_ids",
]
