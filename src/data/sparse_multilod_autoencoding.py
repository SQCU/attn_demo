"""Data-module boundary for event-sparse spectral autoencoding."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from importlib import import_module
from typing import NamedTuple

import torch

from .image_serialization import ImageCoefficientSerialization
from .source import CoefficientSampleKey
from .sparse_multilod import (
    SparseMultiLODBatch,
    SparseMultiLODDocument,
    SparseEmbeddingBatch,
    implicit_negative_child_ordinals,
    pack_sparse_multilod_documents,
    pack_sparse_embedding_rows,
)


SparseMultiLODProducer = Callable[
    [tuple[object, ...]],
    tuple[SparseMultiLODDocument, ...],
]


class SparseScaleSuccessorTargets(NamedTuple):
    """Successor supervision only for visited sparse events."""

    parent_ordinals: torch.Tensor
    successor_masks: torch.Tensor
    significant: torch.Tensor
    implicit_negative_child_ordinals: torch.Tensor
    implicit_negative_document_offsets: torch.Tensor
    document_offsets: torch.Tensor
    document_capacities: tuple[int, ...]


class PreparedSparseMultiLOD(NamedTuple):
    """Sparse coefficient values plus equally sparse ZTC supervision."""

    coefficients: SparseMultiLODBatch
    embedding_rows: SparseEmbeddingBatch
    successor_targets: tuple[SparseScaleSuccessorTargets, ...]
    log_relative_epsilon: torch.Tensor


def prepare_sparse_successor_targets(
    coefficients: SparseMultiLODBatch,
) -> tuple[SparseScaleSuccessorTargets, ...]:
    """Expose event masks and implicit negatives without dense destinations."""

    targets = []
    for scale, rows in enumerate(coefficients.scales):
        negative_parts = []
        for document in range(coefficients.document_count):
            start = int(rows.document_offsets[document])
            stop = int(rows.document_offsets[document + 1])
            document_child_capacity = (
                0
                if scale + 1 == len(coefficients.scales)
                else coefficients.scales[
                    scale + 1
                ].document_capacities[document]
            )
            negative_parts.append(
                rows.ordinals[:0]
                if scale == 0
                else implicit_negative_child_ordinals(
                    rows.ordinals[start:stop],
                    rows.successor_masks[start:stop],
                    child_capacity=document_child_capacity,
                )
            )
        targets.append(
            SparseScaleSuccessorTargets(
                parent_ordinals=rows.ordinals,
                successor_masks=rows.successor_masks,
                significant=rows.significant,
                implicit_negative_child_ordinals=torch.cat(
                    tuple(negative_parts)
                ),
                implicit_negative_document_offsets=torch.cat(
                    (
                        rows.document_offsets.new_zeros(1),
                        torch.tensor(
                            tuple(part.shape[0] for part in negative_parts),
                            dtype=rows.document_offsets.dtype,
                            device=rows.document_offsets.device,
                        ).cumsum(0),
                    )
                ),
                document_offsets=rows.document_offsets,
                document_capacities=rows.document_capacities,
            )
        )
    return tuple(targets)


@dataclass(frozen=True, slots=True)
class SparseMultiLODDataModule:
    """Prepare only source-emitted sparse coefficient events."""

    source: SparseMultiLODProducer
    cells_per_patch: tuple[int, ...]

    def prepare(
        self,
        sample_keys: Sequence[object],
        *,
        maximum_scale_count: int | None = None,
    ) -> PreparedSparseMultiLOD:
        documents = self.source(
            tuple(
                CoefficientSampleKey(
                    identity=sample_key,
                    maximum_scale_count=maximum_scale_count,
                )
                for sample_key in sample_keys
            )
        )
        coefficients = pack_sparse_multilod_documents(documents)
        return PreparedSparseMultiLOD(
            coefficients=coefficients,
            embedding_rows=pack_sparse_embedding_rows(
                coefficients,
                cells_per_patch=self.cells_per_patch,
            ),
            successor_targets=prepare_sparse_successor_targets(coefficients),
            log_relative_epsilon=torch.tensor(
                coefficients.relative_epsilon,
                dtype=torch.float32,
                device=coefficients.document_rms.device,
            ).log(),
        )


def open_sparse_multilod_data_module(
    reference: str,
    *,
    config: object,
    device: torch.device,
    serialization: ImageCoefficientSerialization,
    cells_per_patch: tuple[int, ...],
) -> SparseMultiLODDataModule:
    """Bind one sparse coefficient producer without a dense adapter."""

    module_name, function_name = reference.rsplit(":", 1)
    module = import_module(module_name)
    prepare = getattr(module, function_name)
    state = module.open_source(
        config=config,
        device=device,
        serialization=serialization,
    )
    return SparseMultiLODDataModule(
        source=partial(prepare, state),
        cells_per_patch=cells_per_patch,
    )


__all__ = [
    "PreparedSparseMultiLOD",
    "SparseMultiLODDataModule",
    "SparseMultiLODProducer",
    "SparseScaleSuccessorTargets",
    "open_sparse_multilod_data_module",
    "prepare_sparse_successor_targets",
]
