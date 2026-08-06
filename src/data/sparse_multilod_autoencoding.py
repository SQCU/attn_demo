"""Data-module boundary for event-sparse spectral autoencoding."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from importlib import import_module
from typing import NamedTuple, cast

import torch
from de_fault_transformer.integer_metadata_rvq import (
    PackedIntegerDescriptorRows,
)

from .field_document_metadata import (
    PackedFieldMetadataRows,
    fixed_width_metadata_rvq_rows,
    pack_field_metadata_rows,
)
from .configuration import load_data_source_configuration
from .image_serialization import ImageCoefficientSerialization
from .spectral_autoencoding import (
    field_document_descriptor_from_coefficient_layout,
)
from .source import CoefficientSampleKey
from .sparse_multilod import (
    SparseMultiLODBatch,
    SparseMultiLODDocument,
    SparseEventTokenBatch,
    SparseTreeRoute,
    implicit_negative_child_ordinals,
    pack_sparse_multilod_documents,
    prepare_sparse_event_tokens,
    sparse_tree_route_from_coefficients,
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
    event_tokens: SparseEventTokenBatch
    tree_route: SparseTreeRoute
    metadata_rows: PackedFieldMetadataRows
    metadata_rvq_rows: PackedIntegerDescriptorRows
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


def prepare_sparse_multilod_metadata(
    coefficients: SparseMultiLODBatch,
    *,
    serialization: ImageCoefficientSerialization,
    descriptor_width: int,
) -> tuple[PackedFieldMetadataRows, PackedIntegerDescriptorRows]:
    """Describe literal geometry and sparse event extents, never capacities."""

    descriptors = []
    for document, layout in enumerate(coefficients.layouts):
        scale_counts = tuple(
            int(
                scale.document_offsets[document + 1]
                - scale.document_offsets[document]
            )
            for scale in coefficients.scales
        )
        scale_count = len(scale_counts)
        descriptors.append(
            field_document_descriptor_from_coefficient_layout(
                layout,
                serialization,
                tokens_per_scale=(0,) * scale_count,
                cells_per_patch=(serialization.cells_per_brick,)
                * scale_count,
                scale_row_counts=scale_counts,
            )
        )
    rows = pack_field_metadata_rows(
        tuple(descriptors),
        device=coefficients.document_rms.device,
    )
    return rows, fixed_width_metadata_rvq_rows(
        rows,
        descriptor_width=descriptor_width,
    )


@dataclass(frozen=True, slots=True)
class SparseMultiLODDataModule:
    """Prepare only source-emitted sparse coefficient events."""

    source: SparseMultiLODProducer
    serialization: ImageCoefficientSerialization
    metadata_descriptor_width: int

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
        metadata_rows, metadata_rvq_rows = prepare_sparse_multilod_metadata(
            coefficients,
            serialization=self.serialization,
            descriptor_width=self.metadata_descriptor_width,
        )
        return PreparedSparseMultiLOD(
            coefficients=coefficients,
            event_tokens=prepare_sparse_event_tokens(coefficients),
            tree_route=sparse_tree_route_from_coefficients(coefficients),
            metadata_rows=metadata_rows,
            metadata_rvq_rows=metadata_rvq_rows,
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
    metadata_descriptor_width: int,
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
        serialization=serialization,
        metadata_descriptor_width=metadata_descriptor_width,
    )


def open_sparse_multilod_autoencoding_data_module(
    *,
    model_configuration: Mapping[str, object],
    data_configuration: Mapping[str, object],
    device: torch.device,
) -> SparseMultiLODDataModule:
    """Construct the sole open-depth source-to-model preparation path."""

    source_configuration = load_data_source_configuration(
        str(data_configuration["configuration"])
    )
    metadata_configuration = cast(
        Mapping[str, object],
        model_configuration["metadata_rvq"],
    )
    return open_sparse_multilod_data_module(
        str(source_configuration["source"]),
        config=source_configuration["config"],
        device=device,
        serialization=ImageCoefficientSerialization.from_mapping(
            model_configuration["coefficient_serialization"]
        ),
        metadata_descriptor_width=int(
            metadata_configuration["descriptor_width"]
        ),
    )


__all__ = [
    "PreparedSparseMultiLOD",
    "SparseMultiLODDataModule",
    "SparseMultiLODProducer",
    "SparseScaleSuccessorTargets",
    "open_sparse_multilod_data_module",
    "open_sparse_multilod_autoencoding_data_module",
    "prepare_sparse_successor_targets",
    "prepare_sparse_multilod_metadata",
]
