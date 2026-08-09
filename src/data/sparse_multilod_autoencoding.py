"""Data-module boundary for row-sparse spectral autoencoding."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from importlib import import_module
import math
from typing import NamedTuple, cast

import torch
from de_fault_transformer.integer_metadata_rvq import (
    PackedIntegerDescriptorRows,
)

from .field_document_metadata import (
    PackedFieldMetadataRows,
)
from .configuration import load_data_source_configuration
from .image_serialization import ImageCoefficientSerialization
from .source import CoefficientSampleKey
from .sparse_coefficient_store import (
    SparsePackedCoefficientHostBatch,
    pack_sparse_coefficient_documents,
)
from .sparse_frontier_sampling import (
    SampledSparseFrontierBatch,
)
from .sparse_metadata_triton import (
    prepare_sparse_normalization_metadata_tensors,
)
from .sparse_multilod import (
    SparseMultiLODBatch,
    SparseMultiLODDocument,
    SparseCoefficientTokenBatch,
    SparseCoefficientTokenLayout,
    SparseTreeRoute,
    SparseTreeExecution,
    pack_sparse_multilod_documents,
    prepare_sparse_coefficient_tokens,
    sparse_tree_route_from_coefficients,
)


SparseMultiLODDocumentProducer = Callable[
    [tuple[object, ...]],
    tuple[SparseMultiLODDocument, ...],
]

SPARSE_SCALE_NORMALIZATION_ROW_TAG = 4097
SPARSE_SCALE_NORMALIZATION_PHYSICAL_HEADER_VALUES = 4


class SparseCoefficientAutoencodingBatch(NamedTuple):
    """A execution operands plus the sparse corpus target."""

    execution_coefficients: SparseMultiLODBatch
    ground_truth_coefficients: SparseMultiLODBatch
    coefficient_tokens: SparseCoefficientTokenBatch
    ground_truth_tree_route: SparseTreeRoute
    source_execution: SparseTreeExecution
    metadata_rows: PackedFieldMetadataRows
    metadata_rvq_rows: PackedIntegerDescriptorRows
    log_relative_epsilon: torch.Tensor


class SparseMultiLODCorpusInitialization(NamedTuple):
    """Corpus statistics needed before the first sparse model execution."""

    successor_mask_counts: torch.Tensor
    log_relative_epsilon: torch.Tensor
    metadata_rvq_rows: PackedIntegerDescriptorRows


def prepare_sparse_multilod_metadata(
    coefficients: SparseMultiLODBatch,
    coefficient_tokens: SparseCoefficientTokenBatch,
    *,
    serialization: ImageCoefficientSerialization,
    descriptor_width: int,
    scale_normalization_fractional_bits: int,
) -> tuple[PackedFieldMetadataRows, PackedIntegerDescriptorRows]:
    """Describe only per-image scale statistics absent from the model schema.

    The route already contains the entire sparse tree, while transform,
    channel, brick, and ordering semantics are fixed by this codec instance.
    Repeating that constant schema as per-image RVQ rows made metadata length
    proportional to schema node count. One high-dimensional row now describes
    the entire log-normalization function as a cosine series. The series is
    exact while scale count fits its basis and remains one learned RVQ row at
    arbitrary depth.
    """

    del serialization

    document_scale_counts = coefficients.document_scale_counts_tensor
    (
        logical_values,
        row_offsets,
        document_row_offsets,
        physical_values,
    ) = prepare_sparse_normalization_metadata_tensors(
        coefficient_tokens.document_scale_input_scales,
        document_scale_counts,
        document_scale_count_values=coefficients.document_scale_counts,
        descriptor_width=descriptor_width,
        row_tag=SPARSE_SCALE_NORMALIZATION_ROW_TAG,
        fractional_bits=scale_normalization_fractional_bits,
    )
    rows = PackedFieldMetadataRows(
        values=logical_values,
        row_offsets=row_offsets,
        document_row_offsets=document_row_offsets,
    )
    return rows, PackedIntegerDescriptorRows(
        values=physical_values,
        document_row_offsets=document_row_offsets,
    )


def sparse_scale_input_scales_from_metadata_rows(
    rows: PackedIntegerDescriptorRows,
    *,
    document_scale_counts: tuple[int, ...] | torch.Tensor,
    scale_count: int,
    fractional_bits: int,
) -> torch.Tensor:
    """Interpret every learned row as a bounded normalization program.

    Sparse multi-LOD metadata has exactly one physical RVQ row per document.
    Exact public geometry supplies only the program domain; the learned values
    remain free to make normalization errors that reconstruction can train.
    """

    values = rows.values
    basis_slots = torch.arange(
        rows.values.shape[1]
        - SPARSE_SCALE_NORMALIZATION_PHYSICAL_HEADER_VALUES,
        dtype=torch.int64,
        device=rows.values.device,
    )
    coefficients = values[:, 4:].to(torch.float32) / float(
        1 << fractional_bits
    )
    scale_counts = (
        document_scale_counts.to(device=values.device, dtype=torch.int64)
        if isinstance(document_scale_counts, torch.Tensor)
        else torch.tensor(
            document_scale_counts,
            dtype=torch.int64,
            device=values.device,
        )
    )
    document_basis_counts = scale_counts.clamp_max(basis_slots.shape[0])
    coefficients = coefficients * basis_slots[None, :].lt(
        document_basis_counts[:, None]
    ).to(coefficients.dtype)
    scale_slots = torch.arange(
        scale_count,
        dtype=torch.float32,
        device=rows.values.device,
    )
    scale_counts = scale_counts.to(torch.float32)
    basis = torch.cos(
        math.pi
        * (scale_slots[None, :, None] + 0.5)
        * basis_slots.to(torch.float32)[None, None, :]
        / scale_counts[:, None, None]
    )
    reconstructed = torch.einsum("nsk,nk->ns", basis, coefficients)
    reconstructed = reconstructed * scale_slots[None, :].lt(
        scale_counts[:, None]
    ).to(reconstructed.dtype)
    return torch.exp2(reconstructed)


def prepare_sparse_multilod_documents(
    documents: tuple[SparseMultiLODDocument, ...],
    *,
    serialization: ImageCoefficientSerialization,
    metadata_descriptor_width: int,
    scale_normalization_fractional_bits: int,
) -> SparseCoefficientAutoencodingBatch:
    """Pack already executed sparse documents without opening a data source."""

    coefficients = pack_sparse_multilod_documents(documents)
    return prepare_sparse_multilod_batch(
        coefficients,
        serialization=serialization,
        metadata_descriptor_width=metadata_descriptor_width,
        scale_normalization_fractional_bits=(
            scale_normalization_fractional_bits
        ),
        ground_truth_coefficients=coefficients,
    )


def prepare_sparse_multilod_batch(
    coefficients: SparseMultiLODBatch,
    *,
    serialization: ImageCoefficientSerialization,
    metadata_descriptor_width: int,
    scale_normalization_fractional_bits: int,
    ground_truth_coefficients: SparseMultiLODBatch,
    token_layout: SparseCoefficientTokenLayout | None = None,
) -> SparseCoefficientAutoencodingBatch:
    """Frame an already packed sampler batch without reconstructing documents."""

    coefficient_tokens = prepare_sparse_coefficient_tokens(
        coefficients,
        scale_normalization_fractional_bits=(
            scale_normalization_fractional_bits
        ),
        layout=token_layout,
    )
    metadata_rows, metadata_rvq_rows = prepare_sparse_multilod_metadata(
        coefficients,
        coefficient_tokens,
        serialization=serialization,
        descriptor_width=metadata_descriptor_width,
        scale_normalization_fractional_bits=(
            scale_normalization_fractional_bits
        ),
    )
    ground_truth = ground_truth_coefficients
    source_execution = SparseTreeExecution(
        scale_ordinals=coefficient_tokens.scale_ordinals,
        scale_document_offsets=coefficient_tokens.scale_document_offsets,
        content_document_offsets=(
            coefficient_tokens.content_document_offsets
        ),
        scale_sequence_indices=coefficient_tokens.scale_sequence_indices,
        sequence_index_base=coefficient_tokens.sequence_index_base,
        sequence_scale_ids=coefficient_tokens.sequence_scale_ids,
        sequence_ordinals=coefficient_tokens.sequence_ordinals,
    )
    return SparseCoefficientAutoencodingBatch(
        execution_coefficients=coefficients,
        ground_truth_coefficients=ground_truth,
        coefficient_tokens=coefficient_tokens,
        ground_truth_tree_route=sparse_tree_route_from_coefficients(
            ground_truth
        ),
        source_execution=source_execution,
        metadata_rows=metadata_rows,
        metadata_rvq_rows=metadata_rvq_rows,
        log_relative_epsilon=ground_truth.log_relative_epsilon,
    )


@dataclass(slots=True)
class SparseMultiLODDataModule:
    """Prepare only source-emitted sparse coefficient rows."""

    document_source: SparseMultiLODDocumentProducer
    serialization: ImageCoefficientSerialization
    metadata_descriptor_width: int
    scale_normalization_fractional_bits: int

    def prepare_documents(
        self,
        documents: tuple[SparseMultiLODDocument, ...],
    ) -> SparseCoefficientAutoencodingBatch:
        """Pack already sampled sparse frontiers without reopening a source."""

        return prepare_sparse_multilod_documents(
            documents,
            serialization=self.serialization,
            metadata_descriptor_width=self.metadata_descriptor_width,
            scale_normalization_fractional_bits=(
                self.scale_normalization_fractional_bits
            ),
        )

    def prepare_sampled_batch(
        self,
        sampled: SampledSparseFrontierBatch,
    ) -> SparseCoefficientAutoencodingBatch:
        """Frame one configured physical microbatch as one ragged sequence."""

        return prepare_sparse_multilod_batch(
            sampled.execution_coefficients,
            serialization=self.serialization,
            metadata_descriptor_width=self.metadata_descriptor_width,
            scale_normalization_fractional_bits=(
                self.scale_normalization_fractional_bits
            ),
            token_layout=sampled.token_layout,
            ground_truth_coefficients=sampled.ground_truth_coefficients,
        )

    def prepare_corpus_initialization(
        self,
        sample_keys: Sequence[object],
        *,
        maximum_scale_count: int,
        device: torch.device | str,
    ) -> SparseMultiLODCorpusInitialization:
        """Measure the admitted corpus tree without invoking an estimator."""

        documents = self.documents(
            sample_keys,
            maximum_scale_count=maximum_scale_count,
        )
        if not documents:
            raise ValueError("corpus initialization requires at least one sample")
        target = torch.device(device)
        host_batch = pack_sparse_coefficient_documents(
            documents,
            pin_memory=target.type == "cuda",
        )
        resident = host_batch.resident_batch(target)
        coefficients = resident.ground_truth_batch(
            maximum_scale_count=maximum_scale_count,
        )
        prepared = prepare_sparse_multilod_batch(
            coefficients,
            serialization=self.serialization,
            metadata_descriptor_width=self.metadata_descriptor_width,
            scale_normalization_fractional_bits=(
                self.scale_normalization_fractional_bits
            ),
            ground_truth_coefficients=coefficients,
        )
        masks = torch.cat(tuple(
            scale.successor_masks for scale in coefficients.scales
        )).to(torch.int64)
        return SparseMultiLODCorpusInitialization(
            successor_mask_counts=torch.bincount(masks, minlength=16),
            log_relative_epsilon=prepared.log_relative_epsilon,
            metadata_rvq_rows=prepared.metadata_rvq_rows,
        )

    def documents(
        self,
        sample_keys: Sequence[object],
        *,
        maximum_scale_count: int | None = None,
    ) -> tuple[SparseMultiLODDocument, ...]:
        keys = tuple(
            CoefficientSampleKey(
                identity=sample_key,
                maximum_scale_count=maximum_scale_count,
            )
            for sample_key in sample_keys
        )
        return self.document_source(keys)

    def host_batch(
        self,
        sample_keys: Sequence[object],
        *,
        maximum_scale_count: int | None = None,
        pin_memory: bool,
    ) -> SparsePackedCoefficientHostBatch:
        """Publish one final tensor pack without cursor or IPC reconstruction."""

        return pack_sparse_coefficient_documents(
            self.documents(
                sample_keys,
                maximum_scale_count=maximum_scale_count,
            ),
            pin_memory=pin_memory,
        )

def open_sparse_multilod_data_module(
    reference: str,
    *,
    config: object,
    device: torch.device,
    serialization: ImageCoefficientSerialization,
    metadata_descriptor_width: int,
    scale_normalization_fractional_bits: int,
) -> SparseMultiLODDataModule:
    """Bind one sparse coefficient producer without a dense adapter."""

    module_name, function_name = reference.rsplit(":", 1)
    module = import_module(module_name)
    prepare_documents = getattr(module, function_name)
    state = module.open_source(
        config=config,
        device=device,
        serialization=serialization,
    )
    return SparseMultiLODDataModule(
        document_source=partial(prepare_documents, state),
        serialization=serialization,
        metadata_descriptor_width=metadata_descriptor_width,
        scale_normalization_fractional_bits=(
            scale_normalization_fractional_bits
        ),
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
    sparse_configuration = cast(
        Mapping[str, object],
        model_configuration["sparse_multilod"],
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
        scale_normalization_fractional_bits=int(
            sparse_configuration["scale_normalization_fractional_bits"]
        ),
    )


__all__ = [
    "SparseCoefficientAutoencodingBatch",
    "SparseMultiLODCorpusInitialization",
    "SparseMultiLODDataModule",
    "SparseMultiLODDocumentProducer",
    "open_sparse_multilod_data_module",
    "open_sparse_multilod_autoencoding_data_module",
    "prepare_sparse_multilod_metadata",
    "prepare_sparse_multilod_documents",
    "sparse_scale_input_scales_from_metadata_rows",
]
