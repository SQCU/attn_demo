"""Data-module boundary for row-sparse spectral autoencoding."""

from collections.abc import Mapping
from dataclasses import dataclass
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
from .analytic_sparse_haar import PackedSparseHaarCoefficients
from .image_serialization import ImageCoefficientSerialization
from .sparse_metadata_triton import (
    prepare_sparse_normalization_metadata_tensors,
)
from .sparse_multilod import (
    SparseCoefficientTokenBatch,
    SparseCoefficientTokenLayout,
    SparseTreeRoute,
    SparseTreeExecution,
    prepare_sparse_coefficient_tokens,
    sparse_tree_route_from_coefficients,
)
from .sparse_tree_statistics import sparse_tree_law_from_packed
from .sources.analytic_sparse_multilod import (
    AnalyticSparseMultiLODSource,
    StagedAnalyticSparseBatch,
    acquire_batch as acquire_analytic_sparse_batch,
    open_source as open_analytic_sparse_source,
    release_batch as release_analytic_sparse_batch,
    retire_batch as retire_analytic_sparse_batch,
    stage_batch as stage_analytic_sparse_batch,
)


SPARSE_SCALE_NORMALIZATION_ROW_TAG = 4097
SPARSE_SCALE_NORMALIZATION_PHYSICAL_HEADER_VALUES = 4


class SparseCoefficientAutoencodingBatch(NamedTuple):
    """A execution operands plus the sparse corpus target."""

    execution_coefficients: PackedSparseHaarCoefficients
    ground_truth_coefficients: PackedSparseHaarCoefficients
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
    coefficients: PackedSparseHaarCoefficients,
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

    document_scale_counts = coefficients.document_scale_counts
    (
        logical_values,
        row_offsets,
        document_row_offsets,
        physical_values,
    ) = prepare_sparse_normalization_metadata_tensors(
        coefficient_tokens.document_scale_input_scales,
        document_scale_counts,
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
    document_scale_counts: torch.Tensor,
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
    scale_counts = document_scale_counts.to(
        device=values.device, dtype=torch.int64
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


def prepare_sparse_multilod_batch(
    coefficients: PackedSparseHaarCoefficients,
    *,
    serialization: ImageCoefficientSerialization,
    metadata_descriptor_width: int,
    scale_normalization_fractional_bits: int,
    ground_truth_coefficients: PackedSparseHaarCoefficients,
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
        document_ids=coefficient_tokens.document_ids,
        scale_ids=coefficient_tokens.scale_ids,
        ordinals=coefficient_tokens.ordinals,
        logical_row_count=coefficient_tokens.logical_row_count,
        scale_offsets=coefficients.scale_offsets,
        scale_document_offsets=coefficient_tokens.scale_document_offsets,
        content_document_offsets=(
            coefficient_tokens.content_document_offsets
        ),
        source_to_sequence=coefficient_tokens.source_to_sequence,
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
    """Bind device sample identities to one flat sparse tensor publication."""

    source: AnalyticSparseMultiLODSource
    serialization: ImageCoefficientSerialization
    metadata_descriptor_width: int
    scale_normalization_fractional_bits: int

    def prepare_ground_truth_batch(
        self,
        coefficients: PackedSparseHaarCoefficients,
        *,
        token_layout: SparseCoefficientTokenLayout | None = None,
    ) -> SparseCoefficientAutoencodingBatch:
        """Frame one GT publication as both execution and supervision.

        The returned batch borrows the source publication's tensor slabs.  It
        neither samples an alternate route nor copies coefficient storage.
        """

        return prepare_sparse_multilod_batch(
            coefficients,
            serialization=self.serialization,
            metadata_descriptor_width=self.metadata_descriptor_width,
            scale_normalization_fractional_bits=(
                self.scale_normalization_fractional_bits
            ),
            token_layout=token_layout,
            ground_truth_coefficients=coefficients,
        )

    def acquire_coefficient_program(
        self,
        document_count: int,
    ) -> StagedAnalyticSparseBatch | None:
        """Borrow one source-owned identity and tensor-program slot."""

        return acquire_analytic_sparse_batch(self.source, document_count)

    def stage_coefficient_program(
        self,
        staged: StagedAnalyticSparseBatch,
        maximum_scale_count: int,
    ) -> None:
        stage_analytic_sparse_batch(
            self.source, staged, maximum_scale_count
        )

    def retire_coefficient_program(
        self,
        staged: StagedAnalyticSparseBatch,
    ) -> PackedSparseHaarCoefficients | None:
        return retire_analytic_sparse_batch(self.source, staged)

    def release_coefficient_program(
        self,
        staged: StagedAnalyticSparseBatch,
        consumer_stream: torch.cuda.Stream,
    ) -> None:
        release_analytic_sparse_batch(
            self.source, staged, consumer_stream
        )

    def prepare_corpus_initialization(
        self,
        coefficients: PackedSparseHaarCoefficients,
    ) -> SparseMultiLODCorpusInitialization:
        """Derive initialization statistics from the flat resident program."""

        squared = coefficients.ground_truth_scale_squared_sums
        valid = coefficients.ground_truth_scale_valid_counts.to(
            squared.dtype
        )
        input_scales = torch.where(
            valid.gt(0) & squared.gt(0),
            (valid / squared.clamp_min(
                torch.finfo(squared.dtype).tiny
            )).sqrt(),
            torch.ones_like(squared),
        )
        _logical, _rows, document_rows, physical = (
            prepare_sparse_normalization_metadata_tensors(
                input_scales,
                coefficients.document_scale_counts,
                descriptor_width=self.metadata_descriptor_width,
                row_tag=SPARSE_SCALE_NORMALIZATION_ROW_TAG,
                fractional_bits=self.scale_normalization_fractional_bits,
            )
        )
        return SparseMultiLODCorpusInitialization(
            successor_mask_counts=(
                sparse_tree_law_from_packed(
                    coefficients
                ).successor_mask_counts
            ),
            log_relative_epsilon=coefficients.log_relative_epsilon,
            metadata_rvq_rows=PackedIntegerDescriptorRows(
                values=physical,
                document_row_offsets=document_rows,
            ),
        )

def open_sparse_multilod_data_module(
    *,
    config: object,
    device: torch.device,
    serialization: ImageCoefficientSerialization,
    metadata_descriptor_width: int,
    scale_normalization_fractional_bits: int,
) -> SparseMultiLODDataModule:
    """Bind one sparse coefficient producer without a dense adapter."""

    state = open_analytic_sparse_source(
        config=config,
        device=device,
        serialization=serialization,
    )
    return SparseMultiLODDataModule(
        source=state,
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
    "open_sparse_multilod_data_module",
    "open_sparse_multilod_autoencoding_data_module",
    "prepare_sparse_multilod_metadata",
    "sparse_scale_input_scales_from_metadata_rows",
]
