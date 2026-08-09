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
    SparseCoefficientCursor,
    SparseResidentCoefficientBatch,
    SparseResidentCoefficientCursor,
    transfer_sparse_coefficient_cursors,
)
from .sparse_frontier_sampling import (
    SampledSparseFrontier,
    SampledSparseFrontierBatch,
    SparseFrontierEstimator,
    SparseFrontierSamplingConfig,
    SparseFrontierSamplingTraceBatch,
)
from .sparse_frontier_tensor_program import (
    sample_sparse_frontier_tensor_program,
)
from .sparse_multilod import (
    PackedSparseCoefficientScale,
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


SparseMultiLODCursorProducer = Callable[
    [tuple[object, ...]],
    tuple[SparseCoefficientCursor, ...],
]

SPARSE_SCALE_NORMALIZATION_ROW_TAG = 4097
SPARSE_SCALE_NORMALIZATION_PHYSICAL_HEADER_VALUES = 4


class PreparedSparseMultiLOD(NamedTuple):
    """A execution operands plus the sparse corpus target."""

    execution_coefficients: SparseMultiLODBatch
    ground_truth_coefficients: SparseMultiLODBatch
    coefficient_tokens: SparseCoefficientTokenBatch
    ground_truth_tree_route: SparseTreeRoute
    source_execution: SparseTreeExecution
    metadata_rows: PackedFieldMetadataRows
    metadata_rvq_rows: PackedIntegerDescriptorRows
    log_relative_epsilon: torch.Tensor


class PreparedSampledSparseMultiLOD(NamedTuple):
    prepared: PreparedSparseMultiLOD
    frontier_traces: SparseFrontierSamplingTraceBatch


@torch.compile(fullgraph=True, dynamic=True)
def _scale_normalization_metadata_tensor_program(
    document_scale_input_scales: torch.Tensor,
    document_scale_counts: torch.Tensor,
    *,
    basis_width: int,
    quantization: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse the per-image normalization program fit into one device graph."""

    scale_count = document_scale_input_scales.shape[1]
    document_basis_counts = document_scale_counts.to(
        torch.int64
    ).clamp_max(basis_width)
    scale_ids = torch.arange(
        scale_count,
        dtype=torch.float32,
        device=document_scale_input_scales.device,
    )
    basis_ids = torch.arange(
        basis_width,
        dtype=torch.float32,
        device=document_scale_input_scales.device,
    )
    scale_valid = scale_ids[None] < document_scale_counts[:, None]
    basis_valid = basis_ids[None] < document_basis_counts[:, None]
    basis = torch.cos(
        math.pi
        * (scale_ids[None, :, None] + 0.5)
        * basis_ids[None, None, :]
        / document_scale_counts[:, None, None]
    )
    basis = basis * scale_valid[:, :, None].to(basis.dtype)
    log_scales = document_scale_input_scales.log2().to(torch.float32)
    series = torch.einsum("dsk,ds->dk", basis, log_scales)
    series = series / document_scale_counts[:, None]
    series = series * (
        basis_ids.ne(0).to(series.dtype) + 1.0
    )[None]
    quantized = torch.round(series * quantization).to(torch.int64)
    return quantized * basis_valid.to(torch.int64), document_basis_counts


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

    device = coefficients.document_rms.device
    quantization = 1 << scale_normalization_fractional_bits
    maximum_basis_count = (
        descriptor_width - SPARSE_SCALE_NORMALIZATION_PHYSICAL_HEADER_VALUES
    )
    document_count = coefficients.document_count
    scale_count = coefficient_tokens.document_scale_input_scales.shape[1]
    basis_width = min(scale_count, maximum_basis_count)
    document_scale_counts = torch.tensor(
        coefficients.document_scale_counts,
        dtype=torch.float32,
        device=device,
    )
    quantized, document_basis_counts = (
        _scale_normalization_metadata_tensor_program(
            coefficient_tokens.document_scale_input_scales,
            document_scale_counts,
            basis_width=basis_width,
            quantization=quantization,
        )
    )
    coordinates = torch.cat((
        torch.full(
            (document_count, 1),
            SPARSE_SCALE_NORMALIZATION_ROW_TAG,
            dtype=torch.int64,
            device=device,
        ),
        quantized,
    ), dim=-1)
    coordinate_counts = document_basis_counts + 1
    coordinate_slots = torch.arange(
        coordinates.shape[1], dtype=torch.int64, device=device
    )
    coordinate_valid = coordinate_slots[None] < coordinate_counts[:, None]
    row_offsets = torch.cat((
        coordinate_counts.new_zeros(1),
        coordinate_counts.cumsum(0),
    ))
    document_row_offsets = torch.arange(
        document_count + 1, dtype=torch.int64, device=device
    )
    rows = PackedFieldMetadataRows(
        values=coordinates[coordinate_valid],
        row_offsets=row_offsets,
        document_row_offsets=document_row_offsets,
    )
    physical_values = torch.zeros(
        document_count,
        descriptor_width,
        dtype=torch.int64,
        device=device,
    )
    physical_values[:, 0] = SPARSE_SCALE_NORMALIZATION_ROW_TAG
    physical_values[:, 2] = 1
    physical_values[:, 3] = document_basis_counts
    physical_values[:, 4 : 4 + basis_width] = quantized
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
) -> PreparedSparseMultiLOD:
    """Pack already executed sparse documents without opening a data source."""

    coefficients = pack_sparse_multilod_documents(documents)
    return prepare_sparse_multilod_batch(
        coefficients,
        serialization=serialization,
        metadata_descriptor_width=metadata_descriptor_width,
        scale_normalization_fractional_bits=(
            scale_normalization_fractional_bits
        ),
    )


def prepare_sparse_multilod_batch(
    coefficients: SparseMultiLODBatch,
    *,
    serialization: ImageCoefficientSerialization,
    metadata_descriptor_width: int,
    scale_normalization_fractional_bits: int,
    token_layout: SparseCoefficientTokenLayout | None = None,
    ground_truth_coefficients: SparseMultiLODBatch | None = None,
) -> PreparedSparseMultiLOD:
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
    ground_truth = (
        coefficients
        if ground_truth_coefficients is None
        else ground_truth_coefficients
    )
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
    return PreparedSparseMultiLOD(
        execution_coefficients=coefficients,
        ground_truth_coefficients=ground_truth,
        coefficient_tokens=coefficient_tokens,
        ground_truth_tree_route=sparse_tree_route_from_coefficients(
            ground_truth
        ),
        source_execution=source_execution,
        metadata_rows=metadata_rows,
        metadata_rvq_rows=metadata_rvq_rows,
        log_relative_epsilon=(
            ground_truth.log_relative_epsilon
            if ground_truth.log_relative_epsilon is not None
            else torch.tensor(
                coefficients.relative_epsilon,
                dtype=torch.float32,
                device=coefficients.document_rms.device,
            ).log()
        ),
    )


def _slice_offsets(
    offsets: torch.Tensor,
    start: int,
    stop: int,
    base: int,
) -> torch.Tensor:
    return offsets[start : stop + 1] - base


def _slice_prepared_sparse_multilod(
    prepared: PreparedSparseMultiLOD,
    *,
    document_start: int,
    document_stop: int,
    scale_row_prefixes: tuple[tuple[int, ...], ...],
    ground_truth_scale_row_prefixes: tuple[tuple[int, ...], ...],
    content_prefix: tuple[int, ...],
    metadata_value_prefix: tuple[int, ...],
) -> PreparedSparseMultiLOD:
    """Take a contiguous document view from one globally prepared batch."""

    coefficients = prepared.execution_coefficients
    tokens = prepared.coefficient_tokens
    scale_slices = tuple(
        slice(prefix[document_start], prefix[document_stop])
        for prefix in scale_row_prefixes
    )
    packed_scales = tuple(
        PackedSparseCoefficientScale(
            values=scale.values[row_slice],
            ordinals=scale.ordinals[row_slice],
            valid_counts=scale.valid_counts[row_slice],
            significant=scale.significant[row_slice],
            successor_masks=scale.successor_masks[row_slice],
            document_offsets=_slice_offsets(
                scale.document_offsets,
                document_start,
                document_stop,
                row_slice.start,
            ),
            document_row_counts=scale.document_row_counts[
                document_start:document_stop
            ],
            document_capacities=scale.document_capacities[
                document_start:document_stop
            ],
        )
        for scale, row_slice in zip(
            coefficients.scales, scale_slices, strict=True
        )
    )
    content_start = content_prefix[document_start]
    content_stop = content_prefix[document_stop]
    sliced_coefficients = SparseMultiLODBatch(
        scales=packed_scales,
        layouts=coefficients.layouts[document_start:document_stop],
        document_rms=coefficients.document_rms[document_start:document_stop],
        ground_truth_scale_squared_sums=(
            coefficients.ground_truth_scale_squared_sums[
                document_start:document_stop
            ]
        ),
        ground_truth_scale_valid_counts=(
            coefficients.ground_truth_scale_valid_counts[
                document_start:document_stop
            ]
        ),
        relative_epsilon=coefficients.relative_epsilon,
        source_parameters=coefficients.source_parameters[
            document_start:document_stop
        ],
        document_scale_counts=coefficients.document_scale_counts[
            document_start:document_stop
        ],
    )
    ground_truth = prepared.ground_truth_coefficients
    ground_truth_scale_slices = tuple(
        slice(prefix[document_start], prefix[document_stop])
        for prefix in ground_truth_scale_row_prefixes
    )
    ground_truth_scales = tuple(
        PackedSparseCoefficientScale(
            values=scale.values[row_slice],
            ordinals=scale.ordinals[row_slice],
            valid_counts=scale.valid_counts[row_slice],
            significant=scale.significant[row_slice],
            successor_masks=scale.successor_masks[row_slice],
            document_offsets=_slice_offsets(
                scale.document_offsets,
                document_start,
                document_stop,
                row_slice.start,
            ),
            document_row_counts=scale.document_row_counts[
                document_start:document_stop
            ],
            document_capacities=scale.document_capacities[
                document_start:document_stop
            ],
        )
        for scale, row_slice in zip(
            ground_truth.scales,
            ground_truth_scale_slices,
            strict=True,
        )
    )
    sliced_ground_truth = SparseMultiLODBatch(
        scales=ground_truth_scales,
        layouts=ground_truth.layouts[document_start:document_stop],
        document_rms=ground_truth.document_rms[document_start:document_stop],
        ground_truth_scale_squared_sums=(
            ground_truth.ground_truth_scale_squared_sums[
                document_start:document_stop
            ]
        ),
        ground_truth_scale_valid_counts=(
            ground_truth.ground_truth_scale_valid_counts[
                document_start:document_stop
            ]
        ),
        relative_epsilon=ground_truth.relative_epsilon,
        source_parameters=ground_truth.source_parameters[
            document_start:document_stop
        ],
        document_scale_counts=ground_truth.document_scale_counts[
            document_start:document_stop
        ],
    )
    sliced_tokens = SparseCoefficientTokenBatch(
        scale_values=tuple(
            value[row_slice]
            for value, row_slice in zip(
                tokens.scale_values, scale_slices, strict=True
            )
        ),
        scale_ordinals=tuple(
            value[row_slice]
            for value, row_slice in zip(
                tokens.scale_ordinals, scale_slices, strict=True
            )
        ),
        scale_successor_masks=tuple(
            value[row_slice]
            for value, row_slice in zip(
                tokens.scale_successor_masks, scale_slices, strict=True
            )
        ),
        scale_significant=tuple(
            value[row_slice]
            for value, row_slice in zip(
                tokens.scale_significant, scale_slices, strict=True
            )
        ),
        scale_input_scales=tuple(
            value[row_slice]
            for value, row_slice in zip(
                tokens.scale_input_scales, scale_slices, strict=True
            )
        ),
        document_scale_input_scales=tokens.document_scale_input_scales[
            document_start:document_stop
        ],
        scale_document_offsets=tuple(
            scale.document_offsets for scale in packed_scales
        ),
        content_document_offsets=_slice_offsets(
            tokens.content_document_offsets,
            document_start,
            document_stop,
            content_start,
        ),
        scale_sequence_indices=tuple(
            indices[row_slice]
            for indices, row_slice in zip(
                tokens.scale_sequence_indices, scale_slices, strict=True
            )
        ),
        sequence_index_base=content_start,
        sequence_scale_ids=tokens.sequence_scale_ids[
            content_start:content_stop
        ],
        sequence_ordinals=tokens.sequence_ordinals[
            content_start:content_stop
        ],
        document_scale_counts=tokens.document_scale_counts[
            document_start:document_stop
        ],
    )
    metadata_start = metadata_value_prefix[document_start]
    metadata_stop = metadata_value_prefix[document_stop]
    metadata = prepared.metadata_rows
    sliced_metadata = PackedFieldMetadataRows(
        values=metadata.values[metadata_start:metadata_stop],
        row_offsets=_slice_offsets(
            metadata.row_offsets,
            document_start,
            document_stop,
            metadata_start,
        ),
        document_row_offsets=_slice_offsets(
            metadata.document_row_offsets,
            document_start,
            document_stop,
            document_start,
        ),
    )
    ground_truth_route = prepared.ground_truth_tree_route
    sliced_ground_truth_route = SparseTreeRoute(
        scale_successor_masks=tuple(
            masks[row_slice]
            for masks, row_slice in zip(
                ground_truth_route.scale_successor_masks,
                ground_truth_scale_slices,
                strict=True,
            )
        ),
        scale_document_offsets=tuple(
            scale.document_offsets for scale in ground_truth_scales
        ),
        root_capacities=ground_truth_route.root_capacities[
            document_start:document_stop
        ],
    )
    return PreparedSparseMultiLOD(
        execution_coefficients=sliced_coefficients,
        ground_truth_coefficients=sliced_ground_truth,
        coefficient_tokens=sliced_tokens,
        ground_truth_tree_route=sliced_ground_truth_route,
        source_execution=SparseTreeExecution(
            scale_ordinals=sliced_tokens.scale_ordinals,
            scale_document_offsets=sliced_tokens.scale_document_offsets,
            content_document_offsets=sliced_tokens.content_document_offsets,
            scale_sequence_indices=sliced_tokens.scale_sequence_indices,
            sequence_index_base=sliced_tokens.sequence_index_base,
            sequence_scale_ids=sliced_tokens.sequence_scale_ids,
            sequence_ordinals=sliced_tokens.sequence_ordinals,
        ),
        metadata_rows=sliced_metadata,
        metadata_rvq_rows=PackedIntegerDescriptorRows(
            values=prepared.metadata_rvq_rows.values[
                document_start:document_stop
            ],
            document_row_offsets=_slice_offsets(
                prepared.metadata_rvq_rows.document_row_offsets,
                document_start,
                document_stop,
                document_start,
            ),
        ),
        log_relative_epsilon=prepared.log_relative_epsilon,
    )


def prepare_sparse_multilod_document_groups(
    document_groups: tuple[tuple[SparseMultiLODDocument, ...], ...],
    *,
    serialization: ImageCoefficientSerialization,
    metadata_descriptor_width: int,
    scale_normalization_fractional_bits: int,
) -> tuple[PreparedSparseMultiLOD, ...]:
    """Prepare one outer ragged batch once, then expose zero-copy groups."""

    documents = tuple(
        document for group in document_groups for document in group
    )
    prepared = prepare_sparse_multilod_documents(
        documents,
        serialization=serialization,
        metadata_descriptor_width=metadata_descriptor_width,
        scale_normalization_fractional_bits=(
            scale_normalization_fractional_bits
        ),
    )
    scale_count = len(prepared.execution_coefficients.scales)
    scale_row_prefixes = []
    ground_truth_scale_row_prefixes = []
    for scale in range(scale_count):
        prefix = [0]
        for document in documents:
            prefix.append(prefix[-1] + (
                document.scales[scale].row_count
                if scale < len(document.scales)
                else 0
            ))
        scale_row_prefixes.append(tuple(prefix))
        ground_truth_scale_row_prefixes.append(tuple(prefix))
    content_prefix = [0]
    metadata_value_prefix = [0]
    maximum_basis_count = (
        metadata_descriptor_width
        - SPARSE_SCALE_NORMALIZATION_PHYSICAL_HEADER_VALUES
    )
    for document in documents:
        content_prefix.append(content_prefix[-1] + document.row_count)
        metadata_value_prefix.append(
            metadata_value_prefix[-1]
            + 1
            + min(len(document.scales), maximum_basis_count)
        )
    results = []
    document_start = 0
    for group in document_groups:
        document_stop = document_start + len(group)
        results.append(_slice_prepared_sparse_multilod(
            prepared,
            document_start=document_start,
            document_stop=document_stop,
            scale_row_prefixes=tuple(scale_row_prefixes),
            ground_truth_scale_row_prefixes=tuple(
                ground_truth_scale_row_prefixes
            ),
            content_prefix=tuple(content_prefix),
            metadata_value_prefix=tuple(metadata_value_prefix),
        ))
        document_start = document_stop
    return tuple(results)


@dataclass(slots=True)
class SparseMultiLODDataModule:
    """Prepare only source-emitted sparse coefficient rows."""

    cursor_source: SparseMultiLODCursorProducer
    serialization: ImageCoefficientSerialization
    metadata_descriptor_width: int
    scale_normalization_fractional_bits: int

    def prepare_documents(
        self,
        documents: tuple[SparseMultiLODDocument, ...],
    ) -> PreparedSparseMultiLOD:
        """Pack already sampled sparse frontiers without reopening a source."""

        return prepare_sparse_multilod_documents(
            documents,
            serialization=self.serialization,
            metadata_descriptor_width=self.metadata_descriptor_width,
            scale_normalization_fractional_bits=(
                self.scale_normalization_fractional_bits
            ),
        )

    def prepare_document_groups(
        self,
        document_groups: tuple[tuple[SparseMultiLODDocument, ...], ...],
    ) -> tuple[PreparedSparseMultiLOD, ...]:
        return prepare_sparse_multilod_document_groups(
            document_groups,
            serialization=self.serialization,
            metadata_descriptor_width=self.metadata_descriptor_width,
            scale_normalization_fractional_bits=(
                self.scale_normalization_fractional_bits
            ),
        )

    def prepare_sampled_batch(
        self,
        sampled: SampledSparseFrontierBatch,
    ) -> PreparedSparseMultiLOD:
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

    def cursors(
        self,
        sample_keys: Sequence[object],
        *,
        maximum_scale_count: int | None = None,
    ) -> tuple[SparseCoefficientCursor, ...]:
        keys = tuple(
            CoefficientSampleKey(
                identity=sample_key,
                maximum_scale_count=maximum_scale_count,
            )
            for sample_key in sample_keys
        )
        return self.cursor_source(keys)

    def prepare_sampled_frontiers(
        self,
        sample_keys: Sequence[object],
        estimator: SparseFrontierEstimator,
        sampling: SparseFrontierSamplingConfig,
        *,
        estimator_perplexity: float | Sequence[float],
        device: torch.device | str,
        generator: torch.Generator | None = None,
    ) -> PreparedSampledSparseMultiLOD:
        """Sample cursors first, then pack only the executed coefficient rows."""

        disk_cursors = self.cursors(
            sample_keys,
            maximum_scale_count=sampling.maximum_scale_count,
        )
        cursors = transfer_sparse_coefficient_cursors(
            disk_cursors,
            device,
        )
        try:
            return self.prepare_sampled_frontiers_from_cursors(
                cursors,
                estimator,
                sampling,
                estimator_perplexity=estimator_perplexity,
                device=device,
                generator=generator,
            )
        finally:
            for cursor in cursors:
                cursor.close()

    def prepare_sampled_frontiers_from_cursors(
        self,
        cursors: Sequence[SparseResidentCoefficientCursor],
        estimator: SparseFrontierEstimator,
        sampling: SparseFrontierSamplingConfig,
        *,
        estimator_perplexity: float | Sequence[float],
        device: torch.device | str,
        generator: torch.Generator | None = None,
    ) -> PreparedSampledSparseMultiLOD:
        """Sample already coefficientified cursors into a model-ready pack."""

        sampled = self.sample_frontiers_from_cursors(
            cursors,
            estimator,
            sampling,
            estimator_perplexity=estimator_perplexity,
            device=device,
            generator=generator,
        )
        return PreparedSampledSparseMultiLOD(
            prepared=prepare_sparse_multilod_batch(
                sampled.execution_coefficients,
                serialization=self.serialization,
                metadata_descriptor_width=self.metadata_descriptor_width,
                scale_normalization_fractional_bits=(
                    self.scale_normalization_fractional_bits
                ),
                ground_truth_coefficients=(
                    sampled.ground_truth_coefficients
                ),
            ),
            frontier_traces=sampled.trace,
        )

    def sample_frontiers_from_cursors(
        self,
        cursors: Sequence[SparseResidentCoefficientCursor],
        estimator: SparseFrontierEstimator,
        sampling: SparseFrontierSamplingConfig,
        *,
        estimator_perplexity: float | Sequence[float],
        device: torch.device | str,
        generator: torch.Generator | None = None,
    ) -> SampledSparseFrontierBatch:
        """Return unpacked sampled documents for live-token batch planning."""

        if not cursors or cursors[0].batch is None:
            raise ValueError("frontier cursors require a resident tensor batch")
        resident = cursors[0].batch
        if any(cursor.batch is not resident for cursor in cursors):
            raise ValueError("frontier cursors must share one resident batch")
        return self.sample_frontiers_from_resident_batch(
            resident,
            estimator,
            sampling,
            estimator_perplexity=estimator_perplexity,
            device=device,
            generator=generator,
        )

    def sample_frontiers_from_resident_batch(
        self,
        resident: SparseResidentCoefficientBatch,
        estimator: SparseFrontierEstimator,
        sampling: SparseFrontierSamplingConfig,
        *,
        estimator_perplexity: float | Sequence[float],
        device: torch.device | str,
        generator: torch.Generator | None = None,
    ) -> SampledSparseFrontierBatch:
        return sample_sparse_frontier_tensor_program(
            resident,
            estimator,
            sampling,
            estimator_perplexity=estimator_perplexity,
            scale_normalization_fractional_bits=(
                self.scale_normalization_fractional_bits
            ),
            device=device,
            generator=generator,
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
    prepare_cursors = getattr(module, function_name)
    state = module.open_source(
        config=config,
        device=device,
        serialization=serialization,
    )
    return SparseMultiLODDataModule(
        cursor_source=partial(prepare_cursors, state),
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
    "PreparedSparseMultiLOD",
    "PreparedSampledSparseMultiLOD",
    "SparseMultiLODDataModule",
    "SparseMultiLODCursorProducer",
    "open_sparse_multilod_data_module",
    "open_sparse_multilod_autoencoding_data_module",
    "prepare_sparse_multilod_metadata",
    "prepare_sparse_multilod_document_groups",
    "prepare_sparse_multilod_documents",
    "sparse_scale_input_scales_from_metadata_rows",
]
