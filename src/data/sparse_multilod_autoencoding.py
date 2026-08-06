"""Data-module boundary for event-sparse spectral autoencoding."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from importlib import import_module
from typing import NamedTuple, cast

import torch
from de_fault_transformer.integer_metadata_rvq import (
    PackedIntegerDescriptorRows,
)

from .field_document_metadata import (
    PackedFieldMetadataRows,
    canonical_field_metadata_rows,
    fixed_width_metadata_rvq_rows,
)
from .configuration import load_data_source_configuration
from .image_serialization import ImageCoefficientSerialization
from .spectral_autoencoding import (
    field_document_descriptor_from_coefficient_layout,
)
from .source import CoefficientSampleKey
from .sparse_coefficient_store import (
    SparseCoefficientCursor,
    SparseDocumentCursor,
)
from .sparse_frontier_sampling import (
    SampledSparseFrontier,
    SparseFrontierEstimator,
    SparseFrontierSamplingConfig,
    SparseFrontierSamplingTrace,
    sample_sparse_frontiers,
)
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
SparseMultiLODCursorProducer = Callable[
    [tuple[object, ...]],
    tuple[SparseCoefficientCursor, ...],
]

SPARSE_SCALE_NORMALIZATION_ROW_TAG = 4097
SPARSE_SCALE_NORMALIZATION_VALUES_PER_ROW = 16
SPARSE_TREE_EVENT_EXTENT_SEMANTIC = 2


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
    log_relative_epsilon: torch.Tensor


class PreparedSampledSparseMultiLOD(NamedTuple):
    prepared: PreparedSparseMultiLOD
    frontier_traces: tuple[SparseFrontierSamplingTrace, ...]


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
    event_tokens: SparseEventTokenBatch,
    *,
    serialization: ImageCoefficientSerialization,
    descriptor_width: int,
    scale_normalization_fractional_bits: int,
) -> tuple[PackedFieldMetadataRows, PackedIntegerDescriptorRows]:
    """Describe literal geometry and sparse event extents, never capacities."""

    descriptors = []
    for layout in coefficients.layouts:
        # The generic dense descriptor stores one patch width, row extent,
        # and token budget per scale.  Sparse multi-LOD has one shared detail
        # brick grammar and its exact route already supplies every per-scale
        # event extent.  Repeating those extents here both duplicates the route
        # and shifts the following literal serialization coordinates whenever
        # a curriculum scale is admitted, turning one scalar change into a
        # large exact-RVQ residual.  Keep this semantic frame depth-stable:
        # one physical brick grammar and no duplicated event-count or token
        # budget. Active depth and causal scale normalization stay in the
        # extension rows below.
        descriptor = field_document_descriptor_from_coefficient_layout(
            layout,
            serialization,
            tokens_per_scale=(),
            cells_per_patch=(serialization.cells_per_brick,),
            scale_row_counts=(),
        )
        descriptors.append(replace(
            descriptor,
            streams=(
                replace(
                    descriptor.streams[0],
                    extent_semantic_identifier=(
                        SPARSE_TREE_EVENT_EXTENT_SEMANTIC
                    ),
                ),
            ),
        ))

    device = coefficients.document_rms.device
    scale_count = len(coefficients.scales)
    quantization = 1 << scale_normalization_fractional_bits
    quantized = torch.round(
        event_tokens.document_scale_input_scales.log2() * quantization
    ).to(torch.int64)
    value_parts = []
    row_offsets = [0]
    document_row_offsets = [0]
    for document, descriptor in enumerate(descriptors):
        base_rows = canonical_field_metadata_rows(descriptor)
        for row in base_rows:
            coordinates = torch.tensor(
                row.coordinates,
                dtype=torch.int64,
                device=device,
            )
            value_parts.append(coordinates)
            row_offsets.append(row_offsets[-1] + coordinates.shape[0])
        for start in range(
            0,
            scale_count,
            SPARSE_SCALE_NORMALIZATION_VALUES_PER_ROW,
        ):
            stop = min(
                start + SPARSE_SCALE_NORMALIZATION_VALUES_PER_ROW,
                scale_count,
            )
            header = torch.tensor(
                (
                    SPARSE_SCALE_NORMALIZATION_ROW_TAG,
                    start,
                    stop - start,
                    scale_normalization_fractional_bits,
                    scale_count,
                    coefficients.scales[0].document_capacities[document],
                ),
                dtype=torch.int64,
                device=device,
            )
            coordinates = torch.cat(
                (header, quantized[document, start:stop])
            )
            value_parts.append(coordinates)
            row_offsets.append(row_offsets[-1] + coordinates.shape[0])
        document_row_offsets.append(
            document_row_offsets[-1]
            + len(base_rows)
            + (scale_count + SPARSE_SCALE_NORMALIZATION_VALUES_PER_ROW - 1)
            // SPARSE_SCALE_NORMALIZATION_VALUES_PER_ROW
        )
    rows = PackedFieldMetadataRows(
        values=torch.cat(tuple(value_parts)),
        row_offsets=torch.tensor(
            row_offsets,
            dtype=torch.int64,
            device=device,
        ),
        document_row_offsets=torch.tensor(
            document_row_offsets,
            dtype=torch.int64,
            device=device,
        ),
    )
    return rows, fixed_width_metadata_rvq_rows(
        rows,
        descriptor_width=descriptor_width,
    )


def sparse_scale_input_scales_from_metadata_rows(
    rows: PackedIntegerDescriptorRows,
    *,
    scale_count: int,
) -> tuple[torch.Tensor, tuple[int, ...], int]:
    """Recover public log-quantized scale statistics without a side channel."""

    row_counts = rows.document_row_offsets.diff().to(torch.int64)
    document_ids = torch.repeat_interleave(
        torch.arange(
            row_counts.shape[0],
            dtype=torch.int64,
            device=rows.values.device,
        ),
        row_counts,
        output_size=rows.values.shape[0],
    )
    selected = rows.values[:, 0].eq(SPARSE_SCALE_NORMALIZATION_ROW_TAG)
    values = rows.values[selected]
    selected_documents = document_ids[selected]
    starts = values[:, 4]
    counts = values[:, 5]
    fractional_bits = values[:, 6]
    slots = torch.arange(
        SPARSE_SCALE_NORMALIZATION_VALUES_PER_ROW,
        dtype=torch.int64,
        device=rows.values.device,
    )
    active = slots[None, :].lt(counts[:, None])
    destinations = (
        selected_documents[:, None] * scale_count
        + starts[:, None]
        + slots[None, :]
    )[active]
    quantized = values[
        :,
        9 : 9 + SPARSE_SCALE_NORMALIZATION_VALUES_PER_ROW,
    ][active]
    divisors = (
        torch.ones_like(fractional_bits) << fractional_bits
    )[:, None].expand(
        -1,
        SPARSE_SCALE_NORMALIZATION_VALUES_PER_ROW,
    )[active]
    flattened = torch.zeros(
        row_counts.shape[0] * scale_count,
        dtype=torch.float32,
        device=rows.values.device,
    ).index_copy(
        0,
        destinations,
        quantized.to(torch.float32) / divisors.to(torch.float32),
    )
    first_rows = starts.eq(0)
    root_capacities = torch.zeros(
        row_counts.shape[0],
        dtype=torch.int64,
        device=rows.values.device,
    ).index_copy(
        0,
        selected_documents[first_rows],
        values[first_rows, 8],
    )
    active_scale_count = int(values[first_rows, 7].max())
    return (
        torch.exp2(flattened.reshape(row_counts.shape[0], scale_count)),
        tuple(int(value) for value in root_capacities),
        active_scale_count,
    )


@dataclass(frozen=True, slots=True)
class SparseMultiLODDataModule:
    """Prepare only source-emitted sparse coefficient events."""

    source: SparseMultiLODProducer
    serialization: ImageCoefficientSerialization
    metadata_descriptor_width: int
    scale_normalization_fractional_bits: int
    cursor_source: SparseMultiLODCursorProducer | None = None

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
        return self.prepare_documents(documents)

    def prepare_documents(
        self,
        documents: tuple[SparseMultiLODDocument, ...],
    ) -> PreparedSparseMultiLOD:
        """Pack already sampled sparse frontiers without reopening a source."""

        coefficients = pack_sparse_multilod_documents(documents)
        event_tokens = prepare_sparse_event_tokens(
            coefficients,
            scale_normalization_fractional_bits=(
                self.scale_normalization_fractional_bits
            ),
        )
        metadata_rows, metadata_rvq_rows = prepare_sparse_multilod_metadata(
            coefficients,
            event_tokens,
            serialization=self.serialization,
            descriptor_width=self.metadata_descriptor_width,
            scale_normalization_fractional_bits=(
                self.scale_normalization_fractional_bits
            ),
        )
        return PreparedSparseMultiLOD(
            coefficients=coefficients,
            event_tokens=event_tokens,
            tree_route=sparse_tree_route_from_coefficients(coefficients),
            metadata_rows=metadata_rows,
            metadata_rvq_rows=metadata_rvq_rows,
            log_relative_epsilon=torch.tensor(
                coefficients.relative_epsilon,
                dtype=torch.float32,
                device=coefficients.document_rms.device,
            ).log(),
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
        if self.cursor_source is not None:
            return self.cursor_source(keys)
        return tuple(
            SparseDocumentCursor(document) for document in self.source(keys)
        )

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

        cursors = self.cursors(
            sample_keys,
            maximum_scale_count=sampling.maximum_scale_count,
        )
        return self.prepare_sampled_frontiers_from_cursors(
            cursors,
            estimator,
            sampling,
            estimator_perplexity=estimator_perplexity,
            device=device,
            generator=generator,
        )

    def prepare_sampled_frontiers_from_cursors(
        self,
        cursors: Sequence[SparseCoefficientCursor],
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
            prepared=self.prepare_documents(
                tuple(frontier.document for frontier in sampled)
            ),
            frontier_traces=tuple(frontier.trace for frontier in sampled),
        )

    def sample_frontiers_from_cursors(
        self,
        cursors: Sequence[SparseCoefficientCursor],
        estimator: SparseFrontierEstimator,
        sampling: SparseFrontierSamplingConfig,
        *,
        estimator_perplexity: float | Sequence[float],
        device: torch.device | str,
        generator: torch.Generator | None = None,
    ) -> tuple[SampledSparseFrontier, ...]:
        """Return unpacked sampled documents for live-token batch planning."""

        return sample_sparse_frontiers(
            cursors,
            estimator,
            sampling,
            estimator_perplexity=estimator_perplexity,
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
    prepare = getattr(module, function_name)
    state = module.open_source(
        config=config,
        device=device,
        serialization=serialization,
    )
    return SparseMultiLODDataModule(
        source=partial(prepare, state),
        cursor_source=(
            partial(getattr(module, "prepare_cursors"), state)
            if hasattr(module, "prepare_cursors")
            else None
        ),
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
    "SparseMultiLODProducer",
    "SparseScaleSuccessorTargets",
    "open_sparse_multilod_data_module",
    "open_sparse_multilod_autoencoding_data_module",
    "prepare_sparse_successor_targets",
    "prepare_sparse_multilod_metadata",
    "sparse_scale_input_scales_from_metadata_rows",
]
