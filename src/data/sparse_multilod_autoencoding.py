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
    fixed_width_metadata_rvq_rows,
)
from .configuration import load_data_source_configuration
from .image_serialization import ImageCoefficientSerialization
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
    SparseCoefficientTokenBatch,
    SparseTreeRoute,
    implicit_negative_child_ordinals,
    pack_sparse_multilod_documents,
    prepare_sparse_coefficient_tokens,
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
SPARSE_SCALE_NORMALIZATION_PHYSICAL_HEADER_VALUES = 9


class SparseScaleSuccessorTargets(NamedTuple):
    """Successor supervision only for visited sparse rows."""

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
    coefficient_tokens: SparseCoefficientTokenBatch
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
    """Expose row masks and implicit negatives without dense destinations."""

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
    value_parts = []
    row_offsets = [0]
    document_row_offsets = [0]
    for document in range(coefficients.document_count):
        document_scale_count = coefficients.document_scale_counts[document]
        basis_count = min(document_scale_count, maximum_basis_count)
        scale_ids = torch.arange(
            document_scale_count,
            dtype=torch.float32,
            device=device,
        )
        basis_ids = torch.arange(
            basis_count,
            dtype=torch.float32,
            device=device,
        )
        basis = torch.cos(
            math.pi
            * (scale_ids[:, None] + 0.5)
            * basis_ids[None, :]
            / document_scale_count
        )
        log_scales = coefficient_tokens.document_scale_input_scales[
            document, :document_scale_count
        ].log2().to(torch.float32)
        coefficients_for_document = (
            log_scales[:, None] * basis
        ).mean(dim=0)
        coefficients_for_document[1:].mul_(2.0)
        quantized = torch.round(
            coefficients_for_document * quantization
        ).to(torch.int64)
        header = torch.tensor(
            (
                SPARSE_SCALE_NORMALIZATION_ROW_TAG,
                0,
                basis_count,
                scale_normalization_fractional_bits,
                document_scale_count,
                coefficients.scales[0].document_capacities[document],
            ),
            dtype=torch.int64,
            device=device,
        )
        coordinates = torch.cat((header, quantized))
        value_parts.append(coordinates)
        row_offsets.append(row_offsets[-1] + coordinates.shape[0])
        document_row_offsets.append(document_row_offsets[-1] + 1)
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
    execution_scale_count: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
    basis_slots = torch.arange(
        rows.values.shape[1]
        - SPARSE_SCALE_NORMALIZATION_PHYSICAL_HEADER_VALUES,
        dtype=torch.int64,
        device=rows.values.device,
    )
    first_rows = starts.eq(0)
    document_scale_counts_tensor = torch.zeros(
        row_counts.shape[0],
        dtype=torch.int64,
        device=rows.values.device,
    ).index_copy(
        0,
        selected_documents[first_rows],
        values[first_rows, 7],
    )
    scale_count = (
        int(document_scale_counts_tensor.max())
        if execution_scale_count is None
        else int(execution_scale_count)
    )
    coefficients = values[:, 9:].to(torch.float32) / (
        torch.ones_like(fractional_bits) << fractional_bits
    ).to(torch.float32)[:, None]
    coefficients = coefficients * basis_slots[None, :].lt(
        counts[:, None]
    ).to(coefficients.dtype)
    scale_slots = torch.arange(
        scale_count,
        dtype=torch.float32,
        device=rows.values.device,
    )
    scale_counts = values[:, 7].to(torch.float32)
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
    log_scales = torch.zeros(
        row_counts.shape[0],
        scale_count,
        dtype=torch.float32,
        device=rows.values.device,
    ).index_copy(
        0,
        selected_documents,
        reconstructed,
    )
    root_capacities = torch.zeros(
        row_counts.shape[0],
        dtype=torch.int64,
        device=rows.values.device,
    ).index_copy(
        0,
        selected_documents[first_rows],
        values[first_rows, 8],
    )
    return (
        torch.exp2(log_scales),
        root_capacities,
        document_scale_counts_tensor,
    )


@dataclass(frozen=True, slots=True)
class SparseMultiLODDataModule:
    """Prepare only source-emitted sparse coefficient rows."""

    source: SparseMultiLODProducer
    serialization: ImageCoefficientSerialization
    metadata_descriptor_width: int
    scale_normalization_fractional_bits: int
    cursor_source: SparseMultiLODCursorProducer | None = None

    def documents(
        self,
        sample_keys: Sequence[object],
        *,
        maximum_scale_count: int | None = None,
    ) -> tuple[SparseMultiLODDocument, ...]:
        """Generate sparse documents directly without a persistence detour."""

        return self.source(tuple(
            CoefficientSampleKey(
                identity=sample_key,
                maximum_scale_count=maximum_scale_count,
            )
            for sample_key in sample_keys
        ))

    def prepare(
        self,
        sample_keys: Sequence[object],
        *,
        maximum_scale_count: int | None = None,
    ) -> PreparedSparseMultiLOD:
        documents = self.documents(
            sample_keys,
            maximum_scale_count=maximum_scale_count,
        )
        return self.prepare_documents(documents)

    def prepare_documents(
        self,
        documents: tuple[SparseMultiLODDocument, ...],
    ) -> PreparedSparseMultiLOD:
        """Pack already sampled sparse frontiers without reopening a source."""

        coefficients = pack_sparse_multilod_documents(documents)
        coefficient_tokens = prepare_sparse_coefficient_tokens(
            coefficients,
            scale_normalization_fractional_bits=(
                self.scale_normalization_fractional_bits
            ),
        )
        metadata_rows, metadata_rvq_rows = prepare_sparse_multilod_metadata(
            coefficients,
            coefficient_tokens,
            serialization=self.serialization,
            descriptor_width=self.metadata_descriptor_width,
            scale_normalization_fractional_bits=(
                self.scale_normalization_fractional_bits
            ),
        )
        return PreparedSparseMultiLOD(
            coefficients=coefficients,
            coefficient_tokens=coefficient_tokens,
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
