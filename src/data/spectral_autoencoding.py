"""One model-owned data module for coefficient spectral autoencoding."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import cast

import torch
from de_fault_transformer.integer_metadata_rvq import (
    PackedIntegerDescriptorRows,
)
from de_fault_transformer.packed_literal_events import (
    PackedSkipDeltaEvents,
    decode_tagged_skip_delta_events,
    prepare_packed_tagged_event_layout,
)
from de_fault_transformer.packed_literal_prefix import (
    prepare_packed_literal_prefix_layout,
)

from .coefficients import CoefficientBatch, CoefficientLayout
from .dnn_inputs import prepare_field_token_input
from .field_document_metadata import (
    ChannelGroupDescriptor,
    FieldDocumentDescriptor,
    FieldSerializationDescriptor,
    FieldStreamDescriptor,
    PackedFieldMetadataRows,
    PackedMetadataTokenPrefix,
    SpatialDomainDescriptor,
    fixed_width_metadata_rvq_rows,
    pack_field_metadata_rows,
    unpack_field_metadata_rows,
    ragged_field_metadata_rows,
)
from .image_serialization import (
    ImageCoefficientSerialization,
    cast_coefficient_serialization,
)
from .spectral_patches import (
    SpectralDecoderGeometry,
    prepare_spectral_patches,
    spectral_patch_grids,
    spectral_patch_row_counts,
)
from .source import CoefficientProducer, open_source, prepare_batch
from .configuration import load_data_source_configuration
from .epsilon_successor import prepare_epsilon_successor_targets
from .scale_preconditioning import (
    companding_scale_rows,
    scale_preconditioning,
)
from .scale_prefix_sampling import (
    sample_completed_scale_counts,
    truncate_completed_scale_prefixes,
)
from src.losses.spectral_support_preserving import (
    SupportPreservingPrefixLosses,
    support_preserving_prefix_losses,
)


EncoderTensorPacket = tuple[
    tuple[torch.Tensor, ...],
    torch.Tensor,
    tuple[torch.Tensor, ...],
    torch.Tensor,
    torch.Tensor,
]
"""Literal tensors consumed by the encoder, in this exact order.

``(scale_values, content_document_offsets, scale_sequence_indices,
metadata_rvq_values, metadata_rvq_document_row_offsets)``

The packet contains no targets, source provenance, coefficient validity,
descriptor objects, reconstruction geometry, or semantic side channel.
"""
SpectralTrainingContext = dict[str, object]
PreparedSpectralAutoencoding = tuple[
    EncoderTensorPacket,
    SpectralTrainingContext,
]
DecoderExecutionTensorPacket = tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    tuple[torch.Tensor, ...],
]
"""Derived decoder execution tensors, in this exact order.

``(document_offsets, gapless_positions, content_state_indices,
scale_sequence_indices)``. Semantic geometry remains in the adjacent context
dictionary and is never passed as a DNN feature.
"""
PreparedSpectralDecoderExecution = tuple[
    DecoderExecutionTensorPacket,
    SpectralTrainingContext,
]
PublicEventDecoderExecutionTensorPacket = tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    tuple[torch.Tensor, ...],
    tuple[torch.Tensor, ...],
    tuple[torch.Tensor, ...],
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]
"""Decoder tensors for an in-channel sparse public event stream.

The exact order is ``(document_offsets, positions, prefix_positions,
event_positions, literal_event_positions, content_positions,
selected_scale_sequence_indices,
selected_scale_output_indices, dense_scale_sequence_indices,
support_document_offsets, support_positions, support_prefix_positions,
support_content_positions)``.  Skip-delta token IDs remain in the encoded
public stream; this packet contains only execution geometry deterministically
decoded from those IDs and the literal field metadata.
"""
PreparedPublicEventSpectralDecoderExecution = tuple[
    PublicEventDecoderExecutionTensorPacket,
    SpectralTrainingContext,
]


SPECTRAL_FIELD_DOCUMENT_FORMAT = 1
SPECTRAL_FIELD_SCHEMA_VERSION = 1
SPECTRAL_CARTESIAN_DOMAIN = 1
SPECTRAL_COEFFICIENT_CHANNEL_GROUP = 1
SPECTRAL_FLOAT_SCALAR_FORMAT = 1
SPECTRAL_LITERAL_BASIS = 1
SPECTRAL_LITERAL_ORDERING = 1
SPECTRAL_SCALE_ROW_EXTENT = 1


def _literal_text_coordinates(value: str) -> tuple[int, ...]:
    encoded = value.encode("utf-8")
    return (len(encoded), *encoded)


def _take_literal_text(
    coordinates: tuple[int, ...],
    position: int,
) -> tuple[str, int]:
    count = coordinates[position]
    start = position + 1
    stop = start + count
    return bytes(coordinates[start:stop]).decode("utf-8"), stop


def field_document_descriptor_from_coefficient_layout(
    layout: CoefficientLayout,
    serialization: ImageCoefficientSerialization,
    *,
    tokens_per_scale: tuple[int, ...],
    cells_per_patch: tuple[int, ...] | None,
    scale_row_counts: tuple[int, ...],
) -> FieldDocumentDescriptor:
    """Describe one current coefficient document in the public field grammar."""

    patchification = (
        "rectangular_grid"
        if cells_per_patch is None
        else "morton_chunks"
    )
    patch_cells = (
        (0,) * (layout.levels + 1)
        if cells_per_patch is None
        else cells_per_patch
    )
    return FieldDocumentDescriptor(
        format_identifier=SPECTRAL_FIELD_DOCUMENT_FORMAT,
        schema_version=SPECTRAL_FIELD_SCHEMA_VERSION,
        domains=(
            SpatialDomainDescriptor(
                identifier=0,
                coordinate_system_identifier=SPECTRAL_CARTESIAN_DOMAIN,
                extents=(layout.height, layout.width),
            ),
        ),
        channel_groups=(
            ChannelGroupDescriptor(
                identifier=0,
                domain_identifier=0,
                semantic_identifier=SPECTRAL_COEFFICIENT_CHANNEL_GROUP,
                channel_count=layout.channels,
                scalar_format_identifier=SPECTRAL_FLOAT_SCALAR_FORMAT,
            ),
        ),
        serializations=(
            FieldSerializationDescriptor(
                identifier=0,
                channel_group_identifier=0,
                basis_identifier=SPECTRAL_LITERAL_BASIS,
                ordering_identifier=SPECTRAL_LITERAL_ORDERING,
                hierarchy_depth=serialization.levels,
                block_shape=(serialization.cells_per_brick,),
                patch_cell_counts=patch_cells,
                parameters=(
                    *_literal_text_coordinates(serialization.transform),
                    *_literal_text_coordinates(serialization.ordering),
                    *_literal_text_coordinates(patchification),
                ),
            ),
        ),
        streams=(
            FieldStreamDescriptor(
                identifier=0,
                serialization_identifier=0,
                extent_semantic_identifier=SPECTRAL_SCALE_ROW_EXTENT,
                extent=scale_row_counts,
                parameters=tokens_per_scale,
            ),
        ),
    )


@dataclass(frozen=True, slots=True)
class SpectralAutoencodingDataModule:
    """Prepare one encoder tensor packet and one plain training context."""

    source: CoefficientProducer
    serialization: ImageCoefficientSerialization
    tokens_per_scale: tuple[int, ...]
    cells_per_patch: tuple[int, ...] | None
    metadata_descriptor_width: int
    model_dtype: torch.dtype
    epsilon_successor_relative_epsilons: tuple[float, ...] | None
    epsilon_successor_normalization_epsilon: float | None
    completed_scale_sampling: Mapping[str, object] | None

    def prepare(
        self,
        sample_keys: Sequence[object],
    ) -> PreparedSpectralAutoencoding:
        completed_scale_counts = (
            None
            if self.completed_scale_sampling is None
            else sample_completed_scale_counts(
                sample_keys,
                scale_count=len(self.tokens_per_scale),
                configuration=self.completed_scale_sampling,
            )
        )
        return _prepare_spectral_autoencoding(
            prepare_batch(self.source, sample_keys),
            serialization=self.serialization,
            tokens_per_scale=self.tokens_per_scale,
            cells_per_patch=self.cells_per_patch,
            metadata_descriptor_width=self.metadata_descriptor_width,
            model_dtype=self.model_dtype,
            epsilon_successor_relative_epsilons=(
                self.epsilon_successor_relative_epsilons
            ),
            epsilon_successor_normalization_epsilon=(
                self.epsilon_successor_normalization_epsilon
            ),
            completed_scale_counts=completed_scale_counts,
        )


@dataclass(frozen=True, slots=True)
class ScaleCoefficientLosses:
    """Direct coefficient reconstruction loss at every scale frame."""

    total: torch.Tensor
    coefficient: torch.Tensor


@dataclass(frozen=True, slots=True)
class ScaleFSQLikelihoodLosses:
    """Factorized finite-scalar likelihood at every coefficient row."""

    total: torch.Tensor
    fsq_nll: torch.Tensor
    position_nll: tuple[torch.Tensor, ...]


def _normalize_active_scale_losses(
    values: torch.Tensor,
    scale_document_offsets: Sequence[torch.Tensor],
) -> torch.Tensor:
    active = torch.stack(
        tuple(offsets[-1].gt(0) for offsets in scale_document_offsets)
    ).to(values.dtype)
    return values * active * values.shape[0] / active.sum().clamp_min(1.0)


def _finite_laplace_log_partition(
    centers: torch.Tensor,
    *,
    levels: int,
    temperature: float,
) -> torch.Tensor:
    """Log normalizer for exp(-abs(level - center) / temperature)."""

    lower = centers.floor().to(torch.int64)
    log_ratio = -1.0 / temperature
    ratio = math.exp(log_ratio)
    denominator = 1.0 - ratio
    left_count = lower + 1
    left = (
        torch.exp(-(centers - lower) / temperature)
        * (1.0 - torch.exp(left_count * log_ratio))
        / denominator
    )
    right_count = levels - lower - 1
    right = (
        torch.exp(-(lower + 1 - centers) / temperature)
        * (1.0 - torch.exp(right_count * log_ratio))
        / denominator
    )
    return (left + right).log()


def _factorized_fsq_excess_nll(
    prediction: torch.Tensor,
    expected: torch.Tensor,
    validity: torch.Tensor,
    *,
    levels: int,
    temperature: float,
    companding_scale: torch.Tensor | float,
) -> torch.Tensor:
    """Support-balanced FSQ likelihood regret for each patch row.

    ``companding_scale`` may be one constant for the band or one value per
    packed row, so a measured per-image scale broadcasts without changing the
    likelihood.
    """

    half_range = 0.5 * (levels - 1)
    target_centers = (
        torch.tanh(expected / companding_scale) + 1.0
    ) * half_range
    target_ids = target_centers.round().clamp(0, levels - 1)
    predicted_centers = (
        torch.tanh(prediction / companding_scale) + 1.0
    ) * half_range
    predicted_log_partition = _finite_laplace_log_partition(
        predicted_centers,
        levels=levels,
        temperature=temperature,
    )
    target_log_partition = _finite_laplace_log_partition(
        target_ids,
        levels=levels,
        temperature=temperature,
    )
    predicted_nll = (
        (target_ids - predicted_centers).abs() / temperature
        + predicted_log_partition
    )
    valid = validity.to(torch.bool)
    live = valid & target_ids.ne(half_range)
    zero = valid & target_ids.eq(half_range)
    excess_nll = predicted_nll - target_log_partition
    live_count = live.sum(-1)
    zero_count = zero.sum(-1)
    live_mean = (
        excess_nll * live.to(excess_nll.dtype)
    ).sum(-1) / live_count.clamp_min(1)
    zero_mean = (
        excess_nll * zero.to(excess_nll.dtype)
    ).sum(-1) / zero_count.clamp_min(1)
    present_partitions = live_count.gt(0).to(
        excess_nll.dtype
    ) + zero_count.gt(0).to(excess_nll.dtype)
    return (live_mean + zero_mean) / present_partitions.clamp_min(1)


def scale_fsq_likelihood_losses(
    predictions: tuple[torch.Tensor, ...],
    training_context: SpectralTrainingContext,
    *,
    accumulation_dtype: torch.dtype,
    levels: int,
    temperature: float,
    companding_scales: Sequence[torch.Tensor | float],
) -> ScaleFSQLikelihoodLosses:
    """Assign one width-independent finite-scalar error to every patch row.

    Each entry of ``companding_scales`` is either the band's constant or one
    measured value per packed row of that band.
    """

    document_offsets = cast(
        torch.Tensor,
        training_context["content_document_offsets"],
    )
    target_scale_values = cast(
        tuple[torch.Tensor, ...],
        training_context["target_scale_values"],
    )
    scale_document_offsets = cast(
        tuple[torch.Tensor, ...],
        training_context["scale_document_offsets"],
    )
    scale_validity = cast(
        tuple[torch.Tensor, ...],
        training_context["scale_validity"],
    )
    documents = document_offsets.shape[0] - 1
    scale_losses = []
    position_losses = []
    for prediction, expected, offsets, validity, companding_scale in zip(
        predictions,
        target_scale_values,
        scale_document_offsets,
        scale_validity,
        companding_scales,
    ):
        row_loss = _factorized_fsq_excess_nll(
            prediction.to(dtype=accumulation_dtype),
            expected.to(dtype=accumulation_dtype),
            validity,
            levels=levels,
            temperature=temperature,
            companding_scale=(
                companding_scale
                if isinstance(companding_scale, torch.Tensor)
                else float(companding_scale)
            ),
        )
        row_counts = offsets.diff().to(torch.int64)
        document_ids = torch.repeat_interleave(
            torch.arange(
                documents,
                dtype=torch.int64,
                device=prediction.device,
            ),
            row_counts,
            output_size=prediction.shape[0],
        )
        document_loss = row_loss.new_zeros(documents).index_add(
            0,
            document_ids,
            row_loss,
        )
        active = row_counts.gt(0).to(row_loss.dtype)
        scale_losses.append(
            (
                document_loss
                / row_counts.clamp_min(1).to(document_loss.dtype)
                * active
            ).sum()
            / active.sum().clamp_min(1.0)
        )
        position_losses.append(row_loss)
    fsq_nll = torch.stack(tuple(scale_losses))
    return ScaleFSQLikelihoodLosses(
        total=_normalize_active_scale_losses(
            fsq_nll,
            scale_document_offsets,
        ),
        fsq_nll=fsq_nll,
        position_nll=tuple(position_losses),
    )


def _companding_scales(
    training_context: SpectralTrainingContext,
    *,
    configuration: Mapping[str, object],
    levels: int,
    temperature: float,
) -> Sequence[torch.Tensor | float]:
    """Select the declared band ladder or one measured per image.

    The measured branch derives every band's scale from that document's own
    coefficient magnitude, so no ladder of constants is consulted and the
    finest bands are not attenuated by carrying the least magnitude.
    """

    if not bool(configuration["measured_companding"]):
        return tuple(
            float(value) for value in configuration["companding_scales"]
        )
    scale_document_offsets = cast(
        tuple[torch.Tensor, ...],
        training_context["scale_document_offsets"],
    )
    return companding_scale_rows(
        scale_preconditioning(
            cast(CoefficientBatch, training_context["target"]),
            scale_values=cast(
                tuple[torch.Tensor, ...],
                training_context["target_scale_values"],
            ),
            scale_validity=cast(
                tuple[torch.Tensor, ...],
                training_context["scale_validity"],
            ),
            scale_document_offsets=scale_document_offsets,
            levels=levels,
            temperature=temperature,
        ),
        scale_document_offsets,
    )


def spectral_reconstruction_losses(
    predictions: tuple[torch.Tensor, ...],
    training_context: SpectralTrainingContext,
    *,
    configuration: Mapping[str, object],
    accumulation_dtype: torch.dtype,
) -> (
    ScaleCoefficientLosses
    | ScaleFSQLikelihoodLosses
    | SupportPreservingPrefixLosses
):
    """Apply the reconstruction likelihood selected by experiment config."""

    name = str(configuration["name"])
    if name == "factorized_fsq_nll":
        levels = int(configuration["levels"])
        temperature = float(configuration["temperature"])
        return scale_fsq_likelihood_losses(
            predictions,
            training_context,
            accumulation_dtype=accumulation_dtype,
            levels=levels,
            temperature=temperature,
            companding_scales=_companding_scales(
                training_context,
                configuration=configuration,
                levels=levels,
                temperature=temperature,
            ),
        )
    if name == "coefficient_scale_mse":
        return scale_coefficient_reconstruction_losses(
            predictions,
            training_context,
            accumulation_dtype=accumulation_dtype,
        )
    if name == "epsilon_energy_balanced_support_preserving_prefix":
        return support_preserving_prefix_losses(
            predictions,
            training_context,
            configuration=configuration,
            accumulation_dtype=accumulation_dtype,
        )
    raise KeyError(name)


def spectral_reconstruction_loss_components(
    losses: (
        ScaleCoefficientLosses
        | ScaleFSQLikelihoodLosses
        | SupportPreservingPrefixLosses
    ),
) -> tuple[tuple[str, torch.Tensor], ...]:
    """Expose every observable field of the selected objective."""

    if isinstance(losses, ScaleFSQLikelihoodLosses):
        return (("total", losses.total), ("fsq_nll", losses.fsq_nll))
    if isinstance(losses, ScaleCoefficientLosses):
        return (("total", losses.total), ("coefficient", losses.coefficient))
    return (
        ("total", losses.total),
        ("prefix", losses.prefix),
        ("band_relative", losses.band_relative),
        ("marginal_gain", losses.marginal_gain),
        ("inactive_leakage", losses.inactive_leakage),
        ("document_mean", losses.document_mean),
        ("document_rms", losses.document_rms),
        ("document_covariance", losses.document_covariance),
    )


def _spectral_layout_from_field_descriptor(
    descriptor: FieldDocumentDescriptor,
) -> tuple[
    CoefficientLayout,
    tuple[int, ...],
    tuple[int, ...],
    str,
]:
    domain = descriptor.domains[0]
    channel_group = descriptor.channel_groups[0]
    serialization = descriptor.serializations[0]
    stream = descriptor.streams[0]
    transform, position = _take_literal_text(
        serialization.parameters,
        0,
    )
    _ordering, position = _take_literal_text(
        serialization.parameters,
        position,
    )
    patchification, _ = _take_literal_text(
        serialization.parameters,
        position,
    )
    layout = CoefficientLayout(
        height=domain.extents[0],
        width=domain.extents[1],
        channels=channel_group.channel_count,
        levels=serialization.hierarchy_depth,
        cells_per_brick=serialization.block_shape[0],
        transform=transform,
    )
    return (
        layout,
        stream.extent,
        stream.parameters,
        patchification,
    )


def spectral_decoder_geometry_from_metadata_rows(
    metadata_rows: PackedFieldMetadataRows,
    *,
    device: torch.device | str,
) -> SpectralDecoderGeometry:
    """Derive decoder output spans only from exact literal metadata rows."""

    descriptors = unpack_field_metadata_rows(metadata_rows)
    decoded = tuple(
        _spectral_layout_from_field_descriptor(descriptor)
        for descriptor in descriptors
    )
    layouts = tuple(item[0] for item in decoded)
    scale_counts_by_document = tuple(item[1] for item in decoded)
    tokens_per_scale = decoded[0][2]
    patchification = decoded[0][3]
    cells_per_patch = descriptors[0].serializations[0].patch_cell_counts
    document_counts = tuple(
        sum(scale_counts) for scale_counts in scale_counts_by_document
    )
    document_offsets_values = [0]
    for count in document_counts:
        document_offsets_values.append(document_offsets_values[-1] + count)
    document_offsets = torch.tensor(
        document_offsets_values,
        dtype=torch.int64,
        device=device,
    )
    scale_count = layouts[0].levels + 1
    scale_offsets_values = [[0] for _ in range(scale_count)]
    scale_sequence_indices_values: list[list[int]] = [
        [] for _ in range(scale_count)
    ]
    for document, counts in enumerate(scale_counts_by_document):
        local_start = 0
        document_start = document_offsets_values[document]
        for scale, count in enumerate(counts):
            scale_sequence_indices_values[scale].extend(
                range(
                    document_start + local_start,
                    document_start + local_start + count,
                )
            )
            scale_offsets_values[scale].append(
                scale_offsets_values[scale][-1] + count
            )
            local_start += count
    per_document_grids = tuple(
        spectral_patch_grids(
            layout,
            tokens_per_scale=maximum_counts,
            cells_per_patch=(
                None
                if document_patchification == "rectangular_grid"
                else descriptor.serializations[0].patch_cell_counts
            ),
        )
        for layout, (_, _, maximum_counts, document_patchification), descriptor in zip(
            layouts,
            decoded,
            descriptors,
        )
    )
    return SpectralDecoderGeometry(
        document_offsets=document_offsets,
        positions=torch.cat(
            tuple(
                torch.arange(
                    count,
                    dtype=torch.int64,
                    device=device,
                )
                for count in document_counts
            )
        ),
        scale_sequence_indices=tuple(
            torch.tensor(indices, dtype=torch.int64, device=device)
            for indices in scale_sequence_indices_values
        ),
        scale_patch_grids=tuple(
            tuple(document_grids[scale] for document_grids in per_document_grids)
            for scale in range(scale_count)
        ),
        layouts=layouts,
        tokens_per_scale=tokens_per_scale,
        scale_document_offsets=tuple(
            torch.tensor(offsets, dtype=torch.int64, device=device)
            for offsets in scale_offsets_values
        ),
        cells_per_patch=cells_per_patch,
        patchification=patchification,
    )


def prepare_spectral_decoder_execution(
    content_values: torch.Tensor,
    metadata_token_ids: torch.Tensor,
    metadata_document_offsets: torch.Tensor,
    decoded_metadata_rows: PackedIntegerDescriptorRows,
) -> PreparedSpectralDecoderExecution:
    """Prepare a decoder input using only DFT-decoded literal metadata."""

    metadata_rows = ragged_field_metadata_rows(decoded_metadata_rows)
    metadata = PackedMetadataTokenPrefix(
        token_ids=metadata_token_ids,
        document_offsets=metadata_document_offsets,
        descriptor_token_counts=metadata_document_offsets.diff() - 2,
        rows=metadata_rows,
    )
    decoder_geometry = spectral_decoder_geometry_from_metadata_rows(
        metadata_rows,
        device=content_values.device,
    )
    live_content_values = content_values[: decoder_geometry.document_offsets[-1]]
    prepared = prepare_field_token_input(
        live_content_values,
        decoder_geometry.document_offsets,
        metadata,
    )
    return (
        (
            prepared.attention.document_offsets,
            prepared.attention.positions,
            prepared.content_state_indices,
            decoder_geometry.scale_sequence_indices,
        ),
        {
            "metadata_rows": metadata_rows,
            "metadata_prefix": metadata,
            "decoder_geometry": decoder_geometry,
        },
    )


def prepare_public_event_spectral_decoder_execution(
    content_values: torch.Tensor,
    event_kind_ids: torch.Tensor,
    skip_delta_token_ids: torch.Tensor,
    event_document_offsets: torch.Tensor,
    metadata_token_ids: torch.Tensor,
    metadata_document_offsets: torch.Tensor,
    decoded_metadata_rows: PackedIntegerDescriptorRows,
) -> PreparedPublicEventSpectralDecoderExecution:
    """Decode literal skip-delta events into sparse coefficient positions."""

    metadata_rows = ragged_field_metadata_rows(decoded_metadata_rows)
    metadata = PackedMetadataTokenPrefix(
        token_ids=metadata_token_ids,
        document_offsets=metadata_document_offsets,
        descriptor_token_counts=metadata_document_offsets.diff() - 2,
        rows=metadata_rows,
    )
    decoder_geometry = spectral_decoder_geometry_from_metadata_rows(
        metadata_rows,
        device=content_values.device,
    )
    events = PackedSkipDeltaEvents(
        kind_ids=event_kind_ids,
        skip_delta_token_ids=skip_delta_token_ids,
        document_offsets=event_document_offsets,
        literal_event_indices=torch.where(event_kind_ids.eq(0))[0],
        continuous_event_indices=torch.where(event_kind_ids.eq(1))[0],
    )
    source_indices = decode_tagged_skip_delta_events(
        events,
        decoder_geometry.document_offsets,
    )
    dense_scale_ids = torch.empty(
        int(decoder_geometry.document_offsets[-1]),
        dtype=torch.int64,
        device=content_values.device,
    )
    dense_scale_output_indices = torch.empty_like(dense_scale_ids)
    for scale, sequence_indices in enumerate(
        decoder_geometry.scale_sequence_indices
    ):
        dense_scale_ids.index_fill_(0, sequence_indices, scale)
        dense_scale_output_indices.index_copy_(
            0,
            sequence_indices,
            torch.arange(
                sequence_indices.shape[0],
                dtype=torch.int64,
                device=content_values.device,
            ),
        )
    selected_scale_ids = dense_scale_ids.index_select(0, source_indices)
    selected_scale_sequence_indices = tuple(
        torch.where(selected_scale_ids.eq(scale))[0]
        for scale in range(len(decoder_geometry.scale_sequence_indices))
    )
    selected_scale_output_indices = tuple(
        dense_scale_output_indices.index_select(
            0,
            source_indices.index_select(0, sequence_indices),
        )
        for sequence_indices in selected_scale_sequence_indices
    )
    event_layout = prepare_packed_tagged_event_layout(
        metadata_document_offsets,
        events,
    )
    support_layout = prepare_packed_literal_prefix_layout(
        metadata_document_offsets,
        decoder_geometry.document_offsets,
    )
    return (
        (
            event_layout.document_offsets,
            event_layout.local_ordinals,
            event_layout.prefix_positions,
            event_layout.event_positions,
            event_layout.literal_event_positions,
            event_layout.continuous_positions,
            selected_scale_sequence_indices,
            selected_scale_output_indices,
            decoder_geometry.scale_sequence_indices,
            support_layout.document_offsets,
            support_layout.local_ordinals,
            support_layout.literal_positions,
            support_layout.continuous_positions,
        ),
        {
            "metadata_rows": metadata_rows,
            "metadata_prefix": metadata,
            "decoder_geometry": decoder_geometry,
            "public_event_source_indices": source_indices,
        },
    )


def _prepare_spectral_autoencoding(
    coefficients: CoefficientBatch,
    *,
    serialization: ImageCoefficientSerialization,
    tokens_per_scale: int | Sequence[int],
    cells_per_patch: Sequence[int] | None,
    metadata_descriptor_width: int,
    model_dtype: torch.dtype,
    epsilon_successor_relative_epsilons: tuple[float, ...] | None,
    epsilon_successor_normalization_epsilon: float | None,
    completed_scale_counts: tuple[int, ...] | None,
) -> PreparedSpectralAutoencoding:
    """Cast a source document and prepare its scale-major Morton DNN rows."""

    target = cast_coefficient_serialization(coefficients, serialization)
    patches = prepare_spectral_patches(
        target,
        tokens_per_scale=tokens_per_scale,
        cells_per_patch=cells_per_patch,
    )
    if completed_scale_counts is not None:
        patches = truncate_completed_scale_prefixes(
            patches,
            completed_scale_counts,
        )
    model_scale_values = tuple(
        values.to(dtype=model_dtype) for values in patches.scale_values
    )
    framing = patches.framing
    field_descriptors = tuple(
        field_document_descriptor_from_coefficient_layout(
            layout,
            serialization,
            tokens_per_scale=patches.framing.tokens_per_scale,
            cells_per_patch=(
                None
                if patches.framing.patchification == "rectangular_grid"
                else patches.framing.cells_per_patch
            ),
            scale_row_counts=spectral_patch_row_counts(
                layout,
                tokens_per_scale=patches.framing.tokens_per_scale,
                cells_per_patch=(
                    None
                    if patches.framing.patchification == "rectangular_grid"
                    else patches.framing.cells_per_patch
                ),
            ),
        )
        for document, layout in enumerate(target.layouts)
    )
    metadata_rows = pack_field_metadata_rows(
        field_descriptors,
        device=target.bricks.device,
    )
    metadata_rvq_rows = fixed_width_metadata_rvq_rows(
        metadata_rows,
        descriptor_width=metadata_descriptor_width,
    )
    epsilon_successor_targets = (
        None
        if epsilon_successor_relative_epsilons is None
        else prepare_epsilon_successor_targets(
            patches,
            target,
            relative_epsilons=epsilon_successor_relative_epsilons,
            normalization_epsilon=float(
                epsilon_successor_normalization_epsilon
            ),
        )
    )
    return (
        (
            model_scale_values,
            framing.document_offsets,
            framing.scale_sequence_indices,
            metadata_rvq_rows.values,
            metadata_rvq_rows.document_row_offsets,
        ),
        {
            "target_scale_values": patches.scale_values,
            "content_document_offsets": framing.document_offsets,
            "scale_document_offsets": framing.scale_document_offsets,
            "scale_valid_coefficients": framing.scale_valid_coefficients,
            "scale_validity": framing.scale_validity,
            "target": target,
            "serialization": serialization,
            "field_descriptors": field_descriptors,
            "metadata_rows": metadata_rows,
            "decoder_geometry": spectral_decoder_geometry_from_metadata_rows(
                metadata_rows,
                device=target.bricks.device,
            ),
            "scale_patch_grids": framing.scale_patch_grids,
            "layouts": framing.layouts,
            "source_parameters": framing.source_parameters,
            "tokens_per_scale": framing.tokens_per_scale,
            "cells_per_patch": framing.cells_per_patch,
            "patchification": framing.patchification,
            "epsilon_successor_targets": epsilon_successor_targets,
            "completed_scale_counts": completed_scale_counts,
        },
    )


def scale_coefficient_reconstruction_losses(
    predictions: tuple[torch.Tensor, ...],
    training_context: SpectralTrainingContext,
    *,
    accumulation_dtype: torch.dtype,
) -> ScaleCoefficientLosses:
    """Compare every emitted scale only with that scale's coefficients."""

    document_offsets = cast(
        torch.Tensor,
        training_context["content_document_offsets"],
    )
    target_scale_values = cast(
        tuple[torch.Tensor, ...],
        training_context["target_scale_values"],
    )
    scale_document_offsets = cast(
        tuple[torch.Tensor, ...],
        training_context["scale_document_offsets"],
    )
    scale_validity = cast(
        tuple[torch.Tensor, ...],
        training_context["scale_validity"],
    )
    documents = document_offsets.shape[0] - 1
    scale_losses = []
    for prediction, expected, offsets, validity in zip(
        predictions,
        target_scale_values,
        scale_document_offsets,
        scale_validity,
    ):
        prediction = prediction.to(dtype=accumulation_dtype)
        expected = expected.to(dtype=accumulation_dtype)
        valid = validity.to(dtype=accumulation_dtype)
        row_counts = offsets.diff().to(torch.int64)
        document_ids = torch.repeat_interleave(
            torch.arange(
                documents,
                dtype=torch.int64,
                device=prediction.device,
            ),
            row_counts,
            output_size=prediction.shape[0],
        )
        squared_error = ((prediction - expected).square() * valid).sum(-1)
        valid_count = valid.sum(-1)
        document_error = prediction.new_zeros(documents).index_add(
            0,
            document_ids,
            squared_error,
        )
        document_count = prediction.new_zeros(documents).index_add(
            0,
            document_ids,
            valid_count,
        )
        active = row_counts.gt(0).to(document_error.dtype)
        scale_losses.append(
            (document_error / document_count.clamp_min(1.0) * active).sum()
            / active.sum().clamp_min(1.0)
        )
    coefficient = torch.stack(tuple(scale_losses))
    return ScaleCoefficientLosses(
        total=_normalize_active_scale_losses(
            coefficient,
            scale_document_offsets,
        ),
        coefficient=coefficient,
    )


def serialization_from_model_configuration(
    model_configuration: Mapping[str, object],
) -> ImageCoefficientSerialization:
    """Read the coefficient contract owned by the model definition."""

    return ImageCoefficientSerialization.from_mapping(
        model_configuration["coefficient_serialization"]
    )


def open_spectral_autoencoding_data_module(
    *,
    model_configuration: Mapping[str, object],
    data_configuration: Mapping[str, object],
    device: torch.device,
    model_dtype: torch.dtype,
) -> SpectralAutoencodingDataModule:
    """Construct the sole source-to-model preparation path used by SIT."""

    source_configuration = load_data_source_configuration(
        str(data_configuration["configuration"])
    )
    serialization = serialization_from_model_configuration(
        model_configuration
    )
    scale_count = int(model_configuration["scale_count"])
    configured_tokens = model_configuration["tokens_per_scale"]
    tokens_per_scale = (
        (int(configured_tokens),) * scale_count
        if isinstance(configured_tokens, int)
        else tuple(int(value) for value in configured_tokens)
    )
    cells_per_patch = tuple(
        int(value) for value in model_configuration["cells_per_patch"]
    )
    epsilon_successor_values = data_configuration[
        "epsilon_successor_targets"
    ]
    completed_scale_sampling = data_configuration[
        "completed_scale_sampling"
    ]
    epsilon_successor_relative_epsilons = (
        None
        if epsilon_successor_values is None
        else tuple(
            float(value)
            for value in epsilon_successor_values["relative_epsilons"]
        )
    )
    epsilon_successor_normalization_epsilon = (
        None
        if epsilon_successor_values is None
        else float(epsilon_successor_values["normalization_epsilon"])
    )
    return SpectralAutoencodingDataModule(
        source=open_source(
            str(source_configuration["source"]),
            config=source_configuration["config"],
            device=device,
            serialization=serialization,
        ),
        serialization=serialization,
        tokens_per_scale=tokens_per_scale,
        cells_per_patch=cells_per_patch,
        metadata_descriptor_width=int(
            cast(Mapping[str, object], model_configuration["metadata_rvq"])[
                "descriptor_width"
            ]
        ),
        model_dtype=model_dtype,
        epsilon_successor_relative_epsilons=(
            epsilon_successor_relative_epsilons
        ),
        epsilon_successor_normalization_epsilon=(
            epsilon_successor_normalization_epsilon
        ),
        completed_scale_sampling=(
            None
            if completed_scale_sampling is None
            else cast(Mapping[str, object], completed_scale_sampling)
        ),
    )


__all__ = [
    "DecoderExecutionTensorPacket",
    "EncoderTensorPacket",
    "PreparedPublicEventSpectralDecoderExecution",
    "PublicEventDecoderExecutionTensorPacket",
    "PreparedSpectralAutoencoding",
    "PreparedSpectralDecoderExecution",
    "ScaleCoefficientLosses",
    "ScaleFSQLikelihoodLosses",
    "SupportPreservingPrefixLosses",
    "SpectralAutoencodingDataModule",
    "SpectralTrainingContext",
    "field_document_descriptor_from_coefficient_layout",
    "open_spectral_autoencoding_data_module",
    "scale_coefficient_reconstruction_losses",
    "scale_fsq_likelihood_losses",
    "prepare_spectral_decoder_execution",
    "prepare_public_event_spectral_decoder_execution",
    "serialization_from_model_configuration",
    "spectral_decoder_geometry_from_metadata_rows",
    "spectral_reconstruction_losses",
    "spectral_reconstruction_loss_components",
]
