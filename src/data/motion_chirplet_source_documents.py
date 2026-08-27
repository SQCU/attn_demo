"""Parametric chromatic motion as ordinary ``R=3,T=1`` chirplet documents."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple

import torch
import torch.nn.functional as torch_functional

from . import basis_geometry as geometry_schema
from .basis_rejection import realize_basis_rejection
from .basis_rows import (
    BasisRejectionPolicy,
    PackedBasisRefinementGraph,
    PackedBasisRows,
)
from .chirplet_source_documents import empty_geometry_payload_rows
from .finite_product_chirplet import (
    CHIRP_RATE_Q16_DENOMINATOR,
    PackedFiniteProductBlockCoordinates,
    PackedFiniteProductFields,
    synthesize_finite_product_chirplets,
)
from .finite_product_chirplet_documents import (
    prepare_complete_finite_product_chirplet_documents,
)
from .finite_product_chirplet_relation import (
    finite_product_chirplet_task_metric_relation,
)
from .model_tensor_packets import (
    empty_basis_rate_observations,
    task_basis_encoder_packet,
)
from .parametric_scenegraph import (
    ParametricSceneConfig,
    ParametricSceneSample,
    parametric_scene_config_from_mapping,
    render_parametric_volume_sequence,
    sample_parametric_scene,
)
from .source_sampling import exclusive_prefix_offsets
from .task_basis_types import PreparedTaskBasisAutoencoding
from .task_metric_relation import (
    TaskMetricRelation,
    TaskMetricTable,
    basis_coefficient_union,
    normalized_group_histogram_kl,
    sum_by,
)


MOTION_AXIS_COUNT = 3
MOTION_TEMPORAL_AXIS_COUNT = 1
MOTION_ADDRESS_COLUMN_COUNT = 7
MOTION_RUNTIME_SCALAR_COUNT = 3
MOTION_MINIMUM_DESCRIPTOR_WIDTH = (
    geometry_schema.BASIS_GEOMETRY_MINIMUM_DESCRIPTOR_WIDTH
)


class MotionChirpletConfig(NamedTuple):
    block_extents: tuple[int, int, int]
    chirp_rates_cycles_per_block: tuple[float, float, float]
    boundary_law: str


class MotionChirpletSource(NamedTuple):
    scene: ParametricSceneConfig
    support_extent_ranges: tuple[tuple[int, int], ...]
    frame_rate: int
    device: torch.device


class PackedMotionFields(NamedTuple):
    values: torch.Tensor
    document_offsets: torch.Tensor
    domain_extents: torch.Tensor
    runtime_scalar_counts: torch.Tensor
    source_identities: torch.Tensor


class PackedMotionChirpletDocuments(NamedTuple):
    rows: PackedBasisRows
    complete_rows: PackedBasisRows
    geometry: object
    intrinsic_graph: PackedBasisRefinementGraph
    realized_graph: PackedBasisRefinementGraph
    address_column_counts: torch.Tensor
    blocks: PackedFiniteProductBlockCoordinates
    block_extents: torch.Tensor
    domain_extents: torch.Tensor
    padded_domain_extents: torch.Tensor
    runtime_scalar_counts: torch.Tensor
    complete_coefficient_counts: torch.Tensor
    complete_coefficient_energy: torch.Tensor
    retained_coefficient_energy: torch.Tensor
    coefficient_rms: torch.Tensor
    source_identities: torch.Tensor


def motion_chirplet_config_from_mapping(
    values: Mapping[str, object],
) -> MotionChirpletConfig:
    match values:
        case {
            "block_extents": list() as block_extents,
            "chirp_rates_cycles_per_block": list() as chirp_rates,
            "boundary_law": "periodic_block_zero_extended_terminal_v1" as boundary,
        }:
            pass
        case unsupported:
            raise TypeError(
                f"unsupported motion chirplet configuration {unsupported!r}"
            )
    match tuple(int(value) for value in block_extents):
        case (int() as time, int() as height, int() as width):
            selected_extents = (time, height, width)
        case unsupported:
            raise TypeError(
                f"motion chirplet block extents must have rank three: {unsupported!r}"
            )
    match tuple(float(value) for value in chirp_rates):
        case (float() as time, float() as height, float() as width):
            selected_rates = (time, height, width)
        case unsupported:
            raise TypeError(
                f"motion chirplet rates must have rank three: {unsupported!r}"
            )
    return MotionChirpletConfig(
        block_extents=selected_extents,
        chirp_rates_cycles_per_block=selected_rates,
        boundary_law=boundary,
    )


def _integer_range(values: object) -> tuple[int, int]:
    match values:
        case [int() as minimum, int() as maximum]:
            return minimum, maximum
        case unsupported:
            raise TypeError(f"expected integer range, got {unsupported!r}")


def _motion_source_from_mapping(
    values: Mapping[str, object],
    device: torch.device,
) -> MotionChirpletSource:
    match values:
        case {
            "case": "parametric_scene_motion_chirplet_v1",
            "scene": Mapping() as scene,
            "support_extent_ranges": list() as support_extent_ranges,
            "frame_rate": int() as frame_rate,
        }:
            pass
        case unsupported:
            raise TypeError(f"unsupported motion source {unsupported!r}")
    selected_ranges = tuple(
        _integer_range(value) for value in support_extent_ranges
    )
    match selected_ranges:
        case (
            (int(), int()),
            (int(), int()),
            (int(), int()),
        ):
            return MotionChirpletSource(
                scene=parametric_scene_config_from_mapping(scene),
                support_extent_ranges=selected_ranges,
                frame_rate=frame_rate,
                device=device,
            )
        case unsupported:
            raise TypeError(
                f"motion support extent ranges must have rank three: {unsupported!r}"
            )


def open_motion_chirplet_source(
    *,
    model_configuration: Mapping[str, object],
    dataset_configuration: Mapping[str, object],
    source_configuration: Mapping[str, object],
    device: torch.device,
) -> MotionChirpletSource:
    match dataset_configuration:
        case {
            "case": "procedural_source_v1",
            "identity": "parametric_scene_motion_v1",
        }:
            return _motion_source_from_mapping(source_configuration, device)
        case unsupported:
            raise TypeError(f"unsupported motion dataset {unsupported!r}")


def _motion_field(
    source: MotionChirpletSource,
    sample: ParametricSceneSample,
) -> torch.Tensor:
    time_count, height, width = sample.support_extents
    volume = render_parametric_volume_sequence(
        sample,
        time_count,
        source.device,
    )
    field = torch_functional.interpolate(
        volume.amax(1).permute(0, 3, 1, 2),
        size=(height, width),
        mode="bilinear",
        align_corners=False,
    ).permute(0, 2, 3, 1).clamp(0.0, 1.0)
    generator = torch.Generator(device=source.device)
    generator.manual_seed(sample.sampling_seed + 7407)
    noise = torch.randn(
        field.shape,
        dtype=field.dtype,
        device=field.device,
        generator=generator,
    ) * sample.noise_standard_deviation
    receiver_live = torch.rand(
        (time_count, height, width, 1),
        device=field.device,
        generator=generator,
    ) >= sample.receiver_dropout_probability
    return ((field + noise).clamp(0.0, 1.0) * receiver_live).reshape(-1, 3)


def sample_motion_chirplet_source(
    source: MotionChirpletSource,
    source_configuration: Mapping[str, object],
    device: torch.device,
    sample_ids: Sequence[int],
) -> PackedMotionFields:
    samples = tuple(
        sample_parametric_scene(
            source.scene,
            source.support_extent_ranges,
            int(source_identity),
            source.device,
        )
        for source_identity in sample_ids
    )
    values = tuple(
        _motion_field(source, sample)
        for sample in samples
    )
    extents = torch.tensor(
        tuple(sample.support_extents for sample in samples),
        dtype=torch.int64,
        device=source.device,
    )
    counts = torch.prod(extents, dim=1)
    return PackedMotionFields(
        values=torch.cat(values),
        document_offsets=exclusive_prefix_offsets(counts),
        domain_extents=extents,
        runtime_scalar_counts=torch.full(
            (len(samples),),
            MOTION_RUNTIME_SCALAR_COUNT,
            dtype=torch.int64,
            device=source.device,
        ),
        source_identities=torch.tensor(
            tuple(sample.source_identity for sample in samples),
            dtype=torch.int64,
            device=source.device,
        ),
    )


def _axis_spacings(
    fields: PackedMotionFields,
    source: MotionChirpletSource,
) -> tuple[torch.Tensor, torch.Tensor]:
    document_count = fields.source_identities.shape[0]
    numerators = torch.ones(
        document_count,
        MOTION_AXIS_COUNT,
        dtype=torch.int64,
        device=fields.values.device,
    )
    denominators = torch.stack(
        (
            torch.full(
                (document_count,),
                source.frame_rate,
                dtype=torch.int64,
                device=fields.values.device,
            ),
            fields.domain_extents[:, 1],
            fields.domain_extents[:, 2],
        ),
        dim=1,
    )
    return numerators, denominators


def analyze_motion_chirplets(
    fields: PackedMotionFields,
    source: MotionChirpletSource,
    basis: MotionChirpletConfig,
    *,
    descriptor_width: int,
) -> PackedMotionChirpletDocuments:
    spacing_numerators, spacing_denominators = _axis_spacings(fields, source)
    complete = prepare_complete_finite_product_chirplet_documents(
        PackedFiniteProductFields(
            values=fields.values,
            document_offsets=fields.document_offsets,
            domain_extents=fields.domain_extents,
            runtime_scalar_counts=fields.runtime_scalar_counts,
        ),
        torch.tensor(
            basis.block_extents,
            dtype=torch.int64,
            device=fields.values.device,
        ),
        torch.round(
            torch.tensor(
                basis.chirp_rates_cycles_per_block,
                dtype=torch.float32,
                device=fields.values.device,
            )
            * CHIRP_RATE_Q16_DENOMINATOR
        ).to(torch.int64),
        MOTION_TEMPORAL_AXIS_COUNT,
        MOTION_ADDRESS_COLUMN_COUNT,
        spacing_numerators,
        spacing_denominators,
        empty_geometry_payload_rows(
            fields.source_identities.shape[0],
            fields.values.device,
        ),
        descriptor_width,
    )
    return PackedMotionChirpletDocuments(
        rows=complete.rows,
        complete_rows=complete.rows,
        geometry=complete.geometry,
        intrinsic_graph=complete.intrinsic_graph,
        realized_graph=complete.intrinsic_graph,
        address_column_counts=complete.address_column_counts,
        blocks=complete.blocks,
        block_extents=complete.block_extents,
        domain_extents=complete.domain_extents,
        padded_domain_extents=complete.padded_domain_extents,
        runtime_scalar_counts=complete.runtime_scalar_counts,
        complete_coefficient_counts=complete.complete_coefficient_counts,
        complete_coefficient_energy=complete.complete_coefficient_energy,
        retained_coefficient_energy=complete.complete_coefficient_energy,
        coefficient_rms=complete.coefficient_rms,
        source_identities=fields.source_identities,
    )


def _select_motion_chirplets(
    complete: PackedMotionChirpletDocuments,
    policy: BasisRejectionPolicy,
) -> PackedMotionChirpletDocuments:
    selected = realize_basis_rejection(
        complete.complete_rows,
        complete.intrinsic_graph,
        complete.complete_coefficient_energy,
        policy,
    )
    return PackedMotionChirpletDocuments(
        rows=selected.rows,
        complete_rows=complete.complete_rows,
        geometry=geometry_schema.basis_geometry_with_body_row_counts(
            complete.geometry,
            selected.document_row_counts,
        ),
        intrinsic_graph=complete.intrinsic_graph,
        realized_graph=selected.graph,
        address_column_counts=complete.address_column_counts,
        blocks=complete.blocks,
        block_extents=complete.block_extents,
        domain_extents=complete.domain_extents,
        padded_domain_extents=complete.padded_domain_extents,
        runtime_scalar_counts=complete.runtime_scalar_counts,
        complete_coefficient_counts=complete.complete_coefficient_counts,
        complete_coefficient_energy=complete.complete_coefficient_energy,
        retained_coefficient_energy=selected.retained_coefficient_energy,
        coefficient_rms=complete.coefficient_rms,
        source_identities=complete.source_identities,
    )


def prepare_motion_chirplet_autoencoding(
    source: MotionChirpletSource,
    basis: MotionChirpletConfig,
    model_configuration: Mapping[str, object],
    source_configuration: Mapping[str, object],
    device: torch.device,
    sample_ids: Sequence[int],
    policy: BasisRejectionPolicy,
) -> PreparedTaskBasisAutoencoding:
    fields = sample_motion_chirplet_source(
        source,
        source_configuration,
        device,
        sample_ids,
    )
    target = _select_motion_chirplets(
        analyze_motion_chirplets(
            fields,
            source,
            basis,
            descriptor_width=int(
                model_configuration["metadata_rvq"]["descriptor_width"]
            ),
        ),
        policy,
    )
    return PreparedTaskBasisAutoencoding(
        source_reference=fields,
        target=target,
        encoder=task_basis_encoder_packet(
            target,
            empty_basis_rate_observations(
                target.intrinsic_graph.critical_log_epsilon
            ),
        ),
        policy=policy,
    )


def synthesize_motion_chirplets(
    rows: PackedBasisRows,
    recovered_geometry,
) -> PackedFiniteProductFields:
    """Synthesize only from decoded geometry and explicit coefficient rows."""

    return synthesize_finite_product_chirplets(
        recovered_geometry,
        rows,
    )


def _motion_time_metric_table(
    target: PackedMotionChirpletDocuments,
    metric_target_rows: PackedBasisRows,
    reconstruction: PackedBasisRows,
) -> TaskMetricTable:
    scalar_capacity = metric_target_rows.values.shape[1]
    union = basis_coefficient_union(
        metric_target_rows,
        reconstruction,
        scalar_capacity=scalar_capacity,
    )
    block_positions = (
        target.blocks.document_offsets.index_select(0, union.document_ids)
        + union.addresses[:, 0]
    )
    time_blocks = target.blocks.support_coordinates.index_select(
        0,
        block_positions,
    )[:, 0]
    group_coordinates, groups = torch.unique(
        torch.stack((union.document_ids, time_blocks), dim=1),
        dim=0,
        sorted=True,
        return_inverse=True,
    )
    group_count = group_coordinates.shape[0]
    target_present = union.target_present.to(torch.float32)
    reconstruction_present = union.reconstruction_present.to(torch.float32)
    matched_present = (
        union.target_present & union.reconstruction_present
    ).to(torch.float32)
    target_rows = sum_by(target_present, groups, group_count)
    reconstruction_rows = sum_by(
        reconstruction_present,
        groups,
        group_count,
    )
    matched_rows = sum_by(matched_present, groups, group_count)
    scalar_counts = sum_by(
        union.scalar_counts.to(torch.float32),
        groups,
        group_count,
    )
    lanes = torch.arange(scalar_capacity, device=union.target_values.device)
    live = lanes[None] < union.scalar_counts[:, None]
    scalar_groups = groups[:, None].expand_as(live)[live]
    scalar_documents = union.document_ids[:, None].expand_as(live)[live]
    histogram_kl = normalized_group_histogram_kl(
        union.target_values[live],
        union.reconstruction_values[live],
        scalar_groups,
        target.coefficient_rms.index_select(0, scalar_documents),
        group_count=group_count,
    )
    return TaskMetricTable(
        name="coefficient_time",
        axis_names=("source_identity", "time_frame"),
        axis_coordinates=torch.stack(
            (
                target.source_identities.index_select(
                    0,
                    group_coordinates[:, 0],
                ),
                group_coordinates[:, 1] * target.block_extents[0],
            ),
            dim=1,
        ),
        metric_names=(
            "autoencoding_coefficient_mse",
            "support_recall",
            "support_precision",
            "coefficient_histogram_kl",
        ),
        metric_columns=torch.stack(
            (
                sum_by(union.squared_error, groups, group_count)
                / scalar_counts.clamp_min(1.0),
                matched_rows / target_rows.clamp_min(1.0),
                matched_rows / reconstruction_rows.clamp_min(1.0),
                histogram_kl,
            ),
            dim=1,
        ),
    )


def motion_chirplet_task_metric_relation(
    basis: MotionChirpletConfig,
    prepared: PreparedTaskBasisAutoencoding,
    metric_target_rows: PackedBasisRows,
    metric_target_energy: torch.Tensor,
    reconstruction: PackedBasisRows,
) -> TaskMetricRelation:
    target = prepared.target
    return finite_product_chirplet_task_metric_relation(
        target,
        metric_target_rows,
        metric_target_energy,
        reconstruction,
        basis_name="finite_product_motion_chirplet_r3_t1_v1",
        address_names=(
            "block_ordinal",
            "time_frequency",
            "vertical_frequency",
            "horizontal_frequency",
            "time_chirp_rate_q16",
            "vertical_chirp_rate_q16",
            "horizontal_chirp_rate_q16",
        ),
        retained_population_tables=(
            "document",
            "coefficient_time",
            "coefficient_error_covariance",
            "coefficient_component_histogram",
        ),
        additional_tables=(
            _motion_time_metric_table(
                target,
                metric_target_rows,
                reconstruction,
            ),
        ),
    )


def motion_chirplet_source_metrics(
    source: MotionChirpletSource,
) -> Mapping[str, float | int]:
    return {}


__all__ = [
    "MOTION_MINIMUM_DESCRIPTOR_WIDTH",
    "MOTION_RUNTIME_SCALAR_COUNT",
    "MotionChirpletConfig",
    "MotionChirpletSource",
    "PackedMotionChirpletDocuments",
    "PackedMotionFields",
    "analyze_motion_chirplets",
    "motion_chirplet_config_from_mapping",
    "motion_chirplet_source_metrics",
    "motion_chirplet_task_metric_relation",
    "open_motion_chirplet_source",
    "prepare_motion_chirplet_autoencoding",
    "sample_motion_chirplet_source",
    "synthesize_motion_chirplets",
]
