"""Parametric chromatic motion as ordinary ``R=3,T=1`` chirplet documents."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import NamedTuple

import torch

from .header import (
    AnalyzedTaskBasisSource,
    FiniteProductSourceDocumentPlan,
    PackedBasisRows,
    PackedSampledFieldGeometry,
    PackedSampledFields,
    PreparedTaskBasisAutoencoding,
    TaskMetricRelation,
    analyze_finite_product_chirplets,
    box_muller_normal,
    compile_finite_product_task_basis_document_plan,
    counter_uniforms,
    empty_geometry_payload_rows,
    finite_product_requested_source_block_relation,
    integer_range,
    materialize_finite_product_task_basis_documents,
    packed_sampled_field_geometry,
    restore_finite_product_requested_source_blocks,
)
from .finite_product_chirplet_documents import (
    FiniteProductChirpletFunctional,
    finite_product_chirplet_functional_digest_operands,
    finite_product_chirplet_functional_from_mapping,
)
from .finite_product_chirplet_relation import (
    finite_product_chirplet_task_metric_relation,
)
from .parametric_scenegraph import (
    ParametricSceneConfig,
    ParametricSceneSample,
    parametric_scene_config_from_mapping,
    render_parametric_volume_positions,
    sample_parametric_scene,
)


MOTION_AXIS_COUNT = 3
MOTION_TEMPORAL_AXIS_COUNT = 1
MOTION_RUNTIME_SCALAR_COUNT = 3
MOTION_SOURCE_FUNCTIONAL_VERSION = (
    "coordinate_addressable_parametric_scene_motion_v2"
)


class MotionChirpletConfig(NamedTuple):
    functional: FiniteProductChirpletFunctional


class MotionChirpletSource(NamedTuple):
    """Pure device-free procedural source configuration."""

    scene: ParametricSceneConfig
    support_extent_ranges: tuple[tuple[int, int], ...]
    temporal_root_block_extents: tuple[int]
    frame_rate: int


class PackedMotionFields(NamedTuple):
    """Shared sampled fields plus motion-owned source identities."""

    samples: PackedSampledFields
    source_identities: torch.Tensor


def motion_chirplet_config_from_mapping(
    values: Mapping[str, object],
) -> MotionChirpletConfig:
    return MotionChirpletConfig(
        finite_product_chirplet_functional_from_mapping(
            values,
            rank=MOTION_AXIS_COUNT,
            scope="motion chirplet",
        )
    )


def motion_chirplet_document_digest_operands(
    source: MotionChirpletSource,
    basis: MotionChirpletConfig,
    source_identity: int,
) -> tuple[object, ...]:
    """Canonical pure operands for one procedural motion document."""

    return (
        MOTION_SOURCE_FUNCTIONAL_VERSION,
        int(source_identity),
        tuple(source.scene),
        source.support_extent_ranges,
        source.temporal_root_block_extents,
        source.frame_rate,
        "native_volume_depth_max_then_align_corners_false_bilinear_v1",
        "mixed_uint64_box_muller_coordinate_noise_and_dropout_v1",
        finite_product_chirplet_functional_digest_operands(basis.functional),
    )


def _motion_source_from_mapping(
    values: Mapping[str, object],
) -> MotionChirpletSource:
    match values:
        case {
            "case": "parametric_scene_motion_chirplet_v1",
            "scene": Mapping() as scene,
            "support_extent_ranges": list() as support_extent_ranges,
            "temporal_root_block_extents": list() as temporal_root_extents,
            "frame_rate": int() as frame_rate,
        }:
            pass
        case unsupported:
            raise TypeError(f"unsupported motion source {unsupported!r}")
    selected_ranges = tuple(
        integer_range(value) for value in support_extent_ranges
    )
    match (
        selected_ranges,
        tuple(int(value) for value in temporal_root_extents),
    ):
        case (
            (
                (int(), int()),
                (int(), int()),
                (int(), int()),
            ),
            (int() as temporal_root_extent,),
        ):
            return MotionChirpletSource(
                scene=parametric_scene_config_from_mapping(scene),
                support_extent_ranges=selected_ranges,
                temporal_root_block_extents=(temporal_root_extent,),
                frame_rate=frame_rate,
            )
        case unsupported:
            raise TypeError(
                f"motion support extent ranges must have rank three: {unsupported!r}"
            )


def open_motion_chirplet_source(
    *,
    dataset_configuration: Mapping[str, object],
    source_configuration: Mapping[str, object],
) -> MotionChirpletSource:
    match dataset_configuration:
        case {
            "case": "procedural_source_v1",
            "identity": "parametric_scene_motion_v1",
        }:
            return _motion_source_from_mapping(source_configuration)
        case unsupported:
            raise TypeError(f"unsupported motion dataset {unsupported!r}")


def _motion_clean_field_positions(
    sample: ParametricSceneSample,
    field_positions: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Evaluate the exact depth-max/bilinear field at selected coordinates."""

    positions = field_positions.to(dtype=torch.int64, device=device)
    match positions.shape[0]:
        case 0:
            return torch.empty(
                (0, MOTION_RUNTIME_SCALAR_COUNT),
                dtype=torch.float32,
                device=device,
            )
        case _:
            pass
    _, field_height, field_width = sample.support_extents
    volume_depth, volume_height, volume_width = sample.volume_extents
    field_plane_extent = field_height * field_width
    time_positions = torch.div(
        positions,
        field_plane_extent,
        rounding_mode="floor",
    )
    field_plane_positions = torch.remainder(positions, field_plane_extent)
    field_rows = torch.div(
        field_plane_positions,
        field_width,
        rounding_mode="floor",
    )
    field_columns = torch.remainder(field_plane_positions, field_width)
    source_rows = (
        (field_rows.to(torch.float32) + 0.5)
        * (float(volume_height) / float(field_height))
        - 0.5
    )
    source_columns = (
        (field_columns.to(torch.float32) + 0.5)
        * (float(volume_width) / float(field_width))
        - 0.5
    )
    upper_rows = torch.floor(source_rows).to(torch.int64)
    left_columns = torch.floor(source_columns).to(torch.int64)
    lower_rows = upper_rows + 1
    right_columns = left_columns + 1
    lower_weights = source_rows - upper_rows.to(source_rows.dtype)
    right_weights = source_columns - left_columns.to(source_columns.dtype)
    upper_weights = 1.0 - lower_weights
    left_weights = 1.0 - right_weights
    support_rows = torch.stack(
        (upper_rows, upper_rows, lower_rows, lower_rows),
        dim=1,
    ).clamp(0, volume_height - 1)
    support_columns = torch.stack(
        (left_columns, right_columns, left_columns, right_columns),
        dim=1,
    ).clamp(0, volume_width - 1)
    support_weights = torch.stack(
        (
            upper_weights * left_weights,
            upper_weights * right_weights,
            lower_weights * left_weights,
            lower_weights * right_weights,
        ),
        dim=1,
    )
    native_plane_extent = volume_height * volume_width
    support_keys = (
        time_positions[:, None] * native_plane_extent
        + support_rows * volume_width
        + support_columns
    )
    unique_support_keys, support_inverse = torch.unique(
        support_keys.reshape(-1),
        sorted=True,
        return_inverse=True,
    )
    support_times = torch.div(
        unique_support_keys,
        native_plane_extent,
        rounding_mode="floor",
    )
    native_positions = torch.remainder(
        unique_support_keys,
        native_plane_extent,
    )
    depth_positions = torch.arange(
        volume_depth,
        dtype=torch.int64,
        device=device,
    )
    rendered = render_parametric_volume_positions(
        sample,
        support_times.repeat_interleave(volume_depth),
        (
            native_positions.repeat_interleave(volume_depth)
            + depth_positions.repeat(unique_support_keys.shape[0])
            * native_plane_extent
        ),
        device,
    ).reshape(unique_support_keys.shape[0], volume_depth, 3).amax(1)
    support_values = rendered.index_select(
        0,
        support_inverse,
    ).reshape(positions.shape[0], 4, MOTION_RUNTIME_SCALAR_COUNT)
    return (
        support_values * support_weights[:, :, None]
    ).sum(1).clamp(0.0, 1.0)


def _motion_field_positions(
    sample: ParametricSceneSample,
    field_positions: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Apply the one coordinate-addressable motion acquisition functional."""

    positions = field_positions.to(dtype=torch.int64, device=device)
    field = _motion_clean_field_positions(sample, positions, device)
    lane_counters = (
        positions[:, None] * MOTION_RUNTIME_SCALAR_COUNT
        + torch.arange(
            MOTION_RUNTIME_SCALAR_COUNT,
            dtype=torch.int64,
            device=device,
        )[None]
    )
    first_uniforms = counter_uniforms(
        sample.source_identity,
        sample.sampling_seed,
        7407,
        lane_counters,
    )
    second_uniforms = counter_uniforms(
        sample.source_identity,
        sample.sampling_seed,
        7408,
        lane_counters,
    )
    noise = box_muller_normal(
        first_uniforms,
        second_uniforms,
    ).to(field.dtype) * sample.noise_standard_deviation
    receiver_live = counter_uniforms(
        sample.source_identity,
        sample.sampling_seed,
        7409,
        positions,
    ).ge(sample.receiver_dropout_probability)
    return (field + noise).clamp(0.0, 1.0) * receiver_live[:, None]


def _motion_field(
    sample: ParametricSceneSample,
    device: torch.device,
) -> torch.Tensor:
    return _motion_field_positions(
        sample,
        torch.arange(
            math.prod(sample.support_extents),
            dtype=torch.int64,
            device=device,
        ),
        device,
    )


def sample_requested_motion_source_blocks(
    planned: FiniteProductSourceDocumentPlan[ParametricSceneSample],
    requested_document_block_ordinals: tuple[torch.Tensor, ...],
    device: torch.device,
) -> tuple[torch.Tensor, ...]:
    """Acquire only requested finite-product blocks in request order.

    Block ordinals are document-local C-order identities. Duplicate block
    requests share scene rendering and randomness, then reappear in their
    supplied positions. Terminal partial blocks use the finite-product
    functional's ordinary zero extension.
    """

    extents = planned.task_basis.analysis_plan.block_extents.to(
        dtype=torch.int64,
        device=device,
    )
    blocks: list[torch.Tensor] = []
    for document, (sample, requested_ordinals) in enumerate(
        zip(
            planned.source_samples,
            requested_document_block_ordinals,
            strict=True,
        )
    ):
        domain_extents = planned.field_geometry.domain_extents[document]
        relation = finite_product_requested_source_block_relation(
            requested_ordinals,
            domain_extents,
            extents,
        )
        selected_field = _motion_field_positions(
            sample,
            relation.unique_domain_ordinals,
            device,
        )
        blocks.append(
            restore_finite_product_requested_source_blocks(
                relation,
                selected_field,
            )
        )
    return tuple(blocks)


def plan_motion_chirplet_source(
    source: MotionChirpletSource,
    basis: MotionChirpletConfig,
    model_configuration: Mapping[str, object],
    sample_ids: Sequence[int],
    device: torch.device,
) -> FiniteProductSourceDocumentPlan[ParametricSceneSample]:
    """Sample deterministic source authority and compile structure only."""

    samples = tuple(
        sample_parametric_scene(
            source.scene,
            source.support_extent_ranges,
            int(source_identity),
            device,
        )
        for source_identity in sample_ids
    )
    extents = torch.tensor(
        tuple(sample.support_extents for sample in samples),
        dtype=torch.int64,
        device=device,
    )
    geometry = packed_sampled_field_geometry(
        extents,
        MOTION_RUNTIME_SCALAR_COUNT,
    )
    spacing_numerators, spacing_denominators = _axis_spacings(
        geometry,
        source,
    )
    return FiniteProductSourceDocumentPlan(
        source_samples=samples,
        field_geometry=geometry,
        task_basis=compile_finite_product_task_basis_document_plan(
            geometry,
            basis.functional,
            MOTION_TEMPORAL_AXIS_COUNT,
            source.temporal_root_block_extents,
            spacing_numerators,
            spacing_denominators,
            empty_geometry_payload_rows(
                len(samples),
                geometry.domain_extents.device,
            ),
            descriptor_width=int(
                model_configuration["metadata_rvq"]["descriptor_width"]
            ),
        ),
    )


def _axis_spacings(
    geometry: PackedSampledFieldGeometry,
    source: MotionChirpletSource,
) -> tuple[torch.Tensor, torch.Tensor]:
    document_count = geometry.document_offsets.shape[0] - 1
    numerators = torch.ones(
        document_count,
        MOTION_AXIS_COUNT,
        dtype=torch.int64,
        device=geometry.domain_extents.device,
    )
    denominators = torch.stack(
        (
            torch.full(
                (document_count,),
                source.frame_rate,
                dtype=torch.int64,
                device=geometry.domain_extents.device,
            ),
            geometry.domain_extents[:, 1],
            geometry.domain_extents[:, 2],
        ),
        dim=1,
    )
    return numerators, denominators


def materialize_motion_chirplet_source(
    planned: FiniteProductSourceDocumentPlan[ParametricSceneSample],
    device: torch.device,
) -> AnalyzedTaskBasisSource:
    """Temporarily materialize the complete field and coefficient target."""

    values = tuple(
        _motion_field(sample, device)
        for sample in planned.source_samples
    )
    samples = PackedSampledFields(
        values=torch.cat(values),
        geometry=planned.field_geometry,
    )
    fields = PackedMotionFields(
        samples=samples,
        source_identities=torch.tensor(
            tuple(
                sample.source_identity for sample in planned.source_samples
            ),
            dtype=torch.int64,
            device=device,
        ),
    )
    complete = materialize_finite_product_task_basis_documents(
        planned.task_basis,
        analyze_finite_product_chirplets(
            samples,
            planned.task_basis.analysis_plan,
        ),
    )
    return AnalyzedTaskBasisSource(
        complete=complete,
        source_reference=fields,
        produced_complete_coefficient_pdf=None,
    )


def motion_chirplet_task_metric_relation(
    basis: MotionChirpletConfig,
    prepared: PreparedTaskBasisAutoencoding,
    conditioning_rows: PackedBasisRows,
    conditioning_energy: torch.Tensor,
    reconstruction: PackedBasisRows,
) -> TaskMetricRelation:
    target = prepared.target
    match prepared.source_reference:
        case PackedMotionFields() as fields:
            pass
        case unsupported:
            raise TypeError(
                f"motion metric has no source evidence {unsupported!r}"
            )
    return finite_product_chirplet_task_metric_relation(
        fields.samples.geometry,
        basis.functional,
        fields.source_identities,
        target,
        conditioning_rows,
        conditioning_energy,
        reconstruction,
        prepared.encoder.complete_layout,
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
        temporal_axis_names=("time_frame",),
        retained_population_tables=(
            "document",
            "coefficient_time",
            "coefficient_error_covariance",
            "coefficient_component_histogram",
        ),
    )


__all__ = [
    "MOTION_SOURCE_FUNCTIONAL_VERSION",
    "MotionChirpletConfig",
    "MotionChirpletSource",
    "PackedMotionFields",
    "materialize_motion_chirplet_source",
    "motion_chirplet_config_from_mapping",
    "motion_chirplet_document_digest_operands",
    "motion_chirplet_task_metric_relation",
    "open_motion_chirplet_source",
    "plan_motion_chirplet_source",
    "sample_requested_motion_source_blocks",
]
