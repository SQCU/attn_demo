"""Parametric chromatic motion as ordinary ``R=3,T=1`` chirplet documents."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import NamedTuple

import torch

from codec.literal_numeric import literal_integer

from .header import (
    FiniteProductSourceDocumentPlan,
    FiniteProductChirpletFunctional,
    FiniteProductChirpletAnalysisPlan,
    PackedFiniteProductRequestedSourceBlockRelation,
    PackedSampledFieldGeometry,
    PackedSampledFields,
    box_muller_normal,
    compile_finite_product_task_basis_document_plan,
    compile_compact_finite_product_task_basis_document_plan,
    counter_uniforms,
    empty_geometry_payload_rows,
    finite_product_chirplet_functional_from_mapping,
    integer_range,
    packed_sampled_field_geometry,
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
class MotionChirpletConfig(NamedTuple):
    functional: FiniteProductChirpletFunctional


class MotionChirpletSource(NamedTuple):
    """Pure device-free procedural source configuration."""

    scene: ParametricSceneConfig
    support_extent_ranges: tuple[tuple[int, int], ...]
    temporal_root_block_extents: tuple[int]
    frame_rate: int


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


def _motion_source_from_mapping(
    values: Mapping[str, object],
) -> MotionChirpletSource:
    match values:
        case {
            "case": "parametric_scene_motion_chirplet_v1",
            "scene": Mapping() as scene,
            "support_extent_ranges": list() as support_extent_ranges,
            "temporal_root_block_extents": list() as temporal_root_extents,
            "frame_rate": frame_rate_value,
            **remaining,
        } if not remaining:
            pass
        case unsupported:
            raise TypeError(f"unsupported motion source {unsupported!r}")
    selected_ranges = tuple(
        integer_range(value) for value in support_extent_ranges
    )
    match (
        selected_ranges,
        tuple(
            literal_integer(value, "motion temporal root block extent")
            for value in temporal_root_extents
        ),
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
                frame_rate=literal_integer(frame_rate_value, "motion frame rate"),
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
            **remaining,
        } if not remaining:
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


def acquire_requested_motion_source_values(
    planned: FiniteProductSourceDocumentPlan[
        tuple[ParametricSceneSample, ...],
        FiniteProductChirpletAnalysisPlan,
    ],
    relation: PackedFiniteProductRequestedSourceBlockRelation,
    device: torch.device,
) -> PackedSampledFields:
    """Render only the generic request's deduplicated motion coordinates."""

    values = torch.empty(
        (
            relation.unique_domain_ordinals.shape[0],
            MOTION_RUNTIME_SCALAR_COUNT,
        ),
        dtype=torch.float32,
        device=device,
    )
    for active_document, document in enumerate(
        relation.document_positions.to(device="cpu").tolist()
    ):
        sample = planned.source_authority[document]
        start = relation.geometry.document_offsets[active_document]
        stop = relation.geometry.document_offsets[active_document + 1]
        values[start:stop] = _motion_field_positions(
            sample,
            relation.unique_domain_ordinals[start:stop],
            device,
        )
    return PackedSampledFields(
        values=values,
        geometry=relation.geometry,
    )


def materialize_motion_evaluation_sampled_fields(
    planned: FiniteProductSourceDocumentPlan[
        tuple[ParametricSceneSample, ...],
        FiniteProductChirpletAnalysisPlan,
    ],
    device: torch.device,
) -> PackedSampledFields:
    """Acquire the complete motion field at an explicit interpretation boundary."""

    counts = tuple(
        math.prod(sample.support_extents)
        for sample in planned.source_authority
    )
    values = torch.empty(
        (sum(counts), MOTION_RUNTIME_SCALAR_COUNT),
        dtype=torch.float32,
        device=device,
    )
    start = 0
    for sample, count in zip(planned.source_authority, counts, strict=True):
        values[start:start + count] = _motion_field_positions(
            sample,
            torch.arange(count, dtype=torch.int64, device=device),
            device,
        )
        start += count
    return PackedSampledFields(values, planned.field_geometry)


def plan_motion_chirplet_source(
    source: MotionChirpletSource,
    basis: MotionChirpletConfig,
    descriptor_width: int,
    sample_ids: Sequence[int],
    device: torch.device,
    *,
    complete_frontier: bool,
) -> FiniteProductSourceDocumentPlan[
    tuple[ParametricSceneSample, ...],
    FiniteProductChirpletAnalysisPlan,
]:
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
        extents.new_full(
            (extents.shape[0],),
            MOTION_RUNTIME_SCALAR_COUNT,
        ),
    )
    spacing_numerators, spacing_denominators = _axis_spacings(
        geometry,
        source,
    )
    planning_operands = (
        geometry,
        basis.functional,
        MOTION_TEMPORAL_AXIS_COUNT,
        source.temporal_root_block_extents,
        spacing_numerators,
        spacing_denominators,
        empty_geometry_payload_rows(
            len(samples), geometry.domain_extents.device
        ),
    )
    match complete_frontier:
        case True:
            task_basis = compile_finite_product_task_basis_document_plan(
                *planning_operands, descriptor_width=descriptor_width
            )
        case False:
            task_basis = compile_compact_finite_product_task_basis_document_plan(
                *planning_operands, descriptor_width=descriptor_width
            )
    return FiniteProductSourceDocumentPlan(
        source_authority=samples,
        field_geometry=geometry,
        task_basis=task_basis,
        source_identities=torch.as_tensor(
            tuple(int(value) for value in sample_ids),
            dtype=torch.int64,
            device=device,
        ),
        value_scalar_capacity=MOTION_RUNTIME_SCALAR_COUNT * 2,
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


__all__ = [
    "MotionChirpletConfig",
    "MotionChirpletSource",
    "acquire_requested_motion_source_values",
    "materialize_motion_evaluation_sampled_fields",
    "motion_chirplet_config_from_mapping",
    "open_motion_chirplet_source",
    "plan_motion_chirplet_source",
]
