"""Parametric chromatic motion as ordinary ``R=3,T=1`` chirplet documents."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple

import torch

from codec.literal_numeric import literal_integer

from .header import (
    FiniteProductSourceDocumentPlan,
    FiniteProductChirpletFunctional,
    CompactFiniteProductChirpletStructure,
    PackedFiniteProductRequestedSourceBlockPlan,
    PackedSampledFieldGeometry,
    PackedSampledFields,
    box_muller_normal,
    compile_finite_product_task_basis_document_plan,
    compile_compact_finite_product_task_basis_document_plan,
    counter_uniforms,
    empty_geometry_payload_rows,
    finite_product_chirplet_functional_from_mapping,
    integer_range,
    packed_owner_ids,
    packed_owner_local_positions,
    packed_sampled_field_geometry,
)
from .parametric_scenegraph import (
    PackedParametricSceneSamples,
    ParametricSceneConfig,
    pack_parametric_scene_samples,
    parametric_scene_config_from_mapping,
    render_packed_motion_depth_max,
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


def _packed_motion_field_positions(
    scenes: PackedParametricSceneSamples,
    field_domain_extents: torch.Tensor,
    document_offsets: torch.Tensor,
    document_positions: torch.Tensor,
    field_positions: torch.Tensor,
) -> torch.Tensor:
    """Render the exact packed depth-max/bilinear acquisition functional."""

    positions = field_positions.to(dtype=torch.int64)
    selected_document_positions = document_positions.to(
        dtype=torch.int64,
        device=positions.device,
    )
    selected_document_offsets = document_offsets.to(
        dtype=torch.int64,
        device=positions.device,
    )
    field = render_packed_motion_depth_max(
        scenes,
        selected_document_offsets,
        selected_document_positions,
        positions,
        field_domain_extents,
    )
    active_documents = packed_owner_ids(selected_document_offsets)
    selected_documents = selected_document_positions.index_select(
        0, active_documents
    )
    lane_counters = (
        positions[:, None] * MOTION_RUNTIME_SCALAR_COUNT
        + torch.arange(
            MOTION_RUNTIME_SCALAR_COUNT,
            dtype=torch.int64,
            device=positions.device,
        )[None]
    )
    source_identities = scenes.source_identities.index_select(
        0, selected_documents
    )
    sampling_seeds = scenes.sampling_seeds.index_select(0, selected_documents)
    first_uniforms = counter_uniforms(
        source_identities[:, None],
        sampling_seeds[:, None],
        7407,
        lane_counters,
    )
    second_uniforms = counter_uniforms(
        source_identities[:, None],
        sampling_seeds[:, None],
        7408,
        lane_counters,
    )
    noise = box_muller_normal(
        first_uniforms,
        second_uniforms,
    ).to(field.dtype) * scenes.noise_standard_deviations.index_select(
        0, selected_documents
    )[:, None]
    receiver_live = counter_uniforms(
        source_identities,
        sampling_seeds,
        7409,
        positions,
    ).ge(
        scenes.receiver_dropout_probabilities.index_select(
            0, selected_documents
        )
    )
    return (field + noise).clamp(0.0, 1.0) * receiver_live[:, None]


def acquire_requested_motion_source_values(
    planned: FiniteProductSourceDocumentPlan[
        PackedParametricSceneSamples,
        CompactFiniteProductChirpletStructure,
    ],
    relation: PackedFiniteProductRequestedSourceBlockPlan,
    device: torch.device,
) -> PackedSampledFields:
    """Render the request's packed block-local motion positions."""

    values = _packed_motion_field_positions(
        planned.source_authority,
        planned.field_geometry.domain_extents,
        relation.geometry.document_offsets,
        relation.document_positions,
        relation.source_domain_ordinals.to(device=device),
    )
    return PackedSampledFields(
        values=values,
        geometry=relation.geometry,
    )


def materialize_motion_evaluation_sampled_fields(
    planned: FiniteProductSourceDocumentPlan[
        PackedParametricSceneSamples,
        CompactFiniteProductChirpletStructure,
    ],
    device: torch.device,
) -> PackedSampledFields:
    """Acquire the complete motion field at an explicit interpretation boundary."""

    document_positions = torch.arange(
        planned.field_geometry.domain_extents.shape[0],
        dtype=torch.int64,
        device=device,
    )
    documents = packed_owner_ids(planned.field_geometry.document_offsets)
    ordinals = packed_owner_local_positions(
        planned.field_geometry.document_offsets,
        documents,
    )
    values = _packed_motion_field_positions(
        planned.source_authority,
        planned.field_geometry.domain_extents,
        planned.field_geometry.document_offsets,
        document_positions,
        ordinals.to(device=device),
    )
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
    PackedParametricSceneSamples,
    CompactFiniteProductChirpletStructure,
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
        source_authority=pack_parametric_scene_samples(
            samples,
            device,
            volume_depth_capacity=source.scene.volume_extent_ranges[0][1],
            background_count_capacity=(
                source.scene.background_scatterer_count_range[1]
            ),
        ),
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
