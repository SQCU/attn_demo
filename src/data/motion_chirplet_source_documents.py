"""Parametric chromatic motion as ordinary ``R=3,T=1`` chirplet documents."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple

import torch
import torch.nn.functional as torch_functional

from .header import (
    AnalyzedTaskBasisSource,
    PackedBasisRows,
    PackedSampledFieldGeometry,
    PackedSampledFields,
    PreparedTaskBasisAutoencoding,
    TaskMetricRelation,
    empty_geometry_payload_rows,
    exclusive_prefix_offsets,
    integer_range,
    mixed_stream_seed,
)
from .finite_product_chirplet_documents import (
    FiniteProductChirpletFunctional,
    finite_product_chirplet_functional_digest_operands,
    finite_product_chirplet_functional_from_mapping,
    prepare_complete_finite_product_chirplet_documents,
)
from .finite_product_chirplet_relation import (
    finite_product_chirplet_task_metric_relation,
)
from .parametric_scenegraph import (
    ParametricSceneConfig,
    ParametricSceneSample,
    parametric_scene_config_from_mapping,
    render_parametric_volume_sequence,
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
        "parametric_scene_motion_chirplet_document_v1",
        int(source_identity),
        tuple(source.scene),
        source.support_extent_ranges,
        source.temporal_root_block_extents,
        source.frame_rate,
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


def _motion_field(
    source: MotionChirpletSource,
    sample: ParametricSceneSample,
    device: torch.device,
) -> torch.Tensor:
    time_count, height, width = sample.support_extents
    volume = render_parametric_volume_sequence(
        sample,
        time_count,
        device,
    )
    field = torch_functional.interpolate(
        volume.amax(1).permute(0, 3, 1, 2),
        size=(height, width),
        mode="bilinear",
        align_corners=False,
    ).permute(0, 2, 3, 1).clamp(0.0, 1.0)
    generator = torch.Generator(device=device)
    generator.manual_seed(
        mixed_stream_seed(
            sample.source_identity,
            sample.sampling_seed,
            7407,
        )
    )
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


def _sample_motion_chirplet_fields(
    source: MotionChirpletSource,
    sample_ids: Sequence[int],
    device: torch.device,
) -> PackedMotionFields:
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
    counts = torch.prod(extents, dim=1)
    geometry = PackedSampledFieldGeometry(
        document_offsets=exclusive_prefix_offsets(counts),
        domain_extents=extents,
        runtime_scalar_counts=torch.full(
            (len(samples),),
            MOTION_RUNTIME_SCALAR_COUNT,
            dtype=torch.int64,
            device=device,
        ),
    )
    values = tuple(
        _motion_field(source, sample, device)
        for sample in samples
    )
    return PackedMotionFields(
        samples=PackedSampledFields(
            values=torch.cat(values),
            geometry=geometry,
        ),
        source_identities=torch.tensor(
            tuple(sample.source_identity for sample in samples),
            dtype=torch.int64,
            device=device,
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


def analyze_motion_chirplet_source(
    source: MotionChirpletSource,
    basis: MotionChirpletConfig,
    model_configuration: Mapping[str, object],
    sample_ids: Sequence[int],
    device: torch.device,
) -> AnalyzedTaskBasisSource:
    fields = _sample_motion_chirplet_fields(
        source,
        sample_ids,
        device,
    )
    samples = fields.samples
    spacing_numerators, spacing_denominators = _axis_spacings(
        samples.geometry,
        source,
    )
    complete = prepare_complete_finite_product_chirplet_documents(
        samples,
        basis.functional,
        MOTION_TEMPORAL_AXIS_COUNT,
        source.temporal_root_block_extents,
        spacing_numerators,
        spacing_denominators,
        empty_geometry_payload_rows(
            fields.source_identities.shape[0],
            samples.values.device,
        ),
        descriptor_width=int(
            model_configuration["metadata_rvq"]["descriptor_width"]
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
    "MotionChirpletConfig",
    "MotionChirpletSource",
    "PackedMotionFields",
    "analyze_motion_chirplet_source",
    "motion_chirplet_config_from_mapping",
    "motion_chirplet_document_digest_operands",
    "motion_chirplet_task_metric_relation",
    "open_motion_chirplet_source",
]
