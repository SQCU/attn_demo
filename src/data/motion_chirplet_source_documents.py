"""Parametric chromatic motion as ordinary ``R=3,T=1`` chirplet documents."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple

import torch
import torch.nn.functional as torch_functional

from . import basis_geometry as geometry_schema
from .basis_rows import (
    PackedBasisRefinementGraph,
    PackedBasisRows,
)
from .coefficient_population_preconditioning import (
    CoefficientPopulationPreconditioning,
    bind_configured_coefficient_preconditioning,
)
from .document_lowering import empty_geometry_payload_rows
from .finite_product_chirplet import (
    CHIRP_RATE_Q16_DENOMINATOR,
    PackedFiniteProductBlockCoordinates,
    PackedFiniteProductFields,
    synthesize_finite_product_chirplets,
)
from .finite_product_chirplet_documents import (
    finite_product_chirplet_coefficient_row_boundary,
    prepare_complete_finite_product_chirplet_documents,
)
from .finite_product_chirplet_relation import (
    finite_product_chirplet_task_metric_relation,
    finite_product_chirplet_temporal_metric_table,
)
from .model_tensor_packets import (
    empty_basis_rate_observations,
    task_basis_encoder_packet,
)
from .header import (
    document_coefficient_row_budgets,
    realize_uniform_coefficient_row_budget,
)
from .parametric_scenegraph import (
    ParametricSceneConfig,
    ParametricSceneSample,
    parametric_scene_config_from_mapping,
    render_parametric_volume_sequence,
    sample_parametric_scene,
)
from .source_sampling import (
    exclusive_prefix_offsets,
    integer_range,
    mixed_stream_seed,
)
from .task_basis_types import (
    PreparedTaskBasisAutoencoding,
    UniformCoefficientRowPDFPreparation,
)
from .task_metric_relation import TaskMetricRelation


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
    support_rms_law: str


class MotionChirpletSource(NamedTuple):
    scene: ParametricSceneConfig
    support_extent_ranges: tuple[tuple[int, int], ...]
    temporal_root_block_extents: tuple[int]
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
    support_rms: torch.Tensor
    source_identities: torch.Tensor


class AnalyzedMotionChirpletSource(NamedTuple):
    fields: PackedMotionFields
    complete: PackedMotionChirpletDocuments


def motion_chirplet_config_from_mapping(
    values: Mapping[str, object],
) -> MotionChirpletConfig:
    match values:
        case {
            "block_extents": list() as block_extents,
            "chirp_rates_cycles_per_block": list() as chirp_rates,
            "boundary_law": "periodic_block_zero_extended_terminal_v1" as boundary,
            "support_rms_law": (
                "document_coefficient_row_l2_rms_v1" as support_rms_law
            ),
            **remaining,
        }:
            match tuple(remaining):
                case ():
                    pass
                case unsupported:
                    raise TypeError(
                        "unsupported motion chirplet operands "
                        f"{unsupported!r}"
                    )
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
        support_rms_law=support_rms_law,
    )



def _motion_source_from_mapping(
    values: Mapping[str, object],
    device: torch.device,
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
        torch.tensor(
            source.temporal_root_block_extents,
            dtype=torch.int64,
            device=fields.values.device,
        ),
        MOTION_ADDRESS_COLUMN_COUNT,
        spacing_numerators,
        spacing_denominators,
        empty_geometry_payload_rows(
            fields.source_identities.shape[0],
            fields.values.device,
        ),
        support_rms_law=basis.support_rms_law,
        descriptor_width=descriptor_width,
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
        support_rms=complete.support_rms,
        source_identities=fields.source_identities,
    )


def _select_motion_chirplets(
    complete: PackedMotionChirpletDocuments,
    selection_preparation: UniformCoefficientRowPDFPreparation,
) -> PackedMotionChirpletDocuments:
    budgets = document_coefficient_row_budgets(
        complete.source_identities,
        selection_preparation.coefficient_row_budget,
        replay_seed=selection_preparation.replay_seed,
        device=complete.complete_rows.values.device,
    )
    selected = realize_uniform_coefficient_row_budget(
        complete.complete_rows,
        complete.intrinsic_graph,
        complete.complete_coefficient_energy,
        budgets,
        complete.source_identities,
        replay_seed=selection_preparation.replay_seed,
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
        support_rms=complete.support_rms,
        source_identities=complete.source_identities,
    )


def analyze_motion_chirplet_source(
    source: MotionChirpletSource,
    basis: MotionChirpletConfig,
    model_configuration: Mapping[str, object],
    source_configuration: Mapping[str, object],
    device: torch.device,
    sample_ids: Sequence[int],
) -> AnalyzedMotionChirpletSource:
    fields = sample_motion_chirplet_source(
        source,
        source_configuration,
        device,
        sample_ids,
    )
    return AnalyzedMotionChirpletSource(
        fields,
        analyze_motion_chirplets(
            fields,
            source,
            basis,
            descriptor_width=int(
                model_configuration["metadata_rvq"]["descriptor_width"]
            ),
        ),
    )


def prepare_analyzed_motion_chirplet_autoencoding(
    analyzed: AnalyzedMotionChirpletSource,
    selection_preparation: UniformCoefficientRowPDFPreparation,
    coefficient_preconditioning: CoefficientPopulationPreconditioning,
) -> PreparedTaskBasisAutoencoding:
    target = _select_motion_chirplets(
        analyzed.complete,
        selection_preparation,
    )
    boundary = finite_product_chirplet_coefficient_row_boundary(
        target.complete_rows
    )
    return PreparedTaskBasisAutoencoding(
        source_reference=analyzed.fields,
        target=target,
        encoder=task_basis_encoder_packet(
            target,
            empty_basis_rate_observations(
                target.rows.document_offsets,
                target.intrinsic_graph.critical_log_epsilon
            ),
            bind_configured_coefficient_preconditioning(
                coefficient_preconditioning,
                boundary,
                target.complete_rows.values,
            ),
        ),
        selection_preparation=selection_preparation,
    )


def prepare_motion_chirplet_autoencoding(
    source: MotionChirpletSource,
    basis: MotionChirpletConfig,
    model_configuration: Mapping[str, object],
    source_configuration: Mapping[str, object],
    device: torch.device,
    sample_ids: Sequence[int],
    selection_preparation: UniformCoefficientRowPDFPreparation,
    coefficient_preconditioning: CoefficientPopulationPreconditioning,
) -> PreparedTaskBasisAutoencoding:
    return prepare_analyzed_motion_chirplet_autoencoding(
        analyze_motion_chirplet_source(
            source,
            basis,
            model_configuration,
            source_configuration,
            device,
            sample_ids,
        ),
        selection_preparation,
        coefficient_preconditioning,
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


def motion_chirplet_task_metric_relation(
    basis: MotionChirpletConfig,
    prepared: PreparedTaskBasisAutoencoding,
    conditioning_rows: PackedBasisRows,
    conditioning_energy: torch.Tensor,
    reconstruction: PackedBasisRows,
) -> TaskMetricRelation:
    target = prepared.target
    return finite_product_chirplet_task_metric_relation(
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
        retained_population_tables=(
            "document",
            "coefficient_time",
            "coefficient_error_covariance",
            "coefficient_component_histogram",
        ),
        additional_tables=(
            finite_product_chirplet_temporal_metric_table(
                target,
                target.complete_rows,
                reconstruction,
                prepared.encoder.complete_layout,
                temporal_axis_names=("time_frame",),
            ),
        ),
    )


def motion_chirplet_source_metrics(
    source: MotionChirpletSource,
) -> Mapping[str, float | int]:
    return {}


__all__ = [
    "AnalyzedMotionChirpletSource",
    "MOTION_MINIMUM_DESCRIPTOR_WIDTH",
    "MOTION_RUNTIME_SCALAR_COUNT",
    "MotionChirpletConfig",
    "MotionChirpletSource",
    "PackedMotionChirpletDocuments",
    "PackedMotionFields",
    "analyze_motion_chirplets",
    "analyze_motion_chirplet_source",
    "motion_chirplet_config_from_mapping",
    "motion_chirplet_source_metrics",
    "motion_chirplet_task_metric_relation",
    "open_motion_chirplet_source",
    "prepare_analyzed_motion_chirplet_autoencoding",
    "prepare_motion_chirplet_autoencoding",
    "sample_motion_chirplet_source",
    "synthesize_motion_chirplets",
]
