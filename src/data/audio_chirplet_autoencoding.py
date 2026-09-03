"""Source-selected audio chirplet functionals for the shared SiT boundary."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import torch

from .audio_chirplet_analysis import (
    analyze_audio_rows,
    compile_audio_pcm_request,
    compile_audio_frame,
    compile_audio_compact_frame_document_layout,
)
from .audio_chirplet_rate_authority import (
    AudioRatePopulation,
    AudioRateSelection,
    open_audio_chirplet_rate_authority,
    select_audio_chirplet_rate_authority,
)
from .audio_chirplet_types import (
    AudioChirpletConfig,
    WINDOW_FAMILY_ADDRESS_COLUMN,
)
from .audio_media import audio_clip_schedule_geometry, load_audio_media_population
from .dataset_service import read_dataset_position_rows
from .header import (
    FiniteProductStructure,
    FiniteProductSourcePlan,
    FiniteProductPlan,
    PackedSampledFields,
    PackedBasisRowLayout,
    PackedCoefficientRowBoundary,
    PackedCoefficientRowStatisticalCoordinates,
)


def audio_chirplet_coefficient_row_boundary(
    rows: PackedBasisRowLayout,
) -> PackedCoefficientRowBoundary:
    """Declare audio window-family population bands on the shared row path."""

    window_families = rows.addresses[:, WINDOW_FAMILY_ADDRESS_COLUMN].to(
        torch.int64
    )
    return PackedCoefficientRowBoundary(
        statistical_coordinates=PackedCoefficientRowStatisticalCoordinates(
            statistical_class_ids=torch.zeros_like(window_families),
            resolution_band_ids=window_families,
        ),
        scale_covariant_factors=torch.ones_like(
            window_families,
            dtype=torch.float64,
        ),
    )


def open_audio_chirplet_source(
    *,
    dataset_configuration: Mapping[str, object],
    source_configuration: Mapping[str, object],
):
    """Open the configured content-addressed audio population."""

    match (source_configuration, dataset_configuration):
        case (
            {"case": "audio_chirplet_codec_rate_authority_v1"},
            {
                "case": "audio_chirplet_rate_authority_datasets_v1",
                "media": Mapping() as media_dataset,
                "donor": Mapping() as donor_dataset,
            },
        ):
            return open_audio_chirplet_rate_authority(
                load_audio_media_population(
                    media_dataset,
                    source_configuration,
                ),
                donor_dataset,
                source_configuration,
            )
        case values:
            raise TypeError(f"unsupported audio source configuration {values!r}")


def plan_audio_chirplet_source(
    population,
    chirplet: AudioChirpletConfig,
    descriptor_width: int,
    source_configuration: Mapping[str, object],
    device: torch.device,
    sample_ids: Sequence[int],
) -> FiniteProductSourcePlan[
    AudioRateSelection,
    FiniteProductStructure,
]:
    """Compile immutable coefficient geometry without reading source PCM."""

    match source_configuration, population:
        case (
            {"case": "audio_chirplet_codec_rate_authority_v1"},
            AudioRatePopulation() as authority,
        ):
            selected = select_audio_chirplet_rate_authority(
                authority,
                sample_ids,
            )
        case values:
            raise TypeError(f"unsupported audio rate preparation {values!r}")
    schedule = selected.donor_source.schedule
    compilation = compile_audio_frame(
        audio_clip_schedule_geometry(
            selected.media,
            schedule,
            device=device,
        ),
        schedule.sample_ids.to(device=device),
        chirplet,
    )
    layout_operands = {
        "sample_rate": selected.media.sample_rate,
        "descriptor_width": descriptor_width,
    }
    coefficient_layout = compile_audio_compact_frame_document_layout(
        chirplet, compilation, **layout_operands
    )
    return FiniteProductSourcePlan(
        source_authority=selected,
        field_geometry=compilation.analysis.structure.geometry,
        task_basis=FiniteProductPlan(
            analysis_plan=compilation.compact,
            coefficient_layout=coefficient_layout,
        ),
        source_identities=selected.donor_source.schedule.sample_ids.to(
            device=device
        ),
        value_scalar_capacity=selected.media.channel_count * 2,
    )


def materialize_audio_source_rows(
    planned: FiniteProductSourcePlan[
        AudioRateSelection,
        FiniteProductStructure,
    ],
    complete_row_storage_positions: torch.Tensor,
    chirplet: AudioChirpletConfig,
    *,
    device: torch.device | str,
) -> torch.Tensor:
    """Compile, read, and analyze the selected source rows."""

    requested = compile_audio_pcm_request(
        planned.task_basis.analysis_plan,
        planned.task_basis.coefficient_layout,
        planned.source_authority.donor_source.schedule.corpus_start_samples,
        complete_row_storage_positions,
    )
    source = read_dataset_position_rows(
        planned.source_authority.media.dataset,
        planned.source_authority.media.corpus_blob,
        requested.source_sample_positions,
        row_scalar_count=planned.source_authority.media.channel_count,
        scalar_dtype=torch.float32,
        device=device,
    )
    return analyze_audio_rows(
        source,
        planned.source_authority.media.sample_rate,
        chirplet,
        planned.task_basis.analysis_plan,
        requested,
    )


def materialize_audio_clip_rows(
    planned: FiniteProductSourcePlan[
        AudioRateSelection,
        FiniteProductStructure,
    ],
    complete_row_storage_positions: torch.Tensor,
    chirplet: AudioChirpletConfig,
    clips: PackedSampledFields,
) -> torch.Tensor:
    """Analyze requested rows from the evaluation-retained PCM target."""

    requested = compile_audio_pcm_request(
        planned.task_basis.analysis_plan,
        planned.task_basis.coefficient_layout,
        clips.geometry.document_offsets[:-1],
        complete_row_storage_positions,
    )
    source_positions, source_request_positions = torch.unique(
        requested.source_sample_positions,
        sorted=True,
        return_inverse=True,
    )
    return analyze_audio_rows(
        (
            clips.values.index_select(0, source_positions),
            source_request_positions,
        ),
        planned.source_authority.media.sample_rate,
        chirplet,
        planned.task_basis.analysis_plan,
        requested,
    )


__all__ = [
    "audio_chirplet_coefficient_row_boundary",
    "materialize_audio_clip_rows",
    "materialize_audio_source_rows",
    "open_audio_chirplet_source",
    "plan_audio_chirplet_source",
]
