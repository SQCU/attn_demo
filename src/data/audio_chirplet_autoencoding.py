"""Source-selected audio chirplet functionals for the shared SiT boundary."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import torch

from .audio_chirplet_analysis import (
    AudioChirpletPCMRequest,
    AudioChirpletWindowAnalysisAuthority,
    audio_chirplet_generator_requests_from_complete_rows,
    compile_audio_chirplet_pcm_request,
    compile_audio_chirplet_window_analysis_authority,
    compile_audio_complete_frame_document_layout,
    materialize_audio_chirplet_requested_generator_rows,
)
from .audio_chirplet_rate_authority import (
    AudioChirpletDonorPrior,
    AudioChirpletRateAuthorityPopulation,
    AudioChirpletRateAuthoritySelection,
    PackedAudioChirpletDonorMetricReceipt,
    audio_chirplet_donor_prior,
    open_audio_chirplet_rate_authority,
    select_audio_chirplet_donor_prior,
    select_audio_chirplet_rate_authority,
)
from .audio_chirplet_types import (
    AudioChirpletConfig,
    WINDOW_FAMILY_ADDRESS_COLUMN,
)
from .audio_media import (
    audio_clip_schedule_geometry,
    load_audio_media_population,
)
from .dataset_service import read_dataset_position_rows
from .header import (
    FiniteProductSourceDocumentPlan,
    FiniteProductTaskBasisDocumentPlan,
    PackedBasisRowLayout,
    PackedCoefficientRowBoundary,
    PackedCoefficientRowStatisticalCoordinates,
)


def audio_chirplet_row_statistical_coordinates(
    window_family_ids: torch.Tensor,
) -> PackedCoefficientRowStatisticalCoordinates:
    """Map explicit window-family ordinals to the configured population row."""

    return PackedCoefficientRowStatisticalCoordinates(
        statistical_class_ids=torch.zeros_like(window_family_ids),
        resolution_band_ids=window_family_ids,
    )


def audio_chirplet_coefficient_row_boundary(
    rows: PackedBasisRowLayout,
) -> PackedCoefficientRowBoundary:
    """Declare audio window-family population bands on the shared row path."""

    window_families = rows.addresses[:, WINDOW_FAMILY_ADDRESS_COLUMN].to(
        torch.int64
    )
    return PackedCoefficientRowBoundary(
        statistical_coordinates=audio_chirplet_row_statistical_coordinates(
            window_families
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
) -> FiniteProductSourceDocumentPlan[
    AudioChirpletRateAuthoritySelection,
    AudioChirpletWindowAnalysisAuthority,
]:
    """Compile immutable coefficient geometry without reading source PCM."""

    match source_configuration, population:
        case (
            {"case": "audio_chirplet_codec_rate_authority_v1"},
            AudioChirpletRateAuthorityPopulation() as authority,
        ):
            selected = select_audio_chirplet_rate_authority(
                authority,
                sample_ids,
            )
        case values:
            raise TypeError(f"unsupported audio rate preparation {values!r}")
    schedule = selected.source_schedule
    compilation = compile_audio_chirplet_window_analysis_authority(
        audio_clip_schedule_geometry(
            selected.media,
            schedule,
            device=device,
        ),
        schedule.sample_ids.to(device=device),
        chirplet,
    )
    complete_layout = compile_audio_complete_frame_document_layout(
        chirplet,
        compilation,
        sample_rate=selected.media.sample_rate,
        descriptor_width=descriptor_width,
    )
    return FiniteProductSourceDocumentPlan(
        source_authority=selected,
        field_geometry=compilation.analysis.structure.geometry,
        task_basis=FiniteProductTaskBasisDocumentPlan(
            analysis_plan=compilation.analysis,
            complete_layout=complete_layout,
        ),
        source_identities=selected.source_schedule.sample_ids.to(
            device=device
        ),
    )


def realize_audio_chirplet_complete_coefficient_pdf(
    population: AudioChirpletRateAuthorityPopulation,
    planned: FiniteProductSourceDocumentPlan[
        AudioChirpletRateAuthoritySelection,
        AudioChirpletWindowAnalysisAuthority,
    ],
    chirplet: AudioChirpletConfig,
    device: torch.device,
    maximum_rows_per_cover: int,
) -> tuple[torch.Tensor, PackedAudioChirpletDonorMetricReceipt]:
    """Realize the external Opus prior against an unchanged source plan."""

    donor = audio_chirplet_donor_prior(
        planned.task_basis.complete_layout,
        chirplet,
        select_audio_chirplet_donor_prior(
            population,
            planned.source_authority.source_schedule,
        ),
        device=device,
        maximum_rows_per_cover=maximum_rows_per_cover,
    )
    match donor:
        case AudioChirpletDonorPrior(complete_coefficient_pdf, metrics):
            return complete_coefficient_pdf, metrics


def compile_requested_audio_chirplet_task_basis_values(
    planned: FiniteProductSourceDocumentPlan[
        AudioChirpletRateAuthoritySelection,
        AudioChirpletWindowAnalysisAuthority,
    ],
    complete_row_storage_positions: torch.Tensor,
) -> AudioChirpletPCMRequest:
    """Lower stable complete storage positions to an exact pre-read request."""

    prepared = planned.task_basis.complete_layout.prepared
    storage_positions = complete_row_storage_positions.to(
        dtype=torch.int64,
        device=prepared.rows.addresses.device,
    )
    document_positions = prepared.rows.document_ids.index_select(
        0,
        storage_positions,
    )
    complete_row_positions = prepared.rows.complete_row_positions.index_select(
        0,
        storage_positions,
    )
    document_generators, generator_rows = (
        audio_chirplet_generator_requests_from_complete_rows(
            planned.task_basis.analysis_plan,
            prepared.serialized_input_row_positions,
            prepared.rows.document_offsets,
            document_positions,
            complete_row_positions,
        )
    )
    return compile_audio_chirplet_pcm_request(
        planned.task_basis.analysis_plan,
        planned.source_authority.source_schedule.corpus_start_samples.to(
            device=storage_positions.device
        ),
        document_positions,
        document_generators,
        generator_rows,
    )


def materialize_requested_audio_chirplet_task_basis_values(
    planned: FiniteProductSourceDocumentPlan[
        AudioChirpletRateAuthoritySelection,
        AudioChirpletWindowAnalysisAuthority,
    ],
    requested: AudioChirpletPCMRequest,
    chirplet: AudioChirpletConfig,
    *,
    device: torch.device | str,
) -> torch.Tensor:
    """Read and analyze only the selected request's required source samples."""

    source = read_dataset_position_rows(
        planned.source_authority.media.dataset,
        planned.source_authority.media.corpus_blob,
        requested.source_sample_positions,
        row_scalar_count=planned.source_authority.media.channel_count,
        scalar_dtype=torch.float32,
        device=device,
    )
    return materialize_audio_chirplet_requested_generator_rows(
        source,
        planned.source_authority.media.sample_rate,
        chirplet,
        planned.task_basis.analysis_plan,
        requested,
    )


__all__ = [
    "audio_chirplet_coefficient_row_boundary",
    "audio_chirplet_row_statistical_coordinates",
    "compile_requested_audio_chirplet_task_basis_values",
    "materialize_requested_audio_chirplet_task_basis_values",
    "open_audio_chirplet_source",
    "plan_audio_chirplet_source",
    "realize_audio_chirplet_complete_coefficient_pdf",
]
