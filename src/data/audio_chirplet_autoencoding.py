"""Source-selected audio chirplet functionals for the shared SiT boundary."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple
import torch

from .audio_chirplet_analysis import (
    AudioChirpletRequestedAnalysisPlan,
    AudioCompleteFrameAnalysisPlan,
    audio_chirplet_coefficient_document_authority,
    audio_chirplet_generator_requests_from_complete_rows,
    compile_audio_chirplet_requested_analysis_plan,
    compile_audio_complete_frame_analysis_plan,
    compile_audio_complete_frame_document_layout,
    materialize_audio_chirplet_requested_generator_rows,
)
from .audio_chirplet_rate_authority import (
    AudioChirpletDonorPrior,
    AudioChirpletRateAuthorityPopulation,
    AudioChirpletRateAuthoritySelection,
    PackedAudioChirpletDonorMetricReceipt,
    audio_chirplet_donor_prior,
    immutable_audio_chirplet_source_intervals,
    open_audio_chirplet_rate_authority,
    sample_opus_packet_donor_observation,
    select_audio_chirplet_rate_authority,
)
from .audio_chirplet_types import (
    AudioChirpletConfig,
    WINDOW_FAMILY_ADDRESS_COLUMN,
)
from .audio_media import (
    audio_clip_schedule_geometry,
    load_audio_media_population,
    read_audio_sample_rows,
)
from .header import (
    CoefficientRowPopulationCoordinateLaw,
    CompleteTaskBasisDocumentLayout,
    ImmutableCoefficientDocumentAuthority,
    PackedBasisRowLayout,
    PackedCoefficientRowBoundary,
    PackedCoefficientRowStatisticalCoordinates,
)


AUDIO_CHIRPLET_POPULATION_COORDINATE_LAW: CoefficientRowPopulationCoordinateLaw = (
    "window_family_address_column_0"
)


class PlannedAudioChirpletSource(NamedTuple):
    """Value-free source selection, row plan, and immutable authority."""

    selection: AudioChirpletRateAuthoritySelection
    analysis: AudioCompleteFrameAnalysisPlan
    complete_layout: CompleteTaskBasisDocumentLayout
    coefficient_documents: ImmutableCoefficientDocumentAuthority
    donor_receipts: tuple[PackedAudioChirpletDonorMetricReceipt, ...]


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
        coordinate_law=AUDIO_CHIRPLET_POPULATION_COORDINATE_LAW,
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
    model_configuration: Mapping[str, object],
    source_configuration: Mapping[str, object],
    complete_coefficient_pdf_producer: str,
    device: torch.device,
    sample_ids: Sequence[int],
) -> PlannedAudioChirpletSource:
    """Compile immutable coefficient geometry without reading source PCM."""

    match source_configuration, population:
        case (
            {"case": "audio_chirplet_codec_rate_authority_v1"},
            AudioChirpletRateAuthorityPopulation() as authority,
        ):
            selected = select_audio_chirplet_rate_authority(
                authority,
                sample_ids,
                complete_coefficient_pdf_producer,
            )
        case values:
            raise TypeError(f"unsupported audio rate preparation {values!r}")
    source_intervals = immutable_audio_chirplet_source_intervals(selected)
    schedule = selected.source_schedule
    analysis_plan = compile_audio_complete_frame_analysis_plan(
        audio_clip_schedule_geometry(
            selected.population.media,
            schedule,
            device=device,
        ),
        schedule.sample_ids.to(device=device),
        chirplet,
    )
    coefficient_documents = audio_chirplet_coefficient_document_authority(
        source_intervals,
        chirplet,
        analysis_plan.complete_layout_topology_sha256,
        sample_rate=selected.population.media.sample_rate,
        channel_count=selected.population.media.channel_count,
    )
    metadata = model_configuration["metadata_rvq"]
    complete_layout = compile_audio_complete_frame_document_layout(
        chirplet,
        analysis_plan,
        sample_rate=selected.population.media.sample_rate,
        descriptor_width=int(metadata["descriptor_width"]),
    )
    return PlannedAudioChirpletSource(
        selection=selected,
        analysis=analysis_plan,
        complete_layout=complete_layout,
        coefficient_documents=coefficient_documents,
        donor_receipts=(),
    )


def realize_planned_audio_chirplet_complete_coefficient_pdf(
    planned: PlannedAudioChirpletSource,
    chirplet: AudioChirpletConfig,
) -> tuple[torch.Tensor, PlannedAudioChirpletSource]:
    """Realize uniform or Opus PDF before any target-source value read."""

    match planned.selection.donor_selections:
        case ():
            return (
                torch.ones(
                    planned.complete_layout.prepared.rows.addresses.shape[0],
                    dtype=torch.float32,
                    device=(
                        planned.complete_layout.prepared.rows.addresses.device
                    ),
                ),
                planned,
            )
        case (donor_selection,):
            donor = audio_chirplet_donor_prior(
                planned.complete_layout,
                chirplet,
                sample_opus_packet_donor_observation(
                    donor_selection,
                    device=(
                        planned.complete_layout.prepared.rows.addresses.device
                    ),
                ),
            )
        case unsupported:
            raise TypeError(
                "audio PDF producer has incompatible planned donor relation "
                f"{unsupported!r}"
            )
    match donor:
        case AudioChirpletDonorPrior(complete_coefficient_pdf, metrics):
            return complete_coefficient_pdf, planned._replace(
                selection=planned.selection._replace(donor_selections=()),
                donor_receipts=(metrics,),
            )


def request_planned_audio_chirplet_rows(
    planned: PlannedAudioChirpletSource,
    complete_row_storage_positions: torch.Tensor,
) -> AudioChirpletRequestedAnalysisPlan:
    """Lower stable complete storage positions to an exact pre-read request."""

    prepared = planned.complete_layout.prepared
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
            planned.analysis,
            prepared.serialized_input_row_positions,
            prepared.rows.document_offsets,
            document_positions,
            complete_row_positions,
        )
    )
    return compile_audio_chirplet_requested_analysis_plan(
        planned.analysis,
        planned.selection.source_schedule.corpus_start_samples.to(
            device=storage_positions.device
        ),
        document_positions,
        document_generators,
        generator_rows,
    )


def materialize_planned_audio_chirplet_rows(
    planned: PlannedAudioChirpletSource,
    requested: AudioChirpletRequestedAnalysisPlan,
    chirplet: AudioChirpletConfig,
    *,
    device: torch.device | str,
) -> torch.Tensor:
    """Read and analyze only the selected request's required source samples."""

    source = read_audio_sample_rows(
        planned.selection.population.media,
        requested.source_sample_positions,
        device=device,
    )
    return materialize_audio_chirplet_requested_generator_rows(
        source,
        planned.selection.population.media.sample_rate,
        chirplet,
        planned.analysis,
        requested,
    )


__all__ = [
    "AUDIO_CHIRPLET_POPULATION_COORDINATE_LAW",
    "PlannedAudioChirpletSource",
    "audio_chirplet_coefficient_row_boundary",
    "audio_chirplet_row_statistical_coordinates",
    "materialize_planned_audio_chirplet_rows",
    "open_audio_chirplet_source",
    "plan_audio_chirplet_source",
    "realize_planned_audio_chirplet_complete_coefficient_pdf",
    "request_planned_audio_chirplet_rows",
]
