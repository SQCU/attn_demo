"""Source-selected audio chirplet functionals for the shared SiT boundary."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import torch

from .audio_chirplet_analysis import (
    analyze_audio_chirplet_complete_frame,
    audio_chirplet_coefficient_document_authority,
    compile_audio_complete_frame_analysis_plan,
)
from .audio_chirplet_rate_authority import (
    AudioChirpletDonorPrior,
    AudioChirpletDonorPriorOperands,
    AudioChirpletRateAuthorityPopulation,
    AudioChirpletSourceEvidence,
    audio_chirplet_donor_prior,
    immutable_audio_chirplet_source_intervals,
    open_audio_chirplet_rate_authority,
    sample_opus_packet_donor_observation,
    sample_audio_chirplet_source_clips,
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
from .header import (
    AnalyzedTaskBasisSource,
    CoefficientRowPopulationCoordinateLaw,
    CompleteTaskBasisDocuments,
    PackedBasisRows,
    PackedCoefficientRowBoundary,
    PackedCoefficientRowStatisticalCoordinates,
)


AUDIO_CHIRPLET_POPULATION_COORDINATE_LAW: CoefficientRowPopulationCoordinateLaw = (
    "window_family_address_column_0"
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
    rows: PackedBasisRows,
) -> PackedCoefficientRowBoundary:
    """Declare audio window-family population bands on the shared row path."""

    window_families = rows.layout.addresses[:, WINDOW_FAMILY_ADDRESS_COLUMN].to(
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


def analyze_audio_chirplet_source(
    population,
    chirplet,
    model_configuration: Mapping[str, object],
    source_configuration: Mapping[str, object],
    complete_coefficient_pdf_producer: str,
    device: torch.device,
    sample_ids: Sequence[int],
) -> AnalyzedTaskBasisSource:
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
    clips = sample_audio_chirplet_source_clips(selected, device=device)
    metadata = model_configuration["metadata_rvq"]
    complete_analysis = analyze_audio_chirplet_complete_frame(
        clips,
        chirplet,
        analysis_plan,
        descriptor_width=int(metadata["descriptor_width"]),
    )
    complete = complete_analysis.complete
    match selected.donor_selections:
        case ():
            donor_prior_operands = ()
        case (donor,):
            donor_prior_operands = (
                AudioChirpletDonorPriorOperands(
                    donor,
                    complete_analysis.generator_to_serialized_row_positions,
                ),
            )
        case unsupported:
            raise TypeError(
                f"unsupported audio donor selections {unsupported!r}"
            )
    return AnalyzedTaskBasisSource(
        complete=complete,
        source_reference=AudioChirpletSourceEvidence(
            source_clips=clips,
            coefficient_documents=coefficient_documents,
            donor_prior_operands=donor_prior_operands,
            donor_receipts=(),
        ),
    )


def realize_audio_chirplet_complete_coefficient_pdf(
    source_evidence: AudioChirpletSourceEvidence,
    complete: CompleteTaskBasisDocuments,
    chirplet: AudioChirpletConfig,
) -> tuple[torch.Tensor, AudioChirpletSourceEvidence]:
    """Realize the explicitly selected Opus prior after source analysis."""

    match source_evidence.donor_prior_operands:
        case (AudioChirpletDonorPriorOperands(
            donor_selection,
            generator_to_serialized_row_positions,
        ),):
            donor = audio_chirplet_donor_prior(
                complete,
                generator_to_serialized_row_positions,
                chirplet,
                sample_opus_packet_donor_observation(
                    donor_selection,
                    device=complete.values.device,
                ),
            )
        case unsupported:
            raise TypeError(
                "audio Opus PDF producer has incompatible source evidence "
                f"{unsupported!r}"
            )
    match donor:
        case AudioChirpletDonorPrior(complete_coefficient_pdf, metrics):
            return complete_coefficient_pdf, source_evidence._replace(
                donor_prior_operands=(),
                donor_receipts=(metrics,),
            )


__all__ = [
    "AUDIO_CHIRPLET_POPULATION_COORDINATE_LAW",
    "analyze_audio_chirplet_source",
    "audio_chirplet_coefficient_row_boundary",
    "audio_chirplet_row_statistical_coordinates",
    "open_audio_chirplet_source",
    "realize_audio_chirplet_complete_coefficient_pdf",
]
