"""Source-selected audio chirplet functionals for the shared SiT boundary."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import torch

from .audio_chirplet_analysis import (
    AudioChirpletPCMRequest,
    AudioChirpletWindowAnalysisAuthority,
    compile_audio_chirplet_pcm_request,
    compile_audio_chirplet_window_analysis_authority,
    compile_audio_complete_frame_document_layout,
    compile_audio_compact_frame_document_layout,
    materialize_audio_chirplet_requested_generator_rows,
)
from .audio_chirplet_rate_authority import (
    AudioChirpletRateAuthorityPopulation,
    AudioChirpletRateAuthoritySelection,
    audio_chirplet_donor_prior,
    open_audio_chirplet_rate_authority,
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
    CompactFiniteProductChirpletStructure,
    FiniteProductSourceDocumentPlan,
    FiniteProductTaskBasisDocumentPlan,
    PackedBasisRowLayout,
    PackedCoefficientRowBoundary,
    PackedCoefficientRowStatisticalCoordinates,
)


def _audio_analysis(
    compact: CompactFiniteProductChirpletStructure,
) -> AudioChirpletWindowAnalysisAuthority:
    match compact.analysis_plan:
        case AudioChirpletWindowAnalysisAuthority() as analysis:
            return analysis
        case unsupported:
            raise TypeError(f"unsupported audio analysis {unsupported!r}")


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
    *,
    complete_frontier: bool,
) -> FiniteProductSourceDocumentPlan[
    AudioChirpletRateAuthoritySelection,
    CompactFiniteProductChirpletStructure,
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
    schedule = selected.donor_source.schedule
    compilation = compile_audio_chirplet_window_analysis_authority(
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
    match complete_frontier:
        case True:
            coefficient_layout = compile_audio_complete_frame_document_layout(
                chirplet, compilation, **layout_operands
            )
        case False:
            coefficient_layout = compile_audio_compact_frame_document_layout(
                chirplet, compilation, **layout_operands
            )
    return FiniteProductSourceDocumentPlan(
        source_authority=selected,
        field_geometry=compilation.analysis.structure.geometry,
        task_basis=FiniteProductTaskBasisDocumentPlan(
            analysis_plan=compilation.compact,
            coefficient_layout=coefficient_layout,
        ),
        source_identities=selected.donor_source.schedule.sample_ids.to(
            device=device
        ),
        value_scalar_capacity=selected.media.channel_count * 2,
    )


def realize_audio_chirplet_complete_coefficient_pdf(
    population: AudioChirpletRateAuthorityPopulation,
    planned: FiniteProductSourceDocumentPlan[
        AudioChirpletRateAuthoritySelection,
        CompactFiniteProductChirpletStructure,
    ],
    chirplet: AudioChirpletConfig,
    device: torch.device,
    maximum_rows_per_cover: int,
) -> torch.Tensor:
    """Realize the external Opus prior against an unchanged source plan."""

    return audio_chirplet_donor_prior(
        planned.task_basis.coefficient_layout,
        planned.task_basis.analysis_plan,
        chirplet,
        population,
        planned.source_authority,
        device=device,
        maximum_rows_per_cover=maximum_rows_per_cover,
    )


def compile_requested_audio_chirplet_task_basis_values(
    planned: FiniteProductSourceDocumentPlan[
        AudioChirpletRateAuthoritySelection,
        CompactFiniteProductChirpletStructure,
    ],
    complete_row_storage_positions: torch.Tensor,
) -> AudioChirpletPCMRequest:
    """Lower stable complete storage positions to an exact pre-read request."""

    return compile_audio_chirplet_pcm_request(
        _audio_analysis(planned.task_basis.analysis_plan),
        planned.task_basis.coefficient_layout,
        planned.source_authority.donor_source.schedule.corpus_start_samples,
        complete_row_storage_positions,
    )


def materialize_requested_audio_chirplet_task_basis_values(
    planned: FiniteProductSourceDocumentPlan[
        AudioChirpletRateAuthoritySelection,
        CompactFiniteProductChirpletStructure,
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
        _audio_analysis(planned.task_basis.analysis_plan),
        requested,
    )


__all__ = [
    "audio_chirplet_coefficient_row_boundary",
    "compile_requested_audio_chirplet_task_basis_values",
    "materialize_requested_audio_chirplet_task_basis_values",
    "open_audio_chirplet_source",
    "plan_audio_chirplet_source",
    "realize_audio_chirplet_complete_coefficient_pdf",
]
