"""Source-selected audio chirplet functionals for the shared SiT boundary."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import torch

from .audio_chirplet_analysis import (
    AudioWindowAnalysis,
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
    CompactFiniteProductLayout,
    FiniteProductBytePhases,
    FiniteProductStructure,
    FiniteProductSourcePlan,
    FiniteProductPlan,
    finite_product_acquisition_byte_counts,
    finite_product_byte_phases,
    PackedSampledFields,
    PackedBasisRowLayout,
    PackedCoefficientRowBoundary,
    PackedCoefficientRowStatisticalCoordinates,
    PackedSampledFieldGeometry,
    TaskBasisDocumentLayoutTemplateCache,
    sum_byte_terms,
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


def _audio_source_evaluation_byte_counts(
    field_geometry: PackedSampledFieldGeometry,
    coefficient_layout: CompactFiniteProductLayout,
    analysis: AudioWindowAnalysis,
    common: FiniteProductBytePhases,
) -> tuple[torch.Tensor, ...]:
    """Compose actual audio compiler, read, FFT, and pyramid byte phases."""

    sampled_rows = field_geometry.document_offsets.diff()
    runtime_scalar_counts = field_geometry.runtime_scalar_counts.to(torch.int64)
    coefficient_rows = coefficient_layout.document_row_offsets.diff()
    document_count = sampled_rows.shape[0]
    requested_window_samples = sampled_rows.new_zeros(document_count)
    maximum_family_window_samples = sampled_rows.new_zeros(document_count)
    window_counts = sampled_rows.new_zeros(document_count)
    maximum_family_window_counts = sampled_rows.new_zeros(document_count)
    for support in analysis.window_supports:
        window_documents = support.window_documents.to(
            dtype=torch.int64,
            device=sampled_rows.device,
        )
        family_window_counts = sampled_rows.new_zeros(document_count).index_add_(
            0, window_documents, torch.ones_like(window_documents)
        )
        window_counts += family_window_counts
        maximum_family_window_counts = torch.maximum(
            maximum_family_window_counts, family_window_counts
        )
        family_window_samples = sampled_rows.new_zeros(document_count).index_add_(
            0, window_documents, torch.full_like(window_documents, support.length)
        )
        requested_window_samples += family_window_samples
        maximum_family_window_samples = torch.maximum(
            maximum_family_window_samples, family_window_samples
        )
    maximum_family_pcm_scalars = maximum_family_window_samples * runtime_scalar_counts
    complete_pcm_scalars = sampled_rows * runtime_scalar_counts
    base_retained = common.retained_value_request + sum_byte_terms(
        sampled_rows,
        (
            (requested_window_samples, torch.int64, 2),
            (coefficient_rows, torch.int64, 3),
            (window_counts, torch.int64),
        ),
    )
    request_compiler_peak = base_retained + sum_byte_terms(
        sampled_rows,
        (
            (coefficient_rows, torch.int64, 18),
            (coefficient_rows, torch.bool),
            (maximum_family_window_samples, torch.int64, 3),
            (maximum_family_window_samples, torch.bool),
            (maximum_family_window_counts, torch.int64),
            (requested_window_samples, torch.int64),
        ),
    )
    dataset_read_peak = base_retained + sum_byte_terms(
        sampled_rows,
        (
            (sampled_rows, torch.int64, 10),
            (sampled_rows, torch.bool),
            (complete_pcm_scalars, torch.float32, 2),
            (requested_window_samples, torch.int64, 3),
        ),
    )
    fft_peak = base_retained + sum_byte_terms(
        sampled_rows,
        (
            (sampled_rows, torch.int64),
            (complete_pcm_scalars, torch.float32),
            (requested_window_samples, torch.int64),
            (maximum_family_pcm_scalars, torch.float32),
            (maximum_family_pcm_scalars, torch.complex64, 3),
            (maximum_family_window_samples, torch.float32, 3),
            (maximum_family_window_counts, torch.int64),
            (maximum_family_window_counts, torch.float32),
            (maximum_family_window_samples, torch.complex64),
            (coefficient_rows * runtime_scalar_counts, torch.complex64),
        ),
    )
    pyramid_peak = (
        base_retained
        + common.pyramid_execution
        + sum_byte_terms(
            sampled_rows,
            (
                (sampled_rows, torch.int64),
                (complete_pcm_scalars, torch.float32),
                (requested_window_samples, torch.int64),
            ),
        )
    )
    return request_compiler_peak, dataset_read_peak, fft_peak, pyramid_peak


def plan_audio_chirplet_source(
    population,
    chirplet: AudioChirpletConfig,
    descriptor_width: int,
    source_configuration: Mapping[str, object],
    device: torch.device,
    sample_ids: Sequence[int],
    layout_template_cache: TaskBasisDocumentLayoutTemplateCache,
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
            device="cpu",
        ),
        schedule.sample_ids,
        chirplet,
        layout_template_cache,
        device=device,
    )
    layout_operands = {
        "sample_rate": selected.media.sample_rate,
        "descriptor_width": descriptor_width,
    }
    coefficient_layout = compile_audio_compact_frame_document_layout(
        chirplet, compilation, **layout_operands
    )
    byte_phases = finite_product_byte_phases(
        compilation.analysis.structure.geometry,
        coefficient_layout,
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
        acquisition_byte_counts=finite_product_acquisition_byte_counts(
            byte_phases.value_compiler,
            *_audio_source_evaluation_byte_counts(
                compilation.analysis.structure.geometry,
                coefficient_layout,
                compilation.analysis,
                byte_phases,
            ),
        ),
    )


def materialize_audio_source_rows(
    planned: FiniteProductSourcePlan[
        AudioRateSelection,
        FiniteProductStructure,
    ],
    complete_row_storage_positions: torch.Tensor,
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
        planned.task_basis.analysis_plan,
        requested,
    )


def materialize_audio_clip_rows(
    planned: FiniteProductSourcePlan[
        AudioRateSelection,
        FiniteProductStructure,
    ],
    complete_row_storage_positions: torch.Tensor,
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
