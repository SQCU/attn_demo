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

    int_bytes = torch.int64.itemsize
    float_bytes = torch.float32.itemsize
    complex_bytes = torch.complex64.itemsize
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
        family_window_counts = sampled_rows.new_zeros(document_count)
        family_window_counts.index_add_(
            0,
            window_documents,
            torch.ones_like(window_documents),
        )
        window_counts += family_window_counts
        maximum_family_window_counts = torch.maximum(
            maximum_family_window_counts,
            family_window_counts,
        )
        family_window_samples = sampled_rows.new_zeros(document_count)
        family_window_samples.index_add_(
            0,
            window_documents,
            torch.full_like(window_documents, support.length),
        )
        requested_window_samples += family_window_samples
        maximum_family_window_samples = torch.maximum(
            maximum_family_window_samples,
            family_window_samples,
        )
    maximum_family_pcm_scalars = (
        maximum_family_window_samples * runtime_scalar_counts
    )
    complete_pcm_scalars = sampled_rows * runtime_scalar_counts

    source_sample_positions = requested_window_samples * int_bytes
    packed_source_positions = sampled_rows * int_bytes
    window_live_positions = requested_window_samples * int_bytes
    leaf_positions = coefficient_rows * int_bytes
    window_positions = window_counts * int_bytes
    leaf_window_positions = coefficient_rows * int_bytes
    leaf_frequency_positions = coefficient_rows * int_bytes

    retained_pcm_request = (
        source_sample_positions
        + window_live_positions
        + leaf_positions
        + window_positions
        + leaf_window_positions
        + leaf_frequency_positions
    )

    generator_source_templates = coefficient_rows * int_bytes
    family_generator_mask = coefficient_rows * torch.bool.itemsize
    family_generators = coefficient_rows * int_bytes
    family_runs = coefficient_rows * int_bytes
    family_repeats = coefficient_rows * int_bytes
    generator_leaf_origins = coefficient_rows * int_bytes
    local_leaf_positions = coefficient_rows * int_bytes
    leaf_position_parts = coefficient_rows * int_bytes
    selected_window_axes = coefficient_rows * int_bytes
    selected_window_steps = coefficient_rows * int_bytes
    repeated_window_steps = coefficient_rows * int_bytes
    source_window_parts = coefficient_rows * int_bytes
    concatenated_source_windows = coefficient_rows * int_bytes
    selected_frequency_axes = coefficient_rows * int_bytes
    selected_frequency_steps = coefficient_rows * int_bytes
    repeated_frequency_steps = coefficient_rows * int_bytes
    source_frequency_parts = coefficient_rows * int_bytes
    window_unique_sort_keys = coefficient_rows * int_bytes
    window_unique_sort_positions = coefficient_rows * int_bytes
    local_samples = maximum_family_window_samples * int_bytes
    window_live_mask = maximum_family_window_samples * torch.bool.itemsize
    window_documents = maximum_family_window_counts * int_bytes
    expanded_document_starts = maximum_family_window_samples * int_bytes
    source_sample_sums = maximum_family_window_samples * int_bytes
    source_sample_parts = requested_window_samples * int_bytes
    request_compiler_peak = (
        common.retained_value_request
        + retained_pcm_request
        + generator_source_templates
        + family_generator_mask
        + family_generators
        + family_runs
        + family_repeats
        + generator_leaf_origins
        + local_leaf_positions
        + leaf_position_parts
        + selected_window_axes
        + selected_window_steps
        + repeated_window_steps
        + source_window_parts
        + concatenated_source_windows
        + selected_frequency_axes
        + selected_frequency_steps
        + repeated_frequency_steps
        + source_frequency_parts
        + window_unique_sort_keys
        + window_unique_sort_positions
        + local_samples
        + window_live_mask
        + window_documents
        + expanded_document_starts
        + source_sample_sums
        + source_sample_parts
    )

    discontinuity_mask = sampled_rows * torch.bool.itemsize
    discontinuity_positions = sampled_rows * int_bytes
    range_starts = sampled_rows * int_bytes
    range_stops = sampled_rows * int_bytes
    range_source_starts = sampled_rows * int_bytes
    range_counts = sampled_rows * int_bytes
    range_destinations = sampled_rows * int_bytes
    host_range_descriptors = sampled_rows * 3 * int_bytes
    pinned_pcm = complete_pcm_scalars * float_bytes
    device_pcm = complete_pcm_scalars * float_bytes
    packed_position_sort_keys = requested_window_samples * int_bytes
    packed_position_sort_positions = requested_window_samples * int_bytes
    source_request_positions = requested_window_samples * int_bytes
    dataset_read_peak = (
        common.retained_value_request
        + retained_pcm_request
        + packed_source_positions
        + source_request_positions
        + packed_position_sort_keys
        + packed_position_sort_positions
        + discontinuity_mask
        + discontinuity_positions
        + range_starts
        + range_stops
        + range_source_starts
        + range_counts
        + range_destinations
        + host_range_descriptors
        + pinned_pcm
        + device_pcm
    )

    gathered_window_pcm = maximum_family_pcm_scalars * float_bytes
    complex_window_pcm = maximum_family_pcm_scalars * complex_bytes
    window_values = maximum_family_window_samples * float_bytes
    assigned_rate_indices = maximum_family_window_counts * int_bytes
    selected_rates = maximum_family_window_counts * float_bytes
    demodulation_phase = maximum_family_window_samples * float_bytes
    demodulation_amplitudes = maximum_family_window_samples * float_bytes
    window_demodulations = maximum_family_window_samples * complex_bytes
    demodulated_window_pcm = maximum_family_pcm_scalars * complex_bytes
    window_spectra = maximum_family_pcm_scalars * complex_bytes
    packed_leaf_values = coefficient_rows * runtime_scalar_counts * complex_bytes
    fft_peak = (
        common.retained_value_request
        + retained_pcm_request
        + packed_source_positions
        + device_pcm
        + source_request_positions
        + gathered_window_pcm
        + complex_window_pcm
        + window_values
        + assigned_rate_indices
        + selected_rates
        + demodulation_phase
        + demodulation_amplitudes
        + window_demodulations
        + demodulated_window_pcm
        + window_spectra
        + packed_leaf_values
    )
    pyramid_peak = (
        common.retained_value_request
        + retained_pcm_request
        + packed_source_positions
        + device_pcm
        + source_request_positions
        + common.pyramid_execution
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
