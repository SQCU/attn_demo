"""THE signal-processing header: the single import surface for coefficients.

CONSOLIDATION (2026-08-28, user directive): every consumer of coefficient
processing — sources, codec, trainers, evaluators, data-generation tools —
imports these names from this module. There is exactly one definition of
each concept below; a module elsewhere in this repository that re-implements
any of them is a defect to delete, not an alternative. This ends the
edit/restore wars by construction: the seam has one home, and a change to
the seam is a change to this header's exports.

The one concept-per-definition map:

- Refinement/serialization order: the declared product schedule
  (`dyadic_product_schedule`) and the causal product-refinement index. The
  2-D plane instance is `plane_morton_order` below — derived from the same
  schedule, not a separate 2-D helper. The former `src/data/morton.py`
  fixed-2-D implementation is deleted; the byte layout of the pre-existing
  packed-brick dataset artifact remains quarantined as private
  format-versioned code inside `coefficients.py` and is not an ordering
  anyone may import.
- Documents -> coefficients: each source compiles one value-free declared
  document layout through `lower_declared_document_layout`, completes the
  shared topology through `complete_task_basis_document_layout`, and supplies
  bounded row-energy covers to `complete_task_basis_coefficient_statistics`.
  Selected values attach only through
  `materialize_selected_task_basis_documents`.
- Coefficients -> model: `task_basis_encoder_packet` is the only
  presentation of coefficients and metadata to the transformer. Neural
  embedding/unembedding of coefficient rows exists exactly once, on the
  model: `encoder.basis_row_embedding` / `decoder.basis_row_unembedding`
  applied by `src/dnn/modules/task_basis_operations.embed_task_basis_rows`
  (not imported here — the model layer sits above this header).
- Ragged composition: `pack_basis_encoder_packets` concatenates encoder
  document relations, rebases every named foreign-key namespace, and emits
  the compact source-row-offset route used by lazy target reads. The prepared
  microbatch retains that route and source authorities, never the unpacked
  encoder packets. Packing does not reopen a source, reinterpret coefficient
  coordinates, or create a cross-document attention relation.
- Selection: `select_coefficient_row_pdf_budget` is THE value-free selection
  reduction. Every source supplies one complete-row PDF and scalar
  coefficient-row budget; operational replay identity is lowered privately
  without adding a policy coordinate. The separate
  `materialize_selected_task_basis_documents` operation adjusts selected
  geometry and attaches the selected values, retained energy, and post-analysis
  rate receipt. External epsilon-ZTC priors use the one exact
  `coefficient_row_budget_distribution_log_epsilon_probability_measure`
  pushforward and `epsilon_ztc_complete_coefficient_row_pdf`; those operations
  produce the ordinary PDF operand and never add another selector field.
- Alignment: `align_basis_rows` uses the same stable complete-row storage
  overlay as lazy source acquisition.
- Selected-value reuse: `prepare_basis_complete_row_value_overlay` matches the
  packet-owned selected storage positions directly in request order and emits
  only absent complete-row positions for source acquisition; its materializer
  fills those gaps without constructing a global identity table.
- Bounded causal execution: `local_causal_reachable_rows` is the one exact
  present-row cone union; document continuation schedules consume that same
  relation without an alternate offsets-bearing reachability API.
- Support/value measurement: decoder-owned
  `basis_coefficient_metric_cover` spans feed the one mergeable
  `TaskBasisCoefficientMetricAccumulator`.
  `task_basis_population_normalized_span_error` is the one loss-bearing span
  reduction for both complete-target backbone decoding and selected-target
  standalone autoembedding; target layout and physical row validity are
  explicit operands.
"""

from __future__ import annotations

import torch

from .haar import (
    analyze_requested_haar_support,
    butterfly_fold,
    butterfly_unfold,
    requested_haar_raster_support,
)
from .basis_geometry import (
    stacked_axis_records,
    BASIS_GEOMETRY_AXIS_RECORD,
    BASIS_GEOMETRY_SUMMARY_RECORD,
    SUMMARY_INTRINSIC_RVQ_TOKEN_COUNT_COLUMN,
    SUMMARY_REALIZED_RVQ_TOKEN_COUNT_COLUMN,
    pack_basis_geometry,
    select_records,
)
from .basis_refinement_graph import (
    critical_epsilon_field,
    refinement_topology,
)
from .basis_rejection import (
    CoefficientRowPDFSelection,
    PackedDocumentLogEpsilonProbabilityMeasure,
    coefficient_row_budget_distribution_log_epsilon_probability_measure,
    complete_coefficient_row_selection_layout,
    document_coefficient_row_budgets,
    epsilon_ztc_complete_coefficient_row_pdf,
    fine_to_coarse_log_linear_complete_coefficient_row_pdf,
    select_coefficient_row_pdf_budget,
    uniform_complete_coefficient_row_pdf,
)
from .source_sampling import (
    box_muller_normal,
    coordinate_uniforms,
    counter_uniforms,
    exclusive_prefix_offsets,
    float_range,
    integer_range,
    mix_uint64,
    mixed_stream_seed,
    packed_owner_ids,
    packed_owner_local_positions,
    right_closed_counter_uniforms,
    unsigned_remainder,
)
from .basis_rows import (
    BasisCompleteRowMembershipIndex,
    COARSEST_BASIS_ROW_PROJECTION_FAMILY_ID,
    REFINED_BASIS_ROW_PROJECTION_FAMILY_ID,
    PackedBasisLayout,
    PackedBasisGraphField,
    PackedBasisRowLayout,
    PackedBasisRateObservations,
    PackedBasisCriticalEpsilonField,
    PackedBasisRefinementTopology,
    live_row_energy,
    live_scalar_mask,
    PackedBasisRows,
    RealizedTaskBasisSelectionRateReceipt,
    align_basis_rows,
    basis_complete_row_membership,
    basis_row_layout_document_runtime_scalar_counts,
    basis_row_layout_document_scalar_counts,
    basis_rows_with_values,
    basis_graph_field_document_relation,
    index_basis_complete_row_members,
    materialize_basis_complete_row_value_overlay_,
    prepare_basis_complete_row_value_overlay,
    select_basis_layout_positions,
    select_basis_row_layout_positions,
)
from .document_lowering import (
    CompleteTaskBasisCoefficientStatistics,
    CompleteTaskBasisDocumentLayout,
    CompleteTaskBasisDocuments,
    ExplicitCoefficientDocumentLayout,
    PackedGeometryPayloadRows,
    PreparedSourceDocumentLayout,
    SelectedTaskBasisDocumentLayout,
    SelectedTaskBasisDocuments,
    TaskBasisGeometryLayout,
    complete_task_basis_document_layout,
    complete_task_basis_coefficient_statistics,
    complete_task_basis_documents_from_statistics,
    concatenate_geometry_payload_rows,
    empty_geometry_payload_rows,
    lower_declared_document_layout,
    materialize_selected_task_basis_documents,
    pack_explicit_coefficient_document_layouts,
    pack_task_basis_geometry_layouts,
    split_complete_task_basis_document_layouts,
)
from .frozen_epsilon_ztc_catalog import (
    FROZEN_EPSILON_ZTC_CATALOG_MANIFEST_FORMAT,
    FROZEN_EPSILON_ZTC_DESCRIPTOR_FILE,
    FROZEN_EPSILON_ZTC_FIELD_BLOB,
    FROZEN_EPSILON_ZTC_FIELD_PAYLOAD_FORMAT,
    FROZEN_EPSILON_ZTC_MANIFEST_BLOB,
    FrozenEpsilonZTCCatalog,
    FrozenEpsilonZTCCatalogManifest,
    FrozenEpsilonZTCCatalogReference,
    FrozenEpsilonZTCDocumentEntry,
    FrozenEpsilonZTCDocumentField,
    FrozenEpsilonZTCSourceDocumentIdentity,
    PublishedFrozenEpsilonZTCCatalog,
    bind_frozen_epsilon_ztc_edge_fields,
    frozen_epsilon_ztc_catalog_manifest_from_mapping,
    frozen_epsilon_ztc_catalog_manifest_mapping,
    frozen_epsilon_ztc_catalog_reference_from_mapping,
    frozen_epsilon_ztc_catalog_reference_mapping,
    frozen_epsilon_ztc_source_document_identities,
    open_frozen_epsilon_ztc_catalog,
    publish_frozen_epsilon_ztc_catalog,
)
from .immutable_artifact_identity import (
    FrozenEpsilonZTCModelAuthority,
    canonical_immutable_tensor_product_sha256,
    canonical_json_sha256,
    immutable_source_member_authority_sha256,
)
from .frozen_epsilon_ztc_model_artifact import (
    FROZEN_EPSILON_ZTC_MODEL_CHECKPOINT_BLOB,
    FROZEN_EPSILON_ZTC_MODEL_MANIFEST_BLOB,
    MAXIMUM_FROZEN_EPSILON_ZTC_MODEL_CHECKPOINT_BYTES,
    MAXIMUM_FROZEN_EPSILON_ZTC_MODEL_MANIFEST_BYTES,
    FrozenEpsilonZTCModelArtifactCatalog,
    FrozenEpsilonZTCModelArtifactManifest,
    FrozenEpsilonZTCModelArtifactReference,
    frozen_epsilon_ztc_model_artifact_manifest_mapping,
    frozen_epsilon_ztc_model_artifact_reference_from_mapping,
    frozen_epsilon_ztc_model_artifact_reference_mapping,
    load_verified_frozen_epsilon_ztc_checkpoint_envelope,
    open_frozen_epsilon_ztc_model_artifact_catalog,
)
from .dataset_service import (
    DatasetDiscoveryConfig,
    dataset_discovery_config_from_mapping,
    dataset_discovery_config_mapping,
)
from .rate_distortion_prior import (
    RateDistortionPriorRows,
    accumulate_rate_distortion_prior_cover_,
    allocate_rate_distortion_prior_accumulator,
    finalize_rate_distortion_prior_accumulator,
    initialize_rate_distortion_prior_reference_cover_,
)
from .coefficient_population_preconditioning import (
    CoefficientPopulationPreconditioning,
    PackedCoefficientPopulationSigma,
    PackedCoefficientRowBoundary,
    PackedCoefficientRowStatisticalCoordinates,
    bind_configured_coefficient_preconditioning,
    coefficient_population_preconditioning_from_mapping,
    coefficient_population_sigmas,
    precondition_coefficient_values,
    restore_coefficient_values,
)
from .sampled_fields import (
    PackedSampledFieldGeometry,
    PackedSampledFields,
    SampledFieldDocumentErrorEnergy,
    pack_sampled_field_document_values,
    packed_sampled_field_geometry,
    sampled_field_domains_equal,
    sampled_field_document_error_energy,
    sampled_field_document_ordinals,
    sampled_field_live_row_squared_error,
)
from .finite_product_chirplet import (
    CHIRP_RATE_Q16_DENOMINATOR,
    FINITE_PRODUCT_CHIRPLET_ALGEBRA_RECORD,
    FINITE_PRODUCT_CHIRPLET_AXIS_OPERAND_RECORD,
    PERIODIC_BLOCK_ZERO_EXTENDED_TERMINAL_BOUNDARY,
    FiniteProductChirpletAnalysisPlan,
    FiniteProductChirpletDocumentValueSelection,
    FiniteProductChirpletRequestedValuePlan,
    FiniteProductChirpletSynthesisAccumulator,
    FiniteProductRequestedSourceBlockRelation,
    FiniteProductPyramidRequestedValueRelation,
    FiniteProductPyramidStructure,
    PackedFiniteProductBlockCoordinates,
    analyze_selected_finite_product_chirplets,
    accumulate_finite_product_chirplet_synthesis_span_,
    allocate_finite_product_chirplet_synthesis_accumulator,
    apply_finite_product_pyramid_inverse_values,
    apply_finite_product_pyramid_requested_values,
    apply_finite_product_pyramid_values,
    compile_finite_product_chirplet_requested_values,
    compile_finite_product_chirplet_structure,
    compile_finite_product_pyramid_requested_values,
    compile_finite_product_pyramid_structure,
    finite_product_requested_source_block_relation,
    restore_finite_product_requested_source_blocks,
)
from .finite_product_chirplet_documents import (
    FiniteProductChirpletFunctional,
    FiniteProductSourceDocumentPlan,
    FiniteProductTaskBasisValueRequest,
    compile_requested_finite_product_task_basis_values,
    compile_finite_product_task_basis_document_plan,
    finite_product_chirplet_coefficient_row_boundary,
    finite_product_chirplet_functional_from_mapping,
    materialize_requested_finite_product_task_basis_values,
)
from .audio_chirplet_frame import (
    AudioChirpletWindowPyramidStructure,
    AudioChirpletWindowSupport,
    audio_chirplet_root_time_extent,
    compile_audio_chirplet_window_pyramid_structure,
    compile_audio_chirplet_window_support,
)
from .model_tensor_packets import (
    BasisEncoderTensorPacket,
    PackedBasisEncoderPackets,
    pack_basis_encoder_packets,
    task_basis_encoder_packet,
)
from .task_basis_types import (
    CoefficientRowSelectionPreparation,
    CompleteCoefficientRowPDFProducer,
    CurrentFullFrontierEpsilonZTCCompleteCoefficientRowPDFProducer,
    FineToCoarseLogLinearCompleteCoefficientRowPDFProducer,
    FrozenCatalogEpsilonZTCCompleteCoefficientRowPDFProducer,
    FrozenOnlineEpsilonZTCCompleteCoefficientRowPDFProducer,
    OpusRateTelescopeCompleteCoefficientRowPDFProducer,
    PreparedTaskBasisAutoencoding,
    PreparedTaskBasisMicrobatch,
    RealizedTaskBasisSource,
    TaskBasisSourceValueAuthority,
    UniformIntegerCoefficientRowBudgetDistribution,
    UniformCompleteCoefficientRowPDFProducer,
    coefficient_row_budget_interval,
)
from .epsilon_ztc_estimator_relation import (
    PackedEpsilonZTCCandidateEdges,
    PackedEpsilonZTCCensoredSequenceLayout,
    PreparedEpsilonZTCRelation,
    prepare_epsilon_ztc_relation,
)
from .local_causal_cones import (
    local_causal_cone_starts,
    local_causal_reachable_rows,
    maximal_capacity_partition,
)
from .product_refinement import (
    PackedCausalRootSpans,
    ProductRefinementSchedule,
    bounded_maximum_stage,
    concatenate_offsets,
    leading_bases,
    source_order_values,
    mixed_radix_coordinates,
    mixed_radix_ordinals,
    _event_digits,
    _schedule_suffix_divisors,
    construct_product_refinement_index,
    dyadic_product_schedule,
    lexicographic_relation_order,
    pack_product_refinement_indices,
    refinement_schedule_event_rows,
)
from .task_basis_document_execution import (
    task_basis_population_normalized_span_error,
    task_basis_document_continuation_schedule,
    task_basis_document_continuation_span,
)
from .task_basis_microbatch_sampling import (
    TaskBasisMicrobatchSelection,
    task_basis_microbatch_source_groups,
    uniform_task_basis_microbatch_selections,
)
from .task_metric_relation import (
    BasisCoefficientMetricCover,
    GroupedCoefficientCoverMetricAccumulator,
    GroupedCoefficientCoverMetricSummary,
    PackedTaskMetricCoordinateRows,
    TaskBasisCoefficientMetricAccumulator,
    TaskBasisCoefficientMetricSummary,
    TaskMetricRelation,
    TaskMetricTable,
    accumulate_task_basis_coefficient_metric_baseline_cover_,
    accumulate_task_basis_coefficient_metric_cover_,
    accumulate_grouped_coefficient_cover_metric_,
    accumulate_grouped_coordinate_covariance_,
    allocate_task_basis_coefficient_metric_accumulator,
    allocate_grouped_coefficient_cover_metric_accumulator,
    allocate_grouped_coordinate_covariance_accumulator,
    basis_coefficient_metric_cover,
    epsilon_rate_observation_metric_table,
    finalize_task_basis_coefficient_metric_accumulator,
    finalize_grouped_coefficient_cover_metric_accumulator,
    finalize_grouped_coordinate_covariance,
    mixed_radix_ordinals_from_task_metric_coordinate_rows,
    normalized_group_histogram_kl,
    realized_coefficient_selection_metric_table,
    task_metric_table,
    task_basis_coordinate_metric_relation,
    packed_task_metric_coordinate_rows,
    concatenate_packed_task_metric_coordinate_rows,
    prepend_packed_task_metric_coordinate_column,
    task_metric_coordinate_column,
    task_metric_coordinate_rows_from_mixed_radix_ordinals,
    select_packed_task_metric_coordinate_rows,
)
from .grouped_reductions import grouped_mean, grouped_sum
from .packed_literal_interleave import (
    PackedLiteralPrefixLayout,
    prepare_packed_literal_prefix_layout,
)
from .audio_chirplet_synthesis import (
    AudioChirpletSynthesisAccumulator,
    PackedAudioChirpletSynthesis,
    RecoveredAudioChirpletFunctional,
    accumulate_audio_chirplet_synthesis_span_,
    allocate_audio_chirplet_synthesis_accumulator,
    finalize_audio_chirplet_synthesis_accumulator,
    recovered_audio_chirplet_functional,
)
from .audio_media import PackedAudioClips
from .audio_waveform_relation import (
    AUDIO_CHIRPLET_SOURCE_FORM_FUNCTIONAL,
    audio_mel_relation_config_from_mapping,
    measure_audio_waveform_synthesis_relation,
)
from .audio_chirplet_relation import (
    AudioChirpletTimeMetricAccumulator,
    AudioChirpletTimeMetricSummary,
    accumulate_audio_chirplet_time_metric_cover_,
    allocate_audio_chirplet_time_metric_accumulator,
    audio_chirplet_positions_by_packed_ordinal,
    finalize_audio_chirplet_time_metric_accumulator,
    measure_audio_chirplet_relation,
    normalized_audio_chirplet_metric_coordinates,
)
from .haar_source_form import (
    HAAR_SYNTHESIS_LEVEL_COUNT_RECORD,
    HaarRasterSynthesisAccumulator,
    HaarSynthesisGeometry,
    accumulate_haar_raster_synthesis_span_,
    allocate_haar_raster_synthesis_accumulator,
    finalize_haar_raster_synthesis_accumulator,
    haar_synthesis_geometry,
)
from .finite_product_chirplet_relation import (
    FiniteProductChirpletEvaluationAccumulator,
    FiniteProductChirpletEvaluationSummary,
    accumulate_finite_product_chirplet_evaluation_span_,
    allocate_finite_product_chirplet_evaluation_accumulator,
    finite_product_chirplet_metric_coordinate_scales,
    finite_product_chirplet_task_metric_relation,
    finalize_finite_product_chirplet_evaluation_accumulator,
)


def schedule_morton_digits(
    coordinates: torch.Tensor,
    schedule: ProductRefinementSchedule,
) -> torch.Tensor:
    """Decode full-depth generalized-Morton digits for finest-lattice rows.

    This is the plane-order implementation's digit decoder; it applies the
    same per-event reduction the causal index construction uses internally.
    """

    values = torch.as_tensor(coordinates, dtype=torch.int64)
    event_count = schedule.stage_event_axis_ids.shape[0]
    stage_count = schedule.stage_event_offsets.shape[0] - 1
    stages = torch.full(
        (values.shape[0],),
        stage_count,
        dtype=torch.int64,
        device=values.device,
    )
    positions = torch.arange(
        values.shape[0],
        dtype=torch.int64,
        device=values.device,
    )
    divisors, axis_ids, radices = _schedule_suffix_divisors(
        schedule,
        device=values.device,
    )
    return torch.stack(
        tuple(
            _event_digits(
                values,
                stages,
                positions,
                event,
                divisors,
                axis_ids,
                radices,
            )
            for event in range(event_count)
        ),
        dim=1,
    )


def schedule_morton_order(
    coordinates: torch.Tensor,
    schedule: ProductRefinementSchedule,
) -> torch.Tensor:
    """Order finest-lattice coordinates by their declared-schedule digits."""

    return lexicographic_relation_order(
        schedule_morton_digits(coordinates, schedule)
    )


def plane_morton_order(
    height: int,
    width: int,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The 2-D plane instance of the declared synchronized dyadic order.

    Returns ``(order, inverse)``: ``order`` maps Morton rank to row-major
    plane index; ``inverse`` maps plane index to rank. Identical to the
    generic schedule order on two axes — there is no separate 2-D Morton
    implementation in this repository.
    """

    schedule = dyadic_product_schedule(torch.tensor([height, width]), 0)
    rows, columns = torch.meshgrid(
        torch.arange(height, dtype=torch.int64, device=device),
        torch.arange(width, dtype=torch.int64, device=device),
        indexing="ij",
    )
    coordinates = torch.stack(
        (rows.reshape(-1), columns.reshape(-1)),
        dim=1,
    )
    order = schedule_morton_order(coordinates, schedule)
    inverse = torch.empty_like(order)
    inverse.scatter_(
        0,
        order,
        torch.arange(order.shape[0], dtype=torch.int64, device=order.device),
    )
    return order, inverse


__all__ = [
    "AUDIO_CHIRPLET_SOURCE_FORM_FUNCTIONAL",
    "box_muller_normal",
    "coordinate_uniforms",
    "counter_uniforms",
    "stacked_axis_records",
    "source_order_values",
    "packed_owner_local_positions",
    "packed_owner_ids",
    "live_scalar_mask",
    "live_row_energy",
    "leading_bases",
    "local_causal_cone_starts",
    "local_causal_reachable_rows",
    "maximal_capacity_partition",
    "integer_range",
    "float_range",
    "analyze_requested_haar_support",
    "haar_synthesis_geometry",
    "concatenate_offsets",
    "butterfly_unfold",
    "butterfly_fold",
    "bounded_maximum_stage",
    "BASIS_GEOMETRY_AXIS_RECORD",
    "BASIS_GEOMETRY_SUMMARY_RECORD",
    "SUMMARY_INTRINSIC_RVQ_TOKEN_COUNT_COLUMN",
    "SUMMARY_REALIZED_RVQ_TOKEN_COUNT_COLUMN",
    "CHIRP_RATE_Q16_DENOMINATOR",
    "BasisEncoderTensorPacket",
    "AudioChirpletSynthesisAccumulator",
    "AudioChirpletTimeMetricAccumulator",
    "AudioChirpletTimeMetricSummary",
    "audio_chirplet_positions_by_packed_ordinal",
    "AudioChirpletWindowPyramidStructure",
    "AudioChirpletWindowSupport",
    "BasisCompleteRowMembershipIndex",
    "BasisCoefficientMetricCover",
    "PackedTaskMetricCoordinateRows",
    "COARSEST_BASIS_ROW_PROJECTION_FAMILY_ID",
    "CompleteTaskBasisDocumentLayout",
    "CompleteTaskBasisCoefficientStatistics",
    "CompleteTaskBasisDocuments",
    "CompleteCoefficientRowPDFProducer",
    "CurrentFullFrontierEpsilonZTCCompleteCoefficientRowPDFProducer",
    "DatasetDiscoveryConfig",
    "FROZEN_EPSILON_ZTC_CATALOG_MANIFEST_FORMAT",
    "FROZEN_EPSILON_ZTC_DESCRIPTOR_FILE",
    "FROZEN_EPSILON_ZTC_FIELD_BLOB",
    "FROZEN_EPSILON_ZTC_FIELD_PAYLOAD_FORMAT",
    "FROZEN_EPSILON_ZTC_MANIFEST_BLOB",
    "FROZEN_EPSILON_ZTC_MODEL_CHECKPOINT_BLOB",
    "FROZEN_EPSILON_ZTC_MODEL_MANIFEST_BLOB",
    "MAXIMUM_FROZEN_EPSILON_ZTC_MODEL_CHECKPOINT_BYTES",
    "MAXIMUM_FROZEN_EPSILON_ZTC_MODEL_MANIFEST_BYTES",
    "FrozenEpsilonZTCCatalog",
    "FrozenEpsilonZTCCatalogManifest",
    "FrozenEpsilonZTCCatalogReference",
    "FrozenEpsilonZTCDocumentEntry",
    "FrozenEpsilonZTCDocumentField",
    "FrozenEpsilonZTCModelAuthority",
    "FrozenEpsilonZTCModelArtifactCatalog",
    "FrozenEpsilonZTCModelArtifactManifest",
    "FrozenEpsilonZTCModelArtifactReference",
    "FrozenCatalogEpsilonZTCCompleteCoefficientRowPDFProducer",
    "FrozenOnlineEpsilonZTCCompleteCoefficientRowPDFProducer",
    "FrozenEpsilonZTCSourceDocumentIdentity",
    "CoefficientRowSelectionPreparation",
    "CoefficientRowPDFSelection",
    "PackedDocumentLogEpsilonProbabilityMeasure",
    "PackedEpsilonZTCCandidateEdges",
    "PackedEpsilonZTCCensoredSequenceLayout",
    "CoefficientPopulationPreconditioning",
    "ExplicitCoefficientDocumentLayout",
    "FINITE_PRODUCT_CHIRPLET_ALGEBRA_RECORD",
    "FINITE_PRODUCT_CHIRPLET_AXIS_OPERAND_RECORD",
    "FiniteProductChirpletAnalysisPlan",
    "FineToCoarseLogLinearCompleteCoefficientRowPDFProducer",
    "FiniteProductChirpletFunctional",
    "FiniteProductChirpletDocumentValueSelection",
    "FiniteProductChirpletRequestedValuePlan",
    "FiniteProductChirpletSynthesisAccumulator",
    "FiniteProductChirpletEvaluationAccumulator",
    "FiniteProductChirpletEvaluationSummary",
    "GroupedCoefficientCoverMetricAccumulator",
    "GroupedCoefficientCoverMetricSummary",
    "FiniteProductPyramidRequestedValueRelation",
    "FiniteProductPyramidStructure",
    "HaarSynthesisGeometry",
    "HaarRasterSynthesisAccumulator",
    "HAAR_SYNTHESIS_LEVEL_COUNT_RECORD",
    "RealizedTaskBasisSelectionRateReceipt",
    "SelectedTaskBasisDocumentLayout",
    "SelectedTaskBasisDocuments",
    "TaskMetricRelation",
    "TaskMetricTable",
    "TaskBasisGeometryLayout",
    "TaskBasisMicrobatchSelection",
    "PackedBasisRateObservations",
    "PackedBasisLayout",
    "PackedBasisGraphField",
    "PackedBasisEncoderPackets",
    "PackedBasisRowLayout",
    "PackedBasisCriticalEpsilonField",
    "PackedBasisRefinementTopology",
    "PackedBasisRows",
    "PackedAudioChirpletSynthesis",
    "PackedAudioClips",
    "OpusRateTelescopeCompleteCoefficientRowPDFProducer",
    "PackedGeometryPayloadRows",
    "PackedLiteralPrefixLayout",
    "PackedCausalRootSpans",
    "PackedCoefficientRowBoundary",
    "PackedCoefficientRowStatisticalCoordinates",
    "PackedCoefficientPopulationSigma",
    "PackedFiniteProductBlockCoordinates",
    "PackedSampledFieldGeometry",
    "PackedSampledFields",
    "SampledFieldDocumentErrorEnergy",
    "PERIODIC_BLOCK_ZERO_EXTENDED_TERMINAL_BOUNDARY",
    "ProductRefinementSchedule",
    "PreparedEpsilonZTCRelation",
    "PreparedTaskBasisAutoencoding",
    "PreparedTaskBasisMicrobatch",
    "RealizedTaskBasisSource",
    "TaskBasisSourceValueAuthority",
    "UniformCompleteCoefficientRowPDFProducer",
    "PreparedSourceDocumentLayout",
    "PublishedFrozenEpsilonZTCCatalog",
    "RecoveredAudioChirpletFunctional",
    "align_basis_rows",
    "basis_row_layout_document_runtime_scalar_counts",
    "basis_row_layout_document_scalar_counts",
    "basis_rows_with_values",
    "basis_graph_field_document_relation",
    "bind_configured_coefficient_preconditioning",
    "bind_frozen_epsilon_ztc_edge_fields",
    "canonical_immutable_tensor_product_sha256",
    "canonical_json_sha256",
    "coefficient_row_budget_interval",
    "complete_coefficient_row_selection_layout",
    "dataset_discovery_config_from_mapping",
    "dataset_discovery_config_mapping",
    "coefficient_population_preconditioning_from_mapping",
    "analyze_selected_finite_product_chirplets",
    "accumulate_audio_chirplet_synthesis_span_",
    "accumulate_audio_chirplet_time_metric_cover_",
    "allocate_audio_chirplet_synthesis_accumulator",
    "allocate_audio_chirplet_time_metric_accumulator",
    "finalize_audio_chirplet_synthesis_accumulator",
    "finalize_audio_chirplet_time_metric_accumulator",
    "frozen_epsilon_ztc_model_artifact_reference_from_mapping",
    "frozen_epsilon_ztc_model_artifact_reference_mapping",
    "frozen_epsilon_ztc_model_artifact_manifest_mapping",
    "measure_audio_chirplet_relation",
    "normalized_audio_chirplet_metric_coordinates",
    "accumulate_finite_product_chirplet_synthesis_span_",
    "allocate_finite_product_chirplet_synthesis_accumulator",
    "accumulate_finite_product_chirplet_evaluation_span_",
    "allocate_finite_product_chirplet_evaluation_accumulator",
    "finalize_finite_product_chirplet_evaluation_accumulator",
    "finite_product_chirplet_metric_coordinate_scales",
    "finite_product_chirplet_task_metric_relation",
    "accumulate_haar_raster_synthesis_span_",
    "allocate_haar_raster_synthesis_accumulator",
    "finalize_haar_raster_synthesis_accumulator",
    "apply_finite_product_pyramid_requested_values",
    "apply_finite_product_pyramid_values",
    "basis_coefficient_metric_cover",
    "TaskBasisCoefficientMetricAccumulator",
    "TaskBasisCoefficientMetricSummary",
    "accumulate_task_basis_coefficient_metric_baseline_cover_",
    "accumulate_task_basis_coefficient_metric_cover_",
    "allocate_task_basis_coefficient_metric_accumulator",
    "finalize_task_basis_coefficient_metric_accumulator",
    "accumulate_grouped_coordinate_covariance_",
    "allocate_grouped_coordinate_covariance_accumulator",
    "finalize_grouped_coordinate_covariance",
    "epsilon_rate_observation_metric_table",
    "construct_product_refinement_index",
    "coefficient_population_sigmas",
    "apply_finite_product_pyramid_inverse_values",
    "compile_finite_product_chirplet_structure",
    "compile_requested_finite_product_task_basis_values",
    "compile_finite_product_task_basis_document_plan",
    "finite_product_chirplet_coefficient_row_boundary",
    "finite_product_chirplet_functional_from_mapping",
    "frozen_epsilon_ztc_catalog_manifest_from_mapping",
    "frozen_epsilon_ztc_catalog_manifest_mapping",
    "frozen_epsilon_ztc_catalog_reference_from_mapping",
    "frozen_epsilon_ztc_catalog_reference_mapping",
    "frozen_epsilon_ztc_source_document_identities",
    "immutable_source_member_authority_sha256",
    "compile_finite_product_chirplet_requested_values",
    "compile_finite_product_pyramid_structure",
    "compile_finite_product_pyramid_requested_values",
    "compile_audio_chirplet_window_pyramid_structure",
    "compile_audio_chirplet_window_support",
    "complete_task_basis_document_layout",
    "complete_task_basis_coefficient_statistics",
    "complete_task_basis_documents_from_statistics",
    "concatenate_geometry_payload_rows",
    "document_coefficient_row_budgets",
    "coefficient_row_budget_distribution_log_epsilon_probability_measure",
    "epsilon_ztc_complete_coefficient_row_pdf",
    "fine_to_coarse_log_linear_complete_coefficient_row_pdf",
    "dyadic_product_schedule",
    "exclusive_prefix_offsets",
    "mix_uint64",
    "mixed_stream_seed",
    "mixed_radix_coordinates",
    "mixed_radix_ordinals",
    "empty_geometry_payload_rows",
    "finite_product_requested_source_block_relation",
    "FiniteProductRequestedSourceBlockRelation",
    "FiniteProductSourceDocumentPlan",
    "FiniteProductTaskBasisValueRequest",
    "lexicographic_relation_order",
    "lower_declared_document_layout",
    "materialize_selected_task_basis_documents",
    "materialize_requested_finite_product_task_basis_values",
    "pack_explicit_coefficient_document_layouts",
    "pack_task_basis_geometry_layouts",
    "split_complete_task_basis_document_layouts",
    "pack_sampled_field_document_values",
    "packed_sampled_field_geometry",
    "sampled_field_domains_equal",
    "sampled_field_document_error_energy",
    "sampled_field_document_ordinals",
    "sampled_field_live_row_squared_error",
    "basis_complete_row_membership",
    "index_basis_complete_row_members",
    "materialize_basis_complete_row_value_overlay_",
    "prepare_basis_complete_row_value_overlay",
    "pack_basis_encoder_packets",
    "pack_basis_geometry",
    "pack_product_refinement_indices",
    "plane_morton_order",
    "restore_finite_product_requested_source_blocks",
    "requested_haar_raster_support",
    "critical_epsilon_field",
    "refinement_topology",
    "right_closed_counter_uniforms",
    "realized_coefficient_selection_metric_table",
    "refinement_schedule_event_rows",
    "REFINED_BASIS_ROW_PROJECTION_FAMILY_ID",
    "RateDistortionPriorRows",
    "UniformIntegerCoefficientRowBudgetDistribution",
    "accumulate_rate_distortion_prior_cover_",
    "allocate_rate_distortion_prior_accumulator",
    "finalize_rate_distortion_prior_accumulator",
    "initialize_rate_distortion_prior_reference_cover_",
    "precondition_coefficient_values",
    "prepare_epsilon_ztc_relation",
    "prepare_packed_literal_prefix_layout",
    "recovered_audio_chirplet_functional",
    "restore_coefficient_values",
    "select_records",
    "select_basis_layout_positions",
    "select_basis_row_layout_positions",
    "select_coefficient_row_pdf_budget",
    "task_basis_encoder_packet",
    "task_basis_population_normalized_span_error",
    "task_basis_document_continuation_schedule",
    "task_basis_document_continuation_span",
    "task_basis_microbatch_source_groups",
    "uniform_task_basis_microbatch_selections",
    "uniform_complete_coefficient_row_pdf",
    "accumulate_grouped_coefficient_cover_metric_",
    "allocate_grouped_coefficient_cover_metric_accumulator",
    "finalize_grouped_coefficient_cover_metric_accumulator",
    "mixed_radix_ordinals_from_task_metric_coordinate_rows",
    "normalized_group_histogram_kl",
    "open_frozen_epsilon_ztc_catalog",
    "open_frozen_epsilon_ztc_model_artifact_catalog",
    "grouped_mean",
    "grouped_sum",
    "task_metric_table",
    "task_basis_coordinate_metric_relation",
    "packed_task_metric_coordinate_rows",
    "concatenate_packed_task_metric_coordinate_rows",
    "prepend_packed_task_metric_coordinate_column",
    "task_metric_coordinate_column",
    "task_metric_coordinate_rows_from_mixed_radix_ordinals",
    "select_packed_task_metric_coordinate_rows",
    "publish_frozen_epsilon_ztc_catalog",
    "load_verified_frozen_epsilon_ztc_checkpoint_envelope",
    "unsigned_remainder",
    "audio_chirplet_root_time_extent",
    "audio_mel_relation_config_from_mapping",
    "measure_audio_waveform_synthesis_relation",
]
