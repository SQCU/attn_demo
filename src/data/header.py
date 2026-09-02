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
  shared topology through `complete_task_basis_document_layout`, and the
  integration fold consumes bounded complete-value covers through
  `complete_task_basis_documents_from_row_energy`. Selected values attach only through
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
- Selected-value reuse: `TaskBasisValueMaterializationAuthority` owns the one
  packed selected-row cache and source route. Its
  `prepare_basis_complete_row_value_overlay` reduction matches selected
  storage positions directly in request order and emits only absent complete
  rows for source acquisition. Decoder targets, metric baselines, and target
  presentation consume that same bounded materialization span.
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

from .haar import (
    analyze_requested_haar_sampled_fields,
    analyze_requested_haar_support,
    butterfly_fold,
    butterfly_unfold,
    haar_population_band_statistics,
    HaarPopulationBandStatistics,
    requested_haar_point_weights,
    requested_haar_rectangle_weights,
    requested_haar_raster_support,
)
from .haar_task_basis import (
    compile_requested_haar_task_basis_values,
    haar_coefficient_row_boundary,
    haar_task_basis_config_from_mapping,
    HaarTaskBasisConfig,
    HaarTaskBasisSourcePlan,
    HaarTaskBasisValueRequest,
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
    aligned_ragged_cartesian_product_positions,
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
    align_basis_rows,
    basis_complete_row_membership,
    basis_row_layout_document_runtime_scalar_counts,
    basis_row_layout_document_scalar_counts,
    basis_rows_with_values,
    basis_graph_field_document_relation,
    index_basis_complete_row_members,
    materialize_basis_complete_row_value_overlay_,
    prepare_basis_complete_row_value_overlay,
    pack_basis_row_layouts,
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
    TaskBasisDocumentLayoutTemplateCache,
    TaskBasisDocumentLayoutTemplateKey,
    complete_task_basis_document_layout,
    complete_task_basis_documents_from_row_energy,
    concatenate_geometry_payload_rows,
    empty_geometry_payload_rows,
    lower_declared_document_layout,
    materialize_selected_task_basis_documents,
    pack_complete_task_basis_document_layouts,
    pack_geometry_payload_rows,
)
from .immutable_artifact_identity import (
    FrozenEpsilonZTCModelAuthority,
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
    accumulate_rate_distortion_prior_cover_,
    allocate_rate_distortion_prior_accumulator,
    initialize_rate_distortion_prior_reference_cover_,
)
from .coefficient_population_preconditioning import (
    CoefficientPopulationPreconditioning,
    CoefficientPopulationScaleFunctionEntry,
    PackedCoefficientPopulationSigma,
    PackedCoefficientRowBoundary,
    PackedCoefficientRowStatisticalCoordinates,
    bind_configured_coefficient_preconditioning,
    coefficient_population_preconditioning_from_mapping,
    coefficient_population_sigmas,
    precondition_coefficient_values,
    restore_coefficient_values,
    SCALE_COVARIANT_POPULATION_PRECONDITIONING_LAW,
)
from .sampled_fields import (
    PackedSampledFieldGeometry,
    PackedSampledFields,
    PackedScalarLaneToRGBPresentation,
    SampledFieldDocumentErrorEnergy,
    identity_scalar_lane_to_rgb_presentation,
    packed_sampled_field_geometry,
    sampled_field_domains_equal,
    sampled_field_document_error_energy,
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
    PackedFiniteProductRequestedSourceBlockRelation,
    FiniteProductPyramidRequestedValueRelation,
    FiniteProductPyramidStructure,
    FiniteProductWindowPyramidGenerator,
    FiniteProductWindowGeneratorReference,
    PackedFiniteProductBlockCoordinates,
    PackedFiniteProductWindowPyramidStructure,
    PackedFiniteProductWindowSupport,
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
    FiniteProductTaskBasisDocumentPlan,
    FiniteProductTaskBasisValueRequest,
    compile_finite_product_task_basis_source_blocks,
    compile_finite_product_task_basis_value_request,
    compile_finite_product_task_basis_document_plan,
    finite_product_chirplet_coefficient_row_boundary,
    finite_product_chirplet_functional_from_mapping,
    materialize_requested_finite_product_task_basis_values,
)
from .audio_chirplet_frame import (
    audio_chirplet_root_time_extent,
    compile_audio_chirplet_window_pyramid_structure,
    compile_audio_chirplet_window_support,
)
from .model_tensor_packets import (
    BasisAutoembeddingTensorPacket,
    BasisEncoderTensorPacket,
    PackedBasisCompleteRowRoute,
    PackedBasisEncoderPackets,
    pack_basis_autoembedding_packets,
    pack_basis_encoder_packets,
    task_basis_autoembedding_packet,
    task_basis_encoder_packet,
)
from .task_basis_types import (
    AnalyzedTaskBasisSource,
    CoefficientRowSelectionPreparation,
    CompleteCoefficientRowPDFProducer,
    CurrentFullFrontierEpsilonZTCCompleteCoefficientRowPDFProducer,
    FineToCoarseLogLinearCompleteCoefficientRowPDFProducer,
    FrozenOnlineEpsilonZTCCompleteCoefficientRowPDFProducer,
    SourceOwnedCompleteCoefficientRowPDFProducer,
    PreparedTaskBasisAutoencoding,
    PreparedTaskBasisEvaluationMicrobatch,
    PreparedTaskBasisMicrobatch,
    PreparedTaskBasisSourceGroup,
    PreparedTaskBasisTarget,
    RealizedTaskBasisSource,
    TaskBasisSourceValueAuthority,
    TaskBasisValueMaterializationAuthority,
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
    construct_product_refinement_index,
    dyadic_product_schedule,
    lexicographic_relation_order,
    pack_product_refinement_indices,
    plane_morton_order,
    refinement_schedule_event_rows,
    schedule_morton_digits,
)
from .task_basis_document_execution import (
    task_basis_population_normalized_span_error,
    task_basis_document_continuation_schedule,
)
from .task_basis_microbatch_sampling import (
    TaskBasisMicrobatchSelection,
    task_basis_microbatch_source_groups,
    uniform_task_basis_microbatch_selections,
)
from .task_metric_relation import (
    BasisCoefficientMetricCover,
    PackedTaskMetricCoordinateRows,
    TaskBasisCoefficientMetricAccumulator,
    TaskBasisCoefficientMetricSummary,
    TaskMetricRelation,
    TaskMetricTable,
    accumulate_task_basis_coefficient_metric_baseline_cover_,
    accumulate_task_basis_coefficient_metric_cover_,
    allocate_task_basis_coefficient_metric_accumulator,
    basis_coefficient_metric_cover,
    finalize_task_basis_coefficient_metric_accumulator,
    task_metric_table,
    task_basis_coordinate_metric_relation,
    packed_task_metric_coordinate_rows,
    concatenate_packed_task_metric_coordinate_rows,
    task_metric_coordinate_column,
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
from .haar_source_form import (
    HAAR_SYNTHESIS_LEVEL_COUNT_RECORD,
    HaarRasterSynthesisAccumulator,
    HaarSynthesisGeometry,
    accumulate_haar_raster_synthesis_span_,
    allocate_haar_raster_synthesis_accumulator,
    finalize_haar_raster_synthesis_accumulator,
    haar_synthesis_geometry,
)
from .haar_coefficient_source import (
    complete_haar_document_support,
    compile_explicit_haar_task_basis_layout,
    compile_haar_task_basis_layout,
    PackedHaarDocumentSupport,
)


__all__ = [
    "box_muller_normal",
    "aligned_ragged_cartesian_product_positions",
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
    "analyze_requested_haar_sampled_fields",
    "compile_requested_haar_task_basis_values",
    "haar_population_band_statistics",
    "haar_coefficient_row_boundary",
    "haar_task_basis_config_from_mapping",
    "HaarTaskBasisConfig",
    "HaarTaskBasisSourcePlan",
    "HaarTaskBasisValueRequest",
    "HaarPopulationBandStatistics",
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
    "BasisAutoembeddingTensorPacket",
    "BasisEncoderTensorPacket",
    "AudioChirpletSynthesisAccumulator",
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
    "FROZEN_EPSILON_ZTC_MODEL_CHECKPOINT_BLOB",
    "FROZEN_EPSILON_ZTC_MODEL_MANIFEST_BLOB",
    "MAXIMUM_FROZEN_EPSILON_ZTC_MODEL_CHECKPOINT_BYTES",
    "MAXIMUM_FROZEN_EPSILON_ZTC_MODEL_MANIFEST_BYTES",
    "FrozenEpsilonZTCModelAuthority",
    "FrozenEpsilonZTCModelArtifactCatalog",
    "FrozenEpsilonZTCModelArtifactManifest",
    "FrozenEpsilonZTCModelArtifactReference",
    "FrozenOnlineEpsilonZTCCompleteCoefficientRowPDFProducer",
    "CoefficientRowSelectionPreparation",
    "CoefficientRowPDFSelection",
    "PackedDocumentLogEpsilonProbabilityMeasure",
    "PackedEpsilonZTCCandidateEdges",
    "PackedEpsilonZTCCensoredSequenceLayout",
    "CoefficientPopulationPreconditioning",
    "CoefficientPopulationScaleFunctionEntry",
    "ExplicitCoefficientDocumentLayout",
    "FINITE_PRODUCT_CHIRPLET_ALGEBRA_RECORD",
    "FINITE_PRODUCT_CHIRPLET_AXIS_OPERAND_RECORD",
    "FiniteProductChirpletAnalysisPlan",
    "FineToCoarseLogLinearCompleteCoefficientRowPDFProducer",
    "FiniteProductChirpletFunctional",
    "FiniteProductChirpletDocumentValueSelection",
    "FiniteProductChirpletRequestedValuePlan",
    "FiniteProductChirpletSynthesisAccumulator",
    "FiniteProductPyramidRequestedValueRelation",
    "FiniteProductPyramidStructure",
    "FiniteProductWindowPyramidGenerator",
    "FiniteProductWindowGeneratorReference",
    "HaarSynthesisGeometry",
    "HaarRasterSynthesisAccumulator",
    "HAAR_SYNTHESIS_LEVEL_COUNT_RECORD",
    "SelectedTaskBasisDocumentLayout",
    "SelectedTaskBasisDocuments",
    "TaskMetricRelation",
    "TaskMetricTable",
    "TaskBasisGeometryLayout",
    "TaskBasisDocumentLayoutTemplateCache",
    "TaskBasisDocumentLayoutTemplateKey",
    "TaskBasisMicrobatchSelection",
    "PackedBasisRateObservations",
    "PackedBasisLayout",
    "PackedBasisGraphField",
    "PackedBasisCompleteRowRoute",
    "PackedBasisEncoderPackets",
    "PackedBasisRowLayout",
    "PackedBasisCriticalEpsilonField",
    "PackedBasisRefinementTopology",
    "PackedBasisRows",
    "PackedAudioChirpletSynthesis",
    "PackedAudioClips",
    "SourceOwnedCompleteCoefficientRowPDFProducer",
    "PackedGeometryPayloadRows",
    "PackedLiteralPrefixLayout",
    "PackedCausalRootSpans",
    "PackedCoefficientRowBoundary",
    "PackedCoefficientRowStatisticalCoordinates",
    "PackedCoefficientPopulationSigma",
    "SCALE_COVARIANT_POPULATION_PRECONDITIONING_LAW",
    "PackedFiniteProductBlockCoordinates",
    "PackedFiniteProductWindowPyramidStructure",
    "PackedFiniteProductWindowSupport",
    "PackedSampledFieldGeometry",
    "PackedSampledFields",
    "PackedScalarLaneToRGBPresentation",
    "identity_scalar_lane_to_rgb_presentation",
    "SampledFieldDocumentErrorEnergy",
    "PERIODIC_BLOCK_ZERO_EXTENDED_TERMINAL_BOUNDARY",
    "ProductRefinementSchedule",
    "PreparedEpsilonZTCRelation",
    "AnalyzedTaskBasisSource",
    "PreparedTaskBasisAutoencoding",
    "PreparedTaskBasisEvaluationMicrobatch",
    "PreparedTaskBasisMicrobatch",
    "PreparedTaskBasisSourceGroup",
    "PreparedTaskBasisTarget",
    "RealizedTaskBasisSource",
    "TaskBasisSourceValueAuthority",
    "TaskBasisValueMaterializationAuthority",
    "UniformCompleteCoefficientRowPDFProducer",
    "PreparedSourceDocumentLayout",
    "RecoveredAudioChirpletFunctional",
    "align_basis_rows",
    "basis_row_layout_document_runtime_scalar_counts",
    "basis_row_layout_document_scalar_counts",
    "basis_rows_with_values",
    "basis_graph_field_document_relation",
    "bind_configured_coefficient_preconditioning",
    "canonical_json_sha256",
    "coefficient_row_budget_interval",
    "complete_coefficient_row_selection_layout",
    "dataset_discovery_config_from_mapping",
    "dataset_discovery_config_mapping",
    "coefficient_population_preconditioning_from_mapping",
    "analyze_selected_finite_product_chirplets",
    "accumulate_audio_chirplet_synthesis_span_",
    "allocate_audio_chirplet_synthesis_accumulator",
    "finalize_audio_chirplet_synthesis_accumulator",
    "frozen_epsilon_ztc_model_artifact_reference_from_mapping",
    "frozen_epsilon_ztc_model_artifact_reference_mapping",
    "frozen_epsilon_ztc_model_artifact_manifest_mapping",
    "accumulate_finite_product_chirplet_synthesis_span_",
    "allocate_finite_product_chirplet_synthesis_accumulator",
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
    "construct_product_refinement_index",
    "coefficient_population_sigmas",
    "apply_finite_product_pyramid_inverse_values",
    "compile_finite_product_chirplet_structure",
    "compile_finite_product_task_basis_source_blocks",
    "compile_finite_product_task_basis_value_request",
    "compile_finite_product_task_basis_document_plan",
    "finite_product_chirplet_coefficient_row_boundary",
    "finite_product_chirplet_functional_from_mapping",
    "immutable_source_member_authority_sha256",
    "compile_finite_product_chirplet_requested_values",
    "compile_finite_product_pyramid_structure",
    "compile_finite_product_pyramid_requested_values",
    "compile_audio_chirplet_window_pyramid_structure",
    "compile_audio_chirplet_window_support",
    "complete_task_basis_document_layout",
    "compile_haar_task_basis_layout",
    "complete_haar_document_support",
    "compile_explicit_haar_task_basis_layout",
    "PackedHaarDocumentSupport",
    "complete_task_basis_documents_from_row_energy",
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
    "PackedFiniteProductRequestedSourceBlockRelation",
    "FiniteProductSourceDocumentPlan",
    "FiniteProductTaskBasisDocumentPlan",
    "FiniteProductTaskBasisValueRequest",
    "lexicographic_relation_order",
    "lower_declared_document_layout",
    "materialize_selected_task_basis_documents",
    "pack_basis_row_layouts",
    "pack_complete_task_basis_document_layouts",
    "pack_geometry_payload_rows",
    "materialize_requested_finite_product_task_basis_values",
    "packed_sampled_field_geometry",
    "sampled_field_domains_equal",
    "sampled_field_document_error_energy",
    "sampled_field_live_row_squared_error",
    "basis_complete_row_membership",
    "index_basis_complete_row_members",
    "materialize_basis_complete_row_value_overlay_",
    "prepare_basis_complete_row_value_overlay",
    "pack_basis_autoembedding_packets",
    "pack_basis_encoder_packets",
    "task_basis_autoembedding_packet",
    "pack_basis_geometry",
    "pack_product_refinement_indices",
    "plane_morton_order",
    "restore_finite_product_requested_source_blocks",
    "requested_haar_raster_support",
    "requested_haar_point_weights",
    "requested_haar_rectangle_weights",
    "critical_epsilon_field",
    "refinement_topology",
    "right_closed_counter_uniforms",
    "refinement_schedule_event_rows",
    "REFINED_BASIS_ROW_PROJECTION_FAMILY_ID",
    "UniformIntegerCoefficientRowBudgetDistribution",
    "accumulate_rate_distortion_prior_cover_",
    "allocate_rate_distortion_prior_accumulator",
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
    "task_basis_microbatch_source_groups",
    "uniform_task_basis_microbatch_selections",
    "uniform_complete_coefficient_row_pdf",
    "open_frozen_epsilon_ztc_model_artifact_catalog",
    "grouped_mean",
    "grouped_sum",
    "task_metric_table",
    "task_basis_coordinate_metric_relation",
    "packed_task_metric_coordinate_rows",
    "concatenate_packed_task_metric_coordinate_rows",
    "task_metric_coordinate_column",
    "load_verified_frozen_epsilon_ztc_checkpoint_envelope",
    "unsigned_remainder",
    "audio_chirplet_root_time_extent",
]
