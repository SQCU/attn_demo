"""Single public surface for ccctok, clodtok and continuous models.

ccctok owns the CCA3 wire. clodtok owns its vocabulary and ID stream.
Both execute through the fused unified-Arena Tile-DAG (`fused_views` + `emit_fused.ml`). Continuous neural basis
and CCA submodules are imported lazily per requested symbol so CPU/Metal hosts
never eagerly import Triton-only kernel modules.
"""
from __future__ import annotations

from importlib import import_module
from importlib.util import find_spec

from . import ccctok, clodtok

_TRITON_ONLY_MODULES = frozenset({
    ".basis_rejection",
    ".finite_product_chirplet",
    ".finite_product_chirplet_documents",
    ".haar",
    ".haar_coefficient_source",
    ".text_requested_haar",
})

_MODULE_EXPORTS: dict[str, tuple[str, ...]] = {
    ".ccctok": (
        "ByteRoot", "FieldRoot", "DeclaredClosure",
        "DecodedByteRoot", "DecodedFieldRoot", "DecodedClosure",
        "FieldView", "build_land_bmp", "build_closure_prologue",
        "encode_closure", "decode_closure", "encode_cc01_field", "read_cc01_field",
        "window_ola_analysis", "synthesize_ola_chirplet_stream",
        "tokenize", "tokenize_spans", "tokenize_gif_field", "read_field", "detokenize",
        "detokenize_into", "detokenize_outer_bytes", "beam", "close_ancestors",
        "transducer",
    ),
    ".cca.namespace": (
        "BeamNamespace", "OctetResponse", "strip_llvm_bitcode_spans",
    ),
    ".cca.source_codecs": (
        "MuxReencodeConfig", "DEFAULT_MUX_REENCODE_CONFIG",
        "HIGHSTREAMING_MUX_CONFIG", "LOWSTREAMING_MUX_CONFIG",
        "fits_top_haar_sram",
        "opus_reference_transcode_pcm", "audio_chirplet_closure",
        "encode_audio_chirplet_wire", "restore_audio_chirplet_wire",
        "video_mux_closure", "encode_video_mux_wire", "restore_video_mux_wire",
        "swf_mux_closure", "demux_reencode_swf_wire", "restore_swf_mux_wire",
        "timeseries_chirplet_closure", "encode_timeseries_chirplet_wire",
        "decode_timeseries_chirplet_wire", "mux_reencode_octets",
        "decode_mux_reencoded_wire",
    ),
    ".cca.page_renderer": (
        "FOURCC_PAGE", "FOURCC_PGIM", "THEMES",
        "DEFAULT_VISION_LANGUAGES",
        "MILD_OCR_PAGE_CONFIG", "DEEP_MILD_OCR_PAGE_CONFIG",
        "PageTheme", "PageRenderConfig", "RenderedHomestuckPage",
        "OcrMetrics", "Utf8ByteProfile", "Utf8QuirkOcrMetrics",
        "StageOcrBox", "StageGroundingAudit",
        "segment_unicode_graphemes", "profile_utf8_stream",
        "render_homestuck_page", "homestuck_page_closure",
        "beam_page_spatial_band", "encode_homestuck_page_wire",
        "decode_homestuck_page_closure", "vision_ocr_rgb_tensor",
        "tesseract_ocr_rgb_tensor", "ocr_edit_metrics",
        "utf8_quirk_ocr_metrics", "ground_stage_text_to_image",
        "audit_stage_text_grounding",
    ),
    ".cca.computer_use": (
        "FOURCC_CU01", "FOURCC_HID0", "FOURCC_KIN0", "FOURCC_STG0",
        "HID_KEY_ENTER", "HID_KEY_ESCAPE", "HID_KEY_TAB", "HID_KEY_SPACE",
        "HID_KEY_RIGHT", "HID_KEY_LEFT", "HID_KEY_DOWN", "HID_KEY_UP",
        "BTN_LEFT", "BTN_RIGHT", "BTN_MIDDLE",
        "HID_NAME_TO_CODE", "HID_CODE_TO_NAME",
        "ComputerUseAction", "EgocentricEpoch", "CU01RolloutConfig",
        "DEFAULT_CU01_CONFIG", "MILD_OCR_CU01_CONFIG", "DecodedCU01Rollout",
        "pack_sparse_hid_epochs", "unpack_sparse_hid_epochs",
        "cu01_rollout_closure", "beam_cu01_spatial_band",
        "encode_cu01_rollout_wire", "splice_twin_aud0_chirplets_onto_cu01_wire",
        "decode_cu01_rollout_closure",
    ),
    ".cca.swf_inspect": (
        "SWFTextAndAffordances", "classify_swf_engine_tier",
        "extract_swf_text_and_buttons",
    ),
    ".cca.interactive_rollout": (
        "OPENBOUND_ENTRIES", "ChoicePolicyFn", "RolloutCapture",
        "ArchiveWork", "AffordanceEdge", "FrontierNode",
        "HeadlessInteractiveSession", "compute_stage_state_key",
        "discover_all_flash_and_sburb_works",
        "make_inkling2_choice_policy",
        "rollout_sburb_walkaround", "rollout_swf_timeline",
        "rollout_swf_graph", "rollout_swf_interactive",
    ),
    ".clodtok": (
        "IdsWithScopes", "EngramKeys", "id_transducer",
        "engram_cursor", "vocab", "tokenize_gif_ids", "action_window",
        "encode_ids", "encode_to_ids_with_scopes", "detokenize_ids",
        "detokenize_ids_into", "engram_extract_keys", "land_mark", "land_unmark",
    ),
    ".basis_refinement_graph": (
        "EpsilonZTCResult", "FieldGeometry", "RMS_MODE_CAUSAL_WINDOW",
        "RMS_MODE_DOCUMENT", "RefinementHierarchy", "apply_epsilon_ztc",
        "causal_window_rms", "compute_critical_epsilon",
        "compute_critical_epsilon_rows", "document_row_l2_rms",
        "dyadic_analyze_hierarchy", "dyadic_synthesize_hierarchy",
        "verify_blackwell_nesting", "verify_blackwell_nesting_rows",
    ),
    ".cca.slab_db": (
        "SLAB_MAGIC", "ROW_UNTOUCHED", "ROW_INDEXED", "ROW_WIRE_READY", "ROW_TOKENS_READY",
        "SlabSlice", "ParquetOctetShard", "ParquetLazySlice",
        "CorpusSlabViews", "MaterializedIndexView", "CorpusSlab",
        "TokenizedSpan", "AsyncIteratorPrefetcher",
        "tensor_memoryview_1d", "mx_from_tensor_zero_copy", "tensor_u16_as_array",
        "pread_file_slice", "fast_closure_root_and_children", "fast_closure_top_children", "fast_closure_has_ge2_children",
        "fast_closure_prompt_byte_cut", "fast_beam_ccls_spatial_band", "fast_closure_prefix_budget_bytes",
        "query_memory_db_records", "iter_packed_tensor_windows",
    ),
    ".cca.live_corpus_loader": (
        "REPO_ROOT", "DEFAULT_CURRICULUM_PATH", "DEFAULT_VOCAB_DIR",
        "MODALITY_ORDER", "FolderSource", "ParquetSource", "MemoryDBSource",
        "IndexedCorpusSource", "CorpusConfig", "encode_parquet_columns",
        "LiveCorpusLoader", "LiveDocument", "PackedBatch",
        "OctetRecord", "SampledDocument",
        "load_uhc_story_index", "load_uhc_views_and_assets",
        "retokenize_homestuck_mspa", "retokenize_slice_stream",
        "retokenize_zip_stream", "retokenize_asset_pack",
    ),
    ".audio_opus_donor": (
        "transcode_opus_perceptual_reference_pcm",
    ),
    ".audio_chirplet": (
        "AudioChirpletSynthesisAccumulator", "PackedAudioChirpletSynthesis",
        "accumulate_audio_chirplet_synthesis_span_",
        "allocate_audio_chirplet_synthesis_accumulator",
        "finalize_audio_chirplet_synthesis_accumulator",
    ),
    ".basis_geometry": (
        "SUMMARY_INTRINSIC_RVQ_TOKEN_COUNT_COLUMN",
        "SUMMARY_REALIZED_RVQ_TOKEN_COUNT_COLUMN",
        "basis_geometry_selected_row_positions", "basis_geometry_with_ordering",
        "stacked_axis_records",
    ),
    ".basis_rejection": (
        "EdgeDomain", "document_coefficient_row_budgets", "edge_measure",
        "epsilon_row_pdf", "explicit_edge_domain", "log_linear_row_pdf",
        "race_prefix", "select_nodes",
    ),
    ".basis_rows": (
        "COARSEST_BASIS_ROW_PROJECTION_FAMILY_ID", "PackedBasisGraphField",
        "PackedBasisLayout", "PackedBasisRowLayout", "PackedBasisRows",
        "PackedCoefficientPatches", "REFINED_BASIS_ROW_PROJECTION_FAMILY_ID",
        "TaskBasisLayoutSelection", "basis_complete_row_membership",
        "basis_graph_field_document_relation", "basis_rows_with_values",
        "coefficient_patch_members", "grouped_sum", "live_row_energy",
        "live_scalar_mask", "materialize_basis_complete_row_value_overlay_",
        "pack_coefficient_patch_values",
        "prepare_basis_complete_row_value_overlay",
        "prepare_coefficient_patches", "select_basis_layout_positions",
        "select_basis_row_layout_positions", "unpack_coefficient_patch_values",
    ),
    ".coefficient_population_preconditioning": (
        "CoefficientPopulationPreconditioning",
        "PackedCoefficientPopulationSigma", "PackedCoefficientPreconditioning",
        "PackedCoefficientRowBoundary",
        "PackedCoefficientRowStatisticalCoordinates",
        "bind_configured_coefficient_preconditioning",
        "coefficient_population_sigmas", "precondition_coefficient_values",
        "restore_coefficient_values",
    ),
    ".dataset_service": ("DatasetDiscoveryConfig",),
    ".document_lowering": (
        "CompleteTaskBasisDocumentLayout", "CompleteTaskBasisDocuments",
        "PackedGeometryPayloadRows", "SelectedTaskBasisDocumentLayout",
        "TaskBasisDocumentLayoutTemplateCache",
        "TaskBasisDocumentLayoutTemplateKey", "TaskBasisGeometryLayout",
        "coefficient_support", "complete_task_basis_documents_from_row_energy",
        "empty_geometry_payload_rows",
        "materialize_selected_task_basis_documents", "pack_support_geometry",
        "packed_task_basis_geometry_layout",
    ),
    ".epsilon_ztc_estimator_relation": (
        "PackedEpsilonZTCCensoredSequenceLayout", "PackedLiteralPrefixLayout",
        "PreparedEpsilonZTCRelation", "pack_epsilon_ztc_inference_relations",
        "prepare_epsilon_ztc_inference_relation",
        "prepare_packed_literal_prefix_layout", "prepend_epsilon_ztc_geometry",
    ),
    ".finite_product_chirplet": (
        "AffineGeneratorRun", "FiniteProductBlockRequest",
        "FiniteProductEmission", "FiniteProductStructure",
        "FiniteProductSynthesisState", "FiniteProductValuePlan",
        "accumulate_finite_product_chirplet_synthesis_span_",
        "allocate_finite_product_chirplet_synthesis_accumulator",
        "compile_finite_product_value_plan",
        "evaluate_finite_product_value_plan",
    ),
    ".finite_product_chirplet_documents": (
        "CompactFiniteProductLayout", "FiniteProductBytePhases",
        "FiniteProductChirpletFunctional", "FiniteProductPlan",
        "FiniteProductSourcePlan",
        "compile_compact_finite_product_emission_layout",
        "compile_compact_finite_product_task_basis_document_plan",
        "compile_finite_product_task_basis_source_blocks",
        "compile_finite_product_task_basis_value_request",
        "finite_product_acquisition_byte_counts", "finite_product_byte_phases",
        "finite_product_chirplet_coefficient_row_boundary",
        "finite_product_chirplet_functional_from_mapping",
        "materialize_requested_finite_product_task_basis_values",
        "project_finite_product_target_rows",
        "select_compact_finite_product_task_basis_layout",
        "unrank_finite_product_rows",
    ),
    ".finite_schedule": (
        "CHIRP_RATES", "build_unitary_chirp_q13_table",
        "chirplet_temporal_stage", "cola_window_frame",
        "cola_window_synthesize", "dyadic_product_schedule",
        "exclusive_prefix_offsets", "invert_unitary_chirp_1d",
        "periodic_sqrt_hann", "unitary_dc_orthogonal_chirp_matrix",
    ),
    ".frozen_epsilon_ztc_model_artifact": (
        "FrozenEpsilonZTCModelArtifactCatalog",
        "FrozenEpsilonZTCModelArtifactReference",
        "load_verified_frozen_epsilon_ztc_checkpoint_envelope",
        "open_frozen_epsilon_ztc_model_artifact_catalog",
    ),
    ".haar": (
        "PackedHaarAnalysisSchedule", "PackedHaarTransform",
        "packed_haar_analysis_schedule", "packed_haar_transform",
        "packed_haar_transform_document_scalar_counts",
        "select_packed_haar_analysis_schedule_documents",
        "select_packed_haar_transform_values",
    ),
    ".haar_coefficient_source": (
        "HaarRasterSynthesisAccumulator", "HaarSynthesisGeometry",
        "HaarTaskBasisConfig", "HaarTaskBasisSourcePlan",
        "HaarTaskBasisValueRequest", "PackedCompactHaarTaskBasisLayout",
        "accumulate_haar_raster_synthesis_span_",
        "allocate_haar_raster_synthesis_accumulator",
        "compile_compact_haar_task_basis_layout",
        "finalize_haar_raster_synthesis_accumulator",
        "haar_coefficient_row_boundary", "haar_synthesis_geometry",
        "haar_task_basis_config_from_mapping",
        "select_compact_haar_task_basis_layout",
    ),
    ".immutable_artifact_identity": (
        "FrozenEpsilonZTCModelAuthority", "canonical_json_sha256",
    ),
    ".model_tensor_packets": (
        "BasisAutoembeddingTensorPacket", "BasisEncoderTensorPacket",
        "PackedBasisCompleteRowRoute", "PackedBasisEncoderPackets",
        "TaskBasisNormalizedSpanExecution",
        "allocate_basis_autoembedding_packet", "pack_basis_encoder_packets",
        "task_basis_autoembedding_packet", "task_basis_coefficient_layout",
        "task_basis_encoder_packet",
        "task_basis_population_normalized_document_error",
        "task_basis_support_energy_span_objective",
        "task_basis_task_coordinate_span_values",
    ),
    ".parametric_chirplet_codec": (
        "CHIRPLET_HEADER", "chirplet_field_widths", "chirplet_parameter_chart",
        "decode_chirplet_description", "encode_chirplet_description",
        "evaluate_parametric_chirplets", "fit_parametric_chirplets",
        "normalized_chirplet_coordinates",
        "pack_chirplet_unsigned_codes",
        "unpack_chirplet_unsigned_codes",
    ),
    ".product_refinement": ("PackedCausalRootSpans",),
    ".sampled_fields": (
        "BytePartition", "PackedSampledFieldGeometry", "PackedSampledFields",
        "PackedScalarLaneToRGBPresentation", "RowRoute",
        "SampledFieldDocumentErrorEnergy", "byte_partitions",
        "identity_scalar_lane_to_rgb_presentation",
        "packed_sampled_field_geometry", "product_to", "row_routes",
        "sampled_field_document_byte_counts",
        "sampled_field_document_error_energy", "sampled_field_domains_equal",
        "sum_byte_terms",
    ),
    ".source_sampling": (
        "box_muller_normal", "coordinate_uniforms", "counter_uniforms",
        "float_range", "integer_range",
        "mix_uint64", "mix_uint64_scalar", "mixed_stream_seed", "packed_owner_ids",
        "packed_owner_local_positions", "unsigned_remainder",
    ),
    ".task_basis_microbatch_sampling": (
        "TaskBasisMicrobatchSelection", "task_basis_microbatch_source_groups",
        "uniform_task_basis_microbatch_selections",
    ),
    ".task_basis_types": (
        "CurrentEpsilonPDF", "FrozenEpsilonPDF", "LogLinearPDF", "PDF",
        "PriorPDF", "Selection", "TaskBasisMicrobatch", "TaskBasisSource",
        "TaskBasisSourceDocuments", "TaskBasisSourceSpan", "TaskBasisTarget",
        "UniformBudget", "UniformPDF", "same_pdf",
    ),
    ".task_metric_relation": (
        "PackedTaskMetricCoordinateRows",
        "TaskBasisCoefficientMetricAccumulator",
        "TaskBasisCoefficientMetricBaseline",
        "TaskBasisCoefficientMetricSummary", "TaskMetricRelation",
        "TaskMetricTable", "accumulate_rate_",
        "accumulate_task_basis_coefficient_metric_baseline_",
        "accumulate_task_basis_coefficient_metric_cover_",
        "allocate_task_basis_coefficient_metric_accumulator",
        "allocate_task_basis_coefficient_metric_baseline",
        "basis_coefficient_metric_cover", "basis_coefficient_row_squared_error",
        "concatenate_packed_task_metric_coordinate_rows",
        "finalize_task_basis_coefficient_metric_accumulator",
        "open_rate_distortion_fold", "packed_task_metric_coordinate_rows",
        "rate_distortion_pdf", "set_reference_",
        "task_basis_coordinate_metric_relation",
        "task_metric_coordinate_column", "task_metric_table",
    ),
    ".text_requested_haar": (
        "TextHaarTransform", "materialize_requested_text_haar_values",
    ),
}

_EXPORT_MODULES: dict[str, str] = {
    name: module_name
    for module_name, names in _MODULE_EXPORTS.items()
    for name in names
}


def lower_task_basis_source_rows(planned, source_row_positions):
    """Realize exactly a document-grouped request and its occupied ancestors."""

    from .haar_coefficient_source import (
        HaarTaskBasisSourcePlan,
        _lower_requested_haar_rows,
    )
    from .finite_product_chirplet_documents import (
        FiniteProductSourcePlan,
        _lower_requested_finite_product_rows,
    )

    match planned:
        case HaarTaskBasisSourcePlan() as plan:
            return _lower_requested_haar_rows(
                plan.coefficient_layout, plan.descriptor_width, source_row_positions,
            )
        case FiniteProductSourcePlan() as plan:
            return _lower_requested_finite_product_rows(
                *plan.task_basis, source_row_positions,
            )
        case unsupported:
            raise TypeError(f"unsupported coefficient domain {unsupported!r}")


_with_triton = find_spec("triton") is not None
__all__ = [
    "ccctok",
    "clodtok",
    *(
        name
        for name, module_name in _EXPORT_MODULES.items()
        if _with_triton or module_name not in _TRITON_ONLY_MODULES
    ),
    *(("lower_task_basis_source_rows",) if _with_triton else ()),
]


def __getattr__(name: str):
    if name.startswith("_"):
        raise AttributeError(name)
    module_name = _EXPORT_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name, __package__), name)
    globals()[name] = value
    return value
