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
- Documents -> coefficients: each source's analysis functional feeds
  `lower_declared_documents`, the one kind-free document lowering, and
  produces the one `PackedBasisRows` relation.
- Coefficients -> model: `task_basis_encoder_packet` is the only
  presentation of coefficients and metadata to the transformer. Neural
  embedding/unembedding of coefficient rows exists exactly once, on the
  model: `encoder.basis_row_embedding` / `decoder.basis_row_unembedding`
  applied by `src/dnn/modules/task_basis_operations.embed_task_basis_rows`
  (not imported here — the model layer sits above this header).
- Ragged composition: `pack_basis_autoencoding_packets` concatenates complete
  document relations and rebases every named foreign-key namespace. It does
  not reopen a source, reinterpret coefficient coordinates, or create a
  cross-document attention relation.
- Selection: `realize_coefficient_row_pdf_budget` is THE selection reduction.
  Every source supplies one complete-row PDF and scalar coefficient-row budget;
  `coefficient_row_replay_uniforms` lowers operational replay identity without
  adding a policy coordinate.
- Alignment: `align_basis_values_by_complete_row_identity` over source-authored
  `(document_ids, complete_row_positions)` identities.
- Support/value measurement: `basis_coefficient_union` (a true union) and
  `basis_coefficient_document_metrics`.
"""

from __future__ import annotations

import torch

from .haar import (
    analyze_packed_scanlines as analyze_haar_packed_scanlines,
    analyze_single_scanlines as analyze_haar_single_scanlines,
    butterfly_fold,
    butterfly_unfold,
    haar_idwt2,
)
from .cdf97 import (
    analyze_packed_scanlines as analyze_cdf97_packed_scanlines,
    analyze_single_scanlines as analyze_cdf97_single_scanlines,
    cdf97_idwt2,
)
from .coefficients import (
    CoefficientBatch,
    CoefficientDocument,
    CoefficientLayout,
    CoefficientSubbands,
    coefficient_band_slices,
    pack_bricks,
    pack_documents,
    pack_packed_subbands,
)

from .basis_geometry import (
    stacked_axis_records,
    BASIS_GEOMETRY_AXIS_RECORD,
    BASIS_GEOMETRY_REFINEMENT_STAGE_EVENT_RECORD,
    BASIS_GEOMETRY_SUMMARY_RECORD,
    pack_basis_geometry,
    select_records,
)
from .basis_refinement_graph import (
    edge_parent_positions,
    refinement_graph,
    select_refinement_nodes_from_coefficient_mask,
)
from .basis_rejection import (
    CoefficientRowPDFSelection,
    PackedDocumentLogEpsilonProbabilityMeasure,
    RealizedBasisRejection,
    coefficient_row_replay_uniforms,
    document_coefficient_row_budgets,
    epsilon_ztc_complete_coefficient_row_pdf,
    realize_coefficient_row_pdf_budget,
    realize_task_basis_documents,
    uniform_complete_coefficient_row_pdf,
)
from .source_sampling import (
    exclusive_prefix_offsets,
    float_range,
    integer_range,
    mix_uint64,
    packed_document_ids,
    packed_local_positions,
    unsigned_remainder,
)
from .basis_rows import (
    BasisCompleteRowIdentityJoin,
    COARSEST_BASIS_ROW_PROJECTION_FAMILY_ID,
    CompleteTaskBasisDocuments,
    REFINED_BASIS_ROW_PROJECTION_FAMILY_ID,
    PackedBasisLayout,
    PackedBasisGraphField,
    PackedBasisRateObservations,
    PackedBasisRefinementGraph,
    document_coefficient_row_l2_rms,
    live_row_energy,
    live_scalar_mask,
    PackedBasisRows,
    RealizedTaskBasisSelectionRateReceipt,
    SelectedTaskBasisDocuments,
    align_basis_rows,
    align_basis_values_by_complete_row_identity,
    basis_complete_row_storage_positions,
    basis_graph_field_document_relation,
    join_basis_complete_row_identity_positions,
)
from .document_lowering import (
    ExplicitCoefficientDocuments,
    PackedGeometryPayloadRows,
    complete_task_basis_documents,
    concatenate_geometry_payload_rows,
    empty_geometry_payload_rows,
    lower_declared_documents,
)
from .coefficient_population_preconditioning import (
    CoefficientPopulationPreconditioning,
    CoefficientRowPopulationCoordinateLaw,
    PackedCoefficientRowBoundary,
    PackedCoefficientRowStatisticalCoordinates,
    bind_configured_coefficient_preconditioning,
    coefficient_population_sigmas,
    precondition_coefficient_values,
    restore_coefficient_values,
)
from .finite_product_chirplet import (
    CHIRP_RATE_Q16_DENOMINATOR,
    FINITE_PRODUCT_CHIRPLET_ALGEBRA_RECORD,
    FINITE_PRODUCT_CHIRPLET_AXIS_OPERAND_RECORD,
    PERIODIC_BLOCK_ZERO_EXTENDED_TERMINAL_BOUNDARY,
    PackedFiniteProductBlockCoordinates,
    PackedFiniteProductFields,
    analyze_finite_product_chirplets,
    coarse_to_fine_pyramid_forward,
    coarse_to_fine_pyramid_inverse,
    explicit_finite_product_chirplet_documents,
    finite_product_block_coordinates,
    synthesize_finite_product_chirplets,
)
from .model_tensor_packets import (
    BasisEncoderTensorPacket,
    PackedBasisAutoencoding,
    pack_basis_autoencoding_packets,
    task_basis_encoder_packet,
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
    causal_product_order,
    construct_product_refinement_index,
    dyadic_product_schedule,
    lexicographic_relation_order,
    pack_product_refinement_indices,
    refinement_schedule_event_rows,
)
from .task_metric_relation import (
    BasisCoefficientUnion,
    PrimaryTaskBasisDocumentMetrics,
    TaskMetricRelation,
    TaskMetricTable,
    accumulate_normalized_group_histogram_counts_,
    allocate_normalized_group_histogram_counts,
    basis_coefficient_document_metrics,
    basis_coefficient_union,
    basis_coefficient_union_population_sigmas,
    basis_coordinate_error_covariance,
    basis_row_group_histogram_kl,
    basis_scalar_histogram_kl,
    epsilon_rate_observation_metric_table,
    finalize_normalized_group_histogram_kl,
    normalized_group_histogram_kl,
    primary_task_basis_document_metrics,
    realized_coefficient_selection_metric_table,
    sum_by,
    task_metric_table,
)
from .audio_chirplet_synthesis import (
    PackedAudioChirpletSynthesis,
    RecoveredAudioChirpletFunctional,
    recovered_audio_chirplet_functional,
    synthesize_audio_chirplets,
)
from .haar_source_form import (
    HaarSynthesisGeometry,
    PackedHaarRasterSynthesis,
    haar_synthesis_geometry,
    synthesize_haar_raster_amplitudes,
)


def schedule_morton_digits(
    coordinates: torch.Tensor,
    schedule: ProductRefinementSchedule,
) -> torch.Tensor:
    """Decode full-depth generalized-Morton digits for finest-lattice rows.

    This is the one public digit decoder; it applies the same per-event
    reduction the causal index construction uses internally.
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
    "stacked_axis_records",
    "source_order_values",
    "packed_local_positions",
    "packed_document_ids",
    "live_scalar_mask",
    "live_row_energy",
    "leading_bases",
    "integer_range",
    "float_range",
    "haar_idwt2",
    "haar_synthesis_geometry",
    "document_coefficient_row_l2_rms",
    "concatenate_offsets",
    "butterfly_unfold",
    "butterfly_fold",
    "bounded_maximum_stage",
    "BASIS_GEOMETRY_AXIS_RECORD",
    "BASIS_GEOMETRY_REFINEMENT_STAGE_EVENT_RECORD",
    "BASIS_GEOMETRY_SUMMARY_RECORD",
    "CHIRP_RATE_Q16_DENOMINATOR",
    "CoefficientBatch",
    "CoefficientDocument",
    "CoefficientLayout",
    "CoefficientSubbands",
    "BasisEncoderTensorPacket",
    "BasisCompleteRowIdentityJoin",
    "BasisCoefficientUnion",
    "PrimaryTaskBasisDocumentMetrics",
    "COARSEST_BASIS_ROW_PROJECTION_FAMILY_ID",
    "CompleteTaskBasisDocuments",
    "CoefficientRowPDFSelection",
    "PackedDocumentLogEpsilonProbabilityMeasure",
    "CoefficientPopulationPreconditioning",
    "CoefficientRowPopulationCoordinateLaw",
    "ExplicitCoefficientDocuments",
    "FINITE_PRODUCT_CHIRPLET_ALGEBRA_RECORD",
    "FINITE_PRODUCT_CHIRPLET_AXIS_OPERAND_RECORD",
    "HaarSynthesisGeometry",
    "RealizedBasisRejection",
    "RealizedTaskBasisSelectionRateReceipt",
    "SelectedTaskBasisDocuments",
    "TaskMetricRelation",
    "TaskMetricTable",
    "PackedBasisAutoencoding",
    "PackedBasisRateObservations",
    "PackedBasisLayout",
    "PackedBasisGraphField",
    "PackedBasisRefinementGraph",
    "PackedBasisRows",
    "PackedAudioChirpletSynthesis",
    "PackedGeometryPayloadRows",
    "PackedCausalRootSpans",
    "PackedCoefficientRowBoundary",
    "PackedCoefficientRowStatisticalCoordinates",
    "PackedFiniteProductBlockCoordinates",
    "PackedFiniteProductFields",
    "PackedHaarRasterSynthesis",
    "PERIODIC_BLOCK_ZERO_EXTENDED_TERMINAL_BOUNDARY",
    "ProductRefinementSchedule",
    "RecoveredAudioChirpletFunctional",
    "align_basis_values_by_complete_row_identity",
    "align_basis_rows",
    "basis_complete_row_storage_positions",
    "basis_graph_field_document_relation",
    "bind_configured_coefficient_preconditioning",
    "analyze_finite_product_chirplets",
    "analyze_cdf97_packed_scanlines",
    "analyze_cdf97_single_scanlines",
    "analyze_haar_packed_scanlines",
    "analyze_haar_single_scanlines",
    "basis_coefficient_document_metrics",
    "basis_coefficient_union",
    "basis_coefficient_union_population_sigmas",
    "basis_coordinate_error_covariance",
    "basis_row_group_histogram_kl",
    "basis_scalar_histogram_kl",
    "epsilon_rate_observation_metric_table",
    "causal_product_order",
    "construct_product_refinement_index",
    "coefficient_population_sigmas",
    "coefficient_band_slices",
    "cdf97_idwt2",
    "coarse_to_fine_pyramid_forward",
    "coarse_to_fine_pyramid_inverse",
    "coefficient_row_replay_uniforms",
    "complete_task_basis_documents",
    "concatenate_geometry_payload_rows",
    "document_coefficient_row_budgets",
    "epsilon_ztc_complete_coefficient_row_pdf",
    "dyadic_product_schedule",
    "edge_parent_positions",
    "exclusive_prefix_offsets",
    "mix_uint64",
    "mixed_radix_coordinates",
    "mixed_radix_ordinals",
    "explicit_finite_product_chirplet_documents",
    "empty_geometry_payload_rows",
    "finite_product_block_coordinates",
    "lexicographic_relation_order",
    "lower_declared_documents",
    "join_basis_complete_row_identity_positions",
    "pack_basis_autoencoding_packets",
    "pack_bricks",
    "pack_documents",
    "pack_packed_subbands",
    "pack_basis_geometry",
    "pack_product_refinement_indices",
    "plane_morton_order",
    "primary_task_basis_document_metrics",
    "realize_coefficient_row_pdf_budget",
    "realize_task_basis_documents",
    "refinement_graph",
    "realized_coefficient_selection_metric_table",
    "refinement_schedule_event_rows",
    "REFINED_BASIS_ROW_PROJECTION_FAMILY_ID",
    "precondition_coefficient_values",
    "recovered_audio_chirplet_functional",
    "restore_coefficient_values",
    "schedule_morton_digits",
    "schedule_morton_order",
    "select_records",
    "select_refinement_nodes_from_coefficient_mask",
    "synthesize_audio_chirplets",
    "synthesize_finite_product_chirplets",
    "synthesize_haar_raster_amplitudes",
    "task_basis_encoder_packet",
    "uniform_complete_coefficient_row_pdf",
    "accumulate_normalized_group_histogram_counts_",
    "allocate_normalized_group_histogram_counts",
    "finalize_normalized_group_histogram_kl",
    "normalized_group_histogram_kl",
    "sum_by",
    "task_metric_table",
    "unsigned_remainder",
]
