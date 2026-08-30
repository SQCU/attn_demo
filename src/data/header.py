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
  `lower_declared_documents` (the one kind-free document lowering) or the
  equivalent explicit haar reduction; both produce the one `PackedBasisRows`
  relation.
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
- Selection: `realize_basis_rejection` under one
  `(critical_epsilon, child_logit_tail_mass)` policy family.
- Alignment: `align_basis_values_by_complete_row_identity` over
  source-authored complete-row identities.
- Support/value measurement: `basis_coefficient_union` (a true union) and
  `basis_coefficient_document_metrics`.
"""

from __future__ import annotations

import torch

from .wavelets import butterfly_fold, butterfly_unfold

from .basis_geometry import (
    stacked_axis_records,
    BASIS_GEOMETRY_AXIS_RECORD,
    BASIS_GEOMETRY_REFINEMENT_STAGE_EVENT_RECORD,
    BASIS_GEOMETRY_SUMMARY_RECORD,
    pack_basis_geometry,
    select_records,
)
from .basis_refinement_graph import edge_parent_positions
from .basis_rejection import (
    RealizedBasisRejection,
    TaskBasisSelection,
    realize_basis_rejection,
    realize_task_basis_selection,
    sample_basis_rejection,
    selection_epsilon_and_tail,
)
from .source_sampling import (
    exclusive_prefix_offsets,
    float_range,
    integer_range,
    mix_uint64,
    packed_document_ids,
    packed_local_positions,
)
from .refinement_rejection_pdfs import (
    cap_refinement_mask_to_row_budgets,
    composed_refinement_log_density,
    own_magnitude_log_density,
    refinement_rejection_log_density_from_mapping,
    refinement_rejection_uniforms,
    sample_refinement_rejection_mask,
    sibling_deviation_log_density,
    subtree_undercommitment_log_density,
)
from .basis_rows import (
    BasisRejectionPolicy,
    document_coefficient_row_l2_rms,
    live_row_energy,
    live_scalar_mask,
    PackedBasisRows,
    align_basis_values_by_complete_row_identity,
)
from .document_lowering import (
    ExplicitCoefficientDocuments,
    PackedGeometryPayloadRows,
    lower_declared_documents,
)
from .declared_documents import (
    AnalyzedDeclaredDocuments,
    PackedDeclaredFieldDocuments,
    PackedDeclaredFieldSynthesis,
    RecoveredDeclaredDocumentFunctional,
    analyze_declared_documents,
    recovered_declared_document_functional,
    synthesize_declared_documents,
)
from .declared_document_autoencoding import (
    AnalyzedDeclaredTaskSource,
    PackedDeclaredTaskDocuments,
    analyze_declared_task_documents,
    declared_document_coefficient_row_boundary,
    declared_document_task_metric_relation,
    declared_field_documents,
    prepare_declared_task_autoencoding,
    select_declared_task_documents,
)
from .field_sources import (
    PackedFieldSamples,
    audio_clip_field_samples,
    field_source_metrics,
    open_field_source,
    sample_field_source,
)
from .finite_product_chirplet import (
    analyze_finite_product_chirplets,
    explicit_finite_product_chirplet_documents,
    synthesize_finite_product_chirplets,
)
from .model_tensor_packets import (
    BasisEncoderTensorPacket,
    PackedBasisAutoencoding,
    pack_basis_autoencoding_packets,
    task_basis_encoder_packet,
)
from .product_refinement import (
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
    basis_coefficient_document_metrics,
    basis_coefficient_union,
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
    "document_coefficient_row_l2_rms",
    "concatenate_offsets",
    "butterfly_unfold",
    "butterfly_fold",
    "bounded_maximum_stage",
    "BASIS_GEOMETRY_AXIS_RECORD",
    "BASIS_GEOMETRY_REFINEMENT_STAGE_EVENT_RECORD",
    "BASIS_GEOMETRY_SUMMARY_RECORD",
    "AnalyzedDeclaredDocuments",
    "AnalyzedDeclaredTaskSource",
    "BasisEncoderTensorPacket",
    "BasisRejectionPolicy",
    "ExplicitCoefficientDocuments",
    "PackedDeclaredFieldDocuments",
    "PackedDeclaredFieldSynthesis",
    "PackedDeclaredTaskDocuments",
    "PackedFieldSamples",
    "RealizedBasisRejection",
    "RecoveredDeclaredDocumentFunctional",
    "TaskBasisSelection",
    "analyze_declared_documents",
    "analyze_declared_task_documents",
    "audio_clip_field_samples",
    "declared_document_coefficient_row_boundary",
    "declared_document_task_metric_relation",
    "declared_field_documents",
    "field_source_metrics",
    "open_field_source",
    "prepare_declared_task_autoencoding",
    "realize_task_basis_selection",
    "recovered_declared_document_functional",
    "sample_field_source",
    "select_declared_task_documents",
    "selection_epsilon_and_tail",
    "synthesize_declared_documents",
    "PackedBasisAutoencoding",
    "PackedBasisRows",
    "PackedGeometryPayloadRows",
    "ProductRefinementSchedule",
    "align_basis_values_by_complete_row_identity",
    "analyze_finite_product_chirplets",
    "basis_coefficient_document_metrics",
    "basis_coefficient_union",
    "causal_product_order",
    "construct_product_refinement_index",
    "dyadic_product_schedule",
    "edge_parent_positions",
    "exclusive_prefix_offsets",
    "mix_uint64",
    "mixed_radix_coordinates",
    "mixed_radix_ordinals",
    "explicit_finite_product_chirplet_documents",
    "lexicographic_relation_order",
    "lower_declared_documents",
    "pack_basis_autoencoding_packets",
    "pack_basis_geometry",
    "pack_product_refinement_indices",
    "plane_morton_order",
    "cap_refinement_mask_to_row_budgets",
    "composed_refinement_log_density",
    "own_magnitude_log_density",
    "realize_basis_rejection",
    "refinement_rejection_log_density_from_mapping",
    "refinement_rejection_uniforms",
    "sample_basis_rejection",
    "sample_refinement_rejection_mask",
    "sibling_deviation_log_density",
    "subtree_undercommitment_log_density",
    "refinement_schedule_event_rows",
    "schedule_morton_digits",
    "schedule_morton_order",
    "select_records",
    "synthesize_finite_product_chirplets",
    "task_basis_encoder_packet",
]
