"""Device-dispatched source program for mixed analytic image fields.

The sparse Haar traversal supplies coefficient-row and region queries in one
packed address space. Source kinds are data, not Python control flow: a CUDA
implementation reads ``document_kind_ids`` and interprets each document's
parameter byte span and artifact descriptor in-device.  The operation owns no
output allocation, so its caller can use stable high-water workspace pointers
during CUDA graph capture.
"""

from dataclasses import dataclass

import torch


@dataclass(frozen=True, slots=True)
class PackedAnalyticSourceProgram:
    """All document and source-kind operands for one mixed field program.

    ``document_parameter_bytes`` is source provenance as well as executable
    input. ``kind_artifact_descriptors[kind]`` contains source-defined offsets
    and shapes into the two immutable artifact slabs.  ``document_artifact_ids``
    selects a source-owned member such as a Dragon sheet or font face.  No
    Python object, callable, or modality dictionary crosses this boundary.
    """

    document_kind_ids: torch.Tensor
    document_artifact_ids: torch.Tensor
    document_parameter_bytes: torch.Tensor
    document_parameter_offsets: torch.Tensor
    document_float_values: torch.Tensor
    document_float_offsets: torch.Tensor
    document_integer_values: torch.Tensor
    document_integer_offsets: torch.Tensor
    artifact_float_values: torch.Tensor
    artifact_integer_values: torch.Tensor
    kind_artifact_descriptors: torch.Tensor


@dataclass(frozen=True, slots=True)
class PackedAnalyticFieldQueries:
    """Dyadic coefficient rows and document-energy queries in packed tensors.

    A source kernel emits the exact discrete pixel-center Haar row used by the
    endorsed codec. Point quadrature is deliberately absent: it changes both
    coefficients and RMS and therefore defines a different task.
    """

    row_start: torch.Tensor
    row_count: torch.Tensor
    row_document_ids: torch.Tensor
    row_scale_ids: torch.Tensor
    row_ordinals: torch.Tensor
    row_bounds: torch.Tensor
    row_spans: torch.Tensor
    image_sizes: torch.Tensor
    levels: torch.Tensor
    relative_epsilon: torch.Tensor


@dataclass(frozen=True, slots=True)
class PackedAnalyticFieldOutputs:
    """Caller-owned result and adaptive work buffers with stable addresses."""

    row_values: torch.Tensor
    row_valid_counts: torch.Tensor
    row_significant: torch.Tensor
    row_variation_upper_bounds: torch.Tensor
    document_rms: torch.Tensor
    document_square_sums: torch.Tensor
    work_count: torch.Tensor
    required_work_capacity: torch.Tensor
    status: torch.Tensor
    work_row_indices: torch.Tensor
    work_cell_indices: torch.Tensor
    work_slots: torch.Tensor
    work_depths: torch.Tensor
    work_tops: torch.Tensor
    work_lefts: torch.Tensor
    work_sizes: torch.Tensor
    work_first_children: torch.Tensor
    work_classes: torch.Tensor
    work_sums: torch.Tensor
    work_square_sums: torch.Tensor
    root_work_indices: torch.Tensor


_SCHEMA = torch.library.Library("attn_demo", "FRAGMENT")
_SCHEMA.define(
    "execute_packed_analytic_field("
    "Tensor document_kind_ids, "
    "Tensor document_artifact_ids, "
    "Tensor document_parameter_bytes, "
    "Tensor document_parameter_offsets, "
    "Tensor document_float_values, "
    "Tensor document_float_offsets, "
    "Tensor document_integer_values, "
    "Tensor document_integer_offsets, "
    "Tensor artifact_float_values, "
    "Tensor artifact_integer_values, "
    "Tensor kind_artifact_descriptors, "
    "Tensor row_start, "
    "Tensor row_count, "
    "Tensor row_document_ids, "
    "Tensor row_scale_ids, "
    "Tensor row_ordinals, "
    "Tensor row_bounds, "
    "Tensor row_spans, "
    "Tensor image_sizes, "
    "Tensor levels, "
    "Tensor relative_epsilon, "
    "int maximum_morton_bit_count, "
    "int maximum_field_depth, "
    "Tensor(a!) row_values, "
    "Tensor(b!) row_valid_counts, "
    "Tensor(c!) row_significant, "
    "Tensor(d!) row_variation_upper_bounds, "
    "Tensor(e!) document_rms, "
    "Tensor(f!) document_square_sums, "
    "Tensor(g!) work_count, "
    "Tensor(h!) required_work_capacity, "
    "Tensor(i!) status, "
    "Tensor(j!) work_row_indices, "
    "Tensor(k!) work_cell_indices, "
    "Tensor(l!) work_slots, "
    "Tensor(m!) work_depths, "
    "Tensor(n!) work_tops, "
    "Tensor(o!) work_lefts, "
    "Tensor(p!) work_sizes, "
    "Tensor(q!) work_first_children, "
    "Tensor(r!) work_classes, "
    "Tensor(s!) work_sums, "
    "Tensor(t!) work_square_sums, "
    "Tensor(u!) root_work_indices) -> ()"
)


def execute_packed_analytic_field(
    program: PackedAnalyticSourceProgram,
    queries: PackedAnalyticFieldQueries,
    outputs: PackedAnalyticFieldOutputs,
    *,
    maximum_morton_bit_count: int,
    maximum_field_depth: int,
) -> None:
    """Run the registered CUDA field program without a host-side dispatch."""

    torch.ops.attn_demo.execute_packed_analytic_field(
        program.document_kind_ids,
        program.document_artifact_ids,
        program.document_parameter_bytes,
        program.document_parameter_offsets,
        program.document_float_values,
        program.document_float_offsets,
        program.document_integer_values,
        program.document_integer_offsets,
        program.artifact_float_values,
        program.artifact_integer_values,
        program.kind_artifact_descriptors,
        queries.row_start,
        queries.row_count,
        queries.row_document_ids,
        queries.row_scale_ids,
        queries.row_ordinals,
        queries.row_bounds,
        queries.row_spans,
        queries.image_sizes,
        queries.levels,
        queries.relative_epsilon,
        maximum_morton_bit_count,
        maximum_field_depth,
        outputs.row_values,
        outputs.row_valid_counts,
        outputs.row_significant,
        outputs.row_variation_upper_bounds,
        outputs.document_rms,
        outputs.document_square_sums,
        outputs.work_count,
        outputs.required_work_capacity,
        outputs.status,
        outputs.work_row_indices,
        outputs.work_cell_indices,
        outputs.work_slots,
        outputs.work_depths,
        outputs.work_tops,
        outputs.work_lefts,
        outputs.work_sizes,
        outputs.work_first_children,
        outputs.work_classes,
        outputs.work_sums,
        outputs.work_square_sums,
        outputs.root_work_indices,
    )


__all__ = [
    "PackedAnalyticFieldOutputs",
    "PackedAnalyticFieldQueries",
    "PackedAnalyticSourceProgram",
    "execute_packed_analytic_field",
]
