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
    "Tensor row_offsets, "
    "int scale_index, "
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
    "Tensor(g!) required_work_capacity, "
    "Tensor(h!) status, "
    "Tensor(i!) work_classes, "
    "Tensor(j!) work_sums, "
    "Tensor(k!) work_square_sums, "
    "Tensor(l!) root_work_indices) -> ()"
)


def execute_packed_analytic_field(
    document_kind_ids: torch.Tensor,
    document_artifact_ids: torch.Tensor,
    document_parameter_bytes: torch.Tensor,
    document_parameter_offsets: torch.Tensor,
    document_float_values: torch.Tensor,
    document_float_offsets: torch.Tensor,
    document_integer_values: torch.Tensor,
    document_integer_offsets: torch.Tensor,
    artifact_float_values: torch.Tensor,
    artifact_integer_values: torch.Tensor,
    kind_artifact_descriptors: torch.Tensor,
    row_offsets: torch.Tensor,
    scale_index: int,
    row_document_ids: torch.Tensor,
    row_scale_ids: torch.Tensor,
    row_ordinals: torch.Tensor,
    row_bounds: torch.Tensor,
    row_spans: torch.Tensor,
    image_sizes: torch.Tensor,
    levels: torch.Tensor,
    relative_epsilon: torch.Tensor,
    maximum_morton_bit_count: int,
    maximum_field_depth: int,
    row_values: torch.Tensor,
    row_valid_counts: torch.Tensor,
    row_significant: torch.Tensor,
    row_variation_upper_bounds: torch.Tensor,
    document_rms: torch.Tensor,
    document_square_sums: torch.Tensor,
    required_work_capacity: torch.Tensor,
    status: torch.Tensor,
    work_classes: torch.Tensor,
    work_sums: torch.Tensor,
    work_square_sums: torch.Tensor,
    root_work_indices: torch.Tensor,
) -> None:
    """Run one registered field op over borrowed slabs and offsets."""

    torch.ops.attn_demo.execute_packed_analytic_field(
        document_kind_ids,
        document_artifact_ids,
        document_parameter_bytes,
        document_parameter_offsets,
        document_float_values,
        document_float_offsets,
        document_integer_values,
        document_integer_offsets,
        artifact_float_values,
        artifact_integer_values,
        kind_artifact_descriptors,
        row_offsets,
        scale_index,
        row_document_ids,
        row_scale_ids,
        row_ordinals,
        row_bounds,
        row_spans,
        image_sizes,
        levels,
        relative_epsilon,
        maximum_morton_bit_count,
        maximum_field_depth,
        row_values,
        row_valid_counts,
        row_significant,
        row_variation_upper_bounds,
        document_rms,
        document_square_sums,
        required_work_capacity,
        status,
        work_classes,
        work_sums,
        work_square_sums,
        root_work_indices,
    )


__all__ = [
    "PackedAnalyticSourceProgram",
    "execute_packed_analytic_field",
]
