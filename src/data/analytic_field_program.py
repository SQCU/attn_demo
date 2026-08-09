"""Device-dispatched source program for mixed analytic image fields.

The sparse Haar traversal supplies point and region queries in one packed
address space.  Source kinds are data, not Python control flow: a CUDA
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
    artifact_float_values: torch.Tensor
    artifact_integer_values: torch.Tensor
    kind_artifact_descriptors: torch.Tensor


@dataclass(frozen=True, slots=True)
class PackedAnalyticFieldQueries:
    """Point, dyadic-region, and document-energy queries in packed tensors."""

    point_document_ids: torch.Tensor
    point_coordinates: torch.Tensor
    row_document_ids: torch.Tensor
    row_scale_ids: torch.Tensor
    row_ordinals: torch.Tensor
    row_bounds: torch.Tensor
    row_spans: torch.Tensor
    image_sizes: torch.Tensor
    levels: torch.Tensor


@dataclass(frozen=True, slots=True)
class PackedAnalyticFieldOutputs:
    """Caller-owned result buffers with stable workspace addresses."""

    point_values: torch.Tensor
    row_variation_upper_bounds: torch.Tensor
    document_rms: torch.Tensor


_SCHEMA = torch.library.Library("attn_demo", "FRAGMENT")
_SCHEMA.define(
    "execute_packed_analytic_field("
    "Tensor document_kind_ids, "
    "Tensor document_artifact_ids, "
    "Tensor document_parameter_bytes, "
    "Tensor document_parameter_offsets, "
    "Tensor artifact_float_values, "
    "Tensor artifact_integer_values, "
    "Tensor kind_artifact_descriptors, "
    "Tensor point_document_ids, "
    "Tensor point_coordinates, "
    "Tensor row_document_ids, "
    "Tensor row_scale_ids, "
    "Tensor row_ordinals, "
    "Tensor row_bounds, "
    "Tensor row_spans, "
    "Tensor image_sizes, "
    "Tensor levels, "
    "Tensor(a!) point_values, "
    "Tensor(b!) row_variation_upper_bounds, "
    "Tensor(c!) document_rms) -> ()"
)


def execute_packed_analytic_field(
    program: PackedAnalyticSourceProgram,
    queries: PackedAnalyticFieldQueries,
    outputs: PackedAnalyticFieldOutputs,
) -> None:
    """Run the registered CUDA field program without a host-side dispatch."""

    torch.ops.attn_demo.execute_packed_analytic_field(
        program.document_kind_ids,
        program.document_artifact_ids,
        program.document_parameter_bytes,
        program.document_parameter_offsets,
        program.artifact_float_values,
        program.artifact_integer_values,
        program.kind_artifact_descriptors,
        queries.point_document_ids,
        queries.point_coordinates,
        queries.row_document_ids,
        queries.row_scale_ids,
        queries.row_ordinals,
        queries.row_bounds,
        queries.row_spans,
        queries.image_sizes,
        queries.levels,
        outputs.point_values,
        outputs.row_variation_upper_bounds,
        outputs.document_rms,
    )


__all__ = [
    "PackedAnalyticFieldOutputs",
    "PackedAnalyticFieldQueries",
    "PackedAnalyticSourceProgram",
    "execute_packed_analytic_field",
]
