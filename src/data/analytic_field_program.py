"""Device-dispatched source program for mixed analytic image fields.

The sparse Haar producer supplies region operands in one packed address space.
Source kinds are data, not Python control flow: a CUDA
implementation reads ``document_kind_ids`` and interprets each document's
parameter byte span and artifact descriptor in-device.  The operation owns no
output allocation, so its caller can use stable high-water workspace pointers
during CUDA graph capture.
"""

from typing import NamedTuple

import torch


class PackedAnalyticSourceProgram(NamedTuple):
    """All document and source-kind operands for one mixed field program.

    ``kind_artifact_descriptors[kind]`` contains source-defined offsets and
    shapes into the two immutable artifact slabs. ``document_artifact_ids``
    selects a source-owned member such as a Dragon sheet or font face. No
    Python object, callable, provenance-only field, or modality dictionary
    crosses this executable boundary.
    """

    document_kind_ids: torch.Tensor
    document_artifact_ids: torch.Tensor
    document_float_values: torch.Tensor
    document_float_offsets: torch.Tensor
    document_integer_values: torch.Tensor
    document_integer_offsets: torch.Tensor
    artifact_float_values: torch.Tensor
    artifact_integer_values: torch.Tensor
    kind_artifact_descriptors: torch.Tensor
    document_producer_ids: torch.Tensor
    producer_document_ids: torch.Tensor
    producer_document_counts: torch.Tensor


__all__ = ["PackedAnalyticSourceProgram"]
