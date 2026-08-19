"""Codec-neutral tensor program between serial video syntax and sparse Haar.

The codec parser owns entropy coding, prediction syntax, reference identities,
and residual transform coefficients.  It does not choose coefficient support.
The sparse source scheduler supplies queried Haar work rows; the moment
evaluator consumes this program and publishes the same four-child relation as
procedural and raster sources.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

from .sparse_haar_moment_relation import HaarCoefficientMomentRelation


class EncodedVideoPacketRelation(NamedTuple):
    bytes: torch.Tensor
    packet_offsets: torch.Tensor
    packet_media_ids: torch.Tensor
    packet_frame_ids: torch.Tensor
    packet_timecodes: torch.Tensor
    packet_flags: torch.Tensor
    logical_packet_count: torch.Tensor


class VideoCoefficientBlockProgram(NamedTuple):
    frame_offsets: torch.Tensor
    frame_presentation_ids: torch.Tensor
    frame_reference_offsets: torch.Tensor
    reference_frame_ids: torch.Tensor
    block_frame_ids: torch.Tensor
    block_xy: torch.Tensor
    block_log2_sizes: torch.Tensor
    block_plane_ids: torch.Tensor
    prediction_kinds: torch.Tensor
    prediction_modes: torch.Tensor
    prediction_reference_offsets: torch.Tensor
    prediction_reference_ids: torch.Tensor
    prediction_motion_vectors: torch.Tensor
    transform_offsets: torch.Tensor
    transform_kinds: torch.Tensor
    transform_scan_ids: torch.Tensor
    transform_quantization: torch.Tensor
    transform_coefficients: torch.Tensor
    logical_frame_count: torch.Tensor
    logical_block_count: torch.Tensor
    logical_reference_count: torch.Tensor
    logical_transform_coefficient_count: torch.Tensor


class VideoCoefficientMomentOperands(NamedTuple):
    program: VideoCoefficientBlockProgram
    image_sizes: torch.Tensor
    work_group_ids: torch.Tensor
    work_local_units: torch.Tensor
    work_group_offsets: torch.Tensor
    active_document_count: torch.Tensor
    active_scale_count: torch.Tensor


class VideoCoefficientMomentOutput(NamedTuple):
    relation: HaarCoefficientMomentRelation
    decoded_reference_state: torch.Tensor


__all__ = [
    "EncodedVideoPacketRelation",
    "VideoCoefficientBlockProgram",
    "VideoCoefficientMomentOperands",
    "VideoCoefficientMomentOutput",
]
