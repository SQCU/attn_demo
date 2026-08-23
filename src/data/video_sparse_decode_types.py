"""Tensor-only continuations shared by sparse video decode leaves."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .video_sample_reconstruction import AvcMacroblockSampleRelation


class AvcSparseSampleProgram(NamedTuple):
    """Resident keyed samples produced once and joined by later publications."""

    samples: AvcMacroblockSampleRelation
    unique_macroblock_keys: torch.Tensor
    identity_hash_keys: torch.Tensor
    identity_hash_rows: torch.Tensor


__all__ = ["AvcSparseSampleProgram"]

