"""Literal H-rank coefficient rows shared by every selected task basis."""

from __future__ import annotations

from typing import NamedTuple

import torch


class PackedBasisRows(NamedTuple):
    """One ragged coefficient relation at the neural model boundary.

    Every row is exactly ``hidden_dim`` wide.  ``valid_counts`` names its
    meaningful scalar prefix; the remaining columns are storage zeros, not a
    learned type, channel table, orientation pack, or task axis.  Addresses
    remain explicit and are never inferred by the model from values or width.
    """

    values: torch.Tensor
    addresses: torch.Tensor
    valid_counts: torch.Tensor
    document_ids: torch.Tensor
    document_offsets: torch.Tensor


class PackedBasisProgramRows(NamedTuple):
    """Opaque source-selected program rows preceding coefficient rows."""

    values: torch.Tensor
    document_row_offsets: torch.Tensor


__all__ = ["PackedBasisProgramRows", "PackedBasisRows"]
