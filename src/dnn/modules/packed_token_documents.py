"""One packed document relation for every discrete token stream."""

from typing import NamedTuple

import torch


class PackedTokenDocuments(NamedTuple):
    token_ids: torch.Tensor
    document_offsets: torch.Tensor


__all__ = ["PackedTokenDocuments"]
