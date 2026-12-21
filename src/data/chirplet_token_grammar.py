"""Read the immutable September 2,050-ID experiment and its lookup projection.

Its archived documents already have an atom order. Current publications
use the common file grammar on the original CHP1 parameter table.
"""
from __future__ import annotations

import struct
from typing import NamedTuple

import numpy as np

from .parametric_chirplet_codec import CHIRPLET_HEADER, chirplet_field_widths

CHIRPLET_TOKEN_VOCABULARY_SIZE = 2050
CHIRPLET_TOKEN_BOS = 2048
CHIRPLET_TOKEN_EOS = 2049
_PRESENTATION = struct.Struct("<4sBB")


class ChirpletTokenDescription(NamedTuple):
    payload: bytes
    temporal_rank: int
    presentation_law: int


def chirplet_scalar_kinds(rank, channels):
    counts = chirplet_field_widths(rank,channels)
    return np.repeat(np.arange(1, 8, dtype=np.uint16), counts)


def chirplet_tokens_description(tokens) -> ChirpletTokenDescription:
    tokens = np.asarray(tokens, dtype=np.uint16)
    prefix = tokens[1:1 + _PRESENTATION.size].astype(np.uint8).tobytes()
    _, temporal_rank, presentation_law = _PRESENTATION.unpack(prefix)
    start = 1 + _PRESENTATION.size
    _, rank, channels, _, _, count, _, _ = CHIRPLET_HEADER.unpack(
        tokens[start:start + CHIRPLET_HEADER.size].astype(np.uint8).tobytes())
    kinds = chirplet_scalar_kinds(rank, channels)
    offset = CHIRPLET_HEADER.size + 4 * rank + 8 * len(kinds)
    header = tokens[start:start + offset].astype(np.uint8).tobytes()
    digits = (tokens[start + offset:start + offset + count * len(kinds)].reshape(count, -1)
              - 256 * kinds[None]).astype(np.uint8).tobytes()
    return ChirpletTokenDescription(header + digits, temporal_rank, presentation_law)


def chirplet_address_projection(discard_bits):
    """An onto finite map: exact metadata/sentinels, 2**r-sized digit fibres.

    GPT targets and input embeddings continue to use the full 2050-ID grammar.
    This array is consumed ONLY by the Engram suffix-address path.
    """
    q = np.arange(256, dtype=np.int64)
    levels = 256 >> discard_bits
    parameters = np.concatenate([256 + kind * levels + (q >> discard_bits)
                                 for kind in range(7)])
    return np.concatenate((q, parameters, np.array([256 + 7 * levels, 257 + 7 * levels])))
