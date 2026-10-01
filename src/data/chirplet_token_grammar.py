"""Lossless typed scalar grammar for the 8-bit parametric chirplet description.

This is an experimental causal-code grammar, independent of the production
eight-coefficient-location SiT patch serializer. Each returned integer occupies
one causal-model position; an atom occupies F=3R+R²+2C such positions.
"""
from __future__ import annotations

import struct
from typing import NamedTuple

import numpy as np

CHIRPLET_TOKEN_VOCABULARY_SIZE = 2050
CHIRPLET_TOKEN_BOS = 2048
CHIRPLET_TOKEN_EOS = 2049
_PRESENTATION = struct.Struct("<4sBB")
_DESCRIPTION = struct.Struct("<4sBBBBIff")


class ChirpletTokenDescription(NamedTuple):
    payload: bytes
    temporal_rank: int
    presentation_law: int


def chirplet_scalar_kinds(rank, channels):
    counts = (rank, rank, rank * (rank - 1) // 2, rank,
              rank * (rank + 1) // 2, channels, channels)
    return np.repeat(np.arange(1, 8, dtype=np.uint16), counts)


def chirplet_description_tokens(payload, *, temporal_rank, presentation_law):
    """Header bytes remain exact; seven shared field kinds namespace FSQ digits.

    presentation_law=0 is direct evaluation on the declared R-axis support;
    =1 is the normalized auxiliary-time integral at displayed_time (T=0).
    """
    _, rank, channels, bits, residual_bits, count, _, _ = _DESCRIPTION.unpack_from(payload)
    if bits != 8 or residual_bits:
        raise ValueError("chirplet_typed_fsq8_v1 has exactly one 8-bit digit per scalar")
    kinds = chirplet_scalar_kinds(rank, channels)
    offset = _DESCRIPTION.size + 4 * rank + 8 * len(kinds)
    digits = np.frombuffer(payload, dtype=np.uint8, count=count * len(kinds), offset=offset)
    typed = digits.astype(np.uint16).reshape(count, -1) + 256 * kinds[None]
    header = _PRESENTATION.pack(b"CHG1", temporal_rank, presentation_law) + payload[:offset]
    return np.concatenate((np.array([CHIRPLET_TOKEN_BOS], dtype=np.uint16),
                           np.frombuffer(header, dtype=np.uint8).astype(np.uint16),
                           typed.reshape(-1), np.array([CHIRPLET_TOKEN_EOS], dtype=np.uint16)))


def chirplet_tokens_description(tokens) -> ChirpletTokenDescription:
    tokens = np.asarray(tokens, dtype=np.uint16)
    prefix = tokens[1:1 + _PRESENTATION.size].astype(np.uint8).tobytes()
    _, temporal_rank, presentation_law = _PRESENTATION.unpack(prefix)
    start = 1 + _PRESENTATION.size
    _, rank, channels, _, _, count, _, _ = _DESCRIPTION.unpack(
        tokens[start:start + _DESCRIPTION.size].astype(np.uint8).tobytes())
    kinds = chirplet_scalar_kinds(rank, channels)
    offset = _DESCRIPTION.size + 4 * rank + 8 * len(kinds)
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
