"""Stable codec name for the causal sparse-write MPSAE decoder."""

from src.dnn.modules import MPSAEDecoder


class DecoderMPSAE(MPSAEDecoder):
    """Composition-only MPSAE decoder name."""


Decoder = DecoderMPSAE
