"""Stable codec name for the Morton prefix streaming encoder."""

from src.dnn.modules import MPSAEEncoder


class EncoderMPSAE(MPSAEEncoder):
    """Composition-only MPSAE encoder name."""


Encoder = EncoderMPSAE
