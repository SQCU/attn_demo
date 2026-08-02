"""Stable composition-only name for the continuous spectral encoder."""

from src.dnn.modules import ContinuousSITEncoder


class EncoderSITContinuous(ContinuousSITEncoder):
    """Scale-major Morton-causal continuous encoder."""


Encoder = EncoderSITContinuous
