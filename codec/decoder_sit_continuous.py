"""Stable composition-only name for the continuous spectral decoder."""

from src.dnn.modules import ContinuousSITDecoder


class DecoderSITContinuous(ContinuousSITDecoder):
    """Scale-major Morton-causal continuous decoder."""


Decoder = DecoderSITContinuous
