"""Stable composition-only name for the continuous spectral tokenizer."""

from src.dnn.modules import ReferenceContinuousSpectralImageTokenizer


class SITContinuous(ReferenceContinuousSpectralImageTokenizer):
    """Continuous Spectral Image Tokenizer without a quantizer."""


Codec = SITContinuous
