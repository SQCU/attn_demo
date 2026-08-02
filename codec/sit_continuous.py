"""Stable composition-only name for the continuous spectral tokenizer."""

from src.dnn.modules import ContinuousSpectralImageTokenizer


class SITContinuous(ContinuousSpectralImageTokenizer):
    """Continuous Spectral Image Tokenizer without a quantizer."""


Codec = SITContinuous
