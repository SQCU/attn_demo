"""Codec IV synthesis name for the approved exact inverse composition."""

from src.dnn.modules import ReversibleVectorSynthesis


class DecoderIV(ReversibleVectorSynthesis):
    """Codec IV's composition-only decoder."""


Decoder = DecoderIV
