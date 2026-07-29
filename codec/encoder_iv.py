"""Codec IV analysis name for the approved reversible vector composition.

All learned algebra, packing, validation, and rate-prefix behavior lives in
``src.dnn.modules``.  This file exists only to give the fourth codec
generation a stable checkpoint/import name.
"""

from src.dnn.modules import ReversibleVectorAnalysis


class EncoderIV(ReversibleVectorAnalysis):
    """Codec IV's composition-only encoder."""


Encoder = EncoderIV
