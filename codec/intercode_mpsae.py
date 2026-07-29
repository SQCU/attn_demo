"""Stable codec name for the one-token MPSAE vocabulary boundary."""

from src.dnn.modules import MPSAEIntercode


class IntercodeMPSAE(MPSAEIntercode):
    """Composition-only MPSAE intercode name."""


Intercode = IntercodeMPSAE
