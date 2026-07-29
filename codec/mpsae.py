"""Stable end-to-end name for the Morton prefix streaming autoencoder."""

from src.dnn.modules import MPSAECodec


class MortonPrefixStreamingAutoencoder(MPSAECodec):
    """Composition-only MPSAE codec name."""


Codec = MortonPrefixStreamingAutoencoder
