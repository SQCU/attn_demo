import torch

from .code_ii import Codebook
from .decoder_iii import Decoder
from .encoder_ii import Encoder


class Codec(torch.nn.Module):
    """the transport, and nothing else:

        field -> vectors      fixed analysis (serializer.useful_serializer: global
                              CDF 9/7, level-Morton walk) -- not here
        vectors -> tokens     Encoder (causal trunk, prefix-checkpoint readouts)
        tokens <-> ids        Codebook (SimVQ adjoint pair, residual stages)
        tokens -> vectors'    Decoder (embedding, causal self-attention depth,
                              unembedding -- a whole-field estimate per prefix)
        vectors' -> field'    fixed synthesis -- not here

    loss = ||vectors - vectors'||^2 + the codebook term. The decoder consumes the
    STRAIGHT-THROUGH tokens, which is what carries the reconstruction gradient into the
    encoder; feeding it synthesis(ids) severs that path entirely -- the defect every
    prior run of this codec trained under. The GPT over ids is the separate rate model."""

    def __init__(self, spec, k):
        super().__init__()
        self.spec = spec
        self.encoder = Encoder(spec, k)
        self.book = Codebook(spec)
        self.decoder = Decoder(spec)
