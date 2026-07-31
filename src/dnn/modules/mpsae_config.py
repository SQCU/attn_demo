"""Configuration records for the Morton prefix streaming autoencoder."""

from dataclasses import dataclass

from de_fault_transformer.config import TransformerConfig


@dataclass(frozen=True, slots=True)
class MortonFourierConfig:
    """Width and frequency law for one packed sequence-address subspace."""

    dimension: int
    layout_dimensions: int
    radix: float


@dataclass(frozen=True, slots=True)
class MPSAEVocabularyConfig:
    """One categorical, factorized sparse vocabulary."""

    max_components: int
    amplitudes: tuple[float, ...]
    maximum_amplitude: float
    temperature: float
    router_strength: float
    eps: float


@dataclass(frozen=True, slots=True)
class MPSAERoutingConfig:
    """Learned token-to-coefficient sparse-write capacity."""

    index_heads: int
    index_head_dim: int
    route_capacity: int
    maximum_relaxed_support: int
    write_hidden_dim: int
    selection_mode: str
    top_p: float
    temperature: float
    bias: bool
    tile_launch_policy: str
    tile_program_capacity: int | None
    streamed_write_edge_chunk_size: int | None


@dataclass(frozen=True, slots=True)
class MPSAEFrameConfig:
    """Exact public frame domain and coefficient-layout constants."""

    maximum_width: int
    maximum_height: int
    channels: int
    levels: int
    cells_per_brick: int


@dataclass(frozen=True, slots=True)
class MPSAEConfig:
    """Complete capacity and causal encoder exploration description.

    The supplied Transformer configurations own attention and FFN capacity.
    MPSAE configurations use causal packed execution, RMS-normalized code
    latents, and the Transformer hidden state before any standalone language
    model output head.  Accordingly the supplied backbones select RMSNorm and
    ``use_output_proj=False``. ``encoder_context_maximum_blocks`` is the
    maximum number of leading Morton coefficient blocks explored per document,
    independent of the complete coefficient geometry declared to the decoder.
    """

    coefficient_dim: int
    code_dim: int
    encoder_context_maximum_blocks: int
    decoder_output_maximum_blocks: int
    frame: MPSAEFrameConfig
    coefficient_address: MortonFourierConfig
    token_address: MortonFourierConfig
    encoder_backbone: TransformerConfig
    decoder_backbone: TransformerConfig
    vocabulary: MPSAEVocabularyConfig
    routing: MPSAERoutingConfig
    projection_bias: bool
    vq_normalization_eps: float


__all__ = [
    "MPSAEConfig",
    "MPSAEFrameConfig",
    "MPSAERoutingConfig",
    "MPSAEVocabularyConfig",
    "MortonFourierConfig",
]
