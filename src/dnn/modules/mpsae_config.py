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
class MPSAEFiniteScalarConfig:
    """One Cartesian FSQ row named by one public categorical token."""

    factors: int
    levels: int
    initial_scale: float


@dataclass(frozen=True, slots=True)
class MPSAEOutputAttentionConfig:
    """Destination-query attention and learned output-support policy."""

    num_heads: int
    head_dim: int
    gate_temperature: float
    bias: bool


@dataclass(frozen=True, slots=True)
class MPSAEFrameConfig:
    """Exact public frame domain and coefficient-layout constants."""

    maximum_width: int
    maximum_height: int
    channels: int
    levels: int
    cells_per_brick: int


@dataclass(frozen=True, slots=True)
class MPSAESupportHeadConfig:
    """Monotone epsilon-survival auxiliary-head capacity."""

    hidden_dim: int
    epsilon_values: tuple[float, ...]
    minimum_precision: float
    bias: bool


@dataclass(frozen=True, slots=True)
class MPSAEConfig:
    """Complete capacity and causal encoder exploration description.

    The supplied Transformer configurations own attention and FFN capacity.
    MPSAE configurations use causal packed execution, RMS-normalized code
    latents, and the Transformer hidden state before any standalone language
    model output head.  Accordingly the supplied backbones select RMSNorm and
    ``use_output_proj=False``. ``encoder_context_maximum_blocks`` is the
    maximum number of leading Morton coefficient blocks in both the encoder
    input and reconstruction target. The original field layout remains in the
    public frame so a terminal exporter can synthesize the omitted suffix as
    exact zero.
    """

    coefficient_dim: int
    encoder_context_maximum_blocks: int
    frame: MPSAEFrameConfig
    coefficient_address: MortonFourierConfig
    token_address: MortonFourierConfig
    encoder_backbone: TransformerConfig
    decoder_backbone: TransformerConfig
    finite_scalar: MPSAEFiniteScalarConfig
    output_attention: MPSAEOutputAttentionConfig
    support_head: MPSAESupportHeadConfig | None
    projection_bias: bool
    vq_normalization_eps: float

    @property
    def code_dim(self) -> int:
        """The tied square FSQ frame fixes latent width to factor count."""

        return self.finite_scalar.factors


__all__ = [
    "MPSAEConfig",
    "MPSAEFiniteScalarConfig",
    "MPSAEFrameConfig",
    "MPSAEOutputAttentionConfig",
    "MPSAESupportHeadConfig",
    "MortonFourierConfig",
]
