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
class MPSAEPrefixUnembeddingConfig:
    """Rank and affine policy for the causal coefficient output head."""

    rank: int
    bias: bool


@dataclass(frozen=True, slots=True)
class MPSAEConfig:
    """Complete capacity and causal encoder exploration description.

    The supplied Transformer configurations own attention and FFN capacity.
    MPSAE configurations use causal packed execution, RMS-normalized code
    latents, and the Transformer hidden state before any standalone language
    model output head.  Accordingly the supplied backbones select RMSNorm and
    ``use_output_proj=False``. ``encoder_context_fraction`` selects a
    per-document fraction of the available leading Morton coefficient blocks
    and ``encoder_context_maximum_blocks`` bounds that count. The same ragged
    prefix is both encoder input and reconstruction target. The original field
    layout remains in the public frame so a terminal exporter can synthesize
    the omitted suffix as exact zero.
    """

    coefficient_dim: int
    encoder_context_maximum_blocks: int
    encoder_context_fraction: float
    frame: MPSAEFrameConfig
    coefficient_address: MortonFourierConfig
    token_address: MortonFourierConfig
    encoder_backbone: TransformerConfig
    decoder_backbone: TransformerConfig
    finite_scalar: MPSAEFiniteScalarConfig
    prefix_unembedding: MPSAEPrefixUnembeddingConfig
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
    "MPSAEPrefixUnembeddingConfig",
    "MPSAESupportHeadConfig",
    "MortonFourierConfig",
]
