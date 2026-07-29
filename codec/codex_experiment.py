from typing import NamedTuple

import torch

import serializer
from src.dnn.modules import (
    HouseholderTilePlan,
    IntercodeVAux,
    IntercodeVContext,
    LearnedRoutedSparseAttention,
    LearnedSparseExpertFFN,
    ReversibleCouplingStack,
    RoutedSparseSequenceUpdate,
    StreamingHouseholder,
)

from .decoder_codex_i import Decoder as DecoderI
from .decoder_codex_i_scan import Decoder as DecoderIScan
from .decoder_codex_ii import Decoder as DecoderII
from .decoder_codex_ii_householder import Decoder as DecoderIIHouseholder
from .decoder_codex_ii_morton import Decoder as DecoderIIMorton
from .decoder_codex_iii import Decoder as DecoderIII
from .decoder_iv import DecoderIV
from .encoder_codex_i import Encoder as EncoderI
from .encoder_codex_i_scan import Encoder as EncoderIScan
from .encoder_codex_ii import (
    FactorizedTokenQuantizer,
    Encoder as EncoderII,
    SparseEncoding,
    token_quantizer_from_spec,
)
from .encoder_codex_ii_householder import Encoder as EncoderIIHouseholder
from .encoder_codex_ii_morton import Encoder as EncoderIIMorton
from .encoder_codex_iii import (
    Encoder as EncoderIII,
    validate_morton_ordinals,
)
from .encoder_iv import EncoderIV
from .intercode_iv import IntercodeIV, IntercodeIVContext
from .intercode_v import IntercodeV
from .vocab_codex_iii import CodexIIITokenizer, CodexIIIVocabulary


class CodecResult(NamedTuple):
    encoding: SparseEncoding
    reconstruction: torch.Tensor


class CodexIIIEncoding(NamedTuple):
    ids: torch.Tensor
    quantized: torch.Tensor
    passthrough: torch.Tensor
    residual: torch.Tensor
    codebook_residual: torch.Tensor
    # This is the physical Morton-ordered coefficient stream.  Code vectors
    # live in their own field below and are never renamed "coefficients".
    coefficients: torch.Tensor
    total_groups: int
    analysis_vectors: torch.Tensor
    code_vectors: torch.Tensor
    active_components: torch.Tensor
    # Private slices of the one categorical row.  They never add a public
    # token/stage axis to ``ids``.
    quantized_slices: torch.Tensor
    passthrough_slices: torch.Tensor
    # One same-graph QR/scaling context shared by encode, decode, and optional
    # sparse-pursuit loss.  It is runtime state, never serialized side data.
    intercode_context: IntercodeIVContext


class CodexIVEncoding(NamedTuple):
    """One scalar token per selected reversible field vector."""

    ids: torch.Tensor
    quantized: torch.Tensor
    passthrough: torch.Tensor
    quantized_slices: torch.Tensor
    passthrough_slices: torch.Tensor
    commitment_residual: torch.Tensor
    codebook_residual: torch.Tensor
    coefficients: torch.Tensor
    total_groups: int
    analysis_vectors: torch.Tensor
    code_vectors: torch.Tensor
    support_count: torch.Tensor
    active_mask: torch.Tensor
    intercode_context: IntercodeVContext
    intercode_aux: IntercodeVAux

    @property
    def residual(self) -> torch.Tensor:
        return self.commitment_residual

    @property
    def active_components(self) -> torch.Tensor:
        return self.support_count


def raw_bricks(images: torch.Tensor, cells: int) -> torch.Tensor:
    """Morton serialization without a fixed image transform."""
    channels, height, width = (int(size) for size in images.shape[-3:])
    lead = images.shape[:-3]
    order, _ = serializer.plane_walk(height, width, images.device)
    sequence = images.reshape(*lead, channels, height * width)[..., order]
    bricks = -(-(height * width) // cells)
    pad = bricks * cells - height * width
    if pad:
        sequence = torch.cat(
            (sequence, sequence.new_zeros(*lead, channels, pad)),
            dim=-1,
        )
    return sequence.reshape(
        *lead,
        channels,
        bricks,
        cells,
    ).movedim(-2, -3).reshape(*lead, bricks, channels * cells)


def raw_image(
    bricks: torch.Tensor,
    shape: tuple[int, int, int],
) -> torch.Tensor:
    """Exact inverse of raw_bricks up to floating-point copies."""
    channels, height, width = shape
    lead = bricks.shape[:-2]
    count = int(bricks.shape[-2])
    cells = int(bricks.shape[-1]) // channels
    _, inverse = serializer.plane_walk(height, width, bricks.device)
    sequence = bricks.reshape(
        *lead,
        count,
        channels,
        cells,
    ).movedim(-3, -2).reshape(*lead, channels, count * cells)
    return sequence[..., inverse].reshape(*lead, channels, height, width)


def calibrated_amplitudes(
    coefficients: torch.Tensor,
    *,
    entries: int,
    dimension: int,
) -> torch.Tensor:
    """Symmetric empirical scalar quantiles for the axis-amplitude vocabulary."""
    if entries % dimension:
        raise ValueError("vocabulary entries must factor into axes and amplitudes")
    levels = entries // dimension
    if levels % 2:
        raise ValueError("symmetric calibration requires an even amplitude count")

    positive_count = levels // 2
    magnitudes = coefficients.detach().abs().reshape(-1)
    magnitudes = magnitudes[magnitudes > 0]
    if not magnitudes.numel():
        raise ValueError("amplitude calibration received only zero coefficients")

    ranks = torch.arange(
        1,
        positive_count + 1,
        dtype=magnitudes.dtype,
        device=magnitudes.device,
    ) / (positive_count + 1)
    positive = torch.quantile(magnitudes.float(), ranks.float()).to(magnitudes.dtype)
    if torch.unique(positive).numel() != positive.numel():
        raise ValueError("calibration quantiles produced duplicate amplitude levels")
    return torch.cat((-positive.flip(0), positive))


def _to_groups(
    coefficients: torch.Tensor,
    group: int,
) -> tuple[torch.Tensor, int]:
    batch, sequence, feature = coefficients.shape
    if feature % group:
        raise ValueError("code dimension must divide coefficient width")
    groups_per_brick = feature // group
    groups = coefficients.reshape(
        batch,
        sequence,
        groups_per_brick,
        group,
    ).reshape(batch, sequence * groups_per_brick, group)
    return groups, groups_per_brick


def _prefix_encoding(
    coefficients: torch.Tensor,
    quantizer: FactorizedTokenQuantizer,
    *,
    budget: int,
) -> SparseEncoding:
    groups, _ = _to_groups(coefficients, quantizer.dimension)
    total_groups = groups.shape[1]
    if budget <= 0 or budget > total_groups:
        raise ValueError(f"budget must be between 1 and {total_groups}")
    tokenization = quantizer(groups[:, :budget])
    return SparseEncoding(
        ids=tokenization.ids,
        quantized=tokenization.quantized,
        passthrough=tokenization.passthrough,
        residual=tokenization.commitment_residual,
        codebook_residual=tokenization.codebook_residual,
        coefficients=coefficients,
        total_groups=total_groups,
        quantized_slices=tokenization.quantized_slices,
        passthrough_slices=tokenization.passthrough_slices,
    )


def _pad_groups(
    coded_groups: torch.Tensor,
    *,
    sequence: int,
    feature: int,
) -> torch.Tensor:
    group = coded_groups.shape[-1]
    if feature % group:
        raise ValueError("coded group width must divide coefficient width")
    groups_per_brick = feature // group
    total_groups = sequence * groups_per_brick
    if coded_groups.shape[1] > total_groups:
        raise ValueError("coded prefix exceeds the coefficient field")
    tail = coded_groups.new_zeros(
        coded_groups.shape[0],
        total_groups - coded_groups.shape[1],
        group,
    )
    return torch.cat((coded_groups, tail), dim=1).reshape(
        coded_groups.shape[0],
        sequence,
        feature,
    )


class CodexICodec(torch.nn.Module):
    """Rate-matched wrapper around the exact causal innovation pair."""

    def __init__(self, spec, k: int, amplitudes: torch.Tensor):
        super().__init__()
        self.analysis = EncoderI(spec, k)
        self.synthesis = DecoderI(self.analysis)
        self.quantizer = token_quantizer_from_spec(
            spec,
            amplitudes,
            trainable_amplitudes=True,
        )
        self.feature = spec.width.brick

    def encode(
        self,
        bricks: torch.Tensor,
        ordinals: torch.Tensor,
        *,
        budget: int,
    ) -> SparseEncoding:
        return _prefix_encoding(
            self.analysis(bricks, ordinals),
            self.quantizer,
            budget=budget,
        )

    def decode_groups(
        self,
        groups: torch.Tensor,
        ordinals: torch.Tensor,
    ) -> torch.Tensor:
        innovations = _pad_groups(
            groups,
            sequence=ordinals.numel(),
            feature=self.feature,
        )
        return self.synthesis(innovations, ordinals)

    def decode_ids(
        self,
        ids: torch.Tensor,
        ordinals: torch.Tensor,
    ) -> torch.Tensor:
        return self.decode_groups(self.quantizer.synthesis(ids), ordinals)

    def forward(
        self,
        bricks: torch.Tensor,
        ordinals: torch.Tensor,
        *,
        budget: int,
    ) -> CodecResult:
        encoding = self.encode(bricks, ordinals, budget=budget)
        return CodecResult(
            encoding=encoding,
            reconstruction=self.decode_groups(encoding.passthrough, ordinals),
        )


class CodexIScanCodec(torch.nn.Module):
    """Rate-matched wrapper around logarithmic-depth affine-scan lifting."""

    def __init__(self, spec, k: int, amplitudes: torch.Tensor):
        super().__init__()
        self.analysis = EncoderIScan(spec, k)
        self.synthesis = DecoderIScan(self.analysis)
        self.quantizer = token_quantizer_from_spec(
            spec,
            amplitudes,
            trainable_amplitudes=True,
        )
        self.feature = spec.width.brick

    def encode(
        self,
        bricks: torch.Tensor,
        ordinals: torch.Tensor,
        *,
        budget: int,
    ) -> SparseEncoding:
        return _prefix_encoding(
            self.analysis(bricks, ordinals),
            self.quantizer,
            budget=budget,
        )

    def decode_groups(
        self,
        groups: torch.Tensor,
        ordinals: torch.Tensor,
    ) -> torch.Tensor:
        innovations = _pad_groups(
            groups,
            sequence=ordinals.numel(),
            feature=self.feature,
        )
        return self.synthesis(innovations, ordinals)

    def decode_ids(
        self,
        ids: torch.Tensor,
        ordinals: torch.Tensor,
    ) -> torch.Tensor:
        return self.decode_groups(self.quantizer.synthesis(ids), ordinals)

    def forward(
        self,
        bricks: torch.Tensor,
        ordinals: torch.Tensor,
        *,
        budget: int,
    ) -> CodecResult:
        encoding = self.encode(bricks, ordinals, budget=budget)
        return CodecResult(
            encoding=encoding,
            reconstruction=self.decode_groups(encoding.passthrough, ordinals),
        )


class CodexIICodec(torch.nn.Module):
    """Rate-matched wrapper around global reversible lifting."""

    def __init__(self, spec, k: int, amplitudes: torch.Tensor):
        super().__init__()
        self.analysis = EncoderII(
            spec,
            k,
            amplitudes,
            trainable_amplitudes=True,
            causal_updates=False,
        )
        self.synthesis = DecoderII(self.analysis)

    @property
    def quantizer(self) -> FactorizedTokenQuantizer:
        return self.analysis.quantizer

    def encode(
        self,
        bricks: torch.Tensor,
        ordinals: torch.Tensor,
        *,
        budget: int,
    ) -> SparseEncoding:
        return self.analysis(bricks, ordinals, budget=budget)

    def decode_groups(
        self,
        groups: torch.Tensor,
        ordinals: torch.Tensor,
    ) -> torch.Tensor:
        return self.synthesis.from_groups(groups, ordinals)

    def decode_ids(
        self,
        ids: torch.Tensor,
        ordinals: torch.Tensor,
    ) -> torch.Tensor:
        return self.synthesis(ids, ordinals)

    def forward(
        self,
        bricks: torch.Tensor,
        ordinals: torch.Tensor,
        *,
        budget: int,
    ) -> CodecResult:
        encoding = self.encode(bricks, ordinals, budget=budget)
        return CodecResult(
            encoding=encoding,
            reconstruction=self.decode_groups(encoding.passthrough, ordinals),
        )


class CodexIIHouseholderCodec(torch.nn.Module):
    """Rate-matched Codex II control with a data-initialized orthogonal basis."""

    def __init__(
        self,
        spec,
        k: int,
        amplitudes: torch.Tensor,
        *,
        basis_vectors: torch.Tensor | None = None,
        basis_scales: torch.Tensor | None = None,
    ):
        super().__init__()
        del k
        self.analysis = EncoderIIHouseholder(
            spec,
            amplitudes,
            basis_vectors=basis_vectors,
            basis_scales=basis_scales,
            trainable_amplitudes=True,
        )
        self.synthesis = DecoderIIHouseholder(self.analysis)

    @property
    def quantizer(self) -> FactorizedTokenQuantizer:
        return self.analysis.quantizer

    def encode(
        self,
        bricks: torch.Tensor,
        ordinals: torch.Tensor,
        *,
        budget: int,
    ) -> SparseEncoding:
        return self.analysis(bricks, ordinals, budget=budget)

    def decode_groups(
        self,
        groups: torch.Tensor,
        ordinals: torch.Tensor,
    ) -> torch.Tensor:
        return self.synthesis.from_groups(groups, ordinals)

    def decode_ids(
        self,
        ids: torch.Tensor,
        ordinals: torch.Tensor,
    ) -> torch.Tensor:
        return self.synthesis(ids, ordinals)

    def forward(
        self,
        bricks: torch.Tensor,
        ordinals: torch.Tensor,
        *,
        budget: int,
    ) -> CodecResult:
        encoding = self.encode(bricks, ordinals, budget=budget)
        return CodecResult(
            encoding=encoding,
            reconstruction=self.decode_groups(
                encoding.passthrough,
                ordinals,
            ),
        )


class CodexIIMortonCodec(torch.nn.Module):
    """Learned ordered global basis with tied Morton-addressed synthesis."""

    def __init__(self, spec, k: int, amplitudes: torch.Tensor):
        super().__init__()
        del k
        self.analysis = EncoderIIMorton(
            spec,
            amplitudes,
            trainable_amplitudes=True,
        )
        self.synthesis = DecoderIIMorton(self.analysis, spec)

    @property
    def quantizer(self) -> FactorizedTokenQuantizer:
        return self.analysis.quantizer

    def encode(
        self,
        bricks: torch.Tensor,
        ordinals: torch.Tensor,
        *,
        budget: int,
    ) -> SparseEncoding:
        return self.analysis(bricks, ordinals, budget=budget)

    def decode_groups(
        self,
        groups: torch.Tensor,
        ordinals: torch.Tensor,
    ) -> torch.Tensor:
        if groups.ndim == 4:
            return self.synthesis.from_slices(groups, ordinals)
        return self.synthesis.from_groups(groups, ordinals)

    def decode_prefixes(
        self,
        groups: torch.Tensor,
        ordinals: torch.Tensor,
        budgets: tuple[int, ...],
    ) -> torch.Tensor:
        if groups.ndim == 4:
            return self.synthesis.prefixes_from_slices(
                groups,
                ordinals,
                budgets,
            )
        return self.synthesis.prefixes_from_groups(groups, ordinals, budgets)

    def decode_ids(
        self,
        ids: torch.Tensor,
        ordinals: torch.Tensor,
    ) -> torch.Tensor:
        return self.synthesis(ids, ordinals)

    def geometry_losses(self) -> dict[str, torch.Tensor]:
        return self.analysis.geometry_losses()

    def learning_losses(
        self,
        bricks: torch.Tensor,
        ordinals: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        losses = self.analysis.learning_losses(bricks, ordinals)
        losses.update(self.synthesis.learning_losses())
        return losses

    def active_parameter_flops(self, sequence: int | None = None) -> int:
        count = self.analysis.tokens if sequence is None else int(sequence)
        return self.synthesis.active_parameter_flops(count)

    def training_active_parameter_flops(
        self,
        prefixes: int,
        sequence: int | None = None,
    ) -> int:
        count = self.analysis.tokens if sequence is None else int(sequence)
        return self.synthesis.training_active_parameter_flops(
            count,
            prefixes,
        )

    def forward(
        self,
        bricks: torch.Tensor,
        ordinals: torch.Tensor,
        *,
        budget: int,
    ) -> CodecResult:
        encoding = self.encode(bricks, ordinals, budget=budget)
        return CodecResult(
            encoding=encoding,
            reconstruction=self.decode_groups(
                (
                    encoding.passthrough_slices
                    if encoding.passthrough_slices is not None
                    else encoding.passthrough
                ),
                ordinals,
            ),
        )


class CodexIIICodec(torch.nn.Module):
    """Morton coefficients -> scalar VQ codes -> Morton coefficients'.

    The wrapper only packs same-layout documents for the detached causal
    encoder and decoder modules.  Morton ordering is asserted at both physical
    coefficient interfaces.  Nothing here assigns coarse/fine semantics to the
    code positions or IDs.
    """

    def __init__(self, spec, k: int, amplitudes: torch.Tensor):
        super().__init__()
        self.spec = spec
        self.tokens = int(spec.codebook.tokens)
        self.feature = int(spec.width.brick)
        self.analysis = EncoderIII(spec, k)
        self.intercode = IntercodeIV(
            int(spec.codebook.dim),
            maximum_tokens=int(spec.codebook.tokens),
            components=int(spec.codebook.max_components),
            radius_knee=float(
                getattr(spec.experiment, "intercode_radius_knee", 1.0)
            ),
            companding_scale=float(
                getattr(
                    spec.experiment,
                    "intercode_companding_scale",
                    0.1,
                )
            ),
            output_radius=float(
                getattr(spec.experiment, "intercode_output_radius", 1.0)
            ),
            maximum_decoded_radius=float(
                getattr(
                    spec.experiment,
                    "intercode_maximum_decoded_radius",
                    8.0,
                )
            ),
            eps=float(spec.norm.eps),
        )
        vocabulary = CodexIIIVocabulary(
            dimension=int(spec.codebook.dim),
            max_components=int(spec.codebook.max_components),
            amplitudes=amplitudes,
            trainable_amplitudes=True,
            maximum_amplitude=float(
                getattr(spec.codebook, "maximum_amplitude", 4.0)
            ),
        )
        self.quantizer = CodexIIITokenizer(
            vocabulary,
            temperature=float(
                getattr(
                    spec.experiment,
                    "tokenizer_straight_through_temperature",
                    0.25,
                )
            ),
            router_strength=float(
                getattr(
                    spec.experiment,
                    "tokenizer_router_strength",
                    0.25,
                )
            ),
            eps=float(spec.norm.eps),
        )
        self.synthesis = DecoderIII(self.analysis)

    @staticmethod
    def _validate_shared_morton_ordinals(
        ordinals: torch.Tensor,
        sequence: int,
    ) -> None:
        if ordinals.ndim != 1 or ordinals.numel() != sequence:
            raise ValueError(
                "one Morton coefficient rank is required per coefficient brick"
            )
        if torch.is_floating_point(ordinals) or ordinals.dtype == torch.bool:
            raise TypeError("Morton coefficient ranks must use an integer dtype")
        validate_morton_ordinals(ordinals, [0], [sequence])

    def encoder_vectors(
        self,
        coefficients: torch.Tensor,
        ordinals: torch.Tensor,
        *,
        code_count: int | None = None,
    ) -> torch.Tensor:
        if coefficients.ndim != 3:
            raise ValueError(
                "Codex III coefficients must have shape [batch, Morton rank, brick]"
            )
        batch, sequence, feature = coefficients.shape
        if feature != self.feature:
            raise ValueError("coefficient brick width does not match the codec")
        self._validate_shared_morton_ordinals(ordinals, sequence)
        codes = self.tokens if code_count is None else int(code_count)
        capacity = min(
            self.tokens,
            self.analysis.total_codes(sequence),
        )
        if codes <= 0 or codes > capacity:
            raise ValueError(
                f"requested encoder code count must lie in [1, {capacity}]"
            )
        vectors = self.intercode.encode(
            self.analysis(
                coefficients,
                ordinals,
                code_count=codes,
            )
        )
        return vectors

    def encode(
        self,
        coefficients: torch.Tensor,
        ordinals: torch.Tensor,
        *,
        budget: int,
    ) -> CodexIIIEncoding:
        total_groups = self.analysis.total_codes(coefficients.shape[1])
        capacity = min(self.tokens, total_groups)
        if budget <= 0 or budget > capacity:
            raise ValueError(
                f"Codex III budget must lie in [1, {capacity}]"
            )
        analysis_vectors = self.analysis(
            coefficients,
            ordinals,
            code_count=budget,
        )
        intercode_context = self.intercode.context(analysis_vectors)
        vectors = self.intercode.encode(
            analysis_vectors,
            context=intercode_context,
        )
        tokenization = self.quantizer(vectors)
        return CodexIIIEncoding(
            ids=tokenization.ids,
            quantized=tokenization.quantized,
            passthrough=tokenization.passthrough,
            residual=tokenization.commitment_residual,
            codebook_residual=tokenization.codebook_residual,
            coefficients=coefficients,
            total_groups=total_groups,
            analysis_vectors=analysis_vectors,
            code_vectors=vectors,
            active_components=tokenization.active_components,
            quantized_slices=tokenization.quantized_slices,
            passthrough_slices=tokenization.passthrough_slices,
            intercode_context=intercode_context,
        )

    def _decode_vectors(
        self,
        vectors: torch.Tensor,
        ordinals: torch.Tensor,
        *,
        intercode_context: IntercodeIVContext | None = None,
    ) -> torch.Tensor:
        if vectors.ndim != 3:
            raise ValueError(
                "Codex III decoder vectors must have shape [batch, codes, dimension]"
            )
        batch, codes, dimension = vectors.shape
        if dimension != int(self.spec.codebook.dim):
            raise ValueError("decoder vector width does not match codebook.dim")
        if codes <= 0 or codes > self.tokens:
            raise ValueError("decoder code count exceeds the configured budget")
        self._validate_shared_morton_ordinals(ordinals, ordinals.numel())
        return self.synthesis(
            self.intercode.decode(
                vectors,
                context=intercode_context,
            ),
            ordinals,
        )

    def _decode_slices(
        self,
        slices: torch.Tensor,
        ordinals: torch.Tensor,
        *,
        intercode_context: IntercodeIVContext | None = None,
    ) -> torch.Tensor:
        if slices.ndim != 4:
            raise ValueError(
                "Codex III packed rows must have shape "
                "[batch, codes, components, dimension]"
            )
        if slices.shape[-2:] != (
            int(self.spec.codebook.max_components),
            int(self.spec.codebook.dim),
        ):
            raise ValueError("packed-row slice shape does not match the codec")
        if slices.shape[1] <= 0 or slices.shape[1] > self.tokens:
            raise ValueError("packed-row code count exceeds the configured budget")
        self._validate_shared_morton_ordinals(ordinals, ordinals.numel())
        return self.synthesis(
            self.intercode.decode_slices(
                slices,
                context=intercode_context,
            ),
            ordinals,
        )

    def decode_groups(
        self,
        groups: torch.Tensor,
        ordinals: torch.Tensor,
        *,
        intercode_context: IntercodeIVContext | None = None,
    ) -> torch.Tensor:
        if groups.ndim == 4:
            return self._decode_slices(
                groups,
                ordinals,
                intercode_context=intercode_context,
            )
        return self._decode_vectors(
            groups,
            ordinals,
            intercode_context=intercode_context,
        )

    def decode_prefixes(
        self,
        groups: torch.Tensor,
        ordinals: torch.Tensor,
        budgets: tuple[int, ...],
        *,
        intercode_context: IntercodeIVContext | None = None,
    ) -> torch.Tensor:
        if not budgets:
            raise ValueError("at least one Codex III decode budget is required")
        if any(budget <= 0 or budget > groups.shape[1] for budget in budgets):
            raise ValueError("a decode budget lies outside the supplied code prefix")
        decoded = (
            self.intercode.decode_slices(
                groups,
                context=intercode_context,
            )
            if groups.ndim == 4
            else self.intercode.decode(
                groups,
                context=intercode_context,
            )
        )
        estimates = self.synthesis.prefixes(
            decoded,
            ordinals,
            budgets,
        )
        return estimates

    def continuous_round_trip(
        self,
        coefficients: torch.Tensor,
        ordinals: torch.Tensor,
    ) -> torch.Tensor:
        """Exact unquantized analysis/synthesis diagnostic."""
        vectors = self.analysis.all_vectors(coefficients, ordinals)
        intercode_context = self.intercode.context(vectors)
        return self.synthesis.from_full_vectors(
            self.intercode.decode(
                self.intercode.encode(
                    vectors,
                    context=intercode_context,
                ),
                project=False,
                context=intercode_context,
            ),
            ordinals,
        )

    def decode_ids(
        self,
        ids: torch.Tensor,
        ordinals: torch.Tensor,
    ) -> torch.Tensor:
        return self.decode_groups(
            self.quantizer.vocabulary.embedding_slices(ids),
            ordinals,
        )

    def forward(
        self,
        coefficients: torch.Tensor,
        ordinals: torch.Tensor,
        *,
        budget: int,
    ) -> CodecResult:
        encoding = self.encode(coefficients, ordinals, budget=budget)
        return CodecResult(
            encoding=encoding,
            reconstruction=self.decode_groups(
                encoding.passthrough_slices,
                ordinals,
                intercode_context=encoding.intercode_context,
            ),
        )


def _codex_iv_sparse_update(spec, input_width: int):
    """Assemble one fully configured, modality-free coupling updater."""
    attention_spec = spec.sparse_attention
    feed_forward_spec = spec.sparse_ffn
    reversible_spec = spec.reversible
    if not bool(attention_spec.causal):
        raise ValueError(
            "Codec IV sparse attention is strictly causal; "
            "sparse_attention.causal must be true"
        )
    attention = LearnedRoutedSparseAttention(
        model=int(spec.width.model),
        heads=int(spec.width.heads),
        head_width=int(spec.width.head),
        block_size=int(attention_spec.block_size),
        routes=int(attention_spec.routes),
        selected_routes=int(attention_spec.selected_routes),
        source_capacity=int(attention_spec.source_capacity),
        eps=float(spec.norm.eps),
        router_temperature=float(attention_spec.router_temperature),
        support_temperature=float(attention_spec.support_temperature),
        router_bias=bool(attention_spec.router_bias),
    )
    feed_forward = LearnedSparseExpertFFN(
        model=int(spec.width.model),
        experts=int(feed_forward_spec.experts),
        rank=int(feed_forward_spec.rank),
        top_k=int(feed_forward_spec.top_k),
        capacity=(
            None
            if feed_forward_spec.capacity is None
            else int(feed_forward_spec.capacity)
        ),
        capacity_factor=float(feed_forward_spec.capacity_factor),
        router_bias=bool(feed_forward_spec.router_bias),
    )
    return RoutedSparseSequenceUpdate(
        int(input_width),
        int(spec.width.model),
        attention,
        feed_forward,
        norm_eps=float(spec.norm.eps),
        projection_bias=bool(reversible_spec.projection_bias),
        input_initialization_std=float(
            reversible_spec.input_initialization_std
        ),
        output_initialization_std=float(
            reversible_spec.output_initialization_std
        ),
        gate_initialization=float(
            reversible_spec.gate_initialization
        ),
        maximum_update_fraction=float(
            reversible_spec.maximum_update_fraction
        ),
    )


class CodexIVCodec(torch.nn.Module):
    """Assembled reversible field codec with one scalar token per vector.

    Morton order is supplied by the caller and remains the only coefficient
    ordering bias.  Analysis and synthesis share one reversible parameter
    object; token-only decode recomputes learned conditioning scales from
    model parameters and never consumes encoder-derived side data.
    """

    def __init__(
        self,
        spec,
        amplitudes: torch.Tensor,
    ):
        super().__init__()
        self.spec = spec
        self.tokens = int(spec.codebook.tokens)
        self.feature = int(spec.width.brick)
        self.dimension = int(spec.codebook.dim)
        self.slots = int(spec.codebook.max_components)
        if self.feature % 2:
            raise ValueError(
                "Codec IV reversible coupling requires an even brick width"
            )
        if self.feature % self.dimension:
            raise ValueError(
                "Codec IV codebook.dim must divide the coefficient brick width"
            )

        kernel = str(spec.reversible.kernel)
        if kernel == "identity_v0":
            transform = ReversibleCouplingStack([], split_dim=-1)
        elif kernel == "routed_sparse_v1":
            half_width = self.feature // 2
            update_pairs = [
                (
                    _codex_iv_sparse_update(spec, half_width),
                    _codex_iv_sparse_update(spec, half_width),
                )
                for _ in range(int(spec.reversible.blocks))
            ]
            transform = ReversibleCouplingStack(
                update_pairs,
                split_dim=-1,
            )
        elif kernel == "streamed_householder_v2":
            householder = spec.reversible.householder
            accumulation_name = str(householder.accumulation_dtype)
            if accumulation_name == "float32":
                accumulation_dtype = torch.float32
            elif accumulation_name == "float64":
                accumulation_dtype = torch.float64
            else:
                raise ValueError(
                    "unknown streamed Householder accumulation dtype "
                    f"{accumulation_name!r}"
                )
            transform = StreamingHouseholder.identity_initialized(
                self.feature,
                int(householder.reflectors),
                tiles=HouseholderTilePlan(
                    value_rows=int(householder.value_rows),
                    coordinates=int(householder.coordinates),
                    reflectors=int(householder.reflector_panel),
                ),
                accumulation_dtype=accumulation_dtype,
                parameter_dtype=amplitudes.dtype,
                initialization_seed=int(householder.initialization_seed),
                learnable=True,
                device=amplitudes.device,
            )
        else:
            raise ValueError(f"unknown Codec IV reversible kernel {kernel!r}")
        self.analysis = EncoderIV(
            transform,
            field_width=self.feature,
            vector_width=self.dimension,
        )
        synthesis = DecoderIV(self.analysis)
        # Synthesis is a stateless view over analysis.transform. Registering
        # that same object through a second module path would emit duplicate
        # analysis.* and synthesis.* keys in every checkpoint. The only
        # parameter-bearing object remains registered once under analysis;
        # device/mode changes reach it there and synthesis sees the same object.
        object.__setattr__(self, "synthesis", synthesis)
        self.intercode = IntercodeV(
            self.dimension,
            self.slots,
            amplitudes,
            positions=self.tokens,
            maximum_amplitude=float(spec.codebook.maximum_amplitude),
            temperature=float(spec.experiment.tokenizer_temperature),
            router_strength=float(
                spec.experiment.tokenizer_router_strength
            ),
            radius_knee=float(spec.experiment.intercode_radius_knee),
            companding_scale=float(
                spec.experiment.intercode_companding_scale
            ),
            output_radius=float(spec.experiment.intercode_output_radius),
            maximum_decoded_radius=float(
                spec.experiment.intercode_maximum_decoded_radius
            ),
            eps=float(spec.norm.eps),
        )

    @property
    def quantizer(self) -> IntercodeV:
        """Compatibility name for token/vocabulary statistics and calibration."""
        return self.intercode

    @property
    def bits_per_token(self) -> float:
        return self.intercode.bits_per_token

    @staticmethod
    def _validate_shared_morton_ordinals(
        ordinals: torch.Tensor,
        sequence: int,
    ) -> None:
        if ordinals.ndim != 1 or ordinals.numel() != sequence:
            raise ValueError(
                "one Morton coefficient rank is required per coefficient brick"
            )
        if torch.is_floating_point(ordinals) or ordinals.dtype == torch.bool:
            raise TypeError("Morton coefficient ranks must use an integer dtype")
        validate_morton_ordinals(ordinals, [0], [sequence])

    def total_codes(self, coefficient_count: int) -> int:
        if coefficient_count <= 0:
            raise ValueError("coefficient count must be positive")
        return coefficient_count * self.analysis.vectors_per_position

    def _capacity(
        self,
        coefficients: torch.Tensor,
        ordinals: torch.Tensor,
    ) -> tuple[int, int]:
        if coefficients.ndim != 3:
            raise ValueError(
                "Codec IV coefficients must have shape "
                "[batch, Morton rank, brick]"
            )
        sequence = int(coefficients.shape[1])
        if coefficients.shape[2] != self.feature:
            raise ValueError("coefficient brick width does not match Codec IV")
        self._validate_shared_morton_ordinals(ordinals, sequence)
        total = self.total_codes(sequence)
        return total, min(self.tokens, total)

    def encoder_vectors(
        self,
        coefficients: torch.Tensor,
        ordinals: torch.Tensor,
        *,
        code_count: int | None = None,
    ) -> torch.Tensor:
        """Return continuous conditioner/VQ targets for calibration."""
        _, capacity = self._capacity(coefficients, ordinals)
        selected = capacity if code_count is None else int(code_count)
        if selected <= 0 or selected > capacity:
            raise ValueError(
                f"requested encoder code count must lie in [1, {capacity}]"
            )
        vectors = self.analysis(coefficients, selected)
        context = self.intercode.conditioner.context(vectors)
        return self.intercode.continuous_encode(
            vectors,
            context=context,
        )

    def encode(
        self,
        coefficients: torch.Tensor,
        ordinals: torch.Tensor,
        *,
        budget: int,
    ) -> CodexIVEncoding:
        total_groups, capacity = self._capacity(coefficients, ordinals)
        if budget <= 0 or budget > capacity:
            raise ValueError(
                f"Codec IV budget must lie in [1, {capacity}]"
            )
        analysis_vectors = self.analysis(
            coefficients,
            int(budget),
        )
        tokenization = self.intercode.encode(analysis_vectors)
        # The commitment residual is defined in the conditioned code space.
        # Recovering its input from the already-produced hard vector avoids a
        # second RMS/companding pass over the full encoder activation.
        code_vectors = (
            tokenization.commitment_residual
            + tokenization.hard_vector.detach()
        )
        return CodexIVEncoding(
            ids=tokenization.ids,
            quantized=tokenization.hard_vector,
            passthrough=tokenization.ste_vector,
            quantized_slices=tokenization.hard_slices,
            passthrough_slices=tokenization.ste_slices,
            commitment_residual=tokenization.commitment_residual,
            codebook_residual=tokenization.codebook_residual,
            coefficients=coefficients,
            total_groups=total_groups,
            analysis_vectors=analysis_vectors,
            code_vectors=code_vectors,
            support_count=tokenization.support_count,
            active_mask=tokenization.active_mask,
            intercode_context=tokenization.context,
            intercode_aux=tokenization.aux,
        )

    def _validate_decoder_prefix(
        self,
        count: int,
        ordinals: torch.Tensor,
    ) -> int:
        sequence = int(ordinals.numel())
        self._validate_shared_morton_ordinals(ordinals, sequence)
        capacity = min(self.tokens, self.total_codes(sequence))
        if count <= 0 or count > capacity:
            raise ValueError(
                f"Codec IV decoder prefix must lie in [1, {capacity}]"
            )
        return sequence

    def _decode_code_vectors(
        self,
        groups: torch.Tensor,
        *,
        intercode_context: IntercodeVContext | None = None,
    ) -> torch.Tensor:
        if (
            groups.ndim == 4
            and groups.shape[-2:] == (self.slots, self.dimension)
        ):
            return self.intercode.decode_slices(
                groups,
                project=True,
                context=intercode_context,
            )
        if groups.ndim != 3 or groups.shape[-1] != self.dimension:
            raise ValueError(
                "Codec IV decoder input must have shape "
                "[batch, tokens, dimension] or "
                "[batch, tokens, slots, dimension]"
            )
        return self.intercode.continuous_decode(
            groups,
            project=True,
            context=intercode_context,
        )

    def decode_groups(
        self,
        groups: torch.Tensor,
        ordinals: torch.Tensor,
        *,
        intercode_context: IntercodeVContext | None = None,
    ) -> torch.Tensor:
        self._validate_decoder_prefix(int(groups.shape[1]), ordinals)
        vectors = self._decode_code_vectors(
            groups,
            intercode_context=intercode_context,
        )
        return self.synthesis(vectors, int(ordinals.numel()))

    def decode_prefixes(
        self,
        groups: torch.Tensor,
        ordinals: torch.Tensor,
        budgets: tuple[int, ...],
        *,
        intercode_context: IntercodeVContext | None = None,
    ) -> torch.Tensor:
        self._validate_decoder_prefix(int(groups.shape[1]), ordinals)
        vectors = self._decode_code_vectors(
            groups,
            intercode_context=intercode_context,
        )
        return self.synthesis.prefixes(
            vectors,
            int(ordinals.numel()),
            budgets,
        )

    def decode_ids(
        self,
        ids: torch.Tensor,
        ordinals: torch.Tensor,
    ) -> torch.Tensor:
        if ids.ndim != 2:
            raise ValueError(
                "Codec IV token IDs must have shape [batch, tokens]"
            )
        self._validate_decoder_prefix(int(ids.shape[1]), ordinals)
        # No IntercodeVContext is accepted here: token IDs and shared learned
        # parameters are the entire decoder input.
        vectors = self.intercode.decode_ids(
            ids,
            project=True,
            context=None,
        )
        return self.synthesis(vectors, int(ordinals.numel()))

    def continuous_round_trip(
        self,
        coefficients: torch.Tensor,
        ordinals: torch.Tensor,
    ) -> torch.Tensor:
        total, _ = self._capacity(coefficients, ordinals)
        if total > self.tokens:
            raise ValueError(
                "exact continuous round trip exceeds configured vector capacity"
            )
        vectors = self.analysis.all_vectors(coefficients)
        vectors = self.intercode.continuous_round_trip(vectors)
        return self.synthesis.from_full_vectors(
            vectors,
            int(ordinals.numel()),
        )

    def token_statistics(
        self,
        ids: torch.Tensor,
    ) -> dict[str, int | float | torch.Tensor]:
        return {
            "vocabulary_size": self.intercode.vocabulary_size,
            "bits_per_token": self.intercode.bits_per_token,
            "components": self.intercode.vocabulary.row_components(ids),
            "active_components": (
                self.intercode.vocabulary.active_components(ids)
            ),
        }

    def forward(
        self,
        coefficients: torch.Tensor,
        ordinals: torch.Tensor,
        *,
        budget: int,
    ) -> CodecResult:
        encoding = self.encode(
            coefficients,
            ordinals,
            budget=budget,
        )
        reconstruction = self.decode_groups(
            encoding.passthrough_slices,
            ordinals,
            intercode_context=encoding.intercode_context,
        )
        return CodecResult(
            encoding=encoding,
            reconstruction=reconstruction,
        )


# Compatibility spelling retained for existing experiment/evaluation imports.
CodecIVCodec = CodexIVCodec
