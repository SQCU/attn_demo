"""Document residual-FSQ tokens for task-basis metadata headers."""

from __future__ import annotations

from typing import NamedTuple

import torch
from de_fault_transformer.factorized_projection import (
    ConfiguredProjection,
    IndependentProjectionConfig,
)
from torch import nn

from src.data.basis_rows import PackedBasisGraphField


class HeaderRVQConfig(NamedTuple):
    field_width: int
    hidden_dim: int
    document_latent_dim: int
    stage_count: int
    index_bits: int
    projection: IndependentProjectionConfig
    data_supported_initialization: bool


class HeaderRVQCode(NamedTuple):
    token_ids: torch.Tensor
    document_token_offsets: torch.Tensor


class HeaderRVQEncoding(NamedTuple):
    code: HeaderRVQCode
    reconstructed_values: torch.Tensor
    field_fit_loss: torch.Tensor
    latent_fit_loss: torch.Tensor
    fit_loss: torch.Tensor
    entropy_bits_per_document: torch.Tensor


def _dequantize_stage_ids(ids: torch.Tensor, dimensions: int) -> torch.Tensor:
    shifts = 3 * torch.arange(
        dimensions,
        dtype=torch.int64,
        device=ids.device,
    )
    digits = torch.bitwise_and(
        torch.bitwise_right_shift(ids[..., None], shifts),
        7,
    )
    return digits.to(torch.float32) * (2.0 / 7.0) - 1.0


def _token_stages(
    code: HeaderRVQCode,
    stage_count: int,
) -> torch.Tensor:
    positions = torch.arange(
        code.token_ids.shape[0],
        dtype=torch.int64,
        device=code.token_ids.device,
    )
    documents = torch.searchsorted(
        code.document_token_offsets,
        positions,
        right=True,
    ) - 1
    local = positions - code.document_token_offsets.index_select(0, documents)
    return torch.remainder(local, stage_count)


class HeaderResidualFSQ(nn.Module):
    """Encode one complete graph field as a residual-FSQ token series.

    The token mechanics are the accepted whole-field RVQ relation: one
    position-free document moment, twelve residual stages in the admitted
    configuration, 21 eight-level coordinates in each stage identifier, and
    one learned H-rank projection of every complete dequantized identifier.
    Graph coordinates act only on the field decoder.
    """

    def __init__(
        self,
        config: HeaderRVQConfig,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        dimensions = config.index_bits // 3
        self.source_projection = ConfiguredProjection(
            config.field_width,
            config.document_latent_dim,
            config.projection,
            seed_offset=22000,
            device=device,
            dtype=dtype,
        )
        self.input_norm = nn.LayerNorm(
            config.document_latent_dim,
            device=device,
            dtype=dtype,
        )
        self.document_projection = ConfiguredProjection(
            config.document_latent_dim,
            config.document_latent_dim,
            config.projection,
            seed_offset=23000,
            device=device,
            dtype=dtype,
        )
        self.output_norm = nn.LayerNorm(
            config.document_latent_dim,
            device=device,
            dtype=dtype,
        )
        self.down = nn.Parameter(
            torch.randn(
                config.stage_count,
                config.document_latent_dim,
                dimensions,
                device=device,
                dtype=torch.float32,
            )
            * config.document_latent_dim**-0.5
        )
        self.up = nn.Parameter(
            torch.randn(
                config.stage_count,
                dimensions,
                config.document_latent_dim,
                device=device,
                dtype=torch.float32,
            )
            * dimensions**-0.5
        )
        self.token_projection = nn.Parameter(
            torch.randn(
                config.stage_count,
                dimensions,
                config.hidden_dim,
                device=device,
                dtype=torch.float32,
            )
            * dimensions**-0.5
        )
        self.stage_embedding = nn.Parameter(
            torch.randn(
                config.stage_count,
                config.hidden_dim,
                device=device,
                dtype=dtype,
            )
            * config.hidden_dim**-0.5
        )
        self.position_radix_count = (config.index_bits + 7) // 8
        self.position_embeddings = nn.EmbeddingBag(
            4 * self.position_radix_count * 256,
            config.document_latent_dim,
            mode="sum",
            device=device,
            dtype=dtype,
        )
        self.position_input_norm = nn.LayerNorm(
            config.document_latent_dim,
            device=device,
            dtype=dtype,
        )
        self.position_hidden_projection = ConfiguredProjection(
            config.document_latent_dim,
            config.document_latent_dim * 2,
            config.projection,
            seed_offset=20000,
            device=device,
            dtype=dtype,
        )
        self.position_output_projection = ConfiguredProjection(
            config.document_latent_dim * 2,
            config.document_latent_dim,
            config.projection,
            seed_offset=21000,
            device=device,
            dtype=dtype,
        )
        self.position_output_norm = nn.LayerNorm(
            config.document_latent_dim,
            device=device,
            dtype=dtype,
        )
        self.field_decoder_form = nn.Parameter(
            torch.randn(
                config.document_latent_dim,
                config.field_width,
                config.document_latent_dim,
                device=device,
                dtype=torch.float32,
            )
            * (0.1 / config.document_latent_dim)
        )
        self.field_decoder_bias_form = nn.Parameter(
            torch.zeros(
                config.document_latent_dim,
                config.field_width,
                device=device,
                dtype=torch.float32,
            )
        )
        self.base_field = nn.Parameter(
            torch.zeros(
                config.field_width,
                device=device,
                dtype=torch.float32,
            )
        )
        nn.init.normal_(
            self.position_embeddings.weight,
            mean=0.0,
            std=config.document_latent_dim**-0.5,
        )
        self.config = config

    @property
    def dimensions(self) -> int:
        return self.config.index_bits // 3

    def _document_latents(self, field: PackedBasisGraphField) -> torch.Tensor:
        document_count = field.node_document_offsets.shape[0] - 1
        projected = self.source_projection(
            field.values.to(self.source_projection.weight.dtype)
        ).to(torch.float32)
        moments = projected.new_zeros(
            document_count,
            projected.shape[1],
        ).index_add_(0, field.node_document_ids, projected)
        lengths = field.node_document_offsets.diff().clamp_min(1)
        normalized = self.input_norm(
            (moments / lengths[:, None]).to(self.input_norm.weight.dtype)
        )
        return self.output_norm(self.document_projection(normalized)).to(
            torch.float32
        )

    def _quantize(
        self,
        latents: torch.Tensor,
        active_stage_counts: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply the accepted residual-FSQ reduction with STE rounding."""

        residual = latents
        ids: list[torch.Tensor] = []
        radix = 8 ** torch.arange(
            self.dimensions,
            dtype=torch.int64,
            device=latents.device,
        )
        for stage in range(self.config.stage_count):
            bounded = torch.tanh(residual @ self.down[stage])
            hard = ((bounded + 1.0) * 3.5).round().clamp(0, 7)
            values = bounded + (hard * (2.0 / 7.0) - 1.0 - bounded).detach()
            ids.append((hard.detach().to(torch.int64) * radix).sum(1))
            active = active_stage_counts.gt(stage).to(values.dtype)[:, None]
            residual = residual - (values @ self.up[stage]) * active
        return torch.stack(ids, dim=1), residual

    def _initialize_field_decoder_(self, field_scale: torch.Tensor) -> None:
        """Start the shared decoder form at the measured field scale."""

        with torch.no_grad():
            sample_digits = torch.randint(
                0,
                8,
                (1024, self.config.stage_count, self.dimensions),
                device=self.up.device,
            )
            sample_values = sample_digits.to(torch.float32) * (2.0 / 7.0) - 1.0
            latent_table = torch.einsum(
                "ksf,sfd->ksd",
                sample_values,
                self.up.float(),
            )
            table_rms = latent_table.square().mean().sqrt().clamp_min(1.0e-6)
            initialization_scale = (
                field_scale.to(self.field_decoder_form)
                * 0.1
                / (self.config.document_latent_dim * table_rms)
            )
            self.field_decoder_form.normal_(
                mean=0.0,
                std=float(initialization_scale),
            )
            self.field_decoder_bias_form.zero_()

    def initialize_from_field_(self, field: PackedBasisGraphField) -> None:
        """Calibrate the decoder to the first measured task-field relation."""

        values = field.values.float()
        location = torch.nanmedian(values, dim=0).values
        location = torch.nan_to_num(location)
        centered = values - location
        spread = centered.square().mean().sqrt().clamp_min(1.0e-3)
        with torch.no_grad():
            self.base_field.copy_(location.to(self.base_field))
        self._initialize_field_decoder_(spread)

    def token_rows(self, code: HeaderRVQCode) -> torch.Tensor:
        stages = _token_stages(code, self.config.stage_count)
        values = _dequantize_stage_ids(code.token_ids, self.dimensions)
        continuous = torch.einsum(
            "td,tdh->th",
            values,
            self.token_projection.index_select(0, stages),
        )
        return (
            continuous.to(self.stage_embedding.dtype)
            + self.stage_embedding.index_select(0, stages)
        )

    def _field_features(
        self,
        node_tree_ids: torch.Tensor,
        node_codes: torch.Tensor,
        node_depths: torch.Tensor,
        node_arities: torch.Tensor,
    ) -> torch.Tensor:
        positions = torch.stack(
            (node_tree_ids, node_depths, node_codes, node_arities),
            dim=1,
        )
        shifts = 8 * torch.arange(
            self.position_radix_count,
            dtype=torch.int64,
            device=node_codes.device,
        )
        coordinate_offsets = (
            torch.arange(4, dtype=torch.int64, device=node_codes.device)
            * self.position_radix_count
            * 256
        )
        radix_offsets = 256 * torch.arange(
            self.position_radix_count,
            dtype=torch.int64,
            device=node_codes.device,
        )
        digits = torch.bitwise_and(
            torch.bitwise_right_shift(
                positions[:, :, None],
                shifts[None, None, :],
            ),
            255,
        )
        digits = (
            digits
            + coordinate_offsets[None, :, None]
            + radix_offsets[None, None, :]
        ).flatten(1)
        embedded = self.position_embeddings(digits)
        normalized = self.position_input_norm(
            embedded * (4 * self.position_radix_count) ** -0.5
        )
        hidden = self.position_hidden_projection(normalized)
        projected = self.position_output_projection(torch.nn.functional.silu(hidden))
        return self.position_output_norm(projected).to(torch.float32)

    def decode(
        self,
        code: HeaderRVQCode,
        node_tree_ids: torch.Tensor,
        node_codes: torch.Tensor,
        node_depths: torch.Tensor,
        node_arities: torch.Tensor,
        node_document_ids: torch.Tensor,
    ) -> torch.Tensor:
        document_count = code.document_token_offsets.shape[0] - 1
        active_stage_counts = code.document_token_offsets.diff()
        stages = torch.arange(
            self.config.stage_count,
            dtype=torch.int64,
            device=code.token_ids.device,
        )
        token_positions = (
            code.document_token_offsets[:-1, None] + stages[None, :]
        ).clamp_max(code.token_ids.shape[0] - 1)
        ids = code.token_ids.index_select(0, token_positions.reshape(-1)).reshape(
            document_count,
            self.config.stage_count,
        )
        values = _dequantize_stage_ids(ids, self.dimensions)
        latents = torch.einsum("dsf,sfe->dse", values, self.up)
        decoder_rows = torch.einsum(
            "dse,eco->dsco",
            latents,
            self.field_decoder_form,
        )
        biases = torch.einsum(
            "dse,ec->dsc",
            latents,
            self.field_decoder_bias_form,
        )
        features = self._field_features(
            node_tree_ids,
            node_codes,
            node_depths,
            node_arities,
        )
        output = self.base_field[None].expand(node_codes.shape[0], -1)
        for stage in range(self.config.stage_count):
            selected = decoder_rows[:, stage].index_select(
                0,
                node_document_ids,
            )
            contribution = torch.einsum(
                "re,rce->rc",
                features,
                selected,
            ) + biases[:, stage].index_select(0, node_document_ids)
            active = active_stage_counts.index_select(
                0,
                node_document_ids,
            ).gt(stage)
            output = output + contribution * active[:, None].to(
                contribution.dtype
            )
        return output

    @staticmethod
    def _scale_balanced_field_fit(
        reconstruction: torch.Tensor,
        source: torch.Tensor,
        document_ids: torch.Tensor,
        document_offsets: torch.Tensor,
    ) -> torch.Tensor:
        """Give every coarse-to-fine octave comparable codec gradient mass."""

        rows = torch.arange(
            source.shape[0],
            dtype=torch.int64,
            device=source.device,
        )
        within_document = rows - document_offsets[:-1].index_select(
            0,
            document_ids,
        )
        weights = 1.0 / (within_document.to(torch.float32) + 1.0)
        denominator = weights.sum().clamp_min(1.0e-6)
        source_energy = (
            weights * source.detach().square().mean(dim=-1)
        ).sum().div(denominator).clamp_min(1.0)
        error = (reconstruction - source.detach()).square().mean(dim=-1)
        commitment = (
            reconstruction.detach() - source
        ).square().mean(dim=-1)
        return (
            (weights * error).sum()
            + 0.25 * (weights * commitment).sum()
        ) / (denominator * source_energy)

    def _entropy_bits_per_document(
        self,
        stage_ids: torch.Tensor,
        active_stage_counts: torch.Tensor,
    ) -> torch.Tensor:
        """Measure empirical use of every full 63-bit stage identifier."""

        entropies = []
        for stage in range(self.config.stage_count):
            active_ids = stage_ids[:, stage][active_stage_counts.gt(stage)]
            _, counts = torch.unique(
                active_ids,
                return_counts=True,
            )
            probability = counts.to(torch.float32) / counts.sum().clamp_min(1)
            entropies.append(
                -(probability * probability.clamp_min(1.0e-12).log2()).sum()
            )
        return torch.stack(entropies).sum()

    def forward(
        self,
        field: PackedBasisGraphField,
        active_stage_counts: torch.Tensor | None = None,
    ) -> HeaderRVQEncoding:
        latents = self._document_latents(field)
        document_count = latents.shape[0]
        match active_stage_counts:
            case None:
                active_stage_counts = torch.full(
                    (document_count,),
                    self.config.stage_count,
                    dtype=torch.int64,
                    device=latents.device,
                )
            case torch.Tensor():
                active_stage_counts = active_stage_counts.to(
                    device=latents.device,
                    dtype=torch.int64,
                )
        stage_ids, residual = self._quantize(latents, active_stage_counts)
        active = torch.arange(
            self.config.stage_count,
            dtype=torch.int64,
            device=latents.device,
        )[None, :].lt(active_stage_counts[:, None])
        offsets = torch.cat(
            (
                active_stage_counts.new_zeros(1),
                active_stage_counts.cumsum(0),
            )
        )
        code = HeaderRVQCode(stage_ids[active], offsets)
        reconstruction = self.decode(
            code,
            field.node_tree_ids,
            field.node_codes,
            field.node_depths,
            field.node_arities,
            field.node_document_ids,
        )
        source = field.values.float()
        field_scale = source.detach().square().mean().clamp_min(1.0)
        field_fit_loss = (
            (reconstruction - source.detach()).square().mean()
            + 0.25
            * (reconstruction.detach() - source).square().mean()
        ) / field_scale
        field_fit_loss = field_fit_loss + self._scale_balanced_field_fit(
            reconstruction,
            source,
            field.node_document_ids,
            field.node_document_offsets,
        )
        latent_scale = latents.detach().square().mean().clamp_min(1.0)
        latent_fit_loss = residual.square().mean() / latent_scale
        return HeaderRVQEncoding(
            code=code,
            reconstructed_values=reconstruction,
            field_fit_loss=field_fit_loss,
            latent_fit_loss=latent_fit_loss,
            fit_loss=field_fit_loss + latent_fit_loss,
            entropy_bits_per_document=self._entropy_bits_per_document(
                stage_ids,
                active_stage_counts,
            ),
        )


def decode_header_document(
    module: HeaderResidualFSQ,
    code: HeaderRVQCode,
    document: int,
    node_tree_ids: torch.Tensor,
    node_codes: torch.Tensor,
    node_depths: torch.Tensor,
    node_arities: torch.Tensor,
) -> torch.Tensor:
    begin = code.document_token_offsets[document]
    end = code.document_token_offsets[document + 1]
    positions = torch.arange(
        code.token_ids.shape[0],
        dtype=torch.int64,
        device=code.token_ids.device,
    )
    selected_ids = code.token_ids[(positions >= begin) & (positions < end)]
    document_code = HeaderRVQCode(
        token_ids=selected_ids,
        document_token_offsets=torch.stack(
            (code.document_token_offsets.new_zeros(()), end - begin)
        ),
    )
    return module.decode(
        document_code,
        node_tree_ids,
        node_codes,
        node_depths,
        node_arities,
        torch.zeros_like(node_codes),
    )


__all__ = [
    "HeaderRVQCode",
    "HeaderRVQConfig",
    "HeaderRVQEncoding",
    "HeaderResidualFSQ",
    "decode_header_document",
]
