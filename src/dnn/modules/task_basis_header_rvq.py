"""Document residual-FSQ tokens for task-basis metadata headers."""

from __future__ import annotations

from typing import NamedTuple

import torch
from dc_attention.rope import StandardRoPE
from torch import nn

from src.data.basis_rows import PackedBasisGraphField


class HeaderRVQConfig(NamedTuple):
    field_width: int
    hidden_dim: int
    document_latent_dim: int
    stage_count: int
    index_bits: int
    rope_theta: float
    rope_rotary_dims: int


class HeaderRVQCode(NamedTuple):
    token_ids: torch.Tensor
    document_token_offsets: torch.Tensor


class HeaderRVQEncoding(NamedTuple):
    code: HeaderRVQCode
    reconstructed_values: torch.Tensor
    fit_loss: torch.Tensor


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
    """Encode one complete graph field as a residual-FSQ token series."""

    def __init__(
        self,
        config: HeaderRVQConfig,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        dimensions = config.index_bits // 3
        self.source_projection = nn.Linear(
            config.field_width,
            config.document_latent_dim,
            bias=False,
            device=device,
            dtype=dtype,
        )
        self.input_norm = nn.LayerNorm(
            config.document_latent_dim,
            device=device,
            dtype=dtype,
        )
        self.document_projection = nn.Linear(
            config.document_latent_dim,
            config.document_latent_dim,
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
        self.field_query = nn.Parameter(
            torch.randn(
                config.document_latent_dim,
                device=device,
                dtype=dtype,
            )
            * config.document_latent_dim**-0.5
        )
        self.field_query_rope = StandardRoPE(
            head_dim=config.document_latent_dim // 2,
            theta=config.rope_theta,
            rotary_dims=config.rope_rotary_dims,
        ).to(device=device)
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

    def _quantize(self, latents: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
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
            residual = residual - values @ self.up[stage]
        return torch.stack(ids, dim=1), residual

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
        node_codes: torch.Tensor,
        node_depths: torch.Tensor,
    ) -> torch.Tensor:
        query = self.field_query[None].expand(node_codes.shape[0], -1)
        depth_query, code_query = query.chunk(2, dim=-1)
        depth_query = self.field_query_rope.apply(
            depth_query[None, None],
            [node_depths],
        )[0, 0]
        code_query = self.field_query_rope.apply(
            code_query[None, None],
            [node_codes],
        )[0, 0]
        return torch.cat((depth_query, code_query), dim=-1).to(torch.float32)

    def decode(
        self,
        code: HeaderRVQCode,
        node_codes: torch.Tensor,
        node_depths: torch.Tensor,
        node_document_ids: torch.Tensor,
    ) -> torch.Tensor:
        document_count = code.document_token_offsets.shape[0] - 1
        ids = code.token_ids.reshape(document_count, self.config.stage_count)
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
        features = self._field_features(node_codes, node_depths)
        output = self.base_field[None].expand(node_codes.shape[0], -1)
        for stage in range(self.config.stage_count):
            selected = decoder_rows[:, stage].index_select(
                0,
                node_document_ids,
            )
            output = output + torch.einsum(
                "re,rce->rc",
                features,
                selected,
            ) + biases[:, stage].index_select(0, node_document_ids)
        return output

    def forward(self, field: PackedBasisGraphField) -> HeaderRVQEncoding:
        latents = self._document_latents(field)
        stage_ids, residual = self._quantize(latents)
        document_count = latents.shape[0]
        offsets = torch.arange(
            document_count + 1,
            dtype=torch.int64,
            device=latents.device,
        ) * self.config.stage_count
        code = HeaderRVQCode(stage_ids.reshape(-1), offsets)
        scale = latents.detach().square().mean().clamp_min(1.0)
        return HeaderRVQEncoding(
            code=code,
            reconstructed_values=self.decode(
                code,
                field.node_codes,
                field.node_depths,
                field.node_document_ids,
            ),
            fit_loss=residual.square().mean() / scale,
        )


def decode_header_document(
    module: HeaderResidualFSQ,
    code: HeaderRVQCode,
    document: int,
    node_codes: torch.Tensor,
    node_depths: torch.Tensor,
) -> torch.Tensor:
    begin = code.document_token_offsets[document]
    end = code.document_token_offsets[document + 1]
    document_code = HeaderRVQCode(
        token_ids=code.token_ids[begin:end],
        document_token_offsets=torch.stack(
            (code.document_token_offsets.new_zeros(()), end - begin)
        ),
    )
    return module.decode(
        document_code,
        node_codes,
        node_depths,
        torch.zeros_like(node_codes),
    )


__all__ = [
    "HeaderRVQCode",
    "HeaderRVQConfig",
    "HeaderRVQEncoding",
    "HeaderResidualFSQ",
    "decode_header_document",
]
