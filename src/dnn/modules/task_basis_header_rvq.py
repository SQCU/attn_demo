"""Document residual-FSQ tokens for task-basis metadata headers."""

from __future__ import annotations

from typing import NamedTuple

import torch
from de_fault_transformer.factorized_projection import (
    ConfiguredProjection,
    IndependentProjectionConfig,
)
from torch import nn

from src.data.basis_rows import (
    PackedBasisGraphField,
    basis_graph_field_document_relation,
)


_INTEGER_BYTE_COUNT = 8
_ROOT_RECORD_ROLE = 0
_TEMPORAL_KEY_RECORD_ROLE = 1
_STAGE_RECORD_ROLE = 2
_PREFIX_DIGIT_RECORD_ROLE = 3
_EVENT_STAGE_RECORD_ROLE = 4
_EVENT_AXIS_RECORD_ROLE = 5
_EVENT_AXIS_DIGIT_RECORD_ROLE = 6
_EVENT_RADIX_RECORD_ROLE = 7
_RECORD_ROLE_COUNT = 8
_BYTE_VALUE_COUNT = 256
_RECORD_ROLE_OFFSET = _BYTE_VALUE_COUNT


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
        self.position_embeddings = nn.Embedding(
            _BYTE_VALUE_COUNT + _RECORD_ROLE_COUNT,
            config.document_latent_dim,
            device=device,
            dtype=dtype,
        )
        pair_count = config.document_latent_dim // 2
        self.register_buffer(
            "position_inverse_frequencies",
            torch.pow(
                torch.tensor(10000.0, dtype=torch.float32, device=device),
                -torch.arange(
                    pair_count,
                    dtype=torch.float32,
                    device=device,
                )
                / pair_count,
            ),
            persistent=False,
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
        row_document_ids, row_document_offsets = (
            basis_graph_field_document_relation(field)
        )
        document_count = row_document_offsets.shape[0] - 1
        projected = self.source_projection(
            field.values.to(self.source_projection.weight.dtype)
        ).to(torch.float32)
        moments = projected.new_zeros(
            document_count,
            projected.shape[1],
        ).index_add_(0, row_document_ids, projected)
        lengths = row_document_offsets.diff().clamp_min(1)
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

    @staticmethod
    def _ragged_field_records(
        values: torch.Tensor,
        offsets: torch.Tensor,
        owner_positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        lengths = offsets.diff().index_select(0, owner_positions)
        record_offsets = torch.cat(
            (lengths.new_zeros(1), lengths.cumsum(0))
        )
        field_rows = torch.repeat_interleave(
            torch.arange(
                owner_positions.shape[0],
                dtype=torch.int64,
                device=owner_positions.device,
            ),
            lengths,
        )
        ordinals = (
            torch.arange(
                field_rows.shape[0],
                dtype=torch.int64,
                device=owner_positions.device,
            )
            - record_offsets.index_select(0, field_rows)
        )
        source_positions = offsets.index_select(
            0,
            owner_positions.index_select(0, field_rows),
        ) + ordinals
        return (
            values.index_select(0, source_positions),
            ordinals,
            field_rows,
            lengths,
        )

    def _rotary_position(
        self,
        values: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        pairs = values.reshape(values.shape[0], -1, 2)
        angles = (
            positions.to(torch.float32)[:, None]
            * self.position_inverse_frequencies[None, :]
        )
        cosine = torch.cos(angles).to(values.dtype)
        sine = torch.sin(angles).to(values.dtype)
        return torch.stack(
            (
                pairs[:, :, 0] * cosine - pairs[:, :, 1] * sine,
                pairs[:, :, 1] * cosine + pairs[:, :, 0] * sine,
            ),
            dim=2,
        ).flatten(1)

    def _integer_record_features(
        self,
        values: torch.Tensor,
        ordinals: torch.Tensor,
        role: int,
    ) -> torch.Tensor:
        byte_ordinals = torch.arange(
            _INTEGER_BYTE_COUNT,
            dtype=torch.int64,
            device=values.device,
        )
        shifts = 8 * byte_ordinals
        byte_values = torch.bitwise_and(
            torch.bitwise_right_shift(values[:, None], shifts[None, :]),
            255,
        )
        positions = (
            (
                ordinals[:, None] * _RECORD_ROLE_COUNT
                + role
            )
            * _INTEGER_BYTE_COUNT
            + byte_ordinals[None, :]
        )
        embedded = self.position_embeddings(byte_values).flatten(0, 1)
        phased = self._rotary_position(
            embedded,
            positions.flatten(),
        ).reshape(
            values.shape[0],
            _INTEGER_BYTE_COUNT,
            self.config.document_latent_dim,
        )
        return (
            phased.sum(1) * (_INTEGER_BYTE_COUNT**-0.5)
            + self.position_embeddings.weight[_RECORD_ROLE_OFFSET + role]
        )

    def _field_features(
        self,
        field: PackedBasisGraphField,
    ) -> torch.Tensor:
        index = field.index
        nodes = field.field_node_positions
        field_document_ids, _ = basis_graph_field_document_relation(field)
        root_positions = index.node_root_span_positions.index_select(0, nodes)
        record_ordinals = torch.zeros_like(nodes)
        root_records = self._integer_record_features(
            index.root_spans.source_root_ordinals.index_select(
                0,
                root_positions,
            ),
            record_ordinals,
            _ROOT_RECORD_ROLE,
        )
        stage_records = self._integer_record_features(
            index.node_stages.index_select(0, nodes),
            record_ordinals,
            _STAGE_RECORD_ROLE,
        )
        (
            temporal_values,
            temporal_ordinals,
            temporal_field_rows,
            temporal_lengths,
        ) = self._ragged_field_records(
            index.root_spans.temporal_precedence_key_values,
            index.root_spans.temporal_precedence_key_offsets,
            root_positions,
        )
        temporal_records = self._integer_record_features(
            temporal_values,
            temporal_ordinals,
            _TEMPORAL_KEY_RECORD_ROLE,
        )
        temporal_sum = root_records.new_zeros(root_records.shape).index_add(
            0,
            temporal_field_rows,
            temporal_records,
        )
        (
            prefix_values,
            prefix_ordinals,
            prefix_field_rows,
            prefix_lengths,
        ) = self._ragged_field_records(
            index.node_prefix_digit_values,
            index.node_prefix_digit_offsets,
            nodes,
        )
        prefix_digit_records = self._integer_record_features(
            prefix_values,
            prefix_ordinals,
            _PREFIX_DIGIT_RECORD_ROLE,
        )
        prefix_documents = field_document_ids.index_select(
            0,
            prefix_field_rows,
        )
        schedule_event_positions = (
            index.schedules.document_event_offsets.index_select(
                0,
                prefix_documents,
            )
            + prefix_ordinals
        )
        event_stage_records = self._integer_record_features(
            index.schedules.event_stages.index_select(
                0,
                schedule_event_positions,
            ),
            prefix_ordinals,
            _EVENT_STAGE_RECORD_ROLE,
        )
        event_axis_records = self._integer_record_features(
            index.schedules.event_axis_ids.index_select(
                0,
                schedule_event_positions,
            ),
            prefix_ordinals,
            _EVENT_AXIS_RECORD_ROLE,
        )
        event_axis_digit_records = self._integer_record_features(
            index.schedules.event_axis_digit_ordinals.index_select(
                0,
                schedule_event_positions,
            ),
            prefix_ordinals,
            _EVENT_AXIS_DIGIT_RECORD_ROLE,
        )
        event_radix_records = self._integer_record_features(
            index.schedules.event_radices.index_select(
                0,
                schedule_event_positions,
            ),
            prefix_ordinals,
            _EVENT_RADIX_RECORD_ROLE,
        )
        prefix_sum = root_records.new_zeros(root_records.shape).index_add(
            0,
            prefix_field_rows,
            (
                prefix_digit_records
                + event_stage_records
                + event_axis_records
                + event_axis_digit_records
                + event_radix_records
            ),
        )
        record_counts = 2 + temporal_lengths + 5 * prefix_lengths
        embedded = (
            root_records + stage_records + temporal_sum + prefix_sum
        ) * record_counts.to(root_records.dtype).rsqrt()[:, None]
        normalized = self.position_input_norm(
            embedded.to(self.position_input_norm.weight.dtype)
        )
        hidden = self.position_hidden_projection(normalized)
        projected = self.position_output_projection(
            torch.nn.functional.silu(hidden)
        )
        return self.position_output_norm(projected).to(torch.float32)

    def decode(
        self,
        code: HeaderRVQCode,
        field: PackedBasisGraphField,
    ) -> torch.Tensor:
        row_document_ids, _ = basis_graph_field_document_relation(field)
        document_count = code.document_token_offsets.shape[0] - 1
        active_stage_counts = code.document_token_offsets.diff()
        stages = torch.arange(
            self.config.stage_count,
            dtype=torch.int64,
            device=code.token_ids.device,
        )
        active_tokens = stages[None, :].lt(active_stage_counts[:, None])
        sentinel = code.token_ids.shape[0]
        token_positions = torch.where(
            active_tokens,
            code.document_token_offsets[:-1, None] + stages[None, :],
            torch.full_like(active_tokens, sentinel, dtype=torch.int64),
        )
        padded_ids = torch.cat((code.token_ids, code.token_ids.new_zeros(1)))
        ids = padded_ids.index_select(0, token_positions.reshape(-1)).reshape(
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
        features = self._field_features(field)
        output = self.base_field[None].expand(field.values.shape[0], -1)
        for stage in range(self.config.stage_count):
            selected = decoder_rows[:, stage].index_select(
                0,
                row_document_ids,
            )
            contribution = torch.einsum(
                "re,rce->rc",
                features,
                selected,
            ) + biases[:, stage].index_select(0, row_document_ids)
            active = active_stage_counts.index_select(
                0,
                row_document_ids,
            ).gt(stage)
            output = output + contribution * active[:, None].to(
                contribution.dtype
            )
        return output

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
        reconstruction = self.decode(code, field)
        source = field.values.float()
        field_scale = source.detach().square().mean().clamp_min(1.0)
        field_fit_loss = (
            (reconstruction - source.detach()).square().mean()
            + 0.25
            * (reconstruction.detach() - source).square().mean()
        ) / field_scale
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


__all__ = [
    "HeaderRVQCode",
    "HeaderRVQConfig",
    "HeaderRVQEncoding",
    "HeaderResidualFSQ",
]
