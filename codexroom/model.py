import dataclasses

import torch
import torch.nn.functional as F

from .blocks import CausalStack, CrossReadout, norm
from .layouts import BOS_MAP
from .likelihoods import (
    GaussianHead,
    GaussianPrediction,
    categorical_bits,
    gaussian_bits,
)
from .masks import PAD_DOC
from .position import MortonTreePosition
from .quantizer import SimVQ, SimVQOutput


def _sum_by_doc(values, docs, count):
    out = values.new_zeros(count)
    return out.scatter_add(0, docs, values)


@dataclasses.dataclass(frozen=True)
class LossColumns:
    encoder_bits: torch.Tensor
    rate_bits: torch.Tensor
    decoder_bits: torch.Tensor
    encoder_bits_by_doc: torch.Tensor
    rate_bits_by_doc: torch.Tensor
    decoder_bits_by_doc: torch.Tensor
    render_mse: torch.Tensor
    simvq_codebook_loss: torch.Tensor

    @property
    def transmitted_bits(self):
        return self.rate_bits + self.decoder_bits

    @property
    def transmitted_bits_by_doc(self):
        return self.rate_bits_by_doc + self.decoder_bits_by_doc


@dataclasses.dataclass(frozen=True)
class CodecOutput:
    losses: LossColumns
    ids: torch.Tensor
    stage_counts: torch.Tensor
    render_mean: torch.Tensor
    encoder_prediction: GaussianPrediction
    decoder_prediction: GaussianPrediction
    quantizer: SimVQOutput
    z_vectors: torch.Tensor
    z_symbol_count: int


class CodexRoomCodec(torch.nn.Module):
    """Three decoder-only likelihoods plus a separate z-only rendering conditional."""

    def __init__(self, spec, k):
        super().__init__()
        self.spec = spec
        self.k = int(k)
        model = int(spec.width.model)
        brick = int(spec.width.brick)
        code = int(spec.codebook.dim)
        tokens = int(spec.codebook.tokens)
        stages = int(spec.codebook.stages)
        init_std = float(spec.init.std)

        self.position = MortonTreePosition(k, model, init_std)

        self.encoder_x_lift = torch.nn.Linear(brick, model, bias=False)
        self.encoder_bos = torch.nn.Parameter(
            torch.randn(model) * init_std)
        self.encoder = CausalStack(spec, int(spec.depth.encoder))
        self.encoder_head = GaussianHead(model, brick, spec.norm.eps)

        self.token_queries = torch.nn.Parameter(
            torch.randn(tokens, model) * init_std)
        self.encoder_readout = CrossReadout(spec)
        self.encoder_token_norm = norm(spec)
        self.to_code = torch.nn.Linear(model, code, bias=False)
        self.quantizer = SimVQ(
            entries=spec.codebook.entries,
            dim=code,
            stages=stages,
            seed=spec.codebook.seed,
            init_std=spec.init.std,
            ignore_index=spec.k.ignore,
        )

        self.token_lift = torch.nn.Linear(code, model, bias=False)
        self.token_position = torch.nn.Parameter(
            torch.randn(tokens, model) * init_std)
        self.stage_position = torch.nn.Parameter(
            torch.randn(stages, model) * init_std)

        self.prior_bos = torch.nn.Parameter(
            torch.randn(model) * init_std)
        self.prior = CausalStack(spec, int(spec.prior.depth))
        self.prior_norm = norm(spec)
        self.prior_head = torch.nn.Linear(
            model, spec.codebook.entries, bias=True)

        self.decoder_x_lift = torch.nn.Linear(brick, model, bias=False)
        self.decoder_x_type = torch.nn.Parameter(
            torch.randn(model) * init_std)
        self.z_type = torch.nn.Parameter(
            torch.randn(model) * init_std)
        self.decoder_bos = torch.nn.Parameter(
            torch.randn(model) * init_std)
        self.decoder = CausalStack(spec, int(spec.depth.decoder))
        self.decoder_head = GaussianHead(model, brick, spec.norm.eps)

        self.render_query = torch.nn.Parameter(
            torch.randn(model) * init_std)
        self.render_bos = torch.nn.Parameter(
            torch.randn(model) * init_std)
        self.render_readout = CrossReadout(spec)
        self.render_norm = norm(spec)
        self.render_head = torch.nn.Linear(model, brick, bias=True)

    def _encoder_inputs(self, packed, layout):
        safe = layout.encoder_x.clamp(min=0)
        real = layout.encoder_x >= 0
        value = self.encoder_x_lift(packed.x[safe])
        value = value + self.position(
            layout.encoder_ordinal,
            layout.encoder_tree_level,
        )
        hidden = torch.where(
            real[:, None], value, torch.zeros_like(value))
        bos = (layout.encoder_x == BOS_MAP) & (
            layout.encoder_doc != PAD_DOC)
        return torch.where(
            bos[:, None], self.encoder_bos[None, :], hidden)

    def _query_inputs(self, layout):
        valid = layout.query_doc != PAD_DOC
        query = self.token_queries[layout.query_ordinal]
        return torch.where(
            valid[:, None], query, torch.zeros_like(query))

    def _z_model_vectors(self, quantized, layout):
        tail = int(layout.query_doc.numel()) - int(layout.query_count)
        z_code = torch.cat([
            quantized,
            torch.zeros(
                tail,
                self.spec.codebook.dim,
                dtype=quantized.dtype,
                device=quantized.device,
            ),
        ], dim=0)
        valid = layout.query_doc != PAD_DOC
        z = self.token_lift(z_code)
        z = z + self.token_position[layout.query_ordinal]
        z = z + self.z_type
        return torch.where(valid[:, None], z, torch.zeros_like(z))

    def _prior_inputs(self, quantized, layout):
        dummy = quantized.stage_quantized.new_zeros(
            1, self.spec.codebook.stages, self.spec.codebook.dim)
        stage_bank = torch.cat([
            quantized.stage_quantized,
            dummy,
        ], dim=0)
        real = layout.prior_source_base >= 0
        base = torch.where(
            real,
            layout.prior_source_base,
            torch.full_like(
                layout.prior_source_base, int(layout.query_count)),
        )
        stage = layout.prior_source_stage.clamp(min=0)
        vector = stage_bank[base, stage]
        value = (
            self.token_lift(vector)
            + self.token_position[
                layout.query_ordinal[base.clamp(
                    max=int(layout.query_doc.numel()) - 1)]]
            + self.stage_position[stage]
        )
        hidden = torch.where(
            real[:, None], value, torch.zeros_like(value))
        bos = (layout.prior_source_base == BOS_MAP) & (
            layout.prior_doc != PAD_DOC)
        return torch.where(
            bos[:, None], self.prior_bos[None, :], hidden)

    def _decoder_inputs(self, packed, layout, z):
        z_source = layout.decoder_z.clamp(min=0)
        x_source = layout.decoder_x.clamp(min=0)
        z_rows = layout.decoder_z >= 0
        z_value = z[z_source]
        x_rows = layout.decoder_x >= 0
        x_value = (
            self.decoder_x_lift(packed.x[x_source])
            + self.position(
                packed.ordinals[x_source],
                packed.tree_levels[x_source],
            )
            + self.decoder_x_type
        )
        hidden = (
            torch.where(
                z_rows[:, None], z_value, torch.zeros_like(z_value))
            + torch.where(
                x_rows[:, None], x_value, torch.zeros_like(x_value))
        )
        return torch.where(
            layout.decoder_bos[:, None],
            self.decoder_bos[None, :],
            hidden,
        )

    def _render_z_inputs(self, z, layout):
        bos = layout.render_z_base == BOS_MAP
        real = layout.render_z_base >= 0
        value = z[layout.render_z_base.clamp(min=0)]
        hidden = torch.where(
            real[:, None], value, torch.zeros_like(value))
        return torch.where(
            bos[:, None], self.render_bos[None, :], hidden)

    def _encoder_loss(self, hidden, packed, layout):
        rows = layout.encoder_prediction_rows
        target_index = layout.encoder_prediction_targets
        conditioned = hidden[rows] + self.position(
            packed.ordinals[target_index],
            packed.tree_levels[target_index],
        )
        prediction = self.encoder_head(conditioned)
        position_bits = gaussian_bits(
            prediction, packed.x[target_index]).sum(dim=-1)
        by_doc = _sum_by_doc(
            position_bits,
            packed.doc_ids[target_index],
            packed.num_documents,
        )
        return prediction, position_bits.sum(), by_doc

    def _prior_loss(self, hidden, packed, layout, quantized):
        rows = layout.prior_prediction_rows
        base = layout.prior_prediction_base
        stage = layout.prior_prediction_stage
        conditioned = (
            hidden[rows]
            + self.token_position[layout.query_ordinal[base]]
            + self.stage_position[stage]
        )
        logits = self.prior_head(self.prior_norm(conditioned))
        target = quantized.ids[base, stage]
        symbol_bits = categorical_bits(logits, target)
        by_doc = _sum_by_doc(
            symbol_bits,
            layout.prior_doc[rows],
            packed.num_documents,
        )
        return symbol_bits.sum(), by_doc

    def _decoder_loss(self, hidden, packed, layout):
        rows = layout.decoder_prediction_rows
        target_index = layout.decoder_prediction_targets
        conditioned = hidden[rows] + self.position(
            packed.ordinals[target_index],
            packed.tree_levels[target_index],
        )
        prediction = self.decoder_head(conditioned)
        position_bits = gaussian_bits(
            prediction, packed.x[target_index]).sum(dim=-1)
        by_doc = _sum_by_doc(
            position_bits,
            packed.doc_ids[target_index],
            packed.num_documents,
        )
        return prediction, position_bits.sum(), by_doc

    def _render(self, packed, layout, masks, z):
        if packed.real_count == 0:
            empty = packed.x[:0]
            return empty, empty.new_zeros(())
        query = self.position(
            packed.ordinals,
            packed.tree_levels,
        ) + self.render_query
        valid = packed.doc_ids != PAD_DOC
        query = torch.where(
            valid[:, None], query, torch.zeros_like(query))
        render_z = self._render_z_inputs(z, layout)
        hidden = self.render_readout(query, render_z, masks.render)
        mean = self.render_head(self.render_norm(hidden))[:packed.real_count]
        mse = F.mse_loss(mean, packed.x[:packed.real_count])
        return mean, mse

    def forward(self, packed, layout, masks):
        if packed.k != self.k:
            raise ValueError(
                f"model was built for k={self.k}, packed fields use k={packed.k}")

        encoder_input = self._encoder_inputs(packed, layout)
        encoder_hidden = self.encoder(
            encoder_input, masks.encoder, layout.encoder_rope)
        encoder_prediction, encoder_bits, encoder_by_doc = self._encoder_loss(
            encoder_hidden, packed, layout)

        if layout.query_count:
            token_query = self._query_inputs(layout)
            token_hidden = self.encoder_readout(
                token_query, encoder_hidden, masks.encoder_readout)
            code_query = self.to_code(
                self.encoder_token_norm(token_hidden[:layout.query_count]))
        else:
            code_query = packed.x.new_empty(
                0, self.spec.codebook.dim)
        stage_counts = layout.query_stage_count[:layout.query_count]
        quantized = self.quantizer(code_query, stage_counts)
        z = self._z_model_vectors(
            quantized.quantized, layout)

        prior_input = self._prior_inputs(
            quantized, layout)
        prior_hidden = self.prior(
            prior_input, masks.prior, layout.prior_rope)
        rate_bits, rate_by_doc = self._prior_loss(
            prior_hidden, packed, layout, quantized)

        decoder_input = self._decoder_inputs(
            packed, layout, z)
        decoder_hidden = self.decoder(
            decoder_input, masks.decoder, layout.decoder_rope)
        decoder_prediction, decoder_bits, decoder_by_doc = self._decoder_loss(
            decoder_hidden, packed, layout)

        render_mean, render_mse = self._render(
            packed, layout, masks, z)
        losses = LossColumns(
            encoder_bits=encoder_bits,
            rate_bits=rate_bits,
            decoder_bits=decoder_bits,
            encoder_bits_by_doc=encoder_by_doc,
            rate_bits_by_doc=rate_by_doc,
            decoder_bits_by_doc=decoder_by_doc,
            render_mse=render_mse,
            simvq_codebook_loss=quantized.codebook_loss,
        )
        return CodecOutput(
            losses=losses,
            ids=quantized.ids,
            stage_counts=stage_counts,
            render_mean=render_mean,
            encoder_prediction=encoder_prediction,
            decoder_prediction=decoder_prediction,
            quantizer=quantized,
            z_vectors=z[:layout.query_count],
            z_symbol_count=layout.z_symbol_count,
        )
