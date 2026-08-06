"""Exact sparse RVQ transport for existing epsilon/ZTP mask operands.

The epsilon/ZTP predictor and its categorical likelihood are outside this
module and remain unchanged.  This module receives the predictor's existing
hard or sampled 16-way decisions.  Zero decisions create no route event.
Every nonzero event records only its gap from the preceding live Morton row
and its exact four-bit successor mask.

Several events are grouped into one finite vector. Learned residual codebook
atoms are snapped to that vector's binary grid. Only nonzero factorized-FSQ
residual words are emitted as coordinate/value exceptions. Public token IDs
therefore decode bijectively to the sparse route program, and learned atoms
can actually shorten the program rather than preceding a fixed-size residual.

The same decoded program has two consumers.  Its reconstructed source indices
select the coefficient or latent rows that execute, while its packed document
owners and positions are captured by a FlexAttention/DCA ``mask_mod``.  Route
prefix embeddings communicate the identical geometry in-channel.  No dense
support vector, query-by-key mask, or padded document batch is constructed.
"""

from dataclasses import dataclass
from typing import Callable, NamedTuple

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True, slots=True)
class ZTPMaskOperandRVQConfig:
    """Finite sparse-program and learned residual-vocabulary dimensions."""

    events_per_group: int
    index_bits: int
    residual_word_bits: int
    stage_count: int
    codebook_size: int
    hidden_dim: int
    layout: str
    document_latent_dim: int
    exact_residuals: bool


class PackedZTPMaskOperandTokens(NamedTuple):
    """Public route IDs and the selected analysis rows they exactly describe."""

    token_ids: torch.Tensor
    token_document_offsets: torch.Tensor
    selected_source_indices: torch.Tensor
    selected_document_offsets: torch.Tensor
    selected_mask_ids: torch.Tensor
    codebook_fit_loss: torch.Tensor


class ZTPMaskModOperands(NamedTuple):
    """Compact operands shared by row selection and attention-mask lowering."""

    document_ids: torch.Tensor
    document_offsets: torch.Tensor
    positions: torch.Tensor
    successor_mask_ids: torch.Tensor
    selected_source_indices: torch.Tensor


def _packed_document_ids(document_offsets: torch.Tensor) -> torch.Tensor:
    counts = document_offsets.diff().to(torch.int64)
    return torch.repeat_interleave(
        torch.arange(
            counts.shape[0],
            dtype=torch.int64,
            device=document_offsets.device,
        ),
        counts,
    )


def _offsets_from_document_ids(
    document_ids: torch.Tensor,
    document_count: int,
) -> torch.Tensor:
    counts = torch.zeros(
        document_count,
        dtype=torch.int64,
        device=document_ids.device,
    ).index_add(
        0,
        document_ids,
        torch.ones_like(document_ids, dtype=torch.int64),
    )
    return torch.cat((counts.new_zeros(1), counts.cumsum(0)))


def _packed_group_layout(
    event_document_offsets: torch.Tensor,
    events_per_group: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    event_counts = event_document_offsets.diff().to(torch.int64)
    group_counts = torch.div(
        event_counts + events_per_group - 1,
        events_per_group,
        rounding_mode="floor",
    )
    group_offsets = torch.cat(
        (
            group_counts.new_zeros(1),
            group_counts.cumsum(0),
        )
    )
    group_document_ids = torch.repeat_interleave(
        torch.arange(
            group_counts.shape[0],
            dtype=torch.int64,
            device=event_document_offsets.device,
        ),
        group_counts,
    )
    event_document_ids = _packed_document_ids(event_document_offsets)
    local_ordinals = torch.arange(
        event_document_ids.shape[0],
        dtype=torch.int64,
        device=event_document_offsets.device,
    ) - event_document_offsets[:-1].index_select(0, event_document_ids)
    group_ids = group_offsets.index_select(0, event_document_ids) + torch.div(
        local_ordinals,
        events_per_group,
        rounding_mode="floor",
    )
    within_group = local_ordinals.remainder(events_per_group)
    return group_document_ids, group_offsets, group_ids, within_group


def _selected_gap_program(
    mask_ids: torch.Tensor,
    document_offsets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Select live ZTP events and delta-code their within-document ordinals."""

    source_document_ids = _packed_document_ids(document_offsets)
    selected_source_indices = torch.where(mask_ids.ne(0))[0]
    selected_document_ids = source_document_ids.index_select(
        0,
        selected_source_indices,
    )
    selected_offsets = _offsets_from_document_ids(
        selected_document_ids,
        document_offsets.shape[0] - 1,
    )
    local_ordinals = selected_source_indices - document_offsets[:-1].index_select(
        0,
        selected_document_ids,
    )
    previous = local_ordinals.roll(1)
    document_starts = torch.cat(
        (
            torch.ones_like(selected_document_ids[:1], dtype=torch.bool),
            selected_document_ids[1:].ne(selected_document_ids[:-1]),
        )
    )
    previous = torch.where(document_starts, -1, previous)
    gaps = local_ordinals - previous - 1
    return (
        selected_source_indices,
        selected_offsets,
        gaps,
        mask_ids.index_select(0, selected_source_indices).to(torch.int64),
    )


def _integer_bits(values: torch.Tensor, bit_count: int) -> torch.Tensor:
    shifts = torch.arange(
        bit_count,
        dtype=torch.int64,
        device=values.device,
    )
    return values.unsqueeze(-1).bitwise_right_shift(shifts).bitwise_and(1)


def _bits_integer(bits: torch.Tensor) -> torch.Tensor:
    weights = torch.ones(
        bits.shape[-1],
        dtype=torch.int64,
        device=bits.device,
    ).bitwise_left_shift(
        torch.arange(
            bits.shape[-1],
            dtype=torch.int64,
            device=bits.device,
        )
    )
    return (bits.to(torch.int64) * weights).sum(dim=-1)


def _xor_probability(
    left: torch.Tensor,
    right: torch.Tensor,
) -> torch.Tensor:
    """Continuous extension of XOR, exact at finite binary vertices."""

    return left + right - 2.0 * left * right


class ZTPMaskOperandRVQ(nn.Module):
    """RVQ/FSQ codec for sparse Morton-gap and successor-mask programs."""

    def __init__(
        self,
        config: ZTPMaskOperandRVQConfig,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        event_bits = config.index_bits + 4
        vector_bits = config.events_per_group * event_bits
        residual_word_count = (
            vector_bits + config.residual_word_bits - 1
        ) // config.residual_word_bits
        padded_bits = residual_word_count * config.residual_word_bits
        self.atom_logits = nn.Parameter(
            torch.empty(
                config.stage_count,
                config.codebook_size,
                config.events_per_group,
                event_bits,
                device=device,
                dtype=torch.float32,
            )
        )
        nn.init.normal_(self.atom_logits, mean=0.0, std=0.5)
        self.analysis_atom_embeddings = nn.Parameter(
            torch.empty(
                config.stage_count,
                config.codebook_size,
                config.hidden_dim,
                device=device,
                dtype=dtype,
            )
        )
        self.synthesis_atom_embeddings = nn.Parameter(
            torch.empty_like(self.analysis_atom_embeddings)
        )
        self.analysis_residual_embeddings = nn.Parameter(
            torch.empty(
                padded_bits,
                2,
                config.hidden_dim,
                device=device,
                dtype=dtype,
            )
        )
        self.synthesis_residual_embeddings = nn.Parameter(
            torch.empty_like(self.analysis_residual_embeddings)
        )
        for parameter in (
            self.analysis_atom_embeddings,
            self.synthesis_atom_embeddings,
            self.analysis_residual_embeddings,
            self.synthesis_residual_embeddings,
        ):
            nn.init.normal_(
                parameter,
                mean=0.0,
                std=config.hidden_dim**-0.5,
            )
        self.config = config
        self.event_bits = event_bits
        self.vector_bits = vector_bits
        self.residual_word_count = residual_word_count
        self.padded_bits = padded_bits
        self.residual_token_base = config.stage_count * config.codebook_size
        self.residual_word_radix = 1 << config.residual_word_bits

    def _group_program(
        self,
        gaps: torch.Tensor,
        mask_ids: torch.Tensor,
        event_document_offsets: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        group_document_ids, _group_offsets, group_ids, within_group = (
            _packed_group_layout(
                event_document_offsets,
                self.config.events_per_group,
            )
        )
        events = torch.cat(
            (
                _integer_bits(gaps, self.config.index_bits),
                _integer_bits(mask_ids, 4),
            ),
            dim=-1,
        )
        grouped = torch.zeros(
            group_document_ids.shape[0],
            self.config.events_per_group,
            self.event_bits,
            dtype=torch.int64,
            device=gaps.device,
        ).index_put((group_ids, within_group), events)
        validity = torch.zeros(
            group_document_ids.shape[0],
            self.config.events_per_group,
            dtype=torch.bool,
            device=gaps.device,
        ).index_put(
            (group_ids, within_group),
            torch.ones_like(group_ids, dtype=torch.bool),
        )
        return grouped.to(torch.bool), validity, group_document_ids

    def _rvq(
        self,
        target: torch.Tensor,
        validity: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        valid_bits = validity.unsqueeze(-1).expand_as(target)
        residual = target
        reconstructed = torch.zeros_like(target, dtype=torch.float32)
        stage_ids = []
        fit_terms = []
        for stage in range(self.config.stage_count):
            hard_atoms = self.atom_logits[stage].ge(0.0)
            distances = (
                residual[:, None]
                .logical_xor(hard_atoms[None])
                .logical_and(valid_bits[:, None])
                .sum(dim=(-1, -2))
            )
            atom_ids = distances.argmin(dim=-1)
            selected_logits = self.atom_logits[stage].index_select(
                0,
                atom_ids,
            )
            selected_hard = selected_logits.ge(0.0)
            probability = selected_logits.sigmoid()
            selected_ste = (
                selected_hard.to(probability.dtype)
                + probability
                - probability.detach()
            )
            reconstructed = _xor_probability(reconstructed, selected_ste)
            fit_terms.append(
                (
                    F.binary_cross_entropy_with_logits(
                        selected_logits,
                        residual.to(selected_logits.dtype),
                        reduction="none",
                    )
                    * valid_bits.to(selected_logits.dtype)
                ).sum()
                / valid_bits.sum().clamp_min(1)
            )
            residual = residual.logical_xor(selected_hard)
            stage_ids.append(atom_ids)
        residual_probability = _xor_probability(
            reconstructed,
            target.to(reconstructed.dtype),
        ) * valid_bits.to(reconstructed.dtype)
        padded_residual_probability = F.pad(
            residual_probability.reshape(
                residual_probability.shape[0],
                self.vector_bits,
            ),
            (0, self.padded_bits - self.vector_bits),
        ).reshape(
            residual_probability.shape[0],
            self.residual_word_count,
            self.config.residual_word_bits,
        )
        expected_residual_words = (
            1.0 - (1.0 - padded_residual_probability).prod(dim=-1)
        ).sum() / reconstructed.new_ones(
            reconstructed.shape[0]
        ).sum().clamp_min(1)
        reconstructed = _xor_probability(
            reconstructed,
            residual.to(reconstructed.dtype),
        )
        return (
            torch.stack(tuple(stage_ids), dim=-1),
            residual,
            torch.stack(tuple(fit_terms)).mean()
            + expected_residual_words
            + (
                (
                    reconstructed - target.to(reconstructed.dtype)
                ).square()
                * valid_bits.to(reconstructed.dtype)
            ).sum()
            / valid_bits.sum().clamp_min(1),
        )

    def _residual_words(self, residual: torch.Tensor) -> torch.Tensor:
        flat = residual.reshape(residual.shape[0], self.vector_bits)
        padded = F.pad(flat, (0, self.padded_bits - self.vector_bits))
        words = padded.reshape(
            residual.shape[0],
            self.residual_word_count,
            self.config.residual_word_bits,
        )
        return _bits_integer(words)

    def _residual_bits(self, word_ids: torch.Tensor) -> torch.Tensor:
        words = _integer_bits(
            word_ids,
            self.config.residual_word_bits,
        )
        return words.reshape(word_ids.shape[0], self.padded_bits)[
            :, : self.vector_bits
        ].reshape(
            word_ids.shape[0],
            self.config.events_per_group,
            self.event_bits,
        ).to(torch.bool)

    def _token_stream(
        self,
        stage_ids: torch.Tensor,
        residual_words: torch.Tensor,
        group_document_ids: torch.Tensor,
        document_count: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Interleave RVQ stages with sparse exact FSQ exceptions."""

        residual_group_ids, residual_word_indices = torch.where(
            residual_words.ne(0)
        )
        residual_values = residual_words[
            residual_group_ids,
            residual_word_indices,
        ]
        residual_counts = torch.zeros(
            stage_ids.shape[0],
            dtype=torch.int64,
            device=stage_ids.device,
        ).index_add(
            0,
            residual_group_ids,
            torch.ones_like(residual_group_ids),
        )
        group_token_counts = residual_counts + self.config.stage_count
        group_token_offsets = torch.cat(
            (
                group_token_counts.new_zeros(1),
                group_token_counts.cumsum(0),
            )
        )
        token_ids = torch.empty(
            stage_ids.numel() + residual_values.shape[0],
            dtype=torch.int64,
            device=stage_ids.device,
        )
        stages = torch.arange(
            self.config.stage_count,
            dtype=torch.int64,
            device=stage_ids.device,
        )
        stage_positions = (
            group_token_offsets[:-1, None] + stages[None, :]
        )
        token_ids.index_copy_(
            0,
            stage_positions.reshape(-1),
            (
                stage_ids + stages[None, :] * self.config.codebook_size
            ).reshape(-1),
        )
        residual_offsets = torch.cat(
            (residual_counts.new_zeros(1), residual_counts.cumsum(0))
        )
        residual_ordinals = torch.arange(
            residual_values.shape[0],
            dtype=torch.int64,
            device=stage_ids.device,
        ) - residual_offsets[:-1].index_select(0, residual_group_ids)
        residual_positions = (
            group_token_offsets.index_select(0, residual_group_ids)
            + self.config.stage_count
            + residual_ordinals
        )
        token_ids.index_copy_(
            0,
            residual_positions,
            self.residual_token_base
            + residual_word_indices * (self.residual_word_radix - 1)
            + residual_values
            - 1,
        )
        document_token_counts = torch.zeros(
            document_count,
            dtype=torch.int64,
            device=stage_ids.device,
        ).index_add(
            0,
            group_document_ids,
            group_token_counts,
        )
        return token_ids, torch.cat(
            (
                document_token_counts.new_zeros(1),
                document_token_counts.cumsum(0),
            )
        )

    def encode_selection(
        self,
        selected_source_indices: torch.Tensor,
        selected_document_offsets: torch.Tensor,
        selected_mask_ids: torch.Tensor,
        source_document_offsets: torch.Tensor,
    ) -> PackedZTPMaskOperandTokens:
        """Tokenize an already sampled packed nonempty ZTP subsequence."""

        selected_document_ids = _packed_document_ids(
            selected_document_offsets
        )
        local_ordinals = selected_source_indices - (
            source_document_offsets[:-1].index_select(
                0,
                selected_document_ids,
            )
        )
        previous = local_ordinals.roll(1)
        document_starts = torch.cat(
            (
                torch.ones_like(
                    selected_document_ids[:1],
                    dtype=torch.bool,
                ),
                selected_document_ids[1:].ne(
                    selected_document_ids[:-1]
                ),
            )
        )
        gaps = local_ordinals - torch.where(
            document_starts,
            -1,
            previous,
        ) - 1
        grouped, validity, group_document_ids = self._group_program(
            gaps,
            selected_mask_ids,
            selected_document_offsets,
        )
        stage_ids, residual, fit_loss = self._rvq(grouped, validity)
        token_ids, token_document_offsets = self._token_stream(
            stage_ids,
            self._residual_words(residual),
            group_document_ids,
            source_document_offsets.shape[0] - 1,
        )
        return PackedZTPMaskOperandTokens(
            token_ids=token_ids,
            token_document_offsets=token_document_offsets,
            selected_source_indices=selected_source_indices,
            selected_document_offsets=selected_document_offsets,
            selected_mask_ids=selected_mask_ids,
            codebook_fit_loss=fit_loss,
        )

    def encode(
        self,
        mask_ids: torch.Tensor,
        mask_document_offsets: torch.Tensor,
    ) -> PackedZTPMaskOperandTokens:
        """Tokenize sampled ZTP topology without changing its categorical law."""

        (
            selected_source_indices,
            selected_offsets,
            _gaps,
            selected_masks,
        ) = _selected_gap_program(mask_ids, mask_document_offsets)
        return self.encode_selection(
            selected_source_indices,
            selected_offsets,
            selected_masks,
            mask_document_offsets,
        )

    def _decode_group_bits(
        self,
        token_ids: torch.Tensor,
        token_document_offsets: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        stage_token = token_ids.lt(self.residual_token_base)
        stage_indices = torch.div(
            token_ids,
            self.config.codebook_size,
            rounding_mode="floor",
        )
        group_starts = stage_token.logical_and(stage_indices.eq(0))
        token_group_ids = group_starts.cumsum(0) - 1
        token_document_ids = _packed_document_ids(token_document_offsets)
        group_document_ids = token_document_ids[group_starts]
        stage_ids = torch.zeros(
            group_document_ids.shape[0],
            self.config.stage_count,
            dtype=torch.int64,
            device=token_ids.device,
        ).index_put(
            (
                token_group_ids[stage_token],
                stage_indices[stage_token],
            ),
            token_ids[stage_token].remainder(self.config.codebook_size),
        )
        bits = torch.zeros(
            group_document_ids.shape[0],
            self.config.events_per_group,
            self.event_bits,
            dtype=torch.bool,
            device=token_ids.device,
        )
        for stage in range(self.config.stage_count):
            bits = bits.logical_xor(
                self.atom_logits[stage].ge(0.0).index_select(
                    0,
                    stage_ids[:, stage],
                )
            )
        residual_token = stage_token.logical_not()
        residual_payload = (
            token_ids[residual_token] - self.residual_token_base
        )
        residual_word_indices = torch.div(
            residual_payload,
            self.residual_word_radix - 1,
            rounding_mode="floor",
        )
        residual_words = torch.zeros(
            group_document_ids.shape[0],
            self.residual_word_count,
            dtype=torch.int64,
            device=token_ids.device,
        ).index_put(
            (
                token_group_ids[residual_token],
                residual_word_indices,
            ),
            residual_payload.remainder(self.residual_word_radix - 1) + 1,
        )
        return (
            bits.logical_xor(self._residual_bits(residual_words)),
            group_document_ids,
        )

    def decode_operands(
        self,
        token_ids: torch.Tensor,
        token_document_offsets: torch.Tensor,
        candidate_document_offsets: torch.Tensor,
        candidate_positions: torch.Tensor,
    ) -> ZTPMaskModOperands:
        """Unembed IDs into the rows selected by their own mask-mod program."""

        grouped, group_document_ids = self._decode_group_bits(
            token_ids,
            token_document_offsets,
        )
        gaps = _bits_integer(grouped[:, :, : self.config.index_bits])
        masks = _bits_integer(grouped[:, :, self.config.index_bits :])
        event_document_ids = group_document_ids.repeat_interleave(
            self.config.events_per_group
        )
        flat_masks = masks.reshape(-1)
        flat_gaps = gaps.reshape(-1)
        live = flat_masks.ne(0)
        event_document_ids = event_document_ids[live]
        flat_masks = flat_masks[live]
        flat_gaps = flat_gaps[live]
        event_offsets = _offsets_from_document_ids(
            event_document_ids,
            candidate_document_offsets.shape[0] - 1,
        )
        steps = flat_gaps + 1
        cumulative = steps.cumsum(0)
        prefix = torch.cat((cumulative.new_zeros(1), cumulative))
        baselines = prefix.index_select(0, event_offsets[:-1])
        local_ordinals = cumulative - baselines.index_select(
            0,
            event_document_ids,
        ) - 1
        selected_source_indices = (
            candidate_document_offsets[:-1].index_select(
                0,
                event_document_ids,
            )
            + local_ordinals
        )
        return ZTPMaskModOperands(
            document_ids=event_document_ids,
            document_offsets=event_offsets,
            positions=candidate_positions.index_select(
                0,
                selected_source_indices,
            ),
            successor_mask_ids=flat_masks,
            selected_source_indices=selected_source_indices,
        )

    def _embed_tokens(
        self,
        token_ids: torch.Tensor,
        atom_embeddings: torch.Tensor,
        residual_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        stage_token = token_ids.lt(self.residual_token_base)
        stage_indices = torch.div(
            token_ids[stage_token],
            self.config.codebook_size,
            rounding_mode="floor",
        )
        values = atom_embeddings.new_empty(
            token_ids.shape[0],
            self.config.hidden_dim,
        )
        values[stage_token] = atom_embeddings[
            stage_indices,
            token_ids[stage_token].remainder(self.config.codebook_size),
        ]
        residual_token = stage_token.logical_not()
        residual_payload = (
            token_ids[residual_token] - self.residual_token_base
        )
        residual_word_indices = torch.div(
            residual_payload,
            self.residual_word_radix - 1,
            rounding_mode="floor",
        )
        residual_words = (
            residual_payload.remainder(self.residual_word_radix - 1) + 1
        )
        residual_bits = _integer_bits(
            residual_words,
            self.config.residual_word_bits,
        )
        coordinates = (
            residual_word_indices[:, None] * self.config.residual_word_bits
            + torch.arange(
                self.config.residual_word_bits,
                dtype=torch.int64,
                device=token_ids.device,
            )[None, :]
        )
        residual_values = residual_embeddings[
            coordinates,
            residual_bits,
        ].sum(dim=1) * (self.config.residual_word_bits**-0.5)
        values[residual_token] = residual_values
        return values

    def embed_analysis(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Embed route IDs as an encoder-visible literal prefix."""

        return self._embed_tokens(
            token_ids,
            self.analysis_atom_embeddings,
            self.analysis_residual_embeddings,
        )

    def embed_synthesis(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Embed the same route IDs as a decoder-visible literal prefix."""

        return self._embed_tokens(
            token_ids,
            self.synthesis_atom_embeddings,
            self.synthesis_residual_embeddings,
        )


def ztp_causal_mask_mod(
    operands: ZTPMaskModOperands,
) -> Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]:
    """Define packed causal legality directly from decoded route operands."""

    documents = operands.document_ids
    positions = operands.positions

    def mask_mod(b, h, q_idx, kv_idx):  # noqa: ARG001
        query_document = documents[q_idx]
        key_document = documents[kv_idx]
        return (
            query_document.eq(key_document)
            & query_document.ge(0)
            & positions[kv_idx].le(positions[q_idx])
        )

    mask_mod._dc_batch_indexed_data_mask = False  # type: ignore[attr-defined]
    return mask_mod


def selected_probability_logit_bias(
    live_probabilities: torch.Tensor,
    selected_source_indices: torch.Tensor,
) -> torch.Tensor:
    """DSA-style hard-forward surrogate on the selected attention rows."""

    selected = live_probabilities.index_select(0, selected_source_indices)
    return selected - selected.detach()


__all__ = [
    "PackedZTPMaskOperandTokens",
    "ZTPMaskModOperands",
    "ZTPMaskOperandRVQ",
    "ZTPMaskOperandRVQConfig",
    "selected_probability_logit_bias",
    "ztp_causal_mask_mod",
]
