"""Whole-document RVQ transport for epsilon zero-tree routing programs.

Each RVQ token selects one high-dimensional latent atom.  A learned projection
of that atom against Morton-ordinal features synthesizes a successor mask at
every packed row in a document.  The stages add residual contributions to an
entire four-bit successor-mask logit field, so the normal route sequence is a
fixed number of tokens independent of scale count, tree depth, or live-node
count.  Each stage owns a distinct nonlinear Morton-coordinate basis, so the
stages add representational capacity rather than collapsing into one linear
separator.  An optional diagnostic mode can append exact XOR innovations.

Documents remain packed and ragged.  Atom distances are reduced by packed
document IDs; no same-shape document stack or padded topology tensor exists.
"""

import torch
import torch.nn.functional as F
from torch import nn

from .ztp_mask_operand_rvq import (
    PackedZTPMaskOperandTokens,
    ZTPMaskModOperands,
    ZTPMaskOperandRVQConfig,
    _bits_integer,
    _integer_bits,
    _offsets_from_document_ids,
    _packed_document_ids,
    _selected_gap_program,
    _xor_probability,
)


class ZTPDocumentRouteRVQ(nn.Module):
    """RVQ whose codewords project complete packed image-tree programs."""

    def __init__(
        self,
        config: ZTPMaskOperandRVQConfig,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.atom_codes = nn.Parameter(
            torch.empty(
                config.stage_count,
                config.codebook_size,
                4,
                config.document_latent_dim,
                device=device,
                dtype=torch.float32,
            )
        )
        self.atom_biases = nn.Parameter(
            torch.zeros(
                (config.stage_count, config.codebook_size, 4),
                device=device,
                dtype=torch.float32,
            )
        )
        self.document_base_logits = nn.Parameter(
            torch.full(
                (4,),
                -4.0,
                device=device,
                dtype=torch.float32,
            )
        )
        self.position_embeddings = nn.Parameter(
            torch.empty(
                config.stage_count,
                config.index_bits,
                2,
                config.document_latent_dim,
                device=device,
                dtype=torch.float32,
            )
        )
        nn.init.normal_(
            self.atom_codes,
            mean=0.0,
            std=0.02,
        )
        nn.init.normal_(
            self.position_embeddings,
            mean=0.0,
            std=config.document_latent_dim**-0.5,
        )
        self.position_feature_networks = nn.ModuleList(
            nn.Sequential(
                nn.LayerNorm(
                    config.document_latent_dim,
                    device=device,
                    dtype=torch.float32,
                ),
                nn.Linear(
                    config.document_latent_dim,
                    config.document_latent_dim * 2,
                    device=device,
                    dtype=torch.float32,
                ),
                nn.SiLU(),
                nn.Linear(
                    config.document_latent_dim * 2,
                    config.document_latent_dim,
                    device=device,
                    dtype=torch.float32,
                ),
                nn.LayerNorm(
                    config.document_latent_dim,
                    device=device,
                    dtype=torch.float32,
                ),
            )
            for _ in range(config.stage_count)
        )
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
        self.analysis_gap_embeddings = nn.Parameter(
            torch.empty(
                config.index_bits,
                2,
                config.hidden_dim,
                device=device,
                dtype=dtype,
            )
        )
        self.synthesis_gap_embeddings = nn.Parameter(
            torch.empty_like(self.analysis_gap_embeddings)
        )
        self.analysis_mask_embeddings = nn.Parameter(
            torch.empty(15, config.hidden_dim, device=device, dtype=dtype)
        )
        self.synthesis_mask_embeddings = nn.Parameter(
            torch.empty_like(self.analysis_mask_embeddings)
        )
        for parameter in (
            self.analysis_atom_embeddings,
            self.synthesis_atom_embeddings,
            self.analysis_gap_embeddings,
            self.synthesis_gap_embeddings,
            self.analysis_mask_embeddings,
            self.synthesis_mask_embeddings,
        ):
            nn.init.normal_(
                parameter,
                mean=0.0,
                std=config.hidden_dim**-0.5,
            )
        self.config = config
        self.residual_token_base = config.stage_count * config.codebook_size
        self.residual_mask_radix = 15

    @torch.no_grad()
    def initialize_from_masks_(
        self,
        mask_ids: torch.Tensor,
        document_offsets: torch.Tensor,
    ) -> None:
        """Seed whole-document atoms from observed corpus topologies."""

        target_bits = _integer_bits(mask_ids, 4).to(torch.float32)
        bit_probability = target_bits.mean(dim=0).clamp(0.01, 0.99)
        self.document_base_logits.copy_(
            (bit_probability / (1.0 - bit_probability)).log()
        )
        nn.init.normal_(self.atom_codes, mean=0.0, std=1.0e-3)
        nn.init.normal_(self.atom_biases, mean=0.0, std=1.0e-3)
        document_ids = _packed_document_ids(document_offsets)
        local_ordinals = torch.arange(
            mask_ids.shape[0],
            dtype=torch.int64,
            device=mask_ids.device,
        ) - document_offsets[:-1].index_select(0, document_ids)
        prototype_count = min(
            document_offsets.shape[0] - 1,
            self.config.codebook_size,
        )
        target_logits = target_bits * 8.0 - 4.0
        reconstructed_logits = self.document_base_logits[None].expand_as(
            target_logits
        ).clone()
        for stage in range(self.config.stage_count):
            position_features = self._position_features(
                local_ordinals,
                stage,
            )
            for prototype in range(prototype_count):
                rows = document_ids.eq(prototype)
                design = torch.cat(
                    (
                        position_features[rows],
                        position_features.new_ones(
                            (int(rows.sum()), 1)
                        ),
                    ),
                    dim=-1,
                )
                desired = (
                    target_logits[rows] - reconstructed_logits[rows]
                )
                gram = design.transpose(0, 1) @ design
                ridge = design.new_tensor(
                    max(design.shape[0], 1) * 1.0e-2
                )
                solution = torch.linalg.solve(
                    gram
                    + torch.eye(
                        gram.shape[0],
                        device=gram.device,
                        dtype=gram.dtype,
                    )
                    * ridge,
                    design.transpose(0, 1) @ desired,
                )
                self.atom_codes[stage, prototype].copy_(
                    solution[:-1].transpose(0, 1)
                )
                self.atom_biases[stage, prototype].copy_(solution[-1])
                reconstructed_logits[rows] = (
                    reconstructed_logits[rows] + design @ solution
                )

    def _position_features(
        self,
        local_ordinals: torch.Tensor,
        stage: int,
    ) -> torch.Tensor:
        bits = _integer_bits(
            local_ordinals,
            self.config.index_bits,
        )
        coordinates = torch.arange(
            self.config.index_bits,
            dtype=torch.int64,
            device=local_ordinals.device,
        )
        embedded = self.position_embeddings[stage][
            coordinates[None, :],
            bits,
        ].sum(dim=1) * (self.config.index_bits**-0.5)
        return self.position_feature_networks[stage](embedded)

    def _candidate_logits(
        self,
        stage: int,
        position_features: torch.Tensor,
    ) -> torch.Tensor:
        return torch.einsum(
            "nd,kbd->nkb",
            position_features,
            self.atom_codes[stage],
        ) + self.atom_biases[stage][None]

    def _packed_program(
        self,
        selected_source_indices: torch.Tensor,
        selected_mask_ids: torch.Tensor,
        source_document_offsets: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        document_ids = _packed_document_ids(source_document_offsets)
        local_ordinals = torch.arange(
            document_ids.shape[0],
            dtype=torch.int64,
            device=document_ids.device,
        ) - source_document_offsets[:-1].index_select(0, document_ids)
        masks = torch.zeros_like(document_ids).index_copy(
            0,
            selected_source_indices,
            selected_mask_ids.to(torch.int64),
        )
        return masks, document_ids, local_ordinals

    def _rvq(
        self,
        mask_ids: torch.Tensor,
        document_ids: torch.Tensor,
        local_ordinals: torch.Tensor,
        document_count: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        target = _integer_bits(mask_ids, 4).to(torch.bool)
        reconstructed_logits = self.document_base_logits[None].expand(
            target.shape[0],
            4,
        )
        stage_ids = []
        fit_terms = []
        for stage in range(self.config.stage_count):
            position_features = self._position_features(
                local_ordinals,
                stage,
            )
            candidate_logits = self._candidate_logits(
                stage,
                position_features,
            )
            row_distances = F.binary_cross_entropy_with_logits(
                reconstructed_logits[:, None] + candidate_logits,
                target[:, None].expand_as(candidate_logits).to(
                    candidate_logits.dtype
                ),
                reduction="none",
            ).sum(dim=-1)
            document_distances = row_distances.new_zeros(
                document_count,
                self.config.codebook_size,
            ).index_add(0, document_ids, row_distances)
            atom_ids = document_distances.argmin(dim=-1)
            row_atom_ids = atom_ids.index_select(0, document_ids)
            selected_codes = self.atom_codes[stage].index_select(
                0,
                row_atom_ids,
            )
            selected_contribution = torch.einsum(
                "nd,nbd->nb",
                position_features,
                selected_codes,
            ) + self.atom_biases[stage].index_select(0, row_atom_ids)
            reconstructed_logits = (
                reconstructed_logits + selected_contribution
            )
            fit_terms.append(
                F.binary_cross_entropy_with_logits(
                    reconstructed_logits,
                    target.to(reconstructed_logits.dtype),
                )
            )
            stage_ids.append(atom_ids)
        reconstructed_probability = reconstructed_logits.sigmoid()
        mismatch_probability = _xor_probability(
            reconstructed_probability,
            target.to(reconstructed_probability.dtype),
        )
        expected_exception_rows = (
            1.0 - (1.0 - mismatch_probability).prod(dim=-1)
        ).sum() / reconstructed_probability.new_tensor(
            document_count
        ).clamp_min(1)
        residual = target.logical_xor(reconstructed_logits.ge(0.0))
        return (
            torch.stack(tuple(stage_ids), dim=-1),
            residual,
            torch.stack(tuple(fit_terms)).mean() + expected_exception_rows,
        )

    def _token_stream(
        self,
        stage_ids: torch.Tensor,
        residual: torch.Tensor,
        document_ids: torch.Tensor,
        local_ordinals: torch.Tensor,
        document_count: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.config.exact_residuals:
            stages = torch.arange(
                self.config.stage_count,
                dtype=torch.int64,
                device=stage_ids.device,
            )
            token_ids = (
                stage_ids + stages[None, :] * self.config.codebook_size
            ).reshape(-1)
            token_offsets = torch.arange(
                document_count + 1,
                dtype=torch.int64,
                device=stage_ids.device,
            ) * self.config.stage_count
            return token_ids, token_offsets
        residual_mask_ids = _bits_integer(residual)
        exception_rows = torch.where(residual_mask_ids.ne(0))[0]
        exception_document_ids = document_ids.index_select(0, exception_rows)
        exception_local_ordinals = local_ordinals.index_select(0, exception_rows)
        exception_masks = residual_mask_ids.index_select(0, exception_rows)
        exception_offsets = _offsets_from_document_ids(
            exception_document_ids,
            document_count,
        )
        previous = exception_local_ordinals.roll(1)
        starts = torch.cat(
            (
                torch.ones_like(exception_document_ids[:1], dtype=torch.bool),
                exception_document_ids[1:].ne(exception_document_ids[:-1]),
            )
        )
        gaps = exception_local_ordinals - torch.where(starts, -1, previous) - 1
        exception_counts = exception_offsets.diff()
        token_counts = exception_counts + self.config.stage_count
        token_offsets = torch.cat(
            (token_counts.new_zeros(1), token_counts.cumsum(0))
        )
        token_ids = torch.empty(
            stage_ids.numel() + exception_rows.shape[0],
            dtype=torch.int64,
            device=stage_ids.device,
        )
        stages = torch.arange(
            self.config.stage_count,
            dtype=torch.int64,
            device=stage_ids.device,
        )
        stage_positions = token_offsets[:-1, None] + stages[None, :]
        token_ids.index_copy_(
            0,
            stage_positions.reshape(-1),
            (
                stage_ids + stages[None, :] * self.config.codebook_size
            ).reshape(-1),
        )
        exception_ordinals = torch.arange(
            exception_rows.shape[0],
            dtype=torch.int64,
            device=stage_ids.device,
        ) - exception_offsets[:-1].index_select(0, exception_document_ids)
        exception_positions = (
            token_offsets[:-1].index_select(0, exception_document_ids)
            + self.config.stage_count
            + exception_ordinals
        )
        token_ids.index_copy_(
            0,
            exception_positions,
            self.residual_token_base
            + gaps * self.residual_mask_radix
            + exception_masks
            - 1,
        )
        return token_ids, token_offsets

    def _projected_masks(
        self,
        stage_ids: torch.Tensor,
        source_document_offsets: torch.Tensor,
    ) -> torch.Tensor:
        document_ids = _packed_document_ids(source_document_offsets)
        local_ordinals = torch.arange(
            document_ids.shape[0],
            dtype=torch.int64,
            device=document_ids.device,
        ) - source_document_offsets[:-1].index_select(0, document_ids)
        logits = self.document_base_logits[None].expand(
            document_ids.shape[0],
            4,
        )
        for stage in range(self.config.stage_count):
            position_features = self._position_features(
                local_ordinals,
                stage,
            )
            row_atom_ids = stage_ids[:, stage].index_select(
                0,
                document_ids,
            )
            logits = logits + (
                torch.einsum(
                    "nd,nbd->nb",
                    position_features,
                    self.atom_codes[stage].index_select(0, row_atom_ids),
                )
                + self.atom_biases[stage].index_select(0, row_atom_ids)
            )
        return _bits_integer(logits.ge(0.0))

    def encode_selection(
        self,
        selected_source_indices: torch.Tensor,
        selected_document_offsets: torch.Tensor,
        selected_mask_ids: torch.Tensor,
        source_document_offsets: torch.Tensor,
    ) -> PackedZTPMaskOperandTokens:
        """Encode one sampled topology with document-global RVQ stages."""

        masks, document_ids, local_ordinals = self._packed_program(
            selected_source_indices,
            selected_mask_ids,
            source_document_offsets,
        )
        stage_ids, residual, fit_loss = self._rvq(
            masks,
            document_ids,
            local_ordinals,
            source_document_offsets.shape[0] - 1,
        )
        token_ids, token_offsets = self._token_stream(
            stage_ids,
            residual,
            document_ids,
            local_ordinals,
            source_document_offsets.shape[0] - 1,
        )
        if self.config.exact_residuals:
            routed_source_indices = selected_source_indices
            routed_document_offsets = selected_document_offsets
            routed_mask_ids = selected_mask_ids
        else:
            projected_mask_ids = self._projected_masks(
                stage_ids,
                source_document_offsets,
            )
            routed_source_indices = torch.where(
                projected_mask_ids.ne(0)
            )[0]
            projected_document_ids = _packed_document_ids(
                source_document_offsets
            ).index_select(0, routed_source_indices)
            routed_document_offsets = _offsets_from_document_ids(
                projected_document_ids,
                source_document_offsets.shape[0] - 1,
            )
            routed_mask_ids = projected_mask_ids.index_select(
                0,
                routed_source_indices,
            )
        return PackedZTPMaskOperandTokens(
            token_ids=token_ids,
            token_document_offsets=token_offsets,
            selected_source_indices=routed_source_indices,
            selected_document_offsets=routed_document_offsets,
            selected_mask_ids=routed_mask_ids,
            codebook_fit_loss=fit_loss,
        )

    def encode(
        self,
        mask_ids: torch.Tensor,
        mask_document_offsets: torch.Tensor,
    ) -> PackedZTPMaskOperandTokens:
        selected, offsets, _gaps, masks = _selected_gap_program(
            mask_ids,
            mask_document_offsets,
        )
        return self.encode_selection(
            selected,
            offsets,
            masks,
            mask_document_offsets,
        )

    def decode_operands(
        self,
        token_ids: torch.Tensor,
        token_document_offsets: torch.Tensor,
        candidate_document_offsets: torch.Tensor,
        candidate_positions: torch.Tensor,
    ) -> ZTPMaskModOperands:
        document_ids = _packed_document_ids(candidate_document_offsets)
        local_ordinals = torch.arange(
            document_ids.shape[0],
            dtype=torch.int64,
            device=document_ids.device,
        ) - candidate_document_offsets[:-1].index_select(0, document_ids)
        token_document_ids = _packed_document_ids(token_document_offsets)
        token_local_ordinals = torch.arange(
            token_ids.shape[0],
            dtype=torch.int64,
            device=token_ids.device,
        ) - token_document_offsets[:-1].index_select(0, token_document_ids)
        stage_token = token_local_ordinals.lt(self.config.stage_count)
        stage_ids = torch.zeros(
            token_document_offsets.shape[0] - 1,
            self.config.stage_count,
            dtype=torch.int64,
            device=token_ids.device,
        ).index_put(
            (
                token_document_ids[stage_token],
                token_local_ordinals[stage_token],
            ),
            token_ids[stage_token].remainder(self.config.codebook_size),
        )
        logits = self.document_base_logits[None].expand(
            document_ids.shape[0],
            4,
        )
        for stage in range(self.config.stage_count):
            position_features = self._position_features(
                local_ordinals,
                stage,
            )
            row_atom_ids = stage_ids[:, stage].index_select(
                0,
                document_ids,
            )
            logits = logits + (
                torch.einsum(
                    "nd,nbd->nb",
                    position_features,
                    self.atom_codes[stage].index_select(
                        0,
                        row_atom_ids,
                    ),
                )
                + self.atom_biases[stage].index_select(
                    0,
                    row_atom_ids,
                )
            )
        bits = logits.ge(0.0)
        exception_token = stage_token.logical_not()
        exception_document_ids = token_document_ids[exception_token]
        payload = token_ids[exception_token] - self.residual_token_base
        gaps = torch.div(
            payload,
            self.residual_mask_radix,
            rounding_mode="floor",
        )
        exception_masks = payload.remainder(self.residual_mask_radix) + 1
        exception_offsets = _offsets_from_document_ids(
            exception_document_ids,
            token_document_offsets.shape[0] - 1,
        )
        steps = gaps + 1
        cumulative = steps.cumsum(0)
        prefix = torch.cat((cumulative.new_zeros(1), cumulative))
        baselines = prefix.index_select(0, exception_offsets[:-1])
        exception_local_ordinals = cumulative - baselines.index_select(
            0,
            exception_document_ids,
        ) - 1
        exception_source_indices = (
            candidate_document_offsets[:-1].index_select(
                0,
                exception_document_ids,
            )
            + exception_local_ordinals
        )
        bits.index_put_(
            (exception_source_indices,),
            bits.index_select(0, exception_source_indices).logical_xor(
                _integer_bits(exception_masks, 4).to(torch.bool)
            ),
        )
        masks = _bits_integer(bits)
        selected_source_indices = torch.where(masks.ne(0))[0]
        selected_document_ids = document_ids.index_select(
            0,
            selected_source_indices,
        )
        return ZTPMaskModOperands(
            document_ids=selected_document_ids,
            document_offsets=_offsets_from_document_ids(
                selected_document_ids,
                candidate_document_offsets.shape[0] - 1,
            ),
            positions=candidate_positions.index_select(0, selected_source_indices),
            successor_mask_ids=masks.index_select(0, selected_source_indices),
            selected_source_indices=selected_source_indices,
        )

    def _embed_tokens(
        self,
        token_ids: torch.Tensor,
        atom_embeddings: torch.Tensor,
        gap_embeddings: torch.Tensor,
        mask_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        stage_token = token_ids.lt(self.residual_token_base)
        values = atom_embeddings.new_empty(
            token_ids.shape[0],
            self.config.hidden_dim,
        )
        stage_ids = token_ids[stage_token]
        values[stage_token] = atom_embeddings[
            torch.div(
                stage_ids,
                self.config.codebook_size,
                rounding_mode="floor",
            ),
            stage_ids.remainder(self.config.codebook_size),
        ]
        exception_token = stage_token.logical_not()
        payload = token_ids[exception_token] - self.residual_token_base
        values[exception_token] = (
            gap_embeddings[
                torch.arange(
                    self.config.index_bits,
                    dtype=torch.int64,
                    device=token_ids.device,
                )[None, :],
                _integer_bits(
                    torch.div(
                        payload,
                        self.residual_mask_radix,
                        rounding_mode="floor",
                    ),
                    self.config.index_bits,
                ),
            ].sum(dim=1) * (self.config.index_bits**-0.5)
            + mask_embeddings[payload.remainder(self.residual_mask_radix)]
        ) * (2.0**-0.5)
        return values

    def embed_analysis(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self._embed_tokens(
            token_ids,
            self.analysis_atom_embeddings,
            self.analysis_gap_embeddings,
            self.analysis_mask_embeddings,
        )

    def embed_synthesis(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self._embed_tokens(
            token_ids,
            self.synthesis_atom_embeddings,
            self.synthesis_gap_embeddings,
            self.synthesis_mask_embeddings,
        )


__all__ = ["ZTPDocumentRouteRVQ"]
