"""Literal continuous epsilon/ZTC fields read from causal encoder streams."""

from dataclasses import dataclass
from typing import NamedTuple

import torch
import torch.nn.functional as functional
from torch import nn
from torch.utils.checkpoint import checkpoint
from de_fault_transformer.causal_auxiliary_head import (
    CausalAuxiliaryHead,
    CausalAuxiliaryHeadConfig,
)


class ContinuousEpsilonZTCField(NamedTuple):
    """Four monotone successor survival curves encoded by real parameters."""

    log_critical_epsilon: torch.Tensor
    precision: torch.Tensor

    def vectors(self) -> torch.Tensor:
        """Return the real field coordinates consumed by the RVQ codec."""

        return torch.cat(
            (self.log_critical_epsilon, self.precision.log()),
            dim=-1,
        )

    @classmethod
    def from_vectors(cls, values: torch.Tensor) -> "ContinuousEpsilonZTCField":
        return cls(
            log_critical_epsilon=values[:, :4],
            precision=values[:, 4:].clamp(-8.0, 8.0).exp(),
        )

    def logits(self, log_epsilon: torch.Tensor) -> torch.Tensor:
        """Evaluate all four edge fields at arbitrary epsilon coordinates."""

        coordinates = log_epsilon.to(
            device=self.log_critical_epsilon.device,
            dtype=self.log_critical_epsilon.dtype,
        )
        return (
            self.log_critical_epsilon[:, None, :]
            - coordinates.reshape(1, -1, 1)
        ) * self.precision[:, None, :]

    def index_select(self, indices: torch.Tensor) -> "ContinuousEpsilonZTCField":
        """Select visited rows without changing their packed order."""

        return ContinuousEpsilonZTCField(
            log_critical_epsilon=self.log_critical_epsilon.index_select(
                0, indices
            ),
            precision=self.precision.index_select(0, indices),
        )


class EpsilonZTCFieldRVQEncoding(NamedTuple):
    """Fixed-count document IDs and their continuous field reconstruction."""

    token_ids: torch.Tensor
    token_document_offsets: torch.Tensor
    field: ContinuousEpsilonZTCField
    fit_loss: torch.Tensor
    entropy_bits_per_document: torch.Tensor


@dataclass(frozen=True, slots=True)
class EpsilonZTCFieldEstimatorConfig:
    """The sole architecture and transport authority for every ε-ZTC site."""

    contextualizer: CausalAuxiliaryHeadConfig
    minimum_precision: float
    rvq_stage_count: int
    rvq_codebook_size: int
    rvq_document_latent_dim: int
    rvq_index_bits: int


class PackedEpsilonZTCSequence(NamedTuple):
    """One O(K) topological Morton-prefix operand accepted at A and B.

    Offsets preserve independent documents and ``query_indices`` selects only
    visited rows from the already causal, header-first sequence.  No footer,
    inverse permutation, dense address field, or coefficient-capacity mask is
    part of this contract.
    """

    states: torch.Tensor
    document_offsets: torch.Tensor
    positions: torch.Tensor
    query_indices: torch.Tensor
    field_document_offsets: torch.Tensor
    field_positions: torch.Tensor


class EpsilonZTCFieldEstimate(NamedTuple):
    """A continuous field and its fixed-count document-global RVQ program."""

    field: ContinuousEpsilonZTCField
    program: EpsilonZTCFieldRVQEncoding


class EpsilonZTCFieldRVQ(nn.Module):
    """Quantize a complete ragged document field into a few RVQ tokens.

    Each atom is a high-dimensional program.  Projecting the selected atom
    against a nonlinear binary-ordinal basis reconstructs eight continuous
    field coordinates at every packed row.  The public representation is
    therefore ``stage_count`` IDs per image, not IDs per coefficient row.
    """

    _maximum_search_temporary_elements = 1 << 24
    _maximum_projection_temporary_elements = 1 << 22

    def __init__(
        self,
        stage_count: int,
        codebook_size: int,
        document_latent_dim: int,
        index_bits: int,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.atom_codes = nn.Parameter(torch.empty(
            stage_count,
            codebook_size,
            8,
            document_latent_dim,
            device=device,
            dtype=torch.float32,
        ))
        self.atom_biases = nn.Parameter(torch.zeros(
            stage_count,
            codebook_size,
            8,
            device=device,
            dtype=torch.float32,
        ))
        self.base_field = nn.Parameter(torch.zeros(
            8,
            device=device,
            dtype=torch.float32,
        ))
        self.position_embeddings = nn.Parameter(torch.empty(
            stage_count,
            index_bits,
            2,
            document_latent_dim,
            device=device,
            dtype=torch.float32,
        ))
        self.position_feature_networks = nn.ModuleList(
            nn.Sequential(
                nn.LayerNorm(
                    document_latent_dim,
                    device=device,
                    dtype=torch.float32,
                ),
                nn.Linear(
                    document_latent_dim,
                    document_latent_dim * 2,
                    device=device,
                    dtype=torch.float32,
                ),
                nn.SiLU(),
                nn.Linear(
                    document_latent_dim * 2,
                    document_latent_dim,
                    device=device,
                    dtype=torch.float32,
                ),
                nn.LayerNorm(
                    document_latent_dim,
                    device=device,
                    dtype=torch.float32,
                ),
            )
            for _ in range(stage_count)
        )
        nn.init.zeros_(self.atom_codes)
        nn.init.zeros_(self.atom_biases)
        nn.init.normal_(
            self.position_embeddings,
            mean=0.0,
            std=document_latent_dim**-0.5,
        )
        self.stage_count = stage_count
        self.codebook_size = codebook_size
        self.index_bits = index_bits

    @staticmethod
    def _document_ids(
        document_offsets: torch.Tensor,
        row_count: int,
    ) -> torch.Tensor:
        counts = document_offsets.diff().to(torch.int64)
        return torch.repeat_interleave(
            torch.arange(
                counts.shape[0],
                dtype=torch.int64,
                device=document_offsets.device,
            ),
            counts,
            output_size=row_count,
        )

    def _position_features(
        self,
        positions: torch.Tensor,
        stage: int,
    ) -> torch.Tensor:
        shifts = torch.arange(
            self.index_bits,
            dtype=torch.int64,
            device=positions.device,
        )
        bits = torch.bitwise_and(
            torch.bitwise_right_shift(positions[:, None], shifts[None]),
            1,
        ).to(self.position_embeddings.dtype)
        embeddings = self.position_embeddings[stage]
        embedded = (
            bits @ (embeddings[:, 1] - embeddings[:, 0])
            + embeddings[:, 0].sum(dim=0)
        )
        return self.position_feature_networks[stage](
            embedded * self.index_bits**-0.5
        )

    @torch.no_grad()
    def _select_stage_ids(
        self,
        features: torch.Tensor,
        residual: torch.Tensor,
        document_ids: torch.Tensor,
        document_count: int,
        stage: int,
    ) -> torch.Tensor:
        """Select document atoms without an O(rows * codebook) tensor."""

        field_dim = self.atom_codes.shape[2]
        rows_per_candidate = max(features.shape[0] * field_dim, 1)
        chunk_size = max(
            1,
            min(
                self.codebook_size,
                self._maximum_search_temporary_elements
                // rows_per_candidate,
            ),
        )
        distances = residual.new_empty(
            document_count,
            self.codebook_size,
        )
        for start in range(0, self.codebook_size, chunk_size):
            stop = min(start + chunk_size, self.codebook_size)
            candidates = torch.einsum(
                "nd,kvd->nkv",
                features,
                self.atom_codes[stage, start:stop],
            ) + self.atom_biases[stage, start:stop][None]
            row_distance = (
                residual[:, None, :] + candidates
            ).square().mean(dim=-1)
            distances[:, start:stop] = row_distance.new_zeros(
                document_count,
                stop - start,
            ).index_add(0, document_ids, row_distance)
        return distances.argmin(dim=-1)

    def _selected_stage_contributions(
        self,
        features: torch.Tensor,
        row_ids: torch.Tensor,
        stage: int,
    ) -> torch.Tensor:
        """Project selected atoms with bounded gathered-weight storage."""

        if features.shape[0] == 0:
            return features.new_empty((0, self.atom_codes.shape[2]))
        elements_per_row = max(
            self.atom_codes.shape[2] * self.atom_codes.shape[3],
            1,
        )
        chunk_size = max(
            1,
            self._maximum_projection_temporary_elements
            // elements_per_row,
        )
        contributions = []
        for start in range(0, features.shape[0], chunk_size):
            stop = min(start + chunk_size, features.shape[0])
            ids = row_ids[start:stop]
            contributions.append(
                torch.einsum(
                    "nd,nvd->nv",
                    features[start:stop],
                    self.atom_codes[stage].index_select(0, ids),
                )
                + self.atom_biases[stage].index_select(0, ids)
            )
        return torch.cat(contributions, dim=0)

    def _decode_stage_ids(
        self,
        stage_ids: torch.Tensor,
        document_offsets: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        document_ids = self._document_ids(
            document_offsets,
            positions.shape[0],
        )
        reconstructed = self.base_field[None].expand(
            positions.shape[0],
            8,
        )
        for stage in range(self.stage_count):
            features = self._position_features(positions, stage)
            row_ids = stage_ids[:, stage].index_select(0, document_ids)
            reconstructed = reconstructed + self._selected_stage_contributions(
                features,
                row_ids,
                stage,
            )
        return reconstructed

    def decode(
        self,
        token_ids: torch.Tensor,
        token_document_offsets: torch.Tensor,
        candidate_document_offsets: torch.Tensor,
        candidate_positions: torch.Tensor,
    ) -> ContinuousEpsilonZTCField:
        """Reconstruct a ragged field from only fixed-count public IDs."""

        document_count = token_document_offsets.shape[0] - 1
        stage_ids = token_ids.reshape(document_count, self.stage_count)
        return ContinuousEpsilonZTCField.from_vectors(
            self._decode_stage_ids(
                stage_ids,
                candidate_document_offsets,
                candidate_positions,
            )
        )

    def initialize_from_targets_(
        self,
        log_critical_epsilon: torch.Tensor,
        validity: torch.Tensor,
    ) -> None:
        row_validity = validity.any(dim=-1)
        locations = []
        for child in range(4):
            observed = log_critical_epsilon[validity[:, child], child]
            locations.append(observed.median().clamp(-12.0, 4.0))
        location = torch.stack(tuple(locations))
        base = torch.cat((location, location.new_full((4,), 4.0).log()))
        with torch.no_grad():
            self.base_field.copy_(base)
            self.atom_codes.zero_()
            self.atom_biases.zero_()
            spread = log_critical_epsilon[row_validity].float().std().clamp_min(
                1.0e-3
            )
            self.atom_biases.normal_(mean=0.0, std=float(spread) * 0.01)

    def initialize_from_field_(self, field_vector: torch.Tensor) -> None:
        """Make the short program reproduce one measured field at step zero."""

        with torch.no_grad():
            self.base_field.copy_(field_vector.to(self.base_field))
            self.atom_codes.zero_()
            self.atom_biases.zero_()

    def forward(
        self,
        field: ContinuousEpsilonZTCField,
        document_offsets: torch.Tensor,
        positions: torch.Tensor,
    ) -> EpsilonZTCFieldRVQEncoding:
        source = field.vectors().float()
        document_ids = self._document_ids(
            document_offsets,
            source.shape[0],
        )
        document_count = document_offsets.shape[0] - 1
        reconstructed = self.base_field[None].expand_as(source)
        stage_ids = []
        entropies = []
        fit_terms = []
        scale = source.detach().square().mean().clamp_min(1.0)
        for stage in range(self.stage_count):
            features = self._position_features(positions, stage)
            ids = self._select_stage_ids(
                features.detach(),
                reconstructed.detach() - source.detach(),
                document_ids,
                document_count,
                stage,
            )
            row_ids = ids.index_select(0, document_ids)
            selected = self._selected_stage_contributions(
                features,
                row_ids,
                stage,
            )
            reconstructed = reconstructed + selected
            stage_ids.append(ids)
            fit_terms.append(
                (reconstructed - source.detach()).square().mean() / scale
            )
            counts = torch.bincount(
                ids,
                minlength=self.codebook_size,
            ).float()
            probability = counts / counts.sum().clamp_min(1.0)
            entropies.append(
                -(probability * probability.clamp_min(1.0e-12).log2()).sum()
            )
        straight_through = reconstructed + source - source.detach()
        token_ids = torch.stack(tuple(stage_ids), dim=-1).reshape(-1)
        token_offsets = torch.arange(
            document_count + 1,
            dtype=torch.int64,
            device=source.device,
        ) * self.stage_count
        return EpsilonZTCFieldRVQEncoding(
            token_ids=token_ids,
            token_document_offsets=token_offsets,
            field=ContinuousEpsilonZTCField.from_vectors(straight_through),
            fit_loss=torch.stack(tuple(fit_terms)).mean(),
            entropy_bits_per_document=torch.stack(tuple(entropies)).sum(),
        )


class _EpsilonZTCFieldHead(nn.Module):
    """Emit a complete continuous field without receiving epsilon as input."""

    def __init__(
        self,
        config: EpsilonZTCFieldEstimatorConfig,
        *,
        input_dim: int,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.input_projection = (
            nn.Identity()
            if input_dim == config.contextualizer.hidden_dim
            else nn.Linear(
                input_dim,
                config.contextualizer.hidden_dim,
                bias=False,
                device=device,
                dtype=dtype,
            )
        )
        self.contextualizer = CausalAuxiliaryHead(
            config.contextualizer,
            device=device,
            dtype=dtype,
        )
        nn.init.normal_(
            self.contextualizer.state_projection.weight,
            mean=0.0,
            std=0.01 * config.contextualizer.hidden_dim**-0.5,
        )
        nn.init.zeros_(self.contextualizer.state_projection.bias)
        self.contextualizer.condition_projection.requires_grad_(False)
        self.minimum_precision = float(config.minimum_precision)

    def prepare_compiled_execution_(self) -> None:
        self.contextualizer.prepare_compiled_execution_()

    def initialize_from_targets_(
        self,
        log_critical_epsilon: torch.Tensor,
        validity: torch.Tensor,
    ) -> None:
        """Center the field on observed thresholds without erasing features."""

        location = torch.stack(tuple(
            log_critical_epsilon[validity[:, child], child].median()
            for child in range(4)
        )).clamp(-12.0, 4.0)
        desired_precision = max(4.0 - self.minimum_precision, 1.0e-4)
        raw_precision = torch.log(torch.expm1(
            location.new_tensor(desired_precision)
        ))
        with torch.no_grad():
            bias = self.contextualizer.state_projection.bias
            bias[:4].copy_(location.to(bias))
            bias[4:].fill_(float(raw_precision))

    def initialize_from_field_(self, field_vector: torch.Tensor) -> None:
        """Center the estimator on a corpus-supported continuous field."""

        desired_precision = (
            field_vector[4:].exp() - self.minimum_precision
        ).clamp_min(1.0e-4)
        raw_precision = torch.log(torch.expm1(desired_precision))
        with torch.no_grad():
            self.contextualizer.state_projection.weight.zero_()
            bias = self.contextualizer.state_projection.bias
            bias[:4].copy_(field_vector[:4].to(bias))
            bias[4:].copy_(raw_precision.to(bias))

    def forward(
        self,
        states: torch.Tensor,
        document_offsets: torch.Tensor,
        positions: torch.Tensor,
        query_indices: torch.Tensor,
    ) -> ContinuousEpsilonZTCField:
        contextual = self.contextualizer.contextualize(
            self.input_projection(states),
            document_offsets,
            positions,
            query_indices,
        )
        parameters = self.contextualizer.state_projection(contextual).float()
        return ContinuousEpsilonZTCField(
            log_critical_epsilon=parameters[:, :4],
            precision=(
                functional.softplus(parameters[:, 4:])
                + self.minimum_precision
            ),
        )


class EpsilonZTCFieldEstimator(nn.Module):
    """Apply one literal continuous-field operation to any packed stream."""

    def __init__(
        self,
        config: EpsilonZTCFieldEstimatorConfig,
        *,
        input_dim: int,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.head = _EpsilonZTCFieldHead(
            config,
            input_dim=input_dim,
            device=device,
            dtype=dtype,
        )
        self.rvq = EpsilonZTCFieldRVQ(
            config.rvq_stage_count,
            config.rvq_codebook_size,
            config.rvq_document_latent_dim,
            config.rvq_index_bits,
            device=device,
            dtype=dtype,
        )

    def initialize_from_targets_(self, targets) -> None:
        self.head.initialize_from_targets_(
            targets.log_critical_epsilon,
            targets.validity,
        )
        self.rvq.initialize_from_targets_(
            targets.log_critical_epsilon,
            targets.validity,
        )

    def initialize_from_mask_counts_(
        self,
        mask_counts: torch.Tensor,
        log_epsilon: torch.Tensor,
        *,
        pseudocount: float,
    ) -> None:
        """Lift one observed 16-mask law into four continuous edge fields."""

        probability = mask_counts.to(torch.float32) + float(pseudocount)
        probability = probability / probability.sum()
        mask_ids = torch.arange(16, device=probability.device)
        child_probability = torch.stack(tuple(
            probability[mask_ids.bitwise_and(1 << child).ne(0)].sum()
            for child in range(4)
        )).clamp(1.0e-4, 1.0 - 1.0e-4)
        precision = child_probability.new_full((4,), 4.0)
        critical = (
            log_epsilon.float().mean()
            + torch.logit(child_probability) / precision
        )
        field_vector = torch.cat((critical, precision.log()))
        self.head.initialize_from_field_(field_vector)
        self.rvq.initialize_from_field_(field_vector)

    def prepare_compiled_execution_(self) -> None:
        self.head.prepare_compiled_execution_()

    def _forward_tensors(
        self,
        states: torch.Tensor,
        document_offsets: torch.Tensor,
        positions: torch.Tensor,
        query_indices: torch.Tensor,
        field_document_offsets: torch.Tensor,
        field_positions: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        field = self.head(
            states,
            document_offsets,
            positions,
            query_indices,
        )
        program = self.rvq(
            field,
            field_document_offsets,
            field_positions,
        )
        return (
            field.log_critical_epsilon,
            field.precision,
            program.token_ids,
            program.token_document_offsets,
            program.field.log_critical_epsilon,
            program.field.precision,
            program.fit_loss,
            program.entropy_bits_per_document,
        )

    def forward(
        self,
        sequence: PackedEpsilonZTCSequence,
    ) -> EpsilonZTCFieldEstimate:
        operands = (
            sequence.states,
            sequence.document_offsets,
            sequence.positions,
            sequence.query_indices,
            sequence.field_document_offsets,
            sequence.field_positions,
        )
        values = (
            checkpoint(
                self._forward_tensors,
                *operands,
                use_reentrant=False,
            )
            if self.training
            else self._forward_tensors(*operands)
        )
        return EpsilonZTCFieldEstimate(
            field=ContinuousEpsilonZTCField(
                log_critical_epsilon=values[0],
                precision=values[1],
            ),
            program=EpsilonZTCFieldRVQEncoding(
                token_ids=values[2],
                token_document_offsets=values[3],
                field=ContinuousEpsilonZTCField(
                    log_critical_epsilon=values[4],
                    precision=values[5],
                ),
                fit_loss=values[6],
                entropy_bits_per_document=values[7],
            ),
        )


def epsilon_ztc_mask_logits(
    field: ContinuousEpsilonZTCField,
    row_log_epsilon: torch.Tensor,
) -> torch.Tensor:
    """Evaluate four survival fields as one 16-way successor-mask law."""

    edge_logits = (
        field.log_critical_epsilon
        - row_log_epsilon.to(field.log_critical_epsilon)[:, None]
    ) * field.precision
    mask_ids = torch.arange(16, dtype=torch.int64, device=edge_logits.device)
    bits = mask_ids[:, None].bitwise_right_shift(
        torch.arange(4, dtype=torch.int64, device=edge_logits.device)[None]
    ).bitwise_and(1).bool()
    live = functional.logsigmoid(edge_logits)[:, None, :]
    dead = functional.logsigmoid(-edge_logits)[:, None, :]
    return torch.where(bits[None], live, dead).sum(dim=-1)


__all__ = [
    "ContinuousEpsilonZTCField",
    "EpsilonZTCFieldEstimate",
    "EpsilonZTCFieldEstimator",
    "EpsilonZTCFieldEstimatorConfig",
    "EpsilonZTCFieldRVQ",
    "EpsilonZTCFieldRVQEncoding",
    "PackedEpsilonZTCSequence",
    "epsilon_ztc_mask_logits",
]
