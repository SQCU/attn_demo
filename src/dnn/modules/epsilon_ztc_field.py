"""Literal continuous epsilon/ZTC fields read from causal encoder streams."""

from dataclasses import dataclass, replace
from typing import NamedTuple

import torch
import torch.nn.functional as functional
from torch import nn
from de_fault_transformer.causal_auxiliary_head import (
    CausalAuxiliaryHead,
    CausalAuxiliaryHeadConfig,
    CausalAuxiliaryExecutionLayout,
)
from de_fault_transformer.factorized_projection import (
    IndependentInputProjectionBank,
    IndependentProjectionConfig,
)

from .sparse_packed_attention import (
    build_sparse_incremental_local_causal_block_mask,
    build_sparse_packed_local_causal_block_mask,
)
from .rvq_route_search import residual_vq_route_ids
from .epsilon_ztc_rvq_triton import (
    decode_incremental_straight_through,
    incremental_document_moment_sums,
    live_radix_position_embedding,
    live_silu,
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


class EpsilonZTCFieldRVQCode(NamedTuple):
    """The complete public field program: a fixed token count per document."""

    token_ids: torch.Tensor
    token_document_offsets: torch.Tensor


class EpsilonZTCFieldRVQEncoding(NamedTuple):
    """Fixed-count document IDs and their continuous field reconstruction."""

    token_ids: torch.Tensor
    token_document_offsets: torch.Tensor
    field: ContinuousEpsilonZTCField
    fit_loss: torch.Tensor
    entropy_bits_per_document: torch.Tensor

    @property
    def code(self) -> EpsilonZTCFieldRVQCode:
        return EpsilonZTCFieldRVQCode(
            token_ids=self.token_ids,
            token_document_offsets=self.token_document_offsets,
        )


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
    contextualizer_layout: CausalAuxiliaryExecutionLayout


class EpsilonZTCFieldHeadIncrementalState(NamedTuple):
    """Append-only projected K/V rows in scale arrival order."""

    key: torch.Tensor
    value: torch.Tensor
    document_ids: torch.Tensor
    positions: torch.Tensor


class EpsilonZTCFieldIncrementalState(NamedTuple):
    """Differentiable causal prefix and sufficient RVQ field statistic."""

    head: EpsilonZTCFieldHeadIncrementalState
    document_moment_sums: torch.Tensor


class EpsilonZTCFieldIncrementalResult(NamedTuple):
    """Current-row reconstructed field and the following append state."""

    field: ContinuousEpsilonZTCField
    state: EpsilonZTCFieldIncrementalState


class EpsilonZTCFieldCapacityResult(NamedTuple):
    """Current fixed-storage field and following document RVQ moments."""

    field: ContinuousEpsilonZTCField
    document_moment_sums: torch.Tensor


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

    # One modern accelerator call should consume the retained sparse rows as
    # one routed operand.  The former 64/16 MiB ceilings fragmented a normal
    # batch into thousands of index-select, copy, and tiny GEMM launches; they
    # did not bound coefficient capacity or persistent model state.  These
    # temporaries are short-lived and scale with retained rows, never with the
    # dense image address space.
    _maximum_search_temporary_elements = 1 << 24
    _maximum_projection_temporary_elements = 1 << 24

    def __init__(
        self,
        stage_count: int,
        codebook_size: int,
        document_latent_dim: int,
        index_bits: int,
        projection: IndependentProjectionConfig | None = None,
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
        self.position_radix_count = (index_bits + 7) // 8
        self.position_embeddings = nn.EmbeddingBag(
            self.position_radix_count * 256,
            document_latent_dim,
            mode="sum",
            device=device,
            dtype=dtype,
        )
        self.position_input_norm = nn.LayerNorm(
            document_latent_dim,
            device=device,
            dtype=dtype,
        )
        self.position_output_norm = nn.LayerNorm(
            document_latent_dim,
            device=device,
            dtype=dtype,
        )
        self._device_live_position_projection = projection is not None
        if projection is None:
            self.position_hidden_projection = nn.Linear(
                document_latent_dim,
                document_latent_dim * 2,
                device=device,
                dtype=dtype,
            )
            self.position_output_projection = nn.Linear(
                document_latent_dim * 2,
                document_latent_dim,
                device=device,
                dtype=dtype,
            )
        else:
            self.position_hidden_projection = IndependentInputProjectionBank(
                (document_latent_dim,),
                document_latent_dim * 2,
                replace(
                    projection,
                    seed=projection.seed + 20,
                    rht_seed=projection.rht_seed + 20,
                ),
                device=device,
                dtype=dtype,
            )
            self.position_output_projection = IndependentInputProjectionBank(
                (document_latent_dim * 2,),
                document_latent_dim,
                replace(
                    projection,
                    seed=projection.seed + 21,
                    rht_seed=projection.rht_seed + 21,
                ),
                device=device,
                dtype=dtype,
            )
        self.document_source_projection = nn.Linear(
            8,
            document_latent_dim,
            bias=False,
            device=device,
            dtype=torch.float32,
        )
        self.document_projection = nn.Sequential(
            nn.LayerNorm(
                document_latent_dim,
                device=device,
                dtype=torch.float32,
            ),
            nn.Linear(
                document_latent_dim,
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
        self.route_codes = nn.Parameter(torch.empty(
            stage_count,
            codebook_size,
            document_latent_dim,
            device=device,
            dtype=torch.float32,
        ))
        nn.init.zeros_(self.atom_codes)
        nn.init.zeros_(self.atom_biases)
        nn.init.normal_(
            self.position_embeddings.weight,
            mean=0.0,
            std=document_latent_dim**-0.5,
        )
        nn.init.normal_(
            self.route_codes,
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
    ) -> torch.Tensor:
        """Evaluate the shared spatial basis used by every residual stage."""

        shifts = 8 * torch.arange(
            self.position_radix_count,
            dtype=torch.int64,
            device=positions.device,
        )
        digits = torch.bitwise_and(
            torch.bitwise_right_shift(positions[:, None], shifts[None]),
            255,
        ) + 256 * torch.arange(
            self.position_radix_count,
            dtype=torch.int64,
            device=positions.device,
        )
        embedded = self.position_embeddings(digits)
        normalized = self.position_input_norm(
            embedded * self.position_radix_count**-0.5
        )
        hidden = (
            self.position_hidden_projection((normalized,))[0]
            if self._device_live_position_projection
            else self.position_hidden_projection(normalized)
        )
        projected = (
            self.position_output_projection((functional.silu(hidden),))[0]
            if self._device_live_position_projection
            else self.position_output_projection(functional.silu(hidden))
        )
        return self.position_output_norm(projected)

    def prepare_capacity_execution_(self, maximum_rows: int) -> None:
        """Allocate shared projection plans for live-prefix RVQ execution."""

        if not self._device_live_position_projection:
            raise RuntimeError(
                "RVQ capacity execution requires configured cached projections"
            )
        self.position_hidden_projection.preflight((maximum_rows,))
        self.position_output_projection.preflight((maximum_rows,))

    def _position_features_capacity(
        self,
        positions: torch.Tensor,
        terminal_offsets: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate position features without touching inactive capacity rows."""

        from de_fault_transformer.device_live_layer_norm import (
            device_live_layer_norm,
        )

        if not self._device_live_position_projection:
            raise RuntimeError(
                "RVQ capacity execution requires configured cached projections"
            )
        embedded = live_radix_position_embedding(
            positions,
            self.position_embeddings.weight,
            terminal_offsets,
            self.position_radix_count,
        )
        normalized = device_live_layer_norm(
            embedded,
            self.position_input_norm.weight,
            self.position_input_norm.bias,
            terminal_offsets,
            self.position_input_norm.eps,
        )
        hidden = self.position_hidden_projection.forward_with_terminal_offsets(
            (normalized,), (terminal_offsets,)
        )[0]
        activated = live_silu(hidden, terminal_offsets)
        projected = self.position_output_projection.forward_with_terminal_offsets(
            (activated,), (terminal_offsets,)
        )[0]
        return device_live_layer_norm(
            projected,
            self.position_output_norm.weight,
            self.position_output_norm.bias,
            terminal_offsets,
            self.position_output_norm.eps,
        )

    def _document_latents(
        self,
        source: torch.Tensor,
        features: torch.Tensor,
        document_ids: torch.Tensor,
        document_lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Encode one bounded factorized field moment per document.

        A dense outer product authored ``rows x 8 x D`` only to project its
        document reduction back to ``D``.  Use a learned low-rank bilinear
        sketch instead: project the eight field coordinates first,
        multiply by the spatial basis, and reduce only ``rows x D`` values.
        """

        moment = self._document_moment_sums(
            source,
            features,
            document_ids,
            document_lengths.shape[0],
        )
        moment = moment / document_lengths.to(moment.dtype).clamp_min(
            1.0
        )[:, None]
        return self.document_projection(moment)

    def _document_moment_sums(
        self,
        source: torch.Tensor,
        features: torch.Tensor,
        document_ids: torch.Tensor,
        document_count: int,
    ) -> torch.Tensor:
        """Reduce field rows to the additive statistic used by the RVQ."""

        row_moments = (
            self.document_source_projection(source.float())
            * features.float()
        )
        return torch.zeros(
            document_count,
            row_moments.shape[-1],
            dtype=row_moments.dtype,
            device=row_moments.device,
        ).index_add_(0, document_ids, row_moments)

    def _quantize_document_latents(
        self,
        latents: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply six cheap residual VQ decisions in document-latent space."""

        stage_ids = residual_vq_route_ids(latents, self.route_codes)
        stages = torch.arange(
            self.stage_count,
            dtype=torch.int64,
            device=stage_ids.device,
        )[None]
        selected = self.route_codes[
            stages,
            stage_ids,
        ]
        preceding = torch.cat((
            torch.zeros_like(selected[:, :1]),
            selected.cumsum(dim=1)[:, :-1],
        ), dim=1)
        residuals = latents[:, None] - preceding
        scale = latents.detach().square().mean().clamp_min(1.0)
        return (
            stage_ids,
            (
                (selected - residuals.detach()).square().mean()
                + 0.25
                * (selected.detach() - residuals).square().mean()
            ) / scale,
        )

    def _selected_program_contributions(
        self,
        features: torch.Tensor,
        document_ids: torch.Tensor,
        stage_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Sum document atoms first, then project all RVQ stages in one pass."""

        if features.shape[0] == 0:
            return features.new_empty((0, self.atom_codes.shape[2]))
        stages = torch.arange(
            self.stage_count,
            dtype=torch.int64,
            device=stage_ids.device,
        )[:, None]
        document_atoms = self.atom_codes[
            stages,
            stage_ids.transpose(0, 1),
        ].sum(dim=0)
        document_biases = self.atom_biases[
            stages,
            stage_ids.transpose(0, 1),
        ].sum(dim=0)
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
            ids = document_ids[start:stop]
            contributions.append(
                torch.einsum(
                    "nd,nvd->nv",
                    features[start:stop].float(),
                    document_atoms.index_select(0, ids),
                )
                + document_biases.index_select(0, ids)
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
        features = self._position_features(positions)
        return self.base_field[None] + self._selected_program_contributions(
            features,
            document_ids,
            stage_ids,
        )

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
        scale = source.detach().square().mean().clamp_min(1.0)
        with torch.profiler.record_function("epsilon_ztc_rvq_position_basis"):
            features = self._position_features(positions)
        with torch.profiler.record_function("epsilon_ztc_rvq_document_moment"):
            document_latents = self._document_latents(
                source,
                features,
                document_ids,
                document_offsets.diff(),
            )
        with torch.profiler.record_function("epsilon_ztc_rvq_quantize"):
            stage_ids, latent_fit_loss = self._quantize_document_latents(
                document_latents
            )
            stage_offsets = self.codebook_size * torch.arange(
                self.stage_count,
                dtype=torch.int64,
                device=stage_ids.device,
            )
            flat_stage_ids = (stage_ids + stage_offsets).reshape(-1)
            counts = torch.zeros(
                self.stage_count * self.codebook_size,
                dtype=torch.float32,
                device=stage_ids.device,
            ).scatter_add_(
                0,
                flat_stage_ids,
                torch.ones_like(flat_stage_ids, dtype=torch.float32),
            ).reshape(self.stage_count, self.codebook_size)
            probability = counts / counts.sum(dim=-1, keepdim=True).clamp_min(
                1.0
            )
            entropy_bits_per_document = -(
                probability * probability.clamp_min(1.0e-12).log2()
            ).sum()
        with torch.profiler.record_function("epsilon_ztc_rvq_program_decode"):
            reconstructed = (
                reconstructed
                + self._selected_program_contributions(
                    features,
                    document_ids,
                    stage_ids,
                )
            )
        field_fit_loss = (
            (reconstructed - source.detach()).square().mean()
            + 0.25
            * (reconstructed.detach() - source).square().mean()
        ) / scale
        straight_through = reconstructed + source - source.detach()
        token_ids = stage_ids.reshape(-1)
        token_offsets = torch.arange(
            document_count + 1,
            dtype=torch.int64,
            device=source.device,
        ) * self.stage_count
        return EpsilonZTCFieldRVQEncoding(
            token_ids=token_ids,
            token_document_offsets=token_offsets,
            field=ContinuousEpsilonZTCField.from_vectors(straight_through),
            fit_loss=field_fit_loss + latent_fit_loss,
            entropy_bits_per_document=entropy_bits_per_document,
        )

    def forward_incremental(
        self,
        field: ContinuousEpsilonZTCField,
        document_ids: torch.Tensor,
        current_document_offsets: torch.Tensor,
        positions: torch.Tensor,
        document_content_counts: torch.Tensor,
        document_moment_sums: torch.Tensor | None,
    ) -> tuple[ContinuousEpsilonZTCField, torch.Tensor]:
        """Decode current rows from an exact additive prefix statistic.

        RVQ route search deliberately consumes detached document latents, so
        prior continuous fields can influence a later hard route only through
        their per-document moment sum.  Retaining and reconstructing every
        earlier row created no additional task gradient; it only repeated the
        position basis, reorder, and program decode at every sampled scale.
        """

        source = field.vectors().float()
        document_count = document_content_counts.shape[0]
        with torch.profiler.record_function("epsilon_ztc_rvq_position_basis"):
            features = self._position_features(positions)
        with torch.profiler.record_function("epsilon_ztc_rvq_document_moment"):
            if document_moment_sums is None:
                document_moment_sums = torch.zeros(
                    document_count,
                    self.route_codes.shape[-1],
                    dtype=torch.float32,
                    device=source.device,
                )
            next_moment_sums = incremental_document_moment_sums(
                source,
                features,
                current_document_offsets,
                document_moment_sums,
                self.document_source_projection.weight,
            )
            document_latents = self.document_projection(
                next_moment_sums
                / document_content_counts.to(
                    next_moment_sums.dtype
                ).clamp_min(1.0)[:, None]
            )
        with torch.profiler.record_function("epsilon_ztc_rvq_quantize"):
            stage_ids = residual_vq_route_ids(
                document_latents,
                self.route_codes,
            )
        with torch.profiler.record_function("epsilon_ztc_rvq_program_decode"):
            straight_through = decode_incremental_straight_through(
                source,
                features,
                document_ids,
                current_document_offsets,
                stage_ids,
                self.atom_codes,
                self.atom_biases,
                self.base_field,
            )
        return (
            ContinuousEpsilonZTCField.from_vectors(straight_through),
            # Hard route IDs are selected from detached latents.  Keeping an
            # autograd prefix here would retain a graph which cannot receive
            # any later route gradient.
            next_moment_sums.detach(),
        )

    def forward_incremental_capacity(
        self,
        field: ContinuousEpsilonZTCField,
        document_ids: torch.Tensor,
        current_document_offsets: torch.Tensor,
        positions: torch.Tensor,
        terminal_offsets: torch.Tensor,
        document_content_counts: torch.Tensor,
        document_moment_sums: torch.Tensor,
    ) -> tuple[ContinuousEpsilonZTCField, torch.Tensor]:
        """Run the RVQ over capacity storage and a device-live row prefix."""

        source = field.vectors().float()
        features = self._position_features_capacity(
            positions, terminal_offsets
        )
        next_moment_sums = incremental_document_moment_sums(
            source,
            features,
            current_document_offsets,
            document_moment_sums,
            self.document_source_projection.weight,
        )
        document_latents = self.document_projection(
            next_moment_sums
            / document_content_counts.to(
                next_moment_sums.dtype
            ).clamp_min(1.0)[:, None]
        )
        stage_ids = residual_vq_route_ids(
            document_latents, self.route_codes
        )
        straight_through = decode_incremental_straight_through(
            source,
            features,
            document_ids,
            current_document_offsets,
            stage_ids,
            self.atom_codes,
            self.atom_biases,
            self.base_field,
        )
        return (
            ContinuousEpsilonZTCField.from_vectors(straight_through),
            next_moment_sums.detach(),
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
        self.contextualizer = CausalAuxiliaryHead(
            replace(config.contextualizer, input_dim=input_dim),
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
        self.context_length = int(config.contextualizer.context_length)
        if config.contextualizer.attention_backend == "flex":
            # A single explicit tile policy prevents Inductor from guarding
            # separate short- and long-sequence kernel selections.  These are
            # live sparse rows, so sequence length remains a runtime operand.
            self.contextualizer.attention._flex_kernel_options = {
                "BLOCK_M": 16,
                "BLOCK_N": 64,
                "PRESCALE_QK": False,
            }

    def prepare_compiled_execution_(
        self,
        *,
        maximum_documents: int,
        maximum_content_rows: int,
    ) -> None:
        # Cached projections allocate their execution plans once at the full
        # document-prefix plus content capacity. Runtime terminals still keep
        # inactive rows out of projection, normalization, and attention work.
        self.contextualizer.prepare_execution_operands_(
            maximum_documents + maximum_content_rows
        )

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
            bias[4:8].fill_(float(raw_precision))
            bias[8:].zero_()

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
            bias[4:8].copy_(raw_precision.to(bias))
            bias[8:].zero_()

    def forward(
        self,
        states: torch.Tensor,
        document_offsets: torch.Tensor,
        positions: torch.Tensor,
        query_indices: torch.Tensor,
        execution_layout: CausalAuxiliaryExecutionLayout,
    ) -> ContinuousEpsilonZTCField:
        contextual = self.contextualizer.contextualize_prepared(
            states,
            positions,
            query_indices,
            execution_layout,
        )
        parameters = self.contextualizer.state_projection(contextual).float()
        return ContinuousEpsilonZTCField(
            log_critical_epsilon=parameters[:, :4],
            precision=(
                functional.softplus(parameters[:, 4:])
                + self.minimum_precision
            ),
        )

    def forward_incremental(
        self,
        states: torch.Tensor,
        document_ids: torch.Tensor,
        positions: torch.Tensor,
        document_content_counts: torch.Tensor,
        *,
        prefix_states: torch.Tensor | None,
        state: EpsilonZTCFieldHeadIncrementalState | None,
    ) -> tuple[
        ContinuousEpsilonZTCField,
        EpsilonZTCFieldHeadIncrementalState,
    ]:
        """Evaluate only appended queries against the exact causal prefix."""

        projected = self.contextualizer.project_input(states)
        if state is None:
            if prefix_states is None:
                raise ValueError("initial incremental field call requires a prefix")
            document_count = document_content_counts.shape[0]
            prefix_documents = torch.arange(
                document_count,
                dtype=torch.int64,
                device=document_ids.device,
            )
            prefix_positions = torch.zeros_like(prefix_documents)
            projected_prefix = self.contextualizer.project_input(prefix_states)
            qkv_input = torch.cat((projected_prefix, projected), dim=0)
            qkv_documents = torch.cat((prefix_documents, document_ids), dim=0)
            qkv_positions = torch.cat((prefix_positions, positions + 1), dim=0)
            query_start = projected_prefix.shape[0]
        else:
            if prefix_states is not None:
                raise ValueError("incremental prefix can only be installed once")
            qkv_input = projected
            qkv_documents = document_ids
            qkv_positions = positions + 1
            query_start = 0
        with torch.profiler.record_function("epsilon_ztc_head_qkv"):
            qkv = self.contextualizer.qkv(
                self.contextualizer.input_norm(qkv_input)
            ).reshape(
                qkv_input.shape[0],
                3,
                self.contextualizer.num_heads,
                self.contextualizer.head_dim,
            )
            query, key, value = tuple(
                component.permute(1, 0, 2).unsqueeze(0).contiguous()
                for component in qkv.unbind(1)
            )
            query = query[:, :, query_start:].contiguous()
        with torch.profiler.record_function("epsilon_ztc_head_prefix_append"):
            if state is not None:
                key = torch.cat((state.key, key), dim=2).contiguous()
                value = torch.cat((state.value, value), dim=2).contiguous()
                key_documents = torch.cat(
                    (state.document_ids, qkv_documents), dim=0
                )
                key_positions = torch.cat(
                    (state.positions, qkv_positions), dim=0
                )
            else:
                key_documents = qkv_documents
                key_positions = qkv_positions
        next_state = EpsilonZTCFieldHeadIncrementalState(
            key=key,
            value=value,
            document_ids=key_documents,
            positions=key_positions,
        )
        with torch.profiler.record_function("epsilon_ztc_head_document_major"):
            key_counts = document_content_counts.to(torch.int64) + 1
            key_offsets = torch.cat((
                key_counts.new_zeros(1),
                key_counts.cumsum(0),
            ))
            key_destinations = key_offsets.index_select(
                0, key_documents
            ) + key_positions
            document_major_key = key.new_empty(key.shape).index_copy(
                2, key_destinations, key
            )
            document_major_value = value.new_empty(value.shape).index_copy(
                2, key_destinations, value
            )
            document_major_documents = key_documents.new_empty(
                key_documents.shape
            ).index_copy(0, key_destinations, key_documents)
            document_major_positions = key_positions.new_empty(
                key_positions.shape
            ).index_copy(0, key_destinations, key_positions)
        query_positions = positions + 1
        with torch.profiler.record_function("epsilon_ztc_head_block_mask"):
            block_mask = build_sparse_incremental_local_causal_block_mask(
                query_document_ids=document_ids,
                query_positions=query_positions,
                key_document_offsets=key_offsets,
                key_document_ids=document_major_documents,
                key_positions=document_major_positions,
                local_window=self.context_length,
            )
        with torch.profiler.record_function("epsilon_ztc_head_attention"):
            for operand in (query, document_major_key, document_major_value):
                torch._dynamo.mark_dynamic(operand, 2)
            attended = self.contextualizer.attention(
                q=query,
                k=document_major_key,
                v=document_major_value,
                block_mask=block_mask,
                positions=[query_positions],
                kv_positions=[document_major_positions],
            )
        attended = (
            attended.squeeze(0)
            .permute(1, 0, 2)
            .reshape(projected.shape[0], -1)
        )
        contextual = self.contextualizer.output_norm(
            projected + self.contextualizer.attention_output(attended)
        )
        parameters = self.contextualizer.state_projection(contextual).float()
        return (
            ContinuousEpsilonZTCField(
                log_critical_epsilon=parameters[:, :4],
                precision=(
                    functional.softplus(parameters[:, 4:])
                    + self.minimum_precision
                ),
            ),
            next_state,
        )

    def forward_capacity(
        self,
        states: torch.Tensor,
        positions: torch.Tensor,
        execution_layout: CausalAuxiliaryExecutionLayout,
        terminal_offsets: torch.Tensor,
    ) -> ContinuousEpsilonZTCField:
        """Evaluate fixed storage through only device-live head rows."""

        contextual = self.contextualizer.contextualize_capacity_prepared(
            states,
            positions,
            execution_layout,
            terminal_offsets,
        )
        parameters = self.contextualizer.project_state_with_terminal_offsets(
            contextual,
            terminal_offsets,
        ).float()
        return ContinuousEpsilonZTCField(
            log_critical_epsilon=parameters[:, :4],
            precision=(
                functional.softplus(parameters[:, 4:8])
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
            projection=config.contextualizer.projection,
            device=device,
            dtype=dtype,
        )
        self.context_length = config.contextualizer.context_length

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

    def prepare_compiled_execution_(
        self,
        *,
        maximum_documents: int,
        maximum_content_rows: int,
    ) -> None:
        self.head.prepare_compiled_execution_(
            maximum_documents=maximum_documents,
            maximum_content_rows=maximum_content_rows,
        )
        self.rvq.prepare_capacity_execution_(maximum_content_rows)

    def _forward_tensors(
        self,
        states: torch.Tensor,
        document_offsets: torch.Tensor,
        positions: torch.Tensor,
        query_indices: torch.Tensor,
        field_document_offsets: torch.Tensor,
        field_positions: torch.Tensor,
        contextualizer_layout: CausalAuxiliaryExecutionLayout,
    ) -> tuple[torch.Tensor, ...]:
        with torch.profiler.record_function("epsilon_ztc_field_head"):
            field = self.head(
                states,
                document_offsets,
                positions,
                query_indices,
                contextualizer_layout,
            )
        with torch.profiler.record_function("epsilon_ztc_field_rvq"):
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
            sequence.contextualizer_layout,
        )
        # This is the deliberately shallow common A/B operation.  Recomputing
        # it during backward doubled its attention and RVQ work while saving a
        # negligible fraction of the backbone activation footprint.
        values = self._forward_tensors(*operands)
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

    def forward_incremental(
        self,
        states: torch.Tensor,
        document_ids: torch.Tensor,
        positions: torch.Tensor,
        field_positions: torch.Tensor,
        current_document_offsets: torch.Tensor,
        document_content_counts: torch.Tensor,
        *,
        prefix_states: torch.Tensor | None,
        state: EpsilonZTCFieldIncrementalState | None,
    ) -> EpsilonZTCFieldIncrementalResult:
        """Append causal rows and update the shared RVQ sufficient statistic."""

        field, head_state = self.head.forward_incremental(
            states,
            document_ids,
            positions,
            document_content_counts,
            prefix_states=prefix_states,
            state=None if state is None else state.head,
        )
        program_field, document_moment_sums = self.rvq.forward_incremental(
            field,
            document_ids,
            current_document_offsets,
            field_positions,
            document_content_counts,
            None if state is None else state.document_moment_sums,
        )
        next_state = EpsilonZTCFieldIncrementalState(
            head=head_state,
            document_moment_sums=document_moment_sums,
        )
        return EpsilonZTCFieldIncrementalResult(
            field=program_field,
            state=next_state,
        )

    def prepare_execution_layout(
        self,
        document_offsets: torch.Tensor,
        positions: torch.Tensor,
    ) -> CausalAuxiliaryExecutionLayout:
        """Prepare linear-storage geometry for the common A/B field head.

        The generic auxiliary-head builder discovers a block-sparse mask from
        arbitrary tensor predicates.  That is useful as a reference path, but
        needlessly expensive here: epsilon/ZTC rows are already packed by
        document in causal order and use one fixed local window.  Construct
        that band directly so preparation is O(rows), not a block-grid search.
        """

        document_counts = document_offsets.diff().to(torch.int64)
        document_ids = torch.repeat_interleave(
            torch.arange(
                document_counts.shape[0],
                dtype=torch.int64,
                device=document_offsets.device,
            ),
            document_counts,
            output_size=positions.shape[0],
        )
        return CausalAuxiliaryExecutionLayout(
            block_mask=build_sparse_packed_local_causal_block_mask(
                document_offsets=document_offsets,
                document_ids=document_ids,
                positions=positions,
                local_window=self.context_length,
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
    "EpsilonZTCFieldRVQCode",
    "EpsilonZTCFieldRVQEncoding",
    "PackedEpsilonZTCSequence",
    "epsilon_ztc_mask_logits",
]
