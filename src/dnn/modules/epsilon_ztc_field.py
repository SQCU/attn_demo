"""Literal continuous epsilon/ZTC fields read from causal encoder streams."""

from dataclasses import dataclass, replace
from typing import NamedTuple

import torch
import torch.nn.functional as functional
from torch import nn
from torch.nn.attention.flex_attention import BlockMask
from de_fault_transformer.causal_auxiliary_head import (
    CausalAuxiliaryHeadConfig,
    CausalSampleableCache,
    CausalSampleableHead,
)
from de_fault_transformer.factorized_projection import (
    ConfiguredProjection,
    IndependentProjectionConfig,
)
from de_fault_transformer.human_sand_execution import (
    HumanSandExecutionWorkspace,
)
from de_fault_transformer.counted_terminal import (
    counted_bias,
    counted_layer_norm,
    counted_silu,
    counted_softplus,
)

from src.data.epsilon_ztc_field import EpsilonZTCFieldTargets

from .sparse_packed_attention import build_sparse_packed_local_causal_block_mask
from .rvq_route_search import (
    finite_scalar_residual_route_ids,
    residual_vq_route_ids,
)
from .epsilon_ztc_sparse_projection import (
    sparse_epsilon_ztc_program_contributions,
)
from .counted_epsilon_ztc_rvq_workspace import (
    CountedEpsilonZTCFieldRVQWorkspace,
    allocate_counted_epsilon_ztc_field_rvq_workspace,
)
from .counted_epsilon_ztc_feature_copy import copy_counted_epsilon_ztc_features
from .counted_epsilon_ztc_document_moments import counted_epsilon_ztc_document_moments
from .counted_epsilon_ztc_field_fit import counted_epsilon_ztc_field_fit_loss
from .counted_epsilon_ztc_position_embedding import counted_epsilon_ztc_field_position_embedding
from .counted_epsilon_ztc_field_vectors import counted_epsilon_ztc_field_vectors
from .counted_epsilon_ztc_public_precision import counted_epsilon_ztc_public_precision
from .counted_epsilon_ztc_reconstruction import counted_epsilon_ztc_reconstruction
from .counted_epsilon_ztc_rvq_documents import prepare_counted_epsilon_ztc_documents
from .counted_epsilon_ztc_rvq_program import publish_counted_epsilon_ztc_program_statistics
from .epsilon_ztc_rvq_rate import (
    EpsilonZTCRVQRateConfig,
    epsilon_ztc_rvq_rate_selector,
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
    """A capacity-backed public field program with active prefix offsets."""

    token_ids: torch.Tensor
    token_document_offsets: torch.Tensor
    active_stage_counts: torch.Tensor


class EpsilonZTCFieldRVQEncoding(NamedTuple):
    """Document program carriers and their continuous field reconstruction."""

    token_ids: torch.Tensor
    token_document_offsets: torch.Tensor
    active_stage_counts: torch.Tensor
    field: ContinuousEpsilonZTCField
    fit_loss: torch.Tensor
    field_fit_loss: torch.Tensor
    latent_fit_loss: torch.Tensor
    entropy_bits_per_document: torch.Tensor

    @property
    def code(self) -> EpsilonZTCFieldRVQCode:
        return EpsilonZTCFieldRVQCode(
            token_ids=self.token_ids,
            token_document_offsets=self.token_document_offsets,
            active_stage_counts=self.active_stage_counts,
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
    quantizer: str
    rvq_rate_selector: EpsilonZTCRVQRateConfig | None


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
    packed_logical_row_count: torch.Tensor
    field_document_offsets: torch.Tensor
    field_positions: torch.Tensor | tuple[torch.Tensor, torch.Tensor]
    field_logical_row_count: torch.Tensor
    contextualizer_block_mask: BlockMask


class EpsilonZTCFieldEstimate(NamedTuple):
    """A continuous field and its document-global RVQ prefix program."""

    field: ContinuousEpsilonZTCField
    program: EpsilonZTCFieldRVQEncoding
    contextual_states: torch.Tensor
    pre_rvq_context_finite_fraction: torch.Tensor
    pre_rvq_field_finite_fraction: torch.Tensor


class EpsilonZTCFieldSample(NamedTuple):
    """Direct continuous-field queries and their reusable causal state."""

    field: ContinuousEpsilonZTCField
    cache: CausalSampleableCache


class EpsilonZTCFieldHeadResult(NamedTuple):
    """Direct field plus the causal state from which it was projected."""

    field: ContinuousEpsilonZTCField
    contextual_states: torch.Tensor


class EpsilonZTCDocumentQuantization(NamedTuple):
    """Selected document-program IDs and their latent fit objective."""

    stage_ids: torch.Tensor
    active_stage_counts: torch.Tensor
    fit_loss: torch.Tensor


class EpsilonZTCFieldRVQ(nn.Module):
    """Quantize a complete ragged document field into a few RVQ tokens.

    Each atom is a high-dimensional program.  Projecting the selected atom
    against a nonlinear binary-ordinal basis reconstructs eight continuous
    field coordinates at every packed row.  The public representation is
    therefore at most ``stage_count`` IDs per image, not IDs per coefficient
    row.  Its fixed carrier capacity never implies logical token presence.
    """

    def __init__(
        self,
        stage_count: int,
        codebook_size: int,
        document_latent_dim: int,
        index_bits: int,
        quantizer: str,
        rate_selector: EpsilonZTCRVQRateConfig | None,
        projection: IndependentProjectionConfig,
        *,
        human_sand_workspace: HumanSandExecutionWorkspace,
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
            2 * self.position_radix_count * 256,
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
        self.position_hidden_projection = ConfiguredProjection(
            document_latent_dim,
            document_latent_dim * 2,
            replace(
                projection,
                seed=projection.seed + 20,
                rht_seed=projection.rht_seed + 20,
            ),
            seed_offset=0,
            human_sand_workspace=human_sand_workspace,
            device=device,
            dtype=dtype,
        )
        self.position_output_projection = ConfiguredProjection(
            document_latent_dim * 2,
            document_latent_dim,
            replace(
                projection,
                seed=projection.seed + 21,
                rht_seed=projection.rht_seed + 21,
            ),
            seed_offset=0,
            human_sand_workspace=human_sand_workspace,
            device=device,
            dtype=dtype,
        )
        self.document_source_projection = ConfiguredProjection(
            8,
            document_latent_dim,
            replace(
                projection,
                bias=False,
                seed=projection.seed + 22,
                rht_seed=projection.rht_seed + 22,
            ),
            seed_offset=0,
            human_sand_workspace=human_sand_workspace,
            device=device,
            dtype=dtype,
        )
        self.document_input_norm = nn.LayerNorm(
            document_latent_dim,
            device=device,
            dtype=dtype,
        )
        self.document_projection = ConfiguredProjection(
            document_latent_dim,
            document_latent_dim,
            replace(
                projection,
                seed=projection.seed + 23,
                rht_seed=projection.rht_seed + 23,
            ),
            seed_offset=0,
            human_sand_workspace=human_sand_workspace,
            device=device,
            dtype=dtype,
        )
        self.document_output_norm = nn.LayerNorm(
            document_latent_dim,
            device=device,
            dtype=dtype,
        )
        self.route_codes = nn.Parameter(torch.empty(
            stage_count,
            codebook_size,
            document_latent_dim,
            device=device,
            dtype=torch.float32,
        ))
        if quantizer not in ("learned_residual_vq", "finite_scalar_residual"):
            raise ValueError(f"unknown epsilon-ZTC field quantizer {quantizer!r}")
        nn.init.normal_(
            self.atom_codes,
            mean=0.0,
            std=0.01 * document_latent_dim**-0.5,
        )
        nn.init.normal_(self.atom_biases, mean=0.0, std=0.01)
        nn.init.normal_(
            self.position_embeddings.weight,
            mean=0.0,
            std=document_latent_dim**-0.5,
        )
        with torch.no_grad():
            if quantizer == "finite_scalar_residual":
                index_bits = (codebook_size - 1).bit_length()
                if 1 << index_bits != codebook_size:
                    raise ValueError(
                        "finite-scalar route codebook size must be a power of two"
                    )
                self.route_codes.zero_()
                stages = torch.arange(stage_count, device=device)[:, None, None]
                codes = torch.arange(codebook_size, device=device)[None, :, None]
                bits = torch.arange(index_bits, device=device)[None, None, :]
                dimensions = (stages * index_bits + bits) % document_latent_dim
                signs = 2.0 * ((codes >> bits) & 1).to(torch.float32) - 1.0
                stage_index = stages.expand(stage_count, codebook_size, index_bits)
                code_index = codes.expand(stage_count, codebook_size, index_bits)
                self.route_codes[stage_index, code_index, dimensions] = (
                    signs.expand(stage_count, codebook_size, index_bits)
                    * (stages.to(torch.float32) + 1.0).rsqrt()
                )
            else:
                self.route_codes.bernoulli_(0.5).mul_(2.0).sub_(1.0)
                self.route_codes.mul_(
                    torch.arange(
                        1,
                        stage_count + 1,
                        dtype=torch.float32,
                        device=device,
                    ).rsqrt()[:, None, None]
                )
                self.route_codes.add_(
                    torch.randn_like(self.route_codes) * 0.01
                )
        self.stage_count = stage_count
        self.codebook_size = codebook_size
        self.index_bits = index_bits
        self.quantizer = quantizer
        self.rate_selector = epsilon_ztc_rvq_rate_selector(rate_selector)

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
        """Evaluate the shared basis over exact ``(scale, Morton)`` pairs."""

        shifts = 8 * torch.arange(
            self.position_radix_count,
            dtype=torch.int64,
            device=positions.device,
        )
        coordinate_offsets = (
            torch.arange(2, dtype=torch.int64, device=positions.device)
            * self.position_radix_count
            * 256
        )
        digits = torch.bitwise_and(
            torch.bitwise_right_shift(
                positions[:, :, None],
                shifts[None, None, :],
            ),
            255,
        ) + coordinate_offsets[None, :, None] + 256 * torch.arange(
            self.position_radix_count,
            dtype=torch.int64,
            device=positions.device,
        )[None, None, :]
        digits = digits.flatten(1)
        embedded = self.position_embeddings(digits)
        normalized = self.position_input_norm(
            embedded * (2 * self.position_radix_count)**-0.5
        )
        hidden = self.position_hidden_projection(normalized)
        projected = self.position_output_projection(functional.silu(hidden))
        return self.position_output_norm(projected)

    def _position_features_counted_sequence(
        self,
        positions: tuple[torch.Tensor, torch.Tensor],
        address_row_base: torch.Tensor,
        logical_row_count: torch.Tensor,
        workspace: CountedEpsilonZTCFieldRVQWorkspace,
    ) -> torch.Tensor:
        """Evaluate full-sequence address features under a device terminal."""

        embedded = counted_epsilon_ztc_field_position_embedding(
            positions[0],
            positions[1],
            address_row_base,
            self.position_embeddings.weight,
            logical_row_count,
            workspace,
            radix_count=self.position_radix_count,
        )
        normalized = counted_layer_norm(
            embedded,
            self.position_input_norm.weight,
            self.position_input_norm.bias,
            self.position_input_norm.eps,
            logical_row_count,
        )
        hidden = self.position_hidden_projection.forward_with_terminal_offset(
            normalized,
            logical_row_count,
        )
        projected = self.position_output_projection.forward_with_terminal_offset(
            counted_silu(hidden, logical_row_count),
            logical_row_count,
        )
        features = counted_layer_norm(
            projected,
            self.position_output_norm.weight,
            self.position_output_norm.bias,
            self.position_output_norm.eps,
            logical_row_count,
        )
        return copy_counted_epsilon_ztc_features(
            features,
            logical_row_count,
            workspace.position_features,
            workspace.position_feature_gradient,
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
        normalized = self.document_input_norm(
            moment.to(self.position_embeddings.weight.dtype)
        )
        projected = self.document_projection(normalized)
        return self.document_output_norm(projected).float()

    def _document_moment_sums(
        self,
        source: torch.Tensor,
        features: torch.Tensor,
        document_ids: torch.Tensor,
        document_count: int,
    ) -> torch.Tensor:
        """Reduce field rows to the additive statistic used by the RVQ."""

        projected_source = self.document_source_projection(
            source.to(self.position_embeddings.weight.dtype)
        )
        row_moments = projected_source.float() * features.float()
        return torch.zeros(
            document_count,
            row_moments.shape[-1],
            dtype=row_moments.dtype,
            device=row_moments.device,
        ).index_add_(0, document_ids, row_moments)

    def _document_latents_counted(
        self,
        source: torch.Tensor,
        features: torch.Tensor,
        document_ids: torch.Tensor,
        document_offsets: torch.Tensor,
        logical_row_count: torch.Tensor,
        workspace: CountedEpsilonZTCFieldRVQWorkspace,
    ) -> torch.Tensor:
        """Encode document moments without observing unused row capacity."""

        projected_source = (
            self.document_source_projection.forward_with_terminal_offset(
                copy_counted_epsilon_ztc_features(
                    source,
                    logical_row_count,
                    workspace.source_projection_input,
                    workspace.source_projection_input_gradient,
                ),
                logical_row_count,
            )
        )
        document_count = document_offsets.shape[0] - 1
        moment = counted_epsilon_ztc_document_moments(
            projected_source,
            features,
            document_ids,
            logical_row_count,
            workspace,
            document_count=document_count,
        )
        lengths = document_offsets.diff().to(moment.dtype).clamp_min(1.0)
        normalized = self.document_input_norm(
            (moment / lengths[:, None]).to(
                self.position_embeddings.weight.dtype
            )
        )
        projected = self.document_projection(normalized)
        return self.document_output_norm(projected).float()

    def _quantize_document_latents(
        self,
        latents: torch.Tensor,
        rng_state: torch.Tensor,
        sampling_temperatures: torch.Tensor | None = None,
        active_stage_counts: torch.Tensor | None = None,
    ) -> EpsilonZTCDocumentQuantization:
        """Sample learned residual codes and fit the selected RVQ prefix."""

        if active_stage_counts is None:
            active_stage_counts = torch.full(
                (latents.shape[0],),
                self.stage_count,
                dtype=torch.int32,
                device=latents.device,
            )
        route_search = (
            finite_scalar_residual_route_ids
            if self.quantizer == "finite_scalar_residual"
            else residual_vq_route_ids
        )
        stage_ids = route_search(
            latents,
            self.route_codes,
            sampling_temperatures,
            rng_state=rng_state,
        )
        stages = torch.arange(
            self.stage_count,
            dtype=torch.int64,
            device=stage_ids.device,
        )[None]
        selected = self.route_codes[
            stages,
            stage_ids,
        ]
        if self.rate_selector is not None:
            active_stage_counts = self.rate_selector(
                latents,
                selected,
                active_stage_counts,
            )
        preceding = torch.cat((
            torch.zeros_like(selected[:, :1]),
            selected.cumsum(dim=1)[:, :-1],
        ), dim=1)
        residuals = latents[:, None] - preceding
        scale = latents.detach().square().mean().clamp_min(1.0)
        active = torch.arange(
            self.stage_count,
            dtype=torch.int32,
            device=latents.device,
        )[None].lt(active_stage_counts[:, None]).to(latents.dtype)
        active_count = active.sum().clamp_min(1.0)
        return EpsilonZTCDocumentQuantization(
            stage_ids=stage_ids,
            active_stage_counts=active_stage_counts,
            fit_loss=(
                (
                    (selected - residuals.detach()).square()
                    * active[:, :, None]
                ).sum() / (active_count * selected.shape[-1])
                + 0.25
                * (
                    (selected.detach() - residuals).square()
                    * active[:, :, None]
                ).sum() / (active_count * selected.shape[-1])
            ) / scale,
        )

    def _selected_program_contributions(
        self,
        features: torch.Tensor,
        document_ids: torch.Tensor,
        document_offsets: torch.Tensor,
        token_ids: torch.Tensor,
        token_document_offsets: torch.Tensor,
        active_stage_counts: torch.Tensor,
    ) -> torch.Tensor:
        """Project every retained row without gathered row-by-atom tensors."""

        return sparse_epsilon_ztc_program_contributions(
            features,
            document_ids,
            document_offsets,
            document_offsets.new_zeros(()),
            token_ids,
            token_document_offsets,
            active_stage_counts,
            self.atom_codes,
            self.atom_biases,
        )

    def _decode_stage_ids(
        self,
        token_ids: torch.Tensor,
        token_document_offsets: torch.Tensor,
        active_stage_counts: torch.Tensor,
        document_offsets: torch.Tensor,
        positions: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        document_ids = self._document_ids(
            document_offsets,
            positions.shape[0],
        )
        features = self._position_features(positions)
        return self.base_field[None] + self._selected_program_contributions(
            features,
            document_ids,
            document_offsets,
            token_ids,
            token_document_offsets,
            active_stage_counts,
        )

    def _decode_stage_ids_counted(
        self,
        token_ids: torch.Tensor,
        token_document_offsets: torch.Tensor,
        active_stage_counts: torch.Tensor,
        document_ids: torch.Tensor,
        document_offsets: torch.Tensor,
        positions: tuple[torch.Tensor, torch.Tensor],
        row_base: torch.Tensor,
        logical_row_count: torch.Tensor,
        workspace: CountedEpsilonZTCFieldRVQWorkspace,
    ) -> torch.Tensor:
        """Decode a Kcap field while the device count owns row presence."""

        features = self._position_features_counted_sequence(
            positions,
            row_base,
            logical_row_count,
            workspace,
        )
        return counted_bias(
            sparse_epsilon_ztc_program_contributions(
                features,
                document_ids,
                document_offsets,
                row_base,
                token_ids,
                token_document_offsets,
                active_stage_counts,
                self.atom_codes,
                self.atom_biases,
                logical_row_count,
                output=workspace.program_contributions,
            ),
            self.base_field,
            logical_row_count,
        )

    def decode(
        self,
        token_ids: torch.Tensor,
        token_document_offsets: torch.Tensor,
        active_stage_counts: torch.Tensor,
        candidate_document_offsets: torch.Tensor,
        candidate_positions: torch.Tensor,
    ) -> ContinuousEpsilonZTCField:
        """Reconstruct a ragged field from a public prefix-code carrier."""

        return ContinuousEpsilonZTCField.from_vectors(
            self._decode_stage_ids(
                token_ids,
                token_document_offsets,
                active_stage_counts,
                candidate_document_offsets,
                candidate_positions,
            )
        )

    def decode_counted(
        self,
        token_ids: torch.Tensor,
        token_document_offsets: torch.Tensor,
        active_stage_counts: torch.Tensor,
        candidate_document_ids: torch.Tensor,
        candidate_document_offsets: torch.Tensor,
        candidate_positions: tuple[torch.Tensor, torch.Tensor],
        candidate_row_base: torch.Tensor,
        logical_row_count: torch.Tensor,
        workspace: CountedEpsilonZTCFieldRVQWorkspace,
    ) -> ContinuousEpsilonZTCField:
        """Reconstruct into stable storage without shape-valued expansion."""

        return ContinuousEpsilonZTCField.from_vectors(
            self._decode_stage_ids_counted(
                token_ids,
                token_document_offsets,
                active_stage_counts,
                candidate_document_ids,
                candidate_document_offsets,
                candidate_positions,
                candidate_row_base,
                logical_row_count,
                workspace,
            )
        )

    def decode_counted_sequence(
        self,
        token_ids: torch.Tensor,
        token_document_offsets: torch.Tensor,
        active_stage_counts: torch.Tensor,
        candidate_document_offsets: torch.Tensor,
        candidate_positions: tuple[torch.Tensor, torch.Tensor],
        logical_row_count: torch.Tensor,
        workspace: CountedEpsilonZTCFieldRVQWorkspace,
    ) -> ContinuousEpsilonZTCField:
        """Decode one complete flat ``(scale, Morton ordinal)`` row slab."""

        bounded_offsets, document_ids = prepare_counted_epsilon_ztc_documents(
            workspace,
            candidate_document_offsets,
            logical_row_count,
        )
        features = self._position_features_counted_sequence(
            candidate_positions,
            bounded_offsets[:1],
            logical_row_count,
            workspace,
        )
        contributions = sparse_epsilon_ztc_program_contributions(
            features,
            document_ids,
            bounded_offsets,
            bounded_offsets[:1],
            token_ids,
            token_document_offsets,
            active_stage_counts,
            self.atom_codes,
            self.atom_biases,
            logical_row_count,
            output=workspace.program_contributions,
        )
        return ContinuousEpsilonZTCField.from_vectors(
            counted_bias(
                contributions,
                self.base_field,
                logical_row_count,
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
            spread = log_critical_epsilon[row_validity].float().std().clamp_min(
                1.0e-3
            )
            self.atom_biases.normal_()
            self.atom_biases.mul_(spread * 0.01)

    def initialize_from_field_(self, field_vector: torch.Tensor) -> None:
        """Make the short program reproduce one measured field at step zero."""

        with torch.no_grad():
            self.base_field.copy_(field_vector.to(self.base_field))

    def forward(
        self,
        field: ContinuousEpsilonZTCField,
        document_offsets: torch.Tensor,
        positions: torch.Tensor,
        rng_state: torch.Tensor,
    ) -> EpsilonZTCFieldRVQEncoding:
        source = field.vectors().float()
        document_ids = self._document_ids(
            document_offsets,
            source.shape[0],
        )
        document_count = document_offsets.shape[0] - 1
        reconstructed = self.base_field[None].expand_as(source)
        scale = source.detach().square().mean().clamp_min(1.0)
        features = self._position_features(positions)
        document_latents = self._document_latents(
            source,
            features,
            document_ids,
            document_offsets.diff(),
        )
        quantized = self._quantize_document_latents(
            document_latents,
            rng_state,
        )
        stage_ids = quantized.stage_ids
        stage_offsets = self.codebook_size * torch.arange(
            self.stage_count,
            dtype=torch.int64,
            device=stage_ids.device,
        )
        flat_stage_ids = (stage_ids + stage_offsets).reshape(-1)
        active_stage_ids = torch.arange(
            self.stage_count,
            dtype=quantized.active_stage_counts.dtype,
            device=stage_ids.device,
        )[None].lt(quantized.active_stage_counts[:, None]).reshape(-1)
        counts = torch.zeros(
            self.stage_count * self.codebook_size,
            dtype=torch.float32,
            device=stage_ids.device,
        ).scatter_add_(
            0,
            flat_stage_ids,
            active_stage_ids.to(torch.float32),
        ).reshape(self.stage_count, self.codebook_size)
        probability = counts / counts.sum(dim=-1, keepdim=True).clamp_min(
            1.0
        )
        entropy_bits_per_document = -(
            probability * probability.clamp_min(1.0e-12).log2()
        ).sum()
        token_offsets = torch.cat((
            torch.zeros(1, dtype=torch.int64, device=source.device),
            quantized.active_stage_counts.to(torch.int64).cumsum(0),
        ))
        token_ids = stage_ids.reshape(-1)[active_stage_ids]
        reconstructed = (
            reconstructed
            + self._selected_program_contributions(
                features,
                document_ids,
                document_offsets,
                token_ids,
                token_offsets,
                quantized.active_stage_counts,
            )
        )
        field_fit_loss = (
            (reconstructed - source.detach()).square().mean()
            + 0.25
            * (reconstructed.detach() - source).square().mean()
        ) / scale
        # The public field program owns the forward value.  Replace only its
        # gradient with the direct estimator gradient so routing trains the
        # policy that made the mistake, while ``fit_loss`` trains the codec.
        straight_through = source + (reconstructed - source).detach()
        return EpsilonZTCFieldRVQEncoding(
            token_ids=token_ids,
            token_document_offsets=token_offsets,
            active_stage_counts=quantized.active_stage_counts,
            field=ContinuousEpsilonZTCField.from_vectors(straight_through),
            fit_loss=field_fit_loss + quantized.fit_loss,
            field_fit_loss=field_fit_loss,
            latent_fit_loss=quantized.fit_loss,
            entropy_bits_per_document=entropy_bits_per_document,
        )

    def forward_counted(
        self,
        field: ContinuousEpsilonZTCField,
        document_offsets: torch.Tensor,
        positions: torch.Tensor,
        logical_row_count: torch.Tensor,
        workspace: CountedEpsilonZTCFieldRVQWorkspace,
        rng_state: torch.Tensor,
        sampling_temperatures: torch.Tensor | None = None,
        active_stage_counts: torch.Tensor | None = None,
    ) -> EpsilonZTCFieldRVQEncoding:
        """Encode one Kcap field with device-owned row presence.

        The operation never expands document IDs, compacts rows, or evaluates
        any field, position, moment, reconstruction, or fit operand beyond the
        device terminal.  A and B call this identical method with distinct
        caller-owned workspaces so neither encode can overwrite saved tensors.
        """

        bounded_offsets, document_ids = prepare_counted_epsilon_ztc_documents(
            workspace,
            document_offsets,
            logical_row_count,
        )
        source = counted_epsilon_ztc_field_vectors(
            field.log_critical_epsilon,
            field.precision,
            logical_row_count,
            workspace,
        )
        features = self._position_features_counted_sequence(
            positions,
            bounded_offsets[:1],
            logical_row_count,
            workspace,
        )
        document_latents = self._document_latents_counted(
            source,
            features,
            document_ids,
            bounded_offsets,
            logical_row_count,
            workspace,
        )
        quantized = self._quantize_document_latents(
            document_latents,
            rng_state,
            sampling_temperatures,
            active_stage_counts,
        )
        stage_ids = quantized.stage_ids
        token_ids, token_offsets, entropy_bits_per_document = (
            publish_counted_epsilon_ztc_program_statistics(
                workspace,
                stage_ids,
                quantized.active_stage_counts,
            )
        )
        contributions = sparse_epsilon_ztc_program_contributions(
            features,
            document_ids,
            bounded_offsets,
            bounded_offsets[:1],
            token_ids,
            token_offsets,
            quantized.active_stage_counts,
            self.atom_codes,
            self.atom_biases,
            logical_row_count,
            output=workspace.program_contributions,
        )
        reconstructed, public = counted_epsilon_ztc_reconstruction(
            contributions,
            self.base_field,
            source,
            logical_row_count,
            workspace,
        )
        field_fit_loss = counted_epsilon_ztc_field_fit_loss(
            source,
            reconstructed,
            logical_row_count,
            workspace,
        )
        return EpsilonZTCFieldRVQEncoding(
            token_ids=token_ids,
            token_document_offsets=token_offsets,
            active_stage_counts=quantized.active_stage_counts,
            field=ContinuousEpsilonZTCField(
                log_critical_epsilon=public[:, :4],
                precision=counted_epsilon_ztc_public_precision(
                    public,
                    logical_row_count,
                    workspace,
                ),
            ),
            fit_loss=field_fit_loss + quantized.fit_loss,
            field_fit_loss=field_fit_loss,
            latent_fit_loss=quantized.fit_loss,
            entropy_bits_per_document=entropy_bits_per_document,
        )


class _EpsilonZTCFieldHead(nn.Module):
    """Emit a complete continuous field without receiving epsilon as input."""

    def __init__(
        self,
        config: EpsilonZTCFieldEstimatorConfig,
        *,
        input_dim: int,
        human_sand_workspace: HumanSandExecutionWorkspace,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.contextualizer = CausalSampleableHead(
            replace(config.contextualizer, input_dim=input_dim),
            human_sand_workspace=human_sand_workspace,
            device=device,
            dtype=dtype,
        )
        nn.init.normal_(
            self.contextualizer.state_projection.weight,
            mean=0.0,
            std=0.01 * config.contextualizer.hidden_dim**-0.5,
        )
        nn.init.zeros_(self.contextualizer.state_projection.bias)
        self.minimum_precision = float(config.minimum_precision)
        self.context_length = int(config.contextualizer.context_length)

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
            bias[4:8].copy_(
                raw_precision.to(bias).expand_as(bias[4:8])
            )
            bias[8:].zero_()

    def initialize_from_field_(self, field_vector: torch.Tensor) -> None:
        """Center the estimator on a corpus-supported continuous field."""

        desired_precision = (
            field_vector[4:].exp() - self.minimum_precision
        ).clamp_min(1.0e-4)
        raw_precision = torch.log(torch.expm1(desired_precision))
        with torch.no_grad():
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
        block_mask: BlockMask,
    ) -> EpsilonZTCFieldHeadResult:
        contextual = self.contextualizer.contextualize_masked(
            states,
            positions,
            query_indices,
            block_mask,
        )
        return EpsilonZTCFieldHeadResult(
            field=self._field_from_contextual(contextual),
            contextual_states=contextual,
        )

    def forward_counted(
        self,
        states: torch.Tensor,
        positions: torch.Tensor,
        query_indices: torch.Tensor,
        block_mask: BlockMask,
        packed_logical_row_count: torch.Tensor,
        query_logical_row_count: torch.Tensor,
    ) -> EpsilonZTCFieldHeadResult:
        """Emit field rows without evaluating either packed-capacity tail."""

        contextual = self.contextualizer.contextualize_masked_counted(
            states,
            positions,
            query_indices,
            block_mask,
            packed_logical_row_count,
            query_logical_row_count,
        )
        parameters = self.contextualizer.project_state_counted(
            contextual,
            query_logical_row_count,
        )
        return EpsilonZTCFieldHeadResult(
            field=ContinuousEpsilonZTCField(
                log_critical_epsilon=parameters[:, :4],
                precision=counted_softplus(
                    parameters[:, 4:],
                    query_logical_row_count,
                    offset=self.minimum_precision,
                ),
            ),
            contextual_states=contextual,
        )

    def _field_from_contextual(
        self,
        contextual: torch.Tensor,
    ) -> ContinuousEpsilonZTCField:
        parameters = self.contextualizer.project_state(contextual).float()
        return ContinuousEpsilonZTCField(
            log_critical_epsilon=parameters[:, :4],
            precision=(
                functional.softplus(parameters[:, 4:])
                + self.minimum_precision
            ),
        )

    @torch.no_grad()
    def sample_prefill(
        self,
        states: torch.Tensor,
        document_offsets: torch.Tensor,
        positions: torch.Tensor,
        query_indices: torch.Tensor,
        block_mask: BlockMask,
    ) -> EpsilonZTCFieldSample:
        sampled = self.contextualizer.sample_prefill(
            states,
            document_offsets,
            positions,
            query_indices,
            block_mask,
        )
        return EpsilonZTCFieldSample(
            field=self._field_from_contextual(sampled.contextual),
            cache=sampled.cache,
        )

    @torch.no_grad()
    def sample_append(
        self,
        states: torch.Tensor,
        document_offsets: torch.Tensor,
        positions: torch.Tensor,
        cache: CausalSampleableCache,
    ) -> EpsilonZTCFieldSample:
        sampled = self.contextualizer.sample_append(
            states,
            document_offsets,
            positions,
            cache,
        )
        return EpsilonZTCFieldSample(
            field=self._field_from_contextual(sampled.contextual),
            cache=sampled.cache,
        )

class EpsilonZTCFieldEstimator(nn.Module):
    """Apply one literal continuous-field operation to any packed stream."""

    def __init__(
        self,
        config: EpsilonZTCFieldEstimatorConfig,
        *,
        input_dim: int,
        human_sand_workspace: HumanSandExecutionWorkspace,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.head = _EpsilonZTCFieldHead(
            config,
            input_dim=input_dim,
            human_sand_workspace=human_sand_workspace,
            device=device,
            dtype=dtype,
        )
        self.rvq = EpsilonZTCFieldRVQ(
            config.rvq_stage_count,
            config.rvq_codebook_size,
            config.rvq_document_latent_dim,
            config.rvq_index_bits,
            config.quantizer,
            config.rvq_rate_selector,
            projection=config.contextualizer.projection,
            human_sand_workspace=human_sand_workspace,
            device=device,
            dtype=dtype,
        )
        self.context_length = config.contextualizer.context_length

    def initialize_from_targets_(
        self,
        targets: EpsilonZTCFieldTargets,
    ) -> None:
        self.head.initialize_from_targets_(
            targets.log_critical_epsilon,
            targets.validity,
        )
        self.rvq.initialize_from_targets_(
            targets.log_critical_epsilon,
            targets.validity,
        )

    def initialize_from_field_(self, field_vector: torch.Tensor) -> None:
        """Initialize both halves of the shared estimator from one field."""

        self.head.initialize_from_field_(field_vector)
        self.rvq.initialize_from_field_(field_vector)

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

    def estimate_field(
        self,
        sequence: PackedEpsilonZTCSequence,
    ) -> ContinuousEpsilonZTCField:
        """Estimate the direct policy field without fitting its RVQ codec."""

        return self.head(
            sequence.states,
            sequence.document_offsets,
            sequence.positions,
            sequence.query_indices,
            sequence.contextualizer_block_mask,
        ).field

    def estimate_field_counted(
        self,
        sequence: PackedEpsilonZTCSequence,
    ) -> ContinuousEpsilonZTCField:
        """Estimate the direct field under packed and query terminals."""

        return self.head.forward_counted(
            sequence.states,
            sequence.positions,
            sequence.query_indices,
            sequence.contextualizer_block_mask,
            sequence.packed_logical_row_count,
            sequence.field_logical_row_count,
        ).field

    def forward(
        self,
        sequence: PackedEpsilonZTCSequence,
        rvq_rng_state: torch.Tensor,
    ) -> EpsilonZTCFieldEstimate:
        # This is the deliberately shallow common A/B operation.  Recomputing
        # it during backward doubled its attention and RVQ work while saving a
        # negligible fraction of the backbone activation footprint.
        head_result = self.head.forward_counted(
            sequence.states,
            sequence.positions,
            sequence.query_indices,
            sequence.contextualizer_block_mask,
            sequence.packed_logical_row_count,
            sequence.field_logical_row_count,
        )
        field = head_result.field
        pre_rvq_context_finite_fraction = torch.isfinite(
            head_result.contextual_states
        ).float().mean()
        pre_rvq_field_finite_fraction = torch.stack((
            torch.isfinite(field.log_critical_epsilon).float().mean(),
            torch.isfinite(field.precision).float().mean(),
        )).mean()
        program = self.rvq(
            field,
            sequence.field_document_offsets,
            sequence.field_positions,
            rvq_rng_state,
        )
        return EpsilonZTCFieldEstimate(
            field=field,
            program=program,
            contextual_states=head_result.contextual_states,
            pre_rvq_context_finite_fraction=(
                pre_rvq_context_finite_fraction
            ),
            pre_rvq_field_finite_fraction=pre_rvq_field_finite_fraction,
        )

    def forward_counted(
        self,
        sequence: PackedEpsilonZTCSequence,
        workspace: CountedEpsilonZTCFieldRVQWorkspace,
        *,
        rvq_sampling_temperatures: torch.Tensor | None = None,
        rvq_active_stage_counts: torch.Tensor | None = None,
        rvq_rng_state: torch.Tensor,
    ) -> EpsilonZTCFieldEstimate:
        """Apply the one shared A/B estimator and counted RVQ boundary."""

        head_result = self.head.forward_counted(
            sequence.states,
            sequence.positions,
            sequence.query_indices,
            sequence.contextualizer_block_mask,
            sequence.packed_logical_row_count,
            sequence.field_logical_row_count,
        )
        field = head_result.field
        pre_rvq_context_finite_fraction = torch.isfinite(
            head_result.contextual_states
        ).float().mean()
        pre_rvq_field_finite_fraction = torch.stack((
            torch.isfinite(field.log_critical_epsilon).float().mean(),
            torch.isfinite(field.precision).float().mean(),
        )).mean()
        program = self.rvq.forward_counted(
            field,
            sequence.field_document_offsets,
            sequence.field_positions,
            sequence.field_logical_row_count,
            workspace,
            rvq_rng_state,
            rvq_sampling_temperatures,
            rvq_active_stage_counts,
        )
        return EpsilonZTCFieldEstimate(
            field=field,
            program=program,
            contextual_states=head_result.contextual_states,
            pre_rvq_context_finite_fraction=(
                pre_rvq_context_finite_fraction
            ),
            pre_rvq_field_finite_fraction=pre_rvq_field_finite_fraction,
        )

    @torch.no_grad()
    def sample_prefill(
        self,
        sequence: PackedEpsilonZTCSequence,
    ) -> EpsilonZTCFieldSample:
        """Query direct field values without fitting a transport program."""

        return self.head.sample_prefill(
            sequence.states,
            sequence.document_offsets,
            sequence.positions,
            sequence.query_indices,
            sequence.contextualizer_block_mask,
        )

    @torch.no_grad()
    def sample_append(
        self,
        states: torch.Tensor,
        document_offsets: torch.Tensor,
        positions: torch.Tensor,
        cache: CausalSampleableCache,
    ) -> EpsilonZTCFieldSample:
        """Append direct field queries through the shared cached head."""

        return self.head.sample_append(
            states,
            document_offsets,
            positions,
            cache,
        )

    def build_block_mask(
        self,
        document_offsets: torch.Tensor,
        positions: torch.Tensor,
    ) -> BlockMask:
        """Build linear-storage geometry for the common A/B field head.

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
        return build_sparse_packed_local_causal_block_mask(
            document_offsets=document_offsets,
            document_ids=document_ids,
            positions=positions,
            local_window=self.context_length,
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
    "CountedEpsilonZTCFieldRVQWorkspace",
    "ContinuousEpsilonZTCField",
    "EpsilonZTCDocumentQuantization",
    "EpsilonZTCFieldEstimate",
    "EpsilonZTCFieldEstimator",
    "EpsilonZTCFieldEstimatorConfig",
    "EpsilonZTCFieldRVQ",
    "EpsilonZTCFieldRVQCode",
    "EpsilonZTCFieldRVQEncoding",
    "EpsilonZTCFieldSample",
    "PackedEpsilonZTCSequence",
    "allocate_counted_epsilon_ztc_field_rvq_workspace",
    "epsilon_ztc_mask_logits",
]
