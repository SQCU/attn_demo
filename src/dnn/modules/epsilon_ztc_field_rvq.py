"""Document-program RVQ for continuous epsilon-ZTC fields."""

from __future__ import annotations

from dataclasses import replace

import torch

from src.dnn.modules.counted_document_ids import counted_document_ids
import torch.nn.functional as functional
from torch import nn
from de_fault_transformer.factorized_projection import (
    ConfiguredProjection,
    IndependentProjectionConfig,
)
from de_fault_transformer.counted_terminal import (
    counted_bias,
    counted_layer_norm,
    counted_silu,
)

from .counted_epsilon_ztc_document_moments import counted_epsilon_ztc_document_moments
from .counted_epsilon_ztc_feature_copy import copy_counted_epsilon_ztc_features
from .counted_epsilon_ztc_field_fit import counted_epsilon_ztc_field_fit_loss
from .counted_epsilon_ztc_field_vectors import counted_epsilon_ztc_field_vectors
from .counted_epsilon_ztc_position_embedding import counted_epsilon_ztc_field_position_embedding
from .counted_epsilon_ztc_public_precision import counted_epsilon_ztc_public_precision
from .counted_epsilon_ztc_reconstruction import counted_epsilon_ztc_reconstruction
from .counted_epsilon_ztc_rvq_documents import prepare_counted_epsilon_ztc_documents
from .counted_epsilon_ztc_rvq_program import publish_counted_epsilon_ztc_program_statistics
from .counted_epsilon_ztc_rvq_workspace import CountedEpsilonZTCFieldRVQWorkspace
from .epsilon_ztc_field_types import (
    ContinuousEpsilonZTCField,
    EpsilonZTCDocumentQuantization,
    EpsilonZTCFieldRVQEncoding,
)
from .epsilon_ztc_field_initialization import epsilon_ztc_target_initial_field
from .epsilon_ztc_rvq_rate import (
    EpsilonZTCRVQRateConfig,
    epsilon_ztc_rvq_rate_selector,
)
from .epsilon_ztc_sparse_projection import sparse_epsilon_ztc_program_contributions
from .rvq_route_search import finite_scalar_residual_route_ids, residual_vq_route_ids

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
        # EMA cell-mean state for the finite-scalar path (REFERENCE:
        # SoundStream/VQ-VAE EMA codebooks; adaptive optimizers are
        # unsuitable cluster-mean estimators, the documented shot-12
        # pathology).  Non-persistent: re-warms on resume, checkpoint ABI
        # unchanged.
        self.register_buffer(
            "route_code_ema_counts",
            torch.zeros(
                stage_count, codebook_size, device=device, dtype=torch.float32
            ),
            persistent=False,
        )
        self.register_buffer(
            "route_code_ema_sums",
            torch.zeros(
                stage_count,
                codebook_size,
                document_latent_dim,
                device=device,
                dtype=torch.float32,
            ),
            persistent=False,
        )
        if quantizer not in ("learned_residual_vq", "finite_scalar_residual"):
            raise ValueError(f"unknown epsilon-ZTC field quantizer {quantizer!r}")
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
                    * torch.pow(
                        stages.new_tensor(0.5, dtype=torch.float32),
                        stages.to(torch.float32),
                    )
                )
            else:
                self.route_codes.normal_()
                self.route_codes.div_(
                    self.route_codes.norm(dim=-1, keepdim=True).clamp_min(1.0e-12)
                )
                self.route_codes.mul_(
                    document_latent_dim**0.5
                    * torch.pow(
                        self.route_codes.new_tensor(0.5),
                        torch.arange(
                            stage_count,
                            dtype=torch.float32,
                            device=device,
                        ),
                    )[:, None, None]
                )
            self.route_codes[:, 0].zero_()
        self.stage_count = stage_count
        self.codebook_size = codebook_size
        self.index_bits = index_bits
        self.quantizer = quantizer
        self.rate_selector = epsilon_ztc_rvq_rate_selector(rate_selector)
        self._initialize_progressive_atoms_(0.01)

    def _initialize_progressive_atoms_(
        self,
        residual_scale: float | torch.Tensor,
    ) -> None:
        """Align decoder atoms to selector codes around an exact identity code."""

        with torch.no_grad():
            directions = self.route_codes / self.route_codes.norm(
                dim=-1,
                keepdim=True,
            ).clamp_min(1.0e-12)
            stage_scale = torch.pow(
                directions.new_tensor(0.5),
                torch.arange(
                    self.stage_count,
                    dtype=torch.float32,
                    device=directions.device,
                ),
            )
            scale = torch.as_tensor(
                residual_scale,
                dtype=directions.dtype,
                device=directions.device,
            )
            for coordinate in range(8):
                self.atom_codes[:, :, coordinate].copy_(
                    torch.roll(
                        directions,
                        shifts=coordinate * 7,
                        dims=-1,
                    )
                    * (scale * stage_scale[:, None, None])
                )
            bias_dimensions = torch.arange(
                8,
                dtype=torch.int64,
                device=directions.device,
            ).remainder(directions.shape[-1])
            self.atom_biases.copy_(
                directions.index_select(-1, bias_dimensions)
                * (scale * stage_scale[:, None, None])
            )
            self.atom_codes[:, 0].zero_()
            self.atom_biases[:, 0].zero_()

    @staticmethod
    def _document_ids(
        document_offsets: torch.Tensor,
        row_count: int,
    ) -> torch.Tensor:
        return counted_document_ids(document_offsets, row_count)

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
            self.position_embeddings,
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
        if self.quantizer == "finite_scalar_residual" and self.training:
            with torch.no_grad():
                # EMA ownership of the route codes: per visited
                # (stage, id) cell, codes track the running mean of the
                # residuals assigned to them.  Sign-derived ids never
                # decode unvisited cells, so no revival pass is needed.
                decay = 0.99  # REFERENCE: standard VQ-VAE EMA decay.
                stage_base = torch.arange(
                    self.stage_count,
                    dtype=torch.int64,
                    device=stage_ids.device,
                )[None] * self.codebook_size
                flat_ids = (stage_base + stage_ids).reshape(-1)
                flat_residuals = residuals.detach().reshape(
                    -1, residuals.shape[-1]
                )
                counts = torch.zeros(
                    self.stage_count * self.codebook_size,
                    device=flat_ids.device,
                    dtype=torch.float32,
                ).index_add_(0, flat_ids, torch.ones_like(
                    flat_ids, dtype=torch.float32
                ))
                sums = torch.zeros(
                    self.stage_count * self.codebook_size,
                    residuals.shape[-1],
                    device=flat_ids.device,
                    dtype=torch.float32,
                ).index_add_(0, flat_ids, flat_residuals.float())
                self.route_code_ema_counts.mul_(decay).add_(
                    counts.reshape(self.stage_count, self.codebook_size),
                    alpha=1.0 - decay,
                )
                self.route_code_ema_sums.mul_(decay).add_(
                    sums.reshape(
                        self.stage_count,
                        self.codebook_size,
                        residuals.shape[-1],
                    ),
                    alpha=1.0 - decay,
                )
                visited = self.route_code_ema_counts > 1.0e-3
                means = self.route_code_ema_sums / (
                    self.route_code_ema_counts.clamp_min(1.0e-6)[..., None]
                )
                self.route_codes.data[visited] = means[visited]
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
                    # EMA owns the codes on the finite-scalar path; the
                    # code-side gradient is detached so Adam and the EMA
                    # never write the same parameters.
                    (selected.detach() - residuals.detach()).square()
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
        base, spread = epsilon_ztc_target_initial_field(
            log_critical_epsilon,
            validity,
        )
        with torch.no_grad():
            self.base_field.copy_(base)
        self._initialize_progressive_atoms_(spread * 0.01)

    def initialize_from_field_(self, field_vector: torch.Tensor) -> None:
        """Make the short program reproduce one measured field at step zero."""

        with torch.no_grad():
            self.base_field.copy_(field_vector.to(self.base_field))


    @staticmethod
    def _scale_balanced_field_fit(
        reconstructed: torch.Tensor,
        source: torch.Tensor,
        document_ids: torch.Tensor,
        document_starts: torch.Tensor,
        row_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Scale-balanced companion to the row-uniform field fit.

        Coarse rows are few (four-child law: row density grows 4x per
        scale) but carry the route-critical energy; a row-uniform mean
        gives them vanishing gradient share, which the overfit probe
        measured as 19x coarse-prefix damage in program-decoded routes.
        Harmonic weighting by within-document row index gives each scale
        octave an approximately equal share (FORCED: the same
        equal-mass-per-octave principle as the endorsed log-uniform
        budget law), with no scale-id plumbing.
        """

        rows = torch.arange(
            source.shape[0], dtype=torch.int64, device=source.device
        )
        within = (rows - document_starts.gather(0, document_ids)).clamp_min(0)
        weights = 1.0 / (within.to(torch.float32) + 1.0)
        if row_mask is not None:
            weights = weights * row_mask.to(weights.dtype)
        denominator = weights.sum().clamp_min(1.0e-6)
        source_energy = (
            (weights * source.detach().square().mean(dim=-1)).sum()
            / denominator
        ).clamp_min(1.0)
        error = (reconstructed - source.detach()).square().mean(dim=-1)
        commitment = (reconstructed.detach() - source).square().mean(dim=-1)
        return (
            (weights * error).sum() + 0.25 * (weights * commitment).sum()
        ) / (denominator * source_energy)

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
        field_fit_loss = field_fit_loss + self._scale_balanced_field_fit(
            reconstructed,
            source,
            document_ids,
            document_offsets[:-1],
            None,
        )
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
        counted_rows = torch.arange(
            source.shape[0], dtype=torch.int64, device=source.device
        )
        field_fit_loss = field_fit_loss + self._scale_balanced_field_fit(
            reconstructed,
            source,
            document_ids,
            bounded_offsets[:-1],
            counted_rows < logical_row_count,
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



__all__ = ["EpsilonZTCFieldRVQ"]
