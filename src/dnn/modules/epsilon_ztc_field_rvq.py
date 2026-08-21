"""Document-program RVQ for continuous epsilon-ZTC fields."""

from __future__ import annotations

from dataclasses import replace

import os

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
from .rvq_route_search import residual_vq_route_ids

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
        if quantizer not in ("learned_residual_vq", "finite_scalar_residual"):
            raise ValueError(f"unknown epsilon-ZTC field quantizer {quantizer!r}")
        if quantizer == "finite_scalar_residual":
            # True FSQ (REFERENCE: Mentzer et al., arXiv:2309.15505): the
            # per-stage code is the digit packing of a bounded rounded
            # projection; there is no learned codebook and therefore no
            # collapse, EMA, or cluster-mean optimization surface.  For a
            # 256-way stage vocabulary the decomposition is 4 dims x 4
            # levels (FORCED arithmetic: 256 = 4**4; L=2 sign codes are
            # FSQ's degenerate worst case and are not admitted).
            # Stage geometry comes from the configured id width
            # (rvq_index_bits), NOT the byte-vocabulary constant: 3 bits
            # per dim at 8 levels (FSQ sweet spot), so index_bits=63 gives
            # 21 quantized dims and per-stage ids that fill int64 exactly.
            # codebook_size remains the byte vocabulary used for prefix
            # embeddings and usage telemetry (ids are binned per byte).
            if index_bits % 3 != 0 or index_bits < 3 or index_bits > 63:
                raise ValueError(
                    "finite-scalar index bits must be a multiple of 3 in [3, 63]"
                )
            self.fsq_levels = 8
            self.fsq_dims = index_bits // 3
            self.fsq_down = nn.Parameter(
                torch.randn(
                    stage_count,
                    document_latent_dim,
                    self.fsq_dims,
                    device=device,
                    dtype=torch.float32,
                )
                * document_latent_dim**-0.5
            )
            self.fsq_up = nn.Parameter(
                torch.randn(
                    stage_count,
                    self.fsq_dims,
                    document_latent_dim,
                    device=device,
                    dtype=torch.float32,
                )
                * self.fsq_dims**-0.5
            )
            # Shared bilinear decode form: the per-id atoms are a FUNCTION
            # of the arithmetic dequant table, not free parameters.  A free
            # [stages, vocabulary] embedding only receives its own cells'
            # row gradients and, under Adam's ~lr-per-step trust region,
            # cannot travel from a 0.01-scale init to field scale inside a
            # short run -- the measured 5000x base_field/atom gradient gap.
            # Pooling all rows into one dense form removes that entirely,
            # and makes the codebook literally an embedding space over the
            # k-tree field program: any vocabulary size, same form.
            self.field_program_form = nn.Parameter(
                torch.randn(
                    document_latent_dim,
                    8,
                    document_latent_dim,
                    device=device,
                    dtype=torch.float32,
                )
                * (0.1 / document_latent_dim)
            )
            self.field_program_bias_form = nn.Parameter(
                torch.zeros(
                    document_latent_dim,
                    8,
                    device=device,
                    dtype=torch.float32,
                )
            )
        nn.init.normal_(
            self.position_embeddings.weight,
            mean=0.0,
            std=document_latent_dim**-0.5,
        )
        with torch.no_grad():
            if True:
                # route_codes serve only the learned_residual_vq path; the
                # finite-scalar path derives everything from arithmetic
                # dequantization and keeps this table as inert geometry.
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
            if self.quantizer == "finite_scalar_residual":
                # Boring field-scale initialization: the shared bilinear
                # form starts at the field's own spread, calibrated by its
                # contraction (contribution std ~ std_W * rms_L * rms_feat
                # * latent_dim), so the program decode is a full-rate
                # participant at step zero instead of starting at 1% and
                # crawling under Adam's ~lr-per-step trust region.
                latent_dim = self.fsq_up.shape[-1]
                sample_digits = torch.randint(
                    0,
                    self.fsq_levels,
                    (1024, self.stage_count, self.fsq_dims),
                    device=self.fsq_up.device,
                )
                sample_values = (
                    sample_digits.to(torch.float32)
                    * (2.0 / (self.fsq_levels - 1))
                    - 1.0
                )
                table = torch.einsum(
                    "ksf,sfd->ksd",
                    sample_values,
                    self.fsq_up.float(),
                )
                table_rms = table.pow(2).mean().sqrt().clamp_min(1.0e-6)
                # Callers pass spread*0.01; recover spread and start the
                # form at 10% of it: noise small enough not to dominate
                # the fit, close enough that the decode-group learning
                # rate can carry it to field scale within a short run.
                spread = torch.as_tensor(
                    residual_scale,
                    dtype=torch.float32,
                    device=self.field_program_form.device,
                ).clamp_min(1.0e-6) * 10.0
                self.field_program_form.normal_(
                    mean=0.0,
                    std=float(spread / (latent_dim * table_rms)),
                )
                self.field_program_bias_form.zero_()
                # The learned-table alignment below serves only the
                # learned_residual_vq path; the finite-scalar decode is
                # fully derived from the dequant arithmetic.
                return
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


    def _dequantize_stage_ids(self, ids: torch.Tensor) -> torch.Tensor:
        """Arithmetic per-id dequantization: [*] int64 -> [*, dims] values."""

        shifts = 3 * torch.arange(
            self.fsq_dims, dtype=torch.int64, device=ids.device
        )
        digits = (ids[..., None] >> shifts) & 7
        return digits.to(torch.float32) * (2.0 / (self.fsq_levels - 1)) - 1.0

    def _program_atoms(
        self,
        token_ids: torch.Tensor,
        token_document_offsets: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Decode atoms for one token stream.

        learned_residual_vq: the learned [stages, vocabulary] tables with
        the caller's token ids untouched.

        finite_scalar_residual: no vocabulary table can exist (ids span
        the full configured id width, up to 63 bits), and none is needed:
        atoms are the shared bilinear form applied to the arithmetic
        dequant of each document's published ids.  The kernel keeps its
        ABI by receiving a per-document table [stages, documents, 8, dim]
        and surrogate token ids equal to each token's document index.
        """

        if self.quantizer != "finite_scalar_residual":
            return self.atom_codes, self.atom_biases, token_ids
        documents = token_document_offsets.shape[0] - 1
        capacity = token_ids.shape[0]
        limit = torch.tensor(
            capacity - 1, dtype=torch.int64, device=token_ids.device
        )
        stage_index = torch.arange(
            self.stage_count, dtype=torch.int64, device=token_ids.device
        )
        gather_index = torch.minimum(
            token_document_offsets[:-1, None] + stage_index[None, :],
            limit,
        )
        ids_dense = token_ids.gather(0, gather_index.reshape(-1)).reshape(
            documents, self.stage_count
        )
        values = self._dequantize_stage_ids(ids_dense)  # [docs, S, dims]
        latents = torch.einsum("dsf,sfe->dse", values, self.fsq_up)
        codes = torch.einsum(
            "dse,eco->sdco", latents, self.field_program_form
        )
        biases = torch.einsum(
            "dse,ec->sdc", latents, self.field_program_bias_form
        )
        positions = torch.arange(
            capacity, dtype=token_document_offsets.dtype,
            device=token_ids.device,
        )
        surrogate = (
            torch.searchsorted(
                token_document_offsets, positions, right=True
            ) - 1
        ).clamp(0, documents - 1).to(token_ids.dtype)
        return codes.contiguous(), biases.contiguous(), surrogate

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


    def _finite_scalar_quantize(
        self,
        latents: torch.Tensor,
        rng_state: torch.Tensor,
        sampling_temperatures: torch.Tensor | None,
        active_stage_counts: torch.Tensor,
    ) -> EpsilonZTCDocumentQuantization:
        """Residual finite-scalar quantization with straight-through rounds.

        Each stage bounds a dense projection of the residual, rounds every
        coordinate to ``fsq_levels`` levels with a straight-through
        estimator, packs the digits as the public stage id, and subtracts a
        dense up-projection of the quantized values from the residual.  The
        encoder trains through the rounds; sampling temperature is dither
        in level units, so its scale is calibrated by construction and zero
        temperature is exact rounding.  The fit objective is residual
        minimization; there is no commitment term and nothing resembling a
        learned codebook.
        """

        documents = latents.shape[0]
        step = 2.0 / (self.fsq_levels - 1)
        residual = latents
        quantized_total = torch.zeros_like(latents)
        stage_id_list = []
        counter = rng_state[0].to(torch.int64)
        seed = rng_state[1].to(torch.int64)
        document_index = torch.arange(
            documents, dtype=torch.int64, device=latents.device
        )
        active = torch.arange(
            self.stage_count,
            dtype=torch.int32,
            device=latents.device,
        )[None].lt(active_stage_counts[:, None]).to(latents.dtype)
        for stage in range(self.stage_count):
            bounded = torch.tanh(residual @ self.fsq_down[stage])
            if sampling_temperatures is not None:
                # splitmix-style counter hash in wrapping signed int64
                # arithmetic (constants folded to two's complement, right
                # shifts made logical by masking the arithmetic fill).
                def _signed(constant: int) -> int:
                    return constant - (1 << 64) if constant >= 1 << 63 else constant

                def _lshr(value: torch.Tensor, shift: int) -> torch.Tensor:
                    return (value >> shift) & ((1 << (64 - shift)) - 1)

                stage_term = torch.tensor(
                    stage, dtype=torch.int64, device=latents.device
                ) * _signed(0xBF58476D1CE4E5B9)
                mixed = (
                    document_index * _signed(0x9E3779B97F4A7C15)
                    + stage_term
                    + counter * _signed(0x94D049BB133111EB)
                    + seed
                )
                mixed = mixed ^ _lshr(mixed, 30)
                mixed = mixed * _signed(0xBF58476D1CE4E5B9)
                mixed = mixed ^ _lshr(mixed, 27)
                lane = torch.arange(
                    self.fsq_dims, dtype=torch.int64, device=latents.device
                )
                mixed = mixed[:, None] + lane[None, :] * _signed(0x2545F4914F6CDD1D)
                mixed = mixed ^ _lshr(mixed, 31)
                uniform = (
                    (mixed & 0xFFFFFF).to(torch.float32) / 16777216.0 - 0.5
                )
                bounded = bounded + (
                    sampling_temperatures[:, None].to(bounded.dtype)
                    * step
                    * uniform
                )
            steps = (bounded + 1.0) * (self.fsq_levels - 1) / 2.0
            hard = steps.round().clamp(0, self.fsq_levels - 1)
            values = hard * step - 1.0
            values = bounded + (values - bounded).detach()
            digits = hard.detach().to(torch.int64)
            radix = self.fsq_levels ** torch.arange(
                self.fsq_dims, dtype=torch.int64, device=latents.device
            )
            stage_id_list.append((digits * radix[None, :]).sum(dim=-1))
            up = values @ self.fsq_up[stage]
            gate = active[:, stage][:, None]
            residual = residual - up * gate
            quantized_total = quantized_total + up * gate
        stage_ids = torch.stack(stage_id_list, dim=1)
        scale = latents.detach().square().mean().clamp_min(1.0)
        if self.rate_selector is not None:
            active_stage_counts = self.rate_selector(
                latents,
                quantized_total[:, None].expand(
                    documents, self.stage_count, latents.shape[-1]
                ),
                active_stage_counts,
            )
        fit_loss = residual.square().mean() / scale
        return EpsilonZTCDocumentQuantization(
            stage_ids=stage_ids,
            active_stage_counts=active_stage_counts,
            fit_loss=fit_loss,
        )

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
        if self.quantizer == "finite_scalar_residual":
            return self._finite_scalar_quantize(
                latents,
                rng_state,
                sampling_temperatures,
                active_stage_counts,
            )
        stage_ids = residual_vq_route_ids(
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

        program_codes, program_biases, program_tokens = self._program_atoms(
            token_ids,
            token_document_offsets,
        )
        return sparse_epsilon_ztc_program_contributions(
            features,
            document_ids,
            document_offsets,
            document_offsets.new_zeros(()),
            program_tokens,
            token_document_offsets,
            active_stage_counts,
            program_codes,
            program_biases,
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
        program_codes, program_biases, program_tokens = self._program_atoms(
            token_ids,
            token_document_offsets,
        )
        return counted_bias(
            sparse_epsilon_ztc_program_contributions(
                features,
                document_ids,
                document_offsets,
                row_base,
                program_tokens,
                token_document_offsets,
                active_stage_counts,
                program_codes,
                program_biases,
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
        program_codes, program_biases, program_tokens = self._program_atoms(
            token_ids,
            token_document_offsets,
        )
        contributions = sparse_epsilon_ztc_program_contributions(
            features,
            document_ids,
            bounded_offsets,
            bounded_offsets[:1],
            program_tokens,
            token_document_offsets,
            active_stage_counts,
            program_codes,
            program_biases,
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
        # Counted padding rows carry sentinel document ids; gather asserts
        # on them before any mask applies, so clamp the index and zero the
        # sentinel rows' weights explicitly (row_mask also covers them on
        # the counted path).
        valid = (document_ids >= 0) & (
            document_ids < document_starts.shape[0]
        )
        safe_ids = document_ids.clamp(0, document_starts.shape[0] - 1)
        within = (rows - document_starts.gather(0, safe_ids)).clamp_min(0)
        weights = valid.to(torch.float32) / (within.to(torch.float32) + 1.0)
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
        flat_stage_ids = (
            stage_ids.remainder(self.codebook_size) + stage_offsets
        ).reshape(-1)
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
        program_codes, program_biases, program_tokens = self._program_atoms(
            token_ids,
            token_offsets,
        )
        contributions = sparse_epsilon_ztc_program_contributions(
            features,
            document_ids,
            bounded_offsets,
            bounded_offsets[:1],
            program_tokens,
            token_offsets,
            quantized.active_stage_counts,
            program_codes,
            program_biases,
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
        if os.environ.get("RVQ_FIT_DEBUG"):
            with torch.no_grad():
                live = int(logical_row_count.item())
                s = source[:live].float()
                r = reconstructed[:live].float()
                b = self.base_field.float()[None, :]
                sc = s - s.mean(0, keepdim=True)
                rc = r - r.mean(0, keepdim=True)
                def _corr(a_, b_):
                    return (
                        (a_ * b_).sum()
                        / (a_.norm() * b_.norm()).clamp_min(1.0e-6)
                    ).item()
                scales_live = positions[0][:live]
                ordinals_live = positions[1][:live]
                feats_live = features[:live].float()
                scale_means = []
                for scale_value in range(int(scales_live.max().item()) + 1):
                    sel = scales_live == scale_value
                    if sel.any():
                        scale_means.append(
                            f"s{scale_value}:{s[sel][:, :4].mean().item():.3f}"
                            f"(n={int(sel.sum())})"
                        )
                docs = token_offsets.shape[0] - 1
                id_strings = []
                for di in range(min(docs, 4)):
                    lo, hi = int(token_offsets[di]), int(token_offsets[di + 1])
                    id_strings.append(
                        "-".join(str(int(v)) for v in token_ids[lo:hi])
                    )
                feat_row_var = feats_live.var(dim=0).mean().item()
                doc_live = document_ids[:live].to(torch.int64)
                key = (
                    doc_live * 1_000_000_000
                    + scales_live.to(torch.int64) * 10_000_000
                    + ordinals_live.to(torch.int64)
                )
                unique_keys, inverse = torch.unique(key, return_inverse=True)
                groups = unique_keys.shape[0]
                sums = torch.zeros(groups, 8, device=s.device)
                counts = torch.zeros(groups, device=s.device)
                sums.index_add_(0, inverse, s)
                counts.index_add_(0, inverse, torch.ones_like(counts[inverse]))
                means = sums / counts[:, None].clamp_min(1.0)
                between = (means[inverse] - s.mean(0, keepdim=True)).square().mean().item()
                total = sc.square().mean().item()
                dup = live / max(groups, 1)
                print(
                    "RVQ_FIT_DEBUG "
                    f"rows={live} corr={_corr(sc, rc):.4f} "
                    f"eps_corr={_corr(sc[:, :4], rc[:, :4]):.4f} "
                    f"prec_corr={_corr(sc[:, 4:], rc[:, 4:]):.4f} "
                    f"eps_var={sc[:, :4].square().mean().item():.4f} "
                    f"base_mse={(s - b).square().mean().item():.4f} "
                    f"decode_mse={(s - r).square().mean().item():.4f} "
                    f"feat_row_var={feat_row_var:.4f} "
                    f"scale_hist=[{' '.join(scale_means)}] "
                    f"ord_range=({int(ordinals_live.min())},{int(ordinals_live.max())}) "
                    f"dup_factor={dup:.2f} "
                    f"between_frac={between / max(total, 1e-9):.4f} "
                    f"ids={';'.join(id_strings)}",
                    flush=True,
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
