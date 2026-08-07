"""Learned compact codes for on-policy sparse-tree topology."""

from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import nn
import torch.nn.functional as functional

from src.data.sparse_ordered_lookup import sparse_ordered_lookup
from src.data.sparse_multilod import SparseCoefficientTokenBatch, SparseTreeRoute


@dataclass(frozen=True, slots=True)
class SparseTreeRouteCodecConfig:
    token_count: int
    codebook_size: int
    hidden_dim: int


SPARSE_INTEGER_ADDRESS_BITS = torch.iinfo(torch.int64).bits - 1


class _DenseGELUProjection(nn.Sequential):
    """Project-owned compile frame with Sequential-compatible state keys."""

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self[2](functional.gelu(self[0](values)))


class SparseTreeRouteCode(NamedTuple):
    """Fixed learned document codes; no topology correction channel."""

    token_ids: torch.Tensor
    token_document_offsets: torch.Tensor


class SparseTreeRouteEncoding(NamedTuple):
    code: SparseTreeRouteCode
    token_latents: torch.Tensor
    document_latents: torch.Tensor
    successor_logits: torch.Tensor
    fit_loss: torch.Tensor
    accuracy: torch.Tensor


class SparseTreeRouteDecodeState(NamedTuple):
    """One resumable breadth-first route frontier."""

    document_latents: torch.Tensor
    document_scale_capacities: torch.Tensor
    root_capacities: torch.Tensor
    scale: int
    scale_count: int
    ordinals: torch.Tensor
    document_ids: torch.Tensor
    document_row_counts: torch.Tensor


class SparseTreeRouteScale(NamedTuple):
    """One decoded scale and the addresses on which its masks operate."""

    scale: int
    ordinals: torch.Tensor
    successor_masks: torch.Tensor
    document_offsets: torch.Tensor


class SparseTreeRouteSample(NamedTuple):
    """Executed mixed policy plus supervision at every visited operand."""

    route: SparseTreeRoute
    scale_ordinals: tuple[torch.Tensor, ...]
    successor_logits: torch.Tensor
    successor_targets: torch.Tensor


def _document_ids(
    offsets: torch.Tensor,
    *,
    total_count: int,
) -> torch.Tensor:
    counts = offsets.diff().to(torch.int64)
    return torch.repeat_interleave(
        torch.arange(
            counts.shape[0],
            dtype=torch.int64,
            device=offsets.device,
        ),
        counts,
        output_size=total_count,
    )


class SparseTreeRouteCodec(nn.Module):
    """Predict an entire route from a few learned document codes."""

    def __init__(
        self,
        config: SparseTreeRouteCodecConfig,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        address_width = 2 * SPARSE_INTEGER_ADDRESS_BITS
        self.row_analysis = _DenseGELUProjection(
            nn.Linear(
                16 + address_width,
                config.hidden_dim,
                device=device,
                dtype=dtype,
            ),
            nn.GELU(),
            nn.Linear(
                config.hidden_dim,
                config.hidden_dim,
                device=device,
                dtype=dtype,
            ),
        )
        descriptor_width = config.hidden_dim + 17
        self.analysis = _DenseGELUProjection(
            nn.Linear(
                descriptor_width,
                config.hidden_dim,
                device=device,
                dtype=dtype,
            ),
            nn.GELU(),
            nn.Linear(
                config.hidden_dim,
                config.token_count * config.codebook_size,
                device=device,
                dtype=dtype,
            ),
        )
        self.codebooks = nn.Parameter(
            torch.empty(
                config.token_count,
                config.codebook_size,
                config.hidden_dim,
                device=device,
                dtype=dtype,
            )
        )
        nn.init.normal_(
            self.codebooks,
            mean=0.0,
            std=config.hidden_dim**-0.5,
        )
        self.mask_predictor = _DenseGELUProjection(
            nn.Linear(
                config.hidden_dim + address_width,
                config.hidden_dim,
                device=device,
                dtype=dtype,
            ),
            nn.GELU(),
            nn.Linear(
                config.hidden_dim,
                16,
                device=device,
                dtype=dtype,
            ),
        )
        nn.init.normal_(
            self.mask_predictor[-1].weight,
            mean=0.0,
            std=0.01 * config.hidden_dim**-0.5,
        )
        nn.init.zeros_(self.mask_predictor[-1].bias)
        with torch.no_grad():
            self.mask_predictor[-1].bias[0] = 0.1
        self.register_buffer(
            "ordinal_shifts",
            torch.arange(
                SPARSE_INTEGER_ADDRESS_BITS,
                dtype=torch.int64,
                device=device,
            ),
        )
        self.register_buffer(
            "scale_shifts",
            torch.arange(
                SPARSE_INTEGER_ADDRESS_BITS,
                dtype=torch.int64,
                device=device,
            ),
        )
        self.config = config

    def initialize_prior_(
        self,
        mask_counts: torch.Tensor,
        *,
        pseudocount: float,
    ) -> None:
        """Start at the best corpus-supported constant route predictor."""

        probabilities = mask_counts.to(torch.float32) + float(pseudocount)
        probabilities = probabilities / probabilities.sum()
        with torch.no_grad():
            self.mask_predictor[-1].bias.copy_(
                probabilities.log().to(self.mask_predictor[-1].bias)
            )

    def _address_features(
        self,
        scale_ids: torch.Tensor,
        ordinals: torch.Tensor,
    ) -> torch.Tensor:
        ordinal = (
            ordinals[:, None]
            .bitwise_right_shift(self.ordinal_shifts[None, :])
            .bitwise_and(1)
        )
        scale = (
            scale_ids.to(torch.int64)[:, None]
            .bitwise_right_shift(self.scale_shifts[None, :])
            .bitwise_and(1)
        )
        return torch.cat((ordinal, scale), dim=-1).to(
            self.codebooks.dtype
        ).mul(2.0).sub(1.0)

    def _descriptor(
        self,
        tokens: SparseCoefficientTokenBatch,
    ) -> torch.Tensor:
        document_ids = _document_ids(
            tokens.content_document_offsets,
            total_count=tokens.row_count,
        )
        documents = tokens.content_document_offsets.shape[0] - 1
        mask_histogram = torch.zeros(
            documents,
            16,
            dtype=self.codebooks.dtype,
            device=document_ids.device,
        ).index_add(
            0,
            document_ids,
            functional.one_hot(
                tokens.sequence_successor_masks.to(torch.int64),
                16,
            ).to(self.codebooks.dtype),
        )
        counts = tokens.content_document_offsets.diff().to(
            self.codebooks.dtype
        )[:, None].clamp_min(1.0)
        row_features = torch.cat(
            (
                functional.one_hot(
                    tokens.sequence_successor_masks.to(torch.int64),
                    16,
                ).to(self.codebooks.dtype),
                self._address_features(
                    tokens.sequence_scale_ids,
                    tokens.sequence_ordinals,
                ),
            ),
            dim=-1,
        )
        spatial_descriptor = torch.zeros(
            documents,
            self.config.hidden_dim,
            dtype=self.codebooks.dtype,
            device=document_ids.device,
        ).index_add(
            0,
            document_ids,
            self.row_analysis(row_features),
        ) / counts.sqrt()
        return torch.cat(
            (
                spatial_descriptor,
                mask_histogram / counts,
                counts.log1p() / 16.0,
            ),
            dim=-1,
        )

    def _document_codes(
        self,
        tokens: SparseCoefficientTokenBatch,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        documents = tokens.content_document_offsets.shape[0] - 1
        logits = self.analysis(self._descriptor(tokens)).reshape(
            documents,
            self.config.token_count,
            self.config.codebook_size,
        )
        probabilities = logits.softmax(dim=-1)
        token_ids = logits.argmax(dim=-1)
        stages = torch.arange(
            self.config.token_count,
            dtype=torch.int64,
            device=token_ids.device,
        )[None, :]
        hard_token_latents = self.codebooks[stages, token_ids]
        soft_token_latents = torch.einsum(
            "bsc,sch->bsh",
            probabilities,
            self.codebooks.detach(),
        )
        token_latents = hard_token_latents + (
            soft_token_latents - soft_token_latents.detach()
        )
        document_latents = token_latents.sum(dim=1) * (
            self.config.token_count**-0.5
        )
        return (
            token_ids,
            token_latents.reshape(-1, self.config.hidden_dim),
            document_latents,
        )

    def predict_masks(
        self,
        document_latents: torch.Tensor,
        document_ids: torch.Tensor,
        scale_ids: torch.Tensor,
        ordinals: torch.Tensor,
    ) -> torch.Tensor:
        return self.mask_predictor(
            torch.cat(
                (
                    document_latents.index_select(0, document_ids),
                    self._address_features(scale_ids, ordinals),
                ),
                dim=-1,
            )
        )

    def encode(
        self,
        tokens: SparseCoefficientTokenBatch,
    ) -> SparseTreeRouteEncoding:
        token_ids, token_latents, document_latents = self._document_codes(tokens)
        document_ids = _document_ids(
            tokens.content_document_offsets,
            total_count=tokens.row_count,
        )
        logits = self.predict_masks(
            document_latents,
            document_ids,
            tokens.sequence_scale_ids,
            tokens.sequence_ordinals,
        )
        targets = tokens.sequence_successor_masks.to(torch.int64)
        predicted = logits.argmax(dim=-1)
        documents = token_ids.shape[0]
        token_offsets = torch.arange(
            documents + 1,
            dtype=torch.int64,
            device=token_ids.device,
        ) * self.config.token_count
        return SparseTreeRouteEncoding(
            code=SparseTreeRouteCode(
                token_ids=token_ids.reshape(-1),
                token_document_offsets=token_offsets,
            ),
            token_latents=token_latents,
            document_latents=document_latents,
            successor_logits=logits,
            fit_loss=functional.cross_entropy(logits.float(), targets),
            accuracy=predicted.eq(targets).to(torch.float32).mean(),
        )

    def decode_document_latents(
        self,
        code: SparseTreeRouteCode,
    ) -> torch.Tensor:
        return self.decode_token_latents(code).reshape(
            -1,
            self.config.token_count,
            self.config.hidden_dim,
        ).sum(dim=1) * (self.config.token_count**-0.5)

    def decode_token_latents(
        self,
        code: SparseTreeRouteCode,
    ) -> torch.Tensor:
        """Embed each public route token as its own causal prefix row."""

        documents = code.token_document_offsets.shape[0] - 1
        ids = code.token_ids.reshape(documents, self.config.token_count)
        stages = torch.arange(
            self.config.token_count,
            dtype=torch.int64,
            device=ids.device,
        )[None, :]
        return self.codebooks[stages, ids].reshape(
            -1,
            self.config.hidden_dim,
        )

    def _begin_decode_from_document_latents(
        self,
        document_latents: torch.Tensor,
        *,
        document_scale_capacities: torch.Tensor,
    ) -> SparseTreeRouteDecodeState:
        documents = document_scale_capacities.shape[0]
        device = document_latents.device
        capacities = document_scale_capacities.to(
            device=device,
            dtype=torch.int64,
        )
        counts = capacities[:, 0]
        document_ids = torch.repeat_interleave(
            torch.arange(documents, dtype=torch.int64, device=device),
            counts,
        )
        offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
        ordinals = torch.arange(
            document_ids.shape[0],
            dtype=torch.int64,
            device=device,
        ) - offsets[:-1].index_select(0, document_ids)
        return SparseTreeRouteDecodeState(
            document_latents=document_latents,
            document_scale_capacities=capacities,
            root_capacities=counts,
            scale=0,
            scale_count=capacities.shape[1],
            ordinals=ordinals,
            document_ids=document_ids,
            document_row_counts=counts,
        )

    def begin_decode(
        self,
        code: SparseTreeRouteCode,
        *,
        document_scale_capacities: torch.Tensor,
    ) -> SparseTreeRouteDecodeState:
        return self._begin_decode_from_document_latents(
            self.decode_document_latents(code),
            document_scale_capacities=document_scale_capacities,
        )

    def decode_next_scale(
        self,
        state: SparseTreeRouteDecodeState,
    ) -> tuple[SparseTreeRouteScale, SparseTreeRouteDecodeState]:
        """Decode one scale and retain only its live child frontier."""

        scale = state.scale
        scale_ids = torch.full(
            (state.ordinals.shape[0],),
            scale,
            dtype=torch.int64,
            device=state.ordinals.device,
        )
        masks = self.predict_masks(
            state.document_latents,
            state.document_ids,
            scale_ids,
            state.ordinals,
        ).argmax(dim=-1).to(torch.uint8)
        return self._advance_decode(state, masks)

    def _advance_decode(
        self,
        state: SparseTreeRouteDecodeState,
        masks: torch.Tensor,
    ) -> tuple[SparseTreeRouteScale, SparseTreeRouteDecodeState]:
        """Advance from explicitly selected masks, without repairing them."""

        scale = state.scale
        offsets = torch.cat(
            (
                state.document_row_counts.new_zeros(1),
                state.document_row_counts.cumsum(0),
            )
        )
        if scale + 1 == state.scale_count:
            masks = torch.zeros_like(masks)
        else:
            child_capacities = state.document_scale_capacities[
                :, scale + 1
            ].index_select(0, state.document_ids)
            if scale == 0:
                masks = masks.bitwise_and(1).bitwise_and(
                    state.ordinals.lt(child_capacities).to(masks.dtype)
                )
            else:
                slots = torch.arange(
                    4,
                    dtype=torch.int64,
                    device=state.ordinals.device,
                )
                child_ordinals = state.ordinals[:, None] * 4 + slots[None, :]
                valid_bits = child_ordinals.lt(child_capacities[:, None])
                geometry_mask = (
                    valid_bits.to(torch.int64) << slots[None, :]
                ).sum(dim=-1).to(masks.dtype)
                masks = masks.bitwise_and(geometry_mask)
        decoded = SparseTreeRouteScale(
            scale=scale,
            ordinals=state.ordinals,
            successor_masks=masks,
            document_offsets=offsets,
        )
        if scale + 1 == state.scale_count:
            return decoded, state._replace(scale=scale + 1)
        if scale == 0:
            live = masks.bitwise_and(1).ne(0)
            live_indices = torch.where(live)[0]
            next_ordinals = state.ordinals.index_select(0, live_indices)
            next_document_ids = state.document_ids.index_select(
                0,
                live_indices,
            )
            children_per_parent = live.to(torch.int64)
        else:
            slots = torch.arange(
                4,
                dtype=torch.int64,
                device=state.ordinals.device,
            )
            live = (
                masks[:, None]
                .bitwise_and(torch.ones_like(slots)[None, :] << slots)
                .ne(0)
            )
            live_indices = torch.where(live.reshape(-1))[0]
            parent_indices = live_indices.bitwise_right_shift(2)
            live_slots = live_indices.bitwise_and(3)
            next_ordinals = state.ordinals.index_select(
                0,
                parent_indices,
            ) * 4 + live_slots
            next_document_ids = state.document_ids.index_select(
                0,
                parent_indices,
            )
            children_per_parent = live.sum(dim=-1).to(torch.int64)
        next_counts = torch.zeros_like(
            state.document_row_counts,
        ).index_add(
            0,
            state.document_ids,
            children_per_parent,
        )
        return decoded, state._replace(
            scale=scale + 1,
            ordinals=next_ordinals,
            document_ids=next_document_ids,
            document_row_counts=next_counts,
        )

    @staticmethod
    def _target_masks_at_frontier(
        target_route: SparseTreeRoute,
        target_ordinals: tuple[torch.Tensor, ...],
        state: SparseTreeRouteDecodeState,
    ) -> torch.Tensor:
        """Sparse-address join from a policy frontier to sampled GT masks."""

        if target_ordinals[state.scale].shape[0] == 0:
            return torch.zeros_like(state.ordinals, dtype=torch.uint8)
        target_offsets = target_route.scale_document_offsets[state.scale]
        target_counts = target_offsets.diff().to(torch.int64)
        target_documents = torch.repeat_interleave(
            torch.arange(
                target_counts.shape[0],
                dtype=torch.int64,
                device=state.ordinals.device,
            ),
            target_counts,
            output_size=target_ordinals[state.scale].shape[0],
        )
        target_indices, matched = sparse_ordered_lookup(
            state.document_ids,
            state.ordinals,
            target_documents,
            target_ordinals[state.scale],
        )
        gathered = target_route.scale_successor_masks[
            state.scale
        ].index_select(0, target_indices)
        return torch.where(
            matched,
            gathered,
            torch.zeros_like(gathered),
        )

    def sample_straight_through(
        self,
        document_latents: torch.Tensor,
        target_route: SparseTreeRoute,
        target_ordinals: tuple[torch.Tensor, ...],
        *,
        document_scale_capacities: torch.Tensor,
        estimator_probability: float,
        exact_prefix_scale_count: int,
        temperature: float,
        generator: torch.Generator | None = None,
    ) -> SparseTreeRouteSample:
        """Meta-sample GT versus learned masks before content is packed.

        The route head is still fitted counterfactually on every sampled
        target row. Rows selected from the learned policy are never repaired;
        their false positives and false negatives become the executed tree.
        """

        if not 0.0 <= estimator_probability <= 1.0:
            raise ValueError("estimator_probability must be in [0, 1]")
        if exact_prefix_scale_count < 0:
            raise ValueError("exact_prefix_scale_count must be nonnegative")
        if temperature <= 0.0:
            raise ValueError("temperature must be positive")
        state = self._begin_decode_from_document_latents(
            document_latents,
            document_scale_capacities=document_scale_capacities,
        )
        root_capacities = state.root_capacities
        masks_by_scale = []
        offsets_by_scale = []
        ordinals_by_scale = []
        logits_by_scale = []
        targets_by_scale = []
        while state.scale < state.scale_count:
            ordinals_by_scale.append(state.ordinals)
            scale_ids = torch.full(
                (state.ordinals.shape[0],),
                state.scale,
                dtype=torch.int64,
                device=state.ordinals.device,
            )
            logits = self.predict_masks(
                state.document_latents,
                state.document_ids,
                scale_ids,
                state.ordinals,
            )
            target_masks = self._target_masks_at_frontier(
                target_route,
                target_ordinals,
                state,
            )
            logits_by_scale.append(logits)
            targets_by_scale.append(target_masks.to(torch.int64))
            if (
                state.scale + 1 < exact_prefix_scale_count
                or estimator_probability == 0.0
            ):
                selected_masks = target_masks
            else:
                probabilities = (
                    logits.float() / temperature
                ).softmax(dim=-1)
                learned_masks = torch.multinomial(
                    probabilities,
                    1,
                    generator=generator,
                )[:, 0].to(torch.uint8)
                if estimator_probability == 1.0:
                    selected_masks = learned_masks
                else:
                    use_estimator = torch.rand(
                        state.ordinals.shape[0],
                        device=state.ordinals.device,
                        generator=generator,
                    ).lt(estimator_probability)
                    selected_masks = torch.where(
                        use_estimator,
                        learned_masks,
                        target_masks,
                    )
            decoded, state = self._advance_decode(state, selected_masks)
            masks_by_scale.append(decoded.successor_masks)
            offsets_by_scale.append(decoded.document_offsets)
        return SparseTreeRouteSample(
            route=SparseTreeRoute(
                scale_successor_masks=tuple(masks_by_scale),
                scale_document_offsets=tuple(offsets_by_scale),
                root_capacities=root_capacities,
            ),
            scale_ordinals=tuple(ordinals_by_scale),
            successor_logits=torch.cat(tuple(logits_by_scale)),
            successor_targets=torch.cat(tuple(targets_by_scale)),
        )

    def decode(
        self,
        code: SparseTreeRouteCode,
        *,
        document_scale_capacities: torch.Tensor,
    ) -> SparseTreeRoute:
        state = self.begin_decode(
            code,
            document_scale_capacities=document_scale_capacities,
        )
        return self._decode_from_state(state)[0]

    def decode_with_ordinals(
        self,
        code: SparseTreeRouteCode,
        *,
        document_scale_capacities: torch.Tensor,
    ) -> tuple[SparseTreeRoute, tuple[torch.Tensor, ...]]:
        """Decode topology and retain traversal addresses for direct lowering."""

        state = self.begin_decode(
            code,
            document_scale_capacities=document_scale_capacities,
        )
        return self._decode_from_state(state)

    def decode_straight_through(
        self,
        document_latents: torch.Tensor,
        target_route: SparseTreeRoute,
        target_ordinals: tuple[torch.Tensor, ...],
        *,
        document_scale_capacities: torch.Tensor,
    ) -> SparseTreeRouteSample:
        """Execute the public route with encoder straight-through latents.

        The forward values are identical to decoding the emitted token IDs.
        The soft residual supplies gradients through latent-valued model
        conditioning; route CE and child-bit losses train the discrete
        topology decisions made below.
        """

        state = self._begin_decode_from_document_latents(
            document_latents,
            document_scale_capacities=document_scale_capacities,
        )
        root_capacities = state.root_capacities
        masks_by_scale = []
        offsets_by_scale = []
        ordinals_by_scale = []
        logits_by_scale = []
        targets_by_scale = []
        while state.scale < state.scale_count:
            ordinals_by_scale.append(state.ordinals)
            scale_ids = torch.full(
                (state.ordinals.shape[0],),
                state.scale,
                dtype=torch.int64,
                device=state.ordinals.device,
            )
            logits = self.predict_masks(
                state.document_latents,
                state.document_ids,
                scale_ids,
                state.ordinals,
            )
            target_masks = self._target_masks_at_frontier(
                target_route,
                target_ordinals,
                state,
            )
            decoded, state = self._advance_decode(
                state,
                logits.argmax(dim=-1).to(torch.uint8),
            )
            masks_by_scale.append(decoded.successor_masks)
            offsets_by_scale.append(decoded.document_offsets)
            logits_by_scale.append(logits)
            targets_by_scale.append(target_masks.to(torch.int64))
        return SparseTreeRouteSample(
            route=SparseTreeRoute(
                scale_successor_masks=tuple(masks_by_scale),
                scale_document_offsets=tuple(offsets_by_scale),
                root_capacities=root_capacities,
            ),
            scale_ordinals=tuple(ordinals_by_scale),
            successor_logits=torch.cat(tuple(logits_by_scale)),
            successor_targets=torch.cat(tuple(targets_by_scale)),
        )

    def _decode_from_state(
        self,
        state: SparseTreeRouteDecodeState,
    ) -> tuple[SparseTreeRoute, tuple[torch.Tensor, ...]]:
        root_capacities = state.root_capacities
        masks_by_scale = []
        offsets_by_scale = []
        ordinals_by_scale = []
        while state.scale < state.scale_count:
            ordinals_by_scale.append(state.ordinals)
            decoded, state = self.decode_next_scale(state)
            masks_by_scale.append(decoded.successor_masks)
            offsets_by_scale.append(decoded.document_offsets)
        return (
            SparseTreeRoute(
                scale_successor_masks=tuple(masks_by_scale),
                scale_document_offsets=tuple(offsets_by_scale),
                root_capacities=root_capacities,
            ),
            tuple(ordinals_by_scale),
        )


__all__ = [
    "SparseTreeRouteCode",
    "SparseTreeRouteCodec",
    "SparseTreeRouteCodecConfig",
    "SparseTreeRouteDecodeState",
    "SparseTreeRouteEncoding",
    "SparseTreeRouteScale",
    "SparseTreeRouteSample",
]
