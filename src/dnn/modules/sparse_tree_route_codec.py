"""Learned global tree codes with exact row-sparse topology exceptions."""

from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import nn
import torch.nn.functional as functional

from src.data.sparse_multilod import SparseCoefficientTokenBatch, SparseTreeRoute


@dataclass(frozen=True, slots=True)
class SparseTreeRouteCodecConfig:
    token_count: int
    codebook_size: int
    hidden_dim: int


SPARSE_INTEGER_ADDRESS_BITS = torch.iinfo(torch.int64).bits - 1


class SparseTreeRouteCode(NamedTuple):
    """Fixed learned document codes plus exact sparse operand rows."""

    token_ids: torch.Tensor
    token_document_offsets: torch.Tensor
    exception_operands: torch.Tensor


class SparseTreeRouteEncoding(NamedTuple):
    code: SparseTreeRouteCode
    document_latents: torch.Tensor
    successor_logits: torch.Tensor
    fit_loss: torch.Tensor
    accuracy: torch.Tensor


class SparseTreeRouteDecodeState(NamedTuple):
    """One resumable breadth-first route frontier."""

    document_latents: torch.Tensor
    document_scale_counts: torch.Tensor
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
    """Predict an entire route from a few codes and preserve exact exceptions."""

    def __init__(
        self,
        config: SparseTreeRouteCodecConfig,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        address_width = 2 * SPARSE_INTEGER_ADDRESS_BITS
        self.row_analysis = nn.Sequential(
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
        self.analysis = nn.Sequential(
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
        self.mask_predictor = nn.Sequential(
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
    ) -> tuple[torch.Tensor, torch.Tensor]:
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
        hard_document_latents = self.codebooks[stages, token_ids].sum(dim=1)
        soft_document_latents = torch.einsum(
            "bsc,sch->bh",
            probabilities,
            self.codebooks.detach(),
        )
        document_latents = (
            hard_document_latents
            + (soft_document_latents - soft_document_latents.detach())
        ) * (self.config.token_count**-0.5)
        return token_ids, document_latents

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
        token_ids, document_latents = self._document_codes(tokens)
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
        exception_indices = torch.where(predicted.ne(targets))[0]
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
                exception_operands=torch.stack(
                    (
                        document_ids.index_select(0, exception_indices),
                        tokens.sequence_scale_ids.index_select(
                            0,
                            exception_indices,
                        ).to(torch.int64),
                        tokens.sequence_ordinals.index_select(
                            0,
                            exception_indices,
                        ),
                        targets.index_select(0, exception_indices),
                    ),
                    dim=-1,
                ),
            ),
            document_latents=document_latents,
            successor_logits=logits,
            fit_loss=functional.cross_entropy(logits.float(), targets),
            accuracy=predicted.eq(targets).to(torch.float32).mean(),
        )

    def decode_document_latents(
        self,
        code: SparseTreeRouteCode,
    ) -> torch.Tensor:
        documents = code.token_document_offsets.shape[0] - 1
        ids = code.token_ids.reshape(documents, self.config.token_count)
        stages = torch.arange(
            self.config.token_count,
            dtype=torch.int64,
            device=ids.device,
        )[None, :]
        return self.codebooks[stages, ids].sum(dim=1) * (
            self.config.token_count**-0.5
        )

    def _apply_exceptions(
        self,
        code: SparseTreeRouteCode,
        document_ids: torch.Tensor,
        scale: int,
        ordinals: torch.Tensor,
        masks: torch.Tensor,
    ) -> torch.Tensor:
        exception_rows = torch.where(
            code.exception_operands[:, 1].eq(scale)
        )[0]
        operands = code.exception_operands.index_select(
            0,
            exception_rows,
        )
        if exception_rows.shape[0] == 0:
            return masks
        exception_documents = operands[:, 0]
        exception_ordinals = operands[:, 2]
        exception_masks = operands[:, 3].to(torch.uint8)
        _, ordinal_ranks = torch.unique(
            torch.cat((ordinals, exception_ordinals)),
            sorted=True,
            return_inverse=True,
        )
        ordinal_stride = ordinal_ranks.shape[0] + 1
        keys = (
            document_ids * ordinal_stride
            + ordinal_ranks[: ordinals.shape[0]]
        )
        exception_keys = (
            exception_documents * ordinal_stride
            + ordinal_ranks[ordinals.shape[0] :]
        )
        order = exception_keys.argsort()
        sorted_keys = exception_keys.index_select(0, order)
        positions = torch.searchsorted(sorted_keys, keys)
        clamped = positions.clamp(max=max(sorted_keys.shape[0] - 1, 0))
        matched = (
            positions.lt(sorted_keys.shape[0])
            & sorted_keys.index_select(0, clamped).eq(keys)
        )
        replacements = exception_masks.index_select(
            0,
            order.index_select(0, clamped),
        )
        return torch.where(matched, replacements, masks)

    def begin_decode(
        self,
        code: SparseTreeRouteCode,
        *,
        root_capacities: torch.Tensor,
        document_scale_counts: torch.Tensor,
        scale_count: int,
        root_row_count: int | None = None,
    ) -> SparseTreeRouteDecodeState:
        document_latents = self.decode_document_latents(code)
        documents = root_capacities.shape[0]
        device = code.token_ids.device
        counts = root_capacities.to(device=device, dtype=torch.int64)
        total_roots = (
            int(counts.sum())
            if root_row_count is None
            else int(root_row_count)
        )
        document_ids = torch.repeat_interleave(
            torch.arange(documents, dtype=torch.int64, device=device),
            counts,
            output_size=total_roots,
        )
        offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
        ordinals = torch.arange(
            total_roots,
            dtype=torch.int64,
            device=device,
        ) - offsets[:-1].index_select(0, document_ids)
        scale_counts = document_scale_counts.to(
            device=device, dtype=torch.int64
        )
        return SparseTreeRouteDecodeState(
            document_latents=document_latents,
            document_scale_counts=scale_counts,
            root_capacities=root_capacities,
            scale=0,
            scale_count=scale_count,
            ordinals=ordinals,
            document_ids=document_ids,
            document_row_counts=counts,
        )

    def decode_next_scale(
        self,
        code: SparseTreeRouteCode,
        state: SparseTreeRouteDecodeState,
    ) -> tuple[SparseTreeRouteScale, SparseTreeRouteDecodeState]:
        """Decode one scale and retain only its live child frontier."""

        scale = state.scale
        offsets = torch.cat(
            (
                state.document_row_counts.new_zeros(1),
                state.document_row_counts.cumsum(0),
            )
        )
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
        masks = self._apply_exceptions(
            code,
            state.document_ids,
            scale,
            state.ordinals,
            masks,
        )
        masks = torch.where(
            state.document_scale_counts.index_select(
                0,
                state.document_ids,
            ).gt(scale + 1),
            masks,
            torch.zeros_like(masks),
        )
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
            next_ordinals = state.ordinals[live]
            next_document_ids = state.document_ids[live]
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
            next_ordinals = (
                state.ordinals[:, None] * 4 + slots[None, :]
            )[live]
            next_document_ids = state.document_ids[:, None].expand(
                -1,
                4,
            )[live]
        next_counts = torch.bincount(
            next_document_ids,
            minlength=state.document_row_counts.shape[0],
        )
        return decoded, state._replace(
            scale=scale + 1,
            ordinals=next_ordinals,
            document_ids=next_document_ids,
            document_row_counts=next_counts,
        )

    def decode(
        self,
        code: SparseTreeRouteCode,
        *,
        root_capacities: torch.Tensor,
        document_scale_counts: torch.Tensor,
        scale_count: int,
        root_row_count: int | None = None,
    ) -> SparseTreeRoute:
        state = self.begin_decode(
            code,
            root_capacities=root_capacities,
            document_scale_counts=document_scale_counts,
            scale_count=scale_count,
            root_row_count=root_row_count,
        )
        masks_by_scale = []
        offsets_by_scale = []
        while state.scale < state.scale_count:
            decoded, state = self.decode_next_scale(code, state)
            masks_by_scale.append(decoded.successor_masks)
            offsets_by_scale.append(decoded.document_offsets)
        return SparseTreeRoute(
            scale_successor_masks=tuple(masks_by_scale),
            scale_document_offsets=tuple(offsets_by_scale),
            root_capacities=root_capacities,
        )


__all__ = [
    "SparseTreeRouteCode",
    "SparseTreeRouteCodec",
    "SparseTreeRouteCodecConfig",
    "SparseTreeRouteDecodeState",
    "SparseTreeRouteEncoding",
    "SparseTreeRouteScale",
]
