"""Coefficient-native ablations of logsnrcat's frequency/amplitude patch AE.

Reference source:

    https://github.com/SQCU/logsnrcat
    commit f990fd99214840fba39be3bdc977095d9e26b39e
    kmaze_ae/model_swiglu.py
    kmaze_ae/model_swiglu_sparser.py

The upstream executable mechanism called ``wavelet_gating`` is a fractional
allocation of a sparse code between two parallel interpretations:

* a Haar-DWT frequency subspace; and
* a direct patch-amplitude subspace.

The selected frequency and amplitude dimensions are embedded in parallel.
The decoder likewise emits an inverse-Haar contribution and a direct-amplitude
contribution, then adds them.  Multiple shared residual levels successively
refine the reconstruction.

This repository does not reintroduce raster tensors into its data boundary.
Instead, the already authoritative Mallat coefficient plane is divided into
patches without materializing an image grid.  ``LogSNRCatPatchAutoencoder``
uses ordinary plane-patch order and noncausal center attention.
``LogSNRCatMortonCausalAutoencoder`` differs only by ordering the center patch
codes by Morton rank and applying causal center attention.  Decoder neighbor
mapping is performed in plane-patch order in both variants, so center
serialization and causality are the only architectural ablation.

Transformer and sparse-FFN definitions are imported from
``de-fault-transformer``.  This module owns only the reference algorithm's
coefficient/patch embeddings, binary FSQ, sparse subspace allocation, residual
composition, and paired output heads.
"""

from dataclasses import dataclass
from typing import NamedTuple

import torch
import torch.nn.functional as F
from de_fault_transformer.config import TransformerConfig
from de_fault_transformer.model import TransformerModel
from torch import nn

from src.data import (
    CoefficientBatch,
    CoefficientLayout,
    coefficient_geometry,
    plane_order,
)


class PackedPatchField(NamedTuple):
    """Ragged patch rows and their coefficient-document framing."""

    values: torch.Tensor
    document_offsets: torch.Tensor
    layouts: tuple[CoefficientLayout, ...]


class LogSNRCatAblationOutput(NamedTuple):
    """Complete reconstruction and the center codes from every residual level."""

    reconstruction: CoefficientBatch
    level_reconstructions: tuple[CoefficientBatch, ...]
    codes: tuple[torch.Tensor, ...]
    sparse_masks: tuple[torch.Tensor, ...]


class LogSNRCatBitstream(NamedTuple):
    """Public binary center codes plus coefficient-document framing."""

    level_codes: tuple[torch.Tensor, ...]
    document_offsets: torch.Tensor
    layouts: tuple[CoefficientLayout, ...]
    active_dimensions: int


@dataclass(frozen=True, slots=True)
class LogSNRCatAblationConfig:
    """Capacity shared by the reference-order and Morton-causal ablations."""

    patch_side: int
    channels: int
    hidden_dim: int
    code_dim: int
    frequency_dimensions: int
    residual_levels: int
    active_dimensions: int
    residual_scale: float
    projection_bias: bool
    encoder_backbone: TransformerConfig
    decoder_backbone: TransformerConfig

    @property
    def patch_dim(self) -> int:
        return self.channels * self.patch_side * self.patch_side

    @property
    def amplitude_dimensions(self) -> int:
        return self.code_dim - self.frequency_dimensions


def logsnrcat_haar_analysis(
    patches: torch.Tensor,
    patch_side: int,
    channels: int,
) -> torch.Tensor:
    """Apply the upstream one-level 2-D Haar analysis to flat patch rows."""

    x = patches.reshape(-1, channels, patch_side, patch_side)
    x_ll = x[:, :, 0::2, 0::2]
    x_lh = x[:, :, 0::2, 1::2]
    x_hl = x[:, :, 1::2, 0::2]
    x_hh = x[:, :, 1::2, 1::2]

    ll = (x_ll + x_lh + x_hl + x_hh) * 0.5
    lh = (x_ll - x_lh + x_hl - x_hh) * 0.5
    hl = (x_ll + x_lh - x_hl - x_hh) * 0.5
    hh = (x_ll - x_lh - x_hl + x_hh) * 0.5
    return torch.cat(
        (
            ll.flatten(1),
            lh.flatten(1),
            hl.flatten(1),
            hh.flatten(1),
        ),
        dim=-1,
    ).reshape_as(patches)


def logsnrcat_haar_synthesis(
    coefficients: torch.Tensor,
    patch_side: int,
    channels: int,
) -> torch.Tensor:
    """Invert :func:`logsnrcat_haar_analysis` with the upstream ordering."""

    half_side = patch_side // 2
    band_dim = channels * half_side * half_side
    bands = coefficients.reshape(-1, 4, band_dim)
    ll = bands[:, 0].reshape(-1, channels, half_side, half_side)
    lh = bands[:, 1].reshape(-1, channels, half_side, half_side)
    hl = bands[:, 2].reshape(-1, channels, half_side, half_side)
    hh = bands[:, 3].reshape(-1, channels, half_side, half_side)

    x_ll = (ll + lh + hl + hh) * 0.5
    x_lh = (ll - lh + hl - hh) * 0.5
    x_hl = (ll + lh - hl - hh) * 0.5
    x_hh = (ll - lh - hl + hh) * 0.5

    even_rows = torch.stack((x_ll, x_lh), dim=-1)
    odd_rows = torch.stack((x_hl, x_hh), dim=-1)
    values = torch.stack((even_rows, odd_rows), dim=2)
    values = values.permute(0, 1, 3, 2, 4, 5).contiguous()
    return values.reshape(
        -1,
        channels * patch_side * patch_side,
    ).reshape_as(coefficients)


def _plane_patch_indices(
    layout: CoefficientLayout,
    patch_side: int,
    device: torch.device,
) -> torch.Tensor:
    patch_rows = layout.height // patch_side
    patch_columns = layout.width // patch_side
    row = (
        torch.arange(patch_rows, device=device)[:, None, None, None]
        * patch_side
        + torch.arange(patch_side, device=device)[None, None, :, None]
    )
    column = (
        torch.arange(patch_columns, device=device)[None, :, None, None]
        * patch_side
        + torch.arange(patch_side, device=device)[None, None, None, :]
    )
    return (
        row * layout.width + column
    ).reshape(patch_rows * patch_columns, patch_side * patch_side)


def _morton_points(
    bricks: torch.Tensor,
    layout: CoefficientLayout,
) -> torch.Tensor:
    return (
        bricks.reshape(
            layout.brick_count,
            layout.channels,
            layout.cells_per_brick,
        )
        .transpose(1, 2)
        .reshape(-1, layout.channels)[: layout.coefficient_count]
    )


def _document_plane_patches(
    bricks: torch.Tensor,
    layout: CoefficientLayout,
    patch_side: int,
) -> torch.Tensor:
    morton_points = _morton_points(bricks, layout)
    _, inverse = plane_order(
        layout.height,
        layout.width,
        morton_points.device,
    )
    plane_points = morton_points.index_select(0, inverse)
    patch_indices = _plane_patch_indices(
        layout,
        patch_side,
        morton_points.device,
    )
    return (
        plane_points.index_select(0, patch_indices.flatten())
        .reshape(
            patch_indices.shape[0],
            patch_side * patch_side,
            layout.channels,
        )
        .transpose(1, 2)
        .reshape(patch_indices.shape[0], -1)
    )


def coefficient_patches(
    coefficients: CoefficientBatch,
    patch_side: int,
    *,
    morton_center: bool,
) -> PackedPatchField:
    """Map coefficient documents to packed amplitude-patch sequences."""

    patches = []
    offsets = [0]
    source_start = 0
    for layout in coefficients.layouts:
        source_stop = source_start + layout.brick_count
        document = _document_plane_patches(
            coefficients.bricks[source_start:source_stop],
            layout,
            patch_side,
        )
        if morton_center:
            patch_order, _ = plane_order(
                layout.height // patch_side,
                layout.width // patch_side,
                document.device,
            )
            document = document.index_select(0, patch_order)
        patches.append(document)
        offsets.append(offsets[-1] + document.shape[0])
        source_start = source_stop
    return PackedPatchField(
        values=torch.cat(tuple(patches)),
        document_offsets=torch.tensor(
            offsets,
            dtype=torch.int32,
            device=coefficients.bricks.device,
        ),
        layouts=coefficients.layouts,
    )


def _document_coefficient_bricks(
    patches: torch.Tensor,
    layout: CoefficientLayout,
    patch_side: int,
) -> torch.Tensor:
    patch_indices = _plane_patch_indices(
        layout,
        patch_side,
        patches.device,
    )
    patch_points = (
        patches.reshape(
            patch_indices.shape[0],
            layout.channels,
            patch_side * patch_side,
        )
        .transpose(1, 2)
        .reshape(-1, layout.channels)
    )
    plane_points = patch_points.new_empty(
        layout.coefficient_count,
        layout.channels,
    )
    plane_points.index_copy_(
        0,
        patch_indices.flatten(),
        patch_points,
    )
    order, _ = plane_order(
        layout.height,
        layout.width,
        patches.device,
    )
    morton_points = plane_points.index_select(0, order)
    padding = layout.brick_count * layout.cells_per_brick - (
        layout.coefficient_count
    )
    morton_points = torch.cat(
        (
            morton_points,
            morton_points.new_zeros(padding, layout.channels),
        )
    )
    return (
        morton_points.reshape(
            layout.brick_count,
            layout.cells_per_brick,
            layout.channels,
        )
        .transpose(1, 2)
        .reshape(layout.brick_count, layout.brick_width)
    )


def patches_to_coefficients(
    patches: PackedPatchField,
    geometry: CoefficientBatch,
    patch_side: int,
    *,
    morton_center: bool,
) -> CoefficientBatch:
    """Return reconstructed patches to authoritative coefficient storage."""

    documents = []
    start = 0
    for layout in patches.layouts:
        patch_count = (
            layout.height // patch_side
        ) * (
            layout.width // patch_side
        )
        stop = start + patch_count
        values = patches.values[start:stop]
        if morton_center:
            _, inverse = plane_order(
                layout.height // patch_side,
                layout.width // patch_side,
                values.device,
            )
            values = values.index_select(0, inverse)
        documents.append(
            _document_coefficient_bricks(
                values,
                layout,
                patch_side,
            )
        )
        start = stop
    return CoefficientBatch(
        bricks=torch.cat(tuple(documents)),
        geometry=geometry.geometry,
        source_parameters=geometry.source_parameters,
    )


class LogSNRCatBinaryFSQ(nn.Module):
    """The upstream binary finite scalar quantizer and its sigmoid STE."""

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        soft = torch.sigmoid(values)
        hard = (soft > 0.5).to(dtype=soft.dtype)
        return hard - soft.detach() + soft


class LogSNRCatSubspaceSparsity(nn.Module):
    """Level-global top-k allocation across frequency/amplitude dimensions."""

    def __init__(
        self,
        residual_levels: int,
        code_dim: int,
        active_dimensions: int,
        frequency_dimensions: int,
        *,
        device: torch.device | str | None,
        dtype: torch.dtype | None,
    ) -> None:
        super().__init__()
        self.dimension_logits = nn.Parameter(
            torch.randn(
                residual_levels,
                code_dim,
                device=device,
                dtype=dtype,
            )
        )
        self.active_dimensions = active_dimensions
        self.frequency_dimensions = frequency_dimensions

    def active_indices(
        self,
        level: int,
        active_dimensions: int | None = None,
    ) -> torch.Tensor:
        """Return the learned public binary coordinates for one level."""

        return self.dimension_logits[level].topk(
            self.active_dimensions
            if active_dimensions is None
            else active_dimensions
        ).indices

    def forward(
        self,
        codes: torch.Tensor,
        level: int,
        active_dimensions: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.dimension_logits[level]
        indices = self.active_indices(level, active_dimensions)
        hard_mask = logits.new_zeros(logits.shape)
        hard_mask.scatter_(0, indices, 1.0)
        soft_weights = torch.sigmoid(logits)
        soft_mask = soft_weights * hard_mask
        straight_through_mask = (
            hard_mask + soft_mask - soft_mask.detach()
        )
        return (
            codes * straight_through_mask.unsqueeze(0),
            hard_mask,
        )


class LogSNRCatNeighborHead(nn.Module):
    """The reference 3x3 reflect-neighbor SwiGLU decoder head."""

    def __init__(
        self,
        hidden_dim: int,
        *,
        device: torch.device | str | None,
        dtype: torch.dtype | None,
    ) -> None:
        super().__init__()
        self.gate_projection = nn.Linear(
            9 * hidden_dim,
            hidden_dim,
            device=device,
            dtype=dtype,
        )
        self.value_projection = nn.Linear(
            9 * hidden_dim,
            hidden_dim,
            device=device,
            dtype=dtype,
        )

    def forward(
        self,
        states: torch.Tensor,
        offsets: torch.Tensor,
        layouts: tuple[CoefficientLayout, ...],
        patch_side: int,
        *,
        morton_center: bool,
    ) -> torch.Tensor:
        documents = []
        start = 0
        for layout in layouts:
            patch_rows = layout.height // patch_side
            patch_columns = layout.width // patch_side
            stop = start + patch_rows * patch_columns
            values = states[start:stop]
            if morton_center:
                _, inverse = plane_order(
                    patch_rows,
                    patch_columns,
                    values.device,
                )
                values = values.index_select(0, inverse)
            grid = values.reshape(
                patch_rows,
                patch_columns,
                values.shape[-1],
            )
            padded = F.pad(
                grid.permute(2, 0, 1).unsqueeze(0),
                (1, 1, 1, 1),
                mode="reflect",
            )
            neighbors = padded.unfold(2, 3, 1).unfold(3, 3, 1)
            neighbors = (
                neighbors.permute(0, 2, 3, 1, 4, 5)
                .reshape(patch_rows * patch_columns, -1)
            )
            neighbor_states = (
                F.silu(self.gate_projection(neighbors))
                * self.value_projection(neighbors)
            )
            if morton_center:
                order, _ = plane_order(
                    patch_rows,
                    patch_columns,
                    values.device,
                )
                neighbor_states = neighbor_states.index_select(0, order)
            documents.append(neighbor_states)
            start = stop
        return torch.cat(tuple(documents))


def _local_positions(offsets: torch.Tensor, output_size: int) -> torch.Tensor:
    counts = offsets[1:] - offsets[:-1]
    document_ids = torch.repeat_interleave(
        torch.arange(
            counts.shape[0],
            dtype=torch.int64,
            device=offsets.device,
        ),
        counts,
        output_size=output_size,
    )
    return (
        torch.arange(
            output_size,
            dtype=torch.int64,
            device=offsets.device,
        )
        - offsets[:-1].to(torch.int64).index_select(0, document_ids)
    )


class _LogSNRCatPatchAutoencoder(nn.Module):
    """Shared implementation whose two variants differ only at center order."""

    def __init__(
        self,
        config: LogSNRCatAblationConfig,
        *,
        morton_center: bool,
        causal_center: bool,
        device: torch.device | str | None,
        dtype: torch.dtype | None,
    ) -> None:
        super().__init__()
        self.config = config
        self.morton_center = morton_center
        self.causal_center = causal_center
        half_hidden = config.hidden_dim // 2
        factory = {"device": device, "dtype": dtype}

        self.amplitude_projection = nn.Linear(
            config.patch_dim,
            half_hidden,
            bias=config.projection_bias,
            **factory,
        )
        self.frequency_projection = nn.Linear(
            config.patch_dim,
            config.hidden_dim - half_hidden,
            bias=config.projection_bias,
            **factory,
        )
        self.encoder_backbone = TransformerModel(
            config.encoder_backbone,
            device=device,
        ).to(dtype=dtype)
        self.frequency_code_projection = nn.Linear(
            config.hidden_dim,
            config.frequency_dimensions,
            bias=config.projection_bias,
            **factory,
        )
        self.amplitude_code_projection = nn.Linear(
            config.hidden_dim,
            config.amplitude_dimensions,
            bias=config.projection_bias,
            **factory,
        )
        self.quantizer = LogSNRCatBinaryFSQ()
        self.sparsity = LogSNRCatSubspaceSparsity(
            config.residual_levels,
            config.code_dim,
            config.active_dimensions,
            config.frequency_dimensions,
            device=device,
            dtype=dtype,
        )

        self.frequency_embedding = nn.Linear(
            config.frequency_dimensions,
            half_hidden,
            bias=config.projection_bias,
            **factory,
        )
        self.amplitude_embedding = nn.Linear(
            config.amplitude_dimensions,
            config.hidden_dim - half_hidden,
            bias=config.projection_bias,
            **factory,
        )
        self.decoder_backbone = TransformerModel(
            config.decoder_backbone,
            device=device,
        ).to(dtype=dtype)
        self.neighbor_head = LogSNRCatNeighborHead(
            config.hidden_dim,
            device=device,
            dtype=dtype,
        )
        self.frequency_head = nn.Linear(
            config.hidden_dim,
            config.patch_dim,
            bias=config.projection_bias,
            **factory,
        )
        self.amplitude_head = nn.Linear(
            config.hidden_dim,
            config.patch_dim,
            bias=config.projection_bias,
            **factory,
        )

    def prepare_compiled_execution_(
        self,
    ) -> "_LogSNRCatPatchAutoencoder":
        self.encoder_backbone.prepare_compiled_execution_()
        self.decoder_backbone.prepare_compiled_execution_()
        return self

    def _encoder_modules(self, level: int):
        return (
            self.amplitude_projection,
            self.frequency_projection,
            self.encoder_backbone,
            self.frequency_code_projection,
            self.amplitude_code_projection,
        )

    def _decoder_modules(self, level: int):
        return (
            self.frequency_embedding,
            self.amplitude_embedding,
            self.decoder_backbone,
            self.neighbor_head,
            self.frequency_head,
            self.amplitude_head,
        )

    def _backbone(
        self,
        backbone: TransformerModel,
        values: torch.Tensor,
        offsets: torch.Tensor,
    ) -> torch.Tensor:
        return backbone.forward_packed_capacity(
            values,
            offsets,
            _local_positions(offsets, values.shape[0]),
            torch.ones(
                values.shape[0],
                dtype=torch.bool,
                device=values.device,
            ),
            causal=self.causal_center,
        )

    def encode_level(
        self,
        residual: PackedPatchField,
        level: int,
        active_dimensions: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        (
            amplitude_projection,
            frequency_projection,
            encoder_backbone,
            frequency_code_projection,
            amplitude_code_projection,
        ) = self._encoder_modules(level)
        frequencies = logsnrcat_haar_analysis(
            residual.values,
            self.config.patch_side,
            self.config.channels,
        )
        states = torch.cat(
            (
                amplitude_projection(residual.values),
                frequency_projection(frequencies),
            ),
            dim=-1,
        )
        states = self._backbone(
            encoder_backbone,
            states,
            residual.document_offsets,
        )
        logits = torch.cat(
            (
                frequency_code_projection(states),
                amplitude_code_projection(states),
            ),
            dim=-1,
        )
        binary_codes = self.quantizer(logits) * 2.0 - 1.0
        return self.sparsity(binary_codes, level, active_dimensions)

    def decode_level(
        self,
        codes: torch.Tensor,
        framing: PackedPatchField,
        level: int,
    ) -> PackedPatchField:
        (
            frequency_embedding,
            amplitude_embedding,
            decoder_backbone,
            neighbor_head,
            frequency_head,
            amplitude_head,
        ) = self._decoder_modules(level)
        states = torch.cat(
            (
                frequency_embedding(
                    codes[..., : self.config.frequency_dimensions]
                ),
                amplitude_embedding(
                    codes[..., self.config.frequency_dimensions :]
                ),
            ),
            dim=-1,
        )
        states = self._backbone(
            decoder_backbone,
            states,
            framing.document_offsets,
        )
        states = neighbor_head(
            states,
            framing.document_offsets,
            framing.layouts,
            self.config.patch_side,
            morton_center=self.morton_center,
        )
        frequency_patches = logsnrcat_haar_synthesis(
            frequency_head(states),
            self.config.patch_side,
            self.config.channels,
        )
        amplitude_patches = amplitude_head(states)
        return PackedPatchField(
            values=frequency_patches + amplitude_patches,
            document_offsets=framing.document_offsets,
            layouts=framing.layouts,
        )

    def _expand_public_codes(
        self,
        values: torch.Tensor,
        level: int,
        active_dimensions: int | None = None,
    ) -> torch.Tensor:
        frequency_embedding = self._decoder_modules(level)[0]
        codes = values.new_zeros(
            values.shape[0],
            self.config.code_dim,
            dtype=frequency_embedding.weight.dtype,
        )
        signed = values.to(dtype=codes.dtype) * 2.0 - 1.0
        indices = self.sparsity.active_indices(level, active_dimensions)
        return codes.index_copy(1, indices, signed)

    def encode_bitstream(
        self,
        coefficients: CoefficientBatch,
        active_dimensions: int | None = None,
    ) -> LogSNRCatBitstream:
        """Encode exact binary values consumed at the decoder boundary."""

        target = coefficient_patches(
            coefficients,
            self.config.patch_side,
            morton_center=self.morton_center,
        )
        reconstruction_values = torch.zeros_like(target.values)
        level_codes = []
        scale = target.values.new_tensor(self.config.residual_scale)
        for level in range(self.config.residual_levels):
            residual_values = (
                target.values
                if level == 0
                else (target.values - reconstruction_values) * scale
            )
            residual = PackedPatchField(
                values=residual_values,
                document_offsets=target.document_offsets,
                layouts=target.layouts,
            )
            full_codes, _ = self.encode_level(
                residual,
                level,
                active_dimensions,
            )
            indices = self.sparsity.active_indices(level, active_dimensions)
            public_codes = (
                full_codes.index_select(1, indices) > 0
            ).to(torch.uint8)
            decoded = self.decode_level(
                self._expand_public_codes(
                    public_codes,
                    level,
                    active_dimensions,
                ),
                target,
                level,
            )
            reconstruction_values = reconstruction_values + (
                decoded.values
                if level == 0
                else decoded.values / scale
            )
            level_codes.append(public_codes)
        return LogSNRCatBitstream(
            level_codes=tuple(level_codes),
            document_offsets=target.document_offsets,
            layouts=target.layouts,
            active_dimensions=(
                self.config.active_dimensions
                if active_dimensions is None
                else active_dimensions
            ),
        )

    def decode_bitstream(
        self,
        bitstream: LogSNRCatBitstream,
    ) -> tuple[CoefficientBatch, ...]:
        """Decode every residual prefix without access to source coefficients."""

        framing = PackedPatchField(
            values=bitstream.level_codes[0].new_empty(
                bitstream.level_codes[0].shape[0],
                0,
            ),
            document_offsets=bitstream.document_offsets,
            layouts=bitstream.layouts,
        )
        reconstruction_values = self._decoder_modules(0)[0].weight.new_zeros(
            bitstream.level_codes[0].shape[0],
            self.config.patch_dim,
        )
        level_reconstructions = []
        scale = reconstruction_values.new_tensor(self.config.residual_scale)
        geometry = CoefficientBatch(
            bricks=reconstruction_values.new_empty(
                sum(layout.brick_count for layout in bitstream.layouts),
                bitstream.layouts[0].brick_width,
            ),
            geometry=coefficient_geometry(
                bitstream.layouts,
                device=reconstruction_values.device,
            ),
            source_parameters=(None,) * len(bitstream.layouts),
        )
        for level, public_codes in enumerate(bitstream.level_codes):
            decoded = self.decode_level(
                self._expand_public_codes(
                    public_codes,
                    level,
                    bitstream.active_dimensions,
                ),
                framing,
                level,
            )
            reconstruction_values = reconstruction_values + (
                decoded.values
                if level == 0
                else decoded.values / scale
            )
            level_reconstructions.append(
                patches_to_coefficients(
                    PackedPatchField(
                        values=reconstruction_values,
                        document_offsets=bitstream.document_offsets,
                        layouts=bitstream.layouts,
                    ),
                    geometry,
                    self.config.patch_side,
                    morton_center=self.morton_center,
                )
            )
        return tuple(level_reconstructions)

    def forward(
        self,
        coefficients: CoefficientBatch,
        active_dimensions: int | None = None,
    ) -> LogSNRCatAblationOutput:
        target = coefficient_patches(
            coefficients,
            self.config.patch_side,
            morton_center=self.morton_center,
        )
        reconstruction_values = torch.zeros_like(target.values)
        level_reconstructions = []
        codes = []
        masks = []
        scale = target.values.new_tensor(self.config.residual_scale)

        for level in range(self.config.residual_levels):
            if level == 0:
                residual_values = target.values
            else:
                residual_values = (
                    target.values - reconstruction_values.detach()
                ) * scale
            residual = PackedPatchField(
                values=residual_values,
                document_offsets=target.document_offsets,
                layouts=target.layouts,
            )
            level_codes, level_mask = self.encode_level(
                residual,
                level,
                active_dimensions,
            )
            decoded = self.decode_level(level_codes, target, level)
            decoded_values = (
                decoded.values
                if level == 0
                else decoded.values / scale
            )
            reconstruction_values = (
                reconstruction_values + decoded_values
            )
            reconstructed_patches = PackedPatchField(
                values=reconstruction_values,
                document_offsets=target.document_offsets,
                layouts=target.layouts,
            )
            level_reconstructions.append(
                patches_to_coefficients(
                    reconstructed_patches,
                    coefficients,
                    self.config.patch_side,
                    morton_center=self.morton_center,
                )
            )
            codes.append(level_codes)
            masks.append(level_mask)

        return LogSNRCatAblationOutput(
            reconstruction=level_reconstructions[-1],
            level_reconstructions=tuple(level_reconstructions),
            codes=tuple(codes),
            sparse_masks=tuple(masks),
        )


class _IndependentLogSNRCatPatchAutoencoder(_LogSNRCatPatchAutoencoder):
    """Source control with an independently parameterized pair per level."""

    def __init__(
        self,
        config: LogSNRCatAblationConfig,
        *,
        morton_center: bool,
        causal_center: bool,
        device: torch.device | str | None,
        dtype: torch.dtype | None,
    ) -> None:
        nn.Module.__init__(self)
        self.config = config
        self.morton_center = morton_center
        self.causal_center = causal_center
        half_hidden = config.hidden_dim // 2
        levels = range(config.residual_levels)
        factory = {"device": device, "dtype": dtype}

        self.amplitude_projections = nn.ModuleList(
            nn.Linear(
                config.patch_dim,
                half_hidden,
                bias=config.projection_bias,
                **factory,
            )
            for _ in levels
        )
        self.frequency_projections = nn.ModuleList(
            nn.Linear(
                config.patch_dim,
                config.hidden_dim - half_hidden,
                bias=config.projection_bias,
                **factory,
            )
            for _ in levels
        )
        self.encoder_backbones = nn.ModuleList(
            TransformerModel(config.encoder_backbone, device=device).to(dtype=dtype)
            for _ in levels
        )
        self.frequency_code_projections = nn.ModuleList(
            nn.Linear(
                config.hidden_dim,
                config.frequency_dimensions,
                bias=config.projection_bias,
                **factory,
            )
            for _ in levels
        )
        self.amplitude_code_projections = nn.ModuleList(
            nn.Linear(
                config.hidden_dim,
                config.amplitude_dimensions,
                bias=config.projection_bias,
                **factory,
            )
            for _ in levels
        )
        self.quantizer = LogSNRCatBinaryFSQ()
        self.sparsity = LogSNRCatSubspaceSparsity(
            config.residual_levels,
            config.code_dim,
            config.active_dimensions,
            config.frequency_dimensions,
            device=device,
            dtype=dtype,
        )
        self.frequency_embeddings = nn.ModuleList(
            nn.Linear(
                config.frequency_dimensions,
                half_hidden,
                bias=config.projection_bias,
                **factory,
            )
            for _ in levels
        )
        self.amplitude_embeddings = nn.ModuleList(
            nn.Linear(
                config.amplitude_dimensions,
                config.hidden_dim - half_hidden,
                bias=config.projection_bias,
                **factory,
            )
            for _ in levels
        )
        self.decoder_backbones = nn.ModuleList(
            TransformerModel(config.decoder_backbone, device=device).to(dtype=dtype)
            for _ in levels
        )
        self.neighbor_heads = nn.ModuleList(
            LogSNRCatNeighborHead(
                config.hidden_dim,
                device=device,
                dtype=dtype,
            )
            for _ in levels
        )
        self.frequency_heads = nn.ModuleList(
            nn.Linear(
                config.hidden_dim,
                config.patch_dim,
                bias=config.projection_bias,
                **factory,
            )
            for _ in levels
        )
        self.amplitude_heads = nn.ModuleList(
            nn.Linear(
                config.hidden_dim,
                config.patch_dim,
                bias=config.projection_bias,
                **factory,
            )
            for _ in levels
        )

    def prepare_compiled_execution_(
        self,
    ) -> "_IndependentLogSNRCatPatchAutoencoder":
        for backbone in self.encoder_backbones:
            backbone.prepare_compiled_execution_()
        for backbone in self.decoder_backbones:
            backbone.prepare_compiled_execution_()
        return self

    def _encoder_modules(self, level: int):
        return (
            self.amplitude_projections[level],
            self.frequency_projections[level],
            self.encoder_backbones[level],
            self.frequency_code_projections[level],
            self.amplitude_code_projections[level],
        )

    def _decoder_modules(self, level: int):
        return (
            self.frequency_embeddings[level],
            self.amplitude_embeddings[level],
            self.decoder_backbones[level],
            self.neighbor_heads[level],
            self.frequency_heads[level],
            self.amplitude_heads[level],
        )

    def _backbone(
        self,
        backbone: TransformerModel,
        values: torch.Tensor,
        offsets: torch.Tensor,
    ) -> torch.Tensor:
        return backbone.forward_packed_capacity(
            values,
            offsets,
            torch.zeros(
                values.shape[0],
                dtype=torch.int64,
                device=values.device,
            ),
            torch.ones(
                values.shape[0],
                dtype=torch.bool,
                device=values.device,
            ),
            causal=self.causal_center,
        )


class LogSNRCatPatchAutoencoder(_LogSNRCatPatchAutoencoder):
    """Reference-order, noncausal frequency/amplitude patch ablation."""

    def __init__(
        self,
        config: LogSNRCatAblationConfig,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__(
            config,
            morton_center=False,
            causal_center=False,
            device=device,
            dtype=dtype,
        )


class LogSNRCatMortonCausalAutoencoder(_LogSNRCatPatchAutoencoder):
    """The same ablation with Morton-ordered, LoD-causal center codes."""

    def __init__(
        self,
        config: LogSNRCatAblationConfig,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__(
            config,
            morton_center=True,
            causal_center=True,
            device=device,
            dtype=dtype,
        )


class LogSNRCatIndependentPatchAutoencoder(
    _IndependentLogSNRCatPatchAutoencoder
):
    """Plane-order source control with independent residual modules."""

    def __init__(
        self,
        config: LogSNRCatAblationConfig,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__(
            config,
            morton_center=False,
            causal_center=False,
            device=device,
            dtype=dtype,
        )


class LogSNRCatIndependentMortonCausalAutoencoder(
    _IndependentLogSNRCatPatchAutoencoder
):
    """The same independent source control with Morton-causal center order."""

    def __init__(
        self,
        config: LogSNRCatAblationConfig,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__(
            config,
            morton_center=True,
            causal_center=True,
            device=device,
            dtype=dtype,
        )


__all__ = [
    "LogSNRCatAblationConfig",
    "LogSNRCatAblationOutput",
    "LogSNRCatBitstream",
    "LogSNRCatBinaryFSQ",
    "LogSNRCatIndependentMortonCausalAutoencoder",
    "LogSNRCatIndependentPatchAutoencoder",
    "LogSNRCatMortonCausalAutoencoder",
    "LogSNRCatNeighborHead",
    "LogSNRCatPatchAutoencoder",
    "LogSNRCatSubspaceSparsity",
    "PackedPatchField",
    "coefficient_patches",
    "logsnrcat_haar_analysis",
    "logsnrcat_haar_synthesis",
    "patches_to_coefficients",
]
