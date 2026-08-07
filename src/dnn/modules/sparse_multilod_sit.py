"""One-row/one-token SIT execution over sparse multi-LOD coefficient trees."""

from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import nn
from de_fault_transformer.integer_metadata_rvq import (
    PackedIntegerMetadataTokens,
    straight_through_integer_atoms,
)
from de_fault_transformer.packed_literal_prefix import (
    PackedLiteralPrefixInput,
)

from src.data.sparse_multilod import (
    SparseCoefficientRows,
    SparseTreeRoute,
    SparseTreeExecution,
    prepare_sparse_tree_execution,
    sparse_row_valid_counts,
)
from src.data.sparse_multilod_autoencoding import PreparedSparseMultiLOD
from src.data.sparse_multilod_autoencoding import (
    sparse_scale_input_scales_from_metadata_rows,
)

from .spectral_image_tokenizer_config import ContinuousSITConfig
from .spectral_image_tokenizer_decoder import (
    ContinuousSITDecoder,
)
from .spectral_image_tokenizer_encoder import (
    ContinuousSITEncoder,
    ContinuousSITEncoderAuxiliaryStates,
    ContinuousSITEncoding,
)
from .sparse_tree_route_codec import (
    SPARSE_INTEGER_ADDRESS_BITS,
    SparseTreeRouteCode,
    SparseTreeRouteCodec,
    SparseTreeRouteCodecConfig,
    SparseTreeRouteDecodeState,
)


class SparseMultiLODEncoding(NamedTuple):
    """Public metadata, compact learned route, and one latent per policy row."""

    metadata_token_ids: torch.Tensor
    metadata_document_offsets: torch.Tensor
    geometry: "SparseMultiLODGeometryHeader"
    geometry_word_count: int
    content_latents: torch.Tensor
    content_document_offsets: torch.Tensor
    tree_route_code: SparseTreeRouteCode
    metadata_rvq_fit_loss: torch.Tensor
    route_fit_loss: torch.Tensor
    route_accuracy: torch.Tensor


class SparseMultiLODGeometryHeader(NamedTuple):
    """Exact counted task extents, never predicted by the DNN.

    These five integer words per document bound sparse execution without
    allocating any tensor over the coefficient address space.
    """

    heights: tuple[int, ...]
    widths: tuple[int, ...]
    full_levels: tuple[int, ...]
    cells_per_brick: tuple[int, ...]
    admitted_scale_counts: tuple[int, ...]

    @property
    def scale_count(self) -> int:
        return max(self.admitted_scale_counts)

    @property
    def word_count(self) -> int:
        return 5 * len(self.heights)


class SparseMultiLODOnPolicyTargets(NamedTuple):
    """Sparse targets aligned to the B route actually executed by the model.

    ``scale_present`` distinguishes coefficient rows found in the sampled
    ground-truth tree from policy false positives, whose coefficient target is
    exactly zero. ``ground_truth_selected`` identifies false negatives without
    allocating any tensor over unvisited coefficient capacity.
    """

    route: SparseTreeRoute
    execution: SparseTreeExecution
    scale_values: tuple[torch.Tensor, ...]
    scale_valid_counts: tuple[torch.Tensor, ...]
    scale_input_scales: tuple[torch.Tensor, ...]
    scale_present: tuple[torch.Tensor, ...]
    ground_truth_selected: tuple[torch.Tensor, ...]
    document_scale_input_scales: torch.Tensor


class SparseMultiLODEncoderForward(NamedTuple):
    """Sparse encoding plus states and causal successor-mask predictions."""

    encoding: SparseMultiLODEncoding
    auxiliary_states: ContinuousSITEncoderAuxiliaryStates
    successor_logits: torch.Tensor
    successor_targets: torch.Tensor
    policy_successor_logits: torch.Tensor
    policy_successor_targets: torch.Tensor
    on_policy_targets: SparseMultiLODOnPolicyTargets


class SparseMultiLODDecoding(NamedTuple):
    """Coefficient rows and topology emitted by the learned B route."""

    scale_values: tuple[torch.Tensor, ...]
    scale_ordinals: tuple[torch.Tensor, ...]
    scale_document_offsets: tuple[torch.Tensor, ...]
    scale_successor_masks: tuple[torch.Tensor, ...]
    scale_input_scales: tuple[torch.Tensor, ...]
    states: torch.Tensor


class SparseMultiLODOutput(NamedTuple):
    encoding: SparseMultiLODEncoding
    decoding: SparseMultiLODDecoding


class SparseMultiLODDecodeState(NamedTuple):
    """Public scale-stream continuation for one sparse image pack."""

    document_scale_input_scales: torch.Tensor
    route: SparseTreeRouteDecodeState
    scale_successor_masks: tuple[torch.Tensor, ...]
    scale_document_offsets: tuple[torch.Tensor, ...]


@dataclass(frozen=True, slots=True)
class SparseMultiLODSITConfig:
    """Open-depth address and whole-document route-code dimensions."""

    frontier_hidden_dim: int
    frontier_prior_pseudocount: float
    scale_normalization_fractional_bits: int
    route_codec: SparseTreeRouteCodecConfig


class SparseTreeAddressEmbedding(nn.Module):
    """Exact nonnegative int64 address features without a position table."""

    def __init__(
        self,
        hidden_dim: int,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.projection = nn.Linear(
            2 * SPARSE_INTEGER_ADDRESS_BITS,
            hidden_dim,
            bias=False,
            device=device,
            dtype=dtype,
        )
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

    def forward(
        self,
        scale_ids: torch.Tensor,
        ordinals: torch.Tensor,
    ) -> torch.Tensor:
        ordinal_features = (
            ordinals[:, None]
            .bitwise_right_shift(self.ordinal_shifts[None, :])
            .bitwise_and(1)
        )
        scale_features = (
            scale_ids.to(torch.int64)[:, None]
            .bitwise_right_shift(self.scale_shifts[None, :])
            .bitwise_and(1)
        )
        features = torch.cat(
            (ordinal_features, scale_features),
            dim=-1,
        ).to(self.projection.weight.dtype)
        return self.projection(features.mul(2.0).sub(1.0))


class SparseFrontierEstimatorHead(nn.Module):
    """Shallow causal successor head over shared coefficient embeddings."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.LayerNorm(input_dim, device=device, dtype=dtype),
            nn.Linear(input_dim, hidden_dim, device=device, dtype=dtype),
            nn.GELU(),
            nn.Linear(hidden_dim, 16, device=device, dtype=dtype),
        )
        nn.init.normal_(
            self.network[-1].weight,
            mean=0.0,
            std=0.01 * hidden_dim**-0.5,
        )
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return self.network(states)

    def initialize_prior_(
        self,
        mask_counts: torch.Tensor,
        *,
        pseudocount: float,
    ) -> None:
        probabilities = (
            mask_counts.to(torch.float32) + float(pseudocount)
        )
        probabilities = probabilities / probabilities.sum()
        with torch.no_grad():
            self.network[-1].bias.copy_(
                probabilities.log().to(self.network[-1].bias)
            )


class SparseMultiLODContinuousSpectralImageTokenizer(nn.Module):
    """SIT whose learned tensor shapes depend on retained rows, never pixels."""

    def __init__(
        self,
        config: ContinuousSITConfig,
        sparse_config: SparseMultiLODSITConfig,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.encoder = ContinuousSITEncoder(
            config,
            device=device,
            dtype=dtype,
        )
        self.decoder = ContinuousSITDecoder(
            config,
            device=device,
            dtype=dtype,
        )
        self.analysis_address_embedding = SparseTreeAddressEmbedding(
            config.hidden_dim,
            device=device,
            dtype=dtype,
        )
        self.synthesis_address_embedding = SparseTreeAddressEmbedding(
            config.hidden_dim,
            device=device,
            dtype=dtype,
        )
        self.route_codec = SparseTreeRouteCodec(
            sparse_config.route_codec,
            device=device,
            dtype=dtype,
        )
        self.analysis_route_projection = nn.Linear(
            sparse_config.route_codec.hidden_dim,
            config.hidden_dim,
            bias=False,
            device=device,
            dtype=dtype,
        )
        self.synthesis_route_projection = nn.Linear(
            sparse_config.route_codec.hidden_dim,
            config.hidden_dim,
            bias=False,
            device=device,
            dtype=dtype,
        )
        self.frontier_estimator = SparseFrontierEstimatorHead(
            config.hidden_dim,
            sparse_config.frontier_hidden_dim,
            device=device,
            dtype=dtype,
        )
        self.config = config
        self.sparse_config = sparse_config

    def predict_frontier_successors(
        self,
        scale: int,
        rows: SparseCoefficientRows,
    ) -> torch.Tensor:
        """Predict only from currently visible sparse coefficient rows."""

        projections = self.encoder.patch_embeddings
        if projections is None:
            raise RuntimeError(
                "sparse frontier execution requires direct shared projections"
            )
        projection = projections[0 if scale == 0 else 1]
        values = rows.values.to(projection.weight.dtype)
        valid_scalars = rows.valid_counts.to(torch.float32).sum().clamp_min(1.0)
        scale_rms = values.float().square().sum().div(valid_scalars).sqrt()
        input_scale = scale_rms.clamp_min(
            torch.finfo(torch.float32).tiny
        ).reciprocal().to(values.dtype)
        scale_ids = torch.full(
            (rows.row_count,),
            scale,
            dtype=torch.int64,
            device=rows.ordinals.device,
        )
        states = projection(values * input_scale) + self.analysis_address_embedding(
            scale_ids,
            rows.ordinals,
        )
        return self.frontier_estimator(states)

    def initialize_frontier_estimator_from_mask_counts_(
        self,
        mask_counts: torch.Tensor,
    ) -> None:
        """Install the observed sparse-tree mask law before meta-sampling."""

        self.frontier_estimator.initialize_prior_(
            mask_counts,
            pseudocount=self.sparse_config.frontier_prior_pseudocount,
        )

    def initialize_route_codec_from_mask_counts_(
        self,
        mask_counts: torch.Tensor,
    ) -> None:
        """Install the observed sparse-tree law in the public route head."""

        self.route_codec.initialize_prior_(
            mask_counts,
            pseudocount=self.sparse_config.frontier_prior_pseudocount,
        )

    def prepare_compiled_execution_(
        self,
        *,
        maximum_documents: int | None = None,
    ) -> "SparseMultiLODContinuousSpectralImageTokenizer":
        self.encoder.prepare_compiled_execution_(
            maximum_documents=maximum_documents,
        )
        self.decoder.prepare_compiled_execution_(
            maximum_documents=maximum_documents,
        )
        return self

    def _tokenize_metadata(
        self,
        prepared: PreparedSparseMultiLOD,
    ) -> PackedIntegerMetadataTokens:
        """Emit a fixed learned RVQ prefix without residual correction."""

        rows = prepared.metadata_rvq_rows
        stage_count = self.config.metadata_rvq_stage_count
        if not 0 < stage_count <= len(self.encoder.metadata_rvq.codebooks):
            raise ValueError(
                "fixed metadata prefix requires at least one configured stage"
            )
        residual = rows.values.to(torch.int64)
        selected_ids = []
        fit_terms = []
        for codebook in tuple(
            self.encoder.metadata_rvq.codebooks
        )[:stage_count]:
            integer_atoms = straight_through_integer_atoms(codebook)
            source = residual.to(integer_atoms.dtype)
            squared_distance = (
                source[:, None, :] - integer_atoms[None, :, :]
            ).to(torch.float32).square().mean(dim=-1)
            selected_id = squared_distance.argmin(dim=-1)
            selected_ids.append(selected_id)
            selected_atom = integer_atoms.index_select(0, selected_id)
            source_float = source.to(torch.float32).detach()
            source_scale = source_float.square().mean(dim=-1).clamp_min(1.0)
            fit_terms.append(
                (
                    selected_atom.to(torch.float32) - source_float
                ).square().mean(dim=-1) / source_scale
            )
            residual = residual - torch.round(
                codebook.detach()
            ).to(torch.int64).index_select(0, selected_id)
        stage_indices = torch.stack(tuple(selected_ids), dim=1)
        codebook_fit_loss = torch.stack(tuple(fit_terms), dim=1).mean()
        layout = self.encoder.metadata_rvq.token_layout
        row_count = rows.values.shape[0]
        document_row_offsets = rows.document_row_offsets.to(torch.int64)
        document_count = document_row_offsets.shape[0] - 1
        rows_per_document = document_row_offsets.diff()
        row_document_ids = torch.repeat_interleave(
            torch.arange(
                document_count,
                dtype=torch.int64,
                device=rows.values.device,
            ),
            rows_per_document,
            output_size=row_count,
        )
        row_tokens = torch.cat((
            torch.full(
                (row_count, 1),
                layout.row_begin,
                dtype=torch.int64,
                device=rows.values.device,
            ),
            stage_indices
            + self.encoder.metadata_rvq.stage_offsets[None, :stage_count],
            torch.full(
                (row_count, 1),
                layout.exact_begin,
                dtype=torch.int64,
                device=rows.values.device,
            ),
            torch.full(
                (row_count, 1),
                layout.row_end,
                dtype=torch.int64,
                device=rows.values.device,
            ),
        ), dim=1)
        tokens_per_row = row_tokens.shape[1]
        flat_rows = row_tokens.reshape(-1)
        flat_document_ids = torch.repeat_interleave(
            row_document_ids,
            tokens_per_row,
            output_size=flat_rows.shape[0],
        )
        token_ids = torch.empty(
            flat_rows.shape[0] + 2 * document_count,
            dtype=torch.int64,
            device=rows.values.device,
        )
        flat_destinations = (
            torch.arange(
                flat_rows.shape[0],
                dtype=torch.int64,
                device=rows.values.device,
            )
            + 2 * flat_document_ids
            + 1
        )
        token_ids.index_copy_(0, flat_destinations, flat_rows)
        document_token_offsets = (
            document_row_offsets * tokens_per_row
            + 2 * torch.arange(
                document_count + 1,
                dtype=torch.int64,
                device=rows.values.device,
            )
        )
        token_ids.index_fill_(
            0,
            document_token_offsets[:-1],
            layout.document_begin,
        )
        token_ids.index_fill_(
            0,
            document_token_offsets[1:] - 1,
            layout.document_end,
        )
        row_token_starts = (
            torch.arange(
                row_count,
                dtype=torch.int64,
                device=rows.values.device,
            )
            * tokens_per_row
            + 2 * row_document_ids
            + 1
        )
        return PackedIntegerMetadataTokens(
            token_ids=token_ids,
            document_token_offsets=document_token_offsets,
            row_token_starts=row_token_starts,
            row_token_ends=row_token_starts + tokens_per_row,
            stage_indices=stage_indices,
            stage_counts=torch.full(
                (row_count,),
                stage_count,
                dtype=torch.int64,
                device=rows.values.device,
            ),
            codebook_fit_loss=codebook_fit_loss,
        )

    @staticmethod
    def _geometry_header(
        prepared: PreparedSparseMultiLOD,
    ) -> SparseMultiLODGeometryHeader:
        layouts = prepared.coefficients.layouts
        return SparseMultiLODGeometryHeader(
            heights=tuple(layout.height for layout in layouts),
            widths=tuple(layout.width for layout in layouts),
            full_levels=tuple(layout.levels for layout in layouts),
            cells_per_brick=tuple(
                layout.cells_per_brick for layout in layouts
            ),
            admitted_scale_counts=prepared.coefficients.document_scale_counts,
        )

    @staticmethod
    def _document_scale_capacities(
        geometry: SparseMultiLODGeometryHeader,
        *,
        device: torch.device,
    ) -> torch.Tensor:
        document_count = len(geometry.heights)
        field_lengths = (
            len(geometry.widths),
            len(geometry.full_levels),
            len(geometry.cells_per_brick),
            len(geometry.admitted_scale_counts),
        )
        if document_count == 0 or any(
            length != document_count for length in field_lengths
        ):
            raise ValueError(
                "geometry header fields must describe the same nonempty pack"
            )
        capacities = []
        for height, width, full_levels, cells_per_brick, admitted in zip(
            geometry.heights,
            geometry.widths,
            geometry.full_levels,
            geometry.cells_per_brick,
            geometry.admitted_scale_counts,
            strict=True,
        ):
            if height <= 0 or width <= 0 or cells_per_brick <= 0:
                raise ValueError("geometry dimensions must be positive")
            if full_levels < 0 or full_levels >= SPARSE_INTEGER_ADDRESS_BITS:
                raise ValueError("geometry full_levels exceeds address type")
            if admitted <= 0 or admitted > full_levels + 1:
                raise ValueError(
                    "admitted_scale_count must be in [1, full_levels + 1]"
                )
            document_capacities = []
            for scale in range(geometry.scale_count):
                if scale >= admitted:
                    document_capacities.append(0)
                    continue
                spatial_divisor = 1 << (
                    full_levels
                    if scale == 0
                    else full_levels - scale + 1
                )
                cells = (
                    (height // spatial_divisor)
                    * (width // spatial_divisor)
                )
                document_capacities.append(
                    -(-cells // cells_per_brick)
                )
            capacities.append(tuple(document_capacities))
        return torch.tensor(
            tuple(capacities),
            dtype=torch.int64,
            device=device,
        )

    @staticmethod
    def _row_document_ids(
        offsets: torch.Tensor,
        row_count: int,
    ) -> torch.Tensor:
        counts = offsets.diff().to(torch.int64)
        return torch.repeat_interleave(
            torch.arange(
                counts.shape[0],
                dtype=torch.int64,
                device=offsets.device,
            ),
            counts,
            output_size=row_count,
        )

    def _align_policy_targets(
        self,
        prepared: PreparedSparseMultiLOD,
        route: SparseTreeRoute,
        execution: SparseTreeExecution,
        document_scale_input_scales: torch.Tensor,
    ) -> SparseMultiLODOnPolicyTargets:
        """Join B-policy rows to sampled rows in work proportional to K."""

        source_scales = prepared.coefficients.scales
        band_count = max(
            len(execution.scale_ordinals),
            len(source_scales),
        )
        selected_by_source = [
            torch.zeros(
                rows.row_count,
                dtype=torch.bool,
                device=rows.values.device,
            )
            for rows in source_scales
        ]
        aligned_values = []
        aligned_valid_counts = []
        aligned_input_scales = []
        aligned_present = []
        projections = self.encoder.patch_embeddings
        document_count = prepared.coefficients.document_count
        for scale in range(band_count):
            projection = projections[0 if scale == 0 else 1]
            if scale < len(execution.scale_ordinals):
                query_ordinals = execution.scale_ordinals[scale]
                query_offsets = execution.scale_document_offsets[scale]
            else:
                reference = source_scales[scale]
                query_ordinals = reference.ordinals[:0]
                query_offsets = torch.zeros(
                    document_count + 1,
                    dtype=torch.int64,
                    device=reference.ordinals.device,
                )
            query_count = query_ordinals.shape[0]
            query_documents = self._row_document_ids(
                query_offsets,
                query_count,
            )
            row_input_scales = (
                document_scale_input_scales[:, scale].index_select(
                    0,
                    query_documents,
                )[:, None]
                if scale < document_scale_input_scales.shape[1]
                else document_scale_input_scales.new_empty((0, 1))
            )
            valid_count_parts = []
            for document, layout in enumerate(
                prepared.coefficients.layouts
            ):
                document_ordinals = query_ordinals[
                    query_documents.eq(document)
                ]
                valid_count_parts.append(
                    torch.zeros_like(document_ordinals, dtype=torch.int32)
                    if scale > layout.levels
                    else sparse_row_valid_counts(
                        layout,
                        scale,
                        document_ordinals,
                    )
                )
            query_valid_counts = torch.cat(tuple(valid_count_parts))
            if scale >= len(source_scales):
                aligned_values.append(torch.zeros(
                    (query_count, projection.in_features),
                    dtype=projection.weight.dtype,
                    device=query_ordinals.device,
                ))
                aligned_valid_counts.append(query_valid_counts)
                aligned_input_scales.append(row_input_scales)
                aligned_present.append(torch.zeros(
                    query_count,
                    dtype=torch.bool,
                    device=query_ordinals.device,
                ))
                continue

            source = source_scales[scale]
            source_documents = self._row_document_ids(
                source.document_offsets,
                source.row_count,
            )
            addresses = torch.cat((
                torch.stack((query_documents, query_ordinals), dim=-1),
                torch.stack((source_documents, source.ordinals), dim=-1),
            ))
            unique_addresses, inverse = torch.unique(
                addresses,
                dim=0,
                sorted=True,
                return_inverse=True,
            )
            query_indices = inverse[:query_count]
            source_indices = inverse[query_count:]
            union_count = unique_addresses.shape[0]
            union_values = source.values.new_zeros(
                (union_count, source.values.shape[-1])
            ).index_copy(0, source_indices, source.values)
            union_valid_counts = torch.zeros(
                (union_count,),
                dtype=torch.int32,
                device=source.values.device,
            ).index_copy(
                0,
                query_indices,
                query_valid_counts,
            ).index_copy(
                0,
                source_indices,
                source.valid_counts.to(torch.int32),
            )
            source_present = torch.zeros(
                union_count,
                dtype=torch.bool,
                device=source.values.device,
            ).index_fill(0, source_indices, True)
            query_present = torch.zeros_like(source_present).index_fill(
                0,
                query_indices,
                True,
            )
            aligned_values.append(union_values.index_select(0, query_indices))
            aligned_valid_counts.append(
                union_valid_counts.index_select(0, query_indices)
            )
            aligned_input_scales.append(row_input_scales)
            aligned_present.append(source_present.index_select(0, query_indices))
            selected_by_source[scale] = query_present.index_select(
                0,
                source_indices,
            )
        return SparseMultiLODOnPolicyTargets(
            route=route,
            execution=execution,
            scale_values=tuple(aligned_values),
            scale_valid_counts=tuple(aligned_valid_counts),
            scale_input_scales=tuple(aligned_input_scales),
            scale_present=tuple(aligned_present),
            ground_truth_selected=tuple(selected_by_source),
            document_scale_input_scales=document_scale_input_scales,
        )

    def _project_policy_rows(
        self,
        policy: SparseMultiLODOnPolicyTargets,
        route_document_latents: torch.Tensor,
    ) -> torch.Tensor:
        projections = self.encoder.patch_embeddings
        projection_dtype = projections[0].weight.dtype
        execution_scale_count = len(policy.execution.scale_ordinals)
        normalized = tuple(
            values.to(projection_dtype) * scale.to(projection_dtype)
            for values, scale in zip(
                policy.scale_values[:execution_scale_count],
                policy.scale_input_scales[:execution_scale_count],
                strict=True,
            )
        )
        projected_by_scale = (
            projections[0](normalized[0]),
            *tuple(projections[1](values) for values in normalized[1:]),
        )
        projected_scale_major = torch.cat(projected_by_scale, dim=0)
        projected = projected_scale_major.new_empty(
            projected_scale_major.shape
        ).index_copy(
            0,
            torch.cat(policy.execution.scale_sequence_indices),
            projected_scale_major,
        )
        document_ids = torch.repeat_interleave(
            torch.arange(
                policy.execution.content_document_offsets.shape[0] - 1,
                dtype=torch.int64,
                device=projected.device,
            ),
            policy.execution.content_document_offsets.diff().to(torch.int64),
            output_size=projected.shape[0],
        )
        return (
            projected
            + self.analysis_address_embedding(
                policy.execution.sequence_scale_ids,
                policy.execution.sequence_ordinals,
            )
            + self.analysis_route_projection(
                route_document_latents
            ).index_select(0, document_ids)
        )

    def encode_with_auxiliary(
        self,
        prepared: PreparedSparseMultiLOD,
        *,
        route_estimator_probability: float | None = None,
        route_exact_prefix_scale_count: int = 0,
        route_sampling_temperature: float = 1.0,
        generator: torch.Generator | None = None,
    ) -> SparseMultiLODEncoderForward:
        tokens = prepared.coefficient_tokens
        metadata = self._tokenize_metadata(prepared)
        route = self.route_codec.encode(
            tokens,
        )
        geometry = self._geometry_header(prepared)
        document_scale_capacities = self._document_scale_capacities(
            geometry,
            device=tokens.sequence_ordinals.device,
        )
        decoded_metadata = self.encoder.metadata_rvq.decode(
            metadata.token_ids,
            metadata.document_token_offsets,
        )
        document_scale_input_scales = (
            sparse_scale_input_scales_from_metadata_rows(
                decoded_metadata,
                document_scale_counts=geometry.admitted_scale_counts,
                scale_count=geometry.scale_count,
                fractional_bits=(
                    self.sparse_config.scale_normalization_fractional_bits
                ),
            )
        )
        if route_estimator_probability is None:
            sampled_policy = self.route_codec.decode_straight_through(
                route.document_latents,
                prepared.tree_route,
                document_scale_capacities=document_scale_capacities,
            )
        else:
            sampled_policy = self.route_codec.sample_straight_through(
                route.document_latents,
                prepared.tree_route,
                document_scale_capacities=document_scale_capacities,
                estimator_probability=route_estimator_probability,
                exact_prefix_scale_count=route_exact_prefix_scale_count,
                temperature=route_sampling_temperature,
                generator=generator,
            )
        policy_route = sampled_policy.route
        policy_successor_logits = sampled_policy.successor_logits
        policy_successor_targets = sampled_policy.successor_targets
        policy_execution = prepare_sparse_tree_execution(policy_route)
        policy_targets = self._align_policy_targets(
            prepared,
            policy_route,
            policy_execution,
            document_scale_input_scales,
        )
        encoded = self.encoder.forward_projected_content(
            self._project_policy_rows(policy_targets, route.document_latents),
            policy_execution.content_document_offsets,
            policy_execution.scale_sequence_indices,
            metadata,
        )
        public_encoding = SparseMultiLODEncoding(
            metadata_token_ids=encoded.encoding.metadata_token_ids,
            metadata_document_offsets=(
                encoded.encoding.metadata_document_offsets
            ),
            geometry=geometry,
            geometry_word_count=geometry.word_count,
            content_latents=encoded.encoding.content_latents,
            content_document_offsets=(
                encoded.encoding.content_document_offsets
            ),
            tree_route_code=route.code,
            metadata_rvq_fit_loss=(
                encoded.encoding.metadata_rvq_fit_loss
            ),
            route_fit_loss=route.fit_loss,
            route_accuracy=route.accuracy,
        )
        return SparseMultiLODEncoderForward(
            encoding=public_encoding,
            auxiliary_states=encoded.auxiliary_states,
            successor_logits=route.successor_logits,
            successor_targets=tokens.sequence_successor_masks.to(
                torch.int64
            ),
            policy_successor_logits=policy_successor_logits,
            policy_successor_targets=policy_successor_targets,
            on_policy_targets=policy_targets,
        )

    def encode(
        self,
        prepared: PreparedSparseMultiLOD,
    ) -> SparseMultiLODEncoding:
        return self.encode_with_auxiliary(prepared).encoding

    def _decoder_row_scales(
        self,
        scale_document_offsets: tuple[torch.Tensor, ...],
        scale_row_counts: tuple[int, ...],
        document_scale_input_scales: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        scales = []
        for scale, (offsets, row_count) in enumerate(zip(
            scale_document_offsets,
            scale_row_counts,
            strict=True,
        )):
            scales.append(
                document_scale_input_scales[:, scale]
                .repeat_interleave(
                    offsets.diff().to(torch.int64),
                    output_size=row_count,
                )[:, None]
            )
        return tuple(scales)

    def _decode_execution(
        self,
        encoding: SparseMultiLODEncoding,
        route: SparseTreeRoute,
        execution: SparseTreeExecution,
        document_scale_input_scales: torch.Tensor,
    ) -> SparseMultiLODDecoding:
        """Decode one already-lowered sparse execution without reparsing it."""

        route_document_latents = self.route_codec.decode_document_latents(
            encoding.tree_route_code
        )
        route_document_ids = torch.repeat_interleave(
            torch.arange(
                execution.content_document_offsets.shape[0] - 1,
                dtype=torch.int64,
                device=encoding.content_latents.device,
            ),
            execution.content_document_offsets.diff().to(torch.int64),
            output_size=encoding.content_latents.shape[0],
        )
        content_states = self.decoder.latent_embedding(
            encoding.content_latents
        ) + self.synthesis_address_embedding(
            execution.sequence_scale_ids,
            execution.sequence_ordinals,
        ) + self.synthesis_route_projection(
            route_document_latents
        ).index_select(
            0,
            route_document_ids,
        )
        packed = self.decoder.metadata_embedding(
            PackedLiteralPrefixInput(
                literal_token_ids=encoding.metadata_token_ids,
                literal_document_offsets=(
                    encoding.metadata_document_offsets
                ),
                continuous_rows=content_states,
                continuous_document_offsets=(
                    execution.content_document_offsets
                ),
            )
        )
        content_indices = packed.continuous_positions
        approximation_indices = torch.cat(
            (
                packed.literal_positions,
                content_indices.index_select(
                    0,
                    execution.scale_sequence_indices[0],
                ),
            )
        )
        detail_indices = content_indices.index_select(
            0,
            torch.cat(execution.scale_sequence_indices[1:]),
        )
        hidden = self.decoder.backbone(
            packed.values,
            packed.document_offsets,
            approximation_indices,
            detail_indices,
            packed.local_ordinals,
            packed.literal_positions,
            None,
        )
        content_hidden = hidden.index_select(0, content_indices)
        row_scales = self._decoder_row_scales(
            execution.scale_document_offsets,
            tuple(values.shape[0] for values in execution.scale_ordinals),
            document_scale_input_scales,
        )
        normalized_values = (
            self.decoder.patch_outputs[0](
                content_hidden.index_select(
                    0,
                    execution.scale_sequence_indices[0],
                )
            ),
            *tuple(
                self.decoder.patch_outputs[1](
                    content_hidden.index_select(0, indices)
                )
                for indices in execution.scale_sequence_indices[1:]
            ),
        )
        return SparseMultiLODDecoding(
            scale_values=tuple(
                values / scale.to(values.dtype)
                for values, scale in zip(
                    normalized_values,
                    row_scales,
                    strict=True,
                )
            ),
            scale_ordinals=execution.scale_ordinals,
            scale_document_offsets=(
                execution.scale_document_offsets
            ),
            scale_successor_masks=route.scale_successor_masks,
            scale_input_scales=row_scales,
            states=hidden,
        )

    def decode(
        self,
        encoding: SparseMultiLODEncoding,
    ) -> SparseMultiLODDecoding:
        decoded_metadata = self.encoder.metadata_rvq.decode(
            encoding.metadata_token_ids,
            encoding.metadata_document_offsets,
        )
        document_scale_input_scales = (
            sparse_scale_input_scales_from_metadata_rows(
                decoded_metadata,
                document_scale_counts=(
                    encoding.geometry.admitted_scale_counts
                ),
                scale_count=encoding.geometry.scale_count,
                fractional_bits=(
                    self.sparse_config.scale_normalization_fractional_bits
                ),
            )
        )
        document_scale_capacities = self._document_scale_capacities(
            encoding.geometry,
            device=encoding.content_latents.device,
        )
        tree_route = self.route_codec.decode(
            encoding.tree_route_code,
            document_scale_capacities=document_scale_capacities,
        )
        execution = prepare_sparse_tree_execution(tree_route)
        return self._decode_execution(
            encoding,
            tree_route,
            execution,
            document_scale_input_scales,
        )

    def decode_on_policy(
        self,
        encoding: SparseMultiLODEncoding,
        policy: SparseMultiLODOnPolicyTargets,
    ) -> SparseMultiLODDecoding:
        """Decode the explicit mixed B policy selected by the curriculum.

        This route is constructed before content packing and contains every
        learned mistake selected by meta-sampling. It is not an exact target
        route and performs no correction after routing.
        """

        decoded_metadata = self.encoder.metadata_rvq.decode(
            encoding.metadata_token_ids,
            encoding.metadata_document_offsets,
        )
        document_scale_input_scales = (
            sparse_scale_input_scales_from_metadata_rows(
                decoded_metadata,
                document_scale_counts=(
                    encoding.geometry.admitted_scale_counts
                ),
                scale_count=encoding.geometry.scale_count,
                fractional_bits=(
                    self.sparse_config.scale_normalization_fractional_bits
                ),
            )
        )
        return self._decode_execution(
            encoding,
            policy.route,
            policy.execution,
            document_scale_input_scales,
        )

    def begin_decode(
        self,
        encoding: SparseMultiLODEncoding,
    ) -> SparseMultiLODDecodeState:
        """Parse the learned image code and expose its first sparse frontier."""

        decoded_metadata = self.encoder.metadata_rvq.decode(
            encoding.metadata_token_ids,
            encoding.metadata_document_offsets,
        )
        document_scale_input_scales = (
            sparse_scale_input_scales_from_metadata_rows(
                decoded_metadata,
                document_scale_counts=(
                    encoding.geometry.admitted_scale_counts
                ),
                scale_count=encoding.geometry.scale_count,
                fractional_bits=(
                    self.sparse_config.scale_normalization_fractional_bits
                ),
            )
        )
        document_scale_capacities = self._document_scale_capacities(
            encoding.geometry,
            device=encoding.content_latents.device,
        )
        return SparseMultiLODDecodeState(
            document_scale_input_scales=document_scale_input_scales,
            route=self.route_codec.begin_decode(
                encoding.tree_route_code,
                document_scale_capacities=document_scale_capacities,
            ),
            scale_successor_masks=(),
            scale_document_offsets=(),
        )

    @staticmethod
    def _prefix_encoding(
        encoding: SparseMultiLODEncoding,
        execution: SparseTreeExecution,
    ) -> SparseMultiLODEncoding:
        prefix_counts = execution.content_document_offsets.diff().to(
            torch.int64
        )
        documents = prefix_counts.shape[0]
        prefix_row_count = execution.sequence_ordinals.shape[0]
        document_ids = torch.repeat_interleave(
            torch.arange(
                documents,
                dtype=torch.int64,
                device=prefix_counts.device,
            ),
            prefix_counts,
            output_size=prefix_row_count,
        )
        local_ordinals = torch.arange(
            prefix_row_count,
            dtype=torch.int64,
            device=prefix_counts.device,
        ) - torch.repeat_interleave(
            execution.content_document_offsets[:-1],
            prefix_counts,
            output_size=prefix_row_count,
        )
        source_positions = encoding.content_document_offsets[:-1].index_select(
            0,
            document_ids,
        ) + local_ordinals
        return encoding._replace(
            content_latents=encoding.content_latents.index_select(
                0,
                source_positions,
            ),
            content_document_offsets=execution.content_document_offsets,
        )

    def decode_next_scale(
        self,
        encoding: SparseMultiLODEncoding,
        state: SparseMultiLODDecodeState,
    ) -> tuple[SparseMultiLODDecoding, SparseMultiLODDecodeState]:
        """Extend inference by one scale without expanding future addresses."""

        decoded_scale, route_state = self.route_codec.decode_next_scale(
            state.route,
        )
        next_state = state._replace(
            route=route_state,
            scale_successor_masks=(
                *state.scale_successor_masks,
                decoded_scale.successor_masks,
            ),
            scale_document_offsets=(
                *state.scale_document_offsets,
                decoded_scale.document_offsets,
            ),
        )
        route = SparseTreeRoute(
            scale_successor_masks=next_state.scale_successor_masks,
            scale_document_offsets=next_state.scale_document_offsets,
            root_capacities=route_state.root_capacities,
        )
        execution = prepare_sparse_tree_execution(route)
        return (
            self._decode_execution(
                self._prefix_encoding(encoding, execution),
                route,
                execution,
                state.document_scale_input_scales,
            ),
            next_state,
        )

    def forward(
        self,
        prepared: PreparedSparseMultiLOD,
    ) -> SparseMultiLODOutput:
        encoder_forward = self.encode_with_auxiliary(prepared)
        return SparseMultiLODOutput(
            encoding=encoder_forward.encoding,
            decoding=self.decode(encoder_forward.encoding),
        )

    def initialize_metadata_rvq_from_rows_(
        self,
        metadata_rvq_values: torch.Tensor,
    ) -> None:
        self.encoder.initialize_metadata_rvq_from_rows_(metadata_rvq_values)

    def update_sparse_router_bias_(self) -> None:
        self.encoder.update_sparse_router_bias_()
        self.decoder.update_sparse_router_bias_()

    def refresh_low_precision_training_state_(self) -> None:
        self.encoder.refresh_low_precision_training_state_()
        self.decoder.refresh_low_precision_training_state_()


__all__ = [
    "SparseMultiLODContinuousSpectralImageTokenizer",
    "SparseMultiLODDecodeState",
    "SparseMultiLODDecoding",
    "SparseMultiLODEncoderForward",
    "SparseMultiLODEncoding",
    "SparseMultiLODGeometryHeader",
    "SparseMultiLODOnPolicyTargets",
    "SparseMultiLODOutput",
    "SparseMultiLODSITConfig",
    "SparseFrontierEstimatorHead",
    "SparseTreeAddressEmbedding",
]
