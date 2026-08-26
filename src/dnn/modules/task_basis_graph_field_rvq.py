"""Document-level RVQ atoms evaluated over binary refinement coordinates."""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import torch
from torch import nn

from src.data.basis_rows import PackedBasisGraphField


class GraphFieldRVQConfig(NamedTuple):
    field_width: int
    coordinate_dim: int
    maximum_path_depth: int
    stage_count: int
    codebook_size: int


class GraphFieldRVQCode(NamedTuple):
    token_ids: torch.Tensor
    document_token_offsets: torch.Tensor


class GraphFieldRVQEncoding(NamedTuple):
    code: GraphFieldRVQCode
    reconstructed_values: torch.Tensor
    fit_loss: torch.Tensor


class GraphFieldFunctionProduct(NamedTuple):
    encode: Callable[[PackedBasisGraphField], GraphFieldRVQEncoding]
    decode: Callable[
        [GraphFieldRVQCode, torch.Tensor, torch.Tensor, torch.Tensor],
        torch.Tensor,
    ]


def _path_coordinate_features(
    digit_embeddings: torch.Tensor,
    codes: torch.Tensor,
    depths: torch.Tensor,
) -> torch.Tensor:
    """Sum learned root-to-node digit coordinates without a node table."""

    path_positions = torch.arange(
        digit_embeddings.shape[0],
        dtype=torch.int64,
        device=codes.device,
    )
    live = path_positions[None, :] < depths[:, None]
    shifts = depths[:, None] - path_positions[None, :] - 1
    digits = torch.bitwise_and(
        torch.bitwise_right_shift(codes[:, None], shifts.clamp_min(0)),
        1,
    )
    selected = digit_embeddings[
        path_positions[None, :].expand_as(digits),
        digits,
    ]
    return (selected * live[..., None]).sum(1)


def _field_atoms(
    features: torch.Tensor,
    weights: torch.Tensor,
    biases: torch.Tensor,
) -> torch.Tensor:
    """Evaluate every candidate field atom at one coordinate relation."""

    return torch.einsum("nh,kfh->nkf", features, weights) + biases[None, :, :]


def _decode_graph_field(
    module: "GraphFieldResidualVQ",
    code: GraphFieldRVQCode,
    node_codes: torch.Tensor,
    node_depths: torch.Tensor,
    node_document_ids: torch.Tensor,
) -> torch.Tensor:
    features = _path_coordinate_features(
        module.path_digit_embeddings,
        node_codes,
        node_depths,
    )
    document_count = code.document_token_offsets.shape[0] - 1
    selected_ids = code.token_ids.reshape(document_count, module.config.stage_count)
    output = module.base_field[None, :].expand(
        node_codes.shape[0],
        -1,
    )
    for stage in range(module.config.stage_count):
        local_ids = selected_ids[:, stage] - stage * module.config.codebook_size
        weights = module.atom_weights[stage].index_select(
            0,
            local_ids,
        ).index_select(0, node_document_ids)
        biases = module.atom_biases[stage].index_select(
            0,
            local_ids,
        ).index_select(0, node_document_ids)
        output = output + torch.einsum("nh,nfh->nf", features, weights) + biases
    return output


def graph_field_function_product(
    module: "GraphFieldResidualVQ",
) -> GraphFieldFunctionProduct:
    """Bind encoding and graph-coordinate unembedding as a paired product."""

    return GraphFieldFunctionProduct(
        encode=module.forward,
        decode=lambda code, codes, depths, documents: _decode_graph_field(
            module,
            code,
            codes,
            depths,
            documents,
        ),
    )


class GraphFieldResidualVQ(nn.Module):
    """Quantize a complete ragged graph field into O(stage-count) tokens.

    A codebook entry is not a node embedding.  It is a field functional whose
    value is evaluated at every supplied path coordinate.  Greedy selection
    minimizes uniform mean square field error per document and each selected
    stage ID occupies one literal metadata position.
    """

    def __init__(
        self,
        config: GraphFieldRVQConfig,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.path_digit_embeddings = nn.Parameter(
            torch.randn(
                config.maximum_path_depth,
                2,
                config.coordinate_dim,
                device=device,
                dtype=dtype,
            )
            * config.coordinate_dim**-0.5
        )
        self.atom_weights = nn.Parameter(
            torch.randn(
                config.stage_count,
                config.codebook_size,
                config.field_width,
                config.coordinate_dim,
                device=device,
                dtype=torch.float32,
            )
            * config.coordinate_dim**-0.5
        )
        self.atom_biases = nn.Parameter(
            torch.zeros(
                config.stage_count,
                config.codebook_size,
                config.field_width,
                device=device,
                dtype=torch.float32,
            )
        )
        self.base_field = nn.Parameter(
            torch.zeros(
                config.field_width,
                device=device,
                dtype=torch.float32,
            )
        )
        self.config = config

    @property
    def vocabulary_size(self) -> int:
        return self.config.stage_count * self.config.codebook_size

    def forward(
        self,
        field: PackedBasisGraphField,
    ) -> GraphFieldRVQEncoding:
        source = field.values.to(torch.float32)
        features = _path_coordinate_features(
            self.path_digit_embeddings,
            field.node_codes,
            field.node_depths,
        ).to(torch.float32)
        reconstructed = self.base_field[None, :].expand_as(source)
        residual = source - reconstructed
        selected_by_stage: list[torch.Tensor] = []
        document_count = field.node_document_offsets.shape[0] - 1
        for stage in range(self.config.stage_count):
            document_ids: list[torch.Tensor] = []
            selected_values = torch.zeros_like(source)
            for document in range(document_count):
                begin = field.node_document_offsets[document]
                end = field.node_document_offsets[document + 1]
                document_features = features[begin:end]
                candidates = _field_atoms(
                    document_features,
                    self.atom_weights[stage],
                    self.atom_biases[stage],
                )
                errors = (
                    candidates - residual[begin:end, None, :].detach()
                ).square().sum((0, 2)) / max(
                    candidates.shape[0] * self.config.field_width,
                    1,
                )
                selected_id = torch.argmin(errors)
                document_ids.append(selected_id)
                selected_values[begin:end] = candidates[:, selected_id, :]
            selected_by_stage.append(torch.stack(document_ids))
            reconstructed = reconstructed + selected_values
            residual = source - reconstructed
        selected = torch.stack(selected_by_stage, dim=1)
        stage_offsets = self.config.codebook_size * torch.arange(
            self.config.stage_count,
            dtype=torch.int64,
            device=source.device,
        )
        token_ids = (selected + stage_offsets[None, :]).reshape(-1)
        token_offsets = torch.arange(
            document_count + 1,
            dtype=torch.int64,
            device=source.device,
        ) * self.config.stage_count
        source_scale = (
            source.detach().square().sum() / max(source.numel(), 1)
        ).clamp_min(1.0)
        fit_loss = (
            (reconstructed - source.detach()).square().sum()
            + 0.25 * (reconstructed.detach() - source).square().sum()
        ) / (
            max(source.numel(), 1) * source_scale
        )
        public = source + (reconstructed - source).detach()
        return GraphFieldRVQEncoding(
            code=GraphFieldRVQCode(token_ids, token_offsets),
            reconstructed_values=public,
            fit_loss=fit_loss,
        )


__all__ = [
    "GraphFieldFunctionProduct",
    "GraphFieldRVQCode",
    "GraphFieldRVQConfig",
    "GraphFieldRVQEncoding",
    "GraphFieldResidualVQ",
    "graph_field_function_product",
]
