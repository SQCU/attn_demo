"""The one shared SiT for literal metadata and task-basis coefficients."""

import torch
from de_fault_transformer.model_execution import bind_model_execution_
from torch import nn

from src.data.basis_rows import BasisLayoutFunctionProduct

from .task_basis_decoder import TaskBasisDecoder
from .task_basis_encoder import TaskBasisEncoder
from .task_basis_function_products import (
    TaskBasisFunctionProducts,
    coefficient_row_function_product,
    literal_sequence_function_product,
    metadata_function_product,
    task_basis_autoencoder_function_product,
)
from .task_basis_graph_field_rvq import graph_field_function_product
from .task_basis_tokenizer_config import TaskBasisSITConfig


class TaskBasisSpectralTokenizer(nn.Module):
    """Own one standard H-rank embedding/unembedding and one SiT trunk pair."""

    def __init__(
        self,
        config: TaskBasisSITConfig,
        layout: BasisLayoutFunctionProduct,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.encoder = TaskBasisEncoder(config, device=device, dtype=dtype)
        self.decoder = TaskBasisDecoder(config, device=device, dtype=dtype)
        coefficients = coefficient_row_function_product(
            self.encoder.basis_row_embedding,
            self.decoder.basis_row_unembedding,
            config.hidden_dim,
        )
        intrinsic_namespace = self.encoder.metadata_rvq.token_layout.vocabulary_limit
        realized_namespace = (
            intrinsic_namespace
            + self.encoder.intrinsic_sparsity_rvq.vocabulary_size
        )
        metadata = metadata_function_product(
            self.encoder.metadata_rvq,
            graph_field_function_product(self.encoder.intrinsic_sparsity_rvq),
            graph_field_function_product(self.encoder.realized_sparsity_rvq),
            layout,
            geometry_stage_count=config.metadata_rvq_stage_count,
            emit_exact_geometry_residual=(
                config.metadata_rvq_emit_exact_residual
            ),
            intrinsic_namespace=intrinsic_namespace,
            realized_namespace=realized_namespace,
        )
        literal_sequences = literal_sequence_function_product(
            self.encoder.metadata_embedding,
            self.decoder.metadata_embedding,
            encoder_local_window=self.encoder.backbone.config.context_length,
            decoder_local_window=self.decoder.backbone.config.context_length,
        )
        self.functionals = TaskBasisFunctionProducts(
            coefficients=coefficients,
            metadata=metadata,
            literal_sequences=literal_sequences,
            autoencoder=task_basis_autoencoder_function_product(
                self.encoder,
                self.decoder,
                coefficients,
                metadata,
                literal_sequences,
            ),
        )
        self.config = config
        bind_model_execution_(self)


__all__ = [
    "TaskBasisSpectralTokenizer",
]
