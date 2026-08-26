"""The one shared SiT for literal metadata and task-basis coefficients."""

from typing import NamedTuple

import torch
from de_fault_transformer.model_execution import bind_model_execution_
from torch import nn

from .task_basis_decoder import TaskBasisDecoder
from .task_basis_encoder import TaskBasisEncoder
from .task_basis_function_products import (
    TaskBasisFunctionProducts,
    coefficient_row_function_product,
    literal_sequence_function_product,
    metadata_function_product,
)
from .packed_causal_transformer import PackedCausalTransformerWorkspace
from .task_basis_tokenizer_config import TaskBasisSITConfig


class TaskBasisExecutionWorkspace(NamedTuple):
    encoder: PackedCausalTransformerWorkspace
    decoder: PackedCausalTransformerWorkspace


class TaskBasisSpectralTokenizer(nn.Module):
    """Own one standard H-rank embedding/unembedding and one SiT trunk pair."""

    def __init__(
        self,
        config: TaskBasisSITConfig,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.encoder = TaskBasisEncoder(config, device=device, dtype=dtype)
        self.decoder = TaskBasisDecoder(config, device=device, dtype=dtype)
        self.functionals = TaskBasisFunctionProducts(
            coefficients=coefficient_row_function_product(
                self.encoder.basis_row_embedding,
                self.decoder.basis_row_unembedding,
                config.hidden_dim,
            ),
            metadata=metadata_function_product(
                self.encoder.metadata_rvq,
                stage_count=config.metadata_rvq_stage_count,
                emit_exact_residual=config.metadata_rvq_emit_exact_residual,
            ),
            literal_sequences=literal_sequence_function_product(
                self.encoder.metadata_embedding,
                self.decoder.metadata_embedding,
                encoder_local_window=(
                    self.encoder.backbone.config.context_length
                ),
                decoder_local_window=(
                    self.decoder.backbone.config.context_length
                ),
            ),
        )
        self.config = config
        bind_model_execution_(self)

    def allocate_execution_workspace(
        self,
        *,
        encoder_row_capacity: int,
        decoder_row_capacity: int,
        device: torch.device | str,
    ) -> TaskBasisExecutionWorkspace:
        """Allocate the two fixed-envelope trunk carriers outside execution."""

        return TaskBasisExecutionWorkspace(
            encoder=self.encoder.backbone.allocate_execution_workspace(
                row_capacity=encoder_row_capacity,
                device=device,
            ),
            decoder=self.decoder.backbone.allocate_execution_workspace(
                row_capacity=decoder_row_capacity,
                device=device,
            ),
        )


__all__ = [
    "TaskBasisExecutionWorkspace",
    "TaskBasisSpectralTokenizer",
]
