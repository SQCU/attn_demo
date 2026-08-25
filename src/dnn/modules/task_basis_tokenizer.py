"""The one shared SiT for literal metadata and task-basis coefficients."""

from typing import NamedTuple

import torch
from de_fault_transformer.model_execution import bind_model_execution_
from torch import nn

from src.data.model_tensor_packets import BasisEncoderTensorPacket

from .task_basis_decoder import TaskBasisDecoder
from .task_basis_encoder import TaskBasisEncoder
from .packed_causal_transformer import PackedCausalTransformerWorkspace
from .task_basis_tokenizer_config import TaskBasisSITConfig


class TaskBasisAutoembedding(NamedTuple):
    values: torch.Tensor
    addresses: torch.Tensor
    valid_counts: torch.Tensor
    document_offsets: torch.Tensor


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
        self.config = config
        bind_model_execution_(self)

    def autoembed_basis_rows(
        self,
        packet: BasisEncoderTensorPacket,
    ) -> TaskBasisAutoembedding:
        """Exercise the exact production coefficient boundary in isolation."""

        values = self.autoembed_basis_row_values(packet.values)
        return TaskBasisAutoembedding(
            values=values,
            addresses=packet.addresses,
            valid_counts=packet.valid_counts,
            document_offsets=packet.content_document_offsets,
        )

    def autoembed_basis_row_values(self, values: torch.Tensor) -> torch.Tensor:
        """Apply the one production H-to-H embedding/unembedding relation."""

        return self.decoder.unembed_rows(
            self.encoder.basis_row_embedding(
                values.to(dtype=self.encoder.basis_row_embedding.weight.dtype)
            )
        )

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
    "TaskBasisAutoembedding",
    "TaskBasisExecutionWorkspace",
    "TaskBasisSpectralTokenizer",
]
