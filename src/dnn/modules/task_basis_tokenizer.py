"""The one shared SiT for literal metadata and task-basis coefficients."""

import torch
from de_fault_transformer.model_execution import bind_model_execution_
from torch import nn

from .task_basis_decoder import TaskBasisDecoder
from .task_basis_encoder import TaskBasisEncoder
from .task_basis_tokenizer_config import TaskBasisSITConfig


class TaskBasisSpectralTokenizer(nn.Module):
    """Own one standard H-rank embedding/unembedding and one SiT trunk pair.

    Source selection remains outside the model. The model consumes only the
    declared geometry records and packed coefficient rows.
    """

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
        self._encoder_workspace_by_device = {}
        self._epsilon_ztc_encoder_workspace_by_device = {}
        self._decoder_workspace_by_device = {}
        self.config = config
        bind_model_execution_(self)


__all__ = [
    "TaskBasisSpectralTokenizer",
]
