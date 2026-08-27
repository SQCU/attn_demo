"""The one shared SiT for literal metadata and task-basis coefficients."""

import torch
from de_fault_transformer.model_execution import bind_model_execution_
from torch import nn

from .task_basis_decoder import TaskBasisDecoder
from .task_basis_encoder import TaskBasisEncoder
from .task_basis_tokenizer_config import TaskBasisSITConfig


class TaskBasisSpectralTokenizer(nn.Module):
    """Own one standard H-rank embedding/unembedding and one SiT trunk pair.

    CLEANUP NOTE (2026-08-26): the former ``basis`` constructor parameter
    and attribute are removed.  After the arbitrary-support-rank
    unification the model never computed with it — it was only a ferry that
    carried a source config (an audio or Haar class) into shared dispatch
    sites, which contradicted the rule that the shared model knows no
    source kind.  Source selection now lives entirely in
    ``TaskBasisSourceBinding`` resolved by configuration
    (``codec/task_basis_source_bindings.py``); the model consumes only the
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
        self._workspace_by_device = {}
        self.config = config
        bind_model_execution_(self)


__all__ = [
    "TaskBasisSpectralTokenizer",
]
