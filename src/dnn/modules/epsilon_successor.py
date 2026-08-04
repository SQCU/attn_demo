"""Reusable epsilon-conditioned successor prediction attachment."""

from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import nn
from de_fault_transformer.causal_auxiliary_head import (
    CausalAuxiliaryHead,
    CausalAuxiliaryHeadConfig,
)


class EpsilonSuccessorPredictionPair(NamedTuple):
    """Authoritative residual prediction and optional embedding student."""

    teacher_logits: torch.Tensor
    student_logits: torch.Tensor | None


@dataclass(frozen=True, slots=True)
class EpsilonSuccessorConfig:
    """Independent configurations for the online teacher and early student."""

    teacher: CausalAuxiliaryHeadConfig
    student: CausalAuxiliaryHeadConfig | None


class EpsilonSuccessorPredictor(nn.Module):
    """Apply identical conditional decoding to late and early sequence states."""

    def __init__(
        self,
        config: EpsilonSuccessorConfig,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.teacher = CausalAuxiliaryHead(
            config.teacher,
            device=device,
            dtype=dtype,
        )
        self.student = (
            None
            if config.student is None
            else CausalAuxiliaryHead(
                config.student,
                device=device,
                dtype=dtype,
            )
        )

    def prepare_compiled_execution_(self) -> None:
        self.teacher.prepare_compiled_execution_()
        if self.student is not None:
            self.student.prepare_compiled_execution_()

    def forward(
        self,
        teacher_states: torch.Tensor,
        student_states: torch.Tensor,
        document_offsets: torch.Tensor,
        positions: torch.Tensor,
        query_indices: torch.Tensor,
        conditions: torch.Tensor,
    ) -> EpsilonSuccessorPredictionPair:
        teacher_logits = self.teacher(
            teacher_states,
            document_offsets,
            positions,
            query_indices,
            conditions,
        )
        student_logits = (
            None
            if self.student is None
            else self.student(
                student_states,
                document_offsets,
                positions,
                query_indices,
                conditions,
            )
        )
        return EpsilonSuccessorPredictionPair(
            teacher_logits=teacher_logits,
            student_logits=student_logits,
        )


__all__ = [
    "EpsilonSuccessorConfig",
    "EpsilonSuccessorPredictionPair",
    "EpsilonSuccessorPredictor",
]
