"""Reusable epsilon-conditioned successor prediction attachment."""

from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import nn
from de_fault_transformer.causal_auxiliary_head import (
    CausalAuxiliaryHead,
    CausalAuxiliaryHeadConfig,
)


class EpsilonSuccessorPredictions(NamedTuple):
    """Encoder, optional early student, and decoder support predictions."""

    teacher_logits: torch.Tensor
    student_logits: torch.Tensor | None
    decoder_logits: torch.Tensor


@dataclass(frozen=True, slots=True)
class EpsilonSuccessorConfig:
    """Independent configurations for the online teacher and early student."""

    teacher: CausalAuxiliaryHeadConfig
    student: CausalAuxiliaryHeadConfig | None
    decoder: CausalAuxiliaryHeadConfig
    probe_only: bool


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
        self.decoder = CausalAuxiliaryHead(
            config.decoder,
            device=device,
            dtype=dtype,
        )

    def prepare_compiled_execution_(self) -> None:
        self.teacher.prepare_compiled_execution_()
        if self.student is not None:
            self.student.prepare_compiled_execution_()
        self.decoder.prepare_compiled_execution_()

    def forward(
        self,
        teacher_states: torch.Tensor,
        student_states: torch.Tensor,
        encoder_document_offsets: torch.Tensor,
        encoder_positions: torch.Tensor,
        encoder_query_indices: torch.Tensor,
        decoder_states: torch.Tensor,
        decoder_document_offsets: torch.Tensor,
        decoder_positions: torch.Tensor,
        decoder_query_indices: torch.Tensor,
        conditions: torch.Tensor,
    ) -> EpsilonSuccessorPredictions:
        teacher_logits = self.teacher(
            teacher_states,
            encoder_document_offsets,
            encoder_positions,
            encoder_query_indices,
            conditions,
        )
        student_logits = (
            None
            if self.student is None
            else self.student(
                student_states,
                encoder_document_offsets,
                encoder_positions,
                encoder_query_indices,
                conditions,
            )
        )
        decoder_logits = self.decoder(
            decoder_states,
            decoder_document_offsets,
            decoder_positions,
            decoder_query_indices,
            conditions,
        )
        return EpsilonSuccessorPredictions(
            teacher_logits=teacher_logits,
            student_logits=student_logits,
            decoder_logits=decoder_logits,
        )


__all__ = [
    "EpsilonSuccessorConfig",
    "EpsilonSuccessorPredictions",
    "EpsilonSuccessorPredictor",
]
