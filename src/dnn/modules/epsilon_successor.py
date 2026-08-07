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


class EpsilonSuccessorSequence(NamedTuple):
    """The one formal operand type shared by A, teacher, and B heads."""

    states: torch.Tensor
    document_offsets: torch.Tensor
    positions: torch.Tensor
    query_indices: torch.Tensor
    conditions: torch.Tensor


class EpsilonSuccessorSequencePrediction(NamedTuple):
    """The one formal result type shared by A, teacher, and B heads."""

    logits: torch.Tensor


@dataclass(frozen=True, slots=True)
class EpsilonSuccessorConfig:
    """Independent configurations for the online teacher and early student."""

    teacher: CausalAuxiliaryHeadConfig
    student: CausalAuxiliaryHeadConfig | None
    decoder: CausalAuxiliaryHeadConfig
    probe_only: bool


class AdaptedCausalAuxiliaryHead(nn.Module):
    """Keep a narrow causal head behind one learned residual-width adapter."""

    def __init__(
        self,
        config: CausalAuxiliaryHeadConfig,
        *,
        input_dim: int,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.input_projection = (
            nn.Identity()
            if input_dim == config.hidden_dim
            else nn.Linear(
                input_dim,
                config.hidden_dim,
                bias=False,
                device=device,
                dtype=dtype,
            )
        )
        self.head = CausalAuxiliaryHead(
            config,
            device=device,
            dtype=dtype,
        )

    @property
    def state_projection(self) -> nn.Linear:
        return self.head.state_projection

    @property
    def condition_projection(self) -> nn.Linear:
        return self.head.condition_projection

    def prepare_compiled_execution_(self) -> None:
        self.head.prepare_compiled_execution_()

    def contextualize(
        self,
        states: torch.Tensor,
        document_offsets: torch.Tensor,
        positions: torch.Tensor,
        query_indices: torch.Tensor,
    ) -> torch.Tensor:
        return self.head.contextualize(
            self.input_projection(states),
            document_offsets,
            positions,
            query_indices,
        )

    def classify(
        self,
        contextual_states: torch.Tensor,
        conditions: torch.Tensor,
    ) -> torch.Tensor:
        return self.head.classify(contextual_states, conditions)

    def forward(
        self,
        states: torch.Tensor,
        document_offsets: torch.Tensor,
        positions: torch.Tensor,
        query_indices: torch.Tensor,
        conditions: torch.Tensor,
    ) -> torch.Tensor:
        return self.classify(
            self.contextualize(
                states,
                document_offsets,
                positions,
                query_indices,
            ),
            conditions,
        )

    def forward_sequence(
        self,
        sequence: EpsilonSuccessorSequence,
    ) -> EpsilonSuccessorSequencePrediction:
        """Apply the identical packed-sequence contract at every ZTC site."""

        return EpsilonSuccessorSequencePrediction(logits=self(
            sequence.states,
            sequence.document_offsets,
            sequence.positions,
            sequence.query_indices,
            sequence.conditions,
        ))


class EpsilonSuccessorPredictor(nn.Module):
    """Apply identical conditional decoding to late and early sequence states."""

    def __init__(
        self,
        config: EpsilonSuccessorConfig,
        *,
        input_dim: int,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.teacher = AdaptedCausalAuxiliaryHead(
            config.teacher,
            input_dim=input_dim,
            device=device,
            dtype=dtype,
        )
        self.student = (
            None
            if config.student is None
            else AdaptedCausalAuxiliaryHead(
                config.student,
                input_dim=input_dim,
                device=device,
                dtype=dtype,
            )
        )
        self.decoder = AdaptedCausalAuxiliaryHead(
            config.decoder,
            input_dim=input_dim,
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
    "EpsilonSuccessorSequence",
    "EpsilonSuccessorSequencePrediction",
]
