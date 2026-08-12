"""Reusable epsilon-conditioned successor prediction attachment."""

from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import nn
from torch.nn.attention.flex_attention import BlockMask
from de_fault_transformer.causal_auxiliary_head import (
    CausalAuxiliaryHead,
    CausalAuxiliaryHeadConfig,
)
from de_fault_transformer.human_sand_execution import HumanSandExecutionWorkspace


class EpsilonSuccessorPredictions(NamedTuple):
    """Encoder, optional early student, and decoder support predictions."""

    teacher_logits: torch.Tensor
    student_logits: torch.Tensor | None
    decoder_logits: torch.Tensor


class EpsilonSuccessorSequence(NamedTuple):
    """The one formal operand type shared by A, teacher, and B heads."""

    states: torch.Tensor
    positions: torch.Tensor
    query_indices: torch.Tensor
    conditions: torch.Tensor
    block_mask: BlockMask


class EpsilonSuccessorSequencePrediction(NamedTuple):
    """The one formal result type shared by A, teacher, and B heads."""

    logits: torch.Tensor


class CountedEpsilonSuccessorSequence(NamedTuple):
    """One fixed-capacity causal carrier with device-resident terminals."""

    states: torch.Tensor
    positions: torch.Tensor
    query_indices: torch.Tensor
    block_mask: BlockMask
    packed_terminal: torch.Tensor
    query_terminal: torch.Tensor


class IndependentEpsilonSuccessorPredictions(NamedTuple):
    """The retained heads evaluated on their own causal presentations."""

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


class AdaptedCausalAuxiliaryHead(nn.Module):
    """Keep a narrow causal head behind one learned residual-width adapter."""

    def __init__(
        self,
        config: CausalAuxiliaryHeadConfig,
        *,
        input_dim: int,
        human_sand_workspace: HumanSandExecutionWorkspace,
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
            human_sand_workspace=human_sand_workspace,
            device=device,
            dtype=dtype,
        )

    @property
    def state_projection(self) -> nn.Linear:
        return self.head.state_projection

    @property
    def condition_projection(self) -> nn.Linear:
        return self.head.condition_projection

    def contextualize(
        self,
        states: torch.Tensor,
        positions: torch.Tensor,
        query_indices: torch.Tensor,
        block_mask: BlockMask,
    ) -> torch.Tensor:
        return self.head.contextualize_masked(
            self.input_projection(states),
            positions,
            query_indices,
            block_mask,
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
        positions: torch.Tensor,
        query_indices: torch.Tensor,
        conditions: torch.Tensor,
        block_mask: BlockMask,
    ) -> torch.Tensor:
        return self.classify(
            self.contextualize(
                states,
                positions,
                query_indices,
                block_mask,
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
            sequence.positions,
            sequence.query_indices,
            sequence.conditions,
            sequence.block_mask,
        ))

    def forward_counted_sequence(
        self,
        sequence: CountedEpsilonSuccessorSequence,
        conditions: torch.Tensor,
    ) -> EpsilonSuccessorSequencePrediction:
        """Apply the public counted head without reading carrier suffixes."""

        if not isinstance(self.input_projection, nn.Identity):
            raise RuntimeError(
                "counted epsilon-successor heads require their configured "
                "width to equal the residual width"
            )
        contextual = self.head.contextualize_masked_counted(
            sequence.states,
            sequence.positions,
            sequence.query_indices,
            sequence.block_mask,
            sequence.packed_terminal,
            sequence.query_terminal,
        )
        state_logits = self.head.project_state_counted(
            contextual,
            sequence.query_terminal,
        )
        condition_logits = self.head.condition_projection(
            conditions.to(dtype=contextual.dtype)
        )
        return EpsilonSuccessorSequencePrediction(
            logits=state_logits[:, None, :] + condition_logits[None, :, :]
        )


class EpsilonSuccessorPredictor(nn.Module):
    """Apply identical conditional decoding to late and early sequence states."""

    def __init__(
        self,
        config: EpsilonSuccessorConfig,
        *,
        input_dim: int,
        human_sand_workspace: HumanSandExecutionWorkspace,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.teacher = AdaptedCausalAuxiliaryHead(
            config.teacher,
            input_dim=input_dim,
            human_sand_workspace=human_sand_workspace,
            device=device,
            dtype=dtype,
        )
        self.student = (
            None
            if config.student is None
            else AdaptedCausalAuxiliaryHead(
                config.student,
                input_dim=input_dim,
                human_sand_workspace=human_sand_workspace,
                device=device,
                dtype=dtype,
            )
        )
        self.decoder = AdaptedCausalAuxiliaryHead(
            config.decoder,
            input_dim=input_dim,
            human_sand_workspace=human_sand_workspace,
            device=device,
            dtype=dtype,
        )

    def forward(
        self,
        teacher_states: torch.Tensor,
        student_states: torch.Tensor,
        encoder_positions: torch.Tensor,
        encoder_query_indices: torch.Tensor,
        encoder_block_mask: BlockMask,
        decoder_states: torch.Tensor,
        decoder_positions: torch.Tensor,
        decoder_query_indices: torch.Tensor,
        decoder_block_mask: BlockMask,
        conditions: torch.Tensor,
    ) -> EpsilonSuccessorPredictions:
        teacher_logits = self.teacher(
            teacher_states,
            encoder_positions,
            encoder_query_indices,
            conditions,
            encoder_block_mask,
        )
        student_logits = (
            None
            if self.student is None
            else self.student(
                student_states,
                encoder_positions,
                encoder_query_indices,
                conditions,
                encoder_block_mask,
            )
        )
        decoder_logits = self.decoder(
            decoder_states,
            decoder_positions,
            decoder_query_indices,
            conditions,
            decoder_block_mask,
        )
        return EpsilonSuccessorPredictions(
            teacher_logits=teacher_logits,
            student_logits=student_logits,
            decoder_logits=decoder_logits,
        )

    def forward_independent_counted(
        self,
        teacher: CountedEpsilonSuccessorSequence,
        student: CountedEpsilonSuccessorSequence,
        decoder: CountedEpsilonSuccessorSequence,
        conditions: torch.Tensor,
    ) -> IndependentEpsilonSuccessorPredictions:
        """Use identical head ABIs on path-specific sparse presentations."""

        teacher_logits = self.teacher.forward_counted_sequence(
            teacher, conditions
        ).logits
        student_logits = (
            None
            if self.student is None
            else self.student.forward_counted_sequence(
                student, conditions
            ).logits
        )
        decoder_logits = self.decoder.forward_counted_sequence(
            decoder, conditions
        ).logits
        return IndependentEpsilonSuccessorPredictions(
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
    "CountedEpsilonSuccessorSequence",
    "IndependentEpsilonSuccessorPredictions",
]
