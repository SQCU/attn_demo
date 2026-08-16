"""The endorsed epsilon-successor objective on counted sparse sequences."""

from typing import NamedTuple

import torch
import triton
import triton.language as tl

from src.dnn.modules.sparse_route_latent_join import sparse_route_latent_join


@triton.jit
def _counted_successor_forward_kernel(
    logits,
    critical,
    log_epsilons,
    terminal,
    nll_sum,
    correct_sum,
    ROWS: tl.constexpr,
    EPSILONS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    event = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = event // EPSILONS
    epsilon_id = event - row * EPSILONS
    live = (event < ROWS * EPSILONS) & (row < tl.load(terminal))
    epsilon = tl.load(log_epsilons + epsilon_id, mask=live, other=0.0)
    target = tl.zeros((BLOCK,), tl.int32)
    for child in tl.static_range(4):
        value = tl.load(
            critical + row * 4 + child, mask=live, other=-float("inf")
        )
        target += (value > epsilon).to(tl.int32) << child
    base = event * 16
    maximum = tl.full((BLOCK,), -float("inf"), tl.float32)
    argmax = tl.zeros((BLOCK,), tl.int32)
    for category in tl.static_range(16):
        value = tl.load(logits + base + category, mask=live, other=-float("inf")).to(
            tl.float32
        )
        better = value > maximum
        maximum = tl.where(better, value, maximum)
        argmax = tl.where(better, category, argmax)
    denominator = tl.zeros((BLOCK,), tl.float32)
    selected = tl.zeros((BLOCK,), tl.float32)
    for category in tl.static_range(16):
        value = tl.load(logits + base + category, mask=live, other=0.0).to(
            tl.float32
        )
        denominator += tl.where(live, tl.exp(value - maximum), 0.0)
        selected = tl.where(live & (target == category), value, selected)
    nll = tl.log(tl.maximum(denominator, 1.17549435e-38)) + maximum - selected
    tl.atomic_add(nll_sum, tl.sum(tl.where(live, nll, 0.0)))
    tl.atomic_add(
        correct_sum,
        tl.sum(tl.where(live & (argmax == target), 1, 0)),
    )


@triton.jit
def _counted_successor_backward_kernel(
    logits,
    critical,
    log_epsilons,
    terminal,
    output_gradient,
    gradient,
    ROWS: tl.constexpr,
    EPSILONS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    event = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = event // EPSILONS
    epsilon_id = event - row * EPSILONS
    live = (event < ROWS * EPSILONS) & (row < tl.load(terminal))
    epsilon = tl.load(log_epsilons + epsilon_id, mask=live, other=0.0)
    target = tl.zeros((BLOCK,), tl.int32)
    for child in tl.static_range(4):
        value = tl.load(
            critical + row * 4 + child, mask=live, other=-float("inf")
        )
        target += (value > epsilon).to(tl.int32) << child
    base = event * 16
    maximum = tl.full((BLOCK,), -float("inf"), tl.float32)
    for category in tl.static_range(16):
        value = tl.load(logits + base + category, mask=live, other=-float("inf")).to(
            tl.float32
        )
        maximum = tl.maximum(maximum, value)
    denominator = tl.zeros((BLOCK,), tl.float32)
    for category in tl.static_range(16):
        value = tl.load(logits + base + category, mask=live, other=0.0).to(
            tl.float32
        )
        denominator += tl.where(live, tl.exp(value - maximum), 0.0)
    scale = tl.load(output_gradient).to(tl.float32) / tl.maximum(
        tl.load(terminal).to(tl.float32) * EPSILONS,
        1.0,
    )
    for category in tl.static_range(16):
        value = tl.load(logits + base + category, mask=live, other=0.0).to(
            tl.float32
        )
        probability = tl.exp(value - maximum) / tl.maximum(
            denominator, 1.17549435e-38
        )
        result = tl.where(
            live,
            (probability - (target == category).to(tl.float32)) * scale,
            0.0,
        )
        tl.store(gradient + base + category, result, mask=event < ROWS * EPSILONS)


class _CountedEpsilonSuccessorNLL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, critical, log_epsilons, terminal):
        if logits.ndim != 3 or logits.shape[-1] != 16:
            raise ValueError("successor logits must have shape [rows, epsilon, 16]")
        rows, epsilon_count, _ = logits.shape
        nll_sum = torch.zeros((), dtype=torch.float32, device=logits.device)
        correct_sum = torch.zeros((), dtype=torch.int64, device=logits.device)
        _counted_successor_forward_kernel[(triton.cdiv(rows * epsilon_count, 128),)](
            logits,
            critical,
            log_epsilons,
            terminal,
            nll_sum,
            correct_sum,
            ROWS=rows,
            EPSILONS=epsilon_count,
            BLOCK=128,
        )
        count = terminal.to(torch.float32) * epsilon_count
        ctx.save_for_backward(logits, critical, log_epsilons, terminal)
        return nll_sum / count.clamp_min(1.0), correct_sum.to(torch.float32) / count.clamp_min(1.0)

    @staticmethod
    def backward(ctx, nll_gradient, _accuracy_gradient):
        logits, critical, log_epsilons, terminal = ctx.saved_tensors
        rows, epsilon_count, _ = logits.shape
        gradient = torch.empty_like(logits)
        _counted_successor_backward_kernel[(triton.cdiv(rows * epsilon_count, 128),)](
            logits,
            critical,
            log_epsilons,
            terminal,
            nll_gradient,
            gradient,
            ROWS=rows,
            EPSILONS=epsilon_count,
            BLOCK=128,
        )
        return gradient, None, None, None


class CountedEpsilonSuccessorLosses(NamedTuple):
    total: torch.Tensor
    teacher_nll: torch.Tensor
    student_nll: torch.Tensor
    decoder_nll: torch.Tensor
    information_gap: torch.Tensor
    teacher_accuracy: torch.Tensor
    decoder_accuracy: torch.Tensor


def counted_epsilon_successor_losses(
    predictions,
    auxiliary,
    log_relative_epsilons: torch.Tensor,
    *,
    teacher_weight: float,
    student_weight: float,
    decoder_weight: float,
    information_gap_weight: float,
    workspace,
) -> CountedEpsilonSuccessorLosses:
    """Apply the endorsed objective after address-aligning sparse row domains."""

    teacher_nll, teacher_accuracy = _CountedEpsilonSuccessorNLL.apply(
        predictions.teacher_logits,
        auxiliary.teacher_successor_target,
        log_relative_epsilons,
        auxiliary.teacher_successor_sequence.query_terminal,
    )
    if predictions.student_logits is None:
        student_nll = teacher_nll.new_zeros(())
    else:
        student_nll, _ = _CountedEpsilonSuccessorNLL.apply(
            predictions.student_logits,
            auxiliary.student_successor_target,
            log_relative_epsilons,
            auxiliary.student_successor_sequence.query_terminal,
        )
    decoder_nll, decoder_accuracy = _CountedEpsilonSuccessorNLL.apply(
        predictions.decoder_logits,
        auxiliary.decoder_successor_target,
        log_relative_epsilons,
        auxiliary.decoder_successor_sequence.query_terminal,
    )
    teacher_execution = auxiliary.teacher_successor_execution
    decoder_execution = auxiliary.decoder_successor_execution
    teacher_on_decoder = sparse_route_latent_join(
        query_documents=decoder_execution.document_ids,
        query_scales=decoder_execution.scale_ids,
        query_ordinals=decoder_execution.ordinals,
        logical_query_count=decoder_execution.logical_row_count,
        query_to_sequence=decoder_execution.source_to_sequence,
        query_index_base=decoder_execution.sequence_index_base,
        source_documents=teacher_execution.document_ids,
        source_scales=teacher_execution.scale_ids,
        source_ordinals=teacher_execution.ordinals,
        logical_source_count=teacher_execution.logical_row_count,
        source_to_sequence=teacher_execution.source_to_sequence,
        source_latents=predictions.teacher_logits.detach().flatten(1),
        source_index_base=teacher_execution.sequence_index_base,
        workspace=workspace.teacher_to_decoder_successor,
    ).view_as(predictions.decoder_logits)
    teacher_on_decoder_nll, _ = _CountedEpsilonSuccessorNLL.apply(
        teacher_on_decoder,
        auxiliary.decoder_successor_target,
        log_relative_epsilons,
        auxiliary.decoder_successor_sequence.query_terminal,
    )
    information_gap = decoder_nll - teacher_on_decoder_nll.detach()
    return CountedEpsilonSuccessorLosses(
        total=(
            teacher_weight * teacher_nll
            + student_weight * student_nll
            + decoder_weight * decoder_nll
            + information_gap_weight * information_gap
        ),
        teacher_nll=teacher_nll,
        student_nll=student_nll,
        decoder_nll=decoder_nll,
        information_gap=information_gap,
        teacher_accuracy=teacher_accuracy,
        decoder_accuracy=decoder_accuracy,
    )


__all__ = [
    "CountedEpsilonSuccessorLosses",
    "counted_epsilon_successor_losses",
]
