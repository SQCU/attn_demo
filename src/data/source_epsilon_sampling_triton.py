"""Deterministic mixed anchor/continuous epsilon source schedule."""

import torch
import triton
import triton.language as tl


@triton.jit
def _mix_u64(value):
    value ^= value >> 30
    value *= tl.full(value.shape, 0xBF58476D1CE4E5B9, tl.uint64)
    value ^= value >> 27
    value *= tl.full(value.shape, 0x94D049BB133111EB, tl.uint64)
    value ^= value >> 31
    return value


@triton.jit
def _uniform_u24(value):
    return ((value >> 40) & 0xFFFFFF).to(tl.float32) * (
        1.0 / 16777216.0
    )


@triton.jit
def _fill_source_epsilon_kernel(
    sample_ids,
    anchors,
    relative_epsilon,
    log_relative_epsilon,
    sampling_seed,
    anchor_probability,
    minimum_log2,
    maximum_log2,
    DOCUMENTS: tl.constexpr,
    ANCHORS: tl.constexpr,
    ROW_PROGRAMS: tl.constexpr,
):
    document = tl.program_id(0)
    while document < DOCUMENTS:
        identity = tl.load(sample_ids + document).to(tl.uint64)
        base = identity ^ sampling_seed.to(tl.uint64)
        selector = _mix_u64(
            base ^ tl.full(base.shape, 0x243F6A8885A308D3, tl.uint64)
        )
        payload = _mix_u64(
            base ^ tl.full(base.shape, 0x13198A2E03707344, tl.uint64)
        )
        anchor_index = (payload % ANCHORS).to(tl.int64)
        anchor = tl.load(anchors + anchor_index)
        continuous_log2 = minimum_log2 + _uniform_u24(payload) * (
            maximum_log2 - minimum_log2
        )
        continuous = tl.exp2(continuous_log2)
        epsilon = tl.where(
            _uniform_u24(selector) < anchor_probability,
            anchor,
            continuous,
        )
        tl.store(relative_epsilon + document, epsilon)
        tl.store(log_relative_epsilon + document, tl.log(epsilon))
        document += ROW_PROGRAMS


def fill_source_epsilon_schedule(
    sample_ids: torch.Tensor,
    anchors: torch.Tensor,
    relative_epsilon: torch.Tensor,
    log_relative_epsilon: torch.Tensor,
    *,
    sampling_seed: int,
    anchor_probability: float,
    minimum_log2: float,
    maximum_log2: float,
) -> None:
    """Fill stable per-sample operands without host draws or allocations."""

    documents = sample_ids.shape[0]
    programs = max(1, min(128, documents))
    _fill_source_epsilon_kernel[(programs,)](
        sample_ids,
        anchors,
        relative_epsilon,
        log_relative_epsilon,
        sampling_seed,
        anchor_probability,
        minimum_log2,
        maximum_log2,
        DOCUMENTS=documents,
        ANCHORS=anchors.shape[0],
        ROW_PROGRAMS=programs,
    )


__all__ = ["fill_source_epsilon_schedule"]
