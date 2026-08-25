"""Field-logit rejection configuration, scoring, and stateless operands."""

from collections.abc import Mapping
from typing import NamedTuple

import torch
import triton
import triton.language as tl

# Stream constants continue the pi-hex-digit family of
# src/data/source_epsilon_sampling_triton.py (selector 0x243F6A8885A308D3,
# payload 0x13198A2E03707344).
REJECTION_TIEBREAK_STREAM = 0xA4093822299F31D0
REJECTION_W_OWN_STREAM = 0x082EFA98EC4E6C89
REJECTION_W_SIBLING_DEVIATION_STREAM = 0x452821E638D01377
REJECTION_W_CONCENTRATION_STREAM = 0xBE5466CF34E90C6C
REJECTION_BUDGET_STREAM = 0xC0AC29B7C97C50DD
REJECTION_TIEBREAK_SEED_STREAM = 0x3F84D5B5B5470917

REJECTION_NO_BUDGET = -1
LOG_UNIFORM_COUNT_BUDGET = "log_uniform_count_budget"
UNIFORM_INTEGER_COUNT_BUDGET = "uniform_integer_count_budget"

_UNIFORM24_SCALE = 1.0 / 16777216.0
_UNBOUNDED_BUDGET = 1 << 62


class RejectionFamilyConfiguration(NamedTuple):
    """One dataset-owned field-to-route sampling configuration.

    ``minimum_threshold_scale`` protects the coarse prefix from the field-logit
    threshold. ``budget_minimum_scale`` independently protects all earlier
    scales from budget sampling. A finite budget caps the total retained
    coefficient-block rows of each document after its mandatory prefix.
    """

    sampling_seed: int
    minimum_threshold_scale: int
    budget_minimum_scale: int
    w_own_bounds: tuple[float, float]
    w_sibling_deviation_bounds: tuple[float, float]
    w_concentration_bounds: tuple[float, float]
    budget_function: str
    budget_bounds: tuple[int, int] | None


class CompiledRejectionOperands(NamedTuple):
    """One future identity relation lowered once for every source consumer."""

    w_own: torch.Tensor
    w_sibling_deviation: torch.Tensor
    w_concentration: torch.Tensor
    budget: torch.Tensor
    tiebreak_seed: torch.Tensor


def _weight_bounds(value: object, name: str) -> tuple[float, float]:
    if isinstance(value, Mapping):
        low = float(value["minimum"])
        high = float(value["maximum"])
    else:
        low = high = float(value)
    if high < low:
        raise ValueError(f"rejection {name} maximum is below its minimum")
    return low, high


def parse_rejection_family(section: object) -> RejectionFamilyConfiguration:
    """Parse the selected dataset configuration's sole route authority."""

    values = section if isinstance(section, Mapping) else section._asdict()
    budget = values["budget"]
    if budget is None:
        budget_function = UNIFORM_INTEGER_COUNT_BUDGET
        budget_bounds = None
    elif isinstance(budget, Mapping):
        budget_function = str(
            budget.get("function", UNIFORM_INTEGER_COUNT_BUDGET)
        )
        if budget_function not in {
            LOG_UNIFORM_COUNT_BUDGET,
            UNIFORM_INTEGER_COUNT_BUDGET,
        }:
            raise ValueError(
                f"unknown rejection budget function {budget_function!r}"
            )
        low = int(budget["minimum"])
        high = int(budget["maximum"])
        if low < 0 or high < low:
            raise ValueError("rejection budget bounds must be non-negative and ordered")
        budget_bounds = (low, high)
    else:
        budget_function = UNIFORM_INTEGER_COUNT_BUDGET
        value = int(budget)
        if value < 0:
            raise ValueError("rejection budget must be non-negative")
        budget_bounds = (value, value)
    minimum_threshold_scale = int(values["minimum_threshold_scale"])
    budget_minimum_scale = int(values["budget_minimum_scale"])
    if minimum_threshold_scale < 1:
        raise ValueError("minimum_threshold_scale must preserve scale zero")
    if budget_minimum_scale < 1:
        raise ValueError("budget_minimum_scale must preserve scale zero")
    return RejectionFamilyConfiguration(
        sampling_seed=int(values["sampling_seed"]),
        minimum_threshold_scale=minimum_threshold_scale,
        budget_minimum_scale=budget_minimum_scale,
        w_own_bounds=_weight_bounds(values["w_own"], "w_own"),
        w_sibling_deviation_bounds=_weight_bounds(
            values["w_sibling_deviation"], "w_sibling_deviation"
        ),
        w_concentration_bounds=_weight_bounds(
            values["w_concentration"], "w_concentration"
        ),
        budget_function=budget_function,
        budget_bounds=budget_bounds,
    )


@triton.jit
def rejection_score(logit, mean, dispersion, w_own, w_sibling, w_concentration):
    """The one scalar field-logit transformation imported by A and B."""

    return (
        w_own * logit
        + w_sibling * (logit - mean)
        + w_concentration * dispersion
    )


@triton.jit
def rejection_mask_from_logits(
    logit_0,
    logit_1,
    logit_2,
    logit_3,
    valid_mask,
    w_own,
    w_sibling,
    w_concentration,
    force_all,
):
    """Transform four field logits into one successor mask."""

    count = (
        ((valid_mask & 1) != 0).to(tl.float32)
        + ((valid_mask & 2) != 0).to(tl.float32)
        + ((valid_mask & 4) != 0).to(tl.float32)
        + ((valid_mask & 8) != 0).to(tl.float32)
    )
    denominator = tl.maximum(count, 1.0)
    mean = (
        tl.where((valid_mask & 1) != 0, logit_0, 0.0)
        + tl.where((valid_mask & 2) != 0, logit_1, 0.0)
        + tl.where((valid_mask & 4) != 0, logit_2, 0.0)
        + tl.where((valid_mask & 8) != 0, logit_3, 0.0)
    ) / denominator
    dispersion = (
        tl.where((valid_mask & 1) != 0, tl.abs(logit_0 - mean), 0.0)
        + tl.where((valid_mask & 2) != 0, tl.abs(logit_1 - mean), 0.0)
        + tl.where((valid_mask & 4) != 0, tl.abs(logit_2 - mean), 0.0)
        + tl.where((valid_mask & 8) != 0, tl.abs(logit_3 - mean), 0.0)
    ) / denominator
    selected = tl.zeros(valid_mask.shape, tl.int32)
    selected |= (
        rejection_score(
            logit_0, mean, dispersion, w_own, w_sibling, w_concentration
        )
        >= 0.0
    ).to(tl.int32)
    selected |= (
        rejection_score(
            logit_1, mean, dispersion, w_own, w_sibling, w_concentration
        )
        >= 0.0
    ).to(tl.int32) << 1
    selected |= (
        rejection_score(
            logit_2, mean, dispersion, w_own, w_sibling, w_concentration
        )
        >= 0.0
    ).to(tl.int32) << 2
    selected |= (
        rejection_score(
            logit_3, mean, dispersion, w_own, w_sibling, w_concentration
        )
        >= 0.0
    ).to(tl.int32) << 3
    return tl.where(force_all, valid_mask, selected & valid_mask)


@triton.jit
def rejection_valid_child_mask(
    scale,
    ordinal,
    document,
    field_geometry,
    scale_count,
):
    """Return the four geometrically valid children of one counted row."""

    geometry = field_geometry + document * 5
    height = tl.load(geometry)
    width = tl.load(geometry + 1)
    level = tl.load(geometry + 2)
    cells_per_brick = tl.load(geometry + 3)
    admitted = tl.load(geometry + 4)
    child_scale = scale + 1
    exponent = tl.where(child_scale <= 1, level, level - child_scale + 1)
    span = 1 << tl.maximum(exponent, 0)
    cells = ((height + span - 1) // span) * ((width + span - 1) // span)
    child_capacity = tl.where(
        child_scale < admitted,
        (cells + cells_per_brick - 1) // cells_per_brick,
        0,
    )
    valid = tl.zeros(scale.shape, tl.int32)
    for slot in range(4):
        child_ordinal = tl.where(scale == 0, ordinal, ordinal * 4 + slot)
        slot_valid = (child_ordinal < child_capacity) & (
            (scale != 0) | (slot == 0)
        )
        valid |= slot_valid.to(tl.int32) << slot
    return tl.where(child_scale < scale_count, valid, 0)


def _signed64(value: int) -> int:
    """Reinterpret an unsigned 64-bit constant as torch int64 bits."""

    value &= (1 << 64) - 1
    return value - (1 << 64) if value >= (1 << 63) else value


def _logical_shift_right(value: torch.Tensor, bits: int) -> torch.Tensor:
    """Unsigned right shift on int64 bit patterns (mask the sign fill)."""

    return (value >> bits) & ((1 << (64 - bits)) - 1)


def mix_u64(value: torch.Tensor) -> torch.Tensor:
    """Bit-exact int64 torch mirror of the Triton/CPU ``_mix_u64``.

    torch int64 multiplication wraps modulo 2**64 with two's-complement
    bit patterns, so the split-mix finalizer reproduces the uint64
    kernel exactly once the xor-shifts mask off the arithmetic sign
    fill.
    """

    value = value ^ _logical_shift_right(value, 30)
    value = value * _signed64(0xBF58476D1CE4E5B9)
    value = value ^ _logical_shift_right(value, 27)
    value = value * _signed64(0x94D049BB133111EB)
    value = value ^ _logical_shift_right(value, 31)
    return value


def uniform_u24(value: torch.Tensor) -> torch.Tensor:
    """Top-24-bit uniform in [0, 1), mirroring the sampler's ``_uniform_u24``."""

    return ((value >> 40) & 0xFFFFFF).to(torch.float32) * _UNIFORM24_SCALE


def draw_rejection_operands(
    sample_ids: torch.Tensor,
    *,
    sampling_seed: int,
    w_own_bounds: tuple[float, float],
    w_sibling_deviation_bounds: tuple[float, float],
    w_concentration_bounds: tuple[float, float],
    budget_bounds: tuple[int, int] | None,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]:
    """Draw one rejection-family operand tuple per document, statelessly.

    Mirrors the epsilon sampler's stateless hash convention exactly:
    ``base = identity ^ seed``, one split-mix per named stream constant,
    top-24-bit uniform.  A fixed configured value arrives as equal
    bounds and fills a constant without perturbing determinism (the
    stream positions of the other draws never depend on it).  Returns
    ``(w_own, w_sibling_deviation, w_concentration, budget,
    tiebreak_seed)`` with float32 weights, an int64 budget using the
    ``REJECTION_NO_BUDGET`` sentinel, and the int64 per-document
    tiebreak seed consumed by ``plan_sampled_epsilon_publication``.
    """

    base = sample_ids ^ _signed64(sampling_seed)

    def uniform(stream: int) -> torch.Tensor:
        return uniform_u24(mix_u64(base ^ _signed64(stream)))

    def weight(bounds: tuple[float, float], stream: int) -> torch.Tensor:
        low, high = float(bounds[0]), float(bounds[1])
        if low == high:
            return torch.full_like(
                sample_ids, low, dtype=torch.float32
            )
        return uniform(stream).mul_(high - low).add_(low)

    if budget_bounds is None:
        budget = torch.full_like(sample_ids, REJECTION_NO_BUDGET)
    else:
        low, high = int(budget_bounds[0]), int(budget_bounds[1])
        if low == high:
            budget = torch.full_like(sample_ids, low)
        else:
            span = high - low + 1
            budget = (
                (uniform(REJECTION_BUDGET_STREAM) * span)
                .to(torch.int64)
                .clamp_(max=span - 1)
                .add_(low)
            )
    return (
        weight(w_own_bounds, REJECTION_W_OWN_STREAM),
        weight(
            w_sibling_deviation_bounds,
            REJECTION_W_SIBLING_DEVIATION_STREAM,
        ),
        weight(
            w_concentration_bounds,
            REJECTION_W_CONCENTRATION_STREAM,
        ),
        budget,
        mix_u64(base ^ _signed64(REJECTION_TIEBREAK_SEED_STREAM)),
    )


def compile_rejection_operands(
    sample_ids: torch.Tensor,
    configuration: RejectionFamilyConfiguration,
) -> CompiledRejectionOperands:
    """Compile the configured rate/weight law over one future PDF.

    This is a construction-time compiler.  Its returned columns are the sole
    operands consumed by source planning and later coefficient publication;
    execution never redraws or substitutes a maximum budget.
    """

    budget_bounds = configuration.budget_bounds
    if budget_bounds is None:
        raise ValueError("sparse video publication requires a finite budget")
    w_own, w_sibling, w_concentration, budget, tiebreak = (
        draw_rejection_operands(
            sample_ids,
            sampling_seed=configuration.sampling_seed,
            w_own_bounds=configuration.w_own_bounds,
            w_sibling_deviation_bounds=(
                configuration.w_sibling_deviation_bounds
            ),
            w_concentration_bounds=configuration.w_concentration_bounds,
            budget_bounds=(
                None
                if configuration.budget_function
                == LOG_UNIFORM_COUNT_BUDGET
                else budget_bounds
            ),
        )
    )
    if configuration.budget_function == LOG_UNIFORM_COUNT_BUDGET:
        minimum = max(int(budget_bounds[0]), 1)
        maximum = max(int(budget_bounds[1]), minimum)
        base = sample_ids ^ _signed64(configuration.sampling_seed)
        coordinate = uniform_u24(
            mix_u64(base ^ _signed64(REJECTION_BUDGET_STREAM))
        )
        log_minimum = torch.log2(
            torch.tensor(float(minimum), dtype=torch.float32)
        )
        log_maximum = torch.log2(
            torch.tensor(float(maximum), dtype=torch.float32)
        )
        budget = torch.exp2(
            log_minimum + coordinate * (log_maximum - log_minimum)
        ).add_(0.5).to(torch.int64)
    columns = (w_own, w_sibling, w_concentration, budget, tiebreak)
    if sample_ids.device.type == "cpu":
        columns = tuple(column.pin_memory() for column in columns)
    return CompiledRejectionOperands(*columns)



__all__ = [
    "REJECTION_BUDGET_STREAM",
    "REJECTION_NO_BUDGET",
    "REJECTION_TIEBREAK_SEED_STREAM",
    "REJECTION_TIEBREAK_STREAM",
    "REJECTION_W_CONCENTRATION_STREAM",
    "REJECTION_W_OWN_STREAM",
    "REJECTION_W_SIBLING_DEVIATION_STREAM",
    "CompiledRejectionOperands",
    "RejectionFamilyConfiguration",
    "LOG_UNIFORM_COUNT_BUDGET",
    "UNIFORM_INTEGER_COUNT_BUDGET",
    "draw_rejection_operands",
    "compile_rejection_operands",
    "mix_u64",
    "parse_rejection_family",
    "rejection_mask_from_logits",
    "rejection_score",
    "rejection_valid_child_mask",
    "uniform_u24",
]
