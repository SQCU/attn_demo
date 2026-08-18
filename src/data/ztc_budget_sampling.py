"""Higher-order device functions for dataset-owned coefficient budgets."""

from __future__ import annotations

from typing import NamedTuple

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int64, Uint64

from quack.compile_utils import make_fake_tensor as fake_tensor
from quack.cute_dsl_utils import mlir_namedtuple


@cute.jit
def _mix_u64(value: Uint64):
    value = value ^ (value >> Uint64(30))
    value = value * Uint64(0xBF58476D1CE4E5B9)
    value = value ^ (value >> Uint64(27))
    value = value * Uint64(0x94D049BB133111EB)
    return value ^ (value >> Uint64(31))


@mlir_namedtuple
class LogUniformTotalCountOperands(NamedTuple):
    """Device leaves captured by one log-uniform total-count law."""

    sample_ids: object
    count_bounds: object
    sampling_seed: object


class LogUniformTotalCount:
    """Map each stable sample identity to a total coefficient-row budget."""

    def fake_operands(
        self,
        _field_capacity,
        _source_capacity,
        document_capacity: int,
    ) -> LogUniformTotalCountOperands:
        return LogUniformTotalCountOperands(
            sample_ids=fake_tensor(Int64, (document_capacity,)),
            count_bounds=fake_tensor(Int64, (2,)),
            sampling_seed=fake_tensor(Int64, (1,)),
        )

    @cute.jit
    def __call__(
        self,
        document: Int64,
        _rng_counter: Uint64,
        _rng_seed: Uint64,
        operands: LogUniformTotalCountOperands,
    ):
        minimum = cutlass.max(Int64(operands.count_bounds[0]), Int64(1))
        maximum = cutlass.max(Int64(operands.count_bounds[1]), minimum)
        address = (
            Uint64(operands.sample_ids[document])
            ^ Uint64(operands.sampling_seed[0])
            ^ Uint64(0xC0AC29B7C97C50DD)
        )
        coordinate = Float32(
            (_mix_u64(address) >> Uint64(40)) & Uint64(0xFFFFFF)
        ) * Float32(1.0 / 16777216.0)
        log_count = cute.math.log2(Float32(minimum), fastmath=True) + (
            coordinate
            * (
                cute.math.log2(Float32(maximum), fastmath=True)
                - cute.math.log2(Float32(minimum), fastmath=True)
            )
        )
        total = Int64(cute.math.exp2(log_count, fastmath=True) + Float32(0.5))
        return total, Int64(0)


__all__ = ["LogUniformTotalCount", "LogUniformTotalCountOperands"]
