"""One prepared operand product shared by every task basis."""

from collections.abc import Callable, Mapping, Sequence
from typing import NamedTuple

from .basis_rows import BasisRejectionPolicy
from .model_tensor_packets import BasisEncoderTensorPacket
from .task_metric_relation import TaskMetricFunctional


class PreparedTaskBasisAutoencoding(NamedTuple):
    source_reference: object
    target: object
    encoder: BasisEncoderTensorPacket
    policy: BasisRejectionPolicy


class TaskBasisSourceFunctionProduct(NamedTuple):
    name: str
    metric: TaskMetricFunctional
    sample: Callable[[Sequence[int]], object]
    prepare: Callable[
        [Sequence[int], BasisRejectionPolicy],
        PreparedTaskBasisAutoencoding,
    ]
    source_metrics: Callable[[], Mapping[str, float | int]]


__all__ = [
    "PreparedTaskBasisAutoencoding",
    "TaskBasisSourceFunctionProduct",
]
