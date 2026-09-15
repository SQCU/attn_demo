"""One prepared operand product shared by every task basis."""

from __future__ import annotations

from typing import TYPE_CHECKING, Generic, NamedTuple, TypeAlias, TypeVar

import torch

if TYPE_CHECKING:
    from de_fault_transformer.integer_metadata_rvq import (
        PackedIntegerDescriptorRows,
    )

    from .basis_rows import PackedBasisLayout
    from .dataset_service import DatasetDiscoveryConfig
    from .document_lowering import TaskBasisLayoutSelection
    from .frozen_epsilon_ztc_model_artifact import (
        FrozenEpsilonZTCModelArtifactReference,
    )
    from .model_tensor_packets import (
        BasisEncoderTensorPacket,
        PackedBasisEncoderPackets,
    )
    from .sampled_fields import PackedSampledFields, RowRoute
    from .task_metric_relation import TaskBasisCoefficientMetricBaseline
    from .task_basis_source_case import TaskBasisSourceMember


_MAXIMUM_EXACT_BUDGET_CARDINALITY = 1 << 53


class UniformBudget(NamedTuple):
    """Inclusive uniform distribution for one scalar budget per document."""

    minimum: int
    maximum: int


Budget: TypeAlias = int | UniformBudget


def budget_interval(
    configured_budget: Budget,
) -> tuple[int, int, int]:
    """Return one nonnegative int64-safe budget interval and cardinality."""

    match configured_budget:
        case bool():
            raise TypeError("a Boolean is not a coefficient-row budget")
        case int() as fixed:
            minimum = fixed
            maximum = fixed
        case UniformBudget(
            minimum=minimum,
            maximum=maximum,
        ):
            pass
        case unsupported:
            raise TypeError(
                f"unsupported coefficient-row budget {unsupported!r}"
            )
    match type(minimum) is int and type(maximum) is int:
        case True:
            pass
        case False:
            raise TypeError(
                "coefficient-row budget bounds must be literal integers, "
                f"got [{minimum!r}, {maximum!r}]"
            )
    cardinality = maximum - minimum + 1
    match (
        0 <= minimum <= maximum <= torch.iinfo(torch.int64).max,
        cardinality <= _MAXIMUM_EXACT_BUDGET_CARDINALITY,
    ):
        case True, True:
            return minimum, maximum, cardinality
        case False, _:
            raise ValueError(
                "coefficient-row budgets must be nonnegative ordered int64 "
                f"values, got [{minimum}, {maximum}]"
            )
        case True, False:
            raise ValueError(
                "uniform coefficient-row budget support exceeds the exact "
                f"float64 integer cardinality limit: {cardinality}"
            )


class UniformPDF(NamedTuple):
    """Equal mass over the complete coefficient-row layout."""


class LogLinearPDF(NamedTuple):
    """Fine-to-coarse log-linear mass over refinement stages."""


class PriorPDF(NamedTuple):
    """An external prior lowered before shared selection."""


class CurrentEpsilonPDF(NamedTuple):
    """The current model's epsilon-ZTC field over present edges."""


class FrozenEpsilonPDF(NamedTuple):
    """One frozen epsilon-ZTC artifact and its replica discovery."""

    model_artifact: FrozenEpsilonZTCModelArtifactReference
    discovery: DatasetDiscoveryConfig


PDF: TypeAlias = (
    UniformPDF | LogLinearPDF | PriorPDF | CurrentEpsilonPDF | FrozenEpsilonPDF
)
PDFValue = TypeVar("PDFValue")
BudgetValue = TypeVar("BudgetValue")


class Selection(NamedTuple, Generic[PDFValue, BudgetValue]):
    """The sole product of a PDF and its scalar document budget."""

    pdf: PDFValue
    budget: BudgetValue

    def __eq__(self, other):
        if not isinstance(other, Selection):
            return NotImplemented
        return type(self.pdf) is type(other.pdf) and tuple.__eq__(self, other)

    def __ne__(self, other):
        equal = self.__eq__(other)
        return NotImplemented if equal is NotImplemented else not equal

    def __hash__(self):
        return hash((type(self.pdf), *self))


def same_pdf(left: PDF, right: PDF) -> bool:
    """Sum-case identity is part of equality, including empty unit products."""

    return type(left) is type(right) and left == right


class TaskBasisSource(NamedTuple):
    """One configured source, its opened relation, and sampled coefficient plan."""

    member: TaskBasisSourceMember
    source: object
    plan: object


class TaskBasisTarget(NamedTuple):
    """Source-side coefficient domain and facts for terminal evaluation."""

    coefficient_layout: PackedBasisLayout

    geometry: PackedIntegerDescriptorRows
    scalar_capacity: int
    coefficient_metric_baseline: TaskBasisCoefficientMetricBaseline
    terminal_source_form: PackedSampledFields | None


class TaskBasisSourceDocuments(NamedTuple):
    """Source acquisition rows, selected encoder packet, and metric target."""

    source: TaskBasisSource
    acquisition_rows: TaskBasisLayoutSelection
    encoder: BasisEncoderTensorPacket
    target: TaskBasisTarget


class TaskBasisSourceSpan(NamedTuple):
    """One source's exact document interval in a packed microbatch."""

    source: TaskBasisSourceDocuments
    document_begin: int
    document_limit: int
    row_route: RowRoute


class TaskBasisMicrobatch(NamedTuple):
    """One packed ragged coefficient relation and its source document spans.

    ``packed.encoder.rows`` retains only conditioning rows. Every other
    complete-row request overlays those retained values and acquires only the
    absent positions through the same source spans and packed route.
    """

    sources: tuple[TaskBasisSourceSpan, ...]
    packed: PackedBasisEncoderPackets


__all__ = [
    "Budget",
    "PDF",
    "TaskBasisMicrobatch",
    "TaskBasisSource",
    "TaskBasisSourceDocuments",
    "TaskBasisSourceSpan",
    "TaskBasisTarget",
    "CurrentEpsilonPDF",
    "FrozenEpsilonPDF",
    "LogLinearPDF",
    "Selection",
    "PriorPDF",
    "UniformPDF",
    "UniformBudget",
    "budget_interval",
    "same_pdf",
]
