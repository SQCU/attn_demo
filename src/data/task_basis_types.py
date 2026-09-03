"""One prepared operand product shared by every task basis."""

from typing import NamedTuple, TypeAlias

import torch
from de_fault_transformer.integer_metadata_rvq import PackedIntegerDescriptorRows

from .basis_rows import PackedBasisLayout
from .audio_media import PackedAudioClips
from .document_lowering import (
    CompleteTaskBasisCoefficientStatistics,
    CompleteTaskBasisDocuments,
    CompleteTaskBasisDocumentLayout,
    SelectedTaskBasisDocumentLayout,
)
from .model_tensor_packets import (
    BasisEncoderTensorPacket,
    PackedBasisEncoderPackets,
)
from .dataset_service import DatasetDiscoveryConfig
from .coefficient_population_preconditioning import PackedCoefficientRowBoundary
from .frozen_epsilon_ztc_model_artifact import (
    FrozenEpsilonZTCModelArtifactReference,
)
from .sampled_fields import PackedSampledFields


_MAXIMUM_EXACT_BUDGET_CARDINALITY = 1 << 53


class UniformIntegerCoefficientRowBudgetDistribution(NamedTuple):
    """Inclusive uniform distribution for one scalar budget per document."""

    minimum: int
    maximum: int


def coefficient_row_budget_interval(
    configured_budget: int | UniformIntegerCoefficientRowBudgetDistribution,
) -> tuple[int, int, int]:
    """Return one nonnegative int64-safe budget interval and cardinality."""

    match configured_budget:
        case bool():
            raise TypeError("a Boolean is not a coefficient-row budget")
        case int() as fixed:
            minimum = fixed
            maximum = fixed
        case UniformIntegerCoefficientRowBudgetDistribution(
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


class UniformCompleteCoefficientRowPDFProducer(NamedTuple):
    """The value-free equal-weight producer."""


class FineToCoarseLogLinearCompleteCoefficientRowPDFProducer(NamedTuple):
    """The value-free document-stage log-linear producer."""


class SourceOwnedCompleteCoefficientRowPDFProducer(NamedTuple):
    """A source-owned external prior lowered to the shared packed PDF."""


class CurrentFullFrontierEpsilonZTCCompleteCoefficientRowPDFProducer(
    NamedTuple
):
    """Production deep/B of the current model over the complete frontier."""


class FrozenOnlineEpsilonZTCCompleteCoefficientRowPDFProducer(NamedTuple):
    """One immutable online estimator artifact and its replica discovery."""

    model_artifact: FrozenEpsilonZTCModelArtifactReference
    discovery: DatasetDiscoveryConfig


CompleteCoefficientRowPDFProducer: TypeAlias = (
    UniformCompleteCoefficientRowPDFProducer
    | FineToCoarseLogLinearCompleteCoefficientRowPDFProducer
    | SourceOwnedCompleteCoefficientRowPDFProducer
    | CurrentFullFrontierEpsilonZTCCompleteCoefficientRowPDFProducer
    | FrozenOnlineEpsilonZTCCompleteCoefficientRowPDFProducer
)

TaskBasisTerminalSourceForm: TypeAlias = PackedAudioClips | PackedSampledFields


class CoefficientRowSelectionPreparation(NamedTuple):
    """Configuration-bound PDF producer and scalar budget law."""

    complete_coefficient_pdf_producer: CompleteCoefficientRowPDFProducer
    coefficient_row_budget: (
        int | UniformIntegerCoefficientRowBudgetDistribution
    )


class TaskBasisSourceValueAuthority(NamedTuple):
    """Source-owned operands sufficient for arbitrary lazy coefficient reads."""

    source_case: object
    source: object
    source_plan: object


class AnalyzedTaskBasisSource(NamedTuple):
    """Selection-invariant value-free layout and population coordinates."""

    source_authority: TaskBasisSourceValueAuthority
    complete_layout: CompleteTaskBasisDocumentLayout
    coefficient_row_boundary: PackedCoefficientRowBoundary


class RealizedTaskBasisSource(NamedTuple):
    """One PDF+budget selection with its sole selected-value cache."""

    analyzed: AnalyzedTaskBasisSource
    complete: CompleteTaskBasisDocuments
    complete_coefficient_pdf: torch.Tensor
    selected_layout: SelectedTaskBasisDocumentLayout
    coefficient_row_budgets: torch.Tensor
    selected_values: torch.Tensor
    terminal_source_form: TaskBasisTerminalSourceForm | None


class TaskBasisValueMaterializationAuthority(NamedTuple):
    """Selected-row cache and lazy source route for bounded value requests.

    ``packed.encoder.rows`` retains only conditioning rows.  Every other
    complete-row request overlays those retained values and acquires only the
    absent positions through ``source_authorities`` and the packed route.
    """

    source_authorities: tuple[TaskBasisSourceValueAuthority, ...]
    packed: PackedBasisEncoderPackets


class PreparedTaskBasisTarget(NamedTuple):
    """Source-local target facts and optionally retained terminal source form."""

    geometry: PackedIntegerDescriptorRows
    scalar_capacity: int
    terminal_source_form: TaskBasisTerminalSourceForm | None


class PreparedTaskBasisAutoencoding(NamedTuple):
    """Transient singleton operands consumed by the sole packet packer."""

    source_authority: TaskBasisSourceValueAuthority
    encoder: BasisEncoderTensorPacket
    complete_statistics: CompleteTaskBasisCoefficientStatistics
    target: PreparedTaskBasisTarget


class PreparedTaskBasisSourceGroup(NamedTuple):
    """Source-local metric semantics without a retained singleton packet."""

    member_name: str
    source_authority: TaskBasisSourceValueAuthority
    complete_layout: PackedBasisLayout
    complete_statistics: CompleteTaskBasisCoefficientStatistics
    target: PreparedTaskBasisTarget
    document_begin: int
    document_limit: int


class PreparedTaskBasisMicrobatch(NamedTuple):
    """One packed ragged relation plus its external sampling receipt."""

    materialization: TaskBasisValueMaterializationAuthority
    member_names: tuple[str, ...]
    member_document_offsets: tuple[int, ...]


class PreparedTaskBasisEvaluationMicrobatch(NamedTuple):
    """Packed model input composed with terminal source-owned metric products."""

    microbatch: PreparedTaskBasisMicrobatch
    source_groups: tuple[PreparedTaskBasisSourceGroup, ...]


__all__ = [
    "AnalyzedTaskBasisSource",
    "PreparedTaskBasisAutoencoding",
    "PreparedTaskBasisEvaluationMicrobatch",
    "PreparedTaskBasisMicrobatch",
    "PreparedTaskBasisSourceGroup",
    "PreparedTaskBasisTarget",
    "RealizedTaskBasisSource",
    "TaskBasisSourceValueAuthority",
    "TaskBasisTerminalSourceForm",
    "TaskBasisValueMaterializationAuthority",
    "CoefficientRowSelectionPreparation",
    "CompleteCoefficientRowPDFProducer",
    "CurrentFullFrontierEpsilonZTCCompleteCoefficientRowPDFProducer",
    "FineToCoarseLogLinearCompleteCoefficientRowPDFProducer",
    "FrozenOnlineEpsilonZTCCompleteCoefficientRowPDFProducer",
    "SourceOwnedCompleteCoefficientRowPDFProducer",
    "UniformCompleteCoefficientRowPDFProducer",
    "UniformIntegerCoefficientRowBudgetDistribution",
    "coefficient_row_budget_interval",
]
