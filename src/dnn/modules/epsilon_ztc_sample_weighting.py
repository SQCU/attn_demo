"""Configured higher-order composition for epsilon-ZTC route sampling."""

from __future__ import annotations

import torch
from quack.sparse_tree_document_budget import (
    sample_sparse_tree_document_budgets_out,
)
from quack.sparse_tree_policy import (
    EPSILON_ZTC_SUPPLIED_BUDGET_WEIGHTING,
)
from quack.sparse_tree_sample_weighting import (
    ComposedSampleWeightingOperands,
    EpsilonZTCEdgeWeightingOperands,
    LogUniformCountBudget,
    LogUniformCountBudgetOperands,
    SuppliedCountBudgetOperands,
    SuppliedTotalCountBudget,
    SuppliedTotalCountBudgetOperands,
)

from .epsilon_ztc_field_types import ContinuousEpsilonZTCField


SUPPLIED_COUNT_BUDGET = "supplied_count_budget"
LOG_UNIFORM_COUNT_BUDGET = "log_uniform_count_budget"
ESTIMATOR_SELECTED_DOCUMENTS = "estimator_selected_documents"
ALL_DOCUMENTS = "all_documents"


class EpsilonZTCSampleWeighting:
    """One rate law and the common field-to-edge sampling law.

    The CuTe traversal receives ``tree_function`` plus the opaque product
    returned by ``tree_operands``.  The separately compiled document-budget
    publisher receives ``rate_function`` plus ``rate_operands``.  Neither
    hardware operation knows which concrete law or tensor vocabulary it was
    given.
    """

    def __init__(
        self,
        function_name: str,
        count_bounds: tuple[int, int] | None,
        budget_selection: str,
        *,
        device: torch.device | str,
    ) -> None:
        self.tree_function = EPSILON_ZTC_SUPPLIED_BUDGET_WEIGHTING
        self.function_name = function_name
        if budget_selection not in (
            ESTIMATOR_SELECTED_DOCUMENTS,
            ALL_DOCUMENTS,
        ):
            raise ValueError(
                "epsilon-ZTC budget_selection must be "
                "estimator_selected_documents or all_documents"
            )
        self.budget_selection = budget_selection
        if function_name == SUPPLIED_COUNT_BUDGET:
            if count_bounds is not None:
                raise ValueError(
                    "supplied_count_budget does not accept count bounds"
                )
            self.rate_function = SuppliedTotalCountBudget()
            self.count_bounds = None
        elif function_name == LOG_UNIFORM_COUNT_BUDGET:
            if count_bounds is None:
                raise ValueError(
                    "log_uniform_count_budget requires count bounds"
                )
            minimum, maximum = count_bounds
            if minimum < 1 or maximum < minimum:
                raise ValueError(
                    "log-uniform count bounds must be positive and ordered"
                )
            self.rate_function = LogUniformCountBudget()
            self.count_bounds = torch.tensor(
                (minimum, maximum), dtype=torch.int64, device=device
            )
        else:
            raise ValueError(
                f"unknown epsilon-ZTC sample weighting function: {function_name}"
            )

    def select_budget_documents(
        self,
        estimator_selections: torch.Tensor,
        all_document_selections: torch.Tensor,
    ) -> torch.Tensor:
        """Return the configured device selection operand for the rate law."""

        if self.budget_selection == ALL_DOCUMENTS:
            return all_document_selections
        return estimator_selections

    def rate_operands(
        self,
        *,
        estimator_selections: torch.Tensor,
        supplied_budgets: torch.Tensor,
        minimum_scale: torch.Tensor,
        root_capacities: torch.Tensor,
    ):
        """Bind only the device leaves captured by the configured rate law."""

        if self.function_name == SUPPLIED_COUNT_BUDGET:
            return SuppliedTotalCountBudgetOperands(
                estimator_selections=estimator_selections,
                total_counts=supplied_budgets,
                minimum_scale=minimum_scale.reshape(1),
                root_capacities=root_capacities,
            )
        return LogUniformCountBudgetOperands(
            estimator_selections=estimator_selections,
            count_bounds=self.count_bounds,
            minimum_scale=minimum_scale.reshape(1),
            root_capacities=root_capacities,
        )

    def publish_document_budgets(
        self,
        *,
        estimator_selections: torch.Tensor,
        supplied_budgets: torch.Tensor,
        minimum_scale: torch.Tensor,
        root_capacities: torch.Tensor,
        document_count: torch.Tensor,
        rng_state: torch.Tensor,
        output_budgets: torch.Tensor,
    ) -> None:
        """Evaluate the rate law once into persistent per-document state."""

        sample_sparse_tree_document_budgets_out(
            self.rate_function,
            self.rate_operands(
                estimator_selections=estimator_selections,
                supplied_budgets=supplied_budgets,
                minimum_scale=minimum_scale,
                root_capacities=root_capacities,
            ),
            document_count,
            rng_state,
            output_budgets,
        )

    def tree_operands(
        self,
        *,
        field: ContinuousEpsilonZTCField,
        source_to_sequence: torch.Tensor,
        estimator_selections: torch.Tensor,
        budget_selections: torch.Tensor,
        document_log_epsilon: torch.Tensor,
        w_own: torch.Tensor,
        w_sibling_deviation: torch.Tensor,
        w_concentration: torch.Tensor,
        minimum_threshold_scale: torch.Tensor,
        published_budgets: torch.Tensor,
        budget_minimum_scale: torch.Tensor,
    ) -> ComposedSampleWeightingOperands:
        """Capture the ε-field law and the already-published rate state."""

        return ComposedSampleWeightingOperands(
            edge=EpsilonZTCEdgeWeightingOperands(
                locations=field.log_critical_epsilon,
                precisions=field.precision,
                source_to_sequence=source_to_sequence,
                estimator_selections=estimator_selections,
                document_log_epsilon=document_log_epsilon,
                w_own=w_own,
                w_sibling=w_sibling_deviation,
                w_concentration=w_concentration,
                minimum_threshold_scale=minimum_threshold_scale.reshape(1),
            ),
            budget=SuppliedCountBudgetOperands(
                estimator_selections=budget_selections,
                budgets=published_budgets,
                minimum_scale=budget_minimum_scale.reshape(1),
            ),
        )


__all__ = [
    "ALL_DOCUMENTS",
    "ESTIMATOR_SELECTED_DOCUMENTS",
    "EpsilonZTCSampleWeighting",
    "LOG_UNIFORM_COUNT_BUDGET",
    "SUPPLIED_COUNT_BUDGET",
]
