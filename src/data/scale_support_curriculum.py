"""Ground-truth-support-gated curriculum for completed spectral scales."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass


@dataclass(slots=True)
class ScaleSupportCurriculum:
    """Admit one finer scale after realizing enough available sparsity.

    For candidate rows ``D``, ground-truth occupied rows ``G``, selected rows
    ``S``, route-prefix rows ``R``, and semantic metadata rows ``M``, the
    realized fraction is

        (D - S - R - M) / (D - G).

    This compares execution reduction with the sparsity actually present in
    the input.  It neither calls the target a compressed representation nor
    rewards a policy for exceeding the corpus's ground-truth opportunity.
    """

    scale_count: int
    active_scale_count: int
    admission_fraction: float
    ema_new_weight: float
    minimum_observations: int
    ema_realized_fraction: float = 0.0
    observations: int = 0
    admissions: int = 0

    @classmethod
    def from_configuration(
        cls,
        configuration: Mapping[str, object],
        *,
        scale_count: int,
        state: Mapping[str, object] | None = None,
    ) -> "ScaleSupportCurriculum":
        curriculum = cls(
            scale_count=scale_count,
            active_scale_count=int(
                configuration["initial_completed_scale_count"]
            ),
            admission_fraction=float(
                configuration["admission_fraction"]
            ),
            ema_new_weight=float(configuration["ema_new_weight"]),
            minimum_observations=int(
                configuration["minimum_observations"]
            ),
        )
        if state is not None:
            curriculum.active_scale_count = int(
                state["active_scale_count"]
            )
            curriculum.ema_realized_fraction = float(
                state["ema_realized_fraction"]
            )
            curriculum.observations = int(state["observations"])
            curriculum.admissions = int(state["admissions"])
        return curriculum

    def observe(
        self,
        *,
        candidate_rows: float,
        ground_truth_occupied_rows: float,
        selected_rows: float,
        route_tokens: float,
        semantic_metadata_tokens: float,
    ) -> dict[str, object]:
        available = max(
            candidate_rows - ground_truth_occupied_rows,
            0.0,
        )
        if candidate_rows <= 0.0:
            return {
                "candidate_rows": candidate_rows,
                "ground_truth_occupied_rows": ground_truth_occupied_rows,
                "selected_rows": selected_rows,
                "route_tokens": route_tokens,
                "semantic_metadata_tokens": semantic_metadata_tokens,
                "available_sparse_rows": available,
                "realized_fraction": None,
                "admitted_next_scale": False,
                **self.state_dict(),
            }
        realized = (
            1.0
            if available == 0.0
            else (
                candidate_rows
                - selected_rows
                - route_tokens
                - semantic_metadata_tokens
            )
            / available
        )
        realized = min(max(realized, 0.0), 1.0)
        self.ema_realized_fraction = (
            realized
            if self.observations == 0
            else (
                (1.0 - self.ema_new_weight)
                * self.ema_realized_fraction
                + self.ema_new_weight * realized
            )
        )
        self.observations += 1
        admitted = False
        if (
            self.active_scale_count < self.scale_count
            and self.observations >= self.minimum_observations
            and self.ema_realized_fraction >= self.admission_fraction
        ):
            self.active_scale_count += 1
            self.admissions += 1
            self.observations = 0
            self.ema_realized_fraction = 0.0
            admitted = True
        return {
            "candidate_rows": candidate_rows,
            "ground_truth_occupied_rows": ground_truth_occupied_rows,
            "selected_rows": selected_rows,
            "route_tokens": route_tokens,
            "semantic_metadata_tokens": semantic_metadata_tokens,
            "available_sparse_rows": available,
            "realized_fraction": realized,
            "admitted_next_scale": admitted,
            **self.state_dict(),
        }

    def observe_sparse_multilod(
        self,
        *,
        document_scale_capacities: Sequence[Sequence[int]],
        document_scale_ground_truth_events: Sequence[Sequence[int]],
        document_scale_executed_events: Sequence[Sequence[int]],
        route_tokens_per_document: Sequence[int],
        semantic_metadata_tokens_per_document: Sequence[int],
    ) -> dict[str, object]:
        """Observe an event-sparse batch using geometry-only capacities.

        Dense capacity is reduced as Python integers from literal document
        geometry. Ground-truth and executed counts come from stored sparse
        events. No coefficient-sized value tensor, support mask, or validity
        mask is constructed to calculate curriculum admission.
        """

        candidate_rows = sum(
            sum(scales[: self.active_scale_count])
            for scales in document_scale_capacities
        )
        ground_truth_rows = sum(
            sum(scales[: self.active_scale_count])
            for scales in document_scale_ground_truth_events
        )
        executed_rows = sum(
            sum(scales[: self.active_scale_count])
            for scales in document_scale_executed_events
        )
        observation = self.observe(
            candidate_rows=float(candidate_rows),
            ground_truth_occupied_rows=float(ground_truth_rows),
            selected_rows=float(executed_rows),
            route_tokens=float(sum(route_tokens_per_document)),
            semantic_metadata_tokens=float(
                sum(semantic_metadata_tokens_per_document)
            ),
        )
        return {
            **observation,
            "representation": "sparse_multilod_events",
            "document_count": len(document_scale_capacities),
            "ground_truth_event_rows": ground_truth_rows,
            "executed_event_rows": executed_rows,
        }

    def state_dict(self) -> dict[str, object]:
        return {
            "active_scale_count": self.active_scale_count,
            "scale_count": self.scale_count,
            "ema_realized_fraction": self.ema_realized_fraction,
            "admission_fraction": self.admission_fraction,
            "observations": self.observations,
            "minimum_observations": self.minimum_observations,
            "admissions": self.admissions,
        }


__all__ = ["ScaleSupportCurriculum"]
