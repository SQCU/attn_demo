"""Ground-truth-distribution-gated curriculum for completed spectral scales."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass


@dataclass(slots=True)
class ScaleSupportCurriculum:
    """Admit one finer scale after approaching the observed sparse law.

    Ground-truth rows ``G`` and executed rows ``S`` are compared symmetrically.
    Public route rows ``R`` and semantic metadata rows ``M`` are then charged
    as representation overhead:

        min(G, S) / (max(G, S) + R + M).

    For multi-LOD documents the numerator and denominator are summed over
    document/scale bins before division.  Consequently false-positive and
    false-negative support cannot cancel between images or scales.  Dense
    address capacity is intentionally absent: a larger unmaterialized zero
    universe cannot make an inaccurate sparse representation look better.
    """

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
        state: Mapping[str, object] | None = None,
    ) -> "ScaleSupportCurriculum":
        curriculum = cls(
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
        matched_rows = min(ground_truth_occupied_rows, selected_rows)
        support_envelope_rows = max(
            ground_truth_occupied_rows,
            selected_rows,
        )
        public_overhead_rows = route_tokens + semantic_metadata_tokens
        denominator = support_envelope_rows + public_overhead_rows
        realized = 1.0 if denominator == 0.0 else matched_rows / denominator
        admitted = self._record(realized)
        return {
            # Retained only as historical fixed-depth accounting. It is not an
            # input to admission and the sparse multi-LOD path does not pass it.
            "candidate_rows": candidate_rows,
            "ground_truth_occupied_rows": ground_truth_occupied_rows,
            "selected_rows": selected_rows,
            "matched_rows": matched_rows,
            "support_envelope_rows": support_envelope_rows,
            "route_tokens": route_tokens,
            "semantic_metadata_tokens": semantic_metadata_tokens,
            "public_overhead_rows": public_overhead_rows,
            "representation_to_ground_truth_ratio": (
                (selected_rows + public_overhead_rows)
                / max(ground_truth_occupied_rows, 1.0)
            ),
            "realized_fraction": realized,
            "admitted_next_scale": admitted,
            **self.state_dict(),
        }

    def _record(
        self,
        realized: float,
        *,
        observation_count: int = 1,
    ) -> bool:
        """Update the gate with a measured number of independent documents."""

        realized = min(max(float(realized), 0.0), 1.0)
        if observation_count <= 0:
            raise ValueError("curriculum observation count must be positive")
        effective_new_weight = 1.0 - (
            1.0 - self.ema_new_weight
        ) ** observation_count
        self.ema_realized_fraction = (
            realized
            if self.observations == 0
            else (
                (1.0 - effective_new_weight)
                * self.ema_realized_fraction
                + effective_new_weight * realized
            )
        )
        self.observations += observation_count
        admitted = False
        if (
            self.observations >= self.minimum_observations
            and self.ema_realized_fraction >= self.admission_fraction
        ):
            self.active_scale_count += 1
            self.admissions += 1
            self.observations = 0
            self.ema_realized_fraction = 0.0
            admitted = True
        return admitted

    def observe_sparse_multilod(
        self,
        *,
        document_scale_ground_truth_rows: Sequence[Sequence[int]],
        document_scale_executed_rows: Sequence[Sequence[int]],
        public_route_tokens_per_document: Sequence[int],
        semantic_metadata_tokens_per_document: Sequence[int],
        geometry_words_per_document: Sequence[int],
    ) -> dict[str, object]:
        """Observe one row-sparse batch without consulting dense capacity.

        Each document/scale pair is one distribution bin.  Summing the binwise
        intersection and union prevents over-execution in one bin from hiding
        under-execution in another. All compact public route and metadata
        transport must be included by the caller; no correction stream exists.
        """

        ground_truth_bins = tuple(
            int(row_count)
            for scales in document_scale_ground_truth_rows
            for row_count in scales[: self.active_scale_count]
        )
        executed_bins = tuple(
            int(row_count)
            for scales in document_scale_executed_rows
            for row_count in scales[: self.active_scale_count]
        )
        if len(ground_truth_bins) != len(executed_bins):
            raise ValueError(
                "ground-truth and executed sparse observations must have "
                "the same document/scale bins"
            )
        if not (
            len(document_scale_ground_truth_rows)
            == len(public_route_tokens_per_document)
            == len(semantic_metadata_tokens_per_document)
            == len(geometry_words_per_document)
        ):
            raise ValueError(
                "sparse representation accounting must have one route, "
                "metadata, and geometry count per document"
            )
        matched_rows = sum(
            min(ground_truth, executed)
            for ground_truth, executed in zip(
                ground_truth_bins,
                executed_bins,
                strict=True,
            )
        )
        support_envelope_rows = sum(
            max(ground_truth, executed)
            for ground_truth, executed in zip(
                ground_truth_bins,
                executed_bins,
                strict=True,
            )
        )
        ground_truth_rows = sum(ground_truth_bins)
        executed_rows = sum(executed_bins)
        public_route_rows = sum(public_route_tokens_per_document)
        semantic_metadata_rows = sum(semantic_metadata_tokens_per_document)
        geometry_words = sum(geometry_words_per_document)
        public_overhead_rows = (
            public_route_rows + semantic_metadata_rows + geometry_words
        )
        denominator = support_envelope_rows + public_overhead_rows
        realized = (
            1.0 if denominator == 0 else matched_rows / denominator
        )
        admitted = self._record(
            realized,
            observation_count=len(document_scale_ground_truth_rows),
        )
        return {
            "representation": "sparse_multilod_rows",
            "document_count": len(document_scale_ground_truth_rows),
            "ground_truth_rows": ground_truth_rows,
            "executed_rows": executed_rows,
            "matched_rows": matched_rows,
            "support_envelope_rows": support_envelope_rows,
            "public_route_rows": public_route_rows,
            "semantic_metadata_rows": semantic_metadata_rows,
            "geometry_words": geometry_words,
            "public_overhead_rows": public_overhead_rows,
            "representation_to_ground_truth_ratio": (
                (executed_rows + public_overhead_rows)
                / max(ground_truth_rows, 1)
            ),
            "realized_fraction": realized,
            "admitted_next_scale": admitted,
            **self.state_dict(),
        }

    def state_dict(self) -> dict[str, object]:
        return {
            "active_scale_count": self.active_scale_count,
            "ema_realized_fraction": self.ema_realized_fraction,
            "admission_fraction": self.admission_fraction,
            "observations": self.observations,
            "minimum_observations": self.minimum_observations,
            "admissions": self.admissions,
        }


__all__ = ["ScaleSupportCurriculum"]
