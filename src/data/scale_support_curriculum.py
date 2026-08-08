"""Ground-truth-sparsity-gated curriculum for completed spectral scales."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import logging


LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class ScaleSupportCurriculum:
    """Admit detail only after A and B reproduce the corpus zero fraction.

    For scale capacity ``C`` and occupied rows ``K``, sparsity is ``1-K/C``.
    A sampled scale qualifies only when its expected sparsity and B's expected
    sparsity are each at least ``admission_fraction`` times the corresponding
    ground-truth sparsity. Comparisons remain scale-local so a sparse band
    cannot conceal a dense prediction in another band.
    """

    active_scale_count: int
    admission_fraction: float
    ema_new_weight: float
    minimum_observations: int
    ema_min_sparsity_ratio: float = 0.0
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
            admission_fraction=float(configuration["admission_fraction"]),
            ema_new_weight=float(configuration["ema_new_weight"]),
            minimum_observations=int(configuration["minimum_observations"]),
        )
        if state is not None:
            curriculum.active_scale_count = int(state["active_scale_count"])
            curriculum.ema_min_sparsity_ratio = float(
                state["ema_min_sparsity_ratio"]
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
        """Fixed-depth form of the same capacity-relative sparsity gate."""

        capacity = max(candidate_rows, 1.0)
        ground_truth_sparsity = 1.0 - ground_truth_occupied_rows / capacity
        sampled_sparsity = 1.0 - selected_rows / capacity
        sparsity_ratio = (
            1.0
            if ground_truth_sparsity <= 0.0
            else sampled_sparsity / ground_truth_sparsity
        )
        public_overhead_rows = route_tokens + semantic_metadata_tokens
        admitted = self._record(sparsity_ratio)
        return {
            "candidate_rows": candidate_rows,
            "ground_truth_occupied_rows": ground_truth_occupied_rows,
            "selected_rows": selected_rows,
            "ground_truth_sparsity": ground_truth_sparsity,
            "sampled_sparsity": sampled_sparsity,
            "minimum_sparsity_ratio": sparsity_ratio,
            "route_tokens": route_tokens,
            "semantic_metadata_tokens": semantic_metadata_tokens,
            "public_overhead_rows": public_overhead_rows,
            "representation_to_ground_truth_ratio": (
                (selected_rows + public_overhead_rows)
                / max(ground_truth_occupied_rows, 1.0)
            ),
            "admitted_next_scale": admitted,
            **self.state_dict(),
        }

    def _record(
        self,
        minimum_sparsity_ratio: float,
        *,
        observation_count: int = 1,
    ) -> bool:
        """Update the gate with a measured number of independent documents."""

        ratio = min(max(float(minimum_sparsity_ratio), 0.0), 1.0)
        if observation_count <= 0:
            raise ValueError("curriculum observation count must be positive")
        effective_new_weight = 1.0 - (
            1.0 - self.ema_new_weight
        ) ** observation_count
        self.ema_min_sparsity_ratio = (
            ratio
            if self.observations == 0
            else (
                (1.0 - effective_new_weight)
                * self.ema_min_sparsity_ratio
                + effective_new_weight * ratio
            )
        )
        self.observations += observation_count
        admitted = False
        if (
            self.observations >= self.minimum_observations
            and ratio >= self.admission_fraction
            and self.ema_min_sparsity_ratio >= self.admission_fraction
        ):
            self.active_scale_count += 1
            self.admissions += 1
            self.observations = 0
            self.ema_min_sparsity_ratio = 0.0
            admitted = True
        return admitted

    def observe_sparse_multilod(
        self,
        *,
        document_scale_ground_truth_rows: Sequence[Sequence[int]],
        document_scale_capacities: Sequence[Sequence[int]],
        document_scale_a_sampled_rows: Sequence[Sequence[int]],
        document_scale_b_sampled_rows: Sequence[Sequence[int]],
        public_route_tokens_per_document: Sequence[int],
        semantic_metadata_tokens_per_document: Sequence[int],
        geometry_words_per_document: Sequence[int],
        route_capacity_overflow_rows: int,
    ) -> dict[str, object]:
        """Measure expected zero fractions without materializing capacity."""

        document_count = len(document_scale_ground_truth_rows)
        if not (
            document_count
            == len(document_scale_capacities)
            == len(document_scale_a_sampled_rows)
            == len(document_scale_b_sampled_rows)
            == len(public_route_tokens_per_document)
            == len(semantic_metadata_tokens_per_document)
            == len(geometry_words_per_document)
        ):
            raise ValueError(
                "sparse curriculum observations require one value per document"
            )
        ground_truth_sparsity_by_scale = []
        a_sampled_sparsity_by_scale = []
        b_sampled_sparsity_by_scale = []
        a_sparsity_ratio_by_scale = []
        b_sparsity_ratio_by_scale = []
        deficient_scales = []
        for scale in range(self.active_scale_count):
            capacity = sum(
                int(scales[scale])
                for scales in document_scale_capacities
                if scale < len(scales)
            )
            if capacity == 0:
                continue
            ground_truth_rows = sum(
                int(scales[scale])
                for scales in document_scale_ground_truth_rows
                if scale < len(scales)
            )
            a_rows = sum(
                int(scales[scale])
                for scales in document_scale_a_sampled_rows
                if scale < len(scales)
            )
            b_rows = sum(
                int(scales[scale])
                for scales in document_scale_b_sampled_rows
                if scale < len(scales)
            )
            ground_truth_zero_rows = capacity - ground_truth_rows
            a_zero_rows = capacity - a_rows
            b_zero_rows = capacity - b_rows
            ground_truth_sparsity = ground_truth_zero_rows / capacity
            a_sparsity = a_zero_rows / capacity
            b_sparsity = b_zero_rows / capacity
            required_zero_rows = (
                self.admission_fraction * ground_truth_zero_rows
            )
            required = required_zero_rows / capacity
            a_ratio = (
                1.0
                if ground_truth_zero_rows <= 0
                else a_zero_rows / ground_truth_zero_rows
            )
            b_ratio = (
                1.0
                if ground_truth_zero_rows <= 0
                else b_zero_rows / ground_truth_zero_rows
            )
            ground_truth_sparsity_by_scale.append(ground_truth_sparsity)
            a_sampled_sparsity_by_scale.append(a_sparsity)
            b_sampled_sparsity_by_scale.append(b_sparsity)
            a_sparsity_ratio_by_scale.append(a_ratio)
            b_sparsity_ratio_by_scale.append(b_ratio)
            if (
                a_zero_rows < required_zero_rows
                or b_zero_rows < required_zero_rows
            ):
                deficient_scales.append(scale)
                LOGGER.warning(
                    "sparse curriculum scale %d is below half-GT sparsity: "
                    "ground_truth=%.6f required=%.6f A=%.6f B=%.6f",
                    scale,
                    ground_truth_sparsity,
                    required,
                    a_sparsity,
                    b_sparsity,
                )
        all_ratios = (*a_sparsity_ratio_by_scale, *b_sparsity_ratio_by_scale)
        minimum_sparsity_ratio = min(all_ratios, default=1.0)
        if route_capacity_overflow_rows > 0:
            LOGGER.warning(
                "sparse curriculum observed %d public-route rows beyond its "
                "ground-truth sparse execution capacity; scale admission is "
                "blocked",
                route_capacity_overflow_rows,
            )
            minimum_sparsity_ratio = 0.0
        admitted = self._record(
            minimum_sparsity_ratio,
            observation_count=document_count,
        )
        ground_truth_rows = sum(
            int(row)
            for scales in document_scale_ground_truth_rows
            for row in scales[: self.active_scale_count]
        )
        a_sampled_rows = sum(
            int(row)
            for scales in document_scale_a_sampled_rows
            for row in scales[: self.active_scale_count]
        )
        b_sampled_rows = sum(
            int(row)
            for scales in document_scale_b_sampled_rows
            for row in scales[: self.active_scale_count]
        )
        public_route_rows = sum(public_route_tokens_per_document)
        semantic_metadata_rows = sum(semantic_metadata_tokens_per_document)
        geometry_words = sum(geometry_words_per_document)
        public_overhead_rows = (
            public_route_rows + semantic_metadata_rows + geometry_words
        )
        return {
            "representation": "sparse_multilod_rows",
            "document_count": document_count,
            "ground_truth_rows": ground_truth_rows,
            "a_sampled_rows": a_sampled_rows,
            "b_sampled_rows": b_sampled_rows,
            "ground_truth_sparsity_by_scale": ground_truth_sparsity_by_scale,
            "a_sampled_sparsity_by_scale": a_sampled_sparsity_by_scale,
            "b_sampled_sparsity_by_scale": b_sampled_sparsity_by_scale,
            "a_sparsity_ratio_by_scale": a_sparsity_ratio_by_scale,
            "b_sparsity_ratio_by_scale": b_sparsity_ratio_by_scale,
            "minimum_sparsity_ratio": minimum_sparsity_ratio,
            "deficient_scales": deficient_scales,
            "route_capacity_overflow_rows": route_capacity_overflow_rows,
            "public_route_rows": public_route_rows,
            "semantic_metadata_rows": semantic_metadata_rows,
            "geometry_words": geometry_words,
            "public_overhead_rows": public_overhead_rows,
            "representation_to_ground_truth_ratio": (
                (b_sampled_rows + public_overhead_rows)
                / max(ground_truth_rows, 1)
            ),
            "admitted_next_scale": admitted,
            **self.state_dict(),
        }

    def state_dict(self) -> dict[str, object]:
        return {
            "active_scale_count": self.active_scale_count,
            "ema_min_sparsity_ratio": self.ema_min_sparsity_ratio,
            "admission_fraction": self.admission_fraction,
            "observations": self.observations,
            "minimum_observations": self.minimum_observations,
            "admissions": self.admissions,
        }


__all__ = ["ScaleSupportCurriculum"]
