"""Ground-truth-sparsity-gated curriculum for completed spectral scales."""

from collections.abc import Mapping, Sequence
import logging
import math


LOGGER = logging.getLogger(__name__)


class ScaleSupportCurriculum:
    """Admit detail only after A and B reproduce the corpus occupancy law.

    For scale capacity ``C`` and occupied rows ``K``, sparsity is ``1-K/C``.
    The original sparsity floor is literal: A and B must each retain at least
    ``admission_fraction`` of the corresponding ground-truth zero fraction.
    They must additionally be close to the ground-truth occupied-row count in
    both directions and their Bernoulli occupancy laws must have sufficiently
    small Jensen-Shannon divergence. Comparisons remain scale-local so neither
    a collapsed over-sparse band nor a dense band can conceal an error in
    another band. Compact routing, metadata, and geometry must also fit their
    configured ground-truth-relative overhead budget.
    """

    def __init__(
        self,
        *,
        active_scale_count: int,
        admission_fraction: float,
        minimum_occupied_row_similarity: float,
        maximum_occupancy_js: float,
        maximum_public_overhead_to_ground_truth_ratio: float,
        ema_new_weight: float,
        minimum_observations: int,
    ) -> None:
        self.active_scale_count = active_scale_count
        self.admission_fraction = admission_fraction
        self.minimum_occupied_row_similarity = (
            minimum_occupied_row_similarity
        )
        self.maximum_occupancy_js = maximum_occupancy_js
        self.maximum_public_overhead_to_ground_truth_ratio = (
            maximum_public_overhead_to_ground_truth_ratio
        )
        self.ema_new_weight = ema_new_weight
        self.minimum_observations = minimum_observations
        self.ema_min_sparsity_ratio = 0.0
        self.ema_min_occupied_row_similarity = 0.0
        self.ema_max_occupancy_js = 0.0
        self.ema_public_overhead_to_ground_truth_ratio = 0.0
        self.observations = 0
        self.admissions = 0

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
            minimum_occupied_row_similarity=float(
                configuration["minimum_occupied_row_similarity"]
            ),
            maximum_occupancy_js=float(configuration["maximum_occupancy_js"]),
            maximum_public_overhead_to_ground_truth_ratio=float(
                configuration[
                    "maximum_public_overhead_to_ground_truth_ratio"
                ]
            ),
            ema_new_weight=float(configuration["ema_new_weight"]),
            minimum_observations=int(configuration["minimum_observations"]),
        )
        if not 0.0 < curriculum.admission_fraction <= 1.0:
            raise ValueError("admission_fraction must lie in (0, 1]")
        if not 0.0 < curriculum.minimum_occupied_row_similarity <= 1.0:
            raise ValueError(
                "minimum_occupied_row_similarity must lie in (0, 1]"
            )
        if not 0.0 <= curriculum.maximum_occupancy_js <= 1.0:
            raise ValueError("maximum_occupancy_js must lie in [0, 1]")
        if curriculum.maximum_public_overhead_to_ground_truth_ratio < 0.0:
            raise ValueError(
                "maximum_public_overhead_to_ground_truth_ratio must be "
                "nonnegative"
            )
        if state is not None:
            curriculum.active_scale_count = int(state["active_scale_count"])
            curriculum.ema_min_sparsity_ratio = float(
                state["ema_min_sparsity_ratio"]
            )
            curriculum.ema_min_occupied_row_similarity = float(
                state["ema_min_occupied_row_similarity"]
            )
            curriculum.ema_max_occupancy_js = float(
                state["ema_max_occupancy_js"]
            )
            curriculum.ema_public_overhead_to_ground_truth_ratio = float(
                state["ema_public_overhead_to_ground_truth_ratio"]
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
        ground_truth_occupancy = ground_truth_occupied_rows / capacity
        sampled_occupancy = selected_rows / capacity
        ground_truth_sparsity = 1.0 - ground_truth_occupancy
        sampled_sparsity = 1.0 - sampled_occupancy
        sparsity_ratio = (
            1.0
            if ground_truth_sparsity <= 0.0
            else sampled_sparsity / ground_truth_sparsity
        )
        occupied_row_similarity = self._count_similarity(
            ground_truth_occupied_rows, selected_rows
        )
        occupancy_js = self._bernoulli_js(
            ground_truth_occupancy, sampled_occupancy
        )
        public_overhead_rows = route_tokens + semantic_metadata_tokens
        representation_ratio = (
            (selected_rows + public_overhead_rows)
            / max(ground_truth_occupied_rows, 1.0)
        )
        public_overhead_ratio = (
            public_overhead_rows / max(ground_truth_occupied_rows, 1.0)
        )
        admitted = self._record(
            sparsity_ratio,
            occupied_row_similarity,
            occupancy_js,
            public_overhead_ratio,
        )
        return {
            "candidate_rows": candidate_rows,
            "ground_truth_occupied_rows": ground_truth_occupied_rows,
            "selected_rows": selected_rows,
            "ground_truth_sparsity": ground_truth_sparsity,
            "sampled_sparsity": sampled_sparsity,
            "minimum_sparsity_ratio": sparsity_ratio,
            "minimum_occupied_row_similarity": occupied_row_similarity,
            "maximum_occupancy_js": occupancy_js,
            "route_tokens": route_tokens,
            "semantic_metadata_tokens": semantic_metadata_tokens,
            "public_overhead_rows": public_overhead_rows,
            "public_overhead_to_ground_truth_ratio": public_overhead_ratio,
            "representation_to_ground_truth_ratio": representation_ratio,
            "admitted_next_scale": admitted,
            **self.state_dict(),
        }

    @staticmethod
    def _count_similarity(target: float, observed: float) -> float:
        """Return a symmetric occupied-row ratio in ``[0, 1]``."""

        if target == 0.0 and observed == 0.0:
            return 1.0
        if target <= 0.0 or observed <= 0.0:
            return 0.0
        return min(target / observed, observed / target)

    @staticmethod
    def _bernoulli_js(target: float, observed: float) -> float:
        """Return normalized JS divergence between two occupancy laws."""

        def entropy(probability: float) -> float:
            complement = 1.0 - probability
            result = 0.0
            if probability > 0.0:
                result -= probability * math.log(probability)
            if complement > 0.0:
                result -= complement * math.log(complement)
            return result

        midpoint = 0.5 * (target + observed)
        return (
            entropy(midpoint) - 0.5 * (entropy(target) + entropy(observed))
        ) / math.log(2.0)

    @staticmethod
    def _document_distribution_js(
        target: Sequence[float],
        observed: Sequence[float],
        *,
        bins: int = 16,
    ) -> float:
        """Compare complete per-document sparsity laws, not only their mean."""

        if not target and not observed:
            return 0.0
        left = [0.0] * bins
        right = [0.0] * bins
        for value in target:
            left[min(int(max(0.0, min(1.0, value)) * bins), bins - 1)] += 1.0
        for value in observed:
            right[min(int(max(0.0, min(1.0, value)) * bins), bins - 1)] += 1.0
        left_total = max(sum(left), 1.0)
        right_total = max(sum(right), 1.0)
        left = [value / left_total for value in left]
        right = [value / right_total for value in right]
        result = 0.0
        for l_value, r_value in zip(left, right, strict=True):
            midpoint = 0.5 * (l_value + r_value)
            if l_value > 0.0:
                result += 0.5 * l_value * math.log2(l_value / midpoint)
            if r_value > 0.0:
                result += 0.5 * r_value * math.log2(r_value / midpoint)
        return result

    def _record(
        self,
        minimum_sparsity_ratio: float,
        minimum_occupied_row_similarity: float,
        maximum_occupancy_js: float,
        public_overhead_to_ground_truth_ratio: float,
        *,
        observation_count: int = 1,
    ) -> bool:
        """Update the gate with a measured number of independent documents."""

        sparsity_ratio = min(max(float(minimum_sparsity_ratio), 0.0), 1.0)
        similarity = min(
            max(float(minimum_occupied_row_similarity), 0.0), 1.0
        )
        divergence = min(max(float(maximum_occupancy_js), 0.0), 1.0)
        public_overhead_ratio = max(
            float(public_overhead_to_ground_truth_ratio), 0.0
        )
        if observation_count <= 0:
            raise ValueError("curriculum observation count must be positive")
        effective_new_weight = 1.0 - (
            1.0 - self.ema_new_weight
        ) ** observation_count
        self.ema_min_sparsity_ratio = (
            sparsity_ratio
            if self.observations == 0
            else (
                (1.0 - effective_new_weight) * self.ema_min_sparsity_ratio
                + effective_new_weight * sparsity_ratio
            )
        )
        self.ema_min_occupied_row_similarity = (
            similarity
            if self.observations == 0
            else (
                (1.0 - effective_new_weight)
                * self.ema_min_occupied_row_similarity
                + effective_new_weight * similarity
            )
        )
        self.ema_max_occupancy_js = (
            divergence
            if self.observations == 0
            else (
                (1.0 - effective_new_weight) * self.ema_max_occupancy_js
                + effective_new_weight * divergence
            )
        )
        self.ema_public_overhead_to_ground_truth_ratio = (
            public_overhead_ratio
            if self.observations == 0
            else (
                (1.0 - effective_new_weight)
                * self.ema_public_overhead_to_ground_truth_ratio
                + effective_new_weight * public_overhead_ratio
            )
        )
        self.observations += observation_count
        admitted = False
        if (
            self.observations >= self.minimum_observations
            and sparsity_ratio >= self.admission_fraction
            and self.ema_min_sparsity_ratio >= self.admission_fraction
            and similarity >= self.minimum_occupied_row_similarity
            and self.ema_min_occupied_row_similarity
            >= self.minimum_occupied_row_similarity
            and divergence <= self.maximum_occupancy_js
            and self.ema_max_occupancy_js <= self.maximum_occupancy_js
            and public_overhead_ratio
            <= self.maximum_public_overhead_to_ground_truth_ratio
            and self.ema_public_overhead_to_ground_truth_ratio
            <= self.maximum_public_overhead_to_ground_truth_ratio
        ):
            self.active_scale_count += 1
            self.admissions += 1
            self.observations = 0
            self.ema_min_sparsity_ratio = 0.0
            self.ema_min_occupied_row_similarity = 0.0
            self.ema_max_occupancy_js = 0.0
            self.ema_public_overhead_to_ground_truth_ratio = 0.0
            admitted = True
        return admitted

    def observe_sparse_multilod(
        self,
        *,
        document_scale_a_ground_truth_rows: Sequence[Sequence[int]],
        document_scale_a_capacities: Sequence[Sequence[int]],
        document_scale_a_sampled_rows: Sequence[Sequence[int]],
        document_scale_b_ground_truth_rows: Sequence[Sequence[int]],
        document_scale_b_capacities: Sequence[Sequence[int]],
        document_scale_b_sampled_rows: Sequence[Sequence[int]],
        public_route_tokens_per_document: Sequence[int],
        semantic_metadata_tokens_per_document: Sequence[int],
        geometry_words_per_document: Sequence[int],
        a_observation_count: int,
        b_observation_count: int,
    ) -> dict[str, object]:
        """Measure estimator-authored zero fractions without capacity masks.

        A and B observations may come from different documents because their
        GT-vs-estimator selectors are independent per-document operands. A is
        compared with source support. B is compared with the realized A
        presentation it actually receives; for a B-authored document this is
        the well-defined post-A ground truth whether A was GT- or
        estimator-authored. GT-authored execution rows never count as evidence
        that either estimator has learned corpus-commensurate sparsity.
        """

        document_count = len(public_route_tokens_per_document)
        if not (
            len(document_scale_a_ground_truth_rows)
            == len(document_scale_a_capacities)
            == len(document_scale_a_sampled_rows)
            == len(document_scale_b_ground_truth_rows)
            == len(document_scale_b_capacities)
            == len(document_scale_b_sampled_rows)
            == document_count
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
        a_occupied_row_similarity_by_scale = []
        b_occupied_row_similarity_by_scale = []
        a_occupancy_js_by_scale = []
        b_occupancy_js_by_scale = []
        a_document_sparsity_js_by_scale = []
        b_document_sparsity_js_by_scale = []
        deficient_scales = []
        unobserved_scales = []
        for scale in range(self.active_scale_count):
            a_capacity = sum(
                int(scales[scale])
                for scales in document_scale_a_capacities
                if scale < len(scales)
            )
            b_capacity = sum(
                int(scales[scale])
                for scales in document_scale_b_capacities
                if scale < len(scales)
            )
            if a_capacity == 0 or b_capacity == 0:
                unobserved_scales.append(scale)
                continue
            a_ground_truth_rows = sum(
                int(scales[scale])
                for scales in document_scale_a_ground_truth_rows
                if scale < len(scales)
            )
            b_ground_truth_rows = sum(
                int(scales[scale])
                for scales in document_scale_b_ground_truth_rows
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
            a_ground_truth_sparsity = (
                a_capacity - a_ground_truth_rows
            ) / a_capacity
            b_ground_truth_sparsity = (
                b_capacity - b_ground_truth_rows
            ) / b_capacity
            a_sparsity = (a_capacity - a_rows) / a_capacity
            b_sparsity = (b_capacity - b_rows) / b_capacity
            a_sparsity_ratio = (
                1.0
                if a_ground_truth_sparsity <= 0.0
                else a_sparsity / a_ground_truth_sparsity
            )
            b_sparsity_ratio = (
                1.0
                if b_ground_truth_sparsity <= 0.0
                else b_sparsity / b_ground_truth_sparsity
            )
            a_ground_truth_occupancy = a_ground_truth_rows / a_capacity
            b_ground_truth_occupancy = b_ground_truth_rows / b_capacity
            a_occupancy = a_rows / a_capacity
            b_occupancy = b_rows / b_capacity
            a_similarity = self._count_similarity(
                a_ground_truth_rows, a_rows
            )
            b_similarity = self._count_similarity(
                b_ground_truth_rows, b_rows
            )
            a_js = self._bernoulli_js(
                a_ground_truth_occupancy, a_occupancy
            )
            b_js = self._bernoulli_js(
                b_ground_truth_occupancy, b_occupancy
            )
            a_document_target = [
                1.0 - rows[scale] / capacities[scale]
                for rows, capacities in zip(
                    document_scale_a_ground_truth_rows,
                    document_scale_a_capacities,
                    strict=True,
                )
                if scale < len(capacities) and capacities[scale] > 0
            ]
            a_document_sampled = [
                1.0 - rows[scale] / capacities[scale]
                for rows, capacities in zip(
                    document_scale_a_sampled_rows,
                    document_scale_a_capacities,
                    strict=True,
                )
                if scale < len(capacities) and capacities[scale] > 0
            ]
            b_document_target = [
                1.0 - rows[scale] / capacities[scale]
                for rows, capacities in zip(
                    document_scale_b_ground_truth_rows,
                    document_scale_b_capacities,
                    strict=True,
                )
                if scale < len(capacities) and capacities[scale] > 0
            ]
            b_document_sampled = [
                1.0 - rows[scale] / capacities[scale]
                for rows, capacities in zip(
                    document_scale_b_sampled_rows,
                    document_scale_b_capacities,
                    strict=True,
                )
                if scale < len(capacities) and capacities[scale] > 0
            ]
            a_document_js = self._document_distribution_js(
                a_document_target, a_document_sampled
            )
            b_document_js = self._document_distribution_js(
                b_document_target, b_document_sampled
            )
            ground_truth_sparsity_by_scale.append(
                0.5 * (a_ground_truth_sparsity + b_ground_truth_sparsity)
            )
            a_sampled_sparsity_by_scale.append(a_sparsity)
            b_sampled_sparsity_by_scale.append(b_sparsity)
            a_sparsity_ratio_by_scale.append(a_sparsity_ratio)
            b_sparsity_ratio_by_scale.append(b_sparsity_ratio)
            a_occupied_row_similarity_by_scale.append(a_similarity)
            b_occupied_row_similarity_by_scale.append(b_similarity)
            a_occupancy_js_by_scale.append(a_js)
            b_occupancy_js_by_scale.append(b_js)
            a_document_sparsity_js_by_scale.append(a_document_js)
            b_document_sparsity_js_by_scale.append(b_document_js)
            if (
                min(a_sparsity_ratio, b_sparsity_ratio)
                < self.admission_fraction
                or min(a_similarity, b_similarity)
                < self.minimum_occupied_row_similarity
                or max(a_js, b_js, a_document_js, b_document_js)
                > self.maximum_occupancy_js
            ):
                deficient_scales.append(scale)
                LOGGER.warning(
                    "sparse curriculum scale %d is not GT-commensurate: "
                    "GT_occupancy=%.6f A_occupancy=%.6f B_occupancy=%.6f "
                    "A_sparsity_ratio=%.6f B_sparsity_ratio=%.6f "
                    "A_similarity=%.6f B_similarity=%.6f A_JS=%.6f B_JS=%.6f "
                    "A_document_JS=%.6f B_document_JS=%.6f",
                    scale,
                    0.5 * (
                        a_ground_truth_occupancy + b_ground_truth_occupancy
                    ),
                    a_occupancy,
                    b_occupancy,
                    a_sparsity_ratio,
                    b_sparsity_ratio,
                    a_similarity,
                    b_similarity,
                    a_js,
                    b_js,
                    a_document_js,
                    b_document_js,
                )

        a_ground_truth_rows = sum(
            int(row)
            for scales in document_scale_a_ground_truth_rows
            for row in scales[: self.active_scale_count]
        )
        b_ground_truth_rows = sum(
            int(row)
            for scales in document_scale_b_ground_truth_rows
            for row in scales[: self.active_scale_count]
        )
        ground_truth_rows = b_ground_truth_rows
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
        public_overhead_rows = public_route_rows + semantic_metadata_rows
        representation_to_ground_truth_ratio = (
            (b_sampled_rows + public_overhead_rows)
            / max(ground_truth_rows, 1)
        )
        public_overhead_to_ground_truth_ratio = (
            public_overhead_rows / max(ground_truth_rows, 1)
        )
        all_sparsity_ratios = (
            *a_sparsity_ratio_by_scale,
            *b_sparsity_ratio_by_scale,
        )
        all_similarities = (
            *a_occupied_row_similarity_by_scale,
            *b_occupied_row_similarity_by_scale,
        )
        all_divergences = (
            *a_occupancy_js_by_scale,
            *b_occupancy_js_by_scale,
            *a_document_sparsity_js_by_scale,
            *b_document_sparsity_js_by_scale,
        )
        minimum_sparsity_ratio = min(all_sparsity_ratios, default=1.0)
        minimum_occupied_row_similarity = min(all_similarities, default=1.0)
        maximum_occupancy_js = max(all_divergences, default=0.0)
        admitted = False
        if not unobserved_scales:
            admitted = self._record(
                minimum_sparsity_ratio,
                minimum_occupied_row_similarity,
                maximum_occupancy_js,
                public_overhead_to_ground_truth_ratio,
                observation_count=min(
                    a_observation_count, b_observation_count
                ),
            )
        else:
            LOGGER.warning(
                "sparse curriculum lacks estimator-authored capacity at "
                "active scales %s; the observation cannot admit detail",
                unobserved_scales,
            )
        if (
            public_overhead_to_ground_truth_ratio
            > self.maximum_public_overhead_to_ground_truth_ratio
        ):
            LOGGER.warning(
                "sparse curriculum public overhead exceeds its GT-relative "
                "budget: actual=%.6f maximum=%.6f overhead=%d GT_rows=%d",
                public_overhead_to_ground_truth_ratio,
                self.maximum_public_overhead_to_ground_truth_ratio,
                public_overhead_rows,
                ground_truth_rows,
            )
        return {
            "representation": "sparse_multilod_rows",
            "document_count": document_count,
            "a_estimator_authored_documents": a_observation_count,
            "b_estimator_authored_documents": b_observation_count,
            "ground_truth_rows": ground_truth_rows,
            "a_ground_truth_rows": a_ground_truth_rows,
            "b_ground_truth_rows": b_ground_truth_rows,
            "a_sampled_rows": a_sampled_rows,
            "b_sampled_rows": b_sampled_rows,
            "ground_truth_sparsity_by_scale": ground_truth_sparsity_by_scale,
            "a_sampled_sparsity_by_scale": a_sampled_sparsity_by_scale,
            "b_sampled_sparsity_by_scale": b_sampled_sparsity_by_scale,
            "a_sparsity_ratio_by_scale": a_sparsity_ratio_by_scale,
            "b_sparsity_ratio_by_scale": b_sparsity_ratio_by_scale,
            "minimum_sparsity_ratio": minimum_sparsity_ratio,
            "a_occupied_row_similarity_by_scale": (
                a_occupied_row_similarity_by_scale
            ),
            "b_occupied_row_similarity_by_scale": (
                b_occupied_row_similarity_by_scale
            ),
            "a_occupancy_js_by_scale": a_occupancy_js_by_scale,
            "b_occupancy_js_by_scale": b_occupancy_js_by_scale,
            "a_document_sparsity_js_by_scale": (
                a_document_sparsity_js_by_scale
            ),
            "b_document_sparsity_js_by_scale": (
                b_document_sparsity_js_by_scale
            ),
            "minimum_occupied_row_similarity": (
                minimum_occupied_row_similarity
            ),
            "maximum_occupancy_js": maximum_occupancy_js,
            "deficient_scales": deficient_scales,
            "unobserved_scales": unobserved_scales,
            "public_route_rows": public_route_rows,
            "semantic_metadata_rows": semantic_metadata_rows,
            "geometry_words": geometry_words,
            "public_overhead_rows": public_overhead_rows,
            "public_overhead_to_ground_truth_ratio": (
                public_overhead_to_ground_truth_ratio
            ),
            "representation_to_ground_truth_ratio": (
                representation_to_ground_truth_ratio
            ),
            "admitted_next_scale": admitted,
            **self.state_dict(),
        }

    def state_dict(self) -> dict[str, object]:
        return {
            "active_scale_count": self.active_scale_count,
            "ema_min_sparsity_ratio": self.ema_min_sparsity_ratio,
            "ema_min_occupied_row_similarity": (
                self.ema_min_occupied_row_similarity
            ),
            "ema_max_occupancy_js": self.ema_max_occupancy_js,
            "ema_public_overhead_to_ground_truth_ratio": (
                self.ema_public_overhead_to_ground_truth_ratio
            ),
            "admission_fraction": self.admission_fraction,
            "minimum_required_occupied_row_similarity": (
                self.minimum_occupied_row_similarity
            ),
            "maximum_allowed_occupancy_js": self.maximum_occupancy_js,
            "maximum_public_overhead_to_ground_truth_ratio": (
                self.maximum_public_overhead_to_ground_truth_ratio
            ),
            "observations": self.observations,
            "minimum_observations": self.minimum_observations,
            "admissions": self.admissions,
        }


__all__ = ["ScaleSupportCurriculum"]
