"""Terminal exact-dual synthesis for finite-product chirplet sources."""

from .basis_rows import PackedBasisLayout
from .finite_product_chirplet import (
    FiniteProductChirpletSynthesisAccumulator,
    accumulate_finite_product_chirplet_synthesis_span_,
    allocate_finite_product_chirplet_synthesis_accumulator,
    finalize_finite_product_chirplet_synthesis_accumulator,
)
from .sampled_fields import PackedSampledFields
from .task_metric_relation import BasisCoefficientMetricCover


def allocate_finite_product_chirplet_evaluation_accumulator(
    complete_layout: PackedBasisLayout,
    decoded_geometry: object,
) -> FiniteProductChirpletSynthesisAccumulator:
    """Allocate only the terminal exact-dual sampled-field destination."""

    return allocate_finite_product_chirplet_synthesis_accumulator(
        decoded_geometry,
        complete_layout,
    )


def accumulate_finite_product_chirplet_evaluation_span_(
    accumulator: FiniteProductChirpletSynthesisAccumulator,
    cover: BasisCoefficientMetricCover,
) -> None:
    """Fold one decoder span into terminal exact-dual synthesis."""

    accumulate_finite_product_chirplet_synthesis_span_(
        accumulator,
        cover.reconstruction_values,
        cover.layout,
    )


def finalize_finite_product_chirplet_evaluation_accumulator(
    accumulator: FiniteProductChirpletSynthesisAccumulator,
) -> PackedSampledFields:
    """Expose the synthesized sampled field without an auxiliary metric."""

    return finalize_finite_product_chirplet_synthesis_accumulator(accumulator)


__all__ = [
    "accumulate_finite_product_chirplet_evaluation_span_",
    "allocate_finite_product_chirplet_evaluation_accumulator",
    "finalize_finite_product_chirplet_evaluation_accumulator",
]
