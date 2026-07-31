"""Shared coefficient-document preparation for codec objectives."""

import torch

from .coefficients import (
    CoefficientBatch,
    CoefficientDocument,
    pack_coefficient_morton_prefixes,
    pack_documents,
)


def prepare_morton_prefix_autoencoding(
    coefficients: CoefficientBatch,
    *,
    maximum_blocks: int,
    context_fraction: float,
) -> tuple[CoefficientBatch, CoefficientBatch]:
    """Return a zero-suffix model field and its exact Morton-prefix target.

    The source remains authoritative for image sampling. This task operation
    only declares which value-blind Morton prefix is visible and scored. The
    model input retains complete public coefficient geometry so algorithms
    whose sequence layout spans the declared field cannot inspect an unseen
    suffix merely because they require complete positional framing.
    """

    target = pack_coefficient_morton_prefixes(
        coefficients,
        maximum_blocks,
        context_fraction,
    )
    documents = []
    for index, layout in enumerate(coefficients.layouts):
        target_document = target.document(index)
        suffix_count = layout.brick_count - target_document.bricks.shape[0]
        documents.append(
            CoefficientDocument(
                bricks=torch.cat(
                    (
                        target_document.bricks,
                        target_document.bricks.new_zeros(
                            suffix_count,
                            layout.brick_width,
                        ),
                    )
                ),
                layout=layout,
                source_parameters=target_document.source_parameters,
            )
        )
    return pack_documents(tuple(documents)), target


def select_coefficient_target_prefix(
    coefficients: CoefficientBatch,
    target: CoefficientBatch,
) -> CoefficientBatch:
    """Project full-geometry decoder output onto target packed spans."""

    documents = []
    for index, layout in enumerate(coefficients.layouts):
        source = coefficients.document(index)
        count = target.geometry.document_block_counts[index]
        documents.append(
            CoefficientDocument(
                bricks=source.bricks[:count],
                layout=layout,
                source_parameters=source.source_parameters,
            )
        )
    return pack_documents(tuple(documents))


__all__ = [
    "prepare_morton_prefix_autoencoding",
    "select_coefficient_target_prefix",
]
