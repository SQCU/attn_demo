"""Authoritative coefficient basis and serialization for image codec tasks."""

from collections.abc import Mapping
from typing import NamedTuple

import wavelets

from .coefficients import (
    CoefficientBatch,
    CoefficientDocument,
    CoefficientLayout,
    pack_documents,
    pack_subbands,
    unpack_subbands,
)
from .haar import haar_idwt2


class ImageCoefficientSerialization(NamedTuple):
    """One image basis and physical Morton brick format.

    ``scalar_order`` is part of that format: ``component_major_cell_minor``
    is the historical planar reference and ``cell_major_component_minor`` is
    the candidate whose partial-row prefix ends only between complete cells.

    Fixed-depth codecs declare ``levels``.  Open-depth codecs declare
    ``variable_depth`` and have no level value at all; carrying an ignored
    integer there would turn a non-limit into an attractive accidental cap.
    """

    transform: str
    levels: int | None
    cells_per_brick: int
    ordering: str
    scalar_order: str
    variable_depth: bool

    @classmethod
    def from_mapping(
        cls,
        values: Mapping[str, object],
    ) -> "ImageCoefficientSerialization":
        variable_depth = bool(values["variable_depth"])
        configured_levels = values["levels"]
        scalar_order = str(values["scalar_order"])
        if variable_depth != (configured_levels is None):
            raise ValueError(
                "open-depth serialization requires levels=null and fixed-"
                "depth serialization requires an integer level count"
            )
        if scalar_order not in (
            "component_major_cell_minor",
            "cell_major_component_minor",
        ):
            raise ValueError(
                "coefficient scalar order must be component-major/cell-minor "
                "or cell-major/component-minor"
            )
        return cls(
            transform=str(values["transform"]),
            levels=(
                None
                if configured_levels is None
                else int(configured_levels)
            ),
            cells_per_brick=int(values["cells_per_brick"]),
            ordering=str(values["ordering"]),
            scalar_order=scalar_order,
            variable_depth=variable_depth,
        )


def _coarsen_same_basis(
    bands: wavelets.Subbands,
    transform: str,
    target_levels: int,
) -> wavelets.Subbands:
    merged = bands.approx
    merge_count = bands.levels - target_levels
    level_shapes = []
    height, width = bands.shape
    for _ in range(bands.levels):
        level_shapes.append((height, width))
        height, width = (height + 1) // 2, (width + 1) // 2
    for coarse_level in range(merge_count):
        lh, hl, hh = bands.details[coarse_level]
        merged = (
            haar_idwt2(merged, lh, hl, hh)
            if transform == "haar"
            else wavelets.idwt2(
                merged,
                lh,
                hl,
                hh,
                bands.normalized,
                level_shapes[bands.levels - 1 - coarse_level],
            )
        )
    return wavelets.Subbands(
        levels=target_levels,
        shape=bands.shape,
        approx=merged,
        details=bands.details[merge_count:],
        normalized=bands.normalized,
    )


def cast_coefficient_serialization(
    coefficients: CoefficientBatch,
    serialization: ImageCoefficientSerialization,
) -> CoefficientBatch:
    """Cast source coefficients into the DNN's declared coefficient format.

    Sources sample directly in the declared basis. This adapter performs only
    hierarchy coarsening and declared-order Morton-brick repacking; it never
    synthesizes a raster field in order to guess or change a basis.
    """

    documents = []
    for document_index in range(coefficients.document_count):
        source = coefficients.document(document_index)
        layout = source.layout
        if layout.transform != serialization.transform:
            raise ValueError(
                "source basis "
                f"{layout.transform!r} does not match declared DNN basis "
                f"{serialization.transform!r}"
            )
        if (
            serialization.levels is not None
            and layout.levels < serialization.levels
            and not serialization.variable_depth
        ):
            raise ValueError(
                "source hierarchy has fewer scale frames than the declared "
                "DNN serialization"
            )
        if serialization.ordering != "scale_major_morton_minor":
            raise ValueError(
                "the spectral autoencoder consumes scale-major, "
                "Morton-minor coefficient documents"
            )
        target_levels = (
            layout.levels
            if serialization.levels is None
            else min(layout.levels, serialization.levels)
        )
        if (
            layout.levels == target_levels
            and layout.cells_per_brick == serialization.cells_per_brick
            and layout.scalar_order == serialization.scalar_order
        ):
            documents.append(source)
            continue
        target_layout = CoefficientLayout(
            height=layout.height,
            width=layout.width,
            channels=layout.channels,
            levels=target_levels,
            cells_per_brick=serialization.cells_per_brick,
            transform=serialization.transform,
            scalar_order=serialization.scalar_order,
        )
        bands = unpack_subbands(source.bricks, layout)
        target_bands = (
            bands
            if layout.levels == target_levels
            else _coarsen_same_basis(
                bands,
                serialization.transform,
                target_levels,
            )
        )
        documents.append(
            CoefficientDocument(
                bricks=pack_subbands(target_bands, target_layout),
                layout=target_layout,
                source_parameters=source.source_parameters,
            )
        )
    return pack_documents(tuple(documents))


__all__ = [
    "ImageCoefficientSerialization",
    "cast_coefficient_serialization",
]
