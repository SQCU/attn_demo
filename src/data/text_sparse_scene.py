"""Typed functional boundary for text-authored sparse coefficient scenes.

The public signatures encode the dependency graph before any backend is
chosen.  In particular, ``author_text_scene`` has no coefficient depth,
image-size, raster, or epsilon operand.  Those operands first appear when an
immutable scene is queried for sparse Haar coefficients.

Python owns configuration parsing and tensor carriers only.  CPU/CUDA
backends implement the batched atomics against caller-owned tensor arenas.
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import IntEnum, StrEnum
from typing import NamedTuple, Protocol

import torch


class OriginPolicy(StrEnum):
    PINNED = "pinned"
    UNIFORM_WITHIN_DIV = "uniform_within_div"


class WrappingPolicy(StrEnum):
    GREEDY_WORDS = "greedy_words"
    GREEDY_GLYPHS = "greedy_glyphs"


class ContentPolicy(StrEnum):
    FIT_COMPLETE = "fit_complete"
    CLIP_PREFIX = "clip_prefix"


class ScalePolicy(StrEnum):
    CONTINUOUS_MAX_FIT = "continuous_max_fit"
    DISCRETE_UNIFORM = "discrete_uniform"
    DISCRETE_FIRST_FIT = "discrete_first_fit"


class CoordinateBasis(StrEnum):
    SCENE = "scene"
    QUERY_GRID = "query_grid"


class TextDivPolicy(StrEnum):
    INSET_DOMAIN = "inset_domain"
    AREA_FRACTION = "area_fraction"
    COLUMN_COUNT = "column_count"


class PaddingPolicy(StrEnum):
    DOMAIN_FRACTION = "domain_fraction"
    MAXIMUM_OF_FRACTION_AND_UNITS = "maximum_of_fraction_and_units"


class TextLayoutPolicyCode(IntEnum):
    """Stable integer vocabulary consumed by native tensor programs."""

    ORIGIN_PINNED = 0
    ORIGIN_UNIFORM_WITHIN_DIV = 1
    WRAP_GREEDY_WORDS = 0
    WRAP_GREEDY_GLYPHS = 1
    CONTENT_FIT_COMPLETE = 0
    CONTENT_CLIP_PREFIX = 1
    SCALE_CONTINUOUS_MAX_FIT = 0
    SCALE_DISCRETE_UNIFORM = 1
    SCALE_DISCRETE_FIRST_FIT = 2
    COORDINATES_SCENE = 0
    COORDINATES_QUERY_GRID = 1
    DIV_INSET_DOMAIN = 0
    DIV_AREA_FRACTION = 1
    DIV_COLUMN_COUNT = 2
    PADDING_DOMAIN_FRACTION = 0
    PADDING_MAXIMUM_OF_FRACTION_AND_UNITS = 1


class TextLayoutPolicy(NamedTuple):
    name: str
    mass: float
    origin: OriginPolicy
    wrapping: WrappingPolicy
    content: ContentPolicy
    scale: ScalePolicy
    coordinates: CoordinateBasis
    text_div: TextDivPolicy
    padding: PaddingPolicy
    padding_fraction: float
    padding_units: float
    line_spacing: float
    text_area_fraction_low: float
    text_area_fraction_high: float
    minimum_line_em_count: float
    candidate_scales: tuple[float, ...]
    candidate_column_counts: tuple[int, ...]


class TextLayoutDistribution(NamedTuple):
    policies: tuple[TextLayoutPolicy, ...]


class TextLayoutPolicySlabs(NamedTuple):
    """Packed construction-time policy tensors borrowed by native backends."""

    integer_values: torch.Tensor
    float_values: torch.Tensor
    candidate_scale_values: torch.Tensor
    candidate_scale_offsets: torch.Tensor
    candidate_column_count_values: torch.Tensor
    candidate_column_count_offsets: torch.Tensor


class SparseGlyphScene(NamedTuple):
    """Scale-independent analytic scene in packed, counted tensor storage.

    Rectangles and transforms use fixed-point scene coordinates. The unit
    square is represented by ``coordinate_one``; coefficient LOD changes only
    how that square is sampled.
    """

    domain_rectangles: torch.Tensor
    text_div_rectangles: torch.Tensor
    glyph_ids: torch.Tensor
    glyph_origins: torch.Tensor
    glyph_transforms: torch.Tensor
    document_glyph_offsets: torch.Tensor
    consumed_record_terminals: torch.Tensor
    record_terminals: torch.Tensor
    logical_glyph_count: torch.Tensor
    coordinate_one: int


class SparseCoefficientScene(NamedTuple):
    """One finite-depth query of an immutable glyph scene."""

    document_ids: torch.Tensor
    scale_ids: torch.Tensor
    morton_ordinals: torch.Tensor
    values: torch.Tensor
    logical_row_count: torch.Tensor


class TextSparseSceneBackend(Protocol):
    """Batched atomics required from every CPU or accelerator backend."""

    def sample_domain(
        self,
        sample_ids: torch.Tensor,
        policy_ids: torch.Tensor,
        policy_slabs: TextLayoutPolicySlabs,
        output_domain_rectangles: torch.Tensor,
    ) -> None: ...

    def sample_text_div(
        self,
        sample_ids: torch.Tensor,
        policy_ids: torch.Tensor,
        policy_slabs: TextLayoutPolicySlabs,
        domain_rectangles: torch.Tensor,
        output_text_div_rectangles: torch.Tensor,
    ) -> None: ...

    def typeset(
        self,
        record_values: torch.Tensor,
        record_offsets: torch.Tensor,
        glyph_metric_values: torch.Tensor,
        glyph_metric_offsets: torch.Tensor,
        policy_ids: torch.Tensor,
        policy_slabs: TextLayoutPolicySlabs,
        domain_rectangles: torch.Tensor,
        text_div_rectangles: torch.Tensor,
        output_glyph_ids: torch.Tensor,
        output_glyph_origins: torch.Tensor,
        output_glyph_transforms: torch.Tensor,
        output_document_glyph_offsets: torch.Tensor,
        output_consumed_record_terminals: torch.Tensor,
        output_logical_glyph_count: torch.Tensor,
        workspace: object,
        coordinate_one: int,
    ) -> SparseGlyphScene: ...

    def query_sparse_haar(
        self,
        scene: SparseGlyphScene,
        maximum_scale_counts: torch.Tensor,
        workspace: object,
    ) -> SparseCoefficientScene: ...


_ORIGIN_CODES = {
    OriginPolicy.PINNED: TextLayoutPolicyCode.ORIGIN_PINNED,
    OriginPolicy.UNIFORM_WITHIN_DIV: (
        TextLayoutPolicyCode.ORIGIN_UNIFORM_WITHIN_DIV
    ),
}
_WRAPPING_CODES = {
    WrappingPolicy.GREEDY_WORDS: TextLayoutPolicyCode.WRAP_GREEDY_WORDS,
    WrappingPolicy.GREEDY_GLYPHS: TextLayoutPolicyCode.WRAP_GREEDY_GLYPHS,
}
_CONTENT_CODES = {
    ContentPolicy.FIT_COMPLETE: TextLayoutPolicyCode.CONTENT_FIT_COMPLETE,
    ContentPolicy.CLIP_PREFIX: TextLayoutPolicyCode.CONTENT_CLIP_PREFIX,
}
_SCALE_CODES = {
    ScalePolicy.CONTINUOUS_MAX_FIT: (
        TextLayoutPolicyCode.SCALE_CONTINUOUS_MAX_FIT
    ),
    ScalePolicy.DISCRETE_UNIFORM: (
        TextLayoutPolicyCode.SCALE_DISCRETE_UNIFORM
    ),
    ScalePolicy.DISCRETE_FIRST_FIT: (
        TextLayoutPolicyCode.SCALE_DISCRETE_FIRST_FIT
    ),
}
_COORDINATE_CODES = {
    CoordinateBasis.SCENE: TextLayoutPolicyCode.COORDINATES_SCENE,
    CoordinateBasis.QUERY_GRID: (
        TextLayoutPolicyCode.COORDINATES_QUERY_GRID
    ),
}
_DIV_CODES = {
    TextDivPolicy.INSET_DOMAIN: TextLayoutPolicyCode.DIV_INSET_DOMAIN,
    TextDivPolicy.AREA_FRACTION: TextLayoutPolicyCode.DIV_AREA_FRACTION,
    TextDivPolicy.COLUMN_COUNT: TextLayoutPolicyCode.DIV_COLUMN_COUNT,
}
_PADDING_CODES = {
    PaddingPolicy.DOMAIN_FRACTION: (
        TextLayoutPolicyCode.PADDING_DOMAIN_FRACTION
    ),
    PaddingPolicy.MAXIMUM_OF_FRACTION_AND_UNITS: (
        TextLayoutPolicyCode.PADDING_MAXIMUM_OF_FRACTION_AND_UNITS
    ),
}


def layout_distribution_from_configuration(
    configuration: Mapping[str, object],
) -> TextLayoutDistribution:
    """Translate explicit JSON vocabulary into the functional policy type."""

    if "config" in configuration:
        nested = configuration["config"]
        if not isinstance(nested, Mapping):
            raise TypeError("text layout config must be a mapping")
        configuration = nested
    policies = []
    for value in configuration["policies"]:
        if not isinstance(value, Mapping):
            raise TypeError("each text layout policy must be a mapping")
        item = value
        area = tuple(float(x) for x in item["text_area_fraction_range"])
        candidate_scales = tuple(float(x) for x in item["candidate_scales"])
        candidate_columns = tuple(
            int(x) for x in item["candidate_column_counts"]
        )
        policies.append(TextLayoutPolicy(
            name=str(item["name"]),
            mass=float(item["mass"]),
            origin=OriginPolicy(str(item["origin"])),
            wrapping=WrappingPolicy(str(item["wrapping"])),
            content=ContentPolicy(str(item["content"])),
            scale=ScalePolicy(str(item["scale"])),
            coordinates=CoordinateBasis(str(item["coordinates"])),
            text_div=TextDivPolicy(str(item["text_div"])),
            padding=PaddingPolicy(str(item["padding"])),
            padding_fraction=float(item["padding_fraction"]),
            padding_units=float(item["padding_units"]),
            line_spacing=float(item["line_spacing"]),
            text_area_fraction_low=area[0],
            text_area_fraction_high=area[1],
            minimum_line_em_count=float(item["minimum_line_em_count"]),
            candidate_scales=candidate_scales,
            candidate_column_counts=candidate_columns,
        ))
    return TextLayoutDistribution(tuple(policies))


def pack_layout_distribution(
    distribution: TextLayoutDistribution,
    *,
    device: torch.device | str,
    integer_dtype: torch.dtype,
    scalar_dtype: torch.dtype,
) -> TextLayoutPolicySlabs:
    """Pack policies once; no per-document Python objects enter preparation."""

    integer_rows = []
    float_rows = []
    scales = []
    scale_offsets = [0]
    column_counts = []
    column_offsets = [0]
    cumulative_mass = 0.0
    total_mass = sum(policy.mass for policy in distribution.policies)
    for policy in distribution.policies:
        cumulative_mass += policy.mass / total_mass
        integer_rows.append((
            int(_ORIGIN_CODES[policy.origin]),
            int(_WRAPPING_CODES[policy.wrapping]),
            int(_CONTENT_CODES[policy.content]),
            int(_SCALE_CODES[policy.scale]),
            int(_COORDINATE_CODES[policy.coordinates]),
            int(_DIV_CODES[policy.text_div]),
            int(_PADDING_CODES[policy.padding]),
        ))
        float_rows.append((
            cumulative_mass,
            policy.padding_fraction,
            policy.padding_units,
            policy.line_spacing,
            policy.text_area_fraction_low,
            policy.text_area_fraction_high,
            policy.minimum_line_em_count,
        ))
        scales.extend(policy.candidate_scales)
        scale_offsets.append(len(scales))
        column_counts.extend(policy.candidate_column_counts)
        column_offsets.append(len(column_counts))
    return TextLayoutPolicySlabs(
        integer_values=torch.tensor(
            integer_rows, dtype=integer_dtype, device=device
        ),
        float_values=torch.tensor(
            float_rows, dtype=scalar_dtype, device=device
        ),
        candidate_scale_values=torch.tensor(
            scales, dtype=scalar_dtype, device=device
        ),
        candidate_scale_offsets=torch.tensor(
            scale_offsets, dtype=integer_dtype, device=device
        ),
        candidate_column_count_values=torch.tensor(
            column_counts, dtype=integer_dtype, device=device
        ),
        candidate_column_count_offsets=torch.tensor(
            column_offsets, dtype=integer_dtype, device=device
        ),
    )


def author_text_scene(
    backend: TextSparseSceneBackend,
    *,
    sample_ids: torch.Tensor,
    policy_ids: torch.Tensor,
    policy_slabs: TextLayoutPolicySlabs,
    record_values: torch.Tensor,
    record_offsets: torch.Tensor,
    glyph_metric_values: torch.Tensor,
    glyph_metric_offsets: torch.Tensor,
    domain_rectangles: torch.Tensor,
    text_div_rectangles: torch.Tensor,
    glyph_ids: torch.Tensor,
    glyph_origins: torch.Tensor,
    glyph_transforms: torch.Tensor,
    document_glyph_offsets: torch.Tensor,
    consumed_record_terminals: torch.Tensor,
    logical_glyph_count: torch.Tensor,
    workspace: object,
    coordinate_one: int,
) -> SparseGlyphScene:
    """Author one complete, immutable scene without a coefficient LOD."""

    backend.sample_domain(
        sample_ids, policy_ids, policy_slabs, domain_rectangles
    )
    backend.sample_text_div(
        sample_ids,
        policy_ids,
        policy_slabs,
        domain_rectangles,
        text_div_rectangles,
    )
    return backend.typeset(
        record_values,
        record_offsets,
        glyph_metric_values,
        glyph_metric_offsets,
        policy_ids,
        policy_slabs,
        domain_rectangles,
        text_div_rectangles,
        glyph_ids,
        glyph_origins,
        glyph_transforms,
        document_glyph_offsets,
        consumed_record_terminals,
        logical_glyph_count,
        workspace,
        coordinate_one,
    )


def query_text_scene_coefficients(
    backend: TextSparseSceneBackend,
    scene: SparseGlyphScene,
    maximum_scale_counts: torch.Tensor,
    workspace: object,
) -> SparseCoefficientScene:
    """Query LOD only after scene authorship; never reflow or drop content."""

    return backend.query_sparse_haar(
        scene, maximum_scale_counts, workspace
    )


__all__ = [
    "ContentPolicy",
    "CoordinateBasis",
    "OriginPolicy",
    "PaddingPolicy",
    "ScalePolicy",
    "SparseCoefficientScene",
    "SparseGlyphScene",
    "TextDivPolicy",
    "TextLayoutDistribution",
    "TextLayoutPolicy",
    "TextLayoutPolicyCode",
    "TextLayoutPolicySlabs",
    "TextSparseSceneBackend",
    "WrappingPolicy",
    "author_text_scene",
    "layout_distribution_from_configuration",
    "pack_layout_distribution",
    "query_text_scene_coefficients",
]
