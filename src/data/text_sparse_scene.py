"""Layout-policy products for immutable sparse text scenes.

``author_text_scene`` owns complete-content layout and its glyph BVH. Later
query geometry is independent: native glyph cells produce explicit shared Haar
addresses and selected rectangle/address incidences without re-typesetting.
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import IntEnum, StrEnum
from typing import NamedTuple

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


from .tinystories_glyph_coverage import PackedGlyphCoverageSlabs


class TextSceneAuthority(NamedTuple):
    """Pure glyph/layout/chromatic operands; background is a separate case."""

    glyphs: PackedGlyphCoverageSlabs
    layout_distribution: TextLayoutDistribution
    foreground_rgb: torch.Tensor
    chromatic_delay_pixels: torch.Tensor
    chromatic_probability: float
    chromatic_contrast: float


class TextSceneArtifact(NamedTuple):
    font_sizes: torch.Tensor
    glyph_advances_q6: torch.Tensor
    pair_advances_q6: torch.Tensor
    glyph_phase_boxes: torch.Tensor
    glyph_phase_coverage_offsets: torch.Tensor
    coverage_y: torch.Tensor
    coverage_x: torch.Tensor
    coverage_alpha: torch.Tensor
    foreground_rgb: torch.Tensor
    descending_size_order: torch.Tensor
    policy_integers: torch.Tensor
    policy_floats: torch.Tensor
    candidate_scales: torch.Tensor
    candidate_scale_offsets: torch.Tensor
    chromatic_delays: torch.Tensor
    chromatic_probability: torch.Tensor
    chromatic_contrast: torch.Tensor


def lower_text_scene_artifact(
    device: torch.device,
    source: TextSceneAuthority,
) -> TextSceneArtifact:
    """Lower glyph coverage and layout policy into named device operands."""

    policies = pack_layout_distribution(
        source.layout_distribution,
        device="cpu",
        integer_dtype=torch.int64,
        scalar_dtype=torch.float32,
    )
    glyphs = source.glyphs
    font_sizes = glyphs.font_sizes.reshape(-1)
    font_size_values = font_sizes.tolist()
    descending_size_order = torch.tensor(
        sorted(
            range(len(font_size_values)),
            key=lambda index: (-font_size_values[index], index),
        ),
        dtype=torch.int64,
    )
    phase_boxes = glyphs.glyph_phase_boxes.reshape(-1, 6).to(torch.int64)
    coverage_offsets = glyphs.glyph_phase_coverage_offsets.reshape(-1).to(
        torch.int64
    )
    return TextSceneArtifact(
        font_sizes=font_sizes.to(device, dtype=torch.int64, non_blocking=True),
        glyph_advances_q6=(
            glyphs.glyph_advances_q6.reshape(-1).to(torch.int64)
        ).to(device, non_blocking=True),
        pair_advances_q6=(
            glyphs.pair_advances_q6.reshape(-1).to(torch.int64)
        ).to(device, non_blocking=True),
        glyph_phase_boxes=phase_boxes.to(device, non_blocking=True),
        glyph_phase_coverage_offsets=coverage_offsets.to(
            device, non_blocking=True
        ),
        coverage_y=glyphs.coverage_y.reshape(-1).to(device, non_blocking=True),
        coverage_x=glyphs.coverage_x.reshape(-1).to(device, non_blocking=True),
        coverage_alpha=glyphs.coverage_alpha.reshape(-1).to(
            device, non_blocking=True
        ),
        foreground_rgb=(
            source.foreground_rgb.reshape(-1, 3).to(torch.int64)
        ).to(device, non_blocking=True),
        descending_size_order=descending_size_order.to(device, non_blocking=True),
        policy_integers=policies.integer_values.to(device, non_blocking=True),
        policy_floats=policies.float_values.to(device, non_blocking=True),
        candidate_scales=policies.candidate_scale_values.to(
            device, non_blocking=True
        ),
        candidate_scale_offsets=(
            policies.candidate_scale_offsets
        ).to(device, non_blocking=True),
        chromatic_delays=(
            source.chromatic_delay_pixels.to(torch.float32)
        ).to(device, non_blocking=True),
        chromatic_probability=torch.tensor(
            (source.chromatic_probability,),
            dtype=torch.float32,
            device=device,
        ),
        chromatic_contrast=torch.tensor(
            (source.chromatic_contrast,),
            dtype=torch.float32,
            device=device,
        ),
    )


__all__ = [
    "ContentPolicy",
    "CoordinateBasis",
    "OriginPolicy",
    "PaddingPolicy",
    "ScalePolicy",
    "TextDivPolicy",
    "TextLayoutDistribution",
    "TextLayoutPolicy",
    "TextLayoutPolicyCode",
    "TextLayoutPolicySlabs",
    "TextSceneArtifact",
    "TextSceneAuthority",
    "WrappingPolicy",
    "layout_distribution_from_configuration",
    "lower_text_scene_artifact",
    "pack_layout_distribution",
]
