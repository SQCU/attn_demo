"""Pure-data configuration, opening, and schedules for TinyStories fields."""

from __future__ import annotations

from collections.abc import Mapping
import math
from typing import NamedTuple, TypeAlias

import torch

from codec.literal_numeric import literal_integer, literal_real, literal_string

from .dataset_service import (
    DatasetClient,
    DecodedTensorCache,
    DatasetDescriptor,
    DatasetDiscoveryConfig,
    content_addressed_dataset_descriptor_from_mapping,
    dataset_discovery_config_from_mapping,
    open_dataset_client,
)
from .source_sampling import mix_uint64, unsigned_remainder
from .header import TextHaarTransform
from .text_scene_artifact import (
    TextSceneArtifact,
    TextSceneAuthority,
    lower_text_scene_artifact,
)
from .text_requested_haar import (
    compile_text_haar_analysis_plan,
)
from .text_native_coverage_triton import (
    TextNativeCoverageArena,
    TextNativeCoveragePlan,
    count_authored_text_native_coverage,
    select_text_native_coverage_interval,
)
from .sparse_renderers.text import (
    AuthoredTextScene,
    PackedTextRecords,
    TextAuthoringArena,
    TextSceneAuthoringContext,
    author_text_scene,
)
from .text_sparse_scene import (
    TextLayoutDistribution,
    layout_distribution_from_configuration,
)
from .tinystories_corpus import (
    compile_uniform_tinystories_record_schedule,
    load_tinystories_corpus_artifact,
    TINYSTORIES_DRAW_STREAM_STRIDE,
    TinyStoriesCorpusArtifact,
    TinyStoriesRecordSchedule,
    read_tinystories_records,
)
from .tinystories_glyph_coverage import (
    load_tinystories_glyph_coverage,
)


_UINT64_CARDINALITY = 1 << 64
_UINT64_SIGN_BOUNDARY = 1 << 63


RGB: TypeAlias = tuple[int, int, int]


class TinyStoriesCorpusReference(NamedTuple):
    manifest_blob: str
    mirror_blob: str
    rewrite_blob: str


class TinyStoriesGlyphReference(NamedTuple):
    manifest_blob: str


class OpenDyadicConstantBudgetGeometry(NamedTuple):
    minimum_aspect_ratio: float
    maximum_aspect_ratio: float
    depth_step_probability: float


class TargetCoarsestMinimumLevelLaw(NamedTuple):
    target_coarsest_dimension: int
    minimum_levels: int


class TinyStoriesChromaticPolicy(NamedTuple):
    probability: float
    contrast: float
    delay_pixels: tuple[float, ...]


class SolidTextBackground(NamedTuple):
    mass: float
    rgb: tuple[RGB, ...]


class TinyStoriesSourceConfiguration(NamedTuple):
    dataset: DatasetDescriptor
    discovery: DatasetDiscoveryConfig
    corpus: TinyStoriesCorpusReference
    glyphs: TinyStoriesGlyphReference
    sampling_seed: int
    layout_distribution: TextLayoutDistribution
    geometry: OpenDyadicConstantBudgetGeometry
    query_depth: TargetCoarsestMinimumLevelLaw
    foreground_rgb: tuple[RGB, ...]
    chromatic: TinyStoriesChromaticPolicy
    background: SolidTextBackground


class TinyStoriesSource(NamedTuple):
    configuration: TinyStoriesSourceConfiguration
    dataset: DatasetClient
    corpus: TinyStoriesCorpusArtifact
    scene_artifact: TextSceneArtifact
    authoring_arena: TextAuthoringArena
    coverage_arena: TextNativeCoverageArena
    acquisition: TinyStoriesAcquisitionWorkspace
    decoded_cache: DecodedTensorCache


class TinyStoriesAuthoredSceneSchedule(NamedTuple):
    """Resolution-independent authored scene identity and fixed scene domain."""

    sample_ids: torch.Tensor
    scene_sizes: torch.Tensor


class TinyStoriesQueryGridSchedule(NamedTuple):
    """A later sampling grid and the hierarchy depth that grid requests."""

    query_grid_sizes: torch.Tensor
    query_depths: torch.Tensor


class TinyStoriesGeometrySchedule(NamedTuple):
    """Authored domain plus its historically equal initial query grid.

    The open-dyadic source initially queries at ``scene_sizes``.  Separate
    products preserve that equality without making later query-grid changes
    redefine the already-authored scene domain.
    """

    authored_scene: TinyStoriesAuthoredSceneSchedule
    initial_query: TinyStoriesQueryGridSchedule


class TinyStoriesSourceSchedule(NamedTuple):
    """Aligned immutable record and open-dyadic geometry products."""

    records: TinyStoriesRecordSchedule
    geometry: TinyStoriesGeometrySchedule


class TinyStoriesHaarSourcePlan(NamedTuple):
    """Value-free schedule behind the common Haar row layout."""

    schedule: TinyStoriesSourceSchedule
    acquisition_byte_counts: torch.Tensor


class TinyStoriesAcquisitionWorkspace:
    """The active selected schedule's authored scene and counted coverage."""

    def __init__(self) -> None:
        self.plan: TinyStoriesHaarSourcePlan | None = None
        self.scene: AuthoredTextScene | None = None
        self.coverage: TextNativeCoveragePlan | None = None

    def prepare(
        self,
        source: TinyStoriesSource,
        plan: TinyStoriesHaarSourcePlan,
        device: torch.device,
    ) -> None:
        if self.plan is plan:
            return
        self.plan = None
        self.scene = _author_tinystories_text(source, plan.schedule, device)
        self.coverage = count_authored_text_native_coverage(
            self.scene, source.scene_artifact, source.coverage_arena,
        )
        self.plan = plan


def prepare_tinystories_haar_acquisition(
    source: TinyStoriesSource,
    plan: TinyStoriesHaarSourcePlan,
    device: torch.device,
    byte_capacity: int,
) -> torch.Tensor:
    """Bind actual native work after selection and one packed scene authoring."""

    source.acquisition.prepare(source, plan, device)
    offsets = torch.tensor(source.acquisition.coverage.document_candidate_offsets, dtype=torch.int64)
    arena = source.coverage_arena
    authoring = source.authoring_arena
    retained_bytes = sum(
        field.numel() * field.element_size()
        for field in (
            authoring.integer_values, authoring.integer_offsets,
            *authoring.layout.storage,
            arena.glyph_offsets, arena.glyph_candidate_counts,
            arena.glyph_candidate_prefix,
        )
    ) + 16 * plan.schedule.records.sample_ids.shape[0]
    capacity = arena.bind_working_set_capacity(
        source.acquisition.scene.integer_values,
        max(byte_capacity - retained_bytes, 1),
    )
    # Lift occurrence capacity into the shared byte partition's units. The
    # ceiling makes every admitted interval fit the realized native capacity.
    return torch.div(
        offsets.diff() * byte_capacity + capacity - 1,
        capacity,
        rounding_mode="floor",
    )


def _rgb(value: object, scope: str) -> RGB:
    match value:
        case [red_value, green_value, blue_value]:
            rgb = tuple(
                literal_integer(channel, f"{scope} channel")
                for channel in (red_value, green_value, blue_value)
            )
        case malformed:
            raise TypeError(f"{scope} is not an RGB triple: {malformed!r}")
    if any(channel < 0 or channel > 255 for channel in rgb):
        raise ValueError(f"{scope} channels must lie in [0, 255]: {rgb!r}")
    return rgb


def _rgb_population(values: object, scope: str) -> tuple[RGB, ...]:
    match values:
        case list() as colors:
            result = tuple(
                _rgb(color, f"{scope} {ordinal}")
                for ordinal, color in enumerate(colors)
            )
        case malformed:
            raise TypeError(f"{scope} is not an RGB population: {malformed!r}")
    if not result:
        raise ValueError(f"{scope} must be nonempty")
    return result


def _positive_real(value: object, scope: str) -> float:
    result = literal_real(value, scope)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{scope} must be finite and positive")
    return result


def _background_case(values: object) -> SolidTextBackground:
    match values:
        case {
            "case": "solid_v1",
            "mass": mass_value,
            "rgb": rgb_values,
            **remaining,
        } if not remaining:
            return SolidTextBackground(
                _positive_real(mass_value, "solid background mass"),
                _rgb_population(rgb_values, "solid background RGB"),
            )
        case malformed:
            raise TypeError(f"unsupported TinyStories background case {malformed!r}")


def _geometry_from_mapping(values: object) -> OpenDyadicConstantBudgetGeometry:
    match values:
        case {
            "case": "open_dyadic_constant_budget_v1",
            "minimum_aspect_ratio": minimum_value,
            "maximum_aspect_ratio": maximum_value,
            "depth_step_probability": probability_value,
            **remaining,
        } if not remaining:
            geometry = OpenDyadicConstantBudgetGeometry(
                literal_real(minimum_value, "minimum aspect ratio"),
                literal_real(maximum_value, "maximum aspect ratio"),
                literal_real(probability_value, "depth-step probability"),
            )
        case malformed:
            raise TypeError(f"unsupported TinyStories geometry {malformed!r}")
    if not (
        math.isfinite(geometry.minimum_aspect_ratio)
        and math.isfinite(geometry.maximum_aspect_ratio)
        and 0.0
        < geometry.minimum_aspect_ratio
        <= geometry.maximum_aspect_ratio
        and 0.0 <= geometry.depth_step_probability < 1.0
    ):
        raise ValueError("TinyStories open-dyadic geometry operands are invalid")
    return geometry


def _query_depth_from_mapping(values: object) -> TargetCoarsestMinimumLevelLaw:
    match values:
        case {
            "case": "target_coarsest_minimum_levels_v1",
            "target_coarsest_dimension": target_value,
            "minimum_levels": minimum_value,
            **remaining,
        } if not remaining:
            law = TargetCoarsestMinimumLevelLaw(
                literal_integer(target_value, "target coarsest dimension"),
                literal_integer(minimum_value, "minimum level count"),
            )
        case malformed:
            raise TypeError(f"unsupported TinyStories query-depth law {malformed!r}")
    if law.target_coarsest_dimension <= 0 or law.minimum_levels < 0:
        raise ValueError("TinyStories query-depth operands are invalid")
    return law


def _chromatic_from_mapping(values: object) -> TinyStoriesChromaticPolicy:
    match values:
        case {
            "probability": probability_value,
            "contrast": contrast_value,
            "delay_pixels": list() as delay_values,
            **remaining,
        } if not remaining:
            policy = TinyStoriesChromaticPolicy(
                literal_real(probability_value, "chromatic probability"),
                literal_real(contrast_value, "chromatic contrast"),
                tuple(
                    literal_real(value, "chromatic delay")
                    for value in delay_values
                ),
            )
        case malformed:
            raise TypeError(f"unsupported TinyStories chromatic policy {malformed!r}")
    if (
        not 0.0 <= policy.probability <= 1.0
        or not math.isfinite(policy.contrast)
        or policy.contrast <= 0.0
        or any(not math.isfinite(value) or value <= 0.0 for value in policy.delay_pixels)
        or (policy.probability > 0.0 and not policy.delay_pixels)
    ):
        raise ValueError("TinyStories chromatic operands are invalid")
    return policy


def tinystories_source_configuration_from_mapping(
    dataset_values: Mapping[str, object],
    source_values: Mapping[str, object],
) -> TinyStoriesSourceConfiguration:
    """Realize the sole pure-data TinyStories source configuration."""

    match source_values:
        case {
            "case": "tinystories_text_source_v1",
            "discovery": Mapping() as discovery_values,
            "corpus": {
                "manifest_blob": str() as corpus_manifest_blob,
                "mirror_blob": str() as mirror_blob,
                "rewrite_blob": str() as rewrite_blob,
                **corpus_remaining,
            },
            "glyphs": {
                "manifest_blob": str() as glyph_manifest_blob,
                **glyph_remaining,
            },
            "sampling_seed": sampling_seed_value,
            "layout": Mapping() as layout_values,
            "geometry": geometry_values,
            "query_depth": query_depth_values,
            "foreground_rgb": foreground_values,
            "chromatic": chromatic_values,
            "background": background_value,
            **remaining,
        } if not remaining and not corpus_remaining and not glyph_remaining:
            pass
        case malformed:
            raise TypeError(f"unsupported TinyStories source configuration {malformed!r}")
    match layout_values:
        case {"policies": list(), **layout_remaining} if not layout_remaining:
            layout = layout_distribution_from_configuration(layout_values)
        case malformed:
            raise TypeError(f"unsupported TinyStories layout distribution {malformed!r}")
    if (
        not layout.policies
        or any(
            not math.isfinite(policy.mass) or policy.mass <= 0.0
            for policy in layout.policies
        )
        or len({policy.name for policy in layout.policies})
        != len(layout.policies)
    ):
        raise ValueError("TinyStories layout policies require unique names and mass")
    return TinyStoriesSourceConfiguration(
        dataset=content_addressed_dataset_descriptor_from_mapping(dataset_values),
        discovery=dataset_discovery_config_from_mapping(discovery_values),
        corpus=TinyStoriesCorpusReference(
            literal_string(corpus_manifest_blob, "corpus manifest blob"),
            literal_string(mirror_blob, "mirror corpus blob"),
            literal_string(rewrite_blob, "rewrite corpus blob"),
        ),
        glyphs=TinyStoriesGlyphReference(
            literal_string(glyph_manifest_blob, "glyph manifest blob")
        ),
        sampling_seed=literal_integer(
            sampling_seed_value,
            "TinyStories sampling seed",
        ),
        layout_distribution=layout,
        geometry=_geometry_from_mapping(geometry_values),
        query_depth=_query_depth_from_mapping(query_depth_values),
        foreground_rgb=_rgb_population(
            foreground_values,
            "TinyStories foreground RGB",
        ),
        chromatic=_chromatic_from_mapping(chromatic_values),
        background=_background_case(background_value),
    )


def open_tinystories_source(
    configuration: TinyStoriesSourceConfiguration,
    decoded_cache: DecodedTensorCache,
    *,
    pin_memory: bool,
    device: torch.device,
) -> TinyStoriesSource:
    """Open one dataset client and acquire each immutable artifact once."""

    dataset = open_dataset_client(
        configuration.dataset,
        configuration.discovery,
    )
    corpus = load_tinystories_corpus_artifact(
        dataset,
        configuration.corpus.manifest_blob,
        mirror_blob=configuration.corpus.mirror_blob,
        rewrite_blob=configuration.corpus.rewrite_blob,
        pin_memory=pin_memory,
    )
    glyphs = load_tinystories_glyph_coverage(
        dataset,
        configuration.glyphs.manifest_blob,
        pin_memory=pin_memory,
    )
    scene_artifact = lower_text_scene_artifact(
        device,
        TextSceneAuthority(
            glyphs=glyphs,
            layout_distribution=configuration.layout_distribution,
            foreground_rgb=torch.tensor(
                configuration.foreground_rgb,
                dtype=torch.int64,
            ),
            chromatic_delay_pixels=torch.tensor(
                configuration.chromatic.delay_pixels,
                dtype=torch.float32,
            ),
            chromatic_probability=configuration.chromatic.probability,
            chromatic_contrast=configuration.chromatic.contrast,
        ),
    )
    return TinyStoriesSource(
        configuration,
        dataset,
        corpus,
        scene_artifact,
        TextAuthoringArena(),
        TextNativeCoverageArena(),
        TinyStoriesAcquisitionWorkspace(),
        decoded_cache,
    )


def _unsigned_less_than(values: torch.Tensor, threshold: int) -> torch.Tensor:
    if threshold == 0:
        return torch.zeros_like(values, dtype=torch.bool)
    if threshold < _UINT64_SIGN_BOUNDARY:
        return values.ge(0) & values.lt(threshold)
    if threshold == _UINT64_SIGN_BOUNDARY:
        return values.ge(0)
    return values.ge(0) | values.lt(threshold - _UINT64_CARDINALITY)


def _source_draws(
    sample_ids: torch.Tensor,
    sampling_seed: int,
    stream_ordinals: torch.Tensor,
) -> torch.Tensor:
    return mix_uint64(
        sample_ids
        ^ sample_ids.new_tensor(sampling_seed)
        ^ stream_ordinals * TINYSTORIES_DRAW_STREAM_STRIDE
    )


def _positive_int64_bit_lengths(values: torch.Tensor) -> torch.Tensor:
    """Count positive int64 magnitude bits in six batched partition steps."""

    remaining = values
    lengths = torch.zeros_like(values)
    for shift in (32, 16, 8, 4, 2, 1):
        upper = remaining.ge(1 << shift)
        lengths += upper.to(torch.int64) * shift
        remaining = torch.where(
            upper,
            torch.bitwise_right_shift(remaining, shift),
            remaining,
        )
    return lengths + remaining.gt(0).to(torch.int64)


def tinystories_query_depths(
    query_grid_sizes: torch.Tensor,
    law: TargetCoarsestMinimumLevelLaw,
) -> torch.Tensor:
    """Apply the historical target-coarsest/minimum-level integer law."""

    match (
        query_grid_sizes.device.type,
        query_grid_sizes.dtype,
        query_grid_sizes.ndim,
    ):
        case ("cpu", torch.int64, 2) if query_grid_sizes.shape[1] == 2:
            pass
        case malformed:
            raise TypeError(
                f"TinyStories query depths require CPU int64 [N,2], got {malformed!r}"
            )
    if bool(torch.any(query_grid_sizes <= 0)):
        raise ValueError("TinyStories query-grid dimensions must be positive")
    coarsest_extents = torch.div(
        query_grid_sizes.amax(dim=1) + law.target_coarsest_dimension - 1,
        law.target_coarsest_dimension,
        rounding_mode="floor",
    )
    sampled_levels = _positive_int64_bit_lengths(
        coarsest_extents - 1,
    )
    return sampled_levels.clamp_min(law.minimum_levels)


def compile_tinystories_geometry_schedule(
    sample_ids: torch.Tensor,
    configuration: TinyStoriesSourceConfiguration,
) -> TinyStoriesGeometrySchedule:
    """Draw the historical open-dyadic constant-budget image geometry."""

    match (sample_ids.device.type, sample_ids.dtype):
        case ("cpu", torch.int64):
            pass
        case malformed:
            raise TypeError(
                f"TinyStories geometry requires CPU int64 identities, got {malformed!r}"
            )
    law = configuration.query_depth
    flat = sample_ids.reshape(-1)
    geometry = configuration.geometry
    threshold = int(geometry.depth_step_probability * _UINT64_CARDINALITY)
    steps = torch.zeros_like(flat)
    active = torch.ones_like(flat, dtype=torch.bool)
    while bool(torch.any(active)):
        draws = _source_draws(flat, configuration.sampling_seed, steps)
        active = active & _unsigned_less_than(draws, threshold)
        steps += active.to(torch.int64)
    sampled_levels = steps + law.minimum_levels
    aspect_draws = _source_draws(
        flat,
        configuration.sampling_seed,
        steps + 1,
    )
    log_minimum = math.log(geometry.minimum_aspect_ratio)
    log_extent = math.log(
        geometry.maximum_aspect_ratio / geometry.minimum_aspect_ratio
    )
    unsigned_aspect_draws = torch.where(
        aspect_draws.ge(0),
        aspect_draws.to(torch.float64),
        aspect_draws.to(torch.float64) + float(_UINT64_CARDINALITY),
    )
    aspects = torch.exp(
        log_minimum
        + unsigned_aspect_draws / float(_UINT64_CARDINALITY) * log_extent
    )
    symmetric_aspects = torch.maximum(aspects, aspects.reciprocal())
    levels = sampled_levels + torch.round(
        torch.log2(symmetric_aspects) * 0.5
    ).to(torch.int64)
    wide = aspects.ge(1.0)
    target = aspects.new_full(aspects.shape, law.target_coarsest_dimension)
    root_heights = torch.where(
        wide,
        torch.round(target / aspects).clamp_min(1.0),
        target,
    ).to(torch.int64)
    root_widths = torch.where(
        wide,
        target,
        torch.round(target * aspects).clamp_min(1.0),
    ).to(torch.int64)
    scene_sizes = torch.stack((
        torch.bitwise_left_shift(root_heights, levels),
        torch.bitwise_left_shift(root_widths, levels),
    ), dim=1)
    initial_query_grid_sizes = scene_sizes.clone()
    return TinyStoriesGeometrySchedule(
        authored_scene=TinyStoriesAuthoredSceneSchedule(flat, scene_sizes),
        initial_query=TinyStoriesQueryGridSchedule(
            query_grid_sizes=initial_query_grid_sizes,
            query_depths=tinystories_query_depths(
                initial_query_grid_sizes,
                law,
            ),
        ),
    )


def tinystories_solid_background_rgb(
    sample_ids: torch.Tensor,
    configuration: TinyStoriesSourceConfiguration,
    device: torch.device,
) -> torch.Tensor:
    """Select the historical stream-7 solid color for every document."""

    flat = sample_ids.to(device="cpu", dtype=torch.int64).reshape(-1)
    draws = _source_draws(
        flat,
        configuration.sampling_seed,
        torch.full_like(flat, 7),
    )
    colors = torch.tensor(configuration.background.rgb, dtype=torch.uint8)
    positions = unsigned_remainder(
        draws,
        torch.full_like(draws, colors.shape[0]),
    )
    return colors.index_select(0, positions).to(device=device, non_blocking=True)


def compile_tinystories_source_schedule(
    source: TinyStoriesSource,
    sample_ids: torch.Tensor,
) -> TinyStoriesSourceSchedule:
    """Compile record and geometry identities without rendering either."""

    return TinyStoriesSourceSchedule(
        compile_uniform_tinystories_record_schedule(
            sample_ids,
            source.corpus,
            sampling_seed=source.configuration.sampling_seed,
        ),
        compile_tinystories_geometry_schedule(
            sample_ids,
            source.configuration,
        ),
    )


def plan_tinystories_haar_source(
    source: TinyStoriesSource,
    sample_ids: torch.Tensor,
) -> TinyStoriesHaarSourcePlan:
    """Plan source identity and coefficient geometry without reading values."""

    schedule = compile_tinystories_source_schedule(source, sample_ids)
    record_byte_counts = (
        schedule.records.byte_stops - schedule.records.byte_starts
    ).to(torch.int64)
    return TinyStoriesHaarSourcePlan(
        schedule,
        # Compact record/layout storage. Native coverage is counted after
        # selection, before its independent physical allocation is bound.
        4096 + 64 * record_byte_counts,
    )


def _select_tinystories_source_schedule_interval(
    schedule: TinyStoriesSourceSchedule,
    begin: int,
    limit: int,
) -> TinyStoriesSourceSchedule:
    """Slice every aligned acquisition operand by its planned interval."""

    documents = slice(begin, limit)
    records = schedule.records._make(
        field[documents] for field in schedule.records
    )
    authored_scene = schedule.geometry.authored_scene._make(
        field[documents] for field in schedule.geometry.authored_scene
    )
    initial_query = schedule.geometry.initial_query._make(
        field[documents] for field in schedule.geometry.initial_query
    )
    return schedule._replace(
        records=records,
        geometry=schedule.geometry._replace(
            authored_scene=authored_scene,
            initial_query=initial_query,
        ),
    )


def _author_tinystories_text(
    source: TinyStoriesSource,
    schedule: TinyStoriesSourceSchedule,
    device: torch.device,
) -> AuthoredTextScene:
    """Read and author text after the shared coefficient selection."""

    selected = read_tinystories_records(
        source.dataset,
        source.corpus,
        schedule.records,
        source.decoded_cache,
        pin_memory=device.type == "cuda",
    )
    record_values = selected.values.to(
        device=device,
        non_blocking=device.type == "cuda",
    )
    record_offsets = selected.offsets.to(
        device=device,
        non_blocking=device.type == "cuda",
    )
    records = PackedTextRecords(
        values=record_values,
        offsets=record_offsets,
        source_identities=schedule.records.sample_ids.to(
            device=device,
            non_blocking=device.type == "cuda",
        ),
        scene_sizes=schedule.geometry.authored_scene.scene_sizes.to(
            device=device,
            non_blocking=device.type == "cuda",
        ),
    )
    scene, workspace = source.authoring_arena.prepare(
        selected.offsets,
        device,
    )
    author_text_scene(
        records,
        TextSceneAuthoringContext(
            source.scene_artifact,
            workspace,
            source.configuration.sampling_seed,
        ),
        scene,
    )
    return scene


def acquire_tinystories_haar_transform(
    source: TinyStoriesSource,
    plan: TinyStoriesHaarSourcePlan,
    document_interval: tuple[int, int],
    device: torch.device,
) -> TextHaarTransform:
    """Author and analyze one selected coefficient-native interval once."""

    begin, limit = document_interval
    match begin, limit:
        case 0, full_limit if full_limit == (
            plan.schedule.records.sample_ids.shape[0]
        ):
            acquisition_schedule = plan.schedule
        case _:
            acquisition_schedule = _select_tinystories_source_schedule_interval(
                plan.schedule,
                begin,
                limit,
            )
    source.acquisition.prepare(source, plan, device)
    scene = source.acquisition.scene._replace(
        integer_offsets=source.acquisition.scene.integer_offsets[begin:limit + 1],
    )
    coverage = select_text_native_coverage_interval(
        source.acquisition.coverage, begin, limit,
    )
    query = acquisition_schedule.geometry.initial_query
    analysis = compile_text_haar_analysis_plan(
        scene,
        source.scene_artifact,
        query.query_grid_sizes.to(
            device=device,
            non_blocking=device.type == "cuda",
        ),
        query.query_depths.to(
            device=device,
            non_blocking=device.type == "cuda",
        ),
        source.coverage_arena,
        coverage,
    )
    return TextHaarTransform(
        scene,
        analysis,
        tinystories_solid_background_rgb(
            acquisition_schedule.records.sample_ids,
            source.configuration,
            device,
        ),
    )


__all__ = [
    "prepare_tinystories_haar_acquisition",
    "acquire_tinystories_haar_transform",
    "compile_tinystories_geometry_schedule",
    "compile_tinystories_source_schedule",
    "OpenDyadicConstantBudgetGeometry",
    "open_tinystories_source",
    "plan_tinystories_haar_source",
    "SolidTextBackground",
    "TargetCoarsestMinimumLevelLaw",
    "tinystories_solid_background_rgb",
    "tinystories_query_depths",
    "tinystories_source_configuration_from_mapping",
    "TinyStoriesAuthoredSceneSchedule",
    "TinyStoriesChromaticPolicy",
    "TinyStoriesCorpusReference",
    "TinyStoriesGeometrySchedule",
    "TinyStoriesHaarSourcePlan",
    "TinyStoriesGlyphReference",
    "TinyStoriesQueryGridSchedule",
    "TinyStoriesSource",
    "TinyStoriesSourceConfiguration",
    "TinyStoriesSourceSchedule",
]
