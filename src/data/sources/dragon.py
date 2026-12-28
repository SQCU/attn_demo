"""Pure-data procedural source and renderer geometry for the dragon-view field."""

from collections.abc import Mapping
import math
from typing import NamedTuple

import torch

from src.data.header import (
    PackedHaarAnalysisSchedule,
    PackedHaarTransform,
    PackedSampledFields,
    packed_haar_analysis_schedule,
    packed_haar_transform,
    packed_haar_transform_document_scalar_counts,
    packed_sampled_field_geometry,
    select_packed_haar_analysis_schedule_documents,
)
from src.data.source_sampling import (
    SPLITMIX64_GAMMA,
    SPLITMIX64_STREAM_GAMMA,
    mix_uint64_scalar,
)
from src.data.task_basis_types import namedtuple_from_exact_mapping
from src.literal_numeric import literal_integer, literal_real

PHI = (1.0 + 5.0**0.5) / 2.0
DRAGON_SHELL_HALF_THICKNESS = 0.10
DRAGON_SHELL_SOFTNESS = 0.022
DRAGON_ROLL_INNER_RADIUS = 0.10
DRAGON_ROLL_OUTER_RADIUS = 0.99
DRAGON_SHEET_HEIGHT = 1.70
DRAGON_ICOSAHEDRON_INRADIUS = 0.7946544722917661
DRAGON_CRINKLE_DISTANCE_SCALE = 0.045
DRAGON_FIELD_RASTER_BLOCK = 256

PARAM_NAMES = (
    "turns",
    "amplitude",
    *(f"quat{index}" for index in range(4)),
    "off",
    "theta",
    "sx",
    "sy",
    "shear",
    "tx",
    "ty",
    *(f"c{index}" for index in range(12)),
    "gphase",
    "gfx",
    "gfy",
)


class UniformDragonParameterInterval(NamedTuple):
    """One source-declared continuous uniform interval."""

    minimum: float
    maximum: float


class DragonSheetParameterLaw(NamedTuple):
    """Continuous per-document Dragon sheet parameter laws."""

    turns: UniformDragonParameterInterval
    amplitude: UniformDragonParameterInterval


class DragonExecutionGeometry(NamedTuple):
    """Identity-independent geometry shared by every Dragon document."""

    crinkle_grid: torch.Tensor
    planes: torch.Tensor
    winding_count: int


class PackedDragonLatticeExecution(NamedTuple):
    """Immutable device operands for one packed ragged raster invocation."""

    block_offsets: torch.Tensor
    document_offsets: torch.Tensor
    heights: torch.Tensor
    widths: torch.Tensor
    block_offset_values: tuple[int, ...]
    document_offset_values: tuple[int, ...]
    document_begin: int
    document_limit: int


class BoundedLogAreaDragonGeometry(NamedTuple):
    """One literal bounded-log-area source sampling case."""

    explicit_shapes: tuple[tuple[int, int], ...]
    minimum_coefficients: int
    maximum_coefficients: int
    minimum_aspect_ratio: float
    maximum_aspect_ratio: float
    dimension_quantum: int


class DragonAcquisitionAuthority(NamedTuple):
    """Immutable operands defining one procedural sampled-field population."""

    dataset_identity: str
    sheet_parameters: DragonSheetParameterLaw
    dragon_curve_order: int
    crinkle_resolution: int
    channels: int
    sampling_seed: int
    scalar_dtype: torch.dtype
    geometry: BoundedLogAreaDragonGeometry


class FixedDragonHaarLevelLaw(NamedTuple):
    """Source-owned fixed hierarchy depth for procedural Dragon documents."""

    levels: int


class DragonSourceConfiguration(NamedTuple):
    """Pure configuration realized before disposable renderer construction."""

    authority: DragonAcquisitionAuthority
    haar: FixedDragonHaarLevelLaw


class DragonExecutionContext(NamedTuple):
    """Disposable renderer state which has no source-identity authority."""

    geometry: DragonExecutionGeometry
    device: torch.device
    dtype: torch.dtype


class DragonSource(NamedTuple):
    """One immutable acquisition authority paired with disposable execution."""

    authority: DragonAcquisitionAuthority
    haar: FixedDragonHaarLevelLaw
    execution: DragonExecutionContext


class DragonHaarDocumentAuthority(NamedTuple):
    """Source identity and geometry of one Dragon Haar document."""

    source_identity: int
    shape: tuple[int, int]
    levels: int


class DragonHaarSourcePlan(NamedTuple):
    """Value-free procedural documents behind the common Haar source plan."""

    documents: tuple[DragonHaarDocumentAuthority, ...]
    source_shapes: torch.Tensor
    analysis_schedule: PackedHaarAnalysisSchedule
    render_execution: PackedDragonLatticeExecution
    parameters: torch.Tensor
    acquisition_byte_counts: torch.Tensor


class _DragonSourceParams(NamedTuple):
    sheet_parameters: DragonSheetParameterLaw
    dragon_curve_order: int
    crinkle_resolution: int
    channels: int
    sampling_seed: int
    dtype: str
    haar: FixedDragonHaarLevelLaw
    geometry: BoundedLogAreaDragonGeometry


def _dragon_uv(*, order: int, device: torch.device) -> torch.Tensor:
    n = (1 << order) - 1
    i = torch.arange(1, n + 1, dtype=torch.int64)
    turns = torch.where(((i // (i & (-i))) % 4) == 1, 1, -1)
    heading = torch.zeros(turns.numel() + 1, dtype=torch.int64)
    heading[1:] = torch.cumsum(turns, dim=0)
    ang = heading.to(torch.float64) * (math.pi / 2.0)
    step = torch.stack((torch.cos(ang), torch.sin(ang)), dim=1)
    pts = torch.zeros(step.shape[0] + 1, 2, dtype=torch.float64)
    pts[1:] = torch.cumsum(step, dim=0)
    points = pts.to(device=device, dtype=torch.float32)
    points = points - points.amin(dim=0)
    return points / points.amax(dim=0).clamp_min(1e-9)


def _dragon_crinkle_grid(
    device: torch.device,
    *,
    resolution: int,
    order: int,
    chunk_size: int = 200_000,
) -> torch.Tensor:
    """Evaluate the shared 2-D Dragon distance functional on its lookup grid."""

    uv = _dragon_uv(order=order, device=device)
    segment_starts = uv[:-1]
    segment_deltas = uv[1:] - segment_starts
    segment_squared_lengths = (
        (segment_deltas * segment_deltas).sum(dim=1).clamp_min(1e-12)
    )
    u, v = torch.meshgrid(
        torch.linspace(0, 1, resolution, device=device),
        torch.linspace(0, 1, resolution, device=device),
        indexing="ij",
    )
    samples = torch.stack((u.flatten(), v.flatten()), dim=1)
    distances = torch.empty(samples.shape[0], device=device)
    for start in range(0, samples.shape[0], chunk_size):
        sample_chunk = samples[start : start + chunk_size]
        from_segment_starts = sample_chunk[:, None, :] - segment_starts[None, :, :]
        fractions = (
            (from_segment_starts * segment_deltas[None, :, :]).sum(dim=2)
            / segment_squared_lengths[None, :]
        ).clamp(0, 1)
        closest = (
            segment_starts[None, :, :]
            + fractions[..., None] * segment_deltas[None, :, :]
        )
        distances[start : start + chunk_size] = (
            (sample_chunk[:, None, :] - closest).norm(dim=2).amin(dim=1)
        )
    return (
        1.0 - 2.0 * (distances / DRAGON_CRINKLE_DISTANCE_SCALE).clamp(0.0, 1.0)
    ).reshape(resolution, resolution)


def _icosahedron_planes(
    device: torch.device,
    *,
    dtype: torch.dtype,
) -> torch.Tensor:
    raw = []
    for s1 in (-1.0, 1.0):
        for s2 in (-1.0, 1.0):
            raw += [(0.0, s1, s2 * PHI), (s1, s2 * PHI, 0.0), (s1 * PHI, 0.0, s2)]
    vertices = torch.tensor(sorted(set(raw)), dtype=torch.float64)
    vertices = vertices / vertices.norm(dim=1, keepdim=True)
    dists = torch.cdist(vertices, vertices)
    edge = dists[dists > 1e-9].min()
    adj = (dists < edge * 1.10) & (dists > 1e-9)
    faces = []
    for i in range(12):
        for j in range(i + 1, 12):
            if not adj[i, j]:
                continue
            for k in range(j + 1, 12):
                if adj[i, k] and adj[j, k]:
                    tri = torch.stack((vertices[i], vertices[j], vertices[k]))
                    normal = torch.cross(tri[1] - tri[0], tri[2] - tri[0], dim=0)
                    faces.append(
                        (i, j, k) if float(normal @ tri.mean(0)) > 0 else (i, k, j)
                    )
    if len(faces) != 20:
        raise RuntimeError(f"expected 20 icosahedron faces, derived {len(faces)}")
    normals = vertices.to(torch.float32)[torch.tensor(faces, dtype=torch.int64)].mean(dim=1)
    return (normals / normals.norm(dim=1, keepdim=True)).to(device=device, dtype=dtype)


def packed_dragon_lattice_execution(
    shapes: tuple[tuple[int, int], ...],
    device: torch.device,
) -> PackedDragonLatticeExecution:
    """Compile the O(document) renderer relation once from planned shapes."""

    block_offsets = [0]
    document_offsets = [0]
    for height, width in shapes:
        count = height * width
        block_offsets.append(
            block_offsets[-1]
            + (count + DRAGON_FIELD_RASTER_BLOCK - 1) // DRAGON_FIELD_RASTER_BLOCK
        )
        document_offsets.append(document_offsets[-1] + count)
    return PackedDragonLatticeExecution(
        block_offsets=torch.tensor(block_offsets, dtype=torch.int64, device=device),
        document_offsets=torch.tensor(document_offsets, dtype=torch.int64, device=device),
        heights=torch.tensor(tuple(height for height, _ in shapes), dtype=torch.int32, device=device),
        widths=torch.tensor(tuple(width for _, width in shapes), dtype=torch.int32, device=device),
        block_offset_values=tuple(block_offsets),
        document_offset_values=tuple(document_offsets),
        document_begin=0,
        document_limit=len(shapes),
    )


def select_packed_dragon_lattice_execution_interval(
    execution: PackedDragonLatticeExecution,
    begin: int,
    limit: int,
) -> PackedDragonLatticeExecution:
    """Slice and rebase a contiguous document interval without replanning."""

    document_count = execution.heights.shape[0]
    match begin, limit:
        case 0, full_limit if full_limit == document_count:
            return execution
        case _:
            pass
    return execution._replace(
        block_offsets=execution.block_offsets[begin : limit + 1],
        document_offsets=execution.document_offsets[begin : limit + 1],
        heights=execution.heights[begin:limit],
        widths=execution.widths[begin:limit],
        document_begin=execution.document_begin + begin,
        document_limit=execution.document_begin + limit,
    )


def dragon_execution_geometry(
    parameter_law: DragonSheetParameterLaw,
    device: torch.device,
    *,
    dragon_curve_order: int,
    crinkle_resolution: int,
    dtype: torch.dtype,
) -> DragonExecutionGeometry:
    """Construct the one shared crinkle/icosahedron renderer product."""

    return DragonExecutionGeometry(
        crinkle_grid=_dragon_crinkle_grid(
            device,
            resolution=crinkle_resolution,
            order=dragon_curve_order,
        ).to(dtype=dtype),
        planes=_icosahedron_planes(device, dtype=dtype),
        winding_count=math.ceil(parameter_law.turns.maximum),
    )


def _uniform_interval_draws(
    interval: UniformDragonParameterInterval,
    draws: torch.Tensor,
) -> torch.Tensor:
    return interval.minimum + (interval.maximum - interval.minimum) * draws


def draw_params(
    count: int,
    parameter_law: DragonSheetParameterLaw,
    seed: int,
) -> torch.Tensor:
    """Draw every continuous scalar defining a Dragon view."""

    generator = torch.Generator().manual_seed(seed)
    sheet_draws = torch.rand(count, 2, generator=generator)
    turns = _uniform_interval_draws(parameter_law.turns, sheet_draws[:, 0])
    amplitudes = _uniform_interval_draws(parameter_law.amplitude, sheet_draws[:, 1])
    quaternion = torch.randn(count, 4, generator=generator)
    offset = 0.5 * torch.rand(count, generator=generator) - 0.25
    angle = 2.0 * torch.pi * torch.rand(count, generator=generator)
    scale = torch.exp(torch.rand(count, 2, generator=generator) * 0.9 - 0.45)
    shear = 0.5 * torch.rand(count, generator=generator) - 0.25
    translation = 0.7 * torch.rand(count, 2, generator=generator) - 0.35
    colors = torch.rand(count, 4, 3, generator=generator)
    phase = 2.0 * torch.pi * torch.rand(count, generator=generator)
    phase_gradient = torch.randn(count, 2, generator=generator)
    return torch.cat(
        (
            turns[:, None],
            amplitudes[:, None],
            quaternion,
            offset[:, None],
            angle[:, None],
            scale,
            shear[:, None],
            translation,
            colors.reshape(count, -1),
            phase[:, None],
            phase_gradient,
        ),
        dim=1,
    )


def _dragon_interval(values: object, scope: str) -> UniformDragonParameterInterval:
    return namedtuple_from_exact_mapping(
        UniformDragonParameterInterval,
        values,
        tag=("sampling", "continuous_uniform_v1"),
        validators={
            "minimum": lambda raw: literal_real(raw, f"dragon minimum {scope}"),
            "maximum": lambda raw: literal_real(raw, f"dragon maximum {scope}"),
        },
        scope=f"dragon {scope} interval",
    )


def _dragon_shapes(values: object) -> tuple[tuple[int, int], ...]:
    if not isinstance(values, list):
        raise TypeError(f"dragon shapes must be a list: {values!r}")
    parsed = []
    for ordinal, shape in enumerate(values):
        match shape:
            case [height_value, width_value]:
                parsed.append((
                    literal_integer(height_value, f"dragon shape {ordinal} height"),
                    literal_integer(width_value, f"dragon shape {ordinal} width"),
                ))
            case malformed:
                raise TypeError(
                    f"dragon shape {ordinal} is not a literal pair: {malformed!r}"
                )
    return tuple(parsed)


def _dragon_dtype(raw: object) -> str:
    if raw == "float32":
        return raw
    raise TypeError(f"unsupported dragon dtype {raw!r}")


def dragon_source_configuration_from_mapping(
    dataset_configuration: Mapping[str, object],
    source_configuration: Mapping[str, object],
) -> DragonSourceConfiguration:
    """Realize the exact procedural Dragon source and its Haar depth law."""

    match dataset_configuration:
        case {"case": "procedural_source_v1", "identity": "procedural_dragon_continuous_sheet_v2", **r} if not r:
            pass
        case malformed:
            raise TypeError(f"unsupported Dragon dataset configuration {malformed!r}")
    match source_configuration:
        case {"case": "procedural_dragon_continuous_sheet_sampled_field_v2", "parameters": Mapping() as config, **r} if not r:
            pass
        case malformed:
            raise TypeError(f"unsupported Dragon source configuration {malformed!r}")

    raw_params = namedtuple_from_exact_mapping(
        _DragonSourceParams,
        config,
        validators={
            "sheet_parameters": lambda raw: namedtuple_from_exact_mapping(
                DragonSheetParameterLaw,
                raw,
                validators={
                    "turns": lambda v: _dragon_interval(v, "turns"),
                    "amplitude": lambda v: _dragon_interval(v, "crinkle amplitude"),
                },
                scope="dragon sheet parameters",
            ),
            "dragon_curve_order": lambda v: literal_integer(v, "Dragon curve order"),
            "crinkle_resolution": lambda v: literal_integer(v, "dragon crinkle resolution"),
            "channels": lambda v: literal_integer(v, "dragon channel count"),
            "sampling_seed": lambda v: literal_integer(v, "dragon sampling seed"),
            "dtype": _dragon_dtype,
            "haar": lambda raw: namedtuple_from_exact_mapping(
                FixedDragonHaarLevelLaw,
                raw,
                validators={"levels": lambda v: literal_integer(v, "Dragon Haar level count")},
                scope="dragon haar law",
            ),
            "geometry": lambda raw: namedtuple_from_exact_mapping(
                BoundedLogAreaDragonGeometry,
                raw,
                tag=("sampling", "bounded_log_area_v1"),
                field_keys={"explicit_shapes": "shapes"},
                validators={
                    "explicit_shapes": _dragon_shapes,
                    "minimum_coefficients": lambda v: literal_integer(v, "dragon minimum coefficient count"),
                    "maximum_coefficients": lambda v: literal_integer(v, "dragon maximum coefficient count"),
                    "minimum_aspect_ratio": lambda v: literal_real(v, "dragon minimum aspect ratio"),
                    "maximum_aspect_ratio": lambda v: literal_real(v, "dragon maximum aspect ratio"),
                    "dimension_quantum": lambda v: literal_integer(v, "dragon dimension quantum"),
                },
                scope="dragon geometry",
            ),
        },
        scope="dragon source case",
    )
    if raw_params.channels != 3:
        raise ValueError(
            f"Dragon sampled fields have exactly three rendered RGB lanes, got {raw_params.channels}"
        )
    if raw_params.haar.levels < 0:
        raise ValueError("Dragon Haar level count must be nonnegative")
    if raw_params.dragon_curve_order < 1:
        raise ValueError("Dragon curve order must be positive")
    turns = raw_params.sheet_parameters.turns
    amplitude = raw_params.sheet_parameters.amplitude
    if not all(math.isfinite(v) for v in (*turns, *amplitude)):
        raise ValueError("Dragon sheet interval endpoints must be finite")
    if not (0.0 < turns.minimum < turns.maximum and 0.0 <= amplitude.minimum < amplitude.maximum):
        raise ValueError(
            "Dragon sheet intervals require positive ordered turns and nonnegative ordered amplitude"
        )
    return DragonSourceConfiguration(
        authority=DragonAcquisitionAuthority(
            dataset_identity="procedural_dragon_continuous_sheet_v2",
            sheet_parameters=raw_params.sheet_parameters,
            dragon_curve_order=raw_params.dragon_curve_order,
            crinkle_resolution=raw_params.crinkle_resolution,
            channels=raw_params.channels,
            sampling_seed=raw_params.sampling_seed,
            scalar_dtype=torch.float32,
            geometry=raw_params.geometry,
        ),
        haar=raw_params.haar,
    )


def open_source(
    configuration: DragonSourceConfiguration,
    *,
    device: torch.device,
) -> DragonSource:
    """Construct disposable renderer state from one pure Dragon product."""

    authority = configuration.authority
    return DragonSource(
        authority=authority,
        haar=configuration.haar,
        execution=DragonExecutionContext(
            geometry=dragon_execution_geometry(
                authority.sheet_parameters,
                device,
                dragon_curve_order=authority.dragon_curve_order,
                crinkle_resolution=authority.crinkle_resolution,
                dtype=authority.scalar_dtype,
            ),
            device=device,
            dtype=authority.scalar_dtype,
        ),
    )


def plan_dragon_haar_source(
    source: DragonSource,
    source_identities: tuple[int, ...],
    *,
    levels: int,
) -> DragonHaarSourcePlan:
    """Resolve document authorities and their sole packed analysis schedule."""

    documents = tuple(
        _dragon_haar_document_authority(source, source_identity, levels)
        for source_identity in source_identities
    )
    shape_values = tuple(document.shape for document in documents)
    shapes = torch.tensor(shape_values, dtype=torch.int64)
    analysis_schedule = packed_haar_analysis_schedule(
        shapes,
        torch.full((len(documents),), levels, dtype=torch.int64),
        source.execution.device,
    )
    return DragonHaarSourcePlan(
        documents=documents,
        source_shapes=shapes,
        analysis_schedule=analysis_schedule,
        render_execution=packed_dragon_lattice_execution(
            shape_values,
            source.execution.device,
        ),
        parameters=_dragon_documents_parameters(source, documents),
        acquisition_byte_counts=(
            packed_haar_transform_document_scalar_counts(analysis_schedule)
            * source.authority.channels
            * source.authority.scalar_dtype.itemsize
        ),
    )


def dragon_document_shape(
    source: DragonSource,
    source_identity: int,
) -> tuple[int, int]:
    """Draw one document shape from the selected pure-data geometry case."""

    match source.authority.geometry:
        case BoundedLogAreaDragonGeometry(explicit_shapes=()) as geometry:
            shape_generator = torch.Generator().manual_seed(
                _stream_seed(source.authority.sampling_seed, source_identity, 0)
            )
            area_draw, aspect_draw = torch.rand(2, generator=shape_generator).tolist()
            log_area = math.log(geometry.minimum_coefficients) + area_draw * math.log(
                geometry.maximum_coefficients / geometry.minimum_coefficients
            )
            log_aspect = math.log(geometry.minimum_aspect_ratio) + aspect_draw * math.log(
                geometry.maximum_aspect_ratio / geometry.minimum_aspect_ratio
            )
            area = math.exp(log_area)
            aspect = math.exp(log_aspect)
            return (
                _quantize_dimension(math.sqrt(area / aspect), geometry.dimension_quantum),
                _quantize_dimension(math.sqrt(area * aspect), geometry.dimension_quantum),
            )
        case BoundedLogAreaDragonGeometry(explicit_shapes=shapes):
            return shapes[int(source_identity) % len(shapes)]


def materialize_dragon_evaluation_sampled_fields(
    source: DragonSource,
    plan: DragonHaarSourcePlan,
    device: torch.device | str,
) -> PackedSampledFields:
    """Evaluate each complete procedural document in its terminal raster domain."""

    target_device = torch.device(device)
    shapes = plan.source_shapes.to(dtype=torch.int64, device=target_device)
    from src.data.dragon_field_triton import sample_packed_lattices

    values = sample_packed_lattices(
        source.execution.geometry,
        plan.parameters,
        plan.render_execution,
    )
    return PackedSampledFields(
        values.to(device=target_device, non_blocking=target_device.type == "cuda"),
        packed_sampled_field_geometry(
            shapes,
            torch.full(
                (len(plan.documents),),
                source.authority.channels,
                dtype=torch.int64,
                device=target_device,
            ),
        ),
    )


def _select_dragon_haar_source_plan_interval(
    plan: DragonHaarSourcePlan,
    document_interval: tuple[int, int],
) -> DragonHaarSourcePlan:
    """Project retained acquisition operands through one contiguous span."""

    begin, limit = document_interval
    match begin, limit:
        case 0, full_limit if full_limit == len(plan.documents):
            return plan
        case _:
            positions = tuple(range(begin, limit))
            return plan._replace(
                documents=plan.documents[begin:limit],
                source_shapes=plan.source_shapes[begin:limit],
                analysis_schedule=select_packed_haar_analysis_schedule_documents(
                    plan.analysis_schedule,
                    positions,
                ),
                render_execution=select_packed_dragon_lattice_execution_interval(
                    plan.render_execution,
                    begin,
                    limit,
                ),
                parameters=plan.parameters[begin:limit],
                acquisition_byte_counts=plan.acquisition_byte_counts[begin:limit],
            )


def acquire_dragon_haar_transform(
    source: DragonSource,
    plan: DragonHaarSourcePlan,
    document_interval: tuple[int, int],
) -> PackedHaarTransform:
    """Acquire and analyze one already-selected document interval once."""

    acquisition_plan = _select_dragon_haar_source_plan_interval(plan, document_interval)
    return packed_haar_transform(
        materialize_dragon_evaluation_sampled_fields(
            source,
            acquisition_plan,
            source.execution.device,
        ),
        acquisition_plan.analysis_schedule,
    )


def _quantize_dimension(value: float, quantum: int) -> int:
    return max(quantum, int(round(value / quantum)) * quantum)


def _dragon_documents_parameters(
    source: DragonSource,
    documents: tuple[DragonHaarDocumentAuthority, ...],
) -> torch.Tensor:
    return torch.cat(
        tuple(
            draw_params(
                1,
                source.authority.sheet_parameters,
                _stream_seed(source.authority.sampling_seed, document.source_identity, 1),
            )
            for document in documents
        ),
    ).to(
        device=source.execution.device,
        dtype=source.execution.dtype,
        non_blocking=source.execution.device.type == "cuda",
    )


def _dragon_haar_document_authority(
    source: DragonSource,
    source_identity: int,
    levels: int,
) -> DragonHaarDocumentAuthority:
    shape = dragon_document_shape(source, source_identity)
    return DragonHaarDocumentAuthority(
        source_identity=source_identity,
        shape=shape,
        levels=levels,
    )


def _stream_seed(base: int, sample_index: int, stream: int) -> int:
    raw = (
        int(base)
        + SPLITMIX64_GAMMA * int(sample_index)
        + SPLITMIX64_STREAM_GAMMA * (int(stream) + 1)
    ) & ((1 << 64) - 1)
    return mix_uint64_scalar(raw) & ((1 << 63) - 1)


__all__ = [
    "BoundedLogAreaDragonGeometry",
    "DRAGON_FIELD_RASTER_BLOCK",
    "DRAGON_ICOSAHEDRON_INRADIUS",
    "DRAGON_ROLL_INNER_RADIUS",
    "DRAGON_ROLL_OUTER_RADIUS",
    "DRAGON_SHEET_HEIGHT",
    "DRAGON_SHELL_HALF_THICKNESS",
    "DRAGON_SHELL_SOFTNESS",
    "DragonAcquisitionAuthority",
    "DragonExecutionContext",
    "DragonExecutionGeometry",
    "DragonHaarDocumentAuthority",
    "DragonHaarSourcePlan",
    "DragonSheetParameterLaw",
    "DragonSource",
    "DragonSourceConfiguration",
    "FixedDragonHaarLevelLaw",
    "PARAM_NAMES",
    "PackedDragonLatticeExecution",
    "UniformDragonParameterInterval",
    "acquire_dragon_haar_transform",
    "dragon_document_shape",
    "dragon_execution_geometry",
    "dragon_source_configuration_from_mapping",
    "draw_params",
    "materialize_dragon_evaluation_sampled_fields",
    "open_source",
    "packed_dragon_lattice_execution",
    "plan_dragon_haar_source",
    "select_packed_dragon_lattice_execution_interval",
]
