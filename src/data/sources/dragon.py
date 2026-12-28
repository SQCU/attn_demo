"""Pure-data procedural source for the continuous dragon-view field."""

import math
from collections.abc import Mapping
from typing import NamedTuple

import torch

from codec.literal_numeric import literal_integer, literal_real
from src.data.sources import dragonviews
from src.data.header import (
    PackedHaarAnalysisSchedule,
    PackedHaarTransform,
    PackedSampledFields,
    mix_uint64,
    packed_haar_analysis_schedule,
    packed_haar_transform,
    packed_haar_transform_document_scalar_counts,
    packed_sampled_field_geometry,
    select_packed_haar_analysis_schedule_documents,
)
from src.data.task_basis_types import namedtuple_from_exact_mapping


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
    sheet_parameters: dragonviews.DragonSheetParameterLaw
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

    geometry: dragonviews.DragonExecutionGeometry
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
    render_execution: dragonviews.PackedDragonLatticeExecution
    parameters: torch.Tensor
    acquisition_byte_counts: torch.Tensor


class _DragonSourceParams(NamedTuple):
    sheet_parameters: dragonviews.DragonSheetParameterLaw
    dragon_curve_order: int
    crinkle_resolution: int
    channels: int
    sampling_seed: int
    dtype: str
    haar: FixedDragonHaarLevelLaw
    geometry: BoundedLogAreaDragonGeometry


def _dragon_interval(values: object, scope: str) -> dragonviews.UniformDragonParameterInterval:
    return namedtuple_from_exact_mapping(
        dragonviews.UniformDragonParameterInterval,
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
                raise TypeError(f"dragon shape {ordinal} is not a literal pair: {malformed!r}")
    return tuple(parsed)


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
                dragonviews.DragonSheetParameterLaw,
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
            "dtype": lambda v: v if v == "float32" else (_ for _ in ()).throw(TypeError(f"unsupported dragon dtype {v!r}")),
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
        raise ValueError(f"Dragon sampled fields have exactly three rendered RGB lanes, got {raw_params.channels}")
    if raw_params.haar.levels < 0:
        raise ValueError("Dragon Haar level count must be nonnegative")
    if raw_params.dragon_curve_order < 1:
        raise ValueError("Dragon curve order must be positive")
    turns = raw_params.sheet_parameters.turns
    amplitude = raw_params.sheet_parameters.amplitude
    if not all(math.isfinite(v) for v in (*turns, *amplitude)):
        raise ValueError("Dragon sheet interval endpoints must be finite")
    if not (0.0 < turns.minimum < turns.maximum and 0.0 <= amplitude.minimum < amplitude.maximum):
        raise ValueError("Dragon sheet intervals require positive ordered turns and nonnegative ordered amplitude")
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
            geometry=dragonviews.dragon_execution_geometry(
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
        torch.full(
            (len(documents),),
            levels,
            dtype=torch.int64,
        ),
        source.execution.device,
    )
    return DragonHaarSourcePlan(
        documents=documents,
        source_shapes=shapes,
        analysis_schedule=analysis_schedule,
        render_execution=dragonviews.packed_dragon_lattice_execution(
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
                _stream_seed(
                    source.authority.sampling_seed,
                    source_identity,
                    0,
                )
            )
            area_draw, aspect_draw = torch.rand(
                2,
                generator=shape_generator,
            ).tolist()
            log_area = math.log(geometry.minimum_coefficients) + area_draw * math.log(
                geometry.maximum_coefficients / geometry.minimum_coefficients
            )
            log_aspect = math.log(
                geometry.minimum_aspect_ratio
            ) + aspect_draw * math.log(
                geometry.maximum_aspect_ratio / geometry.minimum_aspect_ratio
            )
            area = math.exp(log_area)
            aspect = math.exp(log_aspect)
            return (
                _quantize_dimension(
                    math.sqrt(area / aspect),
                    geometry.dimension_quantum,
                ),
                _quantize_dimension(
                    math.sqrt(area * aspect),
                    geometry.dimension_quantum,
                ),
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
    shapes = plan.source_shapes.to(
        dtype=torch.int64,
        device=target_device,
    )
    from src.data.dragon_field_triton import sample_packed_lattices

    values = sample_packed_lattices(
        source.execution.geometry,
        plan.parameters,
        plan.render_execution,
    )
    return PackedSampledFields(
        values.to(
            device=target_device,
            non_blocking=target_device.type == "cuda",
        ),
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
                render_execution=(
                    dragonviews.select_packed_dragon_lattice_execution_interval(
                        plan.render_execution,
                        begin,
                        limit,
                    )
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

    acquisition_plan = _select_dragon_haar_source_plan_interval(
        plan,
        document_interval,
    )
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
            dragonviews.draw_params(
                1,
                source.authority.sheet_parameters,
                _stream_seed(
                    source.authority.sampling_seed,
                    document.source_identity,
                    1,
                ),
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
        + 0x9E3779B97F4A7C15 * int(sample_index)
        + 0xD1B54A32D192ED03 * (int(stream) + 1)
    ) & ((1 << 64) - 1)
    signed = raw if raw < (1 << 63) else raw - (1 << 64)
    return int(mix_uint64(torch.tensor((signed,), dtype=torch.int64))[0]) & ((1 << 63) - 1)
