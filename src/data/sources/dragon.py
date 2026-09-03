"""Pure-data procedural source for the continuous dragon-view field."""

import math
from collections.abc import Mapping
from itertools import accumulate
from typing import NamedTuple

import torch

from codec.literal_numeric import literal_integer, literal_real
from src.data.sources import dragonviews
from src.data.header import (
    analyze_requested_haar_sampled_fields,
    HaarTaskBasisValueRequest,
    PackedSampledFields,
    packed_haar_analysis_schedule,
    packed_sampled_field_geometry,
    PackedHaarAnalysisSchedule,
    select_packed_haar_analysis_schedule_documents,
)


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
    maximum_sampling_points_per_call: int


class DragonExecutionContext(NamedTuple):
    """Disposable renderer state which has no source-identity authority."""

    geometry: dragonviews.DragonExecutionGeometry
    maximum_sampling_points_per_call: int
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
    """Aligned procedural documents behind the common Haar source plan."""

    documents: tuple[DragonHaarDocumentAuthority, ...]
    source_shapes: torch.Tensor
    analysis_schedule: PackedHaarAnalysisSchedule


def dragon_source_configuration_from_mapping(
    dataset_configuration: Mapping[str, object],
    source_configuration: Mapping[str, object],
) -> DragonSourceConfiguration:
    """Realize the exact procedural Dragon source and its Haar depth law."""

    match dataset_configuration:
        case {
            "case": "procedural_source_v1",
            "identity": "procedural_dragon_continuous_sheet_v2",
            **remaining,
        } if not remaining:
            pass
        case malformed:
            raise TypeError(
                f"unsupported Dragon dataset configuration {malformed!r}"
            )
    match source_configuration:
        case {
            "case": "procedural_dragon_continuous_sheet_sampled_field_v2",
            "parameters": Mapping() as config,
            **remaining,
        } if not remaining:
            pass
        case malformed:
            raise TypeError(
                f"unsupported Dragon source configuration {malformed!r}"
            )
    match config:
        case {
            "sheet_parameters": {
                "turns": {
                    "sampling": "continuous_uniform_v1",
                    "minimum": minimum_turns_value,
                    "maximum": maximum_turns_value,
                    **turns_remaining,
                },
                "amplitude": {
                    "sampling": "continuous_uniform_v1",
                    "minimum": minimum_amplitude_value,
                    "maximum": maximum_amplitude_value,
                    **amplitude_remaining,
                },
                **sheet_remaining,
            },
            "dragon_curve_order": dragon_curve_order_value,
            "crinkle_resolution": crinkle_resolution_value,
            "maximum_sampling_points_per_call": maximum_points_value,
            "channels": channels_value,
            "sampling_seed": sampling_seed_value,
            "dtype": "float32",
            "haar": {
                "levels": levels_value,
                **haar_remaining,
            },
            "geometry": {
                "sampling": "bounded_log_area_v1",
                "shapes": list() as shape_values,
                "minimum_coefficients": minimum_coefficients_value,
                "maximum_coefficients": maximum_coefficients_value,
                "minimum_aspect_ratio": minimum_aspect_ratio_value,
                "maximum_aspect_ratio": maximum_aspect_ratio_value,
                "dimension_quantum": dimension_quantum_value,
                **geometry_remaining,
            },
            **remaining,
        }:
            match (
                tuple(remaining),
                tuple(sheet_remaining),
                tuple(turns_remaining),
                tuple(amplitude_remaining),
                tuple(haar_remaining),
                tuple(geometry_remaining),
            ):
                case (), (), (), (), (), ():
                    pass
                case unsupported:
                    raise TypeError(
                        f"unsupported dragon source operands {unsupported!r}"
                    )
        case unsupported:
            raise TypeError(f"unsupported dragon source case {unsupported!r}")

    minimum_turns = literal_real(minimum_turns_value, "dragon minimum turns")
    maximum_turns = literal_real(maximum_turns_value, "dragon maximum turns")
    minimum_amplitude = literal_real(
        minimum_amplitude_value,
        "dragon minimum crinkle amplitude",
    )
    maximum_amplitude = literal_real(
        maximum_amplitude_value,
        "dragon maximum crinkle amplitude",
    )
    dragon_curve_order = literal_integer(
        dragon_curve_order_value,
        "Dragon curve order",
    )
    crinkle_resolution = literal_integer(
        crinkle_resolution_value,
        "dragon crinkle resolution",
    )
    maximum_points = literal_integer(
        maximum_points_value,
        "dragon maximum sampling points per call",
    )
    channels = literal_integer(channels_value, "dragon channel count")
    sampling_seed = literal_integer(sampling_seed_value, "dragon sampling seed")
    levels = literal_integer(levels_value, "Dragon Haar level count")
    explicit_shapes = []
    for ordinal, shape in enumerate(shape_values):
        match shape:
            case [height_value, width_value]:
                explicit_shapes.append(
                    (
                        literal_integer(
                            height_value,
                            f"dragon shape {ordinal} height",
                        ),
                        literal_integer(
                            width_value,
                            f"dragon shape {ordinal} width",
                        ),
                    )
                )
            case malformed:
                raise TypeError(
                    f"dragon shape {ordinal} is not a literal pair: {malformed!r}"
                )
    minimum_coefficients = literal_integer(
        minimum_coefficients_value,
        "dragon minimum coefficient count",
    )
    maximum_coefficients = literal_integer(
        maximum_coefficients_value,
        "dragon maximum coefficient count",
    )
    minimum_aspect_ratio = literal_real(
        minimum_aspect_ratio_value,
        "dragon minimum aspect ratio",
    )
    maximum_aspect_ratio = literal_real(
        maximum_aspect_ratio_value,
        "dragon maximum aspect ratio",
    )
    dimension_quantum = literal_integer(
        dimension_quantum_value,
        "dragon dimension quantum",
    )

    geometry = BoundedLogAreaDragonGeometry(
        explicit_shapes=tuple(explicit_shapes),
        minimum_coefficients=minimum_coefficients,
        maximum_coefficients=maximum_coefficients,
        minimum_aspect_ratio=minimum_aspect_ratio,
        maximum_aspect_ratio=maximum_aspect_ratio,
        dimension_quantum=dimension_quantum,
    )
    if levels < 0:
        raise ValueError("Dragon Haar level count must be nonnegative")
    if dragon_curve_order < 1:
        raise ValueError("Dragon curve order must be positive")
    interval_endpoints = (
        minimum_turns,
        maximum_turns,
        minimum_amplitude,
        maximum_amplitude,
    )
    if not all(math.isfinite(value) for value in interval_endpoints):
        raise ValueError("Dragon sheet interval endpoints must be finite")
    if not (
        0.0 < minimum_turns < maximum_turns
        and 0.0 <= minimum_amplitude < maximum_amplitude
    ):
        raise ValueError(
            "Dragon sheet intervals require positive ordered turns and "
            "nonnegative ordered amplitude"
        )
    sheet_parameters = dragonviews.DragonSheetParameterLaw(
        turns=dragonviews.UniformDragonParameterInterval(
            minimum_turns,
            maximum_turns,
        ),
        amplitude=dragonviews.UniformDragonParameterInterval(
            minimum_amplitude,
            maximum_amplitude,
        ),
    )
    return DragonSourceConfiguration(
        authority=DragonAcquisitionAuthority(
            dataset_identity="procedural_dragon_continuous_sheet_v2",
            sheet_parameters=sheet_parameters,
            dragon_curve_order=dragon_curve_order,
            crinkle_resolution=crinkle_resolution,
            channels=channels,
            sampling_seed=sampling_seed,
            scalar_dtype=torch.float32,
            geometry=geometry,
        ),
        haar=FixedDragonHaarLevelLaw(levels),
        maximum_sampling_points_per_call=maximum_points,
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
            maximum_sampling_points_per_call=(
                configuration.maximum_sampling_points_per_call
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
    shapes = torch.tensor(
        tuple(document.shape for document in documents),
        dtype=torch.int64,
    )
    return DragonHaarSourcePlan(
        documents=documents,
        source_shapes=shapes,
        analysis_schedule=packed_haar_analysis_schedule(
            shapes,
            torch.full(
                (len(documents),),
                levels,
                dtype=torch.int64,
            ),
            source.execution.device,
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


def sample_dragon_packed_raster_positions(
    source: DragonSource,
    documents: tuple[DragonHaarDocumentAuthority, ...],
    flat_positions: torch.Tensor,
    document_ids: torch.Tensor,
) -> torch.Tensor:
    """Evaluate one packed relation of document-local raster positions."""

    parameters = _dragon_documents_parameters(source, documents)
    shapes = torch.tensor(
        tuple(document.shape for document in documents),
        dtype=torch.int64,
        device=source.execution.device,
    )
    sampled_spans = []
    point_count = flat_positions.shape[0]
    maximum_points = source.execution.maximum_sampling_points_per_call
    for start in range(0, point_count, maximum_points):
        stop = min(point_count, start + maximum_points)
        ordinals = flat_positions[start:stop].to(
            dtype=torch.int64,
            device=source.execution.device,
        )
        span_documents = document_ids[start:stop].to(
            dtype=torch.int64,
            device=source.execution.device,
        )
        span_shapes = shapes.index_select(0, span_documents)
        heights = span_shapes[:, 0]
        widths = span_shapes[:, 1]
        columns = torch.remainder(ordinals, widths).to(source.execution.dtype)
        rows = torch.div(ordinals, widths, rounding_mode="floor").to(
            source.execution.dtype
        )
        height_values = heights.to(source.execution.dtype)
        width_values = widths.to(source.execution.dtype)
        xy = torch.stack(
            (
                (-1.0 + 2.0 * columns / (width_values - 1.0))
                * (width_values / height_values).sqrt(),
                (-1.0 + 2.0 * rows / (height_values - 1.0))
                * (height_values / width_values).sqrt(),
            ),
            dim=1,
        )
        sampled_spans.append(
            sample_dragon_points(
                source,
                parameters,
                xy,
                span_documents,
            )
        )
    match sampled_spans:
        case []:
            return torch.empty(
                (0, source.authority.channels),
                dtype=source.execution.dtype,
                device=source.execution.device,
            )
        case _:
            return torch.cat(sampled_spans)


def materialize_dragon_evaluation_sampled_fields(
    source: DragonSource,
    plan: DragonHaarSourcePlan,
    device: torch.device | str,
) -> PackedSampledFields:
    """Evaluate each complete procedural document in its terminal raster domain."""

    target_device = torch.device(device)
    document_value_counts = plan.analysis_schedule.layer_document_value_counts[0]
    shapes = plan.source_shapes.to(
        dtype=torch.int64,
        device=target_device,
    )
    raster_offsets = torch.tensor(
        tuple(accumulate(document_value_counts, initial=0)),
        dtype=torch.int64,
        device=target_device,
    )
    document_ids = torch.repeat_interleave(
        torch.arange(
            len(plan.documents),
            dtype=torch.int64,
            device=target_device,
        ),
        torch.tensor(
            document_value_counts,
            dtype=torch.int64,
            device=target_device,
        ),
    )
    global_positions = torch.arange(
        sum(document_value_counts),
        dtype=torch.int64,
        device=target_device,
    )
    values = sample_dragon_packed_raster_positions(
        source,
        plan.documents,
        global_positions - raster_offsets.index_select(0, document_ids),
        document_ids,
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


def materialize_requested_dragon_haar_values(
    source: DragonSource,
    plan: DragonHaarSourcePlan,
    request: HaarTaskBasisValueRequest,
) -> torch.Tensor:
    """Analyze selected rows from one dense request-active Dragon field pack.

    A complete compact selection contains the mandatory stage-zero floor for
    every planned document. Bounded acquisition chunks and value overlays may
    nevertheless present only a document subset here, so the source projects
    that active subset before materializing its necessarily complete native
    fields for the shared selected-row Haar reduction.
    """

    request_document_ids = request.document_ids.to(
        dtype=torch.int64,
        device=source.execution.device,
    )
    match request_document_ids.shape[0]:
        case 0:
            return torch.empty(
                (0, source.authority.channels),
                dtype=source.execution.dtype,
                device=source.execution.device,
            )
    active_document_ids, local_document_ids = torch.unique(
        request_document_ids,
        sorted=True,
        return_inverse=True,
    )
    active_document_ids_cpu = active_document_ids.to(device="cpu")
    active_document_positions = tuple(active_document_ids_cpu.tolist())
    active_documents = tuple(
        plan.documents[position]
        for position in active_document_positions
    )
    active_schedule = select_packed_haar_analysis_schedule_documents(
        plan.analysis_schedule,
        active_document_positions,
    )
    sampled_fields = materialize_dragon_evaluation_sampled_fields(
        source,
        plan._replace(
            documents=active_documents,
            source_shapes=plan.source_shapes.index_select(
                0,
                active_document_ids_cpu,
            ),
            analysis_schedule=active_schedule,
        ),
        source.execution.device,
    )
    return analyze_requested_haar_sampled_fields(
        sampled_fields,
        request.addresses,
        local_document_ids,
        active_schedule,
    )


def sample_dragon_points(
    source: DragonSource,
    parameters: torch.Tensor,
    xy: torch.Tensor,
    document_ids: torch.Tensor,
) -> torch.Tensor:
    """Evaluate packed points through the sole Triton device renderer."""

    from src.data.dragon_field_triton import sample_at_packed

    return sample_at_packed(
        source.execution.geometry,
        parameters,
        xy,
        document_ids,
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
    value = (
        int(base)
        + 0x9E3779B97F4A7C15 * (int(sample_index) + 1)
        + 0xD1B54A32D192ED03 * (int(stream) + 1)
    )
    value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9
    value = (value ^ (value >> 27)) * 0x94D049BB133111EB
    return (value ^ (value >> 31)) & ((1 << 63) - 1)
