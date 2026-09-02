"""Pure-data procedural source for the continuous dragon-view field."""

import math
from collections.abc import Mapping
from typing import NamedTuple

import torch

from codec.literal_numeric import literal_integer, literal_real
from src.data.sources import dragonviews
from src.data.header import (
    analyze_requested_haar_support,
    HaarTaskBasisValueRequest,
    PackedSampledFields,
    packed_sampled_field_geometry,
    requested_haar_raster_support,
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


def dragon_haar_document_authorities(
    source: DragonSource,
    source_identities: tuple[int, ...],
    *,
    levels: int,
) -> tuple[DragonHaarDocumentAuthority, ...]:
    """Resolve source identity and shape for each Haar document."""

    return tuple(
        _dragon_haar_document_authority(source, source_identity, levels)
        for source_identity in source_identities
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


def sample_dragon_raster_positions(
    source: DragonSource,
    document: DragonHaarDocumentAuthority,
    flat_positions: torch.Tensor,
) -> torch.Tensor:
    """Evaluate only the requested positions of one declared raster field."""

    height, width = document.shape
    parameters = _dragon_document_parameters(source, document.source_identity)
    sampled_spans = []
    point_count = flat_positions.shape[0]
    maximum_points = source.execution.maximum_sampling_points_per_call
    for start in range(0, point_count, maximum_points):
        stop = min(point_count, start + maximum_points)
        ordinals = flat_positions[start:stop].to(
            dtype=torch.int64,
            device=source.execution.device,
        )
        columns = ordinals.remainder(width).to(source.execution.dtype)
        rows = torch.div(ordinals, width, rounding_mode="floor").to(
            source.execution.dtype
        )
        height_value = torch.scalar_tensor(
            height,
            dtype=source.execution.dtype,
            device=source.execution.device,
        )
        width_value = torch.scalar_tensor(
            width,
            dtype=source.execution.dtype,
            device=source.execution.device,
        )
        xy = torch.stack(
            (
                (-1.0 + 2.0 * columns / (width_value - 1.0))
                * (width_value / height_value).sqrt(),
                (-1.0 + 2.0 * rows / (height_value - 1.0))
                * (height_value / width_value).sqrt(),
            ),
            dim=1,
        )
        sampled_spans.append(
            sample_dragon_points(
                source,
                parameters,
                xy,
                torch.zeros_like(ordinals),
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
    shapes = torch.tensor(
        tuple(document.shape for document in plan.documents),
        dtype=torch.int64,
        device=target_device,
    )
    values = tuple(
        sample_dragon_raster_positions(
            source,
            document,
            torch.arange(
                document.shape[0] * document.shape[1],
                dtype=torch.int64,
                device=source.execution.device,
            ),
        )
        for document in plan.documents
    )
    return PackedSampledFields(
        torch.cat(values).to(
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


def analyze_requested_dragon_haar_rows(
    source: DragonSource,
    document: DragonHaarDocumentAuthority,
    addresses: torch.Tensor,
) -> torch.Tensor:
    """Evaluate exactly the requested Haar rows in their supplied order.

    Each row samples only its basis function's raster support. Overlapping
    supports share one source evaluation through the unique raster-position
    relation. Duplicate requested addresses remain duplicate result rows.

    Support RMS is a separate compact source authority.  This operation reads
    only the raster positions in the requested basis-support union and cannot
    trigger complete coefficient analysis as a fallback.
    """

    request_rows = addresses.to(
        dtype=torch.int64,
        device=source.execution.device,
    )
    match request_rows.shape[0]:
        case 0:
            return torch.empty(
                (0, source.authority.channels),
                dtype=source.execution.dtype,
                device=source.execution.device,
            )
        case _:
            pass

    height, width = document.shape
    (
        support_positions,
        support_row_ids,
        support_weights,
        support_offsets,
        requested_row_inverse,
    ) = requested_haar_raster_support(
        request_rows,
        raster_height=height,
        raster_width=width,
        levels=document.levels,
    )
    unique_positions, support_position_inverse = torch.unique(
        support_positions,
        sorted=True,
        return_inverse=True,
    )
    sampled = sample_dragon_raster_positions(
        source,
        document,
        unique_positions,
    )
    return analyze_requested_haar_support(
        sampled.index_select(0, support_position_inverse),
        support_row_ids,
        support_weights,
        support_offsets,
        requested_row_inverse,
    )


def materialize_requested_dragon_haar_values(
    source: DragonSource,
    plan: DragonHaarSourcePlan,
    request: HaarTaskBasisValueRequest,
) -> torch.Tensor:
    """Evaluate one common Haar request through procedural Dragon fields."""

    values = torch.empty(
        request.addresses.shape[0],
        source.authority.channels,
        dtype=source.execution.dtype,
        device=source.execution.device,
    )
    for document_position, document in enumerate(plan.documents):
        requested_positions = torch.nonzero(
            request.document_ids.eq(document_position)
        ).flatten()
        match requested_positions.shape[0]:
            case 0:
                continue
            case _:
                requested_values = analyze_requested_dragon_haar_rows(
                    source,
                    document,
                    request.addresses.index_select(0, requested_positions),
                )
                values.index_copy_(
                    0,
                    requested_positions,
                    requested_values,
                )
    return values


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


def _dragon_document_parameters(
    source: DragonSource,
    source_identity: int,
) -> torch.Tensor:
    return dragonviews.draw_params(
        1,
        source.authority.sheet_parameters,
        _stream_seed(
            source.authority.sampling_seed,
            source_identity,
            1,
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
