"""Pure-data procedural source for the continuous dragon-view field."""

import math
from collections.abc import Mapping
from importlib import import_module
from typing import NamedTuple

import torch

from src.data.sources import dragonviews
from src.data.header import (
    PackedSubbands,
    analyze_haar_flat_values,
    analyze_requested_haar_support,
    canonical_immutable_tensor_product_sha256,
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
    mesh_pool_size: int
    mesh_seed: int
    crinkle_resolution: int
    channels: int
    sampling_seed: int
    scalar_dtype: str
    geometry: BoundedLogAreaDragonGeometry


class DragonExecutionContext(NamedTuple):
    """Disposable renderer state which has no source-identity authority."""

    sheets: dragonviews.DragonSheetPool
    maximum_sampling_points_per_call: int
    device: torch.device
    dtype: torch.dtype
    packed_renderer: str


class DragonSource(NamedTuple):
    """One immutable acquisition authority paired with disposable execution."""

    authority: DragonAcquisitionAuthority
    execution: DragonExecutionContext


class DragonHaarDocumentAuthority(NamedTuple):
    """Immutable identity of one Dragon field under one Haar functional."""

    source_identity: int
    shape: tuple[int, int]
    levels: int
    functional_digest: str


def open_source(
    *,
    config: Mapping[str, object],
    device: torch.device,
) -> DragonSource:
    """Open the one declared dragon sampling case without behavior capture."""

    match config:
        case {
            "mesh_pool_size": int() as mesh_pool_size,
            "mesh_seed": int() as mesh_seed,
            "crinkle_resolution": int() as crinkle_resolution,
            "maximum_sampling_points_per_call": int() as maximum_points,
            "channels": int() as channels,
            "sampling_seed": int() as sampling_seed,
            "dtype": "float32",
            "packed_renderer": ("torch" | "triton_cuda") as packed_renderer,
            "geometry": {
                "sampling": "bounded_log_area_v1",
                "shapes": list() as shape_values,
                "minimum_coefficients": int() as minimum_coefficients,
                "maximum_coefficients": int() as maximum_coefficients,
                "minimum_aspect_ratio": (
                    int() | float()
                ) as minimum_aspect_ratio,
                "maximum_aspect_ratio": (
                    int() | float()
                ) as maximum_aspect_ratio,
                "dimension_quantum": int() as dimension_quantum,
                **geometry_remaining,
            },
            **remaining,
        }:
            match tuple(remaining), tuple(geometry_remaining):
                case (), ():
                    pass
                case unsupported:
                    raise TypeError(
                        f"unsupported dragon source operands {unsupported!r}"
                    )
        case unsupported:
            raise TypeError(f"unsupported dragon source case {unsupported!r}")

    sheets = dragonviews.sheet_pool(
        mesh_pool_size,
        mesh_seed,
        device,
        crinkle_res=crinkle_resolution,
        dtype=torch.float32,
        crinkle_cache_path=None,
    )
    geometry = BoundedLogAreaDragonGeometry(
        explicit_shapes=tuple(
            (int(shape[0]), int(shape[1]))
            for shape in shape_values
        ),
        minimum_coefficients=minimum_coefficients,
        maximum_coefficients=maximum_coefficients,
        minimum_aspect_ratio=float(minimum_aspect_ratio),
        maximum_aspect_ratio=float(maximum_aspect_ratio),
        dimension_quantum=dimension_quantum,
    )
    return DragonSource(
        authority=DragonAcquisitionAuthority(
            dataset_identity="procedural_dragon_v1",
            mesh_pool_size=mesh_pool_size,
            mesh_seed=mesh_seed,
            crinkle_resolution=crinkle_resolution,
            channels=channels,
            sampling_seed=sampling_seed,
            scalar_dtype="float32",
            geometry=geometry,
        ),
        execution=DragonExecutionContext(
            sheets=sheets,
            maximum_sampling_points_per_call=maximum_points,
            device=device,
            dtype=torch.float32,
            packed_renderer=packed_renderer,
        ),
    )


def dragon_haar_subband_documents(
    source: DragonSource,
    documents: tuple[DragonHaarDocumentAuthority, ...],
) -> tuple[PackedSubbands, ...]:
    """Render and completely analyze each immutable document authority."""

    return tuple(
        analyze_haar_flat_values(
            sample_dragon_document(source, document),
            shape=document.shape,
            levels=document.levels,
        )
        for document in documents
    )


def dragon_haar_document_authorities(
    source: DragonSource,
    source_identities: tuple[int, ...],
    *,
    levels: int,
) -> tuple[DragonHaarDocumentAuthority, ...]:
    """Bind source identity and Haar analysis into canonical immutable IDs."""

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


def sample_dragon_document(
    source: DragonSource,
    document: DragonHaarDocumentAuthority,
) -> torch.Tensor:
    """Sample one flat field through the explicitly configured renderer."""

    height, width = document.shape
    return sample_dragon_raster_positions(
        source,
        document,
        torch.arange(
            height * width,
            dtype=torch.int64,
            device=source.execution.device,
        ),
    )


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


def analyze_requested_dragon_haar_rows(
    source: DragonSource,
    document: DragonHaarDocumentAuthority,
    addresses: torch.Tensor,
) -> torch.Tensor:
    """Evaluate exactly the requested Haar rows in their supplied order.

    Each row samples only its basis function's raster support. Overlapping
    supports share one source evaluation through the unique raster-position
    relation. Duplicate requested addresses remain duplicate result rows.

    This value-only primitive intentionally does not compute or return
    ``document_coefficient_row_l2_rms_v1``. The exact statistic covers the
    complete coefficient population, and this procedural source currently has
    no immutable per-document scalar receipt or analytic equivalent. A caller
    must not claim end-to-end pre-read skipping until that distinct compact
    authority exists; complete raster evaluation is not a fallback here.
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


def sample_dragon_points(
    source: DragonSource,
    parameters: torch.Tensor,
    xy: torch.Tensor,
    document_ids: torch.Tensor,
) -> torch.Tensor:
    """Evaluate packed points through one explicit renderer case."""

    match source.execution.packed_renderer:
        case "torch":
            return dragonviews.sample_at_packed(
                source.execution.sheets,
                parameters,
                xy,
                document_ids,
                source.execution.device,
            )
        case "triton_cuda":
            return import_module(
                "src.data.dragon_field_triton"
            ).sample_at_packed(
                source.execution.sheets,
                parameters,
                xy,
                document_ids,
            )
        case unsupported:
            raise TypeError(f"unsupported dragon renderer {unsupported!r}")


def _quantize_dimension(value: float, quantum: int) -> int:
    return max(quantum, int(round(value / quantum)) * quantum)


def _dragon_document_parameters(
    source: DragonSource,
    source_identity: int,
) -> torch.Tensor:
    return dragonviews.draw_params(
        1,
        source.authority.mesh_pool_size,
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
        functional_digest=_dragon_haar_functional_digest(
            source.authority,
            source_identity,
            shape,
            levels,
        ),
    )


def _dragon_haar_functional_digest(
    authority: DragonAcquisitionAuthority,
    source_identity: int,
    shape: tuple[int, int],
    levels: int,
) -> str:
    """Canonical content identity for acquisition followed by Haar analysis."""

    match authority.geometry:
        case BoundedLogAreaDragonGeometry() as geometry:
            geometry_product = (
                "bounded_log_area_v1",
                ("explicit_shapes", geometry.explicit_shapes),
                ("minimum_coefficients", geometry.minimum_coefficients),
                ("maximum_coefficients", geometry.maximum_coefficients),
                ("minimum_aspect_ratio", geometry.minimum_aspect_ratio),
                ("maximum_aspect_ratio", geometry.maximum_aspect_ratio),
                ("dimension_quantum", geometry.dimension_quantum),
            )
    return canonical_immutable_tensor_product_sha256(
        (
            "dragon_haar_analysis_authority_v1",
            (
                "source",
                ("dataset_identity", authority.dataset_identity),
                ("functional", "procedural_dragon_sampled_raster_v1"),
                ("mesh_pool_size", authority.mesh_pool_size),
                ("mesh_seed", authority.mesh_seed),
                ("crinkle_resolution", authority.crinkle_resolution),
                ("channels", authority.channels),
                ("sampling_seed", authority.sampling_seed),
                ("scalar_dtype", authority.scalar_dtype),
                ("geometry", geometry_product),
            ),
            (
                "document",
                ("source_identity", source_identity),
                ("shape", shape),
            ),
            (
                "analysis",
                ("functional", "orthonormal_haar_2d_v1"),
                ("levels", levels),
                ("normalization", "unitary_sqrt2_butterfly_v1"),
                ("address", "basis_round_row_column_orientation_v1"),
                ("boundary", "unpaired_terminal_sample_to_smooth_v1"),
            ),
        )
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
