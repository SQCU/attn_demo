"""Immutable arbitrary-raster catalogs over the shared sampled-field boundary."""

from __future__ import annotations

from collections.abc import Mapping
from io import BytesIO
import hashlib
from pathlib import Path
from typing import NamedTuple

from PIL import Image
import torch

from codec.literal_numeric import literal_integer, literal_string
from src.literal_json import literal_json_loads

from .dataset_service import (
    cpu_tensor_byte_view,
    DatasetByteRange,
    DatasetBlobDescriptor,
    DatasetClient,
    DatasetDescriptor,
    DatasetDiscoveryConfig,
    content_addressed_dataset_descriptor_from_mapping,
    dataset_discovery_config_from_mapping,
    open_dataset_client,
    read_dataset_blob,
    read_dataset_ranges,
)
from .header import (
    PackedSampledFields,
    PackedScalarLaneToRGBPresentation,
    packed_sampled_field_geometry,
    unsigned_remainder,
)
from .immutable_artifact_identity import valid_sha256_identity


RASTER_CATALOG_FORMAT = "attn_demo_immutable_raster_catalog_v2"
RASTER_CATALOG_SAMPLE_MAPPING = (
    "source_identity_uint64_remainder_catalog_cardinality_v1"
)
RASTER_CATALOG_INTERLEAVED_UINT8_AMPLITUDE_LAW = (
    "interleaved_uint8_divide_255_v1"
)
RASTER_CATALOG_MEMBER_ENCODING = "pillow_interleaved_uint8_v1"
RASTER_CATALOG_RGB_PRESENTATION = "scalar_lane_positions_to_rgb_v1"


class RasterCatalogQueryDepth(NamedTuple):
    """Native-geometry dyadic depth operands owned by the raster source."""

    target_coarsest_dimension: int
    minimum_levels: int


class RasterCatalogSourceConfiguration(NamedTuple):
    """Pure immutable-dataset, discovery, and native-geometry operands."""

    dataset: DatasetDescriptor
    discovery: DatasetDiscoveryConfig
    catalog_blob: str
    query_depth: RasterCatalogQueryDepth


class RasterCatalogMemberEncoding(NamedTuple):
    """One member's immutable transport-to-scalar decoding declaration.

    The admitted law is Pillow's native row-major ``image.tobytes()`` order
    with exactly one unsigned byte per declared scalar lane at every pixel,
    divided by 255 after decoding. The byte-cardinality equality is checked
    before the tensor is reshaped, so packed or wider scalar modes are not
    silently admitted under this law.
    """

    image_format: str
    image_mode: str
    amplitude_law: str
    runtime_scalar_count: int


class RasterCatalogSource(NamedTuple):
    """One opened immutable catalog with no checkout-relative identities."""

    dataset: DatasetClient
    query_depth: RasterCatalogQueryDepth
    blobs: tuple[DatasetBlobDescriptor, ...]
    native_shapes: torch.Tensor
    encodings: tuple[RasterCatalogMemberEncoding, ...]
    runtime_scalar_counts: torch.Tensor
    rgb_presentation: PackedScalarLaneToRGBPresentation


class RasterCatalogSchedule(NamedTuple):
    """Source identities and their exact uniform catalog positions."""

    source_identities: torch.Tensor
    catalog_positions: torch.Tensor
    native_shapes: torch.Tensor
    query_depths: torch.Tensor
    runtime_scalar_counts: torch.Tensor
    rgb_presentation: PackedScalarLaneToRGBPresentation


def raster_catalog_source_configuration_from_mapping(
    dataset_values: Mapping[str, object],
    source_values: Mapping[str, object],
) -> RasterCatalogSourceConfiguration:
    """Realize the sole pure-data arbitrary-raster source case."""

    match source_values:
        case {
            "case": "immutable_raster_catalog_v2",
            "catalog_blob": str() as catalog_blob,
            "discovery": Mapping() as discovery_values,
            "query_depth": {
                "case": "native_target_coarsest_minimum_levels_v1",
                "target_coarsest_dimension": target_value,
                "minimum_levels": minimum_value,
                **query_depth_remaining,
            },
            **remaining,
        } if not remaining and not query_depth_remaining:
            query_depth = RasterCatalogQueryDepth(
                target_coarsest_dimension=literal_integer(
                    target_value,
                    "raster target coarsest dimension",
                ),
                minimum_levels=literal_integer(
                    minimum_value,
                    "raster minimum level count",
                ),
            )
            if (
                query_depth.target_coarsest_dimension <= 0
                or query_depth.minimum_levels < 0
            ):
                raise ValueError("raster query-depth operands are invalid")
            return RasterCatalogSourceConfiguration(
                dataset=content_addressed_dataset_descriptor_from_mapping(
                    dataset_values
                ),
                discovery=dataset_discovery_config_from_mapping(
                    discovery_values
                ),
                catalog_blob=literal_string(
                    catalog_blob,
                    "immutable raster catalog blob",
                ),
                query_depth=query_depth,
            )
        case malformed:
            raise TypeError(
                f"unsupported immutable raster source configuration {malformed!r}"
            )


def _exact_blob(
    dataset: DatasetClient,
    name: str,
) -> DatasetBlobDescriptor:
    match tuple(blob for blob in dataset.descriptor.blobs if blob.name == name):
        case (blob,):
            return blob
        case matches:
            raise ValueError(
                f"raster catalog requires one dataset blob {name!r}, got "
                f"{matches!r}"
            )


def _positive_integer(value: object, scope: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{scope} must be a positive integer")
    return value


def _nonnegative_integer(value: object, scope: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{scope} must be a nonnegative integer")
    return value


def _raster_catalog_columns(
    dataset: DatasetClient,
    catalog_blob: DatasetBlobDescriptor,
    payload: bytes,
) -> tuple[
    tuple[DatasetBlobDescriptor, ...],
    torch.Tensor,
    tuple[RasterCatalogMemberEncoding, ...],
    torch.Tensor,
    PackedScalarLaneToRGBPresentation,
]:
    """Validate the location-independent catalog and retain compact columns."""

    if hashlib.sha256(payload).hexdigest() != catalog_blob.sha256:
        raise ValueError("raster catalog transport identity differs")
    match literal_json_loads(payload):
        case {
            "format": "attn_demo_immutable_raster_catalog_v2",
            "dataset_identity": str() as dataset_identity,
            "source_manifest": {
                "format": str() as source_manifest_format,
                "sha256": str() as source_manifest_sha256,
                "title": str() as title,
                **source_manifest_metadata,
            },
            "sample_mapping": (
                "source_identity_uint64_remainder_catalog_cardinality_v1"
            ),
            "amplitude_law": "interleaved_uint8_divide_255_v1",
            "members": list() as member_values,
            **remaining,
        } if not remaining:
            pass
        case malformed:
            raise TypeError(f"unsupported immutable raster catalog {malformed!r}")
    if (
        dataset_identity != dataset.descriptor.identity
        or not source_manifest_format
        or not title
        or not valid_sha256_identity(source_manifest_sha256)
        or not source_manifest_metadata
        or not member_values
    ):
        raise ValueError("immutable raster catalog authority is invalid")

    dataset_blobs = {blob.name: blob for blob in dataset.descriptor.blobs}
    blobs = []
    native_shapes = []
    encodings = []
    runtime_scalar_counts = []
    rgb_lane_positions = []
    for expected_ordinal, values in enumerate(member_values):
        match values:
            case {
                "ordinal": ordinal_value,
                "blob_name": str() as blob_name,
                "sha256": str() as sha256,
                "byte_length": byte_length_value,
                "height": height_value,
                "width": width_value,
                "runtime_scalar_count": runtime_scalar_count_value,
                "encoding": {
                    "case": "pillow_interleaved_uint8_v1",
                    "image_format": str() as image_format,
                    "image_mode": str() as image_mode,
                    **encoding_remaining,
                },
                "rgb_presentation": {
                    "case": "scalar_lane_positions_to_rgb_v1",
                    "scalar_lane_positions": [
                        red_lane_value,
                        green_lane_value,
                        blue_lane_value,
                    ],
                    **presentation_remaining,
                },
                "provenance": Mapping() as provenance,
                **member_remaining,
            } if (
                not member_remaining
                and not encoding_remaining
                and not presentation_remaining
            ):
                runtime_scalar_count = _positive_integer(
                    runtime_scalar_count_value,
                    "raster runtime scalar count",
                )
                presentation_lanes = tuple(
                    _nonnegative_integer(value, "raster RGB presentation lane")
                    for value in (
                        red_lane_value,
                        green_lane_value,
                        blue_lane_value,
                    )
                )
                if (
                    not image_format
                    or not image_mode
                    or any(
                        lane >= runtime_scalar_count
                        for lane in presentation_lanes
                    )
                ):
                    raise ValueError(
                        "raster member encoding or RGB presentation is invalid"
                    )
                encoding = RasterCatalogMemberEncoding(
                    image_format,
                    image_mode,
                    RASTER_CATALOG_INTERLEAVED_UINT8_AMPLITUDE_LAW,
                    runtime_scalar_count,
                )
            case malformed:
                raise TypeError(
                    f"unsupported raster catalog member {malformed!r}"
                )
        ordinal = _nonnegative_integer(ordinal_value, "catalog ordinal")
        byte_length = _positive_integer(
            byte_length_value,
            "raster blob byte length",
        )
        height = _positive_integer(height_value, "raster height")
        width = _positive_integer(width_value, "raster width")
        if (
            ordinal != expected_ordinal
            or not blob_name
            or Path(blob_name).name != blob_name
            or blob_name == catalog_blob.name
            or not valid_sha256_identity(sha256)
            or not provenance
        ):
            raise ValueError(
                f"raster catalog member {expected_ordinal} authority is invalid"
            )
        match dataset_blobs.get(blob_name):
            case DatasetBlobDescriptor(
                name=declared_name,
                sha256=declared_sha256,
                byte_length=declared_byte_length,
            ) as blob if (
                declared_name == blob_name
                and declared_sha256 == sha256
                and declared_byte_length == byte_length
            ):
                blobs.append(blob)
            case malformed:
                raise ValueError(
                    f"raster catalog member differs from dataset blob {malformed!r}"
                )
        native_shapes.append((height, width))
        encodings.append(encoding)
        runtime_scalar_counts.append(encoding.runtime_scalar_count)
        rgb_lane_positions.append(presentation_lanes)
    blob_names = tuple(blob.name for blob in blobs)
    expected_blob_names = {catalog_blob.name, *blob_names}
    if (
        len(blob_names) != len(set(blob_names))
        or set(dataset_blobs) != expected_blob_names
    ):
        raise ValueError(
            "dataset descriptor and raster catalog have different blob members"
        )
    return (
        tuple(blobs),
        torch.tensor(native_shapes, dtype=torch.int64),
        tuple(encodings),
        torch.tensor(runtime_scalar_counts, dtype=torch.int64),
        PackedScalarLaneToRGBPresentation(
            torch.tensor(rgb_lane_positions, dtype=torch.int64)
        ),
    )


def open_raster_catalog_source(
    configuration: RasterCatalogSourceConfiguration,
) -> RasterCatalogSource:
    """Open and validate one exact immutable raster catalog."""

    dataset = open_dataset_client(
        configuration.dataset,
        configuration.discovery,
    )
    catalog_blob = _exact_blob(dataset, configuration.catalog_blob)
    payload = read_dataset_blob(
        dataset,
        catalog_blob.name,
        maximum_byte_length=catalog_blob.byte_length,
    )
    return RasterCatalogSource(
        dataset,
        configuration.query_depth,
        *_raster_catalog_columns(dataset, catalog_blob, payload),
    )


def compile_raster_catalog_schedule(
    source: RasterCatalogSource,
    source_identities: torch.Tensor,
) -> RasterCatalogSchedule:
    """Map every consecutive catalog-cardinality identity bijectively."""

    match (source_identities.device.type, source_identities.dtype):
        case ("cpu", torch.int64):
            identities = source_identities.reshape(-1)
        case malformed:
            raise TypeError(
                "raster catalog scheduling requires CPU int64 identities, got "
                f"{malformed!r}"
            )
    positions = unsigned_remainder(
        identities,
        torch.full_like(identities, len(source.blobs)),
    )
    shapes = source.native_shapes.index_select(0, positions)
    runtime_scalar_counts = source.runtime_scalar_counts.index_select(
        0,
        positions,
    )
    law = source.query_depth
    depths = torch.tensor(
        tuple(
            max(
                (
                    (
                        max(int(height), int(width))
                        + law.target_coarsest_dimension
                        - 1
                    )
                    // law.target_coarsest_dimension
                    - 1
                ).bit_length(),
                law.minimum_levels,
            )
            for height, width in shapes
        ),
        dtype=torch.int64,
    )
    return RasterCatalogSchedule(
        source_identities=identities,
        catalog_positions=positions,
        native_shapes=shapes,
        query_depths=depths,
        runtime_scalar_counts=runtime_scalar_counts,
        rgb_presentation=PackedScalarLaneToRGBPresentation(
            source.rgb_presentation.scalar_lane_positions.index_select(
                0,
                positions,
            )
        ),
    )


def _decode_catalog_member(
    source: RasterCatalogSource,
    position: int,
    payload: torch.Tensor,
) -> torch.Tensor:
    blob = source.blobs[position]
    encoded = bytes(cpu_tensor_byte_view(payload).view)
    if (
        len(encoded) != blob.byte_length
        or hashlib.sha256(encoded).hexdigest() != blob.sha256
    ):
        raise ValueError(f"raster member {blob.name!r} transport identity differs")
    with Image.open(BytesIO(encoded)) as image:
        image.load()
        height, width = source.native_shapes[position].tolist()
        encoding = source.encodings[position]
        if (
            image.format != encoding.image_format
            or image.mode != encoding.image_mode
            or image.height != height
            or image.width != width
        ):
            raise ValueError(
                f"raster member {blob.name!r} differs from its catalog geometry"
            )
        values = torch.frombuffer(
            bytearray(image.tobytes()),
            dtype=torch.uint8,
        )
        expected_scalar_count = (
            height * width * encoding.runtime_scalar_count
        )
        if values.shape[0] != expected_scalar_count:
            raise ValueError(
                f"raster member {blob.name!r} byte layout differs from its "
                "declared interleaved scalar encoding"
            )
        return values.reshape(height * width, encoding.runtime_scalar_count)


def materialize_raster_catalog_sampled_fields(
    source: RasterCatalogSource,
    schedule: RasterCatalogSchedule,
    document_positions: torch.Tensor,
    device: torch.device | str,
) -> PackedSampledFields:
    """Decode requested documents into the sole ragged field carrier."""

    documents = document_positions.to(device="cpu", dtype=torch.int64).reshape(-1)
    positions = schedule.catalog_positions.index_select(0, documents)
    unique_positions, document_to_unique = torch.unique(
        positions,
        sorted=True,
        return_inverse=True,
    )
    target_device = torch.device(device)
    position_values = unique_positions.tolist()
    payloads = tuple(
        torch.empty(
            source.blobs[position].byte_length,
            dtype=torch.uint8,
            pin_memory=target_device.type == "cuda",
        )
        for position in position_values
    )
    read_dataset_ranges(
        source.dataset,
        tuple(
            DatasetByteRange(
                source.blobs[position].name,
                0,
                source.blobs[position].byte_length,
            )
            for position in position_values
        ),
        payloads,
    )
    unique_decoded = tuple(
        _decode_catalog_member(source, position, payload)
        for position, payload in zip(position_values, payloads, strict=True)
    )
    decoded = tuple(
        unique_decoded[int(position)] for position in document_to_unique
    )
    geometry = packed_sampled_field_geometry(
        schedule.native_shapes.index_select(0, documents).to(
            device=target_device,
            non_blocking=target_device.type == "cuda",
        ),
        schedule.runtime_scalar_counts.index_select(0, documents).to(
            device=target_device,
            non_blocking=target_device.type == "cuda",
        ),
    )
    match decoded:
        case ():
            values = torch.empty(
                (0, 0),
                dtype=torch.float32,
                device=target_device,
            )
        case _:
            scalar_capacity = max(value.shape[1] for value in decoded)
            values = torch.zeros(
                sum(value.shape[0] for value in decoded),
                scalar_capacity,
                dtype=torch.float32,
                device=target_device,
            )
            row_bounds = geometry.document_offsets.to(device="cpu").tolist()
            for begin, limit, document_values in zip(
                row_bounds[:-1],
                row_bounds[1:],
                decoded,
                strict=True,
            ):
                values[begin:limit, : document_values.shape[1]].copy_(
                    document_values.to(
                        device=target_device,
                        dtype=torch.float32,
                        non_blocking=target_device.type == "cuda",
                    ).mul_(1.0 / 255.0)
                )
    return PackedSampledFields(values, geometry)


__all__ = [
    "compile_raster_catalog_schedule",
    "materialize_raster_catalog_sampled_fields",
    "open_raster_catalog_source",
    "RASTER_CATALOG_FORMAT",
    "RASTER_CATALOG_INTERLEAVED_UINT8_AMPLITUDE_LAW",
    "RASTER_CATALOG_MEMBER_ENCODING",
    "RASTER_CATALOG_RGB_PRESENTATION",
    "RASTER_CATALOG_SAMPLE_MAPPING",
    "raster_catalog_source_configuration_from_mapping",
    "RasterCatalogQueryDepth",
    "RasterCatalogMemberEncoding",
    "RasterCatalogSchedule",
    "RasterCatalogSource",
    "RasterCatalogSourceConfiguration",
]
