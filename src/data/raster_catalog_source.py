"""Immutable arbitrary-raster catalogs over the shared sampled-field boundary."""

from __future__ import annotations

from collections.abc import Mapping
from io import BytesIO
import hashlib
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
    DatasetMemberKey,
    DecodedTensorCache,
    content_addressed_dataset_descriptor_from_mapping,
    dataset_discovery_config_from_mapping,
    open_dataset_client,
    read_dataset_blob,
    read_dataset_ranges,
)
from .header import (
    packed_haar_analysis_schedule,
    packed_haar_transform,
    packed_haar_transform_document_scalar_counts,
    PackedHaarAnalysisSchedule,
    PackedHaarTransform,
    PackedSampledFieldGeometry,
    PackedSampledFields,
    PackedScalarLaneToRGBPresentation,
    exclusive_prefix_offsets,
    packed_sampled_field_geometry,
    select_packed_haar_analysis_schedule_documents,
    unsigned_remainder,
)
from .immutable_artifact_identity import valid_sha256_identity


RASTER_CATALOG_FORMAT = "attn_demo_immutable_raster_catalog_v3"
RASTER_CATALOG_SAMPLE_MAPPING = (
    "source_identity_uint64_remainder_catalog_cardinality_v1"
)
RASTER_CATALOG_INTERLEAVED_UINT8_AMPLITUDE_LAW = (
    "interleaved_uint8_divide_255_v1"
)
RASTER_CATALOG_MEMBER_ENCODING = "pillow_interleaved_uint8_v1"
RASTER_CATALOG_RGB_PRESENTATION = "scalar_lane_positions_to_rgb_v1"
RASTER_CATALOG_PAYLOAD_BLOB = "raster_payload.bin"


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


class _RasterCatalogAcquisitionStorage:
    """Reusable packed-transfer staging for one active member relation.

    Decoded-member lifetime belongs to the shared dataset cache, not this
    source. This storage retains only slabs whose asynchronous transfer is
    still in flight or which can serve a later request.
    """

    def __init__(self) -> None:
        self._available_staging: dict[bool, torch.Tensor] = {}
        self._in_flight_staging: list[
            tuple[torch.Tensor, torch.cuda.Event]
        ] = []
        self._row_capacities = {False: 0, True: 0}
        self._scalar_capacities = {False: 0, True: 0}

    def _retain_completed_staging(self, storage: torch.Tensor) -> None:
        allocation_class = storage.is_pinned()
        match self._available_staging.get(allocation_class):
            case None:
                self._available_staging[allocation_class] = storage
            case torch.Tensor() as retained if storage.numel() > retained.numel():
                self._available_staging[allocation_class] = storage
            case torch.Tensor():
                pass

    def _acquire_staging(
        self,
        row_count: int,
        scalar_capacity: int,
        pin_memory: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pending = []
        for storage, completion in self._in_flight_staging:
            if completion.query():
                self._retain_completed_staging(storage)
            else:
                pending.append((storage, completion))
        self._in_flight_staging = pending

        self._row_capacities[pin_memory] = max(
            row_count,
            self._row_capacities[pin_memory],
        )
        self._scalar_capacities[pin_memory] = max(
            scalar_capacity,
            self._scalar_capacities[pin_memory],
        )
        match self._available_staging.pop(pin_memory, None):
            case torch.Tensor() as storage if (
                storage.shape[0] >= row_count
                and storage.shape[1] >= scalar_capacity
            ):
                pass
            case None | torch.Tensor():
                storage = torch.empty(
                    (
                        self._row_capacities[pin_memory],
                        self._scalar_capacities[pin_memory],
                    ),
                    dtype=torch.uint8,
                    pin_memory=pin_memory,
                )
        return storage, storage[:row_count, :scalar_capacity]

    def packed_values(
        self,
        decoded_members: Mapping[int, torch.Tensor],
        catalog_positions: tuple[int, ...],
        row_offsets: tuple[int, ...],
        scalar_capacity: int,
        target: torch.device,
    ) -> torch.Tensor:
        """Pack one compiled schedule through reusable transport storage."""

        match catalog_positions:
            case ():
                return torch.empty(
                    (0, 0),
                    dtype=torch.float32,
                    device=target,
                )
            case _:
                pass
        storage, packed = self._acquire_staging(
            row_offsets[-1],
            scalar_capacity,
            target.type == "cuda",
        )
        packed.zero_()
        for begin, limit, catalog_position in zip(
            row_offsets[:-1],
            row_offsets[1:],
            catalog_positions,
            strict=True,
        ):
            values = decoded_members[catalog_position]
            packed[begin:limit, : values.shape[1]].copy_(values)
        result = packed.to(
            device=target,
            non_blocking=target.type == "cuda",
        ).to(dtype=torch.float32).mul_(1.0 / 255.0)
        match target.type:
            case "cuda":
                completion = torch.cuda.Event()
                completion.record(torch.cuda.current_stream(target))
                self._in_flight_staging.append((storage, completion))
            case _:
                self._retain_completed_staging(storage)
        return result


class RasterCatalogSource(NamedTuple):
    """One opened immutable catalog with no checkout-relative identities."""

    dataset: DatasetClient
    query_depth: RasterCatalogQueryDepth
    payload_blob: DatasetBlobDescriptor
    byte_offsets: torch.Tensor
    byte_lengths: torch.Tensor
    member_sha256: tuple[str, ...]
    native_shapes: torch.Tensor
    encodings: tuple[RasterCatalogMemberEncoding, ...]
    encoding_positions: torch.Tensor
    runtime_scalar_counts: torch.Tensor
    rgb_presentation: PackedScalarLaneToRGBPresentation
    decoded_cache: DecodedTensorCache
    acquisition_storage: _RasterCatalogAcquisitionStorage


class RasterCatalogSchedule(NamedTuple):
    """Source identities and their value-free Haar acquisition schedule."""

    source_identities: torch.Tensor
    catalog_positions: tuple[int, ...]
    unique_catalog_positions: tuple[int, ...]
    row_offsets: tuple[int, ...]
    scalar_capacity: int
    sampled_field_geometry: PackedSampledFieldGeometry
    native_shapes: torch.Tensor
    query_depths: torch.Tensor
    runtime_scalar_counts: torch.Tensor
    rgb_presentation: PackedScalarLaneToRGBPresentation
    analysis_schedule: PackedHaarAnalysisSchedule
    encoded_byte_counts: torch.Tensor
    acquisition_byte_counts: torch.Tensor


def raster_catalog_source_configuration_from_mapping(
    dataset_values: Mapping[str, object],
    source_values: Mapping[str, object],
) -> RasterCatalogSourceConfiguration:
    """Realize the sole pure-data arbitrary-raster source case."""

    match source_values:
        case {
            "case": "immutable_raster_catalog_v3",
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
    DatasetBlobDescriptor,
    torch.Tensor,
    torch.Tensor,
    tuple[str, ...],
    torch.Tensor,
    tuple[RasterCatalogMemberEncoding, ...],
    torch.Tensor,
    torch.Tensor,
    PackedScalarLaneToRGBPresentation,
]:
    """Validate the location-independent catalog and retain compact columns."""

    if hashlib.sha256(payload).hexdigest() != catalog_blob.sha256:
        raise ValueError("raster catalog transport identity differs")
    match literal_json_loads(payload):
        case {
            "format": "attn_demo_immutable_raster_catalog_v3",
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
            "payload_blob": {
                "name": str() as payload_blob_name,
                "sha256": str() as payload_blob_sha256,
                "byte_length": payload_blob_byte_length_value,
                **payload_blob_remaining,
            },
            "encodings": list() as encoding_values,
            "rgb_presentations": list() as presentation_values,
            "members": list() as member_values,
            **remaining,
        } if not remaining and not payload_blob_remaining:
            pass
        case malformed:
            raise TypeError(f"unsupported immutable raster catalog {malformed!r}")
    payload_blob_byte_length = _positive_integer(
        payload_blob_byte_length_value,
        "raster payload byte length",
    )
    if (
        dataset_identity != dataset.descriptor.identity
        or not source_manifest_format
        or not title
        or not valid_sha256_identity(source_manifest_sha256)
        or not source_manifest_metadata
        or payload_blob_name != RASTER_CATALOG_PAYLOAD_BLOB
        or not valid_sha256_identity(payload_blob_sha256)
        or not encoding_values
        or not presentation_values
        or not member_values
    ):
        raise ValueError("immutable raster catalog authority is invalid")

    dataset_blobs = {blob.name: blob for blob in dataset.descriptor.blobs}
    match dataset_blobs.get(payload_blob_name):
        case DatasetBlobDescriptor(
            name=declared_name,
            sha256=declared_sha256,
            byte_length=declared_byte_length,
        ) as payload_blob if (
            declared_name == payload_blob_name
            and declared_sha256 == payload_blob_sha256
            and declared_byte_length == payload_blob_byte_length
        ):
            pass
        case malformed:
            raise ValueError(
                f"raster payload differs from dataset blob {malformed!r}"
            )
    if set(dataset_blobs) != {catalog_blob.name, payload_blob.name}:
        raise ValueError(
            "dataset descriptor must contain exactly the catalog and payload"
        )

    encodings = []
    for expected_ordinal, values in enumerate(encoding_values):
        match values:
            case {
                "ordinal": ordinal_value,
                "case": "pillow_interleaved_uint8_v1",
                "image_format": str() as image_format,
                "image_mode": str() as image_mode,
                "amplitude_law": "interleaved_uint8_divide_255_v1",
                "runtime_scalar_count": runtime_scalar_count_value,
                **encoding_remaining,
            } if not encoding_remaining:
                encoding = RasterCatalogMemberEncoding(
                    image_format,
                    image_mode,
                    RASTER_CATALOG_INTERLEAVED_UINT8_AMPLITUDE_LAW,
                    _positive_integer(
                        runtime_scalar_count_value,
                        "raster encoding scalar count",
                    ),
                )
            case malformed:
                raise TypeError(
                    f"unsupported raster catalog encoding {malformed!r}"
                )
        if (
            _nonnegative_integer(ordinal_value, "raster encoding ordinal")
            != expected_ordinal
            or not image_format
            or not image_mode
        ):
            raise ValueError("raster catalog encoding authority is invalid")
        encodings.append(encoding)
    if len(encodings) != len(set(encodings)):
        raise ValueError("raster catalog encoding table contains duplicates")

    presentation_lane_positions = []
    for expected_ordinal, values in enumerate(presentation_values):
        match values:
            case {
                "ordinal": ordinal_value,
                "case": "scalar_lane_positions_to_rgb_v1",
                "scalar_lane_positions": [
                    red_lane_value,
                    green_lane_value,
                    blue_lane_value,
                ],
                **presentation_remaining,
            } if not presentation_remaining:
                lanes = tuple(
                    _nonnegative_integer(value, "raster RGB presentation lane")
                    for value in (
                        red_lane_value,
                        green_lane_value,
                        blue_lane_value,
                    )
                )
            case malformed:
                raise TypeError(
                    f"unsupported raster RGB presentation {malformed!r}"
                )
        if (
            _nonnegative_integer(
                ordinal_value,
                "raster RGB presentation ordinal",
            )
            != expected_ordinal
        ):
            raise ValueError("raster RGB presentation authority is invalid")
        presentation_lane_positions.append(lanes)
    if len(presentation_lane_positions) != len(set(presentation_lane_positions)):
        raise ValueError(
            "raster catalog RGB presentation table contains duplicates"
        )

    byte_offsets = []
    byte_lengths = []
    member_sha256 = []
    native_shapes = []
    encoding_positions = []
    runtime_scalar_counts = []
    rgb_lane_positions = []
    for expected_ordinal, values in enumerate(member_values):
        match values:
            case {
                "ordinal": ordinal_value,
                "byte_offset": byte_offset_value,
                "sha256": str() as sha256,
                "byte_length": byte_length_value,
                "height": height_value,
                "width": width_value,
                "encoding_ordinal": encoding_ordinal_value,
                "rgb_presentation_ordinal": presentation_ordinal_value,
                "provenance": Mapping() as provenance,
                **member_remaining,
            } if not member_remaining:
                pass
            case malformed:
                raise TypeError(
                    f"unsupported raster catalog member {malformed!r}"
                )
        ordinal = _nonnegative_integer(ordinal_value, "catalog ordinal")
        byte_offset = _nonnegative_integer(
            byte_offset_value,
            "raster payload byte offset",
        )
        byte_length = _positive_integer(
            byte_length_value,
            "raster blob byte length",
        )
        height = _positive_integer(height_value, "raster height")
        width = _positive_integer(width_value, "raster width")
        encoding_ordinal = _nonnegative_integer(
            encoding_ordinal_value,
            "raster encoding foreign key",
        )
        presentation_ordinal = _nonnegative_integer(
            presentation_ordinal_value,
            "raster presentation foreign key",
        )
        if (
            ordinal != expected_ordinal
            or not valid_sha256_identity(sha256)
            or not provenance
            or encoding_ordinal >= len(encodings)
            or presentation_ordinal >= len(presentation_lane_positions)
        ):
            raise ValueError(
                f"raster catalog member {expected_ordinal} authority is invalid"
            )
        encoding = encodings[encoding_ordinal]
        presentation_lanes = presentation_lane_positions[presentation_ordinal]
        if any(
            lane >= encoding.runtime_scalar_count
            for lane in presentation_lanes
        ):
            raise ValueError(
                "raster member presentation exceeds its scalar encoding"
            )
        byte_offsets.append(byte_offset)
        byte_lengths.append(byte_length)
        member_sha256.append(sha256)
        native_shapes.append((height, width))
        encoding_positions.append(encoding_ordinal)
        runtime_scalar_counts.append(encoding.runtime_scalar_count)
        rgb_lane_positions.append(presentation_lanes)
    offset_tensor = torch.tensor(byte_offsets, dtype=torch.int64)
    length_tensor = torch.tensor(byte_lengths, dtype=torch.int64)
    if not offset_tensor.eq(exclusive_prefix_offsets(length_tensor)[:-1]).all():
        raise ValueError(
            "raster member offsets are not the exact exclusive byte prefix"
        )
    if int(length_tensor.sum()) != payload_blob.byte_length:
        raise ValueError("raster member ranges do not cover the whole payload")
    return (
        payload_blob,
        offset_tensor,
        length_tensor,
        tuple(member_sha256),
        torch.tensor(native_shapes, dtype=torch.int64),
        tuple(encodings),
        torch.tensor(encoding_positions, dtype=torch.int64),
        torch.tensor(runtime_scalar_counts, dtype=torch.int64),
        PackedScalarLaneToRGBPresentation(
            torch.tensor(rgb_lane_positions, dtype=torch.int64)
        ),
    )


def open_raster_catalog_source(
    configuration: RasterCatalogSourceConfiguration,
    decoded_cache: DecodedTensorCache,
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
    columns = _raster_catalog_columns(dataset, catalog_blob, payload)
    return RasterCatalogSource(
        dataset,
        configuration.query_depth,
        *columns,
        decoded_cache,
        _RasterCatalogAcquisitionStorage(),
    )


def _raster_catalog_schedule(
    source_identities: torch.Tensor,
    catalog_positions: tuple[int, ...],
    native_shapes: torch.Tensor,
    query_depths: torch.Tensor,
    runtime_scalar_counts: torch.Tensor,
    rgb_presentation: PackedScalarLaneToRGBPresentation,
    analysis_schedule: PackedHaarAnalysisSchedule,
    encoded_byte_counts: torch.Tensor,
    device: torch.device | str,
) -> RasterCatalogSchedule:
    row_offsets = exclusive_prefix_offsets(native_shapes.prod(1))
    scalar_capacity = (
        0
        if runtime_scalar_counts.shape[0] == 0
        else int(runtime_scalar_counts.max())
    )
    native_row_counts = native_shapes.prod(1)
    native_byte_counts = scalar_capacity * native_row_counts
    return RasterCatalogSchedule(
        source_identities=source_identities,
        catalog_positions=catalog_positions,
        unique_catalog_positions=tuple(sorted(set(catalog_positions))),
        row_offsets=tuple(row_offsets.tolist()),
        scalar_capacity=scalar_capacity,
        sampled_field_geometry=packed_sampled_field_geometry(
            native_shapes.to(device=device),
            runtime_scalar_counts.to(device=device),
        ),
        native_shapes=native_shapes,
        query_depths=query_depths,
        runtime_scalar_counts=runtime_scalar_counts,
        rgb_presentation=rgb_presentation,
        analysis_schedule=analysis_schedule,
        encoded_byte_counts=encoded_byte_counts,
        acquisition_byte_counts=(
            # Encoded payload + decoder input; decoded + packed-host +
            # device uint8; then the retained float32 field and pyramid.
            2 * encoded_byte_counts.to(dtype=torch.int64, device="cpu")
            + 3 * native_byte_counts
            + scalar_capacity
            * packed_haar_transform_document_scalar_counts(analysis_schedule)
            * torch.empty((), dtype=torch.float32).element_size()
        ),
    )


def compile_raster_catalog_schedule(
    source: RasterCatalogSource,
    source_identities: torch.Tensor,
    device: torch.device | str,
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
        torch.full_like(identities, source.native_shapes.shape[0]),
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
    return _raster_catalog_schedule(
        identities,
        tuple(positions.tolist()),
        shapes,
        depths,
        runtime_scalar_counts,
        PackedScalarLaneToRGBPresentation(
            source.rgb_presentation.scalar_lane_positions.index_select(
                0,
                positions,
            )
        ),
        packed_haar_analysis_schedule(
            shapes,
            depths,
            device,
        ),
        source.byte_lengths.index_select(0, positions),
        device,
    )


def select_raster_catalog_schedule_interval(
    schedule: RasterCatalogSchedule,
    begin: int,
    limit: int,
) -> RasterCatalogSchedule:
    """Project every acquisition operand once through one document interval."""

    documents = slice(begin, limit)
    return _raster_catalog_schedule(
        schedule.source_identities[documents],
        schedule.catalog_positions[documents],
        schedule.native_shapes[documents],
        schedule.query_depths[documents],
        schedule.runtime_scalar_counts[documents],
        PackedScalarLaneToRGBPresentation(
            schedule.rgb_presentation.scalar_lane_positions[documents]
        ),
        select_packed_haar_analysis_schedule_documents(
            schedule.analysis_schedule,
            tuple(range(begin, limit)),
        ),
        schedule.encoded_byte_counts[documents],
        schedule.sampled_field_geometry.document_offsets.device,
    )


def _decode_catalog_member(
    source: RasterCatalogSource,
    position: int,
    payload: torch.Tensor,
) -> torch.Tensor:
    encoded = bytes(cpu_tensor_byte_view(payload).view)
    if (
        len(encoded) != int(source.byte_lengths[position])
        or hashlib.sha256(encoded).hexdigest() != source.member_sha256[position]
    ):
        raise ValueError(
            f"raster member {position} transport identity differs"
        )
    with Image.open(BytesIO(encoded)) as image:
        image.load()
        height, width = source.native_shapes[position].tolist()
        encoding = source.encodings[int(source.encoding_positions[position])]
        if (
            image.format != encoding.image_format
            or image.mode != encoding.image_mode
            or image.height != height
            or image.width != width
        ):
            raise ValueError(
                f"raster member {position} differs from its catalog geometry"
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
                f"raster member {position} byte layout differs from its "
                "declared interleaved scalar encoding"
            )
        return values.reshape(height * width, encoding.runtime_scalar_count)


def _member_key(
    source: RasterCatalogSource,
    position: int,
) -> DatasetMemberKey:
    """Return the full immutable transport and decoder identity."""

    height, width = source.native_shapes[position].tolist()
    encoding = source.encodings[int(source.encoding_positions[position])]
    return DatasetMemberKey(
        dataset=source.dataset.descriptor,
        blob=source.payload_blob,
        byte_offset=int(source.byte_offsets[position]),
        byte_length=int(source.byte_lengths[position]),
        member_sha256=source.member_sha256[position],
        decoder=(
            RASTER_CATALOG_MEMBER_ENCODING,
            encoding.image_format,
            encoding.image_mode,
            encoding.amplitude_law,
            encoding.runtime_scalar_count,
            height,
            width,
        ),
    )


def materialize_raster_catalog_sampled_fields(
    source: RasterCatalogSource,
    schedule: RasterCatalogSchedule,
) -> PackedSampledFields:
    """Decode one compiled schedule into the sole ragged field carrier."""

    target_device = schedule.sampled_field_geometry.document_offsets.device
    requested_positions = schedule.unique_catalog_positions
    keys = {
        position: _member_key(source, position)
        for position in requested_positions
    }
    decoded_members = {}
    missing_positions = []
    for position in requested_positions:
        match source.decoded_cache.find(keys[position]):
            case torch.Tensor() as values:
                decoded_members[position] = values
            case None:
                missing_positions.append(position)
    payloads = tuple(
        torch.empty(
            int(source.byte_lengths[position]),
            dtype=torch.uint8,
            pin_memory=target_device.type == "cuda",
        )
        for position in missing_positions
    )
    match payloads:
        case ():
            pass
        case _:
            read_dataset_ranges(
                source.dataset,
                tuple(
                    DatasetByteRange(
                        source.payload_blob.name,
                        int(source.byte_offsets[position]),
                        int(source.byte_lengths[position]),
                    )
                    for position in missing_positions
                ),
                payloads,
            )
    for position, payload in zip(missing_positions, payloads, strict=True):
        decoded_members[position] = source.decoded_cache.retain(
            keys[position],
            _decode_catalog_member(source, position, payload),
        )
    return PackedSampledFields(
        source.acquisition_storage.packed_values(
            decoded_members,
            schedule.catalog_positions,
            schedule.row_offsets,
            schedule.scalar_capacity,
            target_device,
        ),
        schedule.sampled_field_geometry,
    )


def acquire_raster_catalog_haar_transform(
    source: RasterCatalogSource,
    schedule: RasterCatalogSchedule,
) -> PackedHaarTransform:
    """Acquire and analyze one already-selected document interval once."""

    return packed_haar_transform(
        materialize_raster_catalog_sampled_fields(source, schedule),
        schedule.analysis_schedule,
    )


__all__ = [
    "acquire_raster_catalog_haar_transform",
    "compile_raster_catalog_schedule",
    "materialize_raster_catalog_sampled_fields",
    "open_raster_catalog_source",
    "RASTER_CATALOG_FORMAT",
    "RASTER_CATALOG_INTERLEAVED_UINT8_AMPLITUDE_LAW",
    "RASTER_CATALOG_MEMBER_ENCODING",
    "RASTER_CATALOG_PAYLOAD_BLOB",
    "RASTER_CATALOG_RGB_PRESENTATION",
    "RASTER_CATALOG_SAMPLE_MAPPING",
    "raster_catalog_source_configuration_from_mapping",
    "select_raster_catalog_schedule_interval",
    "RasterCatalogQueryDepth",
    "RasterCatalogMemberEncoding",
    "RasterCatalogSchedule",
    "RasterCatalogSource",
    "RasterCatalogSourceConfiguration",
]
