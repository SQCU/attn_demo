"""Content-addressed dataset discovery and concurrent byte-range transport."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
import ctypes
import ipaddress
import json
import math
from pathlib import Path
import socket
import threading
import time
from typing import NamedTuple
import warnings

import torch

from src.artifact_publication import file_sha256, write_json_atomic

from .immutable_artifact_identity import (
    canonical_json_sha256,
    valid_sha256_identity,
)


DATASET_DESCRIPTOR_FORMAT = "attn_demo_dataset_v1"
DATASET_SERVICE_PROTOCOL = "attn_demo_dataset_service_v1"


class DatasetBlobDescriptor(NamedTuple):
    name: str
    sha256: str
    byte_length: int


class DatasetDescriptor(NamedTuple):
    identity: str
    digest: str
    blobs: tuple[DatasetBlobDescriptor, ...]


class DatasetDiscoveryConfig(NamedTuple):
    multicast_group: str
    multicast_port: int
    discovery_timeout_seconds: float
    range_timeout_seconds: float
    range_retry_count: int
    desired_replica_count: int
    range_worker_count: int
    seed_endpoints: tuple[str, ...]


class DatasetReplicaEndpoint(NamedTuple):
    host: str
    port: int


class DatasetByteRange(NamedTuple):
    blob_name: str
    byte_offset: int
    byte_length: int


class DatasetClient(NamedTuple):
    descriptor: DatasetDescriptor
    replicas: tuple[DatasetReplicaEndpoint, ...]
    desired_replica_count: int
    config: DatasetDiscoveryConfig
    counters: dict[str, float | int]
    counter_lock: object
    next_replica: list[int]


class DatasetMemberKey(NamedTuple):
    """Immutable dataset, member, and decoder identity for decoded storage."""

    dataset: DatasetDescriptor
    blob: DatasetBlobDescriptor
    byte_offset: int
    byte_length: int
    member_sha256: str
    decoder: tuple[str | int, ...]


def _decoded_tensor_bytes(values: torch.Tensor) -> int:
    """Measure the complete CPU storage retained by one decoded tensor."""

    match values.device.type:
        case "cpu":
            return values.untyped_storage().nbytes()
        case unsupported:
            raise ValueError(
                "decoded tensor cache requires CPU storage, got "
                f"{unsupported!r}"
            )


class DecodedTensorCache:
    """One run-scoped byte-bounded LRU of immutable decoded CPU tensors."""

    def __init__(self, byte_capacity: int) -> None:
        if type(byte_capacity) is not int or byte_capacity <= 0:
            raise ValueError(
                "decoded tensor cache byte capacity must be positive"
            )
        self.byte_capacity = byte_capacity
        self._byte_count = 0
        self._members: OrderedDict[
            DatasetMemberKey,
            torch.Tensor,
        ] = OrderedDict()
        self._lock = threading.Lock()

    def find(self, key: DatasetMemberKey) -> torch.Tensor | None:
        """Return and promote one retained tensor, or the literal cache miss."""

        with self._lock:
            match self._members.get(key):
                case torch.Tensor() as values:
                    self._members.move_to_end(key)
                    return values
                case None:
                    return None

    def retain(
        self,
        key: DatasetMemberKey,
        values: torch.Tensor,
    ) -> torch.Tensor:
        """Retain one fitting tensor, leaving oversized values request-local."""

        byte_count = _decoded_tensor_bytes(values)
        with self._lock:
            match self._members.get(key):
                case torch.Tensor() as retained:
                    self._members.move_to_end(key)
                    return retained
                case None:
                    pass
            if byte_count > self.byte_capacity:
                return values
            while self._byte_count + byte_count > self.byte_capacity:
                _, evicted = self._members.popitem(last=False)
                self._byte_count -= _decoded_tensor_bytes(evicted)
            self._members[key] = values
            self._byte_count += byte_count
            return values


class LocalDatasetReplica(NamedTuple):
    descriptor: DatasetDescriptor
    blob_paths: Mapping[str, Path]


class PublishedDatasetReplica(NamedTuple):
    """One locally published content-addressed dataset replica."""

    directory: Path
    descriptor_path: Path
    descriptor: DatasetDescriptor


class CpuTensorByteView(NamedTuple):
    """A byte view whose owner keeps the referenced tensor storage alive."""

    owner: torch.Tensor
    view: memoryview


def _blob_payload(blobs: Sequence[DatasetBlobDescriptor]) -> list[dict[str, object]]:
    return [
        {
            "name": blob.name,
            "sha256": blob.sha256,
            "byte_length": blob.byte_length,
        }
        for blob in blobs
    ]


def _dataset_digest(blobs: Sequence[DatasetBlobDescriptor]) -> str:
    return canonical_json_sha256(_blob_payload(blobs))


def _validated_dataset_descriptor(
    descriptor: DatasetDescriptor,
) -> DatasetDescriptor:
    if not isinstance(descriptor, DatasetDescriptor):
        raise TypeError(f"unsupported dataset descriptor {descriptor!r}")
    identity, digest, blobs = descriptor
    if type(identity) is not str or type(digest) is not str or type(blobs) is not tuple:
        raise TypeError(f"unsupported dataset descriptor {descriptor!r}")
    typed_blobs = all(isinstance(blob, DatasetBlobDescriptor) for blob in blobs)
    names = tuple(blob.name for blob in blobs) if typed_blobs else ()
    valid_blobs = typed_blobs and all(
        type(blob.name) is str
        and blob.name not in ("", ".", "..")
        and Path(blob.name).name == blob.name
        and type(blob.sha256) is str
        and valid_sha256_identity(blob.sha256)
        and type(blob.byte_length) is int
        and blob.byte_length >= 0
        for blob in blobs
    )
    if not (
        identity
        and blobs
        and valid_blobs
        and len(set(names)) == len(names)
        and valid_sha256_identity(digest)
        and digest == _dataset_digest(blobs)
    ):
        raise ValueError(f"invalid dataset descriptor {descriptor!r}")
    return descriptor


def make_dataset_descriptor(
    identity: str,
    blobs: Sequence[DatasetBlobDescriptor],
) -> DatasetDescriptor:
    """Construct one descriptor whose digest is derived from exact blobs."""

    declared = tuple(blobs)
    return _validated_dataset_descriptor(
        DatasetDescriptor(identity, _dataset_digest(declared), declared)
    )


def dataset_descriptor_from_mapping(
    values: Mapping[str, object],
) -> DatasetDescriptor:
    match values:
        case {
            "format": "attn_demo_dataset_v1",
            "identity": str() as identity,
            "digest": str() as digest,
            "blobs": list() as blob_values,
            **remaining,
        } if not remaining:
            pass
        case malformed:
            raise TypeError(f"unsupported dataset descriptor {malformed!r}")
    blob_fields = frozenset(DatasetBlobDescriptor._fields)
    if any(
        not isinstance(value, Mapping)
        or frozenset(value) != blob_fields
        for value in blob_values
    ):
        raise TypeError(f"dataset {identity!r} has malformed blobs")
    blobs = tuple(DatasetBlobDescriptor(**value) for value in blob_values)
    return _validated_dataset_descriptor(
        DatasetDescriptor(identity, digest, blobs)
    )


def content_addressed_dataset_descriptor_from_mapping(
    values: Mapping[str, object],
) -> DatasetDescriptor:
    """Parse the sole exact configuration reference to an immutable dataset."""

    match values:
        case {
            "case": "content_addressed_blobs_v1",
            "descriptor": Mapping() as descriptor,
            **remaining,
        } if not remaining:
            return dataset_descriptor_from_mapping(descriptor)
        case malformed:
            raise TypeError(
                f"unsupported content-addressed dataset reference {malformed!r}"
            )


def dataset_discovery_config_from_mapping(
    values: Mapping[str, object],
) -> DatasetDiscoveryConfig:
    expected_fields = frozenset(DatasetDiscoveryConfig._fields)
    match values:
        case {
            "seed_endpoints": list() as seed_endpoints,
        } if frozenset(values) == expected_fields:
            pass
        case malformed:
            raise TypeError(
                f"unsupported dataset discovery configuration {malformed!r}"
            )
    config = DatasetDiscoveryConfig(
        **(dict(values) | {"seed_endpoints": tuple(seed_endpoints)})
    )
    if not all(type(value) is str for value in config.seed_endpoints):
        raise TypeError("dataset seed endpoints must be strings")
    endpoints = tuple(_parse_endpoint(value) for value in config.seed_endpoints)
    valid = (
        type(config.multicast_group) is str
        and ipaddress.ip_address(config.multicast_group).is_multicast
        and type(config.multicast_port) is int
        and 1 <= config.multicast_port <= 65535
        and type(config.discovery_timeout_seconds) in (int, float)
        and math.isfinite(config.discovery_timeout_seconds)
        and config.discovery_timeout_seconds > 0.0
        and type(config.range_timeout_seconds) in (int, float)
        and math.isfinite(config.range_timeout_seconds)
        and config.range_timeout_seconds > 0.0
        and type(config.range_retry_count) is int
        and config.range_retry_count >= 0
        and type(config.desired_replica_count) is int
        and config.desired_replica_count > 0
        and type(config.range_worker_count) is int
        and config.range_worker_count > 0
        and all(
            endpoint.host and 1 <= endpoint.port <= 65535
            for endpoint in endpoints
        )
        and len(set(endpoints)) == len(endpoints)
    )
    if not valid:
        raise ValueError(f"invalid dataset discovery configuration {values!r}")
    return config._replace(
        discovery_timeout_seconds=float(config.discovery_timeout_seconds),
        range_timeout_seconds=float(config.range_timeout_seconds),
    )


def dataset_discovery_config_mapping(
    config: DatasetDiscoveryConfig,
) -> dict[str, object]:
    """Serialize the one pure-data replica discovery product."""

    values = {
        **{
            name: value
            for name, value in config._asdict().items()
            if name != "seed_endpoints"
        },
        "seed_endpoints": list(config.seed_endpoints),
    }
    dataset_discovery_config_from_mapping(values)
    return values


def open_local_dataset_replica(
    descriptor: DatasetDescriptor,
    root: str | Path,
) -> LocalDatasetReplica:
    descriptor = _validated_dataset_descriptor(descriptor)
    directory = Path(root).expanduser().resolve()
    paths = {blob.name: directory / blob.name for blob in descriptor.blobs}
    for blob in descriptor.blobs:
        path = paths[blob.name]
        if (
            path.stat().st_size != blob.byte_length
            or file_sha256(path) != blob.sha256
        ):
            raise ValueError(
                f"local dataset replica does not match {descriptor.identity}: {path}"
            )
    return LocalDatasetReplica(descriptor, paths)


def _json_line(connection: socket.socket, values: Mapping[str, object]) -> None:
    connection.sendall(json.dumps(values, separators=(",", ":")).encode() + b"\n")


def _read_json_line(stream) -> Mapping[str, object]:
    return json.loads(stream.readline())


def dataset_descriptor_mapping(
    descriptor: DatasetDescriptor,
) -> dict[str, object]:
    """Publish the canonical JSON relation for a computed descriptor."""

    descriptor = _validated_dataset_descriptor(descriptor)
    return {
        "format": DATASET_DESCRIPTOR_FORMAT,
        "identity": descriptor.identity,
        "digest": descriptor.digest,
        "blobs": _blob_payload(descriptor.blobs),
    }


def publish_dataset_descriptor(
    directory: str | Path,
    descriptor: DatasetDescriptor,
    *,
    filename: str = "dataset_descriptor.json",
) -> PublishedDatasetReplica:
    """Publish and return the one canonical local replica identity product."""

    root = Path(directory)
    path = root / filename
    write_json_atomic(path, dataset_descriptor_mapping(descriptor), indent=2)
    return PublishedDatasetReplica(root, path, descriptor)


def cpu_tensor_byte_view(values: torch.Tensor) -> CpuTensorByteView:
    """Expose owned contiguous CPU storage as bytes without a NumPy adapter."""

    match (values.device.type, values.layout, values.is_contiguous()):
        case ("cpu", torch.strided, True):
            byte_count = values.numel() * values.element_size()
        case _:
            raise ValueError(
                "tensor byte transport requires contiguous strided CPU storage"
            )
    match byte_count:
        case 0:
            view = memoryview(bytearray())
        case _:
            storage = (ctypes.c_ubyte * byte_count).from_address(
                values.data_ptr()
            )
            view = memoryview(storage).cast("B")
    return CpuTensorByteView(owner=values, view=view)


def _serve_connection(
    replicas: Mapping[tuple[str, str], LocalDatasetReplica],
    counters: dict[str, float | int],
    counter_lock: threading.Lock,
    connection: socket.socket,
) -> None:
    transferred = 0
    with connection:
        request = _read_json_line(connection.makefile("rb", buffering=0))
        operation = str(request["operation"])
        if operation == "describe":
            identity = str(request["identity"])
            digest = str(request["digest"])
            replica = replicas.get((identity, digest))
            _json_line(
                connection,
                {
                    "protocol": DATASET_SERVICE_PROTOCOL,
                    "available": replica is not None,
                    "descriptor": (
                        None
                        if replica is None
                        else dataset_descriptor_mapping(replica.descriptor)
                    ),
                },
            )
        elif operation == "metrics":
            with counter_lock:
                values = dict(counters)
            values["wall_seconds"] = time.monotonic() - float(values["started_at"])
            values["process_cpu_seconds"] = (
                time.process_time() - float(values["started_cpu_at"])
            )
            _json_line(connection, {"protocol": DATASET_SERVICE_PROTOCOL, **values})
        else:
            identity = str(request["identity"])
            digest = str(request["digest"])
            replica = replicas[(identity, digest)]
            blob_name = str(request["blob_name"])
            byte_offset = int(request["byte_offset"])
            byte_length = int(request["byte_length"])
            descriptor = next(
                blob for blob in replica.descriptor.blobs if blob.name == blob_name
            )
            if (
                byte_offset < 0
                or byte_length < 0
                or byte_offset + byte_length > descriptor.byte_length
            ):
                raise ValueError("dataset byte range exceeds the declared blob")
            _json_line(
                connection,
                {
                    "protocol": DATASET_SERVICE_PROTOCOL,
                    "byte_length": byte_length,
                },
            )
            with replica.blob_paths[blob_name].open("rb") as source:
                transferred = connection.sendfile(
                    source,
                    offset=byte_offset,
                    count=byte_length,
                )
    if operation == "read":
        with counter_lock:
            counters["range_request_count"] = (
                int(counters["range_request_count"]) + 1
            )
            counters["bytes_sent"] = int(counters["bytes_sent"]) + transferred


def _serve_discovery(
    replicas: Mapping[tuple[str, str], LocalDatasetReplica],
    *,
    group: str,
    port: int,
    service_port: int,
) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP) as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("", port))
        membership = socket.inet_aton(group) + socket.inet_aton("0.0.0.0")
        listener.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, membership)
        while True:
            payload, address = listener.recvfrom(65536)
            request = json.loads(payload)
            key = (str(request["identity"]), str(request["digest"]))
            if request["protocol"] == DATASET_SERVICE_PROTOCOL and key in replicas:
                listener.sendto(
                    json.dumps(
                        {
                            "protocol": DATASET_SERVICE_PROTOCOL,
                            "identity": key[0],
                            "digest": key[1],
                            "port": service_port,
                        },
                        separators=(",", ":"),
                    ).encode(),
                    address,
                )


def serve_dataset_replicas(
    replicas: Sequence[LocalDatasetReplica],
    *,
    host: str,
    port: int,
    worker_count: int,
    multicast_group: str,
    multicast_port: int,
) -> None:
    """Serve verified immutable blobs and advertise them on the local fabric."""

    catalog = {
        (replica.descriptor.identity, replica.descriptor.digest): replica
        for replica in replicas
    }
    counters: dict[str, float | int] = {
        "started_at": time.monotonic(),
        "started_cpu_at": time.process_time(),
        "range_request_count": 0,
        "bytes_sent": 0,
    }
    counter_lock = threading.Lock()
    threading.Thread(
        target=_serve_discovery,
        kwargs={
            "replicas": catalog,
            "group": multicast_group,
            "port": multicast_port,
            "service_port": port,
        },
        daemon=True,
        name="dataset-discovery",
    ).start()
    with ThreadPoolExecutor(
        max_workers=worker_count,
        thread_name_prefix="dataset-range",
    ) as workers:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind((host, port))
            listener.listen(max(128, worker_count * 8))
            while True:
                connection, _ = listener.accept()
                workers.submit(
                    _serve_connection,
                    catalog,
                    counters,
                    counter_lock,
                    connection,
                )


def _parse_endpoint(value: str) -> DatasetReplicaEndpoint:
    host, port = value.rsplit(":", 1)
    return DatasetReplicaEndpoint(host, int(port))


def _describe_endpoint(
    endpoint: DatasetReplicaEndpoint,
    descriptor: DatasetDescriptor,
    timeout: float,
) -> DatasetReplicaEndpoint | None:
    with socket.create_connection(
        (endpoint.host, endpoint.port),
        timeout=timeout,
    ) as connection:
        _json_line(
            connection,
            {
                "protocol": DATASET_SERVICE_PROTOCOL,
                "operation": "describe",
                "identity": descriptor.identity,
                "digest": descriptor.digest,
            },
        )
        response = _read_json_line(connection.makefile("rb", buffering=0))
    return endpoint if bool(response["available"]) else None


def discover_dataset_replicas(
    descriptor: DatasetDescriptor,
    config: DatasetDiscoveryConfig,
) -> tuple[DatasetReplicaEndpoint, ...]:
    endpoints: set[DatasetReplicaEndpoint] = set()
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP) as client:
        client.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 1)
        client.settimeout(config.discovery_timeout_seconds)
        client.sendto(
            json.dumps(
                {
                    "protocol": DATASET_SERVICE_PROTOCOL,
                    "identity": descriptor.identity,
                    "digest": descriptor.digest,
                },
                separators=(",", ":"),
            ).encode(),
            (config.multicast_group, config.multicast_port),
        )
        deadline = time.monotonic() + config.discovery_timeout_seconds
        while time.monotonic() < deadline:
            try:
                payload, address = client.recvfrom(65536)
            except TimeoutError:
                break
            response = json.loads(payload)
            if (
                response["protocol"] == DATASET_SERVICE_PROTOCOL
                and response["identity"] == descriptor.identity
                and response["digest"] == descriptor.digest
            ):
                endpoints.add(
                    DatasetReplicaEndpoint(address[0], int(response["port"]))
                )
    for value in config.seed_endpoints:
        endpoint = _parse_endpoint(value)
        try:
            available = _describe_endpoint(
                endpoint,
                descriptor,
                config.discovery_timeout_seconds,
            )
        except OSError:
            available = None
        if available is not None:
            endpoints.add(available)
    return tuple(sorted(endpoints))


def _read_range(
    endpoint: DatasetReplicaEndpoint,
    descriptor: DatasetDescriptor,
    requested: DatasetByteRange,
    destination: torch.Tensor,
    timeout: float,
) -> None:
    with socket.create_connection(
        (endpoint.host, endpoint.port),
        timeout=timeout,
    ) as connection:
        _json_line(
            connection,
            {
                "protocol": DATASET_SERVICE_PROTOCOL,
                "operation": "read",
                "identity": descriptor.identity,
                "digest": descriptor.digest,
                "blob_name": requested.blob_name,
                "byte_offset": requested.byte_offset,
                "byte_length": requested.byte_length,
            },
        )
        stream = connection.makefile("rb", buffering=0)
        response = _read_json_line(stream)
        if response != {
            "protocol": DATASET_SERVICE_PROTOCOL,
            "byte_length": requested.byte_length,
        }:
            raise ValueError("dataset service returned a different byte count")
        target = cpu_tensor_byte_view(destination)
        received = 0
        while received < len(target.view):
            count = stream.readinto(target.view[received:])
            if not count:
                raise EOFError("dataset service ended a range response early")
            received += count


def _read_range_from_replicas(
    client: DatasetClient,
    replica_start: int,
    requested: DatasetByteRange,
    destination: torch.Tensor,
) -> int:
    """Read one complete range, rotating replicas after transport failures."""

    last_failure = None
    for attempt in range(client.config.range_retry_count + 1):
        endpoint = client.replicas[
            (replica_start + attempt) % len(client.replicas)
        ]
        try:
            _read_range(
                endpoint,
                client.descriptor,
                requested,
                destination,
                client.config.range_timeout_seconds,
            )
            return attempt
        except (OSError, EOFError, ValueError, json.JSONDecodeError) as failure:
            last_failure = failure
    raise RuntimeError(
        " ".join(
            (
                f"dataset={client.descriptor.identity}",
                f"blob={requested.blob_name}",
                f"offset={requested.byte_offset}",
                f"length={requested.byte_length}",
                "exhausted every configured range retry",
            )
        )
    ) from last_failure


def _service_metrics(
    endpoint: DatasetReplicaEndpoint,
    timeout: float,
) -> Mapping[str, object]:
    with socket.create_connection(
        (endpoint.host, endpoint.port),
        timeout=timeout,
    ) as connection:
        _json_line(
            connection,
            {"protocol": DATASET_SERVICE_PROTOCOL, "operation": "metrics"},
        )
        return _read_json_line(connection.makefile("rb", buffering=0))


def open_dataset_client(
    descriptor: DatasetDescriptor,
    config: DatasetDiscoveryConfig,
) -> DatasetClient:
    descriptor = _validated_dataset_descriptor(descriptor)
    replicas = discover_dataset_replicas(descriptor, config)
    if not replicas:
        raise RuntimeError(
            " ".join(
                (
                    f"no reachable replica for dataset={descriptor.identity}",
                    f"digest={descriptor.digest}",
                )
            )
        )
    if len(replicas) < config.desired_replica_count:
        warnings.warn(
            " ".join(
                (
                    f"dataset={descriptor.identity}",
                    f"digest={descriptor.digest}",
                    f"reachable_replicas={len(replicas)}",
                    f"desired_replicas={config.desired_replica_count}",
                    "training will stream from the available replica set",
                )
            ),
            stacklevel=2,
        )
    client_counters: dict[str, float | int] = {
        "range_count": 0,
        "range_retry_count": 0,
        "bytes_received": 0,
        "range_wait_seconds": 0.0,
        "range_cpu_seconds": 0.0,
    }
    client_counter_lock = threading.Lock()
    next_replica = [0]

    return DatasetClient(
        descriptor=descriptor,
        replicas=replicas,
        desired_replica_count=config.desired_replica_count,
        config=config,
        counters=client_counters,
        counter_lock=client_counter_lock,
        next_replica=next_replica,
    )


def _validated_range_destination(
    descriptor: DatasetDescriptor,
    requested: DatasetByteRange,
    destination: torch.Tensor,
) -> tuple[DatasetByteRange, torch.Tensor]:
    if not isinstance(requested, DatasetByteRange):
        raise TypeError(f"malformed dataset byte range {requested!r}")
    blob_name, byte_offset, byte_length = requested
    if (
        type(blob_name) is not str
        or type(byte_offset) is not int
        or type(byte_length) is not int
    ):
        raise TypeError(f"malformed dataset byte range {requested!r}")
    matches = tuple(
        blob for blob in descriptor.blobs if blob.name == blob_name
    )
    target = cpu_tensor_byte_view(destination)
    match matches:
        case (blob,) if (
            byte_offset >= 0
            and byte_length >= 0
            and byte_offset + byte_length <= blob.byte_length
            and len(target.view) == byte_length
        ):
            return requested, destination
        case _:
            raise ValueError(
                f"dataset range/destination does not match blob {blob_name!r}: "
                f"offset={byte_offset}, request_bytes={byte_length}, "
                f"destination_bytes={len(target.view)}"
            )


def read_dataset_ranges(
    client: DatasetClient,
    ranges: Sequence[DatasetByteRange],
    destinations: Sequence[torch.Tensor],
) -> None:
    retained_ranges = tuple(ranges)
    retained_destinations = tuple(destinations)
    if len(retained_ranges) != len(retained_destinations):
        raise ValueError(
            "dataset ranges and destinations have different cardinalities: "
            f"{len(retained_ranges)} != {len(retained_destinations)}"
        )
    prepared = tuple(
        _validated_range_destination(
            client.descriptor,
            requested,
            destination,
        )
        for requested, destination in zip(
            retained_ranges,
            retained_destinations,
            strict=True,
        )
    )
    wait_started = time.perf_counter()
    cpu_started = time.process_time()
    with client.counter_lock:
        replica_base = client.next_replica[0]
        client.next_replica[0] = (
            replica_base + len(prepared)
        ) % len(client.replicas)
    with ThreadPoolExecutor(
        max_workers=client.config.range_worker_count,
        thread_name_prefix="dataset-client",
    ) as workers:
        futures = tuple(
            workers.submit(
                _read_range_from_replicas,
                client,
                replica_base + index,
                requested,
                destination,
            )
            for index, (requested, destination) in enumerate(prepared)
        )
        range_retry_count = sum(future.result() for future in futures)
    with client.counter_lock:
        client.counters["range_count"] = int(
            client.counters["range_count"]
        ) + len(prepared)
        client.counters["range_retry_count"] = int(
            client.counters["range_retry_count"]
        ) + range_retry_count
        client.counters["bytes_received"] = int(
            client.counters["bytes_received"]
        ) + sum(item.byte_length for item, _ in prepared)
        client.counters["range_wait_seconds"] = float(
            client.counters["range_wait_seconds"]
        ) + (time.perf_counter() - wait_started)
        client.counters["range_cpu_seconds"] = float(
            client.counters["range_cpu_seconds"]
        ) + (time.process_time() - cpu_started)


def read_dataset_position_rows(
    client: DatasetClient,
    blob_name: str,
    row_positions: torch.Tensor,
    *,
    row_scalar_count: int,
    scalar_dtype: torch.dtype,
    device: torch.device | str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Read only requested fixed-width blob rows through coalesced ranges.

    ``row_positions`` may be device-resident, arbitrarily ordered, and
    repeated. The first result contains each requested source row once in
    sorted source order. The second result is request-aligned and indexes that
    packed value tensor, so order and duplicates survive without repeated I/O.

    Contiguous requested rows become one service byte range and one slice of a
    bounded pinned destination. Only the compact coalesced range descriptors
    cross to CPU for service I/O; the request relation and returned alignment
    remain device tensors. This is a source-neutral transport operation: row
    meaning, coefficient meaning, and source scheduling stay with its caller.
    """

    target = torch.device(device)
    requested = row_positions.reshape(-1).to(dtype=torch.int64)
    packed_positions, requested_to_packed = torch.unique(
        requested,
        sorted=True,
        return_inverse=True,
    )
    packed = torch.empty(
        (packed_positions.shape[0], row_scalar_count),
        dtype=scalar_dtype,
        pin_memory=target.type == "cuda",
    )
    match packed_positions.shape[0]:
        case 0:
            return (
                packed.to(device=target, non_blocking=target.type == "cuda"),
                requested_to_packed.to(
                    device=target,
                    non_blocking=target.type == "cuda",
                ),
            )
        case _:
            pass

    discontinuities = packed_positions[1:].ne(
        packed_positions[:-1] + 1
    )
    discontinuity_positions = torch.nonzero(discontinuities).flatten() + 1
    range_starts = torch.cat(
        (
            torch.zeros(
                1,
                dtype=torch.int64,
                device=packed_positions.device,
            ),
            discontinuity_positions,
        )
    )
    range_stops = torch.cat(
        (
            discontinuity_positions,
            torch.full(
                (1,),
                packed_positions.shape[0],
                dtype=torch.int64,
                device=packed_positions.device,
            ),
        )
    )
    source_starts = packed_positions.index_select(0, range_starts)
    range_counts = range_stops - range_starts
    descriptor_values = torch.stack(
        (source_starts, range_counts, range_starts)
    ).to(device="cpu")
    row_bytes = row_scalar_count * torch.empty(
        (),
        dtype=scalar_dtype,
    ).element_size()
    ranges = tuple(
        DatasetByteRange(
            blob_name=blob_name,
            byte_offset=int(descriptor_values[0, position]) * row_bytes,
            byte_length=int(descriptor_values[1, position]) * row_bytes,
        )
        for position in range(descriptor_values.shape[1])
    )
    destinations = tuple(
        packed[
            int(descriptor_values[2, position]) : (
                int(descriptor_values[2, position])
                + int(descriptor_values[1, position])
            )
        ]
        .view(torch.uint8)
        .reshape(-1)
        for position in range(descriptor_values.shape[1])
    )
    read_dataset_ranges(client, ranges, destinations)
    return (
        packed.to(device=target, non_blocking=target.type == "cuda"),
        requested_to_packed.to(
            device=target,
            non_blocking=target.type == "cuda",
        ),
    )


def read_dataset_blob(
    client: DatasetClient,
    name: str,
    *,
    maximum_byte_length: int | None = None,
) -> bytes:
    matches = tuple(
        item for item in client.descriptor.blobs if item.name == name
    )
    match matches:
        case (blob,):
            pass
        case _:
            raise ValueError(
                f"dataset {client.descriptor.identity!r} does not declare "
                f"one blob {name!r}"
            )
    if maximum_byte_length is not None and (
        type(maximum_byte_length) is not int or maximum_byte_length < 0
    ):
        raise ValueError(
            f"invalid maximum dataset blob length {maximum_byte_length!r}"
        )
    if (
        maximum_byte_length is not None
        and blob.byte_length > maximum_byte_length
    ):
        raise ValueError(
            f"dataset blob {name!r} exceeds its bounded read length"
        )
    destination = torch.empty(blob.byte_length, dtype=torch.uint8)
    read_dataset_ranges(
        client,
        (DatasetByteRange(name, 0, blob.byte_length),),
        (destination,),
    )
    owned_view = cpu_tensor_byte_view(destination)
    return bytes(owned_view.view)


def dataset_client_metrics(client: DatasetClient) -> Mapping[str, float | int]:
    with client.counter_lock:
        return dict(client.counters)


def dataset_service_metrics(
    client: DatasetClient,
) -> tuple[Mapping[str, object], ...]:
    return tuple(
        _service_metrics(endpoint, client.config.range_timeout_seconds)
        for endpoint in client.replicas
    )


__all__ = [
    "content_addressed_dataset_descriptor_from_mapping",
    "DATASET_DESCRIPTOR_FORMAT",
    "DATASET_SERVICE_PROTOCOL",
    "DatasetBlobDescriptor",
    "DatasetByteRange",
    "DatasetClient",
    "DatasetMemberKey",
    "DecodedTensorCache",
    "DatasetDescriptor",
    "DatasetDiscoveryConfig",
    "DatasetReplicaEndpoint",
    "LocalDatasetReplica",
    "PublishedDatasetReplica",
    "CpuTensorByteView",
    "cpu_tensor_byte_view",
    "dataset_descriptor_from_mapping",
    "dataset_descriptor_mapping",
    "dataset_discovery_config_from_mapping",
    "dataset_discovery_config_mapping",
    "discover_dataset_replicas",
    "dataset_client_metrics",
    "dataset_service_metrics",
    "make_dataset_descriptor",
    "open_dataset_client",
    "open_local_dataset_replica",
    "publish_dataset_descriptor",
    "read_dataset_blob",
    "read_dataset_position_rows",
    "read_dataset_ranges",
    "serve_dataset_replicas",
]
