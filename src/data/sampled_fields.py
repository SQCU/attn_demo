"""Source-neutral ragged sampled-field storage."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple, TypeVar, cast

import torch

from .finite_schedule import exclusive_prefix_offsets
from .source_sampling import packed_owner_ids


_TensorProduct = TypeVar("_TensorProduct", bound=tuple)
_ByteTerm = (
    tuple[torch.Tensor | int, torch.dtype]
    | tuple[torch.Tensor | int, torch.dtype, int]
)


_SAMPLED_FIELD_REDUCTION_CHUNK_ROWS = 65536


class PackedSampledFieldGeometry(NamedTuple):
    """Value-free ragged sampled-field domain and codomain declaration."""

    document_offsets: torch.Tensor
    domain_extents: torch.Tensor
    runtime_scalar_counts: torch.Tensor


class PackedSampledFields(NamedTuple):
    """Ragged sampled fields with runtime codomain width C."""

    values: torch.Tensor
    geometry: PackedSampledFieldGeometry


class PackedScalarLaneToRGBPresentation(NamedTuple):
    """Per-document source-authored scalar-lane projection to display RGB."""

    scalar_lane_positions: torch.Tensor


class BytePartition(NamedTuple):
    """One capacity-bounded ordered document partition."""

    document_intervals: tuple[tuple[int, int], ...]
    byte_capacity: int


class RowRoute(NamedTuple):
    """One document partition lowered to a concrete row layout."""

    partition: BytePartition
    row_intervals: torch.Tensor
    row_offsets: tuple[int, ...]


def sum_byte_terms(
    reference: torch.Tensor,
    terms: Sequence[_ByteTerm],
) -> torch.Tensor:
    """Exact elementwise byte sum over declared ``(count, dtype[, mult])`` terms."""

    total = torch.zeros_like(reference)
    scalar_bytes = 0
    for term in terms:
        match term:
            case (count, dtype):
                weight = dtype.itemsize
            case (count, dtype, multiplier):
                weight = multiplier * dtype.itemsize
        match count:
            case torch.Tensor():
                total = total + count * weight
            case int():
                scalar_bytes += count * weight
    return total + scalar_bytes if scalar_bytes else total


def product_to(
    product: _TensorProduct,
    device: torch.device | str,
) -> _TensorProduct:
    """Move a tensor product in coalesced device/dtype buffers."""

    target = torch.device(device)
    moved: dict[int, object] = {}
    visited: set[int] = set()
    transfers: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = {}

    def collect(value: object) -> None:
        identity = id(value)
        if identity in visited:
            return
        visited.add(identity)
        match value:
            case torch.Tensor() as tensor:
                if tensor.device == target:
                    moved[identity] = tensor
                else:
                    transfers.setdefault((tensor.device, tensor.dtype), []).append(tensor)
            case tuple() as values:
                for item in values:
                    collect(item)

    collect(product)
    for tensors in transfers.values():
        packed = torch.cat(tuple(tensor.reshape(-1) for tensor in tensors)).to(device=target)
        offset = 0
        for tensor in tensors:
            size = tensor.numel()
            moved[id(tensor)] = packed.narrow(0, offset, size).reshape(tensor.shape)
            offset += size

    def transfer(value: object) -> object:
        identity = id(value)
        if identity in moved:
            return moved[identity]
        match value:
            case tuple() as named if hasattr(named, "_fields"):
                result = type(named)(*(transfer(item) for item in named))
            case tuple() as values:
                result = tuple(transfer(item) for item in values)
            case _:
                return value
        moved[identity] = result
        return result

    return cast(_TensorProduct, transfer(product))


def sampled_field_document_byte_counts(
    geometry: PackedSampledFieldGeometry,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Measure each document's complete sampled-field value storage."""

    return (
        geometry.document_offsets.diff()
        * geometry.runtime_scalar_counts.to(torch.int64)
        * dtype.itemsize
    )


def byte_partitions(
    document_byte_counts: tuple[torch.Tensor, ...],
    byte_capacity: int,
    device: torch.device | str,
) -> tuple[BytePartition, ...]:
    """Partition source groups through one construction-time host transfer."""

    if byte_capacity <= 0:
        raise ValueError("value acquisition byte capacity must be positive")
    counts = torch.cat(tuple(
        values.to(dtype=torch.int64, device=device)
        for values in document_byte_counts
    )).to(device="cpu").tolist()
    partitions = []
    count_begin = 0
    for values in document_byte_counts:
        group_counts = counts[count_begin:count_begin + values.shape[0]]
        intervals = []
        begin = 0
        while begin < len(group_counts):
            limit = begin + 1
            used = group_counts[begin]
            while (
                limit < len(group_counts)
                and used + group_counts[limit] <= byte_capacity
            ):
                used += group_counts[limit]
                limit += 1
            intervals.append((begin, limit))
            begin = limit
        partitions.append(BytePartition(tuple(intervals), byte_capacity))
        count_begin += values.shape[0]
    return tuple(partitions)


def row_routes(
    partitions: tuple[BytePartition, ...],
    document_row_offsets: tuple[torch.Tensor, ...],
) -> tuple[RowRoute, ...]:
    """Lower source partitions and retain one bulk host dispatch projection."""

    row_intervals = tuple(
        offsets.index_select(
            0,
            offsets.new_tensor(partition.document_intervals).reshape(-1),
        ).reshape(-1, 2)
        for partition, offsets in zip(
            partitions,
            document_row_offsets,
            strict=True,
        )
    )
    dispatch = torch.cat(document_row_offsets).to(device="cpu").tolist()
    routes = []
    dispatch_begin = 0
    for partition, intervals, offsets in zip(
        partitions,
        row_intervals,
        document_row_offsets,
        strict=True,
    ):
        dispatch_limit = dispatch_begin + offsets.shape[0]
        routes.append(RowRoute(
            partition,
            intervals,
            tuple(dispatch[dispatch_begin:dispatch_limit]),
        ))
        dispatch_begin = dispatch_limit
    return tuple(routes)


def identity_scalar_lane_to_rgb_presentation(
    document_count: int,
    device: torch.device | str,
) -> PackedScalarLaneToRGBPresentation:
    """Declare the explicit identity RGB functional for an RGB source."""

    return PackedScalarLaneToRGBPresentation(
        torch.arange(3, dtype=torch.int64, device=device)[None].expand(
            document_count,
            3,
        )
    )


class SampledFieldDocumentErrorEnergy(NamedTuple):
    """Compact per-document error, target energy, and live scalar counts."""

    squared_error: torch.Tensor
    target_energy: torch.Tensor
    scalar_counts: torch.Tensor


def sampled_field_live_row_squared_error(
    target: PackedSampledFields,
    reconstruction: PackedSampledFields,
) -> torch.Tensor:
    """Measure each row over exactly the target-declared live value lanes."""

    target_storage = target.values
    reconstruction_storage = reconstruction.values
    geometry = target.geometry
    scalar_capacity = target_storage.shape[1]
    scalar_lanes = torch.arange(
        scalar_capacity,
        dtype=torch.int64,
        device=target_storage.device,
    )
    document_ids = packed_owner_ids(geometry.document_offsets)
    row_squared_error = torch.empty(
        target_storage.shape[0],
        dtype=torch.float64,
        device=target_storage.device,
    )
    for begin in range(
        0,
        target_storage.shape[0],
        _SAMPLED_FIELD_REDUCTION_CHUNK_ROWS,
    ):
        row_slice = slice(
            begin,
            min(
                begin + _SAMPLED_FIELD_REDUCTION_CHUNK_ROWS,
                target_storage.shape[0],
            ),
        )
        live = scalar_lanes[None, :] < geometry.runtime_scalar_counts.index_select(
            0,
            document_ids[row_slice],
        )[:, None]
        row_positions = torch.arange(
            row_slice.start,
            row_slice.stop,
            dtype=torch.int64,
            device=target_storage.device,
        )
        difference = (
            target_storage[row_slice, :scalar_capacity].to(torch.float64)
            - reconstruction_storage.index_select(
                0,
                row_positions,
            ).index_select(1, scalar_lanes).to(torch.float64)
        )
        row_squared_error[row_slice] = torch.where(
            live,
            difference.square(),
            0.0,
        ).sum(1)
    return row_squared_error


def sampled_field_document_error_energy(
    target: PackedSampledFields,
    reconstruction: PackedSampledFields,
) -> SampledFieldDocumentErrorEnergy:
    """Reduce a coordinate-aligned field pair by ragged document."""

    target_storage = target.values
    geometry = target.geometry
    document_count = geometry.document_offsets.shape[0] - 1
    document_ids = packed_owner_ids(geometry.document_offsets)
    squared_error = torch.zeros(
        document_count,
        dtype=torch.float64,
        device=target_storage.device,
    ).index_add_(
        0,
        document_ids,
        sampled_field_live_row_squared_error(target, reconstruction),
    )
    target_energy = torch.zeros_like(squared_error)
    scalar_capacity = target_storage.shape[1]
    scalar_lanes = torch.arange(
        scalar_capacity,
        dtype=torch.int64,
        device=target_storage.device,
    )
    for begin in range(
        0,
        target_storage.shape[0],
        _SAMPLED_FIELD_REDUCTION_CHUNK_ROWS,
    ):
        row_slice = slice(
            begin,
            min(
                begin + _SAMPLED_FIELD_REDUCTION_CHUNK_ROWS,
                target_storage.shape[0],
            ),
        )
        row_documents = document_ids[row_slice]
        live = scalar_lanes[None, :] < geometry.runtime_scalar_counts.index_select(
            0,
            row_documents,
        )[:, None]
        target_values = target_storage[row_slice, :scalar_capacity].to(
            torch.float64
        )
        target_energy.index_add_(
            0,
            row_documents,
            torch.where(live, target_values.square(), 0.0).sum(1),
        )
    return SampledFieldDocumentErrorEnergy(
        squared_error=squared_error,
        target_energy=target_energy,
        scalar_counts=(
            geometry.document_offsets.diff()
            * geometry.runtime_scalar_counts.to(torch.int64)
        ),
    )


def packed_sampled_field_geometry(
    domain_extents: torch.Tensor,
    runtime_scalar_counts: torch.Tensor,
) -> PackedSampledFieldGeometry:
    """Compile one ragged field geometry from literal document operands."""

    return PackedSampledFieldGeometry(
        document_offsets=exclusive_prefix_offsets(
            torch.prod(domain_extents, dim=1)
        ),
        domain_extents=domain_extents,
        runtime_scalar_counts=runtime_scalar_counts,
    )


def sampled_field_domains_equal(
    left: PackedSampledFieldGeometry,
    right: PackedSampledFieldGeometry,
) -> bool:
    """Compare the one source-neutral sampled-field domain relation."""

    return (
        torch.equal(left.document_offsets, right.document_offsets)
        and torch.equal(left.domain_extents, right.domain_extents)
        and torch.equal(left.runtime_scalar_counts, right.runtime_scalar_counts)
    )


__all__ = [
    "BytePartition",
    "PackedSampledFieldGeometry",
    "PackedSampledFields",
    "PackedScalarLaneToRGBPresentation",
    "RowRoute",
    "byte_partitions",
    "identity_scalar_lane_to_rgb_presentation",
    "SampledFieldDocumentErrorEnergy",
    "packed_sampled_field_geometry",
    "product_to",
    "sampled_field_domains_equal",
    "sampled_field_document_byte_counts",
    "sampled_field_document_error_energy",
    "sampled_field_live_row_squared_error",
    "row_routes",
    "sum_byte_terms",
]
