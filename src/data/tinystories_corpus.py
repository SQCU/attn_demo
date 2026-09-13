"""Immutable TinyStories corpus selection and dataset byte-range loading."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import re
from typing import NamedTuple, TypeAlias

import torch

from src.literal_json import literal_json_loads

from .dataset_service import (
    DatasetBlobDescriptor,
    DatasetByteRange,
    DatasetClient,
    DatasetMemberKey,
    DecodedTensorCache,
    cpu_tensor_byte_view,
    read_dataset_ranges,
)
from .source_sampling import exclusive_prefix_offsets, mix_uint64, unsigned_remainder
from .tinystories_artifacts import (
    exact_tinystories_blob,
    fetch_tinystories_tensor_slabs,
    read_exact_tinystories_manifest,
    TinyStoriesTensorSlab,
)


TINYSTORIES_CORPUS_MANIFEST_BLOB = (
    "tinystories_train_byte_spans_v4_manifest.json"
)
TINYSTORIES_CORPUS_MANIFEST_IDENTITY = (
    "b3749368b3789ec78299758ceb21dd8603591e69c143bf3d13e3b4399137dc2d"
)
TINYSTORIES_MIRROR_BLOB = "TinyStories-train.txt"
TINYSTORIES_REWRITE_BLOB = "scheherazade.jsonl"
MAXIMUM_TINYSTORIES_CORPUS_MANIFEST_BYTES = 1 << 20
TINYSTORIES_DRAW_STREAM_STRIDE = -3335678366873096957


class PlainTextRecordEncoding(NamedTuple):
    pass


class JsonStringRecordEncoding(NamedTuple):
    pass


TinyStoriesRecordEncoding: TypeAlias = (
    PlainTextRecordEncoding | JsonStringRecordEncoding
)


class TinyStoriesCorpusFamilyIndex(NamedTuple):
    source: DatasetBlobDescriptor
    spans: torch.Tensor
    identities: torch.Tensor
    variants: torch.Tensor
    depths: torch.Tensor
    encoding: TinyStoriesRecordEncoding


class TinyStoriesCorpusArtifact(NamedTuple):
    manifest: DatasetBlobDescriptor
    families: tuple[TinyStoriesCorpusFamilyIndex, TinyStoriesCorpusFamilyIndex]


class TinyStoriesRecordSchedule(NamedTuple):
    sample_ids: torch.Tensor
    family_ids: torch.Tensor
    family_indices: torch.Tensor
    byte_starts: torch.Tensor
    byte_stops: torch.Tensor
    rewrite_variants: torch.Tensor
    rewrite_depths: torch.Tensor
    content_identities: torch.Tensor


class PackedTinyStoriesRecordBatch(NamedTuple):
    values: torch.Tensor
    offsets: torch.Tensor
    schedule: TinyStoriesRecordSchedule


def sanitize_tinystories_text(text: str) -> str:
    """Canonicalize exactly the codepoints accepted by the proven corpus."""

    text = (
        text.replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u2014", "-")
        .replace("\u2013", "-")
    )
    printable = "".join(
        character if 32 <= ord(character) < 127 else " " for character in text
    )
    return re.sub(r"\s+", " ", printable).strip()


def _index_slab_descriptor(
    dataset: DatasetClient,
    values: Mapping[str, object],
    field: str,
    *,
    entry_count: int,
    dtype: torch.dtype,
    width: int,
) -> TinyStoriesTensorSlab:
    name = values[f"{field}_file"]
    byte_length = values[f"{field}_byte_size"]
    sha256 = values[f"{field}_sha256"]
    if (
        type(name) is not str
        or type(byte_length) is not int
        or type(sha256) is not str
    ):
        raise TypeError(f"malformed TinyStories {field!r} index descriptor")
    blob = exact_tinystories_blob(dataset, name)
    expected_bytes = (
        entry_count
        * width
        * torch.empty((), dtype=dtype).element_size()
    )
    if (
        byte_length != expected_bytes
        or blob.byte_length != expected_bytes
        or blob.sha256 != sha256
    ):
        raise ValueError(
            f"TinyStories {field!r} index differs from its dataset blob"
        )
    shape = (entry_count,) if width == 1 else (entry_count, width)
    return TinyStoriesTensorSlab(field, blob, dtype, shape)


def _load_family_index(
    dataset: DatasetClient,
    values: object,
    source_blob: str,
    *,
    content_identity: str,
    encoding: TinyStoriesRecordEncoding,
    pin_memory: bool,
) -> TinyStoriesCorpusFamilyIndex:
    if not isinstance(values, Mapping):
        raise TypeError(f"malformed TinyStories corpus family {values!r}")
    common_fields = {
        "content_identity",
        "entry_count",
        "source_byte_size",
        "source_sha256",
        *(
            f"{field}_{suffix}"
            for field in ("spans", "identities", "variants", "depths")
            for suffix in ("file", "byte_size", "sha256")
        ),
    }
    match encoding:
        case PlainTextRecordEncoding():
            expected_fields = common_fields
            expected_span_semantics = None
        case JsonStringRecordEncoding():
            expected_fields = common_fields | {"span_semantics"}
            expected_span_semantics = "structural_levels_text_json_string_bytes"
    if frozenset(values) != frozenset(expected_fields):
        raise TypeError(
            f"TinyStories corpus family has different members: {tuple(values)!r}"
        )
    entry_count = values["entry_count"]
    source_byte_size = values["source_byte_size"]
    source_sha256 = values["source_sha256"]
    if (
        type(entry_count) is not int
        or entry_count <= 0
        or type(source_byte_size) is not int
        or type(source_sha256) is not str
        or values["content_identity"] != content_identity
        or (
            expected_span_semantics is not None
            and values["span_semantics"] != expected_span_semantics
        )
    ):
        raise ValueError("TinyStories corpus family semantics differ")
    source = exact_tinystories_blob(dataset, source_blob)
    if source.byte_length != source_byte_size or source.sha256 != source_sha256:
        raise ValueError("TinyStories source blob differs from its corpus index")
    descriptors = (
        _index_slab_descriptor(
            dataset,
            values,
            "spans",
            entry_count=entry_count,
            dtype=torch.int64,
            width=2,
        ),
        _index_slab_descriptor(
            dataset,
            values,
            "identities",
            entry_count=entry_count,
            dtype=torch.uint8,
            width=32,
        ),
        _index_slab_descriptor(
            dataset,
            values,
            "variants",
            entry_count=entry_count,
            dtype=torch.int32,
            width=1,
        ),
        _index_slab_descriptor(
            dataset,
            values,
            "depths",
            entry_count=entry_count,
            dtype=torch.int32,
            width=1,
        ),
    )
    tensors = fetch_tinystories_tensor_slabs(
        dataset,
        descriptors,
        pin_memory=pin_memory,
    )
    return TinyStoriesCorpusFamilyIndex(source, *tensors, encoding)


def load_tinystories_corpus_artifact(
    dataset: DatasetClient,
    manifest_blob: str,
    *,
    mirror_blob: str,
    rewrite_blob: str,
    pin_memory: bool,
) -> TinyStoriesCorpusArtifact:
    """Fetch and verify the exact v4 index while leaving source bytes remote."""

    manifest = read_exact_tinystories_manifest(
        dataset,
        manifest_blob,
        expected_sha256=TINYSTORIES_CORPUS_MANIFEST_IDENTITY,
        maximum_byte_length=MAXIMUM_TINYSTORIES_CORPUS_MANIFEST_BYTES,
    )
    match manifest.values:
        case {
            "family_sampling": "uniform_then_uniform_within_family",
            "format": "attn_demo_tinystories_corpus_index_v4",
            "mirror": mirror_values,
            "rewrite": rewrite_values,
            **remaining,
        } if not remaining:
            pass
        case malformed:
            raise TypeError(f"unsupported TinyStories corpus manifest {malformed!r}")
    mirror = _load_family_index(
        dataset,
        mirror_values,
        mirror_blob,
        content_identity="sha256_canonical_text",
        encoding=PlainTextRecordEncoding(),
        pin_memory=pin_memory,
    )
    rewrite = _load_family_index(
        dataset,
        rewrite_values,
        rewrite_blob,
        content_identity="sha256_canonical_selected_level_text",
        encoding=JsonStringRecordEncoding(),
        pin_memory=pin_memory,
    )
    return TinyStoriesCorpusArtifact(manifest.blob, (mirror, rewrite))


def compile_uniform_tinystories_record_schedule(
    sample_ids: torch.Tensor,
    artifact: TinyStoriesCorpusArtifact,
    *,
    sampling_seed: int,
) -> TinyStoriesRecordSchedule:
    """Apply the historical uniform-family, uniform-record sampling law."""

    match (sample_ids.device.type, sample_ids.dtype):
        case ("cpu", torch.int64):
            pass
        case unsupported:
            raise TypeError(
                f"TinyStories schedules require CPU int64 identities, got {unsupported!r}"
            )
    flat = sample_ids.reshape(-1)
    seed = flat.new_tensor(sampling_seed)
    family_ids = torch.bitwise_and(mix_uint64(flat ^ seed), 1)
    family_indices = torch.empty_like(flat)
    byte_starts = torch.empty_like(flat)
    byte_stops = torch.empty_like(flat)
    rewrite_variants = torch.empty(flat.shape, dtype=torch.int32)
    rewrite_depths = torch.empty(flat.shape, dtype=torch.int32)
    content_identities = torch.empty(flat.shape[0], 32, dtype=torch.uint8)
    record_draws = mix_uint64(flat ^ seed ^ TINYSTORIES_DRAW_STREAM_STRIDE)
    for family_id, family in enumerate(artifact.families):
        selected = family_ids.eq(family_id)
        indices = unsigned_remainder(
            record_draws[selected],
            torch.full_like(record_draws[selected], family.spans.shape[0]),
        )
        family_indices[selected] = indices
        byte_starts[selected] = family.spans[indices, 0]
        byte_stops[selected] = family.spans[indices, 1]
        rewrite_variants[selected] = family.variants[indices]
        rewrite_depths[selected] = family.depths[indices]
        content_identities[selected] = family.identities[indices]
    return TinyStoriesRecordSchedule(
        flat,
        family_ids,
        family_indices,
        byte_starts,
        byte_stops,
        rewrite_variants,
        rewrite_depths,
        content_identities,
    )


def _decode_record(raw: bytes, encoding: TinyStoriesRecordEncoding) -> bytes:
    match encoding:
        case JsonStringRecordEncoding():
            decoded = literal_json_loads(b'"' + raw + b'"')
            if type(decoded) is not str:
                raise TypeError("TinyStories rewrite span is not a JSON string")
        case PlainTextRecordEncoding():
            decoded = raw.decode("utf-8", errors="replace")
    return sanitize_tinystories_text(decoded).encode("ascii")


def read_tinystories_records(
    dataset: DatasetClient,
    artifact: TinyStoriesCorpusArtifact,
    schedule: TinyStoriesRecordSchedule,
    decoded_cache: DecodedTensorCache,
    *,
    pin_memory: bool,
) -> PackedTinyStoriesRecordBatch:
    """Read selected spans and publish their canonical ragged text bytes."""

    raw_counts = schedule.byte_stops - schedule.byte_starts
    if torch.any(raw_counts < 0):
        raise ValueError("TinyStories schedule contains an inverted source span")
    keys = []
    records = {}
    missing = []
    for document in range(schedule.sample_ids.shape[0]):
        family = artifact.families[int(schedule.family_ids[document])]
        identity = bytes(cpu_tensor_byte_view(schedule.content_identities[document]).view).hex()
        key = DatasetMemberKey(
            dataset.descriptor, family.source,
            int(schedule.byte_starts[document]), int(raw_counts[document]),
            identity, ("canonical_ascii_v1", artifact.manifest.sha256),
        )
        keys.append(key)
        if key not in records:
            records[key] = decoded_cache.find(key)
            if records[key] is None:
                missing.append((key, family.encoding))
    payload_counts = torch.tensor(tuple(key.byte_length for key, _ in missing), dtype=torch.int64)
    raw_offsets = exclusive_prefix_offsets(payload_counts)
    raw_values = torch.empty(int(raw_offsets[-1]), dtype=torch.uint8, pin_memory=pin_memory)
    destinations = tuple(raw_values[raw_offsets[position]:raw_offsets[position + 1]] for position in range(len(missing)))
    if missing:
        read_dataset_ranges(
            dataset,
            tuple(DatasetByteRange(key.blob.name, key.byte_offset, key.byte_length) for key, _ in missing),
            destinations,
        )
    for (key, encoding), destination in zip(missing, destinations, strict=True):
        record = _decode_record(bytes(cpu_tensor_byte_view(destination).view), encoding)
        if hashlib.sha256(record).hexdigest() != key.member_sha256:
            raise ValueError(
                "TinyStories selected text differs from its indexed content identity"
            )
        decoded = torch.empty(len(record), dtype=torch.uint8)
        cpu_tensor_byte_view(decoded).view[:] = record
        records[key] = decoded_cache.retain(key, decoded)
    counts = torch.tensor(tuple(records[key].numel() for key in keys), dtype=torch.int64)
    offsets = exclusive_prefix_offsets(counts)
    values = torch.empty(int(offsets[-1]), dtype=torch.uint8, pin_memory=pin_memory)
    torch.cat(tuple(records[key] for key in keys), out=values)
    return PackedTinyStoriesRecordBatch(values, offsets, schedule)


__all__ = [
    "compile_uniform_tinystories_record_schedule",
    "load_tinystories_corpus_artifact",
    "JsonStringRecordEncoding",
    "PackedTinyStoriesRecordBatch",
    "PlainTextRecordEncoding",
    "read_tinystories_records",
    "sanitize_tinystories_text",
    "TINYSTORIES_CORPUS_MANIFEST_BLOB",
    "TINYSTORIES_CORPUS_MANIFEST_IDENTITY",
    "TINYSTORIES_DRAW_STREAM_STRIDE",
    "TINYSTORIES_MIRROR_BLOB",
    "TINYSTORIES_REWRITE_BLOB",
    "TinyStoriesCorpusArtifact",
    "TinyStoriesCorpusFamilyIndex",
    "TinyStoriesRecordSchedule",
    "TinyStoriesRecordEncoding",
]
