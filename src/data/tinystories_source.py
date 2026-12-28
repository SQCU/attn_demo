"""Pure-data configuration, corpus/glyph loading, and schedules for TinyStories."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import math
import re
from typing import TYPE_CHECKING, NamedTuple, TypeAlias

import torch

from src.literal_json import literal_json_loads
from src.literal_numeric import literal_integer, literal_real, literal_string

from .dataset_service import (
    DatasetBlobDescriptor,
    DatasetByteRange,
    DatasetClient,
    DatasetDescriptor,
    DatasetDiscoveryConfig,
    DatasetMemberKey,
    DecodedTensorCache,
    content_addressed_dataset_descriptor_from_mapping,
    cpu_tensor_byte_view,
    dataset_discovery_config_from_mapping,
    exact_blob,
    open_dataset_client,
    read_dataset_blob,
    read_dataset_ranges,
)
from .raster_catalog_source import (
    RasterCatalogQueryDepth,
    target_coarsest_minimum_level_depths,
)
from .finite_schedule import exclusive_prefix_offsets
from .source_sampling import mix_uint64, unsigned_remainder
from .task_basis_types import namedtuple_from_exact_mapping, positive_real

if TYPE_CHECKING:
    from .header import TextHaarTransform
    from .sparse_renderers.text import AuthoredTextScene, TextAuthoringArena
    from .text_native_coverage_triton import (
        TextNativeCoverageArena,
        TextNativeCoveragePlan,
    )
    from .text_sparse_scene import TextLayoutDistribution, TextSceneArtifact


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

TINYSTORIES_GLYPH_COVERAGE_FORMAT = (
    "attn_demo_tinystories_sparse_glyph_coverage_v1"
)
TINYSTORIES_GLYPH_COVERAGE_IDENTITY = (
    "a1e0d71d2214981f9e43cd1b81f188c6e01a7a57883cd8c9cfda3a0aa206d402"
)
TINYSTORIES_GLYPH_MANIFEST_BLOB = (
    "tinystories_glyph_coverage_pillow_basic_v1_manifest.json"
)
TINYSTORIES_GLYPH_MANIFEST_IDENTITY = (
    "8f3ba451dd0416efd831f123fff4d3065d40156c10fbde13a815cb3552e8453d"
)
MAXIMUM_TINYSTORIES_GLYPH_MANIFEST_BYTES = 1 << 20

_UINT64_CARDINALITY = 1 << 64
_UINT64_SIGN_BOUNDARY = 1 << 63

RGB: TypeAlias = tuple[int, int, int]


class TinyStoriesManifest(NamedTuple):
    blob: DatasetBlobDescriptor
    values: Mapping[str, object]


class TinyStoriesTensorSlab(NamedTuple):
    name: str
    blob: DatasetBlobDescriptor
    dtype: torch.dtype
    shape: tuple[int, ...]


class PackedGlyphCoverageSlabs(NamedTuple):
    """Exact BASIC-shaping and sparse-coverage tensors from one artifact."""

    font_sizes: torch.Tensor
    glyph_advances_q6: torch.Tensor
    pair_advances_q6: torch.Tensor
    glyph_layout_boxes: torch.Tensor
    glyph_phase_boxes: torch.Tensor
    glyph_phase_coverage_offsets: torch.Tensor
    coverage_y: torch.Tensor
    coverage_x: torch.Tensor
    coverage_alpha: torch.Tensor
    face_count: int
    size_count: int
    codepoint_start: int
    codepoint_count: int
    phase_count: int
    artifact_identity: str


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


class TinyStoriesCorpusReference(NamedTuple):
    manifest_blob: str
    mirror_blob: str
    rewrite_blob: str


class TinyStoriesGlyphReference(NamedTuple):
    manifest_blob: str


class OpenDyadicConstantBudgetGeometry(NamedTuple):
    minimum_aspect_ratio: float
    maximum_aspect_ratio: float
    depth_step_probability: float


class TinyStoriesChromaticPolicy(NamedTuple):
    probability: float
    contrast: float
    delay_pixels: tuple[float, ...]


class SolidTextBackground(NamedTuple):
    mass: float
    rgb: tuple[RGB, ...]


class TinyStoriesSourceConfiguration(NamedTuple):
    dataset: DatasetDescriptor
    discovery: DatasetDiscoveryConfig
    corpus: TinyStoriesCorpusReference
    glyphs: TinyStoriesGlyphReference
    sampling_seed: int
    layout_distribution: TextLayoutDistribution
    geometry: OpenDyadicConstantBudgetGeometry
    query_depth: RasterCatalogQueryDepth
    foreground_rgb: tuple[RGB, ...]
    chromatic: TinyStoriesChromaticPolicy
    background: SolidTextBackground


class TinyStoriesSource(NamedTuple):
    configuration: TinyStoriesSourceConfiguration
    dataset: DatasetClient
    corpus: TinyStoriesCorpusArtifact
    scene_artifact: TextSceneArtifact
    authoring_arena: TextAuthoringArena
    coverage_arena: TextNativeCoverageArena
    acquisition: TinyStoriesAcquisitionWorkspace
    decoded_cache: DecodedTensorCache


class TinyStoriesAuthoredSceneSchedule(NamedTuple):
    """Resolution-independent authored scene identity and fixed scene domain."""

    sample_ids: torch.Tensor
    scene_sizes: torch.Tensor


class TinyStoriesQueryGridSchedule(NamedTuple):
    """A later sampling grid and the hierarchy depth that grid requests."""

    query_grid_sizes: torch.Tensor
    query_depths: torch.Tensor


class TinyStoriesGeometrySchedule(NamedTuple):
    """Authored domain plus its historically equal initial query grid.

    The open-dyadic source initially queries at ``scene_sizes``.  Separate
    products preserve that equality without making later query-grid changes
    redefine the already-authored scene domain.
    """

    authored_scene: TinyStoriesAuthoredSceneSchedule
    initial_query: TinyStoriesQueryGridSchedule


class TinyStoriesSourceSchedule(NamedTuple):
    """Aligned immutable record and open-dyadic geometry products."""

    records: TinyStoriesRecordSchedule
    geometry: TinyStoriesGeometrySchedule


class TinyStoriesHaarSourcePlan(NamedTuple):
    """Value-free schedule behind the common Haar row layout."""

    schedule: TinyStoriesSourceSchedule
    acquisition_byte_counts: torch.Tensor


def _require_cpu_int64(tensor: torch.Tensor, scope: str) -> None:
    match (tensor.device.type, tensor.dtype):
        case ("cpu", torch.int64):
            return
        case unsupported:
            raise TypeError(
                f"{scope} require CPU int64 identities, got {unsupported!r}"
            )


def _verify_sha256_digest(
    payload: bytes,
    expected_sha256: str,
    message: str,
) -> None:
    if hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise ValueError(message)


def _verify_exact_blob(
    dataset: DatasetClient,
    name: str,
    *,
    expected_byte_length: int,
    expected_sha256: str,
    message: str,
) -> DatasetBlobDescriptor:
    blob = exact_blob(dataset, name, scope="TinyStories dataset")
    if blob.byte_length != expected_byte_length or blob.sha256 != expected_sha256:
        raise ValueError(message)
    return blob


def read_exact_tinystories_manifest(
    dataset: DatasetClient,
    name: str,
    *,
    expected_sha256: str,
    maximum_byte_length: int,
) -> TinyStoriesManifest:
    """Read one fixed historical manifest through the dataset service."""

    blob = exact_blob(dataset, name, scope="TinyStories dataset")
    if blob.sha256 != expected_sha256:
        raise ValueError(f"TinyStories manifest {name!r} identity differs")
    payload = read_dataset_blob(
        dataset,
        name,
        maximum_byte_length=maximum_byte_length,
    )
    _verify_sha256_digest(
        payload,
        expected_sha256,
        f"TinyStories manifest {name!r} transport identity differs",
    )
    match literal_json_loads(payload):
        case Mapping() as values:
            return TinyStoriesManifest(blob, values)
        case malformed:
            raise TypeError(f"malformed TinyStories manifest {malformed!r}")


def fetch_tinystories_tensor_slabs(
    dataset: DatasetClient,
    slabs: tuple[TinyStoriesTensorSlab, ...],
    *,
    pin_memory: bool,
) -> tuple[torch.Tensor, ...]:
    """Fetch fixed-width declared slabs into their sole owned tensor pack."""

    tensors = tuple(
        torch.empty(slab.shape, dtype=slab.dtype, pin_memory=pin_memory)
        for slab in slabs
    )
    read_dataset_ranges(
        dataset,
        tuple(
            DatasetByteRange(slab.blob.name, 0, slab.blob.byte_length)
            for slab in slabs
        ),
        tuple(tensor.view(torch.uint8).reshape(-1) for tensor in tensors),
    )
    return tensors


def _validate_slab_descriptor(
    dataset: DatasetClient,
    name: str,
    blob_name: str,
    byte_length: int,
    sha256: str,
    dtype: torch.dtype,
    shape: tuple[int, ...],
    *,
    scope: str,
) -> TinyStoriesTensorSlab:
    expected_bytes = math.prod(shape) * dtype.itemsize
    if byte_length != expected_bytes:
        raise ValueError(
            f"TinyStories {scope} {name!r} differs from its dataset blob"
        )
    blob = _verify_exact_blob(
        dataset,
        blob_name,
        expected_byte_length=expected_bytes,
        expected_sha256=sha256,
        message=f"TinyStories {scope} {name!r} differs from its dataset blob",
    )
    return TinyStoriesTensorSlab(name, blob, dtype, shape)


def _dtype(name: str) -> torch.dtype:
    match name:
        case "int16":
            return torch.int16
        case "int32":
            return torch.int32
        case "int64":
            return torch.int64
        case "uint8":
            return torch.uint8
        case unsupported:
            raise ValueError(f"unsupported TinyStories glyph dtype {unsupported!r}")


def _slab_descriptor(
    dataset: DatasetClient,
    name: str,
    values: object,
) -> TinyStoriesTensorSlab:
    match values:
        case {
            "byte_size": int() as byte_size,
            "dtype": str() as dtype_name,
            "file": str() as blob_name,
            "sha256": str() as sha256,
            "shape": list() as dimensions,
            **remaining,
        } if not remaining and type(byte_size) is int:
            dtype = _dtype(dtype_name)
            shape = tuple(dimensions)
        case malformed:
            raise TypeError(f"malformed TinyStories glyph slab {name!r}: {malformed!r}")
    if (
        not shape
        or any(type(dimension) is not int or dimension <= 0 for dimension in shape)
    ):
        raise ValueError(f"invalid TinyStories glyph slab shape {name!r}: {shape!r}")
    return _validate_slab_descriptor(
        dataset, name, blob_name, byte_size, sha256, dtype, shape,
        scope="glyph slab",
    )


def _font_identity(values: object) -> tuple[str, str]:
    match values:
        case {
            "source_name": str() as source_name,
            "source_sha256": str() as source_sha256,
            **remaining,
        } if not remaining:
            return source_name, source_sha256
        case malformed:
            raise TypeError(f"malformed TinyStories glyph font identity {malformed!r}")


def load_tinystories_glyph_coverage(
    dataset: DatasetClient,
    manifest_blob: str,
    *,
    pin_memory: bool,
) -> PackedGlyphCoverageSlabs:
    """Fetch the exact historical glyph slabs from any immutable replica."""

    manifest = read_exact_tinystories_manifest(
        dataset,
        manifest_blob,
        expected_sha256=TINYSTORIES_GLYPH_MANIFEST_IDENTITY,
        maximum_byte_length=MAXIMUM_TINYSTORIES_GLYPH_MANIFEST_BYTES,
    )
    match manifest.values:
        case {
            "arrays": Mapping() as arrays,
            "artifact_identity": str() as artifact_identity,
            "codepoint_count": int() as codepoint_count,
            "codepoint_start": int() as codepoint_start,
            "face_count": int() as face_count,
            "font_sizes_px": list() as font_sizes_px,
            "fonts": list() as font_values,
            "format": "attn_demo_tinystories_sparse_glyph_coverage_v1",
            "freetype_version": str() as freetype_version,
            "layout_engine": "Pillow.ImageFont.Layout.BASIC",
            "phase_count": int() as phase_count,
            "pillow_version": str() as pillow_version,
            "raqm_available_at_build": False,
            "size_count": int() as size_count,
            "validation_candidate_count": 4096,
            **remaining,
        } if not remaining:
            pass
        case malformed:
            raise TypeError(
                f"unsupported TinyStories glyph manifest {malformed!r}"
            )
    fonts = tuple(_font_identity(values) for values in font_values)
    if (
        not all(
            type(value) is int
            for value in (
                face_count,
                size_count,
                codepoint_start,
                codepoint_count,
                phase_count,
            )
        )
        or (face_count, size_count, codepoint_start, codepoint_count, phase_count)
        != (4, 3, 32, 95, 64)
        or tuple(font_sizes_px) != (28, 32, 36)
        or tuple(name for name, _ in fonts)
        != ("Arial.ttf", "Verdana.ttf", "Courier New.ttf", "Avenir Next.ttc")
    ):
        raise ValueError("TinyStories glyph manifest geometry is not the proven artifact")
    expected_names = tuple(PackedGlyphCoverageSlabs._fields[:9])
    if frozenset(arrays) != frozenset(expected_names):
        raise ValueError(
            f"TinyStories glyph manifest has different slabs: {tuple(arrays)!r}"
        )
    descriptors = tuple(
        _slab_descriptor(dataset, name, arrays[name]) for name in expected_names
    )
    identity = hashlib.sha256()
    identity.update(TINYSTORIES_GLYPH_COVERAGE_FORMAT.encode())
    identity.update(pillow_version.encode())
    identity.update(freetype_version.encode())
    for _, sha256 in fonts:
        identity.update(bytes.fromhex(sha256))
    by_name = {item.name: item for item in descriptors}
    for name in sorted(by_name):
        identity.update(bytes.fromhex(by_name[name].blob.sha256))
    if (
        artifact_identity != TINYSTORIES_GLYPH_COVERAGE_IDENTITY
        or identity.hexdigest() != artifact_identity
    ):
        raise ValueError("TinyStories glyph artifact identity disagrees")
    tensors = fetch_tinystories_tensor_slabs(
        dataset,
        descriptors,
        pin_memory=pin_memory,
    )
    return PackedGlyphCoverageSlabs(
        *tensors,
        face_count,
        size_count,
        codepoint_start,
        codepoint_count,
        phase_count,
        artifact_identity,
    )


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
    shape = (entry_count,) if width == 1 else (entry_count, width)
    return _validate_slab_descriptor(
        dataset, field, name, byte_length, sha256, dtype, shape,
        scope="index",
    )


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
    source = _verify_exact_blob(
        dataset,
        source_blob,
        expected_byte_length=source_byte_size,
        expected_sha256=source_sha256,
        message="TinyStories source blob differs from its corpus index",
    )
    descriptors = (
        _index_slab_descriptor(
            dataset, values, "spans", entry_count=entry_count, dtype=torch.int64, width=2,
        ),
        _index_slab_descriptor(
            dataset, values, "identities", entry_count=entry_count, dtype=torch.uint8, width=32,
        ),
        _index_slab_descriptor(
            dataset, values, "variants", entry_count=entry_count, dtype=torch.int32, width=1,
        ),
        _index_slab_descriptor(
            dataset, values, "depths", entry_count=entry_count, dtype=torch.int32, width=1,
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


def _source_draws(
    sample_ids: torch.Tensor,
    sampling_seed: int,
    stream_ordinals: torch.Tensor | int,
) -> torch.Tensor:
    return mix_uint64(
        sample_ids
        ^ sample_ids.new_tensor(sampling_seed)
        ^ stream_ordinals * TINYSTORIES_DRAW_STREAM_STRIDE
    )


def compile_uniform_tinystories_record_schedule(
    sample_ids: torch.Tensor,
    artifact: TinyStoriesCorpusArtifact,
    *,
    sampling_seed: int,
) -> TinyStoriesRecordSchedule:
    """Apply the historical uniform-family, uniform-record sampling law."""

    _require_cpu_int64(sample_ids, "TinyStories schedules")
    flat = sample_ids.reshape(-1)
    family_ids = torch.bitwise_and(_source_draws(flat, sampling_seed, 0), 1)
    family_indices = torch.empty_like(flat)
    byte_starts = torch.empty_like(flat)
    byte_stops = torch.empty_like(flat)
    rewrite_variants = torch.empty(flat.shape, dtype=torch.int32)
    rewrite_depths = torch.empty(flat.shape, dtype=torch.int32)
    content_identities = torch.empty(flat.shape[0], 32, dtype=torch.uint8)
    record_draws = _source_draws(flat, sampling_seed, 1)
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


def _fetch_decoded_records(
    dataset: DatasetClient,
    decoded_cache: DecodedTensorCache,
    missing: list[tuple[DatasetMemberKey, TinyStoriesRecordEncoding]],
    records: dict[DatasetMemberKey, torch.Tensor | None],
    *,
    pin_memory: bool,
) -> None:
    if not missing:
        return
    payload_counts = torch.tensor(
        tuple(key.byte_length for key, _ in missing),
        dtype=torch.int64,
    )
    raw_offsets = exclusive_prefix_offsets(payload_counts)
    raw_values = torch.empty(
        int(raw_offsets[-1]),
        dtype=torch.uint8,
        pin_memory=pin_memory,
    )
    destinations = tuple(
        raw_values[raw_offsets[position] : raw_offsets[position + 1]]
        for position in range(len(missing))
    )
    read_dataset_ranges(
        dataset,
        tuple(
            DatasetByteRange(key.blob.name, key.byte_offset, key.byte_length)
            for key, _ in missing
        ),
        destinations,
    )
    for (key, encoding), destination in zip(missing, destinations, strict=True):
        record = _decode_record(bytes(cpu_tensor_byte_view(destination).view), encoding)
        _verify_sha256_digest(
            record,
            key.member_sha256,
            "TinyStories selected text differs from its indexed content identity",
        )
        decoded = torch.empty(len(record), dtype=torch.uint8)
        cpu_tensor_byte_view(decoded).view[:] = record
        records[key] = decoded_cache.retain(key, decoded)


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
    records: dict[DatasetMemberKey, torch.Tensor | None] = {}
    missing: list[tuple[DatasetMemberKey, TinyStoriesRecordEncoding]] = []
    for document in range(schedule.sample_ids.shape[0]):
        family = artifact.families[int(schedule.family_ids[document])]
        identity = bytes(cpu_tensor_byte_view(schedule.content_identities[document]).view).hex()
        key = DatasetMemberKey(
            dataset.descriptor,
            family.source,
            int(schedule.byte_starts[document]),
            int(raw_counts[document]),
            identity,
            ("canonical_ascii_v1", artifact.manifest.sha256),
        )
        keys.append(key)
        if key not in records:
            records[key] = decoded_cache.find(key)
            if records[key] is None:
                missing.append((key, family.encoding))
    _fetch_decoded_records(
        dataset, decoded_cache, missing, records, pin_memory=pin_memory,
    )
    counts = torch.tensor(tuple(records[key].numel() for key in keys), dtype=torch.int64)
    offsets = exclusive_prefix_offsets(counts)
    values = torch.empty(int(offsets[-1]), dtype=torch.uint8, pin_memory=pin_memory)
    torch.cat(tuple(records[key] for key in keys), out=values)
    return PackedTinyStoriesRecordBatch(values, offsets, schedule)


class TinyStoriesAcquisitionWorkspace:
    """The active selected schedule's authored scene and counted coverage."""

    def __init__(self) -> None:
        self.plan: TinyStoriesHaarSourcePlan | None = None
        self.scene: AuthoredTextScene | None = None
        self.coverage: TextNativeCoveragePlan | None = None
        self.query: TinyStoriesQueryGridSchedule | None = None
        self.solid_rgb: torch.Tensor | None = None

    def prepare(
        self,
        source: TinyStoriesSource,
        plan: TinyStoriesHaarSourcePlan,
        device: torch.device,
    ) -> None:
        if self.plan is plan:
            return
        from .text_native_coverage_triton import count_authored_text_native_coverage

        self.plan = None
        self.scene = _author_tinystories_text(source, plan.schedule, device)
        self.coverage = count_authored_text_native_coverage(
            self.scene, source.scene_artifact, source.coverage_arena,
        )
        self.query = TinyStoriesQueryGridSchedule._make(
            field.to(device=device, non_blocking=device.type == "cuda")
            for field in plan.schedule.geometry.initial_query
        )
        self.solid_rgb = tinystories_solid_background_rgb(
            plan.schedule.records.sample_ids, source.configuration, device,
        )
        self.plan = plan


def prepare_tinystories_haar_acquisition(
    source: TinyStoriesSource,
    plan: TinyStoriesHaarSourcePlan,
    device: torch.device,
    byte_capacity: int,
) -> torch.Tensor:
    """Bind actual native work after selection and one packed scene authoring."""

    source.acquisition.prepare(source, plan, device)
    offsets = torch.tensor(source.acquisition.coverage.document_candidate_offsets, dtype=torch.int64)
    arena = source.coverage_arena
    authoring = source.authoring_arena
    retained_bytes = sum(
        field.numel() * field.element_size()
        for field in (
            authoring.integer_values, authoring.integer_offsets,
            *authoring.layout.storage,
            arena.glyph_offsets, arena.glyph_candidate_counts,
            arena.glyph_candidate_prefix,
            *source.acquisition.query, source.acquisition.solid_rgb,
        )
    ) + 16 * plan.schedule.records.sample_ids.shape[0]
    capacity = arena.bind_working_set_capacity(
        source.acquisition.scene.integer_values,
        max(byte_capacity - retained_bytes, 1),
    )
    # Lift occurrence capacity into the shared byte partition's units. The
    # ceiling makes every admitted interval fit the realized native capacity.
    return torch.div(
        offsets.diff() * byte_capacity + capacity - 1,
        capacity,
        rounding_mode="floor",
    )


def _rgb(value: object, scope: str) -> RGB:
    match value:
        case [red_value, green_value, blue_value]:
            rgb = tuple(
                literal_integer(channel, f"{scope} channel")
                for channel in (red_value, green_value, blue_value)
            )
        case malformed:
            raise TypeError(f"{scope} is not an RGB triple: {malformed!r}")
    if any(channel < 0 or channel > 255 for channel in rgb):
        raise ValueError(f"{scope} channels must lie in [0, 255]: {rgb!r}")
    return rgb


def _rgb_population(values: object, scope: str) -> tuple[RGB, ...]:
    match values:
        case list() as colors:
            result = tuple(
                _rgb(color, f"{scope} {ordinal}")
                for ordinal, color in enumerate(colors)
            )
        case malformed:
            raise TypeError(f"{scope} is not an RGB population: {malformed!r}")
    if not result:
        raise ValueError(f"{scope} must be nonempty")
    return result


def _background_case(values: object) -> SolidTextBackground:
    return namedtuple_from_exact_mapping(
        SolidTextBackground,
        values,
        tag=("case", "solid_v1"),
        validators={
            "mass": lambda v: positive_real(v, "solid background mass"),
            "rgb": lambda v: _rgb_population(v, "solid background RGB"),
        },
        scope="TinyStories background case",
    )


def _geometry_from_mapping(values: object) -> OpenDyadicConstantBudgetGeometry:
    geometry = namedtuple_from_exact_mapping(
        OpenDyadicConstantBudgetGeometry,
        values,
        tag=("case", "open_dyadic_constant_budget_v1"),
        validators={
            "minimum_aspect_ratio": lambda v: literal_real(v, "minimum aspect ratio"),
            "maximum_aspect_ratio": lambda v: literal_real(v, "maximum aspect ratio"),
            "depth_step_probability": lambda v: literal_real(v, "depth-step probability"),
        },
        scope="TinyStories geometry",
    )
    if not (
        math.isfinite(geometry.minimum_aspect_ratio)
        and math.isfinite(geometry.maximum_aspect_ratio)
        and 0.0 < geometry.minimum_aspect_ratio <= geometry.maximum_aspect_ratio
        and 0.0 <= geometry.depth_step_probability < 1.0
    ):
        raise ValueError("TinyStories open-dyadic geometry operands are invalid")
    return geometry


def _query_depth_from_mapping(values: object) -> RasterCatalogQueryDepth:
    law = namedtuple_from_exact_mapping(
        RasterCatalogQueryDepth,
        values,
        tag=("case", "target_coarsest_minimum_levels_v1"),
        validators={
            "target_coarsest_dimension": lambda v: literal_integer(v, "target coarsest dimension"),
            "minimum_levels": lambda v: literal_integer(v, "minimum level count"),
        },
        scope="TinyStories query-depth law",
    )
    if law.target_coarsest_dimension <= 0 or law.minimum_levels < 0:
        raise ValueError("TinyStories query-depth operands are invalid")
    return law


def _chromatic_delay_pixels(values: object) -> tuple[float, ...]:
    if not isinstance(values, list):
        raise TypeError(f"unsupported TinyStories chromatic delay pixels {values!r}")
    return tuple(literal_real(item, "chromatic delay") for item in values)


def _chromatic_from_mapping(values: object) -> TinyStoriesChromaticPolicy:
    policy = namedtuple_from_exact_mapping(
        TinyStoriesChromaticPolicy,
        values,
        validators={
            "probability": lambda v: literal_real(v, "chromatic probability"),
            "contrast": lambda v: literal_real(v, "chromatic contrast"),
            "delay_pixels": _chromatic_delay_pixels,
        },
        scope="TinyStories chromatic policy",
    )
    if (
        not 0.0 <= policy.probability <= 1.0
        or not math.isfinite(policy.contrast)
        or policy.contrast <= 0.0
        or any(not math.isfinite(value) or value <= 0.0 for value in policy.delay_pixels)
        or (policy.probability > 0.0 and not policy.delay_pixels)
    ):
        raise ValueError("TinyStories chromatic operands are invalid")
    return policy


def tinystories_source_configuration_from_mapping(
    dataset_values: Mapping[str, object],
    source_values: Mapping[str, object],
) -> TinyStoriesSourceConfiguration:
    """Realize the sole pure-data TinyStories source configuration."""

    from .text_sparse_scene import layout_distribution_from_configuration

    match source_values:
        case {
            "case": "tinystories_text_source_v1",
            "discovery": Mapping() as discovery_values,
            "corpus": {
                "manifest_blob": str() as corpus_manifest_blob,
                "mirror_blob": str() as mirror_blob,
                "rewrite_blob": str() as rewrite_blob,
                **corpus_remaining,
            },
            "glyphs": {
                "manifest_blob": str() as glyph_manifest_blob,
                **glyph_remaining,
            },
            "sampling_seed": sampling_seed_value,
            "layout": Mapping() as layout_values,
            "geometry": geometry_values,
            "query_depth": query_depth_values,
            "foreground_rgb": foreground_values,
            "chromatic": chromatic_values,
            "background": background_value,
            **remaining,
        } if not remaining and not corpus_remaining and not glyph_remaining:
            pass
        case malformed:
            raise TypeError(f"unsupported TinyStories source configuration {malformed!r}")
    match layout_values:
        case {"policies": list(), **layout_remaining} if not layout_remaining:
            layout = layout_distribution_from_configuration(layout_values)
        case malformed:
            raise TypeError(f"unsupported TinyStories layout distribution {malformed!r}")
    if (
        not layout.policies
        or any(
            not math.isfinite(policy.mass) or policy.mass <= 0.0
            for policy in layout.policies
        )
        or len({policy.name for policy in layout.policies})
        != len(layout.policies)
    ):
        raise ValueError("TinyStories layout policies require unique names and mass")
    return TinyStoriesSourceConfiguration(
        dataset=content_addressed_dataset_descriptor_from_mapping(dataset_values),
        discovery=dataset_discovery_config_from_mapping(discovery_values),
        corpus=TinyStoriesCorpusReference(
            literal_string(corpus_manifest_blob, "corpus manifest blob"),
            literal_string(mirror_blob, "mirror corpus blob"),
            literal_string(rewrite_blob, "rewrite corpus blob"),
        ),
        glyphs=TinyStoriesGlyphReference(
            literal_string(glyph_manifest_blob, "glyph manifest blob")
        ),
        sampling_seed=literal_integer(
            sampling_seed_value,
            "TinyStories sampling seed",
        ),
        layout_distribution=layout,
        geometry=_geometry_from_mapping(geometry_values),
        query_depth=_query_depth_from_mapping(query_depth_values),
        foreground_rgb=_rgb_population(
            foreground_values,
            "TinyStories foreground RGB",
        ),
        chromatic=_chromatic_from_mapping(chromatic_values),
        background=_background_case(background_value),
    )


def open_tinystories_source(
    configuration: TinyStoriesSourceConfiguration,
    decoded_cache: DecodedTensorCache,
    *,
    pin_memory: bool,
    device: torch.device,
) -> TinyStoriesSource:
    """Open one dataset client and acquire each immutable artifact once."""

    from .sparse_renderers.text import TextAuthoringArena
    from .text_native_coverage_triton import TextNativeCoverageArena
    from .text_sparse_scene import TextSceneAuthority, lower_text_scene_artifact

    dataset = open_dataset_client(
        configuration.dataset,
        configuration.discovery,
    )
    corpus = load_tinystories_corpus_artifact(
        dataset,
        configuration.corpus.manifest_blob,
        mirror_blob=configuration.corpus.mirror_blob,
        rewrite_blob=configuration.corpus.rewrite_blob,
        pin_memory=pin_memory,
    )
    glyphs = load_tinystories_glyph_coverage(
        dataset,
        configuration.glyphs.manifest_blob,
        pin_memory=pin_memory,
    )
    scene_artifact = lower_text_scene_artifact(
        device,
        TextSceneAuthority(
            glyphs=glyphs,
            layout_distribution=configuration.layout_distribution,
            foreground_rgb=torch.tensor(
                configuration.foreground_rgb,
                dtype=torch.int64,
            ),
            chromatic_delay_pixels=torch.tensor(
                configuration.chromatic.delay_pixels,
                dtype=torch.float32,
            ),
            chromatic_probability=configuration.chromatic.probability,
            chromatic_contrast=configuration.chromatic.contrast,
        ),
    )
    return TinyStoriesSource(
        configuration,
        dataset,
        corpus,
        scene_artifact,
        TextAuthoringArena(),
        TextNativeCoverageArena(),
        TinyStoriesAcquisitionWorkspace(),
        decoded_cache,
    )


def _unsigned_less_than(values: torch.Tensor, threshold: int) -> torch.Tensor:
    if threshold == 0:
        return torch.zeros_like(values, dtype=torch.bool)
    if threshold < _UINT64_SIGN_BOUNDARY:
        return values.ge(0) & values.lt(threshold)
    if threshold == _UINT64_SIGN_BOUNDARY:
        return values.ge(0)
    return values.ge(0) | values.lt(threshold - _UINT64_CARDINALITY)


def tinystories_query_depths(
    query_grid_sizes: torch.Tensor,
    law: RasterCatalogQueryDepth,
) -> torch.Tensor:
    """Apply the historical target-coarsest/minimum-level integer law."""

    match (
        query_grid_sizes.device.type,
        query_grid_sizes.dtype,
        query_grid_sizes.ndim,
    ):
        case ("cpu", torch.int64, 2) if query_grid_sizes.shape[1] == 2:
            pass
        case malformed:
            raise TypeError(
                f"TinyStories query depths require CPU int64 [N,2], got {malformed!r}"
            )
    if bool(torch.any(query_grid_sizes <= 0)):
        raise ValueError("TinyStories query-grid dimensions must be positive")
    return target_coarsest_minimum_level_depths(query_grid_sizes, law)


def compile_tinystories_geometry_schedule(
    sample_ids: torch.Tensor,
    configuration: TinyStoriesSourceConfiguration,
) -> TinyStoriesGeometrySchedule:
    """Draw the historical open-dyadic constant-budget image geometry."""

    _require_cpu_int64(sample_ids, "TinyStories geometry")
    law = configuration.query_depth
    flat = sample_ids.reshape(-1)
    geometry = configuration.geometry
    threshold = int(geometry.depth_step_probability * _UINT64_CARDINALITY)
    steps = torch.zeros_like(flat)
    active = torch.ones_like(flat, dtype=torch.bool)
    while bool(torch.any(active)):
        draws = _source_draws(flat, configuration.sampling_seed, steps)
        active = active & _unsigned_less_than(draws, threshold)
        steps += active.to(torch.int64)
    sampled_levels = steps + law.minimum_levels
    aspect_draws = _source_draws(
        flat,
        configuration.sampling_seed,
        steps + 1,
    )
    log_minimum = math.log(geometry.minimum_aspect_ratio)
    log_extent = math.log(
        geometry.maximum_aspect_ratio / geometry.minimum_aspect_ratio
    )
    unsigned_aspect_draws = torch.where(
        aspect_draws.ge(0),
        aspect_draws.to(torch.float64),
        aspect_draws.to(torch.float64) + float(_UINT64_CARDINALITY),
    )
    aspects = torch.exp(
        log_minimum
        + unsigned_aspect_draws / float(_UINT64_CARDINALITY) * log_extent
    )
    symmetric_aspects = torch.maximum(aspects, aspects.reciprocal())
    levels = sampled_levels + torch.round(
        torch.log2(symmetric_aspects) * 0.5
    ).to(torch.int64)
    wide = aspects.ge(1.0)
    target = aspects.new_full(aspects.shape, law.target_coarsest_dimension)
    root_heights = torch.where(
        wide,
        torch.round(target / aspects).clamp_min(1.0),
        target,
    ).to(torch.int64)
    root_widths = torch.where(
        wide,
        target,
        torch.round(target * aspects).clamp_min(1.0),
    ).to(torch.int64)
    scene_sizes = torch.stack((
        torch.bitwise_left_shift(root_heights, levels),
        torch.bitwise_left_shift(root_widths, levels),
    ), dim=1)
    initial_query_grid_sizes = scene_sizes.clone()
    return TinyStoriesGeometrySchedule(
        authored_scene=TinyStoriesAuthoredSceneSchedule(flat, scene_sizes),
        initial_query=TinyStoriesQueryGridSchedule(
            query_grid_sizes=initial_query_grid_sizes,
            query_depths=tinystories_query_depths(
                initial_query_grid_sizes,
                law,
            ),
        ),
    )


def tinystories_solid_background_rgb(
    sample_ids: torch.Tensor,
    configuration: TinyStoriesSourceConfiguration,
    device: torch.device,
) -> torch.Tensor:
    """Select the historical stream-7 solid color for every document."""

    flat = sample_ids.to(device="cpu", dtype=torch.int64).reshape(-1)
    draws = _source_draws(
        flat,
        configuration.sampling_seed,
        torch.full_like(flat, 7),
    )
    colors = torch.tensor(configuration.background.rgb, dtype=torch.uint8)
    positions = unsigned_remainder(
        draws,
        torch.full_like(draws, colors.shape[0]),
    )
    return colors.index_select(0, positions).to(device=device, non_blocking=True)


def compile_tinystories_source_schedule(
    source: TinyStoriesSource,
    sample_ids: torch.Tensor,
) -> TinyStoriesSourceSchedule:
    """Compile record and geometry identities without rendering either."""

    return TinyStoriesSourceSchedule(
        compile_uniform_tinystories_record_schedule(
            sample_ids,
            source.corpus,
            sampling_seed=source.configuration.sampling_seed,
        ),
        compile_tinystories_geometry_schedule(
            sample_ids,
            source.configuration,
        ),
    )


def plan_tinystories_haar_source(
    source: TinyStoriesSource,
    sample_ids: torch.Tensor,
) -> TinyStoriesHaarSourcePlan:
    """Plan source identity and coefficient geometry without reading values."""

    schedule = compile_tinystories_source_schedule(source, sample_ids)
    record_byte_counts = (
        schedule.records.byte_stops - schedule.records.byte_starts
    ).to(torch.int64)
    return TinyStoriesHaarSourcePlan(
        schedule,
        # Compact record/layout storage. Native coverage is counted after
        # selection, before its independent physical allocation is bound.
        4096 + 64 * record_byte_counts,
    )


def _author_tinystories_text(
    source: TinyStoriesSource,
    schedule: TinyStoriesSourceSchedule,
    device: torch.device,
) -> AuthoredTextScene:
    """Read and author text after the shared coefficient selection."""

    from .sparse_renderers.text import (
        PackedTextRecords,
        TextSceneAuthoringContext,
        author_text_scene,
    )

    selected = read_tinystories_records(
        source.dataset,
        source.corpus,
        schedule.records,
        source.decoded_cache,
        pin_memory=device.type == "cuda",
    )
    record_values = selected.values.to(
        device=device,
        non_blocking=device.type == "cuda",
    )
    record_offsets = selected.offsets.to(
        device=device,
        non_blocking=device.type == "cuda",
    )
    records = PackedTextRecords(
        values=record_values,
        offsets=record_offsets,
        source_identities=schedule.records.sample_ids.to(
            device=device,
            non_blocking=device.type == "cuda",
        ),
        scene_sizes=schedule.geometry.authored_scene.scene_sizes.to(
            device=device,
            non_blocking=device.type == "cuda",
        ),
    )
    scene, workspace = source.authoring_arena.prepare(
        selected.offsets,
        device,
    )
    author_text_scene(
        records,
        TextSceneAuthoringContext(
            source.scene_artifact,
            workspace,
            source.configuration.sampling_seed,
        ),
        scene,
    )
    return scene


def acquire_tinystories_haar_transform(
    source: TinyStoriesSource,
    plan: TinyStoriesHaarSourcePlan,
    document_interval: tuple[int, int],
    device: torch.device,
) -> TextHaarTransform:
    """Author and analyze one selected coefficient-native interval once."""

    from .header import TextHaarTransform
    from .text_native_coverage_triton import select_text_native_coverage_interval
    from .text_requested_haar import compile_text_haar_analysis_plan

    begin, limit = document_interval
    source.acquisition.prepare(source, plan, device)
    scene = source.acquisition.scene._replace(
        integer_offsets=source.acquisition.scene.integer_offsets[begin : limit + 1],
    )
    coverage = select_text_native_coverage_interval(
        source.acquisition.coverage, begin, limit,
    )
    query = source.acquisition.query
    analysis = compile_text_haar_analysis_plan(
        scene,
        source.scene_artifact,
        query.query_grid_sizes[begin:limit],
        query.query_depths[begin:limit],
        source.coverage_arena,
        coverage,
    )
    return TextHaarTransform(
        scene,
        analysis,
        source.acquisition.solid_rgb[begin:limit],
    )


__all__ = [
    "acquire_tinystories_haar_transform",
    "compile_tinystories_geometry_schedule",
    "compile_tinystories_source_schedule",
    "compile_uniform_tinystories_record_schedule",
    "fetch_tinystories_tensor_slabs",
    "JsonStringRecordEncoding",
    "load_tinystories_corpus_artifact",
    "load_tinystories_glyph_coverage",
    "OpenDyadicConstantBudgetGeometry",
    "open_tinystories_source",
    "PackedGlyphCoverageSlabs",
    "PackedTinyStoriesRecordBatch",
    "plan_tinystories_haar_source",
    "PlainTextRecordEncoding",
    "prepare_tinystories_haar_acquisition",
    "read_exact_tinystories_manifest",
    "read_tinystories_records",
    "sanitize_tinystories_text",
    "SolidTextBackground",
    "TINYSTORIES_CORPUS_MANIFEST_BLOB",
    "TINYSTORIES_CORPUS_MANIFEST_IDENTITY",
    "TINYSTORIES_DRAW_STREAM_STRIDE",
    "TINYSTORIES_GLYPH_COVERAGE_FORMAT",
    "TINYSTORIES_GLYPH_COVERAGE_IDENTITY",
    "TINYSTORIES_GLYPH_MANIFEST_BLOB",
    "TINYSTORIES_GLYPH_MANIFEST_IDENTITY",
    "TINYSTORIES_MIRROR_BLOB",
    "TINYSTORIES_REWRITE_BLOB",
    "tinystories_query_depths",
    "tinystories_solid_background_rgb",
    "tinystories_source_configuration_from_mapping",
    "TinyStoriesAuthoredSceneSchedule",
    "TinyStoriesChromaticPolicy",
    "TinyStoriesCorpusArtifact",
    "TinyStoriesCorpusFamilyIndex",
    "TinyStoriesCorpusReference",
    "TinyStoriesGeometrySchedule",
    "TinyStoriesGlyphReference",
    "TinyStoriesHaarSourcePlan",
    "TinyStoriesManifest",
    "TinyStoriesQueryGridSchedule",
    "TinyStoriesRecordEncoding",
    "TinyStoriesRecordSchedule",
    "TinyStoriesSource",
    "TinyStoriesSourceConfiguration",
    "TinyStoriesSourceSchedule",
    "TinyStoriesTensorSlab",
]
