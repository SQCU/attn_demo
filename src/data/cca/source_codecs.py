"""Source declarations and byte codecs for the live CCA corpus.

Only the caller owns caches. Original offsets and immutable service ranges
stay as descriptors until the corresponding record is read.
"""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import closing, nullcontext
import fnmatch
import glob
import gzip
import hashlib
from heapq import nsmallest
from itertools import islice
import json
import mimetypes
import os
from pathlib import Path
import re
import sqlite3
import struct
import subprocess
import tomllib
from typing import NamedTuple

import numpy as np

from ..header import ccctok, clodtok

REPO_ROOT = Path(__file__).resolve().parents[3]


class BinaryPaths(NamedTuple):
    ffmpeg: str = "ffmpeg"
    ffprobe: str = "ffprobe"
    sevenzip: str = "7zz"


class FolderSource(NamedTuple):
    name: str
    root: str
    select: tuple[str, ...] = ("*",)
    recursive: bool = True
    limit: int = 0
    mime: str = ""
    src_id: int = -1
    weight: float = 1.0
    arm: str = "webtext"
    modalities: tuple[str, ...] = ("text", "chat")
    kind: str = "folder"


class ParquetSource(NamedTuple):
    name: str
    paths: tuple[str, ...]
    octet_column: str = "octets"
    name_column: str = "name"
    mime_column: str = "mime"
    limit: int = 0
    src_id: int = -1
    weight: float = 1.0
    arm: str = "webtext"
    modalities: tuple[str, ...] = ("text", "chat")
    kind: str = "parquet"


class MemoryDBSource(NamedTuple):
    name: str
    schema_sql: str
    query: str
    ingest_table: str = "media"
    ingest_sources: tuple[str, ...] = ()
    octet_column: str = "octets"
    name_column: str = "name"
    mime_column: str = "mime"
    limit: int = 0
    src_id: int = -1
    weight: float = 1.0
    arm: str = "webtext"
    modalities: tuple[str, ...] = ("text", "chat")
    kind: str = "memory_db"


class DatasetServiceSource(NamedTuple):
    """An ATNDS002 descriptor and discovery product or verified local replica."""
    name: str
    descriptor: object
    discovery: object = None
    root: str = ""
    blobs: tuple[str, ...] = ()
    src_id: int = -1
    weight: float = 1.0
    arm: str = "webtext"
    modalities: tuple[str, ...] = ("text", "chat")
    kind: str = "dataset_service"


class RasterCatalogSourceSpec(NamedTuple):
    """Original source manifest, local ranged catalog, or service configuration."""
    name: str
    manifest: str = ""
    dataset: object = None
    source: object = None
    src_id: int = -1
    weight: float = 1.0
    arm: str = "multimodal"
    modalities: tuple[str, ...] = ("image",)
    kind: str = "raster_catalog"


class TinyStoriesSourceSpec(NamedTuple):
    name: str
    descriptor: object
    discovery: object
    manifest_blob: str = "tinystories_train_byte_spans_v4_manifest.json"
    mirror_blob: str = "TinyStories-train.txt"
    rewrite_blob: str = "scheherazade.jsonl"
    src_id: int = -1
    weight: float = 1.0
    arm: str = "webtext"
    modalities: tuple[str, ...] = ("text", "chat")
    kind: str = "tinystories"


class AudioOpusDonorSourceSpec(NamedTuple):
    name: str
    manifest: str = ""
    media_names: tuple[str, ...] = ()
    descriptor: object = None
    discovery: object = None
    manifest_blob: str = "opus_donor_manifest.json"
    src_id: int = -1
    weight: float = 1.0
    arm: str = "multimodal"
    modalities: tuple[str, ...] = ("audio",)
    kind: str = "audio_opus_donor"


class TaskBasisSourceSpec(NamedTuple):
    """A task-basis population whose member names refer to declared octet sources."""
    name: str
    population: Mapping
    src_id: int = -1
    weight: float = 1.0
    arm: str = "webtext"
    modalities: tuple[str, ...] = ("text", "chat")
    kind: str = "task_basis"


class IndexedCorpusSource(NamedTuple):
    src_id: int
    name: str
    arm: str
    kind: str
    weight: float
    modalities: tuple[str, ...]
    index_tsv: str = ""
    jsonl_path: str = ""
    archive_dir: str = ""
    archive_pattern: str = ""
    video_globs: tuple[str, ...] = ()
    opus_donor_dir: str = ""
    stills_manifest: str = ""
    opus_media_names: tuple[str, ...] = ()
    subject: str = ""
    observation: str = ""


SourceSpec = (IndexedCorpusSource | FolderSource | ParquetSource | MemoryDBSource |
              DatasetServiceSource | RasterCatalogSourceSpec | TinyStoriesSourceSpec |
              AudioOpusDonorSourceSpec | TaskBasisSourceSpec)


class CorpusConfig(NamedTuple):
    title: str
    sources: tuple[SourceSpec, ...]
    base_dir: Path
    vocab_raw: dict[str, object]
    input_sha256: str
    binaries: BinaryPaths = BinaryPaths()
    name: str = "open"
    seed: int = 0
    webtext_weight: float = 1.0
    multimodal_weight: float = 1.0
    webtext_chat_weight: float = 1.0
    multimodal_beam_weight: float = 1.0
    holdout_mod: int = 10
    max_doc_bytes: int = 12288
    min_doc_bytes: int = 1
    media_image_size: int = 64
    media_audio_sr: int = 16000
    media_audio_samples: int = 4096
    media_image_haar_levels: int = 3
    media_audio_haar_levels: int = 5
    media_image_quant_shift: int = 2
    media_motion_quant_shift: int = 1
    media_motion_deadzone: int = 2
    media_audio_quant_shift: int = 5
    media_audio_deadzone: int = 1
    image_bitplane_prob: float = 0.25
    coarse_stage_fraction: float = 0.5
    require_nonempty_media: bool = False

    def source_weights(self, is_chat: bool) -> dict[str, float]:
        arms = {
            "webtext": self.webtext_chat_weight if is_chat else self.webtext_weight,
            "multimodal": self.multimodal_beam_weight if is_chat else self.multimodal_weight,
        }
        totals = {arm: sum(s.weight for s in self.sources if s.arm == arm) for arm in arms}
        weights = {
            s.name: arms[s.arm] * s.weight / totals[s.arm]
            for s in self.sources if s.weight > 0 and arms[s.arm] > 0
        }
        total = sum(weights.values())
        return {name: weight / total for name, weight in weights.items()}


class SampledDocument(NamedTuple):
    parent_id: str
    src_id: int
    source: str
    modality: str
    wire: bytes
    raw_bytes: int
    is_chat: bool
    prompt_byte_cut: int


_MASK = (1 << 64) - 1


def splitmix64(counter: int) -> int:
    x = (counter + 0x9E3779B97F4A7C15) & _MASK
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK
    return x ^ (x >> 31)


def choose(counter: int, extent: int) -> int:
    """Lemire reduction. Reject the incomplete interval of the 128-bit product."""
    if not 0 < extent <= 1 << 64:
        raise ValueError("Expected a nonempty uint64 range")
    threshold = (1 << 64) % extent
    while True:
        product = splitmix64(counter) * extent
        if (product & _MASK) >= threshold:
            return product >> 64
        counter += 0x9E3779B97F4A7C15


def _parent_split(name: str, modulus: int) -> str:
    key = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "little")
    return "holdout" if splitmix64(key) % modulus == 0 else "train"


def _spec(values: dict) -> SourceSpec:
    fields = values.copy()
    for key in ("modalities", "select", "paths", "ingest_sources", "video_globs",
                "opus_media_names", "media_names", "blobs"):
        if key in fields:
            value = fields[key]
            fields[key] = (value,) if isinstance(value, str) else tuple(value)
    match fields["kind"]:
        case "folder": return FolderSource(**fields)
        case "parquet": return ParquetSource(**fields)
        case "memory_db": return MemoryDBSource(**fields)
        case "dataset_service": return DatasetServiceSource(**fields)
        case "raster_catalog": return RasterCatalogSourceSpec(**fields)
        case "audio_opus_donor": return AudioOpusDonorSourceSpec(**fields)
        case "tinystories": return TinyStoriesSourceSpec(**fields)
        case "task_basis": return TaskBasisSourceSpec(**fields)
        case "sectioned_articles" | "archived_guides" | "deletion_debates" | "threaded_posts" | "media" | "field_tapes" | "gif_fields" | "action_tapes" as kind:
            media = kind in ("media", "field_tapes", "gif_fields", "action_tapes")
            if kind == "action_tapes":
                fields.setdefault("modalities", ("image", "motion", "audio", "bytecode", "runtime", "metadata", "text", "bytes"))
            if kind in ("field_tapes", "gif_fields"):
                fields.setdefault("modalities", ("image", "motion"))
            fields.setdefault("src_id", -1)
            fields.setdefault("arm", "multimodal" if media else "webtext")
            fields.setdefault("modalities", ("image", "motion", "audio") if media else ("text", "chat"))
            fields.setdefault("weight", 1.0)
            return IndexedCorpusSource(**fields)
        case other: raise ValueError(f"Unsupported source kind {other!r}")


def _path(base: Path, name: str | Path) -> Path:
    return (base / Path(name).expanduser()).resolve()


def bind_sources(specs, base_dir: Path) -> tuple[SourceSpec, ...]:
    used = {s.src_id for s in specs if s.src_id >= 0}
    if len(used) != sum(s.src_id >= 0 for s in specs) or len({s.name for s in specs}) != len(specs):
        raise ValueError("Corpus source names and IDs must be unique")
    available = (i for i in range(len(specs)) if i not in used)
    result = []
    for src in specs:
        if src.src_id < 0:
            src = src._replace(src_id=next(available))
        if isinstance(src, IndexedCorpusSource):
            paths = {k: str(_path(base_dir, v)) for k, v in src._asdict().items()
                     if k in ("index_tsv", "jsonl_path", "archive_dir", "opus_donor_dir", "stills_manifest") and v}
            src = src._replace(**paths, video_globs=tuple(str(base_dir / Path(p).expanduser()) for p in src.video_globs))
        result.append(src)
    return tuple(result)


def load_corpus_config(path_or_text, *, is_text=False, base_dir=None) -> CorpusConfig:
    path = None if is_text else Path(path_or_text).expanduser().resolve()
    raw = path_or_text.encode() if is_text else path.read_bytes()
    digest = hashlib.sha256(raw)
    data = tomllib.loads(raw.decode())
    base = Path(base_dir or (path.parent if path else Path.cwd())).expanduser().resolve()
    sources = bind_sources(tuple(map(_spec, data.get("sources", ()))), base)
    if is_text or base_dir is not None:
        digest.update(str(base).encode())
    return CorpusConfig(data.get("title", path.stem if path else "toml"), sources, base,
                        clodtok.VocabTrainConfig(**data.get("vocab", {}))._asdict(),
                        digest.hexdigest(), BinaryPaths(**data.get("binaries", {})),
                        **data.get("curriculum", {}), **data.get("chat_curriculum", {}))


def extend_config(cfg, extra_sources):
    if not extra_sources:
        return cfg
    extras = tuple(_spec(dict(s)) if isinstance(s, Mapping) else s for s in extra_sources)
    sources = bind_sources(cfg.sources + extras, cfg.base_dir)
    digest = hashlib.sha256(bytes.fromhex(cfg.input_sha256))
    digest.update(json.dumps((cfg.base_dir, sources), default=str, sort_keys=True).encode())
    return cfg._replace(sources=sources, input_sha256=digest.hexdigest())


# PAR1 with required PLAIN BYTE_ARRAY columns, uncompressed or GZIP.
# Field numbers and types follow the Thrift compact protocol.
def _varint(stream):
    value = shift = 0
    while True:
        byte = stream.read(1)[0]
        value |= (byte & 127) << shift
        if byte < 128:
            return value
        shift += 7


def _compact(stream, tag=12):
    match tag:
        case 1 | 2: return tag == 1
        case 3: return stream.read(1)[0]
        case 4 | 5 | 6:
            n = _varint(stream)
            return (n >> 1) ^ -(n & 1)
        case 7: return struct.unpack("<d", stream.read(8))[0]
        case 8: return stream.read(_varint(stream))
        case 9 | 10:
            n, element = divmod(stream.read(1)[0], 16)
            return [_compact(stream, element) for _ in range(_varint(stream) if n == 15 else n)]
        case 11:
            n = _varint(stream)
            if not n:
                return {}
            k, v = divmod(stream.read(1)[0], 16)
            return {_compact(stream, k): _compact(stream, v) for _ in range(n)}
        case 12:
            fields, last = {}, 0
            while header := stream.read(1)[0]:
                delta, kind = divmod(header, 16)
                last = last + delta if delta else _compact(stream, 4)
                fields[last] = _compact(stream, kind)
            return fields
        case _: raise ValueError(f"Unknown compact type {tag}")


def _uv(n):
    return bytes([128 | n & 127]) + _uv(n >> 7) if n >= 128 else bytes([n])


def _field_bytes(*fields):
    out, last = bytearray(), 0
    for number, kind, value in fields:
        out.append(((number - last) << 4) | kind)
        last = number
        match kind:
            case 5 | 6: out.extend(_uv(value << 1))
            case 8: out.extend(_uv(len(value)) + value)
            case 9:
                element, items = value
                out.append((min(15, len(items)) << 4) | element)
                if len(items) >= 15:
                    out.extend(_uv(len(items)))
                out.extend(b"".join(items))
            case 12: out.extend(value)
    out.append(0)
    return bytes(out)


def encode_parquet_columns(columns: dict[str, list[bytes]], compress: bool = False) -> bytes:
    count = len(next(iter(columns.values())))
    data, chunks, total = bytearray(b"PAR1"), [], 0
    schema = [_field_bytes((4, 8, b"schema"), (5, 5, len(columns)))]
    for name, values in columns.items():
        if len(values) != count:
            raise ValueError("Parquet columns have unequal lengths")
        key = name.encode()
        schema.append(_field_bytes((1, 5, 6), (3, 5, 0), (4, 8, key)))
        plain = b"".join(struct.pack("<I", len(v)) + v for v in values)
        payload = gzip.compress(plain, compresslevel=6, mtime=0) if compress else plain
        page = _field_bytes((1, 5, count), (2, 5, 0), (3, 5, 3), (4, 5, 3))
        header = _field_bytes((1, 5, 0), (2, 5, len(plain)), (3, 5, len(payload)), (5, 12, page))
        offset, size = len(data), len(header) + len(plain)
        data.extend(header)
        data.extend(payload)
        total += size
        meta = _field_bytes((1, 5, 6), (2, 9, (5, [b"\0"])), (3, 9, (8, [_uv(len(key)) + key])),
                            (4, 5, 2 if compress else 0), (5, 6, count), (6, 6, size),
                            (7, 6, len(data) - offset), (9, 6, offset))
        chunks.append(_field_bytes((2, 6, offset), (3, 12, meta)))
    group = _field_bytes((1, 9, (12, chunks)), (2, 6, total), (3, 6, count))
    footer = _field_bytes((1, 5, 1), (2, 9, (12, schema)), (3, 6, count),
                          (4, 9, (12, [group])), (6, 8, b"cca1"))
    data.extend(footer)
    data.extend(struct.pack("<I", len(footer)) + b"PAR1")
    return bytes(data)


class FileSlice(NamedTuple):
    path: Path
    offset: int = 0
    gzip_offset: int | None = None


class ServiceSlice(NamedTuple):
    client: object
    blob: str
    offset: int = 0


class StorySpan(NamedTuple):
    span: ServiceSlice
    encoding: object
    digest: str


class OctetRecord(NamedTuple):
    item_id: str
    source: str
    name: str
    uri: str
    mime: str
    byte_length: int
    backing: FileSlice | ServiceSlice | StorySpan | bytes
    parent_id: str = ""

    def read_bytes(self) -> bytes:
        match self.backing:
            case bytes() as raw:
                return raw
            case FileSlice(path, offset, compressed):
                with path.open("rb") as stream:
                    stream.seek(offset)
                    if compressed is None:
                        return stream.read(self.byte_length)
                    with gzip.GzipFile(fileobj=stream) as page:
                        page.seek(compressed)
                        return page.read(self.byte_length)
            case ServiceSlice() as span:
                return _service_bytes(span, self.byte_length)
            case StorySpan(span, encoding, digest):
                from ..tinystories_corpus import _decode_record
                text = _decode_record(_service_bytes(span, self.byte_length), encoding)
                if hashlib.sha256(text).hexdigest() != digest:
                    raise ValueError("TinyStories text differs from its indexed identity")
                return text


def _parquet_rows(path, columns, lazy=None):
    with path.open("rb") as stream:
        if stream.read(4) != b"PAR1":
            raise ValueError(f"{path}: bad PAR1 magic")
        stream.seek(-8, os.SEEK_END)
        size, magic = struct.unpack("<I4s", stream.read(8))
        if magic != b"PAR1":
            raise ValueError(f"{path}: bad PAR1 footer")
        stream.seek(-8 - size, os.SEEK_END)
        for group in _compact(stream)[4]:
            values = {}
            for chunk in group[1]:
                meta = chunk[3]
                key = meta[3][-1].decode()
                if key not in columns:
                    continue
                if meta[1] != 6 or meta[4] not in (0, 2):
                    raise ValueError("Expected uncompressed or GZIP byte arrays")
                column = values[key] = []
                stream.seek(meta[9])
                while len(column) < group[3]:
                    header = _compact(stream)
                    if header[1] != 0 or header[5][2] != 0:
                        raise ValueError("Expected a PLAIN data page")
                    start = stream.tell()
                    page = gzip.GzipFile(fileobj=stream) if meta[4] else stream
                    try:
                        for _ in range(header[5][1]):
                            length, = struct.unpack("<I", page.read(4))
                            if key == lazy:
                                span = FileSlice(path, start, page.tell()) if meta[4] else FileSlice(path, page.tell())
                                column.append((span, length))
                                page.seek(length, os.SEEK_CUR)
                            else:
                                column.append(page.read(length))
                    finally:
                        if page is not stream:
                            page.close()
                    stream.seek(start + header[3])
            for i in range(group[3]):
                yield {k: col[i] for k, col in values.items()}



def _mime(name: str, ov: str = "") -> str:
    mime = ov or mimetypes.guess_type(name)[0]
    if mime:
        return mime
    ext = Path(name).suffix.lower()
    return {".md": "text/markdown", ".f32": "audio/x-raw-f32le", ".mpg": "video/mpeg",
            ".mp4": "video/mp4", ".mp3": "audio/mpeg", ".bc": "application/x-llvm-bc"}.get(ext, "application/octet-stream")


def _service_bytes(span, length):
    import torch
    from ..dataset_service import DatasetByteRange, cpu_tensor_byte_view, read_dataset_ranges
    dest = torch.empty(length, dtype=torch.uint8, pin_memory=torch.cuda.is_available())
    read_dataset_ranges(span.client, (DatasetByteRange(span.blob, span.offset, length),), (dest,))
    return bytes(cpu_tensor_byte_view(dest).view)


def _dataset(src, base):
    from .. import dataset_service as ds
    descriptor = src.descriptor
    if isinstance(descriptor, (Path, str)):
        descriptor = json.loads(_path(base, descriptor).read_bytes())
    match descriptor:
        case ds.DatasetDescriptor(): pass
        case {"case": "content_addressed_blobs_v1"}:
            descriptor = ds.content_addressed_dataset_descriptor_from_mapping(descriptor)
        case _: descriptor = ds.dataset_descriptor_from_mapping(descriptor)
    if isinstance(src, DatasetServiceSource) and src.root:
        return ds.open_local_dataset_replica(descriptor, _path(base, src.root))
    discovery = src.discovery
    if isinstance(discovery, Mapping):
        discovery = ds.dataset_discovery_config_from_mapping(discovery)
    return ds.open_dataset_client(descriptor, discovery)


def _blob_rows(src, base):
    from ..dataset_service import LocalDatasetReplica
    dataset = _dataset(src, base)
    for blob in dataset.descriptor.blobs:
        if src.blobs and blob.name not in src.blobs:
            continue
        match dataset:
            case LocalDatasetReplica(_, paths): backing = FileSlice(paths[blob.name])
            case _: backing = ServiceSlice(dataset, blob.name)
        yield (blob.name, f"dataset://{dataset.descriptor.identity}/{blob.name}",
               _mime(blob.name), blob.byte_length, backing, blob.sha256)


def _raster_rows(src, base):
    if not src.manifest:
        from ..dataset_service import DecodedTensorCache
        from ..raster_catalog_source import open_raster_catalog_source, raster_catalog_source_configuration_from_mapping
        config = raster_catalog_source_configuration_from_mapping(src.dataset, src.source)
        raster = open_raster_catalog_source(config, DecodedTensorCache(1 << 20))
        for i, digest in enumerate(raster.member_sha256):
            fmt = raster.encodings[int(raster.encoding_positions[i])].image_format
            backing = ServiceSlice(raster.dataset, raster.payload_blob.name, int(raster.byte_offsets[i]))
            yield (f"{i}.{fmt.lower()}", f"dataset://{raster.dataset.descriptor.identity}#{i}",
                   f"image/{fmt.lower()}", int(raster.byte_lengths[i]), backing, digest)
        return
    path = _path(base, src.manifest)
    data = json.loads(path.read_bytes())
    for member in data["members"]:
        match data["format"]:
            case "attn_demo_immutable_raster_source_manifest_v1":
                file = path.parent / member["path"]
                name, uri, encoding = file.name, str(file), member["encoding"]
                backing = FileSlice(file)
            case "attn_demo_immutable_raster_catalog_v3":
                encoding = data["encodings"][member["encoding_ordinal"]]
                name = f'{member["ordinal"]}.{encoding["image_format"].lower()}'
                uri = f'{path}#{member["ordinal"]}'
                backing = FileSlice(path.parent / data["payload_blob"]["name"], member["byte_offset"])
            case other: raise ValueError(f"Unsupported raster manifest {other}")
        parent = member["provenance"].get("media_name", member["sha256"])
        yield name, uri, f'image/{encoding["image_format"].lower()}', member["byte_length"], backing, parent


def _opus_rows(src, base):
    if src.manifest:
        path = _path(base, src.manifest)
        if path.is_dir():
            path /= src.manifest_blob
        data = json.loads(path.read_bytes())
        packet = path.parent / data["packet_blob"]["name"]
        backing, identity = FileSlice(packet), data["source_dataset"]["identity"]
        tiles = data["tiles"]
    else:
        from ..audio_opus_donor import audio_opus_donor_manifest_from_mapping
        from ..dataset_service import read_dataset_blob
        client = _dataset(src, base)
        manifest = audio_opus_donor_manifest_from_mapping(json.loads(read_dataset_blob(client, src.manifest_blob)))
        backing = ServiceSlice(client, manifest.packet_blob)
        identity = manifest.source_dataset_identity
        tiles = (t._asdict() for t in manifest.tiles)
    for tile in tiles:
        index, ordinal = tile["source_media_index"], tile["tile_identity"]
        parent = src.media_names[index] if src.media_names else f"{identity}/{index}"
        yield (f"{ordinal}.opus", f"opus://{identity}/{ordinal}", "audio/ogg",
               tile["container_byte_length"], backing._replace(offset=tile["container_byte_offset"]), parent)


def _stories(src, base, state):
    from ..tinystories_corpus import load_tinystories_corpus_artifact
    key = ("stories", src.name)
    if key not in state:
        client = _dataset(src, base)
        artifact = load_tinystories_corpus_artifact(client, src.manifest_blob, mirror_blob=src.mirror_blob,
                                                   rewrite_blob=src.rewrite_blob, pin_memory=False)
        state[key] = client, artifact
    return state[key]


def _story(client, family, i):
    start, stop = family.spans[i].tolist()
    digest = bytes(family.identities[i].tolist()).hex()
    span = StorySpan(ServiceSlice(client, family.source.name, start), family.encoding, digest)
    return f"{digest}.txt", f"dataset://{client.descriptor.identity}/{family.source.name}#{i}", "text/plain", stop-start, span, digest


def _folder_rows(src, base):
    root = _path(base, src.root)
    patterns = tuple(p.lower() for p in src.select)
    files = root.rglob("*") if src.recursive else root.glob("*")
    selected = (f for f in files if f.is_file() and any(
        fnmatch.fnmatchcase(f.name.lower(), p) or fnmatch.fnmatchcase(f.relative_to(root).as_posix().lower(), p)
        for p in patterns))
    for file in nsmallest(src.limit, selected) if src.limit else sorted(selected):
        yield file.name, str(file), _mime(file.name, src.mime), file.stat().st_size, FileSlice(file), file.name


def _sql_rows(src, inputs):
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("PRAGMA temp_store=MEMORY")
        db.executescript(src.schema_sql)
        parents = {}
        for rec in inputs:
            parents[rec.name] = rec.parent_id
            db.execute(f"INSERT INTO {src.ingest_table} (source,name,uri,mime,octets) VALUES (?,?,?,?,?)",
                       (rec.source, rec.name, rec.uri, rec.mime, rec.read_bytes()))
        db.row_factory = sqlite3.Row
        for i, row in enumerate(db.execute(src.query)):
            fields = dict(row)
            name, raw = str(fields.get(src.name_column, f"db_{i}")), bytes(fields[src.octet_column])
            yield (name, f"memory_db://{src.name}/{i}", _mime(name, fields.get(src.mime_column)),
                   len(raw), raw, parents.get(name, name))


def _source_rows(src, specs, base, state):
    match src:
        case FolderSource(): yield from _folder_rows(src, base)
        case ParquetSource():
            cols = src.name_column, src.mime_column, src.octet_column
            for path in map(Path, src.paths):
                path = _path(base, path)
                if not path.exists():
                    continue
                for i, row in enumerate(_parquet_rows(path, cols, src.octet_column)):
                    name = row.get(src.name_column, f"r{i}".encode()).decode(errors="replace")
                    mime = row.get(src.mime_column, b"").decode(errors="replace")
                    span, length = row[src.octet_column]
                    yield name, f"parquet://{path}#{i}", _mime(name, mime), length, span, name
        case MemoryDBSource():
            inputs = (rec for name in src.ingest_sources for rec in source_records(specs, base, name, state))
            yield from _sql_rows(src, inputs)
        case DatasetServiceSource(): yield from _blob_rows(src, base)
        case RasterCatalogSourceSpec(): yield from _raster_rows(src, base)
        case AudioOpusDonorSourceSpec(): yield from _opus_rows(src, base)
        case TinyStoriesSourceSpec():
            client, artifact = _stories(src, base, state)
            for family in artifact.families:
                for i in range(len(family.spans)):
                    yield _story(client, family, i)
        case TaskBasisSourceSpec() | IndexedCorpusSource(): return


def source_records(specs, base, name, state):
    key = ("records", name)
    if key not in state:
        src = next(s for s in specs if s.name == name)
        rows = _source_rows(src, specs, base, state)
        limit = getattr(src, "limit", 0)
        state[key] = tuple(OctetRecord(f"{name}:{i:04d}", name, *row)
                           for i, row in enumerate(islice(rows, limit or None)))
    return state[key]


def collect_source_records(specs, base_dir, *, state_cache=None) -> tuple[OctetRecord, ...]:
    state = {} if state_cache is None else state_cache
    return tuple(rec for src in specs for rec in source_records(specs, base_dir, src.name, state))


def fourcc(tag: str) -> int:
    b = tag.encode("ascii")
    if len(b) != 4:
        raise ValueError(f"fourcc must be 4 ASCII bytes, got {tag!r}")
    return int.from_bytes(b, "little")


FOURCC_TEXT = fourcc("TEXT")
FOURCC_IMG2 = fourcc("IMG2")
FOURCC_MOT2 = fourcc("MOT2")
FOURCC_AUD1 = fourcc("AUD1")

_IMG_META_STRUCT = struct.Struct("<HHHHBB")   # H, W, C, levels, quant_shift, flags
_AUD_META_STRUCT = struct.Struct("<IHBBH")    # sample_rate, num_samples, channels, levels, quant_shift

_HEADING_UNDERLINE_RE = re.compile(r"^[\s=\-*~#_+]{4,}$")
_HEADING_PREFIX_RE = re.compile(
    r"^(?:[0-9IVX]+(?:\.[0-9a-zA-Z]+)*[\.\)\s]+|\[[^\]]{2,32}\]\s*|Section\s+\w+[:.\-\s]+)(.{3,70})$"
)


def _quant_deadzone_signed(arr: np.ndarray, shift: int, deadzone: int = 0) -> np.ndarray:
    """Signed arithmetic deadzone + right-shift toward zero for void-sparse detail shells."""
    out = arr
    if deadzone > 0:
        out = np.where(np.abs(out) <= deadzone, 0, out)
    if shift > 0:
        sgn = np.sign(out)
        mag = np.abs(out) >> shift
        out = sgn * mag
    return np.ascontiguousarray(out, dtype=np.int64)


def haar2d_int_lifting_stages(
    arr_hwc: np.ndarray,
    levels: int = 3,
    quant_shift: int = 2,
    deadzone: int = 0,
) -> list[np.ndarray]:
    """2D reversible integer Haar lifting returning coarse-to-fine 1D int64 stages."""
    cur = np.asarray(arr_hwc, dtype=np.int64)
    if cur.ndim != 3:
        raise ValueError(f"expected (H, W, C) array, got shape {cur.shape}")
    fine_to_coarse: list[np.ndarray] = []
    for lvl in range(levels):
        h, w, _c = cur.shape
        if h < 2 or w < 2:
            break
        if h & 1:
            cur = np.concatenate([cur, cur[-1:, :, :]], axis=0)
        if w & 1:
            cur = np.concatenate([cur, cur[:, -1:, :]], axis=1)
        # Horizontal S-transform
        h_even = cur[:, 0::2, :]
        h_odd = cur[:, 1::2, :]
        h_diff = h_odd - h_even
        h_avg = h_even + (h_diff >> 1)
        # Vertical S-transform on both horizontal bands
        ll_even, ll_odd = h_avg[0::2, :, :], h_avg[1::2, :, :]
        hl = ll_odd - ll_even
        ll = ll_even + (hl >> 1)
        lh_even, lh_odd = h_diff[0::2, :, :], h_diff[1::2, :, :]
        hh = lh_odd - lh_even
        lh = lh_even + (hh >> 1)
        # Stack detail subbands (LH, HL, HH) for this scale; quantize finer scales gently
        lvl_shift = max(0, quant_shift - (levels - 1 - lvl)) if quant_shift > 0 else 0
        det = np.stack([lh, hl, hh], axis=2).reshape(-1)
        fine_to_coarse.append(_quant_deadzone_signed(det, shift=lvl_shift, deadzone=deadzone))
        cur = ll
    stages = [np.ascontiguousarray(cur.reshape(-1), dtype=np.int64)]
    stages.extend(reversed(fine_to_coarse))
    return stages


def haar1d_int_lifting_stages(
    arr_tc: np.ndarray,
    levels: int = 5,
    quant_shift: int = 5,
    deadzone: int = 1,
) -> list[np.ndarray]:
    """1D reversible integer Haar lifting returning coarse-to-fine 1D int64 stages."""
    cur = np.asarray(arr_tc, dtype=np.int64)
    if cur.ndim == 1:
        cur = cur[:, None]
    if quant_shift > 0:
        cur = _quant_deadzone_signed(cur, shift=quant_shift, deadzone=0)
    fine_to_coarse: list[np.ndarray] = []
    for _lvl in range(levels):
        n = cur.shape[0]
        if n < 2:
            break
        if n & 1:
            cur = np.concatenate([cur, cur[-1:, :]], axis=0)
        even = cur[0::2, :]
        odd = cur[1::2, :]
        diff = odd - even
        avg = even + (diff >> 1)
        fine_to_coarse.append(_quant_deadzone_signed(diff.reshape(-1), shift=0, deadzone=deadzone))
        cur = avg
    stages = [np.ascontiguousarray(cur.reshape(-1), dtype=np.int64)]
    stages.extend(reversed(fine_to_coarse))
    return stages


# ---------------------------------------------------------------------------
# Indexed text. Each aligned slot can contain at most one line start in
# these TSV schemas (even the shortest row exceeds eight bytes).
# ---------------------------------------------------------------------------

def _sample_tsv_line_o1(path: Path, split: str | None, counter: int) -> list[str]:
    """Sample line starts uniformly, independent of row length, with no offset table."""
    with path.open("rb") as stream:
        slots = (os.fstat(stream.fileno()).st_size + 7) // 8
        for attempt in range(65536):
            start = 8 * choose(counter + attempt, slots)
            if start:
                prefix = os.pread(stream.fileno(), 8, start - 1)
                if b"\n" not in prefix:
                    continue
                start += prefix.index(b"\n")
            stream.seek(start)
            line = stream.readline()
            if line and (split is None or line.startswith(split.encode() + b"\t")):
                return line.decode().rstrip("\r\n").split("\t")
    raise ValueError(f"No {split} row found in {path}")


def _read_jsonl_record_o1(jsonl_path: Path, byte_offset: int, byte_len: int) -> dict:
    with jsonl_path.open("rb") as f:
        f.seek(byte_offset)
        raw = f.read(byte_len)
    return json.loads(raw.decode("utf-8", errors="replace"))


def _pretty_game(slug: str) -> str:
    parts = slug.strip("-").split("-", 1)
    raw = parts[1] if len(parts) == 2 and parts[0].isdigit() else slug
    return " ".join(w.capitalize() for w in raw.replace("-", " ").split()).strip() or slug


def _extract_guide_headings(text: str) -> list[tuple[int, str]]:
    lines = text.splitlines(keepends=True)
    headings: list[tuple[int, str]] = []
    pos = 0
    for i, line in enumerate(lines):
        stripped = line.strip()
        prev_blank = (i == 0) or (lines[i - 1].strip() == "") or bool(_HEADING_UNDERLINE_RE.match(lines[i - 1].strip()))
        nxt = lines[i + 1].strip() if i + 1 < len(lines) else ""
        cand = None
        if prev_blank and 4 <= len(stripped) <= 56 and "..." not in stripped and "|" not in stripped:
            if _HEADING_UNDERLINE_RE.match(nxt) and any(c.isalpha() for c in stripped):
                cand = stripped.strip("=-*~#_+| ")
            elif _HEADING_PREFIX_RE.match(stripped):
                cand = stripped
        if cand:
            headings.append((pos, re.sub(r"\s+", " ", cand).strip()))
        pos += len(line)
    return headings


def _slice_text_window(text: str, counter: int, max_bytes: int) -> str:
    raw = text.encode("utf-8", errors="ignore")
    if len(raw) <= max_bytes:
        return text
    max_start = len(text) - max(256, max_bytes // 2)
    start = choose(counter, max(1, max_start))
    nl = text.find("\n\n", start, start + 1024)
    if nl >= 0:
        start = nl + 2
    chunk = text[start : start + max_bytes]
    # Trim cleanly to UTF-8 byte limit
    chunk = chunk.encode("utf-8")[:max_bytes].decode("utf-8", errors="ignore")
    end_nl = chunk.rfind("\n\n")
    if end_nl > len(chunk) // 2:
        chunk = chunk[:end_nl]
    return chunk.strip() or raw[:max_bytes].decode("utf-8", errors="ignore")


def _text(src: IndexedCorpusSource, parent: str, body: str) -> SampledDocument:
    raw = body.encode("utf-8", errors="replace")
    wire = ccctok.tokenize(raw, kind_tag=FOURCC_TEXT)
    return SampledDocument(parent, src.src_id, src.name, "text", wire, len(raw), False, 0)


def _chat(src: IndexedCorpusSource, parent: str, prompt_text: str, response_text: str) -> SampledDocument:
    """Release the prompt under an extent-free root, then append the response child."""
    p_bytes = prompt_text.encode("utf-8", errors="replace")
    r_bytes = response_text.encode("utf-8", errors="replace")
    if not p_bytes:
        p_bytes = b"User:\n"
    if not r_bytes:
        r_bytes = b"\n"
    return _chat_bytes(src, parent, p_bytes, r_bytes)


def _chat_bytes(src, parent, p_bytes, r_bytes):
    # The prompt must be identical for every response, including its root header.
    writer = ccctok.stream_writer()
    writer.begin_enclosure(bit_width=8, meta=b"CHAT")
    writer.write_bytes(p_bytes)
    cut = writer.size
    writer.write_bytes(r_bytes)
    writer.end_enclosure()
    return SampledDocument(parent, src.src_id, src.name, "chat", writer.bytes(),
                           len(p_bytes) + len(r_bytes), True, cut)


def _encode_stages_with_beam_cut(
    kind_tag: int,
    meta: bytes,
    stages: list[np.ndarray],
    *,
    is_chat: bool,
    coarse_stage_fraction: float,
) -> tuple[bytes, int]:
    """Encode coarse-to-fine stages into sibling CCA3 enclosures and compute exact Bricken-beam prompt_byte_cut."""
    wire = ccctok.tokenize_stages(kind_tag, meta, stages)
    if not is_chat:
        return wire, 0
    forest = ccctok.detokenize(wire)
    # Enclosures: 0=root container, 1..S = sibling stage enclosures (stage 0..S-1)
    n_stages = len(stages)
    enclosures = forest.enclosures
    if len(enclosures) <= 2 or n_stages < 2:
        return wire, 0
    coarse_stages = max(1, min(n_stages - 1, int(round(n_stages * coarse_stage_fraction))))
    fine_enc_idx = 1 + coarse_stages
    if fine_enc_idx < len(enclosures):
        return wire, int(enclosures[fine_enc_idx].wire_lo)
    return wire, 0


def _sample_sectioned_articles(cfg, src: IndexedCorpusSource, split: str, counter: int, is_chat: bool) -> SampledDocument:
    jsonl_path = Path(src.jsonl_path)
    index_path = Path(src.index_tsv)
    parts = _sample_tsv_line_o1(index_path, split, splitmix64(counter))
    doc_id, _api, _clen, off_s, blen_s = parts[1], parts[2], parts[3], parts[4], parts[5]
    rec = _read_jsonl_record_o1(jsonl_path, int(off_s), int(blen_s))
    title = str(rec.get("title") or doc_id)
    text = str(rec.get("text") or "")
    sections = rec.get("sections") or []

    if is_chat:
        if sections:
            heading, body = sections[choose(counter + 1, len(sections))]
            prompt = f"User: In {src.subject}, explain the section '{heading}' of the article '{title}'.\nAssistant: "
            response = _slice_text_window(str(body), counter + 2, cfg.max_doc_bytes // 2)
        else:
            excerpt = _slice_text_window(text, counter + 2, cfg.max_doc_bytes // 2)
            prompt = f"User: Summarize the {src.subject} lore and facts for '{title}'.\nAssistant: "
            response = excerpt
        return _chat(src, doc_id, prompt, response)

    body = _slice_text_window(f"# {title}\n\n{text}", counter + 2, cfg.max_doc_bytes)
    return _text(src, doc_id, body)


def _read_archived_guides_member(cfg, src: IndexedCorpusSource, gen: str, member_path: str) -> bytes:
    gen_num = re.sub(r"[^0-9]", "", gen) or "1"
    archive_path = Path(src.archive_dir).expanduser() / src.archive_pattern.format(gen=gen_num)
    proc = subprocess.run(
        [cfg.binaries.sevenzip, "e", "-so", "-spd", str(archive_path), member_path],
        capture_output=True,
        timeout=180,
        check=True,
    )
    if proc.stdout:
        return proc.stdout
    raise RuntimeError(f"Failed to read {src.subject} member {member_path} from {archive_path}")


def _sample_archived_guides(cfg, src: IndexedCorpusSource, split: str, counter: int, is_chat: bool) -> SampledDocument:
    index_path = Path(src.index_tsv).expanduser()
    parts = _sample_tsv_line_o1(index_path, split, splitmix64(counter))
    gen, plat, game_slug, _sz, rel = parts[1], parts[2], parts[3], parts[4], parts[5]
    raw_text = _read_archived_guides_member(cfg, src, gen, rel).decode("utf-8", errors="ignore")
    raw_text = re.sub(r"\r\n?", "\n", raw_text)
    raw_text = re.sub(r"\n{4,}", "\n\n\n", raw_text).strip()
    game_title = _pretty_game(game_slug)
    plat_label = plat.upper() if len(plat) <= 4 else plat.replace("-", " ").title()

    if is_chat:
        headings = _extract_guide_headings(raw_text)
        valid = [(pos, h) for pos, h in headings if pos + 200 < len(raw_text)]
        if valid:
            pos, heading = valid[choose(counter + 1, len(valid))]
            after = raw_text[pos : pos + cfg.max_doc_bytes // 2].strip()
            prompt = f"User: For the game {game_title} ({plat_label}), walk me through the '{heading}' section.\nAssistant: "
            response = _slice_text_window(after, counter + 2, cfg.max_doc_bytes // 2)
        else:
            window = _slice_text_window(raw_text, counter + 2, cfg.max_doc_bytes)
            cut_pt = min(max(1, len(window) // 3), len(window) - 1)
            prompt = f"User: Continue this {game_title} ({plat_label}) {src.subject} guide:\n\n{window[:cut_pt]}\nAssistant: "
            response = window[cut_pt:].strip() or window[cut_pt:]
        return _chat(src, rel, prompt, response)

    body = _slice_text_window(f"=== {game_title} ({plat_label}) ===\n\n{raw_text}", counter + 2, cfg.max_doc_bytes)
    return _text(src, rel, body)


def _sample_deletion_debates(cfg, src: IndexedCorpusSource, split: str, counter: int, is_chat: bool) -> SampledDocument:
    index_path = Path(src.index_tsv).expanduser()
    jsonl_path = Path(src.jsonl_path).expanduser()
    # AfD indexes conversations, so repeat nominations of one article
    # must be assigned together by article title.
    for attempt in range(512):
        parts = _sample_tsv_line_o1(index_path, None, splitmix64(counter + 10 + attempt))
        cid, off_s, blen_s = parts[1], parts[4], parts[5]
        rec = _read_jsonl_record_o1(jsonl_path, int(off_s), int(blen_s))
        title = str(rec.get("article_title") or f"AfD #{cid}")
        article = " ".join(title.replace("_", " ").casefold().split())
        if _parent_split(article, cfg.holdout_mod) == split:
            break
    else:
        raise ValueError(f"No {split} article found in {index_path}")
    utts = rec.get("utterances") or []

    formatted: list[str] = []
    spk_map: dict[str, str] = {}
    for i, u in enumerate(utts[:32]):
        raw_spk = str(u.get("speaker") or f"anon_{i}")
        if raw_spk not in spk_map:
            spk_map[raw_spk] = f"Editor-{len(spk_map) + 1}"
        role = (u.get("type") or "comment").title()
        body = re.sub(r"\s+", " ", str(u.get("text") or "").strip())
        if body:
            formatted.append(f"[{i + 1}] {spk_map[raw_spk]} ({role}): {body[:1400]}")

    if is_chat:
        outcome = str(rec.get("outcome_label") or "").strip()
        rationale = str(rec.get("outcome_rationale") or "").strip()
        if len(formatted) >= 2:
            split_idx = max(1, min(len(formatted) - 1, len(formatted) // 2))
            prompt_lines = "\n\n".join(formatted[:split_idx])
            resp_lines = "\n\n".join(formatted[split_idx:])
            verdict = f"\n\nClosing verdict: {outcome}." if outcome else ""
            if outcome and rationale:
                verdict += f" {rationale[:600]}"
            instruction = "Provide the deliberation and closing verdict." if outcome else "Continue the deliberation."
            excerpt = _slice_text_window(prompt_lines, counter + 2, cfg.max_doc_bytes // 2)
            prompt = f"User: {src.subject} Articles for Deletion nomination for '{title}':\n\n{excerpt}\n\n{instruction}\nAssistant: "
            budget = cfg.max_doc_bytes // 2 - len(verdict.encode())
            response = _slice_text_window(resp_lines, counter + 3, max(1, budget)) + verdict
        else:
            doc_text = f"=== {src.subject} AfD: {title} ===\n\n" + "\n\n".join(formatted)
            if outcome:
                doc_text += f"\n\nClosing verdict: {outcome}."
                if rationale:
                    doc_text += f" {rationale[:600]}"
            window = _slice_text_window(doc_text, counter + 2, cfg.max_doc_bytes)
            if len(window) > 1:
                cut_pt = min(max(1, len(window) // 3), len(window) - 1)
                prompt = f"User: Continue this {src.subject} Articles for Deletion discussion for '{title}':\n\n{window[:cut_pt]}\nAssistant: "
                response = window[cut_pt:].strip() or window[cut_pt:]
            else:
                prompt = f"User: Discuss the {src.subject} Articles for Deletion nomination for '{title}'.\nAssistant: "
                response = window or title
        return _chat(src, article, prompt, response)

    doc_text = f"=== {src.subject} AfD: {title} ===\n\n" + "\n\n".join(formatted)
    body = _slice_text_window(doc_text, counter + 2, cfg.max_doc_bytes)
    return _text(src, article, body)


def _sample_threaded_posts(cfg, src: IndexedCorpusSource, split: str, counter: int, is_chat: bool) -> SampledDocument:
    index_path = Path(src.index_tsv).expanduser()
    jsonl_path = Path(src.jsonl_path).expanduser()
    parts = _sample_tsv_line_o1(index_path, split, splitmix64(counter))
    sr, lid, off_s, blen_s = parts[1], parts[2], parts[6], parts[7]
    rec = _read_jsonl_record_o1(jsonl_path, int(off_s), int(blen_s))
    sub = rec.get("submission") or {}
    comms = rec.get("comments") or []
    title = str(sub.get("title") or f"(submission {lid})")
    selftext = str(sub.get("selftext") or "").strip()
    if selftext in ("[deleted]", "[removed]"):
        selftext = ""

    by_full_id: dict[str, dict] = {f"t1_{c['id']}": c for c in comms if c.get("id")}
    valid_comms = [
        c for c in comms
        if str(c.get("body") or "").strip() not in ("", "[deleted]", "[removed]")
    ]

    if is_chat:
        if valid_comms:
            reply_c = valid_comms[choose(counter + 1, len(valid_comms))]
            parent_id = str(reply_c.get("parent_id") or "")
            parent_c = by_full_id.get(parent_id)
            prompt_parts = [f"User: r/{sr} | Post: {title}"]
            if selftext:
                prompt_parts.append(selftext[:2400])
            if parent_c is not None:
                pbody = str(parent_c.get("body") or "").strip()[:1600]
                prompt_parts.append(f"Parent comment (u/{parent_c.get('author') or 'anon'}): {pbody}")
            prompt = "\n\n".join(prompt_parts) + "\nAssistant: "
            response = str(reply_c.get("body") or "").strip()[: cfg.max_doc_bytes // 2]
        else:
            window = _slice_text_window(selftext or title, counter + 2, cfg.max_doc_bytes)
            subject = f" '{title}'" if selftext else ""
            if len(window) > 1:
                cut_pt = min(max(1, len(window) // 3), len(window) - 1)
                prompt = f"User: Continue this r/{sr} post{subject}:\n\n{window[:cut_pt]}\nAssistant: "
                response = window[cut_pt:].strip() or window[cut_pt:]
            else:
                prompt = f"User: Discuss this r/{sr} post titled '{title}'.\nAssistant: "
                response = window or title
        return _chat(src, lid, prompt, response)

    lines = [f"=== r/{sr} | {title} ==="]
    if selftext:
        lines.append(selftext[:3000])
    for i, c in enumerate(valid_comms[:24]):
        body = re.sub(r"\s+", " ", str(c.get("body") or "").strip())
        lines.append(f"[c{i + 1}] u/{c.get('author') or 'anon'} (score {c.get('score', 0)}): {body[:1000]}")
    body = _slice_text_window("\n".join(lines), counter + 2, cfg.max_doc_bytes)
    return _text(src, lid, body)


def _get_video_duration(cfg, state, path: str) -> float:
    cached = state.get(("duration", path))
    if cached is not None:
        return cached
    proc = subprocess.run(
        [cfg.binaries.ffprobe, "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nw=1:nk=1", path],
        capture_output=True, text=True, timeout=10, check=True,
    )
    dur = float(proc.stdout.strip().splitlines()[0])
    state["duration", path] = dur
    return dur


def _video_seek(cfg, state, videos: list[str], draw: int) -> tuple[str, float]:
    path = videos[choose(draw + 1, len(videos))]
    duration = _get_video_duration(cfg, state, path)
    return path, duration * (0.05 + 0.87 * choose(draw + 2, 1 << 53) / (1 << 53))


def _videos(src):
    return sorted({path for pattern in src.video_globs for path in glob.iglob(pattern) if os.path.isfile(path)})


def _media_partitions(cfg, src):
    partitions = {key: ([], [], []) for key in ("train", "holdout")}
    videos = _videos(src)
    parents = {Path(p).name: _parent_split(Path(p).name, cfg.holdout_mod) for p in videos}
    # Preserve the small-collection split for whole episodes, including their derivatives.
    if len(parents) > 1 and len(set(parents.values())) == 1:
        only = next(iter(parents.values()))
        pick = min if only == "train" else max
        parent = pick(parents, key=lambda name: hashlib.sha256(name.encode()).digest())
        parents[parent] = "holdout" if only == "train" else "train"
    for video in videos:
        partitions[parents[Path(video).name]][0].append(video)
    derivatives = []
    if src.stills_manifest:
        stills = RasterCatalogSourceSpec(src.name, src.stills_manifest)
        derivatives.append((1, _raster_rows(stills, cfg.base_dir)))
    if src.opus_donor_dir:
        opus = AudioOpusDonorSourceSpec(src.name, src.opus_donor_dir, src.opus_media_names)
        derivatives.append((2, _opus_rows(opus, cfg.base_dir)))
    for slot, rows in derivatives:
        for i, row in enumerate(rows):
            rec = OctetRecord(f"{src.name}:{slot}:{i:04d}", src.name, *row)
            split = parents.get(rec.parent_id) or _parent_split(rec.parent_id, cfg.holdout_mod)
            partitions[split][slot].append(rec)
    return partitions


def _media_inputs(cfg, src, split, state):
    key = ("media", src.name)
    if key not in state:
        with state.get("lock", nullcontext()):
            if key not in state:
                state[key] = _media_partitions(cfg, src)
    videos, stills, tiles = state[key][split]
    available = src.modalities if videos else tuple(
        m for m in src.modalities if (m == "image" and stills) or (m == "audio" and tiles)
    )
    return videos, stills, tiles, available


def _ffmpeg(cfg, path, seek, args, *, packet=None):
    command = [cfg.binaries.ffmpeg, "-nostdin", "-loglevel", "error", "-threads", "1"]
    if seek:
        command.extend(["-ss", f"{seek:.3f}"])
    return subprocess.run([*command, "-i", path, *args, "pipe:1"], input=packet,
                          capture_output=True, check=True, timeout=20).stdout


def _rgb(cfg, path, seek, count, height, width, *, curriculum=False, packet=None):
    scale = f"scale={width}:{height}" + (":flags=bilinear" if curriculum else "")
    raw = _ffmpeg(cfg, path, seek, ["-an", "-sn", "-vframes", str(count),
                   *(["-fps_mode", "passthrough"] if curriculum else []),
                   "-vf", scale, "-f", "rawvideo", "-pix_fmt", "rgb24"], packet=packet)
    size = count * height * width * 3
    if len(raw) >= size:
        return np.frombuffer(raw, np.uint8, size).reshape(count, height, width, 3)


def _pcm(cfg, path, seek, count, *, stereo=False, packet=None, counter=0):
    sr = cfg.media_audio_sr
    duration = max(0.5, count / sr + 0.2) if stereo else count / sr + 0.08
    args = ["-vn", "-sn", "-ac", "2" if stereo else "1", "-ar", str(sr), "-f", "f32le" if stereo else "s16le"]
    if packet is None:
        args.extend(["-t", f"{duration:.4f}"])
    pcm = np.frombuffer(_ffmpeg(cfg, path, seek, args, packet=packet), "<f4" if stereo else "<i2")
    size = count * (2 if stereo else 1)
    if len(pcm) >= size:
        offset = choose(counter, len(pcm) - size + 1) if packet else 0
        return pcm[offset:offset + size]


def extract_media_clip(cfg, src, *, n_frames=8, height=54, width=96, aud_frames=8,
                       aud_samples=512, seek_s=30.0, video_index=0) -> tuple[np.ndarray | None, np.ndarray | None]:
    videos = _videos(src)
    if not 0 <= video_index < len(videos):
        return None, None
    path = videos[video_index]
    motion = audio = None
    try:
        rgb = _rgb(cfg, path, seek_s, n_frames, height, width)
        if rgb is not None:
            motion = rgb.astype(np.float64) / 255.0
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        pcm = _pcm(cfg, path, seek_s, aud_frames * aud_samples, stereo=True)
        if pcm is not None:
            audio = pcm.astype(np.float64).reshape(aud_frames, aud_samples, 2)
    except (OSError, subprocess.SubprocessError):
        pass
    return motion, audio


def _sample_media(cfg, src, split, counter, is_chat, modality, state):
    videos, stills, tiles, available = _media_inputs(cfg, src, split, state)
    modality = modality or available[choose(counter, len(available))]
    size = cfg.media_image_size
    for attempt in range(32):
        draw = splitmix64(counter + 1 + attempt)
        progressive = False
        match modality:
            case "image" | "motion":
                motion = modality == "motion"
                if not motion and stills and (not videos or choose(draw, 100) < 35):
                    still = stills[choose(draw + 1, len(stills))]
                    parent = still.parent_id
                    frames = _rgb(cfg, "pipe:0", 0, 1, size, size, curriculum=True, packet=still.read_bytes())
                elif videos:
                    path, seek = _video_seek(cfg, state, videos, draw)
                    parent = Path(path).name
                    frames = _rgb(cfg, path, seek, 2 if motion else 1, size, size, curriculum=True)
                else:
                    break
                if frames is None:
                    continue
                if motion:
                    target = frames[1].astype(np.int64) - frames[0]
                    tag, shift, deadzone = FOURCC_MOT2, cfg.media_motion_quant_shift, cfg.media_motion_deadzone
                else:
                    target = frames[0]
                    tag, shift, deadzone = FOURCC_IMG2, cfg.media_image_quant_shift, 0
                    progressive = not is_chat and choose(draw + 3, 1 << 53) < cfg.image_bitplane_prob * (1 << 53)
                stages = haar2d_int_lifting_stages(target, cfg.media_image_haar_levels, shift, deadzone)
                meta = _IMG_META_STRUCT.pack(size, size, 3, len(stages) - 1, shift, 2 if motion else int(progressive))
                raw_bytes = frames[-1].nbytes
            case "audio":
                if tiles and (not videos or choose(draw, 100) < 45):
                    tile = tiles[choose(draw + 1, len(tiles))]
                    parent = tile.parent_id
                    pcm = _pcm(cfg, "pipe:0", 0, cfg.media_audio_samples, packet=tile.read_bytes(), counter=draw + 2)
                elif videos:
                    path, seek = _video_seek(cfg, state, videos, draw)
                    parent = Path(path).name
                    pcm = _pcm(cfg, path, seek, cfg.media_audio_samples)
                else:
                    break
                if pcm is None:
                    continue
                tag, shift = FOURCC_AUD1, cfg.media_audio_quant_shift
                stages = haar1d_int_lifting_stages(pcm, cfg.media_audio_haar_levels, shift, cfg.media_audio_deadzone)
                meta = _AUD_META_STRUCT.pack(cfg.media_audio_sr, len(pcm), 1, len(stages) - 1, shift)
                raw_bytes = pcm.nbytes
            case _: raise ValueError(f"Unknown modality {modality}")
        if cfg.require_nonempty_media and not any(stage.any() for stage in stages):
            continue
        if progressive:
            wire, cut = ccctok.tokenize_stages(tag, meta, stages, progressive_bitplanes=True), 0
        else:
            wire, cut = _encode_stages_with_beam_cut(tag, meta, stages, is_chat=is_chat,
                                                     coarse_stage_fraction=cfg.coarse_stage_fraction)
        return SampledDocument(parent, src.src_id, src.name, modality, wire, raw_bytes, is_chat, cut)
    raise RuntimeError(f"No {modality} observation for {src.name} {split}")


def _sample_story(cfg, src, split, counter, state):
    with state.get("lock", nullcontext()):
        client, artifact = _stories(src, cfg.base_dir, state)
    # Choose the family before its row, preserving the source's uniform-family law.
    family_id = choose(counter, len(artifact.families))
    family = artifact.families[family_id]
    first = sum(len(f.spans) for f in artifact.families[:family_id])
    for attempt in range(512):
        i = choose(counter + 1 + attempt, len(family.spans))
        rec = OctetRecord(f"{src.name}:{first + i:04d}", src.name, *_story(client, family, i))
        if split is None or _parent_split(rec.parent_id, cfg.holdout_mod) == split:
            return rec
    raise ValueError(f"No {split} story found for {src.name}")


def _task_member(cfg, src, counter):
    from ..task_basis_microbatch_sampling import uniform_task_basis_microbatch_selections
    names = tuple(src.population["members"])
    # A random-access draw chooses one visit in each declared progression.
    visits = {name: choose(counter + 1, values["source_identity_period"] or 1 << 63)
              for name, values in src.population["members"].items()}
    selection, = uniform_task_basis_microbatch_selections(src.population, names, visits, counter, 1)
    member = next(s for s in cfg.sources if s.name == selection.member_name)
    return member, selection.source_identity


def field_source(cfg, src, state):
    key = ("field_tapes", src.name)
    if key not in state:
        with state.get("lock", nullcontext()):
            if key not in state:
                roster = catalog = ""
                if src.kind == "gif_fields":
                    roster = src.index_tsv or Path(src.archive_dir) / "index/originals/sources.tsv"
                elif src.kind == "action_tapes":
                    catalog = src.index_tsv or Path(src.archive_dir) / "actions.tsv"
                state[key] = clodtok.field_tapes(
                    src.archive_dir, holdout_mod=cfg.holdout_mod, catalog=catalog, observation=src.observation,
                    dictionary=src.subject or "clodtok-768.ccv", originals=roster,
                )
    return state[key]


def field_draw(cfg, src, split, counter, is_chat, modality, state, *, actions=False, window=False):
    library = field_source(cfg, src, state)
    group = modality or (src.modalities[0] if len(src.modalities) == 1 else "")
    domain = split == "holdout", group
    index = choose(counter, library.count(*domain))
    fraction = cfg.coarse_stage_fraction if is_chat else -1
    if window:
        return library.window(*domain, index, fraction)
    return library.read(*domain, index, fraction, actions)


def has_split(cfg, src, split, state, modality=None):
    """A small finite collection can have no parents on one side of the split."""
    match src:
        case IndexedCorpusSource(kind="field_tapes" | "gif_fields" | "action_tapes"):
            group = modality or (src.modalities[0] if len(src.modalities) == 1 else "")
            return bool(field_source(cfg, src, state).count(split == "holdout", group))
        case IndexedCorpusSource(kind="media"):
            available = _media_inputs(cfg, src, split, state)[3]
            return bool(available) if modality is None else modality in available
        case IndexedCorpusSource() | TinyStoriesSourceSpec() | TaskBasisSourceSpec():
            return True
        case _:
            return bool(_split_records(cfg, src, split, state))


def _split_records(cfg, src, split, state):
    key = ("split", src.name)
    if key not in state:
        with state.get("lock", nullcontext()):
            if key not in state:
                rows = {"train": [], "holdout": []}
                for rec in source_records(cfg.sources, cfg.base_dir, src.name, state):
                    rows[_parent_split(rec.parent_id, cfg.holdout_mod)].append(rec)
                state[key] = {s: tuple(records) for s, records in rows.items()}
    return state[key][split]


def source_record(cfg, src, counter, state, split=None) -> OctetRecord:
    match src:
        case TinyStoriesSourceSpec():
            return _sample_story(cfg, src, split, counter, state)
        case TaskBasisSourceSpec():
            member, identity = _task_member(cfg, src, counter)
            return source_record(cfg, member, identity, state, split)
        case _ if split is None:
            with state.get("lock", nullcontext()):
                records = source_records(cfg.sources, cfg.base_dir, src.name, state)
        case _:
            records = _split_records(cfg, src, split, state)
    if not records:
        raise ValueError(f"No finite records for {src.name} with split={split}")
    return records[choose(counter, len(records))]


def sample_source_document(cfg, src, split, counter, is_chat, modality, state_cache) -> SampledDocument:
    match src:
        case IndexedCorpusSource(kind="field_tapes" | "gif_fields" | "action_tapes"):
            path, field, size, cut, wire, _ = field_draw(cfg, src, split, counter, is_chat, modality, state_cache)
            return SampledDocument(path, src.src_id, src.name, field, wire, size, is_chat, cut)
        case IndexedCorpusSource(kind="media"):
            return _sample_media(cfg, src, split, counter, is_chat, modality, state_cache)
        case IndexedCorpusSource():
            for attempt in range(32):
                draw = splitmix64(counter + attempt)
                match src.kind:
                    case "sectioned_articles": doc = _sample_sectioned_articles(cfg, src, split, draw, is_chat)
                    case "archived_guides": doc = _sample_archived_guides(cfg, src, split, draw, is_chat)
                    case "deletion_debates": doc = _sample_deletion_debates(cfg, src, split, draw, is_chat)
                    case "threaded_posts": doc = _sample_threaded_posts(cfg, src, split, draw, is_chat)
                    case _: raise ValueError(f"Unknown indexed source {src.kind}")
                if cfg.min_doc_bytes <= doc.raw_bytes <= cfg.max_doc_bytes:
                    return doc
            raise RuntimeError(f"No document within configured byte limits for {src.name} {split}")
        case TaskBasisSourceSpec():
            member, identity = _task_member(cfg, src, counter)
            return sample_source_document(cfg, member, split, identity, is_chat, modality, state_cache)
        case _:
            rec = source_record(cfg, src, counter, state_cache, split)
    raw = rec.read_bytes()
    if is_chat:
        cut = max(1, len(raw) // 3)
        return _chat_bytes(src, rec.parent_id, raw[:cut], raw[cut:])
    return SampledDocument(rec.parent_id, src.src_id, src.name, modality or src.modalities[0],
                           ccctok.tokenize(raw), len(raw), False, 0)
