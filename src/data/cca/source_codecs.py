"""Source declarations and byte codecs for the live CCA corpus (pure torch)."""
from __future__ import annotations

from array import array
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext
import csv
import fnmatch
import glob
import gzip
from heapq import nsmallest
import io
from itertools import islice
import lzma
import math
import mimetypes
import os
from pathlib import Path
import re
import resource
import sqlite3
import struct
import subprocess
import tempfile
import time
import tomllib
from typing import NamedTuple
import zlib

import torch

from src.artifact_publication import bytes_sha256, canonical_json_dumps
from src.literal_json import literal_json_loads

from ..header import ccctok, clodtok
from ..ccctok import encode_cc01_field, synthesize_ola_chirplet_stream, window_ola_analysis
from ..source_sampling import SPLITMIX64_GAMMA, mix_uint64_scalar

REPO_ROOT = Path(__file__).resolve().parents[3]
_MASK = (1 << 64) - 1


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


SourceSpec = IndexedCorpusSource | FolderSource | ParquetSource | MemoryDBSource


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
        weights = {s.name: arms[s.arm] * s.weight / totals[s.arm]
                   for s in self.sources if s.weight > 0 and arms[s.arm] > 0}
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


def splitmix64(counter: int) -> int:
    return mix_uint64_scalar(counter)


def choose(counter: int, extent: int) -> int:
    if not 0 < extent <= 1 << 64:
        raise ValueError("Expected a nonempty uint64 range")
    threshold = (1 << 64) % extent
    while True:
        product = splitmix64(counter) * extent
        if (product & _MASK) >= threshold:
            return product >> 64
        counter += SPLITMIX64_GAMMA


def _parent_split(name: str, modulus: int) -> str:
    key = int.from_bytes(bytes.fromhex(bytes_sha256(name.encode())[:16]), "little")
    return "holdout" if splitmix64(key) % modulus == 0 else "train"


def _spec(values: dict) -> SourceSpec:
    fields = values.copy()
    for key in ("modalities", "select", "paths", "ingest_sources", "video_globs", "opus_media_names"):
        if key in fields and isinstance(fields[key], (str, list)):
            fields[key] = (fields[key],) if isinstance(fields[key], str) else tuple(fields[key])
    match fields["kind"]:
        case "folder": return FolderSource(**fields)
        case "parquet": return ParquetSource(**fields)
        case "memory_db": return MemoryDBSource(**fields)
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
    data = tomllib.loads(raw.decode())
    base = Path(base_dir or (path.parent if path else Path.cwd())).expanduser().resolve()
    sources = bind_sources(tuple(map(_spec, data.get("sources", ()))), base)
    digest_input = raw + str(base).encode() if (is_text or base_dir is not None) else raw
    return CorpusConfig(data.get("title", path.stem if path else "toml"), sources, base,
                        clodtok.VocabTrainConfig(**data.get("vocab", {}))._asdict(),
                        bytes_sha256(digest_input), BinaryPaths(**data.get("binaries", {})),
                        **data.get("curriculum", {}), **data.get("chat_curriculum", {}))


def extend_config(cfg, extra_sources):
    if not extra_sources:
        return cfg
    extras = tuple(_spec(dict(s)) if isinstance(s, Mapping) else s for s in extra_sources)
    sources = bind_sources(cfg.sources + extras, cfg.base_dir)
    serializable_sources = tuple(
        tuple(str(v) if isinstance(v, Path) else v for v in s) for s in sources
    )
    digest = bytes_sha256(
        bytes.fromhex(cfg.input_sha256)
        + canonical_json_dumps((str(cfg.base_dir), serializable_sources)).encode()
    )
    return cfg._replace(sources=sources, input_sha256=digest)


# Minimal PAR1 reader/writer for PLAIN BYTE_ARRAY columns (uncompressed or GZIP).
def _compact(stream, tag=12):
    match tag:
        case 1 | 2: return tag == 1
        case 3: return stream.read(1)[0]
        case 4 | 5 | 6:
            return ccctok.zigzag_decode(ccctok.read_varint(stream))
        case 7: return struct.unpack("<d", stream.read(8))[0]
        case 8: return stream.read(ccctok.read_varint(stream))
        case 9 | 10:
            n, elem = divmod(stream.read(1)[0], 16)
            return [_compact(stream, elem) for _ in range(ccctok.read_varint(stream) if n == 15 else n)]
        case 11:
            n = ccctok.read_varint(stream)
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


def _field_bytes(*fields) -> bytes:
    out, last = bytearray(), 0
    for number, kind, value in fields:
        out.append(((number - last) << 4) | kind)
        last = number
        match kind:
            case 5 | 6: out.extend(ccctok.encode_varint(value << 1))
            case 8: out.extend(ccctok.encode_varint(len(value)) + value)
            case 9:
                elem, items = value
                out.append((min(15, len(items)) << 4) | elem)
                if len(items) >= 15:
                    out.extend(ccctok.encode_varint(len(items)))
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
        data.extend(header + payload)
        total += size
        meta = _field_bytes((1, 5, 6), (2, 9, (5, [b"\0"])), (3, 9, (8, [ccctok.encode_varint(len(key)) + key])),
                            (4, 5, 2 if compress else 0), (5, 6, count), (6, 6, size),
                            (7, 6, len(data) - offset), (9, 6, offset))
        chunks.append(_field_bytes((2, 6, offset), (3, 12, meta)))
    footer = _field_bytes((1, 5, 1), (2, 9, (12, schema)), (3, 6, count),
                          (4, 9, (12, [_field_bytes((1, 9, (12, chunks)), (2, 6, total), (3, 6, count))])),
                          (6, 8, b"cca1"))
    return bytes(data + footer + struct.pack("<I", len(footer)) + b"PAR1")


class FileSlice(NamedTuple):
    path: Path
    offset: int = 0
    gzip_offset: int | None = None
    deflate_bytes: int = 0


class OctetRecord(NamedTuple):
    item_id: str
    source: str
    name: str
    uri: str
    mime: str
    byte_length: int
    backing: FileSlice | bytes
    parent_id: str = ""

    def read_bytes(self) -> bytes:
        match self.backing:
            case bytes() as raw:
                return raw
            case FileSlice(path, offset, compressed, deflate_bytes):
                with path.open("rb") as stream:
                    stream.seek(offset)
                    if deflate_bytes:
                        return zlib.decompress(stream.read(deflate_bytes), -15)[:self.byte_length]
                    if compressed is None:
                        return stream.read(self.byte_length)
                    with gzip.GzipFile(fileobj=stream) as page:
                        page.seek(compressed)
                        return page.read(self.byte_length)


def _parquet_rows(path: Path, columns, lazy=None):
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
                col = values[key] = []
                stream.seek(meta[9])
                while len(col) < group[3]:
                    header = _compact(stream)
                    if header[1] != 0 or header[5][2] != 0:
                        raise ValueError("Expected a PLAIN data page")
                    start = stream.tell()
                    page = gzip.GzipFile(fileobj=stream) if meta[4] else stream
                    try:
                        for _ in range(header[5][1]):
                            length, = struct.unpack("<I", page.read(4))
                            if key == lazy:
                                col.append((FileSlice(path, start, page.tell()) if meta[4] else FileSlice(path, page.tell()), length))
                                page.seek(length, os.SEEK_CUR)
                            else:
                                col.append(page.read(length))
                    finally:
                        if page is not stream:
                            page.close()
                    stream.seek(start + header[3])
            for i in range(group[3]):
                yield {k: col[i] for k, col in values.items()}


def _mime(name: str, ov: str = "") -> str:
    return ov or mimetypes.guess_type(name)[0] or {
        ".md": "text/markdown", ".f32": "audio/x-raw-f32le", ".mpg": "video/mpeg",
        ".mp4": "video/mp4", ".mp3": "audio/mpeg", ".bc": "application/x-llvm-bc",
    }.get(Path(name).suffix.lower(), "application/octet-stream")


def _raster_manifest_rows(manifest: str, base: Path):
    path = _path(base, manifest)
    data = literal_json_loads(path.read_bytes())
    for m in data["members"]:
        match data["format"]:
            case "attn_demo_immutable_raster_source_manifest_v1":
                file = path.parent / m["path"]
                name, uri, enc, backing = file.name, str(file), m["encoding"], FileSlice(file)
            case "attn_demo_immutable_raster_catalog_v3":
                enc = data["encodings"][m["encoding_ordinal"]]
                name, uri = f'{m["ordinal"]}.{enc["image_format"].lower()}', f'{path}#{m["ordinal"]}'
                backing = FileSlice(path.parent / data["payload_blob"]["name"], m["byte_offset"])
            case other:
                raise ValueError(f"Unsupported raster manifest {other}")
        yield name, uri, f'image/{enc["image_format"].lower()}', m["byte_length"], backing, m["provenance"].get("media_name", m["sha256"])


def _opus_manifest_rows(manifest: str, media_names: tuple[str, ...], base: Path):
    path = _path(base, manifest)
    if path.is_dir():
        path /= "opus_donor_manifest.json"
    data = literal_json_loads(path.read_bytes())
    backing = FileSlice(path.parent / data["packet_blob"]["name"])
    identity = data["source_dataset"]["identity"]
    for t in data["tiles"]:
        idx, oid = t["source_media_index"], t["tile_identity"]
        parent = media_names[idx] if media_names else f"{identity}/{idx}"
        yield f"{oid}.opus", f"opus://{identity}/{oid}", "audio/ogg", t["container_byte_length"], backing._replace(offset=t["container_byte_offset"]), parent


def iter_zip_stream_slices(zip_path: Path):
    fd = os.open(zip_path, os.O_RDONLY)
    try:
        sz, win = os.fstat(fd).st_size, 4_194_304
        if sz < 30:
            return

        def find_sig(sig: bytes, q: int) -> int:
            while q < sz:
                k = os.pread(fd, min(win + 32, sz - q), q).find(sig)
                if k >= 0:
                    return q + k
                q += win
            return -1

        pos = 0
        while pos + 30 <= sz:
            hdr = os.pread(fd, min(4096, sz - pos), pos)
            if hdr[:4] != b"PK\x03\x04":
                nxt = find_sig(b"PK\x03\x04", pos + 1)
                if nxt < 0:
                    break
                pos = nxt; continue
            _, flg, comp, _, _, _, csz, usz, nlen, elen = struct.unpack_from("<HHHHHIIIHH", hdr, 4)
            if 30 + nlen > len(hdr):
                hdr = os.pread(fd, min(30 + nlen, sz - pos), pos)
            nm = hdr[30:30 + nlen].decode("utf-8", errors="replace")
            d0, trunc = pos + 30 + nlen + elen, False
            if flg & 8:
                q = d0
                while True:
                    dd = find_sig(b"PK\x07\x08", q)
                    if dd < 0 or dd + 16 > sz:
                        csz = usz = max(0, sz - d0); pos, trunc = sz, True; break
                    tail = os.pread(fd, min(26, sz - dd), dd)
                    _, cs32, us32 = struct.unpack_from("<III", tail, 4)
                    if cs32 == dd - d0 and (len(tail) == 16 or tail[16:18] == b"PK"):
                        csz, usz, pos = cs32, us32, dd + 16; break
                    if len(tail) >= 24:
                        _, cs64, us64 = struct.unpack_from("<IQQ", tail, 4)
                        if cs64 == dd - d0 and (len(tail) == 24 or tail[24:26] == b"PK"):
                            csz, usz, pos = cs64, us64, dd + 24; break
                    q = dd + 1
            else:
                pos = d0 + csz
            if not nm.endswith("/") and (comp == 0 or (comp == 8 and not trunc)) and d0 + csz <= sz:
                yield nm, usz if comp == 8 else csz, FileSlice(zip_path, d0, None, csz if comp == 8 else 0)
    finally:
        os.close(fd)


def _folder_rows(src: FolderSource, base: Path):
    root = _path(base, src.root)
    patterns = tuple(p.lower() for p in src.select)
    if root.is_file() and root.suffix.lower() == ".zip":
        matched = ((Path(nm).name, f"zip://{root}#{nm}", _mime(nm, src.mime), usz, sl, nm)
                   for nm, usz, sl in iter_zip_stream_slices(root)
                   if any(fnmatch.fnmatchcase(Path(nm).name.lower(), p) or fnmatch.fnmatchcase(nm.lower(), p) for p in patterns))
        yield from (islice(matched, src.limit) if src.limit else matched)
        return
    files = root.rglob("*") if src.recursive else root.glob("*")
    selected = (f for f in files if f.is_file() and any(
        fnmatch.fnmatchcase(f.name.lower(), p) or fnmatch.fnmatchcase(f.relative_to(root).as_posix().lower(), p)
        for p in patterns))
    for file in nsmallest(src.limit, selected) if src.limit else sorted(selected):
        yield file.name, str(file), _mime(file.name, src.mime), file.stat().st_size, FileSlice(file), file.name


def _sql_rows(src: MemoryDBSource, inputs):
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
            yield name, f"memory_db://{src.name}/{i}", _mime(name, fields.get(src.mime_column)), len(raw), raw, parents.get(name, name)


def _source_rows(src, specs, base, state):
    match src:
        case FolderSource(): yield from _folder_rows(src, base)
        case ParquetSource():
            cols = (src.name_column, src.mime_column, src.octet_column)
            for path in (_path(base, p) for p in src.paths):
                if path.exists():
                    for i, row in enumerate(_parquet_rows(path, cols, src.octet_column)):
                        name = row.get(src.name_column, f"r{i}".encode()).decode(errors="replace")
                        mime = row.get(src.mime_column, b"").decode(errors="replace")
                        span, length = row[src.octet_column]
                        yield name, f"parquet://{path}#{i}", _mime(name, mime), length, span, name
        case MemoryDBSource():
            inputs = (rec for name in src.ingest_sources for rec in source_records(specs, base, name, state))
            yield from _sql_rows(src, inputs)
        case IndexedCorpusSource(): return


def source_records(specs, base, name, state):
    key = ("records", name)
    if key not in state:
        src = next(s for s in specs if s.name == name)
        rows = _source_rows(src, specs, base, state)
        state[key] = tuple(OctetRecord(f"{name}:{i:04d}", name, *row)
                           for i, row in enumerate(islice(rows, getattr(src, "limit", 0) or None)))
    return state[key]


def collect_source_records(specs, base_dir, *, state_cache=None) -> tuple[OctetRecord, ...]:
    state = {} if state_cache is None else state_cache
    return tuple(rec for src in specs for rec in source_records(specs, base_dir, src.name, state))


_TAG_DELIMS = (b"</", b" />", b"/>", b'="', b'">')
_READING_TAG_RE = re.compile(rb"<(?:br /|/?span(?: [^<>]*)?|/?a(?: [^<>]*)?|img [^<>]*)>")


def strip_homestuck_reading_view(raw: bytes) -> bytes:
    u = _READING_TAG_RE.sub(b"", raw.replace(b"<br />", b"\n"))
    for ent, lit in ((b"&lt;", b"<"), (b"&gt;", b">"), (b"&quot;", b'"'), (b"&amp;", b"&")):
        u = u.replace(ent, lit)
    return u


def _scan_markup_tag(x: bytes | bytearray, i: int, mode: str) -> tuple[int, int, int, bool, bool]:
    n = len(x)
    if i >= n or x[i] != 60:
        return 0, 0, 0, False, False
    a = i; i += 1; end = i < n and x[i] == 47; i += int(end); nm0 = i
    if i == n or not ((65 <= x[i] <= 90) or (97 <= x[i] <= 122)):
        return 0, 0, 0, False, False
    while i < n and ((65 <= x[i] <= 90) or (97 <= x[i] <= 122) or (48 <= x[i] <= 57) or x[i] in (58, 95, 45, 46)):
        i += 1
    nm_l = i - nm0
    if i == n or (x[i] != 62 and (end or (x[i] not in (32, 10, 9, 13) and x[i] != 47))):
        return 0, 0, 0, False, False
    q = 0
    while i < n:
        c = x[i]
        if c == 60 or c >= 0xFA:
            break
        if q:
            if c == q:
                q = 0
        elif c in (39, 34):
            q = c
        elif c == 62:
            emp = x[i - 1] == 47; st = i + 1; sz = st - a
            if mode == "label" and not end and not emp and st < n and ((65 <= x[st] <= 90) or (97 <= x[st] <= 122)):
                j = st + 1
                while j < n and j - st < 32 and ((65 <= x[j] <= 90) or (97 <= x[j] <= 122) or (48 <= x[j] <= 57) or x[j] in (95, 32)):
                    j += 1
                if j < n and x[j] == 58:
                    sz += j + 1 - st
            return a, sz, nm_l, end, emp
        i += 1
    return 0, 0, 0, False, False


def encode_homestuck_markup(src: bytes, mode: str) -> bytes:
    if mode == "literal":
        return src
    if mode == "reading":
        return strip_homestuck_reading_view(src)
    out, cache, active, i, n = bytearray(), [(0, 0)] * 4, [], 0, len(src)
    is_rec = mode in ("recent", "nested", "delta", "label"); is_dlt = mode in ("delta", "label")
    while i < n:
        c = src[i]
        if mode == "delimiters" and c in (60, 32, 47, 61, 34):
            hit = next((r for r, p in enumerate(_TAG_DELIMS) if src.startswith(p, i)), -1)
            if hit >= 0:
                out.append(0xFA + hit); i += len(_TAG_DELIMS[hit]); continue
        elif is_rec and c == 60:
            t_st, t_sz, t_nm, t_end, t_emp = _scan_markup_tag(src, i, mode)
            if t_sz:
                if t_end:
                    if active and src[t_st + 2:t_st + 2 + t_nm] == src[active[-1][0] + 1:active[-1][0] + 1 + active[-1][2]]:
                        out.append(0xFE); active.pop()
                    else:
                        out.extend(src[t_st:t_st + t_sz])
                else:
                    nxt = src[t_st:t_st + t_sz]; r, b_sl, b_l, b_r, b_m = 0, 0, 0, 0, 0
                    while r < 4 and cache[r][1]:
                        old = src[cache[r][0]:cache[r][0] + cache[r][1]]
                        if old == nxt:
                            break
                        if is_dlt:
                            la = lb = 0; kl = min(len(old), len(nxt))
                            while la < kl and old[la] == nxt[la]:
                                la += 1
                            while la + lb < kl and old[len(old) - 1 - lb] == nxt[len(nxt) - 1 - lb]:
                                lb += 1
                            dm = len(nxt) - la - lb
                            if max(la, lb, dm) <= 121 and la + lb > max(5, b_l + b_r):
                                b_sl, b_l, b_r, b_m = r, la, lb, dm
                        r += 1
                    if r < 4 and cache[r][1]:
                        out.append(0xFA + r)
                    elif b_l + b_r:
                        out.extend((0xFF, 1 + b_sl, 128 + b_l, 128 + b_r, 128 + b_m)); out.extend(nxt[b_l:b_l + b_m])
                    else:
                        out.extend(nxt)
                    pr = min(3, r)
                    for k in range(pr, 0, -1):
                        cache[k] = cache[k - 1]
                    cache[0] = (t_st, t_sz)
                    if not t_emp:
                        if mode == "recent":
                            active.clear()
                        active.append((t_st, t_sz, t_nm))
                i += t_sz; continue
        if c >= 0xFA:
            out.append(0xFF)
        out.append(c); i += 1
    return bytes(out)


def decode_homestuck_markup(src: bytes, mode: str) -> bytes:
    if mode in ("literal", "reading"):
        return src
    out, cache, active, i, n = bytearray(), [(0, 0, 0, False)] * 4, [], 0, len(src)
    is_dlt = mode in ("delta", "label")
    while i < n:
        c = src[i]; i += 1
        if c == 0xFF and i < n and src[i] >= 0xFA:
            out.append(src[i]); i += 1; continue
        if mode == "delimiters":
            out.extend(_TAG_DELIMS[c - 0xFA] if 0xFA <= c <= 0xFE else (c,)); continue
        pos, t_sz, t_nm, t_emp, rank = len(out), 0, 0, False, 3
        if c == 60:
            _, t_sz, t_nm, t_end, t_emp = _scan_markup_tag(src, i - 1, mode)
            if t_sz:
                out.extend(src[i - 1:i - 1 + t_sz]); i += t_sz - 1
                if t_end:
                    continue
        elif 0xFA <= c < 0xFE and cache[c - 0xFA][1]:
            rank = c - 0xFA; c_st, t_sz, t_nm, t_emp = cache[rank]
            out.extend(out[c_st:c_st + t_sz])
        elif c == 0xFE and active:
            a_st, _, a_nm = active.pop(); out.extend(b"</"); out.extend(out[a_st + 1:a_st + 1 + a_nm]); out.append(62); continue
        elif is_dlt and c == 0xFF and i + 4 <= n and 1 <= src[i] <= 4 and cache[src[i] - 1][1]:
            f_st, f_sz, _, _ = cache[src[i] - 1]; la, lb, dm = src[i + 1] - 128, src[i + 2] - 128, src[i + 3] - 128
            if 0 <= min(la, lb, dm) and max(la, lb, dm) <= 121 and la + lb <= f_sz and dm <= n - i - 4:
                out.extend(out[f_st:f_st + la]); out.extend(src[i + 4:i + 4 + dm]); out.extend(out[f_st + f_sz - lb:f_st + f_sz])
                _, s_sz, t_nm, s_end, t_emp = _scan_markup_tag(out, pos, mode)
                if s_sz == la + lb + dm and not s_end:
                    t_sz = s_sz; i += 4 + dm
                else:
                    del out[pos:]
        if t_sz:
            for k in range(rank, 0, -1):
                cache[k] = cache[k - 1]
            cache[0] = (pos, t_sz, t_nm, t_emp)
            if not t_emp:
                if mode == "recent":
                    active.clear()
                active.append((pos, t_sz, t_nm))
        else:
            out.append(c)
    return bytes(out)


_IMG_SRC_RE = re.compile(rb'<img [^<>]*?\bsrc="([^"]+)"')


def _norm_uhc_ref(uri: str) -> str:
    for pfx in ("http://www.mspaintadventures.com/", "http://mspaintadventures.com/", "assets://", "/"):
        if uri.startswith(pfx):
            uri = uri[len(pfx):]; break
    return uri.replace("/Sfiles/", "/")


def load_uhc_views_and_assets(pack_or_mspa: Path) -> tuple[dict[str, list[bytes]], list[str]]:
    mspa_path = pack_or_mspa if pack_or_mspa.is_file() else (pack_or_mspa / "archive/data/mspa.json")
    pack_root = mspa_path.parents[2] if mspa_path.parent.name == "data" else mspa_path.parent
    raw = mspa_path.read_bytes(); idx_m, depth, beg, k_s, pos, n = {}, 0, 0, "", 0, len(raw)
    while pos < n:
        ch = raw[pos]
        if ch == 34:
            s0 = pos; pos += 1
            while pos < n and raw[pos] != 34:
                pos += 2 if raw[pos] == 92 else 1
            if depth == 2:
                beg, k_s = s0, raw[s0 + 1:pos].decode("utf-8", errors="ignore")
        elif ch == 123:
            depth += 1
        elif ch == 125:
            if depth == 3:
                idx_m[k_s] = (beg, pos + 1)
            elif depth == 2:
                break
            depth -= 1
        pos += 1
    pages = [f"{p:06d}" for rng in ((1901, 4298), (4300, 4937), (4939, 4987), (4989, 9801), (9805, 10030)) for p in range(rng[0], rng[1] + 1)] + ["darkcage", "darkcage2", "pony", "pony2"]
    markup_f, later_f, record_f, ref_set = [], [], [], set()
    for pid in pages:
        sp = idx_m.get(pid)
        if not sp:
            continue
        pslice = raw[sp[0]:sp[1]]; record_f.append(pslice)
        rec = literal_json_loads(b"{" + pslice + b"}")[pid]
        for mp in rec.get("media", ()):
            if isinstance(mp, str):
                ref_set.add(_norm_uhc_ref(mp))
        sb = rec.get("scratchBanner")
        if isinstance(sb, str):
            ref_set.add(_norm_uhc_ref("storyfiles/hs2/scratch/" + sb))
        is_late = pid >= "008400"
        for slot in ("title", "content", "scratchTooltip"):
            val = rec.get(slot)
            if isinstance(val, str):
                vb = val.encode("utf-8"); markup_f.append(vb)
                if is_late:
                    later_f.append(vb)
                for m in _IMG_SRC_RE.finditer(vb):
                    ref_set.add(_norm_uhc_ref(m.group(1).decode("utf-8", errors="replace")))
    damara_f: list[bytes] = []
    d_idx = raw.find(b'"damara"', pos)
    if d_idx >= 0:
        lb = raw.find(b"[", d_idx)
        if lb >= 0:
            q, adep = lb, 0
            while q < n:
                c = raw[q]
                if c == 34:
                    q += 1
                    while q < n and raw[q] != 34:
                        q += 2 if raw[q] == 92 else 1
                elif c == 91:
                    adep += 1
                elif c == 93:
                    adep -= 1
                    if adep == 0:
                        damara_f = [s.encode("utf-8") for s in literal_json_loads(raw[lb:q + 1]) if isinstance(s, str)]
                        break
                q += 1
    del raw
    hs2 = pack_root / "storyfiles/hs2"
    if hs2.is_dir():
        for dirpath, dirnames, filenames in os.walk(hs2):
            dirnames[:] = [d for d in dirnames if not d.startswith(".")]
            for fn in filenames:
                if fn.startswith("."):
                    continue
                fp = Path(dirpath) / fn
                if not fp.is_symlink() and fp.is_file():
                    ref_set.add("storyfiles/hs2/" + fp.relative_to(hs2).as_posix())
    sorted_assets = sorted(ref_set)
    game_f: list[bytes] = []
    for rel in sorted_assets:
        base = rel.rsplit("/", 1)[-1]
        ext = base.rsplit(".", 1)[-1].lower() if "." in base else ""
        if ext in ("xml", "html", "js", "txt") or base in ("text", "text2"):
            fp = pack_root / rel
            if fp.is_file():
                rb = fp.read_bytes()
                try:
                    rb.decode("utf-8"); game_f.append(rb)
                except UnicodeDecodeError:
                    pass
    return {"markup": markup_f, "later": later_f, "record": record_f, "damara": damara_f, "game": game_f}, sorted_assets


def iter_mspa_page_fields(mspa_json_path: Path):
    views, _ = load_uhc_views_and_assets(mspa_json_path)
    for idx, vb in enumerate(views["markup"]):
        yield str(idx), "field", vb


def iter_uhc_pack_slices(pack_root: Path, *, referenced_only: bool = False):
    pack_root = pack_root.resolve()
    if referenced_only:
        _, assets = load_uhc_views_and_assets(pack_root)
        for rel in assets:
            fp = pack_root / rel
            if fp.is_file():
                yield rel, fp.stat().st_size, FileSlice(fp, 0, None, 0)
        return
    excl = (pack_root / "archive/data/plugins").as_posix()
    found: list[tuple[str, Path]] = []
    for dirpath, dirnames, filenames in os.walk(pack_root):
        dirnames[:] = [d for d in dirnames if not d.startswith(".") and (Path(dirpath) / d).as_posix() != excl]
        for fn in filenames:
            if not fn.startswith("."):
                fp = Path(dirpath) / fn
                if not fp.is_symlink() and fp.is_file():
                    found.append((fp.relative_to(pack_root).as_posix(), fp))
    found.sort(key=lambda x: x[0])
    for rel, fp in found:
        yield rel, fp.stat().st_size, FileSlice(fp, 0, None, 0)


class MuxReencodeConfig(NamedTuple):
    """Explicit parameterized demux, perceptual reference stream-reencoding, and remux policy."""
    audio_opus_bitrate_bps: int = 24000
    audio_sample_rate: int = 24000
    audio_channels: int = 1
    audio_window: int = 32
    audio_arrival_windows: int = 256
    audio_chirp_rate_idx: int = 1
    audio_quant_shift: int = 1
    audio_deadzone: int = 1
    motion_fps: int = 12
    motion_max_dim: int = 320
    motion_arrival_window: int = 16
    motion_chirp_rate_idx: int = 1
    motion_quant_shift: int = 1
    motion_deadzone: int = 2
    motion_chunk_frames: int = 64
    image_quant_shift: int = 0
    timeseries_window: int = 32
    timeseries_arrival_windows: int = 128
    timeseries_chirp_rate_idx: int = 1
    streaming_regime: str = "balanced"
    ffmpeg_bin: str = "ffmpeg"


DEFAULT_MUX_REENCODE_CONFIG = MuxReencodeConfig()
HIGHSTREAMING_MUX_CONFIG = MuxReencodeConfig(audio_arrival_windows=8, motion_arrival_window=4, timeseries_arrival_windows=8, streaming_regime="highstreaminguinely")
LOWSTREAMING_MUX_CONFIG = MuxReencodeConfig(audio_arrival_windows=1024, motion_arrival_window=32, timeseries_arrival_windows=512, streaming_regime="lowstreaminguinely")

_RASTER_EXTS = frozenset({"png", "jpg", "jpeg", "webp", "bmp", "ico", "dds", "tif", "tiff", "tga"})
_AUDIO_EXTS = frozenset({"wav", "mp3", "ogg", "oga", "m4a", "flac", "aac", "opus", "mpga", "wma", "aif", "aiff"})
_VIDEO_EXTS = frozenset({"mp4", "webm", "flv", "mov", "wmv", "avi", "mkv", "mpg", "mpeg", "m4v", "ogv"})
_TEXT_EXTS = frozenset({"html", "htm", "txt", "md", "js", "css", "json", "xml", "lua", "py", "yaml", "yml", "ini", "sh", "gexf", "svg", "rtf", "aspx", "config", "log", "info", "gitignore"})


def _classify_stream_kind(head: bytes, ext: str, base: str = "") -> str:
    n = len(head)
    if n >= 6 and head[:6] in (b"GIF87a", b"GIF89a"):
        return "gif"
    if n >= 12 and head[:3] in (b"FWS", b"CWS", b"ZWS") and 1 <= head[3] <= 50:
        return "swf"
    if n >= 8 and head[:8] == b"\x89PNG\r\n\x1a\n":
        return "video" if b"acTL" in head[:256] else "raster"
    if n >= 3 and head[:3] == b"\xff\xd8\xff":
        return "raster"
    if n >= 12 and head[:4] == b"RIFF":
        tag4 = head[8:12]
        if tag4 == b"WEBP":
            return "video" if b"ANIM" in head[:128] else "raster"
        if tag4 == b"WAVE":
            return "audio"
        if tag4 == b"AVI ":
            return "video"
    if n >= 4 and (head[:4] == b"DDS " or head[:4] == b"\x00\x00\x01\x00" or (head[:2] == b"BM" and ext == "bmp")):
        return "raster"
    if n >= 4 and (head[:4] in (b"fLaC", b"OggS") or head[:3] == b"ID3" or (n >= 2 and head[0] == 0xFF and (head[1] & 0xE0) == 0xE0 and ext in _AUDIO_EXTS)):
        if head[:4] == b"OggS" and (b"theora" in head[:256] or ext == "ogv"):
            return "video"
        return "audio"
    if n >= 12 and head[4:8] == b"ftyp":
        return "audio" if head[8:12] in (b"M4A ", b"M4B ") or ext == "m4a" else "video"
    if n >= 4 and (head[:4] == b"\x1a\x45\xdf\xa3" or head[:4] == b"FLV\x01" or head[:4] == b"\x30\x26\xb2\x75"):
        return "video"
    if ext == "swf":
        return "swf"
    if ext in _AUDIO_EXTS:
        return "audio"
    if ext in _VIDEO_EXTS:
        return "video"
    if ext in _RASTER_EXTS:
        return "raster"
    if ext in ("csv", "tsv"):
        return "table"
    if ext in _TEXT_EXTS or base in ("text", "text2") or head.lstrip()[:14].upper() == b"<!DOCTYPE HTML":
        return "text"
    return "binary"


def _cca3_compound(tag4: bytes, meta_tail: bytes, child_wires: list[bytes]) -> bytes:
    out, rm = bytearray(ccctok.CCA3_MAGIC), tag4 + meta_tail
    out.append(ccctok.BIT_SPEC | ccctok.BIT_META); out.append(ccctok.SPEC_S8)
    out.extend(ccctok.encode_varint(len(rm))); out.extend(rm)
    for cw in child_wires:
        if len(cw) >= 5 and cw[:4] == ccctok.CCA3_MAGIC:
            out.extend(cw[4:] if (cw[4] & ccctok.BIT_LEAF) else cw[4:-1])
    out.extend(b"\x00\x00")
    return bytes(out)


def opus_reference_transcode_pcm(
    raw_or_path: bytes | Path, ext: str = "", cfg: MuxReencodeConfig = DEFAULT_MUX_REENCODE_CONFIG,
    *, max_duration_s: float = 0.0, seek_s: float = 0.0,
) -> tuple[torch.Tensor, int] | None:
    """Transcode audio through perceptual libopus (>95% compression reference) and decode to reference int16 PCM."""
    sr, nch, br = max(8000, int(cfg.audio_sample_rate)), max(1, min(2, int(cfg.audio_channels))), max(6000, int(cfg.audio_opus_bitrate_bps))
    in_arg = str(raw_or_path) if isinstance(raw_or_path, Path) else "pipe:0"
    payload = None if isinstance(raw_or_path, Path) else bytes(raw_or_path)
    if payload is not None and not payload:
        return None
    pre = [cfg.ffmpeg_bin, "-nostdin", "-loglevel", "error", "-threads", "1"]
    if seek_s > 0.0:
        pre.extend(["-ss", f"{seek_s:.3f}"])
    dur_args = ["-t", f"{max_duration_s:.3f}"] if max_duration_s > 0.0 else []
    fmt_in = ["-f", ext] if (payload is not None and ext in ("mp3", "wav", "ogg", "flac", "aac")) else []
    enc = subprocess.run(
        [*pre, *fmt_in, "-i", in_arg, *dur_args, "-vn", "-sn", "-ac", str(nch), "-ar", str(sr),
         "-c:a", "libopus", "-b:a", str(br), "-vbr", "on", "-compression_level", "5",
         "-frame_duration", "20", "-application", "audio", "-f", "ogg", "pipe:1"],
        input=payload, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=120, check=False,
    )
    if enc.returncode != 0 or not enc.stdout:
        if fmt_in:
            enc = subprocess.run(
                [*pre, "-i", in_arg, *dur_args, "-vn", "-sn", "-ac", str(nch), "-ar", str(sr),
                 "-c:a", "libopus", "-b:a", str(br), "-vbr", "on", "-compression_level", "5",
                 "-frame_duration", "20", "-application", "audio", "-f", "ogg", "pipe:1"],
                input=payload, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=120, check=False,
            )
        if enc.returncode != 0 or not enc.stdout:
            return None
    opus_b = enc.stdout
    dec = subprocess.run(
        [cfg.ffmpeg_bin, "-nostdin", "-loglevel", "error", "-threads", "1", "-c:a", "libopus", "-f", "ogg",
         "-i", "pipe:0", "-vn", "-sn", "-ac", str(nch), "-ar", str(sr), "-f", "s16le", "pipe:1"],
        input=opus_b, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=120, check=False,
    )
    usable = (len(dec.stdout) // (2 * nch)) * (2 * nch)
    if dec.returncode != 0 or usable == 0:
        return None
    pcm = torch.frombuffer(bytearray(dec.stdout[:usable]), dtype=torch.int16).reshape(-1, nch)
    return pcm, len(opus_b)


def pcm_to_chirplet_field_specs(
    pcm: torch.Tensor, cfg: MuxReencodeConfig = DEFAULT_MUX_REENCODE_CONFIG, *, release_fraction: float = -1.0,
) -> tuple[list, list[int]]:
    from .fused_views import FieldSpec
    x = pcm.to(torch.int16)
    if x.ndim == 1:
        x = x.unsqueeze(-1)
    n_tot, m_win = int(x.shape[0]), max(4, min(32, int(cfg.audio_window) & ~1))
    seg_cap = 524_288
    specs, seg_lens = [], []
    for s0 in range(0, max(1, n_tot), seg_cap):
        chunk = x[s0:min(n_tot, s0 + seg_cap)]
        field, n_orig = window_ola_analysis(chunk, window=m_win, arrival_windows=cfg.audio_arrival_windows)
        specs.append(FieldSpec(
            field, 1, (1, max(1, min(65535, int(cfg.audio_sample_rate)))), m_win,
            int(cfg.audio_quant_shift), int(cfg.audio_deadzone), False, float(release_fraction),
            True, int(cfg.audio_chirp_rate_idx), True,
        ))
        seg_lens.append(n_orig)
    return specs, seg_lens


def _encode_specs_wires(specs: list, eng=None) -> list[bytes]:
    if not specs:
        return []
    from .fused_views import default_engine, tensor_bytes
    engine = eng or default_engine()
    wires: list[bytes] = []
    i, n = 0, len(specs)
    while i < n:
        j, ns, nf = i, 0, 0
        while j < n and (j - i) < 64:
            sj, fj = int(specs[j].frames.numel()), int(specs[j].frames.shape[0])
            if j > i and (ns + sj > 12_000_000 or nf + fj > 32_768):
                break
            ns += sj; nf += fj; j += 1
        with engine._lock:
            sv, sm, fv, fm = engine.pin_nd_fields(specs[i:j])
            res = engine.encode_field_batch(sv, sm, fv, fm, vocab=None, want_ids=False, rounds=1, any_gif=False)
            wb = tensor_bytes(res.ccc_wire); sb = res.stream_bounds.tolist()
        for w0, wl in sb:
            wires.append(wb[w0:w0 + wl])
        i = j
    return wires


def encode_audio_chirplet_wire(
    raw_or_path: bytes | Path, ext: str = "", cfg: MuxReencodeConfig = DEFAULT_MUX_REENCODE_CONFIG,
    *, release_fraction: float = -1.0, eng=None,
) -> tuple[bytes, int, int] | None:
    """Perceptual >95%-Opus reference transcode -> (T=1, R=1) COLA chirplet CC01/AUD1 CCA3 wire."""
    tr = opus_reference_transcode_pcm(raw_or_path, ext, cfg)
    if tr is None:
        return None
    pcm, opus_len = tr
    n_samp, n_ch = int(pcm.shape[0]), int(pcm.shape[1])
    specs, _ = pcm_to_chirplet_field_specs(pcm, cfg, release_fraction=release_fraction)
    wires = _encode_specs_wires(specs, eng=eng)
    if len(wires) == 1:
        return wires[0], opus_len, n_samp
    meta = struct.pack("<IIHH", n_samp, int(cfg.audio_sample_rate), n_ch, max(4, min(32, int(cfg.audio_window) & ~1)))
    return _cca3_compound(b"AUD1", meta, wires), opus_len, n_samp


def restore_audio_chirplet_wire(
    wire: bytes, *, orig_samples: int = 0, window: int = 32, through: int = (1 << 64) - 1,
) -> torch.Tensor:
    """Synthesize continuous PCM from a standalone CC01 or multi-segment AUD1 chirplet wire under prefix cut `through`."""
    forest = ccctok.detokenize(wire[:min(len(wire), int(through))])
    encs = forest.enclosures
    if not encs:
        return torch.zeros((max(0, orig_samples), 1), dtype=torch.int16)
    rm = forest.wire[encs[0].meta_lo:encs[0].meta_hi]
    if rm[:4] == b"CC01":
        return synthesize_ola_chirplet_stream(forest, orig_samples=orig_samples, window=window)
    if rm[:4] == b"AUD1" and len(rm) >= 16:
        n_tot, _, n_ch, m_win = struct.unpack_from("<IIHH", rm, 4)
        want = orig_samples or n_tot
        parts = []
        for idx, e in enumerate(encs):
            if e.parent == 0 and forest.wire[e.meta_lo:e.meta_lo + 4] == b"CC01":
                sub_w = ccctok.CCA3_MAGIC + forest.wire[e.wire_lo:e.wire_hi] + (b"\x00" if e.complete else b"")
                rem = max(0, want - sum(int(p.shape[0]) for p in parts)) if want else 0
                seg_n = min(524_288, rem) if want else 0
                parts.append(synthesize_ola_chirplet_stream(sub_w, orig_samples=seg_n, window=m_win))
        if not parts:
            return torch.zeros((max(0, want), max(1, n_ch)), dtype=torch.int16)
        cat = torch.cat(parts, dim=0)
        return cat[:want] if (want and int(cat.shape[0]) > want) else cat
    return torch.zeros((max(0, orig_samples), 1), dtype=torch.int16)


def decode_nd_media_field(raw: bytes, ext: str, cfg: MuxReencodeConfig = DEFAULT_MUX_REENCODE_CONFIG):
    from .fused_views import FieldSpec
    kind = _classify_stream_kind(raw[:256], ext)
    if kind == "raster" and len(raw) >= 16:
        img = None
        if ext in ("png", "jpg", "jpeg") or raw[:8] == b"\x89PNG\r\n\x1a\n" or raw[:3] == b"\xff\xd8\xff":
            try:
                from torchvision.io import decode_image
                t = decode_image(torch.frombuffer(bytearray(raw), dtype=torch.uint8))
                if t.ndim == 3 and int(t.shape[0]) in (1, 2, 3, 4):
                    img = t
            except Exception:
                img = None
        if img is None:
            pr = subprocess.run(
                [cfg.ffmpeg_bin, "-nostdin", "-loglevel", "error", "-threads", "1", "-i", "pipe:0",
                 "-vframes", "1", "-vf", "scale='min(2048,iw)':'min(2048,ih)'", "-f", "image2pipe", "-vcodec", "png", "pipe:1"],
                input=raw, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=30, check=False,
            )
            if pr.returncode == 0 and pr.stdout:
                try:
                    from torchvision.io import decode_image
                    t = decode_image(torch.frombuffer(bytearray(pr.stdout), dtype=torch.uint8))
                    if t.ndim == 3 and int(t.shape[0]) in (1, 2, 3, 4):
                        img = t
                except Exception:
                    img = None
        if img is None:
            return None
        c, h, w = int(img.shape[0]), int(img.shape[1]), int(img.shape[2])
        if h <= 0 or w <= 0:
            return None
        if ((w + 31) >> 5) * ((h + 31) >> 5) > 6912 or (3 * h * w * c) // 4 > 16_000_000:
            sc = min(1.0, math.sqrt(8_000_000.0 / float(max(1, h * w))))
            nh, nw = max(1, int(h * sc)), max(1, int(w * sc))
            img = torch.nn.functional.interpolate(img.unsqueeze(0).to(torch.float32), size=(nh, nw), mode="bilinear", align_corners=False).round().clamp(0, 255).to(torch.uint8).squeeze(0)
            c, h, w = int(img.shape[0]), int(img.shape[1]), int(img.shape[2])
        return FieldSpec(img.permute(1, 2, 0).unsqueeze(0), 2, (1, 1), 1, int(cfg.image_quant_shift), 0, c >= 3, -1.0, False, 0, False)
    if kind == "audio":
        tr = opus_reference_transcode_pcm(raw, ext, cfg)
        if tr is None:
            return None
        specs, _ = pcm_to_chirplet_field_specs(tr[0], cfg)
        return specs[0] if len(specs) == 1 else None
    return None


def encode_video_mux_wire(
    raw_or_path: bytes | Path, ext: str = "", cfg: MuxReencodeConfig = DEFAULT_MUX_REENCODE_CONFIG,
    *, release_fraction: float = -1.0, eng=None,
) -> tuple[bytes, int, int] | None:
    """Demux multi-track video into (T=1,R=3) Motion Chirplets + >95%-Opus (T=1,R=1) Audio Chirplets and remux causally as MUX1."""
    from .fused_views import FieldSpec
    fps, mdim, c_frames = max(1, int(cfg.motion_fps)), max(32, int(cfg.motion_max_dim) & ~1), max(4, int(cfg.motion_chunk_frames))
    tmp_p: Path | None = None
    try:
        if isinstance(raw_or_path, Path):
            in_path = raw_or_path
        else:
            if not raw_or_path:
                return None
            tf = tempfile.NamedTemporaryFile(suffix=f".{ext or 'mp4'}", delete=False)
            tf.write(raw_or_path); tf.close(); tmp_p = in_path = Path(tf.name)
        probe = subprocess.run(
            [cfg.ffmpeg_bin.replace("ffmpeg", "ffprobe"), "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x", str(in_path)],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=15, check=False,
        )
        w0, h0 = 320, 240
        if probe.returncode == 0 and "x" in probe.stdout:
            pts = probe.stdout.strip().splitlines()[0].split("x")
            if len(pts) >= 2 and pts[0].isdigit() and pts[1].isdigit():
                pw, ph = int(pts[0]), int(pts[1])
                if pw > 0 and ph > 0:
                    sc = min(1.0, float(mdim) / float(max(pw, ph)))
                    w0, h0 = max(2, int(round(pw * sc)) & ~1), max(2, int(round(ph * sc)) & ~1)
        aud_tr = opus_reference_transcode_pcm(in_path, ext, cfg)
        aud_pcm, opus_b = (aud_tr[0], aud_tr[1]) if aud_tr is not None else (None, 0)
        sr, m_win = int(cfg.audio_sample_rate), max(4, min(32, int(cfg.audio_window) & ~1))
        samp_per_chunk = int(round((c_frames / float(fps)) * sr))
        vproc = subprocess.Popen(
            [cfg.ffmpeg_bin, "-nostdin", "-loglevel", "error", "-threads", "2", "-i", str(in_path),
             "-an", "-sn", "-vf", f"fps={fps},scale={w0}:{h0}:flags=bilinear", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        )
        fbytes = w0 * h0 * 3; chunk_bytes = c_frames * fbytes
        intervals: list[tuple[FieldSpec, FieldSpec | None]] = []
        tot_frames, a_pos = 0, 0
        try:
            while True:
                buf = bytearray()
                while len(buf) < chunk_bytes:
                    part = vproc.stdout.read(chunk_bytes - len(buf)) if vproc.stdout else b""
                    if not part:
                        break
                    buf.extend(part)
                nf = len(buf) // fbytes
                if nf == 0:
                    break
                fr_t = torch.frombuffer(memoryview(buf)[:nf * fbytes], dtype=torch.uint8).clone().reshape(nf, h0, w0, 3)
                v_sp = FieldSpec(fr_t, 2, (1, fps), min(nf, max(2, min(32, int(cfg.motion_arrival_window)))), int(cfg.motion_quant_shift), int(cfg.motion_deadzone), True, float(release_fraction), nf > 1, int(cfg.motion_chirp_rate_idx), False)
                a_sp = None
                if aud_pcm is not None and a_pos < int(aud_pcm.shape[0]):
                    take = int(aud_pcm.shape[0]) - a_pos if nf < c_frames else min(int(aud_pcm.shape[0]) - a_pos, samp_per_chunk)
                    if take > 0:
                        afield, _ = window_ola_analysis(aud_pcm[a_pos:a_pos + take], window=m_win, arrival_windows=cfg.audio_arrival_windows)
                        a_sp = FieldSpec(afield, 1, (1, sr), m_win, int(cfg.audio_quant_shift), int(cfg.audio_deadzone), False, float(release_fraction), True, int(cfg.audio_chirp_rate_idx), True)
                        a_pos += take
                intervals.append((v_sp, a_sp)); tot_frames += nf
                if nf < c_frames:
                    break
        finally:
            if vproc.stdout:
                vproc.stdout.close()
            vproc.wait(timeout=15)
        if not intervals and aud_pcm is None:
            return None
        tail_specs: list = []
        if aud_pcm is not None and a_pos < int(aud_pcm.shape[0]):
            tail_specs, _ = pcm_to_chirplet_field_specs(aud_pcm[a_pos:], cfg, release_fraction=release_fraction)
        all_specs: list = []
        for v_sp, a_sp in intervals:
            all_specs.append(v_sp)
            if a_sp is not None:
                all_specs.append(a_sp)
        all_specs.extend(tail_specs)
        enc_wires = _encode_specs_wires(all_specs, eng=eng)
        wi, interval_wires = 0, []
        for idx_i, (_, a_sp) in enumerate(intervals):
            kids = [enc_wires[wi]]; wi += 1
            if a_sp is not None:
                kids.append(enc_wires[wi]); wi += 1
            interval_wires.append(_cca3_compound(b"INTV", struct.pack("<I", idx_i), kids))
        for tw in enc_wires[wi:]:
            interval_wires.append(tw)
        meta = struct.pack("<HHHHII", w0, h0, fps, sr // 100, tot_frames, int(aud_pcm.shape[0]) if aud_pcm is not None else 0)
        return _cca3_compound(b"MUX1", meta, interval_wires), opus_b, tot_frames
    finally:
        if tmp_p is not None:
            try:
                tmp_p.unlink()
            except OSError:
                pass


def _swf_clean_jpeg(data: bytes, jtables: bytes) -> bytes:
    b = data.replace(b"\xff\xd9\xff\xd8", b"")
    if jtables and not b.startswith(b"\xff\xd8"):
        jt = jtables[:-2] if jtables.endswith(b"\xff\xd9") else jtables
        b = jt + (b[2:] if b.startswith(b"\xff\xd8") else b)
    elif jtables and b.startswith(b"\xff\xd8") and b"\xff\xdb" not in b[:256]:
        jt = jtables[:-2] if jtables.endswith(b"\xff\xd9") else jtables
        b = jt + b[2:]
    return b


def _swf_lossless_bitmap(payload: bytes, tag_type: int):
    from .fused_views import FieldSpec
    if len(payload) < 8:
        return None
    _, fmt, bw, bh = struct.unpack_from("<HBHH", payload, 0)
    if bw == 0 or bh == 0 or ((bw + 31) >> 5) * ((bh + 31) >> 5) > 6912 or bw * bh > 4_000_000:
        return None
    try:
        if fmt == 3 and len(payload) >= 9:
            ncol = payload[7] + 1; csz = 4 if tag_type == 36 else 3
            zd = zlib.decompress(payload[8:])
            pbytes = ncol * csz; rstride = (bw + 3) & ~3
            if len(zd) < pbytes + rstride * bh:
                return None
            pal = torch.frombuffer(bytearray(zd[:pbytes]), dtype=torch.uint8).reshape(ncol, csz)
            idx = torch.frombuffer(bytearray(zd[pbytes:pbytes + rstride * bh]), dtype=torch.uint8).reshape(bh, rstride)[:, :bw].to(torch.int64).clamp_max(ncol - 1)
            img = pal[idx]
            return FieldSpec(img.unsqueeze(0), 2, (1, 1), 1, 0, 0, True, -1.0, False, 0, False)
        if fmt == 5:
            zd = zlib.decompress(payload[7:])
            if len(zd) < bw * bh * 4:
                return None
            argb = torch.frombuffer(bytearray(zd[:bw * bh * 4]), dtype=torch.uint8).reshape(bh, bw, 4)
            rgba = torch.stack((argb[..., 1], argb[..., 2], argb[..., 3], argb[..., 0]), dim=-1) if tag_type == 36 else argb[..., 1:4]
            return FieldSpec(rgba.unsqueeze(0), 2, (1, 1), 1, 0, 0, True, -1.0, False, 0, False)
    except zlib.error:
        return None
    return None


def _pcm_to_wav_bytes(pcm_raw: bytes, sr: int, nch: int, bits: int) -> bytes:
    ba = nch * (bits >> 3)
    return struct.pack("<4sI4s4sIHIIHH4sI", b"RIFF", 36 + len(pcm_raw), b"WAVE", b"fmt ", 16, 1, nch, sr, sr * ba, ba, bits, b"data", len(pcm_raw)) + pcm_raw


def demux_reencode_swf_wire(
    raw: bytes, cfg: MuxReencodeConfig = DEFAULT_MUX_REENCODE_CONFIG, *, eng=None,
) -> tuple[bytes, dict[str, int]] | None:
    """Demux FWS/CWS/ZWS SWF into >95%-Opus Audio Chirplets, 2D Haar Rasters, AVM1/AVM2 Bytecode, and Timeline VGPH -> SWF1."""
    if len(raw) < 12 or raw[:3] not in (b"FWS", b"CWS", b"ZWS"):
        return None
    sig, ver, ulen = raw[:3], raw[3], struct.unpack_from("<I", raw, 4)[0]
    try:
        if sig == b"FWS":
            body = raw[8:]
        elif sig == b"CWS":
            body = zlib.decompress(raw[8:])
        else:
            if len(raw) < 17:
                return None
            body = lzma.decompress(raw[12:17] + struct.pack("<Q", max(0, ulen - 8)) + raw[17:])
    except (zlib.error, lzma.LZMAError, EOFError):
        return None
    if len(body) < 9:
        return None
    nbits = body[0] >> 3; rlen = (5 + 4 * nbits + 7) >> 3
    if rlen + 4 > len(body):
        return None
    fps_8_8, fcnt = struct.unpack_from("<HH", body, rlen)
    pos, n = rlen + 4, len(body)
    jtables = b""
    img_jobs: list[tuple[int, object]] = []
    aud_blobs: list[tuple[int, bytes, str]] = []
    stream_mp3, stream_pcm, stream_fmt, stream_sr, stream_ch, stream_bits = bytearray(), bytearray(), -1, 22050, 1, 16
    avm1_buf, avm2_buf, vgph_buf = bytearray(), bytearray(), bytearray()
    n_rasters = n_sounds = n_avm = n_show = 0
    sr_tab = (5512, 11025, 22050, 44100)
    while pos + 2 <= n:
        th = struct.unpack_from("<H", body, pos)[0]; pos += 2
        tt, tl = th >> 6, th & 0x3F
        if tl == 0x3F:
            if pos + 4 > n:
                break
            tl = struct.unpack_from("<I", body, pos)[0]; pos += 4
        if pos + tl > n:
            tl = n - pos
        pay = body[pos:pos + tl]; pos += tl
        if tt == 0:
            break
        if tt == 8:
            jtables = pay
        elif tt in (6, 21, 35, 90) and len(pay) > 6:
            cid = struct.unpack_from("<H", pay, 0)[0]
            ib = pay[2:] if tt in (6, 21) else (pay[6:6 + struct.unpack_from("<I", pay, 2)[0]] if tt == 35 else pay[8:8 + struct.unpack_from("<I", pay, 2)[0]])
            ext_i = "png" if ib[:8] == b"\x89PNG\r\n\x1a\n" else ("gif" if ib[:6] in (b"GIF87a", b"GIF89a") else "jpg")
            if ext_i == "jpg":
                ib = _swf_clean_jpeg(ib, jtables if tt == 6 else b"")
            sp = decode_nd_media_field(ib, ext_i, cfg)
            if sp is not None:
                img_jobs.append((cid, sp)); n_rasters += 1
        elif tt in (20, 36):
            cid = struct.unpack_from("<H", pay, 0)[0] if len(pay) >= 2 else 0
            sp = _swf_lossless_bitmap(pay, tt)
            if sp is not None:
                img_jobs.append((cid, sp)); n_rasters += 1
        elif tt == 14 and len(pay) > 7:
            sid, sflg = struct.unpack_from("<HB", pay, 0)
            sfmt, ssr, s16, sch = (sflg >> 4) & 0xF, sr_tab[(sflg >> 2) & 3], (16 if (sflg & 2) else 8), (2 if (sflg & 1) else 1)
            if sfmt == 2 and len(pay) > 9:
                aud_blobs.append((sid, pay[9:], "mp3")); n_sounds += 1
            elif sfmt in (0, 3) and len(pay) > 7:
                aud_blobs.append((sid, _pcm_to_wav_bytes(pay[7:], ssr, sch, s16), "wav")); n_sounds += 1
        elif tt in (18, 45) and len(pay) >= 4:
            sflg = pay[1]
            stream_fmt, stream_sr, stream_bits, stream_ch = (sflg >> 4) & 0xF, sr_tab[(sflg >> 2) & 3], (16 if (sflg & 2) else 8), (2 if (sflg & 1) else 1)
        elif tt == 19 and len(pay) > 4:
            if stream_fmt == 2:
                stream_mp3.extend(pay[4:])
            elif stream_fmt in (0, 3):
                stream_pcm.extend(pay)
        elif tt in (12, 59):
            avm1_buf.extend(struct.pack("<HI", tt, len(pay)) + pay); n_avm += 1
        elif tt in (72, 82):
            avm2_buf.extend(struct.pack("<HI", tt, len(pay)) + pay); n_avm += 1
        else:
            if tt == 1:
                n_show += 1
            vgph_buf.extend(struct.pack("<HI", tt, len(pay)) + pay)
    del body
    if stream_mp3:
        aud_blobs.append((0xFFFF, bytes(stream_mp3), "mp3")); stream_mp3.clear(); n_sounds += 1
    elif stream_pcm:
        aud_blobs.append((0xFFFF, _pcm_to_wav_bytes(bytes(stream_pcm), stream_sr, stream_ch, stream_bits), "wav")); stream_pcm.clear(); n_sounds += 1
    all_specs = [sp for _, sp in img_jobs]
    aud_ranges: list[tuple[int, int, int, int]] = []
    opus_bytes = 0
    for sid, ab, aext in aud_blobs:
        tr = opus_reference_transcode_pcm(ab, aext, cfg)
        if tr is not None:
            pcm, ob = tr; opus_bytes += ob
            sps, _ = pcm_to_chirplet_field_specs(pcm, cfg)
            i0 = len(all_specs); all_specs.extend(sps); aud_ranges.append((sid, i0, len(all_specs), int(pcm.shape[0])))
    aud_blobs.clear()
    enc_wires = _encode_specs_wires(all_specs, eng=eng) if all_specs else []
    children: list[bytes] = []
    for k, (_, _) in enumerate(img_jobs):
        children.append(enc_wires[k])
    for sid, i0, i1, nsamp in aud_ranges:
        if i1 - i0 == 1:
            children.append(enc_wires[i0])
        elif i1 > i0:
            children.append(_cca3_compound(b"AUD1", struct.pack("<IIHH", nsamp, int(cfg.audio_sample_rate), int(cfg.audio_channels), int(cfg.audio_window)), enc_wires[i0:i1]))
    if avm1_buf:
        children.append(ccctok.tokenize(bytes(avm1_buf), kind_tag=fourcc("AVM1"))); avm1_buf.clear()
    if avm2_buf:
        children.append(ccctok.tokenize(bytes(avm2_buf), kind_tag=fourcc("AVM2"))); avm2_buf.clear()
    if vgph_buf:
        children.append(ccctok.tokenize(bytes(vgph_buf), kind_tag=fourcc("VGPH"))); vgph_buf.clear()
    swf_meta = struct.pack("<BHHIII", ver, fps_8_8, fcnt, n_rasters, n_sounds, n_avm)
    return _cca3_compound(b"SWF1", swf_meta, children), {"rasters": n_rasters, "sounds": n_sounds, "avm": n_avm, "frames": n_show, "opus_bytes": opus_bytes}


def encode_timeseries_chirplet_wire(
    raw: bytes, ext: str = "csv", cfg: MuxReencodeConfig = DEFAULT_MUX_REENCODE_CONFIG, *, eng=None,
) -> bytes | None:
    """Parse numeric CSV/TSV time series [N >= 8, C >= 1] -> invertible affine chart TSR1 + (T=1, R=1) Chirplet CC01."""
    try:
        txt = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None
    delim = "\t" if ext == "tsv" else ","
    rows_f: list[list[float]] = []
    reader = csv.reader(io.StringIO(txt), delimiter=delim)
    first = next(reader, None)
    if not first:
        return None
    def parse_nums(r: list[str]) -> list[float] | None:
        vals = []
        for cell in r:
            s = cell.strip()
            if not s:
                continue
            try:
                v = float(s)
                if not math.isfinite(v):
                    return None
                vals.append(v)
            except ValueError:
                return None
        return vals if vals else None
    p0 = parse_nums(first)
    if p0 is not None:
        rows_f.append(p0)
    for r in reader:
        if not r or all(not c.strip() for c in r):
            continue
        pr = parse_nums(r)
        if pr is None:
            return None
        rows_f.append(pr)
    if len(rows_f) < 8:
        return None
    c_tot = len(rows_f[0])
    if c_tot == 0 or c_tot > 32 or any(len(r) != c_tot for r in rows_f):
        return None
    t_f = torch.tensor(rows_f, dtype=torch.float32)  # [N, C]
    n_len = int(t_f.shape[0])
    c_min = t_f.amin(dim=0); c_max = t_f.amax(dim=0)
    span = (c_max - c_min).clamp_min(1e-12)
    norm_i16 = (((t_f - c_min) / span - 0.5) * 32760.0).round().clamp(-16380, 16380).to(torch.int16)
    m_win = max(4, min(32, min(int(cfg.timeseries_window), n_len) & ~1))
    from .fused_views import FieldSpec
    specs = []
    for c0 in range(0, c_tot, 4):
        sub = norm_i16[:, c0:min(c_tot, c0 + 4)]
        field, _ = window_ola_analysis(sub, window=m_win, arrival_windows=cfg.timeseries_arrival_windows)
        specs.append(FieldSpec(field, 1, (1, 1), m_win, 0, 0, False, -1.0, True, int(cfg.timeseries_chirp_rate_idx), True))
    wires = _encode_specs_wires(specs, eng=eng)
    chart = struct.pack("<IHH", n_len, c_tot, m_win) + struct.pack(f"<{c_tot}f", *c_min.tolist()) + struct.pack(f"<{c_tot}f", *span.tolist())
    return _cca3_compound(b"TSR1", chart, wires)


def decode_timeseries_chirplet_wire(wire: bytes, *, through: int = (1 << 64) - 1) -> torch.Tensor:
    """Invert a TSR1 time-series chirplet closure (or any byte prefix `through`) to physical [N, C] float32 values."""
    forest = ccctok.detokenize(wire[:min(len(wire), int(through))])
    encs = forest.enclosures
    if not encs:
        return torch.empty((0, 0), dtype=torch.float32)
    rm = forest.wire[encs[0].meta_lo:encs[0].meta_hi]
    if len(rm) < 12 or rm[:4] != b"TSR1":
        return torch.empty((0, 0), dtype=torch.float32)
    n_len, c_tot, m_win = struct.unpack_from("<IHH", rm, 4)
    if len(rm) < 12 + 8 * c_tot:
        return torch.empty((0, 0), dtype=torch.float32)
    c_min = torch.tensor(struct.unpack_from(f"<{c_tot}f", rm, 12), dtype=torch.float32)
    span = torch.tensor(struct.unpack_from(f"<{c_tot}f", rm, 12 + 4 * c_tot), dtype=torch.float32)
    out = torch.zeros((n_len, c_tot), dtype=torch.float32)
    c_cur = 0
    for e in encs:
        if e.parent == 0 and forest.wire[e.meta_lo:e.meta_lo + 4] == b"CC01" and c_cur < c_tot:
            sub_w = ccctok.CCA3_MAGIC + forest.wire[e.wire_lo:e.wire_hi] + (b"\x00" if e.complete else b"")
            rec_i16 = synthesize_ola_chirplet_stream(sub_w, orig_samples=n_len, window=m_win)
            k_ch = min(int(rec_i16.shape[1]), c_tot - c_cur)
            take_n = min(n_len, int(rec_i16.shape[0]))
            out[:take_n, c_cur:c_cur + k_ch] = (rec_i16[:take_n, :k_ch].to(torch.float32) / 32760.0 + 0.5) * span[c_cur:c_cur + k_ch] + c_min[c_cur:c_cur + k_ch]
            c_cur += k_ch
    return out


def mux_reencode_octets(
    raw: bytes, name: str = "", cfg: MuxReencodeConfig = DEFAULT_MUX_REENCODE_CONFIG,
    *, release_fraction: float = -1.0, eng=None,
) -> tuple[bytes, str]:
    """Universal deterministic demux / perceptual-Opus / (T,R,C)-chirplet re-encode / remux over arbitrary octets."""
    base = name.rsplit("/", 1)[-1]
    ext = base.rsplit(".", 1)[-1].lower() if "." in base else ""
    kind = _classify_stream_kind(raw[:256], ext, base)
    if kind == "gif" and len(raw) >= 14 and 0x2C in raw[13:]:
        gw, gh = struct.unpack_from("<HH", raw, 6)
        if 0 < gw and 0 < gh and ((gw + 31) >> 5) * ((gh + 31) >> 5) <= 6912 and len(raw) <= 8_000_000:
            from .fused_views import tokenize_gif_field_fused
            res = tokenize_gif_field_fused(raw, arrival_window=cfg.motion_arrival_window, release_fraction=release_fraction, chirplet=True, chirp_rate_idx=cfg.motion_chirp_rate_idx)
            w = res[0] if isinstance(res, tuple) else res
            return w, "motion"
    if kind == "raster":
        sp = decode_nd_media_field(raw, ext, cfg)
        if sp is not None:
            sp = sp._replace(release_fraction=float(release_fraction))
            return _encode_specs_wires([sp], eng=eng)[0], "image"
    if kind == "audio":
        ar = encode_audio_chirplet_wire(raw, ext, cfg, release_fraction=release_fraction, eng=eng)
        if ar is not None:
            return ar[0], "audio"
    if kind == "video":
        vr = encode_video_mux_wire(raw, ext, cfg, release_fraction=release_fraction, eng=eng)
        if vr is not None:
            return vr[0], "motion"
    if kind == "swf":
        sr = demux_reencode_swf_wire(raw, cfg, eng=eng)
        if sr is not None:
            return sr[0], "swf_mux"
    if kind == "table":
        tw = encode_timeseries_chirplet_wire(raw, ext, cfg, eng=eng)
        if tw is not None:
            return tw, "timeseries"
        return ccctok.tokenize(raw, kind_tag=FOURCC_TEXT), "text"
    if kind == "text":
        return ccctok.tokenize(raw, kind_tag=FOURCC_TEXT), "text"
    return ccctok.tokenize(raw, kind_tag=fourcc("BYTE")), "binary"


def retokenize_muxed_slice_stream(
    slices_iter, vt, eng, stream_large_fn, *, max_files: int = 0, decode_media: bool = True, mux_cfg: MuxReencodeConfig | None = None,
) -> dict[str, object]:
    """Stream-demux, >95%-Opus reference-transcode, GPU/ANE (T,R,C) chirplet-encode, remux, and clodtok-tile a corpus."""
    cfg, t0 = mux_cfg or DEFAULT_MUX_REENCODE_CONFIG, time.perf_counter()
    t_txt, t_byt = FOURCC_TEXT, fourcc("BYTE")
    n_files = n_gif = n_raster = n_audio = n_video = n_swf = n_ts = n_txt = n_bin = n_stream = 0
    in_b = wire_b = tok_n = opus_b = 0
    gif_q, gif_b, nd_q, nd_s, wire_q, wire_qb = [], 0, [], 0, [], 0
    cur_p, cur_fd = None, -1

    def flush_gifs(aw: int | None = None) -> None:
        nonlocal gif_b, wire_b, tok_n
        if not gif_q:
            return
        with eng._lock:
            rv, rm, fv, fm = eng.pin_gif_corpus(gif_q, arrival_window=aw or cfg.motion_arrival_window, chirplet=True, chirp_rate_idx=cfg.motion_chirp_rate_idx)
            res = eng.encode_field_batch(rv, rm, fv, fm, vocab=vt, want_ids=True, rounds=1, any_gif=True)
            wire_b += int(res.ccc_wire.numel()); tok_n += int(res.ids_u16.numel())
        gif_q.clear(); gif_b = 0

    def flush_nd() -> None:
        nonlocal nd_s, wire_b, tok_n
        if not nd_q:
            return
        with eng._lock:
            sv, sm, fv, fm = eng.pin_nd_fields(nd_q)
            res = eng.encode_field_batch(sv, sm, fv, fm, vocab=vt, want_ids=True, rounds=1, any_gif=False)
            wire_b += int(res.ccc_wire.numel()); tok_n += int(res.ids_u16.numel())
        nd_q.clear(); nd_s = 0

    def push_wire(w: bytes) -> None:
        nonlocal wire_qb, wire_b, tok_n
        if len(w) > 8_000_000:
            flush_wires()
            with eng._lock:
                c_ids, _, _, _ = eng.encode_wires_batch([w], vt)
            wire_b += len(w); tok_n += int(c_ids.numel()); return
        if wire_q and (wire_qb + len(w) > 8_000_000 or len(wire_q) >= 512):
            flush_wires()
        wire_q.append(w); wire_qb += len(w)

    def flush_wires() -> None:
        nonlocal wire_qb, wire_b, tok_n
        if not wire_q:
            return
        with eng._lock:
            ids_t, _, _, _ = eng._encode_wires_chunk(wire_q, vt, count_only=True)
        wire_b += wire_qb; tok_n += int(ids_t.numel()); wire_q.clear(); wire_qb = 0

    def read_slice_bytes(fd: int, sl: FileSlice, usz: int) -> bytes:
        rb = os.pread(fd, sl.deflate_bytes or usz, sl.offset)
        return zlib.decompress(rb, -15)[:usz] if sl.deflate_bytes else rb

    pool = ThreadPoolExecutor(max_workers=8)
    pending_jobs: list = []

    def drain_jobs(limit: int = 0) -> None:
        nonlocal n_audio, n_video, n_swf, n_raster, n_bin, opus_b, nd_s
        while len(pending_jobs) > limit:
            kind_j, fut = pending_jobs.pop(0)
            out_j = fut.result()
            if kind_j == "audio" and out_j is not None:
                sps, ob = out_j; opus_b += ob; n_audio += 1
                if len(sps) == 1:
                    ns = int(sps[0].frames.numel())
                    if nd_q and (nd_s + ns > 10_000_000 or len(nd_q) >= 32):
                        flush_nd()
                    nd_q.append(sps[0]); nd_s += ns
                else:
                    wires = _encode_specs_wires(sps, eng=eng)
                    push_wire(_cca3_compound(b"AUD1", struct.pack("<IIHH", 0, int(cfg.audio_sample_rate), int(cfg.audio_channels), int(cfg.audio_window)), wires))
            elif kind_j == "raster" and out_j is not None:
                ns = int(out_j.frames.numel()); n_raster += 1
                if nd_q and (nd_s + ns > 10_000_000 or len(nd_q) >= 32):
                    flush_nd()
                nd_q.append(out_j); nd_s += ns
            elif kind_j == "video" and out_j is not None:
                w_v, ob, _ = out_j; opus_b += ob; n_video += 1; push_wire(w_v)
            elif kind_j == "swf" and out_j is not None:
                w_s, st_s = out_j; opus_b += st_s["opus_bytes"]; n_swf += 1; push_wire(w_s)
            elif isinstance(out_j, bytes):
                n_bin += 1; push_wire(out_j)

    def _job_audio(src_in, ext_a: str):
        tr = opus_reference_transcode_pcm(src_in, ext_a, cfg)
        if tr is None:
            raw_b = src_in.read_bytes() if isinstance(src_in, Path) else src_in
            return ccctok.tokenize(raw_b, kind_tag=t_byt)
        sps, _ = pcm_to_chirplet_field_specs(tr[0], cfg)
        return sps, tr[1]

    def _job_raster(raw_r: bytes, ext_r: str):
        sp = decode_nd_media_field(raw_r, ext_r, cfg)
        return sp if sp is not None else ccctok.tokenize(raw_r, kind_tag=t_byt)

    try:
        for nm, usz, sl in slices_iter:
            if max_files and n_files >= max_files:
                break
            if sl.path != cur_p:
                if cur_fd >= 0:
                    os.close(cur_fd)
                cur_p, cur_fd = sl.path, os.open(sl.path, os.O_RDONLY)
            base = nm.rsplit("/", 1)[-1]; ext = base.rsplit(".", 1)[-1].lower() if "." in base else ""
            n_files += 1
            direct_file = (sl.offset == 0 and sl.deflate_bytes == 0 and sl.gzip_offset is None)
            if sl.deflate_bytes:
                dco = zlib.decompressobj(-15)
                head = dco.decompress(os.pread(cur_fd, min(1024, sl.deflate_bytes), sl.offset), 256)
            else:
                head = os.pread(cur_fd, min(256, usz), sl.offset)
            kind = _classify_stream_kind(head, ext, base) if decode_media else ("gif" if head[:6] in (b"GIF87a", b"GIF89a") else ("text" if ext in _TEXT_EXTS or base in ("text", "text2") else "binary"))
            if decode_media and kind == "audio" and direct_file:
                in_b += usz; drain_jobs(12)
                pending_jobs.append(("audio", pool.submit(_job_audio, sl.path, ext))); continue
            if decode_media and kind == "video" and direct_file:
                in_b += usz; drain_jobs(4)
                pending_jobs.append(("video", pool.submit(encode_video_mux_wire, sl.path, ext, cfg, eng=eng))); continue
            if (usz > 8_000_000 or sl.deflate_bytes > 8_000_000) and kind not in ("audio", "video", "swf", "raster", "gif"):
                drain_jobs(0); flush_wires()
                wb, tn = stream_large_fn(eng, vt, cur_fd, sl, usz, t_txt if kind == "text" else t_byt)
                in_b += usz; wire_b += wb; tok_n += tn
                if kind == "text":
                    n_txt += 1
                else:
                    n_bin += 1
                n_stream += 1; continue
            if (usz > 64_000_000) and not direct_file and kind in ("audio", "video"):
                tf = tempfile.NamedTemporaryFile(suffix=f".{ext or 'bin'}", delete=False)
                try:
                    if sl.deflate_bytes:
                        dc = zlib.decompressobj(-15)
                        for o in range(0, sl.deflate_bytes, 4_194_304):
                            tf.write(dc.decompress(os.pread(cur_fd, min(4_194_304, sl.deflate_bytes - o), sl.offset + o)))
                    else:
                        for o in range(0, usz, 4_194_304):
                            tf.write(os.pread(cur_fd, min(4_194_304, usz - o), sl.offset + o))
                    tf.close(); in_b += usz; tp = Path(tf.name)
                    if kind == "audio":
                        ar = encode_audio_chirplet_wire(tp, ext, cfg, eng=eng)
                        if ar is not None:
                            opus_b += ar[1]; n_audio += 1; push_wire(ar[0]); continue
                    else:
                        vr = encode_video_mux_wire(tp, ext, cfg, eng=eng)
                        if vr is not None:
                            opus_b += vr[1]; n_video += 1; push_wire(vr[0]); continue
                finally:
                    try:
                        os.unlink(tf.name)
                    except OSError:
                        pass
            raw = read_slice_bytes(cur_fd, sl, usz); in_b += len(raw)
            if kind == "gif" and len(raw) >= 14 and 0x2C in raw[13:]:
                gw, gh = struct.unpack_from("<HH", raw, 6)
                if 0 < gw and 0 < gh and ((gw + 31) >> 5) * ((gh + 31) >> 5) <= 6912 and len(raw) <= 8_000_000:
                    if len(raw) > 800_000 or gw * gh > 350_000:
                        flush_gifs(); gif_q.append(raw); flush_gifs(max(1, min(cfg.motion_arrival_window, 4_000_000 // max(1, gw * gh)))); n_gif += 1; continue
                    if gif_q and (gif_b + len(raw) > 1_500_000 or len(gif_q) >= 16):
                        flush_gifs()
                    gif_q.append(raw); gif_b += len(raw); n_gif += 1; continue
                if decode_media:
                    vr = encode_video_mux_wire(raw, "gif", cfg, eng=eng)
                    if vr is not None:
                        opus_b += vr[1]; n_video += 1; push_wire(vr[0]); del raw; continue
            if decode_media and kind == "raster":
                drain_jobs(16); pending_jobs.append(("raster", pool.submit(_job_raster, raw, ext))); del raw; continue
            if decode_media and kind == "audio":
                drain_jobs(12); pending_jobs.append(("audio", pool.submit(_job_audio, raw, ext))); del raw; continue
            if decode_media and kind == "video":
                drain_jobs(4); pending_jobs.append(("video", pool.submit(encode_video_mux_wire, raw, ext, cfg, eng=eng))); del raw; continue
            if decode_media and kind == "swf":
                sr = demux_reencode_swf_wire(raw, cfg, eng=eng); del raw
                if sr is not None:
                    opus_b += sr[1]["opus_bytes"]; n_swf += 1; push_wire(sr[0]); continue
                continue
            if decode_media and kind == "table":
                tw = encode_timeseries_chirplet_wire(raw, ext, cfg, eng=eng)
                if tw is not None:
                    n_ts += 1; push_wire(tw); del raw; continue
                kind = "text"
            is_tf = (kind == "text")
            w = ccctok.tokenize(raw, kind_tag=t_txt if is_tf else t_byt); del raw
            push_wire(w); n_txt += int(is_tf); n_bin += int(not is_tf)
    finally:
        drain_jobs(0); pool.shutdown(wait=True)
        if cur_fd >= 0:
            os.close(cur_fd)
    flush_gifs(); flush_nd(); flush_wires()
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
    return {
        "files": n_files, "gif_chirplet_cc01": n_gif, "raster_cc01": n_raster,
        "audio_opus_chirplet": n_audio, "video_mux_chirplet": n_video, "swf_mux_chirplet": n_swf,
        "timeseries_chirplet": n_ts, "text_cca3": n_txt, "binary_cca3": n_bin,
        "streamed_large": n_stream, "skipped": 0, "in_bytes": in_b, "opus_ref_bytes": opus_b,
        "wire_bytes": wire_b, "tokens": tok_n, "elapsed_s": round(time.perf_counter() - t0, 3),
        "max_rss_mb": round(rss_mb, 1),
    }


def fourcc(tag: str) -> int:
    b = tag.encode("ascii")
    if len(b) != 4:
        raise ValueError(f"fourcc must be 4 ASCII bytes, got {tag!r}")
    return int.from_bytes(b, "little")


FOURCC_TEXT = fourcc("TEXT")
_HEADING_UNDERLINE_RE = re.compile(r"^[\s=\-*~#_+]{4,}$")
_HEADING_PREFIX_RE = re.compile(r"^(?:[0-9IVX]+(?:\.[0-9a-zA-Z]+)*[\.\)\s]+|\[[^\]]{2,32}\]\s*|Section\s+\w+[:.\-\s]+)(.{3,70})$")


def _sample_tsv_line_o1(path: Path, split: str | None, counter: int) -> list[str]:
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
        return literal_json_loads(f.read(byte_len).decode("utf-8", errors="replace"))


def _pretty_game(slug: str) -> str:
    parts = slug.strip("-").split("-", 1)
    raw = parts[1] if len(parts) == 2 and parts[0].isdigit() else slug
    return " ".join(w.capitalize() for w in raw.replace("-", " ").split()).strip() or slug


def _extract_guide_headings(text: str) -> list[tuple[int, str]]:
    lines, headings, pos = text.splitlines(keepends=True), [], 0
    for i, line in enumerate(lines):
        s = line.strip()
        prev_blank = i == 0 or not lines[i - 1].strip() or bool(_HEADING_UNDERLINE_RE.match(lines[i - 1].strip()))
        nxt = lines[i + 1].strip() if i + 1 < len(lines) else ""
        if prev_blank and 4 <= len(s) <= 56 and "..." not in s and "|" not in s:
            if _HEADING_UNDERLINE_RE.match(nxt) and any(c.isalpha() for c in s):
                headings.append((pos, re.sub(r"\s+", " ", s.strip("=-*~#_+| ")).strip()))
            elif _HEADING_PREFIX_RE.match(s):
                headings.append((pos, re.sub(r"\s+", " ", s).strip()))
        pos += len(line)
    return headings


def _slice_text_window(text: str, counter: int, max_bytes: int) -> str:
    raw = text.encode("utf-8", errors="ignore")
    if len(raw) <= max_bytes:
        return text
    start = choose(counter, max(1, len(text) - max(256, max_bytes // 2)))
    if (nl := text.find("\n\n", start, start + 1024)) >= 0:
        start = nl + 2
    chunk = text[start : start + max_bytes].encode("utf-8")[:max_bytes].decode("utf-8", errors="ignore")
    end_nl = chunk.rfind("\n\n")
    return (chunk[:end_nl] if end_nl > len(chunk) // 2 else chunk).strip() or raw[:max_bytes].decode("utf-8", errors="ignore")


def _text(src: IndexedCorpusSource, parent: str, body: str) -> SampledDocument:
    raw = body.encode("utf-8", errors="replace")
    return SampledDocument(parent, src.src_id, src.name, "text", ccctok.tokenize(raw, kind_tag=FOURCC_TEXT), len(raw), False, 0)


def _chat(src, parent: str, prompt_text: str, response_text: str) -> SampledDocument:
    return _chat_bytes(src, parent, prompt_text.encode("utf-8", errors="replace") or b"User:\n",
                       response_text.encode("utf-8", errors="replace") or b"\n")


def _chat_bytes(src, parent: str, p_bytes: bytes, r_bytes: bytes) -> SampledDocument:
    writer = ccctok.stream_writer()
    writer.begin_enclosure(bit_width=8, meta=b"CHAT")
    writer.write_bytes(p_bytes)
    cut = writer.size
    writer.write_bytes(r_bytes)
    writer.end_enclosure()
    return SampledDocument(parent, src.src_id, src.name, "chat", writer.bytes(), len(p_bytes) + len(r_bytes), True, cut)


def _sample_sectioned_articles(cfg, src: IndexedCorpusSource, split: str, counter: int, is_chat: bool) -> SampledDocument:
    parts = _sample_tsv_line_o1(Path(src.index_tsv), split, splitmix64(counter))
    doc_id, off_s, blen_s = parts[1], parts[4], parts[5]
    rec = _read_jsonl_record_o1(Path(src.jsonl_path), int(off_s), int(blen_s))
    title, text, sections = str(rec.get("title") or doc_id), str(rec.get("text") or ""), rec.get("sections") or []
    if is_chat:
        if sections:
            heading, body = sections[choose(counter + 1, len(sections))]
            return _chat(src, doc_id, f"User: In {src.subject}, explain the section '{heading}' of the article '{title}'.\nAssistant: ",
                         _slice_text_window(str(body), counter + 2, cfg.max_doc_bytes // 2))
        return _chat(src, doc_id, f"User: Summarize the {src.subject} lore and facts for '{title}'.\nAssistant: ",
                     _slice_text_window(text, counter + 2, cfg.max_doc_bytes // 2))
    return _text(src, doc_id, _slice_text_window(f"# {title}\n\n{text}", counter + 2, cfg.max_doc_bytes))


def _sample_archived_guides(cfg, src: IndexedCorpusSource, split: str, counter: int, is_chat: bool) -> SampledDocument:
    parts = _sample_tsv_line_o1(Path(src.index_tsv).expanduser(), split, splitmix64(counter))
    gen, plat, game_slug, rel = parts[1], parts[2], parts[3], parts[5]
    archive = Path(src.archive_dir).expanduser() / src.archive_pattern.format(gen=re.sub(r"[^0-9]", "", gen) or "1")
    proc = subprocess.run([cfg.binaries.sevenzip, "e", "-so", "-spd", str(archive), rel], capture_output=True, timeout=180, check=True)
    if not proc.stdout:
        raise RuntimeError(f"Failed to read {src.subject} member {rel} from {archive}")
    raw_text = re.sub(r"\n{4,}", "\n\n\n", re.sub(r"\r\n?", "\n", proc.stdout.decode("utf-8", errors="ignore"))).strip()
    game_title = _pretty_game(game_slug)
    plat_label = plat.upper() if len(plat) <= 4 else plat.replace("-", " ").title()
    if is_chat:
        valid = [(pos, h) for pos, h in _extract_guide_headings(raw_text) if pos + 200 < len(raw_text)]
        if valid:
            pos, heading = valid[choose(counter + 1, len(valid))]
            return _chat(src, rel, f"User: For the game {game_title} ({plat_label}), walk me through the '{heading}' section.\nAssistant: ",
                         _slice_text_window(raw_text[pos : pos + cfg.max_doc_bytes // 2].strip(), counter + 2, cfg.max_doc_bytes // 2))
        window = _slice_text_window(raw_text, counter + 2, cfg.max_doc_bytes)
        cut = min(max(1, len(window) // 3), len(window) - 1)
        return _chat(src, rel, f"User: Continue this {game_title} ({plat_label}) {src.subject} guide:\n\n{window[:cut]}\nAssistant: ",
                     window[cut:].strip() or window[cut:])
    return _text(src, rel, _slice_text_window(f"=== {game_title} ({plat_label}) ===\n\n{raw_text}", counter + 2, cfg.max_doc_bytes))


def _sample_deletion_debates(cfg, src: IndexedCorpusSource, split: str, counter: int, is_chat: bool) -> SampledDocument:
    index_path, jsonl_path = Path(src.index_tsv).expanduser(), Path(src.jsonl_path).expanduser()
    for attempt in range(512):
        parts = _sample_tsv_line_o1(index_path, None, splitmix64(counter + 10 + attempt))
        rec = _read_jsonl_record_o1(jsonl_path, int(parts[4]), int(parts[5]))
        title = str(rec.get("article_title") or f"AfD #{parts[1]}")
        article = " ".join(title.replace("_", " ").casefold().split())
        if _parent_split(article, cfg.holdout_mod) == split:
            break
    else:
        raise ValueError(f"No {split} article found in {index_path}")
    formatted, spk_map = [], {}
    for i, u in enumerate((rec.get("utterances") or [])[:32]):
        spk = spk_map.setdefault(str(u.get("speaker") or f"anon_{i}"), f"Editor-{len(spk_map) + 1}")
        body = re.sub(r"\s+", " ", str(u.get("text") or "").strip())
        if body:
            formatted.append(f"[{i + 1}] {spk} ({(u.get('type') or 'comment').title()}): {body[:1400]}")
    if is_chat:
        outcome, rationale = str(rec.get("outcome_label") or "").strip(), str(rec.get("outcome_rationale") or "").strip()
        if len(formatted) >= 2:
            si = max(1, min(len(formatted) - 1, len(formatted) // 2))
            verdict = (f"\n\nClosing verdict: {outcome}." + (f" {rationale[:600]}" if rationale else "")) if outcome else ""
            inst = "Provide the deliberation and closing verdict." if outcome else "Continue the deliberation."
            prompt = f"User: {src.subject} Articles for Deletion nomination for '{title}':\n\n{_slice_text_window('\n\n'.join(formatted[:si]), counter + 2, cfg.max_doc_bytes // 2)}\n\n{inst}\nAssistant: "
            return _chat(src, article, prompt, _slice_text_window("\n\n".join(formatted[si:]), counter + 3, max(1, cfg.max_doc_bytes // 2 - len(verdict.encode()))) + verdict)
        doc_text = f"=== {src.subject} AfD: {title} ===\n\n" + "\n\n".join(formatted)
        if outcome:
            doc_text += f"\n\nClosing verdict: {outcome}." + (f" {rationale[:600]}" if rationale else "")
        window = _slice_text_window(doc_text, counter + 2, cfg.max_doc_bytes)
        if len(window) > 1:
            cut = min(max(1, len(window) // 3), len(window) - 1)
            return _chat(src, article, f"User: Continue this {src.subject} Articles for Deletion discussion for '{title}':\n\n{window[:cut]}\nAssistant: ",
                         window[cut:].strip() or window[cut:])
        return _chat(src, article, f"User: Discuss the {src.subject} Articles for Deletion nomination for '{title}'.\nAssistant: ", window or title)
    return _text(src, article, _slice_text_window(f"=== {src.subject} AfD: {title} ===\n\n" + "\n\n".join(formatted), counter + 2, cfg.max_doc_bytes))


def _sample_threaded_posts(cfg, src: IndexedCorpusSource, split: str, counter: int, is_chat: bool) -> SampledDocument:
    parts = _sample_tsv_line_o1(Path(src.index_tsv).expanduser(), split, splitmix64(counter))
    sr, lid, off_s, blen_s = parts[1], parts[2], parts[6], parts[7]
    rec = _read_jsonl_record_o1(Path(src.jsonl_path).expanduser(), int(off_s), int(blen_s))
    sub, comms = rec.get("submission") or {}, rec.get("comments") or []
    title = str(sub.get("title") or f"(submission {lid})")
    selftext = str(sub.get("selftext") or "").strip()
    if selftext in ("[deleted]", "[removed]"):
        selftext = ""
    by_id = {f"t1_{c['id']}": c for c in comms if c.get("id")}
    valid = [c for c in comms if str(c.get("body") or "").strip() not in ("", "[deleted]", "[removed]")]
    if is_chat:
        if valid:
            reply = valid[choose(counter + 1, len(valid))]
            pp = [f"User: r/{sr} | Post: {title}"] + ([selftext[:2400]] if selftext else [])
            if (parent := by_id.get(str(reply.get("parent_id") or ""))) is not None:
                pp.append(f"Parent comment (u/{parent.get('author') or 'anon'}): {str(parent.get('body') or '').strip()[:1600]}")
            return _chat(src, lid, "\n\n".join(pp) + "\nAssistant: ", str(reply.get("body") or "").strip()[: cfg.max_doc_bytes // 2])
        window = _slice_text_window(selftext or title, counter + 2, cfg.max_doc_bytes)
        if len(window) > 1:
            cut = min(max(1, len(window) // 3), len(window) - 1)
            return _chat(src, lid, f"User: Continue this r/{sr} post{f' {title!r}' if selftext else ''}:\n\n{window[:cut]}\nAssistant: ",
                         window[cut:].strip() or window[cut:])
        return _chat(src, lid, f"User: Discuss this r/{sr} post titled '{title}'.\nAssistant: ", window or title)
    lines = [f"=== r/{sr} | {title} ==="] + ([selftext[:3000]] if selftext else []) + [
        f"[c{i + 1}] u/{c.get('author') or 'anon'} (score {c.get('score', 0)}): {re.sub(r'\s+', ' ', str(c.get('body') or '').strip())[:1000]}"
        for i, c in enumerate(valid[:24])
    ]
    return _text(src, lid, _slice_text_window("\n".join(lines), counter + 2, cfg.max_doc_bytes))


def _get_video_duration(cfg, state, path: str) -> float:
    if (cached := state.get(("duration", path))) is not None:
        return cached
    proc = subprocess.run([cfg.binaries.ffprobe, "-v", "error", "-show_entries", "format=duration",
                           "-of", "default=nw=1:nk=1", path], capture_output=True, text=True, timeout=10, check=True)
    dur = float(proc.stdout.strip().splitlines()[0])
    state[("duration", path)] = dur
    return dur


def _video_seek(cfg, state, videos: list[str], draw: int) -> tuple[str, float]:
    path = videos[choose(draw + 1, len(videos))]
    return path, _get_video_duration(cfg, state, path) * (0.05 + 0.87 * choose(draw + 2, 1 << 53) / (1 << 53))


def _videos(src) -> list[str]:
    return sorted({p for pat in src.video_globs for p in glob.iglob(pat) if os.path.isfile(p)})


def _media_partitions(cfg, src):
    parts = {k: ([], [], []) for k in ("train", "holdout")}
    videos = _videos(src)
    parents = {Path(p).name: _parent_split(Path(p).name, cfg.holdout_mod) for p in videos}
    if len(parents) > 1 and len(set(parents.values())) == 1:
        only = next(iter(parents.values()))
        pick = (min if only == "train" else max)(parents, key=lambda n: bytes_sha256(n.encode()))
        parents[pick] = "holdout" if only == "train" else "train"
    for v in videos:
        parts[parents[Path(v).name]][0].append(v)
    derivs = []
    if src.stills_manifest:
        derivs.append((1, _raster_manifest_rows(src.stills_manifest, cfg.base_dir)))
    if src.opus_donor_dir:
        derivs.append((2, _opus_manifest_rows(src.opus_donor_dir, src.opus_media_names, cfg.base_dir)))
    for slot, rows in derivs:
        for i, row in enumerate(rows):
            rec = OctetRecord(f"{src.name}:{slot}:{i:04d}", src.name, *row)
            parts[parents.get(rec.parent_id) or _parent_split(rec.parent_id, cfg.holdout_mod)][slot].append(rec)
    return parts


def _media_inputs(cfg, src, split, state):
    key = ("media", src.name)
    if key not in state:
        with state.get("lock", nullcontext()):
            if key not in state:
                state[key] = _media_partitions(cfg, src)
    videos, stills, tiles = state[key][split]
    avail = src.modalities if videos else tuple(m for m in src.modalities if (m == "image" and stills) or (m == "audio" and tiles))
    return videos, stills, tiles, avail


def _ffmpeg(cfg, path, seek, args, *, packet=None) -> bytes:
    cmd = [cfg.binaries.ffmpeg, "-nostdin", "-loglevel", "error", "-threads", "1"]
    if seek:
        cmd.extend(["-ss", f"{seek:.3f}"])
    return subprocess.run([*cmd, "-i", path, *args, "pipe:1"], input=packet, capture_output=True, check=True, timeout=20).stdout


def _rgb(cfg, path, seek, count, height, width, *, curriculum=False, packet=None) -> torch.Tensor | None:
    scale = f"scale={width}:{height}" + (":flags=bilinear" if curriculum else "")
    raw = _ffmpeg(cfg, path, seek, ["-an", "-sn", "-vframes", str(count),
                  *(["-fps_mode", "passthrough"] if curriculum else []),
                  "-vf", scale, "-f", "rawvideo", "-pix_fmt", "rgb24"], packet=packet)
    size = count * height * width * 3
    return torch.frombuffer(bytearray(raw[:size]), dtype=torch.uint8).view(count, height, width, 3) if len(raw) >= size else None


def _pcm(cfg, path, seek, count, *, stereo=False, packet=None, counter=0) -> torch.Tensor | None:
    sr = cfg.media_audio_sr
    args = ["-vn", "-sn", "-ac", "2" if stereo else "1", "-ar", str(sr), "-f", "f32le" if stereo else "s16le"]
    if packet is None:
        args.extend(["-t", f"{(max(0.5, count / sr + 0.2) if stereo else count / sr + 0.08):.4f}"])
    raw = _ffmpeg(cfg, path, seek, args, packet=packet)
    item_sz = 4 if stereo else 2
    usable = (len(raw) // item_sz) * item_sz
    if usable < count * (2 if stereo else 1) * item_sz:
        return None
    pcm = torch.frombuffer(bytearray(raw[:usable]), dtype=torch.float32 if stereo else torch.int16)
    size = count * (2 if stereo else 1)
    offset = choose(counter, pcm.numel() - size + 1) if packet else 0
    return pcm[offset : offset + size]


def extract_media_clip(cfg, src, *, n_frames=8, height=54, width=96, aud_frames=8,
                       aud_samples=512, seek_s=30.0, video_index=0) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    videos = _videos(src)
    if not 0 <= video_index < len(videos):
        return None, None
    path, motion, audio = videos[video_index], None, None
    try:
        if (rgb := _rgb(cfg, path, seek_s, n_frames, height, width)) is not None:
            motion = rgb.to(torch.float64) / 255.0
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        if (pcm := _pcm(cfg, path, seek_s, aud_frames * aud_samples, stereo=True)) is not None:
            audio = pcm.to(torch.float64).reshape(aud_frames, aud_samples, 2)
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
                    parent, frames = still.parent_id, _rgb(cfg, "pipe:0", 0, 1, size, size, curriculum=True, packet=still.read_bytes())
                elif videos:
                    path, seek = _video_seek(cfg, state, videos, draw)
                    parent, frames = Path(path).name, _rgb(cfg, path, seek, 8 if motion else 1, size, size, curriculum=True)
                else:
                    break
                if frames is None:
                    continue
                shift = cfg.media_motion_quant_shift if motion else cfg.media_image_quant_shift
                deadzone = cfg.media_motion_deadzone if motion else 0
                progressive = not motion and not is_chat and choose(draw + 3, 1 << 53) < cfg.image_bitplane_prob * (1 << 53)
                wire, cut, nonempty = encode_cc01_field(
                    frames, arrival_window=8 if motion else 1, quant_shift=shift, deadzone=deadzone, ycocg=True,
                    progressive_bitplanes=progressive, release_fraction=cfg.coarse_stage_fraction if is_chat else -1.0,
                    chirplet=motion, chirp_rate_idx=1,
                )
                raw_bytes = frames.numel()
            case "audio":
                if tiles and (not videos or choose(draw, 100) < 45):
                    tile = tiles[choose(draw + 1, len(tiles))]
                    parent, pcm = tile.parent_id, _pcm(cfg, "pipe:0", 0, cfg.media_audio_samples, packet=tile.read_bytes(), counter=draw + 2)
                elif videos:
                    path, seek = _video_seek(cfg, state, videos, draw)
                    tr = opus_reference_transcode_pcm(
                        Path(path), "", MuxReencodeConfig(audio_opus_bitrate_bps=24000, audio_sample_rate=cfg.media_audio_sr, ffmpeg_bin=cfg.binaries.ffmpeg),
                        max_duration_s=max(0.5, cfg.media_audio_samples / float(cfg.media_audio_sr) + 0.1), seek_s=seek,
                    )
                    parent, pcm = Path(path).name, (tr[0][:cfg.media_audio_samples, 0] if (tr is not None and int(tr[0].shape[0]) >= cfg.media_audio_samples) else None)
                else:
                    break
                if pcm is None:
                    continue
                afield, _ = window_ola_analysis(pcm.reshape(-1, 1), window=32, arrival_windows=64)
                wire, cut, nonempty = encode_cc01_field(
                    afield, s_rank=1, time_base=(1, cfg.media_audio_sr), arrival_window=32,
                    quant_shift=max(0, min(3, cfg.media_audio_quant_shift - 4)), deadzone=cfg.media_audio_deadzone,
                    release_fraction=cfg.coarse_stage_fraction if is_chat else -1.0,
                    chirplet=True, chirp_rate_idx=1, windowed_ola=True,
                )
                raw_bytes = pcm.numel() * pcm.element_size()
                )
                raw_bytes = pcm.numel() * pcm.element_size()
            case _: raise ValueError(f"Unknown modality {modality}")
        if cfg.require_nonempty_media and not nonempty:
            continue
        return SampledDocument(parent, src.src_id, src.name, modality, wire, raw_bytes, is_chat, cut)
    raise RuntimeError(f"No {modality} observation for {src.name} {split}")


def _sample_live_archive(cfg, src: IndexedCorpusSource, split: str, counter: int, is_chat: bool, modality: str | None, state) -> SampledDocument:
    adir = Path(src.archive_dir or cfg.base_dir).expanduser().resolve()
    tsv = Path(src.index_tsv).expanduser() if src.index_tsv else (adir / ("index/originals/sources.tsv" if src.kind in ("gif_fields", "field_tapes") else "actions.tsv"))
    rf, want_mod = (cfg.coarse_stage_fraction if is_chat else -1.0), modality
    wkey = ("works_map", str(adir))
    if src.kind not in ("gif_fields", "field_tapes") and wkey not in state:
        with state.get("lock", nullcontext()):
            if wkey not in state:
                wm: dict[str, tuple[Path, int, int, str]] = {}
                for w_tsv in sorted((adir / "index").rglob("works.tsv")) if (adir / "index").is_dir() else ():
                    sbin = w_tsv.with_name("spans.bin")
                    with w_tsv.open("r", encoding="utf-8", errors="replace") as wf:
                        for ln in wf:
                            c = ln.rstrip("\r\n").split("\t")
                            if len(c) >= 6 and c[4].isdecimal() and c[5].isdecimal():
                                wm[c[0]] = (sbin, int(c[4]), int(c[5]), c[3])
                state[wkey] = wm
    ikey = ("live_offs", src.name)
    if ikey not in state:
        with state.get("lock", nullcontext()):
            if ikey not in state:
                offs_m = {s: {m: array("Q") for m in src.modalities} for s in ("train", "holdout")}
                with tsv.open("rb") as tf:
                    tf.readline()
                    while True:
                        o0 = tf.tell(); raw_ln = tf.readline()
                        if not raw_ln:
                            break
                        c = raw_ln.decode("utf-8", errors="replace").rstrip("\r\n").split("\t")
                        if src.kind in ("gif_fields", "field_tapes"):
                            if len(c) >= 2 and c[1] in ("gif-still", "gif-animated") and (adir / c[0]).is_file():
                                rmod = "motion" if c[1] == "gif-animated" else "image"
                                if rmod in offs_m["train"]:
                                    offs_m[_parent_split(c[0], cfg.holdout_mod)][rmod].append(o0)
                        elif len(c) >= 10 and (not src.observation or c[3] == src.observation) and c[2] in offs_m["train"]:
                            ok_r = (c[3] == "field" and (adir / c[1]).is_file()) or (c[0].startswith("page/") and (adir / "pack/archive/data/mspa.json").is_file()) or (adir / c[0]).is_file() or (c[6] == "0" and (adir / c[5]).is_file())
                            if ok_r:
                                offs_m[_parent_split(c[1], cfg.holdout_mod)][c[2]].append(o0)
                state[ikey] = offs_m
    sp_offs = state[ikey][split]
    avail = tuple(m for m in src.modalities if len(sp_offs.get(m, ())))
    mod = want_mod if (want_mod and len(sp_offs.get(want_mod, ()))) else avail[choose(counter, len(avail))]
    arr_o = sp_offs[mod]; row_off = arr_o[choose(counter + 1, len(arr_o))]
    with tsv.open("rb") as tf:
        tf.seek(row_off); c = tf.readline().decode("utf-8", errors="replace").rstrip("\r\n").split("\t")
    kind_t = parent_id = loc = ""; extra = None
    if src.kind in ("gif_fields", "field_tapes"):
        kind_t, parent_id, loc = "gif", c[0], c[0]
    elif c[3] == "field":
        kind_t, parent_id, loc = "gif", c[1], c[1]
    elif c[0].startswith("page/"):
        _, pid, fld = (c[0].split("/", 2) + ["content"])[:3]
        kind_t, parent_id, loc, extra = "mspa", c[1], pid, fld
    elif (adir / c[0]).is_file():
        kind_t, parent_id, loc, extra = "file", c[1], c[0], state[wkey].get(c[0])
    else:
        cut_b = int(c[13].split(",")[0].split("/")[1]) if len(c) > 13 and "/" in c[13] else 0
        kind_t, parent_id, loc, extra = "u16", c[1], c[5], (int(c[7]), int(c[8]), int(c[4]), cut_b)
    if kind_t == "gif":
        raw = (adir / loc).read_bytes()
        from .fused_views import tokenize_gif_field_fused
        res = tokenize_gif_field_fused(raw, arrival_window=16, release_fraction=rf)
        wire, cut = res if isinstance(res, tuple) else (res, 0)
        return SampledDocument(parent_id, src.src_id, src.name, mod, wire, len(raw), is_chat, cut)
    if kind_t == "mspa":
        mkey = ("mspa_offsets", str(adir))
        mspa_p = adir / "pack/archive/data/mspa.json"
        if mkey not in state:
            with state.get("lock", nullcontext()):
                if mkey not in state:
                    raw_j = mspa_p.read_bytes(); idx_m, depth, beg, k_s, pos_j, n_j = {}, 0, 0, "", 0, len(raw_j)
                    while pos_j < n_j:
                        ch_b = raw_j[pos_j]
                        if ch_b == 34:
                            s0 = pos_j; pos_j += 1
                            while pos_j < n_j and raw_j[pos_j] != 34:
                                pos_j += 2 if raw_j[pos_j] == 92 else 1
                            if depth == 2:
                                beg, k_s = s0, raw_j[s0 + 1:pos_j].decode("utf-8", errors="ignore")
                        elif ch_b == 123:
                            depth += 1
                        elif ch_b == 125:
                            if depth == 3:
                                idx_m[k_s] = (beg, pos_j + 1)
                            elif depth == 2:
                                break
                            depth -= 1
                        pos_j += 1
                    state[mkey] = idx_m
        span_j = state[mkey].get(loc)
        with mspa_p.open("rb") as jf:
            jf.seek(span_j[0] if span_j else 0)
            obj_b = b"{" + jf.read((span_j[1] - span_j[0]) if span_j else 0) + b"}"
        rec_j = (literal_json_loads(obj_b).get(loc) or {}) if span_j else {}
        txt = str(rec_j.get(extra, ""))
        return _chat(src, parent_id, f"User: Page {loc} ({extra}):\nAssistant: ", txt) if is_chat else _text(src, parent_id, txt)
    if kind_t == "u16":
        id_off, id_cnt, src_b, cut_b = extra
        with (adir / loc).open("rb") as f:
            f.seek(id_off * 2); ids_b = f.read(id_cnt * 2)
        ccv_p = next((p for p in (adir / (src.subject or "clodtok-768.ccv"), REPO_ROOT / "cmux-assets/main/closure-atlas/ccc/ccctok-clodtok/clodtok-768.ccv") if p.is_file()))
        wire = clodtok.detokenize_ids(ids_b, ccv_p.read_bytes()).wire
        return SampledDocument(parent_id, src.src_id, src.name, mod, wire, src_b, is_chat, cut_b if is_chat else 0)
    raw = (adir / loc).read_bytes()
    if loc.endswith(".pk01"):
        wire = _read_pk01_wire(raw)
        return SampledDocument(parent_id, src.src_id, src.name, mod, wire, len(raw), is_chat, max(1, len(wire) // 3) if is_chat else 0)
    if extra is not None:
        sbin, sp_first, sp_cnt, mode_s = extra
        if sp_cnt > 0 and sbin.is_file():
            with sbin.open("rb") as sf:
                sf.seek(sp_first * 16); buf = sf.read(sp_cnt * 16)
            spans, st = [], 0
            for k in range(0, len(buf), 16):
                end_b, par_u, role_u = struct.unpack_from("<QII", buf, k)
                spans.append((st, end_b, -1 if par_u == 0xFFFFFFFF else par_u, role_u)); st = end_b
            wire = ccctok.tokenize_spans(raw, spans, fourcc("SPAN"), retain_tags=True)
            return SampledDocument(parent_id, src.src_id, src.name, mod, wire, len(raw), is_chat, max(1, len(wire) // 3) if is_chat else 0)
        if mode_s == "text":
            return _chat_bytes(src, parent_id, raw[:max(1, len(raw) // 3)], raw[max(1, len(raw) // 3):]) if is_chat else SampledDocument(parent_id, src.src_id, src.name, mod, ccctok.tokenize(raw, kind_tag=FOURCC_TEXT), len(raw), False, 0)
    return _chat_bytes(src, parent_id, raw[:max(1, len(raw) // 3)], raw[max(1, len(raw) // 3):]) if is_chat else SampledDocument(parent_id, src.src_id, src.name, mod, ccctok.tokenize(raw), len(raw), False, 0)


def _read_pk01_wire(raw: bytes) -> bytes:
    pos, n, spans, pay = 4, len(raw), [], bytearray(b"PK01")
    rv = lambda p: ccctok.decode_varint_buf(raw, p)
    nb_s, pos = rv(pos); pay.extend(raw[4:pos]); spans.append((0, len(pay), -1, fourcc("MUX ")))
    for _ in range(max(0, nb_s)):
        s0 = len(pay)
        for idx_f in range(9):
            v, p2 = rv(pos); pay.extend(raw[pos:p2]); pos = p2
            if idx_f == 1:
                pay.extend(raw[pos:pos + v]); pos += v
        ext_sz = v; spans.append((s0, len(pay), 0, fourcc("STRM"))); st_id = len(spans) - 1
        if ext_sz > 0:
            p0 = len(pay); pay.extend(raw[pos:pos + ext_sz]); pos += ext_sz; spans.append((p0, len(pay), st_id, fourcc("INIT")))
    while pos < n:
        t0 = len(pay); vals = []
        for _ in range(7):
            v, p2 = rv(pos)
            if v < 0:
                return ccctok.tokenize(raw)
            pay.extend(raw[pos:p2]); pos = p2; vals.append(v)
        flg_p, n_sd, pkt_sz = vals[4], vals[5], vals[6]
        spans.append((t0, len(pay), 0, fourcc("TICK"))); tk_id = len(spans) - 1
        for _ in range(n_sd):
            sd0 = len(pay); _, p2 = rv(pos); sd_sz, p3 = rv(p2); pay.extend(raw[pos:p3 + max(0, sd_sz)]); pos = p3 + max(0, sd_sz)
            spans.append((sd0, len(pay), tk_id, fourcc("SIDE")))
        pk0 = len(pay); pay.extend(raw[pos:pos + pkt_sz]); pos += pkt_sz
        spans.append((pk0, len(pay), tk_id, fourcc("VIDK" if (flg_p & 1) else "VIDP")))
    return ccctok.tokenize_spans(bytes(pay), spans, fourcc("SPAN"), retain_tags=True)


def has_split(cfg, src, split, state, modality=None) -> bool:
    match src:
        case IndexedCorpusSource(kind="field_tapes" | "gif_fields" | "action_tapes"):
            adir = Path(src.archive_dir or cfg.base_dir).expanduser().resolve()
            tsv = Path(src.index_tsv).expanduser() if src.index_tsv else (adir / ("index/originals/sources.tsv" if src.kind in ("gif_fields", "field_tapes") else "actions.tsv"))
            return tsv.is_file() and (modality is None or modality in src.modalities)
        case IndexedCorpusSource(kind="media"):
            available = _media_inputs(cfg, src, split, state)[3]
            return bool(available) if modality is None else modality in available
        case IndexedCorpusSource():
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
                state[key] = {s: tuple(r) for s, r in rows.items()}
    return state[key][split]


def source_record(cfg, src, counter, state, split=None) -> OctetRecord:
    if split is None:
        with state.get("lock", nullcontext()):
            records = source_records(cfg.sources, cfg.base_dir, src.name, state)
    else:
        records = _split_records(cfg, src, split, state)
    if not records:
        raise ValueError(f"No finite records for {src.name} with split={split}")
    return records[choose(counter, len(records))]


def sample_source_document(cfg, src, split, counter, is_chat, modality, state_cache) -> SampledDocument:
    match src:
        case IndexedCorpusSource(kind="field_tapes" | "gif_fields" | "action_tapes"):
            return _sample_live_archive(cfg, src, split, counter, is_chat, modality, state_cache)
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
        case _:
            rec = source_record(cfg, src, counter, state_cache, split)
    raw = rec.read_bytes()
    wire, det_mod = mux_reencode_octets(raw, rec.name, release_fraction=cfg.coarse_stage_fraction if is_chat else -1.0)
    if is_chat and det_mod == "text":
        cut = max(1, len(raw) // 3)
        return _chat_bytes(src, rec.parent_id, raw[:cut], raw[cut:])
    cut_b = max(1, int(len(wire) * cfg.coarse_stage_fraction)) if is_chat else 0
    return SampledDocument(rec.parent_id, src.src_id, src.name, modality or (det_mod if det_mod in src.modalities else src.modalities[0]), wire, len(raw), is_chat, cut_b)
