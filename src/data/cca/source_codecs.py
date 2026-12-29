"""Source declarations and byte codecs for the live CCA corpus (pure torch)."""
from __future__ import annotations

from array import array
from collections.abc import Mapping
from contextlib import closing, nullcontext
import fnmatch
import glob
import gzip
from heapq import nsmallest
from itertools import islice
import mimetypes
import mmap
import os
from pathlib import Path
import re
import sqlite3
import struct
import subprocess
import tomllib
from typing import NamedTuple
import zlib

import torch

from src.artifact_publication import bytes_sha256, canonical_json_dumps
from src.literal_json import literal_json_loads

from ..header import ccctok, clodtok
from ..ccctok import encode_cc01_field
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


def decode_nd_media_field(raw: bytes, ext: str):
    from .fused_views import FieldSpec
    if ext in ("png", "jpg", "jpeg") and len(raw) >= 24:
        if ext == "png":
            if raw[:8] != b"\x89PNG\r\n\x1a\n" or b"acTL" in raw[:256]:
                return None
            w0, h0 = struct.unpack_from(">II", raw, 16)
            if w0 == 0 or h0 == 0 or ((w0 + 31) >> 5) * ((h0 + 31) >> 5) > 6912:
                return None
        elif raw[:2] != b"\xff\xd8":
            return None
        try:
            from torchvision.io import decode_image
            img = decode_image(torch.frombuffer(bytearray(raw), dtype=torch.uint8))
        except Exception:
            return None
        if img.ndim != 3:
            return None
        c, h, w = int(img.shape[0]), int(img.shape[1]), int(img.shape[2])
        if c not in (1, 2, 3, 4) or h <= 0 or w <= 0 or ((w + 31) >> 5) * ((h + 31) >> 5) > 6912 or (3 * h * w * c) // 4 > 16_000_000:
            return None
        return FieldSpec(img.permute(1, 2, 0).unsqueeze(0), 2, (1, 1), 1, 0, 0, c >= 3, -1.0)
    if ext == "wav" and len(raw) >= 44 and raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
        pos, n, afmt, nch, sr, bps, d_off, d_len = 12, len(raw), 0, 0, 16000, 0, 0, 0
        while pos + 8 <= n:
            cid, csz = raw[pos:pos + 4], struct.unpack_from("<I", raw, pos + 4)[0]; pos += 8
            if cid == b"fmt " and csz >= 16 and pos + 16 <= n:
                afmt, nch, sr, _, _, bps = struct.unpack_from("<HHIIHH", raw, pos)
            elif cid == b"data":
                d_off, d_len = pos, min(csz, n - pos); break
            pos += csz + (csz & 1)
        if afmt == 1 and nch in (1, 2) and bps in (8, 16) and d_len > 0:
            ns = d_len // ((bps >> 3) * nch)
            if 0 < ns and ((ns + 1023) >> 10) <= 6912:
                nb = ns * (bps >> 3) * nch
                pcm = (torch.frombuffer(bytearray(raw[d_off:d_off + nb]), dtype=torch.int16) if bps == 16 else (torch.frombuffer(bytearray(raw[d_off:d_off + nb]), dtype=torch.uint8).to(torch.int16) - 128)).reshape(1, ns, nch)
                return FieldSpec(pcm, 1, (1, max(1, min(65535, sr))), 1, 0, 0, False, -1.0)
    return None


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
                    parent, frames = Path(path).name, _rgb(cfg, path, seek, 2 if motion else 1, size, size, curriculum=True)
                else:
                    break
                if frames is None:
                    continue
                shift = cfg.media_motion_quant_shift if motion else cfg.media_image_quant_shift
                deadzone = cfg.media_motion_deadzone if motion else 0
                progressive = not motion and not is_chat and choose(draw + 3, 1 << 53) < cfg.image_bitplane_prob * (1 << 53)
                wire, cut, nonempty = encode_cc01_field(
                    frames, arrival_window=2 if motion else 1, quant_shift=shift, deadzone=deadzone,
                    progressive_bitplanes=progressive, release_fraction=cfg.coarse_stage_fraction if is_chat else -1.0,
                )
                raw_bytes = frames[-1].numel()
            case "audio":
                if tiles and (not videos or choose(draw, 100) < 45):
                    tile = tiles[choose(draw + 1, len(tiles))]
                    parent, pcm = tile.parent_id, _pcm(cfg, "pipe:0", 0, cfg.media_audio_samples, packet=tile.read_bytes(), counter=draw + 2)
                elif videos:
                    path, seek = _video_seek(cfg, state, videos, draw)
                    parent, pcm = Path(path).name, _pcm(cfg, path, seek, cfg.media_audio_samples)
                else:
                    break
                if pcm is None:
                    continue
                wire, cut, nonempty = encode_cc01_field(
                    pcm.reshape(1, -1, 1), s_rank=1, time_base=(1, cfg.media_audio_sr), arrival_window=1,
                    quant_shift=cfg.media_audio_quant_shift, deadzone=cfg.media_audio_deadzone,
                    release_fraction=cfg.coarse_stage_fraction if is_chat else -1.0,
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
    if is_chat:
        cut = max(1, len(raw) // 3)
        return _chat_bytes(src, rec.parent_id, raw[:cut], raw[cut:])
    return SampledDocument(rec.parent_id, src.src_id, src.name, modality or src.modalities[0], ccctok.tokenize(raw), len(raw), False, 0)
