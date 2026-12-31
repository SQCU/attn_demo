"""Pure backing stores (Folder/ZIP/Parquet/SlabDB/UHC) and async muxed corpus retokenizers."""
from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
import fnmatch
import gzip
from heapq import nsmallest
from itertools import islice
import json
import mimetypes
import os
from pathlib import Path
import re
import resource
import struct
import time
from typing import NamedTuple
import zlib

from src.literal_json import literal_json_loads

from ..ccctok import (
    DeclaredClosure,
    decode_varint_buf,
    encode_varint,
    tokenize,
    zigzag_decode,
)
from .slab_db import (
    ParquetLazySlice,
    ParquetOctetShard,
    SlabSlice,
    _ParquetPageSpec,
    _cached_ro_fd,
    pread_file_slice,
    query_memory_db_records,
)
from .source_codecs import (
    DEFAULT_MUX_REENCODE_CONFIG,
    FOURCC_BYTE,
    FOURCC_TEXT,
    MuxReencodeConfig,
    _TEXT_EXTS,
    audio_chirplet_closure,
    classify_stream_kind,
    decode_homestuck_markup,
    decode_nd_media_field,
    encode_homestuck_markup,
    fits_top_haar_sram,
    swf_mux_closure,
    timeseries_chirplet_closure,
    video_mux_closure,
)

_IMG_SRC_RE = re.compile(rb'<img [^<>]*?\bsrc="([^"]+)"')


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
    parent_column: str = "parent_id"
    raw_bytes_column: str = "raw_bytes"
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


SourceSpec = IndexedCorpusSource | FolderSource | ParquetSource | MemoryDBSource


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
    backing: FileSlice | ParquetLazySlice | SlabSlice | bytes
    parent_id: str = ""
    raw_bytes: int = 0

    def read_bytes(self) -> bytes:
        match self.backing:
            case bytes() as raw:
                return raw
            case SlabSlice() as sl:
                return sl.read_bytes()
            case ParquetLazySlice() as psl:
                return psl.read_bytes()
            case FileSlice(path, offset, compressed, deflate_bytes):
                return pread_file_slice(path, offset, self.byte_length, deflate_bytes, compressed)


def resolve_store_path(base: Path, name: str | Path) -> Path:
    return (base / Path(name).expanduser()).resolve()


def _compact_buf(buf: bytes | memoryview, pos: int = 0, tag: int = 12):
    match tag:
        case 1 | 2:
            return tag == 1, pos
        case 3:
            return buf[pos], pos + 1
        case 4 | 5 | 6:
            v, pos = decode_varint_buf(buf, pos)
            if v < 0:
                raise ValueError("Invalid compact varint")
            return zigzag_decode(v), pos
        case 7:
            return struct.unpack_from("<d", buf, pos)[0], pos + 8
        case 8:
            ln, pos = decode_varint_buf(buf, pos)
            if ln < 0:
                raise ValueError("Invalid compact binary length")
            return bytes(buf[pos:pos + ln]), pos + ln
        case 9 | 10:
            n, elem = divmod(buf[pos], 16)
            pos += 1
            if n == 15:
                n, pos = decode_varint_buf(buf, pos)
            items = []
            for _ in range(n):
                it, pos = _compact_buf(buf, pos, elem)
                items.append(it)
            return items, pos
        case 11:
            n, pos = decode_varint_buf(buf, pos)
            if not n:
                return {}, pos
            k_t, v_t = divmod(buf[pos], 16)
            pos += 1
            out = {}
            for _ in range(n):
                k, pos = _compact_buf(buf, pos, k_t)
                v, pos = _compact_buf(buf, pos, v_t)
                out[k] = v
            return out, pos
        case 12:
            fields, last = {}, 0
            while pos < len(buf):
                header = buf[pos]
                pos += 1
                if header == 0:
                    break
                delta, kind = divmod(header, 16)
                if delta:
                    last += delta
                else:
                    last, pos = _compact_buf(buf, pos, 4)
                fields[last], pos = _compact_buf(buf, pos, kind)
            return fields, pos
        case _:
            raise ValueError(f"Unknown compact type {tag}")


def _field_bytes(*fields) -> bytes:
    out, last = bytearray(), 0
    for number, kind, value in fields:
        out.append(((number - last) << 4) | kind)
        last = number
        match kind:
            case 5 | 6:
                out.extend(encode_varint(value << 1))
            case 8:
                out.extend(encode_varint(len(value)) + value)
            case 9:
                elem, items = value
                out.append((min(15, len(items)) << 4) | elem)
                if len(items) >= 15:
                    out.extend(encode_varint(len(items)))
                out.extend(b"".join(items))
            case 12:
                out.extend(value)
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
        meta = _field_bytes(
            (1, 5, 6), (2, 9, (5, [b"\0"])), (3, 9, (8, [encode_varint(len(key)) + key])),
            (4, 5, 2 if compress else 0), (5, 6, count), (6, 6, size),
            (7, 6, len(data) - offset), (9, 6, offset),
        )
        chunks.append(_field_bytes((2, 6, offset), (3, 12, meta)))
    footer = _field_bytes(
        (1, 5, 1), (2, 9, (12, schema)), (3, 6, count),
        (4, 9, (12, [_field_bytes((1, 9, (12, chunks)), (2, 6, total), (3, 6, count))])),
        (6, 8, b"cca3"),
    )
    return bytes(data + footer + struct.pack("<I", len(footer)) + b"PAR1")


def _parquet_rows(path: Path, columns, lazy: str | None = None):
    """Zero-seek `os.pread` PAR1 reader with lazy MAP_SHARED page caching for `lazy` octet columns."""
    fd = _cached_ro_fd(path)
    file_sz = os.fstat(fd).st_size
    if file_sz < 12 or os.pread(fd, 4, 0) != b"PAR1":
        raise ValueError(f"{path}: bad PAR1 magic")
    f_size, magic = struct.unpack("<I4s", os.pread(fd, 8, file_sz - 8))
    if magic != b"PAR1" or file_sz < 12 + f_size:
        raise ValueError(f"{path}: bad PAR1 footer")
    footer_buf = os.pread(fd, f_size, file_sz - 8 - f_size)
    footer, _ = _compact_buf(footer_buf, 0, 12)
    unpack_u32 = struct.Struct("<I").unpack_from

    for group in footer[4]:
        n_rows = int(group[3])
        values: dict[str, list] = {}
        for chunk in group[1]:
            meta = chunk[3]
            key = meta[3][-1].decode()
            if key not in columns:
                continue
            if meta[1] != 6 or meta[4] not in (0, 2):
                raise ValueError("Expected uncompressed or GZIP byte arrays")
            is_gz = meta[4] == 2
            cur_off = int(meta[9])
            if key == lazy:
                # Index page descriptors ONLY: zero payload decompression or disk read at open time!
                page_specs: list[_ParquetPageSpec] = []
                seen = 0
                while seen < n_rows:
                    hdr_probe = os.pread(fd, min(64, file_sz - cur_off), cur_off)
                    header, hdr_len = _compact_buf(hdr_probe, 0, 12)
                    if header[1] != 0 or header[5][2] != 0:
                        raise ValueError("Expected a PLAIN data page")
                    uncomp_sz, comp_sz, page_rows = int(header[2]), int(header[3]), int(header[5][1])
                    data_off = cur_off + hdr_len
                    page_specs.append(_ParquetPageSpec(data_off, comp_sz, uncomp_sz, page_rows, is_gz))
                    seen += page_rows
                    cur_off = data_off + comp_sz
                shard = ParquetOctetShard(path, tuple(page_specs))
                values[key] = [(ParquetLazySlice(shard, r_i), 0) for r_i in range(n_rows)]
            else:
                col: list[bytes] = []
                values[key] = col
                while len(col) < n_rows:
                    hdr_probe = os.pread(fd, min(64, file_sz - cur_off), cur_off)
                    header, hdr_len = _compact_buf(hdr_probe, 0, 12)
                    if header[1] != 0 or header[5][2] != 0:
                        raise ValueError("Expected a PLAIN data page")
                    comp_sz, page_rows = int(header[3]), int(header[5][1])
                    data_off = cur_off + hdr_len
                    raw_page = os.pread(fd, comp_sz, data_off)
                    plain = zlib.decompress(raw_page, 16 + zlib.MAX_WBITS) if is_gz else raw_page
                    p_pos = 0
                    for _ in range(page_rows):
                        ln = unpack_u32(plain, p_pos)[0]
                        p_pos += 4
                        col.append(plain[p_pos:p_pos + ln])
                        p_pos += ln
                    cur_off = data_off + comp_sz
        for i in range(n_rows):
            yield {k: col[i] for k, col in values.items()}


def _mime(name: str, ov: str = "") -> str:
    return ov or mimetypes.guess_type(name)[0] or {
        ".md": "text/markdown", ".f32": "audio/x-raw-f32le", ".mpg": "video/mpeg",
        ".mp4": "video/mp4", ".mp3": "audio/mpeg", ".bc": "application/x-llvm-bc",
    }.get(Path(name).suffix.lower(), "application/octet-stream")


def raster_manifest_rows(manifest: str, base: Path):
    path = resolve_store_path(base, manifest)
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


def opus_manifest_rows(manifest: str, media_names: tuple[str, ...], base: Path):
    path = resolve_store_path(base, manifest)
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
    fd = _cached_ro_fd(zip_path)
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
            pos = nxt
            continue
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
                    csz = usz = max(0, sz - d0)
                    pos, trunc = sz, True
                    break
                tail = os.pread(fd, min(26, sz - dd), dd)
                _, cs32, us32 = struct.unpack_from("<III", tail, 4)
                if cs32 == dd - d0 and (len(tail) == 16 or tail[16:18] == b"PK"):
                    csz, usz, pos = cs32, us32, dd + 16
                    break
                if len(tail) >= 24:
                    _, cs64, us64 = struct.unpack_from("<IQQ", tail, 4)
                    if cs64 == dd - d0 and (len(tail) == 24 or tail[24:26] == b"PK"):
                        csz, usz, pos = cs64, us64, dd + 24
                        break
                q = dd + 1
        else:
            pos = d0 + csz
        if not nm.endswith("/") and (comp == 0 or (comp == 8 and not trunc)) and d0 + csz <= sz:
            yield nm, usz if comp == 8 else csz, FileSlice(zip_path, d0, None, csz if comp == 8 else 0)


def _folder_rows(src: FolderSource, base: Path):
    root = resolve_store_path(base, src.root)
    patterns = tuple(p.lower() for p in src.select)
    if root.is_file() and root.suffix.lower() == ".zip":
        matched = (
            (Path(nm).name, f"zip://{root}#{nm}", _mime(nm, src.mime), usz, sl, nm)
            for nm, usz, sl in iter_zip_stream_slices(root)
            if any(fnmatch.fnmatchcase(Path(nm).name.lower(), p) or fnmatch.fnmatchcase(nm.lower(), p) for p in patterns)
        )
        yield from (islice(matched, src.limit) if src.limit else matched)
        return
    files = root.rglob("*") if src.recursive else root.glob("*")
    selected = (
        f for f in files
        if f.is_file() and any(
            fnmatch.fnmatchcase(f.name.lower(), p) or fnmatch.fnmatchcase(f.relative_to(root).as_posix().lower(), p)
            for p in patterns
        )
    )
    for file in nsmallest(src.limit, selected) if src.limit else sorted(selected):
        sz = file.stat().st_size
        yield file.name, str(file), _mime(file.name, src.mime), sz, FileSlice(file), file.name, sz


def _source_rows(src, specs, base, state):
    match src:
        case FolderSource():
            yield from _folder_rows(src, base)
        case ParquetSource():
            cols = (src.name_column, src.mime_column, src.octet_column, src.parent_column, src.raw_bytes_column, "byte_length")
            for path in (resolve_store_path(base, p) for p in src.paths):
                if path.exists():
                    for i, row in enumerate(_parquet_rows(path, cols, src.octet_column)):
                        name = row.get(src.name_column, f"r{i}".encode()).decode(errors="replace")
                        mime = row.get(src.mime_column, b"").decode(errors="replace")
                        parent = row[src.parent_column].decode(errors="replace") if src.parent_column in row else name
                        span, hint_len = row[src.octet_column]
                        rb = row.get(src.raw_bytes_column, b"")
                        raw_sz = struct.unpack("<Q", rb)[0] if len(rb) == 8 else (int(rb.decode()) if rb.isdigit() else hint_len)
                        bl_b = row.get("byte_length", b"")
                        bl_sz = struct.unpack("<Q", bl_b)[0] if len(bl_b) == 8 else (hint_len or raw_sz)
                        yield name, f"parquet://{path}#{i}", _mime(name, mime), bl_sz, span, parent, raw_sz
        case MemoryDBSource():
            inputs = (rec for name in src.ingest_sources for rec in source_records(specs, base, name, state))
            yield from query_memory_db_records(src, inputs, _mime)
        case IndexedCorpusSource():
            return


def source_records(specs, base, name, state):
    key = ("records", name)
    if key not in state:
        src = next(s for s in specs if s.name == name)
        rows = _source_rows(src, specs, base, state)
        state[key] = tuple(
            OctetRecord(f"{name}:{i:04d}", name, *row)
            for i, row in enumerate(islice(rows, getattr(src, "limit", 0) or None))
        )
    return state[key]


def collect_source_records(specs, base_dir, *, state_cache=None) -> tuple[OctetRecord, ...]:
    state = {} if state_cache is None else state_cache
    return tuple(rec for src in specs for rec in source_records(specs, base_dir, src.name, state))


def _norm_uhc_ref(uri: str) -> str:
    for pfx in ("http://www.mspaintadventures.com/", "http://mspaintadventures.com/", "assets://", "/"):
        if uri.startswith(pfx):
            uri = uri[len(pfx):]
            break
    return uri.replace("/Sfiles/", "/")


def load_uhc_story_index(pack_or_mspa: Path) -> tuple[Path, Path, dict[str, tuple[int, int]], tuple[str, ...]]:
    """Index mspa.json page byte spans in O(N) without retaining parsed JSON objects in RAM."""
    mspa_path = pack_or_mspa if pack_or_mspa.is_file() else (pack_or_mspa / "archive/data/mspa.json")
    pack_root = mspa_path.parents[2] if mspa_path.parent.name == "data" else mspa_path.parent
    raw = mspa_path.read_bytes()
    idx_m: dict[str, tuple[int, int]] = {}
    depth, beg, k_s, pos, n = 0, 0, "", 0, len(raw)
    while pos < n:
        ch = raw[pos]
        if ch == 34:
            s0 = pos
            pos += 1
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
    del raw
    candidates = [
        f"{p:06d}"
        for rng in ((1901, 4298), (4300, 4937), (4939, 4987), (4989, 9801), (9805, 10030))
        for p in range(rng[0], rng[1] + 1)
    ] + ["darkcage", "darkcage2", "pony", "pony2"]
    present = tuple(pid for pid in candidates if pid in idx_m)
    return pack_root, mspa_path, idx_m, present


def load_uhc_views_and_assets(pack_or_mspa: Path) -> tuple[dict[str, list[bytes]], list[str]]:
    pack_root, mspa_path, idx_m, pages = load_uhc_story_index(pack_or_mspa)
    raw = mspa_path.read_bytes()
    pos = max((hi for _, hi in idx_m.values()), default=0)
    n = len(raw)
    markup_f, later_f, record_f, ref_set = [], [], [], set()
    for pid in pages:
        sp = idx_m.get(pid)
        if not sp:
            continue
        pslice = raw[sp[0]:sp[1]]
        record_f.append(pslice)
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
                vb = val.encode("utf-8")
                markup_f.append(vb)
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
    for sub_rel in ("storyfiles/hs2", "archive/namcohigh/game/scripts"):
        sub_dir = pack_root / sub_rel
        if sub_dir.is_dir():
            for dirpath, dirnames, filenames in os.walk(sub_dir):
                dirnames[:] = [d for d in dirnames if not d.startswith(".")]
                for fn in filenames:
                    if not fn.startswith("."):
                        fp = Path(dirpath) / fn
                        if not fp.is_symlink() and fp.is_file():
                            ref_set.add(fp.relative_to(pack_root).as_posix())
    sorted_assets = sorted(ref_set)
    game_f: list[bytes] = []
    swf_text_f: list[bytes] = []
    from .swf_inspect import extract_swf_text_and_buttons

    for rel in sorted_assets:
        base = rel.rsplit("/", 1)[-1]
        ext = base.rsplit(".", 1)[-1].lower() if "." in base else ""
        if ext in ("xml", "html", "js", "txt") or base in ("text", "text2"):
            fp = pack_root / rel
            if fp.is_file():
                rb = fp.read_bytes()
                try:
                    rb.decode("utf-8")
                    game_f.append(rb)
                except UnicodeDecodeError:
                    pass
        elif ext == "swf":
            fp = pack_root / rel
            if fp.is_file():
                info = extract_swf_text_and_buttons(fp.read_bytes())
                if info is not None:
                    lines = [*info.static_texts, *info.edit_texts, *info.avm_dialogue]
                    if lines:
                        swf_text_f.append("\n".join(lines).encode("utf-8", errors="replace"))
    return {
        "markup": markup_f, "later": later_f, "record": record_f,
        "damara": damara_f, "game": game_f, "swf_text": swf_text_f,
    }, sorted_assets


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


def retokenize_muxed_slice_stream(
    slices_iter, vt, eng, stream_large_fn, *, max_files: int = 0, decode_media: bool = True, mux_cfg: MuxReencodeConfig | None = None,
) -> dict[str, object]:
    """Asynchronously demux, >95%-Opus transcode, GPU/ANE (T,R,C) chirplet-encode, and clodtok-tile a corpus.

    Drains background decode jobs out-of-order (`FIRST_COMPLETED`) with zero FIFO head-of-line blocking
    and zero temporary-file disk spills.
    """
    from .fused_views import _closure_frame_sample_cost, encode_closures_fused

    cfg, t0 = mux_cfg or DEFAULT_MUX_REENCODE_CONFIG, time.perf_counter()
    t_txt, t_byt = FOURCC_TEXT, FOURCC_BYTE
    n_files = n_gif = n_raster = n_audio = n_video = n_swf = n_ts = n_txt = n_bin = n_stream = 0
    in_b = wire_b = tok_n = opus_b = 0
    gif_q, gif_b, cls_q, cls_nf, cls_ns, wire_q, wire_qb = [], 0, [], 0, 0, [], 0

    def flush_gifs(aw: int | None = None) -> None:
        nonlocal gif_b, wire_b, tok_n
        if not gif_q:
            return
        with eng._lock:
            rv, rm, fv, fm = eng.pin_gif_corpus(
                gif_q, arrival_window=aw or cfg.motion_arrival_window, chirplet=True,
                chirp_rate_idx=cfg.motion_chirp_rate_idx, quant_shift=cfg.motion_quant_shift, deadzone=cfg.motion_deadzone,
            )
            res = eng.encode_field_batch(rv, rm, fv, fm, vocab=vt, want_ids=True, rounds=1, any_gif=True)
            wire_b += int(res.ccc_wire.numel())
            tok_n += int(res.ids_u16.numel())
        gif_q.clear()
        gif_b = 0

    def flush_cls() -> None:
        nonlocal cls_nf, cls_ns, wire_b, tok_n
        if not cls_q:
            return
        with eng._lock:
            sv, sm, fv, fm = eng.pin_closures(cls_q)
            res = eng.encode_field_batch(sv, sm, fv, fm, vocab=vt, want_ids=True, rounds=1, any_gif=False)
            wire_b += int(res.ccc_wire.numel())
            tok_n += int(res.ids_u16.numel())
        cls_q.clear()
        cls_nf = cls_ns = 0

    def push_closure(cl: DeclaredClosure) -> None:
        nonlocal cls_nf, cls_ns
        nf, ns, pb = _closure_frame_sample_cost(cl)
        if nf > 28_000 or ns > 24_000_000 or pb > 8_000_000:
            flush_cls()
            push_wire(encode_closures_fused([cl], eng=eng)[0][0])
            return
        if cls_q and (len(cls_q) >= 32 or cls_nf + nf > 28_000 or cls_ns + ns > 24_000_000):
            flush_cls()
        cls_q.append(cl)
        cls_nf += nf
        cls_ns += ns

    def push_wire(w: bytes) -> None:
        nonlocal wire_qb, wire_b, tok_n
        if len(w) > 8_000_000:
            flush_wires()
            with eng._lock:
                c_ids, _, _, _ = eng.encode_wires_batch([w], vt)
            wire_b += len(w)
            tok_n += int(c_ids.numel())
            return
        if wire_q and (wire_qb + len(w) > 8_000_000 or len(wire_q) >= 512):
            flush_wires()
        wire_q.append(w)
        wire_qb += len(w)

    def flush_wires() -> None:
        nonlocal wire_qb, wire_b, tok_n
        if not wire_q:
            return
        with eng._lock:
            ids_t, _, _, _ = eng._encode_wires_chunk(wire_q, vt, count_only=True)
        wire_b += wire_qb
        tok_n += int(ids_t.numel())
        wire_q.clear()
        wire_qb = 0

    pool = ThreadPoolExecutor(max_workers=10)
    pending_futs: dict[Future, str] = {}

    def drain_completed(max_in_flight: int = 0) -> None:
        nonlocal n_audio, n_video, n_swf, n_raster, n_bin, opus_b
        while len(pending_futs) > max_in_flight:
            done_set, _ = wait(pending_futs.keys(), return_when=FIRST_COMPLETED)
            for fut in done_set:
                kind_j = pending_futs.pop(fut)
                out_j = fut.result()
                match (kind_j, out_j):
                    case ("audio", (DeclaredClosure() as cl_a, int() as ob, _)):
                        opus_b += ob
                        n_audio += 1
                        push_closure(cl_a)
                    case ("raster", DeclaredClosure() as cl_r):
                        n_raster += 1
                        push_closure(cl_r)
                    case ("video", (DeclaredClosure() as cl_v, int() as ob, _)):
                        opus_b += ob
                        n_video += 1
                        push_closure(cl_v)
                    case ("swf", (DeclaredClosure() as cl_s, dict() as st_s)):
                        opus_b += int(st_s["opus_bytes"])
                        n_swf += 1
                        push_closure(cl_s)
                    case (_, bytes() as w_bin):
                        n_bin += 1
                        push_wire(w_bin)

    def _job_audio(src_in, ext_a: str):
        ar = audio_chirplet_closure(src_in, ext_a, cfg)
        return ar if ar is not None else tokenize(src_in.read_bytes() if isinstance(src_in, Path) else src_in, kind_tag=t_byt)

    def _job_video(src_in, ext_v: str):
        vr = video_mux_closure(src_in, ext_v, cfg)
        return vr if vr is not None else tokenize(src_in.read_bytes() if isinstance(src_in, Path) else src_in, kind_tag=t_byt)

    def _job_raster(raw_r: bytes, ext_r: str):
        fr = decode_nd_media_field(raw_r, ext_r, cfg)
        return DeclaredClosure(b"IMG1", b"", (fr,)) if fr is not None else tokenize(raw_r, kind_tag=t_byt)

    def _job_swf(raw_s: bytes):
        sr = swf_mux_closure(raw_s, cfg)
        return sr if sr is not None else b""

    cur_p: Path | None = None
    cur_fd = -1
    cur_cached = False
    try:
        for nm, usz, sl in slices_iter:
            if max_files and n_files >= max_files:
                break
            if sl.path != cur_p:
                if cur_fd >= 0 and not cur_cached:
                    os.close(cur_fd)
                cur_p = sl.path
                cur_cached = sl.path.suffix.lower() in (".zip", ".parquet", ".bin", ".blob") or sl.offset > 0 or sl.deflate_bytes > 0
                cur_fd = _cached_ro_fd(sl.path) if cur_cached else os.open(sl.path, os.O_RDONLY)
            base = nm.rsplit("/", 1)[-1]
            ext = base.rsplit(".", 1)[-1].lower() if "." in base else ""
            n_files += 1
            direct_file = sl.offset == 0 and sl.deflate_bytes == 0 and sl.gzip_offset is None
            head = (
                zlib.decompressobj(-15).decompress(os.pread(cur_fd, min(1024, sl.deflate_bytes), sl.offset), 256)
                if sl.deflate_bytes
                else os.pread(cur_fd, min(256, usz), sl.offset)
            )
            kind = (
                classify_stream_kind(head, ext, base)
                if decode_media
                else ("gif" if head[:6] in (b"GIF87a", b"GIF89a") else ("text" if ext in _TEXT_EXTS or base in ("text", "text2") else "binary"))
            )
            if decode_media and kind == "audio" and direct_file:
                in_b += usz
                drain_completed(16)
                pending_futs[pool.submit(_job_audio, sl.path, ext)] = "audio"
                continue
            if decode_media and kind == "video" and direct_file:
                in_b += usz
                drain_completed(8)
                pending_futs[pool.submit(_job_video, sl.path, ext)] = "video"
                continue
            if (usz > 8_000_000 or sl.deflate_bytes > 8_000_000) and kind not in ("audio", "video", "swf", "raster", "gif"):
                drain_completed(0)
                flush_wires()
                wb, tn = stream_large_fn(eng, vt, cur_fd, sl, usz, t_txt if kind == "text" else t_byt)
                in_b += usz
                wire_b += wb
                tok_n += tn
                n_txt += int(kind == "text")
                n_bin += int(kind != "text")
                n_stream += 1
                continue
            raw = pread_file_slice(sl.path, sl.offset, usz, sl.deflate_bytes, sl.gzip_offset)
            in_b += len(raw)
            if kind == "gif" and len(raw) >= 14 and 0x2C in raw[13:]:
                gw, gh = struct.unpack_from("<HH", raw, 6)
                if fits_top_haar_sram(gw, gh) and len(raw) <= 8_000_000:
                    if len(raw) > 800_000 or gw * gh > 350_000:
                        flush_gifs()
                        gif_q.append(raw)
                        flush_gifs(max(1, min(cfg.motion_arrival_window, 4_000_000 // max(1, gw * gh))))
                        n_gif += 1
                        continue
                    if gif_q and (gif_b + len(raw) > 1_500_000 or len(gif_q) >= 16):
                        flush_gifs()
                    gif_q.append(raw)
                    gif_b += len(raw)
                    n_gif += 1
                    continue
                if decode_media:
                    drain_completed(8)
                    pending_futs[pool.submit(_job_video, raw, "gif")] = "video"
                    del raw
                    continue
            if decode_media and kind == "raster":
                drain_completed(20)
                pending_futs[pool.submit(_job_raster, raw, ext)] = "raster"
                del raw
                continue
            if decode_media and kind == "audio":
                drain_completed(16)
                pending_futs[pool.submit(_job_audio, raw, ext)] = "audio"
                del raw
                continue
            if decode_media and kind == "video":
                drain_completed(8)
                pending_futs[pool.submit(_job_video, raw, ext)] = "video"
                del raw
                continue
            if decode_media and kind == "swf":
                drain_completed(12)
                pending_futs[pool.submit(_job_swf, raw)] = "swf"
                del raw
                continue
            if decode_media and kind == "table":
                tc = timeseries_chirplet_closure(raw, ext, cfg)
                if tc is not None:
                    n_ts += 1
                    push_closure(tc)
                    del raw
                    continue
                kind = "text"
            is_tf = kind == "text"
            w = tokenize(raw, kind_tag=t_txt if is_tf else t_byt)
            del raw
            push_wire(w)
            n_txt += int(is_tf)
            n_bin += int(not is_tf)
    finally:
        drain_completed(0)
        pool.shutdown(wait=True)
        if cur_fd >= 0 and not cur_cached:
            os.close(cur_fd)
    flush_gifs()
    flush_cls()
    flush_wires()
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
    return {
        "files": n_files, "gif_chirplet_cc01": n_gif, "raster_cc01": n_raster,
        "audio_opus_chirplet": n_audio, "video_mux_chirplet": n_video, "swf_mux_chirplet": n_swf,
        "timeseries_chirplet": n_ts, "text_cca3": n_txt, "binary_cca3": n_bin,
        "streamed_large": n_stream, "skipped": 0, "in_bytes": in_b, "opus_ref_bytes": opus_b,
        "wire_bytes": wire_b, "tokens": tok_n, "elapsed_s": round(time.perf_counter() - t0, 3),
        "max_rss_mb": round(rss_mb, 1),
    }


def retokenize_homestuck_mspa(mspa_path: Path, vocab_or_bytes, *, all_views: bool = False) -> list[tuple[str, int, int, int, int, int, int, bool, float]]:
    from .fused_views import encode_wires_batch_fused, get_vocab_tables

    vt, (views, _), t_txt = get_vocab_tables(vocab_or_bytes), load_uhc_views_and_assets(mspa_path), FOURCC_TEXT
    m6 = (("literal", ""), ("delimiters", "-delimiters"), ("recent", "-recent"), ("nested", "-nested"), ("delta", "-delta"), ("label", "-label"))
    plan = (
        ([("later", m, "later" + s) for m, s in (m6[0], m6[4], m6[5])] if all_views else [])
        + [("markup", m, "markup" + s) for m, s in m6]
        + [("markup", "reading", "reading")]
        + ([("record", "literal", "record")] + [("damara", m, "damara" + s) for m, s in m6] + [("game", m, "game" + s) for m, s in m6] if all_views else [])
    )
    out = []
    for vkey, mode, label in plan:
        fields, t0 = views[vkey], time.perf_counter()
        rew = [encode_homestuck_markup(f, mode) for f in fields]
        wires = [tokenize(r, kind_tag=t_txt) for r in rew]
        ids_u16, _, ib, _ = encode_wires_batch_fused(wires, vt)
        _, _, ib_h, _ = encode_wires_batch_fused([w[:-len(r)] if r else w for w, r in zip(wires, rew)], vt)
        sids, tids = int(ib_h[:, 1].sum().item()), int(ids_u16.numel())
        rec_ok = (mode == "reading") or all(decode_homestuck_markup(rew[k], mode) == fields[k] for k in range(len(fields)))
        out.append((label, len(fields), sum(map(len, fields)), sum(map(len, rew)), sum(map(len, wires)), tids - sids, sids, tids == int(ib[:, 1].sum().item()) and rec_ok, time.perf_counter() - t0))
    return out


def retokenize_slice_stream(slices_iter, vocab_or_bytes, *, max_files: int = 0, decode_media: bool = True, mux_cfg: MuxReencodeConfig | None = None) -> dict[str, object]:
    from .fused_views import default_engine, get_vocab_tables, stream_large_slice_viterbi

    return retokenize_muxed_slice_stream(slices_iter, get_vocab_tables(vocab_or_bytes), default_engine(), stream_large_slice_viterbi, max_files=max_files, decode_media=decode_media, mux_cfg=mux_cfg)


def retokenize_zip_stream(zip_path: Path, vocab_or_bytes, *, max_files: int = 0, decode_media: bool = True, mux_cfg: MuxReencodeConfig | None = None) -> dict[str, object]:
    return retokenize_slice_stream(iter_zip_stream_slices(zip_path), vocab_or_bytes, max_files=max_files, decode_media=decode_media, mux_cfg=mux_cfg)


def retokenize_asset_pack(pack_root: Path, vocab_or_bytes, *, referenced_only: bool = False, max_files: int = 0, decode_media: bool = True, mux_cfg: MuxReencodeConfig | None = None) -> dict[str, object]:
    return retokenize_slice_stream(iter_uhc_pack_slices(pack_root, referenced_only=referenced_only), vocab_or_bytes, max_files=max_files, decode_media=decode_media, mux_cfg=mux_cfg)


def run_retokenize_cli(argv: list[str]) -> None:
    if argv and argv[0].startswith("--"):
        flags = {argv[i]: Path(argv[i + 1]) for i in range(0, len(argv) - 1, 2) if argv[i].startswith("--")}
        ccv_b = flags["--ccv"].read_bytes()
        summary: dict[str, object] = {}
        if "--mspa" in flags:
            summary["mspa"] = [
                {"view": lbl, "fields": nf, "src_bytes": sb, "rew_bytes": rb, "wire_bytes": wb, "values": vids, "hdr_meta_sup": sids, "total_ids": vids + sids, "exact": ok, "elapsed_s": round(dt, 3)}
                for lbl, nf, sb, rb, wb, vids, sids, ok, dt in retokenize_homestuck_mspa(flags["--mspa"], ccv_b, all_views=True)
            ]
        if "--pack" in flags:
            summary["pack"] = retokenize_asset_pack(flags["--pack"], ccv_b, referenced_only=False)
        print(json.dumps(summary, indent=2))
        return
    mode_cli, src_p, ccv_p = argv[0], Path(argv[1]), Path(argv[2])
    if mode_cli in ("mspa", "mspa-all"):
        for lbl, nf, sb, rb, wb, vids, sids, ok, dt in retokenize_homestuck_mspa(src_p, ccv_p.read_bytes(), all_views=(mode_cli == "mspa-all")):
            print(f"{lbl:18s}\tfields={nf}\tsrc_B={sb}\trew_B={rb}\twire_B={wb}\tvalues={vids}\thdr_meta_sup={sids}\ttotal_ids={vids+sids}\texact={ok}\t{dt:.3f}s")
        print(f"max_rss_mb={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024):.1f}")
