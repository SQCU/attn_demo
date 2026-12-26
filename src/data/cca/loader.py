"""Open-domain TOML-grounded data catalog for CCA1 octet streams.

Eliminates static-domain source names and hardcoded paths from Python/C++ code.
Every source MUST be declared in a TOML manifest and instantiates one of three
typed backing stores (dispatched via structural pattern matching, NamedTuples
only, zero dataclasses, zero subprocesses):

  1. FolderSource    — open-domain folder selection strings / case-insensitive globs
                       (e.g. root = "~/Downloads", select = ["*steven*universe*.*"])
  2. ParquetSource   — real binary PAR1 Parquet files (stdlib Thrift TCompactProtocol
                       reader/writer for BYTE_ARRAY PLAIN/RLE_DICTIONARY + UNCOMPRESSED/GZIP)
  3. MemoryDBSource  — in-memory SQLite (:memory:) database with declared SQL schema
                       backed by media blobs/URIs ingested from declared sources.
"""
from __future__ import annotations

import fnmatch
import mimetypes
import sqlite3
import struct
import tomllib
import zlib
from pathlib import Path
from typing import Callable, NamedTuple

_PARQUET_MAGIC = b"PAR1"


# ---------------------------------------------------------------------------
# Pure-Data TOML Source Schemas (NamedTuple, zero dataclasses)
# ---------------------------------------------------------------------------

class FolderSource(NamedTuple):
    name: str
    root: str
    select: tuple[str, ...]
    recursive: bool = True
    limit: int = 0
    mime_override: str = ""


class ParquetSource(NamedTuple):
    name: str
    paths: tuple[str, ...]
    octet_column: str = "octets"
    name_column: str = "name"
    mime_column: str = "mime"
    limit: int = 0


class MemoryDBSource(NamedTuple):
    name: str
    schema_sql: str
    query: str
    ingest_table: str
    ingest_sources: tuple[str, ...]
    octet_column: str = "octets"
    name_column: str = "name"
    mime_column: str = "mime"
    limit: int = 0


SourceSpec = FolderSource | ParquetSource | MemoryDBSource


class OctetRecord(NamedTuple):
    item_id: str
    source: str
    name: str
    uri: str
    mime: str
    byte_length: int
    read_bytes: Callable[[], bytes]


# ---------------------------------------------------------------------------
# Zero-Dependency PAR1 Parquet Reader & Writer (Thrift TCompactProtocol)
# ---------------------------------------------------------------------------

class _CompactReader:
    __slots__ = ("buf", "pos", "end")

    def __init__(self, buf: bytes | memoryview, pos: int = 0, end: int | None = None):
        self.buf = buf
        self.pos = pos
        self.end = len(buf) if end is None else end

    def read_varint(self) -> int:
        res = shift = 0
        while self.pos < self.end:
            b = self.buf[self.pos]
            self.pos += 1
            res |= (b & 0x7F) << shift
            if not (b & 0x80):
                return res
            shift += 7
        raise ValueError("truncated Thrift varint")

    def read_zigzag(self) -> int:
        u = self.read_varint()
        return (u >> 1) ^ -(u & 1)

    def read_bytes(self) -> bytes:
        n = self.read_varint()
        out = bytes(self.buf[self.pos : self.pos + n])
        self.pos += n
        return out

    def skip(self, ftype: int) -> None:
        match ftype:
            case 1 | 2: return  # bool true/false encoded in header
            case 3: self.pos += 1
            case 4 | 5 | 6: self.read_varint()
            case 7: self.pos += 8
            case 8: self.pos += self.read_varint()
            case 9 | 10:
                hb = self.buf[self.pos]; self.pos += 1
                cnt = (hb >> 4) & 0xF
                et = hb & 0xF
                if cnt == 15:
                    cnt = self.read_varint()
                for _ in range(cnt):
                    self.skip(et)
            case 11:
                cnt = self.read_varint()
                if cnt:
                    kv = self.buf[self.pos]; self.pos += 1
                    kt, vt = (kv >> 4) & 0xF, kv & 0xF
                    for _ in range(cnt):
                        self.skip(kt); self.skip(vt)
            case 12:
                self.read_struct_raw()
            case _:
                raise ValueError(f"unsupported Thrift compact type {ftype}")

    def read_struct_raw(self) -> dict[int, tuple[int, object]]:
        fields: dict[int, tuple[int, object]] = {}
        last_id = 0
        while self.pos < self.end:
            b = self.buf[self.pos]; self.pos += 1
            if b == 0:
                break
            delta, ftype = (b >> 4) & 0xF, b & 0xF
            fid = (last_id + delta) if delta else self.read_zigzag()
            last_id = fid
            val = self._read_value(ftype)
            fields[fid] = (ftype, val)
        return fields

    def _read_value(self, ftype: int) -> object:
        match ftype:
            case 1: return True
            case 2: return False
            case 3:
                v = self.buf[self.pos]; self.pos += 1; return v
            case 4 | 5 | 6: return self.read_zigzag()
            case 7:
                v = struct.unpack_from("<d", self.buf, self.pos)[0]; self.pos += 8; return v
            case 8: return self.read_bytes()
            case 9 | 10:
                hb = self.buf[self.pos]; self.pos += 1
                cnt = (hb >> 4) & 0xF
                et = hb & 0xF
                if cnt == 15:
                    cnt = self.read_varint()
                return [self._read_value(et) for _ in range(cnt)]
            case 11:
                cnt = self.read_varint()
                if not cnt:
                    return {}
                kv = self.buf[self.pos]; self.pos += 1
                kt, vt = (kv >> 4) & 0xF, kv & 0xF
                return {self._read_value(kt): self._read_value(vt) for _ in range(cnt)}
            case 12: return self.read_struct_raw()
            case _: raise ValueError(f"unsupported Thrift type {ftype}")


class _CompactWriter:
    __slots__ = ("out",)

    def __init__(self) -> None:
        self.out = bytearray()

    def varint(self, u: int) -> None:
        while u >= 0x80:
            self.out.append((u & 0x7F) | 0x80)
            u >>= 7
        self.out.append(u & 0x7F)

    def zigzag(self, v: int) -> None:
        self.varint((v << 1) ^ (v >> 63))

    def field_hdr(self, last_id: int, fid: int, ftype: int) -> int:
        d = fid - last_id
        if 0 < d <= 15:
            self.out.append((d << 4) | (ftype & 0xF))
        else:
            self.out.append(ftype & 0xF)
            self.zigzag(fid)
        return fid

    def i32(self, last: int, fid: int, val: int) -> int:
        last = self.field_hdr(last, fid, 5); self.zigzag(val); return last

    def i64(self, last: int, fid: int, val: int) -> int:
        last = self.field_hdr(last, fid, 6); self.zigzag(val); return last

    def binary(self, last: int, fid: int, data: bytes) -> int:
        last = self.field_hdr(last, fid, 8); self.varint(len(data)); self.out.extend(data); return last

    def list_hdr(self, last: int, fid: int, elem_type: int, n: int) -> int:
        last = self.field_hdr(last, fid, 9)
        if n < 15:
            self.out.append((n << 4) | elem_type)
        else:
            self.out.append(0xF0 | elem_type)
            self.varint(n)
        return last

    def stop(self) -> None:
        self.out.append(0)


def _decompress_page(codec: int, raw: bytes, uncompressed_size: int) -> bytes:
    match codec:
        case 0: return raw  # UNCOMPRESSED
        case 2: return zlib.decompress(raw, 16 + zlib.MAX_WBITS)  # GZIP
        case _: raise ValueError(f"unsupported Parquet compression codec {codec} (supported: UNCOMPRESSED, GZIP)")


def _decode_plain_byte_arrays(buf: bytes, n_vals: int) -> list[bytes]:
    out: list[bytes] = []
    pos = 0
    for _ in range(n_vals):
        (slen,) = struct.unpack_from("<I", buf, pos)
        pos += 4
        out.append(buf[pos : pos + slen])
        pos += slen
    return out


def _decode_rle_bitpacked(buf: bytes, pos: int, bit_width: int, n_vals: int) -> list[int]:
    if bit_width == 0:
        return [0] * n_vals
    out: list[int] = []
    mask = (1 << bit_width) - 1
    while len(out) < n_vals and pos < len(buf):
        hdr = shift = 0
        while True:
            b = buf[pos]; pos += 1
            hdr |= (b & 0x7F) << shift
            if not (b & 0x80):
                break
            shift += 7
        if hdr & 1:
            groups = hdr >> 1
            total_bits = groups * 8 * bit_width
            nbytes = (total_bits + 7) // 8
            bits_val = int.from_bytes(buf[pos : pos + nbytes], "little")
            pos += nbytes
            for _ in range(groups * 8):
                if len(out) >= n_vals:
                    break
                out.append(bits_val & mask)
                bits_val >>= bit_width
        else:
            run_len = hdr >> 1
            nbytes = (bit_width + 7) // 8
            val = int.from_bytes(buf[pos : pos + nbytes], "little")
            pos += nbytes
            take = min(run_len, n_vals - len(out))
            out.extend([val] * take)
    return out


def read_parquet_columns(path: Path, columns: tuple[str, ...]) -> list[dict[str, bytes]]:
    """Read BYTE_ARRAY columns from a real PAR1 Parquet file (zero external deps)."""
    data = path.read_bytes()
    if len(data) < 12 or data[:4] != _PARQUET_MAGIC or data[-4:] != _PARQUET_MAGIC:
        raise ValueError(f"{path}: invalid PAR1 Parquet magic")
    (foot_len,) = struct.unpack_from("<I", data, len(data) - 8)
    foot_start = len(data) - 8 - foot_len
    meta = _CompactReader(data, foot_start, len(data) - 8).read_struct_raw()
    row_groups = meta.get(4, (9, []))[1]
    want = set(columns)
    rows: list[dict[str, bytes]] = []

    for rg in row_groups:  # type: ignore[union-attr]
        col_data: dict[str, list[bytes]] = {}
        n_rows = int(rg[3][1])
        for chunk in rg[1][1]:
            cm = chunk[3][1]
            cname = cm[3][1][-1].decode("utf-8")
            if cname not in want:
                continue
            codec = int(cm[4][1])
            data_off = int(cm[9][1])
            dict_off = int(cm[11][1]) if 11 in cm else 0
            total_sz = int(cm[7][1])
            start = dict_off if (dict_off and dict_off < data_off) else data_off
            end = start + total_sz
            pos = start
            dictionary: list[bytes] | None = None
            vals: list[bytes] = []
            while pos < end and len(vals) < n_rows:
                rdr = _CompactReader(data, pos, end)
                ph = rdr.read_struct_raw()
                pos = rdr.pos
                ptype = int(ph[1][1])
                uncomp = int(ph[2][1])
                comp = int(ph[3][1])
                raw_page = data[pos : pos + comp]
                pos += comp
                page = _decompress_page(codec, raw_page, uncomp)
                if ptype == 2:  # DICTIONARY_PAGE
                    dph = ph[7][1]
                    dictionary = _decode_plain_byte_arrays(page, int(dph[1][1]))
                elif ptype == 0:  # DATA_PAGE (v1)
                    dph = ph[5][1]
                    nv = int(dph[1][1])
                    enc = int(dph[2][1])
                    if enc == 0:  # PLAIN
                        vals.extend(_decode_plain_byte_arrays(page, nv))
                    elif enc in (2, 8):  # PLAIN_DICTIONARY / RLE_DICTIONARY
                        if dictionary is None:
                            raise ValueError(f"{path}: dictionary page missing for {cname}")
                        bw = page[0]
                        idxs = _decode_rle_bitpacked(page, 1, bw, nv)
                        vals.extend(dictionary[i] for i in idxs)
                    else:
                        raise ValueError(f"{path}: unsupported Parquet encoding {enc}")
                elif ptype == 3:  # DATA_PAGE_V2
                    dph = ph[8][1]
                    nv = int(dph[1][1])
                    enc = int(dph[4][1])
                    d_len = int(dph[5][1])
                    r_len = int(dph[6][1])
                    body = page[d_len + r_len :]
                    if enc == 0:
                        vals.extend(_decode_plain_byte_arrays(body, nv))
                    elif enc in (2, 8) and dictionary is not None:
                        idxs = _decode_rle_bitpacked(body, 1, body[0], nv)
                        vals.extend(dictionary[i] for i in idxs)
            col_data[cname] = vals
        for i in range(n_rows):
            rows.append({c: col_data[c][i] for c in columns if c in col_data and i < len(col_data[c])})
    return rows


def write_parquet_columns(path: Path, columns: dict[str, list[bytes]], compress: bool = False) -> Path:
    """Write a spec-compliant PAR1 Parquet file with REQUIRED BYTE_ARRAY columns (zero deps)."""
    col_names = list(columns.keys())
    n_rows = len(next(iter(columns.values()))) if col_names else 0
    codec = 2 if compress else 0  # 2=GZIP, 0=UNCOMPRESSED
    out = bytearray(_PARQUET_MAGIC)
    chunk_metas: list[tuple[str, int, int, int]] = []  # (name, data_off, comp_sz, uncomp_sz)

    for cname in col_names:
        vals = columns[cname]
        if len(vals) != n_rows:
            raise ValueError(f"column {cname} length {len(vals)} != {n_rows}")
        plain = bytearray()
        for v in vals:
            plain.extend(struct.pack("<I", len(v)))
            plain.extend(v)
        uncomp_body = bytes(plain)
        comp_body = zlib.compress(uncomp_body, 6, wbits=16 + zlib.MAX_WBITS) if compress else uncomp_body

        # PageHeader (DATA_PAGE = 0)
        pw = _CompactWriter()
        l = 0
        l = pw.i32(l, 1, 0)                  # type = DATA_PAGE
        l = pw.i32(l, 2, len(uncomp_body))   # uncompressed_page_size
        l = pw.i32(l, 3, len(comp_body))     # compressed_page_size
        l = pw.field_hdr(l, 5, 12)           # data_page_header struct
        dl = 0
        dl = pw.i32(dl, 1, n_rows)           # num_values
        dl = pw.i32(dl, 2, 0)                # encoding = PLAIN
        dl = pw.i32(dl, 3, 3)                # definition_level_encoding = RLE
        dl = pw.i32(dl, 4, 3)                # repetition_level_encoding = RLE
        pw.stop()
        pw.stop()

        data_off = len(out)
        out.extend(pw.out)
        out.extend(comp_body)
        chunk_metas.append((cname, data_off, len(pw.out) + len(comp_body), len(pw.out) + len(uncomp_body)))

    # FileMetaData struct
    fw = _CompactWriter()
    l = 0
    l = fw.i32(l, 1, 1)  # version = 1
    # schema: root + 1 REQUIRED BYTE_ARRAY element per column
    l = fw.list_hdr(l, 2, 12, 1 + len(col_names))
    sl = 0
    sl = fw.binary(sl, 4, b"schema")
    sl = fw.i32(sl, 5, len(col_names))
    fw.stop()
    for cname in col_names:
        sl = 0
        sl = fw.i32(sl, 1, 6)  # Type.BYTE_ARRAY = 6
        sl = fw.i32(sl, 3, 0)  # FieldRepetitionType.REQUIRED = 0
        sl = fw.binary(sl, 4, cname.encode("utf-8"))
        fw.stop()
    l = fw.i64(l, 3, n_rows)  # num_rows
    # row_groups (1 RowGroup)
    l = fw.list_hdr(l, 4, 12, 1)
    rgl = 0
    rgl = fw.list_hdr(rgl, 1, 12, len(chunk_metas))
    total_rg_bytes = 0
    for cname, data_off, comp_sz, uncomp_sz in chunk_metas:
        total_rg_bytes += uncomp_sz
        cl = 0
        cl = fw.i64(cl, 2, data_off)  # file_offset
        cl = fw.field_hdr(cl, 3, 12)  # meta_data (ColumnMetaData)
        ml = 0
        ml = fw.i32(ml, 1, 6)         # type = BYTE_ARRAY
        ml = fw.list_hdr(ml, 2, 5, 1); fw.zigzag(0)  # encodings = [PLAIN]
        ml = fw.list_hdr(ml, 3, 8, 1); cb = cname.encode("utf-8"); fw.varint(len(cb)); fw.out.extend(cb)
        ml = fw.i32(ml, 4, codec)
        ml = fw.i64(ml, 5, n_rows)
        ml = fw.i64(ml, 6, uncomp_sz)
        ml = fw.i64(ml, 7, comp_sz)
        ml = fw.i64(ml, 9, data_off)
        fw.stop()
        fw.stop()
    rgl = fw.i64(rgl, 2, total_rg_bytes)
    rgl = fw.i64(rgl, 3, n_rows)
    fw.stop()
    l = fw.binary(l, 6, b"cca1-loader")
    fw.stop()

    foot = bytes(fw.out)
    out.extend(foot)
    out.extend(struct.pack("<I", len(foot)))
    out.extend(_PARQUET_MAGIC)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(out)
    return path


# ---------------------------------------------------------------------------
# TOML Parsing & Open-Domain DataCatalog Realization
# ---------------------------------------------------------------------------

def _guess_mime(name: str, override: str = "") -> str:
    if override:
        return override
    m, _ = mimetypes.guess_type(name)
    if m:
        return m
    low = name.lower()
    if low.endswith((".md", ".markdown")): return "text/markdown"
    if low.endswith(".f32"): return "audio/x-raw-f32le"
    if low.endswith((".mpg", ".mpeg")): return "video/mpeg"
    if low.endswith(".mp4"): return "video/mp4"
    if low.endswith(".mp3"): return "audio/mpeg"
    if low.endswith(".mkv"): return "video/x-matroska"
    return "application/octet-stream"


def _resolve_path(raw: str, base_dir: Path) -> Path:
    p = Path(raw).expanduser()
    return p if p.is_absolute() else (base_dir / p).resolve()


def _parse_source(raw: dict) -> SourceSpec:
    kind = str(raw["kind"])
    name = str(raw["name"])
    match kind:
        case "folder":
            sel = raw.get("select", ["*"])
            if isinstance(sel, str):
                sel = [sel]
            return FolderSource(
                name=name,
                root=str(raw["root"]),
                select=tuple(str(s) for s in sel),
                recursive=bool(raw.get("recursive", True)),
                limit=int(raw.get("limit", 0)),
                mime_override=str(raw.get("mime", "")),
            )
        case "parquet":
            paths = raw["paths"]
            if isinstance(paths, str):
                paths = [paths]
            return ParquetSource(
                name=name,
                paths=tuple(str(p) for p in paths),
                octet_column=str(raw.get("octet_column", "octets")),
                name_column=str(raw.get("name_column", "name")),
                mime_column=str(raw.get("mime_column", "mime")),
                limit=int(raw.get("limit", 0)),
            )
        case "memory_db":
            ing = raw.get("ingest_sources", [])
            if isinstance(ing, str):
                ing = [ing]
            return MemoryDBSource(
                name=name,
                schema_sql=str(raw["schema_sql"]),
                query=str(raw["query"]),
                ingest_table=str(raw.get("ingest_table", "media")),
                ingest_sources=tuple(str(s) for s in ing),
                octet_column=str(raw.get("octet_column", "octets")),
                name_column=str(raw.get("name_column", "name")),
                mime_column=str(raw.get("mime_column", "mime")),
                limit=int(raw.get("limit", 0)),
            )
        case _:
            raise ValueError(f"unsupported TOML source kind {kind!r} (expected folder | parquet | memory_db)")


def _matches_any(rel_posix: str, filename: str, patterns: tuple[str, ...]) -> bool:
    rel_l, fn_l = rel_posix.lower(), filename.lower()
    for pat in patterns:
        pl = pat.lower()
        if fnmatch.fnmatchcase(fn_l, pl) or fnmatch.fnmatchcase(rel_l, pl):
            return True
    return False


class DataCatalog:
    """Open-domain octet catalog materialized exclusively from a TOML manifest."""

    def __init__(self, specs: tuple[SourceSpec, ...], base_dir: Path, title: str = ""):
        self.specs = specs
        self.base_dir = base_dir
        self.title = title or "CCA1 Open-Domain Catalog"
        self.records: list[OctetRecord] = []
        self._by_source: dict[str, list[OctetRecord]] = {}
        self._by_id: dict[str, OctetRecord] = {}
        self._dbs: dict[str, sqlite3.Connection] = {}
        self._materialize()

    @classmethod
    def from_toml(cls, path: str | Path) -> "DataCatalog":
        p = Path(path).expanduser().resolve()
        doc = tomllib.loads(p.read_text(encoding="utf-8"))
        specs = tuple(_parse_source(s) for s in doc.get("sources", []))
        return cls(specs=specs, base_dir=p.parent, title=str(doc.get("title", p.stem)))

    @classmethod
    def from_toml_text(cls, text: str, base_dir: Path | None = None) -> "DataCatalog":
        doc = tomllib.loads(text)
        specs = tuple(_parse_source(s) for s in doc.get("sources", []))
        return cls(specs=specs, base_dir=(base_dir or Path.cwd()).resolve(), title=str(doc.get("title", "inline-toml")))

    def _add(self, rec: OctetRecord) -> None:
        self.records.append(rec)
        self._by_source.setdefault(rec.source, []).append(rec)
        self._by_id[rec.item_id] = rec

    def _load_folder(self, spec: FolderSource) -> list[OctetRecord]:
        root = _resolve_path(spec.root, self.base_dir)
        if not root.exists():
            return []
        it = root.rglob("*") if spec.recursive else root.glob("*")
        files = sorted(p for p in it if p.is_file())
        out: list[OctetRecord] = []
        for p in files:
            rel = p.relative_to(root).as_posix()
            if not _matches_any(rel, p.name, spec.select):
                continue
            iid = f"{spec.name}:{len(out):04d}"
            out.append(OctetRecord(
                item_id=iid,
                source=spec.name,
                name=p.name,
                uri=str(p),
                mime=_guess_mime(p.name, spec.mime_override),
                byte_length=p.stat().st_size,
                read_bytes=p.read_bytes,
            ))
            if spec.limit and len(out) >= spec.limit:
                break
        return out

    def _load_parquet(self, spec: ParquetSource) -> list[OctetRecord]:
        out: list[OctetRecord] = []
        cols = tuple(dict.fromkeys((spec.name_column, spec.mime_column, spec.octet_column)))
        for raw_p in spec.paths:
            p = _resolve_path(raw_p, self.base_dir)
            if not p.exists():
                continue
            for r_idx, row in enumerate(read_parquet_columns(p, cols)):
                octets = row[spec.octet_column]
                rname = row.get(spec.name_column, f"row_{r_idx}".encode()).decode("utf-8", "replace")
                rmime = row.get(spec.mime_column, b"").decode("utf-8", "replace") or _guess_mime(rname)
                iid = f"{spec.name}:{len(out):04d}"
                out.append(OctetRecord(
                    item_id=iid,
                    source=spec.name,
                    name=rname,
                    uri=f"parquet://{p}#{r_idx}",
                    mime=rmime,
                    byte_length=len(octets),
                    read_bytes=(lambda b=octets: b),
                ))
                if spec.limit and len(out) >= spec.limit:
                    return out
        return out

    def _load_memory_db(self, spec: MemoryDBSource) -> list[OctetRecord]:
        con = sqlite3.connect(":memory:", check_same_thread=False)
        con.executescript(spec.schema_sql)
        # Ingest records from declared backing sources into the schema table.
        for src_name in spec.ingest_sources:
            for rec in self._by_source.get(src_name, []):
                blob = rec.read_bytes()
                con.execute(
                    f"INSERT INTO {spec.ingest_table} (source, name, uri, mime, octets) VALUES (?, ?, ?, ?, ?)",
                    (rec.source, rec.name, rec.uri, rec.mime, sqlite3.Binary(blob)),
                )
        con.commit()
        self._dbs[spec.name] = con

        cur = con.execute(spec.query)
        col_names = [d[0] for d in cur.description]
        idx_oct = col_names.index(spec.octet_column)
        idx_nam = col_names.index(spec.name_column) if spec.name_column in col_names else -1
        idx_mim = col_names.index(spec.mime_column) if spec.mime_column in col_names else -1
        out: list[OctetRecord] = []
        for r_idx, row in enumerate(cur.fetchall()):
            blob = bytes(row[idx_oct])
            rname = str(row[idx_nam]) if idx_nam >= 0 else f"db_row_{r_idx}"
            rmime = str(row[idx_mim]) if (idx_mim >= 0 and row[idx_mim]) else _guess_mime(rname)
            iid = f"{spec.name}:{len(out):04d}"
            out.append(OctetRecord(
                item_id=iid,
                source=spec.name,
                name=rname,
                uri=f"memory_db://{spec.name}/{r_idx}",
                mime=rmime,
                byte_length=len(blob),
                read_bytes=(lambda b=blob: b),
            ))
            if spec.limit and len(out) >= spec.limit:
                break
        return out

    def _materialize(self) -> None:
        # First load folder & parquet sources, then memory_db sources that may ingest them.
        deferred: list[MemoryDBSource] = []
        for spec in self.specs:
            match spec:
                case FolderSource():
                    for r in self._load_folder(spec): self._add(r)
                case ParquetSource():
                    for r in self._load_parquet(spec): self._add(r)
                case MemoryDBSource():
                    deferred.append(spec)
        for spec in deferred:
            for r in self._load_memory_db(spec): self._add(r)

    def by_source(self, source_name: str) -> list[OctetRecord]:
        return list(self._by_source.get(source_name, []))

    def get(self, item_id: str) -> OctetRecord:
        if item_id not in self._by_id:
            raise KeyError(f"unknown catalog item_id: {item_id!r}")
        return self._by_id[item_id]
