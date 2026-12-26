"""Open-domain TOML-grounded data catalog (folder globs, PAR1 Parquet, in-memory SQLite)."""
from __future__ import annotations

import fnmatch
import mimetypes
import sqlite3
import struct
import tomllib
import zlib
from pathlib import Path
from typing import Callable, NamedTuple

_PAR1 = b"PAR1"


class FolderSource(NamedTuple):
    name: str; root: str; select: tuple[str, ...]; recursive: bool = True; limit: int = 0; mime: str = ""


class ParquetSource(NamedTuple):
    name: str; paths: tuple[str, ...]; octet_column: str = "octets"; name_column: str = "name"; mime_column: str = "mime"; limit: int = 0


class MemoryDBSource(NamedTuple):
    name: str; schema_sql: str; query: str; ingest_table: str; ingest_sources: tuple[str, ...]; octet_column: str = "octets"; name_column: str = "name"; mime_column: str = "mime"; limit: int = 0


SourceSpec = FolderSource | ParquetSource | MemoryDBSource


class OctetRecord(NamedTuple):
    item_id: str; source: str; name: str; uri: str; mime: str; byte_length: int; read_bytes: Callable[[], bytes]


# --- Compact PAR1 Parquet Reader/Writer (Thrift TCompactProtocol, zero deps) ---

class _CR:
    __slots__ = ("b", "p", "e")
    def __init__(self, b: bytes, p: int = 0, e: int | None = None): self.b, self.p, self.e = b, p, len(b) if e is None else e
    def uvar(self) -> int:
        r = s = 0
        while self.p < self.e:
            c = self.b[self.p]; self.p += 1; r |= (c & 0x7F) << s
            if not (c & 0x80): return r
            s += 7
        raise ValueError("truncated varint")
    def zig(self) -> int: u = self.uvar(); return (u >> 1) ^ -(u & 1)
    def val(self, t: int) -> object:
        match t:
            case 1 | 2: return t == 1
            case 3: v = self.b[self.p]; self.p += 1; return v
            case 4 | 5 | 6: return self.zig()
            case 7: v = struct.unpack_from("<d", self.b, self.p)[0]; self.p += 8; return v
            case 8: n = self.uvar(); v = self.b[self.p:self.p + n]; self.p += n; return v
            case 9 | 10:
                h = self.b[self.p]; self.p += 1; c, et = h >> 4, h & 0xF
                return [self.val(et) for _ in range(self.uvar() if c == 15 else c)]
            case 11:
                c = self.uvar()
                if not c: return {}
                kv = self.b[self.p]; self.p += 1
                return {self.val(kv >> 4): self.val(kv & 0xF) for _ in range(c)}
            case 12: return self.struct()
            case _: raise ValueError(f"thrift type {t}")
    def struct(self) -> dict[int, object]:
        out, lid = {}, 0
        while self.p < self.e:
            h = self.b[self.p]; self.p += 1
            if h == 0: break
            d, t = h >> 4, h & 0xF
            lid = (lid + d) if d else self.zig()
            out[lid] = self.val(t)
        return out


class _CW:
    __slots__ = ("o",)
    def __init__(self): self.o = bytearray()
    def uv(self, u: int):
        while u >= 0x80: self.o.append((u & 0x7F) | 0x80); u >>= 7
        self.o.append(u & 0x7F)
    def zz(self, v: int): self.uv((v << 1) ^ (v >> 63))
    def fh(self, lid: int, fid: int, t: int) -> int:
        d = fid - lid
        if 0 < d <= 15: self.o.append((d << 4) | t)
        else: self.o.append(t); self.zz(fid)
        return fid
    def i(self, lid: int, fid: int, v: int, t: int = 5) -> int: lid = self.fh(lid, fid, t); self.zz(v); return lid
    def bs(self, lid: int, fid: int, d: bytes) -> int: lid = self.fh(lid, fid, 8); self.uv(len(d)); self.o.extend(d); return lid
    def lh(self, lid: int, fid: int, et: int, n: int) -> int:
        lid = self.fh(lid, fid, 9)
        if n < 15: self.o.append((n << 4) | et)
        else: self.o.append(0xF0 | et); self.uv(n)
        return lid


def _plain_ba(buf: bytes, n: int) -> list[bytes]:
    out, p = [], 0
    for _ in range(n):
        (k,) = struct.unpack_from("<I", buf, p); p += 4; out.append(buf[p:p + k]); p += k
    return out


def read_parquet_columns(path: Path, columns: tuple[str, ...]) -> list[dict[str, bytes]]:
    data = path.read_bytes()
    if len(data) < 12 or data[:4] != _PAR1 or data[-4:] != _PAR1:
        raise ValueError(f"{path}: bad PAR1 magic")
    (flen,) = struct.unpack_from("<I", data, len(data) - 8)
    meta = _CR(data, len(data) - 8 - flen, len(data) - 8).struct()
    want, rows = set(columns), []
    for rg in meta.get(4, []):
        cd, nr = {}, int(rg[3])
        for ch in rg[1]:
            cm = ch[3]; cn = cm[3][-1].decode("utf-8")
            if cn not in want: continue
            codec, pos = int(cm[4]), int(cm[9])
            end, vals = pos + int(cm[7]), []
            while pos < end and len(vals) < nr:
                r = _CR(data, pos, end); ph = r.struct(); pos = r.p
                raw = data[pos:pos + int(ph[3])]; pos += int(ph[3])
                page = raw if codec == 0 else zlib.decompress(raw, 16 + zlib.MAX_WBITS)
                if int(ph[1]) == 0: vals.extend(_plain_ba(page, int(ph[5][1])))
            cd[cn] = vals
        rows.extend({c: cd[c][i] for c in columns if c in cd} for i in range(nr))
    return rows


def write_parquet_columns(path: Path, columns: dict[str, list[bytes]], compress: bool = False) -> Path:
    names = list(columns); nr = len(columns[names[0]]) if names else 0
    codec = 2 if compress else 0
    out, metas = bytearray(_PAR1), []
    for cn in names:
        plain = b"".join(struct.pack("<I", len(v)) + v for v in columns[cn])
        comp = zlib.compress(plain, 6, wbits=16 + zlib.MAX_WBITS) if compress else plain
        pw = _CW(); l = pw.i(0, 1, 0); l = pw.i(l, 2, len(plain)); l = pw.i(l, 3, len(comp))
        l = pw.fh(l, 5, 12); dl = pw.i(0, 1, nr); dl = pw.i(dl, 2, 0); dl = pw.i(dl, 3, 3); pw.i(dl, 4, 3); pw.o.extend(b"\x00\x00")
        off = len(out); out.extend(pw.o); out.extend(comp)
        metas.append((cn, off, len(pw.o) + len(comp), len(pw.o) + len(plain)))
    fw = _CW(); l = fw.i(0, 1, 1); l = fw.lh(l, 2, 12, 1 + len(names))
    sl = fw.bs(0, 4, b"schema"); fw.i(sl, 5, len(names)); fw.o.append(0)
    for cn in names:
        sl = fw.i(0, 1, 6); sl = fw.i(sl, 3, 0); fw.bs(sl, 4, cn.encode()); fw.o.append(0)
    l = fw.i(l, 3, nr, 6); l = fw.lh(l, 4, 12, 1)
    rgl = fw.lh(0, 1, 12, len(metas))
    for cn, off, csz, usz in metas:
        cl = fw.i(0, 2, off, 6); fw.fh(cl, 3, 12)
        ml = fw.i(0, 1, 6); ml = fw.lh(ml, 2, 5, 1); fw.zz(0)
        ml = fw.lh(ml, 3, 8, 1); cb = cn.encode(); fw.uv(len(cb)); fw.o.extend(cb)
        ml = fw.i(ml, 4, codec); ml = fw.i(ml, 5, nr, 6); ml = fw.i(ml, 6, usz, 6)
        ml = fw.i(ml, 7, csz, 6); fw.i(ml, 9, off, 6); fw.o.extend(b"\x00\x00")
    rgl = fw.i(rgl, 2, sum(m[3] for m in metas), 6); fw.i(rgl, 3, nr, 6); fw.o.append(0)
    fw.bs(l, 6, b"cca1"); fw.o.append(0)
    out.extend(fw.o); out.extend(struct.pack("<I", len(fw.o))); out.extend(_PAR1)
    path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(out)
    return path


# --- Open-Domain TOML Realization ---

def _mime(name: str, ov: str = "") -> str:
    if ov: return ov
    m, _ = mimetypes.guess_type(name)
    if m: return m
    ext = Path(name).suffix.lower()
    return {".md": "text/markdown", ".f32": "audio/x-raw-f32le", ".mpg": "video/mpeg",
            ".mp4": "video/mp4", ".mp3": "audio/mpeg", ".bc": "application/x-llvm-bc"}.get(ext, "application/octet-stream")


def _parse_spec(r: dict) -> SourceSpec:
    match r["kind"]:
        case "folder":
            sel = [r["select"]] if isinstance(r.get("select", ["*"]), str) else r.get("select", ["*"])
            return FolderSource(r["name"], r["root"], tuple(sel), bool(r.get("recursive", True)), int(r.get("limit", 0)), str(r.get("mime", "")))
        case "parquet":
            ps = [r["paths"]] if isinstance(r["paths"], str) else r["paths"]
            return ParquetSource(r["name"], tuple(ps), r.get("octet_column", "octets"), r.get("name_column", "name"), r.get("mime_column", "mime"), int(r.get("limit", 0)))
        case "memory_db":
            ing = [r["ingest_sources"]] if isinstance(r.get("ingest_sources", []), str) else r.get("ingest_sources", [])
            return MemoryDBSource(r["name"], r["schema_sql"], r["query"], r.get("ingest_table", "media"), tuple(ing), r.get("octet_column", "octets"), r.get("name_column", "name"), r.get("mime_column", "mime"), int(r.get("limit", 0)))
        case k: raise ValueError(f"unsupported source kind: {k!r}")


class DataCatalog:
    def __init__(self, specs: tuple[SourceSpec, ...], base_dir: Path, title: str = ""):
        self.specs, self.base_dir, self.title = specs, base_dir, title or "CCA1 Catalog"
        self.records: list[OctetRecord] = []
        self._by_source: dict[str, list[OctetRecord]] = {}
        self._by_id: dict[str, OctetRecord] = {}
        self._load_all()

    @classmethod
    def from_toml(cls, path: str | Path) -> "DataCatalog":
        p = Path(path).expanduser().resolve()
        d = tomllib.loads(p.read_text(encoding="utf-8"))
        return cls(tuple(_parse_spec(s) for s in d.get("sources", [])), p.parent, str(d.get("title", p.stem)))

    @classmethod
    def from_toml_text(cls, text: str, base_dir: Path | None = None) -> "DataCatalog":
        d = tomllib.loads(text)
        return cls(tuple(_parse_spec(s) for s in d.get("sources", [])), (base_dir or Path.cwd()).resolve(), str(d.get("title", "toml")))

    def _add(self, rec: OctetRecord) -> None:
        self.records.append(rec); self._by_source.setdefault(rec.source, []).append(rec); self._by_id[rec.item_id] = rec

    def _res(self, p: str) -> Path:
        q = Path(p).expanduser(); return q if q.is_absolute() else (self.base_dir / q).resolve()

    def _load_all(self) -> None:
        dbs: list[MemoryDBSource] = []
        for sp in self.specs:
            match sp:
                case FolderSource(name, root, sel, rec_f, lim, mv):
                    rp = self._res(root)
                    if not rp.exists(): continue
                    cnt = 0
                    for f in sorted(p for p in (rp.rglob("*") if rec_f else rp.glob("*")) if p.is_file()):
                        rel = f.relative_to(rp).as_posix().lower(); fn = f.name.lower()
                        if not any(fnmatch.fnmatchcase(fn, s.lower()) or fnmatch.fnmatchcase(rel, s.lower()) for s in sel): continue
                        self._add(OctetRecord(f"{name}:{cnt:04d}", name, f.name, str(f), _mime(f.name, mv), f.stat().st_size, f.read_bytes))
                        cnt += 1
                        if lim and cnt >= lim: break
                case ParquetSource(name, paths, oc, nc, mc, lim):
                    cnt = 0; cols = tuple(dict.fromkeys((nc, mc, oc)))
                    for raw_p in paths:
                        p = self._res(raw_p)
                        if not p.exists(): continue
                        for i, row in enumerate(read_parquet_columns(p, cols)):
                            octs = row[oc]; rn = row.get(nc, f"r{i}".encode()).decode("utf-8", "replace")
                            rm = row.get(mc, b"").decode("utf-8", "replace") or _mime(rn)
                            self._add(OctetRecord(f"{name}:{cnt:04d}", name, rn, f"parquet://{p}#{i}", rm, len(octs), lambda b=octs: b))
                            cnt += 1
                            if lim and cnt >= lim: break
                case MemoryDBSource():
                    dbs.append(sp)
        for sp in dbs:
            con = sqlite3.connect(":memory:", check_same_thread=False); con.executescript(sp.schema_sql)
            for sname in sp.ingest_sources:
                for rec in self._by_source.get(sname, []):
                    con.execute(f"INSERT INTO {sp.ingest_table} (source, name, uri, mime, octets) VALUES (?,?,?,?,?)",
                                (rec.source, rec.name, rec.uri, rec.mime, sqlite3.Binary(rec.read_bytes())))
            cur = con.execute(sp.query); cnames = [d[0] for d in cur.description]
            io_c, in_c = cnames.index(sp.octet_column), cnames.index(sp.name_column) if sp.name_column in cnames else -1
            im_c = cnames.index(sp.mime_column) if sp.mime_column in cnames else -1
            for i, row in enumerate(cur.fetchall()):
                if sp.limit and i >= sp.limit: break
                blob = bytes(row[io_c]); rn = str(row[in_c]) if in_c >= 0 else f"db_{i}"
                rm = str(row[im_c]) if (im_c >= 0 and row[im_c]) else _mime(rn)
                self._add(OctetRecord(f"{sp.name}:{i:04d}", sp.name, rn, f"memory_db://{sp.name}/{i}", rm, len(blob), lambda b=blob: b))

    def by_source(self, name: str) -> list[OctetRecord]: return list(self._by_source.get(name, []))
    def get(self, item_id: str) -> OctetRecord: return self._by_id[item_id]
