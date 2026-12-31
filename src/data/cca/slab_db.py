"""Unified-memory zero-GIL columnar SlabDB, lazy Parquet/FD slices, and async batch gather."""
from __future__ import annotations

from array import array
from collections import deque
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
import ctypes
import fnmatch
import os
from pathlib import Path
import queue
import re
import resource
import struct
import tempfile
import threading
from typing import Any, NamedTuple
import zlib

import torch

from ..ccctok import (
    BIT_ACCUM,
    BIT_EXTENT,
    BIT_LEAF,
    BIT_META,
    BIT_SPEC,
    BIT_SUPPORT,
    BIT_VALUES,
    CCA3_MAGIC,
    CCLS_MAGIC,
    SPEC_S8,
    SPEC_U8,
    _WIDTH_FROM_CODE,
    decode_varint_buf,
)
from ..source_sampling import mix_uint64 as splitmix64_tensor, mix_uint64_scalar

SLAB_MAGIC = b"CCSLAB01"
ROW_UNTOUCHED = 0
ROW_INDEXED = 1
ROW_WIRE_READY = 2
ROW_TOKENS_READY = 3

_FD_TABLE: dict[str, int] = {}
_FD_GUARD = threading.Lock()
_CONTAINER_SUFFIXES = frozenset({".parquet", ".zip", ".tsv", ".jsonl", ".json", ".bin", ".blob", ".slab", ".mmap"})

try:
    _soft_nofile, _hard_nofile = resource.getrlimit(resource.RLIMIT_NOFILE)
    _target_nofile = min(_hard_nofile if _hard_nofile > 0 else 65536, 65536)
    if _soft_nofile < _target_nofile:
        resource.setrlimit(resource.RLIMIT_NOFILE, (_target_nofile, _hard_nofile))
except (ValueError, OSError):
    pass


def _cached_ro_fd(path: Path) -> int:
    key = str(path)
    fd = _FD_TABLE.get(key)
    if fd is not None:
        return fd
    with _FD_GUARD:
        fd = _FD_TABLE.get(key)
        if fd is None:
            fd = os.open(key, os.O_RDONLY)
            _FD_TABLE[key] = fd
        return fd


def _alloc_shared_u8(byte_size: int, backing_path: Path | None = None) -> tuple[torch.Tensor, Path | None]:
    cap = max(4096, ((int(byte_size) + 16383) // 16384) * 16384)
    if backing_path is not None:
        backing_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(backing_path), os.O_RDWR | os.O_CREAT, 0o644)
        try:
            if os.fstat(fd).st_size < cap:
                os.ftruncate(fd, cap)
        finally:
            os.close(fd)
        return torch.from_file(str(backing_path), shared=True, size=cap, dtype=torch.uint8), backing_path
    fd, tmp_name = tempfile.mkstemp(prefix="ccslab_", suffix=".mmap")
    try:
        os.ftruncate(fd, cap)
        t = torch.from_file(tmp_name, shared=True, size=cap, dtype=torch.uint8)
    finally:
        os.close(fd)
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
    return t, None


_PY_MEMVIEW_FROM_MEM = ctypes.pythonapi.PyMemoryView_FromMemory
_PY_MEMVIEW_FROM_MEM.argtypes = [ctypes.c_void_p, ctypes.c_ssize_t, ctypes.c_int]
_PY_MEMVIEW_FROM_MEM.restype = ctypes.py_object


def tensor_memoryview(t: torch.Tensor) -> tuple[torch.Tensor, memoryview]:
    """Expose a zero-copy N-D PEP 3118 memoryview over a PyTorch tensor with zero element boxing."""
    c = t.contiguous()
    match c.dtype:
        case torch.uint8:
            fmt = "B"
        case torch.int8:
            fmt = "b"
        case torch.uint16:
            fmt = "H"
        case torch.int16:
            fmt = "h"
        case torch.int32:
            fmt = "i"
        case torch.int64:
            fmt = "q"
        case torch.float32:
            fmt = "f"
        case torch.float64:
            fmt = "d"
        case _:
            c = c.to(torch.float32).contiguous()
            fmt = "f"
    nbytes = int(c.numel()) * int(c.element_size())
    if nbytes == 0:
        return c, memoryview(b"")
    raw_mv: memoryview = _PY_MEMVIEW_FROM_MEM(int(c.data_ptr()), nbytes, 0x100)
    shape = tuple(int(s) for s in c.shape) or (1,)
    return c, raw_mv.cast(fmt, shape=shape)


tensor_memoryview_1d = tensor_memoryview


def mx_from_tensor_zero_copy(x: Any, dtype: Any = None):
    """Transfer a PyTorch or buffer-backed tensor into MLX on unified memory via PEP 3118 buffer views."""
    import mlx.core as mx

    if x is None:
        return None
    if isinstance(x, mx.array):
        return x if (dtype is None or x.dtype == dtype) else x.astype(dtype)
    if isinstance(x, torch.Tensor):
        if x.numel() == 0:
            arr = mx.zeros((0,), dtype=dtype or mx.float32)
            return arr.reshape(tuple(x.shape))
        pin, mv = tensor_memoryview(x)
        out = mx.array(mv, dtype=dtype) if dtype is not None else mx.array(mv)
        del pin
        return out
    return mx.array(x, dtype=dtype) if dtype is not None else mx.array(x)


def tensor_u16_as_array(t: torch.Tensor) -> array:
    """Wrap a uint16 tensor into an `array('H')` via one contiguous C buffer view (zero Python loops)."""
    c = t.view(torch.uint16).reshape(-1).contiguous()
    out = array("H")
    nbytes = int(c.numel()) * 2
    if nbytes > 0:
        out.frombytes(_PY_MEMVIEW_FROM_MEM(int(c.data_ptr()), nbytes, 0x100))
    return out


class SlabSlice(NamedTuple):
    arena_u8: torch.Tensor
    offset: int
    length: int

    def view_tensor(self) -> torch.Tensor:
        return self.arena_u8[self.offset:self.offset + self.length]

    def read_bytes(self) -> bytes:
        if self.length <= 0:
            return b""
        sub = self.arena_u8[self.offset:self.offset + self.length].contiguous()
        return ctypes.string_at(sub.data_ptr(), self.length)


class _ParquetPageSpec(NamedTuple):
    file_offset: int
    compressed_size: int
    uncompressed_size: int
    num_values: int
    is_gzip: bool


class ParquetOctetShard:
    """Lazy MAP_SHARED unified-memory page cache for a PAR1 Parquet byte-array column.

    Eliminates O(N^2) `GzipFile.seek()` re-decompression: metadata is indexed in <1 ms with 0 payload I/O;
    on first touch of any row in a page, the page is inflated once in C (`zlib.decompress`, GIL released)
    straight into a `MAP_SHARED` unified-memory slab, and all rows in that page become O(1) zero-copy slices.
    """

    __slots__ = ("path", "pages", "_page_prefix", "_page_slabs", "_page_spans", "_page_locks")

    def __init__(self, path: Path, pages: tuple[_ParquetPageSpec, ...]) -> None:
        self.path = path
        self.pages = pages
        pfx = [0]
        for pg in pages:
            pfx.append(pfx[-1] + pg.num_values)
        self._page_prefix = tuple(pfx)
        self._page_slabs: list[torch.Tensor | None] = [None] * len(pages)
        self._page_spans: list[torch.Tensor | None] = [None] * len(pages)
        self._page_locks = tuple(threading.Lock() for _ in pages)

    @property
    def num_rows(self) -> int:
        return self._page_prefix[-1]

    def _locate(self, row_idx: int) -> tuple[int, int]:
        lo, hi = 0, len(self.pages) - 1
        while lo < hi:
            mid = (lo + hi) >> 1
            if self._page_prefix[mid + 1] <= row_idx:
                lo = mid + 1
            else:
                hi = mid
        return lo, row_idx - self._page_prefix[lo]

    def _ensure_page(self, page_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        slab = self._page_slabs[page_idx]
        spans = self._page_spans[page_idx]
        if slab is not None and spans is not None:
            return slab, spans
        with self._page_locks[page_idx]:
            slab = self._page_slabs[page_idx]
            spans = self._page_spans[page_idx]
            if slab is not None and spans is not None:
                return slab, spans
            pg = self.pages[page_idx]
            fd = _cached_ro_fd(self.path)
            raw_page = os.pread(fd, pg.compressed_size, pg.file_offset)
            plain = zlib.decompress(raw_page, 16 + zlib.MAX_WBITS) if pg.is_gzip else raw_page
            del raw_page
            slab_t, _ = _alloc_shared_u8(max(1, len(plain)))
            if plain:
                ctypes.memmove(int(slab_t.data_ptr()), plain, len(plain))
            sp = torch.empty((pg.num_values, 2), dtype=torch.int64)
            unpack_u32 = struct.Struct("<I").unpack_from
            pos = 0
            lim = len(plain)
            sp_mv = array("q", [0]) * (pg.num_values * 2)
            for i in range(pg.num_values):
                ln = unpack_u32(plain, pos)[0] if pos + 4 <= lim else 0
                pos += 4
                sp_mv[2 * i] = pos
                sp_mv[2 * i + 1] = ln
                pos += ln
            del plain
            sp.copy_(torch.frombuffer(sp_mv, dtype=torch.int64).view(pg.num_values, 2))
            self._page_slabs[page_idx] = slab_t
            self._page_spans[page_idx] = sp
            return slab_t, sp

    def slice_for_row(self, row_idx: int) -> SlabSlice:
        p_idx, loc = self._locate(row_idx)
        slab, spans = self._ensure_page(p_idx)
        off = int(spans[loc, 0].item())
        ln = int(spans[loc, 1].item())
        return SlabSlice(slab, off, ln)

    def byte_length_If_loaded(self, row_idx: int, fallback: int) -> int:
        p_idx, loc = self._locate(row_idx)
        spans = self._page_spans[p_idx]
        return int(spans[loc, 1].item()) if spans is not None else fallback


class ParquetLazySlice(NamedTuple):
    shard: ParquetOctetShard
    row_idx: int
    hint_length: int = 0

    def read_bytes(self) -> bytes:
        return self.shard.slice_for_row(self.row_idx).read_bytes()

    def view_slice(self) -> SlabSlice:
        return self.shard.slice_for_row(self.row_idx)


def pread_file_slice(path: Path, offset: int, byte_length: int, deflate_bytes: int = 0, gzip_offset: int | None = None) -> bytes:
    """Lock-free `os.pread` reader caching container FDs and closing standalone single-file FDs cleanly."""
    keep_cached = path.suffix.lower() in _CONTAINER_SUFFIXES or offset > 0 or deflate_bytes > 0 or gzip_offset is not None
    fd = _cached_ro_fd(path) if keep_cached else os.open(path, os.O_RDONLY)
    try:
        if deflate_bytes:
            comp = os.pread(fd, deflate_bytes, offset)
            return zlib.decompress(comp, -15)[:byte_length]
        if gzip_offset is None:
            return os.pread(fd, byte_length, offset)
        st_sz = os.fstat(fd).st_size
        comp_all = os.pread(fd, max(0, st_sz - offset), offset)
        plain = zlib.decompress(comp_all, 16 + zlib.MAX_WBITS)
        return plain[gzip_offset:gzip_offset + byte_length]
    finally:
        if not keep_cached:
            os.close(fd)


# ---------------------------------------------------------------------------
# Fast O(enclosures) zero-allocation CCA3 header walker
# ---------------------------------------------------------------------------

def fast_closure_root_and_children(wire_in: bytes | bytearray | memoryview) -> tuple[int, int, list[tuple[int, int, int, int, int]]]:
    """Return `(root_meta_lo, root_meta_hi, [(wire_lo, wire_hi, meta_lo, meta_hi, val_spec), ...])` with zero `ws_ba` allocation."""
    mv = wire_in if isinstance(wire_in, memoryview) else memoryview(wire_in)
    n = len(mv)
    if n < 6 or mv[:4] != CCA3_MAGIC:
        return 0, 0, []
    # Stack frame: [inh_sp, inh_ext, inh_hext, inh_occ, hdr_lo, meta_lo, meta_hi, vspec]
    stack: list[list[int]] = [[0xFF, 0, 0, 0, 0, 0, 0, 0]]
    root_mlo = root_mhi = 0
    kids: list[tuple[int, int, int, int, int]] = []
    pos = 4
    unpack_from = struct.unpack_from
    while pos < n:
        inh_sp, inh_ext, inh_hext, inh_occ, _, inh_mlo, inh_mhi, _ = stack[-1]
        b_mark = mv[pos]
        if b_mark == 0:
            pos += 1
            if len(stack) == 1:
                break
            popped = stack.pop()
            if len(stack) == 2:
                kids.append((popped[4], pos, popped[5], popped[6], popped[7]))
            continue
        if b_mark & 0x80:
            break
        hdr_lo = pos
        pos += 1
        ext, has_ext = inh_ext, bool(inh_hext)
        vspec, has_spec = (inh_sp if inh_sp != 0xFF else 0), (inh_sp != 0xFF)
        if b_mark & BIT_EXTENT:
            ext, pos = decode_varint_buf(mv, pos)
            if ext < 0:
                break
            has_ext = True
        if b_mark & BIT_SPEC:
            if pos >= n or (mv[pos] & 0xC0):
                break
            vspec = mv[pos]
            pos += 1
            has_spec = True
        meta_lo, meta_hi = inh_mlo, inh_mhi
        if b_mark & BIT_META:
            mlen, pos = decode_varint_buf(mv, pos)
            if mlen < 0 or pos + mlen > n:
                break
            meta_lo, meta_hi = pos, pos + mlen
            pos = meta_hi
        if len(stack) == 1:
            root_mlo, root_mhi = meta_lo, meta_hi
        if b_mark & BIT_SUPPORT:
            if not has_ext or ext <= 0:
                break
            if ext == 1 and (b_mark & BIT_VALUES):
                occ = 1
            elif ext <= 64:
                nb = (ext + 7) >> 3
                if pos + nb > n:
                    break
                w_val = int.from_bytes(mv[pos:pos + nb], "little")
                if w_val >> ext:
                    break
                occ = w_val.bit_count()
                pos += nb
            else:
                hp, cap, rw, p_cur = 1, 64, 1, pos
                while cap < ext:
                    cap <<= 6
                    hp += 1
                for lv in range(hp - 1, -1, -1):
                    end_p = p_cur + (rw << 3)
                    if end_p > n:
                        rw = -1
                        break
                    words = unpack_from(f"<{rw}Q", mv, p_cur)
                    if lv < hp - 1 and 0 in words:
                        rw = -1
                        break
                    p_cur = end_p
                    rw = sum(w.bit_count() for w in words)
                if rw < 0:
                    break
                pos = p_cur
                occ = rw
            if (b_mark & BIT_ACCUM) and occ > 0:
                stack[-1][3] += occ
        else:
            occ = inh_occ
        if b_mark & BIT_VALUES:
            if not has_spec:
                break
            bw = _WIDTH_FROM_CODE[vspec & 7]
            vb = (occ * bw + 7) >> 3
            if pos + vb > n:
                break
            pos += vb
        is_leaf = (b_mark & BIT_LEAF) != 0
        if is_leaf:
            if len(stack) == 2:
                kids.append((hdr_lo, pos, meta_lo, meta_hi, vspec))
        else:
            next_occ = 0 if ((b_mark & BIT_SUPPORT) and occ == 0) else (occ if (b_mark & BIT_SUPPORT) else inh_occ)
            stack.append([vspec if has_spec else inh_sp, ext, int(has_ext), next_occ, hdr_lo, meta_lo, meta_hi, vspec])
    return root_mlo, root_mhi, kids


def fast_closure_top_children(wire_in: bytes | bytearray | memoryview) -> list[tuple[int, int, int, int]]:
    """Return `(wire_lo, wire_hi, meta_lo, meta_hi)` for all direct children of root enclosure 0."""
    _, _, kids = fast_closure_root_and_children(wire_in)
    return [(wlo, whi, mlo, mhi) for wlo, whi, mlo, mhi, _ in kids]


def fast_closure_has_ge2_children(wire_in: bytes | bytearray | memoryview) -> bool:
    return len(fast_closure_top_children(wire_in)) >= 2


def fast_closure_prompt_byte_cut(wire_in: bytes | bytearray | memoryview, fallback_frac: float) -> int:
    mv = wire_in if isinstance(wire_in, memoryview) else memoryview(wire_in)
    kids = fast_closure_top_children(mv)
    if len(kids) >= 2:
        wlo, _, mlo, mhi = kids[-1]
        if mhi - mlo >= 4 and mv[mlo:mlo + 4] == b"TEXT":
            return wlo
        target_b = len(mv) * max(0.05, min(0.95, float(fallback_frac)))
        best_c = min(kids[:-1], key=lambda k: abs(k[1] - target_b))
        return best_c[1]
    return max(1, int(len(mv) * fallback_frac))


def fast_beam_ccls_spatial_band(
    wire: bytes,
    *,
    drop_finest_levels: int = 2,
    max_band: int = 1,
    target_tags: tuple[bytes, ...] | None = None,
    text_tag_only: bool = False,
) -> tuple[bytes, int]:
    """Single zero-`detokenize` spatial/band beam slicer shared by PAGE and CU01 closures."""
    mv = memoryview(wire)
    rm_lo, rm_hi, kids = fast_closure_root_and_children(mv)
    if not kids or rm_hi <= rm_lo:
        return wire, 0
    if drop_finest_levels <= 0 and max_band >= 2:
        start_k = 1 if text_tag_only else 0
        cut0 = next(
            (kids[k][0] for k in range(start_k, len(kids)) if (kids[k][4] & 0x1F) == SPEC_U8),
            0 if text_tag_only else len(wire),
        )
        return wire, cut0
    rm = mv[rm_lo:rm_hi]
    target_ds: dict[int, int] = {}
    if len(rm) >= 16 and rm[:4] == CCLS_MAGIC:
        _, _, _, n_fr, dmlen = struct.unpack_from("<4s4sHHI", rm, 0)
        for k in range(n_fr):
            off = 16 + dmlen + k * 24
            if off + 24 <= len(rm):
                t4, _, _, _, _, _, cw, _, ch, _ = struct.unpack_from("<4sBBHHHIIHH", rm, off)
                if target_tags is None or bytes(t4) in target_tags:
                    m_dim = max(cw, ch)
                    target_ds[k] = (m_dim - 1).bit_length() if m_dim > 1 else 0

    out = bytearray(mv[:kids[0][0]])
    cur = kids[0][0]
    post_cut = 0
    unpack_4h = struct.Struct("<HHHH").unpack_from
    for wlo, whi, mlo, mhi, vsp in kids:
        if wlo > cur:
            out.extend(mv[cur:wlo])
        keep_k = True
        if vsp == SPEC_S8 and (mhi - mlo) == 8:
            r_ord, b_cb_lid, _, _ = unpack_4h(mv, mlo)
            if r_ord in target_ds:
                band, lid = b_cb_lid & 3, (b_cb_lid >> 8) & 0xFF
                max_level = max(0, target_ds[r_ord] - int(drop_finest_levels))
                if (lid >> 1) > max_level or band > int(max_band):
                    keep_k = False
        if keep_k:
            if post_cut == 0 and (vsp & 0x1F) == SPEC_U8:
                if not text_tag_only or ((mhi - mlo) >= 4 and mv[mlo:mlo + 4] == b"TEXT"):
                    post_cut = len(out)
            out.extend(mv[wlo:whi])
        cur = whi
    if cur < len(mv):
        out.extend(mv[cur:])
    return bytes(out), post_cut


def fast_closure_prefix_budget_bytes(wire_in: bytes | bytearray | memoryview, max_bytes: int) -> bytes:
    """Cut an arbitrarily large CCA3 closure cleanly on an exact top-level child boundary <= max_bytes."""
    mv = wire_in if isinstance(wire_in, memoryview) else memoryview(wire_in)
    if max_bytes <= 0 or len(mv) <= max_bytes:
        return bytes(mv)
    kids = fast_closure_top_children(mv)
    if not kids:
        return bytes(mv[:max_bytes])
    chosen_hi = kids[0][1]
    for _, whi, _, _ in kids:
        if whi + 1 <= max_bytes:
            chosen_hi = whi
        else:
            break
    return bytes(mv[:chosen_hi]) + b"\x00\x00"


# ---------------------------------------------------------------------------
# Zero-SQLite Columnar In-Memory Query Engine (`MemoryDBSource` replacement)
# ---------------------------------------------------------------------------

_SQL_SELECT_RE = re.compile(
    r"^\s*SELECT\s+(?P<cols>.+?)\s+FROM\s+(?P<table>[A-Za-z_][A-Za-z0-9_]*)"
    r"(?:\s+WHERE\s+(?P<where>.+?))?"
    r"(?:\s+ORDER\s+BY\s+(?P<order>.+?))?"
    r"(?:\s+LIMIT\s+(?P<limit>\d+))?\s*;?\s*$",
    re.IGNORECASE | re.DOTALL,
)

_SQL_TOK_RE = re.compile(
    r"\s*(?:(\()|(\))|(,)|(!=|<>|<=|>=|=|<|>)|"
    r"'((?:''|[^'])*)'|\"((?:\"\"|[^\"])*)\"|"
    r"(-?\d+(?:\.\d+)?)|([A-Za-z_][A-Za-z0-9_]*))"
)


def _tokenize_where(expr: str) -> list[tuple[str, Any]]:
    pos, n = 0, len(expr)
    out: list[tuple[str, Any]] = []
    while pos < n:
        m = _SQL_TOK_RE.match(expr, pos)
        if m is None:
            raise ValueError(f"Unsupported SQL predicate syntax at: {expr[pos:pos + 32]!r}")
        pos = m.end()
        lp, rp, cm, op, sq, dq, num, ident = m.groups()
        if lp:
            out.append(("LP", "("))
        elif rp:
            out.append(("RP", ")"))
        elif cm:
            out.append(("COMMA", ","))
        elif op:
            out.append(("OP", "!=" if op == "<>" else op))
        elif sq is not None:
            out.append(("LIT", sq.replace("''", "'")))
        elif dq is not None:
            out.append(("LIT", dq.replace('""', '"')))
        elif num is not None:
            out.append(("LIT", float(num) if "." in num else int(num)))
        elif ident is not None:
            up = ident.upper()
            if up in ("AND", "OR", "NOT", "IN", "LIKE", "IS", "NULL", "TRUE", "FALSE"):
                out.append((up, up))
            else:
                out.append(("ID", ident))
    return out


def _like_to_fnmatch(pat: str) -> str:
    out = []
    for ch in pat:
        match ch:
            case "%":
                out.append("*")
            case "_":
                out.append("?")
            case "[" | "]" | "*" | "?":
                out.append(f"[{ch}]")
            case _:
                out.append(ch)
    return "".join(out)


def _compile_where_predicate(expr: str):
    toks = _tokenize_where(expr)
    cur = 0

    def peek() -> tuple[str, Any]:
        return toks[cur] if cur < len(toks) else ("EOF", None)

    def eat(expected: str | None = None) -> tuple[str, Any]:
        nonlocal cur
        t = peek()
        if expected is not None and t[0] != expected:
            raise ValueError(f"Expected {expected}, got {t}")
        cur += 1
        return t

    def parse_or():
        lhs = parse_and()
        while peek()[0] == "OR":
            eat("OR")
            rhs = parse_and()
            prev = lhs
            lhs = lambda row, a=prev, b=rhs: bool(a(row) or b(row))
        return lhs

    def parse_and():
        lhs = parse_not()
        while peek()[0] == "AND":
            eat("AND")
            rhs = parse_not()
            prev = lhs
            lhs = lambda row, a=prev, b=rhs: bool(a(row) and b(row))
        return lhs

    def parse_not():
        if peek()[0] == "NOT":
            eat("NOT")
            sub = parse_not()
            return lambda row, s=sub: not s(row)
        return parse_atom()

    def parse_val():
        kind, val = eat()
        match kind:
            case "LIT":
                return lambda _row, v=val: v
            case "TRUE":
                return lambda _row: 1
            case "FALSE":
                return lambda _row: 0
            case "NULL":
                return lambda _row: None
            case "ID":
                col = str(val).lower()
                return lambda row, c=col: row.get(c)
            case _:
                raise ValueError(f"Unexpected SQL value token {kind}:{val}")

    def parse_atom():
        if peek()[0] == "LP":
            eat("LP")
            sub = parse_or()
            eat("RP")
            return sub
        lhs = parse_val()
        nxt = peek()[0]
        if nxt == "IS":
            eat("IS")
            neg = False
            if peek()[0] == "NOT":
                eat("NOT")
                neg = True
            eat("NULL")
            return (lambda row, a=lhs: a(row) is not None) if neg else (lambda row, a=lhs: a(row) is None)
        neg_op = False
        if nxt == "NOT":
            eat("NOT")
            neg_op = True
            nxt = peek()[0]
        if nxt == "IN":
            eat("IN")
            eat("LP")
            vals = [parse_val()({})]
            while peek()[0] == "COMMA":
                eat("COMMA")
                vals.append(parse_val()({}))
            eat("RP")
            vset = frozenset(vals)
            return (lambda row, a=lhs, s=vset: a(row) not in s) if neg_op else (lambda row, a=lhs, s=vset: a(row) in s)
        if nxt == "LIKE":
            eat("LIKE")
            pat = _like_to_fnmatch(str(parse_val()({})).lower())
            return (
                (lambda row, a=lhs, p=pat: not fnmatch.fnmatchcase(str(a(row) or "").lower(), p))
                if neg_op
                else (lambda row, a=lhs, p=pat: fnmatch.fnmatchcase(str(a(row) or "").lower(), p))
            )
        if nxt == "OP":
            op = eat("OP")[1]
            rhs = parse_val()
            match op:
                case "=":
                    return lambda row, a=lhs, b=rhs: a(row) == b(row)
                case "!=":
                    return lambda row, a=lhs, b=rhs: a(row) != b(row)
                case "<":
                    return lambda row, a=lhs, b=rhs: (a(row) is not None and b(row) is not None and a(row) < b(row))
                case "<=":
                    return lambda row, a=lhs, b=rhs: (a(row) is not None and b(row) is not None and a(row) <= b(row))
                case ">":
                    return lambda row, a=lhs, b=rhs: (a(row) is not None and b(row) is not None and a(row) > b(row))
                case ">=":
                    return lambda row, a=lhs, b=rhs: (a(row) is not None and b(row) is not None and a(row) >= b(row))
        return lambda row, a=lhs: bool(a(row))

    pred = parse_or()
    if cur != len(toks):
        raise ValueError(f"Unparsed trailing SQL tokens: {toks[cur:]!r}")
    return pred


def query_memory_db_records(src: Any, inputs, mime_fn):
    """Execute `MemoryDBSource` filter/order/projection lazily over columnar metadata (zero SQLite, zero payload reads)."""
    m = _SQL_SELECT_RE.match(src.query.strip())
    if m is None:
        raise ValueError(f"MemoryDBSource {src.name}: unsupported query syntax {src.query!r}")
    col_map: dict[str, str] = {}
    for raw_c in m.group("cols").split(","):
        c_s = raw_c.strip()
        if c_s == "*":
            for k in ("id", "source", "name", "uri", "mime", "octets", "parent_id", "byte_length", "raw_bytes"):
                col_map[k] = k
        else:
            parts = re.split(r"\s+AS\s+|\s+", c_s, maxsplit=1, flags=re.IGNORECASE)
            src_c = parts[0].strip().lower()
            alias_c = (parts[1].strip() if len(parts) > 1 else parts[0].strip()).lower()
            col_map[alias_c] = src_c

    pred = _compile_where_predicate(m.group("where")) if m.group("where") else None
    matched_rows: list[tuple[dict[str, Any], Any]] = []
    for idx_1, rec in enumerate(inputs, start=1):
        meta = {
            "id": idx_1,
            "source": rec.source,
            "name": rec.name,
            "uri": rec.uri,
            "mime": rec.mime,
            "parent_id": rec.parent_id,
            "byte_length": rec.byte_length,
            "raw_bytes": rec.raw_bytes or rec.byte_length,
        }
        if pred is None or pred(meta):
            matched_rows.append((meta, rec))

    if order_clause := m.group("order"):
        for term in reversed([t.strip() for t in order_clause.split(",") if t.strip()]):
            toks_o = term.split()
            o_col = col_map.get(toks_o[0].lower(), toks_o[0].lower())
            desc = len(toks_o) > 1 and toks_o[1].upper() == "DESC"
            matched_rows.sort(key=lambda pair, c=o_col: pair[0].get(c, 0), reverse=desc)

    lim = int(m.group("limit")) if m.group("limit") else 0
    if src.limit and (lim == 0 or src.limit < lim):
        lim = int(src.limit)
    if lim > 0:
        matched_rows = matched_rows[:lim]

    name_alias = src.name_column.lower()
    mime_alias = src.mime_column.lower()
    name_src = col_map.get(name_alias, name_alias)
    mime_src = col_map.get(mime_alias, mime_alias)

    for out_i, (meta, rec) in enumerate(matched_rows):
        nm = str(meta.get(name_src, f"db_{out_i}"))
        mm_val = meta.get(mime_src)
        mm = mime_fn(nm, str(mm_val) if mm_val is not None else "")
        yield (
            nm,
            f"memory_db://{src.name}/{out_i}",
            mm,
            rec.byte_length,
            rec.backing,
            rec.parent_id or nm,
            rec.raw_bytes or rec.byte_length,
        )


# ---------------------------------------------------------------------------
# Unified-Memory Columnar CSR SlabDB (`CorpusSlabViews`, `MaterializedIndexView`, `CorpusSlab`)
# ---------------------------------------------------------------------------

class CorpusSlabViews(NamedTuple):
    n_rows: int
    row_state_u8: torch.Tensor
    src_id_i16: torch.Tensor
    split_u8: torch.Tensor
    modality_u8: torch.Tensor
    raw_bytes_i64: torch.Tensor
    prompt_byte_i64: torch.Tensor
    prompt_tok_i64: torch.Tensor
    wire_span_i64: torch.Tensor
    tok_span_i64: torch.Tensor
    wire_arena_u8: torch.Tensor
    ids_arena_u16: torch.Tensor
    scopes_arena_u16: torch.Tensor


class MaterializedIndexView(NamedTuple):
    row_ids_i64: torch.Tensor
    cum_tokens_i64: torch.Tensor
    cum_pairs_i64: torch.Tensor
    cum_bytes_i64: torch.Tensor
    total_tokens: int
    total_pairs: int
    total_bytes: int


class CorpusSlab:
    """Zero-GIL, `MAP_SHARED` unified-memory columnar CSR store for arbitrary-size DeclaredClosures.

    - Metadata & file/Parquet slice descriptors register in O(N) without reading payload bytes.
    - Touching any subset of rows asynchronously `os.pread`s / inflates their wires into `wire_arena_u8`
      and batch-tokenizes them on the fused Metal/ANE engine (`encode_wires_batch_fused`) straight into
      `ids_arena_u16` and `scopes_arena_u16` (`MAP_SHARED`, zero `PyBytes` retention).
    - Supports O(log M) `torch.searchsorted` vectorized `(B, L)` window gather (`sample_packed_windows`).
    """

    def __init__(
        self,
        records: tuple[Any, ...],
        *,
        src_id_by_name: dict[str, int],
        split_fn,
        coarse_stage_fraction: float = 0.5,
        initial_wire_cap: int = 32 * 1024 * 1024,
        initial_tok_cap: int = 16 * 1024 * 1024,
        slab_dir: Path | None = None,
    ) -> None:
        n = len(records)
        self.records = records
        self.n_rows = n
        self.coarse_stage_fraction = float(coarse_stage_fraction)
        self._slab_dir = slab_dir
        self._arena_lock = threading.Lock()

        # Columnar fixed-stride metadata slab in MAP_SHARED unified memory (72 bytes/row)
        meta_bytes = max(4096, n * 72 + 256)
        meta_u8, _ = _alloc_shared_u8(meta_bytes, (slab_dir / "meta.slab") if slab_dir else None)
        self._meta_u8 = meta_u8
        off = 0

        def col(dtype: torch.dtype, elem_sz: int, shape: tuple[int, ...]) -> torch.Tensor:
            nonlocal off
            off = (off + 7) & ~7
            cnt = 1
            for s in shape:
                cnt *= s
            nbytes = cnt * elem_sz
            v = meta_u8[off:off + nbytes].view(dtype).reshape(shape)
            off += nbytes
            return v

        self.row_state_u8 = col(torch.uint8, 1, (max(1, n),))[:n]
        self.is_cca3_u8 = col(torch.uint8, 1, (max(1, n),))[:n]
        self.src_id_i16 = col(torch.int16, 2, (max(1, n),))[:n]
        self.split_u8 = col(torch.uint8, 1, (max(1, n),))[:n]
        self.modality_u8 = col(torch.uint8, 1, (max(1, n),))[:n]
        self.raw_bytes_i64 = col(torch.int64, 8, (max(1, n),))[:n]
        self.prompt_byte_i64 = col(torch.int64, 8, (max(1, n),))[:n]
        self.prompt_tok_i64 = col(torch.int64, 8, (max(1, n),))[:n]
        self.wire_span_i64 = col(torch.int64, 8, (max(1, n), 2))[:n]
        self.tok_span_i64 = col(torch.int64, 8, (max(1, n), 2))[:n]

        if n > 0:
            src_arr = array("h", (int(src_id_by_name.get(r.source, 0)) for r in records))
            spl_arr = array("B", (1 if split_fn(r.parent_id) == "holdout" else 0 for r in records))
            raw_arr = array("q", (int(r.raw_bytes or r.byte_length) for r in records))
            self.src_id_i16.copy_(torch.frombuffer(src_arr, dtype=torch.int16))
            self.split_u8.copy_(torch.frombuffer(spl_arr, dtype=torch.uint8))
            self.raw_bytes_i64.copy_(torch.frombuffer(raw_arr, dtype=torch.int64))
            self.row_state_u8.fill_(ROW_INDEXED)

        wire_u8, _ = _alloc_shared_u8(initial_wire_cap, (slab_dir / "wire.slab") if slab_dir else None)
        ids_u8, _ = _alloc_shared_u8(initial_tok_cap * 2, (slab_dir / "ids.slab") if slab_dir else None)
        sc_u8, _ = _alloc_shared_u8(initial_tok_cap * 2, (slab_dir / "scopes.slab") if slab_dir else None)
        self._wire_u8 = wire_u8
        self._ids_u8 = ids_u8
        self._sc_u8 = sc_u8
        self._wire_used = 0
        self._tok_used = 0

    @property
    def wire_arena_u8(self) -> torch.Tensor:
        return self._wire_u8[:self._wire_used]

    @property
    def ids_arena_u16(self) -> torch.Tensor:
        return self._ids_u8.view(torch.uint16)[:self._tok_used]

    @property
    def scopes_arena_u16(self) -> torch.Tensor:
        return self._sc_u8.view(torch.uint16)[:self._tok_used]

    def views(self) -> CorpusSlabViews:
        return CorpusSlabViews(
            self.n_rows,
            self.row_state_u8,
            self.src_id_i16,
            self.split_u8,
            self.modality_u8,
            self.raw_bytes_i64,
            self.prompt_byte_i64,
            self.prompt_tok_i64,
            self.wire_span_i64,
            self.tok_span_i64,
            self.wire_arena_u8,
            self.ids_arena_u16,
            self.scopes_arena_u16,
        )

    def _reserve_wire(self, add_bytes: int) -> int:
        need = self._wire_used + add_bytes
        if need > int(self._wire_u8.numel()):
            new_cap = max(need, int(self._wire_u8.numel()) * 2)
            grown, _ = _alloc_shared_u8(new_cap)
            if self._wire_used > 0:
                grown[:self._wire_used].copy_(self._wire_u8[:self._wire_used])
            self._wire_u8 = grown
        off = self._wire_used
        self._wire_used += add_bytes
        return off

    def _reserve_tokens(self, add_tokens: int) -> int:
        need_b = (self._tok_used + add_tokens) * 2
        if need_b > int(self._ids_u8.numel()):
            new_cap_b = max(need_b, int(self._ids_u8.numel()) * 2)
            g_ids, _ = _alloc_shared_u8(new_cap_b)
            g_sc, _ = _alloc_shared_u8(new_cap_b)
            used_b = self._tok_used * 2
            if used_b > 0:
                g_ids[:used_b].copy_(self._ids_u8[:used_b])
                g_sc[:used_b].copy_(self._sc_u8[:used_b])
            self._ids_u8 = g_ids
            self._sc_u8 = g_sc
        off = self._tok_used
        self._tok_used += add_tokens
        return off

    def ensure_tokenized_rows(
        self,
        row_ids: list[int] | tuple[int, ...] | torch.Tensor,
        vocab: Any,
        *,
        mux_fn=None,
        pool: ThreadPoolExecutor | None = None,
    ) -> None:
        """Lazily & asynchronously materialize + batch-tokenize missing rows into the MAP_SHARED slab."""
        from .fused_views import encode_wires_batch_fused

        idxs = row_ids.tolist() if isinstance(row_ids, torch.Tensor) else list(row_ids)
        missing = [int(i) for i in dict.fromkeys(idxs) if 0 <= int(i) < self.n_rows and int(self.row_state_u8[int(i)].item()) < ROW_TOKENS_READY]
        if not missing:
            return

        def _load_wire_one(r_i: int) -> tuple[int, bytes, int, bool]:
            rec = self.records[r_i]
            raw = rec.read_bytes()
            is_cca3 = len(raw) >= 4 and raw[:4] == CCA3_MAGIC
            if is_cca3 or mux_fn is None:
                wire = raw
            else:
                wire, _ = mux_fn(raw, rec.name)
            cut_b = fast_closure_prompt_byte_cut(wire, self.coarse_stage_fraction)
            return r_i, wire, cut_b, is_cca3

        loaded: list[tuple[int, bytes, int, bool]] = []
        if pool is not None and len(missing) > 1:
            futs = [pool.submit(_load_wire_one, r_i) for r_i in missing]
            done_set: set[Future] = set(futs)
            while done_set:
                fin, done_set = wait(done_set, return_when=FIRST_COMPLETED)
                for f in fin:
                    loaded.append(f.result())
        else:
            for r_i in missing:
                loaded.append(_load_wire_one(r_i))

        # Batch fused GPU/ANE Viterbi tokenization in chunks of up to 8 MiB wire bytes
        pos = 0
        while pos < len(loaded):
            chunk: list[tuple[int, bytes, int, bool]] = []
            chunk_b = 0
            while pos < len(loaded) and (not chunk or (len(chunk) < 256 and chunk_b + len(loaded[pos][1]) <= 8_388_608)):
                chunk.append(loaded[pos])
                chunk_b += len(loaded[pos][1])
                pos += 1
            wires = [w for _, w, _, _ in chunk]
            cuts = [cb for _, _, cb, _ in chunk]
            ids_u16, sc_u16, ib, _ = encode_wires_batch_fused(wires, vocab, cuts)
            tot_t = int(ids_u16.numel())
            with self._arena_lock:
                still_need = [k for k, (r_i, _, _, _) in enumerate(chunk) if int(self.row_state_u8[r_i].item()) < ROW_TOKENS_READY]
                if not still_need:
                    continue
                w_off0 = self._reserve_wire(chunk_b)
                t_off0 = self._reserve_tokens(tot_t)
                if tot_t > 0:
                    self._ids_u8.view(torch.uint16)[t_off0:t_off0 + tot_t].copy_(ids_u16)
                    self._sc_u8.view(torch.uint16)[t_off0:t_off0 + tot_t].copy_(sc_u16)
                w_cur = w_off0
                ib_list = ib.tolist()
                for k, (r_i, w_b, cut_b, is_cca3) in enumerate(chunk):
                    w_len = len(w_b)
                    if w_len > 0:
                        ctypes.memmove(int(self._wire_u8.data_ptr()) + w_cur, w_b, w_len)
                    if int(self.row_state_u8[r_i].item()) < ROW_TOKENS_READY:
                        t_st, t_ln, p_tok = int(ib_list[k][0]), int(ib_list[k][1]), int(ib_list[k][2])
                        self.wire_span_i64[r_i, 0] = w_cur
                        self.wire_span_i64[r_i, 1] = w_len
                        self.tok_span_i64[r_i, 0] = t_off0 + t_st
                        self.tok_span_i64[r_i, 1] = t_ln
                        self.prompt_byte_i64[r_i] = cut_b
                        self.prompt_tok_i64[r_i] = p_tok
                        self.is_cca3_u8[r_i] = int(is_cca3)
                        self.row_state_u8[r_i] = ROW_TOKENS_READY
                    w_cur += w_len

    def row_token_views(self, row_idx: int, *, is_chat: bool = False) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        """Zero-copy `(ids_u16, scopes_u16, prompt_tok_len, raw_bytes)` tensor slices from the unified slab."""
        t_off = int(self.tok_span_i64[row_idx, 0].item())
        t_len = int(self.tok_span_i64[row_idx, 1].item())
        ids_v = self._ids_u8.view(torch.uint16)[t_off:t_off + t_len]
        sc_v = self._sc_u8.view(torch.uint16)[t_off:t_off + t_len]
        p_tok = int(self.prompt_tok_i64[row_idx].item()) if is_chat else 0
        raw_b = int(self.raw_bytes_i64[row_idx].item())
        return ids_v, sc_v, p_tok, raw_b

    def row_wire_view(self, row_idx: int) -> SlabSlice:
        w_off = int(self.wire_span_i64[row_idx, 0].item())
        w_len = int(self.wire_span_i64[row_idx, 1].item())
        return SlabSlice(self._wire_u8, w_off, w_len)

    def query_index(
        self,
        *,
        split: str | None = "train",
        src_ids: tuple[int, ...] | None = None,
    ) -> MaterializedIndexView:
        """Vectorized columnar predicate scan + cumulative prefix offsets (`AssocScan` / `torch.cumsum`)."""
        if self.n_rows == 0:
            z = torch.empty(0, dtype=torch.int64)
            return MaterializedIndexView(z, z, z, z, 0, 0, 0)
        mask = self.row_state_u8 == ROW_TOKENS_READY
        if split is not None:
            want_sp = 1 if split == "holdout" else 0
            mask = mask & (self.split_u8 == want_sp)
        if src_ids is not None:
            s_mask = torch.zeros_like(mask)
            for sid in src_ids:
                s_mask = s_mask | (self.src_id_i16 == int(sid))
            mask = mask & s_mask
        rids = mask.nonzero(as_tuple=True)[0].to(torch.int64)
        if rids.numel() == 0:
            z = torch.empty(0, dtype=torch.int64)
            return MaterializedIndexView(z, z, z, z, 0, 0, 0)
        tlens = self.tok_span_i64[rids, 1]
        pairs = (tlens - 1).clamp_min(0)
        keep_p = pairs > 0
        rids = rids[keep_p]
        if rids.numel() == 0:
            z = torch.empty(0, dtype=torch.int64)
            return MaterializedIndexView(z, z, z, z, 0, 0, 0)
        tlens = tlens[keep_p]
        pairs = pairs[keep_p]
        rbytes = self.raw_bytes_i64[rids]
        cum_t = torch.cumsum(tlens, dim=0)
        cum_p = torch.cumsum(pairs, dim=0)
        cum_b = torch.cumsum(rbytes, dim=0)
        return MaterializedIndexView(
            rids,
            cum_t,
            cum_p,
            cum_b,
            int(cum_t[-1].item()),
            int(cum_p[-1].item()),
            int(cum_b[-1].item()),
        )

    def sample_packed_windows(
        self,
        idx_view: MaterializedIndexView,
        *,
        seed: int,
        step_ordinal: int,
        batch_size: int,
        seq_len: int,
        is_chat: bool = False,
        batch_cls=None,
    ):
        """O(log M) vectorized `torch.searchsorted` + 2D unified-memory gather for `(B, L)` training windows.

        Zero Python token loops, zero `array('H')` copies, zero `.count(0.0)`, exact closure causal domain IDs.
        """
        if idx_view.total_pairs <= 0:
            raise ValueError("MaterializedIndexView has zero token pairs")
        b, l = int(batch_size), int(seq_len)
        tot_p = idx_view.total_pairs
        row_seeds = splitmix64_tensor(
            torch.arange(b, dtype=torch.int64) + mix_uint64_scalar(int(seed) ^ (int(step_ordinal) * 0x9E3779B97F4A7C15))
        )
        starts = ((row_seeds >> 1) & 0x7FFFFFFFFFFFFFFF) % tot_p
        coords = (starts[:, None] + torch.arange(l, dtype=torch.int64)[None, :]) % tot_p
        flat_c = coords.reshape(-1)

        slots = torch.searchsorted(idx_view.cum_pairs_i64, flat_c, right=True)
        slots = slots.clamp_max(idx_view.row_ids_i64.numel() - 1)
        prev_cum = torch.where(slots > 0, idx_view.cum_pairs_i64[(slots - 1).clamp_min(0)], 0)
        local_pos = flat_c - prev_cum
        rids = idx_view.row_ids_i64[slots]

        tok_starts = self.tok_span_i64[rids, 0]
        tok_lens = self.tok_span_i64[rids, 1]
        pairs_doc = (tok_lens - 1).clamp_min(1)
        arena_idx = tok_starts + local_pos

        ids_flat = self._ids_u8.view(torch.uint16)
        sc_flat = self._sc_u8.view(torch.uint16)
        x_ids = ids_flat[arena_idx].view(b, l)
        y_ids = ids_flat[arena_idx + 1].view(b, l)
        scopes = sc_flat[arena_idx].view(b, l)

        slots_2d = slots.view(b, l)
        same_next = torch.ones((b, l), dtype=torch.bool)
        if l > 1:
            same_next[:, :-1] = (slots_2d[:, :-1] == slots_2d[:, 1:]) & (
                local_pos.view(b, l)[:, :-1] + 1 == local_pos.view(b, l)[:, 1:]
            )
        has_cut = bool((~same_next[:, :-1]).any().item()) if l > 1 else False
        doc_ids = None
        if has_cut:
            jumps = torch.zeros((b, l), dtype=torch.int32)
            jumps[:, 1:] = (~same_next[:, :-1]).to(torch.int32)
            row_off = (torch.arange(b, dtype=torch.int32) * (l + 1))[:, None]
            doc_ids = torch.cumsum(jumps, dim=1, dtype=torch.int32) + row_off

        valid = local_pos + 1 < tok_lens
        if is_chat:
            p_tok = self.prompt_tok_i64[rids]
            valid = valid & (local_pos + 1 >= p_tok)
        loss_mask = valid.to(torch.float32).view(b, l)
        valid_tokens = int(valid.sum().item())
        raw_bytes = float((self.raw_bytes_i64[rids].to(torch.float64) / pairs_doc.to(torch.float64)).sum().item())

        if batch_cls is not None:
            return batch_cls(x_ids, y_ids, scopes, doc_ids, loss_mask, valid_tokens, raw_bytes)
        return x_ids, y_ids, scopes, doc_ids, loss_mask, valid_tokens, raw_bytes


# ---------------------------------------------------------------------------
# Vectorized Streaming Token Packer & Async Double/Quad-Buffered Prefetcher
# ---------------------------------------------------------------------------

class TokenizedSpan(NamedTuple):
    ids_u16: torch.Tensor
    scopes_u16: torch.Tensor
    prompt_tok_len: int
    raw_bytes: int


def iter_packed_tensor_windows(spans_iter, batch_size: int, seq_len: int, batch_cls):
    """Pack streaming `TokenizedSpan` tensors into `(B, L)` `PackedBatch`es using C++ tensor slice copies."""
    b, l = int(batch_size), int(seq_len)
    shape, capacity = (b, l), b * l
    cur = next(spans_iter, None)
    lo = 0
    while cur is not None and int(cur.ids_u16.numel()) < 2:
        cur = next(spans_iter, None)
    while cur is not None:
        x = torch.zeros(capacity, dtype=torch.uint16)
        y = torch.zeros(capacity, dtype=torch.uint16)
        sc = torch.zeros(capacity, dtype=torch.uint16)
        dom = torch.zeros(capacity, dtype=torch.int32)
        msk = torch.zeros(capacity, dtype=torch.float32)
        pos = slot = 0
        packed = False
        raw_bytes = 0.0
        while pos < capacity and cur is not None:
            pairs = int(cur.ids_u16.numel()) - 1
            if pairs <= lo:
                cur = next(spans_iter, None)
                while cur is not None and int(cur.ids_u16.numel()) < 2:
                    cur = next(spans_iter, None)
                lo = 0
                continue
            take = min(capacity - pos, pairs - lo)
            hi = lo + take
            x[pos:pos + take].copy_(cur.ids_u16[lo:hi])
            y[pos:pos + take].copy_(cur.ids_u16[lo + 1:hi + 1])
            sc[pos:pos + take].copy_(cur.scopes_u16[lo:hi])
            dom[pos:pos + take].fill_(slot)
            p_tok = cur.prompt_tok_len
            if p_tok <= lo + 1:
                msk[pos:pos + take].fill_(1.0)
            elif p_tok < hi + 1:
                z = p_tok - (lo + 1)
                msk[pos + z:pos + take].fill_(1.0)
            packed |= (pos % l) != 0
            raw_bytes += float(cur.raw_bytes) * (float(take) / float(pairs))
            pos += take
            lo = hi
            slot += 1
            if lo >= pairs:
                cur = next(spans_iter, None)
                while cur is not None and int(cur.ids_u16.numel()) < 2:
                    cur = next(spans_iter, None)
                lo = 0
        valid_tokens = int(msk.count_nonzero().item())
        yield batch_cls(
            x.view(shape),
            y.view(shape),
            sc.view(shape),
            dom.view(shape) if packed else None,
            msk.view(shape),
            valid_tokens,
            raw_bytes,
        )


class AsyncIteratorPrefetcher:
    """Background bounded ring-buffer prefetcher so consumers never stall on producer latency."""

    __slots__ = ("_q", "_stop", "_thread")

    def __init__(self, make_iter, max_ahead: int = 4) -> None:
        self._q: queue.Queue = queue.Queue(maxsize=max(1, int(max_ahead)))
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, args=(make_iter,), daemon=True)
        self._thread.start()

    def _run(self, make_iter) -> None:
        try:
            it = make_iter()
            for item in it:
                while not self._stop.is_set():
                    try:
                        self._q.put((True, item), timeout=0.05)
                        break
                    except queue.Full:
                        continue
                if self._stop.is_set():
                    return
            while not self._stop.is_set():
                try:
                    self._q.put((None, None), timeout=0.05)
                    break
                except queue.Full:
                    continue
        except BaseException as exc:
            while not self._stop.is_set():
                try:
                    self._q.put((False, exc), timeout=0.05)
                    break
                except queue.Full:
                    continue

    def close(self) -> None:
        self._stop.set()
        while not self._q.empty():
            try:
                self._q.get_nowait()
            except queue.Empty:
                break

    def __del__(self) -> None:
        self.close()

    def __iter__(self):
        return self

    def __next__(self):
        status, payload = self._q.get()
        if status is None:
            self.close()
            raise StopIteration
        if status is False:
            self.close()
            raise payload
        return payload
