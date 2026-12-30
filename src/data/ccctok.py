"""ccctok — causal closure collapsing tokenizer (single multi-root progressive CCA3 wire implementation, zero C/C++)."""
from __future__ import annotations
from array import array
from functools import lru_cache
import struct
from typing import NamedTuple
import torch

from .finite_schedule import (
    CHIRP_RATES,
    chirplet_temporal_stage,
    cola_window_frame as window_ola_analysis,
    cola_window_synthesize,
    invert_unitary_chirp_1d as _chirp1d_inv,
)
from .source_sampling import mix_uint64_scalar as splitmix64_u64

CCA3_MAGIC, CCLS_MAGIC, CC01_TAG = b"CCA3", b"CCLS", b"CC01"
FOURCC_CC01 = int.from_bytes(CC01_TAG, "little")
BIT_EXTENT, BIT_SPEC, BIT_META, BIT_SUPPORT, BIT_VALUES, BIT_LEAF, BIT_ACCUM = 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40
SPEC_U8, SPEC_S8, SPEC_S16 = 0x04, 0x0C, 0x0D
SPAN_LITERAL, SPAN_STREAM, SPAN_ENCLOSURE, SPAN_HEADER, SPAN_META, SPAN_SUPPORT, SPAN_VALUES, SPAN_CLOSE = 0, 1, 2, 3, 4, 5, 6, 7
SPAN_VALUES_KIND = SPAN_VALUES
ROLE_NAMES = {3: "header", 4: "metadata", 5: "support", 6: "values", 7: "close"}
_WIDTH_FROM_CODE = (0, 1, 2, 4, 8, 16, 32, 64)
_UINT64_MASK = (1 << 64) - 1
_CCLS_HDR = struct.Struct("<4s4sHHI")
_FROOT_HDR = struct.Struct("<4sBBHHHIIHH")

CCASpan = NamedTuple("CCASpan", [("parent", int), ("owner", int), ("kind", int), ("spec", int), ("mark", int), ("wire_lo", int), ("wire_hi", int), ("scope_u16", int)])
CCAEnclosure = NamedTuple("CCAEnclosure", [("parent", int), ("span_idx", int), ("mark", int), ("val_spec", int), ("extent", int), ("wire_lo", int), ("wire_hi", int), ("meta_lo", int), ("meta_hi", int), ("sup_lo", int), ("sup_hi", int), ("val_lo", int), ("val_hi", int), ("occ_count", int), ("complete", bool), ("intact", bool)])
_CASE_RANGES = ((65, 90, 32, False), (0xC0, 0xD6, 32, False), (0xD8, 0xDE, 32, False), (0x100, 0x12E, 1, True), (0x132, 0x136, 1, True), (0x139, 0x147, 1, True), (0x14A, 0x176, 1, True), (0x179, 0x17D, 1, True), (0x391, 0x3A1, 32, False), (0x3A3, 0x3AB, 32, False), (0x400, 0x40F, 80, False), (0x410, 0x42F, 32, False))


class ByteRoot(NamedTuple):
    """Pure-data prerequisite or structural byte/span root within a DeclaredClosure."""
    tag4: bytes
    meta: bytes = b""
    payload: bytes = b""
    spans: tuple[tuple[int, int, int, int], ...] = ()
    requires: tuple[int, ...] = ()
    retain_tags: bool = False
    prior_bytes: bytes | None = None


class FieldRoot(NamedTuple):
    """Pure-data (T, R, C) sampled field root (arbitrary channel count C >= 1) within a DeclaredClosure."""
    tag4: bytes
    frames: torch.Tensor
    meta: bytes = b""
    s_rank: int = 2
    time_base: tuple[int, int] = (1, 100)
    arrival_window: int = 16
    quant_shift: int = 0
    deadzone: int = 0
    ycocg: bool = False
    chirplet: bool = True
    chirp_rate_idx: int = 1
    windowed_ola: bool = False
    requires: tuple[int, ...] = ()


class DeclaredClosure(NamedTuple):
    """Single source-to-wire boundary contract. Source parsers return ONLY this; they emit zero CCA3 bytes."""
    kind4: bytes
    meta: bytes = b""
    roots: tuple[ByteRoot | FieldRoot, ...] = ()
    release_fraction: float = -1.0


class DecodedByteRoot(NamedTuple):
    tag4: bytes; meta: bytes; payload: bytes


class DecodedFieldRoot(NamedTuple):
    tag4: bytes; meta: bytes; frames: torch.Tensor; durations: tuple[int, ...]
    time_base: tuple[int, int]; s_rank: int; is_chirp: bool; windowed_ola: bool
    image_terms: int; motion_terms: int; changes: int


class DecodedClosure(NamedTuple):
    kind4: bytes; meta: bytes
    byte_roots: tuple[DecodedByteRoot, ...]
    field_roots: tuple[DecodedFieldRoot, ...]
    forest: "CCAForest"


class FieldView(NamedTuple):
    width: int; height: int; loops: int; durations: tuple[int, ...]; time_base: tuple[int, int]
    image_terms: int; motion_terms: int; changes: int; frames_bgra: torch.Tensor

    def displays(self):
        return (bytes(f.contiguous().view(torch.uint8).tolist()) for f in self.frames_bgra.unbind(0))


@lru_cache(maxsize=1)
def build_land_bmp() -> torch.Tensor:
    """Single canonical 65536-entry UTF-8 Land role & case-folding lookup table shared across CPU & GPU."""
    c = torch.arange(65536, dtype=torch.int64)
    c = torch.where(((c >= 0x3400) & (c <= 0x4DBF)) | ((c >= 0x4E00) & (c <= 0x9FFF)) | ((c >= 0xF900) & (c <= 0xFAFF)) | ((c >= 0xAC00) & (c <= 0xD7A3)) | (c == 0x3005) | (c == 0x3006) | (c == 0x303B) | (c == 0x303C) | ((c >= 0x3031) & (c <= 0x3035)), -1, c)
    role = torch.where(((c >= 65) & (c <= 90)) | ((c >= 97) & (c <= 122)) | ((c >= 0xC0) & (c <= 0xD6)) | ((c >= 0xD8) & (c <= 0xF6)) | ((c >= 0xF8) & (c <= 0x2AF)) | ((c >= 0x370) & (c <= 0x52F)) | ((c >= 0x531) & (c <= 0x587)) | ((c >= 0x5D0) & (c <= 0x5EA)) | ((c >= 0x620) & (c <= 0x64A)) | ((c >= 0x904) & (c <= 0x939)) | ((c >= 0x3041) & (c <= 0x3096)) | ((c >= 0x30A1) & (c <= 0x30FA)), 1, torch.where((c > 32) & (c < 127) & ~((c >= 48) & (c <= 57)), 2, 0))
    c = torch.arange(65536, dtype=torch.int64)
    dl, du = torch.zeros_like(c), torch.zeros_like(c)
    for rlo, rhi, d, st in _CASE_RANGES:
        ml = (c >= rlo) & (c <= rhi) & (True if not st else (((c - rlo) & 1) == 0))
        mu = (c >= rlo + d) & (c <= rhi + d) & (True if not st else (((c - rlo - d) & 1) == 0))
        dl = torch.where((dl == 0) & ml, d, dl); du = torch.where((du == 0) & mu, d, du)
    lc = c + dl; inv = ((dl != 0) & (du[lc.clamp(0, 65535)] == dl) & (role[lc.clamp(0, 65535)] == 1)).to(torch.int64)
    return (role | (inv << 2) | ((dl != 0).to(torch.int64) << 3) | ((du & 0xFF) << 8) | (lc << 16)).to(torch.int32)


def _sc_before(h: int, phase: int, spec: int, depth: int) -> int:
    s = splitmix64_u64(h ^ (phase << 40) ^ (spec << 32) ^ depth)
    return (s ^ (s >> 16) ^ (s >> 32) ^ (s >> 48)) & 0xFFFF


def _sc_child(h: int, mark: int, child_depth: int) -> int:
    return splitmix64_u64(h ^ (mark << 8) ^ child_depth)


def _sc_spec(h: int, spec: int) -> int:
    return splitmix64_u64(h ^ (spec << 16) ^ 0x53504543)


def _sc_meta(h: int, meta: bytes | memoryview) -> int:
    if not meta:
        return h
    mh = 0x4D4554415F534350
    for b in meta:
        mh = splitmix64_u64(mh ^ b)
    return splitmix64_u64(h ^ mh)


def encode_varint(v: int) -> bytes:
    x, out = v & _UINT64_MASK, bytearray()
    while x >= 0x80:
        out.append((x & 0x7F) | 0x80); x >>= 7
    out.append(x)
    return bytes(out)


def decode_varint_buf(buf: bytes | memoryview, pos: int, max_val: int = _UINT64_MASK) -> tuple[int, int]:
    val = shift = 0; n = len(buf)
    while pos < n and shift <= 63:
        b = buf[pos]; pos += 1
        if shift == 63 and b > 1:
            return -1, pos
        if b < 0x80:
            if b == 0 and shift > 0:
                return -1, pos
            val |= b << shift
            return (val, pos) if val <= max_val else (-1, pos)
        val |= (b & 0x7F) << shift; shift += 7
    return -1, pos


def read_varint(stream, *, max_val: int = _UINT64_MASK) -> int:
    buf = bytearray()
    while len(buf) < 10:
        b = stream.read(1)
        if not b:
            raise EOFError("truncated varint")
        buf.append(b[0])
        if b[0] < 0x80:
            v, _ = decode_varint_buf(buf, 0, max_val)
            if v < 0:
                raise ValueError(f"invalid or out-of-range varint (max_val={max_val})")
            return v
    raise ValueError("overlong varint")


def zigzag_encode(v: int) -> int:
    return ((v << 1) ^ (v >> 63)) & _UINT64_MASK


def zigzag_decode(u: int) -> int:
    return (u >> 1) ^ -(u & 1)


def _full_support_pyramid(extent: int) -> bytes:
    if extent <= 1:
        return b""
    if extent <= 64:
        return ((1 << extent) - 1).to_bytes((extent + 7) >> 3, "little")
    levels, cur = [], extent
    while cur > 1:
        fw, rem = cur >> 6, cur & 63
        levels.append(b"\xff" * (fw << 3) + (((1 << rem) - 1).to_bytes(8, "little") if rem else b""))
        cur = fw + int(rem > 0)
    return b"".join(reversed(levels))


def _decode_pyramid_sites(wire: bytes, sup_lo: int, extent: int, mark: int) -> list[int]:
    if extent == 0:
        return []
    if extent == 1 and (mark & BIT_VALUES):
        return [0]
    if extent <= 64:
        w = int.from_bytes(wire[sup_lo:sup_lo + ((extent + 7) >> 3)], "little") & ((1 << extent) - 1)
        return [b for b in range(extent) if (w >> b) & 1]
    h, cap = 1, 64
    while cap < extent:
        cap <<= 6; h += 1
    pos, bases = sup_lo, [0]
    for lv in range(h - 1, -1, -1):
        sh, nxt = lv * 6, []
        for base in bases:
            w = struct.unpack_from("<Q", wire, pos)[0]; pos += 8
            while w:
                lsb = w & -w; addr = base + ((lsb.bit_length() - 1) << sh)
                if addr < extent:
                    nxt.append(addr)
                w ^= lsb
        bases = nxt
    return bases


def _append_raw_byte_enclosure(out: bytearray, payload: bytes, meta: bytes, leaf: bool, inh_spec: int, *, prior_bytes: bytes | None = None) -> int:
    if prior_bytes:
        pb = bytes(prior_bytes); payload = bytes(a ^ (pb[i] if i < len(pb) else 0) for i, a in enumerate(payload))
    spec = SPEC_U8 | (0x20 if prior_bytes else 0)
    ext = len(payload); nv = ext > 0; ns = (inh_spec != spec) and (nv or not leaf or prior_bytes is not None)
    out.append(BIT_EXTENT | (BIT_SPEC if ns else 0) | (BIT_META if meta else 0) | ((BIT_SUPPORT | BIT_VALUES) if nv else 0) | (BIT_LEAF if leaf else 0))
    out.extend(encode_varint(ext))
    if ns:
        out.append(spec)
    if meta:
        out.extend(encode_varint(len(meta))); out.extend(meta)
    if nv:
        out.extend(_full_support_pyramid(ext)); out.extend(payload)
    return spec if (ns or inh_spec == spec) else inh_spec


def _append_byte_root(out: bytearray, br: ByteRoot, *, inh_spec: int, as_bare_root: bool = False) -> None:
    rmeta = (bytes(br.tag4)[:4] if br.tag4 else b"") + bytes(br.meta)
    src, sp_l = bytes(br.payload), list(br.spans)
    if not sp_l:
        if as_bare_root:
            pay = bytes(a ^ (br.prior_bytes[i] if i < len(br.prior_bytes) else 0) for i, a in enumerate(src)) if br.prior_bytes else src
            ext, spec = len(pay), SPEC_U8 | (0x20 if br.prior_bytes else 0)
            out.append(BIT_EXTENT | BIT_SPEC | (BIT_META if rmeta else 0) | ((BIT_SUPPORT | BIT_VALUES) if ext else 0) | BIT_LEAF)
            out.extend(encode_varint(ext)); out.append(spec)
            if rmeta:
                out.extend(encode_varint(len(rmeta))); out.extend(rmeta)
            if ext:
                out.extend(_full_support_pyramid(ext)); out.extend(pay)
        else:
            _append_raw_byte_enclosure(out, src, rmeta, leaf=True, inh_spec=inh_spec, prior_bytes=br.prior_bytes)
        return
    n = len(sp_l); open_st, active = [], [False] * n
    children: list[list[int]] = [[] for _ in range(n)]; roots: list[int] = []
    for i, (_, _, par, _) in enumerate(sp_l):
        t = -1 if int(par) in (-1, 0xFFFF, 0xFFFFFFFF) else int(par)
        while t != -1 and (t >= i or not active[t]):
            p2 = int(sp_l[t][2]) if t < i else -1
            t = -1 if p2 in (-1, 0xFFFF, 0xFFFFFFFF) else p2
        while open_st and open_st[-1] != t:
            active[open_st.pop()] = False
        active[i] = True; open_st.append(i); (roots if t == -1 else children[t]).append(i)
    ns = inh_spec != SPEC_U8
    out.append(BIT_EXTENT | (BIT_SPEC if ns else 0) | (BIT_META if rmeta else 0))
    out.extend(encode_varint(len(src)))
    if ns:
        out.append(SPEC_U8)
    if rmeta:
        out.extend(encode_varint(len(rmeta))); out.extend(rmeta)
    inh_t = int.from_bytes(rmeta[:4].ljust(4, b"\x00"), "little") if rmeta else 0

    def emit_node(idx: int, cur_sp: int, cur_tag: int) -> None:
        lo, hi, _, tag = sp_l[idx]; ch = children[idx]; tg = int(tag) & 0xFFFFFFFF
        meta = struct.pack("<I", tg) if (br.retain_tags and tg != (cur_tag & 0xFFFFFFFF)) else b""
        nsp = _append_raw_byte_enclosure(out, src[lo:hi], meta, leaf=(len(ch) == 0), inh_spec=cur_sp)
        for c in ch:
            emit_node(c, nsp, tg)
        if ch:
            out.append(0)

    for r in roots:
        emit_node(r, SPEC_U8, inh_t)
    out.append(0)


def _partition_closure_byte_roots(closure: DeclaredClosure) -> tuple[list[ByteRoot], list[ByteRoot]]:
    pre, post = [], []
    for r in closure.roots:
        if isinstance(r, ByteRoot):
            needs_field = any(0 <= q < len(closure.roots) and isinstance(closure.roots[q], FieldRoot) for q in r.requires)
            (post if needs_field else pre).append(r)
    return pre, post


def build_closure_prologue(closure: DeclaredClosure, *, raw_gif: bool = False) -> tuple[bytes, int, bool, int]:
    """Serialize ONLY the CCA3 outer declaration + stage-0 prerequisite ByteRoots (single byte-format owner)."""
    pre_byte_roots, post_byte_roots = _partition_closure_byte_roots(closure)
    n_all_byte_roots = len(pre_byte_roots) + len(post_byte_roots)
    field_roots = [r for r in closure.roots if isinstance(r, FieldRoot)]
    kind4 = (bytes(closure.kind4)[:4] if closure.kind4 else b"BYTE").ljust(4, b" ")
    dmeta = bytes(closure.meta)
    hdr = bytearray(_CCLS_HDR.pack(CCLS_MAGIC, kind4, n_all_byte_roots, len(field_roots), len(dmeta)))
    hdr.extend(dmeta)
    f_metas = bytearray()
    for fr in field_roots:
        t4 = (bytes(fr.tag4)[:4] if fr.tag4 else CC01_TAG).ljust(4, b" ")
        if raw_gif:
            hdr.extend(_FROOT_HDR.pack(t4, 2, 4, 0, int(fr.time_base[0]) & 0xFFFF, int(fr.time_base[1]) & 0xFFFF, 0, 0, 0, int(fr.arrival_window) & 0xFFFF))
        else:
            sr, nf = int(fr.s_rank), int(fr.frames.shape[0])
            ch, cw, c_tot = (int(fr.frames.shape[1]), int(fr.frames.shape[2]), int(fr.frames.shape[3])) if sr == 2 else (1, int(fr.frames.shape[1]), int(fr.frames.shape[2]))
            ach = int(bool(fr.chirplet) and nf > 1)
            mcap = max(1, min(32 if ach else 64, int(fr.arrival_window)))
            raw_i = 0 if (fr.ycocg and c_tot in (3, 4)) else 1
            flg16 = raw_i | ((int(fr.quant_shift) & 7) << 1) | (ach << 4) | ((int(fr.chirp_rate_idx) & 7) << 5) | ((1 << 8) if fr.windowed_ola else 0)
            rank_tr = (sr & 3) | ((1 << 4) if fr.windowed_ola else 0)
            hdr.extend(_FROOT_HDR.pack(t4, rank_tr, c_tot & 0xFF, flg16, int(fr.time_base[0]) & 0xFFFF, int(fr.time_base[1]) & 0xFFFF, cw, nf, ch & 0xFFFF, mcap))
        fm = bytes(fr.meta)
        f_metas.extend(encode_varint(len(fm))); f_metas.extend(fm)
    hdr.extend(f_metas)
    out = bytearray(CCA3_MAGIC)
    out.extend((BIT_SPEC | BIT_META, SPEC_S8))
    vh = encode_varint(len(hdr))
    gif_off = (6 + len(vh) + 16 + len(dmeta)) if (raw_gif and field_roots) else -1
    out.extend(vh); out.extend(hdr)
    has_text, cut_after_prereq = False, 0
    for idx_b, br in enumerate(pre_byte_roots):
        if bytes(br.tag4)[:4] in (b"TEXT", b"CHAT"):
            has_text = True
        if idx_b > 0 and br.requires and cut_after_prereq == 0:
            cut_after_prereq = len(out)
        _append_byte_root(out, br, inh_spec=SPEC_S8, as_bare_root=False)
    if cut_after_prereq == 0 and pre_byte_roots and field_roots:
        cut_after_prereq = len(out)
    return bytes(out), gif_off, has_text, cut_after_prereq


def encode_closure(closure: DeclaredClosure) -> tuple[bytes, int]:
    """Canonical multi-root closure -> CCA3 wire serializer. The one permissioned byte writer."""
    has_fields = any(isinstance(r, FieldRoot) for r in closure.roots)
    if not has_fields:
        if len(closure.roots) == 1 and not closure.meta and isinstance(closure.roots[0], ByteRoot):
            out = bytearray(CCA3_MAGIC)
            _append_byte_root(out, closure.roots[0], inh_spec=0xFF, as_bare_root=True)
            wire = bytes(out)
            cut = max(1, int(len(wire) * float(closure.release_fraction))) if float(closure.release_fraction) >= 0.0 else 0
            return wire, cut
        pro, _, _, bcut = build_closure_prologue(closure, raw_gif=False)
        wire = pro + b"\x00\x00"
        cut = bcut if bcut > 0 else (max(1, int(len(wire) * float(closure.release_fraction))) if float(closure.release_fraction) >= 0.0 else 0)
        return wire, cut
    from .cca.fused_views import encode_closures_fused
    _, post_byte_roots = _partition_closure_byte_roots(closure)
    wire, cut = encode_closures_fused([closure])[0]
    if not post_byte_roots:
        return wire, cut
    body = bytearray(wire[:-2] if wire.endswith(b"\x00\x00") else wire)
    post_cut = len(body)
    for br in post_byte_roots:
        _append_byte_root(body, br, inh_spec=SPEC_S8, as_bare_root=False)
    body.extend(b"\x00\x00")
    return bytes(body), (cut if cut > 0 else post_cut)


def bare_byte_header(byte_len: int, kind_tag: int) -> tuple[bytes, bytes]:
    meta = struct.pack("<I", int(kind_tag) & 0xFFFFFFFF) if kind_tag else b""
    mark = BIT_EXTENT | BIT_SPEC | (BIT_META if meta else 0) | ((BIT_SUPPORT | BIT_VALUES) if byte_len else 0) | BIT_LEAF
    return bytes(CCA3_MAGIC) + bytes((mark,)) + encode_varint(byte_len) + bytes((SPEC_U8,)) + (encode_varint(len(meta)) if meta else b""), meta


def tokenize(data, kind_tag=0x45545942, prior_bytes=None) -> bytes:
    tag4 = struct.pack("<I", int(kind_tag) & 0xFFFFFFFF) if kind_tag else b""
    return encode_closure(DeclaredClosure(tag4 or b"BYTE", b"", (ByteRoot(tag4, b"", bytes(data), prior_bytes=prior_bytes),)))[0]


def tokenize_spans(data, spans, kind_tag=0x4E415053, *, retain_tags=False) -> bytes:
    tag4 = struct.pack("<I", int(kind_tag) & 0xFFFFFFFF) if kind_tag else b""
    return encode_closure(DeclaredClosure(tag4 or b"SPAN", b"", (ByteRoot(tag4, b"", bytes(data), tuple(spans), retain_tags=bool(retain_tags)),)))[0]


def _unpack_cca3_values(wire: bytes, val_lo: int, n: int, spec: int) -> list[int]:
    bw, signed = _WIDTH_FROM_CODE[spec & 7], (spec & 8) != 0
    nz = signed and ((spec & 16) == 0)
    if bw == 0 or n == 0:
        return [-1 if nz else 0] * n
    if bw in (8, 16, 32, 64):
        fmt = {8: "B", 16: "H", 32: "I", 64: "Q"}[bw]
        raw = list(wire[val_lo:val_lo + n]) if bw == 8 else list(struct.unpack_from(f"<{n}{fmt}", wire, val_lo))
    else:
        msk = (1 << bw) - 1; raw = [((wire[val_lo + ((i * bw) >> 3)] >> ((i * bw) & 7)) & msk) for i in range(n)]
    return [zigzag_decode(v + (1 if nz else 0)) if signed else v for v in raw]


class CCAForest(NamedTuple):
    wire: bytes; spans: tuple[CCASpan, ...]; enclosures: tuple[CCAEnclosure, ...]
    wscope_u16: torch.Tensor; strict_valid: bool; closed: bool; lifted_count: int

    @property
    def pending(self) -> bool:
        return not self.closed

    def outer_bytes(self, limit: int = 64 << 20) -> bytes:
        out, lim = bytearray(), int(limit)
        for e in self.enclosures:
            if (e.val_spec & 0x1F) == SPEC_U8 and e.val_hi > e.val_lo and len(out) < lim:
                out.extend(self.wire[e.val_lo:e.val_lo + min(lim - len(out), e.val_hi - e.val_lo)])
        return bytes(out)

    def replay_leaves(self) -> bytes:
        return b"".join(self.wire[s.wire_lo:s.wire_hi] for s in self.spans if s.kind not in (SPAN_STREAM, SPAN_ENCLOSURE))

    def restore_bytes(self, idx: int = 0, limit: int = 1 << 60) -> bytes:
        if not (0 <= idx < len(self.enclosures)):
            return b""
        lim = int(limit); root = self.enclosures[idx]
        if (root.val_spec & 0x1F) == SPEC_U8 and root.val_hi > root.val_lo and (root.mark & BIT_LEAF):
            return self.wire[root.val_lo:min(root.val_hi, root.val_lo + lim)]
        out = bytearray()
        for i in range(idx, len(self.enclosures)):
            e = self.enclosures[i]
            if i > idx and (e.parent == 0xFFFFFFFF or e.parent < idx):
                break
            if (e.val_spec & 0x1F) == SPEC_U8 and e.val_hi > e.val_lo and len(out) < lim:
                out.extend(self.wire[e.val_lo:e.val_lo + min(lim - len(out), e.val_hi - e.val_lo)])
        return bytes(out)

    def restore_enclosure_sparse(self, idx: int) -> tuple[list[int], list[int]]:
        e = self.enclosures[idx]
        if not (e.occ_count and e.extent and (e.mark & BIT_SUPPORT)):
            return [], []
        sites = [s for s in _decode_pyramid_sites(self.wire, e.sup_lo, e.extent, e.mark) if s < e.extent][:e.occ_count]
        if not sites:
            return [], []
        if e.val_spec == SPEC_S8:
            u8s = list(self.wire[e.val_lo:min(e.val_hi, e.val_lo + len(sites))])
            return sites[:len(u8s)], [zigzag_decode(z + 1) for z in u8s]
        vals = _unpack_cca3_values(self.wire, e.val_lo, len(sites), e.val_spec)
        return sites[:len(vals)], vals[:len(sites)]

    def restore_enclosure_dense(self, idx: int, limit: int = 1 << 60) -> array:
        e = self.enclosures[idx]; ext = int(e.extent)
        if ext * 8 > int(limit):
            raise ValueError("dense restore exceeds limit")
        out = [0] * ext
        for s, v in zip(*self.restore_enclosure_sparse(idx)):
            out[s] = v
        return array("q", out)


def detokenize(wire_in: bytes | bytearray | memoryview) -> CCAForest:
    wire = bytes(wire_in); n = len(wire); pk_h = struct.Struct("<H").pack
    ws_ba = bytearray(n * 2)
    if n < 4 or wire[:4] != CCA3_MAGIC:
        if n:
            m = next((k for k in range(min(n, 4)) if wire[k] != CCA3_MAGIC[k]), min(n, 4))
            ws_ba[:min(n, m + 1) * 2] = pk_h(_sc_before(0, 1, 0, 1)) * min(n, m + 1)
        return CCAForest(wire, (CCASpan(0xFFFFFFFF, 0, SPAN_LITERAL, 0, 0, 0, n, 0),) if n else (), (), torch.frombuffer(ws_ba, dtype=torch.uint16) if n else torch.empty(0, dtype=torch.uint16), False, False, 1 if n else 0)
    sc_mag = _sc_before(0, 1, 0, 1); ws_ba[:8] = pk_h(sc_mag) * 4
    spans: list[CCASpan] = [CCASpan(0xFFFFFFFF, 0, SPAN_STREAM, 0, 0, 0, n, 0), CCASpan(0, 0, SPAN_HEADER, 0, 0, 0, 4, sc_mag)]
    encs: list[CCAEnclosure] = []; stack: list[list] = [[0, 1, 0, 0xFF, 0, False, 0, 0xFFFFFFFF, 0, 0, 0]]
    pos, lifted, closed, tail_sc = 4, 0, False, 0
    while pos < n:
        h0, dp0, sp0, inh_sp, inh_ext, inh_hext, p_sp, p_enc, inh_occ, inh_mlo, inh_mhi = stack[-1]
        b_mark, sc_body = wire[pos], _sc_before(h0, 2, sp0, dp0); ws_ba[pos * 2:pos * 2 + 2] = pk_h(sc_body)
        if b_mark == 0:
            spans.append(CCASpan(p_sp, p_enc if p_enc != 0xFFFFFFFF else 0, SPAN_CLOSE, sp0, 0, pos, pos + 1, sc_body)); pos += 1
            if len(stack) == 1:
                closed = True
                if pos < n:
                    lifted += 1; sc_l = _sc_before(0, 0, 0, 1); ws_ba[pos * 2:n * 2] = pk_h(sc_l) * (n - pos); spans.append(CCASpan(0, 0, SPAN_LITERAL, 0, 0, pos, n, sc_l)); pos = n
                break
            ei = stack.pop()[7]; encs[ei] = encs[ei]._replace(wire_hi=pos, complete=True); continue
        if b_mark & 0x80:
            lifted += 1; spans.append(CCASpan(p_sp, p_enc if p_enc != 0xFFFFFFFF else 0, SPAN_LITERAL, 0, 0, pos, n, sc_body)); pos = n; break
        hdr_lo = pos; pos += 1; dp1 = dp0 + 1; kh, ksp = _sc_child(h0, b_mark, dp1), sp0
        ext, has_ext = inh_ext, inh_hext; vspec, has_spec = (inh_sp if inh_sp != 0xFF else 0), (inh_sp != 0xFF)
        if b_mark & BIT_EXTENT:
            p0 = pos; ext, pos = decode_varint_buf(wire, pos); ws_ba[p0 * 2:pos * 2] = pk_h(_sc_before(kh, 3, ksp, dp1)) * (pos - p0)
            if ext < 0:
                pos, tail_sc = hdr_lo, _sc_before(kh, 3, ksp, dp1); lifted += 1; break
            has_ext = True
        if b_mark & BIT_SPEC:
            if pos >= n or (wire[pos] & 0xC0):
                pos, tail_sc = hdr_lo, _sc_before(kh, 4, ksp, dp1); lifted += 1; break
            ws_ba[pos * 2:pos * 2 + 2] = pk_h(_sc_before(kh, 4, ksp, dp1)); vspec = wire[pos]; pos += 1; kh = _sc_spec(kh, vspec); ksp = vspec; has_spec = True
        meta_lo, meta_hi, has_meta = inh_mlo, inh_mhi, False
        if b_mark & BIT_META:
            p0 = pos; mlen, pos = decode_varint_buf(wire, pos); ws_ba[p0 * 2:pos * 2] = pk_h(_sc_before(kh, 5, ksp, dp1)) * (pos - p0)
            if mlen < 0:
                pos, tail_sc = hdr_lo, _sc_before(kh, 5, ksp, dp1); lifted += 1; break
            if pos + mlen > n:
                spans.append(CCASpan(p_sp, len(encs), SPAN_ENCLOSURE, vspec, b_mark, hdr_lo, n, sc_body))
                spans.append(CCASpan(len(spans) - 1, len(encs), SPAN_HEADER, vspec, b_mark, hdr_lo, pos, sc_body))
                tail_sc = _sc_before(kh, 6, ksp, dp1); lifted += 1; break
            hdr_hi, meta_lo, meta_hi, sc_m, has_meta = pos, pos, pos + mlen, _sc_before(kh, 6, ksp, dp1), True; ws_ba[meta_lo * 2:meta_hi * 2] = pk_h(sc_m) * mlen; pos = meta_hi
        else:
            hdr_hi, sc_m = pos, 0
        enc_idx, enc_sp = len(encs), len(spans)
        spans.append(CCASpan(p_sp, enc_idx, SPAN_ENCLOSURE, vspec, b_mark, hdr_lo, pos, sc_body))
        spans.append(CCASpan(enc_sp, enc_idx, SPAN_HEADER, vspec, b_mark, hdr_lo, hdr_hi, sc_body))
        if has_meta and meta_hi > meta_lo:
            spans.append(CCASpan(enc_sp, enc_idx, SPAN_META, vspec, b_mark, meta_lo, meta_hi, sc_m)); kh = _sc_meta(kh, wire[meta_lo:meta_hi])
        sup_lo = sup_hi = pos; occ = 0
        if b_mark & BIT_SUPPORT:
            if not has_ext or ext <= 0:
                tail_sc = _sc_before(kh, 2, ksp, dp1); lifted += 1; break
            sc_sup = _sc_before(kh, 7, ksp, dp1); sc_sup_b = pk_h(sc_sup)
            if ext == 1 and (b_mark & BIT_VALUES):
                occ = 1
            elif ext <= 64:
                nb = (ext + 7) >> 3
                if pos + nb > n or (int.from_bytes(wire[pos:pos + nb], "little") >> ext):
                    tail_sc = sc_sup; lifted += 1; break
                occ = int.from_bytes(wire[pos:pos + nb], "little").bit_count(); ws_ba[pos * 2:(pos + nb) * 2] = sc_sup_b * nb; pos += nb
            else:
                hp, cap, rw, p_cur = 1, 64, 1, pos
                while cap < ext:
                    cap <<= 6; hp += 1
                for lv in range(hp - 1, -1, -1):
                    end_p = p_cur + rw * 8
                    if end_p > n:
                        rw = -1; break
                    words = struct.unpack_from(f"<{rw}Q", wire, p_cur)
                    if lv < hp - 1 and 0 in words:
                        rw = -1; break
                    p_cur = end_p; rw = sum(w.bit_count() for w in words)
                if rw < 0:
                    tail_sc = sc_sup; lifted += 1; break
                ws_ba[pos * 2:p_cur * 2] = sc_sup_b * (p_cur - pos); pos = p_cur; occ = rw
            sup_hi = pos
            if (b_mark & BIT_ACCUM) and occ > 0:
                stack[-1][8] += occ
            if sup_hi > sup_lo:
                spans.append(CCASpan(enc_sp, enc_idx, SPAN_SUPPORT, vspec, b_mark, sup_lo, sup_hi, sc_sup))
        else:
            occ = inh_occ
        val_lo = val_hi = pos
        if b_mark & BIT_VALUES:
            if not has_spec:
                tail_sc = _sc_before(kh, 8, ksp, dp1); lifted += 1; break
            bw = _WIDTH_FROM_CODE[vspec & 7]; vb = (occ * bw + 7) >> 3
            sc_val = _sc_before(kh, 8, ksp, dp1)
            if pos + vb > n:
                av_occ = ((n - pos) * 8) // bw if bw > 0 else 0
                ub = (av_occ * bw + 7) >> 3 if bw > 0 else 0
                if ub > 0:
                    val_hi = pos + ub; ws_ba[val_lo * 2:val_hi * 2] = pk_h(sc_val) * ub
                    spans.append(CCASpan(enc_sp, enc_idx, SPAN_VALUES, vspec, b_mark, val_lo, val_hi, sc_val))
                    encs.append(CCAEnclosure(p_enc, enc_sp, b_mark, vspec, ext, hdr_lo, val_hi, meta_lo, meta_hi, sup_lo, sup_hi, val_lo, val_hi, av_occ, False, False))
                    pos = val_hi
                tail_sc = sc_val; lifted += 1; break
            val_hi = pos + vb
            if vb > 0:
                ws_ba[val_lo * 2:val_hi * 2] = pk_h(sc_val) * vb
                spans.append(CCASpan(enc_sp, enc_idx, SPAN_VALUES, vspec, b_mark, val_lo, val_hi, sc_val))
            pos = val_hi
        is_leaf = (b_mark & BIT_LEAF) != 0
        encs.append(CCAEnclosure(p_enc, enc_sp, b_mark, vspec, ext, hdr_lo, pos, meta_lo, meta_hi, sup_lo, sup_hi, val_lo, val_hi, occ, is_leaf, True))
        if not is_leaf:
            stack.append([kh, dp1, ksp, vspec if has_spec else inh_sp, ext, has_ext, enc_sp, enc_idx, 0 if (b_mark & BIT_SUPPORT) and occ == 0 else (occ if (b_mark & BIT_SUPPORT) else inh_occ), meta_lo, meta_hi])
    if pos < n:
        p_sp, p_enc = stack[-1][6], stack[-1][7]
        ws_ba[pos * 2:n * 2] = pk_h(tail_sc) * (n - pos)
        spans.append(CCASpan(p_sp, p_enc if p_enc != 0xFFFFFFFF else 0, SPAN_LITERAL, 0, 0, pos, n, tail_sc))
    strict_ok = (lifted == 0) and (len(stack) == 1) and all(e.complete and e.intact for e in encs)
    return CCAForest(wire, tuple(spans), tuple(encs), torch.frombuffer(ws_ba, dtype=torch.uint16), strict_ok, closed or len(stack) == 1, lifted)


def detokenize_outer_bytes(wire, limit=64 << 20) -> bytes:
    return (wire if isinstance(wire, CCAForest) else detokenize(wire)).outer_bytes(limit)


def detokenize_into(wire, target) -> bool:
    raw = detokenize_outer_bytes(wire, len(target) + 1)
    if len(raw) != len(target):
        return False
    memoryview(target)[:] = raw
    return True


def ycocg_forward_view(bgra_u8: torch.Tensor) -> torch.Tensor:
    x = bgra_u8.to(torch.int32); b, g, r = x[..., 0], x[..., 1], x[..., 2]
    co = r - b; t = b + (co >> 1); cg = g - t; y = t + (cg >> 1)
    return torch.stack((y, co, cg, x[..., 3]), dim=-1) if x.shape[-1] >= 4 else torch.stack((y, co, cg), dim=-1)


def ycocg_inverse_view(ycocga: torch.Tensor) -> torch.Tensor:
    y, co, cg = ycocga[..., 0], ycocga[..., 1], ycocga[..., 2]
    t = y - (cg >> 1); g = cg + t; b = t - (co >> 1)
    cols = (b, g, b + co, ycocga[..., 3]) if ycocga.shape[-1] >= 4 else (b, g, b + co)
    return torch.stack(cols, dim=-1).clamp(0, 255).to(torch.uint8)


def _step_n(x: int, k: int) -> int:
    for _ in range(k):
        x = (x + 1) >> 1
    return x


def _dt_of(m: int, dt: int, wt: int, is_chirp: bool = False) -> int:
    if wt == 0:
        return 0
    if is_chirp:
        return chirplet_temporal_stage(wt)
    l = 1
    while l < dt and wt >= _step_n(m, dt - l):
        l += 1
    return l


def _haar1d_inv(w: torch.Tensor, dt: int) -> torch.Tensor:
    m, cur = w.shape[0], w[:1]
    for d in range(1, dt + 1):
        e = _step_n(m, dt - d); ec, eh = (e + 1) >> 1, e >> 1
        df = w[ec:ec + eh]; nxt = torch.empty((e, *w.shape[1:]), dtype=torch.int32)
        b0 = cur[:eh] - (df >> 1); nxt[0:2 * eh:2] = b0 + df; nxt[1:2 * eh:2] = b0
        if e & 1:
            nxt[-1] = cur[-1]
        cur = nxt
    return cur


def decode_closure(wire_or_forest, *, through: int = (1 << 64) - 1, key_only: bool = False) -> DecodedClosure:
    """Universal prefix-monotone inverse of any CCA3 DeclaredClosure wire across all byte prefixes `through`."""
    if isinstance(wire_or_forest, CCAForest):
        raw = wire_or_forest.wire
        forest = wire_or_forest if int(through) >= len(raw) else detokenize(raw[:min(len(raw), int(through))])
    else:
        raw = bytes(wire_or_forest)
        forest = detokenize(raw[:min(len(raw), int(through))])
    encs = forest.enclosures
    if not encs:
        return DecodedClosure(b"", b"", (), (), forest)
    rm = forest.wire[encs[0].meta_lo:encs[0].meta_hi]
    if len(rm) < 16 or rm[:4] != CCLS_MAGIC:
        tag4 = bytes(rm[:4]) if len(rm) >= 4 else b"BYTE"
        bmeta = bytes(rm[4:]) if len(rm) > 4 else b""
        return DecodedClosure(tag4, b"", (DecodedByteRoot(tag4, bmeta, forest.restore_bytes(0)),), (), forest)
    _, kind4, n_br, n_fr, dmlen = _CCLS_HDR.unpack_from(rm, 0)
    if 16 + dmlen + n_fr * 24 > len(rm):
        return DecodedClosure(kind4, bytes(rm[16:min(len(rm), 16 + dmlen)]), (), (), forest)
    doc_meta = bytes(rm[16:16 + dmlen])
    f_specs = [_FROOT_HDR.unpack_from(rm, 16 + dmlen + k * 24) for k in range(n_fr)]
    pos_fm = 16 + dmlen + n_fr * 24
    f_metas: list[bytes] = []
    for _ in range(n_fr):
        if pos_fm < len(rm):
            ml, pos_fm = decode_varint_buf(rm, pos_fm)
            f_metas.append(bytes(rm[pos_fm:pos_fm + max(0, ml)]) if ml >= 0 else b"")
            pos_fm += max(0, ml)
        else:
            f_metas.append(b"")
    b_roots: list[DecodedByteRoot] = []
    gif_durs: tuple[int, ...] = ()
    leaves_by_key: dict[tuple[int, int, int], list[tuple[int, int, int]]] = {}
    for i, e in enumerate(encs):
        if i == 0 or e.parent != 0:
            continue
        em = forest.wire[e.meta_lo:e.meta_hi]
        if e.mark == 0x24 and len(em) >= 4 and em[:4] == b"DUR1":
            gif_durs = tuple(em[4:])
        elif (e.val_spec & 0x1F) == SPEC_U8:
            b_roots.append(DecodedByteRoot(bytes(em[:4]) if len(em) >= 4 else b"BYTE", bytes(em[4:]) if len(em) > 4 else b"", forest.restore_bytes(i)))
        elif e.val_spec == SPEC_S8 and len(em) == 8:
            r_ord, b_cb_lid, arr_a, ck = struct.unpack_from("<HHHH", em, 0)
            if r_ord < n_fr:
                band, cblk, lid = b_cb_lid & 3, (b_cb_lid >> 2) & 0x3F, (b_cb_lid >> 8) & 0xFF
                leaves_by_key.setdefault((r_ord, cblk, arr_a), []).append((i, lid, band, ck))
    f_roots: list[DecodedFieldRoot] = []
    for r_ord, (tag4, rank_tr, c_tot, flg16, tb_num, tb_den, cw, nf, ch, mcap) in enumerate(f_specs):
        s_rank, no_anc = rank_tr & 3, bool(rank_tr & 0x10)
        raw_int, qshift = bool(flg16 & 1), (flg16 >> 1) & 7
        is_chirp, r_idx, win_ola = bool(flg16 & 0x10), (flg16 >> 5) & 7, bool(flg16 & 0x100)
        if cw == 0 or nf == 0 or c_tot == 0 or (s_rank == 2 and ch == 0):
            dt_empty = torch.uint8 if s_rank == 2 else torch.int16
            sh_empty = (0, ch, cw, max(1, c_tot)) if s_rank == 2 else (0, cw, max(1, c_tot))
            f_roots.append(DecodedFieldRoot(tag4, f_metas[r_ord], torch.empty(sh_empty, dtype=dt_empty), (), (tb_num, tb_den), s_rank, is_chirp, win_ola, 0, 0, 0))
            continue
        mcap = max(1, mcap); narr = (nf + mcap - 1) // mcap
        if key_only:
            narr, nf_out = 1, 1
        else:
            nf_out = nf
        n_cblk = (c_tot + 3) // 4
        ds = (max(cw, ch) - 1).bit_length() if max(cw, ch) > 1 else 0
        hd_l, wd_l = [_step_n(ch, ds - d) for d in range(ds + 1)], [_step_n(cw, ds - d) for d in range(ds + 1)]
        img_t = mot_t = changes = 0
        cblk_tensors: list[torch.Tensor] = []
        for cblk in range(n_cblk):
            c_in = min(4, c_tot - cblk * 4)
            c_ch = (c_in << 1) if is_chirp else c_in
            sz_s = [c_ch if d == 0 else ((hd_l[d] * wd_l[d] - ((hd_l[d] + 1) >> 1) * ((wd_l[d] + 1) >> 1)) * c_ch if s_rank == 2 else (wd_l[d] >> 1) * c_ch) for d in range(ds + 1)]
            anc = torch.zeros((ch, cw, c_in) if s_rank == 2 else (cw, c_in), dtype=torch.int32)
            arr_frames: list[torch.Tensor] = []
            for a_ord in range(narr):
                f0 = a_ord * mcap; m = min(mcap, nf - f0)
                dt = (m - 1).bit_length() if m > 1 else 0; nlids = (max(ds, dt) << 1) + 2
                ext_l, slots = [0] * nlids, []
                for wt in range(m):
                    dtv, im = _dt_of(m, dt, wt, is_chirp), int(a_ord > 0 or wt > 0); row_sl = []
                    for d in range(ds + 1):
                        lid = (max(d, dtv) << 1) | im; row_sl.append((lid, ext_l[lid], sz_s[d])); ext_l[lid] += sz_s[d]
                    slots.append(row_sl)
                lv_list = leaves_by_key.get((r_ord, cblk, a_ord))
                if not lv_list and a_ord > 0:
                    rec = torch.zeros((m, ch, cw, c_in) if s_rank == 2 else (m, cw, c_in), dtype=torch.int32) if no_anc else anc.unsqueeze(0).expand((m, ch, cw, c_in) if s_rank == 2 else (m, cw, c_in)).clone()
                    arr_frames.append(rec[:1] if key_only else rec)
                    continue
                dense_l = [torch.zeros(ext_l[lid], dtype=torch.int32) for lid in range(nlids)]
                touched_lids: set[int] = set()
                for enc_i, lid, band, ck in (lv_list or ()):
                    if not (0 <= lid < nlids) or ext_l[lid] == 0:
                        continue
                    sites, vals = forest.restore_enclosure_sparse(enc_i); occ = len(sites)
                    if occ:
                        sh_b = 8 if band == 0 else (3 if band == 1 else 0)
                        idx_t = torch.tensor(sites, dtype=torch.int64) + (ck << 16)
                        valid = idx_t < ext_l[lid]
                        if bool(valid.any()):
                            vt = torch.tensor(vals, dtype=torch.int32)[valid] << sh_b
                            dense_l[lid].index_add_(0, idx_t[valid], vt)
                            touched_lids.add(lid)
                            if band == 0 or len(touched_lids) > 0:
                                img_t += occ if (lid & 1) == 0 else 0; mot_t += occ if (lid & 1) == 1 else 0
                changes += len(touched_lids)
                if qshift > 0:
                    for lid in touched_lids:
                        if lid > 0 or s_rank == 1:
                            dense_l[lid].bitwise_left_shift_(qshift)
                if s_rank == 2:
                    ll = torch.stack([dense_l[slots[wt][0][0]][slots[wt][0][1]:slots[wt][0][1] + c_ch] for wt in range(m)], dim=0).reshape(m, 1, 1, c_ch)
                    for d in range(1, ds + 1):
                        hd, wd = hd_l[d], wd_l[d]; hc, wc, hh, wh = (hd + 1) >> 1, (wd + 1) >> 1, hd >> 1, wd >> 1
                        det = torch.stack([dense_l[slots[wt][d][0]][slots[wt][d][1]:slots[wt][d][1] + sz_s[d]] for wt in range(m)], dim=0)
                        n1, n2 = hc * wh * c_ch, (hc * wh + hh * wc) * c_ch
                        hl_b, lh_b, hh_b = det[:, :n1].reshape(m, hc, wh, c_ch), det[:, n1:n2].reshape(m, hh, wc, c_ch), det[:, n2:].reshape(m, hh, wh, c_ch)
                        lx = torch.empty((m, hd, wc, c_ch), dtype=torch.int32); lx1 = ll[:, :hh] - (lh_b >> 1); lx[:, 0:2 * hh:2] = lx1 + lh_b; lx[:, 1:2 * hh:2] = lx1
                        if hd & 1:
                            lx[:, -1] = ll[:, -1]
                        hx = torch.empty((m, hd, wh, c_ch), dtype=torch.int32); hx1 = hl_b[:, :hh] - (hh_b >> 1); hx[:, 0:2 * hh:2] = hx1 + hh_b; hx[:, 1:2 * hh:2] = hx1
                        if hd & 1:
                            hx[:, -1] = hl_b[:, -1]
                        nxt = torch.empty((m, hd, wd, c_ch), dtype=torch.int32); p1 = lx[:, :, :wh] - (hx >> 1); nxt[:, :, 0:2 * wh:2] = p1 + hx; nxt[:, :, 1:2 * wh:2] = p1
                        if wd & 1:
                            nxt[:, :, -1] = lx[:, :, -1]
                        ll = nxt
                else:
                    ll = torch.stack([dense_l[slots[wt][0][0]][slots[wt][0][1]:slots[wt][0][1] + c_ch] for wt in range(m)], dim=0).reshape(m, 1, c_ch)
                    for d in range(1, ds + 1):
                        wd = wd_l[d]; wh = wd >> 1
                        df = torch.stack([dense_l[slots[wt][d][0]][slots[wt][d][1]:slots[wt][d][1] + sz_s[d]] for wt in range(m)], dim=0).reshape(m, wh, c_ch)
                        nxt = torch.empty((m, wd, c_ch), dtype=torch.int32); p1 = ll[:, :wh] - (df >> 1); nxt[:, 0:2 * wh:2] = p1 + df; nxt[:, 1:2 * wh:2] = p1
                        if wd & 1:
                            nxt[:, -1] = ll[:, -1]
                        ll = nxt
                t_rec = _chirp1d_inv(ll, r_idx, s_rank) if is_chirp else (_haar1d_inv(ll, dt) if dt > 0 else ll)
                rec = t_rec if no_anc else (t_rec + anc)
                if not no_anc:
                    anc = rec[-1]
                arr_frames.append(rec[:1] if key_only else rec)
            cblk_tensors.append(torch.cat(arr_frames, dim=0))
        rec_all = cblk_tensors[0] if len(cblk_tensors) == 1 else torch.cat(cblk_tensors, dim=-1)
        if not raw_int and s_rank == 2 and c_tot in (3, 4):
            out_t = ycocg_inverse_view(rec_all)
        elif s_rank == 2:
            out_t = rec_all.clamp(0, 255).to(torch.uint8) if raw_int else ycocg_inverse_view(rec_all)
        else:
            out_t = rec_all.clamp(-32768, 32767).to(torch.int16)
        durs = (gif_durs[:nf_out] + (10,) * max(0, nf_out - len(gif_durs))) if gif_durs else ((1,) * nf_out)
        f_roots.append(DecodedFieldRoot(tag4, f_metas[r_ord], out_t, durs, (tb_num, tb_den), s_rank, is_chirp, win_ola, img_t, mot_t, changes))
    return DecodedClosure(kind4, doc_meta, tuple(b_roots), tuple(f_roots), forest)


def synthesize_ola_chirplet_stream(
    wire_or_field, *, orig_samples: int = 0, window: int = 32, through: int = (1 << 64) - 1,
) -> torch.Tensor:
    """Invert a (T=1, R=1) COLA chirplet stream back to click-free continuous [N, C] int16 waveform."""
    if isinstance(wire_or_field, FieldView):
        return cola_window_synthesize(wire_or_field.frames_bgra, orig_samples=orig_samples, window=window)
    dc = decode_closure(wire_or_field, through=through)
    if not dc.field_roots:
        return torch.zeros((max(0, orig_samples), 1), dtype=torch.int16)
    return cola_window_synthesize(dc.field_roots[0].frames, orig_samples=orig_samples, window=window)


def encode_cc01_field(
    frames: torch.Tensor, *, s_rank: int = 2, time_base: tuple[int, int] = (1, 100),
    arrival_window: int = 16, quant_shift: int = 0, deadzone: int = 0,
    ycocg: bool = False, release_fraction: float | None = None,
    chirplet: bool = True, chirp_rate_idx: int = 1, windowed_ola: bool = False,
) -> tuple[bytes, int, bool]:
    rf = -1.0 if release_fraction is None else float(release_fraction)
    cl = DeclaredClosure(CC01_TAG, b"", (FieldRoot(
        CC01_TAG, frames, b"", int(s_rank), (int(time_base[0]), int(time_base[1])), int(arrival_window),
        int(quant_shift), int(deadzone), bool(ycocg), bool(chirplet), int(chirp_rate_idx), bool(windowed_ola),
    ),), rf)
    wire, cut = encode_closure(cl)
    pro, _, _, _ = build_closure_prologue(cl, raw_gif=False)
    return wire, cut, len(wire) > len(pro) + 2


def read_cc01_field(wire_or_forest, *, through: int = (1 << 64) - 1, key_only: bool = False) -> FieldView:
    dc = decode_closure(wire_or_forest, through=through, key_only=key_only)
    if not dc.field_roots:
        return FieldView(0, 0, 0, (), (1, 100), 0, 0, 0, torch.empty((0, 0, 0, 4), dtype=torch.uint8))
    fr = dc.field_roots[0]
    cw = int(fr.frames.shape[2]) if fr.s_rank == 2 else int(fr.frames.shape[1])
    ch = int(fr.frames.shape[1]) if fr.s_rank == 2 else 1
    return FieldView(cw, ch, 0, fr.durations, fr.time_base, fr.image_terms, fr.motion_terms, fr.changes, fr.frames)


def tokenize_gif_field(data, *, cuts=False, arrival_window: int = 16):
    from .cca.fused_views import tokenize_gif_field_fused
    return tokenize_gif_field_fused(data, cuts=bool(cuts), arrival_window=int(arrival_window))


def read_field(wire, *, through=(1 << 64) - 1, key_only=False) -> FieldView:
    return read_cc01_field(wire, through=int(through), key_only=bool(key_only))


def close_ancestors(forest: CCAForest, keep_mask) -> list[bool]:
    keep = [bool(x) for x in keep_mask]
    for i in range(len(keep) - 1, -1, -1):
        if keep[i] and forest.enclosures[i].parent != 0xFFFFFFFF:
            keep[forest.enclosures[i].parent] = True
    return keep


def beam(forest: CCAForest, keep_mask) -> bytes:
    keep = close_ancestors(forest, keep_mask)
    drops = sorted((forest.enclosures[i].wire_lo, forest.enclosures[i].wire_hi) for i, k in enumerate(keep) if not k)
    out, cur = bytearray(), 0
    for lo, hi in drops:
        if lo >= cur:
            out.extend(forest.wire[cur:lo]); cur = hi
    out.extend(forest.wire[cur:])
    return bytes(out)


class CCA3StreamCursor:
    """Single incremental CCA3 byte/scope state machine shared by ccctok and clodtok transducers."""

    def __init__(self, on_text_values=None) -> None:
        self._on_text_values = on_text_values
        self.reset()

    def reset(self) -> None:
        self.wire = bytearray()
        self._stack = [[0, 1, 0, 0xFF, 0, False, 0, 0, 0]]
        self._ph, self._rem, self._vsh, self._vval = 0, 4, 0, 0
        self._kh = self._ksp = self._dp1 = self._bmark = self._ext = self._vspec = self._occ = 0
        self._hext = self._hspec = False; self._mlo = self._mhi = 0
        self._plv = self._prem = self._pw = self._pnxt = self._pbs = 0

    @property
    def current_scope_u16(self) -> int:
        if self._ph == 0:
            return _sc_before(0, 1, 0, 1)
        if self._ph == 9:
            return self._rem
        if self._ph == 2:
            h0, dp0, sp0 = self._stack[-1][:3]
            return _sc_before(h0, 2, sp0, dp0)
        return _sc_before(self._kh, self._ph, self._ksp, self._dp1)

    def _lift(self, sc: int) -> None:
        self._ph, self._rem = 9, sc

    def _enter_after_meta(self) -> None:
        bm = self._bmark
        if bm & BIT_SUPPORT:
            if not self._hext or self._ext <= 0:
                self._lift(self.current_scope_u16); return
            if self._ext == 1 and (bm & BIT_VALUES):
                self._occ = 1; self._enter_values(); return
            if self._ext <= 64:
                self._ph, self._plv, self._prem, self._pw, self._pbs = 7, 0, (self._ext + 7) >> 3, 0, 0; return
            hp, cap = 1, 64
            while cap < self._ext:
                cap <<= 6; hp += 1
            self._ph, self._plv, self._prem, self._pw, self._pnxt, self._pbs = 7, hp, 8, 0, 0, 0; return
        self._occ = self._stack[-1][6]; self._enter_values()

    def _enter_values(self) -> None:
        if self._bmark & BIT_VALUES:
            if not self._hspec:
                self._lift(_sc_before(self._kh, 8, self._ksp, self._dp1)); return
            vb = (self._occ * _WIDTH_FROM_CODE[self._vspec & 7] + 7) >> 3
            if vb > 0:
                self._ph, self._rem = 8, vb
                if (self._on_text_values is not None and ((self._vspec & 7) == 4) and not (self._vspec & 0x28)
                        and (self._mhi - self._mlo >= 4) and (self.wire[self._mlo:self._mlo + 4] in (b"TEXT", b"CHAT"))):
                    self._on_text_values(vb)
                return
        self._finish_enc()

    def _finish_enc(self) -> None:
        bm = self._bmark
        if not (bm & BIT_LEAF):
            inh_occ = 0 if ((bm & BIT_SUPPORT) and self._occ == 0) else (self._occ if (bm & BIT_SUPPORT) else self._stack[-1][6])
            self._stack.append([self._kh, self._dp1, self._ksp, self._vspec if self._hspec else self._stack[-1][3], self._ext, self._hext, inh_occ, self._mlo, self._mhi])
        self._ph = 2

    def feed_until_hook(self, chunk: bytes | memoryview, stop_check=None) -> int:
        i, n = 0, len(chunk)
        while i < n:
            if stop_check is not None and stop_check():
                return i
            ph = self._ph
            if ph == 8:
                tk = min(self._rem, n - i); self.wire.extend(chunk[i:i + tk]); i += tk; self._rem -= tk
                if self._rem == 0:
                    self._finish_enc()
                continue
            if ph == 6:
                tk = min(self._rem, n - i); self.wire.extend(chunk[i:i + tk]); i += tk; self._rem -= tk
                if self._rem == 0:
                    self._mhi = len(self.wire); self._kh = _sc_meta(self._kh, self.wire[self._mlo:self._mhi]); self._enter_after_meta()
                continue
            if ph == 9:
                self.wire.extend(chunk[i:]); return n
            b = chunk[i]; i += 1; self.wire.append(b)
            if ph == 0:
                if b != CCA3_MAGIC[4 - self._rem]:
                    self._lift(0); continue
                self._rem -= 1
                if self._rem == 0:
                    self._ph = 2
            elif ph == 2:
                h0, dp0, sp0, inh_sp, inh_ext, inh_hext, _, inh_mlo, inh_mhi = self._stack[-1]
                sc_b = _sc_before(h0, 2, sp0, dp0)
                if b == 0:
                    if len(self._stack) == 1:
                        self._lift(_sc_before(0, 0, 0, 1))
                    else:
                        self._stack.pop()
                elif b & 0x80:
                    self._lift(sc_b)
                else:
                    self._bmark, self._dp1 = b, dp0 + 1; self._kh, self._ksp = _sc_child(h0, b, dp0 + 1), sp0
                    self._ext, self._hext = inh_ext, inh_hext; self._vspec, self._hspec = (inh_sp if inh_sp != 0xFF else 0), (inh_sp != 0xFF)
                    self._mlo, self._mhi = inh_mlo, inh_mhi
                    if b & BIT_EXTENT:
                        self._ph, self._vsh, self._vval = 3, 0, 0
                    elif b & BIT_SPEC:
                        self._ph = 4
                    elif b & BIT_META:
                        self._ph, self._vsh, self._vval = 5, 0, 0
                    else:
                        self._enter_after_meta()
            elif ph in (3, 5):
                if self._vsh > 63 or (self._vsh == 63 and b > 1) or (b < 0x80 and b == 0 and self._vsh > 0):
                    self._lift(self.current_scope_u16); continue
                self._vval |= (b & 0x7F) << self._vsh
                if b < 0x80:
                    if ph == 3:
                        self._ext, self._hext = self._vval, True
                        if self._bmark & BIT_SPEC:
                            self._ph = 4
                        elif self._bmark & BIT_META:
                            self._ph, self._vsh, self._vval = 5, 0, 0
                        else:
                            self._enter_after_meta()
                    else:
                        self._mlo = len(self.wire)
                        if self._vval == 0:
                            self._mhi = self._mlo; self._enter_after_meta()
                        else:
                            self._ph, self._rem = 6, self._vval
                else:
                    self._vsh += 7
            elif ph == 4:
                if b & 0xC0:
                    self._lift(self.current_scope_u16); continue
                self._vspec, self._hspec = b, True; self._kh = _sc_spec(self._kh, b); self._ksp = b
                if self._bmark & BIT_META:
                    self._ph, self._vsh, self._vval = 5, 0, 0
                else:
                    self._enter_after_meta()
            elif ph == 7:
                self._pw |= b << (self._pbs * 8); self._pbs += 1; self._prem -= 1
                if self._plv == 0:
                    if self._prem == 0:
                        if self._pw >> self._ext:
                            self._lift(self.current_scope_u16); continue
                        self._occ = self._pw.bit_count()
                        if (self._bmark & BIT_ACCUM) and self._occ > 0:
                            self._stack[-1][6] += self._occ
                        self._enter_values()
                elif self._pbs == 8:
                    self._pnxt += self._pw.bit_count(); self._pw = self._pbs = 0
                    if self._prem == 0:
                        self._plv -= 1
                        if self._plv == 0:
                            self._occ = self._pnxt
                            if (self._bmark & BIT_ACCUM) and self._occ > 0:
                                self._stack[-1][6] += self._occ
                            self._enter_values()
                        else:
                            self._prem, self._pnxt = self._pnxt * 8, 0
        return n

    def push(self, chunk: bytes) -> CCAForest:
        self.feed_until_hook(chunk)
        return detokenize(self.wire)


def transducer() -> CCA3StreamCursor:
    return CCA3StreamCursor()
