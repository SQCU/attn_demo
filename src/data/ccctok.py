"""ccctok — causal closure collapsing tokenizer (single CCA3 wire implementation, zero C/C++)."""
from __future__ import annotations
import struct
from typing import NamedTuple
import torch

CCA3_MAGIC = b"CCA3"
BIT_EXTENT, BIT_SPEC, BIT_META, BIT_SUPPORT, BIT_VALUES, BIT_LEAF, BIT_ACCUM = 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40
SPEC_U8, SPEC_S8, SPEC_S16 = 0x04, 0x0C, 0x0D
SPAN_LITERAL, SPAN_STREAM, SPAN_ENCLOSURE, SPAN_HEADER, SPAN_META, SPAN_SUPPORT, SPAN_VALUES, SPAN_CLOSE = 0, 1, 2, 3, 4, 5, 6, 7
SPAN_VALUES_KIND = SPAN_VALUES
ROLE_NAMES = {3: "header", 4: "metadata", 5: "support", 6: "values", 7: "close"}
_WIDTH_FROM_CODE = (0, 1, 2, 4, 8, 16, 32, 64)
_UINT64_MASK = (1 << 64) - 1

CCASpan = NamedTuple("CCASpan", [("parent", int), ("owner", int), ("kind", int), ("spec", int), ("mark", int), ("wire_lo", int), ("wire_hi", int), ("scope_u16", int)])
CCAEnclosure = NamedTuple("CCAEnclosure", [("parent", int), ("span_idx", int), ("mark", int), ("val_spec", int), ("extent", int), ("wire_lo", int), ("wire_hi", int), ("meta_lo", int), ("meta_hi", int), ("sup_lo", int), ("sup_hi", int), ("val_lo", int), ("val_hi", int), ("occ_count", int), ("complete", bool), ("intact", bool)])


def splitmix64_u64(x: int) -> int:
    u = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    u = ((u ^ (u >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    u = ((u ^ (u >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (u ^ (u >> 31)) & 0xFFFFFFFFFFFFFFFF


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
    x, out = v & 0xFFFFFFFFFFFFFFFF, bytearray()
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
        ws = [0xFFFFFFFFFFFFFFFF] * fw + ([((1 << rem) - 1)] if rem else [])
        levels.append(b"".join(w.to_bytes(8, "little") for w in ws)); cur = len(ws)
    return b"".join(reversed(levels))


def _append_raw_byte_enclosure(out: bytearray, payload: bytes, meta: bytes, leaf: bool, inh_spec: int) -> int:
    ext = len(payload); nv = ext > 0; ns = (inh_spec != SPEC_U8) and (nv or not leaf)
    out.append(BIT_EXTENT | (BIT_SPEC if ns else 0) | (BIT_META if meta else 0) | ((BIT_SUPPORT | BIT_VALUES) if nv else 0) | (BIT_LEAF if leaf else 0))
    out.extend(encode_varint(ext))
    if ns:
        out.append(SPEC_U8)
    if meta:
        out.extend(encode_varint(len(meta))); out.extend(meta)
    if nv:
        out.extend(_full_support_pyramid(ext)); out.extend(payload)
    return SPEC_U8 if (ns or inh_spec == SPEC_U8) else inh_spec


def tokenize(data, kind_tag=0x45545942, prior_bytes=None) -> bytes:
    payload = bytes(data)
    if prior_bytes:
        pb = bytes(prior_bytes); payload = bytes(a ^ (pb[i] if i < len(pb) else 0) for i, a in enumerate(payload))
    out, meta = bytearray(CCA3_MAGIC), (struct.pack("<I", int(kind_tag) & 0xFFFFFFFF) if kind_tag else b"")
    ext = len(payload); spec = SPEC_U8 | (0x20 if prior_bytes else 0)
    out.append(BIT_EXTENT | BIT_SPEC | (BIT_META if meta else 0) | ((BIT_SUPPORT | BIT_VALUES) if ext else 0) | BIT_LEAF)
    out.extend(encode_varint(ext)); out.append(spec)
    if meta:
        out.extend(encode_varint(len(meta))); out.extend(meta)
    if ext:
        out.extend(_full_support_pyramid(ext)); out.extend(payload)
    return bytes(out)


def tokenize_spans(data, spans, kind_tag=0x4E415053, *, retain_tags=False) -> bytes:
    src, sp_l = bytes(data), list(spans)
    if not sp_l:
        return tokenize(src, kind_tag)
    n = len(sp_l); open_st, active = [], [False] * n
    children: list[list[int]] = [[] for _ in range(n)]; roots: list[int] = []
    for i, (_, _, par, _) in enumerate(sp_l):
        t = par & 0xFFFFFFFF
        while t != 0xFFFFFFFF and (t >= i or not active[t]):
            t = (sp_l[t][2] & 0xFFFFFFFF) if t < i else 0xFFFFFFFF
        while open_st and open_st[-1] != t:
            active[open_st.pop()] = False
        active[i] = True; open_st.append(i); (roots if t == 0xFFFFFFFF else children[t]).append(i)
    out, rmeta = bytearray(CCA3_MAGIC), (struct.pack("<I", int(kind_tag) & 0xFFFFFFFF) if kind_tag else b"")
    out.append(BIT_EXTENT | BIT_SPEC | (BIT_META if rmeta else 0)); out.extend(encode_varint(len(src))); out.append(SPEC_U8)
    if rmeta:
        out.extend(encode_varint(len(rmeta))); out.extend(rmeta)

    def emit_node(idx: int, inh_sp: int) -> None:
        lo, hi, _, tag = sp_l[idx]; ch = children[idx]
        meta = struct.pack("<I", tag & 0xFFFFFFFF) if (retain_tags and tag) else b""
        nsp = _append_raw_byte_enclosure(out, src[lo:hi], meta, leaf=(len(ch) == 0), inh_spec=inh_sp)
        for c in ch:
            emit_node(c, nsp)
        if ch:
            out.append(0)

    for r in roots:
        emit_node(r, SPEC_U8)
    out.extend(b"\x00\x00")
    return bytes(out)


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

    def replay_leaves(self) -> bytes:
        return b"".join(self.wire[s.wire_lo:s.wire_hi] for s in self.spans if s.kind not in (SPAN_STREAM, SPAN_ENCLOSURE))

    def restore_enclosure_sparse(self, idx: int) -> tuple[list[int], list[int]]:
        e = self.enclosures[idx]
        if not (e.occ_count and e.extent and (e.mark & BIT_SUPPORT)):
            return [], []
        sites = [s for s in _decode_pyramid_sites(self.wire, e.sup_lo, e.extent, e.mark) if s < e.extent]
        return sites, _unpack_cca3_values(self.wire, e.val_lo, len(sites), e.val_spec)[:len(sites)]

    def restore_enclosure_dense(self, idx: int, limit: int = 1 << 60) -> list[int]:
        e = self.enclosures[idx]; ext = int(e.extent)
        if ext * 8 > int(limit):
            raise ValueError("dense restore exceeds limit")
        out = [0] * ext
        sites, vals = self.restore_enclosure_sparse(idx)
        for s, v in zip(sites, vals):
            out[s] = v
        return out

    def restore_progressive_dense(self, root_idx: int, limit: int = 1 << 60) -> list[int]:
        root = self.enclosures[root_idx]; ext = int(root.extent)
        if root.meta_hi - root.meta_lo < 6 or ext * 8 > int(limit):
            raise ValueError("invalid progressive root")
        plane, seen, out, runs = self.wire[root.meta_lo + 4], False, [0] * ext, []
        for ch in self.enclosures[root_idx + 1:]:
            if ch.parent == 0xFFFFFFFF or ch.parent < root_idx:
                break
            if ch.parent != root_idx or not ch.complete:
                continue
            if ch.mark & BIT_SUPPORT:
                if seen and not runs:
                    plane -= 1
                seen = True
                if plane < 0:
                    break
                sites = [s for s in _decode_pyramid_sites(self.wire, ch.sup_lo, ext, ch.mark) if s < ext]
                bits = _unpack_cca3_values(self.wire, ch.val_lo, len(sites), ch.val_spec)
                mag = 1 << plane
                for s, b in zip(sites, bits):
                    out[s] = -mag if b else mag
                if sites:
                    runs.append(sites)
            elif ch.mark & BIT_VALUES:
                plane -= 1
                if plane < 0:
                    break
                mag, bits, pos = 1 << plane, _unpack_cca3_values(self.wire, ch.val_lo, ch.occ_count, ch.val_spec), 0
                for sites in runs:
                    take = min(len(sites), len(bits) - pos)
                    for k in range(take):
                        if bits[pos + k]:
                            s = sites[k]; out[s] += -mag if out[s] < 0 else mag
                    pos += take
                    if pos >= len(bits):
                        break
        return out


def _smix_i64(x: torch.Tensor) -> torch.Tensor:
    u = x + (-7046029254386353131)
    u = (u ^ ((u >> 30) & 0x3FFFFFFFF)) * (-4658895280553007687)
    u = (u ^ ((u >> 27) & 0x1FFFFFFFFF)) * (-7723592293110705685)
    return u ^ ((u >> 31) & 0x1FFFFFFFF)


def _detokenize_hc01(wire: bytes) -> CCAForest | None:
    n = len(wire)
    if n < 23 or wire[:9] != b"CCA3\x07\x80\x20\x0c\x0c" or wire[9:13] != b"HC01" or wire[-2:] != b"\x00\x00":
        return None
    pos, tiles, up_q = 21, [], struct.Struct("<Q").unpack_from
    while pos < n - 2:
        bm = wire[pos]
        if bm not in (0x3C, 0x3E):
            return None
        s16 = 1 if bm == 0x3E else 0; hl = 2 + s16
        if pos + hl + 12 > n - 2 or (s16 and wire[pos + 1] != 0x0D) or wire[pos + hl - 1] != 4:
            return None
        k = up_q(wire, pos + hl + 4)[0].bit_count(); vp = pos + hl + 12 + (k << 3)
        if vp > n - 2:
            return None
        lms = struct.unpack_from(f"<{k}Q", wire, pos + hl + 12) if k else ()
        if 0 in lms:
            return None
        occ = sum(w.bit_count() for w in lms); end_p = vp + (occ << s16)
        if end_p > n - 2 or occ == 0:
            return None
        tiles.append((pos, hl, s16, vp, end_p, occ)); pos = end_p
    if pos != n - 2:
        return None
    pk_h = struct.Struct("<H").pack; ws_ba = bytearray(n * 2)
    sc_mag, sc_b1, kr0 = _sc_before(0, 1, 0, 1), _sc_before(0, 2, 0, 1), _sc_child(0, 7, 2)
    sc_re, sc_rs, kr1 = _sc_before(kr0, 3, 0, 2), _sc_before(kr0, 4, 0, 2), _sc_spec(kr0, 12)
    sc_rml, sc_rm, kr2 = _sc_before(kr1, 5, 12, 2), _sc_before(kr1, 6, 12, 2), _sc_meta(kr1, wire[9:21])
    sc_b2 = _sc_before(kr2, 2, 12, 2)
    ws_ba[:8] = pk_h(sc_mag) * 4; ws_ba[8:10] = pk_h(sc_b1); ws_ba[10:14] = pk_h(sc_re) * 2
    ws_ba[14:16] = pk_h(sc_rs); ws_ba[16:18] = pk_h(sc_rml); ws_ba[18:42] = pk_h(sc_rm) * 12
    ws_ba[(n - 2) * 2:(n - 1) * 2] = pk_h(sc_b2); ws_ba[(n - 1) * 2:n * 2] = pk_h(sc_b1)
    spans = [CCASpan(0xFFFFFFFF, 0, SPAN_STREAM, 0, 0, 0, n, 0), CCASpan(0, 0, SPAN_HEADER, 0, 0, 0, 4, sc_mag),
             CCASpan(0, 0, SPAN_ENCLOSURE, 12, 7, 4, 21, sc_b1), CCASpan(2, 0, SPAN_HEADER, 12, 7, 4, 9, sc_b1), CCASpan(2, 0, SPAN_META, 12, 7, 9, 21, sc_rm)]
    encs = [CCAEnclosure(0xFFFFFFFF, 2, 7, 12, 4096, 4, n - 1, 9, 21, 21, 21, 21, 21, 0, False, True)]
    if tiles:
        m = len(tiles); kt0_0, kt0_1 = _sc_child(kr2, 0x3C, 3), _sc_child(kr2, 0x3E, 3); kts_1 = _sc_spec(kt0_1, 13)
        hdr0 = pk_h(sc_b2) + pk_h(_sc_before(kt0_0, 5, 12, 3)) + pk_h(_sc_before(kt0_0, 6, 12, 3)) * 4
        hdr1 = pk_h(sc_b2) + pk_h(_sc_before(kt0_1, 4, 12, 3)) + pk_h(_sc_before(kts_1, 5, 13, 3)) + pk_h(_sc_before(kts_1, 6, 13, 3)) * 4
        sc_tm0, sc_tm1 = _sc_before(kt0_0, 6, 12, 3), _sc_before(kts_1, 6, 13, 3)
        meta_t = torch.frombuffer(bytearray(b"".join(wire[p + hl:p + hl + 4] for p, hl, *_ in tiles)), dtype=torch.uint8).reshape(m, 4).to(torch.int64)
        mh = torch.full((m,), 0x4D4554415F534350, dtype=torch.int64)
        for col in range(4):
            mh = _smix_i64(mh ^ meta_t[:, col])
        s16_t = torch.tensor([t[2] for t in tiles], dtype=torch.int64)
        u2i = lambda v: v if v < (1 << 63) else v - (1 << 64)
        kt1 = _smix_i64(torch.where(s16_t == 1, u2i(kts_1), u2i(kt0_0)) ^ mh); spb = 12 + s16_t
        s7, s8 = _smix_i64(kt1 ^ (7 << 40) ^ (spb << 32) ^ 3), _smix_i64(kt1 ^ (8 << 40) ^ (spb << 32) ^ 3)
        sup_l = ((s7 ^ (s7 >> 16) ^ (s7 >> 32) ^ (s7 >> 48)) & 0xFFFF).tolist()
        val_l = ((s8 ^ (s8 >> 16) ^ (s8 >> 32) ^ (s8 >> 48)) & 0xFFFF).tolist()
        sp_mk, enc_mk = CCASpan._make, CCAEnclosure._make
        for idx, ((p, hl, s16, vp, ep, occ), sc_s, sc_v) in enumerate(zip(tiles, sup_l, val_l), 1):
            mp, sp_p, vs, bm = p + hl, p + hl + 4, 12 + s16, 0x3C + (s16 << 1)
            ws_ba[p * 2:sp_p * 2] = hdr1 if s16 else hdr0
            ws_ba[sp_p * 2:vp * 2] = pk_h(sc_s) * (vp - sp_p); ws_ba[vp * 2:ep * 2] = pk_h(sc_v) * (ep - vp)
            esp = len(spans)
            spans.extend((sp_mk((2, idx, SPAN_ENCLOSURE, vs, bm, p, sp_p, sc_b2)), sp_mk((esp, idx, SPAN_HEADER, vs, bm, p, mp, sc_b2)),
                          sp_mk((esp, idx, SPAN_META, vs, bm, mp, sp_p, sc_tm1 if s16 else sc_tm0)), sp_mk((esp, idx, SPAN_SUPPORT, vs, bm, sp_p, vp, sc_s)), sp_mk((esp, idx, SPAN_VALUES, vs, bm, vp, ep, sc_v))))
            encs.append(enc_mk((0, esp, bm, vs, 4096, p, ep, mp, sp_p, sp_p, vp, vp, ep, occ, True, True)))
    spans.extend((CCASpan(2, 0, SPAN_CLOSE, 12, 0, n - 2, n - 1, sc_b2), CCASpan(0, 0, SPAN_CLOSE, 0, 0, n - 1, n, sc_b1)))
    return CCAForest(wire, tuple(spans), tuple(encs), torch.frombuffer(ws_ba, dtype=torch.uint16), True, True, 0)


def detokenize(wire_in: bytes | bytearray | memoryview) -> CCAForest:
    wire = bytes(wire_in); fast = _detokenize_hc01(wire)
    if fast is not None:
        return fast
    n = len(wire); pk_h = struct.Struct("<H").pack
    ws_ba = bytearray(n * 2)
    if n < 4 or wire[:4] != CCA3_MAGIC:
        return CCAForest(wire, (CCASpan(0xFFFFFFFF, 0, SPAN_LITERAL, 0, 0, 0, n, 0),) if n else (), (), torch.frombuffer(ws_ba, dtype=torch.uint16) if n else torch.empty(0, dtype=torch.uint16), False, False, 1 if n else 0)
    sc_mag = _sc_before(0, 1, 0, 1); ws_ba[:8] = pk_h(sc_mag) * 4
    spans: list[CCASpan] = [CCASpan(0xFFFFFFFF, 0, SPAN_STREAM, 0, 0, 0, n, 0), CCASpan(0, 0, SPAN_HEADER, 0, 0, 0, 4, sc_mag)]
    encs: list[CCAEnclosure] = []; stack: list[list] = [[0, 1, 0, 0xFF, 0, False, 0, 0xFFFFFFFF, 0]]
    pos, lifted, closed = 4, 0, False
    while pos < n:
        h0, dp0, sp0, inh_sp, inh_ext, inh_hext, p_sp, p_enc, inh_occ = stack[-1]
        b_mark, sc_body = wire[pos], _sc_before(h0, 2, sp0, dp0); ws_ba[pos * 2:pos * 2 + 2] = pk_h(sc_body)
        if b_mark == 0:
            spans.append(CCASpan(p_sp, p_enc if p_enc != 0xFFFFFFFF else 0, SPAN_CLOSE, sp0, 0, pos, pos + 1, sc_body)); pos += 1
            if len(stack) == 1:
                closed = True
                if pos < n:
                    lifted += 1; sc_l = _sc_before(0, 0, 0, 1); ws_ba[pos * 2:n * 2] = pk_h(sc_l) * (n - pos); spans.append(CCASpan(0, 0, SPAN_LITERAL, 0, 0, pos, n, sc_l))
                break
            ei = stack.pop()[7]; encs[ei] = encs[ei]._replace(wire_hi=pos, complete=True); continue
        if b_mark & 0x80:
            lifted += 1; spans.append(CCASpan(p_sp, p_enc if p_enc != 0xFFFFFFFF else 0, SPAN_LITERAL, 0, 0, pos, n, sc_body)); break
        hdr_lo = pos; pos += 1; dp1 = dp0 + 1; kh, ksp = _sc_child(h0, b_mark, dp1), sp0
        ext, has_ext = inh_ext, inh_hext; vspec, has_spec = (inh_sp if inh_sp != 0xFF else 0), (inh_sp != 0xFF)
        if b_mark & BIT_EXTENT:
            p0 = pos; ext, pos = decode_varint_buf(wire, pos); ws_ba[p0 * 2:pos * 2] = pk_h(_sc_before(kh, 3, ksp, dp1)) * (pos - p0)
            if ext < 0:
                lifted += 1; break
            has_ext = True
        if b_mark & BIT_SPEC:
            if pos >= n or (wire[pos] & 0xC0):
                lifted += 1; break
            ws_ba[pos * 2:pos * 2 + 2] = pk_h(_sc_before(kh, 4, ksp, dp1)); vspec = wire[pos]; pos += 1; kh = _sc_spec(kh, vspec); ksp = vspec; has_spec = True
        meta_lo = meta_hi = pos
        if b_mark & BIT_META:
            p0 = pos; mlen, pos = decode_varint_buf(wire, pos); ws_ba[p0 * 2:pos * 2] = pk_h(_sc_before(kh, 5, ksp, dp1)) * (pos - p0)
            if mlen < 0 or pos + mlen > n:
                lifted += 1; break
            hdr_hi, meta_lo, meta_hi, sc_m = pos, pos, pos + mlen, _sc_before(kh, 6, ksp, dp1); ws_ba[meta_lo * 2:meta_hi * 2] = pk_h(sc_m) * mlen; pos = meta_hi
        else:
            hdr_hi, sc_m = pos, 0
        enc_idx, enc_sp = len(encs), len(spans)
        spans.append(CCASpan(p_sp, enc_idx, SPAN_ENCLOSURE, vspec, b_mark, hdr_lo, pos, sc_body))
        spans.append(CCASpan(enc_sp, enc_idx, SPAN_HEADER, vspec, b_mark, hdr_lo, hdr_hi, sc_body))
        if meta_hi > meta_lo:
            spans.append(CCASpan(enc_sp, enc_idx, SPAN_META, vspec, b_mark, meta_lo, meta_hi, sc_m)); kh = _sc_meta(kh, wire[meta_lo:meta_hi])
        sup_lo = sup_hi = pos; occ = 0
        if b_mark & BIT_SUPPORT:
            if not has_ext or ext <= 0:
                lifted += 1; break
            sc_sup = _sc_before(kh, 7, ksp, dp1); sc_sup_b = pk_h(sc_sup)
            if ext == 1 and (b_mark & BIT_VALUES):
                occ = 1
            elif ext <= 64:
                nb = (ext + 7) >> 3
                if pos + nb > n or (int.from_bytes(wire[pos:pos + nb], "little") >> ext):
                    lifted += 1; break
                occ = int.from_bytes(wire[pos:pos + nb], "little").bit_count(); ws_ba[pos * 2:(pos + nb) * 2] = sc_sup_b * nb; pos += nb
            else:
                hp, cap, rw = 1, 64, 1
                while cap < ext:
                    cap <<= 6; hp += 1
                for lv in range(hp - 1, -1, -1):
                    end_p = pos + rw * 8
                    if end_p > n:
                        lifted += 1; rw = -1; break
                    words = struct.unpack_from(f"<{rw}Q", wire, pos)
                    if lv < hp - 1 and 0 in words:
                        lifted += 1; rw = -1; break
                    ws_ba[pos * 2:end_p * 2] = sc_sup_b * (rw * 8); pos = end_p; rw = sum(w.bit_count() for w in words)
                if rw < 0:
                    break
                occ = rw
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
                lifted += 1; break
            vb = (occ * _WIDTH_FROM_CODE[vspec & 7] + 7) >> 3
            if pos + vb > n:
                lifted += 1; break
            val_hi = pos + vb
            if vb > 0:
                sc_val = _sc_before(kh, 8, ksp, dp1); ws_ba[val_lo * 2:val_hi * 2] = pk_h(sc_val) * vb
                spans.append(CCASpan(enc_sp, enc_idx, SPAN_VALUES, vspec, b_mark, val_lo, val_hi, sc_val))
            pos = val_hi
        is_leaf = (b_mark & BIT_LEAF) != 0
        encs.append(CCAEnclosure(p_enc, enc_sp, b_mark, vspec, ext, hdr_lo, pos, meta_lo, meta_hi, sup_lo, sup_hi, val_lo, val_hi, occ, is_leaf, True))
        if not is_leaf:
            stack.append([kh, dp1, ksp, vspec if has_spec else inh_sp, ext, has_ext, enc_sp, enc_idx, 0 if (b_mark & BIT_SUPPORT) and occ == 0 else (occ if (b_mark & BIT_SUPPORT) else inh_occ)])
    strict_ok = (lifted == 0) and (len(stack) == 1) and all(e.complete and e.intact for e in encs)
    return CCAForest(wire, tuple(spans), tuple(encs), torch.frombuffer(ws_ba, dtype=torch.uint16), strict_ok, closed or len(stack) == 1, lifted)


def detokenize_outer_bytes(wire, limit=64 << 20) -> bytes:
    f, out, lim = detokenize(wire), bytearray(), int(limit)
    for e in f.enclosures:
        if (e.val_spec & 0x1F) == SPEC_U8 and e.val_hi > e.val_lo and len(out) < lim:
            out.extend(f.wire[e.val_lo:e.val_lo + min(lim - len(out), e.val_hi - e.val_lo)])
    return bytes(out)


def detokenize_into(wire, target) -> bool:
    raw = detokenize_outer_bytes(wire, len(target) + 1)
    if len(raw) != len(target):
        return False
    memoryview(target)[:] = raw
    return True


def _encode_pyramid_sites(out: bytearray, ext: int, sites: list[int]) -> None:
    if ext <= 64:
        if ext > 1:
            out.extend(sum(1 << i for i in sites).to_bytes((ext + 7) >> 3, "little"))
        return
    h, cap = 1, 64
    while cap < ext:
        cap <<= 6; h += 1
    lvl_maps = [{i: 1 for i in sites}]
    for _ in range(h):
        cur, par = lvl_maps[-1], {}
        for idx in sorted(cur):
            par[idx >> 6] = par.get(idx >> 6, 0) | (1 << (idx & 63))
        lvl_maps.append(par)
    for lv in range(h, 0, -1):
        for k in sorted(lvl_maps[lv]):
            out.extend(lvl_maps[lv][k].to_bytes(8, "little"))


def _pack_1bit(out: bytearray, bits: list[int]) -> None:
    nb = (len(bits) + 7) >> 3; buf = bytearray(nb)
    for i, b in enumerate(bits):
        if b:
            buf[i >> 3] |= 1 << (i & 7)
    out.extend(buf)


def _append_progressive_enclosure(out: bytearray, kind_tag: int, meta: bytes, stage, min_plane: int = 0) -> None:
    vals = [int(v) for v in stage]; ext, mp = len(vals), int(min_plane) & 0x3F
    by_plane: dict[int, list[tuple[int, int]]] = {}
    for i, v in enumerate(vals):
        if v != 0:
            p = abs(v).bit_length() - 1
            if p >= mp:
                by_plane.setdefault(p, []).append((i, v))
    top = max(by_plane, default=mp)
    rm = struct.pack("<IBB", int(kind_tag) & 0xFFFFFFFF, top, mp) + bytes(meta)
    out.append(BIT_EXTENT | BIT_SPEC | BIT_META); out.extend(encode_varint(ext)); out.append(0x01)
    out.extend(encode_varint(len(rm))); out.extend(rm)
    active: list[tuple[int, int]] = []
    for p in range(top, mp - 1, -1):
        if active:
            out.append(BIT_VALUES | BIT_LEAF); _pack_1bit(out, [(abs(v) >> p) & 1 for _, v in active])
        grp = by_plane.get(p)
        if grp:
            out.append(BIT_SUPPORT | BIT_VALUES | BIT_LEAF | BIT_ACCUM)
            _encode_pyramid_sites(out, ext, [i for i, _ in grp])
            _pack_1bit(out, [1 if v < 0 else 0 for _, v in grp])
            active.extend(grp)
    out.append(0)


def _encode_signed_stage(out: bytearray, stage, leaf: bool) -> None:
    vals = [int(v) for v in stage]; ext = len(vals)
    nz = [(i, zigzag_encode(v) - 1) for i, v in enumerate(vals) if v != 0]
    if not nz:
        out.append(BIT_EXTENT | (BIT_LEAF if leaf else 0)); out.extend(encode_varint(ext)); return
    max_zz = max(z for _, z in nz); s16 = max_zz > 255; spec = 0x0F if max_zz > 65535 else (SPEC_S16 if s16 else SPEC_S8)
    out.append(BIT_EXTENT | BIT_SPEC | BIT_SUPPORT | BIT_VALUES | (BIT_LEAF if leaf else 0)); out.extend(encode_varint(ext)); out.append(spec)
    _encode_pyramid_sites(out, ext, [i for i, _ in nz])
    out.extend(struct.pack(f"<{len(nz)}Q", *(z for _, z in nz)) if spec == 0x0F else (struct.pack(f"<{len(nz)}H", *(z for _, z in nz)) if s16 else bytes(z for _, z in nz)))


def tokenize_stages(kind_tag, meta, stages, nest_chain=False, *, progressive_bitplanes=False, min_plane=0, release_fraction=None):
    out, m_bytes, cuts = bytearray(CCA3_MAGIC), struct.pack("<I", int(kind_tag) & 0xFFFFFFFF) + bytes(meta), []
    out.append(BIT_META); out.extend(encode_varint(len(m_bytes))); out.extend(m_bytes)
    for stg in stages:
        if progressive_bitplanes:
            _append_progressive_enclosure(out, int(kind_tag), b"", stg, int(min_plane))
        else:
            _encode_signed_stage(out, stg, leaf=not nest_chain)
        cuts.append(len(out))
    if nest_chain and not progressive_bitplanes:
        out.extend(b"\x00" * len(stages))
    out.extend(b"\x00\x00")
    if release_fraction is None:
        return bytes(out)
    return bytes(out), (cuts[min(len(cuts) - 1, max(0, int(len(cuts) * float(release_fraction))))] if cuts else len(out))


def tokenize_bitplanes(kind_tag, meta, dense, min_plane=0) -> bytes:
    out = bytearray(CCA3_MAGIC); _append_progressive_enclosure(out, int(kind_tag), bytes(meta), dense, int(min_plane)); return bytes(out)


def encode_stream(kind_tag, shared_meta, arrivals, progressive_bitplanes=False, min_plane=0, close_stream=True) -> bytes:
    out, rm = bytearray(CCA3_MAGIC), struct.pack("<I", int(kind_tag) & 0xFFFFFFFF) + bytes(shared_meta)
    out.append(BIT_META); out.extend(encode_varint(len(rm))); out.extend(rm)
    for arr_meta, stages in arrivals:
        am = bytes(arr_meta)
        out.extend(bytes((BIT_META,)) + encode_varint(len(am)) + am if am else bytes((BIT_EXTENT, 0)))
        for stg in stages:
            if progressive_bitplanes:
                _append_progressive_enclosure(out, int(kind_tag), b"", stg, int(min_plane))
            else:
                _encode_signed_stage(out, stg, leaf=True)
        out.append(0)
    out.append(0)
    if close_stream:
        out.append(0)
    return bytes(out)


def tokenize_gif_field(data, *, cuts=False):
    from .cca.fused_views import tokenize_gif_field_fused
    return tokenize_gif_field_fused(data, cuts=bool(cuts))


def read_field(wire, *, through=(1 << 64) - 1, key_only=False):
    from .cca.fused_views import read_hc01_field
    return read_hc01_field(wire, through=int(through), key_only=bool(key_only))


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


class _StreamWriter:
    def __init__(self, write_magic: bool = True) -> None:
        self._buf, self._depth = bytearray(CCA3_MAGIC if write_magic else b""), 0

    def begin_enclosure(self, *, extent: int | None = None, has_extent: bool = False, bit_width: int = 8, is_signed: bool = False, meta: bytes = b"") -> None:
        he = has_extent or (extent is not None)
        spec = ({0: 0, 1: 1, 2: 2, 4: 3, 8: 4, 16: 5, 32: 6, 64: 7}.get(int(bit_width), 4)) | (8 if is_signed else 0)
        self._buf.append((BIT_EXTENT if he else 0) | BIT_SPEC | (BIT_META if meta else 0))
        if he:
            self._buf.extend(encode_varint(int(extent or 0)))
        self._buf.append(spec)
        if meta:
            self._buf.extend(encode_varint(len(meta))); self._buf.extend(meta)
        self._depth += 1

    def write_bytes(self, payload: bytes) -> None:
        b = bytes(payload)
        self._buf.append(BIT_EXTENT | BIT_SPEC | ((BIT_SUPPORT | BIT_VALUES) if b else 0) | BIT_LEAF)
        self._buf.extend(encode_varint(len(b))); self._buf.append(SPEC_U8)
        if b:
            self._buf.extend(_full_support_pyramid(len(b))); self._buf.extend(b)

    def write_stage(self, vals) -> None:
        _encode_signed_stage(self._buf, vals, leaf=True)

    def end_enclosure(self) -> None:
        if self._depth > 0:
            self._buf.append(0); self._depth -= 1

    def finish(self, close_stream: bool = True) -> bytes:
        while self._depth > 0:
            self.end_enclosure()
        if close_stream:
            self._buf.append(0)
        return bytes(self._buf)


class _Transducer:
    def __init__(self) -> None:
        self._buf = bytearray()

    def push(self, chunk: bytes) -> CCAForest:
        self._buf.extend(chunk); return detokenize(self._buf)


def transducer() -> _Transducer:
    return _Transducer()


def stream_writer(write_magic: bool = True) -> _StreamWriter:
    return _StreamWriter(bool(write_magic))
