"""ccctok — causal closure collapsing tokenizer (single value-blind CCA3 wire implementation, zero C/C++)."""
from __future__ import annotations
from array import array
import math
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
    u = (x + 0x9E3779B97F4A7C15) & _UINT64_MASK
    u = ((u ^ (u >> 30)) * 0xBF58476D1CE4E5B9) & _UINT64_MASK
    u = ((u ^ (u >> 27)) * 0x94D049BB133111EB) & _UINT64_MASK
    return (u ^ (u >> 31)) & _UINT64_MASK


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
        t = -1 if int(par) in (-1, 0xFFFF, 0xFFFFFFFF) else int(par)
        while t != -1 and (t >= i or not active[t]):
            p2 = int(sp_l[t][2]) if t < i else -1
            t = -1 if p2 in (-1, 0xFFFF, 0xFFFFFFFF) else p2
        while open_st and open_st[-1] != t:
            active[open_st.pop()] = False
        active[i] = True; open_st.append(i); (roots if t == -1 else children[t]).append(i)
    out, rmeta = bytearray(CCA3_MAGIC), (struct.pack("<I", int(kind_tag) & 0xFFFFFFFF) if kind_tag else b"")
    out.append(BIT_EXTENT | BIT_SPEC | (BIT_META if rmeta else 0)); out.extend(encode_varint(len(src))); out.append(SPEC_U8)
    if rmeta:
        out.extend(encode_varint(len(rmeta))); out.extend(rmeta)

    def emit_node(idx: int, inh_sp: int, inh_tag: int) -> None:
        lo, hi, _, tag = sp_l[idx]; ch = children[idx]; tg = int(tag) & 0xFFFFFFFF
        meta = struct.pack("<I", tg) if (retain_tags and tg != (inh_tag & 0xFFFFFFFF)) else b""
        nsp = _append_raw_byte_enclosure(out, src[lo:hi], meta, leaf=(len(ch) == 0), inh_spec=inh_sp)
        for c in ch:
            emit_node(c, nsp, tg)
        if ch:
            out.append(0)

    for r in roots:
        emit_node(r, SPEC_U8, int(kind_tag))
    out.append(0)
    return bytes(out)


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
        sites = [s for s in _decode_pyramid_sites(self.wire, e.sup_lo, e.extent, e.mark) if s < e.extent]
        if e.val_spec == SPEC_S8:
            u8s = list(self.wire[e.val_lo:e.val_lo + len(sites)])
            if not (e.mark & BIT_LEAF) and idx + 1 < len(self.enclosures) and self.enclosures[idx + 1].parent == idx:
                ch = self.enclosures[idx + 1]; ov_buf = self.wire[ch.val_lo:ch.val_hi]; pos = 0
                for k, d in enumerate(u8s):
                    if d == 255 and pos < len(ov_buf):
                        ex, pos = decode_varint_buf(ov_buf, pos)
                        u8s[k] = 255 + max(0, ex)
            return sites, [zigzag_decode(z + 1) for z in u8s]
        return sites, _unpack_cca3_values(self.wire, e.val_lo, len(sites), e.val_spec)[:len(sites)]

    def restore_enclosure_dense(self, idx: int, limit: int = 1 << 60) -> array:
        e = self.enclosures[idx]; ext = int(e.extent)
        if ext * 8 > int(limit):
            raise ValueError("dense restore exceeds limit")
        out = [0] * ext
        for s, v in zip(*self.restore_enclosure_sparse(idx)):
            out[s] = v
        return array("q", out)

    def restore_progressive_dense(self, root_idx: int, limit: int = 1 << 60) -> array:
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
    pos, lifted, closed = 4, 0, False
    while pos < n:
        h0, dp0, sp0, inh_sp, inh_ext, inh_hext, p_sp, p_enc, inh_occ, inh_mlo, inh_mhi = stack[-1]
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
        meta_lo, meta_hi, has_meta = inh_mlo, inh_mhi, False
        if b_mark & BIT_META:
            p0 = pos; mlen, pos = decode_varint_buf(wire, pos); ws_ba[p0 * 2:pos * 2] = pk_h(_sc_before(kh, 5, ksp, dp1)) * (pos - p0)
            if mlen < 0 or pos + mlen > n:
                lifted += 1; break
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
            stack.append([kh, dp1, ksp, vspec if has_spec else inh_sp, ext, has_ext, enc_sp, enc_idx, 0 if (b_mark & BIT_SUPPORT) and occ == 0 else (occ if (b_mark & BIT_SUPPORT) else inh_occ), meta_lo, meta_hi])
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


def append_value_blind_stage(out: bytearray, stage, *, leaf: bool = True, meta: bytes = b"", inh_s8: bool = True) -> None:
    """Equal-Support Law: fixed SPEC_S8 primary u8 digits min(255, zz_nz(v)) + optional 255-excess LEB128 child."""
    vals = [int(v) for v in stage]; ext = len(vals)
    nz = [(i, zigzag_encode(v) - 1) for i, v in enumerate(vals) if v != 0]
    if not nz:
        out.append(BIT_EXTENT | (BIT_META if meta else 0) | (BIT_LEAF if leaf else 0))
        out.extend(encode_varint(ext))
        if meta:
            out.extend(encode_varint(len(meta))); out.extend(meta)
        return
    ovf = [z - 255 for _, z in nz if z >= 255]
    has_ov = len(ovf) > 0; is_leaf = leaf and not has_ov; need_sp = not inh_s8
    out.append(BIT_EXTENT | (BIT_SPEC if need_sp else 0) | (BIT_META if meta else 0) | BIT_SUPPORT | BIT_VALUES | (BIT_LEAF if is_leaf else 0))
    out.extend(encode_varint(ext))
    if need_sp:
        out.append(SPEC_S8)
    if meta:
        out.extend(encode_varint(len(meta))); out.extend(meta)
    _encode_pyramid_sites(out, ext, [i for i, _ in nz])
    out.extend(bytes(255 if z >= 255 else z for _, z in nz))
    if has_ov:
        ov_b = b"".join(encode_varint(x) for x in ovf)
        out.append(BIT_EXTENT | BIT_SPEC | BIT_SUPPORT | BIT_VALUES | BIT_LEAF)
        out.extend(encode_varint(len(ov_b))); out.append(SPEC_U8)
        out.extend(_full_support_pyramid(len(ov_b))); out.extend(ov_b)
        if leaf:
            out.append(0)


def tokenize_stages(kind_tag, meta, stages, nest_chain=False, *, progressive_bitplanes=False, min_plane=0, release_fraction=None):
    st_l = list(stages); n = len(st_l)
    out, m_bytes, cuts = bytearray(CCA3_MAGIC), struct.pack("<I", int(kind_tag) & 0xFFFFFFFF) + bytes(meta), []
    out.append(BIT_EXTENT | BIT_SPEC | BIT_META | (BIT_LEAF if n == 0 else 0)); out.append(0); out.append(SPEC_S8)
    out.extend(encode_varint(len(m_bytes))); out.extend(m_bytes)
    for stg in st_l:
        if progressive_bitplanes:
            _append_progressive_enclosure(out, int(kind_tag), b"", stg, int(min_plane))
        else:
            append_value_blind_stage(out, stg, leaf=not nest_chain, inh_s8=True)
        cuts.append(len(out))
    if nest_chain and not progressive_bitplanes:
        out.extend(b"\x00" * n)
    if n > 0:
        out.append(0)
    if release_fraction is None:
        return bytes(out)
    rf = float(release_fraction)
    if rf < 0 or n == 0:
        return bytes(out), 0
    rc = min(max(1, round(min(max(rf, 0.0), 1.0) * n)), n - 1 if n > 1 else 1)
    return bytes(out), cuts[rc - 1]


def tokenize_bitplanes(kind_tag, meta, dense, min_plane=0) -> bytes:
    out = bytearray(CCA3_MAGIC); _append_progressive_enclosure(out, int(kind_tag), bytes(meta), dense, int(min_plane)); return bytes(out)


def encode_stream(kind_tag, shared_meta, arrivals, progressive_bitplanes=False, min_plane=0, close_stream=True) -> bytes:
    out, rm = bytearray(CCA3_MAGIC), struct.pack("<I", int(kind_tag) & 0xFFFFFFFF) + bytes(shared_meta)
    out.append(BIT_SPEC | BIT_META); out.append(SPEC_S8); out.extend(encode_varint(len(rm))); out.extend(rm)
    for arr_meta, stages in arrivals:
        am = bytes(arr_meta)
        out.extend(bytes((BIT_META,)) + encode_varint(len(am)) + am if am else bytes((BIT_EXTENT, 0)))
        for stg in stages:
            if progressive_bitplanes:
                _append_progressive_enclosure(out, int(kind_tag), b"", stg, int(min_plane))
            else:
                append_value_blind_stage(out, stg, leaf=True, inh_s8=True)
        out.append(0)
    out.append(0)
    if close_stream:
        out.append(0)
    return bytes(out)


def ycocg_forward_view(bgra_u8: torch.Tensor) -> torch.Tensor:
    x = bgra_u8.to(torch.int32); b, g, r = x[..., 0], x[..., 1], x[..., 2]
    co = r - b; t = b + (co >> 1); cg = g - t; y = t + (cg >> 1)
    return torch.stack((y, co, cg, x[..., 3]), dim=-1) if x.shape[-1] >= 4 else torch.stack((y, co, cg), dim=-1)


def ycocg_inverse_view(ycocga: torch.Tensor) -> torch.Tensor:
    y, co, cg = ycocga[..., 0], ycocga[..., 1], ycocga[..., 2]
    t = y - (cg >> 1); g = cg + t; b = t - (co >> 1)
    cols = (b, g, b + co, ycocga[..., 3]) if ycocga.shape[-1] >= 4 else (b, g, b + co)
    return torch.stack(cols, dim=-1).clamp(0, 255).to(torch.uint8)


CC01_TAG = b"CC01"
FOURCC_CC01 = int.from_bytes(CC01_TAG, "little")
_CC01_HDR = struct.Struct("<4sBBBBHH")
CHIRP_RATES: tuple[float, ...] = (0.0, 1.0, -1.0, 3.0, -3.0, 6.0, -6.0, 12.0)


class FieldView(NamedTuple):
    width: int; height: int; loops: int; durations: tuple[int, ...]; time_base: tuple[int, int]
    image_terms: int; motion_terms: int; changes: int; frames_bgra: torch.Tensor

    def displays(self):
        return (bytes(f.contiguous().view(torch.uint8).tolist()) for f in self.frames_bgra.unbind(0))


def _step_n(x: int, k: int) -> int:
    for _ in range(k):
        x = (x + 1) >> 1
    return x


def _dt_of(m: int, dt: int, wt: int, is_chirp: bool = False) -> int:
    if wt == 0:
        return 0
    if is_chirp:
        return ((wt + 1) >> 1).bit_length()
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


def _chirp1d_inv(w: torch.Tensor, r_idx: int, s_rank: int) -> torch.Tensor:
    m = int(w.shape[0])
    scale = 0.5 if s_rank == 2 else 16.0
    re = w[..., 0::2].to(torch.float32) * scale
    im = w[..., 1::2].to(torch.float32) * scale
    z = torch.zeros_like(re, dtype=torch.complex64)
    for wt in range(m):
        q = (wt + 1) >> 1
        z[(q if (wt & 1) else (m - q)) % m] = torch.complex(re[wt], im[wt])
    u = ((torch.arange(m, dtype=torch.float32) + 0.5) / float(m) - 0.5).reshape((m,) + (1,) * (re.ndim - 1))
    phase = 2.0 * math.pi * CHIRP_RATES[r_idx & 7] * (u * u)
    rec = (torch.fft.ifft(z, dim=0, norm="ortho") * torch.complex(torch.cos(phase), torch.sin(phase))).real
    return rec.round().to(torch.int32)


def _sqrt_hann_window(window: int) -> torch.Tensor:
    return torch.sin(math.pi * (torch.arange(window, dtype=torch.float32) + 0.5) / float(window))


def window_ola_analysis(
    samples_i16: torch.Tensor, *, window: int = 32, arrival_windows: int = 64,
) -> tuple[torch.Tensor, int]:
    """50%-overlapped periodic sqrt-Hann COLA framing -> [N_arr * M, B_windows, C] int16 field."""
    x = samples_i16.to(torch.int16)
    if x.ndim == 1:
        x = x.unsqueeze(-1)
    n_orig, c_ch = int(x.shape[0]), int(x.shape[1])
    m = max(4, min(32, int(window) & ~1))
    hop = m >> 1
    if n_orig == 0:
        return torch.zeros((m, 1, max(1, c_ch)), dtype=torch.int16), 0
    pad_l = hop
    rem = (n_orig + pad_l) % hop
    pad_r = hop + ((hop - rem) % hop)
    xp = torch.nn.functional.pad(x.to(torch.float32).transpose(0, 1), (pad_l, pad_r)).transpose(0, 1)
    wins = xp.unfold(0, m, hop)  # [n_wins, C, M]
    w_tot = int(wins.shape[0])
    b_win = max(1, min(int(arrival_windows), w_tot))
    n_arr = (w_tot + b_win - 1) // b_win
    if n_arr * b_win > w_tot:
        wins = torch.nn.functional.pad(wins, (0, 0, 0, 0, 0, n_arr * b_win - w_tot))
    w_fn = _sqrt_hann_window(m).reshape(1, 1, m)
    framed = (wins * w_fn).round().clamp(-32768, 32767).to(torch.int16)  # [N_arr * B, C, M]
    field = framed.reshape(n_arr, b_win, c_ch, m).permute(0, 3, 1, 2).contiguous().reshape(n_arr * m, b_win, c_ch)
    return field, n_orig


def synthesize_ola_chirplet_stream(
    wire_or_field, *, orig_samples: int = 0, window: int = 32, through: int = (1 << 64) - 1,
) -> torch.Tensor:
    """Invert a (T=1, R=1) COLA chirplet CC01 stream back to click-free continuous [N, C] int16 waveform."""
    fv = wire_or_field if isinstance(wire_or_field, FieldView) else read_cc01_field(wire_or_field, through=through)
    fr = fv.frames_bgra
    if fr.numel() == 0:
        return torch.zeros((max(0, orig_samples), 1), dtype=torch.int16)
    m = max(4, min(32, int(window) & ~1))
    hop = m >> 1
    tot_t, b_win, c_ch = int(fr.shape[0]), int(fr.shape[1]), int(fr.shape[2])
    n_arr = tot_t // m
    if n_arr == 0:
        return torch.zeros((max(0, orig_samples), c_ch), dtype=torch.int16)
    wins = fr[:n_arr * m].to(torch.float32).reshape(n_arr, m, b_win, c_ch).permute(0, 2, 1, 3).reshape(n_arr * b_win, m, c_ch)
    w_fn = _sqrt_hann_window(m).reshape(1, m, 1)
    weighted = wins * w_fn
    n_wins = int(weighted.shape[0])
    out_len = (n_wins - 1) * hop + m
    out = torch.zeros((out_len, c_ch), dtype=torch.float32)
    even = weighted[0::2]
    out[:even.shape[0] * m].add_(even.reshape(-1, c_ch))
    if n_wins > 1:
        odd = weighted[1::2]
        out[hop:hop + odd.shape[0] * m].add_(odd.reshape(-1, c_ch))
    trimmed = out[hop:hop + orig_samples] if orig_samples > 0 else out[hop:max(hop, out_len - hop)]
    return trimmed.round().clamp(-32768, 32767).to(torch.int16)


def encode_cc01_field(
    frames: torch.Tensor, *, s_rank: int = 2, time_base: tuple[int, int] = (1, 100),
    arrival_window: int = 16, quant_shift: int = 0, deadzone: int = 0,
    ycocg: bool = False, progressive_bitplanes: bool = False, release_fraction: float | None = None,
    chirplet: bool = True, chirp_rate_idx: int = 1, windowed_ola: bool = False,
) -> tuple[bytes, int, bool]:
    from .cca.fused_views import encode_cc01_field_fused
    wire, cut, nonempty = encode_cc01_field_fused(
        frames, s_rank=s_rank, time_base=time_base, arrival_window=arrival_window,
        quant_shift=quant_shift, deadzone=deadzone, ycocg=ycocg, release_fraction=release_fraction,
        chirplet=chirplet, chirp_rate_idx=chirp_rate_idx, windowed_ola=windowed_ola,
    )
    if not progressive_bitplanes:
        return wire, cut, nonempty
    forest = detokenize(wire); encs = forest.enclosures
    rm = forest.wire[encs[0].meta_lo:encs[0].meta_hi]; rmeta = rm[4:]
    m = forest.wire[encs[1].meta_lo] if len(encs) > 1 and encs[1].meta_hi > encs[1].meta_lo else int(frames.shape[0])
    is_chirp = bool(rm[7] & 0x10) if len(rm) >= 8 else False
    c_ch = rm[6] if len(rm) >= 7 else int(frames.shape[-1])
    cw, ch = (int(frames.shape[2]), int(frames.shape[1])) if s_rank == 2 else (int(frames.shape[1]), 1)
    ds = (max(cw, ch) - 1).bit_length() if max(cw, ch) > 1 else 0
    dt = (m - 1).bit_length() if m > 1 else 0; nlids = (max(ds, dt) << 1) + 2
    sz_s = [c_ch if d == 0 else ((_step_n(ch, ds - d) * _step_n(cw, ds - d) - ((_step_n(ch, ds - d) + 1) >> 1) * ((_step_n(cw, ds - d) + 1) >> 1)) * c_ch if s_rank == 2 else (_step_n(cw, ds - d) >> 1) * c_ch) for d in range(ds + 1)]
    ext_l = [0] * nlids
    for wt in range(m):
        dtv, im = _dt_of(m, dt, wt, is_chirp), int(wt > 0)
        for d in range(ds + 1):
            ext_l[(max(d, dtv) << 1) | im] += sz_s[d]
    by_lid = {forest.wire[e.meta_lo]: list(forest.restore_enclosure_dense(i)) for i, e in enumerate(encs) if e.parent == 1 and e.meta_hi > e.meta_lo}
    st_l = [by_lid.get(lid) or [0] * ext_l[lid] for lid in range(nlids) if ext_l[lid] > 0]
    res = tokenize_stages(FOURCC_CC01, bytes((m,)) + rmeta, st_l, progressive_bitplanes=True, release_fraction=release_fraction)
    return (res[0], res[1], nonempty) if isinstance(res, tuple) else (res, 0, nonempty)


def read_cc01_field(wire_or_forest, *, through: int = (1 << 64) - 1, key_only: bool = False) -> FieldView:
    raw = bytes(wire_or_forest) if isinstance(wire_or_forest, (bytes, bytearray, memoryview)) else wire_or_forest.wire
    forest = detokenize(raw[:min(len(raw), int(through))]); encs = forest.enclosures
    if not encs or encs[0].meta_hi - encs[0].meta_lo < 15:
        return FieldView(0, 0, 0, (), (1, 100), 0, 0, 0, torch.empty((0, 0, 0, 4), dtype=torch.uint8))
    rm = forest.wire[encs[0].meta_lo:encs[0].meta_hi]
    if rm[:4] != CC01_TAG:
        return FieldView(0, 0, 0, (), (1, 100), 0, 0, 0, torch.empty((0, 0, 0, 4), dtype=torch.uint8))
    flat_single = (len(rm) in (13, 17)) and ((rm[5] & 0x0F) in (2, 3)); off_h = 1 if flat_single else 0
    rank, t_raw, c_ch, flags, tb_den, tb_num = struct.unpack_from("<BBBBHH", rm, 4 + off_h)
    no_anc, t_rank = bool(t_raw & 0x10), t_raw & 0x0F
    s_rank = (rank & 0x0F) - t_rank; raw_int, qshift = bool(flags & 1), (flags >> 1) & 7
    is_chirp, r_idx = bool(flags & 0x10), (flags >> 5) & 7
    c_out = (c_ch >> 1) if is_chirp else c_ch
    cw, ch = struct.unpack_from("<HH", rm, 12 + off_h) if s_rank == 2 else (struct.unpack_from("<I", rm, 12 + off_h)[0], 1)
    ds = (max(cw, ch) - 1).bit_length() if max(cw, ch) > 1 else 0
    hd_l, wd_l = [_step_n(ch, ds - d) for d in range(ds + 1)], [_step_n(cw, ds - d) for d in range(ds + 1)]
    sz_s = [c_ch if d == 0 else ((hd_l[d] * wd_l[d] - ((hd_l[d] + 1) >> 1) * ((wd_l[d] + 1) >> 1)) * c_ch if s_rank == 2 else (wd_l[d] >> 1) * c_ch) for d in range(ds + 1)]
    kids0 = [i for i, e in enumerate(encs) if e.parent == 0]
    arr_list, cur_dur = ([(rm[4], 10, kids0, True)] if flat_single else []), 10
    if not flat_single:
        for ai in kids0:
            am = forest.wire[encs[ai].meta_lo:encs[ai].meta_hi]
            if not am:
                continue
            if len(am) >= 2:
                cur_dur = am[1]
            arr_list.append((am[0], cur_dur, [i for i, e in enumerate(encs) if e.parent == ai], False))
            if key_only:
                break
    anc = torch.zeros((ch, cw, c_out) if s_rank == 2 else (cw, c_out), dtype=torch.int32)
    frames_out, durs, img_t, mot_t, changes = [], [], 0, 0, 0
    for a_ord, (m, dur_a, stg_idxs, is_flat) in enumerate(arr_list):
        if m == 0:
            continue
        dt = (m - 1).bit_length() if m > 1 else 0; nlids = (max(ds, dt) << 1) + 2
        ext_l, slots = [0] * nlids, []
        for wt in range(m):
            dtv, im = _dt_of(m, dt, wt, is_chirp), int(a_ord > 0 or wt > 0); row_sl = []
            for d in range(ds + 1):
                lid = (max(d, dtv) << 1) | im; row_sl.append((lid, ext_l[lid], sz_s[d])); ext_l[lid] += sz_s[d]
            slots.append(row_sl)
        nonempty_lids = [lid for lid in range(nlids) if ext_l[lid] > 0]
        dense_l = [torch.zeros(ext_l[lid], dtype=torch.int32) for lid in range(nlids)]
        for ord_k, si in enumerate(stg_idxs):
            se = encs[si]
            lid = (nonempty_lids[ord_k] if ord_k < len(nonempty_lids) else -1) if is_flat else (forest.wire[se.meta_lo] if se.meta_hi > se.meta_lo else -1)
            if not (0 <= lid < nlids) or ext_l[lid] == 0:
                continue
            if (se.mark & BIT_META) and is_flat and se.val_spec == 1:
                vals_t = torch.tensor(forest.restore_progressive_dense(si, limit=ext_l[lid] * 8), dtype=torch.int32)
                dense_l[lid][:min(ext_l[lid], vals_t.numel())] = vals_t[:ext_l[lid]]; occ = int((vals_t != 0).sum().item())
            else:
                sites, vals = forest.restore_enclosure_sparse(si); occ = len(sites)
                if occ:
                    dense_l[lid][torch.tensor(sites, dtype=torch.int64)] = torch.tensor(vals, dtype=torch.int32)
            if qshift > 0 and (lid > 0 or s_rank == 1):
                dense_l[lid] = dense_l[lid] << qshift
            changes += int(occ > 0); img_t += occ if (lid & 1) == 0 else 0; mot_t += occ if (lid & 1) == 1 else 0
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
        if key_only:
            rec, m = rec[:1], 1
        frames_out.append(rec.clamp(0, 255).to(torch.uint8) if (raw_int and s_rank == 2) else (rec if raw_int else ycocg_inverse_view(rec)))
        durs.extend([dur_a] * m)
        if key_only:
            break
    full = torch.cat(frames_out, dim=0) if frames_out else torch.empty((0, ch, cw, c_out) if s_rank == 2 else (0, cw, c_out), dtype=torch.uint8)
    return FieldView(cw, ch, 0, tuple(durs), (tb_num, tb_den), img_t, mot_t, changes, full)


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


class _StreamWriter:
    def __init__(self, write_magic: bool = True) -> None:
        self._buf, self._depth, self._specs = bytearray(CCA3_MAGIC if write_magic else b""), 0, [0xFF]

    @property
    def size(self) -> int:
        return len(self._buf)

    def bytes(self) -> bytes:
        return bytes(self._buf)

    def begin_enclosure(self, *, extent: int | None = None, has_extent: bool = False, bit_width: int | None = None, is_signed: bool = False, meta: bytes = b"") -> None:
        he = has_extent or (extent is not None)
        if bit_width is not None or is_signed:
            bw = 8 if bit_width is None else int(bit_width)
            spec = ({0: 0, 1: 1, 2: 2, 4: 3, 8: 4, 16: 5, 32: 6, 64: 7}.get(bw, 4)) | (8 if is_signed else 0)
            ns = spec != self._specs[-1]
        else:
            spec, ns = self._specs[-1], False
        self._buf.append((BIT_EXTENT if he else 0) | (BIT_SPEC if ns else 0) | (BIT_META if meta else 0))
        if he:
            self._buf.extend(encode_varint(int(extent or 0)))
        if ns:
            self._buf.append(spec)
        if meta:
            self._buf.extend(encode_varint(len(meta))); self._buf.extend(meta)
        self._depth += 1; self._specs.append(spec)

    def write_bytes(self, payload: bytes) -> None:
        _append_raw_byte_enclosure(self._buf, bytes(payload), b"", leaf=True, inh_spec=self._specs[-1])

    def write_stage(self, vals) -> None:
        append_value_blind_stage(self._buf, vals, leaf=True, inh_s8=(self._specs[-1] == SPEC_S8))

    def write_stages(self, kind_tag: int, stages, *, progressive_bitplanes: bool = False, min_plane: int = 0) -> None:
        for stg in stages:
            if progressive_bitplanes:
                _append_progressive_enclosure(self._buf, int(kind_tag), b"", stg, int(min_plane))
            else:
                self.write_stage(stg)

    def write_close_stream(self) -> None:
        self._buf.append(0)

    def end_enclosure(self) -> None:
        if self._depth > 0:
            self._buf.append(0); self._depth -= 1; self._specs.pop()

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
