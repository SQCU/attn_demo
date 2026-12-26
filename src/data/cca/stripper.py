"""Unsupervised Framing-IR stripper for closure-causal CCA1 byte spans.

Abstract interpreter over five universal framing-grammar primitives:
  - BoxGrammar       (MP4/ISOBMFF + stco/stsz chunks, RIFF/WAV, PNG)
  - MarkerGrammar    (JPEG baseline & progressive escape-marker + scan DAG)
  - StartCodeGrammar (MPEG-1/2 Program & Elementary Streams, I/P/B + slices)
  - SyncFrameGrammar (MP3 ID3 + self-delimiting sync frames)
  - SectionGrammar   (natural language / Markdown heading-paragraph-code DAG)

Emits contiguous disjoint partitions [(lo, hi, parent, tag), ...] with strict
causal DAG ancestry (parent == 0xFFFF or 0 <= parent < idx) without decoding
pixels or audio samples.
"""
from __future__ import annotations

import struct
from typing import NamedTuple

ROOT_PARENT = 0xFFFF
MAX_SPANS = 65535
MP4_CONTAINERS = frozenset((
    b"moov", b"trak", b"mdia", b"minf", b"stbl", b"edts",
    b"udta", b"moof", b"traf", b"dinf", b"meta",
))
_MP4_TOP = frozenset((b"ftyp", b"moov", b"mdat", b"free", b"wide", b"styp"))
_SR_TBL = ((11025, 12000, 8000), (), (22050, 24000, 16000), (44100, 48000, 32000))
_BR_V1 = {
    1: (0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320),
    2: (0, 32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384),
    3: (0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448),
}
_BR_V2 = {
    1: (0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160),
    2: (0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160),
    3: (0, 32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256),
}


def tag4(label: bytes) -> int:
    return int.from_bytes(label[:4].ljust(4, b" "), "little")


class ByteSpan(NamedTuple):
    lo: int
    hi: int
    parent: int
    tag: int


class BoxGrammar(NamedTuple):
    kind: str = "isobmff"
    containers: frozenset[bytes] = MP4_CONTAINERS


class MarkerGrammar(NamedTuple):
    escape: int = 0xFF
    soi: int = 0xD8
    eoi: int = 0xD9
    sos: int = 0xDA


class StartCodeGrammar(NamedTuple):
    prefix: bytes = b"\x00\x00\x01"


class SyncFrameGrammar(NamedTuple):
    allow_id3v2: bool = True
    allow_id3v1: bool = True


class SectionGrammar(NamedTuple):
    max_heading: int = 6


FrameOp = BoxGrammar | MarkerGrammar | StartCodeGrammar | SyncFrameGrammar | SectionGrammar


def _extract_mp4_chunks(data: memoryview, spans: list[ByteSpan],
                        mdat_lo: int, mdat_hi: int) -> list[tuple[int, int, int, int]]:
    """Read ISO BMFF stco/co64 + stsc + stsz framing tables (zero codec decode)
    to partition mdat into per-track media chunks parented to their owning trak box."""
    # Map each span to its nearest enclosing 'trak' ancestor.
    trak_tag, hdlr_tag = tag4(b"trak"), tag4(b"hdlr")
    stco_tag, co64_tag = tag4(b"stco"), tag4(b"co64")
    stsc_tag, stsz_tag = tag4(b"stsc"), tag4(b"stsz")
    trak_of: list[int] = [-1] * len(spans)
    trak_kind: dict[int, int] = {}
    trak_tables: dict[int, dict[int, ByteSpan]] = {}
    for i, sp in enumerate(spans):
        if sp.tag == trak_tag:
            trak_of[i] = i
            trak_tables[i] = {}
        elif sp.parent != ROOT_PARENT:
            t = trak_of[sp.parent]
            trak_of[i] = t
            if t >= 0:
                if sp.tag == hdlr_tag and sp.hi - sp.lo >= 20:
                    htype = bytes(data[sp.lo + 16:sp.lo + 20])
                    trak_kind[t] = tag4(b"VCHK") if htype == b"vide" else (
                        tag4(b"ACHK") if htype == b"soun" else tag4(b"MCHK")
                    )
                elif sp.tag in (stco_tag, co64_tag, stsc_tag, stsz_tag):
                    trak_tables[t][sp.tag] = sp

    raw_chunks: list[tuple[int, int, int, int]] = []
    for t_idx, tbl in trak_tables.items():
        co_sp = tbl.get(stco_tag) or tbl.get(co64_tag)
        sc_sp, sz_sp = tbl.get(stsc_tag), tbl.get(stsz_tag)
        if not (co_sp and sc_sp and sz_sp):
            continue
        is64 = co_sp.tag == co64_tag
        if co_sp.hi - co_sp.lo < 16 or sc_sp.hi - sc_sp.lo < 16 or sz_sp.hi - sz_sp.lo < 20:
            continue
        n_chunks = struct.unpack_from(">I", data, co_sp.lo + 12)[0]
        esize = 8 if is64 else 4
        if co_sp.lo + 16 + n_chunks * esize > co_sp.hi:
            continue
        fmt_co = ">Q" if is64 else ">I"
        offsets = [struct.unpack_from(fmt_co, data, co_sp.lo + 16 + k * esize)[0]
                   for k in range(n_chunks)]
        n_sc = struct.unpack_from(">I", data, sc_sp.lo + 12)[0]
        if sc_sp.lo + 16 + n_sc * 12 > sc_sp.hi or n_sc == 0:
            continue
        sc_entries = [struct.unpack_from(">III", data, sc_sp.lo + 16 + k * 12)
                      for k in range(n_sc)]
        const_sz, n_samples = struct.unpack_from(">II", data, sz_sp.lo + 12)
        if const_sz == 0 and sz_sp.lo + 20 + n_samples * 4 > sz_sp.hi:
            continue
        sizes = [const_sz] * n_samples if const_sz else [
            struct.unpack_from(">I", data, sz_sp.lo + 20 + k * 4)[0] for k in range(n_samples)
        ]
        ctag = trak_kind.get(t_idx, tag4(b"MCHK"))
        s_cursor = 0
        for ci in range(n_chunks):
            c1 = ci + 1
            # Find active stsc run for 1-based chunk index c1.
            spc = sc_entries[-1][1]
            for j in range(n_sc):
                nxt_first = sc_entries[j + 1][0] if j + 1 < n_sc else n_chunks + 1
                if sc_entries[j][0] <= c1 < nxt_first:
                    spc = sc_entries[j][1]; break
            chunk_len = sum(sizes[s_cursor:min(n_samples, s_cursor + spc)])
            s_cursor += spc
            clo = offsets[ci]
            chi = clo + chunk_len
            if chunk_len > 0 and mdat_lo <= clo and chi <= mdat_hi:
                raw_chunks.append((clo, chi, t_idx, ctag))
    raw_chunks.sort(key=lambda r: (r[0], r[1]))
    # Keep strictly non-overlapping chunks inside [mdat_lo, mdat_hi).
    clean: list[tuple[int, int, int, int]] = []
    cur = mdat_lo
    for clo, chi, par, ctag in raw_chunks:
        if clo >= cur and chi > clo:
            clean.append((clo, chi, par, ctag))
            cur = chi
    return clean


def _eval_isobmff(data: memoryview, lo: int, hi: int, parent: int,
                  containers: frozenset[bytes], spans: list[ByteSpan]) -> None:
    pos = lo
    while pos < hi:
        if pos + 8 > hi:
            spans.append(ByteSpan(pos, hi, parent, tag4(b"TAIL"))); return
        size = struct.unpack_from(">I", data, pos)[0]
        fcc, hdr = bytes(data[pos + 4:pos + 8]), 8
        if size == 1:
            if pos + 16 > hi:
                spans.append(ByteSpan(pos, hi, parent, tag4(b"TAIL"))); return
            size, hdr = struct.unpack_from(">Q", data, pos + 8)[0], 16
        elif size == 0:
            size = hi - pos
        if size < hdr or pos + size > hi:
            spans.append(ByteSpan(pos, hi, parent, tag4(b"RAW "))); return
        box_end = pos + size
        if fcc == b"meta" and pos + hdr + 12 <= box_end:
            isz = struct.unpack_from(">I", data, pos + hdr + 4)[0]
            icc = bytes(data[pos + hdr + 8:pos + hdr + 12])
            if 8 <= isz <= box_end - (pos + hdr + 4) and all(32 <= c <= 126 for c in icc):
                hdr += 4
        if fcc in containers and pos + hdr < box_end:
            idx = len(spans)
            spans.append(ByteSpan(pos, pos + hdr, parent, tag4(fcc)))
            _eval_isobmff(data, pos + hdr, box_end, idx, containers, spans)
        elif fcc == b"mdat" and parent == ROOT_PARENT and pos + hdr < box_end:
            chunks = _extract_mp4_chunks(data, spans, pos + hdr, box_end)
            use_mdat_parent = False
            if not chunks and box_end < hi:
                # Non-faststart MP4 (mdat before moov): scan trailing moov purely for framing offsets.
                tail_spans: list[ByteSpan] = []
                _eval_isobmff(data, box_end, hi, ROOT_PARENT, containers, tail_spans)
                chunks = _extract_mp4_chunks(data, tail_spans, pos + hdr, box_end)
                use_mdat_parent = True
            if chunks:
                mdat_idx = len(spans)
                spans.append(ByteSpan(pos, pos + hdr, parent, tag4(b"mdat")))
                cur = pos + hdr
                for clo, chi, t_par, ctag in chunks:
                    if clo > cur:
                        spans.append(ByteSpan(cur, clo, mdat_idx, tag4(b"MGAP")))
                    spans.append(ByteSpan(clo, chi, mdat_idx if use_mdat_parent else t_par, ctag))
                    cur = chi
                if cur < box_end:
                    spans.append(ByteSpan(cur, box_end, mdat_idx, tag4(b"MGAP")))
            else:
                spans.append(ByteSpan(pos, box_end, parent, tag4(fcc)))
        else:
            spans.append(ByteSpan(pos, box_end, parent, tag4(fcc)))
        pos = box_end


def _eval_riff(data: memoryview, lo: int, hi: int, parent: int, spans: list[ByteSpan]) -> None:
    pos = lo
    while pos < hi:
        if pos + 8 > hi:
            spans.append(ByteSpan(pos, hi, parent, tag4(b"TAIL"))); return
        fcc = bytes(data[pos:pos + 4])
        sz = struct.unpack_from("<I", data, pos + 4)[0]
        end = min(hi, pos + 8 + sz + (sz & 1)) if pos + 8 + sz <= hi else hi + 1
        if end <= pos + 8 or end > hi:
            spans.append(ByteSpan(pos, hi, parent, tag4(b"RAW "))); return
        if fcc in (b"RIFF", b"LIST") and pos + 12 < end:
            idx = len(spans)
            spans.append(ByteSpan(pos, pos + 12, parent, tag4(fcc)))
            _eval_riff(data, pos + 12, end, idx, spans)
        else:
            spans.append(ByteSpan(pos, end, parent, tag4(fcc)))
        pos = end


def _eval_png(data: memoryview, spans: list[ByteSpan]) -> None:
    n = len(data)
    if n < 8 or bytes(data[:8]) != b"\x89PNG\r\n\x1a\n":
        if n: spans.append(ByteSpan(0, n, ROOT_PARENT, tag4(b"RAW ")))
        return
    root = len(spans)
    spans.append(ByteSpan(0, 8, ROOT_PARENT, tag4(b"PNG ")))
    pos = 8
    while pos < n:
        if pos + 12 > n:
            spans.append(ByteSpan(pos, n, root, tag4(b"TAIL"))); return
        clen = struct.unpack_from(">I", data, pos)[0]
        end = pos + 12 + clen
        if end > n:
            spans.append(ByteSpan(pos, n, root, tag4(b"TAIL"))); return
        spans.append(ByteSpan(pos, end, root, tag4(bytes(data[pos + 4:pos + 8]))))
        pos = end


def _jpeg_tag(m: int) -> int:
    match m:
        case 0xD8: return tag4(b"SOI ")
        case 0xD9: return tag4(b"EOI ")
        case 0xDA: return tag4(b"SOS ")
        case 0xDB: return tag4(b"DQT ")
        case 0xC4: return tag4(b"DHT ")
        case 0xDD: return tag4(b"DRI ")
        case 0xFE: return tag4(b"COM ")
        case c if 0xC0 <= c <= 0xCF: return tag4(f"SOF{c & 0xF:X}".encode())
        case c if 0xE0 <= c <= 0xEF: return tag4(f"APP{c & 0xF:X}".encode())
        case c if 0xD0 <= c <= 0xD7: return tag4(f"RST{c & 0x7}".encode())
        case _: return tag4(f"M_{m:02X}".encode())


def _eval_marker_grammar(raw: bytes, data: memoryview, op: MarkerGrammar,
                         spans: list[ByteSpan]) -> None:
    n = len(data)
    if n < 2 or data[0] != op.escape or data[1] != op.soi:
        if n: spans.append(ByteSpan(0, n, ROOT_PARENT, tag4(b"RAW ")))
        return
    esc = bytes((op.escape,))
    root = len(spans)
    spans.append(ByteSpan(0, 2, ROOT_PARENT, tag4(b"SOI ")))
    pos = 2
    while pos < n:
        if data[pos] != op.escape:
            nxt = raw.find(esc, pos)
            end = n if nxt < 0 else nxt
            spans.append(ByteSpan(pos, end, root, tag4(b"JDAT")))
            pos = end; continue
        q = pos + 1
        while q < n and data[q] == op.escape: q += 1
        if q >= n:
            spans.append(ByteSpan(pos, n, root, tag4(b"PAD "))); return
        m = data[q]
        if m == op.eoi:
            spans.append(ByteSpan(pos, q + 1, root, tag4(b"EOI ")))
            if q + 1 < n: spans.append(ByteSpan(q + 1, n, ROOT_PARENT, tag4(b"TAIL")))
            return
        if m in (0x00, 0x01, op.soi) or 0xD0 <= m <= 0xD7:
            spans.append(ByteSpan(pos, q + 1, root, _jpeg_tag(m)))
            pos = q + 1; continue
        if q + 3 > n:
            spans.append(ByteSpan(pos, n, root, tag4(b"TRNC"))); return
        seg_len = (data[q + 1] << 8) | data[q + 2]
        seg_end = q + 1 + seg_len
        if seg_len < 2 or seg_end > n:
            spans.append(ByteSpan(pos, n, root, tag4(b"TRNC"))); return
        seg_idx = len(spans)
        spans.append(ByteSpan(pos, seg_end, root, _jpeg_tag(m)))
        pos = seg_end
        if m == op.sos:
            scan_lo = p = pos
            while True:
                ff = raw.find(esc, p)
                r = ff + 1 if ff >= 0 else n
                while r < n and data[r] == op.escape: r += 1
                if ff < 0 or r >= n:
                    if n > scan_lo: spans.append(ByteSpan(scan_lo, n, seg_idx, tag4(b"ECS ")))
                    pos = n; break
                nm = data[r]
                if nm == 0x00:
                    p = r + 1; continue
                if 0xD0 <= nm <= 0xD7:
                    if ff > scan_lo: spans.append(ByteSpan(scan_lo, ff, seg_idx, tag4(b"ECS ")))
                    spans.append(ByteSpan(ff, r + 1, seg_idx, _jpeg_tag(nm)))
                    scan_lo = p = r + 1; continue
                if ff > scan_lo: spans.append(ByteSpan(scan_lo, ff, seg_idx, tag4(b"ECS ")))
                pos = ff; break


def _strip_mpeg_es(raw: bytes, data: memoryview, lo: int, hi: int, base_parent: int,
                   es_stack: list[int], prefix: bytes, spans: list[ByteSpan]) -> None:
    pts: list[tuple[int, int]] = []
    p = lo
    while p + 4 <= hi:
        f = raw.find(prefix, p, hi)
        if f < 0 or f + 4 > hi: break
        c = data[f + 3]
        if c in (0x00, 0xB2, 0xB3, 0xB5, 0xB7, 0xB8) or 0x01 <= c <= 0xAF:
            pts.append((f, c))
        p = f + 3
    if not pts:
        spans.append(ByteSpan(lo, hi, base_parent, tag4(b"ESCT"))); return
    if pts[0][0] > lo:
        spans.append(ByteSpan(lo, pts[0][0], base_parent, tag4(b"ESCT")))
    for k, (st, code) in enumerate(pts):
        end = pts[k + 1][0] if k + 1 < len(pts) else hi
        if end <= st: continue
        match code:
            case 0xB3:
                idx = len(spans); spans.append(ByteSpan(st, end, base_parent, tag4(b"SEQH")))
                es_stack[:] = [idx, -1, -1]
            case 0xB7:
                spans.append(ByteSpan(st, end, base_parent, tag4(b"SEQE")))
                es_stack[:] = [-1, -1, -1]
            case 0xB8:
                par = es_stack[0] if es_stack[0] >= 0 else base_parent
                idx = len(spans); spans.append(ByteSpan(st, end, par, tag4(b"GOPH")))
                es_stack[1], es_stack[2] = idx, -1
            case 0x00:
                par = es_stack[1] if es_stack[1] >= 0 else (es_stack[0] if es_stack[0] >= 0 else base_parent)
                ptype = ((data[st + 5] >> 3) & 7) if st + 6 <= end else 0
                ptag = tag4(b"PICI") if ptype == 1 else (
                    tag4(b"PICP") if ptype == 2 else (tag4(b"PICB") if ptype == 3 else tag4(b"PICH"))
                )
                idx = len(spans); spans.append(ByteSpan(st, end, par, ptag))
                es_stack[2] = idx
            case c if 0x01 <= c <= 0xAF:
                par = es_stack[2] if es_stack[2] >= 0 else base_parent
                spans.append(ByteSpan(st, end, par, tag4(b"SLIC")))
            case _:
                par = next((x for x in reversed(es_stack) if x >= 0), base_parent)
                spans.append(ByteSpan(st, end, par, tag4(b"ESEX")))


def _eval_startcode_grammar(raw: bytes, data: memoryview, op: StartCodeGrammar,
                            spans: list[ByteSpan]) -> None:
    n = len(data)
    if n < 4 or not raw.startswith(op.prefix):
        if n: spans.append(ByteSpan(0, n, ROOT_PARENT, tag4(b"RAW ")))
        return
    es_stack = [-1, -1, -1]
    if data[3] != 0xBA:
        _strip_mpeg_es(raw, data, 0, n, ROOT_PARENT, es_stack, op.prefix, spans); return
    pack_idx, pos = ROOT_PARENT, 0
    while pos < n:
        if pos + 4 <= n and raw[pos:pos + 3] == op.prefix:
            code = data[pos + 3]
            match code:
                case 0xBA:
                    if pos + 14 <= n and (data[pos + 4] & 0xC0) == 0x40:
                        hlen = 14 + (data[pos + 13] & 0x07)
                    elif pos + 12 <= n and (data[pos + 4] & 0xF0) == 0x20:
                        hlen = 12
                    else:
                        hlen = 4
                    end = min(n, pos + hlen)
                    pack_idx = len(spans)
                    spans.append(ByteSpan(pos, end, ROOT_PARENT, tag4(b"PACK")))
                    pos = end; continue
                case 0xB9:
                    spans.append(ByteSpan(pos, pos + 4, ROOT_PARENT, tag4(b"MEND")))
                    pos += 4; continue
                case 0xBB if pos + 6 <= n:
                    end = pos + 6 + ((data[pos + 4] << 8) | data[pos + 5])
                    if end <= n:
                        spans.append(ByteSpan(pos, end, pack_idx, tag4(b"SYSH")))
                        pos = end; continue
                case c if ((0xC0 <= c <= 0xEF) or c in (0xBD, 0xBE, 0xBF)) and pos + 6 <= n:
                    plen = (data[pos + 4] << 8) | data[pos + 5]
                    pkt_end = pos + 6 + plen if (plen > 0 and pos + 6 + plen <= n) else n
                    if c in (0xBE, 0xBF):
                        hdr_end = pos + 6
                    elif pos + 9 <= pkt_end and (data[pos + 6] & 0xC0) == 0x80:
                        hdr_end = min(pkt_end, pos + 9 + data[pos + 8])
                    else:
                        p = pos + 6
                        while p < min(pkt_end, pos + 22) and data[p] == 0xFF: p += 1
                        if p < pkt_end and (data[p] & 0xC0) == 0x40: p += 2
                        if p < pkt_end:
                            lead = data[p] & 0xF0
                            p += 5 if lead == 0x20 else (10 if lead == 0x30 else (1 if data[p] == 0x0F else 0))
                        hdr_end = min(pkt_end, p)
                    tag = tag4(b"VPES") if 0xE0 <= c <= 0xEF else (tag4(b"APES") if 0xC0 <= c <= 0xDF else tag4(b"PPES"))
                    pes_idx = len(spans)
                    spans.append(ByteSpan(pos, hdr_end, pack_idx, tag))
                    if hdr_end < pkt_end:
                        if 0xE0 <= c <= 0xEF:
                            _strip_mpeg_es(raw, data, hdr_end, pkt_end, pes_idx, es_stack, op.prefix, spans)
                        else:
                            spans.append(ByteSpan(hdr_end, pkt_end, pes_idx, tag4(b"PESD")))
                    pos = pkt_end; continue
        nxt = raw.find(op.prefix, pos + 1)
        end = n if nxt < 0 else nxt
        spans.append(ByteSpan(pos, end, pack_idx, tag4(b"MGAP")))
        pos = end


def _mp3_frame_len(data: memoryview, pos: int) -> int:
    n = len(data)
    if pos + 4 > n or data[pos] != 0xFF or (data[pos + 1] & 0xE0) != 0xE0:
        return 0
    b1, b2 = data[pos + 1], data[pos + 2]
    ver, layer, br_i, sr_i, pad = (b1 >> 3) & 3, (b1 >> 1) & 3, (b2 >> 4) & 0xF, (b2 >> 2) & 3, (b2 >> 1) & 1
    if ver == 1 or layer == 0 or br_i in (0, 15) or sr_i == 3:
        return 0
    sr, br = _SR_TBL[ver][sr_i], (_BR_V1 if ver == 3 else _BR_V2)[layer][br_i]
    if layer == 3: flen = ((12000 * br) // sr + pad) * 4
    elif layer == 1 and ver != 3: flen = (72000 * br) // sr + pad
    else: flen = (144000 * br) // sr + pad
    return flen if 4 <= flen <= n - pos else 0


def _eval_syncframe_grammar(raw: bytes, data: memoryview, op: SyncFrameGrammar,
                            spans: list[ByteSpan]) -> None:
    n, pos, root = len(data), 0, ROOT_PARENT
    if op.allow_id3v2 and n >= 10 and raw[:3] == b"ID3" and all(b < 0x80 for b in data[6:10]):
        id3_end = 10 + ((data[6] << 21) | (data[7] << 14) | (data[8] << 7) | data[9]) + (10 if (data[5] & 0x10) else 0)
        if id3_end <= n:
            root = len(spans); spans.append(ByteSpan(0, id3_end, ROOT_PARENT, tag4(b"ID32"))); pos = id3_end
    while pos < n:
        if op.allow_id3v1 and n - pos == 128 and raw[pos:pos + 3] == b"TAG":
            spans.append(ByteSpan(pos, n, root, tag4(b"ID31"))); return
        flen = _mp3_frame_len(data, pos)
        if flen > 0:
            peek = raw[pos + 4:min(pos + 64, pos + flen)]
            is_xing = (b"Xing" in peek) or (b"Info" in peek)
            hdr_idx = len(spans)
            spans.append(ByteSpan(pos, pos + 4, root, tag4(b"XING" if is_xing else b"MP3H")))
            if flen > 4:
                spans.append(ByteSpan(pos + 4, pos + flen, hdr_idx, tag4(b"XDAT" if is_xing else b"MP3D")))
            if is_xing: root = hdr_idx
            pos += flen; continue
        p = pos + 1
        while p < n:
            if op.allow_id3v1 and n - p == 128 and raw[p:p + 3] == b"TAG": break
            nxt = raw.find(b"\xff", p)
            if nxt < 0: p = n; break
            if _mp3_frame_len(data, nxt) > 0: p = nxt; break
            p = nxt + 1
        spans.append(ByteSpan(pos, p, root, tag4(b"SYNC"))); pos = p


def _coarsen_spans(spans: list[ByteSpan], max_spans: int = MAX_SPANS) -> list[ByteSpan]:
    while len(spans) > max_spans:
        has_child = {s.parent for s in spans if s.parent != ROOT_PARENT}
        for mode in (0, 1, 2):
            merged: list[ByteSpan] = []
            remap, i, n = [0] * len(spans), 0, len(spans)
            while i < n:
                cur = spans[i]
                np = ROOT_PARENT if cur.parent == ROOT_PARENT else remap[cur.parent]
                can_merge = i + 1 < n and (
                    mode == 2 or (
                        (i + 1) not in has_child and (
                            (mode == 0 and i not in has_child and cur.parent == spans[i + 1].parent)
                            or (mode == 1 and spans[i + 1].parent == i)
                        )
                    )
                )
                if can_merge:
                    remap[i] = remap[i + 1] = len(merged)
                    merged.append(ByteSpan(cur.lo, spans[i + 1].hi, np, cur.tag))
                    i += 2
                else:
                    remap[i] = len(merged)
                    merged.append(ByteSpan(cur.lo, cur.hi, np, cur.tag))
                    i += 1
            if len(merged) < n:
                spans = merged; break
    return spans


def verify_partition(raw: bytes | memoryview, spans: list[ByteSpan] | tuple[ByteSpan, ...]) -> int:
    """Verify exact contiguous disjoint partition + causal DAG, returning max DAG depth."""
    n = len(raw)
    if n == 0:
        if spans: raise ValueError("empty input must yield empty spans")
        return 0
    if not (1 <= len(spans) <= MAX_SPANS):
        raise ValueError(f"span count {len(spans)} out of [1, {MAX_SPANS}]")
    cursor, depths, max_d = 0, [], 0
    for idx, (lo, hi, parent, _) in enumerate(spans):
        if lo != cursor or hi <= lo or hi > n:
            raise ValueError(f"span {idx} ({lo}, {hi}) breaks contiguous partition at {cursor}")
        if parent == ROOT_PARENT: d = 0
        elif 0 <= parent < idx: d = depths[parent] + 1
        else: raise ValueError(f"span {idx} has non-causal parent {parent}")
        depths.append(d)
        if d > max_d: max_d = d
        cursor = hi
    if cursor != n:
        raise ValueError(f"partition ended at {cursor}, expected {n}")
    return max_d


def _eval_section_grammar(raw: bytes, op: SectionGrammar, spans: list[ByteSpan]) -> None:
    """Unsupervised natural-language / Markdown closure DAG: headings (H1..H6)
    enclose nested headings, paragraphs (PARA), and fenced code blocks (CODE)."""
    n = len(raw)
    if n == 0:
        return
    # Split into exact byte-preserving lines [(lo, hi), ...].
    lines: list[tuple[int, int]] = []
    pos = 0
    while pos < n:
        nl = raw.find(b"\n", pos)
        end = n if nl < 0 else nl + 1
        lines.append((pos, end))
        pos = end

    # Stack of (heading_level, span_idx) for causal enclosure nesting.
    h_stack: list[tuple[int, int]] = []
    in_code = False
    blk_lo, blk_tag = -1, 0

    def flush(end_pos: int) -> None:
        nonlocal blk_lo
        if blk_lo >= 0 and end_pos > blk_lo:
            par = h_stack[-1][1] if h_stack else ROOT_PARENT
            spans.append(ByteSpan(blk_lo, end_pos, par, blk_tag))
        blk_lo = -1

    for lo, hi in lines:
        line = raw[lo:hi]
        stripped = line.lstrip(b" \t")
        if stripped.startswith(b"```") or stripped.startswith(b"~~~"):
            if not in_code:
                flush(lo)
                in_code, blk_lo, blk_tag = True, lo, tag4(b"CODE")
            else:
                in_code = False
                flush(hi)
            continue
        if in_code:
            continue
        # ATX heading: 1..max_heading '#' followed by space/tab/EOL.
        if line.startswith(b"#"):
            lvl = 0
            while lvl < len(line) and line[lvl] == 0x23:
                lvl += 1
            if 1 <= lvl <= op.max_heading and (lvl == len(line) or line[lvl] in (0x20, 0x09, 0x0A, 0x0D)):
                flush(lo)
                while h_stack and h_stack[-1][0] >= lvl:
                    h_stack.pop()
                par = h_stack[-1][1] if h_stack else ROOT_PARENT
                idx = len(spans)
                spans.append(ByteSpan(lo, hi, par, tag4(f"H{lvl}  ".encode())))
                h_stack.append((lvl, idx))
                continue
        if stripped in (b"", b"\n", b"\r\n"):
            if blk_lo >= 0:
                flush(hi)
            else:
                blk_lo, blk_tag = lo, tag4(b"PARA")
                flush(hi)
            continue
        if blk_lo < 0:
            blk_lo, blk_tag = lo, tag4(b"PARA")
    flush(n)


def run_framing_ir(raw: bytes | memoryview, op: FrameOp) -> list[ByteSpan]:
    raw_b = bytes(raw)
    data = memoryview(raw_b).cast("B")
    spans: list[ByteSpan] = []
    if not len(data): return spans
    match op:
        case BoxGrammar(kind="isobmff", containers=c): _eval_isobmff(data, 0, len(data), ROOT_PARENT, c, spans)
        case BoxGrammar(kind="riff"): _eval_riff(data, 0, len(data), ROOT_PARENT, spans)
        case BoxGrammar(kind="png"): _eval_png(data, spans)
        case BoxGrammar(kind=k): raise ValueError(f"unknown BoxGrammar kind: {k}")
        case MarkerGrammar(): _eval_marker_grammar(raw_b, data, op, spans)
        case StartCodeGrammar(): _eval_startcode_grammar(raw_b, data, op, spans)
        case SyncFrameGrammar(): _eval_syncframe_grammar(raw_b, data, op, spans)
        case SectionGrammar(): _eval_section_grammar(raw_b, op, spans)
        case _: raise TypeError(f"unsupported FrameOp: {type(op).__name__}")
    spans = _coarsen_spans(spans, MAX_SPANS)
    verify_partition(raw_b, spans)
    return spans


def strip_auto(raw: bytes | memoryview) -> tuple[str, list[ByteSpan]]:
    """Auto-detect container/codec framing grammar and return (format_name, ByteSpan list)."""
    raw_b, n = bytes(raw), len(raw)
    if n >= 2 and raw_b[0] == 0xFF and raw_b[1] == 0xD8:
        return "jpeg", run_framing_ir(raw_b, MarkerGrammar())
    if n >= 12 and raw_b[4:8] in _MP4_TOP:
        return "mp4", run_framing_ir(raw_b, BoxGrammar("isobmff"))
    if n >= 8 and raw_b[:8] == b"\x89PNG\r\n\x1a\n":
        return "png", run_framing_ir(raw_b, BoxGrammar("png"))
    if n >= 12 and raw_b[:4] == b"RIFF":
        return "riff", run_framing_ir(raw_b, BoxGrammar("riff"))
    if n >= 4 and raw_b[:3] == b"\x00\x00\x01" and raw_b[3] in (0xBA, 0xB3, 0xB8, 0x00):
        return "mpeg", run_framing_ir(raw_b, StartCodeGrammar())
    mv = memoryview(raw_b).cast("B")
    fl0 = _mp3_frame_len(mv, 0)
    if (n >= 3 and raw_b[:3] == b"ID3") or (
        fl0 > 0 and (fl0 == n or _mp3_frame_len(mv, fl0) > 0 or (n - fl0 == 128 and raw_b[fl0:fl0 + 3] == b"TAG"))
    ):
        return "mp3", run_framing_ir(raw_b, SyncFrameGrammar())
    if n > 0 and b"\x00" not in raw_b[:min(n, 4096)]:
        try:
            raw_b[:min(n, 4096)].decode("utf-8")
            return "text", run_framing_ir(raw_b, SectionGrammar())
        except UnicodeDecodeError:
            pass
    return "raw", ([ByteSpan(0, n, ROOT_PARENT, tag4(b"RAW "))] if n else [])
