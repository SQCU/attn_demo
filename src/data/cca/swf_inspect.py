"""Pure-Python SWF glyph-table, DefineEditText, AVM1/AVM2 dialogue & button-affordance extractor."""
from __future__ import annotations

import re
import struct
from typing import NamedTuple
import zlib

_HTML_TAG_STRIP_RE = re.compile(r"<[^>]+>")
_TECH_IDENT_RE = re.compile(r"^(?:[A-Za-z0-9_$]+\.){1,}[A-Za-z0-9_$]+$|^[A-Za-z0-9_$/:\\.-]+$")


class SWFTextAndAffordances(NamedTuple):
    stage_wh: tuple[int, int]
    fps: float
    num_frames: int
    stop_frames: tuple[int, ...]
    static_texts: tuple[str, ...]
    edit_texts: tuple[str, ...]
    avm_dialogue: tuple[str, ...]
    button_targets: tuple[tuple[int, int, int, int], ...]


def _swf_read_bits(buf: bytes, bit_pos: int, n_bits: int, signed: bool = False) -> tuple[int, int]:
    if n_bits <= 0:
        return 0, bit_pos
    val = 0
    for _ in range(n_bits):
        b_idx = bit_pos >> 3
        bit = (buf[b_idx] >> (7 - (bit_pos & 7))) & 1 if b_idx < len(buf) else 0
        val = (val << 1) | bit; bit_pos += 1
    if signed and (val & (1 << (n_bits - 1))):
        val -= 1 << n_bits
    return val, bit_pos


def _swf_read_rect(buf: bytes, off: int) -> tuple[tuple[float, float, float, float], int]:
    if off >= len(buf):
        return (0.0, 0.0, 0.0, 0.0), off
    nb, bp = _swf_read_bits(buf, off * 8, 5)
    x0, bp = _swf_read_bits(buf, bp, nb, True); x1, bp = _swf_read_bits(buf, bp, nb, True)
    y0, bp = _swf_read_bits(buf, bp, nb, True); y1, bp = _swf_read_bits(buf, bp, nb, True)
    return (x0 / 20.0, y0 / 20.0, x1 / 20.0, y1 / 20.0), (bp + 7) >> 3


def _swf_read_matrix(buf: bytes, off: int) -> tuple[tuple[float, float], int]:
    if off >= len(buf):
        return (0.0, 0.0), off
    bp = off * 8
    hs, bp = _swf_read_bits(buf, bp, 1)
    if hs:
        nb, bp = _swf_read_bits(buf, bp, 5); bp += 2 * nb
    hr, bp = _swf_read_bits(buf, bp, 1)
    if hr:
        nb, bp = _swf_read_bits(buf, bp, 5); bp += 2 * nb
    nt, bp = _swf_read_bits(buf, bp, 5)
    tx, bp = _swf_read_bits(buf, bp, nt, True); ty, bp = _swf_read_bits(buf, bp, nt, True)
    return (tx / 20.0, ty / 20.0), (bp + 7) >> 3


def _swf_read_u30(buf: bytes, pos: int) -> tuple[int, int]:
    val = sh = 0
    for _ in range(5):
        if pos >= len(buf):
            break
        b = buf[pos]; pos += 1; val |= (b & 0x7F) << sh
        if not (b & 0x80):
            break
        sh += 7
    return val, pos


def _clean_swf_string(s: str, *, from_avm: bool = False) -> str:
    if "<" in s and ">" in s:
        s = _HTML_TAG_STRIP_RE.sub("", s.replace("<br>", "\n").replace("<BR>", "\n").replace("</P>", "\n").replace("</p>", "\n"))
    for ent, lit in (("&quot;", '"'), ("&apos;", "'"), ("&lt;", "<"), ("&gt;", ">"), ("&amp;", "&")):
        s = s.replace(ent, lit)
    s = s.replace("\r\n", "\n").replace("\r", "\n").strip()
    if len(s) < (6 if from_avm else 2) or not any(c.isalpha() for c in s):
        return ""
    if from_avm:
        if _TECH_IDENT_RE.match(s) or s.startswith(("http://", "https://", "file://", "Adobe ", "Shockwave")):
            return ""
        if " " not in s and "@" not in s and ":" not in s:
            return ""
    return s


def extract_swf_text_and_buttons(swf_bytes: bytes) -> SWFTextAndAffordances | None:
    """Decode SWF DefineFont+DefineText glyph runs, DefineEditText, AVM1/AVM2 dialogue, and button targets."""
    if len(swf_bytes) < 12 or swf_bytes[:3] not in (b"FWS", b"CWS", b"ZWS"):
        return None
    sig = swf_bytes[:3]
    try:
        if sig == b"FWS":
            body = swf_bytes[8:]
        elif sig == b"CWS":
            body = zlib.decompress(swf_bytes[8:])
        else:
            import lzma
            body = lzma.LZMADecompressor().decompress(swf_bytes[12:])
    except Exception:
        return None
    (rx0, ry0, rx1, ry1), r_end = _swf_read_rect(body, 0)
    if len(body) < r_end + 4:
        return None
    fps_q8, fcnt = struct.unpack_from("<HH", body, r_end)
    sw, sh = max(1, round(rx1 - rx0)), max(1, round(ry1 - ry0))
    font_codes: dict[int, tuple[int, ...]] = {}
    shape_bounds: dict[int, tuple[float, float, float, float]] = {}
    btn_bounds: dict[int, tuple[float, float, float, float]] = {}
    static_txts: list[str] = []; edit_txts: list[str] = []; avm_txts: list[str] = []
    seen_txt: set[str] = set()
    stop_frames: list[int] = []
    btn_targets: list[tuple[int, int, int, int]] = []
    seen_btns: set[tuple[int, int, int]] = set()

    def add_txt(dst: list[str], raw_s: str, *, from_avm: bool = False) -> None:
        cs = _clean_swf_string(raw_s, from_avm=from_avm)
        if cs and cs not in seen_txt:
            seen_txt.add(cs); dst.append(cs)

    def walk_tags(buf: bytes, is_root: bool) -> None:
        p, bn, frame = 0, len(buf), 0
        placed: dict[int, tuple[int, float, float]] = {}
        while p + 2 <= bn:
            th = struct.unpack_from("<H", buf, p)[0]; p += 2
            tt, tl = th >> 6, th & 0x3F
            if tl == 0x3F:
                if p + 4 > bn:
                    break
                tl = struct.unpack_from("<I", buf, p)[0]; p += 4
            if p + tl > bn or tt == 0:
                break
            pay = buf[p:p + tl]; p += tl
            if tt == 1 and is_root:
                frame += 1
            elif tt == 39 and len(pay) >= 4:
                walk_tags(pay[4:], False)
            elif tt in (2, 22, 32, 83) and len(pay) >= 4:
                cid = struct.unpack_from("<H", pay, 0)[0]
                shape_bounds[cid], _ = _swf_read_rect(pay, 2)
            elif tt in (7, 34) and len(pay) >= 5:
                bid = struct.unpack_from("<H", pay, 0)[0]
                q = 5 if tt == 34 else 2
                bx0, by0, bx1, by1 = 1e9, 1e9, -1e9, -1e9
                while q < len(pay):
                    st = pay[q]; q += 1
                    if st == 0 or q + 4 > len(pay):
                        break
                    cid = struct.unpack_from("<H", pay, q)[0]; q += 4
                    (mtx, mty), q = _swf_read_matrix(pay, q)
                    if tt == 34 and q < len(pay):
                        nb_c, bp_c = _swf_read_bits(pay, q * 8, 2)
                        hm, ha = (nb_c >> 1) & 1, nb_c & 1
                        nb2, bp_c = _swf_read_bits(pay, bp_c, 4)
                        bp_c += (hm + ha) * 4 * nb2; q = (bp_c + 7) >> 3
                    if st & 0x08:
                        q += 1
                    if st & 0x10 and q < len(pay):
                        q += 1
                    sb = shape_bounds.get(cid, (-16.0, -16.0, 16.0, 16.0))
                    bx0, by0 = min(bx0, sb[0] + mtx), min(by0, sb[1] + mty)
                    bx1, by1 = max(bx1, sb[2] + mtx), max(by1, sb[3] + mty)
                btn_bounds[bid] = (bx0, by0, bx1, by1) if bx0 <= bx1 else (-20.0, -12.0, 20.0, 12.0)
            elif tt in (26, 70) and is_root and len(pay) >= 3:
                flg = pay[0]; q = 2 if tt == 70 else 1
                if q + 2 > len(pay):
                    continue
                depth = struct.unpack_from("<H", pay, q)[0]; q += 2
                if tt == 70 and ((pay[1] & 0x08) or (pay[1] & 0x10)):
                    z = pay.find(b"\x00", q)
                    if z < 0:
                        continue
                    q = z + 1
                cid, tx, ty = placed.get(depth, (0, 0.0, 0.0))
                if flg & 0x02:
                    if q + 2 > len(pay):
                        continue
                    cid = struct.unpack_from("<H", pay, q)[0]; q += 2
                if flg & 0x04:
                    (tx, ty), q = _swf_read_matrix(pay, q)
                placed[depth] = (cid, tx, ty)
                if cid in btn_bounds:
                    bb = btn_bounds[cid]
                    cx = max(2, min(sw - 3, round(tx + 0.5 * (bb[0] + bb[2]))))
                    cy = max(2, min(sh - 3, round(ty + 0.5 * (bb[1] + bb[3]))))
                    key = (cid, cx >> 3, cy >> 3)
                    if key not in seen_btns:
                        seen_btns.add(key); btn_targets.append((frame, cid, cx, cy))
            elif tt == 28 and is_root and len(pay) >= 2:
                placed.pop(struct.unpack_from("<H", pay, 2 if len(pay) >= 4 else 0)[0], None)
            elif tt in (13, 62) and len(pay) >= 4:
                fid, nlen = pay[0] | (pay[1] << 8), pay[2]
                q = 3 + nlen
                if q < len(pay):
                    fl = pay[q]; q += 1 + (1 if tt == 62 else 0)
                    font_codes[fid] = struct.unpack_from(f"<{(len(pay) - q) // 2}H", pay, q) if (fl & 0x01) else tuple(pay[q:])
            elif tt in (48, 75) and len(pay) >= 7:
                fid, fl, _, nlen = pay[0] | (pay[1] << 8), pay[2], pay[3], pay[4]
                q = 5 + nlen
                if q + 2 <= len(pay):
                    ng = struct.unpack_from("<H", pay, q)[0]; q += 2
                    if ng > 0:
                        wide_off = (fl & 0x08) != 0
                        ct_pos = q + ng * (4 if wide_off else 2)
                        if ct_pos + (4 if wide_off else 2) <= len(pay):
                            cp = q + struct.unpack_from("<I" if wide_off else "<H", pay, ct_pos)[0]
                            if (fl & 0x04) or tt == 75:
                                if cp + ng * 2 <= len(pay):
                                    font_codes[fid] = struct.unpack_from(f"<{ng}H", pay, cp)
                            elif cp + ng <= len(pay):
                                font_codes[fid] = tuple(pay[cp:cp + ng])
            elif tt in (11, 33) and len(pay) >= 8:
                _, q = _swf_read_rect(pay, 2); _, q = _swf_read_matrix(pay, q)
                if q + 2 > len(pay):
                    continue
                gbits, abits = pay[q], pay[q + 1]; q += 2
                cur_fid, chars = -1, []
                while q < len(pay):
                    tf = pay[q]; q += 1
                    if tf == 0:
                        break
                    if tf & 0x08:
                        if q + 2 > len(pay):
                            break
                        cur_fid = struct.unpack_from("<H", pay, q)[0]; q += 2
                    if tf & 0x04:
                        q += 4 if tt == 33 else 3
                    if tf & 0x01:
                        q += 2
                    if tf & 0x02:
                        if chars:
                            chars.append("\n")
                        q += 2
                    if tf & 0x08:
                        q += 2
                    if q >= len(pay):
                        break
                    gcnt = pay[q]; q += 1; bp = q * 8; ctab = font_codes.get(cur_fid, ())
                    for _ in range(gcnt):
                        gi, bp = _swf_read_bits(pay, bp, gbits, False)
                        _, bp = _swf_read_bits(pay, bp, abits, True)
                        if 0 <= gi < len(ctab) and ctab[gi] >= 32:
                            chars.append(chr(ctab[gi]))
                    q = (bp + 7) >> 3
                if chars:
                    add_txt(static_txts, "".join(chars))
            elif tt == 37 and len(pay) > 8:
                _, q = _swf_read_rect(pay, 2)
                if q + 2 <= len(pay):
                    f0, f1 = pay[q], pay[q + 1]; q += 2
                    if f0 & 0x01:
                        q += 2
                    if f1 & 0x80:
                        z = pay.find(b"\x00", q); q = (z + 1) if z >= 0 else len(pay)
                    if f0 & 0x01:
                        q += 2
                    if f0 & 0x04:
                        q += 4
                    if f0 & 0x02:
                        q += 2
                    if f1 & 0x20:
                        q += 9
                    z = pay.find(b"\x00", q)
                    if z >= 0 and (f0 & 0x80):
                        z2 = pay.find(b"\x00", z + 1)
                        if z2 > z + 1:
                            add_txt(edit_txts, pay[z + 1:z2].decode("utf-8", errors="replace"))
            elif tt in (12, 59):
                q = 2 if tt == 59 else 0
                while q < len(pay):
                    op = pay[q]; q += 1
                    if op == 0:
                        break
                    if op == 0x07 and is_root and (not stop_frames or stop_frames[-1] != frame):
                        stop_frames.append(frame)
                    if op >= 0x80:
                        if q + 2 > len(pay):
                            break
                        al = struct.unpack_from("<H", pay, q)[0]; q += 2
                        ap = pay[q:q + al]; q += al
                        if op == 0x88 and len(ap) >= 2:
                            cnt = struct.unpack_from("<H", ap, 0)[0]; aq = 2
                            for _ in range(cnt):
                                z = ap.find(b"\x00", aq)
                                if z < 0:
                                    break
                                add_txt(avm_txts, ap[aq:z].decode("utf-8", errors="replace"), from_avm=True); aq = z + 1
                        elif op == 0x96:
                            aq = 0
                            while aq < len(ap):
                                pt = ap[aq]; aq += 1
                                if pt == 0:
                                    z = ap.find(b"\x00", aq)
                                    if z < 0:
                                        break
                                    add_txt(avm_txts, ap[aq:z].decode("utf-8", errors="replace"), from_avm=True); aq = z + 1
                                elif pt in (1, 7):
                                    aq += 4
                                elif pt in (4, 5, 8):
                                    aq += 1
                                elif pt == 6:
                                    aq += 8
                                elif pt == 9:
                                    aq += 2
                                else:
                                    break
            elif tt in (72, 82):
                q = (pay.find(b"\x00", 4) + 1) if tt == 82 else 0
                if 0 < q + 4 <= len(pay) or (tt == 72 and len(pay) >= 4):
                    q += 4
                    ni, q = _swf_read_u30(pay, q)
                    for _ in range(max(0, ni - 1)):
                        _, q = _swf_read_u30(pay, q)
                    nu, q = _swf_read_u30(pay, q)
                    for _ in range(max(0, nu - 1)):
                        _, q = _swf_read_u30(pay, q)
                    nd, q = _swf_read_u30(pay, q); q += max(0, nd - 1) * 8
                    ns, q = _swf_read_u30(pay, q)
                    for _ in range(max(0, ns - 1)):
                        sl_n, q = _swf_read_u30(pay, q)
                        if q + sl_n > len(pay):
                            break
                        add_txt(avm_txts, pay[q:q + sl_n].decode("utf-8", errors="replace"), from_avm=True); q += sl_n

    walk_tags(body[r_end + 4:], True)
    return SWFTextAndAffordances(
        stage_wh=(sw, sh), fps=max(1.0, fps_q8 / 256.0), num_frames=fcnt,
        stop_frames=tuple(stop_frames), static_texts=tuple(static_txts),
        edit_texts=tuple(edit_txts), avm_dialogue=tuple(avm_txts),
        button_targets=tuple(btn_targets),
    )
