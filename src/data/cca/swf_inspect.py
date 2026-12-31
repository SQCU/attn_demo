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
    sprite_targets: tuple[tuple[int, int, int, int, str], ...] = ()
    button_action_count: int = 0
    clip_action_count: int = 0
    avm1_branch_back_edges: int = 0
    abc_tag_count: int = 0
    has_external_child_refs: bool = False


def classify_swf_engine_tier(info: SWFTextAndAffordances) -> tuple[str, int]:
    """Classify any SWF purely from bytecode structure into ('ruffle_timeline'|'ruffle_graph', tier 1..3)."""
    is_t3 = (
        info.has_external_child_refs
        or info.avm1_branch_back_edges >= 12
        or (info.abc_tag_count > 0 and (len(info.avm_dialogue) >= 4 or len(info.button_targets) >= 2 or len(info.sprite_targets) >= 4))
        or (info.num_frames <= 64 and (len(info.avm_dialogue) >= 6 or info.clip_action_count >= 2))
    )
    if is_t3:
        return "ruffle_graph", 3
    is_t2 = (
        info.abc_tag_count > 0
        or info.avm1_branch_back_edges > 0
        or info.clip_action_count > 0
        or len(info.stop_frames) >= 2
        or len(info.button_targets) >= 2
        or info.button_action_count >= 2
    )
    if is_t2:
        return "ruffle_graph", 2
    return "ruffle_timeline", 1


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


def _swf_skip_cxform(buf: bytes, off: int, with_alpha: bool = True) -> int:
    if off >= len(buf):
        return off
    ha_hm, bp = _swf_read_bits(buf, off * 8, 2)
    ha, hm = (ha_hm >> 1) & 1, ha_hm & 1
    nb, bp = _swf_read_bits(buf, bp, 4)
    bp += (ha + hm) * (4 if with_alpha else 3) * nb
    return (bp + 7) >> 3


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
    sprite_bounds: dict[int, tuple[float, float, float, float]] = {}
    sprite_btns: dict[int, list[tuple[int, float, float]]] = {}
    sprite_named: dict[int, list[tuple[int, float, float, str]]] = {}
    sym_names: dict[int, str] = {}
    static_txts: list[str] = []; edit_txts: list[str] = []; avm_txts: list[str] = []
    seen_txt: set[str] = set()
    stop_frames: list[int] = []
    btn_targets: list[tuple[int, int, int, int]] = []
    seen_btns: set[tuple[int, int, int]] = set()
    spr_targets: list[tuple[int, int, int, int, str]] = []
    seen_sprs: set[tuple[int, int]] = set()
    counters = [0, 0, 0, 0, 0]  # [btn_actions, clip_actions, back_edges, abc_tags, ext_refs]

    def _check_ext_ref(raw_s: str) -> None:
        low_s = raw_s.lower().strip()
        if low_s.endswith((".swf", ".xml", ".mp3", ".ogg")) and not low_s.startswith(("http://www.adobe", "https://www.adobe")):
            counters[4] = 1

    def add_txt(dst: list[str], raw_s: str, *, from_avm: bool = False) -> None:
        _check_ext_ref(raw_s)
        cs = _clean_swf_string(raw_s, from_avm=from_avm)
        if cs and cs not in seen_txt:
            seen_txt.add(cs); dst.append(cs)

    def _clamp_pt(px_f: float, py_f: float) -> tuple[int, int] | None:
        if not (-32.0 <= px_f <= sw + 32.0 and -32.0 <= py_f <= sh + 32.0):
            return None
        return max(2, min(sw - 3, round(px_f))), max(2, min(sh - 3, round(py_f)))

    def walk_tags(buf: bytes, is_root: bool) -> tuple[tuple[float, float, float, float], list[tuple[int, float, float]], list[tuple[int, float, float, str]]]:
        p, bn, frame = 0, len(buf), 0
        placed: dict[int, tuple[int, float, float, str]] = {}
        ux0, uy0, ux1, uy1 = 1e9, 1e9, -1e9, -1e9
        loc_btns: list[tuple[int, float, float]] = []
        loc_named: list[tuple[int, float, float, str]] = []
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
            if tt == 1:
                frame += 1
            elif tt == 39 and len(pay) >= 4:
                scid = struct.unpack_from("<H", pay, 0)[0]
                sbox, sb_l, sn_l = walk_tags(pay[4:], False)
                sprite_bounds[scid] = sbox
                if sb_l:
                    sprite_btns[scid] = sb_l
                if sn_l:
                    sprite_named[scid] = sn_l
            elif tt == 76 and len(pay) >= 2:
                cnt = struct.unpack_from("<H", pay, 0)[0]; q = 2
                for _ in range(cnt):
                    if q + 3 > len(pay):
                        break
                    scid = struct.unpack_from("<H", pay, q)[0]; z = pay.find(b"\x00", q + 2)
                    if z < 0:
                        break
                    sym_names[scid] = pay[q + 2:z].decode("utf-8", errors="replace"); q = z + 1
            elif tt in (2, 22, 32, 83) and len(pay) >= 4:
                cid = struct.unpack_from("<H", pay, 0)[0]
                shape_bounds[cid], _ = _swf_read_rect(pay, 2)
            elif tt in (7, 34) and len(pay) >= 5:
                bid = struct.unpack_from("<H", pay, 0)[0]
                if tt == 34 and struct.unpack_from("<H", pay, 3)[0] > 0:
                    counters[0] += 1
                q = 5 if tt == 34 else 2
                bx0, by0, bx1, by1 = 1e9, 1e9, -1e9, -1e9
                while q < len(pay):
                    st = pay[q]; q += 1
                    if st == 0 or q + 4 > len(pay):
                        if tt == 7 and st == 0 and q < len(pay) and pay[q] != 0:
                            counters[0] += 1
                        break
                    cid = struct.unpack_from("<H", pay, q)[0]; q += 4
                    (mtx, mty), q = _swf_read_matrix(pay, q)
                    if tt == 34 and q < len(pay):
                        q = _swf_skip_cxform(pay, q, True)
                    if st & 0x08:
                        q += 1
                    if st & 0x10 and q < len(pay):
                        q += 1
                    sb = shape_bounds.get(cid) or sprite_bounds.get(cid) or (-16.0, -16.0, 16.0, 16.0)
                    bx0, by0 = min(bx0, sb[0] + mtx), min(by0, sb[1] + mty)
                    bx1, by1 = max(bx1, sb[2] + mtx), max(by1, sb[3] + mty)
                btn_bounds[bid] = (bx0, by0, bx1, by1) if bx0 <= bx1 else (-20.0, -12.0, 20.0, 12.0)
            elif tt in (26, 70) and len(pay) >= 3:
                flg, flg2 = pay[0], (pay[1] if tt == 70 else 0)
                q = 2 if tt == 70 else 1
                if q + 2 > len(pay):
                    continue
                depth = struct.unpack_from("<H", pay, q)[0]; q += 2
                if tt == 70 and ((flg2 & 0x08) or (flg2 & 0x10)):
                    z = pay.find(b"\x00", q)
                    if z < 0:
                        continue
                    q = z + 1
                cid, tx, ty, inst_nm = placed.get(depth, (0, 0.0, 0.0, ""))
                if flg & 0x02:
                    if q + 2 > len(pay):
                        continue
                    cid = struct.unpack_from("<H", pay, q)[0]; q += 2
                if flg & 0x04:
                    (tx, ty), q = _swf_read_matrix(pay, q)
                if flg & 0x08:
                    q = _swf_skip_cxform(pay, q, True)
                if flg & 0x10:
                    q += 2
                if flg & 0x20 and q < len(pay):
                    z = pay.find(b"\x00", q)
                    if z >= 0:
                        inst_nm = pay[q:z].decode("utf-8", errors="replace"); q = z + 1
                placed[depth] = (cid, tx, ty, inst_nm)
                cb = btn_bounds.get(cid) or sprite_bounds.get(cid) or shape_bounds.get(cid)
                if cb is not None and cb[0] <= cb[2]:
                    ux0, uy0 = min(ux0, cb[0] + tx), min(uy0, cb[1] + ty)
                    ux1, uy1 = max(ux1, cb[2] + tx), max(uy1, cb[3] + ty)
                if cid in btn_bounds:
                    bb = btn_bounds[cid]
                    rcx, rcy = tx + 0.5 * (bb[0] + bb[2]), ty + 0.5 * (bb[1] + bb[3])
                    if is_root:
                        pt = _clamp_pt(rcx, rcy)
                        if pt is not None and (cid, pt[0] >> 3, pt[1] >> 3) not in seen_btns:
                            seen_btns.add((cid, pt[0] >> 3, pt[1] >> 3)); btn_targets.append((frame, cid, pt[0], pt[1]))
                    elif len(loc_btns) < 24:
                        loc_btns.append((cid, rcx, rcy))
                if cid in sprite_btns:
                    for b_cid, bx_r, by_r in sprite_btns[cid]:
                        if is_root:
                            pt = _clamp_pt(tx + bx_r, ty + by_r)
                            if pt is not None and (b_cid, pt[0] >> 3, pt[1] >> 3) not in seen_btns:
                                seen_btns.add((b_cid, pt[0] >> 3, pt[1] >> 3)); btn_targets.append((frame, b_cid, pt[0], pt[1]))
                        elif len(loc_btns) < 24:
                            loc_btns.append((b_cid, tx + bx_r, ty + by_r))
                if cid in sprite_bounds:
                    sb = sprite_bounds[cid]
                    bw, bh = sb[2] - sb[0], sb[3] - sb[1]
                    rcx, rcy = tx + 0.5 * (sb[0] + sb[2]), ty + 0.5 * (sb[1] + sb[3])
                    lbl = inst_nm or sym_names.get(cid, "")
                    has_clip = (flg & 0x80) != 0
                    if has_clip:
                        counters[1] += 1
                    good_sz = (12.0 <= bw <= sw * 0.85) and (10.0 <= bh <= sh * 0.65)
                    kw_hit = any(k in lbl.lower() for k in ("play", "start", "btn", "button", "next", "enter", "skip", "go", "arrow", "menu", "opt", "char", "retry", "cont"))
                    if is_root:
                        if cid in sprite_named:
                            for n_cid, nx_r, ny_r, n_lbl in sprite_named[cid]:
                                pt = _clamp_pt(tx + nx_r, ty + ny_r)
                                if pt is not None and (pt[0] >> 4, pt[1] >> 4) not in seen_sprs:
                                    seen_sprs.add((pt[0] >> 4, pt[1] >> 4)); spr_targets.append((frame, n_cid, pt[0], pt[1], n_lbl))
                        if (kw_hit or has_clip or good_sz) and len(spr_targets) < 48:
                            pt = _clamp_pt(rcx, rcy)
                            if pt is not None and (pt[0] >> 4, pt[1] >> 4) not in seen_sprs:
                                seen_sprs.add((pt[0] >> 4, pt[1] >> 4))
                                spr_targets.append((frame, cid, pt[0], pt[1], lbl or f"mc_{cid}"))
                    elif (kw_hit or has_clip or (frame <= 2 and good_sz)) and len(loc_named) < 16:
                        loc_named.append((cid, rcx, rcy, lbl or f"mc_{cid}"))
            elif tt == 28 and len(pay) >= 2:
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
                        if op in (0x99, 0x9D) and len(ap) >= 2 and struct.unpack_from("<h", ap, 0)[0] < 0:
                            counters[2] += 1
                        elif op == 0x83 and b"\x00" in ap:
                            _check_ext_ref(ap.split(b"\x00", 1)[0].decode("utf-8", errors="replace"))
                        elif op == 0x88 and len(ap) >= 2:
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
                counters[3] += 1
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
        box = (ux0, uy0, ux1, uy1) if ux0 <= ux1 else (-20.0, -12.0, 20.0, 12.0)
        return box, loc_btns, loc_named

    walk_tags(body[r_end + 4:], True)
    spr_targets.sort(key=lambda r: (0 if any(k in r[4].lower() for k in ("play", "start", "btn", "button", "enter", "next", "skip")) else 1, r[0]))
    return SWFTextAndAffordances(
        stage_wh=(sw, sh), fps=max(1.0, fps_q8 / 256.0), num_frames=fcnt,
        stop_frames=tuple(stop_frames), static_texts=tuple(static_txts),
        edit_texts=tuple(edit_txts), avm_dialogue=tuple(avm_txts),
        button_targets=tuple(btn_targets), sprite_targets=tuple(spr_targets),
        button_action_count=counters[0], clip_action_count=counters[1],
        avm1_branch_back_edges=counters[2], abc_tag_count=counters[3],
        has_external_child_refs=bool(counters[4]),
    )
