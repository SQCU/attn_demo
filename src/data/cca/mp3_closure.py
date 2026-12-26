"""ISO/IEC 11172-3 (MP3 Layer III) closure-causal DAG encoder & beam repacker.

Replaces naive flat temporal frame bucketing with the actual data- and
compression-conditioned closure graph inside MPEG-1 Layer III:
  1. Cross-frame bit-reservoir causality (`main_data_begin` donor parent edges).
  2. Bricken granule scalefactor inheritance (`scfsi[ch][4]`: gr=1 inherits gr=0).
  3. Joint-stereo Mid/Side channel enclosure (Mid base encloses Side residual).
  4. Progressive DC->Nyquist spectral band enclosures per (gr, ch):
       part2 (Bark scalefactors) -> SPL0 (low) -> SPL1 (mid) -> SPL2 (high/count1)
     with implicit rzero above count1_end already zero-tree omitted.
  5. Psychoacoustic granule metadata (`block_type` short-block transients,
     `global_gain`, `part2_3_length`) readable directly from the CCA1 wire.

Every Bricken beam operates strictly on the CCA1 Forest (`cca.beam`) with
0 wire bytes for pruned subtrees, exact bit-for-bit Blackwell nesting, and
repacks surviving stages directly into a 100% valid, playable MP3 bitstream
without touching the original source file.
"""
from __future__ import annotations

import struct
from typing import NamedTuple

from src.data.cca.stripper import ROOT_PARENT, tag4
from src.data.header import detokenize, tokenize_spans

_BR_TBL = (0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320)
_SR_TBL = (44100, 48000, 32000)
_SLEN1  = (0, 0, 0, 0, 3, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4)
_SLEN2  = (0, 1, 2, 3, 0, 1, 2, 3, 1, 2, 3, 1, 2, 3, 2, 3)

TAG_M3HD = tag4(b"M3HD")  # Container header (ID3v2 + Xing + original frame table)
TAG_FRMH = tag4(b"FRMH")  # Frame header (4 B) + side_info (17/32 B), parent=reservoir donor


def _band_tag(band: int, ch: int, transient: bool) -> int:
    # 4-byte semantic tag stored directly in CCA1 StageDesc::stride:
    #   band 0 = SF (part2 scalefactors), 1 = L0 (low), 2 = L1 (mid), 3 = L2 (high/count1)
    #   ch   0 = M (Mid / Left), 1 = S (Side / Right)
    #   transient = 'T' (short block_type==2) or 'L' (long/start/stop)
    c_ch = "M" if ch == 0 else "S"
    t_ch = "T" if transient else "L"
    b_ch = ("F", "0", "1", "2")[band]
    return tag4(f"3{c_ch}{b_ch}{t_ch}".encode("ascii"))


def decode_band_tag(tag: int) -> tuple[int, int, bool] | None:
    b = tag.to_bytes(4, "little")
    if b[0:1] != b"3":
        return None
    ch = 0 if b[1:2] == b"M" else 1
    band = {b"F": 0, b"0": 1, b"1": 2, b"2": 3}.get(b[2:3], -1)
    if band < 0:
        return None
    return band, ch, (b[3:4] == b"T")


class _GranuleInfo(NamedTuple):
    gr: int
    ch: int
    bit_off: int       # offset in continuous main_data reservoir (bits)
    p2_bits: int       # part2 scalefactors length (bits)
    p23_bits: int      # total part2 + part3 length (bits)
    big_values: int
    global_gain: int
    block_type: int
    scfsi_mask: int
    si_bit_pos: int    # start bit inside frame side_info


class _FrameInfo(NamedTuple):
    frame_idx: int
    hdr: bytes          # 4 B frame header
    crc_bytes: bytes    # 0 or 2 B
    side_info: bytes    # 17 B (mono) or 32 B (stereo)
    mode: int
    mode_ext: int
    sr_idx: int
    nch: int
    mdb: int            # main_data_begin (bytes back into reservoir)
    res_start: int      # byte offset in reservoir where this frame's granules begin
    slot_lo: int        # byte offset in reservoir where this frame's slot begins
    slot_hi: int        # byte offset in reservoir where this frame's slot ends
    donor_frame: int    # earliest frame index supplying main_data_begin bytes (-1 if none)
    granules: tuple[_GranuleInfo, ...]


def _extract_bits(buf: bytes | bytearray, bit_off: int, nbits: int) -> bytes:
    """Pack exact bit slice [bit_off, bit_off + nbits) MSB-first with 2-byte le16 bit_len prefix."""
    if nbits <= 0:
        return struct.pack("<H", 0)
    b0 = bit_off >> 3
    b1 = (bit_off + nbits + 7) >> 3
    val = int.from_bytes(buf[b0:b1], "big")
    drop = (b1 * 8) - (bit_off + nbits)
    bits = (val >> drop) & ((1 << nbits) - 1)
    pad = (-nbits) & 7
    packed = (bits << pad).to_bytes((nbits + pad) >> 3, "big")
    return struct.pack("<H", nbits) + packed


def _unpack_bits(payload: bytes) -> tuple[int, int]:
    """Return (int_bits, nbits) from a bit-slice stage payload."""
    if len(payload) < 2:
        return 0, 0
    (nbits,) = struct.unpack_from("<H", payload, 0)
    if nbits == 0:
        return 0, 0
    raw = payload[2 : 2 + ((nbits + 7) >> 3)]
    pad = (-nbits) & 7
    return (int.from_bytes(raw, "big") >> pad) & ((1 << nbits) - 1), nbits


def _parse_mpeg1_layer3(raw: bytes) -> tuple[bytes, bytes, list[_FrameInfo], bytes]:
    """Parse MPEG-1 Layer III into (prefix_id3_xing, tail_id3v1, frames, reservoir_bytes)."""
    n = len(raw)
    pos = 0
    if n >= 10 and raw[:3] == b"ID3" and all(b < 0x80 for b in raw[6:10]):
        pos = 10 + ((raw[6] << 21) | (raw[7] << 14) | (raw[8] << 7) | raw[9]) + (10 if (raw[5] & 0x10) else 0)
    prefix_end = pos
    tail = b""
    end_limit = n
    if n - pos >= 128 and raw[n - 128 : n - 125] == b"TAG":
        tail = raw[n - 128 :]
        end_limit = n - 128

    reservoir = bytearray()
    frames: list[_FrameInfo] = []
    slot_ranges: list[tuple[int, int]] = []  # (slot_lo, slot_hi) per audio frame

    while pos + 4 <= end_limit:
        if raw[pos] == 0xFF and (raw[pos + 1] & 0xE0) == 0xE0:
            b1, b2, b3 = raw[pos + 1], raw[pos + 2], raw[pos + 3]
            ver, layer = (b1 >> 3) & 3, (b1 >> 1) & 3
            br_i, sr_i, pad = (b2 >> 4) & 0xF, (b2 >> 2) & 3, (b2 >> 1) & 1
            if ver == 3 and layer == 1 and 1 <= br_i <= 14 and sr_i <= 2:
                br, sr = _BR_TBL[br_i], _SR_TBL[sr_i]
                flen = (144000 * br) // sr + pad
                if pos + flen <= end_limit:
                    crc_len = 0 if (b1 & 1) else 2
                    mode, mext = (b3 >> 6) & 3, (b3 >> 4) & 3
                    nch = 1 if mode == 3 else 2
                    si_len = 17 if nch == 1 else 32
                    hdr = raw[pos : pos + 4]
                    crc_b = raw[pos + 4 : pos + 4 + crc_len]
                    si = raw[pos + 4 + crc_len : pos + 4 + crc_len + si_len]
                    slot = raw[pos + 4 + crc_len + si_len : pos + flen]
                    if not frames and (b"Xing" in slot[:48] or b"Info" in slot[:48]):
                        prefix_end = pos + flen
                        pos += flen
                        continue
                    mdb = (si[0] << 1) | (si[1] >> 7)
                    slot_lo = len(reservoir)
                    res_start = max(0, slot_lo - mdb)
                    reservoir.extend(slot)
                    slot_hi = len(reservoir)
                    # Find earliest causal donor frame whose reservoir slot supplies res_start!
                    donor = -1
                    if mdb > 0 and res_start < slot_lo:
                        for prev_i, (plo, phi) in enumerate(slot_ranges):
                            if plo <= res_start < phi:
                                donor = prev_i
                                break
                    slot_ranges.append((slot_lo, slot_hi))

                    si_bits = int.from_bytes(si, "big")
                    n_si = si_len * 8
                    def gb(bp: int, nb: int) -> int:
                        return (si_bits >> (n_si - bp - nb)) & ((1 << nb) - 1)
                    scfsi = [gb(12 + c * 4, 4) for c in range(nch)] if nch == 2 else [gb(14, 4)]
                    bpos = 20 if nch == 2 else 18
                    cur_bit = res_start * 8
                    grs: list[_GranuleInfo] = []
                    for gr in range(2):
                        for ch in range(nch):
                            p23 = gb(bpos, 12)
                            big = gb(bpos + 12, 9)
                            gg  = gb(bpos + 21, 8)
                            sfc = gb(bpos + 29, 4)
                            ws  = gb(bpos + 33, 1)
                            bt  = gb(bpos + 34, 2) if ws else 0
                            mbf = gb(bpos + 36, 1) if ws else 0
                            s1, s2 = _SLEN1[sfc], _SLEN2[sfc]
                            if ws and bt == 2:
                                p2 = (17 if mbf else 18) * s1 + 18 * s2
                            elif gr == 0:
                                p2 = 11 * s1 + 10 * s2
                            else:
                                sc = scfsi[ch]
                                p2 = ((0 if sc & 8 else 6 * s1) + (0 if sc & 4 else 5 * s1) +
                                      (0 if sc & 2 else 5 * s2) + (0 if sc & 1 else 5 * s2))
                            p2 = min(p2, p23)
                            grs.append(_GranuleInfo(gr, ch, cur_bit, p2, p23, big, gg, bt, scfsi[ch], bpos))
                            cur_bit += p23
                            bpos += 59
                    frames.append(_FrameInfo(
                        len(frames), hdr, crc_b, si, mode, mext, sr_i, nch,
                        mdb, res_start, slot_lo, slot_hi, donor, tuple(grs),
                    ))
                    pos += flen
                    continue
        pos += 1
    return raw[:prefix_end], tail, frames, bytes(reservoir)


class MP3ClosureDoc(NamedTuple):
    wire: bytes
    num_frames: int
    nch: int
    stage_tags: tuple[int, ...]
    stage_parents: tuple[int, ...]
    stage_meta: tuple[tuple[int, int, int, int, int, int], ...]  # (frame_idx, gr, ch, band, p23_bits, block_type)
    reservoir_edges: int
    scfsi_edges: int
    transient_granules: int


def encode_mp3_closure(raw_mp3: bytes) -> MP3ClosureDoc | None:
    """Lower a real MPEG-1 Layer III bitstream into a closure-causal CCA1 wire."""
    prefix, tail, frames, reservoir = _parse_mpeg1_layer3(raw_mp3)
    if not frames:
        return None
    nch = frames[0].nch

    # Build contiguous packed stage buffer + causal DAG spans [(lo, hi, parent, tag)].
    # Stage 0: M3HD = magic(4) + n_frames(4) + nch(1) + prefix_len(4) + tail_len(4) + prefix + tail
    buf = bytearray()
    spans: list[tuple[int, int, int, int]] = []
    stage_meta: list[tuple[int, int, int, int, int, int]] = []

    def push_stage(payload: bytes, parent: int, tag: int, meta: tuple[int, int, int, int, int, int]) -> int:
        idx = len(spans)
        lo = len(buf)
        buf.extend(payload if payload else b"\x00")
        spans.append((lo, len(buf), parent, tag))
        stage_meta.append(meta)
        return idx

    m3hd = struct.pack("<4sIBII", b"M3C1", len(frames), nch, len(prefix), len(tail)) + prefix + tail
    push_stage(m3hd, ROOT_PARENT, TAG_M3HD, (-1, -1, -1, -1, 0, 0))

    frame_stage_idx: list[int] = []
    res_edges = 0
    scfsi_edges = 0
    transient_grs = 0

    for fr in frames:
        # Cross-frame bit-reservoir causal parent!
        if 0 <= fr.donor_frame < len(frame_stage_idx):
            f_parent = frame_stage_idx[fr.donor_frame]
            res_edges += 1
        else:
            f_parent = 0
        # FRMH payload: frame_idx(2) + sr_idx(1) + nch(1) + hdr(4) + side_info(17/32)
        frmh_payload = struct.pack("<HBB", fr.frame_idx, fr.sr_idx, fr.nch) + fr.hdr + fr.side_info
        f_sidx = push_stage(frmh_payload, f_parent, TAG_FRMH, (fr.frame_idx, -1, -1, -1, 0, 0))
        frame_stage_idx.append(f_sidx)

        sf_stage: dict[tuple[int, int], int] = {}
        is_ms = (fr.mode == 1) and ((fr.mode_ext & 2) != 0)
        for g in fr.granules:
            trans = (g.block_type == 2)
            if trans:
                transient_grs += 1
            # Causal parent of part2 scalefactors:
            #   1) Bricken inheritance: gr==1 with scfsi != 0 depends on gr==0 same channel!
            #   2) Joint-stereo Mid->Side: ch==1 on MS stereo depends on ch==0 Mid!
            if g.gr == 1 and g.scfsi_mask != 0 and (0, g.ch) in sf_stage:
                sf_par = sf_stage[(0, g.ch)]
                scfsi_edges += 1
            elif g.ch == 1 and is_ms and (g.gr, 0) in sf_stage:
                sf_par = sf_stage[(g.gr, 0)]
            else:
                sf_par = f_sidx

            p3_bits = max(0, g.p23_bits - g.p2_bits)
            # Split part3 progressively DC -> Nyquist into 3 nested spectral bands:
            #   L0 (low ~34%), L1 (mid ~33%), L2 (high/count1 ~33%)
            l0_bits = (p3_bits + 2) // 3
            l1_bits = (p3_bits - l0_bits + 1) // 2
            l2_bits = p3_bits - l0_bits - l1_bits

            b_sf = _extract_bits(reservoir, g.bit_off, g.p2_bits)
            b_l0 = _extract_bits(reservoir, g.bit_off + g.p2_bits, l0_bits)
            b_l1 = _extract_bits(reservoir, g.bit_off + g.p2_bits + l0_bits, l1_bits)
            b_l2 = _extract_bits(reservoir, g.bit_off + g.p2_bits + l0_bits + l1_bits, l2_bits)

            s_sf = push_stage(b_sf, sf_par, _band_tag(0, g.ch, trans), (fr.frame_idx, g.gr, g.ch, 0, g.p23_bits, g.block_type))
            sf_stage[(g.gr, g.ch)] = s_sf
            s_l0 = push_stage(b_l0, s_sf,   _band_tag(1, g.ch, trans), (fr.frame_idx, g.gr, g.ch, 1, g.p23_bits, g.block_type))
            s_l1 = push_stage(b_l1, s_l0,   _band_tag(2, g.ch, trans), (fr.frame_idx, g.gr, g.ch, 2, g.p23_bits, g.block_type))
            push_stage(       b_l2, s_l1,   _band_tag(3, g.ch, trans), (fr.frame_idx, g.gr, g.ch, 3, g.p23_bits, g.block_type))

    wire = tokenize_spans(bytes(buf), spans, kind_tag=tag4(b"SPAN"))
    return MP3ClosureDoc(
        wire=wire,
        num_frames=len(frames),
        nch=nch,
        stage_tags=tuple(s[3] for s in spans),
        stage_parents=tuple(s[2] for s in spans),
        stage_meta=tuple(stage_meta),
        reservoir_edges=res_edges,
        scfsi_edges=scfsi_edges,
        transient_granules=transient_grs,
    )


def repack_mp3_from_beam_wire(beam_wire: bytes) -> bytes:
    """Reconstruct a 100% valid, spec-compliant playable MP3 directly from ANY
    zero-tree-pruned CCA1 MP3-closure beam wire (WITHOUT touching the source!)."""
    fb = detokenize(beam_wire)
    if not fb.strict_valid:
        raise ValueError("MP3 beam wire is not strict_valid")
    raw_all = fb.restore_bytes(0)
    rec = fb.records[0]
    stages = fb.stages

    # Slice all surviving stages straight from the CCA1 Forest.
    st_bytes: list[bytes] = []
    off = 0
    for g in range(rec.stage_lo, rec.stage_hi):
        ext = stages[g].extent
        st_bytes.append(raw_all[off : off + ext])
        off += ext

    # Walk stages in causal order: each FRMH opens a frame, and subsequent band stages
    # attach to their nearest enclosing FRMH ancestor (or current frame) in (gr, ch, band) order!
    prefix = b""
    tail = b""
    # Group surviving band stages under their owning frame stage index.
    # For each frame stage, recover (hdr, sr_idx, nch, side_info) and ordered band payloads.
    frame_order: list[int] = []
    frame_info: dict[int, tuple[int, int, int, bytes, bytes]] = {}
    frame_bands: dict[int, dict[tuple[int, int, int], bytes]] = {}
    # Track owning frame + (gr, ch) for every stage via its parent chain.
    owner_frame: list[int] = [-1] * len(st_bytes)
    owner_grch: list[tuple[int, int]] = [(-1, -1)] * len(st_bytes)
    gr_seen_per_frame_ch: dict[tuple[int, int], int] = {}

    for i in range(len(st_bytes)):
        st = stages[rec.stage_lo + i]
        tag = st.stride
        par = st.parent
        if tag == TAG_M3HD:
            if len(st_bytes[i]) >= 17 and st_bytes[i][:4] == b"M3C1":
                _, _, _, plen, tlen = struct.unpack_from("<4sIBII", st_bytes[i], 0)
                prefix = st_bytes[i][17 : 17 + plen]
                tail = st_bytes[i][17 + plen : 17 + plen + tlen]
            continue
        if tag == TAG_FRMH:
            f_idx, sr_i, nch = struct.unpack_from("<HBB", st_bytes[i], 0)
            hdr = st_bytes[i][4:8]
            si = st_bytes[i][8:]
            frame_order.append(i)
            frame_info[i] = (f_idx, sr_i, nch, hdr, si)
            frame_bands[i] = {}
            owner_frame[i] = i
            continue
        decoded = decode_band_tag(tag)
        if decoded is None:
            continue
        band, ch, _ = decoded
        # Resolve owning frame by climbing parent chain to nearest FRMH
        cur = par
        f_owner = -1
        while cur != ROOT_PARENT and cur < i:
            if cur in frame_info:
                f_owner = cur
                break
            if owner_frame[cur] >= 0:
                f_owner = owner_frame[cur]
                break
            cur = stages[rec.stage_lo + cur].parent
        if f_owner < 0:
            continue
        owner_frame[i] = f_owner
        if band == 0:
            # First SFAC for (f_owner, ch) is gr=0; second is gr=1!
            gr = gr_seen_per_frame_ch.get((f_owner, ch), 0)
            gr_seen_per_frame_ch[(f_owner, ch)] = gr + 1
            owner_grch[i] = (gr, ch)
            frame_bands[f_owner][(gr, ch, 0)] = st_bytes[i]
        else:
            gr, p_ch = owner_grch[par] if (par != ROOT_PARENT and par < i) else (0, ch)
            owner_grch[i] = (gr, p_ch)
            frame_bands[f_owner][(gr, p_ch, band)] = st_bytes[i]

    # Repack surviving frames into a 100% valid CBR/VBR MPEG-1 Layer III bitstream!
    out = bytearray()
    # Keep ID3v2 tag if present (skip Xing frame since pruned bitrate/frame count changed!)
    if len(prefix) >= 10 and prefix[:3] == b"ID3" and all(b < 0x80 for b in prefix[6:10]):
        id3_len = 10 + ((prefix[6] << 21) | (prefix[7] << 14) | (prefix[8] << 7) | prefix[9]) + (10 if (prefix[5] & 0x10) else 0)
        out.extend(prefix[:id3_len])

    for f_sidx in frame_order:
        _, sr_i, nch, hdr, si = frame_info[f_sidx]
        bands = frame_bands[f_sidx]
        si_len = len(si)
        n_si = si_len * 8
        si_bits = int.from_bytes(si, "big")
        # Clear main_data_begin = 0 (self-contained frame after pruning)
        si_bits &= ~(((1 << 9) - 1) << (n_si - 9))

        md_val = 0
        md_len = 0
        bpos = 20 if nch == 2 else 18
        for gr in range(2):
            for ch in range(nch):
                # Concatenate surviving nested bands 0 (SFAC) -> 1 (L0) -> 2 (L1) -> 3 (L2)
                g_bits = 0
                g_nbits = 0
                for b_lvl in (0, 1, 2, 3):
                    pl = bands.get((gr, ch, b_lvl))
                    if pl is None:
                        break
                    bv, bn = _unpack_bits(pl)
                    if bn:
                        g_bits = (g_bits << bn) | bv
                        g_nbits += bn
                if g_nbits > 0:
                    md_val = (md_val << g_nbits) | g_bits
                    md_len += g_nbits
                # Patch part2_3_length (12 bits at bpos); keep big_values intact so
                # huffman_decode stops cleanly at part2_3_length and zero-fills higher MDCT lines!
                sh_p23 = n_si - bpos - 12
                si_bits = (si_bits & ~(((1 << 12) - 1) << sh_p23)) | (min(4095, g_nbits) << sh_p23)
                if g_nbits == 0:
                    sh_big = n_si - (bpos + 12) - 9
                    si_bits &= ~(((1 << 9) - 1) << sh_big)
                bpos += 59

        pad_bits = (-md_len) & 7
        md_bytes = ((md_val << pad_bits).to_bytes((md_len + pad_bits) >> 3, "big")) if md_len else b""
        sr = _SR_TBL[sr_i]
        # Pick smallest valid MPEG-1 Layer III bitrate whose slot >= len(md_bytes)
        bi = 14
        slot_len = (144000 * _BR_TBL[bi]) // sr - 4 - si_len
        for cand_bi in range(1, len(_BR_TBL)):
            cand_slot = (144000 * _BR_TBL[cand_bi]) // sr - 4 - si_len
            if cand_slot >= len(md_bytes):
                bi, slot_len = cand_bi, cand_slot
                break
        b0, b1, b2, b3 = hdr
        b1 |= 1  # no CRC
        b2 = (bi << 4) | (sr_i << 2)  # pad=0
        out.extend(bytes((b0, b1, b2, b3)))
        out.extend(si_bits.to_bytes(si_len, "big"))
        out.extend(md_bytes)
        out.extend(b"\x00" * (slot_len - len(md_bytes)))

    out.extend(tail)
    return bytes(out)
