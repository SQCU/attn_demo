"""General computer-use input-modality closure (CU01) over ccctok.DeclaredClosure.

Couples virtual-clock holds (dt_ms), sparse differential pointer kinematics
(x, y, dx, dy, wheel_y, cursor_affordance), 1D quadratic-phase chirplet pointer
trajectories (KIN0), and USB-HID discrete key/button transitions (HID0) causally
ahead of resulting egocentric stage visual frames (STG0 motion chirplets / 4x4
mild-OCR spatial bands), Opus-reference audio chirplets (AUD0), and surfaced
UTF-8 stage/dialog text (ByteRoot[TEXT]).
"""
from __future__ import annotations

import struct
from typing import NamedTuple

import torch

from ..ccctok import (
    BIT_META,
    BIT_SPEC,
    ByteRoot,
    CCA3_MAGIC,
    CCLS_MAGIC,
    DecodedClosure,
    DeclaredClosure,
    FieldRoot,
    SPEC_S8,
    SPEC_U8,
    _CCLS_HDR,
    _FROOT_HDR,
    beam,
    decode_closure,
    decode_varint_buf,
    detokenize,
    encode_closure,
    encode_varint,
    window_ola_analysis,
    zigzag_decode,
    zigzag_encode,
)
from ..finite_schedule import cola_window_synthesize
from .source_codecs import DEFAULT_MUX_REENCODE_CONFIG, MuxReencodeConfig, pcm_to_chirplet_roots

FOURCC_CU01 = b"CU01"
FOURCC_HID0 = b"HID0"
FOURCC_KIN0 = b"KIN0"
FOURCC_STG0 = b"STG0"

HID_KEY_ENTER = 0x28
HID_KEY_ESCAPE = 0x29
HID_KEY_TAB = 0x2B
HID_KEY_SPACE = 0x2C
HID_KEY_RIGHT = 0x4F
HID_KEY_LEFT = 0x50
HID_KEY_DOWN = 0x51
HID_KEY_UP = 0x52

BTN_LEFT = 1
BTN_RIGHT = 2
BTN_MIDDLE = 4

HID_NAME_TO_CODE: dict[str, int] = {
    "Enter": HID_KEY_ENTER,
    "Escape": HID_KEY_ESCAPE,
    "Tab": HID_KEY_TAB,
    "Space": HID_KEY_SPACE,
    " ": HID_KEY_SPACE,
    "ArrowRight": HID_KEY_RIGHT,
    "ArrowLeft": HID_KEY_LEFT,
    "ArrowDown": HID_KEY_DOWN,
    "ArrowUp": HID_KEY_UP,
    **{chr(ord("a") + i): 0x04 + i for i in range(26)},
    **{chr(ord("A") + i): 0x04 + i for i in range(26)},
    **{str((i + 1) % 10): 0x1E + i for i in range(10)},
}
HID_CODE_TO_NAME: dict[int, str] = {
    HID_KEY_ENTER: "Enter",
    HID_KEY_ESCAPE: "Escape",
    HID_KEY_TAB: "Tab",
    HID_KEY_SPACE: "Space",
    HID_KEY_RIGHT: "ArrowRight",
    HID_KEY_LEFT: "ArrowLeft",
    HID_KEY_DOWN: "ArrowDown",
    HID_KEY_UP: "ArrowUp",
    **{0x04 + i: chr(ord("a") + i) for i in range(26)},
    **{0x1E + i: str((i + 1) % 10) for i in range(10)},
}

_CU01_META = struct.Struct("<24sHHHHHBB")
_KIN_HDR = struct.Struct("<IH")


class ComputerUseAction(NamedTuple):
    dt_ms: int
    x: int = 0
    y: int = 0
    dx: int = 0
    dy: int = 0
    wheel_y: int = 0
    cursor_affordance: int = 0
    keys_down: tuple[int, ...] = ()
    keys_up: tuple[int, ...] = ()
    buttons_down: int = 0
    buttons_up: int = 0
    affordance_label: str = ""


class EgocentricEpoch(NamedTuple):
    action: ComputerUseAction
    stage_rgb_u8: torch.Tensor | None = None
    audio_pcm_i16: torch.Tensor | None = None
    surfaced_text: str = ""
    frame_ordinal: int = 0


class CU01RolloutConfig(NamedTuple):
    stage_quant_shift: int = 0
    stage_deadzone: int = 0
    drop_finest_levels: int = 2
    max_band: int = 1
    motion_chirplet: bool = True
    motion_chirp_rate_idx: int = 1
    arrival_window: int = 8
    kinematics_chirplet: bool = True
    kinematics_window: int = 8
    kinematics_chirp_rate_idx: int = 1
    order: str = "action_visual_text"
    mux_cfg: MuxReencodeConfig = DEFAULT_MUX_REENCODE_CONFIG


DEFAULT_CU01_CONFIG = CU01RolloutConfig(drop_finest_levels=0, max_band=2, motion_chirplet=True)
MILD_OCR_CU01_CONFIG = CU01RolloutConfig(drop_finest_levels=1, max_band=1, motion_chirplet=True)


class DecodedCU01Rollout(NamedTuple):
    source_id: str
    viewport_wh: tuple[int, int]
    fps_q8: int
    n_epochs: int
    actions: tuple[ComputerUseAction, ...]
    kinematics_ts: torch.Tensor
    stage_frames_u8: torch.Tensor
    frame_epoch_indices: tuple[int, ...]
    audio_pcm_i16: torch.Tensor
    surfaced_text: str
    order: str


def pack_sparse_hid_epochs(actions: tuple[ComputerUseAction, ...] | list[ComputerUseAction]) -> bytes:
    """Encode sparse per-epoch (dt_ms, pointer deltas, HID key/button transitions, affordance) records."""
    out = bytearray(encode_varint(len(actions)))
    px = py = p_aff = 0
    for act in actions:
        dx = act.dx if (act.dx or act.dy or (act.x == 0 and act.y == 0)) else (act.x - px)
        dy = act.dy if (act.dx or act.dy or (act.x == 0 and act.y == 0)) else (act.y - py)
        px, py = (act.x if (act.x or act.y) else px + dx), (act.y if (act.x or act.y) else py + dy)
        daff = act.cursor_affordance ^ p_aff
        p_aff = act.cursor_affordance
        lbl_b = act.affordance_label.encode("utf-8", errors="replace")[:127]
        mask = (
            (1 if act.dt_ms else 0)
            | (2 if dx else 0)
            | (4 if dy else 0)
            | (8 if act.wheel_y else 0)
            | (16 if daff else 0)
            | (32 if (act.buttons_down or act.buttons_up) else 0)
            | (64 if (act.keys_down or act.keys_up) else 0)
            | (128 if lbl_b else 0)
        )
        out.append(mask)
        if mask & 1:
            out.extend(encode_varint(max(0, int(act.dt_ms))))
        if mask & 2:
            out.extend(encode_varint(zigzag_encode(int(dx))))
        if mask & 4:
            out.extend(encode_varint(zigzag_encode(int(dy))))
        if mask & 8:
            out.extend(encode_varint(zigzag_encode(int(act.wheel_y))))
        if mask & 16:
            out.extend(encode_varint(int(daff) & 0xFF))
        if mask & 32:
            out.extend(encode_varint((int(act.buttons_down) & 0xFFFF) | ((int(act.buttons_up) & 0xFFFF) << 16)))
        if mask & 64:
            kd = tuple(int(k) & 0xFF for k in act.keys_down[:15])
            ku = tuple(int(k) & 0xFF for k in act.keys_up[:15])
            out.append((len(kd) & 0x0F) | ((len(ku) & 0x0F) << 4))
            out.extend(kd); out.extend(ku)
        if mask & 128:
            out.append(len(lbl_b)); out.extend(lbl_b)
    return bytes(out)


def unpack_sparse_hid_epochs(raw: bytes) -> tuple[ComputerUseAction, ...]:
    """Invert sparse HID epoch bytes back to exact ComputerUseAction records."""
    if not raw:
        return ()
    n_act, pos = decode_varint_buf(raw, 0)
    if n_act <= 0:
        return ()
    out: list[ComputerUseAction] = []
    px = py = p_aff = 0
    n = len(raw)
    for _ in range(n_act):
        if pos >= n:
            break
        mask = raw[pos]; pos += 1
        dt_ms = dx = dy = wy = b_dn = b_up = 0
        kd: tuple[int, ...] = ()
        ku: tuple[int, ...] = ()
        lbl = ""
        if mask & 1:
            v, pos = decode_varint_buf(raw, pos); dt_ms = max(0, v)
        if mask & 2:
            v, pos = decode_varint_buf(raw, pos); dx = zigzag_decode(max(0, v))
        if mask & 4:
            v, pos = decode_varint_buf(raw, pos); dy = zigzag_decode(max(0, v))
        if mask & 8:
            v, pos = decode_varint_buf(raw, pos); wy = zigzag_decode(max(0, v))
        if mask & 16:
            v, pos = decode_varint_buf(raw, pos); p_aff ^= max(0, v) & 0xFF
        if mask & 32:
            v, pos = decode_varint_buf(raw, pos)
            b_dn, b_up = max(0, v) & 0xFFFF, (max(0, v) >> 16) & 0xFFFF
        if (mask & 64) and pos < n:
             lens = raw[pos]; pos += 1
             nd, nu = lens & 0x0F, (lens >> 4) & 0x0F
             kd = tuple(raw[pos:min(n, pos + nd)]); pos = min(n, pos + nd)
             ku = tuple(raw[pos:min(n, pos + nu)]); pos = min(n, pos + nu)
        if (mask & 128) and pos < n:
            ll = raw[pos]; pos += 1
            lbl = raw[pos:min(n, pos + ll)].decode("utf-8", errors="replace"); pos = min(n, pos + ll)
        px += dx; py += dy
        out.append(ComputerUseAction(
            dt_ms=dt_ms, x=px, y=py, dx=dx, dy=dy, wheel_y=wy,
            cursor_affordance=p_aff, keys_down=kd, keys_up=ku,
            buttons_down=b_dn, buttons_up=b_up, affordance_label=lbl,
        ))
    return tuple(out)


def _build_kinematics_field_root(actions: list[ComputerUseAction], cfg: CU01RolloutConfig) -> FieldRoot | None:
    if not cfg.kinematics_chirplet or len(actions) < 4:
        return None
    rows = [[float(a.dt_ms), float(a.x), float(a.y), float(a.dx), float(a.dy), float(a.wheel_y)] for a in actions]
    x = torch.tensor(rows, dtype=torch.float64)
    n_steps = int(x.shape[0])
    means = x.mean(dim=0)
    centered = x - means
    peaks = centered.abs().amax(dim=0)
    scales = torch.where(peaks > 1e-12, peaks / 16384.0, torch.ones_like(peaks))
    q_i16 = torch.round(centered / scales).clamp(-32767, 32767).to(torch.int16)
    m_win = min(max(4, int(cfg.kinematics_window) & ~1), max(4, (n_steps // 2) & ~1))
    field, _ = window_ola_analysis(q_i16, window=m_win, arrival_windows=4)
    meta = bytearray(_KIN_HDR.pack(n_steps, m_win))
    for c_i in range(6):
        meta.extend(struct.pack("<dd", float(means[c_i].item()), float(scales[c_i].item())))
    return FieldRoot(
        FOURCC_KIN0, field, bytes(meta), 1, (1, 1000), m_win,
        0, 0, False, True, int(cfg.kinematics_chirp_rate_idx), True, (0,),
    )


def cu01_rollout_closure(
    source_id: str,
    epochs: tuple[EgocentricEpoch, ...] | list[EgocentricEpoch],
    *,
    viewport_wh: tuple[int, int] = (650, 450),
    fps_q8: int = 25 * 256,
    cfg: CU01RolloutConfig = MILD_OCR_CU01_CONFIG,
    release_fraction: float = -1.0,
) -> DeclaredClosure:
    """Build a single-permission CU01 DeclaredClosure from egocentric interaction epochs."""
    ep_list = list(epochs)
    actions = [e.action for e in ep_list]
    hid_root = ByteRoot(FOURCC_HID0, b"", pack_sparse_hid_epochs(actions))

    stage_list: list[torch.Tensor] = []
    frame_ep_idx: list[int] = []
    audio_chunks: list[torch.Tensor] = []
    text_lines: list[str] = []

    for idx, ep in enumerate(ep_list):
        if ep.stage_rgb_u8 is not None and ep.stage_rgb_u8.numel() > 0:
            t = ep.stage_rgb_u8
            if t.ndim == 3:
                t = t.unsqueeze(0)
            for f_i in range(int(t.shape[0])):
                stage_list.append(t[f_i:f_i + 1, :, :, :3].contiguous())
                frame_ep_idx.append(idx)
        if ep.audio_pcm_i16 is not None and ep.audio_pcm_i16.numel() > 0:
            audio_chunks.append(ep.audio_pcm_i16.reshape(-1) if ep.audio_pcm_i16.ndim == 1 else ep.audio_pcm_i16)
        if ep.surfaced_text and ep.surfaced_text.strip():
            lbl = ep.action.affordance_label
            prefix = f"[{idx}:{lbl}] " if lbl else f"[{idx}] "
            text_lines.append(prefix + ep.surfaced_text.strip())

    vw, vh = int(viewport_wh[0]), int(viewport_wh[1])
    field_roots: list[FieldRoot] = []
    kin_fr = _build_kinematics_field_root(actions, cfg)
    if kin_fr is not None:
        field_roots.append(kin_fr)

    if stage_list:
        th0, tw0 = int(stage_list[0].shape[1]), int(stage_list[0].shape[2])
        vw, vh = tw0, th0
        pad_h, pad_w = ((th0 + 31) // 32) * 32, ((tw0 + 31) // 32) * 32
        norm_frames = []
        for sf in stage_list:
            if int(sf.shape[1]) != th0 or int(sf.shape[2]) != tw0:
                sf = torch.nn.functional.interpolate(
                    sf.permute(0, 3, 1, 2).to(torch.float32), size=(th0, tw0), mode="bilinear", align_corners=False,
                ).round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).contiguous()
            if pad_h != th0 or pad_w != tw0:
                sf = torch.nn.functional.pad(sf.permute(0, 3, 1, 2), (0, pad_w - tw0, 0, pad_h - th0), mode="replicate").permute(0, 2, 3, 1).contiguous()
            norm_frames.append(sf)
        frames_u8 = torch.cat(norm_frames, dim=0)
        nf = int(frames_u8.shape[0])
        f_meta = struct.pack("<HHH", tw0, th0, nf) + b"".join(struct.pack("<H", min(65535, i)) for i in frame_ep_idx)
        use_chirp = bool(cfg.motion_chirplet) and nf > 1
        aw = min(max(1, int(cfg.arrival_window)), 32) if use_chirp else 1
        fps_hz = max(1, round(fps_q8 / 256.0))
        band_h = 2048
        for f0 in range(0, nf, aw):
            f1 = min(nf, f0 + aw)
            g_chirp = use_chirp and (f1 - f0) > 1
            for y0 in range(0, pad_h, band_h):
                y1 = min(pad_h, y0 + band_h)
                sub_meta = struct.pack("<HH", y0, y1) + (f_meta if (f0 == 0 and y0 == 0) else b"")
                field_roots.append(FieldRoot(
                    FOURCC_STG0, frames_u8[f0:f1, y0:y1, :, :].contiguous(), sub_meta, 2,
                    (1, fps_hz), f1 - f0, int(cfg.stage_quant_shift), int(cfg.stage_deadzone),
                    True, g_chirp, int(cfg.motion_chirp_rate_idx), False, (0,),
                ))

    if audio_chunks:
        pcm = torch.cat(audio_chunks, dim=0)
        aud_roots, _, _ = pcm_to_chirplet_roots(pcm, cfg.mux_cfg, requires=(0,), tag4=b"AUD0")
        field_roots.extend(aud_roots)

    ord_code = 1 if cfg.order == "action_text_visual" else 0
    text_bytes = "\n".join(text_lines).encode("utf-8", errors="replace")
    roots: list[ByteRoot | FieldRoot] = [hid_root]
    if text_bytes:
        if ord_code == 1 or not field_roots:
            roots.append(ByteRoot(b"TEXT", b"DLG0", text_bytes, requires=(0,)))
            roots.extend(field_roots)
        else:
            roots.extend(field_roots)
            req_all = tuple(range(1, 1 + len(field_roots)))
            roots.append(ByteRoot(b"TEXT", b"DLG0", text_bytes, requires=req_all))
    else:
        roots.extend(field_roots)

    sid_b = source_id.encode("utf-8", errors="replace")[:24].ljust(24, b" ")
    meta = _CU01_META.pack(
        sid_b, vw, vh, int(fps_q8) & 0xFFFF, min(65535, len(ep_list)),
        min(65535, len(stage_list)), ord_code, int(bool(text_bytes)),
    )
    return DeclaredClosure(FOURCC_CU01, meta, tuple(roots), release_fraction=float(release_fraction))


def beam_cu01_spatial_band(
    wire: bytes,
    *,
    drop_finest_levels: int = 2,
    max_band: int = 1,
) -> tuple[bytes, int]:
    """Prune fine spatial Haar levels and LSB bands on STG0 stage visual roots while preserving HID0/KIN0/AUD0/TEXT."""
    if drop_finest_levels <= 0 and max_band >= 2:
        f0 = detokenize(wire)
        cut0 = next((e.wire_lo for i, e in enumerate(f0.enclosures) if i > 1 and e.parent == 0 and (e.val_spec & 0x1F) == 4), 0)
        return wire, cut0
    forest = detokenize(wire)
    encs = forest.enclosures
    if not encs:
        return wire, 0
    rm = forest.wire[encs[0].meta_lo:encs[0].meta_hi]
    stg_ds: dict[int, int] = {}
    if len(rm) >= 16 and rm[:4] == b"CCLS":
        _, _, _, n_fr, dmlen = struct.unpack_from("<4s4sHHI", rm, 0)
        for k in range(n_fr):
            off = 16 + dmlen + k * 24
            if off + 24 <= len(rm):
                t4, _, _, _, _, _, cw, _, ch, _ = struct.unpack_from("<4sBBHHHIIHH", rm, off)
                if t4 == FOURCC_STG0:
                    m_dim = max(cw, ch)
                    stg_ds[k] = (m_dim - 1).bit_length() if m_dim > 1 else 0
    keep = [True] * len(encs)
    for i, e in enumerate(encs):
        if i == 0 or e.parent != 0:
            continue
        em = forest.wire[e.meta_lo:e.meta_hi]
        if e.val_spec == SPEC_S8 and len(em) == 8:
            r_ord, b_cb_lid, _, _ = struct.unpack_from("<HHHH", em, 0)
            if r_ord in stg_ds:
                band, lid = b_cb_lid & 3, (b_cb_lid >> 8) & 0xFF
                max_level = max(0, stg_ds[r_ord] - int(drop_finest_levels))
                if (lid >> 1) > max_level or band > int(max_band):
                    keep[i] = False
    beamed = beam(forest, keep)
    fb = detokenize(beamed)
    post_cut = next((e.wire_lo for i, e in enumerate(fb.enclosures) if i > 0 and e.parent == 0 and fb.wire[e.meta_lo:e.meta_lo + 4] == b"TEXT"), 0)
    return beamed, post_cut


def encode_cu01_rollout_wire(
    source_id: str,
    epochs: tuple[EgocentricEpoch, ...] | list[EgocentricEpoch],
    *,
    viewport_wh: tuple[int, int] = (650, 450),
    fps_q8: int = 25 * 256,
    cfg: CU01RolloutConfig = MILD_OCR_CU01_CONFIG,
    release_fraction: float = -1.0,
) -> tuple[bytes, int]:
    """Encode an egocentric interactive rollout into a single CCA3 CU01 wire."""
    cl = cu01_rollout_closure(source_id, epochs, viewport_wh=viewport_wh, fps_q8=fps_q8, cfg=cfg, release_fraction=release_fraction)
    wire, cut = encode_closure(cl)
    if cfg.drop_finest_levels > 0 or cfg.max_band < 2:
        wire, b_cut = beam_cu01_spatial_band(wire, drop_finest_levels=cfg.drop_finest_levels, max_band=cfg.max_band)
        if b_cut > 0:
            cut = b_cut
    return wire, cut


def splice_twin_aud0_chirplets_onto_cu01_wire(
    base_wire: bytes,
    new_source_id: str,
    new_audio_pcm_i16: torch.Tensor | None,
    *,
    cfg: CU01RolloutConfig = MILD_OCR_CU01_CONFIG,
) -> tuple[bytes, int]:
    """Re-bind an audio/HQ twin's AUD0 Opus chirplet roots onto an encoded CU01 wire with zero STG0 re-encoding."""
    forest = detokenize(base_wire)
    encs = forest.enclosures
    if not encs:
        return base_wire, 0
    rm = base_wire[encs[0].meta_lo:encs[0].meta_hi]
    if len(rm) < 16 or rm[:4] != CCLS_MAGIC:
        return base_wire, 0
    _, kind4, n_br, n_fr, dmlen = _CCLS_HDR.unpack_from(rm, 0)
    if 16 + dmlen + n_fr * 24 > len(rm):
        return base_wire, 0
    doc_meta = bytearray(rm[16:16 + dmlen])
    if len(doc_meta) >= 24:
        doc_meta[:24] = new_source_id.encode("utf-8", errors="replace")[:24].ljust(24, b" ")

    f_hdrs_raw = [rm[16 + dmlen + k * 24:16 + dmlen + (k + 1) * 24] for k in range(n_fr)]
    pos_fm = 16 + dmlen + n_fr * 24
    f_metas_raw: list[bytes] = []
    for _ in range(n_fr):
        if pos_fm < len(rm):
            ml, p_nxt = decode_varint_buf(rm, pos_fm)
            end_m = p_nxt + max(0, ml)
            f_metas_raw.append(rm[pos_fm:end_m])
            pos_fm = end_m
        else:
            f_metas_raw.append(b"\x00")

    kept_hdrs = bytearray()
    kept_metas = bytearray()
    old_to_new: dict[int, int] = {}
    for k in range(n_fr):
        if f_hdrs_raw[k][:4] != b"AUD0":
            old_to_new[k] = len(old_to_new)
            kept_hdrs.extend(f_hdrs_raw[k])
            kept_metas.extend(f_metas_raw[k])
    n_keep = len(old_to_new)

    aud_hdrs = bytearray()
    aud_metas = bytearray()
    aud_leaves: list[bytes] = []
    n_aud = 0
    if new_audio_pcm_i16 is not None and new_audio_pcm_i16.numel() > 0:
        pcm_1d = new_audio_pcm_i16.reshape(-1) if new_audio_pcm_i16.ndim == 1 else new_audio_pcm_i16[:, 0].reshape(-1)
        aud_roots, _, _ = pcm_to_chirplet_roots(pcm_1d, cfg.mux_cfg, tag4=b"AUD0")
        if aud_roots:
            aud_wire, _ = encode_closure(DeclaredClosure(b"AUD0", b"", aud_roots))
            af = detokenize(aud_wire)
            if af.enclosures:
                arm = aud_wire[af.enclosures[0].meta_lo:af.enclosures[0].meta_hi]
                _, _, _, na_fr, a_dmlen = _CCLS_HDR.unpack_from(arm, 0)
                n_aud = na_fr
                aud_hdrs.extend(arm[16 + a_dmlen:16 + a_dmlen + na_fr * 24])
                aud_metas.extend(arm[16 + a_dmlen + na_fr * 24:])
                for ae in af.enclosures[1:]:
                    if ae.parent == 0 and ae.val_spec == SPEC_S8 and (ae.meta_hi - ae.meta_lo) == 8:
                        leaf_ba = bytearray(aud_wire[ae.wire_lo:ae.wire_hi])
                        old_ro = struct.unpack_from("<H", aud_wire, ae.meta_lo)[0]
                        struct.pack_into("<H", leaf_ba, ae.meta_lo - ae.wire_lo, old_ro + n_keep)
                        aud_leaves.append(bytes(leaf_ba))

    ord_code = doc_meta[34] if len(doc_meta) >= 35 else 0
    pre_bytes: list[bytes] = []
    post_bytes: list[bytes] = []
    kept_leaves: list[bytes] = []
    seen_field = False
    for i, e in enumerate(encs):
        if i == 0 or e.parent != 0:
            continue
        if (e.val_spec & 0x1F) == SPEC_U8:
            tag_b = base_wire[e.meta_lo:min(e.meta_hi, e.meta_lo + 4)]
            if tag_b == b"TEXT" and ord_code == 0 and (seen_field or n_keep > 0 or n_aud > 0):
                post_bytes.append(base_wire[e.wire_lo:e.wire_hi])
            else:
                pre_bytes.append(base_wire[e.wire_lo:e.wire_hi])
        elif e.val_spec == SPEC_S8 and (e.meta_hi - e.meta_lo) == 8:
            seen_field = True
            ro = struct.unpack_from("<H", base_wire, e.meta_lo)[0]
            if ro in old_to_new:
                nro = old_to_new[ro]
                if nro == ro:
                    kept_leaves.append(base_wire[e.wire_lo:e.wire_hi])
                else:
                    lba = bytearray(base_wire[e.wire_lo:e.wire_hi])
                    struct.pack_into("<H", lba, e.meta_lo - e.wire_lo, nro)
                    kept_leaves.append(bytes(lba))

    new_hdr = bytearray(_CCLS_HDR.pack(CCLS_MAGIC, kind4, n_br, n_keep + n_aud, len(doc_meta)))
    new_hdr.extend(doc_meta)
    new_hdr.extend(kept_hdrs)
    new_hdr.extend(aud_hdrs)
    new_hdr.extend(kept_metas)
    new_hdr.extend(aud_metas)

    out = bytearray(CCA3_MAGIC)
    out.extend((BIT_SPEC | BIT_META, SPEC_S8))
    out.extend(encode_varint(len(new_hdr)))
    out.extend(new_hdr)
    for b_pre in pre_bytes:
        out.extend(b_pre)
    for b_kl in kept_leaves:
        out.extend(b_kl)
    for b_al in aud_leaves:
        out.extend(b_al)
    post_cut = len(out) if post_bytes else 0
    for b_post in post_bytes:
        out.extend(b_post)
    out.extend(b"\x00\x00")
    return bytes(out), post_cut


def decode_cu01_rollout_closure(
    wire_or_decoded: bytes | DecodedClosure,
    *,
    through: int = (1 << 64) - 1,
) -> DecodedCU01Rollout:
    """Prefix-monotone inverse for any full or truncated CU01 wire."""
    dc = wire_or_decoded if isinstance(wire_or_decoded, DecodedClosure) else decode_closure(wire_or_decoded, through=through)
    sid, vw, vh, fps_q8, n_ep, _, ord_code = "", 0, 0, 25 * 256, 0, 0, 0
    if len(dc.meta) >= _CU01_META.size:
        sid_b, vw, vh, fps_q8, n_ep, _, ord_code, _ = _CU01_META.unpack_from(dc.meta, 0)
        sid = sid_b.decode("utf-8", errors="replace").strip()

    actions: tuple[ComputerUseAction, ...] = ()
    texts: list[str] = []
    for br in dc.byte_roots:
        if br.tag4 == FOURCC_HID0:
            actions = unpack_sparse_hid_epochs(br.payload)
        elif br.tag4 == b"TEXT":
            texts.append(br.payload.decode("utf-8", errors="replace"))

    kin_ts = torch.empty((0, 6), dtype=torch.float64)
    stg_gops: list[list[torch.Tensor]] = []
    frame_ep_idx: tuple[int, ...] = ()
    orig_w, orig_h = vw, vh
    aud_segs: list[torch.Tensor] = []

    for fr in dc.field_roots:
        if fr.tag4 == FOURCC_KIN0 and len(fr.meta) >= _KIN_HDR.size + 6 * 16:
            n_steps, m_win = _KIN_HDR.unpack_from(fr.meta, 0)
            means = torch.tensor([struct.unpack_from("<dd", fr.meta, 6 + c * 16)[0] for c in range(6)], dtype=torch.float64)
            scales = torch.tensor([struct.unpack_from("<dd", fr.meta, 6 + c * 16)[1] for c in range(6)], dtype=torch.float64)
            rec_q = cola_window_synthesize(fr.frames, orig_samples=n_steps, window=m_win).to(torch.float64)
            if int(rec_q.shape[-1]) < 6:
                rec_q = torch.nn.functional.pad(rec_q, (0, 6 - int(rec_q.shape[-1])))
            kin_ts = rec_q[:, :6] * scales.unsqueeze(0) + means.unsqueeze(0)
        elif fr.tag4 == FOURCC_STG0 and fr.frames.numel() > 0:
            y0_band = struct.unpack_from("<H", fr.meta, 0)[0] if len(fr.meta) >= 2 else 0
            if y0_band == 0 or not stg_gops:
                stg_gops.append([fr.frames])
            else:
                stg_gops[-1].append(fr.frames)
            if len(fr.meta) >= 10 and not frame_ep_idx:
                _, _, tw0, th0, nf0 = struct.unpack_from("<HHHHH", fr.meta, 0)
                orig_w, orig_h = tw0, th0
                avail = min(nf0, (len(fr.meta) - 10) // 2)
                frame_ep_idx = tuple(struct.unpack_from(f"<{avail}H", fr.meta, 10))
        elif fr.tag4 == b"AUD0" and fr.frames.numel() > 0:
            seg_n = struct.unpack_from("<I", fr.meta, 2)[0] if len(fr.meta) >= 6 else 0
            aud_segs.append(cola_window_synthesize(fr.frames, orig_samples=seg_n, window=32))

    if stg_gops:
        gop_tensors = [torch.cat(b, dim=1) if len(b) > 1 else b[0] for b in stg_gops]
        stg = torch.cat(gop_tensors, dim=0) if len(gop_tensors) > 1 else gop_tensors[0]
        if orig_h > 0 and orig_w > 0:
            stg = stg[:, :orig_h, :orig_w, :3].contiguous()
    else:
        stg = torch.empty((0, 0, 0, 3), dtype=torch.uint8)

    aud = torch.cat(aud_segs, dim=0) if len(aud_segs) > 1 else (aud_segs[0] if aud_segs else torch.empty(0, dtype=torch.int16))
    return DecodedCU01Rollout(
        source_id=sid,
        viewport_wh=(orig_w or vw, orig_h or vh),
        fps_q8=fps_q8,
        n_epochs=n_ep or len(actions),
        actions=actions,
        kinematics_ts=kin_ts,
        stage_frames_u8=stg,
        frame_epoch_indices=frame_ep_idx,
        audio_pcm_i16=aud,
        surfaced_text="\n".join(texts),
        order="action_text_visual" if ord_code == 1 else "action_visual_text",
    )
