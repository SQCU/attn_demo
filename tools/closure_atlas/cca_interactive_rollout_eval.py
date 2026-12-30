"""End-to-end metric-space evaluation for CU01 egocentric rollouts, mingram/clodtok bias, and page-OCR bootstrapping.

Executes faster-than-realtime headless rollouts across HTML5 Sburb walkarounds
(Openbound Parts 1-3: 05260, 05308, 05395) and Ruffle WASM interactive SWFs
(Alterniabound 02791/03318, Enter village 03077, Ministrife 05424, Act 6 Act 3
04817, Select character 05031, Descend 01940), encodes them as CU01 closures,
compares mingram-768 and clodtok-768 dictionary fitting with vs. without
egocentric rollouts on walkaround-exclusive characters & quirks, verifies live
multimodal (PGIM_4x4 <-> TEXT) + CU01 draws and 24-head engram key extraction,
and saves retained visual inspection sheets and JSON metrics.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import resource
import sys
import tempfile
import time

from PIL import Image, ImageDraw, ImageFont
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.artifact_publication import write_json_atomic
from src.data.header import (
    DEEP_MILD_OCR_PAGE_CONFIG,
    DEFAULT_VOCAB_DIR,
    HID_CODE_TO_NAME,
    HeadlessInteractiveSession,
    LiveCorpusLoader,
    MILD_OCR_CU01_CONFIG,
    OPENBOUND_ENTRIES,
    audit_stage_text_grounding,
    ccctok,
    clodtok,
    decode_cu01_rollout_closure,
    encode_parquet_columns,
    extract_swf_text_and_buttons,
    ground_stage_text_to_image,
    load_uhc_views_and_assets,
    rollout_sburb_walkaround,
    rollout_swf_interactive,
)

PACK_ROOT = Path("/Users/mdot/Downloads/Asset_Pack")
FIG_DIR = REPO_ROOT / "figures/interactive_rollouts"
REPORT_PATH = REPO_ROOT / "reports/2026-12-30-interactive-rollout-mingram-ocr-eval.json"

SWF_TARGETS: tuple[str, ...] = (
    "storyfiles/hs2/02791/02791.swf",
    "storyfiles/hs2/03318/03318.swf",
    "storyfiles/hs2/03077/03077.swf",
    "storyfiles/hs2/05424/05424.swf",
    "storyfiles/hs2/04817/04817.swf",
    "storyfiles/hs2/05031/05031.swf",
    "storyfiles/hs2/01940/01940.swf",
)

DANCESTORS_AND_HIDDEN: tuple[str, ...] = (
    "KANKRI", "MITUNA", "LATULA", "PORRIM", "KURLOZ",
    "MEULIN", "CRONUS", "HORUSS", "RUFIOH", "DAMARA",
    "ARANEA", "MEENAH", "SQUAREWAVE", "SAWTOOTH",
)

QUIRK_PROBES: dict[str, str] = {
    "KANKRI": "KANKRI: Trigger warning: unpaved narrative privilege, 9bviously 6eing problematic.",
    "MITUNA": "MITUNA: 7H15 15 C0MP7373 8U775H17 K4NKR1 H37P M3!",
    "LATULA": "LATULA: h3y m1tun4! th4t w4s t0t4lly r4d1c4l g4m3r g1rl styl3 >:]",
    "PORRIM": "PORRIM: Kankri, please sto+p lecturing everyo+ne abo+ut trigger warnings.",
    "MEULIN": "MEULIN: (=｀ω´=) OH MOG KURLOZ LOOK AT THIS OTP SHIP!!!",
    "CRONUS": "CRONUS: hey baby, my wvizardly nautical magic is humwvuckin unbeatable.",
    "HORUSS": "HORUSS: 8=D < Nay, Rufioh, my muscular equestrian spirit is 100% STRONG!",
    "RUFIOH": "RUFIOH: hey doll, bangarang! horuss and damara were talking in theajam.",
    "DAMARA": "DAMARA: 私の名前はダマラです。ルーフィオはひどいです。",
    "KURLOZ": "KURLOZ: :o) HONK HONK MOTHERFUCKER :o)",
    "MINISTRIFE_VRISKA": "Oh, I see. It's the Peixes wanna8e. So you're the one raising this army. That's hilarious.",
    "ALTERNIABOUND_KARKAT": "You are now Past Karkat. You are pretty much freaking the fuck out.",
}


def _load_font(px: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for cand in ("/System/Library/Fonts/Menlo.ttc", "/System/Library/Fonts/Supplemental/Courier New Bold.ttf"):
        if Path(cand).is_file():
            return ImageFont.truetype(cand, px)
    return ImageFont.load_default()


def _format_action_short(act) -> str:
    keys = "+".join(HID_CODE_TO_NAME.get(k, f"0x{k:02x}") for k in act.keys_down)
    btn = "LClick" if (act.buttons_down & 1) else ""
    mv = f"d=({act.dx:+d},{act.dy:+d})" if (act.dx or act.dy) else ""
    parts = [f"dt={act.dt_ms}ms"]
    if keys:
        parts.append(keys)
    if btn:
        parts.append(f"{btn}@({act.x},{act.y})")
    elif mv:
        parts.append(mv)
    if act.affordance_label:
        parts.append(act.affordance_label[:26])
    return " | ".join(parts)


def _save_rollout_sheet(cap, dec, out_path: Path, catalog: tuple[str, ...] = ()) -> dict[str, object]:
    """Render an inspection sheet comparing raw stage frames vs. decoded CU01 stage frames + grounded text + OCR."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_frames = [(i, ep.stage_rgb_u8[0], ep.action, ep.surfaced_text) for i, ep in enumerate(cap.epochs) if ep.stage_rgb_u8 is not None]
    n_dec = int(dec.stage_frames_u8.shape[0]) if dec.stage_frames_u8.ndim == 4 else 0
    n_avail = min(len(raw_frames), n_dec)
    n_pairs = min(4, n_avail)
    if n_pairs == 0:
        return {"saved": False, "ocr_preview": ""}
    # Prefer sampling distinct text-bearing frames alongside graphic frames when present
    txt_ords = [k for k in range(n_avail) if raw_frames[k][3].strip()]
    if 0 < len(txt_ords) < n_avail and n_pairs >= 3:
        chosen: list[int] = [0]
        for ti in txt_ords:
            if ti not in chosen and all(raw_frames[ti][3] != raw_frames[c][3] for c in chosen):
                chosen.append(ti)
            if len(chosen) >= n_pairs:
                break
        for k in range(n_pairs):
            if len(chosen) >= n_pairs:
                break
            cand_i = round(k * (n_avail - 1) / max(1, n_pairs - 1))
            if cand_i not in chosen:
                chosen.append(cand_i)
        idxs = sorted(chosen[:n_pairs])
    else:
        idxs = sorted({round(k * (n_avail - 1) / max(1, n_pairs - 1)) for k in range(n_pairs)})
    f_hdr = _load_font(15)
    f_sub = _load_font(12)

    tw, th = 440, 305
    pad = 16
    row_h = th + 88
    sheet_w = pad * 3 + tw * 2
    sheet_h = 54 + len(idxs) * row_h + pad
    sheet = Image.new("RGB", (sheet_w, sheet_h), (18, 20, 26))
    draw = ImageDraw.Draw(sheet)
    hdr_txt = (
        f"CU01 Egocentric Rollout: {cap.source_id} ({cap.engine}) | "
        f"v_ticks={cap.virtual_ticks} in {cap.wall_elapsed_s:.2f}s | wire={len(cap.wire):,} B"
    )
    draw.text((pad, 16), hdr_txt, fill=(235, 240, 250), font=f_hdr)

    ocr_samples: list[str] = []
    for r_i, f_ord in enumerate(idxs):
        ep_i, raw_t, act, s_txt = raw_frames[f_ord]
        dec_t = dec.stage_frames_u8[f_ord]
        y0 = 54 + r_i * row_h
        raw_im = Image.frombytes("RGB", (int(raw_t.shape[1]), int(raw_t.shape[0])), bytes(bytearray(raw_t.contiguous().view(-1).tolist())))
        dec_im = Image.frombytes("RGB", (int(dec_t.shape[1]), int(dec_t.shape[0])), bytes(bytearray(dec_t.contiguous().view(-1).tolist())))
        sheet.paste(raw_im.resize((tw, th), Image.Resampling.NEAREST), (pad, y0))
        sheet.paste(dec_im.resize((tw, th), Image.Resampling.NEAREST), (pad * 2 + tw, y0))
        _, dec_ocr_lines = ground_stage_text_to_image(dec_t, catalog)
        ocr_txt = " ".join(" ".join(ln.split()) for ln in dec_ocr_lines)
        if ocr_txt:
            ocr_samples.append(ocr_txt[:140])
        draw.text((pad, y0 + th + 6), f"Epoch #{ep_i} Raw (f={cap.epochs[ep_i].frame_ordinal}) | {_format_action_short(act)[:40]}", fill=(150, 220, 255), font=f_sub)
        draw.text((pad * 2 + tw, y0 + th + 6), "Decoded CU01 Mild-OCR Stage (2x2 Haar, max_band=1)", fill=(160, 245, 180), font=f_sub)
        surf_1 = " ".join(s_txt.split())[:52]
        draw.text((pad, y0 + th + 26), f"Surfaced: {surf_1 or '(graphic stage - no text)'}", fill=(220, 220, 230), font=f_sub)
        draw.text((pad * 2 + tw, y0 + th + 26), f"Vision OCR: {ocr_txt[:52] or '(graphic stage - no text)'}", fill=(255, 220, 150), font=f_sub)

    sheet.save(out_path)
    return {"saved": True, "figure": str(out_path.relative_to(REPO_ROOT)), "ocr_samples": ocr_samples}


def _count_speakers(blobs: list[bytes]) -> dict[str, int]:
    joined = b"\n".join(blobs)
    upper = joined.upper()
    return {sp: upper.count(sp.encode("ascii") + b":") + upper.count(b"@" + sp.encode("ascii") + b"_") for sp in DANCESTORS_AND_HIDDEN}


def main() -> None:
    t_start = time.perf_counter()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    ref_clod_bytes = (DEFAULT_VOCAB_DIR / "clodtok-768.ccv").read_bytes()
    ref_clod = clodtok.vocab(ref_clod_bytes)

    # 1. Corpus-wide static SWF glyph / DefineEditText / AVM dialogue audit across all 471 SWFs
    t_swf0 = time.perf_counter()
    swf_files = sorted(PACK_ROOT.rglob("*.swf"))
    n_swf_with_text = 0
    total_static_lines = total_edit_lines = total_avm_lines = total_btn_targets = 0
    all_swf_text_blobs: list[bytes] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        swf_infos = list(pool.map(lambda p: extract_swf_text_and_buttons(p.read_bytes()), swf_files))
    for info in swf_infos:
        if info is None:
            continue
        total_static_lines += len(info.static_texts)
        total_edit_lines += len(info.edit_texts)
        total_avm_lines += len(info.avm_dialogue)
        total_btn_targets += len(info.button_targets)
        merged = [*info.static_texts, *info.edit_texts, *info.avm_dialogue]
        if merged:
            n_swf_with_text += 1
            all_swf_text_blobs.append("\n".join(merged).encode("utf-8", errors="replace"))
    swf_audit = {
        "total_swfs_scanned": len(swf_files),
        "swfs_with_decoded_text": n_swf_with_text,
        "define_text_glyph_runs": total_static_lines,
        "define_edit_text_fields": total_edit_lines,
        "avm_dialogue_strings": total_avm_lines,
        "placed_button_targets": total_btn_targets,
        "decoded_utf8_bytes": sum(map(len, all_swf_text_blobs)),
        "scan_elapsed_s": round(time.perf_counter() - t_swf0, 3),
    }
    print(f"[1/4] 471-SWF text & affordance decode: {swf_audit}")

    # 2. Faster-than-realtime headless egocentric rollouts (Openbound HTML5 Sburb + 7 Ruffle SWFs)
    rollout_records: list[dict[str, object]] = []
    rollout_wires: list[bytes] = []
    rollout_names: list[str] = []
    rollout_text_blobs: list[bytes] = []

    with HeadlessInteractiveSession(PACK_ROOT) as sess:
        for ob_entry in OPENBOUND_ENTRIES:
            cap = rollout_sburb_walkaround(
                sess, ob_entry, max_dialogs=64, max_dialog_boxes=220,
                capture_wh=(650, 450), cu01_cfg=MILD_OCR_CU01_CONFIG,
            )
            dec = decode_cu01_rollout_closure(cap.wire)
            dec_half = decode_cu01_rollout_closure(cap.wire, through=len(cap.wire) // 2)
            ids_b, sc_b, p_tok = clodtok.encode_to_ids_with_scopes(cap.wire, ref_clod, release_byte=cap.prompt_cut)
            restored = clodtok.detokenize_ids(ids_b, ref_clod)
            raw_px_b = sum(int(e.stage_rgb_u8.numel()) for e in cap.epochs if e.stage_rgb_u8 is not None)
            rt_s = cap.virtual_ticks / max(1.0, cap.fps)
            fig_info = _save_rollout_sheet(cap, dec, FIG_DIR / f"sburb_{cap.source_id}_rollout.png")
            g_audit = audit_stage_text_grounding(cap.epochs)
            if dec.surfaced_text:
                rollout_text_blobs.append(dec.surfaced_text.encode("utf-8"))
            rollout_wires.append(cap.wire)
            rollout_names.append(f"sburb_{cap.source_id}.cca3")
            rec = {
                "source_id": cap.source_id,
                "engine": cap.engine,
                "entry": ob_entry,
                "epochs": len(cap.epochs),
                "captured_stage_frames": int(dec.stage_frames_u8.shape[0]) if dec.stage_frames_u8.ndim == 4 else 0,
                "virtual_ticks": cap.virtual_ticks,
                "virtual_realtime_s": round(rt_s, 2),
                "wall_elapsed_s": cap.wall_elapsed_s,
                "speedup_vs_realtime": round(rt_s / max(0.001, cap.wall_elapsed_s), 2),
                "raw_stage_bytes": raw_px_b,
                "cu01_wire_bytes": len(cap.wire),
                "compression_vs_raw_stage": round(raw_px_b / max(1, len(cap.wire)), 2),
                "clodtok_768_tokens": len(ids_b) // 2,
                "prompt_visual_action_tokens": p_tok,
                "id_roundtrip_exact": bool(restored.strict_valid and restored.wire == cap.wire),
                "actions_decoded_exact": len(dec.actions) == len(cap.epochs),
                "kinematics_chirplet_shape": list(dec.kinematics_ts.shape),
                "half_prefix_frames_recovered": int(dec_half.stage_frames_u8.shape[0]) if dec_half.stage_frames_u8.ndim == 4 else 0,
                "rooms_visited": list(cap.rooms_visited),
                "speakers_seen": list(cap.speakers_seen),
                "surfaced_text_bytes": len(dec.surfaced_text.encode("utf-8")),
                "visual_grounding": g_audit._asdict(),
                **fig_info,
            }
            rollout_records.append(rec)
            print(f"  [Sburb] {cap.source_id}: epochs={rec['epochs']}, frames={rec['captured_stage_frames']}, "
                  f"unbacked={g_audit.unbacked_text_epochs}, halluc={g_audit.hallucinated_on_blank_epochs}, "
                  f"missed={g_audit.missed_visible_text_epochs}, sim={g_audit.mean_visual_text_agreement:.3f}, speakers={rec['speakers_seen']}")

        for swf_rel in SWF_TARGETS:
            t_info = extract_swf_text_and_buttons((PACK_ROOT / swf_rel).read_bytes())
            t_cat = tuple([*(t_info.static_texts if t_info else ()), *(t_info.edit_texts if t_info else ()), *(t_info.avm_dialogue if t_info else ())])
            cap = rollout_swf_interactive(
                sess, swf_rel, max_decisions=20, ticks_per_burst=120, cu01_cfg=MILD_OCR_CU01_CONFIG,
            )
            dec = decode_cu01_rollout_closure(cap.wire)
            dec_half = decode_cu01_rollout_closure(cap.wire, through=len(cap.wire) // 2)
            ids_b, sc_b, p_tok = clodtok.encode_to_ids_with_scopes(cap.wire, ref_clod, release_byte=cap.prompt_cut)
            restored = clodtok.detokenize_ids(ids_b, ref_clod)
            raw_px_b = sum(int(e.stage_rgb_u8.numel()) for e in cap.epochs if e.stage_rgb_u8 is not None)
            rt_s = cap.virtual_ticks / max(1.0, cap.fps)
            fig_info = _save_rollout_sheet(cap, dec, FIG_DIR / f"swf_{cap.source_id}_rollout.png", catalog=t_cat)
            g_audit = audit_stage_text_grounding(cap.epochs, t_cat)
            if dec.surfaced_text:
                rollout_text_blobs.append(dec.surfaced_text.encode("utf-8"))
            rollout_wires.append(cap.wire)
            rollout_names.append(f"swf_{cap.source_id}.cca3")
            rec = {
                "source_id": cap.source_id,
                "engine": cap.engine,
                "entry": swf_rel,
                "epochs": len(cap.epochs),
                "captured_stage_frames": int(dec.stage_frames_u8.shape[0]) if dec.stage_frames_u8.ndim == 4 else 0,
                "virtual_ticks": cap.virtual_ticks,
                "virtual_realtime_s": round(rt_s, 2),
                "wall_elapsed_s": cap.wall_elapsed_s,
                "speedup_vs_realtime": round(rt_s / max(0.001, cap.wall_elapsed_s), 2),
                "raw_stage_bytes": raw_px_b,
                "cu01_wire_bytes": len(cap.wire),
                "compression_vs_raw_stage": round(raw_px_b / max(1, len(cap.wire)), 2),
                "clodtok_768_tokens": len(ids_b) // 2,
                "prompt_visual_action_tokens": p_tok,
                "id_roundtrip_exact": bool(restored.strict_valid and restored.wire == cap.wire),
                "actions_decoded_exact": len(dec.actions) == len(cap.epochs),
                "kinematics_chirplet_shape": list(dec.kinematics_ts.shape),
                "half_prefix_frames_recovered": int(dec_half.stage_frames_u8.shape[0]) if dec_half.stage_frames_u8.ndim == 4 else 0,
                "timeline_progress": list(cap.rooms_visited),
                "speakers_seen": list(cap.speakers_seen),
                "surfaced_text_bytes": len(dec.surfaced_text.encode("utf-8")),
                "visual_grounding": g_audit._asdict(),
                **fig_info,
            }
            rollout_records.append(rec)
            print(f"  [Ruffle SWF] {cap.source_id}: epochs={rec['epochs']}, frames={rec['captured_stage_frames']}, "
                  f"present={g_audit.text_present_epochs}, absent={g_audit.text_absent_epochs}, "
                  f"unbacked={g_audit.unbacked_text_epochs}, halluc={g_audit.hallucinated_on_blank_epochs}, "
                  f"missed={g_audit.missed_visible_text_epochs}, sim={g_audit.mean_visual_text_agreement:.3f}, text_B={rec['surfaced_text_bytes']}")

    # 3. Character & writing-quirk bias experiment: fit mingram-768 and clodtok-768 with vs. without interactive rollouts
    views, _ = load_uhc_views_and_assets(PACK_ROOT)
    mspa_markup = views["markup"]
    game_xml_blobs = views["game"]
    swf_text_blobs = views["swf_text"]

    mspa_speaker_counts = _count_speakers(mspa_markup)
    rollout_speaker_counts = _count_speakers(rollout_text_blobs)
    full_interactive_speaker_counts = _count_speakers(mspa_markup + rollout_text_blobs + game_xml_blobs + swf_text_blobs)

    # Subsample 256 mspa pages (stride across all acts) vs 256 mspa pages + interactive dialogue + CU01 rollouts
    stride = max(1, len(mspa_markup) // 256)
    mspa_sample_wires = [ccctok.tokenize(b, kind_tag=int.from_bytes(b"TEXT", "little")) for b in mspa_markup[::stride][:256]]
    sburb_xml_blobs = [b for b in game_xml_blobs if b"<sburb" in b[:256] or b"<dialog" in b[:512] or b"@" in b[:1024]]
    interactive_text_wires = [
        ccctok.tokenize(b, kind_tag=int.from_bytes(b"TEXT", "little"))
        for b in (rollout_text_blobs + sburb_xml_blobs + swf_text_blobs[:64])
    ]

    v_cfg = clodtok.VocabTrainConfig(vocab_size=768, max_piece_len=16, overshoot=1.5, em_iters=2, min_pair_freq=3)
    fit_comparison: dict[str, object] = {}
    probe_wires = {k: ccctok.tokenize(v.encode("utf-8"), kind_tag=int.from_bytes(b"TEXT", "little")) for k, v in QUIRK_PROBES.items()}
    name_probes = {nm: ccctok.tokenize(f"{nm}: {nm.title()} ".encode("utf-8"), kind_tag=int.from_bytes(b"TEXT", "little")) for nm in DANCESTORS_AND_HIDDEN}

    for method_id, m_label in ((2, "mingram_768"), (3, "clodtok_768")):
        t_fit0 = time.perf_counter()
        art_blind = clodtok.fit_joint([mspa_sample_wires], [1.0], config=v_cfg, method=method_id, name=f"{m_label}_mspa_only")
        art_ego = clodtok.fit_joint(
            [mspa_sample_wires, interactive_text_wires, rollout_wires[:4]],
            [0.45, 0.45, 0.10],
            config=v_cfg, method=method_id, name=f"{m_label}_with_rollouts",
        )
        fit_dt = round(time.perf_counter() - t_fit0, 3)
        vb_blind = clodtok.vocab(art_blind.ccv1_bytes)
        vb_ego = clodtok.vocab(art_ego.ccv1_bytes)

        quirk_toks_blind = {k: len(clodtok.encode_ids(w, vb_blind)) // 2 for k, w in probe_wires.items()}
        quirk_toks_ego = {k: len(clodtok.encode_ids(w, vb_ego)) // 2 for k, w in probe_wires.items()}
        name_toks_blind = {k: len(clodtok.encode_ids(w, vb_blind)) // 2 for k, w in name_probes.items()}
        name_toks_ego = {k: len(clodtok.encode_ids(w, vb_ego)) // 2 for k, w in name_probes.items()}

        fit_comparison[m_label] = {
            "quirk_probe_tokens_mspa_only": quirk_toks_blind,
            "quirk_probe_tokens_with_rollouts": quirk_toks_ego,
            "quirk_total_tokens_mspa_only": sum(quirk_toks_blind.values()),
            "quirk_total_tokens_with_rollouts": sum(quirk_toks_ego.values()),
            "quirk_token_reduction_pct": round(100.0 * (1.0 - sum(quirk_toks_ego.values()) / max(1, sum(quirk_toks_blind.values()))), 2),
            "dancestor_name_tokens_mspa_only": name_toks_blind,
            "dancestor_name_tokens_with_rollouts": name_toks_ego,
            "dancestor_name_total_mspa_only": sum(name_toks_blind.values()),
            "dancestor_name_total_with_rollouts": sum(name_toks_ego.values()),
            "fit_elapsed_s": fit_dt,
        }
        print(f"[3/4] {m_label} ({fit_dt}s): quirk tokens {sum(quirk_toks_blind.values())} -> {sum(quirk_toks_ego.values())} "
              f"(-{fit_comparison[m_label]['quirk_token_reduction_pct']}%), "
              f"dancestor names {sum(name_toks_blind.values())} -> {sum(name_toks_ego.values())}")

    # 4. Live multimodal (PGIM_4x4 <-> TEXT) still-page OCR bootstrapping + Parquet CU01 rollout curriculum & 24-head Engram keys
    with tempfile.TemporaryDirectory(prefix="cca_ego_parquet_") as tmp_pq:
        pq_path = Path(tmp_pq) / "egocentric_rollouts.parquet"
        pq_bytes = encode_parquet_columns({
            "name": [nm.encode("utf-8") for nm in rollout_names],
            "mime": [b"application/x-cca3-cu01" for _ in rollout_names],
            "octets": rollout_wires,
        })
        pq_path.write_bytes(pq_bytes)

        toml_cfg = f"""
title = "Homestuck Multimodal Page-OCR + Egocentric CU01 Rollouts"

[vocab]
vocab_size = 768

[curriculum]
seed = 42
webtext_weight = 0.0
multimodal_weight = 1.0
webtext_chat_weight = 0.0
multimodal_beam_weight = 1.0
holdout_mod = 5

[[sources]]
name = "hs_still_pages_4x4_ocr"
kind = "homestuck_pages"
arm = "multimodal"
weight = 0.6
archive_dir = {json.dumps(str(PACK_ROOT))}
modalities = ["page_ocr", "chat", "image"]

[[sources]]
name = "hs_egocentric_cu01_rollouts"
kind = "parquet"
arm = "multimodal"
weight = 0.4
paths = [{json.dumps(str(pq_path))}]
modalities = ["computer_use", "chat"]
"""
        loader = LiveCorpusLoader.from_toml_text(toml_cfg, vocab_dir=DEFAULT_VOCAB_DIR, vocab_name="clodtok", prefetch=2)
        pretrain_docs = [loader.draw(i, split="train", is_chat=False) for i in range(12)]
        chat_ocr_docs = [loader.draw(i, split="train", is_chat=True) for i in range(12)]

        exact_roundtrips = 0
        prompt_prefix_valid = 0
        engram_total_positions = 0
        nonzero_enclosure_heads = 0
        nonzero_mixed_heads = 0

        for doc in (*pretrain_docs, *chat_ocr_docs):
            ib = memoryview(doc.ids_u16).cast("B").tobytes()
            sb = memoryview(doc.scopes_u16).cast("B").tobytes()
            rest = clodtok.detokenize_ids(ib, loader.vocab)
            if rest.strict_valid and clodtok.encode_ids(rest, loader.vocab) == ib:
                exact_roundtrips += 1
            if doc.is_chat and 0 < doc.prompt_tok_len < len(doc.ids_u16):
                tr = clodtok.id_transducer(loader.vocab)
                tr.push_ids(ib[:2 * doc.prompt_tok_len])
                snap = tr.snapshot()
                children = [k for k, e in enumerate(rest.enclosures) if k > 0 and e.parent == 0]
                sel = [k for k in children if rest.enclosures[k].wire_hi <= len(snap.wire)]
                if 0 < len(sel) < len(children):
                    prompt_prefix_valid += 1
            ek = clodtok.engram_extract_keys(ib, sb, num_buckets=65536)
            n_pos = len(ib) // 2
            engram_total_positions += n_pos
            e_arr = torch.frombuffer(bytearray(ek.enclosure_keys), dtype=torch.int64).view(n_pos, 8)
            m_arr = torch.frombuffer(bytearray(ek.mixed_keys), dtype=torch.int64).view(n_pos, 4)
            nonzero_enclosure_heads += int((e_arr != 0).any(dim=1).sum().item())
            nonzero_mixed_heads += int((m_arr != 0).any(dim=1).sum().item())

        batch = next(loader.iter_windows(0, 0, 1, batch_size=4, seq_len=512, split="train", is_chat=True))
        curriculum_summary = {
            "pretrain_draws": len(pretrain_docs),
            "chat_visual_to_text_draws": len(chat_ocr_docs),
            "modalities_drawn": sorted({d.modality for d in (*pretrain_docs, *chat_ocr_docs)}),
            "sources_drawn": sorted({d.source for d in (*pretrain_docs, *chat_ocr_docs)}),
            "exact_id_roundtrips": f"{exact_roundtrips}/{len(pretrain_docs) + len(chat_ocr_docs)}",
            "chat_visual_prefix_cuts_valid": f"{prompt_prefix_valid}/{len(chat_ocr_docs)}",
            "engram_24head_positions": engram_total_positions,
            "engram_active_enclosure_positions": nonzero_enclosure_heads,
            "engram_active_mixed_positions": nonzero_mixed_heads,
            "packed_window_valid_tokens": batch.valid_tokens,
            "deep_mild_ocr_page_config": DEEP_MILD_OCR_PAGE_CONFIG._asdict(),
        }
        print(f"[4/4] Live multimodal curriculum & 24-head Engram verification: {curriculum_summary}")

    g_list = [r["visual_grounding"] for r in rollout_records]
    grounding_summary = {
        "total_rollouts": len(g_list),
        "total_image_epochs": sum(int(g["image_epochs"]) for g in g_list),
        "total_text_present_epochs": sum(int(g["text_present_epochs"]) for g in g_list),
        "total_text_absent_epochs": sum(int(g["text_absent_epochs"]) for g in g_list),
        "total_unbacked_text_epochs": sum(int(g["unbacked_text_epochs"]) for g in g_list),
        "total_hallucinated_on_blank_epochs": sum(int(g["hallucinated_on_blank_epochs"]) for g in g_list),
        "total_missed_visible_text_epochs": sum(int(g["missed_visible_text_epochs"]) for g in g_list),
        "mean_visual_text_agreement": round(
            sum(float(g["mean_visual_text_agreement"]) for g in g_list) / max(1, len(g_list)), 6,
        ),
    }

    report = {
        "schema": "cca_interactive_rollout_mingram_ocr_eval_v2",
        "elapsed_total_s": round(time.perf_counter() - t_start, 3),
        "max_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 1),
        "swf_471_static_text_and_button_audit": swf_audit,
        "visual_grounding_summary": grounding_summary,
        "speaker_occurrence_audit": {
            "mspa_json_only": mspa_speaker_counts,
            "live_egocentric_rollout_sample": rollout_speaker_counts,
            "full_mspa_plus_interactive_and_swf": full_interactive_speaker_counts,
        },
        "egocentric_rollouts": rollout_records,
        "vocabulary_bias_comparison": fit_comparison,
        "live_multimodal_curriculum_and_engrams": curriculum_summary,
    }
    write_json_atomic(REPORT_PATH, report, indent=2)
    print(f"Saved report -> {REPORT_PATH}")


if __name__ == "__main__":
    main()
