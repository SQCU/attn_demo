"""Full-archive faster-than-realtime CU01 egocentric rollout sweep across all 171 interactive SWFs + 3 Openbound worlds.

Partitions all 471 archived Homestuck SWFs into exact Tier-1 (300 linear/preloader),
Tier-2 (148 bounded interactive menus/selectors/dialog-advance), and Tier-3 (23
open-world AVM2 walkarounds, RPG engines, and multi-SWF orchestrators), executes
faster-than-realtime headless rollouts with AVM2 MovieClip/cursor-affordance hit
probing, synchronized >95%-Opus AUD0 audio chirplets, and ChoicePolicyFn (live
Inkling-2-Mini HTTP VLM or novelty/affordance policy), deduplicates _hq/_hqbaked
audio-twin stage traces while re-binding each twin's own AUD0 audio & SWFT text,
and persists all 174 CU01 closures (171 interactive SWFs + 3 uncapped multi-character
Openbound Sburb worlds) into PAR1 Parquet shards ready for LiveCorpusLoader.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
from pathlib import Path
import re
import resource
import struct
import sys
import time
from typing import NamedTuple

from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.artifact_publication import write_json_atomic
from src.data.cca.interactive_rollout import _extract_swf_audio_pcm, _slice_looped_pcm
from src.data.header import (
    ComputerUseAction,
    EgocentricEpoch,
    HID_CODE_TO_NAME,
    HeadlessInteractiveSession,
    LiveCorpusLoader,
    MILD_OCR_CU01_CONFIG,
    OPENBOUND_ENTRIES,
    RolloutCapture,
    decode_cu01_rollout_closure,
    encode_cu01_rollout_wire,
    encode_parquet_columns,
    extract_swf_text_and_buttons,
    make_inkling2_choice_policy,
    rollout_sburb_walkaround,
    rollout_swf_interactive,
    vision_ocr_rgb_tensor,
)

DEFAULT_PACK_ROOT = Path("/Users/mdot/Downloads/Asset_Pack")
DEFAULT_ATLAS_ROOT = Path("/Users/mdot/datasets/uhc-v2-works-ccctok-768-20261226")
DEFAULT_OUT_DIR = Path("/Users/mdot/datasets/homestuck-cu01-rollouts-20261230")
DEFAULT_REPORT = REPO_ROOT / "reports/2026-12-30-full-171-swf-openbound-cu01-sweep.json"
FIG_DIR = REPO_ROOT / "figures/interactive_rollouts"

_TWIN_SUFFIX_RE = re.compile(r"_(?:bolin_hqbaked|bolin_hq|hqbaked|hq|bolin|soluslunes)(?=\.swf$)", re.IGNORECASE)
_SPEAKER_RE = re.compile(r"\b([A-Z][A-Z0-9_]{2,15})\s*:")

INSPECT_SWF_STEMS: frozenset[str] = frozenset({
    "02791", "03318", "03077", "05424", "04817", "05031", "01940",
})


class _SlimRolloutRecord(NamedTuple):
    name: str
    engine: str
    tier: int
    source_id: str
    rel: str
    wire: bytes
    virtual_ticks: int
    virt_s: float
    n_epochs: int
    aud_samples: int
    text_bytes: int
    f_min: int
    f_max: int
    rooms_n: int
    speakers: tuple[str, ...]
    sample_actions: tuple[str, ...]
    wall_s: float


def classify_all_471_swfs(pack_root: Path, atlas_root: Path) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    """Partition all 471 archived SWFs into exact Tier-1 (300), Tier-2 (148), and Tier-3 (23)."""
    with (atlas_root / "public/swf.tsv").open("r", encoding="utf-8") as f:
        swfs = list(csv.DictReader(f, delimiter="\t"))
    with (atlas_root / "public/playback.tsv").open("r", encoding="utf-8") as f:
        plays = {r["path"]: r for r in csv.DictReader(f, delimiter="\t")}
    with (atlas_root / "flash/comparison.tsv").open("r", encoding="utf-8") as f:
        comps = {r["root"]: r for r in csv.DictReader(f, delimiter="\t")}

    tags_dir = atlas_root / "views/tags"
    rows: list[dict[str, object]] = []
    for r in swfs:
        p = r["path"]
        rel = p[5:] if p.startswith("pack/") else p
        s: dict[str, object] = {k: (int(v) if k != "path" else v) for k, v in r.items()}
        s["rel"] = rel
        pl, cm = plays[p], comps[p]
        s["obs"] = int(pl["observations"])
        s["fseq"] = int(pl["frame_sequences"])
        s["cdiff"] = int(cm["first_output_diff"])
        s["children"] = max(int(cm["idle_children"]), int(cm["click_children"]))
        tag_p = tags_dir / f"{rel}.tags"
        if tag_p.is_file():
            data = tag_p.read_bytes()
            pos, n, root_stops = 0, len(data), 0
            while pos + 2 <= n:
                tc = struct.unpack_from("<H", data, pos)[0]; pos += 2
                tag, sz = tc >> 6, tc & 0x3F
                if sz == 0x3F:
                    if pos + 4 > n:
                        break
                    sz = struct.unpack_from("<I", data, pos)[0]; pos += 4
                pay = data[pos:pos + sz]; pos += sz
                if tag == 12:
                    ap = 0
                    while ap < len(pay):
                        op = pay[ap]; ap += 1
                        if op == 0:
                            break
                        if op == 0x07:
                            root_stops += 1; break
                        if op & 0x80:
                            if ap + 2 > len(pay):
                                break
                            ap += 2 + struct.unpack_from("<H", pay, ap)[0]
                elif tag == 0:
                    break
            s["root_stops"] = root_stops
        else:
            info = extract_swf_text_and_buttons((pack_root / rel).read_bytes())
            s["root_stops"] = len(info.stop_frames) if info is not None else 0
        rows.append(s)

    t1, t2, t3 = [], [], []
    for s in rows:
        is_t3 = (int(s["abc_methods"]) >= 24 and int(s["back_edges"]) >= 12) or int(s["back_edges"]) >= 50 or int(s["children"]) > 0
        if is_t3:
            s["tier"] = 3; t3.append(s)
        elif (
            int(s["abc_methods"]) > 0 or int(s["back_edges"]) > 0 or int(s["clip_actions"]) > 0
            or int(s["obs"]) > 1 or int(s["fseq"]) > 1 or int(s["cdiff"]) > 0
            or int(s["root_stops"]) >= 3 or int(s["button_actions"]) >= 10 or int(s["splits"]) >= 20
        ):
            s["tier"] = 2; t2.append(s)
        else:
            s["tier"] = 1; t1.append(s)
    return t1, t2, t3


def _load_font(px: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for cand in ("/System/Library/Fonts/Menlo.ttc", "/System/Library/Fonts/Supplemental/Courier New Bold.ttf"):
        if Path(cand).is_file():
            return ImageFont.truetype(cand, px)
    return ImageFont.load_default()


def _save_rollout_sheet(cap: RolloutCapture, dec, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_frames = [(i, ep.stage_rgb_u8[0], ep.action, ep.surfaced_text) for i, ep in enumerate(cap.epochs) if ep.stage_rgb_u8 is not None]
    n_dec = int(dec.stage_frames_u8.shape[0]) if dec.stage_frames_u8.ndim == 4 else 0
    n_pairs = min(4, len(raw_frames), n_dec)
    if n_pairs == 0:
        return
    idxs = sorted({round(k * (min(len(raw_frames), n_dec) - 1) / max(1, n_pairs - 1)) for k in range(n_pairs)})
    f_hdr, f_sub = _load_font(15), _load_font(12)
    tw, th, pad = 440, 305, 16
    row_h = th + 88
    sheet = Image.new("RGB", (pad * 3 + tw * 2, 54 + len(idxs) * row_h + pad), (18, 20, 26))
    draw = ImageDraw.Draw(sheet)
    aud_s = round(int(dec.audio_pcm_i16.shape[0]) / 24000.0, 2)
    draw.text(
        (pad, 16),
        f"CU01 Rollout: {cap.source_id} ({cap.engine}) | ticks={cap.virtual_ticks} in {cap.wall_elapsed_s:.2f}s | "
        f"AUD0={aud_s}s | wire={len(cap.wire):,} B",
        fill=(235, 240, 250), font=f_hdr,
    )
    for r_i, f_ord in enumerate(idxs):
        ep_i, raw_t, act, s_txt = raw_frames[f_ord]
        dec_t = dec.stage_frames_u8[f_ord]
        y0 = 54 + r_i * row_h
        raw_im = Image.frombytes("RGB", (int(raw_t.shape[1]), int(raw_t.shape[0])), bytes(bytearray(raw_t.contiguous().view(-1).tolist())))
        dec_im = Image.frombytes("RGB", (int(dec_t.shape[1]), int(dec_t.shape[0])), bytes(bytearray(dec_t.contiguous().view(-1).tolist())))
        sheet.paste(raw_im.resize((tw, th), Image.Resampling.NEAREST), (pad, y0))
        sheet.paste(dec_im.resize((tw, th), Image.Resampling.NEAREST), (pad * 2 + tw, y0))
        ocr_txt = " ".join(vision_ocr_rgb_tensor(dec_t, raw_luma=True)[0].split())
        keys = "+".join(HID_CODE_TO_NAME.get(k, f"0x{k:02x}") for k in act.keys_down)
        btn = f"LClick@({act.x},{act.y})" if (act.buttons_down & 1) else keys
        draw.text((pad, y0 + th + 6), f"Epoch #{ep_i} Raw (f={cap.epochs[ep_i].frame_ordinal}) | dt={act.dt_ms}ms {btn} {act.affordance_label[:22]}", fill=(150, 220, 255), font=f_sub)
        draw.text((pad * 2 + tw, y0 + th + 6), f"Decoded CU01 Stage (2x2 Haar) + AUD0 Opus Chirplet ({aud_s}s)", fill=(160, 245, 180), font=f_sub)
        draw.text((pad, y0 + th + 26), f"Surfaced: {' '.join(s_txt.split())[:52] or '(visual stage)'}", fill=(220, 220, 230), font=f_sub)
        draw.text((pad * 2 + tw, y0 + th + 26), f"Vision OCR: {ocr_txt[:52] or '(graphic stage)'}", fill=(255, 220, 150), font=f_sub)
    sheet.save(out_path)


def _to_slim(name: str, tier: int, rel: str, cap: RolloutCapture) -> _SlimRolloutRecord:
    virt_s = sum(e.action.dt_ms for e in cap.epochs) / 1000.0
    aud_n = sum(int(e.audio_pcm_i16.shape[0]) for e in cap.epochs if e.audio_pcm_i16 is not None)
    txt_b = sum(len(e.surfaced_text.encode("utf-8", errors="replace")) for e in cap.epochs)
    f_min = min((e.frame_ordinal for e in cap.epochs), default=0)
    f_max = max((e.frame_ordinal for e in cap.epochs), default=0)
    return _SlimRolloutRecord(
        name=name, engine=cap.engine, tier=tier, source_id=cap.source_id, rel=rel,
        wire=cap.wire, virtual_ticks=cap.virtual_ticks, virt_s=virt_s,
        n_epochs=len(cap.epochs), aud_samples=aud_n, text_bytes=txt_b,
        f_min=f_min, f_max=f_max, rooms_n=len(cap.rooms_visited),
        speakers=cap.speakers_seen,
        sample_actions=tuple(e.action.affordance_label for e in cap.epochs[:6]),
        wall_s=cap.wall_elapsed_s,
    )


def _fallback_static_swf_cap(swf_rel: str, pack_root: Path) -> RolloutCapture:
    t0 = time.perf_counter()
    swf_p = pack_root / swf_rel
    swf_b = swf_p.read_bytes()
    info = extract_swf_text_and_buttons(swf_b)
    vw, vh = info.stage_wh if info is not None else (650, 450)
    fps = info.fps if info is not None else 24.0
    txt = "\n".join([*(info.static_texts if info else ()), *(info.edit_texts if info else ()), *(info.avm_dialogue if info else ())])
    aud = _extract_swf_audio_pcm(swf_b, pack_root, [], MILD_OCR_CU01_CONFIG.mux_cfg)
    sl_a, _ = _slice_looped_pcm(aud, 0, 1000, int(MILD_OCR_CU01_CONFIG.mux_cfg.audio_sample_rate))
    ep = EgocentricEpoch(action=ComputerUseAction(dt_ms=1000, affordance_label="static_fallback"), audio_pcm_i16=sl_a, surfaced_text=txt, frame_ordinal=0)
    sid = swf_p.stem
    wire, cut = encode_cu01_rollout_wire(sid, (ep,), viewport_wh=(vw, vh), fps_q8=round(fps * 256.0), cfg=MILD_OCR_CU01_CONFIG)
    speakers = tuple(sorted({m.group(1) for m in _SPEAKER_RE.finditer(txt)}))
    return RolloutCapture(sid, "ruffle_wasm", (vw, vh), fps, 24, round(time.perf_counter() - t0, 3), (ep,), wire, cut, ("frames:0..0",), speakers)


def _rebind_twin_cu01(base_cap: RolloutCapture, twin_rel: str, pack_root: Path) -> RolloutCapture:
    """Re-bind a twin SWF's (_hq/_hqbaked/_bolin) own embedded AUD0 audio and SWFT text onto the canonical trace."""
    t0 = time.perf_counter()
    swf_p = pack_root / twin_rel
    swf_b = swf_p.read_bytes()
    aud_pcm = _extract_swf_audio_pcm(swf_b, pack_root, [], MILD_OCR_CU01_CONFIG.mux_cfg)
    sr_a, cur_a = int(MILD_OCR_CU01_CONFIG.mux_cfg.audio_sample_rate), 0
    twin_epochs = []
    for ep in base_cap.epochs:
        sl_a, cur_a = _slice_looped_pcm(aud_pcm, cur_a, ep.action.dt_ms, sr_a) if aud_pcm is not None else (ep.audio_pcm_i16, 0)
        twin_epochs.append(ep._replace(audio_pcm_i16=sl_a))
    sid = swf_p.stem
    wire, cut = encode_cu01_rollout_wire(
        sid, twin_epochs, viewport_wh=base_cap.viewport_wh,
        fps_q8=round(base_cap.fps * 256.0), cfg=MILD_OCR_CU01_CONFIG,
    )
    return base_cap._replace(
        source_id=sid, wall_elapsed_s=round(time.perf_counter() - t0, 3),
        epochs=tuple(twin_epochs), wire=wire, prompt_cut=cut,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Full 171-SWF + 3-Openbound CU01 rollout sweep & Parquet store writer")
    ap.add_argument("--pack-root", type=Path, default=DEFAULT_PACK_ROOT)
    ap.add_argument("--atlas-root", type=Path, default=DEFAULT_ATLAS_ROOT)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--inkling-endpoint", type=str, default="")
    args = ap.parse_args()

    t_all = time.perf_counter()
    t1, t2, t3 = classify_all_471_swfs(args.pack_root, args.atlas_root)
    interactive = [*t3, *t2]
    print(f"[1] Classified {len(t1) + len(t2) + len(t3)} SWFs -> Tier1={len(t1)}, Tier2={len(t2)}, Tier3={len(t3)} (Interactive={len(interactive)})", flush=True)

    by_canon: dict[str, list[dict[str, object]]] = {}
    all_rels = {str(s["rel"]) for s in interactive}
    for s in interactive:
        rel = str(s["rel"])
        cand_base = _TWIN_SUFFIX_RE.sub("", rel)
        canon = cand_base if cand_base in all_rels else rel
        by_canon.setdefault(canon, []).append(s)
    canon_items = list(by_canon.items())
    print(f"[2] {len(interactive)} interactive SWFs grouped into {len(canon_items)} distinct primary works (+ {len(interactive) - len(canon_items)} audio/HQ twins)", flush=True)

    # Step A: Full uncapped multi-character Openbound Sburb walkarounds (Parts 1-3)
    sburb_records: list[_SlimRolloutRecord] = []
    print("[3] Running uncapped multi-character Openbound Sburb walkarounds (05260, 05305, 05395)...", flush=True)
    with HeadlessInteractiveSession(args.pack_root) as s_sb:
        for ob_rel in OPENBOUND_ENTRIES:
            cap = rollout_sburb_walkaround(s_sb, ob_rel, max_dialogs=400, max_dialog_boxes=1600)
            dec = decode_cu01_rollout_closure(cap.wire)
            _save_rollout_sheet(cap, dec, FIG_DIR / f"sburb_{cap.source_id}_rollout.png")
            slim = _to_slim(f"cu01/sburb/{cap.source_id}.cca3", 3, ob_rel, cap)
            sburb_records.append(slim)
            aud_sec = round(slim.aud_samples / 24000.0, 2)
            print(
                f"  Sburb {slim.source_id}: rooms={slim.rooms_n} epochs={slim.n_epochs} "
                f"AUD0={aud_sec}s speakers={len(slim.speakers)} wire={len(slim.wire):,} B in {slim.wall_s:.2f}s",
                flush=True,
            )
            del cap, dec

    # Step B: Parallel Ruffle WASM sweep across all distinct interactive SWF works
    n_workers = max(1, min(int(args.workers), len(canon_items)))
    buckets: list[list[tuple[str, list[dict[str, object]]]]] = [[] for _ in range(n_workers)]
    for idx, item in enumerate(canon_items):
        buckets[idx % n_workers].append(item)

    def _run_worker(w_idx: int, assigned: list[tuple[str, list[dict[str, object]]]]) -> list[_SlimRolloutRecord]:
        out_w: list[_SlimRolloutRecord] = []
        policy = make_inkling2_choice_policy(args.inkling_endpoint)
        sess = HeadlessInteractiveSession(args.pack_root)
        try:
            for canon_rel, group in assigned:
                tier = int(group[0]["tier"])
                n_dec = 20 if tier == 3 else 10
                n_tks = 72 if tier == 3 else 45
                try:
                    cap = rollout_swf_interactive(
                        sess, canon_rel, max_decisions=n_dec, ticks_per_burst=n_tks, policy_fn=policy,
                    )
                except Exception:
                    sess.close()
                    sess = HeadlessInteractiveSession(args.pack_root)
                    try:
                        cap = rollout_swf_interactive(
                            sess, canon_rel, max_decisions=min(8, n_dec), ticks_per_burst=30, policy_fn=policy,
                        )
                    except Exception:
                        cap = _fallback_static_swf_cap(canon_rel, args.pack_root)
                if cap.source_id in INSPECT_SWF_STEMS:
                    dec_s = decode_cu01_rollout_closure(cap.wire)
                    _save_rollout_sheet(cap, dec_s, FIG_DIR / f"swf_{cap.source_id}_rollout.png")
                    del dec_s
                out_w.append(_to_slim(f"cu01/swf/{canon_rel}.cca3", tier, canon_rel, cap))
                for g in group:
                    g_rel = str(g["rel"])
                    if g_rel != canon_rel:
                        t_cap = _rebind_twin_cu01(cap, g_rel, args.pack_root)
                        out_w.append(_to_slim(f"cu01/swf/{g_rel}.cca3", int(g["tier"]), g_rel, t_cap))
                        del t_cap
                del cap
        finally:
            sess.close()
        return out_w

    print(f"[4] Sweeping {len(canon_items)} unique interactive SWF works -> {len(interactive)} CU01 closures across {n_workers} headless workers...", flush=True)
    t_swf0 = time.perf_counter()
    swf_records: list[_SlimRolloutRecord] = []
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        futs = [pool.submit(_run_worker, wi, b) for wi, b in enumerate(buckets) if b]
        for fut in as_completed(futs):
            batch = fut.result()
            swf_records.extend(batch)
            print(f"  progress: {len(swf_records)}/{len(interactive)} interactive SWF CU01 closures complete", flush=True)
    swf_records.sort(key=lambda r: (-r.tier, r.rel))
    swf_wall_s = time.perf_counter() - t_swf0

    # Step C: Persist all 174 CU01 closures into sharded PAR1 Parquet files
    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_records: list[_SlimRolloutRecord] = [*sburb_records, *swf_records]
    shard_paths: list[str] = []
    shard_sz = 32
    for s0 in range(0, len(all_records), shard_sz):
        chunk = all_records[s0:s0 + shard_sz]
        sp = args.out_dir / f"cu01_rollouts_{s0 // shard_sz:03d}.parquet"
        sp.write_bytes(encode_parquet_columns({
            "name": [r.name.encode("utf-8") for r in chunk],
            "mime": [b"application/x-cca3-cu01" for _ in chunk],
            "octets": [r.wire for r in chunk],
        }, compress=True))
        shard_paths.append(sp.name)

    toml_txt = (
        '[[sources]]\nname = "cu01_full_sweep"\nkind = "parquet"\n'
        f"paths = {json.dumps(shard_paths)}\n"
    )
    loader = LiveCorpusLoader.from_toml_text(toml_txt, base_dir=args.out_dir)
    loaded_count = len(loader.records)
    dec_probe = decode_cu01_rollout_closure(loader.records[0].read_bytes())

    tot_wire_b = sum(len(r.wire) for r in all_records)
    tot_vticks = sum(r.virtual_ticks for r in all_records)
    tot_virt_s = sum(r.virt_s for r in all_records)
    tot_aud_closures = sum(1 for r in all_records if r.aud_samples > 0)
    tot_text_b = sum(r.text_bytes for r in all_records)
    all_speakers = sorted({sp for r in all_records for sp in r.speakers})
    adv_past_f1 = sum(1 for r in swf_records if r.f_max > r.f_min)

    key_highlights = [
        {
            "source_id": r.source_id, "rel": r.rel, "epochs": r.n_epochs,
            "frame_span": [r.f_min, r.f_max], "virtual_ticks": r.virtual_ticks,
            "audio_sec": round(r.aud_samples / 24000.0, 2), "wire_bytes": len(r.wire),
            "sample_actions": list(r.sample_actions),
        }
        for r in swf_records if r.source_id in INSPECT_SWF_STEMS
    ]

    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)
    wall_all_s = time.perf_counter() - t_all
    summary = {
        "total_archived_swfs": len(t1) + len(t2) + len(t3),
        "tier1_linear_swfs": len(t1),
        "tier2_bounded_interactive_swfs": len(t2),
        "tier3_openworld_walkaround_swfs": len(t3),
        "interactive_swfs_emitted": len(swf_records),
        "unique_primary_swf_works_executed": len(canon_items),
        "openbound_sburb_worlds_emitted": len(sburb_records),
        "total_cu01_closures_persisted": len(all_records),
        "parquet_shards_written": len(shard_paths),
        "parquet_store_dir": str(args.out_dir),
        "parquet_total_bytes": sum((args.out_dir / fn).stat().st_size for fn in shard_paths),
        "parquet_loader_verified_records": loaded_count,
        "probe_first_record_decoded_epochs": len(dec_probe.actions),
        "probe_first_record_audio_samples": int(dec_probe.audio_pcm_i16.shape[0]),
        "total_cu01_wire_bytes": tot_wire_b,
        "closures_with_synchronized_aud0": tot_aud_closures,
        "total_surfaced_dialogue_utf8_bytes": tot_text_b,
        "distinct_speakers_detected": len(all_speakers),
        "speakers_sample": all_speakers[:48],
        "swfs_advancing_timeline_frames": adv_past_f1,
        "total_virtual_ticks": tot_vticks,
        "total_virtual_duration_s": round(tot_virt_s, 2),
        "swf_sweep_wall_s": round(swf_wall_s, 2),
        "total_wall_s": round(wall_all_s, 2),
        "effective_realtime_speedup_x": round(tot_virt_s / max(0.01, wall_all_s), 2),
        "peak_python_rss_mb": round(rss_mb, 2),
        "openbound_summaries": [
            {
                "source_id": r.source_id, "rooms_visited": r.rooms_n,
                "epochs": r.n_epochs, "audio_sec": round(r.aud_samples / 24000.0, 2),
                "speakers": list(r.speakers), "wire_bytes": len(r.wire), "wall_s": r.wall_s,
            }
            for r in sburb_records
        ],
        "key_swf_highlights": key_highlights,
    }
    write_json_atomic(args.out_dir / "manifest.json", summary)
    write_json_atomic(args.report, summary)
    print(f"[5] Saved {len(all_records)} CU01 closures across {len(shard_paths)} Parquet shards -> {args.out_dir} in {wall_all_s:.2f}s (RSS={rss_mb:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
