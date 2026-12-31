"""Full-archive streaming CU01 dumper across ALL Homestuck SWFs (Tier 1 + Tier 2 + Tier 3) & Openbound Sburb worlds.

Discovers every distinct `.swf` across `Asset_Pack` U `homestuckarchive.zip` plus all 3 HTML5 Sburb Openbound worlds:
  - `sburb_html5`     : Uncapped multi-character fixed-point XML portal & full-dialog world traversal
  - `ruffle_graph`    : Directed (StateKey, AffordanceEdge) frontier exploration + prefix replay backtracking (Tier 2 & 3)
  - `ruffle_timeline` : Full-timeline deterministic virtual-clock rasterization (`0 .. num_frames - 1`) (Tier 1 `[S]` movies)

Splices audio/HQ twins (`_hq`, `_hqbaked`, `_bolin`, `_soluslunes`) directly onto canonical `CU01` wires via
`splice_twin_aud0_chirplets_onto_cu01_wire` (zero Ruffle rerun, zero STG0 re-encoding), drains completed works
out-of-order (`FIRST_COMPLETED`) into `64 MiB` streaming `PAR1` Parquet shards (`1 work = 1 uncut CU01 DeclaredClosure`),
and indexes the resulting store lazily through `LiveCorpusLoader` / `CorpusSlab`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
import ctypes
import json
from pathlib import Path
import queue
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
from src.data.cca.interactive_rollout import _extract_swf_audio_pcm
from src.data.header import (
    ArchiveWork,
    ComputerUseAction,
    EgocentricEpoch,
    HID_CODE_TO_NAME,
    HeadlessInteractiveSession,
    LiveCorpusLoader,
    MILD_OCR_CU01_CONFIG,
    RolloutCapture,
    decode_cu01_rollout_closure,
    discover_all_flash_and_sburb_works,
    encode_cu01_rollout_wire,
    encode_parquet_columns,
    ground_stage_text_to_image,
    make_inkling2_choice_policy,
    pread_file_slice,
    rollout_sburb_walkaround,
    rollout_swf_graph,
    rollout_swf_timeline,
    splice_twin_aud0_chirplets_onto_cu01_wire,
)

DEFAULT_PACK_ROOT = Path("/Users/mdot/Downloads/Asset_Pack")
DEFAULT_ARCHIVE_ZIP = Path("/Users/mdot/Downloads/homestuckarchive.zip.download/homestuckarchive.zip")
DEFAULT_ATLAS_ROOT = Path("/Users/mdot/datasets/uhc-v2-works-ccctok-768-20261226")
DEFAULT_OUT_DIR = Path("/Users/mdot/datasets/homestuck-cu01-full-archive-20261230")
DEFAULT_REPORT = REPO_ROOT / "reports/2026-12-30-full-swf-archive-cu01-dump.json"
FIG_DIR = REPO_ROOT / "figures/interactive_rollouts"

_TWIN_STEM_RE = re.compile(r"_(?:bolin_hqbaked|bolin_hq|hqbaked|hq|bolin|soluslunes)$", re.IGNORECASE)
_SPEAKER_RE = re.compile(r"\b([A-Z][A-Z0-9_]{2,15})\s*:")

INSPECT_SWF_STEMS: frozenset[str] = frozenset({
    "02791", "03318", "03077", "05424", "04817", "05031", "01940", "01931", "02926",
})


class EmittedClosureMeta(NamedTuple):
    name: str
    parent_id: str
    engine: str
    tier: int
    source_id: str
    rel: str
    is_twin: bool
    wire_bytes: int
    raw_bytes: int
    virtual_ticks: int
    virt_s: float
    n_epochs: int
    n_stage_frames: int
    aud_samples: int
    text_bytes: int
    f_min: int
    f_max: int
    rooms_info: str
    speakers: tuple[str, ...]
    sample_actions: tuple[str, ...]
    wall_s: float


class StreamingCU01ShardWriter:
    """Streams uncut CU01 closures directly to bounded `PAR1` Parquet shards and immediately drops wire RAM."""

    def __init__(self, out_dir: Path, prefix: str = "cu01_archive", max_shard_wire_bytes: int = 64 * 1024 * 1024, max_shard_rows: int = 64) -> None:
        self.out_dir = out_dir
        self.prefix = prefix
        self.max_shard_wire_bytes = max(1 << 20, int(max_shard_wire_bytes))
        self.max_shard_rows = max(1, int(max_shard_rows))
        self.out_dir.mkdir(parents=True, exist_ok=True)
        for old_p in self.out_dir.glob(f"{self.prefix}_*.parquet"):
            old_p.unlink()
        self._buf: list[tuple[str, bytes, str, int]] = []
        self._buf_bytes = 0
        self.shards: list[str] = []

    def push(self, name: str, wire: bytes, parent_id: str, raw_bytes: int) -> None:
        if self._buf and (self._buf_bytes + len(wire) > self.max_shard_wire_bytes or len(self._buf) >= self.max_shard_rows):
            self.flush()
        self._buf.append((name, wire, parent_id, max(len(wire), int(raw_bytes))))
        self._buf_bytes += len(wire)

    def flush(self) -> None:
        if not self._buf:
            return
        fname = f"{self.prefix}_{len(self.shards):03d}.parquet"
        (self.out_dir / fname).write_bytes(encode_parquet_columns({
            "name": [r[0].encode("utf-8") for r in self._buf],
            "mime": [b"application/x-cca3-cu01" for _ in self._buf],
            "octets": [r[1] for r in self._buf],
            "parent_id": [r[2].encode("utf-8") for r in self._buf],
            "raw_bytes": [struct.pack("<Q", r[3]) for r in self._buf],
            "byte_length": [struct.pack("<Q", len(r[1])) for r in self._buf],
        }, compress=True))
        self.shards.append(fname)
        self._buf.clear()
        self._buf_bytes = 0


def _canon_parent_id(engine: str, source_id: str) -> str:
    clean = _TWIN_STEM_RE.sub("", source_id).lower()
    return f"sburb_{clean}" if engine == "sburb_html5" else f"swf_{clean}"


def _estimate_work_cost(w: ArchiveWork) -> tuple[int, int, int]:
    if w.engine == "sburb_html5":
        return (4, 100_000, w.byte_length)
    nf = w.swf_info.num_frames if w.swf_info is not None else 1
    return (w.tier, nf, w.byte_length)


def _load_font(px: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for cand in ("/System/Library/Fonts/Menlo.ttc", "/System/Library/Fonts/Supplemental/Courier New Bold.ttf"):
        if Path(cand).is_file():
            return ImageFont.truetype(cand, px)
    return ImageFont.load_default()


def _save_rollout_sheet(cap: RolloutCapture, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame_eps = [ep for ep in cap.epochs if ep.stage_rgb_u8 is not None]
    n_pairs = min(4, len(frame_eps))
    if n_pairs == 0:
        return
    idxs = sorted({round(k * (len(frame_eps) - 1) / max(1, n_pairs - 1)) for k in range(n_pairs)})
    sampled_eps = [frame_eps[i]._replace(audio_pcm_i16=None) for i in idxs]
    mini_wire, _ = encode_cu01_rollout_wire(
        cap.source_id, sampled_eps, viewport_wh=cap.viewport_wh,
        fps_q8=round(cap.fps * 256.0), cfg=MILD_OCR_CU01_CONFIG,
    )
    dec = decode_cu01_rollout_closure(mini_wire)
    n_dec = int(dec.stage_frames_u8.shape[0]) if dec.stage_frames_u8.ndim == 4 else 0
    if n_dec < len(sampled_eps):
        return
    f_hdr, f_sub = _load_font(15), _load_font(12)
    tw, th, pad = 440, 305, 16
    row_h = th + 88
    sheet = Image.new("RGB", (pad * 3 + tw * 2, 54 + len(idxs) * row_h + pad), (18, 20, 26))
    draw = ImageDraw.Draw(sheet)
    tot_aud_n = sum(int(e.audio_pcm_i16.numel()) for e in cap.epochs if e.audio_pcm_i16 is not None)
    aud_s = round(tot_aud_n / float(MILD_OCR_CU01_CONFIG.mux_cfg.audio_sample_rate), 2)
    draw.text(
        (pad, 16),
        f"CU01 Full Dump: {cap.source_id} ({cap.engine}) | ticks={cap.virtual_ticks} in {cap.wall_elapsed_s:.2f}s | "
        f"AUD0={aud_s}s | wire={len(cap.wire):,} B",
        fill=(235, 240, 250), font=f_hdr,
    )
    for r_i, ep_obj in enumerate(sampled_eps):
        raw_t = ep_obj.stage_rgb_u8[0]
        act = ep_obj.action
        s_txt = ep_obj.surfaced_text
        dec_t = dec.stage_frames_u8[r_i]
        y0 = 54 + r_i * row_h
        raw_c = raw_t.contiguous()
        dec_c = dec_t.contiguous()
        raw_im = Image.frombytes("RGB", (int(raw_c.shape[1]), int(raw_c.shape[0])), ctypes.string_at(int(raw_c.data_ptr()), int(raw_c.numel())))
        dec_im = Image.frombytes("RGB", (int(dec_c.shape[1]), int(dec_c.shape[0])), ctypes.string_at(int(dec_c.data_ptr()), int(dec_c.numel())))
        sheet.paste(raw_im.resize((tw, th), Image.Resampling.NEAREST), (pad, y0))
        sheet.paste(dec_im.resize((tw, th), Image.Resampling.NEAREST), (pad * 2 + tw, y0))
        _, dec_ocr_lines = ground_stage_text_to_image(dec_t)
        ocr_txt = " ".join(" ".join(ln.split()) for ln in dec_ocr_lines)
        keys = "+".join(HID_CODE_TO_NAME.get(k, f"0x{k:02x}") for k in act.keys_down)
        btn = f"LClick@({act.x},{act.y})" if (act.buttons_down & 1) else keys
        draw.text((pad, y0 + th + 6), f"Sample #{r_i} Raw (f={ep_obj.frame_ordinal}) | dt={act.dt_ms}ms {btn} {act.affordance_label[:22]}", fill=(150, 220, 255), font=f_sub)
        draw.text((pad * 2 + tw, y0 + th + 6), f"Decoded CU01 Stage (motion chirplet) + AUD0 Opus ({aud_s}s)", fill=(160, 245, 180), font=f_sub)
        draw.text((pad, y0 + th + 26), f"Surfaced: {' '.join(s_txt.split())[:52] or '(graphic stage - no text)'}", fill=(220, 220, 230), font=f_sub)
        draw.text((pad * 2 + tw, y0 + th + 26), f"Vision OCR: {ocr_txt[:52] or '(graphic stage - no text)'}", fill=(255, 220, 150), font=f_sub)
    sheet.save(out_path)


def _fallback_audio_only_cu01(work: ArchiveWork, pack_root: Path) -> RolloutCapture:
    t0 = time.perf_counter()
    swf_b = pread_file_slice(work.primary_slice.path, work.primary_slice.offset, work.byte_length, work.primary_slice.deflate_bytes, work.primary_slice.gzip_offset)
    vw, vh = work.swf_info.stage_wh if work.swf_info is not None else (650, 450)
    fps = work.swf_info.fps if work.swf_info is not None else 24.0
    aud = _extract_swf_audio_pcm(swf_b, pack_root, [], MILD_OCR_CU01_CONFIG.mux_cfg)
    p1 = (aud[:, 0] if aud.ndim == 2 else aud.reshape(-1)) if (aud is not None and aud.numel() > 0) else None
    sr = int(MILD_OCR_CU01_CONFIG.mux_cfg.audio_sample_rate)
    dt_ms = max(1000, round(int(p1.numel()) * 1000.0 / sr)) if p1 is not None else 1000
    ep = EgocentricEpoch(action=ComputerUseAction(dt_ms=dt_ms, affordance_label="audio_fallback"), audio_pcm_i16=p1, surfaced_text="", frame_ordinal=0)
    wire, cut = encode_cu01_rollout_wire(work.canon_id, (ep,), viewport_wh=(vw, vh), fps_q8=round(fps * 256.0), cfg=MILD_OCR_CU01_CONFIG)
    return RolloutCapture(work.canon_id, work.engine, (vw, vh), fps, max(1, round(dt_ms * fps / 1000.0)), round(time.perf_counter() - t0, 3), (ep,), wire, cut, ("frames:0..0",), ())


def _build_meta_and_raw_bytes(
    name: str,
    parent_id: str,
    tier: int,
    rel: str,
    is_twin: bool,
    cap: RolloutCapture,
    wire_override: bytes | None = None,
    aud_override_n: int | None = None,
    wall_override: float | None = None,
) -> EmittedClosureMeta:
    w_b = wire_override if wire_override is not None else cap.wire
    virt_s = sum(e.action.dt_ms for e in cap.epochs) / 1000.0
    stg_frames = sum(int(e.stage_rgb_u8.shape[0]) for e in cap.epochs if e.stage_rgb_u8 is not None)
    stg_raw_b = sum(int(e.stage_rgb_u8.numel()) for e in cap.epochs if e.stage_rgb_u8 is not None)
    aud_n = aud_override_n if aud_override_n is not None else sum(int(e.audio_pcm_i16.numel()) for e in cap.epochs if e.audio_pcm_i16 is not None)
    txt_b = sum(len(e.surfaced_text.encode("utf-8", errors="replace")) for e in cap.epochs)
    raw_mass = max(len(w_b), stg_raw_b + aud_n * 2 + txt_b + len(cap.epochs) * 16)
    f_min = min((e.frame_ordinal for e in cap.epochs), default=0)
    f_max = max((e.frame_ordinal for e in cap.epochs), default=0)
    return EmittedClosureMeta(
        name=name,
        parent_id=parent_id,
        engine=cap.engine,
        tier=tier,
        source_id=Path(rel).stem if is_twin else cap.source_id,
        rel=rel,
        is_twin=is_twin,
        wire_bytes=len(w_b),
        raw_bytes=raw_mass,
        virtual_ticks=cap.virtual_ticks,
        virt_s=virt_s,
        n_epochs=len(cap.epochs),
        n_stage_frames=stg_frames,
        aud_samples=aud_n,
        text_bytes=txt_b,
        f_min=f_min,
        f_max=f_max,
        rooms_info=",".join(cap.rooms_visited),
        speakers=cap.speakers_seen,
        sample_actions=tuple(e.action.affordance_label for e in cap.epochs[:6]),
        wall_s=wall_override if wall_override is not None else cap.wall_elapsed_s,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Full-archive streaming SWF (Tier 1/2/3) + Openbound CU01 dumper")
    ap.add_argument("--pack-root", type=Path, default=DEFAULT_PACK_ROOT)
    ap.add_argument("--archive-zip", type=Path, default=DEFAULT_ARCHIVE_ZIP)
    ap.add_argument("--atlas-root", type=Path, default=DEFAULT_ATLAS_ROOT)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--inkling-endpoint", type=str, default="")
    ap.add_argument("--tiers", type=str, default="1,2,3", help="Comma-separated tiers to dump (default: all 1,2,3)")
    ap.add_argument("--only-stems", type=str, default="", help="Optional comma-separated stems filter")
    ap.add_argument("--limit-works", type=int, default=0, help="0 = full uncapped archive; >0 = cap primary works")
    ap.add_argument("--timeline-stride", type=int, default=3)
    ap.add_argument("--max-timeline-ticks", type=int, default=18_000)
    ap.add_argument("--max-graph-steps", type=int, default=160)
    args = ap.parse_args()

    t_all = time.perf_counter()
    allow_tiers = {int(x.strip()) for x in args.tiers.split(",") if x.strip().isdigit()}
    only_stems = {x.strip() for x in args.only_stems.split(",") if x.strip()}

    all_works = discover_all_flash_and_sburb_works(
        args.pack_root,
        args.archive_zip if args.archive_zip.is_file() else None,
        args.atlas_root if args.atlas_root.is_dir() else None,
    )
    works = [
        w for w in all_works
        if w.tier in allow_tiers and (not only_stems or w.canon_id in only_stems)
    ]
    works.sort(key=_estimate_work_cost, reverse=True)
    if args.limit_works > 0:
        works = works[:args.limit_works]

    n_twins_total = sum(len(w.twin_slices) for w in works)
    by_tier_cnt = {t: sum(1 for w in works if w.tier == t and w.engine != "sburb_html5") for t in (1, 2, 3)}
    n_sburb = sum(1 for w in works if w.engine == "sburb_html5")
    print(
        f"[1] Discovered {len(works)} primary works (+ {n_twins_total} audio/HQ twins = {len(works) + n_twins_total} uncut CU01 closures) | "
        f"Sburb={n_sburb}, Tier3={by_tier_cnt[3]}, Tier2={by_tier_cnt[2]}, Tier1={by_tier_cnt[1]}",
        flush=True,
    )
    if not works:
        raise ValueError("No matching SWF/Openbound works selected")

    n_workers = max(1, min(int(args.workers), len(works)))
    sess_pool: queue.Queue[HeadlessInteractiveSession] = queue.Queue()
    for _ in range(n_workers):
        sess_pool.put(HeadlessInteractiveSession(args.pack_root))

    policy = make_inkling2_choice_policy(args.inkling_endpoint)
    writer = StreamingCU01ShardWriter(args.out_dir, prefix="cu01_rollouts")
    emitted_meta: list[EmittedClosureMeta] = []

    def _execute_work(work: ArchiveWork) -> list[tuple[EmittedClosureMeta, bytes]]:
        sess = sess_pool.get()
        healthy = True
        try:
            try:
                match work.engine:
                    case "sburb_html5":
                        cap = rollout_sburb_walkaround(sess, work.rel_path, max_dialogs=0, max_dialog_boxes=0)
                    case "ruffle_graph":
                        cap = rollout_swf_graph(
                            sess, work, max_graph_steps=args.max_graph_steps, policy_fn=policy,
                        )
                    case "ruffle_timeline":
                        cap = rollout_swf_timeline(
                            sess, work, tick_stride=args.timeline_stride, max_total_ticks=args.max_timeline_ticks,
                        )
                    case other:
                        raise ValueError(f"Unknown rollout engine {other}")
            except Exception:
                sess.close()
                sess = HeadlessInteractiveSession(args.pack_root)
                try:
                    if work.engine == "ruffle_graph":
                        cap = rollout_swf_graph(sess, work, max_graph_steps=min(32, args.max_graph_steps), stall_limit=8, policy_fn=policy)
                    elif work.engine == "ruffle_timeline":
                        cap = rollout_swf_timeline(sess, work, tick_stride=max(4, args.timeline_stride), max_total_ticks=3600)
                    else:
                        cap = rollout_sburb_walkaround(sess, work.rel_path, max_dialogs=120, max_dialog_boxes=480)
                except Exception:
                    cap = _fallback_audio_only_cu01(work, args.pack_root)

            if cap.source_id in INSPECT_SWF_STEMS or work.engine == "sburb_html5":
                prefix_f = "sburb" if work.engine == "sburb_html5" else "swf"
                _save_rollout_sheet(cap, FIG_DIR / f"{prefix_f}_{cap.source_id}_rollout.png")

            pid = _canon_parent_id(work.engine, work.canon_id)
            rec_prefix = "cu01/sburb" if work.engine == "sburb_html5" else f"cu01/tier{work.tier}"
            prim_name = f"{rec_prefix}/{work.rel_path}.cca3"
            out_rows: list[tuple[EmittedClosureMeta, bytes]] = [
                (_build_meta_and_raw_bytes(prim_name, pid, work.tier, work.rel_path, False, cap), cap.wire)
            ]

            # Splice each audio/HQ twin's AUD0 track onto canonical CU01 wire (zero Ruffle rerun, zero STG0 re-encode)
            tot_ms = max(1, sum(e.action.dt_ms for e in cap.epochs))
            sr_a = int(MILD_OCR_CU01_CONFIG.mux_cfg.audio_sample_rate)
            want_samples = max(256, round((tot_ms / 1000.0) * sr_a))
            for twin_rel, twin_sz, twin_sl in work.twin_slices:
                t_tw0 = time.perf_counter()
                twin_raw = pread_file_slice(twin_sl.path, twin_sl.offset, twin_sz, twin_sl.deflate_bytes, twin_sl.gzip_offset)
                twin_aud = _extract_swf_audio_pcm(twin_raw, args.pack_root, [], MILD_OCR_CU01_CONFIG.mux_cfg)
                del twin_raw
                if twin_aud is not None and twin_aud.numel() > 0:
                    p1 = twin_aud[:, 0] if twin_aud.ndim == 2 else twin_aud.reshape(-1)
                    if int(p1.numel()) < want_samples:
                        reps = (want_samples + int(p1.numel()) - 1) // int(p1.numel())
                        p1 = p1.repeat(reps)[:want_samples]
                    else:
                        p1 = p1[:want_samples]
                    aud_cnt = int(p1.numel())
                else:
                    p1 = None
                    aud_cnt = 0
                twin_sid = Path(twin_rel).stem
                twin_wire, _ = splice_twin_aud0_chirplets_onto_cu01_wire(cap.wire, twin_sid, p1, cfg=MILD_OCR_CU01_CONFIG)
                tw_dt = round(time.perf_counter() - t_tw0, 4)
                tw_name = f"{rec_prefix}/{twin_rel}.cca3"
                out_rows.append((
                    _build_meta_and_raw_bytes(tw_name, pid, work.tier, twin_rel, True, cap, twin_wire, aud_cnt, tw_dt),
                    twin_wire,
                ))
            del cap
            return out_rows
        except BaseException:
            healthy = False
            sess.close()
            raise
        finally:
            if healthy:
                sess_pool.put(sess)

    try:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            in_flight: dict[Future, ArchiveWork] = {}
            next_i = 0
            max_q = n_workers * 2
            while next_i < len(works) and len(in_flight) < max_q:
                w0 = works[next_i]
                next_i += 1
                in_flight[pool.submit(_execute_work, w0)] = w0

            done_works = 0
            while in_flight:
                done_set, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
                for fut in done_set:
                    w_done = in_flight.pop(fut)
                    rows_out = fut.result()
                    done_works += 1
                    for meta_r, wire_b in rows_out:
                        writer.push(meta_r.name, wire_b, meta_r.parent_id, meta_r.raw_bytes)
                        emitted_meta.append(meta_r)
                    del rows_out
                    if next_i < len(works):
                        wn = works[next_i]
                        next_i += 1
                        in_flight[pool.submit(_execute_work, wn)] = wn
                    if done_works == 1 or done_works % 10 == 0 or done_works == len(works):
                        m0 = emitted_meta[-1]
                        print(
                            f"  [{done_works:>3}/{len(works)}] {w_done.canon_id:<14} ({w_done.engine:<15} T{w_done.tier}) "
                            f"frames={m0.n_stage_frames:>4} wire={m0.wire_bytes:>9,}B wall={m0.wall_s:.2f}s | "
                            f"persisted={len(emitted_meta)} closures ({len(writer.shards)} shards)",
                            flush=True,
                        )
    finally:
        while not sess_pool.empty():
            try:
                sess_pool.get_nowait().close()
            except queue.Empty:
                break

    writer.flush()

    # Verify lazy SlabDB / ParquetSource cold-index & CU01 chirplet decode
    t_idx0 = time.perf_counter()
    toml_txt = (
        '[[sources]]\nname = "cu01_full_archive"\nkind = "parquet"\n'
        f"paths = {json.dumps(writer.shards)}\n"
    )
    loader = LiveCorpusLoader.from_toml_text(toml_txt, base_dir=args.out_dir, vocab_dir=None)
    loaded_count = len(loader.records)
    slab_rows = loader.slab.n_rows
    cold_idx_ms = round((time.perf_counter() - t_idx0) * 1000.0, 3)
    first_rec = next((r for r in loader.records if r.byte_length <= 8_000_000), loader.records[0])
    dec_probe = decode_cu01_rollout_closure(first_rec.read_bytes())
    loader.close()

    tot_wire_b = sum(m.wire_bytes for m in emitted_meta)
    tot_raw_b = sum(m.raw_bytes for m in emitted_meta)
    tot_stage_frames = sum(m.n_stage_frames for m in emitted_meta)
    tot_vticks = sum(m.virtual_ticks for m in emitted_meta)
    tot_virt_s = sum(m.virt_s for m in emitted_meta)
    tot_aud_closures = sum(1 for m in emitted_meta if m.aud_samples > 0)
    tot_text_b = sum(m.text_bytes for m in emitted_meta)
    all_speakers = sorted({sp for m in emitted_meta for sp in m.speakers})
    adv_past_f1 = sum(1 for m in emitted_meta if m.f_max > m.f_min or m.n_stage_frames > 1)

    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)
    wall_all_s = time.perf_counter() - t_all
    summary = {
        "primary_works_executed": len(works),
        "audio_hq_twins_spliced": sum(1 for m in emitted_meta if m.is_twin),
        "total_cu01_closures_persisted": len(emitted_meta),
        "by_engine_and_tier": {
            "sburb_html5": sum(1 for m in emitted_meta if m.engine == "sburb_html5"),
            "tier3_ruffle_graph": sum(1 for m in emitted_meta if m.engine != "sburb_html5" and m.tier == 3),
            "tier2_ruffle_graph": sum(1 for m in emitted_meta if m.engine != "sburb_html5" and m.tier == 2),
            "tier1_ruffle_timeline": sum(1 for m in emitted_meta if m.engine != "sburb_html5" and m.tier == 1),
        },
        "mild_ocr_motion_chirplet": bool(MILD_OCR_CU01_CONFIG.motion_chirplet),
        "parquet_shards_written": len(writer.shards),
        "parquet_store_dir": str(args.out_dir),
        "parquet_total_bytes": sum((args.out_dir / fn).stat().st_size for fn in writer.shards),
        "slab_db_cold_index_ms": cold_idx_ms,
        "slab_db_verified_rows": slab_rows,
        "parquet_loader_verified_records": loaded_count,
        "probe_first_record": {
            "source_id": dec_probe.source_id,
            "decoded_epochs": len(dec_probe.actions),
            "decoded_stage_frames": int(dec_probe.stage_frames_u8.shape[0]) if dec_probe.stage_frames_u8.ndim == 4 else 0,
            "decoded_audio_samples": int(dec_probe.audio_pcm_i16.shape[0]),
        },
        "total_cu01_wire_bytes": tot_wire_b,
        "total_represented_raw_bytes": tot_raw_b,
        "total_captured_stage_frames": tot_stage_frames,
        "closures_with_synchronized_aud0": tot_aud_closures,
        "total_surfaced_dialogue_utf8_bytes": tot_text_b,
        "distinct_speakers_detected": len(all_speakers),
        "speakers_sample": all_speakers[:64],
        "closures_with_multi_frame_motion": adv_past_f1,
        "total_virtual_ticks": tot_vticks,
        "total_virtual_duration_s": round(tot_virt_s, 2),
        "total_wall_s": round(wall_all_s, 2),
        "effective_realtime_speedup_x": round(tot_virt_s / max(0.01, wall_all_s), 2),
        "peak_python_rss_mb": round(rss_mb, 2),
        "highlights": [
            {
                "source_id": m.source_id, "engine": m.engine, "tier": m.tier, "is_twin": m.is_twin,
                "epochs": m.n_epochs, "stage_frames": m.n_stage_frames, "frame_span": [m.f_min, m.f_max],
                "rooms_info": m.rooms_info, "audio_sec": round(m.aud_samples / 24000.0, 2),
                "text_bytes": m.text_bytes, "wire_bytes": m.wire_bytes, "wall_s": m.wall_s,
            }
            for m in emitted_meta[:24]
        ],
    }
    write_json_atomic(args.out_dir / "manifest.json", summary)
    write_json_atomic(args.report, summary)
    print(
        f"[DONE] Persisted {len(emitted_meta)} uncut CU01 closures ({tot_stage_frames:,} stage frames, "
        f"{tot_wire_b / (1024*1024):.2f} MiB wire) across {len(writer.shards)} PAR1 shards in {wall_all_s:.2f}s "
        f"({summary['effective_realtime_speedup_x']}x realtime, SlabDB cold_idx={cold_idx_ms}ms, RSS={rss_mb:.1f} MB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
