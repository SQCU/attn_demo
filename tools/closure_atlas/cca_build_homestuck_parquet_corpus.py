"""Materialize pure-Homestuck full-archive multimodal PAR1 Parquet corpus (zero local GPU/Metal dispatches).

Builds 7 self-contained PAR1 Parquet stores under `/Users/mdot/datasets/homestuck-multimodal-20261230`:
  1. `hs_mspa_markup`        — All 8,128 mspa.json story pages (title + original HTML/pesterlog markup)
  2. `hs_scripts_dialogue`   — 82 Namco High XMLs + 78 Sburb/Openbound XMLs + 140 SWF SWFT dialogue scripts
  3. `hs_page_ocr`           — All 8,128 rendered PAGE closures (DEEP_MILD_OCR_PAGE_CONFIG PGIM_4x4 <-> TEXT)
  4. `hs_cu01_rollouts`      — All 174 persisted CU01 interactive rollouts (171 Tier-2/3 SWFs + 3 Openbound worlds)
  5. `hs_still_panels`       — Static panel rasters (IMG1 2D Haar CC01 closures from Asset_Pack & homestuckarchive.zip)
  6. `hs_motion_panels_swfs` — Animated GIF (T=1,R=3) motion chirplet closures + MP4 MUX1 + demuxed SWF1 closures
  7. `hs_audio_opus`         — >95%-compressed Opus perceptual-reference (T=1,R=1) AUD1 audio chirplet closures
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
import os
from pathlib import Path
import re
import resource
import struct
import subprocess
import sys
import time
import zlib

from PIL import Image, ImageSequence
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.artifact_publication import write_json_atomic
from src.data.cca.corpus_stores import _parquet_rows, iter_zip_stream_slices
from src.data.cca.fused_views import encode_closures_fused
from src.data.cca.source_codecs import (
    DEFAULT_MUX_REENCODE_CONFIG,
    MuxReencodeConfig,
    _pcm_to_wav_bytes,
    opus_reference_transcode_pcm,
    pcm_to_chirplet_roots,
    swf_mux_closure,
    video_mux_closure,
)
from src.data.header import (
    DEEP_MILD_OCR_PAGE_CONFIG,
    DeclaredClosure,
    FieldRoot,
    beam,
    beam_page_spatial_band,
    ccctok,
    decode_closure,
    decode_cu01_rollout_closure,
    detokenize,
    encode_closure,
    encode_parquet_columns,
    extract_swf_text_and_buttons,
    homestuck_page_closure,
    load_uhc_story_index,
)
from src.literal_json import literal_json_loads

DEFAULT_PACK_ROOT = Path("/Users/mdot/Downloads/Asset_Pack")
DEFAULT_ARCHIVE_ZIP = Path("/Users/mdot/Downloads/homestuckarchive.zip.download/homestuckarchive.zip")
DEFAULT_CU01_DIR = Path("/Users/mdot/datasets/homestuck-cu01-rollouts-20261230")
DEFAULT_OUT_DIR = Path("/Users/mdot/datasets/homestuck-multimodal-20261230")
DEFAULT_REPORT = REPO_ROOT / "reports/2026-12-30-homestuck-multimodal-parquet-corpus.json"

_TWIN_RE = re.compile(r"_(?:bolin_hqbaked|bolin_hq|hqbaked|hq|bolin|soluslunes)$", re.IGNORECASE)


def _canon_stem(rel_or_name: str) -> str:
    stem = Path(rel_or_name).stem
    return _TWIN_RE.sub("", stem).lower()


def _has_ge2_root_children(wire: bytes) -> bool:
    f = detokenize(wire)
    if not f.strict_valid:
        return False
    return sum(1 for i, e in enumerate(f.enclosures) if i > 0 and e.parent == 0) >= 2


SOURCE_WIRE_BUDGETS: dict[str, int] = {
    "page_ocr": 14336,
    "cu01_rollouts": 14336,
    "still_panels": 10240,
    "motion_panels_swfs": 12288,
    "audio_opus": 10240,
}


def beam_closure_wire_budget(wire: bytes, max_wire_bytes: int = 12288) -> bytes:
    """Pure-CPU closure-causal root-child beam coarsening to `<= max_wire_bytes` while retaining >=2 children."""
    if len(wire) <= max_wire_bytes:
        return wire
    forest = detokenize(wire)
    if not forest.strict_valid or len(forest.enclosures) < 3:
        return wire
    encs = forest.enclosures
    children = [i for i, e in enumerate(encs) if i > 0 and e.parent == 0]
    if len(children) <= 2:
        return wire
    base_b = encs[children[0]].wire_lo + 2
    sel_set: set[int] = set()
    used_b = base_b
    byte_kids: list[int] = []
    keyf_kids: list[int] = []
    field_kids: list[int] = []
    for ci in children:
        ec = encs[ci]
        tag = wire[ec.meta_lo:ec.meta_lo + 4] if ec.meta_hi - ec.meta_lo >= 4 else b""
        if (ec.val_spec & 0x1F) == ccctok.SPEC_U8:
            (keyf_kids if tag == b"KEYF" else byte_kids).append(ci)
        else:
            field_kids.append(ci)
    for ci in byte_kids:
        sz = encs[ci].wire_hi - encs[ci].wire_lo
        if sz <= max_wire_bytes * 3 // 4 and used_b + sz <= max_wire_bytes:
            sel_set.add(ci); used_b += sz
    min_fields = max(1 if field_kids else 0, 2 - len(sel_set))
    for k_idx, ci in enumerate(field_kids):
        sz = encs[ci].wire_hi - encs[ci].wire_lo
        if k_idx < min_fields or used_b + sz <= max_wire_bytes:
            sel_set.add(ci); used_b += sz
    for ci in keyf_kids:
        sz = encs[ci].wire_hi - encs[ci].wire_lo
        if len(sel_set) < 2 or used_b + sz <= max_wire_bytes:
            sel_set.add(ci); used_b += sz
    if len(sel_set) < 2:
        for ci in children:
            sel_set.add(ci)
            if len(sel_set) >= 2:
                break
    if len(sel_set) == len(children):
        return wire
    keep_mask = [False] * len(encs)
    keep_mask[0] = True
    for k_i in range(1, len(encs)):
        cur_p = k_i
        while cur_p > 0 and encs[cur_p].parent not in (0, 0xFFFFFFFF):
            cur_p = encs[cur_p].parent
        if cur_p in sel_set:
            keep_mask[k_i] = True
    beamed = beam(forest, keep_mask)
    return beamed if _has_ge2_root_children(beamed) else wire


def rebeam_existing_parquet_dir(out_dir: Path, report_path: Path) -> None:
    """Pure-CPU pass over existing PAR1 Parquet shards to enforce SOURCE_WIRE_BUDGETS (zero GPU calls)."""
    t0 = time.perf_counter()
    src_map = (
        ("hs_mspa_markup", "mspa_markup", False),
        ("hs_scripts_dialogue", "scripts_dialogue", False),
        ("hs_page_ocr", "page_ocr", True),
        ("hs_cu01_rollouts", "cu01_rollouts", True),
        ("hs_still_panels", "still_panels", True),
        ("hs_motion_panels_swfs", "motion_panels_swfs", True),
        ("hs_audio_opus", "audio_opus", True),
    )
    stats: dict[str, dict[str, object]] = {}
    for src_name, prefix, is_wire in src_map:
        shards = sorted(p.name for p in out_dir.glob(f"{prefix}_*.parquet"))
        budget = SOURCE_WIRE_BUDGETS.get(prefix, 0)
        tot_r = tot_wb = tot_rb = 0
        for sh_name in shards:
            pq_p = out_dir / sh_name
            new_rows: list[tuple[str, str, bytes, str, int]] = []
            changed = False
            for r in _parquet_rows(pq_p, ("name", "mime", "octets", "parent_id", "raw_bytes")):
                nm = r["name"].decode("utf-8", errors="replace")
                mm = r["mime"].decode("utf-8", errors="replace")
                oc = bytes(r["octets"])
                pid = r["parent_id"].decode("utf-8", errors="replace")
                rb_b = bytes(r.get("raw_bytes", b""))
                raw_sz = struct.unpack("<Q", rb_b)[0] if len(rb_b) == 8 else len(oc)
                if is_wire and budget > 0 and len(oc) > budget:
                    oc2 = beam_closure_wire_budget(oc, budget)
                    if len(oc2) != len(oc):
                        oc = oc2; changed = True
                new_rows.append((nm, mm, oc, pid, max(len(oc), raw_sz)))
                tot_r += 1; tot_wb += len(oc); tot_rb += max(len(oc), raw_sz)
            if changed and new_rows:
                idx_s = int(sh_name.rsplit("_", 1)[-1].split(".")[0])
                _write_shard(out_dir, prefix, idx_s, new_rows)
        entry: dict[str, object] = {"records": tot_r, "raw_bytes": tot_rb, "shards": shards}
        if is_wire:
            entry["wire_bytes"] = tot_wb
        stats[src_name] = entry
        print(f"  [{src_name:<22}] records={tot_r:>5} wire_or_text_bytes={tot_wb:>11,} raw_bytes={tot_rb:>14,}", flush=True)
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)
    tot_disk_b = sum(p.stat().st_size for p in out_dir.glob("*.parquet"))
    summary = {
        "out_dir": str(out_dir),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "peak_rss_mb": round(rss_mb, 2),
        "total_parquet_bytes": tot_disk_b,
        "total_records": sum(int(v["records"]) for v in stats.values()),
        "wire_budgets": SOURCE_WIRE_BUDGETS,
        "sources": stats,
    }
    write_json_atomic(out_dir / "manifest.json", summary)
    write_json_atomic(report_path, summary)
    print(f"[REBEAM DONE] {summary['total_records']:,} records -> {tot_disk_b / (1024*1024):.1f} MiB Parquet in {summary['elapsed_s']}s", flush=True)


def _write_shard(out_dir: Path, prefix: str, shard_idx: int, rows: list[tuple[str, str, bytes, str, int]]) -> str:
    fname = f"{prefix}_{shard_idx:03d}.parquet"
    (out_dir / fname).write_bytes(encode_parquet_columns({
        "name": [r[0].encode("utf-8") for r in rows],
        "mime": [r[1].encode("utf-8") for r in rows],
        "octets": [r[2] for r in rows],
        "parent_id": [r[3].encode("utf-8") for r in rows],
        "raw_bytes": [struct.pack("<Q", max(1, int(r[4]))) for r in rows],
    }, compress=True))
    return fname


def _render_ocr_shard_to_disk(shard_idx: int, n_shards: int, out_dir: Path, pack_root: Path) -> tuple[str, int, int, int]:
    torch.set_num_threads(1)
    pack_root, mspa_path, idx_m, pages = load_uhc_story_index(pack_root)
    chunk_sz = (len(pages) + n_shards - 1) // n_shards
    sub_pages = pages[shard_idx * chunk_sz:(shard_idx + 1) * chunk_sz]
    rows: list[tuple[str, str, bytes, str, int]] = []
    wire_b = raw_b = 0
    cfg = DEEP_MILD_OCR_PAGE_CONFIG
    fd = os.open(mspa_path, os.O_RDONLY)
    try:
        for b0 in range(0, len(sub_pages), 32):
            batch_pids = sub_pages[b0:b0 + 32]
            batch_cls: list[DeclaredClosure] = []
            batch_meta: list[tuple[str, str, int]] = []
            for pid in batch_pids:
                lo, hi = idx_m[pid]
                story_one = literal_json_loads(b"{" + os.pread(fd, hi - lo, lo) + b"}")
                order = "visual_first" if (sum(pid.encode("utf-8")) & 1) == 0 else "markup_first"
                cl, rendered = homestuck_page_closure(pid, story_one, pack_root=pack_root, cfg=cfg, order=order)
                batch_cls.append(cl)
                batch_meta.append((pid, order, len(rendered.raw_markup) + int(rendered.rgb_u8.numel())))
            for (wire, _), (pid, order, raw_sz) in zip(encode_closures_fused(batch_cls), batch_meta, strict=True):
                if cfg.drop_finest_levels > 0 or cfg.max_band < 2:
                    wire, _ = beam_page_spatial_band(wire, drop_finest_levels=cfg.drop_finest_levels, max_band=cfg.max_band)
                wire = beam_closure_wire_budget(wire, SOURCE_WIRE_BUDGETS["page_ocr"])
                if _has_ge2_root_children(wire):
                    rows.append((f"page_ocr/{pid}_{order}.cca3", "application/x-cca3-page", wire, f"mspa_{pid}", raw_sz))
                    wire_b += len(wire); raw_b += raw_sz
    finally:
        os.close(fd)
    fname = _write_shard(out_dir, "page_ocr", shard_idx, rows) if rows else ""
    return fname, len(rows), wire_b, raw_b


def _encode_still_panel_cpu(raw: bytes, max_dim: int = 160) -> tuple[bytes, int] | None:
    try:
        im = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        return None
    w, h = im.size
    if w < 16 or h < 16:
        return None
    sc = min(1.0, float(max_dim) / float(max(w, h)))
    nw, nh = max(16, int(round(w * sc)) & ~1), max(16, int(round(h * sc)) & ~1)
    if (nw, nh) != (w, h):
        im = im.resize((nw, nh), Image.Resampling.BILINEAR)
    t = torch.frombuffer(bytearray(im.tobytes()), dtype=torch.uint8).view(1, nh, nw, 3).clone()
    fr = FieldRoot(b"IMG0", t, b"", 2, (1, 1), 1, 2, 0, True, False, 0, False)
    wire, _ = encode_closure(DeclaredClosure(b"IMG1", b"", (fr,), -1.0))
    return (wire, int(t.numel())) if _has_ge2_root_children(wire) else None


def _encode_anim_gif_cpu(raw: bytes, max_dim: int = 128, max_frames: int = 12) -> tuple[bytes, int] | None:
    try:
        im = Image.open(io.BytesIO(raw))
    except Exception:
        return None
    w, h = im.size
    if w < 16 or h < 16:
        return None
    sc = min(1.0, float(max_dim) / float(max(w, h)))
    nw, nh = max(16, int(round(w * sc)) & ~1), max(16, int(round(h * sc)) & ~1)
    frames = []
    try:
        for idx, frm in enumerate(ImageSequence.Iterator(im)):
            if idx >= max_frames:
                break
            rgb = frm.convert("RGB")
            if rgb.size != (nw, nh):
                rgb = rgb.resize((nw, nh), Image.Resampling.BILINEAR)
            frames.append(torch.frombuffer(bytearray(rgb.tobytes()), dtype=torch.uint8).view(1, nh, nw, 3).clone())
    except Exception:
        pass
    if len(frames) < 2:
        return None
    ft = torch.cat(frames, dim=0)
    if int((ft[1:] != ft[:-1]).any().item()) == 0:
        return None
    fr = FieldRoot(b"MOT1", ft, b"", 2, (1, 12), min(8, len(frames)), 1, 2, True, True, 1, False)
    wire, _ = encode_closure(DeclaredClosure(b"MOT1", b"", (fr,), -1.0))
    return (wire, int(ft.numel())) if _has_ge2_root_children(wire) else None


def _extract_swf_sound_blobs(swf_bytes: bytes) -> list[tuple[bytes, str]]:
    if len(swf_bytes) < 12 or swf_bytes[:3] not in (b"FWS", b"CWS", b"ZWS"):
        return []
    try:
        if swf_bytes[:3] == b"FWS":
            body = swf_bytes[8:]
        elif swf_bytes[:3] == b"CWS":
            body = zlib.decompress(swf_bytes[8:])
        else:
            import lzma
            body = lzma.LZMADecompressor().decompress(swf_bytes[12:])
    except Exception:
        return []
    nbits = body[0] >> 3; pos = ((5 + 4 * nbits + 7) >> 3) + 4; n = len(body)
    sr_tab = (5512, 11025, 22050, 44100)
    strm_chunks: list[bytes] = []; strm_fmt, strm_sr, strm_ch, strm_bits = -1, 22050, 1, 16
    out: list[tuple[bytes, str]] = []
    while pos + 2 <= n:
        th = struct.unpack_from("<H", body, pos)[0]; pos += 2
        tt, tl = th >> 6, th & 0x3F
        if tl == 0x3F:
            if pos + 4 > n:
                break
            tl = struct.unpack_from("<I", body, pos)[0]; pos += 4
        if pos + tl > n or tt == 0:
            break
        pay = body[pos:pos + tl]; pos += tl
        if tt in (18, 45) and len(pay) >= 4:
            fh = pay[1]; strm_fmt, strm_sr = fh >> 4, sr_tab[(fh >> 2) & 3]
            strm_bits, strm_ch = (16 if (fh & 2) else 8), (2 if (fh & 1) else 1)
        elif tt == 19 and len(pay) > 4 and strm_fmt in (0, 2, 3):
            strm_chunks.append(pay[4:] if strm_fmt == 2 else pay)
        elif tt == 14 and len(pay) > 8192:
            _, fs = struct.unpack_from("<HB", pay, 0)
            sf, ssr, s16, sch = fs >> 4, sr_tab[(fs >> 2) & 3], (16 if (fs & 2) else 8), (2 if (fs & 1) else 1)
            ad = pay[7:]
            if sf == 2 and len(ad) > 4:
                out.append((ad[2:], "mp3"))
            elif sf in (0, 3):
                out.append((_pcm_to_wav_bytes(ad, ssr, sch, s16), "wav"))
    if strm_chunks:
        joined = b"".join(strm_chunks)
        if len(joined) > 8192:
            out.append((joined, "mp3") if strm_fmt == 2 else (_pcm_to_wav_bytes(joined, strm_sr, strm_ch, strm_bits), "wav"))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Build pure-Homestuck full-archive PAR1 Parquet corpus")
    ap.add_argument("--pack-root", type=Path, default=DEFAULT_PACK_ROOT)
    ap.add_argument("--archive-zip", type=Path, default=DEFAULT_ARCHIVE_ZIP)
    ap.add_argument("--cu01-dir", type=Path, default=DEFAULT_CU01_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-still-panels", type=int, default=1536)
    ap.add_argument("--max-anim-gifs", type=int, default=640)
    ap.add_argument("--rebeam-existing", action="store_true")
    ap.add_argument("--ocr-shard-job", nargs=2, type=int, default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.rebeam_existing:
        rebeam_existing_parquet_dir(args.out_dir, args.report)
        return

    if args.ocr_shard_job is not None:
        si, n_sh = int(args.ocr_shard_job[0]), int(args.ocr_shard_job[1])
        fn, cnt, wb, rb = _render_ocr_shard_to_disk(si, n_sh, args.out_dir, args.pack_root)
        sys.stdout.write(json.dumps({"fname": fn, "cnt": cnt, "wb": wb, "rb": rb}) + "\n")
        sys.stdout.flush()
        os._exit(0)

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for old_pq in args.out_dir.glob("*.parquet"):
        old_pq.unlink()
    stats: dict[str, dict[str, object]] = {}

    # 1. hs_mspa_markup (All 8,128 mspa.json pages)
    print("[1/7] Building hs_mspa_markup across all 8,128 mspa.json pages...", flush=True)
    pack_root, mspa_path, idx_m, pages = load_uhc_story_index(args.pack_root)
    mspa_shards: list[str] = []
    mspa_rows: list[tuple[str, str, bytes, str, int]] = []
    mspa_tot = mspa_raw_b = 0
    fd = os.open(mspa_path, os.O_RDONLY)
    try:
        for pid in pages:
            lo, hi = idx_m[pid]
            story_one = literal_json_loads(b"{" + os.pread(fd, hi - lo, lo) + b"}")
            pg = story_one[pid]
            title = str(pg.get("title") or pid).strip()
            content = str(pg.get("content") or "").strip()
            doc_b = f"# {title}\n\n{content}".encode("utf-8", errors="replace")
            mspa_rows.append((f"mspa/{pid}.txt", "text/plain", doc_b, f"mspa_{pid}", len(doc_b)))
            mspa_tot += 1; mspa_raw_b += len(doc_b)
            if len(mspa_rows) >= 1024:
                mspa_shards.append(_write_shard(args.out_dir, "mspa_markup", len(mspa_shards), mspa_rows))
                mspa_rows.clear()
        if mspa_rows:
            mspa_shards.append(_write_shard(args.out_dir, "mspa_markup", len(mspa_shards), mspa_rows))
            mspa_rows.clear()
    finally:
        os.close(fd)
    stats["hs_mspa_markup"] = {"records": mspa_tot, "raw_bytes": mspa_raw_b, "shards": mspa_shards}
    print(f"  -> {mspa_tot} pages across {len(mspa_shards)} shards ({mspa_raw_b:,} raw B)", flush=True)

    # 2. hs_scripts_dialogue (Namco High XMLs + Sburb/Openbound XMLs + SWF SWFT dialogue scripts)
    print("[2/7] Building hs_scripts_dialogue (Namco High + Openbound XMLs + SWFT scripts)...", flush=True)
    scr_rows: list[tuple[str, str, bytes, str, int]] = []
    scr_shards: list[str] = []
    scr_tot = scr_raw_b = 0
    for xml_p in sorted(pack_root.rglob("*.xml")):
        raw_x = xml_p.read_bytes()
        if len(raw_x) < 64:
            continue
        rel_x = xml_p.relative_to(pack_root).as_posix()
        scr_rows.append((f"scripts/{rel_x}", "text/plain", raw_x, f"xml_{_canon_stem(rel_x)}", len(raw_x)))
        scr_tot += 1; scr_raw_b += len(raw_x)
    all_swfs = sorted(pack_root.rglob("*.swf"))
    for swf_p in all_swfs:
        rel_s = swf_p.relative_to(pack_root).as_posix()
        info = extract_swf_text_and_buttons(swf_p.read_bytes())
        if info is not None:
            lines = [*info.static_texts, *info.edit_texts, *info.avm_dialogue]
            if lines:
                txt_b = f"# SWF {swf_p.stem}\n\n" + "\n".join(lines)
                ub = txt_b.encode("utf-8", errors="replace")
                if len(ub) >= 64:
                    scr_rows.append((f"scripts/swft/{swf_p.stem}.txt", "text/plain", ub, f"swf_{_canon_stem(rel_s)}", len(ub)))
                    scr_tot += 1; scr_raw_b += len(ub)
    for s0 in range(0, len(scr_rows), 160):
        scr_shards.append(_write_shard(args.out_dir, "scripts_dialogue", len(scr_shards), scr_rows[s0:s0 + 160]))
    scr_rows.clear()
    stats["hs_scripts_dialogue"] = {"records": scr_tot, "raw_bytes": scr_raw_b, "shards": scr_shards}
    print(f"  -> {scr_tot} scripts across {len(scr_shards)} shards ({scr_raw_b:,} raw B)", flush=True)

    # 3. hs_page_ocr (All 8,128 rendered PAGE PGIM_4x4 <-> TEXT closures across 16 isolated subprocess shards)
    print(f"[3/7] Rendering & encoding all {len(pages)} hs_page_ocr (PGIM_4x4 <-> TEXT) closures across {args.workers} workers...", flush=True)
    t_ocr = time.perf_counter()
    n_ocr_shards = 16
    ocr_shards: list[str] = []
    ocr_tot = ocr_wire_b = ocr_raw_b = 0
    max_w = max(1, min(8, int(args.workers)))
    for w0 in range(0, n_ocr_shards, max_w):
        procs = []
        for si in range(w0, min(n_ocr_shards, w0 + max_w)):
            cmd = [
                sys.executable, str(Path(__file__).resolve()),
                "--pack-root", str(args.pack_root),
                "--out-dir", str(args.out_dir),
                "--ocr-shard-job", str(si), str(n_ocr_shards),
            ]
            procs.append((si, subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)))
        for si, pr in procs:
            out_s, err_s = pr.communicate()
            if pr.returncode != 0:
                raise RuntimeError(f"OCR shard {si} failed (rc={pr.returncode}):\n{err_s}")
            payload = json.loads([ln for ln in out_s.splitlines() if ln.strip().startswith("{")][-1])
            fname = str(payload["fname"])
            if fname:
                ocr_shards.append(fname)
            ocr_tot += int(payload["cnt"]); ocr_wire_b += int(payload["wb"]); ocr_raw_b += int(payload["rb"])
            print(f"  page_ocr shard {fname}: {ocr_tot}/{len(pages)} pages ({time.perf_counter() - t_ocr:.1f}s)", flush=True)
    stats["hs_page_ocr"] = {"records": ocr_tot, "wire_bytes": ocr_wire_b, "raw_bytes": ocr_raw_b, "shards": ocr_shards}

    # 4. hs_cu01_rollouts (All 174 persisted CU01 interactive rollouts with canonical parent_id & raw_bytes)
    print("[4/7] Packaging hs_cu01_rollouts (all 174 CU01 egocentric rollouts)...", flush=True)
    cu_rows: list[tuple[str, str, bytes, str, int]] = []
    cu_shards: list[str] = []
    cu_tot = cu_wire_b = cu_raw_b = 0
    for pq in sorted(args.cu01_dir.glob("cu01_rollouts_*.parquet")):
        for row in _parquet_rows(pq, ("name", "mime", "octets")):
            nm = row["name"].decode("utf-8", errors="replace")
            wire = bytes(row["octets"])
            if not _has_ge2_root_children(wire):
                continue
            dec = decode_cu01_rollout_closure(wire)
            raw_sz = (
                int(dec.stage_frames_u8.numel())
                + int(dec.audio_pcm_i16.numel()) * 2
                + len(dec.surfaced_text.encode("utf-8", errors="replace"))
                + len(dec.actions) * 16
            )
            p_stem = _canon_stem(nm.replace(".cca3", ""))
            cu_rows.append((nm, "application/x-cca3-cu01", wire, f"swf_{p_stem}", max(len(wire), raw_sz)))
            cu_tot += 1; cu_wire_b += len(wire); cu_raw_b += max(len(wire), raw_sz)
            if len(cu_rows) >= 32:
                cu_shards.append(_write_shard(args.out_dir, "cu01_rollouts", len(cu_shards), cu_rows))
                cu_rows.clear()
    if cu_rows:
        cu_shards.append(_write_shard(args.out_dir, "cu01_rollouts", len(cu_shards), cu_rows))
        cu_rows.clear()
    stats["hs_cu01_rollouts"] = {"records": cu_tot, "wire_bytes": cu_wire_b, "raw_bytes": cu_raw_b, "shards": cu_shards}
    print(f"  -> {cu_tot} CU01 closures across {len(cu_shards)} shards ({cu_wire_b:,} wire B)", flush=True)

    # 5 & 6. hs_still_panels & hs_motion_panels_swfs
    print("[5/7] Building hs_still_panels and [6/7] hs_motion_panels_swfs...", flush=True)
    img_candidates = sorted([
        p for p in pack_root.rglob("*")
        if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".gif")
        and "archive/data/plugins" not in p.as_posix()
    ])
    still_rows: list[tuple[str, str, bytes, str, int]] = []
    still_shards: list[str] = []
    mot_rows: list[tuple[str, str, bytes, str, int]] = []
    mot_shards: list[str] = []
    still_tot = still_wire_b = still_raw_b = 0
    mot_tot = mot_wire_b = mot_raw_b = 0

    # Stride evenly across all image/GIF files in Asset_Pack so all Acts 1-7 & side stories are covered
    gif_files = [p for p in img_candidates if p.suffix.lower() == ".gif"]
    rast_files = [p for p in img_candidates if p.suffix.lower() in (".png", ".jpg", ".jpeg")]
    gif_step = max(1, len(gif_files) // max(1, args.max_anim_gifs * 2))
    for gp in gif_files[::gif_step]:
        if mot_tot >= args.max_anim_gifs and still_tot >= args.max_still_panels // 2:
            break
        raw_g = gp.read_bytes()
        rel_g = gp.relative_to(pack_root).as_posix()
        is_anim = len(raw_g) >= 14 and raw_g.find(b",", raw_g.find(b",", 13) + 1) >= 0
        if is_anim and mot_tot < args.max_anim_gifs:
            enc_m = _encode_anim_gif_cpu(raw_g)
            if enc_m is not None:
                mot_rows.append((f"motion/{rel_g}.cca3", "application/x-cca3-mot1", enc_m[0], f"panel_{_canon_stem(rel_g)}", enc_m[1]))
                mot_tot += 1; mot_wire_b += len(enc_m[0]); mot_raw_b += enc_m[1]
                if len(mot_rows) >= 128:
                    mot_shards.append(_write_shard(args.out_dir, "motion_panels_swfs", len(mot_shards), mot_rows))
                    mot_rows.clear()
                continue
        if still_tot < args.max_still_panels:
            enc_s = _encode_still_panel_cpu(raw_g)
            if enc_s is not None:
                still_rows.append((f"still/{rel_g}.cca3", "application/x-cca3-img1", enc_s[0], f"panel_{_canon_stem(rel_g)}", enc_s[1]))
                still_tot += 1; still_wire_b += len(enc_s[0]); still_raw_b += enc_s[1]
                if len(still_rows) >= 256:
                    still_shards.append(_write_shard(args.out_dir, "still_panels", len(still_shards), still_rows))
                    still_rows.clear()

    rast_step = max(1, len(rast_files) // max(1, args.max_still_panels - still_tot + 64))
    for rp in rast_files[::rast_step]:
        if still_tot >= args.max_still_panels:
            break
        rel_r = rp.relative_to(pack_root).as_posix()
        enc_s = _encode_still_panel_cpu(rp.read_bytes())
        if enc_s is not None:
            still_rows.append((f"still/{rel_r}.cca3", "application/x-cca3-img1", enc_s[0], f"panel_{_canon_stem(rel_r)}", enc_s[1]))
            still_tot += 1; still_wire_b += len(enc_s[0]); still_raw_b += enc_s[1]
            if len(still_rows) >= 256:
                still_shards.append(_write_shard(args.out_dir, "still_panels", len(still_shards), still_rows))
                still_rows.clear()

    # Add MP4 video MUX1 clips + demuxed SWF1 closures to hs_motion_panels_swfs
    vid_cfg = DEFAULT_MUX_REENCODE_CONFIG._replace(motion_max_dim=160, motion_fps=8, motion_chunk_frames=8)
    for vp in sorted(pack_root.rglob("*.mp4"))[:24]:
        vr = video_mux_closure(vp, "mp4", vid_cfg)
        if vr is not None:
            w_v, _ = encode_closure(vr[0])
            if _has_ge2_root_children(w_v):
                rel_v = vp.relative_to(pack_root).as_posix()
                raw_v = max(len(w_v), vr[2] * 160 * 120 * 3)
                mot_rows.append((f"motion/mp4/{rel_v}.cca3", "application/x-cca3-mux1", w_v, f"vid_{_canon_stem(rel_v)}", raw_v))
                mot_tot += 1; mot_wire_b += len(w_v); mot_raw_b += raw_v

    # Include compact SWF1 demuxed closures across non-twin SWFs
    swf_cfg = DEFAULT_MUX_REENCODE_CONFIG._replace(image_quant_shift=2, audio_quant_shift=2)
    for swf_p in all_swfs[::3]:
        if swf_p.stat().st_size > 2_500_000:
            continue
        sr = swf_mux_closure(swf_p.read_bytes(), swf_cfg)
        if sr is not None:
            w_s, _ = encode_closure(sr[0])
            if _has_ge2_root_children(w_s):
                rel_s = swf_p.relative_to(pack_root).as_posix()
                mot_rows.append((f"motion/swf1/{rel_s}.cca3", "application/x-cca3-swf1", w_s, f"swf_{_canon_stem(rel_s)}", max(len(w_s), swf_p.stat().st_size)))
                mot_tot += 1; mot_wire_b += len(w_s); mot_raw_b += max(len(w_s), swf_p.stat().st_size)
                if len(mot_rows) >= 128:
                    mot_shards.append(_write_shard(args.out_dir, "motion_panels_swfs", len(mot_shards), mot_rows))
                    mot_rows.clear()

    if still_rows:
        still_shards.append(_write_shard(args.out_dir, "still_panels", len(still_shards), still_rows))
        still_rows.clear()
    if mot_rows:
        mot_shards.append(_write_shard(args.out_dir, "motion_panels_swfs", len(mot_shards), mot_rows))
        mot_rows.clear()
    stats["hs_still_panels"] = {"records": still_tot, "wire_bytes": still_wire_b, "raw_bytes": still_raw_b, "shards": still_shards}
    stats["hs_motion_panels_swfs"] = {"records": mot_tot, "wire_bytes": mot_wire_b, "raw_bytes": mot_raw_b, "shards": mot_shards}
    print(f"  -> still_panels={still_tot} ({len(still_shards)} shards), motion_panels_swfs={mot_tot} ({len(mot_shards)} shards)", flush=True)

    # 7. hs_audio_opus (>95% Opus perceptual reference 1D chirplets from Asset_Pack + homestuckarchive.zip + SWF soundtracks)
    print("[7/7] Building hs_audio_opus (>95% Opus perceptual reference AUD1 chirplet closures)...", flush=True)
    aud_cfg = MuxReencodeConfig(
        audio_opus_bitrate_bps=24000, audio_sample_rate=16000, audio_channels=1,
        audio_window=32, audio_arrival_windows=64, audio_chirp_rate_idx=1,
        audio_quant_shift=1, audio_deadzone=1,
    )
    aud_rows: list[tuple[str, str, bytes, str, int]] = []
    aud_shards: list[str] = []
    aud_tot = aud_wire_b = aud_raw_b = 0
    clip_samples = 65536  # ~4.1s @ 16 kHz per AUD1 closure

    def _ingest_pcm_clips(pcm_t: torch.Tensor, label_nm: str, parent_tag: str, max_clips: int = 3) -> None:
        nonlocal aud_tot, aud_wire_b, aud_raw_b
        p1 = pcm_t[:, 0] if pcm_t.ndim == 2 else pcm_t.reshape(-1)
        n_s = int(p1.shape[0])
        if n_s < 8192:
            return
        n_c = min(max_clips, max(1, n_s // clip_samples))
        for c_i in range(n_c):
            lo_s = c_i * clip_samples
            seg = p1[lo_s:min(n_s, lo_s + clip_samples)]
            if int(seg.shape[0]) < 8192:
                break
            roots, _, seg_cap = pcm_to_chirplet_roots(seg, aud_cfg)
            cl = DeclaredClosure(b"AUD1", struct.pack("<IIIHH", int(seg.numel()), seg_cap, aud_cfg.audio_sample_rate, 1, 32), roots, -1.0)
            w_a, _ = encode_closure(cl)
            if _has_ge2_root_children(w_a):
                raw_a = int(seg.numel()) * 2
                aud_rows.append((f"audio/{label_nm}_c{c_i}.cca3", "application/x-cca3-aud1", w_a, parent_tag, raw_a))
                aud_tot += 1; aud_wire_b += len(w_a); aud_raw_b += raw_a
                if len(aud_rows) >= 128:
                    aud_shards.append(_write_shard(args.out_dir, "audio_opus", len(aud_shards), aud_rows))
                    aud_rows.clear()

    aud_tasks: list[tuple[object, str, float, str, str, int]] = []
    for ap_f in sorted(pack_root.rglob("*")):
        if ap_f.is_file() and ap_f.suffix.lower() in (".mp3", ".ogg", ".oga", ".wav", ".flac", ".m4a"):
            rel_a = ap_f.relative_to(pack_root).as_posix()
            aud_tasks.append((ap_f, ap_f.suffix.lstrip(".").lower(), 16.0, rel_a, f"aud_{_canon_stem(rel_a)}", 3))

    if args.archive_zip.is_file():
        zfd = os.open(args.archive_zip, os.O_RDONLY)
        try:
            z_aud_cnt = 0
            for nm, usz, sl in iter_zip_stream_slices(args.archive_zip):
                ext_z = nm.rsplit(".", 1)[-1].lower() if "." in nm else ""
                if ext_z in ("mp3", "ogg", "oga", "wav", "flac", "m4a") and 4096 <= usz <= 25_000_000:
                    rb = os.pread(zfd, sl.deflate_bytes or usz, sl.offset)
                    raw_z = zlib.decompress(rb, -15)[:usz] if sl.deflate_bytes else rb
                    aud_tasks.append((raw_z, ext_z, 14.0, f"zip_{Path(nm).stem}", f"zaud_{_canon_stem(nm)}", 2))
                    z_aud_cnt += 1
                    if z_aud_cnt >= 96:
                        break
        finally:
            os.close(zfd)

    seen_swf_aud: set[str] = set()
    for swf_p in all_swfs:
        c_st = _canon_stem(swf_p.name)
        if c_st in seen_swf_aud or len(seen_swf_aud) >= 160:
            continue
        blobs = _extract_swf_sound_blobs(swf_p.read_bytes())
        if not blobs:
            continue
        seen_swf_aud.add(c_st)
        raw_s, ext_s = max(blobs, key=lambda kv: len(kv[0]))
        aud_tasks.append((raw_s, ext_s, 13.0, f"swf_ost_{swf_p.stem}", f"swf_{c_st}", 2))

    def _run_aud_one(t_arg: tuple[object, str, float, str, str, int]):
        src_in, ext_i, max_d, lbl, ptag, m_cl = t_arg
        tr = opus_reference_transcode_pcm(src_in, ext_i, aud_cfg, max_duration_s=max_d)
        return (tr[0], lbl, ptag, m_cl) if tr is not None else None

    with ThreadPoolExecutor(max_workers=10) as tpool:
        for res_a in tpool.map(_run_aud_one, aud_tasks):
            if res_a is not None:
                _ingest_pcm_clips(*res_a)

    if aud_rows:
        aud_shards.append(_write_shard(args.out_dir, "audio_opus", len(aud_shards), aud_rows))
        aud_rows.clear()
    stats["hs_audio_opus"] = {"records": aud_tot, "wire_bytes": aud_wire_b, "raw_bytes": aud_raw_b, "shards": aud_shards}
    print(f"  -> {aud_tot} AUD1 Opus chirplet closures across {len(aud_shards)} shards ({aud_wire_b:,} wire B)", flush=True)

    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)
    tot_disk_b = sum(p.stat().st_size for p in args.out_dir.glob("*.parquet"))
    summary = {
        "out_dir": str(args.out_dir),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "peak_rss_mb": round(rss_mb, 2),
        "total_parquet_bytes": tot_disk_b,
        "total_records": sum(int(v["records"]) for v in stats.values()),
        "sources": stats,
    }
    write_json_atomic(args.out_dir / "manifest.json", summary)
    write_json_atomic(args.report, summary)
    print(f"[DONE] Materialized {summary['total_records']:,} Homestuck records ({tot_disk_b / (1024*1024):.1f} MiB Parquet) in {summary['elapsed_s']}s (RSS={rss_mb:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
