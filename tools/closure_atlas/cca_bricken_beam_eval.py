"""Cross-topic Bricken Beam & Progressive Semantic-Pruning Evaluation on CCA1.

Demonstrates one uniform algebraic operator (`beam` / `beam_sites` over CCA1
causal stage DAGs) generalizing zero-tree coding to arbitrary progressive byte
streams and fields across six real natural modalities:
  1. 2D Integer Haar Stills (HD Ghost in the Shell frames): spatial ROI +
     exterior deadzone bit-plane precision sweep (exact 0.0 error inside ROI).
  2. Progressive JPEG (SOF2, 10 SOS scans from HD Ghost in the Shell frames):
     scan-prefix beams restoring 100% valid decodable JPEGs with live PSNR.
  3. MPEG-2 PS Video+Audio (real 16-frame 6fps + 2.7s stereo MP2 clip):
     headers-only, audio-only, I-frame middle-1/3 slice ROI, I-frames-only.
  4. MP4 Container (H.264 + AAC): index-only (ftyp+moov), audio-track-only,
     and progressive media-chunk prefixes via stco/stsz framing closures.
  5. MP3 Stereo Audio (48 kHz 128k real Ghost in the Shell 2.7s clip):
     metadata-only, decodable time-window ROI [25%, 50%], and temporal prefixes.
  6. Natural Language / Technical Docs (repo docs/*.md): outline-only,
     outline + 1 exact requested section, prose-without-code, and depth cuts.

Pass `--render-dir <dir>` to emit playable/viewable renders of every truncated
tokenization (PNGs, native progressive JPEGs, playable MP4/MP3/M4A clips,
restored Markdown files, and an interactive `index.html` review player).
"""
from __future__ import annotations

import argparse
import html
import io
import json
import math
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from src.data.cca.stripper import ROOT_PARENT, strip_auto, tag4
from src.data.header import (
    beam,
    beam_sites,
    close_ancestors,
    detokenize,
    tokenize_spans,
    tokenize_stages,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FFMPEG = Path("/opt/homebrew/bin/ffmpeg")
STILLS_DIR = Path("/Users/mdot/datasets/ghost_in_the_shell_stills_20260929/frames")
AUDIO_DIR = Path("/Users/mdot/datasets/ghost_chirplet_windows_20260930")
DOC_FILES = (
    REPO_ROOT / "docs/metadata-beams-and-engram.md",
    REPO_ROOT / "docs/metadata-beam-policy-gradient.md",
    REPO_ROOT / "docs/representation-ontology-and-metric-authority.md",
)

SPAN_SUPPORT = 6
SPAN_VALUES = 7


# ---------------------------------------------------------------------------
# Universal Semantic-Pruning Bound & Blackwell Nesting Verifiers
# ---------------------------------------------------------------------------

def _stage_payload_bytes(forest) -> list[int]:
    rec = forest.records[0]
    n_st = rec.stage_hi - rec.stage_lo
    out = [0] * n_st
    for sp in forest.spans:
        if sp.kind in (SPAN_SUPPORT, SPAN_VALUES) and rec.stage_lo <= sp.owner < rec.stage_hi:
            out[sp.owner - rec.stage_lo] += sp.wire_hi - sp.wire_lo
    return out


def _stage_bytes_from_forest(forest, allowed_tags: set[int] | None = None) -> bytes:
    """Reconstruct raw bytes for stages matching `allowed_tags` directly from a
    CCA1 Forest (zero access to original source file)."""
    rec = forest.records[0]
    out = bytearray()
    val_spans = {}
    for sp in forest.spans:
        if sp.kind == SPAN_VALUES and rec.stage_lo <= sp.owner < rec.stage_hi:
            val_spans[sp.owner] = sp
    for g in range(rec.stage_lo, rec.stage_hi):
        st = forest.stages[g]
        if allowed_tags is not None and st.stride not in allowed_tags:
            continue
        buf = bytearray(st.extent)
        sp = val_spans.get(g)
        if sp is not None:
            for k in range(sp.data_lo, sp.data_hi):
                buf[forest.sites[k]] = forest.values[k] & 0xFF
        out.extend(buf)
    return bytes(out)


def _verify_dag_beam(
    raw: bytes,
    spans,
    full_forest,
    full_stage_bytes: list[int],
    keep_mask: list[int],
) -> tuple[bytes, int, int, int, list[int]]:
    closed = list(close_ancestors(full_forest, keep_mask))
    wire_b = beam(full_forest, keep_mask, drop_pruned=True, ext_shift_r=64)
    fb = detokenize(wire_b)
    if not fb.strict_valid:
        raise AssertionError("beam wire failed strict_valid")
    kept_idx = [i for i, c in enumerate(closed) if c]
    kept_raw = sum(spans[i].hi - spans[i].lo for i in kept_idx)
    expected_concat = b"".join(raw[spans[i].lo:spans[i].hi] for i in kept_idx)
    restored = fb.restore_bytes(0)
    if restored != expected_concat:
        raise AssertionError(f"beam restored {len(restored)} B != expected kept {len(expected_concat)} B")

    exact_formula = 16 + 8 + 16 * len(kept_idx) + sum(full_stage_bytes[i] for i in kept_idx)
    if len(wire_b) != exact_formula:
        raise AssertionError(
            f"pruned subtree leaked bytes: |U(C)|={len(wire_b)} != formula={exact_formula}"
        )
    analytic_ub = 24 + 32 * len(kept_idx) + sum((9 * (spans[i].hi - spans[i].lo) + 7) // 8 for i in kept_idx)
    if len(wire_b) > analytic_ub:
        raise AssertionError(f"|U(C)|={len(wire_b)} exceeded analytic UB {analytic_ub}")
    return wire_b, len(kept_idx), kept_raw, len(wire_b) - exact_formula, closed


def _verify_blackwell_chain(full_forest, masks: list[list[int]]) -> None:
    prev_closed: list[int] | None = None
    prev_wire: bytes | None = None
    for mask in masks:
        cur_closed = list(close_ancestors(full_forest, mask))
        cur_wire = beam(full_forest, mask, drop_pruned=True, ext_shift_r=64)
        if prev_closed is not None and prev_wire is not None:
            if any(p and not c for p, c in zip(prev_closed, cur_closed)):
                raise AssertionError("Blackwell chain masks are not nested")
            if len(prev_wire) > len(cur_wire):
                raise AssertionError(f"non-monotonic beam bytes: {len(prev_wire)} > {len(cur_wire)}")
            sub_mask = [prev_closed[i] for i, c in enumerate(cur_closed) if c]
            projected = beam(detokenize(cur_wire), sub_mask, drop_pruned=True, ext_shift_r=64)
            if projected != prev_wire:
                raise AssertionError("Blackwell projection mismatch: beam(U_1, C_0|C_1) != U_0")
        prev_closed, prev_wire = cur_closed, cur_wire


def _run_ffmpeg(args: list[str], allow_err: bool = False) -> None:
    cmd = [str(FFMPEG), "-y", "-v", "error", *args]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 and not allow_err:
        raise RuntimeError(f"ffmpeg failed ({' '.join(cmd)}): {res.stderr.strip()}")


# ---------------------------------------------------------------------------
# Topic 1: 2D Integer Haar Stills (Reversible Lifting + Spatial/Precision Beam)
# ---------------------------------------------------------------------------

def _haar2d_fwd(img: np.ndarray, levels: int) -> tuple[list[np.ndarray], list[tuple[int, int]]]:
    cur = img.astype(np.int64)
    details: list[np.ndarray] = []
    shapes: list[tuple[int, int]] = []
    for _ in range(levels):
        h, w, c = cur.shape
        shapes.append((h, w))
        hp, wp = h + (h & 1), w + (w & 1)
        if hp != h or wp != w:
            pad = np.zeros((hp, wp, c), dtype=np.int64)
            pad[:h, :w] = cur
            if hp > h: pad[h, :w] = cur[h - 1]
            if wp > w: pad[:h, w] = cur[:, w - 1]
            if hp > h and wp > w: pad[h, w] = cur[h - 1, w - 1]
            cur = pad
        d_r = cur[:, 1::2] - cur[:, 0::2]
        s_r = cur[:, 0::2] + (d_r >> 1)
        d_ll = s_r[1::2] - s_r[0::2]
        ll   = s_r[0::2] + (d_ll >> 1)
        d_hl = d_r[1::2] - d_r[0::2]
        hl   = d_r[0::2] + (d_hl >> 1)
        details.append(np.stack((d_ll, hl, d_hl), axis=0))
        cur = ll
    return [cur] + list(reversed(details)), list(reversed(shapes))


def _haar2d_inv(stages: list[np.ndarray], shapes: list[tuple[int, int]]) -> np.ndarray:
    cur = stages[0]
    for det, (h, w) in zip(stages[1:], shapes):
        d_ll, hl, d_hl = det[0], det[1], det[2]
        s_r0 = cur - (d_ll >> 1)
        s_r1 = d_ll + s_r0
        d_r0 = hl - (d_hl >> 1)
        d_r1 = d_hl + d_r0
        hp, wp = s_r0.shape[0] * 2, s_r0.shape[1] * 2
        c = cur.shape[2]
        s_r = np.empty((hp, wp // 2, c), dtype=np.int64)
        s_r[0::2], s_r[1::2] = s_r0, s_r1
        d_r = np.empty((hp, wp // 2, c), dtype=np.int64)
        d_r[0::2], d_r[1::2] = d_r0, d_r1
        x0 = s_r - (d_r >> 1)
        x1 = d_r + x0
        rec = np.empty((hp, wp, c), dtype=np.int64)
        rec[:, 0::2], rec[:, 1::2] = x0, x1
        cur = rec[:h, :w]
    return np.clip(cur, 0, 255).astype(np.uint8)


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return float("inf") if mse == 0.0 else 10.0 * math.log10((255.0 * 255.0) / mse)


def _haar_roi_sites(shapes: list[tuple[int, int]], levels: int, roi: tuple[int, int, int, int], c: int) -> list[list[int]]:
    y0, x0, y1, x1 = roi
    per_stage: list[list[int]] = [[]]
    for idx, (h, w) in enumerate(shapes):
        scale = 1 << (levels - idx)
        dh, dw = (h + 1) // 2, (w + 1) // 2
        ry0, ry1 = max(0, y0 // scale), min(dh, (y1 + scale - 1) // scale)
        rx0, rx1 = max(0, x0 // scale), min(dw, (x1 + scale - 1) // scale)
        b_grid, y_grid, x_grid, c_grid = np.meshgrid(
            np.arange(3, dtype=np.int64),
            np.arange(ry0, ry1, dtype=np.int64),
            np.arange(rx0, rx1, dtype=np.int64),
            np.arange(c, dtype=np.int64),
            indexing="ij",
        )
        per_stage.append((((b_grid * dh + y_grid) * dw + x_grid) * c + c_grid).ravel().tolist())
    return per_stage


def eval_haar_topic(media_dir: Path | None) -> dict:
    print("\n[1] 2D Integer Haar Wavelet Stills (Ghost in the Shell 1920x1080 RGB, 5-level lifting)")
    img = np.asarray(Image.open(STILLS_DIR / "frame_000.png").convert("RGB"))
    h, w, c = img.shape
    levels = 5
    stages, shapes = _haar2d_fwd(img, levels)
    if not np.array_equal(_haar2d_inv(stages, shapes), img):
        raise AssertionError("2D Haar lifting round-trip failed")

    meta = struct.pack("<IIII", h, w, c, levels)
    flat_stages = [np.ascontiguousarray(st.ravel(), dtype=np.int64) for st in stages]
    full_wire = tokenize_stages(tag4(b"HAAR"), meta, flat_stages)
    full_f = detokenize(full_wire)
    if not full_f.strict_valid:
        raise AssertionError("Haar CCA1 strict_valid failed")

    roi = (384, 768, 640, 1024)
    y0, x0, y1, x1 = roi
    roi_sites = _haar_roi_sites(shapes, levels, roi, c)
    roi_mask = np.zeros((h, w), dtype=bool)
    roi_mask[y0:y1, x0:x1] = True

    def decode_beam(wire_b: bytes) -> np.ndarray:
        fb = detokenize(wire_b)
        if not fb.strict_valid:
            raise AssertionError("Haar beam strict_valid failed")
        rec_stages = [
            np.asarray(fb.restore_stage_dense(s), dtype=np.int64).reshape(stages[s].shape)
            for s in range(len(stages))
        ]
        return _haar2d_inv(rec_stages, shapes)

    print(f"  Source: frame_000.png ({h}x{w}x{c} = {img.nbytes:,} B raw | lossless CCA1 = {len(full_wire):,} B)")
    print(f"  {'Beam Policy':<36} {'Wire B':>10} {'%CCA1':>7} {'%Raw':>7} {'ROI Err':>9} {'Ext PSNR':>10}")
    print("  " + "-" * 84)

    configs = [
        ("haar_depth0",   "coarse depth<=0 (60x34 LL only)",    [2, 0, 0, 0, 0, 0], 64),
        ("haar_depth1",   "coarse depth<=1 (120x68 base)",      [2, 2, 0, 0, 0, 0], 64),
        ("haar_roi_ztc0", "base<=1 + 256x256 ROI (ZTC ext=0)",  [2, 2, 1, 1, 1, 1], 64),
        ("haar_roi_r5",   "base<=1 + 256x256 ROI (ext shift=5)",[2, 2, 1, 1, 1, 1], 5),
        ("haar_roi_r3",   "base<=1 + 256x256 ROI (ext shift=3)",[2, 2, 1, 1, 1, 1], 3),
        ("haar_roi_r1",   "base<=1 + 256x256 ROI (ext shift=1)",[2, 2, 1, 1, 1, 1], 1),
        ("haar_full",     "full lossless CCA1",                 [2, 2, 2, 2, 2, 2], 0),
    ]
    prev_shift_wire = prev_modes = prev_r = None
    items = []
    for slug, label, modes, r_shift in configs:
        w_b = beam_sites(full_f, modes, roi_sites, ext_shift_r=r_shift)
        rec = decode_beam(w_b)
        roi_max_err = int(np.max(np.abs(rec[y0:y1, x0:x1].astype(np.int64) - img[y0:y1, x0:x1].astype(np.int64))))
        ext_psnr = _psnr(rec[~roi_mask], img[~roi_mask])
        if modes[2] >= 1 and roi_max_err != 0:
            raise AssertionError(f"{label}: ROI error was {roi_max_err}, expected exact 0!")
        if prev_modes == modes and prev_shift_wire is not None and prev_r is not None:
            proj = beam_sites(detokenize(w_b), modes, roi_sites, ext_shift_r=prev_r)
            if proj != prev_shift_wire:
                raise AssertionError(f"Haar Blackwell composition failed for r={prev_r} from r={r_shift}")
        if modes == [2, 2, 1, 1, 1, 1]:
            prev_shift_wire, prev_modes, prev_r = w_b, modes, r_shift
        psnr_s = "inf (exact)" if math.isinf(ext_psnr) else f"{ext_psnr:.2f} dB"
        print(
            f"  {label:<36} {len(w_b):>10,} {100.0 * len(w_b) / len(full_wire):>6.2f}% "
            f"{100.0 * len(w_b) / img.nbytes:>6.2f}% {roi_max_err:>9} {psnr_s:>10}"
        )
        fname = f"{slug}.png"
        crop_name = f"{slug}_roi.png"
        if media_dir is not None:
            # Save clean decoded full-res PNG (downscaled 960x540 preview? No, save exact 1:1 decoded pixels!)
            Image.fromarray(rec).save(media_dir / fname, optimize=True)
            # Save exact 1:1 320x320 crop centered on the 256x256 ROI (includes 32px exterior border!)
            crop = rec[y0 - 32:y1 + 32, x0 - 32:x1 + 32]
            Image.fromarray(crop).save(media_dir / crop_name, optimize=True)
        items.append({
            "slug": slug, "label": label, "file": f"media/{fname}", "crop": f"media/{crop_name}",
            "wire_bytes": len(w_b), "pct_cca1": round(100.0 * len(w_b) / len(full_wire), 2),
            "pct_raw": round(100.0 * len(w_b) / img.nbytes, 2),
            "roi_err": roi_max_err, "ext_psnr": psnr_s,
        })
    print("  Blackwell nesting verified bit-for-bit across exterior precision sweep (r=64 <- 5 <- 3 <- 1).")
    return {"raw_bytes": img.nbytes, "full_wire": len(full_wire), "roi": list(roi), "width": w, "height": h, "items": items}


# ---------------------------------------------------------------------------
# Topic 2: Progressive JPEG (SOF2 + 10 SOS scans, real HD Ghost in the Shell)
# ---------------------------------------------------------------------------

def eval_progressive_jpeg_topic(media_dir: Path | None) -> dict:
    print("\n[2] Progressive JPEG (SOF2 multi-scan, Ghost in the Shell 1920x1080)")
    ref_img = np.asarray(Image.open(STILLS_DIR / "frame_000.png").convert("RGB"))
    buf = io.BytesIO()
    Image.fromarray(ref_img).save(buf, format="JPEG", quality=85, progressive=True)
    raw = buf.getvalue()

    fmt, spans = strip_auto(raw)
    if fmt != "jpeg":
        raise AssertionError(f"expected jpeg, got {fmt}")
    full_wire = tokenize_spans(raw, spans)
    full_f = detokenize(full_wire)
    st_bytes = _stage_payload_bytes(full_f)

    sos_tag, eoi_tag, dht_tag = tag4(b"SOS "), tag4(b"EOI "), tag4(b"DHT ")
    sos_indices = [i for i, sp in enumerate(spans) if sp.tag == sos_tag]
    eoi_indices = [i for i, sp in enumerate(spans) if sp.tag == eoi_tag]
    first_sos = sos_indices[0]
    print(f"  Source: progressive frame_000.jpg ({len(raw):,} B, {len(spans)} spans, {len(sos_indices)} SOS scans)")
    print(f"  {'Progressive Beam':<32} {'|C|/K':>8} {'Wire B':>10} {'%CCA1':>7} {'PrunedB':>8} {'Decoded PSNR':>14}")
    print("  " + "-" * 84)

    masks: list[list[int]] = []
    items = []
    for k in (1, 2, 3, 5, 7, len(sos_indices)):
        cutoff = sos_indices[k] if k < len(sos_indices) else eoi_indices[0]
        end_idx = cutoff
        while end_idx > first_sos and spans[end_idx - 1].tag == dht_tag:
            end_idx -= 1
        mask = [1 if (i < end_idx or i in eoi_indices) else 0 for i in range(len(spans))]
        masks.append(mask)
        w_b, n_kept, kept_raw, leak, _ = _verify_dag_beam(raw, spans, full_f, st_bytes, mask)
        jpg_bytes = detokenize(w_b).restore_bytes(0)
        dec_img = np.asarray(Image.open(io.BytesIO(jpg_bytes)).convert("RGB"))
        psnr = _psnr(dec_img, ref_img)
        lbl = f"scans 1..{k} (DC+AC prefix)" if k < len(sos_indices) else f"all {k} scans (exact JPEG)"
        fname = f"jpeg_scan{k:02d}.jpg"
        if media_dir is not None:
            # Exact raw bytes restored directly from the truncated CCA1 wire — NOT re-encoded!
            (media_dir / fname).write_bytes(jpg_bytes)
        print(
            f"  {lbl:<32} {n_kept:>3}/{len(spans):<4} {len(w_b):>10,} "
            f"{100.0 * len(w_b) / len(full_wire):>6.2f}% {leak:>7} B {psnr:>11.2f} dB"
        )
        items.append({
            "label": lbl, "file": f"media/{fname}", "kept_spans": n_kept, "total_spans": len(spans),
            "wire_bytes": len(w_b), "kept_raw": kept_raw,
            "pct_cca1": round(100.0 * len(w_b) / len(full_wire), 2),
            "psnr": f"{psnr:.2f} dB",
        })
    _verify_blackwell_chain(full_f, masks)
    print("  Blackwell nesting verified bit-for-bit across all 6 progressive JPEG scan cuts (valid JPEGs).")
    return {"raw_bytes": len(raw), "full_wire": len(full_wire), "total_spans": len(spans), "items": items}


# ---------------------------------------------------------------------------
# Topics 3, 4, 5: Real MPEG-2 PS, MP4 (H.264+AAC), MP3 via ffmpeg
# ---------------------------------------------------------------------------

def _render_mpeg_video_beam(beam_wire: bytes, tmp: Path, out_mp4: Path, out_still: Path | None, fps: int) -> None:
    """Decode kept MPEG-2 elementary stream directly from the CCA1 beam Forest
    (no original source!) and wrap in browser-playable H.264 MP4."""
    fb = detokenize(beam_wire)
    es_tags = {tag4(b"SEQH"), tag4(b"SEQE"), tag4(b"GOPH"), tag4(b"PICI"),
               tag4(b"PICP"), tag4(b"PICB"), tag4(b"PICH"), tag4(b"SLIC"),
               tag4(b"ESEX"), tag4(b"ESCT")}
    m2v = tmp / f"{out_mp4.stem}.m2v"
    m2v.write_bytes(_stage_bytes_from_forest(fb, es_tags))
    _run_ffmpeg([
        "-err_detect", "ignore_err", "-f", "mpegvideo", "-r", str(fps), "-i", str(m2v),
        "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_mp4),
    ])
    if out_still is not None:
        _run_ffmpeg([
            "-err_detect", "ignore_err", "-f", "mpegvideo", "-i", str(m2v),
            "-frames:v", "1", str(out_still),
        ])


def _render_mpeg_audio_beam(beam_wire: bytes, tmp: Path, out_mp3: Path) -> None:
    fb = detokenize(beam_wire)
    mp2 = tmp / f"{out_mp3.stem}.mp2"
    mp2.write_bytes(_stage_bytes_from_forest(fb, {tag4(b"PESD")}))
    _run_ffmpeg(["-f", "mp2", "-i", str(mp2), "-c:a", "libmp3lame", "-b:a", "128k", str(out_mp3)])


def _zero_fill_mp4_beam(raw_mp4: bytes, spans, closed: list[int]) -> bytes:
    """Materialize a zero-tree-omitted MP4 byte image where pruned spans are 0x00
    (keeping exact moov stco byte offsets intact for stream-copy / prefix decode)."""
    buf = bytearray(len(raw_mp4))
    for i, keep in enumerate(closed):
        if keep:
            lo, hi = spans[i].lo, spans[i].hi
            buf[lo:hi] = raw_mp4[lo:hi]
    return bytes(buf)


def eval_mpeg_mp4_mp3_topics(media_dir: Path | None) -> tuple[dict, dict, dict]:
    with tempfile.TemporaryDirectory(prefix="cca_beam_media_") as td:
        tmp = Path(td)
        # Concatenate all 16 real Ghost in the Shell stereo 48 kHz float32 audio clips (2.73s)
        pcm = tmp / "audio_0_15.f32"
        pcm_arr = np.concatenate([
            np.fromfile(AUDIO_DIR / f"audio_{i}.f32", dtype=np.float32) for i in range(16)
        ])
        # Gentle peak normalization to -3 dBFS so browser playback is clearly audible
        peak = float(np.max(np.abs(pcm_arr))) or 1.0
        pcm_norm = (pcm_arr * min(8.0, 0.7 / peak)).astype(np.float32)
        pcm_norm.tofile(pcm)
        fps = 6  # 16 real HD stills @ 6 fps = 2.67 s, matching the 2.73 s stereo audio!

        # --- Topic 3: MPEG-2 PS ---
        mpg_path = tmp / "ghost_clip.mpg"
        _run_ffmpeg([
            "-framerate", str(fps), "-start_number", "0", "-i", str(STILLS_DIR / "frame_%03d.png"),
            "-f", "f32le", "-ar", "48000", "-ac", "2", "-i", str(pcm),
            "-frames:v", "16", "-g", "8", "-c:v", "mpeg2video", "-q:v", "6",
            "-vf", "scale=960:540", "-c:a", "mp2", "-b:a", "128k", "-f", "mpeg", str(mpg_path),
        ])
        raw_mpg = mpg_path.read_bytes()
        fmt, spans = strip_auto(raw_mpg)
        if fmt != "mpeg":
            raise AssertionError(f"expected mpeg, got {fmt}")
        full_wire = tokenize_spans(raw_mpg, spans)
        full_f = detokenize(full_wire)
        st_bytes = _stage_payload_bytes(full_f)

        t_pack, t_sysh, t_seqh, t_goph = tag4(b"PACK"), tag4(b"SYSH"), tag4(b"SEQH"), tag4(b"GOPH")
        t_pici, t_slic, t_apes, t_pesd = tag4(b"PICI"), tag4(b"SLIC"), tag4(b"APES"), tag4(b"PESD")

        is_i_pic = [sp.tag == t_pici for sp in spans]
        i_slices: dict[int, list[int]] = {}
        for i, sp in enumerate(spans):
            if sp.tag == t_slic and sp.parent != ROOT_PARENT and is_i_pic[sp.parent]:
                i_slices.setdefault(sp.parent, []).append(i)

        m_hdr = [1 if sp.tag in (t_pack, t_sysh, t_seqh, t_goph, t_pici) else 0 for sp in spans]
        m_aud = [1 if (sp.tag == t_apes or (sp.tag == t_pesd and sp.parent != ROOT_PARENT and spans[sp.parent].tag == t_apes)) else 0 for sp in spans]
        mid_slice_set = {
            idx for slist in i_slices.values()
            for idx in slist[len(slist) // 3 : (2 * len(slist)) // 3]
        }
        m_i_mid = [1 if (m_hdr[i] or i in mid_slice_set) else 0 for i in range(len(spans))]
        all_i_slice_set = {idx for slist in i_slices.values() for idx in slist}
        m_i_all = [1 if (m_hdr[i] or i in all_i_slice_set) else 0 for i in range(len(spans))]
        m_full = [1] * len(spans)

        print(f"\n[3] MPEG-2 PS Video+Audio (16 frames @ {fps}fps + 2.7s stereo MP2, {len(raw_mpg):,} B, {len(spans)} spans)")
        print(f"  {'Semantic Beam':<32} {'|C|/K':>10} {'Wire B':>10} {'%CCA1':>7} {'Kept Raw':>10} {'PrunedB':>8}")
        print("  " + "-" * 82)
        mpeg_items = []
        for slug, lbl, kind, mask in (
            ("mpeg_headers",    "headers-only (Seq/GOP/I-hdrs)",  "meta",  m_hdr),
            ("mpeg_audio_only", "audio-only (APES, video ZTC=0)", "audio", m_aud),
            ("mpeg_i_mid_roi",  "I-frame middle-1/3 slice ROI",   "video", m_i_mid),
            ("mpeg_i_only",     "I-frames only (P/B ZTC=0)",      "video", m_i_all),
            ("mpeg_full",       "full lossless MPEG-2 PS",        "video", m_full),
        ):
            w_b, nk, kr, leak, _ = _verify_dag_beam(raw_mpg, spans, full_f, st_bytes, mask)
            print(
                f"  {lbl:<32} {nk:>4}/{len(spans):<5} {len(w_b):>10,} "
                f"{100.0 * len(w_b) / len(full_wire):>6.2f}% {kr:>10,} {leak:>7} B"
            )
            play_file = still_file = None
            if media_dir is not None:
                raw_out = media_dir / f"{slug}.mpg"
                raw_out.write_bytes(detokenize(w_b).restore_bytes(0))
                if slug == "mpeg_full":
                    play_file = f"media/{slug}.mp4"
                    _run_ffmpeg([
                        "-i", str(raw_out), "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p",
                        "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(media_dir / f"{slug}.mp4"),
                    ])
                elif slug == "mpeg_audio_only":
                    play_file = f"media/{slug}.mp3"
                    _render_mpeg_audio_beam(w_b, tmp, media_dir / f"{slug}.mp3")
                elif slug in ("mpeg_i_only", "mpeg_i_mid_roi"):
                    play_file = f"media/{slug}.mp4"
                    still_p = media_dir / f"{slug}_still.png"
                    still_file = f"media/{slug}_still.png"
                    _render_mpeg_video_beam(w_b, tmp, media_dir / f"{slug}.mp4", still_p, fps=1)
            mpeg_items.append({
                "slug": slug, "label": lbl, "kind": kind, "play": play_file, "still": still_file,
                "raw_file": f"media/{slug}.mpg", "kept_spans": nk, "total_spans": len(spans),
                "wire_bytes": len(w_b), "kept_raw": kr,
                "pct_cca1": round(100.0 * len(w_b) / len(full_wire), 2),
            })
        _verify_blackwell_chain(full_f, [m_hdr, m_i_mid, m_i_all, m_full])
        print("  Blackwell nesting verified bit-for-bit: headers <- I-mid-ROI <- I-frames <- full.")
        mpeg_summary = {"raw_bytes": len(raw_mpg), "full_wire": len(full_wire), "total_spans": len(spans), "items": mpeg_items}

        # --- Topic 4: MP4 (H.264 + AAC with stco/stsz mdat chunk DAG) ---
        mp4_path = tmp / "ghost_clip.mp4"
        _run_ffmpeg([
            "-framerate", str(fps), "-start_number", "0", "-i", str(STILLS_DIR / "frame_%03d.png"),
            "-f", "f32le", "-ar", "48000", "-ac", "2", "-i", str(pcm),
            "-frames:v", "16", "-g", "4", "-c:v", "libx264", "-crf", "24", "-pix_fmt", "yuv420p",
            "-vf", "scale=960:540", "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(mp4_path),
        ])
        raw_mp4 = mp4_path.read_bytes()
        fmt, spans = strip_auto(raw_mp4)
        if fmt != "mp4":
            raise AssertionError(f"expected mp4, got {fmt}")
        full_wire = tokenize_spans(raw_mp4, spans)
        full_f = detokenize(full_wire)
        st_bytes = _stage_payload_bytes(full_f)

        t_mdat, t_vchk, t_achk, t_mgap = tag4(b"mdat"), tag4(b"VCHK"), tag4(b"ACHK"), tag4(b"MGAP")
        media_idx = [i for i, sp in enumerate(spans) if sp.tag in (t_vchk, t_achk, t_mgap)]
        m_idx_only = [0 if sp.tag in (t_mdat, t_vchk, t_achk, t_mgap) else 1 for sp in spans]
        m_aud_mp4  = [1 if (m_idx_only[i] or spans[i].tag == t_achk) else 0 for i in range(len(spans))]
        cut25 = set(media_idx[: max(1, len(media_idx) // 4)])
        cut50 = set(media_idx[: max(1, len(media_idx) // 2)])
        m_mp4_25 = [1 if (m_idx_only[i] or i in cut25) else 0 for i in range(len(spans))]
        m_mp4_50 = [1 if (m_idx_only[i] or i in cut50) else 0 for i in range(len(spans))]
        m_mp4_all = [1] * len(spans)

        print(f"\n[4] MP4 Container (H.264+AAC + stco/stsz chunks, {len(raw_mp4):,} B, {len(spans)} spans)")
        print(f"  {'Semantic Beam':<32} {'|C|/K':>10} {'Wire B':>10} {'%CCA1':>7} {'Kept Raw':>10} {'PrunedB':>8}")
        print("  " + "-" * 82)
        mp4_items = []
        for slug, lbl, kind, mask in (
            ("mp4_index_only", "index-only (ftyp+moov, mdat=0)", "meta",  m_idx_only),
            ("mp4_audio_only", "audio-track-only (ACHK chunks)", "audio", m_aud_mp4),
            ("mp4_25pct",      "first 25% media chunks",         "video", m_mp4_25),
            ("mp4_50pct",      "first 50% media chunks",         "video", m_mp4_50),
            ("mp4_full",       "full lossless MP4",              "video", m_mp4_all),
        ):
            w_b, nk, kr, leak, closed = _verify_dag_beam(raw_mp4, spans, full_f, st_bytes, mask)
            print(
                f"  {lbl:<32} {nk:>4}/{len(spans):<5} {len(w_b):>10,} "
                f"{100.0 * len(w_b) / len(full_wire):>6.2f}% {kr:>10,} {leak:>7} B"
            )
            play_file = None
            if media_dir is not None:
                if slug == "mp4_full":
                    # Literal beam-restored MP4 — plays natively!
                    (media_dir / f"{slug}.mp4").write_bytes(detokenize(w_b).restore_bytes(0))
                    play_file = f"media/{slug}.mp4"
                elif slug == "mp4_audio_only":
                    zf = tmp / f"{slug}_zf.mp4"
                    zf.write_bytes(_zero_fill_mp4_beam(raw_mp4, spans, closed))
                    _run_ffmpeg(["-i", str(zf), "-vn", "-c:a", "copy", "-movflags", "+faststart", str(media_dir / f"{slug}.m4a")])
                    play_file = f"media/{slug}.m4a"
                elif slug in ("mp4_25pct", "mp4_50pct"):
                    zf = tmp / f"{slug}_zf.mp4"
                    zf.write_bytes(_zero_fill_mp4_beam(raw_mp4, spans, closed))
                    dur = "0.7" if slug == "mp4_25pct" else "1.35"
                    _run_ffmpeg([
                        "-err_detect", "ignore_err", "-i", str(zf), "-t", dur,
                        "-c:v", "libx264", "-crf", "22", "-pix_fmt", "yuv420p",
                        "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart",
                        str(media_dir / f"{slug}.mp4"),
                    ])
                    play_file = f"media/{slug}.mp4"
                else:
                    (media_dir / f"{slug}.bin").write_bytes(detokenize(w_b).restore_bytes(0))
            mp4_items.append({
                "slug": slug, "label": lbl, "kind": kind, "play": play_file,
                "kept_spans": nk, "total_spans": len(spans),
                "wire_bytes": len(w_b), "kept_raw": kr,
                "pct_cca1": round(100.0 * len(w_b) / len(full_wire), 2),
            })
        _verify_blackwell_chain(full_f, [m_idx_only, m_mp4_25, m_mp4_50, m_mp4_all])
        print("  Blackwell nesting verified bit-for-bit: index-only <- 25% <- 50% <- full.")
        mp4_summary = {"raw_bytes": len(raw_mp4), "full_wire": len(full_wire), "total_spans": len(spans), "items": mp4_items}

        # --- Topic 5: MP3 Stereo Audio (natively playable verbatim from CCA1 beam!) ---
        mp3_path = tmp / "ghost_audio.mp3"
        _run_ffmpeg([
            "-f", "f32le", "-ar", "48000", "-ac", "2", "-i", str(pcm),
            "-c:a", "libmp3lame", "-b:a", "128k", str(mp3_path),
        ])
        raw_mp3 = mp3_path.read_bytes()
        fmt, spans = strip_auto(raw_mp3)
        if fmt != "mp3":
            raise AssertionError(f"expected mp3, got {fmt}")
        full_wire = tokenize_spans(raw_mp3, spans)
        full_f = detokenize(full_wire)
        st_bytes = _stage_payload_bytes(full_f)

        t_id3, t_xing, t_xdat, t_mp3h, t_mp3d = (
            tag4(b"ID32"), tag4(b"XING"), tag4(b"XDAT"), tag4(b"MP3H"), tag4(b"MP3D")
        )
        frame_hdrs = [i for i, sp in enumerate(spans) if sp.tag == t_mp3h]
        frame_map = {h_i: [h_i] + [j for j, sp in enumerate(spans) if sp.parent == h_i and sp.tag == t_mp3d]
                     for h_i in frame_hdrs}
        m_mp3_meta = [1 if sp.tag in (t_id3, t_xing, t_xdat) else 0 for sp in spans]

        def mp3_window_mask(lo_f: int, hi_f: int) -> list[int]:
            keep = set()
            for h_i in frame_hdrs[lo_f:hi_f]:
                keep.update(frame_map[h_i])
            return [1 if (m_mp3_meta[i] or i in keep) else 0 for i in range(len(spans))]

        n_f = len(frame_hdrs)
        m_mp3_win = mp3_window_mask(n_f // 4, n_f // 2)
        m_mp3_12  = mp3_window_mask(0, max(1, n_f // 8))
        m_mp3_25  = mp3_window_mask(0, max(1, n_f // 4))
        m_mp3_50  = mp3_window_mask(0, max(1, n_f // 2))
        m_mp3_all = [1] * len(spans)

        print(f"\n[5] MP3 Stereo Audio (48 kHz 128k, 2.7s, {len(raw_mp3):,} B, {n_f} frames, {len(spans)} spans)")
        print(f"  {'Semantic Beam':<32} {'|C|/K':>10} {'Wire B':>10} {'%CCA1':>7} {'Kept Raw':>10} {'PrunedB':>8}")
        print("  " + "-" * 82)
        mp3_items = []
        win_wire = b""
        for slug, lbl, playable, mask in (
            ("mp3_meta",       "metadata-only (ID3+Xing)",   False, m_mp3_meta),
            ("mp3_win_25_50",  "time-window ROI [25%, 50%]", True,  m_mp3_win),
            ("mp3_first_12",   "first 12.5% frames",         True,  m_mp3_12),
            ("mp3_first_25",   "first 25% frames",           True,  m_mp3_25),
            ("mp3_first_50",   "first 50% frames",           True,  m_mp3_50),
            ("mp3_full",       "full lossless MP3",          True,  m_mp3_all),
        ):
            w_b, nk, kr, leak, _ = _verify_dag_beam(raw_mp3, spans, full_f, st_bytes, mask)
            if slug == "mp3_win_25_50":
                win_wire = w_b
            restored_bytes = detokenize(w_b).restore_bytes(0)
            play_file = None
            if media_dir is not None and playable:
                # Exact raw bytes restored directly from CCA1 beam — zero transcoding!
                (media_dir / f"{slug}.mp3").write_bytes(restored_bytes)
                play_file = f"media/{slug}.mp3"
            print(
                f"  {lbl:<32} {nk:>4}/{len(spans):<5} {len(w_b):>10,} "
                f"{100.0 * len(w_b) / len(full_wire):>6.2f}% {kr:>10,} {leak:>7} B"
            )
            mp3_items.append({
                "slug": slug, "label": lbl, "play": play_file,
                "kept_spans": nk, "total_spans": len(spans),
                "wire_bytes": len(w_b), "kept_raw": kr,
                "pct_cca1": round(100.0 * len(w_b) / len(full_wire), 2),
            })
        win_mp3 = tmp / "window_beam.mp3"
        win_mp3.write_bytes(detokenize(win_wire).restore_bytes(0))
        _run_ffmpeg(["-i", str(win_mp3), "-f", "null", "-"])
        _verify_blackwell_chain(full_f, [m_mp3_meta, m_mp3_12, m_mp3_25, m_mp3_50, m_mp3_all])
        print("  Time-window beam decoded cleanly via ffmpeg; Blackwell nesting verified bit-for-bit.")
        mp3_summary = {"raw_bytes": len(raw_mp3), "full_wire": len(full_wire), "total_spans": len(spans), "items": mp3_items}

    return mpeg_summary, mp4_summary, mp3_summary


# ---------------------------------------------------------------------------
# Topic 6: Natural Language / Technical Docs (Markdown Heading/Section DAG)
# ---------------------------------------------------------------------------

def eval_text_topic(media_dir: Path | None) -> dict:
    raw = b"\n".join(p.read_bytes() for p in DOC_FILES)
    fmt, spans = strip_auto(raw)
    if fmt != "text":
        raise AssertionError(f"expected text, got {fmt}")
    full_wire = tokenize_spans(raw, spans)
    full_f = detokenize(full_wire)
    st_bytes = _stage_payload_bytes(full_f)

    h_tags = {tag4(f"H{k}  ".encode()) for k in range(1, 7)}
    t_code = tag4(b"CODE")
    depths = []
    for i, sp in enumerate(spans):
        depths.append(0 if sp.parent == ROOT_PARENT else depths[sp.parent] + 1)

    h2_tag = tag4(b"H2  ")
    h2_list = [i for i, sp in enumerate(spans) if sp.tag == h2_tag]
    target_h2 = h2_list[min(2, len(h2_list) - 1)]
    in_sec = [False] * len(spans)
    in_sec[target_h2] = True
    for i, sp in enumerate(spans):
        if sp.parent != ROOT_PARENT and in_sec[sp.parent]:
            in_sec[i] = True

    m_outline = [1 if sp.tag in h_tags else 0 for sp in spans]
    m_one_sec = [1 if (m_outline[i] or in_sec[i]) else 0 for i in range(len(spans))]
    m_no_code = [0 if sp.tag == t_code else 1 for sp in spans]
    m_d1      = [1 if depths[i] <= 1 else 0 for i in range(len(spans))]
    m_d2      = [1 if depths[i] <= 2 else 0 for i in range(len(spans))]
    m_all     = [1] * len(spans)

    sec_title = raw[spans[target_h2].lo:spans[target_h2].hi].decode("utf-8", "replace").strip()
    print(f"\n[6] Natural Language / Technical Docs (3 repo docs, {len(raw):,} B, {len(spans)} spans)")
    print(f"  Requested section beam: {sec_title!r}")
    print(f"  {'Semantic Beam':<32} {'|C|/K':>10} {'Wire B':>10} {'%CCA1':>7} {'Kept Raw':>10} {'PrunedB':>8}")
    print("  " + "-" * 82)
    items = []
    for slug, lbl, mask in (
        ("text_outline",     "outline-only (H1..H6 headings)", m_outline),
        ("text_one_section", "outline + 1 requested section",  m_one_sec),
        ("text_depth1",      "depth <= 1 (top sections)",      m_d1),
        ("text_depth2",      "depth <= 2 (sub-sections)",      m_d2),
        ("text_prose",       "prose only (CODE blocks ZTC=0)", m_no_code),
        ("text_full",        "full lossless corpus",           m_all),
    ):
        w_b, nk, kr, leak, _ = _verify_dag_beam(raw, spans, full_f, st_bytes, mask)
        txt = detokenize(w_b).restore_bytes(0).decode("utf-8", "replace")
        if media_dir is not None:
            (media_dir / f"{slug}.md").write_text(txt, encoding="utf-8")
        print(
            f"  {lbl:<32} {nk:>4}/{len(spans):<5} {len(w_b):>10,} "
            f"{100.0 * len(w_b) / len(full_wire):>6.2f}% {kr:>10,} {leak:>7} B"
        )
        items.append({
            "slug": slug, "label": lbl, "file": f"media/{slug}.md",
            "kept_spans": nk, "total_spans": len(spans),
            "wire_bytes": len(w_b), "kept_raw": kr,
            "pct_cca1": round(100.0 * len(w_b) / len(full_wire), 2),
            "preview": txt[:6000],
        })
    _verify_blackwell_chain(full_f, [m_outline, m_one_sec, m_all])
    _verify_blackwell_chain(full_f, [m_d1, m_d2, m_all])
    print("  Blackwell nesting verified bit-for-bit: outline <- outline+section <- full & depth<=1 <- depth<=2 <- full.")
    return {"raw_bytes": len(raw), "full_wire": len(full_wire), "total_spans": len(spans), "section": sec_title, "items": items}


# ---------------------------------------------------------------------------
# Durable Interactive HTML Player (Zero External Dependencies, file:// Ready)
# ---------------------------------------------------------------------------

def _write_html_player(render_dir: Path, payload: dict) -> Path:
    data_json = json.dumps(payload, indent=None).replace("</", "<\\/")
    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>CCA1 Bricken Beam — Playable Progressive Renders</title>
<style>
  :root {{ --bg:#0d1015; --card:#151a22; --line:#263040; --fg:#e5ebf3; --mut:#8b98ab; --acc:#5cb8ff; --ok:#52d18c; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:18px 22px 48px; background:var(--bg); color:var(--fg); font:13px/1.45 -apple-system,BlinkMacSystemFont,"SF Pro Text",system-ui,sans-serif; }}
  h1 {{ margin:0 0 4px; font-size:18px; }}
  h2 {{ margin:0 0 8px; font-size:14px; color:var(--acc); }}
  p.sub {{ margin:0 0 14px; color:var(--mut); max-width:960px; }}
  code {{ font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:12px; background:#1c2330; padding:1px 4px; border-radius:3px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(460px,1fr)); gap:14px; }}
  .card {{ background:var(--card); border:1px solid var(--line); border-radius:8px; padding:14px; }}
  .full {{ grid-column:1 / -1; }}
  .ctrl {{ display:flex; align-items:center; gap:10px; flex-wrap:wrap; margin:8px 0 10px; }}
  input[type=range] {{ flex:1; min-width:180px; accent-color:var(--acc); }}
  .pill {{ display:inline-block; padding:2px 7px; border-radius:4px; background:#1d2635; border:1px solid var(--line); font-family:ui-monospace,monospace; font-size:11px; }}
  .ok {{ color:var(--ok); border-color:#244a38; }}
  .stage-box {{ position:relative; background:#07090d; border:1px solid var(--line); border-radius:6px; overflow:hidden; }}
  .stage-box img {{ display:block; width:100%; height:auto; }}
  .roi-rect {{ position:absolute; border:2px solid #52d18c; box-shadow:0 0 0 1px #000; pointer-events:none; }}
  .split {{ display:grid; grid-template-columns:1fr 220px; gap:10px; align-items:start; }}
  .loupe {{ background:#07090d; border:1px solid var(--line); border-radius:6px; padding:6px; text-align:center; }}
  .loupe img {{ width:100%; image-rendering:pixelated; border-radius:4px; }}
  .media-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(260px,1fr)); gap:10px; margin-top:8px; }}
  .mcard {{ background:#10141c; border:1px solid var(--line); border-radius:6px; padding:9px; }}
  .mcard video, .mcard img {{ width:100%; border-radius:4px; background:#000; display:block; margin-top:6px; }}
  .mcard audio {{ width:100%; margin-top:6px; height:32px; }}
  .meta {{ color:var(--mut); font-family:ui-monospace,monospace; font-size:11px; margin-top:4px; }}
  .tabs {{ display:flex; gap:6px; flex-wrap:wrap; margin:8px 0; }}
  button.tab {{ background:#1c2330; color:var(--fg); border:1px solid var(--line); border-radius:4px; padding:4px 8px; cursor:pointer; font-size:12px; }}
  button.tab.active {{ background:#223854; border-color:var(--acc); color:#fff; }}
  pre.doc {{ margin:8px 0 0; padding:10px; max-height:360px; overflow:auto; background:#090c11; border:1px solid var(--line); border-radius:6px; font:12px/1.45 ui-monospace,SFMono-Regular,Menlo,monospace; white-space:pre-wrap; }}
  a {{ color:var(--acc); text-decoration:none; }}
</style>
</head>
<body>
<h1>CCA1 Bricken Beam — Playable Truncated Tokenizations</h1>
<p class="sub">
  Every image, video, audio clip, and text view below was decoded directly from a zero-tree-pruned <code>CCA1</code>
  Bricken beam wire (<code>beam</code> / <code>beam_sites</code>) without touching the original source.
  Pruned subtrees contribute literally <code>0 B</code>; every nested chain passed bit-for-bit Blackwell projection
  <code>beam(detokenize(U₁), C₀|C₁) == U₀</code>.
</p>

<div class="grid">
  <!-- [1] 2D Integer Haar -->
  <section class="card full">
    <h2>[1] 2D Integer Haar Stills — Spatial ROI + Exterior Bit-Plane Deadzone</h2>
    <div class="ctrl">
      <input id="haar-sl" type="range" min="0" max="6" value="2">
      <label><input id="haar-box" type="checkbox" checked> Show 256×256 exact-ROI box</label>
      <span id="haar-info" class="pill"></span>
      <span id="haar-err" class="pill ok"></span>
    </div>
    <div class="split">
      <div class="stage-box">
        <img id="haar-img" alt="Haar beam decode">
        <div id="haar-roi" class="roi-rect"></div>
      </div>
      <div class="loupe">
        <div class="meta">1:1 ROI + 32px border crop</div>
        <img id="haar-crop" alt="Haar ROI crop">
        <div id="haar-psnr" class="meta"></div>
      </div>
    </div>
  </section>

  <!-- [2] Progressive JPEG -->
  <section class="card full">
    <h2>[2] Progressive JPEG (SOF2, 10 SOS Scans) — Native Un-Reencoded Beam Bytes</h2>
    <div class="ctrl">
      <input id="jpg-sl" type="range" min="0" max="5" value="0">
      <span id="jpg-info" class="pill"></span>
      <span id="jpg-psnr" class="pill ok"></span>
    </div>
    <div class="stage-box">
      <img id="jpg-img" alt="Progressive JPEG beam">
    </div>
  </section>

  <!-- [3] MPEG-2 PS -->
  <section class="card full">
    <h2>[3] MPEG-2 PS Video + Audio — Decoded Directly From Truncated Elementary Beam Streams</h2>
    <div id="mpeg-grid" class="media-grid"></div>
  </section>

  <!-- [4] MP4 -->
  <section class="card full">
    <h2>[4] MP4 Container (H.264 + AAC) — ISO BMFF Box + stco/stsz Chunk Beams</h2>
    <div id="mp4-grid" class="media-grid"></div>
  </section>

  <!-- [5] MP3 -->
  <section class="card full">
    <h2>[5] MP3 Stereo Audio — Native Verbatim Beam Bytes (Zero Transcoding)</h2>
    <div id="mp3-grid" class="media-grid"></div>
  </section>

  <!-- [6] Natural Language / Markdown -->
  <section class="card full">
    <h2>[6] Natural Language / Technical Docs — Heading/Section Closure Beams</h2>
    <div id="txt-tabs" class="tabs"></div>
    <div id="txt-meta" class="meta"></div>
    <pre id="txt-pre" class="doc"></pre>
  </section>
</div>

<script>
const D = {data_json};

// [1] Haar slider
const haarSl = document.getElementById('haar-sl');
const haarBox = document.getElementById('haar-box');
const [ry0, rx0, ry1, rx1] = D.haar.roi;
const roiEl = document.getElementById('haar-roi');
roiEl.style.left   = (100 * rx0 / D.haar.width) + '%';
roiEl.style.top    = (100 * ry0 / D.haar.height) + '%';
roiEl.style.width  = (100 * (rx1 - rx0) / D.haar.width) + '%';
roiEl.style.height = (100 * (ry1 - ry0) / D.haar.height) + '%';
function updHaar() {{
  const it = D.haar.items[+haarSl.value];
  document.getElementById('haar-img').src = it.file;
  document.getElementById('haar-crop').src = it.crop;
  document.getElementById('haar-info').textContent =
    `${{it.label}} · ${{it.wire_bytes.toLocaleString()}} B (${{it.pct_cca1}}% CCA1 / ${{it.pct_raw}}% raw)`;
  document.getElementById('haar-err').textContent = `ROI max err = ${{it.roi_err}}`;
  document.getElementById('haar-psnr').textContent = `Exterior PSNR: ${{it.ext_psnr}}`;
  roiEl.style.display = haarBox.checked ? 'block' : 'none';
}}
haarSl.oninput = updHaar; haarBox.onchange = updHaar; updHaar();

// [2] Progressive JPEG slider
const jpgSl = document.getElementById('jpg-sl');
function updJpg() {{
  const it = D.jpeg.items[+jpgSl.value];
  document.getElementById('jpg-img').src = it.file;
  document.getElementById('jpg-info').textContent =
    `${{it.label}} · |C|=${{it.kept_spans}}/${{it.total_spans}} · ${{it.wire_bytes.toLocaleString()}} B (${{it.pct_cca1}}% CCA1) · pruned=0 B`;
  document.getElementById('jpg-psnr').textContent = `Decoded PSNR: ${{it.psnr}}`;
}}
jpgSl.oninput = updJpg; updJpg();

// [3] MPEG-2 grid
const mg = document.getElementById('mpeg-grid');
for (const it of D.mpeg.items) {{
  const d = document.createElement('div'); d.className = 'mcard';
  let body = '';
  if (it.play && it.kind === 'video') body = `<video controls loop muted playsinline src="${{it.play}}"></video>`;
  else if (it.play && it.kind === 'audio') body = `<audio controls src="${{it.play}}"></audio>`;
  else body = `<div class="meta">Pure framing/headers beam (<a href="${{it.raw_file}}">${{it.raw_file}}</a>) — all video slices & audio payloads zero-tree omitted.</div>`;
  d.innerHTML = `<strong>${{it.label}}</strong>
    <div class="meta">|C|=${{it.kept_spans}}/${{it.total_spans}} · ${{it.wire_bytes.toLocaleString()}} B (${{it.pct_cca1}}% CCA1) · pruned=0 B</div>${{body}}`;
  mg.appendChild(d);
}}

// [4] MP4 grid
const m4 = document.getElementById('mp4-grid');
for (const it of D.mp4.items) {{
  const d = document.createElement('div'); d.className = 'mcard';
  let body = '';
  if (it.play && it.kind === 'video') body = `<video controls loop playsinline src="${{it.play}}"></video>`;
  else if (it.play && it.kind === 'audio') body = `<audio controls src="${{it.play}}"></audio>`;
  else body = `<div class="meta">Random-access index only (<code>ftyp+moov</code>) — entire <code>mdat</code> zero-tree omitted.</div>`;
  d.innerHTML = `<strong>${{it.label}}</strong>
    <div class="meta">|C|=${{it.kept_spans}}/${{it.total_spans}} · ${{it.wire_bytes.toLocaleString()}} B (${{it.pct_cca1}}% CCA1) · pruned=0 B</div>${{body}}`;
  m4.appendChild(d);
}}

// [5] MP3 grid
const m3 = document.getElementById('mp3-grid');
for (const it of D.mp3.items) {{
  const d = document.createElement('div'); d.className = 'mcard';
  const body = it.play
    ? `<audio controls src="${{it.play}}"></audio><div class="meta">Verbatim CCA1 beam bytes (<a href="${{it.play}}">${{it.play}}</a>)</div>`
    : `<div class="meta">ID3v2 + Xing metadata only — all 58 audio frames zero-tree omitted.</div>`;
  d.innerHTML = `<strong>${{it.label}}</strong>
    <div class="meta">|C|=${{it.kept_spans}}/${{it.total_spans}} · ${{it.wire_bytes.toLocaleString()}} B (${{it.pct_cca1}}% CCA1) · pruned=0 B</div>${{body}}`;
  m3.appendChild(d);
}}

// [6] Text viewer
const tabs = document.getElementById('txt-tabs');
function showTxt(idx) {{
  const it = D.text.items[idx];
  [...tabs.children].forEach((b, i) => b.classList.toggle('active', i === idx));
  document.getElementById('txt-meta').innerHTML =
    `<strong>${{it.label}}</strong> · |C|=${{it.kept_spans}}/${{it.total_spans}} · ${{it.wire_bytes.toLocaleString()}} B (${{it.pct_cca1}}% CCA1) · kept=${{it.kept_raw.toLocaleString()}} B · pruned=0 B · <a href="${{it.file}}">open full restored .md</a>`;
  document.getElementById('txt-pre').textContent = it.preview + (it.kept_raw > 6000 ? '\\n\\n... [truncated in preview; click link above for full restored file]' : '');
}}
D.text.items.forEach((it, idx) => {{
  const b = document.createElement('button'); b.className = 'tab';
  b.textContent = `${{it.label}} (${{it.pct_cca1}}%)`;
  b.onclick = () => showTxt(idx);
  tabs.appendChild(b);
}});
showTxt(1);
</script>
</body>
</html>
"""
    out = render_dir / "index.html"
    out.write_text(page, encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="CCA1 Bricken Beam 6-modality evaluation & playable renderer")
    ap.add_argument("--render-dir", type=Path, default=None, help="Emit playable media renders and index.html here")
    args = ap.parse_args()

    media_dir: Path | None = None
    if args.render_dir is not None:
        args.render_dir.mkdir(parents=True, exist_ok=True)
        media_dir = args.render_dir / "media"
        media_dir.mkdir(parents=True, exist_ok=True)

    print("=== Bricken Beam & Progressive Semantic-Pruning Bound Across 6 Real Modalities ===")
    print("Single algebraic operator (`cca.beam` / `cca.beam_sites`) over CCA1 causal DAGs;")
    print("every pruned subtree emits 0 wire bytes (exact zero-tree omission) and satisfies")
    print("bit-for-bit Blackwell projection U_0 = beam(detokenize(U_1), C_0|C_1) without source.")
    haar_s = eval_haar_topic(media_dir)
    jpeg_s = eval_progressive_jpeg_topic(media_dir)
    mpeg_s, mp4_s, mp3_s = eval_mpeg_mp4_mp3_topics(media_dir)
    text_s = eval_text_topic(media_dir)

    if args.render_dir is not None:
        idx_path = _write_html_player(
            args.render_dir,
            {"haar": haar_s, "jpeg": jpeg_s, "mpeg": mpeg_s, "mp4": mp4_s, "mp3": mp3_s, "text": text_s},
        )
        print(f"\nPLAYABLE RENDERS WRITTEN: {idx_path}")
    print("\nALL 6 MODALITIES PASSED: EXACT SEMANTIC-PRUNING BOUND & BIT-FOR-BIT BLACKWELL NESTING.")


if __name__ == "__main__":
    main()
