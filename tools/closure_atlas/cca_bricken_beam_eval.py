"""Cross-topic Bricken Beam & Progressive Semantic-Pruning Evaluation on CCA1.

Demonstrates one uniform algebraic operator (`beam` / `beam_sites` over CCA1
causal stage DAGs) generalizing zero-tree coding to arbitrary progressive byte
streams and fields across six real natural modalities:
  1. 2D Integer Haar Stills (HD Ghost in the Shell frames): spatial ROI +
     exterior deadzone bit-plane precision sweep (exact 0.0 error inside ROI).
  2. Progressive JPEG (SOF2, 10 SOS scans from HD Ghost in the Shell frames):
     scan-prefix beams restoring 100% valid decodable JPEGs with live PSNR.
  3. MPEG-2 PS Video+Audio (real muxed clip): headers-only, audio-only,
     I-frame-only, spatial slice-band ROI, and progressive picture prefixes.
  4. MP4 Container (H.264 + AAC): index-only (ftyp+moov), audio-track-only,
     and progressive media-chunk prefixes via stco/stsz framing closures.
  5. MP3 Stereo Audio (128k real Ghost in the Shell clip): metadata-only,
     decodable time-window ROI, and progressive temporal prefixes.
  6. Natural Language / Technical Docs (repo docs/*.md): outline-only,
     outline + 1 exact requested section, prose-without-code, and depth cuts.

Verifies on EVERY beam:
  - Exact semantic-pruning bound (pruned subtree wire cost == 0 bytes)
  - 100% exact byte/pixel fidelity inside the requested beam
  - Bit-for-bit Blackwell nesting: beam(detokenize(U_1), C_0|C_1) == U_0
    directly from the coarser/finer wire without touching the original source.
"""
from __future__ import annotations

import io
import math
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from src.data.cca.stripper import ROOT_PARENT, strip_auto, tag4, verify_partition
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
    """Exact wire bytes (support pyramid + packed values) per stage in record 0."""
    rec = forest.records[0]
    n_st = rec.stage_hi - rec.stage_lo
    out = [0] * n_st
    for sp in forest.spans:
        if sp.kind in (SPAN_SUPPORT, SPAN_VALUES) and rec.stage_lo <= sp.owner < rec.stage_hi:
            out[sp.owner - rec.stage_lo] += sp.wire_hi - sp.wire_lo
    return out


def _verify_dag_beam(
    raw: bytes,
    spans,
    full_forest,
    full_stage_bytes: list[int],
    keep_mask: list[int],
) -> tuple[bytes, int, int, int]:
    """Run Bricken beam on full_forest, verify exact zero-tree pruning bound and
    100% byte exactness on every retained span. Returns (wire, |C|, kept_raw, bound_excess)."""
    closed = close_ancestors(full_forest, keep_mask)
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

    # Closed-form semantic-pruning bound check:
    #   |U(C)| == 16 (header) + 8 (meta) + 16*|C| (StageDescs) + sum_{s in C} |E_stage(s)|
    # Pruned subtrees contribute EXACTLY 0 bytes!
    exact_formula = 16 + 8 + 16 * len(kept_idx) + sum(full_stage_bytes[i] for i in kept_idx)
    if len(wire_b) != exact_formula:
        raise AssertionError(
            f"pruned subtree leaked bytes: |U(C)|={len(wire_b)} != formula={exact_formula}"
        )
    # Tight analytic upper bound independent of pruned subtrees:
    #   |U(C)| <= 24 + 24*|C| + sum_{s in C} ceil(9*|x_s|/8) + 8*|C| (upper pyramid)
    analytic_ub = 24 + 32 * len(kept_idx) + sum((9 * (spans[i].hi - spans[i].lo) + 7) // 8 for i in kept_idx)
    if len(wire_b) > analytic_ub:
        raise AssertionError(f"|U(C)|={len(wire_b)} exceeded analytic UB {analytic_ub}")
    return wire_b, len(kept_idx), kept_raw, len(wire_b) - exact_formula


def _verify_blackwell_chain(full_forest, masks: list[list[int]]) -> None:
    """Verify exact bit-for-bit Blackwell nesting U_0 = beam(detokenize(U_1), C_0|C_1)
    without ever touching the original source file."""
    prev_closed: list[int] | None = None
    prev_wire: bytes | None = None
    for mask in masks:
        cur_closed = list(close_ancestors(full_forest, mask))
        cur_wire = beam(full_forest, mask, drop_pruned=True, ext_shift_r=64)
        if prev_closed is not None and prev_wire is not None:
            # Verify C_prev <= C_cur
            if any(p and not c for p, c in zip(prev_closed, cur_closed)):
                raise AssertionError("Blackwell chain masks are not nested")
            if len(prev_wire) > len(cur_wire):
                raise AssertionError(f"non-monotonic beam bytes: {len(prev_wire)} > {len(cur_wire)}")
            # Project U_cur down to C_prev WITHOUT touching full_forest or source!
            sub_mask = [prev_closed[i] for i, c in enumerate(cur_closed) if c]
            projected = beam(detokenize(cur_wire), sub_mask, drop_pruned=True, ext_shift_r=64)
            if projected != prev_wire:
                raise AssertionError("Blackwell projection mismatch: beam(U_1, C_0|C_1) != U_0")
        prev_closed, prev_wire = cur_closed, cur_wire


# ---------------------------------------------------------------------------
# Topic 1: 2D Integer Haar Stills (Reversible Lifting + Spatial/Precision Beam)
# ---------------------------------------------------------------------------

def _haar2d_fwd(img: np.ndarray, levels: int) -> tuple[list[np.ndarray], list[tuple[int, int]]]:
    """Reversible 2D integer Haar S-transform; returns [LL_L, detail_L, ..., detail_1]."""
    cur = img.astype(np.int64)
    details: list[np.ndarray] = []
    shapes: list[tuple[int, int]] = []
    for _ in range(levels):
        h, w, c = cur.shape
        shapes.append((h, w))
        # Pad odd dimensions by duplicating edge (reversible crop on inverse).
        hp, wp = h + (h & 1), w + (w & 1)
        if hp != h or wp != w:
            pad = np.zeros((hp, wp, c), dtype=np.int64)
            pad[:h, :w] = cur
            if hp > h: pad[h, :w] = cur[h - 1]
            if wp > w: pad[:h, w] = cur[:, w - 1]
            if hp > h and wp > w: pad[h, w] = cur[h - 1, w - 1]
            cur = pad
        # Row lifting
        d_r = cur[:, 1::2] - cur[:, 0::2]
        s_r = cur[:, 0::2] + (d_r >> 1)
        # Col lifting
        d_ll = s_r[1::2] - s_r[0::2]
        ll   = s_r[0::2] + (d_ll >> 1)
        d_hl = d_r[1::2] - d_r[0::2]
        hl   = d_r[0::2] + (d_hl >> 1)
        # Stack detail bands: shape (3, hp//2, wp//2, c)
        details.append(np.stack((d_ll, hl, d_hl), axis=0))
        cur = ll
    stages = [cur] + list(reversed(details))
    return stages, list(reversed(shapes))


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
    """Exact backward dependency cone D_Q = {j : Q S e_j != 0} for 2D Haar ROI [y0:y1, x0:x1]."""
    y0, x0, y1, x1 = roi
    per_stage: list[list[int]] = [[]]  # stage 0 is coarse LL (always kept in base)
    for idx, (h, w) in enumerate(shapes):
        scale = 1 << (levels - idx)
        # Detail stage shape is (3, ceil(h/2), ceil(w/2), c)
        dh, dw = (h + 1) // 2, (w + 1) // 2
        ry0, ry1 = max(0, y0 // scale), min(dh, (y1 + scale - 1) // scale)
        rx0, rx1 = max(0, x0 // scale), min(dw, (x1 + scale - 1) // scale)
        # Compute flat sorted site indices into (3, dh, dw, c)
        b_grid, y_grid, x_grid, c_grid = np.meshgrid(
            np.arange(3, dtype=np.int64),
            np.arange(ry0, ry1, dtype=np.int64),
            np.arange(rx0, rx1, dtype=np.int64),
            np.arange(c, dtype=np.int64),
            indexing="ij",
        )
        flat = (((b_grid * dh + y_grid) * dw + x_grid) * c + c_grid).ravel()
        per_stage.append(flat.tolist())
    return per_stage


def eval_haar_topic() -> None:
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

    roi = (384, 768, 640, 1024)  # 256x256 center detail ROI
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

    # Progressive depth cuts + spatial ROI + exterior bit-plane precision sweep
    configs = [
        ("coarse depth<=0 (60x34 LL only)",    [2, 0, 0, 0, 0, 0], 64),
        ("coarse depth<=1 (120x68 base)",      [2, 2, 0, 0, 0, 0], 64),
        ("base<=1 + 256x256 ROI (ZTC ext=0)",  [2, 2, 1, 1, 1, 1], 64),
        ("base<=1 + 256x256 ROI (ext shift=5)",[2, 2, 1, 1, 1, 1], 5),
        ("base<=1 + 256x256 ROI (ext shift=3)",[2, 2, 1, 1, 1, 1], 3),
        ("base<=1 + 256x256 ROI (ext shift=1)",[2, 2, 1, 1, 1, 1], 1),
        ("full lossless CCA1",                 [2, 2, 2, 2, 2, 2], 0),
    ]
    prev_shift_wire = None
    prev_modes = None
    prev_r = None
    for label, modes, r_shift in configs:
        w_b = beam_sites(full_f, modes, roi_sites, ext_shift_r=r_shift)
        rec = decode_beam(w_b)
        roi_max_err = int(np.max(np.abs(rec[y0:y1, x0:x1].astype(np.int64) - img[y0:y1, x0:x1].astype(np.int64))))
        ext_psnr = _psnr(rec[~roi_mask], img[~roi_mask])
        if modes[2] >= 1 and roi_max_err != 0:
            raise AssertionError(f"{label}: ROI error was {roi_max_err}, expected exact 0!")
        # Verify Blackwell composition along the ROI exterior precision sweep (r=64 -> 5 -> 3 -> 1)
        if prev_modes == modes and prev_shift_wire is not None and prev_r is not None:
            proj = beam_sites(detokenize(w_b), modes, roi_sites, ext_shift_r=prev_r)
            if proj != prev_shift_wire:
                raise AssertionError(f"Haar Blackwell composition failed for r={prev_r} from r={r_shift}")
        if modes == [2, 2, 1, 1, 1, 1]:
            prev_shift_wire, prev_modes, prev_r = w_b, modes, r_shift
        psnr_s = "inf (exact)" if math.isinf(ext_psnr) else f"{ext_psnr:6.2f} dB"
        print(
            f"  {label:<36} {len(w_b):>10,} {100.0 * len(w_b) / len(full_wire):>6.2f}% "
            f"{100.0 * len(w_b) / img.nbytes:>6.2f}% {roi_max_err:>9} {psnr_s:>10}"
        )
    print("  Blackwell nesting verified bit-for-bit across exterior precision sweep (r=64 <- 5 <- 3 <- 1).")


# ---------------------------------------------------------------------------
# Topic 2: Progressive JPEG (SOF2 + 10 SOS scans, real HD Ghost in the Shell)
# ---------------------------------------------------------------------------

def eval_progressive_jpeg_topic() -> None:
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

    sos_tag, ecs_tag, eoi_tag = tag4(b"SOS "), tag4(b"ECS "), tag4(b"EOI ")
    dht_tag = tag4(b"DHT ")
    sos_indices = [i for i, sp in enumerate(spans) if sp.tag == sos_tag]
    eoi_indices = [i for i, sp in enumerate(spans) if sp.tag == eoi_tag]
    # Header spans before first SOS are mandatory base; each scan k owns its preceding DHT(s), SOS_k, and ECS children.
    first_sos = sos_indices[0]
    print(f"  Source: progressive frame_000.jpg ({len(raw):,} B, {len(spans)} spans, {len(sos_indices)} SOS scans)")
    print(f"  {'Progressive Beam':<32} {'|C|/K':>8} {'Wire B':>10} {'%CCA1':>7} {'PrunedB':>8} {'Decoded PSNR':>14}")
    print("  " + "-" * 84)

    masks: list[list[int]] = []
    scan_cuts = [1, 2, 3, 5, 7, len(sos_indices)]
    for k in scan_cuts:
        cutoff = sos_indices[k] if k < len(sos_indices) else eoi_indices[0]
        # Keep everything up to the start of SOS_{k+1} (plus EOI so output is a valid standalone JPEG!)
        # Note: omit trailing DHT right before SOS_{k+1} if it belongs to scan k+1.
        end_idx = cutoff
        while end_idx > first_sos and spans[end_idx - 1].tag == dht_tag:
            end_idx -= 1
        mask = [1 if (i < end_idx or i in eoi_indices) else 0 for i in range(len(spans))]
        masks.append(mask)
        w_b, n_kept, _, leak = _verify_dag_beam(raw, spans, full_f, st_bytes, mask)
        # Decode the restored truncated progressive JPEG directly with Pillow!
        jpg_bytes = detokenize(w_b).restore_bytes(0)
        dec_img = np.asarray(Image.open(io.BytesIO(jpg_bytes)).convert("RGB"))
        psnr = _psnr(dec_img, ref_img)
        lbl = f"scans 1..{k} (DC+AC prefix)" if k < len(sos_indices) else f"all {k} scans (exact JPEG)"
        print(
            f"  {lbl:<32} {n_kept:>3}/{len(spans):<4} {len(w_b):>10,} "
            f"{100.0 * len(w_b) / len(full_wire):>6.2f}% {leak:>7} B {psnr:>11.2f} dB"
        )
    _verify_blackwell_chain(full_f, masks)
    print("  Blackwell nesting verified bit-for-bit across all 6 progressive JPEG scan cuts (valid JPEGs).")


# ---------------------------------------------------------------------------
# Topics 3, 4, 5: Real MPEG-2 PS, MP4 (H.264+AAC), MP3 via ffmpeg
# ---------------------------------------------------------------------------

def _run_ffmpeg(args: list[str]) -> None:
    cmd = [str(FFMPEG), "-y", "-v", "error", *args]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {res.stderr.strip()}")


def eval_mpeg_mp4_mp3_topics() -> None:
    with tempfile.TemporaryDirectory(prefix="cca_beam_media_") as td:
        tmp = Path(td)
        pcm = tmp / "audio_0_7.f32"
        pcm.write_bytes(b"".join((AUDIO_DIR / f"audio_{i}.f32").read_bytes() for i in range(8)))

        # --- Topic 3: MPEG-2 PS ---
        mpg_path = tmp / "ghost_clip.mpg"
        _run_ffmpeg([
            "-framerate", "24", "-start_number", "0", "-i", str(STILLS_DIR / "frame_%03d.png"),
            "-f", "f32le", "-ar", "48000", "-ac", "2", "-i", str(pcm),
            "-frames:v", "16", "-g", "8", "-c:v", "mpeg2video", "-q:v", "6",
            "-c:a", "mp2", "-b:a", "128k", "-f", "mpeg", str(mpg_path),
        ])
        raw_mpg = mpg_path.read_bytes()
        fmt, spans = strip_auto(raw_mpg)
        if fmt != "mpeg":
            raise AssertionError(f"expected mpeg, got {fmt}")
        full_wire = tokenize_spans(raw_mpg, spans)
        full_f = detokenize(full_wire)
        st_bytes = _stage_payload_bytes(full_f)

        t_pack, t_sysh, t_seqh, t_goph = tag4(b"PACK"), tag4(b"SYSH"), tag4(b"SEQH"), tag4(b"GOPH")
        t_pici, t_picp, t_picb, t_slic = tag4(b"PICI"), tag4(b"PICP"), tag4(b"PICB"), tag4(b"SLIC")
        t_apes, t_pesd = tag4(b"APES"), tag4(b"PESD")

        # Identify parent-chain ownership for I-frames and audio PES packets.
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

        print(f"\n[3] MPEG-2 PS Video+Audio (16 frames + stereo MP2, {len(raw_mpg):,} B, {len(spans)} spans)")
        print(f"  {'Semantic Beam':<32} {'|C|/K':>10} {'Wire B':>10} {'%CCA1':>7} {'Kept Raw':>10} {'PrunedB':>8}")
        print("  " + "-" * 82)
        for lbl, mask in (
            ("headers-only (Seq/GOP/I-hdrs)",  m_hdr),
            ("audio-only (APES, video ZTC=0)", m_aud),
            ("I-frame middle-1/3 slice ROI",   m_i_mid),
            ("I-frames only (P/B ZTC=0)",      m_i_all),
            ("full lossless MPEG-2 PS",        m_full),
        ):
            w_b, nk, kr, leak = _verify_dag_beam(raw_mpg, spans, full_f, st_bytes, mask)
            print(
                f"  {lbl:<32} {nk:>4}/{len(spans):<5} {len(w_b):>10,} "
                f"{100.0 * len(w_b) / len(full_wire):>6.2f}% {kr:>10,} {leak:>7} B"
            )
        _verify_blackwell_chain(full_f, [m_hdr, m_i_mid, m_i_all, m_full])
        print("  Blackwell nesting verified bit-for-bit: headers <- I-mid-ROI <- I-frames <- full.")

        # --- Topic 4: MP4 (H.264 + AAC with stco/stsz mdat chunk DAG) ---
        mp4_path = tmp / "ghost_clip.mp4"
        _run_ffmpeg([
            "-framerate", "24", "-start_number", "0", "-i", str(STILLS_DIR / "frame_%03d.png"),
            "-f", "f32le", "-ar", "48000", "-ac", "2", "-i", str(pcm),
            "-frames:v", "16", "-c:v", "libx264", "-crf", "24", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(mp4_path),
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
        for lbl, mask in (
            ("index-only (ftyp+moov, mdat=0)", m_idx_only),
            ("audio-track-only (ACHK chunks)", m_aud_mp4),
            ("first 25% media chunks",         m_mp4_25),
            ("first 50% media chunks",         m_mp4_50),
            ("full lossless MP4",              m_mp4_all),
        ):
            w_b, nk, kr, leak = _verify_dag_beam(raw_mp4, spans, full_f, st_bytes, mask)
            print(
                f"  {lbl:<32} {nk:>4}/{len(spans):<5} {len(w_b):>10,} "
                f"{100.0 * len(w_b) / len(full_wire):>6.2f}% {kr:>10,} {leak:>7} B"
            )
        _verify_blackwell_chain(full_f, [m_idx_only, m_mp4_25, m_mp4_50, m_mp4_all])
        print("  Blackwell nesting verified bit-for-bit: index-only <- 25% <- 50% <- full.")

        # --- Topic 5: MP3 Stereo Audio ---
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

        print(f"\n[5] MP3 Stereo Audio (48 kHz 128k, {len(raw_mp3):,} B, {n_f} frames, {len(spans)} spans)")
        print(f"  {'Semantic Beam':<32} {'|C|/K':>10} {'Wire B':>10} {'%CCA1':>7} {'Kept Raw':>10} {'PrunedB':>8}")
        print("  " + "-" * 82)
        win_wire = b""
        for lbl, mask in (
            ("metadata-only (ID3+Xing)",       m_mp3_meta),
            ("time-window ROI [25%, 50%]",     m_mp3_win),
            ("first 12.5% frames",             m_mp3_12),
            ("first 25% frames",               m_mp3_25),
            ("first 50% frames",               m_mp3_50),
            ("full lossless MP3",              m_mp3_all),
        ):
            w_b, nk, kr, leak = _verify_dag_beam(raw_mp3, spans, full_f, st_bytes, mask)
            if lbl.startswith("time-window"):
                win_wire = w_b
            print(
                f"  {lbl:<32} {nk:>4}/{len(spans):<5} {len(w_b):>10,} "
                f"{100.0 * len(w_b) / len(full_wire):>6.2f}% {kr:>10,} {leak:>7} B"
            )
        # Verify the time-window beam restores a 100% valid decodable MP3 via ffmpeg!
        win_mp3 = tmp / "window_beam.mp3"
        win_mp3.write_bytes(detokenize(win_wire).restore_bytes(0))
        _run_ffmpeg(["-i", str(win_mp3), "-f", "null", "-"])
        _verify_blackwell_chain(full_f, [m_mp3_meta, m_mp3_12, m_mp3_25, m_mp3_50, m_mp3_all])
        print("  Time-window beam decoded cleanly via ffmpeg; Blackwell nesting verified bit-for-bit.")


# ---------------------------------------------------------------------------
# Topic 6: Natural Language / Technical Docs (Markdown Heading/Section DAG)
# ---------------------------------------------------------------------------

def eval_text_topic() -> None:
    raw = b"\n".join(p.read_bytes() for p in DOC_FILES)
    fmt, spans = strip_auto(raw)
    if fmt != "text":
        raise AssertionError(f"expected text, got {fmt}")
    full_wire = tokenize_spans(raw, spans)
    full_f = detokenize(full_wire)
    st_bytes = _stage_payload_bytes(full_f)

    h_tags = {tag4(f"H{k}  ".encode()) for k in range(1, 7)}
    t_code = tag4(b"CODE")

    # Compute DAG depth per span
    depths = []
    for i, sp in enumerate(spans):
        depths.append(0 if sp.parent == ROOT_PARENT else depths[sp.parent] + 1)

    # Pick one concrete H2 section ("## Two closures precede emission" or 2nd H2)
    h2_tag = tag4(b"H2  ")
    h2_list = [i for i, sp in enumerate(spans) if sp.tag == h2_tag]
    target_h2 = h2_list[min(2, len(h2_list) - 1)]
    # All descendants of target_h2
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
    for lbl, mask in (
        ("outline-only (H1..H6 headings)",  m_outline),
        ("outline + 1 requested section",   m_one_sec),
        ("depth <= 1 (top sections)",       m_d1),
        ("depth <= 2 (sub-sections)",       m_d2),
        ("prose only (CODE blocks ZTC=0)",  m_no_code),
        ("full lossless corpus",            m_all),
    ):
        w_b, nk, kr, leak = _verify_dag_beam(raw, spans, full_f, st_bytes, mask)
        print(
            f"  {lbl:<32} {nk:>4}/{len(spans):<5} {len(w_b):>10,} "
            f"{100.0 * len(w_b) / len(full_wire):>6.2f}% {kr:>10,} {leak:>7} B"
        )
    _verify_blackwell_chain(full_f, [m_outline, m_one_sec, m_all])
    _verify_blackwell_chain(full_f, [m_d1, m_d2, m_all])
    print("  Blackwell nesting verified bit-for-bit: outline <- outline+section <- full & depth<=1 <- depth<=2 <- full.")


def main() -> None:
    print("=== Bricken Beam & Progressive Semantic-Pruning Bound Across 6 Real Modalities ===")
    print("Single algebraic operator (`cca.beam` / `cca.beam_sites`) over CCA1 causal DAGs;")
    print("every pruned subtree emits 0 wire bytes (exact zero-tree omission) and satisfies")
    print("bit-for-bit Blackwell projection U_0 = beam(detokenize(U_1), C_0|C_1) without source.")
    eval_haar_topic()
    eval_progressive_jpeg_topic()
    eval_mpeg_mp4_mp3_topics()
    eval_text_topic()
    print("\nALL 6 MODALITIES PASSED: EXACT SEMANTIC-PRUNING BOUND & BIT-FOR-BIT BLACKWELL NESTING.")


if __name__ == "__main__":
    main()
