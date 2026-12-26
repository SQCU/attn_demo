"""Finite CCA3 measurements on catalog files, re-encoded media and ordered field projections.

File replay concerns octets. It does not establish preservation of arbitrary
parser DAG edges or totality over every possible continuation.
"""
from __future__ import annotations

import argparse
import glob
import io
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import NamedTuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
_VENV_LIB = REPO_ROOT / ".venv" / "lib"
if _VENV_LIB.is_dir() and str(_VENV_LIB) not in sys.path:
    sys.path.insert(0, str(_VENV_LIB))

import _cca_llvm
import _cca_media
import numpy as np
from PIL import Image

from src.data.cca.loader import DataCatalog, FolderSource, MemoryDBSource, write_parquet_columns
from src.data.cca.namespace import BeamNamespace, UpstreamIRStripper
from src.data.cca.multimodal_sampler import load_curriculum_config
from src.data.header import (
    RMS_MODE_CAUSAL_WINDOW,
    causal_window_rms,
    verify_blackwell_nesting,
    verify_blackwell_nesting_rows,
    dyadic_analyze_hierarchy,
    dyadic_synthesize_hierarchy,
    restore_chirplet_description_from_cca2,
    FieldGeometry, apply_epsilon_ztc, beam, close_ancestors, compute_critical_epsilon_rows,
    detokenize, lower_field_to_cca2, lower_product_refinement_to_cca2,
    restore_field_from_cca2, restore_product_refinement_from_cca2, tokenize_spans,
)


DEFAULT_TOML = REPO_ROOT / "configs/data/cca_open_sources.toml"
DEFAULT_CURRICULUM_TOML = REPO_ROOT / "configs/data/multimodal_speedrun_curriculum.toml"
CLANG21 = Path("/opt/homebrew/opt/llvm@21/bin/clang")

_STB_DRIVER_C = """
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#include "stb_image.h"

int cca_decode_mem(const unsigned char* buf, int len) {
    int w = 0, h = 0, c = 0;
    unsigned char* img = stbi_load_from_memory(buf, len, &w, &h, &c, 0);
    if (img) stbi_image_free(img);
    return w * h;
}
"""


def _verify_dag(label: str, raw: bytes, spans: list[tuple[int, int, int, int]]) -> None:
    if not spans:
        raise ValueError(f"{label}: empty spans")
    cur = 0
    for i, (lo, hi, par, _) in enumerate(spans):
        if lo != cur or hi <= lo or hi > len(raw):
            raise ValueError(f"{label}: span {i} ({lo},{hi}) breaks partition at {cur}")
        if par != 0xFFFF and not (0 <= par < i):
            raise ValueError(f"{label}: non-causal parent {par} at {i}")
        cur = hi
    if cur != len(raw):
        raise ValueError(f"{label}: partition stopped at {cur} != {len(raw)}")

    wire = tokenize_spans(raw, spans)
    f = detokenize(wire)
    if not f.strict_valid or f.restore_bytes(0, limit=len(raw)) != raw:
        raise ValueError(f"{label}: CCA3 round-trip failed")

    e_cnt = len(f.enclosures)
    if e_cnt != len(spans) + 1:
        raise ValueError(f"{label}: expected container plus one enclosure per span")
    masks = [
        [1 if i <= 1 else 0 for i in range(e_cnt)],
        [1 if i < max(2, e_cnt // 4) else 0 for i in range(e_cnt)],
        [1 if i < max(2, e_cnt // 2) else 0 for i in range(e_cnt)],
        [1] * e_cnt,
    ]
    prev_c = prev_w = None
    sizes = []
    for m in masks:
        c = list(close_ancestors(f, m))
        w = beam(f, m)
        fb = detokenize(w)
        if not fb.strict_valid:
            raise ValueError(f"{label}: zero-edit beam not strict_valid")
        expected = b"".join(raw[lo:hi] for keep, (lo, hi, _, _) in zip(c[1:], spans, strict=True) if keep)
        if c != m or fb.restore_bytes(0, limit=len(expected)) != expected or (all(m) and w != wire):
            raise ValueError(f"{label}: beam dropped or changed retained octets")
        if prev_c is not None and prev_w is not None:
            sub = [prev_c[i] for i, k in enumerate(c) if k]
            if beam(fb, sub) != prev_w:
                raise ValueError(f"{label}: Blackwell projection mismatch")
        sizes.append(f"{100.0 * len(w) / len(wire):.1f}%")
        prev_c, prev_w = c, w
    # Include a non-prefix request for the final span and its parent chain.
    last = [0] * e_cnt
    last[-1] = 1
    chosen = list(close_ancestors(f, last))
    # The physical writer reparents interleaved DAG edges to open ancestors.
    # Follow the retained tree independently of the beam implementation.
    chain = {e_cnt - 1}
    node = e_cnt - 1
    parents = [enc.parent for enc in f.enclosures]
    while node:
        node = parents[node]
        chain.add(node)
    if chain != {i for i, keep in enumerate(chosen) if keep}:
        raise ValueError(f"{label}: final-span ancestor closure differs from retained tree")
    expected = b"".join(raw[lo:hi] for keep, (lo, hi, _, _) in zip(chosen[1:], spans, strict=True) if keep)
    projected = detokenize(beam(f, last))
    if not projected.strict_valid or projected.restore_bytes(0, limit=len(expected)) != expected:
        raise ValueError(f"{label}: final-span projection lost source octets")
    print(f"  {label:<34} raw={len(raw):>9,} B  encs={e_cnt:>5}  CCA3={len(wire):>9,} B  "
          f"beams(hdr/25/50/full)={'/'.join(sizes)}  nested_prefix_masks={len(set(map(tuple, masks)))}")


def _verify_parquet(cat: DataCatalog) -> None:
    folders = [r for sp in cat.specs if isinstance(sp, FolderSource) for r in cat.by_source(sp.name)]
    dbs = [sp for sp in cat.specs if isinstance(sp, MemoryDBSource)]
    db_rows = 0
    for sp in dbs:
        rows = cat.by_source(sp.name)
        inputs = [r for name in sp.ingest_sources for r in cat.by_source(name)]
        if not rows or any(not any((r.name, r.mime) == (q.name, q.mime) and r.read_bytes() == q.read_bytes()
                                   for q in inputs) for r in rows):
            raise ValueError(f"{sp.name}: no rows or SQLite output differs from ingested records")
        db_rows += len(rows)
    recs = [r for r in folders if 0 < r.byte_length <= 512_000][:6]
    if not recs or not db_rows:
        raise ValueError("missing folder or memory_db evidence")
    with tempfile.TemporaryDirectory(prefix="cca_pq_") as td:
        p = Path(td) / "media.parquet"
        blobs = [r.read_bytes() for r in recs]
        write_parquet_columns(p, {"name": [r.name.encode() for r in recs],
                                  "mime": [r.mime.encode() for r in recs],
                                  "octets": blobs}, compress=True)
        pq_cat = DataCatalog.from_toml_text(
            f'[[sources]]\nname="pq"\nkind="parquet"\npaths=["{p}"]\n'
        )
        got = pq_cat.by_source("pq")
        if len(got) != len(recs) or any((g.name, g.mime, g.read_bytes()) != (r.name, r.mime, b)
                                       for g, r, b in zip(got, recs, blobs, strict=True)):
            raise ValueError("Parquet round-trip mismatch")
        print(f"[1] TOML Backing Stores: folder rows={len(folders)}, SQLite matched={db_rows} | "
              f"PAR1+GZIP Parquet PASS ({len(got)} rows, {p.stat().st_size:,} B)")


def _extract_ffmpeg_motion_and_audio(
    ffmpeg_bin: str,
    media_path: str,
    *,
    n_frames: int = 8,
    height: int = 54,
    width: int = 96,
    aud_frames: int = 8,
    aud_samples: int = 512,
    audio_sr: int,
    seek_s: float = 30.0,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Decode genuine RGB motion frames and stereo float32 audio windows from a local media file."""
    mot_arr: np.ndarray | None = None
    aud_arr: np.ndarray | None = None
    mot_bytes = n_frames * height * width * 3
    try:
        proc = subprocess.run(
            [
                ffmpeg_bin, "-v", "error", "-ss", f"{seek_s:.2f}", "-i", media_path,
                "-frames:v", str(n_frames), "-vf", f"scale={width}:{height}",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
            ],
            capture_output=True,
            timeout=20,
            check=False,
        )
        if proc.returncode == 0 and len(proc.stdout) >= mot_bytes:
            mot_arr = (
                np.frombuffer(proc.stdout[:mot_bytes], dtype=np.uint8)
                .astype(np.float64)
                .reshape(n_frames, height, width, 3)
                / 255.0
            )
    except (OSError, subprocess.SubprocessError):
        mot_arr = None

    aud_n = aud_frames * aud_samples * 2
    aud_bytes = aud_n * 4
    try:
        proc = subprocess.run(
            [
                ffmpeg_bin, "-v", "error", "-ss", f"{seek_s:.2f}", "-i", media_path,
                "-vn", "-ac", "2", "-ar", str(audio_sr), "-f", "f32le",
                "-t", f"{max(0.5, aud_n / (audio_sr * 2) + 0.2):.2f}", "pipe:1",
            ],
            capture_output=True,
            timeout=20,
            check=False,
        )
        if proc.returncode == 0 and len(proc.stdout) >= aud_bytes:
            aud_arr = (
                np.frombuffer(proc.stdout[:aud_bytes], dtype="<f4")
                .astype(np.float64)
                .reshape(aud_frames, aud_samples, 2)
            )
    except (OSError, subprocess.SubprocessError):
        aud_arr = None

    return mot_arr, aud_arr


def _load_multisource_media_from_toml(
    curriculum_path: Path,
) -> tuple[list[tuple[str, np.ndarray, FieldGeometry]], list[str]]:
    """Load genuine local Steven Universe / Ghost / Animatrix / Utena motion & audio residuals."""
    cfg = load_curriculum_config(curriculum_path)
    ffmpeg_bin = cfg.binaries.ffmpeg
    out: list[tuple[str, np.ndarray, FieldGeometry]] = []
    missing = []
    for src in cfg.sources:
        if src.kind != "media":
            continue
        name = src.name
        vids: list[str] = []
        for pat in src.video_globs:
            vids.extend(sorted(glob.glob(os.path.expanduser(str(pat)))))
        if not vids:
            missing.append(f"{name} video input")
            continue
        mot, aud = _extract_ffmpeg_motion_and_audio(ffmpeg_bin, vids[0], audio_sr=cfg.media_audio_sr)
        for kind, values in (("motion", mot), ("audio", aud)):
            if values is None or values.shape[0] < 2:
                missing.append(f"{name} {kind}")
        if mot is not None and mot.shape[0] >= 2:
            mot_res = mot[1:] - mot[:-1]
            out.append((
                f"{name}:motion_resid (R=3,T=1,C=3)",
                mot_res,
                FieldGeometry(tuple(mot_res.shape[:3]), 1, 3, quant_scale=256.0),
            ))
        if aud is not None and aud.shape[0] >= 2:
            aud_res = aud[1:] - aud[:-1]
            out.append((
                f"{name}:audio_resid  (R=2,T=1,C=2)",
                aud_res,
                FieldGeometry(tuple(aud_res.shape[:2]), 1, 2, quant_scale=4096.0),
            ))
    return out, missing or ([] if out else ["curriculum media"])


def main() -> None:
    ap = argparse.ArgumentParser(description="Real LLVM-21 IR closure-stripper & Bricken beam eval")
    ap.add_argument("--config", type=Path, default=DEFAULT_TOML)
    ap.add_argument("--curriculum", type=Path, default=DEFAULT_CURRICULUM_TOML)
    ap.add_argument("--stb-dir", type=Path, default=Path("/Users/mdot/ghostty-fork/src/stb"))
    args = ap.parse_args()

    print("=== Real LLVM-21 IR Closure-Stripper, Multi-Source CCA3 Void-Algebra Bridge & Causal eps-ZTC Eval ===")
    cat = DataCatalog.from_toml(args.config)
    _verify_parquet(cat)

    stills = [r for r in cat.records if r.mime in ("image/png", "image/jpeg")]
    pcms = [r for r in cat.records if r.mime == "audio/x-raw-f32le"]
    motions = [r for r in cat.records if r.mime == "video/x-raw-rgb24"]
    if not stills or not pcms or not motions:
        raise ValueError(f"real inputs required: stills={len(stills)}, audio={len(pcms)}, motion={len(motions)}")

    # 2. Real LLVM-21 ClosureStripperPass over unmodified 8,000-line upstream stb_image.h IR!
    with tempfile.TemporaryDirectory(prefix="cca_ir_strip_") as td:
        drv_c = Path(td) / "stb_driver.c"
        drv_bc = Path(td) / "stb_driver.bc"
        drv_c.write_text(_STB_DRIVER_C, encoding="utf-8")
        subprocess.run([
            str(CLANG21), "-O0", "-Xclang", "-disable-O0-optnone", "-emit-llvm", "-c",
            f"-I{args.stb_dir}", str(drv_c), "-o", str(drv_bc),
        ], check=True)
        bc_bytes = drv_bc.read_bytes()

    stripper = UpstreamIRStripper(
        bc_bytes,
        entry_sym="cca_decode_mem",
        cursor_subs=["stbi__get8", "stbi__getn", "stbi__skip"],
        skip_subs=["stbi__refill_buffer", "stbi__at_eof"],
    )
    print(f"\n[2] Upstream LLVM-21 IR ClosureStripperPass on unmodified stb_image.h "
          f"({len(bc_bytes):,} B .bc, {len(stripper.func_names)} instrumented IR functions)")

    namespace = BeamNamespace(cat, ir_stripper=stripper)
    path = f"/items/{stills[0].item_id}"
    full = namespace.read(path + "/beam/full/raw")
    namespace_ok = full.status == 200 and full.data == stills[0].read_bytes()
    print(f"  {path}: full namespace beam exact={namespace_ok}")
    png_raw = stills[0].read_bytes()
    if Image.open(io.BytesIO(png_raw)).format != "PNG":
        buf = io.BytesIO()
        Image.open(io.BytesIO(png_raw)).save(buf, format="PNG")
        png_raw = buf.getvalue()
    jbuf = io.BytesIO()
    Image.open(io.BytesIO(png_raw)).convert("RGB").save(jbuf, format="JPEG", quality=85, progressive=True)
    jpg_raw = jbuf.getvalue()

    _verify_dag("LLVM-IR(stb_image) -> catalog-derived PNG", png_raw, stripper.strip_buffer(png_raw))
    _verify_dag("LLVM-IR(stb_image) -> re-encoded JPEG", jpg_raw, stripper.strip_buffer(jpg_raw))
    _verify_dag("LLVM-Bitstream -> stb_driver.bc", bc_bytes, list(_cca_llvm.strip_llvm_bitcode(bc_bytes)))

    # 3. Upstream libavformat AVIOContext demuxer closures (MPEG-2, MP4, MP3 — zero hand-written parsers!)
    print("\n[3] Upstream libavformat AVIOContext Demuxer Closures (in-process RAM, zero hand parsers)")
    frames = [
        np.asarray(Image.open(io.BytesIO(r.read_bytes())).convert("RGB").resize((640, 360), Image.Resampling.BILINEAR), dtype=np.uint8)
        for r in stills[:8]
    ]
    rgb_buf = b"".join(f.tobytes() for f in frames)
    pcm_buf = b"".join(r.read_bytes() for r in pcms[:8])
    mpg_raw = _cca_media.encode_media(rgb_buf, len(frames), 360, 640, pcm_buf, 48000, 2, 6, "mpeg")
    mp4_raw = _cca_media.encode_media(rgb_buf, len(frames), 360, 640, pcm_buf, 48000, 2, 6, "mp4")
    mp3_raw = _cca_media.encode_media(b"", 0, 0, 0, pcm_buf, 48000, 2, 1, "mp3")

    _verify_dag("libavformat -> muxed MPEG-2 PS", mpg_raw, list(_cca_media.demux_packet_spans(mpg_raw)))
    _verify_dag("libavformat -> muxed MP4 H264+AAC", mp4_raw, list(_cca_media.demux_packet_spans(mp4_raw)))
    _verify_dag("libavformat -> muxed MP3 128k", mp3_raw, list(_cca_media.demux_packet_spans(mp3_raw)))

    # 4. One Coarse-to-Fine Causal CCA3 Bridge Across Genuine Multi-Source Media (zero modality branches, zero fake stand-ins!)
    print("\n[4] One Coarse-to-Fine Causal CCA3 Bridge Across Genuine Local Multi-Source Media")

    def _snr_db(ref: np.ndarray, rec: np.ndarray) -> float:
        if rec.shape != ref.shape or not np.isfinite(rec).all() or not np.isfinite(ref).all():
            raise ValueError("invalid reconstruction shape or nonfinite values")
        sig = float(np.mean(ref * ref))
        err = float(np.mean((ref - rec) ** 2))
        if err == 0:
            return float("inf") if sig > 0 else float("nan")
        return 10.0 * np.log10(sig / err) if sig > 0 else float("-inf")

    # 4a. Real TOML catalog sources (Ghost stills, stereo audio windows + residuals, motion windows + residuals)
    img_arr = np.asarray(Image.open(io.BytesIO(png_raw)).convert("RGB"), dtype=np.float64)[200:456, 400:656] / 255.0
    aud_raw = np.frombuffer(pcms[0].read_bytes(), dtype="<f4")
    aud_arr = aud_raw[: 8 * 512 * 2].astype(np.float64).reshape(8, 512, 2)
    mot_raw = np.frombuffer(motions[0].read_bytes(), dtype=np.uint8)
    mot_arr = mot_raw[: 8 * 54 * 96 * 3].astype(np.float64).reshape(8, 54, 96, 3) / 255.0

    modalities: list[tuple[str, np.ndarray, FieldGeometry]] = [
        ("catalog:still        (R=2,T=0,C=3)", img_arr, FieldGeometry((256, 256), 0, 3, quant_scale=512.0)),
        ("catalog:audio        (R=2,T=1,C=2)", aud_arr, FieldGeometry((8, 512), 1, 2, quant_scale=4096.0)),
        ("catalog:audio_resid  (R=2,T=1,C=2)", aud_arr[1:] - aud_arr[:-1], FieldGeometry((7, 512), 1, 2, quant_scale=4096.0)),
        ("catalog:motion       (R=3,T=1,C=3)", mot_arr, FieldGeometry((8, 54, 96), 1, 3, quant_scale=256.0)),
        ("catalog:motion_resid (R=3,T=1,C=3)", mot_arr[1:] - mot_arr[:-1], FieldGeometry((7, 54, 96), 1, 3, quant_scale=256.0)),
    ]
    # 4b. Genuine local Steven Universe / Ghost / Animatrix / Utena motion residuals & audio residuals from TOML!
    residuals, missing = _load_multisource_media_from_toml(args.curriculum)
    modalities.extend(residuals)

    for label, arr, geom in modalities:
        w_st = lower_field_to_cca2(arr, geom, progressive_bitplanes=False)
        f_st = detokenize(w_st)
        rec_st, g_out, info_st = restore_field_from_cca2(w_st)
        if not f_st.strict_valid or g_out != geom or info_st["lifted_count"] != 0:
            raise ValueError(f"{label}: scale-stage CCA3 roundtrip invalid")
        # Verify Bricken Pervasion: ONLY root enclosure 0 emits SPAN_META (0 repeated meta bytes across arrivals!)
        meta_spans = sum(1 for s in f_st.spans if s.kind == 4)
        if meta_spans != 1:
            raise ValueError(f"{label}: expected exactly 1 shared SPAN_META via Pervasion, got {meta_spans}")
        # Compare against the quantized source hierarchy. Matching two
        # erroneous decoders or their rounded SNRs would be insufficient.
        reference = []
        for frame in (arr if geom.temporal_rank else (arr,)):
            h = dyadic_analyze_hierarchy(frame, quant_scale=geom.quant_scale)
            reference.append(dyadic_synthesize_hierarchy(h.stages, h.spatial_shape, h.channels, geom.quant_scale))
        expected = np.asarray(reference) if geom.temporal_rank else reference[0]
        if info_st["releases_decoded"] != len(reference) or not np.array_equal(rec_st, expected):
            raise ValueError(f"{label}: source hierarchy reconstruction differs")
        snr_full = _snr_db(arr, rec_st)

        # Per-stage progressive bit-plane stream + literal wire[:cut] prefix truncation!
        w_bp = lower_field_to_cca2(arr, geom, progressive_bitplanes=True)
        prefix_count = 0
        if geom.temporal_rank:
            for progressive, epsilon, full_wire in (
                (False, 0.0, w_st), (True, 0.0, w_bp),
                (False, 0.15, lower_field_to_cca2(arr, geom, epsilon=0.15)),
            ):
                for k in range(1, geom.axis_extents[0]):
                    sub_geom = geom._replace(axis_extents=(k, *geom.axis_extents[1:]))
                    sub = lower_field_to_cca2(arr[:k], sub_geom, progressive_bitplanes=progressive,
                                              epsilon=epsilon, close_stream=False)
                    # close_stream=False still emits the enclosing root close.
                    if not sub.endswith(b"\x00") or not full_wire.startswith(sub[:-1]):
                        raise ValueError(f"{label}: changed prefix at {k}, progressive={progressive}, epsilon={epsilon}")
                    prefix_count += 1
        snrs = []
        t_exp = geom.axis_extents[:geom.temporal_rank] if geom.temporal_rank > 0 else None
        for frac in (0.25, 0.50, 0.75, 1.00):
            cut = max(64, int(len(w_bp) * frac))
            r_cut, cut_geom, cut_info = restore_field_from_cca2(w_bp[:cut], expected_temporal_extents=t_exp)
            snrs.append(_snr_db(arr, r_cut))
        if (not cut_info["strict_valid"] or cut_info["releases_decoded"] != len(reference)
                or cut_geom != geom or not np.array_equal(r_cut, expected)):
            raise ValueError(f"{label}: progressive inverse differs from source hierarchy")
        print(f"  {label:<34} rels={info_st['releases_total']:>2} (meta=1, temporal cuts={prefix_count})  "
              f"stage={len(w_st):>7,} B ({snr_full:5.1f}dB)  "
              f"bp={len(w_bp):>7,} B  [:25/50/75/100%]={' / '.join(f'{x:4.1f}' for x in snrs)} dB")

    # 5. Optional Lossy epsilon-ZTC Void-Pruning Preprocessor Sweep (exact Blackwell nesting!)
    print("\n[5] Optional Lossy epsilon-ZTC Void-Pruning Pass (document-local & causal per-window RMS -> explicit void)")
    ztc_targets = [
        ("Haar Image (256x256x3)", img_arr, FieldGeometry((256, 256), 0, 3, quant_scale=512.0)),
        ("Audio Frame (512x2)",    aud_arr[0], FieldGeometry((512,), 0, 2, quant_scale=4096.0)),
        ("Motion Frame (54x96x3)", mot_arr[0], FieldGeometry((54, 96), 0, 3, quant_scale=256.0)),
    ]
    eps_grid = (0.0, 0.05, 0.15, 0.30, 0.60)
    for label, sl, geom in ztc_targets:
        hier = dyadic_analyze_hierarchy(sl, quant_scale=geom.quant_scale)
        for e_hi, e_lo in zip(eps_grid[1:], eps_grid[:-1], strict=True):
            if not verify_blackwell_nesting(hier, e_hi, e_lo):
                raise ValueError(f"{label}: Blackwell nesting failed for eps={e_hi} >= {e_lo}")
        w0 = lower_field_to_cca2(sl, geom, epsilon=0.0)
        parts = []
        for eps in eps_grid:
            res = apply_epsilon_ztc(hier, eps)
            w_e = lower_field_to_cca2(sl, geom, epsilon=eps)
            rec_e, g_e, info_e = restore_field_from_cca2(w_e)
            expected_e = dyadic_synthesize_hierarchy(res.pruned_stages, hier.spatial_shape,
                                                     hier.channels, geom.quant_scale)
            if not info_e["strict_valid"] or g_e != geom or not np.array_equal(rec_e, expected_e):
                raise ValueError(f"{label}: wire differs from pruned hierarchy at epsilon={eps}")
            parts.append(f"e={eps:.2f}:{100*res.void_fraction:4.1f}%void/{100*len(w_e)/len(w0):4.1f}%B/{_snr_db(sl, rec_e):4.1f}dB")
        print(f"  {label:<24} Blackwell=PASS  " + " | ".join(parts))

    # 6. Ordered projection of motion rows with four temporal keys.
    print("\n[6] Ordered PRI1 projection, causal window RMS, empty stage and partial replay")
    import torch

    class _RootSpans(NamedTuple):
        document_ids: torch.Tensor
        temporal_precedence_key_values: torch.Tensor
        temporal_precedence_key_offsets: torch.Tensor

    class _PRIndex(NamedTuple):
        root_spans: _RootSpans
        node_root_span_positions: torch.Tensor
        node_stages: torch.Tensor
        parent_positions: torch.Tensor
        coefficient_node_positions: torch.Tensor

    class _RowLayout(NamedTuple):
        refinement_node_positions: torch.Tensor
        valid_counts: torch.Tensor

    class _PackedRows(NamedTuple):
        values: torch.Tensor
        layout: _RowLayout

    # Build a multi-temporal (4 temporal keys) coarse-to-fine forest from 4 real motion frames
    # with padded storage width=4 while live valid_counts=3 (RGB), placing NaN/Inf/999 garbage in lane 3!
    n_keys = 4
    n_node_parts, st_parts, par_parts, rnode_parts, val_parts, vc_parts, win_parts = [], [], [], [], [], [], []
    node_base = 0
    for t_idx in range(n_keys):
        h = dyadic_analyze_hierarchy(mot_arr[t_idx], quant_scale=256.0, max_levels=3)
        n_nodes_t = int(h.node_parents.size)
        p_t = np.where(h.node_parents >= 0, h.node_parents + node_base, -1)
        n_node_parts.append(np.full(n_nodes_t, t_idx, dtype=np.int64))
        par_parts.append(p_t)
        st_t = np.empty(n_nodes_t, dtype=np.int64)
        for s_i in range(len(h.stages)):
            lo, hi = h.stage_node_offsets[s_i], h.stage_node_offsets[s_i + 1]
            st_t[lo:hi] = s_i
            rows_s = h.stages[s_i].reshape(-1, 3).astype(np.float64) / 256.0
            sub_cnt = rows_s.shape[0] // max(1, hi - lo)
            # Place NaN/Inf/999 garbage in padded lane 3 (outside valid_counts=3) to test <1e-12 immunity!
            pad_col = np.full((rows_s.shape[0], 1), 999.0, dtype=np.float64)
            if rows_s.shape[0] >= 3:
                pad_col[0, 0] = np.nan
                pad_col[1, 0] = np.inf
                pad_col[2, 0] = -np.inf
            padded = np.concatenate([rows_s, pad_col], axis=1)
            val_parts.append(padded)
            vc_parts.append(np.full(rows_s.shape[0], 3, dtype=np.int64))
            win_parts.append(np.full(rows_s.shape[0], t_idx, dtype=np.int64))
            rnode_parts.append(np.repeat(np.arange(node_base + lo, node_base + hi, dtype=np.int64), sub_cnt))
        st_parts.append(st_t)
        node_base += n_nodes_t

    pri = _PRIndex(
        root_spans=_RootSpans(
            document_ids=torch.zeros(n_keys, dtype=torch.int64),
            temporal_precedence_key_values=torch.arange(n_keys, dtype=torch.int64),
            temporal_precedence_key_offsets=torch.arange(n_keys + 1, dtype=torch.int64),
        ),
        node_root_span_positions=torch.from_numpy(np.concatenate(n_node_parts)),
        node_stages=torch.from_numpy(np.concatenate(st_parts)),
        parent_positions=torch.from_numpy(np.concatenate(par_parts)),
        coefficient_node_positions=torch.from_numpy(np.concatenate(rnode_parts)),
    )
    packed_rows = _PackedRows(
        values=torch.from_numpy(np.concatenate(val_parts, axis=0)),
        layout=_RowLayout(pri.coefficient_node_positions, torch.from_numpy(np.concatenate(vc_parts))),
    )
    win_ids = np.concatenate(win_parts)

    # Verify exact numerical identity with `document_coefficient_row_l2_rms_v1` AND `causal_window_rms`
    # despite NaN / +Inf / -Inf garbage in padded lane 3!
    live_3 = packed_rows.values[:, :3].to(torch.float64)
    ref_l2 = torch.linalg.vector_norm(live_3, dim=1)
    ref_sigma = float(torch.sqrt(torch.mean(ref_l2 * ref_l2)).item())
    ref_log_eps = torch.log(torch.clamp(ref_l2 / max(ref_sigma, 1e-12), min=1e-30))
    _, got_log_eps, got_sigma = compute_critical_epsilon_rows(
        packed_rows.values, pri.coefficient_node_positions, pri.parent_positions,
        valid_counts=packed_rows.layout.valid_counts,
    )
    if not (abs(got_sigma - ref_sigma) <= 1e-12 and np.allclose(
            got_log_eps, ref_log_eps.numpy(), atol=1e-12, rtol=0)):
        raise ValueError("document_coefficient_row_l2_rms_v1 parity failed!")

    cw_norms, cw_sigmas = causal_window_rms(
        packed_rows.values, win_ids, valid_counts=packed_rows.layout.valid_counts,
    )
    expected_sigmas = np.empty_like(cw_sigmas)
    for key in range(n_keys):
        rows = win_ids == key
        expected_sigmas[rows] = np.sqrt(np.mean(ref_l2.numpy()[rows] ** 2))
    if not (np.allclose(cw_norms, ref_l2.numpy(), atol=1e-12, rtol=0)
            and np.allclose(cw_sigmas, expected_sigmas, atol=1e-12, rtol=0)):
        raise ValueError("causal_window_rms differs from live lanes within arrival")
    if not verify_blackwell_nesting_rows(
        packed_rows.values, pri.coefficient_node_positions, pri.parent_positions,
        0.30, 0.10, valid_counts=packed_rows.layout.valid_counts,
        node_stages=pri.node_stages, rms_mode=RMS_MODE_CAUSAL_WINDOW, window_ids=win_ids,
    ):
        raise ValueError("causal_window_rms Blackwell nesting failed!")

    w_pri = lower_product_refinement_to_cca2(pri, packed_rows, quant_scale=256.0, progressive_bitplanes=False)
    f_pri = detokenize(w_pri)
    rec_pri, pri_info = restore_product_refinement_from_cca2(w_pri)
    meta_pri = sum(1 for s in f_pri.spans if s.kind == 4)
    if not f_pri.strict_valid or meta_pri != 1 or pri_info["lifted_count"] != 0:
        raise ValueError(f"PRI1 CCA3 roundtrip invalid (meta_spans={meta_pri})")
    if float(np.max(np.abs(rec_pri[:, 3]))) != 0.0:
        raise ValueError("PRI1 padded lane leaked into CCA3 output!")
    max_q_err = float(np.max(np.abs(rec_pri[:, :3] - live_3.numpy())))
    if max_q_err != 0.0:
        raise ValueError(f"PRI1 quantization roundtrip error too large: {max_q_err}")

    w_pri_bp = lower_product_refinement_to_cca2(pri, packed_rows, quant_scale=256.0, progressive_bitplanes=True)
    rec_pri_bp, _ = restore_product_refinement_from_cca2(w_pri_bp)
    if not detokenize(w_pri_bp).strict_valid or not np.array_equal(rec_pri_bp, rec_pri):
        raise ValueError("PRI1 progressive bit-plane decode != scale-stage decode!")

    w_pri_ztc = lower_product_refinement_to_cca2(pri, packed_rows, quant_scale=256.0, epsilon=0.15)

    rec_ztc, info_ztc = restore_product_refinement_from_cca2(w_pri_ztc)
    critical, _, _ = compute_critical_epsilon_rows(
        packed_rows.values, pri.coefficient_node_positions, pri.parent_positions,
        valid_counts=packed_rows.layout.valid_counts, window_ids=win_ids, rms_mode=RMS_MODE_CAUSAL_WINDOW,
    )
    retained = ((critical >= 0.15) | (pri.node_stages.numpy() == 0))[pri.coefficient_node_positions.numpy()]
    if not info_ztc["strict_valid"] or not np.array_equal(rec_ztc, np.where(retained[:, None], rec_pri, 0)):
        raise ValueError("PRI1 decoded values disagree with the per-arrival selection")

    # Verify explicit empty void stage preservation: drop all rows from stage 1 of arrival 0
    # and verify stage_row_counts[0] == (s0, 0, s2, s3) (stage 2 NEVER shifts into stage 1!).
    row_stages = pri.node_stages.numpy()[pri.coefficient_node_positions.numpy()]
    keep_mask = ~((win_ids == 0) & (row_stages == 1))
    rows_hole = _PackedRows(
        values=packed_rows.values[keep_mask],
        layout=_RowLayout(*(column[keep_mask] for column in packed_rows.layout)),
    )
    w_hole = lower_product_refinement_to_cca2(pri, rows_hole, quant_scale=256.0, progressive_bitplanes=False)
    _rec_hole, hole_info = restore_product_refinement_from_cca2(w_hole)
    if hole_info["stage_row_counts"][0][1] != 0 or hole_info["stage_row_counts"][0][2] == 0:
        raise ValueError(f"PRI1 empty void stage shifted stage 2 into stage 1: {hole_info['stage_row_counts'][0]}")

    if not hole_info["strict_valid"] or not np.array_equal(_rec_hole, rec_pri[keep_mask]):
        raise ValueError("empty stage changed surviving row values")
    # Account for every byte at incomplete cuts of real field projections.
    # These cases measure leaf replay, not universal totality.
    partials = (w_pri[:7], w_pri[:24], w_pri[:-3], w_pri_bp[:-3], w_hole[:-3])
    for fragment in partials:
        forest = detokenize(fragment)
        if forest.replay_leaves() != fragment:
            raise ValueError(f"literal replay lost bytes at cut {len(fragment)}")
        _, _, field = restore_field_from_cca2(fragment)
        _, product = restore_product_refinement_from_cca2(fragment)
        _, chirplet = restore_chirplet_description_from_cca2(fragment, return_info=True)
        if any(info["lifted_count"] != forest.lifted_count for info in (field, product, chirplet)):
            raise ValueError(f"inconsistent lifted count at cut {len(fragment)}")

    print(f"  PRI1 (4 temporal keys, {packed_rows.values.shape[0]:,} rows, NaN/Inf pad4->live3): "
          f"live and window RMS error <=1e-12  meta=1  void_stage_align=PASS  partial leaf replays={len(partials)}  "
          f"stage={len(w_pri):,} B  bp={len(w_pri_bp):,} B  eps0.15={len(w_pri_ztc):,} B ({100*len(w_pri_ztc)/len(w_pri):.1f}%)")

    if not namespace_ok:
        raise ValueError(f"{path}: namespace full beam differs from original bytes")
    if missing:
        print("PENDING missing residual measurements for " + ", ".join(missing))
        raise SystemExit(2)
    print("Completed finite measurements on the inputs listed above.")


if __name__ == "__main__":
    main()
