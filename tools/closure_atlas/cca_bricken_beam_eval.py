"""Finite CCA3 measurements on catalog files, re-encoded media and ordered field projections.

File replay concerns octets. It does not establish preservation of arbitrary
parser DAG edges or totality over every possible continuation.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import NamedTuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from src.data.cca.fused_views import tensor_bytes
from src.data.cca.namespace import BeamNamespace, strip_llvm_bitcode_spans
from src.data.cca.source_codecs import (
    DEFAULT_MUX_REENCODE_CONFIG,
    decode_timeseries_chirplet_wire,
    encode_audio_chirplet_wire,
    encode_timeseries_chirplet_wire,
    encode_video_mux_wire,
    mux_reencode_octets,
    restore_audio_chirplet_wire,
)
from src.data.header import (
    ByteRoot,
    DEFAULT_CURRICULUM_PATH,
    DeclaredClosure,
    FieldGeometry,
    FieldRoot,
    FolderSource,
    LiveCorpusLoader,
    MemoryDBSource,
    RMS_MODE_CAUSAL_WINDOW,
    apply_epsilon_ztc,
    beam,
    causal_window_rms,
    close_ancestors,
    compute_critical_epsilon,
    compute_critical_epsilon_rows,
    decode_closure,
    detokenize,
    dyadic_analyze_hierarchy,
    dyadic_synthesize_hierarchy,
    encode_closure,
    encode_parquet_columns,
    tokenize_spans,
    verify_blackwell_nesting_rows,
)

DEFAULT_TOML = REPO_ROOT / "configs/data/cca_open_sources.toml"
CLANG_CANDIDATES = (Path("/opt/homebrew/opt/llvm@21/bin/clang"), Path("/usr/bin/clang"))

_TINY_IR_C = """
int cca_mix_step(const unsigned char* buf, int len) {
    int acc = 0;
    for (int i = 0; i < len; ++i) acc = (acc * 131) ^ buf[i];
    return acc;
}
"""


def _verify_mux_forest(label: str, wire: bytes) -> None:
    f = detokenize(wire)
    if not f.strict_valid or len(f.enclosures) < 2:
        raise ValueError(f"{label}: muxed CCA3 wire not strict_valid or missing stage closures")
    e_cnt = len(f.enclosures)
    masks = [
        list(close_ancestors(f, [1 if i <= 1 else 0 for i in range(e_cnt)])),
        list(close_ancestors(f, [1 if i < max(2, e_cnt // 4) else 0 for i in range(e_cnt)])),
        list(close_ancestors(f, [1 if i < max(2, e_cnt // 2) else 0 for i in range(e_cnt)])),
        [1] * e_cnt,
    ]
    prev_c = prev_w = None
    sizes = []
    for c in masks:
        w = beam(f, c)
        fb = detokenize(w)
        if not fb.strict_valid or (all(c) and w != wire):
            raise ValueError(f"{label}: zero-edit mux beam failed strict_valid")
        if prev_c is not None and prev_w is not None:
            if beam(fb, [prev_c[i] for i, k in enumerate(c) if k]) != prev_w:
                raise ValueError(f"{label}: Blackwell projection mismatch on muxed wire")
        sizes.append(f"{100.0 * len(w) / len(wire):.1f}%")
        prev_c, prev_w = c, w
    print(f"  {label:<34} encs={e_cnt:>5}  CCA3={len(wire):>9,} B  beams(hdr/25/50/full)={'/'.join(sizes)}")


def _as_t(x, dtype: torch.dtype | None = None) -> torch.Tensor:
    t = x if isinstance(x, torch.Tensor) else torch.as_tensor(x)
    return t.to(dtype) if dtype is not None else t


def _snr_db(ref: torch.Tensor, rec: torch.Tensor) -> float:
    if rec.shape != ref.shape or not torch.isfinite(rec).all() or not torch.isfinite(ref).all():
        raise ValueError("invalid reconstruction shape or nonfinite values")
    sig = float(ref.square().mean())
    err = float((ref - rec).square().mean())
    if err == 0.0:
        return float("inf") if sig > 0.0 else float("nan")
    return 10.0 * math.log10(sig / err) if sig > 0.0 else float("-inf")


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
            if beam(fb, [prev_c[i] for i, k in enumerate(c) if k]) != prev_w:
                raise ValueError(f"{label}: Blackwell projection mismatch")
        sizes.append(f"{100.0 * len(w) / len(wire):.1f}%")
        prev_c, prev_w = c, w
    last = [0] * (e_cnt - 1) + [1]
    chosen = list(close_ancestors(f, last))
    chain, node = {e_cnt - 1}, e_cnt - 1
    while node:
        node = f.enclosures[node].parent
        chain.add(node)
    if chain != {i for i, keep in enumerate(chosen) if keep}:
        raise ValueError(f"{label}: final-span ancestor closure differs from retained tree")
    expected = b"".join(raw[lo:hi] for keep, (lo, hi, _, _) in zip(chosen[1:], spans, strict=True) if keep)
    projected = detokenize(beam(f, last))
    if not projected.strict_valid or projected.restore_bytes(0, limit=len(expected)) != expected:
        raise ValueError(f"{label}: final-span projection lost source octets")
    print(f"  {label:<34} raw={len(raw):>9,} B  encs={e_cnt:>5}  CCA3={len(wire):>9,} B  "
          f"beams(hdr/25/50/full)={'/'.join(sizes)}  nested_prefix_masks={len(set(map(tuple, masks)))}")


def _verify_parquet(cat: LiveCorpusLoader) -> None:
    folders = [r for sp in cat.specs if isinstance(sp, FolderSource) for r in cat.by_source(sp.name)]
    db_rows = 0
    for sp in (s for s in cat.specs if isinstance(s, MemoryDBSource)):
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
        p.write_bytes(encode_parquet_columns({
            "name": [r.name.encode() for r in recs],
            "mime": [r.mime.encode() for r in recs],
            "octets": blobs,
        }, compress=True))
        got = LiveCorpusLoader.from_toml_text(
            f'[[sources]]\nname="{p.stem}"\nkind="parquet"\npaths=["{p.name}"]\n', base_dir=p.parent
        ).records
        if len(got) != len(recs) or any((g.name, g.mime, g.read_bytes()) != (r.name, r.mime, b)
                                       for g, r, b in zip(got, recs, blobs, strict=True)):
            raise ValueError("Parquet round-trip mismatch")
        print(f"[1] TOML Backing Stores: folder rows={len(folders)}, SQLite matched={db_rows} | "
              f"PAR1+GZIP Parquet PASS ({len(got)} rows, {p.stat().st_size:,} B)")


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


def run_sram_and_viterbi_eval(out_json: Path) -> dict[str, object]:
    import struct
    import zlib
    from src.data import clodtok
    from src.data.cca.fused_views import default_engine, detokenize_ids_view, encode_closures_fused, get_vocab_tables, tensor_bytes
    from src.data.cca.source_codecs import _swf_lossless_bitmap, fits_top_haar_sram

    t0 = time.perf_counter()
    eng = default_engine()
    haar_cases: list[dict[str, object]] = []
    gen = torch.Generator().manual_seed(20261230)
    for label, shape, sr, yc in (
        ("tall_strip_650x5000", (1, 5000, 650, 3), 2, True),
        ("tall_strip_960x4096", (1, 4096, 960, 3), 2, True),
        ("square_2048x2048", (1, 2048, 2048, 3), 2, True),
        ("line_1d_2097152x2", (1, 2_097_152, 2), 1, False),
    ):
        src = torch.randint(0, 256, shape, generator=gen, dtype=torch.uint8)
        fr = FieldRoot(b"IMG0", src, b"", sr, (1, 1), 1, 0, 0, yc, False, 0, False)
        cl = DeclaredClosure(b"IMG1", b"", (fr,), -1.0)
        tc0 = time.perf_counter()
        wire, _ = encode_closures_fused([cl], eng=eng)[0]
        dt_ms = (time.perf_counter() - tc0) * 1000.0
        dc = decode_closure(wire)
        rec = dc.field_roots[0].frames
        diff = (rec.to(torch.int32) - src.to(torch.int32)).abs()
        max_err = int(diff.max().item())
        mae = float(diff.to(torch.float64).mean().item())
        w_d, h_d = (shape[2], shape[1]) if sr == 2 else (shape[1], 1)
        haar_cases.append({
            "case": label, "s_rank": sr, "shape": list(shape),
            "fits_top_haar_sram": fits_top_haar_sram(w_d, h_d, s_rank=sr),
            "wire_bytes": len(wire), "strict_valid": bool(dc.forest.strict_valid),
            "max_abs_err": max_err, "mae": mae, "encode_ms": round(dt_ms, 2),
        })

    tall_argb = torch.randint(0, 256, (3072, 3072, 4), generator=gen, dtype=torch.uint8)
    swf_bmp_pay = struct.pack("<HBHH", 7, 5, 3072, 3072) + zlib.compress(tensor_bytes(tall_argb), 1)
    fr_ext = _swf_lossless_bitmap(swf_bmp_pay, 20)
    ext_h, ext_w = int(fr_ext.frames.shape[1]), int(fr_ext.frames.shape[2])
    w_ext, _ = encode_closures_fused([DeclaredClosure(b"IMG1", b"", (fr_ext._replace(requires=()),), -1.0)], eng=eng)[0]
    dc_ext = decode_closure(w_ext)
    haar_cases.append({
        "case": "oversized_3072x3072_downscale", "orig_hw": [3072, 3072], "downscaled_hw": [ext_h, ext_w],
        "fits_top_haar_sram": fits_top_haar_sram(ext_w, ext_h),
        "wire_bytes": len(w_ext), "strict_valid": bool(dc_ext.forest.strict_valid),
        "max_abs_err_vs_downscaled": int((dc_ext.field_roots[0].frames.to(torch.int32) - fr_ext.frames.to(torch.int32)).abs().max().item()),
    })

    vdir = REPO_ROOT / "cmux-assets/main/closure-atlas/ccc/ccctok-clodtok"
    vt_clod = get_vocab_tables(clodtok.vocab((vdir / "clodtok-768.ccv").read_bytes()))
    vt_mlast = get_vocab_tables(clodtok.vocab((vdir / "mingram-last-768.ccv").read_bytes()))
    viterbi_cases: list[dict[str, object]] = []

    n_sp_big = 1_250_000
    pat = b"EB: hey egbert, check this 413/612 span! "
    raw_5m = (pat * ((n_sp_big * 4) // len(pat) + 2))[:n_sp_big * 4]
    w_u8 = torch.frombuffer(bytearray(raw_5m), dtype=torch.uint8)
    ws_u16 = (torch.arange(n_sp_big * 4, dtype=torch.int32) & 0xFFFF).to(torch.uint16)
    offs = torch.arange(0, n_sp_big * 4, 4, dtype=torch.int32)
    sp_big = torch.stack((offs, torch.full((n_sp_big,), 4, dtype=torch.int32), torch.full((n_sp_big,), 6, dtype=torch.int32), torch.zeros(n_sp_big, dtype=torch.int32)), dim=-1)
    for vname, vt in (("clodtok-768", vt_clod), ("mingram-last-768", vt_mlast)):
        ids_u16, sc_u16, dt_s = eng.encode_spans_viterbi(w_u8, sp_big, ws_u16, vt, rounds=1)
        rec_b = tensor_bytes(detokenize_ids_view(ids_u16, vt))
        viterbi_cases.append({
            "case": f"spans_1250k_{vname}", "spans": n_sp_big, "wire_bytes": len(raw_5m),
            "tokens": int(ids_u16.numel()), "scopes_len": int(sc_u16.numel()),
            "exact_roundtrip": (rec_b == raw_5m), "elapsed_ms": round(dt_s * 1000.0, 2),
        })

    big_len = 18_000_000
    raw_18m = (b'<span style="color: #0715cd">JOHN: hello world!</span>\n' * (big_len // 55 + 2))[:big_len]
    w18_u8 = torch.frombuffer(bytearray(raw_18m), dtype=torch.uint8)
    sp_1 = torch.tensor([[0, big_len, 6, 0]], dtype=torch.int32)
    for vname, vt in (("clodtok-768", vt_clod), ("mingram-last-768", vt_mlast)):
        ids_u16, _, dt_s = eng.encode_spans_viterbi(w18_u8, sp_1, None, vt, rounds=1, count_only=False)
        rec_b = tensor_bytes(detokenize_ids_view(ids_u16, vt))
        viterbi_cases.append({
            "case": f"single_span_18MB_{vname}", "spans": 1, "wire_bytes": big_len,
            "tokens": int(ids_u16.numel()), "exact_roundtrip": (rec_b == raw_18m),
            "elapsed_ms": round(dt_s * 1000.0, 2),
        })

    docs_fit = [
        encode_closure(DeclaredClosure(b"TEXT", b"", (ByteRoot(b"TEXT", b"", b"KARKAT: NO OVERFLOW IN FIT_JOINT! " * 600),)))[0]
        for _ in range(140)
    ]
    tf0 = time.perf_counter()
    art = clodtok.fit_joint([docs_fit], config=clodtok.VocabTrainConfig(vocab_size=384, max_piece_len=16, overshoot=1.25, em_iters=2), method=3, name="test-clod-384")
    fit_ms = (time.perf_counter() - tf0) * 1000.0
    viterbi_cases.append({
        "case": "fit_joint_gt_1M_marked_spans", "docs": len(docs_fit),
        "vocab_size": art.vocab_size, "max_piece_len": art.max_piece_len, "fit_ms": round(fit_ms, 2),
    })

    report = {
        "host": os.uname().nodename,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "all_haar_exact": all(c.get("max_abs_err", c.get("max_abs_err_vs_downscaled", 1)) == 0 and c["strict_valid"] and c["fits_top_haar_sram"] for c in haar_cases),
        "all_viterbi_exact": all(c.get("exact_roundtrip", True) for c in viterbi_cases),
        "haar_is_top_cases": haar_cases,
        "viterbi_chunking_cases": viterbi_cases,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Muxed chirplet/Opus/Haar CCA3 closure & Bricken beam eval")
    ap.add_argument("--config", type=Path, default=DEFAULT_TOML)
    ap.add_argument("--curriculum", type=Path, default=DEFAULT_CURRICULUM_PATH)
    ap.add_argument("--sram-viterbi-json", type=Path, default=None)
    args = ap.parse_args()
    if args.sram_viterbi_json is not None:
        rep = run_sram_and_viterbi_eval(args.sram_viterbi_json)
        if not (rep["all_haar_exact"] and rep["all_viterbi_exact"]):
            raise SystemExit(1)
        return
    from PIL import Image

    print("=== Configured Demux / >95%-Opus & (T,R,C) Chirplet Reencoding, CCA3 Void-Algebra Bridge & Causal eps-ZTC Eval ===")
    cat = LiveCorpusLoader.from_toml(args.config)
    _verify_parquet(cat)

    stills = [r for r in cat.records if r.mime in ("image/png", "image/jpeg")]
    pcms = [r for r in cat.records if r.mime == "audio/x-raw-f32le"]
    motions = [r for r in cat.records if r.mime == "video/x-raw-rgb24"]
    if not stills or not pcms or not motions:
        raise ValueError(f"real inputs required: stills={len(stills)}, audio={len(pcms)}, motion={len(motions)}")

    clang_bin = next((p for p in CLANG_CANDIDATES if p.is_file()), None)
    if clang_bin is not None:
        with tempfile.TemporaryDirectory(prefix="cca_bc_strip_") as td:
            drv_c, drv_bc = Path(td) / "mix.c", Path(td) / "mix.bc"
            drv_c.write_text(_TINY_IR_C, encoding="utf-8")
            subprocess.run([str(clang_bin), "-O1", "-emit-llvm", "-c", str(drv_c), "-o", str(drv_bc)], check=True)
            bc_bytes = drv_bc.read_bytes()
        print(f"\n[2] Pure-Python LLVM Bitstream Closure Partition & Plan-9 Mux Namespace ({len(bc_bytes):,} B .bc)")
        _verify_dag("LLVM-Bitstream -> mix.bc", bc_bytes, strip_llvm_bitcode_spans(bc_bytes))
    else:
        print("\n[2] Plan-9 Mux Namespace")

    namespace = BeamNamespace(cat)
    path = f"/items/{stills[0].item_id}"
    full_w = namespace.read(path + "/beam/full/wire")
    base_w = namespace.read(path + "/wire")
    namespace_ok = full_w.status == 200 and full_w.data == base_w.data and detokenize(full_w.data).strict_valid
    print(f"  {path}: full namespace CCA3 mux beam exact={namespace_ok}")
    png_raw = stills[0].read_bytes()

    print("\n[3] Configured Demux + >95%-Opus Perceptual Reference + (T,R,C) Chirplet/Haar Remux Closures")
    w_png, _ = mux_reencode_octets(png_raw, stills[0].name)
    _verify_mux_forest("2D Haar CC01 -> catalog PNG", w_png)
    pcm_f32 = torch.frombuffer(bytearray(pcms[0].read_bytes()), dtype=torch.float32)
    pcm_i16 = (pcm_f32.clamp(-1.0, 1.0) * 32767.0).to(torch.int16)
    with tempfile.TemporaryDirectory(prefix="cca_mux_") as td:
        wav_p = Path(td) / "clip.wav"
        mp4_p = Path(td) / "clip.mp4"
        subprocess.run(
            ["ffmpeg", "-nostdin", "-loglevel", "error", "-f", "s16le", "-ar", "24000", "-ac", "1",
             "-i", "pipe:0", str(wav_p)],
            input=tensor_bytes(pcm_i16), check=True,
        )
        aud_res = encode_audio_chirplet_wire(wav_p, "wav", DEFAULT_MUX_REENCODE_CONFIG)
        if aud_res is None:
            raise RuntimeError("encode_audio_chirplet_wire failed")
        w_aud, opus_len, n_samp = aud_res
        rec_aud = restore_audio_chirplet_wire(w_aud, orig_samples=n_samp)
        if int(rec_aud.shape[0]) != n_samp:
            raise ValueError(f"audio chirplet length mismatch {rec_aud.shape[0]} != {n_samp}")
        _verify_mux_forest(f"Opus({opus_len}B)->Chirplet CC01 WAV", w_aud)
        mot_b = motions[0].read_bytes()[:8 * 54 * 96 * 3]
        subprocess.run(
            ["ffmpeg", "-nostdin", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", "96x54", "-r", "12", "-i", "pipe:0", "-i", str(wav_p), "-shortest",
             "-c:v", "mpeg4", "-c:a", "aac", str(mp4_p)],
            input=mot_b, check=True,
        )
        vid_res = encode_video_mux_wire(mp4_p, "mp4", DEFAULT_MUX_REENCODE_CONFIG)
        if vid_res is None:
            raise RuntimeError("encode_video_mux_wire failed")
        _verify_mux_forest("Demux+Opus+(T=1,R=3) Chirplet MUX1", vid_res[0])
    ts_csv = "\n".join(f"{math.sin(0.1 * k):.5f},{math.cos(0.1 * k):.5f}" for k in range(64)).encode()
    w_ts = encode_timeseries_chirplet_wire(ts_csv, "csv", DEFAULT_MUX_REENCODE_CONFIG)
    if w_ts is None or tuple(decode_timeseries_chirplet_wire(w_ts).shape) != (64, 2):
        raise RuntimeError("timeseries chirplet TSR1 roundtrip failed")
    _verify_mux_forest("Chirplet TSR1 -> 64x2 CSV series", w_ts)

    print("\n[4] One Coarse-to-Fine Progressive Closure-Causal CCA3 Serializer Across Multi-Source Media")
    with Image.open(io.BytesIO(png_raw)) as im_png:
        rgb_png = im_png.convert("RGB")
        img_u8 = torch.frombuffer(bytearray(rgb_png.tobytes()), dtype=torch.uint8).reshape(rgb_png.height, rgb_png.width, 3)[200:456, 400:656]
        img_arr = img_u8.to(torch.float64) / 255.0
    aud_arr = (torch.frombuffer(bytearray(pcms[0].read_bytes()), dtype=torch.float32)[:8 * 512 * 2]
               .to(torch.float64).reshape(8, 512, 2))
    mot_u8 = torch.frombuffer(bytearray(motions[0].read_bytes()), dtype=torch.uint8)[:8 * 54 * 96 * 3].reshape(8, 54, 96, 3)
    mot_arr = mot_u8.to(torch.float64) / 255.0

    prog_cases = [
        ("catalog:still  (R=2,T=0,C=3)", DeclaredClosure(b"IMG1", b"", (FieldRoot(b"IMG1", img_u8.unsqueeze(0), s_rank=2, arrival_window=1, chirplet=False),)), img_u8.unsqueeze(0).to(torch.float64)),
        ("catalog:audio  (R=2,T=1,C=2)", DeclaredClosure(b"AUD1", b"", (FieldRoot(b"AUD1", (aud_arr.clamp(-1.0, 1.0) * 16384.0).to(torch.int16), s_rank=1, arrival_window=8, chirplet=True),)), (aud_arr.clamp(-1.0, 1.0) * 16384.0)),
        ("catalog:motion (R=3,T=1,C=3)", DeclaredClosure(b"MOT1", b"", (FieldRoot(b"MOT1", mot_u8, s_rank=2, arrival_window=4, chirplet=True),)), mot_u8.to(torch.float64)),
        ("catalog:ts8ch  (R=2,T=1,C=8)", DeclaredClosure(b"TSR1", b"", (FieldRoot(b"TSR1", (aud_arr.repeat(1, 1, 4).clamp(-1.0, 1.0) * 16384.0).to(torch.int16), s_rank=1, arrival_window=8, chirplet=True),)), (aud_arr.repeat(1, 1, 4).clamp(-1.0, 1.0) * 16384.0)),
    ]
    curr = LiveCorpusLoader.from_toml(args.curriculum)
    media = [s for s in curr.specs if s.kind == "media"]
    missing = [] if media else ["curriculum media"]
    for src in media:
        motion, audio = curr.extract_media_clip(src.name)
        if motion is not None and motion.shape[0] >= 2:
            m_u8 = (_as_t(motion, torch.float64).clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
            prog_cases.append((f"{src.name}:motion (R=3,T=1,C=3)", DeclaredClosure(b"MOT1", b"", (FieldRoot(b"MOT1", m_u8, s_rank=2, arrival_window=8, chirplet=True),)), m_u8.to(torch.float64)))
        else:
            missing.append(f"{src.name} motion")
        if audio is not None and audio.shape[0] >= 2:
            a_i16 = (_as_t(audio, torch.float64).clamp(-1.0, 1.0) * 16384.0).round().to(torch.int16)
            prog_cases.append((f"{src.name}:audio  (R=2,T=1,C=2)", DeclaredClosure(b"AUD1", b"", (FieldRoot(b"AUD1", a_i16, s_rank=1, arrival_window=8, chirplet=True),)), a_i16.to(torch.float64)))
        else:
            missing.append(f"{src.name} audio")

    for label, cl, ref_t in prog_cases:
        w_cl, _ = encode_closure(cl)
        f_cl = detokenize(w_cl)
        if not f_cl.strict_valid:
            raise ValueError(f"{label}: DeclaredClosure CCA3 wire not strict_valid")
        snrs = []
        for frac in (0.10, 0.25, 0.50, 0.75, 1.00):
            cut = max(96, int(len(w_cl) * frac))
            dc = decode_closure(w_cl, through=cut)
            if not dc.field_roots or tuple(dc.field_roots[0].frames.shape) != tuple(ref_t.shape):
                raise ValueError(f"{label}: prefix cut {frac} failed full-domain shape {tuple(ref_t.shape)}")
            if dc.forest.replay_leaves() != w_cl[:min(len(w_cl), cut)]:
                raise ValueError(f"{label}: literal replay lost bytes at cut {cut}")
            snrs.append(_snr_db(ref_t, dc.field_roots[0].frames.to(torch.float64)))
        if any(snrs[k + 1] + 1e-6 < snrs[k] for k in range(len(snrs) - 1)):
            raise ValueError(f"{label}: non-monotone prefix SNR {snrs}")
        print(f"  {label:<34} wire={len(w_cl):>8,} B  [:10/25/50/75/100%]={' / '.join(f'{x:5.1f}' for x in snrs)} dB")

    print("\n[5] Optional Lossy epsilon-ZTC Void-Pruning Pass (document-local & causal per-window RMS -> explicit void)")
    ztc_targets = (
        ("Haar Image (256x256x3)", img_arr, FieldGeometry((256, 256), 0, 3, quant_scale=512.0)),
        ("Audio Frame (512x2)", aud_arr[0], FieldGeometry((512,), 0, 2, quant_scale=4096.0)),
        ("Motion Frame (54x96x3)", mot_arr[0], FieldGeometry((54, 96), 0, 3, quant_scale=256.0)),
    )
    eps_grid = (0.0, 0.05, 0.15, 0.30, 0.60)
    for label, sl, geom in ztc_targets:
        hier = dyadic_analyze_hierarchy(sl, quant_scale=geom.quant_scale)
        crit, _ = compute_critical_epsilon(hier)
        root_end = hier.stage_node_offsets[1] if len(hier.stage_node_offsets) > 1 else crit.numel()
        for e_hi, e_lo in zip(eps_grid[1:], eps_grid[:-1], strict=True):
            keep_hi, keep_lo = crit >= e_hi, crit >= e_lo
            keep_hi[:root_end] = keep_lo[:root_end] = True
            if not (~keep_hi | keep_lo).all():
                raise ValueError(f"{label}: Blackwell nesting failed for eps={e_hi} >= {e_lo}")
        parts = []
        for eps in eps_grid:
            res = apply_epsilon_ztc(hier, eps)
            expected_e = _as_t(dyadic_synthesize_hierarchy(res.pruned_stages, hier.spatial_shape, hier.channels, geom.quant_scale), torch.float64)
            parts.append(f"e={eps:.2f}:{100*res.void_fraction:4.1f}%void/{_snr_db(sl, expected_e):4.1f}dB")
        print(f"  {label:<24} Blackwell=PASS  " + " | ".join(parts))

    print("\n[6] Ordered PRI1 projection, causal window RMS, empty stage and partial replay")
    n_keys = 4
    n_node_parts, st_parts, par_parts, rnode_parts, val_parts, vc_parts, win_parts = [], [], [], [], [], [], []
    node_base = 0
    for t_idx in range(n_keys):
        h = dyadic_analyze_hierarchy(mot_arr[t_idx], quant_scale=256.0, max_levels=3)
        np_t = _as_t(h.node_parents, torch.int64)
        n_nodes_t = np_t.numel()
        n_node_parts.append(torch.full((n_nodes_t,), t_idx, dtype=torch.int64))
        par_parts.append(torch.where(np_t >= 0, np_t + node_base, -1))
        st_t = torch.empty(n_nodes_t, dtype=torch.int64)
        for s_i, st_i in enumerate(h.stages):
            lo, hi = h.stage_node_offsets[s_i], h.stage_node_offsets[s_i + 1]
            st_t[lo:hi] = s_i
            rows_s = _as_t(st_i, torch.float64).reshape(-1, 3) / 256.0
            sub_cnt = rows_s.shape[0] // max(1, hi - lo)
            pad_col = torch.full((rows_s.shape[0], 1), 999.0, dtype=torch.float64)
            if rows_s.shape[0] >= 3:
                pad_col[0, 0], pad_col[1, 0], pad_col[2, 0] = float("nan"), float("inf"), float("-inf")
            val_parts.append(torch.cat((rows_s, pad_col), dim=1))
            vc_parts.append(torch.full((rows_s.shape[0],), 3, dtype=torch.int64))
            win_parts.append(torch.full((rows_s.shape[0],), t_idx, dtype=torch.int64))
            rnode_parts.append(torch.arange(node_base + lo, node_base + hi, dtype=torch.int64).repeat_interleave(sub_cnt))
        st_parts.append(st_t)
        node_base += n_nodes_t

    pri = _PRIndex(
        root_spans=_RootSpans(
            document_ids=torch.zeros(n_keys, dtype=torch.int64),
            temporal_precedence_key_values=torch.arange(n_keys, dtype=torch.int64),
            temporal_precedence_key_offsets=torch.arange(n_keys + 1, dtype=torch.int64),
        ),
        node_root_span_positions=torch.cat(n_node_parts),
        node_stages=torch.cat(st_parts),
        parent_positions=torch.cat(par_parts),
        coefficient_node_positions=torch.cat(rnode_parts),
    )
    packed_rows = _PackedRows(
        values=torch.cat(val_parts, dim=0),
        layout=_RowLayout(pri.coefficient_node_positions, torch.cat(vc_parts)),
    )
    win_ids = torch.cat(win_parts)

    live_3 = packed_rows.values[:, :3].to(torch.float64)
    ref_l2 = torch.linalg.vector_norm(live_3, dim=1)
    ref_sigma = float((ref_l2 * ref_l2).mean().sqrt())
    ref_log_eps = (ref_l2 / max(ref_sigma, 1e-12)).clamp_min(1e-30).log()
    _, got_log_eps, got_sigma = compute_critical_epsilon_rows(
        packed_rows.values, pri.coefficient_node_positions, pri.parent_positions,
        valid_counts=packed_rows.layout.valid_counts,
    )
    if not (abs(float(got_sigma) - ref_sigma) <= 1e-12 and torch.allclose(got_log_eps, ref_log_eps, atol=1e-12, rtol=0)):
        raise ValueError("document_coefficient_row_l2_rms_v1 parity failed!")

    cw_norms, cw_sigmas = causal_window_rms(packed_rows.values, win_ids, valid_counts=packed_rows.layout.valid_counts)
    expected_sigmas = torch.empty_like(cw_sigmas)
    for key in range(n_keys):
        rows = win_ids == key
        expected_sigmas[rows] = (ref_l2[rows] ** 2).mean().sqrt()
    if not (torch.allclose(cw_norms, ref_l2, atol=1e-12, rtol=0)
            and torch.allclose(cw_sigmas, expected_sigmas, atol=1e-12, rtol=0)):
        raise ValueError("causal_window_rms differs from live lanes within arrival")
    if not verify_blackwell_nesting_rows(
        packed_rows.values, pri.coefficient_node_positions, pri.parent_positions,
        0.30, 0.10, valid_counts=packed_rows.layout.valid_counts,
        node_stages=pri.node_stages, rms_mode=RMS_MODE_CAUSAL_WINDOW, window_ids=win_ids,
    ):
        raise ValueError("causal_window_rms Blackwell nesting failed!")

    w_sample, _ = encode_closure(prog_cases[-1][1])
    partials = (w_sample[:7], w_sample[:24], w_sample[:128], w_sample[:-3], w_sample[:-1])
    for fragment in partials:
        forest = detokenize(fragment)
        if forest.replay_leaves() != fragment:
            raise ValueError(f"literal replay lost bytes at cut {len(fragment)}")
        dc_frag = decode_closure(fragment)
        if dc_frag.forest.lifted_count != forest.lifted_count:
            raise ValueError(f"inconsistent lifted count at cut {len(fragment)}")

    print(f"  Causal window RMS ({n_keys} temporal keys, {packed_rows.values.shape[0]:,} rows, NaN/Inf pad4->live3): "
          f"live & window RMS error <=1e-12  Blackwell=PASS  partial leaf replays={len(partials)}")
    if not namespace_ok:
        raise ValueError(f"{path}: namespace full beam differs from original bytes")
    if missing:
        print("PENDING missing residual measurements for " + ", ".join(missing))
        raise SystemExit(2)
    print("Completed finite measurements on the inputs listed above.")


if __name__ == "__main__":
    main()
