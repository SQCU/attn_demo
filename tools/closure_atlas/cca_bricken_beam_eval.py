"""Finite CCA3 measurements on catalog files, re-encoded media and ordered field projections.

File replay concerns octets. It does not establish preservation of arbitrary
parser DAG edges or totality over every possible continuation.
"""
from __future__ import annotations

import argparse
import io
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import NamedTuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from PIL import Image
import torch

from src.data.cca.fused_views import tensor_bytes
from src.data.cca.namespace import BeamNamespace, strip_llvm_bitcode_spans
from src.data.cca.source_codecs import (
    DEFAULT_MUX_REENCODE_CONFIG,
    FolderSource,
    MemoryDBSource,
    decode_timeseries_chirplet_wire,
    encode_audio_chirplet_wire,
    encode_parquet_columns,
    encode_timeseries_chirplet_wire,
    encode_video_mux_wire,
    mux_reencode_octets,
    restore_audio_chirplet_wire,
)
from src.data.header import (
    DEFAULT_CURRICULUM_PATH,
    FieldGeometry,
    LiveCorpusLoader,
    RMS_MODE_CAUSAL_WINDOW,
    apply_epsilon_ztc,
    beam,
    causal_window_rms,
    close_ancestors,
    compute_critical_epsilon,
    compute_critical_epsilon_rows,
    detokenize,
    dyadic_analyze_hierarchy,
    dyadic_synthesize_hierarchy,
    lower_field_to_cca2,
    lower_product_refinement_to_cca2,
    restore_chirplet_description_from_cca2,
    restore_field_from_cca2,
    restore_product_refinement_from_cca2,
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


def main() -> None:
    ap = argparse.ArgumentParser(description="Muxed chirplet/Opus/Haar CCA3 closure & Bricken beam eval")
    ap.add_argument("--config", type=Path, default=DEFAULT_TOML)
    ap.add_argument("--curriculum", type=Path, default=DEFAULT_CURRICULUM_PATH)
    args = ap.parse_args()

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

    print("\n[4] One Coarse-to-Fine Causal CCA3 Bridge Across Genuine Local Multi-Source Media")
    with Image.open(io.BytesIO(png_raw)) as im_png:
        rgb_png = im_png.convert("RGB")
        img_arr = (torch.frombuffer(bytearray(rgb_png.tobytes()), dtype=torch.uint8)
                   .reshape(rgb_png.height, rgb_png.width, 3)[200:456, 400:656].to(torch.float64) / 255.0)
    aud_arr = (torch.frombuffer(bytearray(pcms[0].read_bytes()), dtype=torch.float32)[:8 * 512 * 2]
               .to(torch.float64).reshape(8, 512, 2))
    mot_arr = (torch.frombuffer(bytearray(motions[0].read_bytes()), dtype=torch.uint8)[:8 * 54 * 96 * 3]
               .to(torch.float64).reshape(8, 54, 96, 3) / 255.0)

    modalities: list[tuple[str, torch.Tensor, FieldGeometry]] = [
        ("catalog:still        (R=2,T=0,C=3)", img_arr, FieldGeometry((256, 256), 0, 3, quant_scale=512.0)),
        ("catalog:audio        (R=2,T=1,C=2)", aud_arr, FieldGeometry((8, 512), 1, 2, quant_scale=4096.0)),
        ("catalog:audio_resid  (R=2,T=1,C=2)", aud_arr[1:] - aud_arr[:-1], FieldGeometry((7, 512), 1, 2, quant_scale=4096.0)),
        ("catalog:motion       (R=3,T=1,C=3)", mot_arr, FieldGeometry((8, 54, 96), 1, 3, quant_scale=256.0)),
        ("catalog:motion_resid (R=3,T=1,C=3)", mot_arr[1:] - mot_arr[:-1], FieldGeometry((7, 54, 96), 1, 3, quant_scale=256.0)),
    ]
    curr = LiveCorpusLoader.from_toml(args.curriculum)
    media = [s for s in curr.specs if s.kind == "media"]
    missing = [] if media else ["curriculum media"]
    for src in media:
        motion, audio = curr.extract_media_clip(src.name)
        for kind, raw_vals, rank, channels, scale in (
            ("motion", motion, 3, 3, 256.0),
            ("audio", audio, 2, 2, 4096.0),
        ):
            if raw_vals is None or raw_vals.shape[0] < 2:
                missing.append(f"{src.name} {kind}")
                continue
            vals = _as_t(raw_vals, torch.float64)
            residual = vals[1:] - vals[:-1]
            geom = FieldGeometry(tuple(residual.shape[:rank]), 1, channels, quant_scale=scale)
            modalities.append((f"{src.name}:{kind}_resid (R={rank},T=1,C={channels})", residual, geom))

    for label, arr, geom in modalities:
        w_st = lower_field_to_cca2(arr, geom, progressive_bitplanes=False)
        f_st = detokenize(w_st)
        rec_st_raw, g_out, info_st = restore_field_from_cca2(w_st)
        rec_st = _as_t(rec_st_raw, torch.float64)
        if not f_st.strict_valid or g_out != geom or info_st["lifted_count"] != 0:
            raise ValueError(f"{label}: scale-stage CCA3 roundtrip invalid")
        meta_spans = sum(1 for s in f_st.spans if s.kind == 4)
        if meta_spans != 1:
            raise ValueError(f"{label}: expected exactly 1 shared SPAN_META via Pervasion, got {meta_spans}")
        reference = []
        for frame in (arr if geom.temporal_rank else (arr,)):
            h = dyadic_analyze_hierarchy(frame, quant_scale=geom.quant_scale)
            reference.append(_as_t(dyadic_synthesize_hierarchy(h.stages, h.spatial_shape, h.channels, geom.quant_scale), torch.float64))
        expected = torch.stack(reference) if geom.temporal_rank else reference[0]
        if info_st["releases_decoded"] != len(reference) or not torch.equal(rec_st, expected):
            raise ValueError(f"{label}: source hierarchy reconstruction differs")
        snr_full = _snr_db(arr, rec_st)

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
                    if not sub.endswith(b"\x00") or not full_wire.startswith(sub[:-1]):
                        raise ValueError(f"{label}: changed prefix at {k}, progressive={progressive}, epsilon={epsilon}")
                    prefix_count += 1
        snrs = []
        t_exp = geom.axis_extents[:geom.temporal_rank] if geom.temporal_rank > 0 else None
        for frac in (0.25, 0.50, 0.75, 1.00):
            cut = max(64, int(len(w_bp) * frac))
            r_cut, cut_geom, cut_info = restore_field_from_cca2(w_bp[:cut], expected_temporal_extents=t_exp)
            snrs.append(_snr_db(arr, _as_t(r_cut, torch.float64)))
        if (not cut_info["strict_valid"] or cut_info["releases_decoded"] != len(reference)
                or cut_geom != geom or not torch.equal(_as_t(r_cut, torch.float64), expected)):
            raise ValueError(f"{label}: progressive inverse differs from source hierarchy")
        print(f"  {label:<34} rels={info_st['releases_total']:>2} (meta=1, temporal cuts={prefix_count})  "
              f"stage={len(w_st):>7,} B ({snr_full:5.1f}dB)  "
              f"bp={len(w_bp):>7,} B  [:25/50/75/100%]={' / '.join(f'{x:4.1f}' for x in snrs)} dB")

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
        w0 = lower_field_to_cca2(sl, geom, epsilon=0.0)
        parts = []
        for eps in eps_grid:
            res = apply_epsilon_ztc(hier, eps)
            w_e = lower_field_to_cca2(sl, geom, epsilon=eps)
            rec_e, g_e, info_e = restore_field_from_cca2(w_e)
            expected_e = _as_t(dyadic_synthesize_hierarchy(res.pruned_stages, hier.spatial_shape, hier.channels, geom.quant_scale), torch.float64)
            rec_e_t = _as_t(rec_e, torch.float64)
            if not info_e["strict_valid"] or g_e != geom or not torch.equal(rec_e_t, expected_e):
                raise ValueError(f"{label}: wire differs from pruned hierarchy at epsilon={eps}")
            parts.append(f"e={eps:.2f}:{100*res.void_fraction:4.1f}%void/{100*len(w_e)/len(w0):4.1f}%B/{_snr_db(sl, rec_e_t):4.1f}dB")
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

    w_pri = lower_product_refinement_to_cca2(pri, packed_rows, quant_scale=256.0, progressive_bitplanes=False)
    f_pri = detokenize(w_pri)
    rec_pri_raw, pri_info = restore_product_refinement_from_cca2(w_pri)
    rec_pri = _as_t(rec_pri_raw, torch.float64)
    meta_pri = sum(1 for s in f_pri.spans if s.kind == 4)
    if not f_pri.strict_valid or meta_pri != 1 or pri_info["lifted_count"] != 0:
        raise ValueError(f"PRI1 CCA3 roundtrip invalid (meta_spans={meta_pri})")
    if float(rec_pri[:, 3].abs().max()) != 0.0:
        raise ValueError("PRI1 padded lane leaked into CCA3 output!")
    max_q_err = float((rec_pri[:, :3] - live_3).abs().max())
    if max_q_err != 0.0:
        raise ValueError(f"PRI1 quantization roundtrip error too large: {max_q_err}")

    w_pri_bp = lower_product_refinement_to_cca2(pri, packed_rows, quant_scale=256.0, progressive_bitplanes=True)
    rec_pri_bp, _ = restore_product_refinement_from_cca2(w_pri_bp)
    if not detokenize(w_pri_bp).strict_valid or not torch.equal(_as_t(rec_pri_bp, torch.float64), rec_pri):
        raise ValueError("PRI1 progressive bit-plane decode != scale-stage decode!")

    w_pri_ztc = lower_product_refinement_to_cca2(pri, packed_rows, quant_scale=256.0, epsilon=0.15)
    rec_ztc, info_ztc = restore_product_refinement_from_cca2(w_pri_ztc)
    critical, _, _ = compute_critical_epsilon_rows(
        packed_rows.values, pri.coefficient_node_positions, pri.parent_positions,
        valid_counts=packed_rows.layout.valid_counts, window_ids=win_ids, rms_mode=RMS_MODE_CAUSAL_WINDOW,
    )
    retained = ((critical >= 0.15) | (pri.node_stages == 0))[pri.coefficient_node_positions]
    if not info_ztc["strict_valid"] or not torch.equal(_as_t(rec_ztc, torch.float64), torch.where(retained[:, None], rec_pri, 0.0)):
        raise ValueError("PRI1 decoded values disagree with the per-arrival selection")

    row_stages = pri.node_stages[pri.coefficient_node_positions]
    keep_mask = ~((win_ids == 0) & (row_stages == 1))
    rows_hole = _PackedRows(
        values=packed_rows.values[keep_mask],
        layout=_RowLayout(*(column[keep_mask] for column in packed_rows.layout)),
    )
    w_hole = lower_product_refinement_to_cca2(pri, rows_hole, quant_scale=256.0, progressive_bitplanes=False)
    rec_hole, hole_info = restore_product_refinement_from_cca2(w_hole)
    if hole_info["stage_row_counts"][0][1] != 0 or hole_info["stage_row_counts"][0][2] == 0:
        raise ValueError(f"PRI1 empty void stage shifted stage 2 into stage 1: {hole_info['stage_row_counts'][0]}")
    if not hole_info["strict_valid"] or not torch.equal(_as_t(rec_hole, torch.float64), rec_pri[keep_mask]):
        raise ValueError("empty stage changed surviving row values")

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
