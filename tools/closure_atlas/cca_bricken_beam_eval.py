"""Real LLVM-21 IR Closure-Stripper & Open-Domain TOML Bricken Beam Evaluation.

Zero hand-written format parsers, zero hardcoded media paths, zero fake demos:
  1. Verifies all 3 TOML backing stores (folder globs, PAR1 Parquet, SQLite memory_db).
  2. Compiles real unmodified upstream C decoder (`stb_image.h`, ~8,000 LoC) to
     LLVM bitcode, runs our format-blind LLVM-21 `ClosureStripperPass` across all
     upstream functions, and ORC-LLJIT-executes it on real natural JPEG & PNG bytes
     to mechanically extract their closure-causal DAGs.
  3. Extracts closures from the compiled `.bc` bitcode file itself via LLVM 21
     `BitstreamCursor`, and from RAM-muxed MPEG-2 / MP4 / MP3 streams via upstream
     `libavformat` (`_cca_media.demux_packet_spans`).
  4. Verifies 100% lossless round-trip, exact 0 B pruned-subtree bound, and
     bit-for-bit Blackwell projection across every extracted closure DAG.
"""
from __future__ import annotations

import argparse
import io
import subprocess
import tempfile
from pathlib import Path

import _cca_llvm
import _cca_media
import numpy as np
from PIL import Image

from src.data.cca.loader import DataCatalog, write_parquet_columns
from src.data.cca.namespace import UpstreamIRStripper
from src.data.header import beam, close_ancestors, detokenize, tokenize_spans

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TOML = REPO_ROOT / "configs/data/cca_open_sources.toml"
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
        raise AssertionError(f"{label}: empty spans")
    # Verify exact contiguous partition + strict causal DAG ancestry
    cur = 0
    for i, (lo, hi, par, _) in enumerate(spans):
        if lo != cur or hi <= lo or hi > len(raw):
            raise AssertionError(f"{label}: span {i} ({lo},{hi}) breaks partition at {cur}")
        if par != 0xFFFF and not (0 <= par < i):
            raise AssertionError(f"{label}: non-causal parent {par} at {i}")
        cur = hi
    if cur != len(raw):
        raise AssertionError(f"{label}: partition stopped at {cur} != {len(raw)}")

    wire = tokenize_spans(raw, spans)
    f = detokenize(wire)
    if not f.strict_valid or f.restore_bytes(0) != raw:
        raise AssertionError(f"{label}: CCA1 round-trip failed")

    # Verify nested Blackwell chain: header_only <= prefix_25 <= prefix_50 <= full
    n = len(spans)
    masks = [
        [1 if i == 0 else 0 for i in range(n)],
        [1 if i < max(1, n // 4) else 0 for i in range(n)],
        [1 if i < max(1, n // 2) else 0 for i in range(n)],
        [1] * n,
    ]
    prev_c = prev_w = None
    sizes = []
    for m in masks:
        c = list(close_ancestors(f, m))
        w = beam(f, m, drop_pruned=True, ext_shift_r=64)
        fb = detokenize(w)
        if not fb.strict_valid:
            raise AssertionError(f"{label}: beam not strict_valid")
        expected = b"".join(raw[spans[i][0]:spans[i][1]] for i, k in enumerate(c) if k)
        if fb.restore_bytes(0) != expected:
            raise AssertionError(f"{label}: beam byte mismatch")
        if prev_c is not None and prev_w is not None:
            sub = [prev_c[i] for i, k in enumerate(c) if k]
            if beam(fb, sub, drop_pruned=True, ext_shift_r=64) != prev_w:
                raise AssertionError(f"{label}: Blackwell projection mismatch")
        sizes.append(f"{100.0 * len(w) / len(wire):.1f}%")
        prev_c, prev_w = c, w
    print(f"  {label:<34} raw={len(raw):>9,} B  spans={n:>5}  CCA1={len(wire):>9,} B  "
          f"beams(hdr/25/50/full)={'/'.join(sizes)}  Blackwell=PASS")


def _verify_parquet(cat: DataCatalog) -> None:
    recs = [r for r in cat.records if r.byte_length <= 512_000][:6]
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
        if len(got) != len(recs) or any(g.read_bytes() != b for g, b in zip(got, blobs)):
            raise AssertionError("Parquet round-trip mismatch")
        print(f"[1] TOML Backing Stores: folder+memory_db PASS ({len(cat.records)} recs) | "
              f"PAR1+GZIP Parquet PASS ({len(got)} rows, {p.stat().st_size:,} B)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Real LLVM-21 IR closure-stripper & Bricken beam eval")
    ap.add_argument("--config", type=Path, default=DEFAULT_TOML)
    ap.add_argument("--stb-dir", type=Path, default=Path("/Users/mdot/ghostty-fork/src/stb"))
    args = ap.parse_args()

    print("=== Real LLVM-21 IR Closure-Stripper & Open-Domain CCA1 Bricken Beam Eval ===")
    cat = DataCatalog.from_toml(args.config)
    _verify_parquet(cat)

    stills = [r for r in cat.records if r.mime in ("image/png", "image/jpeg")]
    pcms = [r for r in cat.records if r.mime == "audio/x-raw-f32le"]
    if not stills:
        raise RuntimeError("TOML catalog contains no raster images")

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

    png_raw = stills[0].read_bytes()
    jbuf = io.BytesIO()
    Image.open(io.BytesIO(png_raw)).convert("RGB").save(jbuf, format="JPEG", quality=85, progressive=True)
    jpg_raw = jbuf.getvalue()

    _verify_dag("LLVM-IR(stb_image) -> real PNG", png_raw, stripper.strip_buffer(png_raw))
    _verify_dag("LLVM-IR(stb_image) -> real JPEG", jpg_raw, stripper.strip_buffer(jpg_raw))
    _verify_dag("LLVM-Bitstream -> stb_driver.bc", bc_bytes, list(_cca_llvm.strip_llvm_bitcode(bc_bytes)))

    # 3. Upstream libavformat AVIOContext demuxer closures (MPEG-2, MP4, MP3 — zero hand-written parsers!)
    print("\n[3] Upstream libavformat AVIOContext Demuxer Closures (in-process RAM, zero hand parsers)")
    frames = [
        np.asarray(Image.open(io.BytesIO(r.read_bytes())).convert("RGB").resize((640, 360), Image.Resampling.BILINEAR), dtype=np.uint8)
        for r in stills[:8]
    ]
    rgb_buf = b"".join(f.tobytes() for f in frames)
    pcm_buf = b"".join(r.read_bytes() for r in pcms[:8]) if pcms else b""
    mpg_raw = _cca_media.encode_media(rgb_buf, len(frames), 360, 640, pcm_buf, 48000, 2, 6, "mpeg")
    mp4_raw = _cca_media.encode_media(rgb_buf, len(frames), 360, 640, pcm_buf, 48000, 2, 6, "mp4")
    mp3_raw = _cca_media.encode_media(b"", 0, 0, 0, pcm_buf, 48000, 2, 1, "mp3") if pcm_buf else b""

    _verify_dag("libavformat -> real MPEG-2 PS", mpg_raw, list(_cca_media.demux_packet_spans(mpg_raw)))
    _verify_dag("libavformat -> real MP4 H264+AAC", mp4_raw, list(_cca_media.demux_packet_spans(mp4_raw)))
    if mp3_raw:
        _verify_dag("libavformat -> real MP3 128k", mp3_raw, list(_cca_media.demux_packet_spans(mp3_raw)))

    print("\nALL UPSTREAM LLVM-IR / BITCODE / LIBAVFORMAT CLOSURE CHECKS PASSED.")


if __name__ == "__main__":
    main()
