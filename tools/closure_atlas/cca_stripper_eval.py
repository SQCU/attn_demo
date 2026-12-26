"""Real compressed natural media evaluation for the Unsupervised Framing-IR Stripper.

Encodes real Ghost in the Shell HD stills and stereo PCM audio clips via ffmpeg
into JPEG, MPEG-2 PS, MP4 (H.264 + AAC), and MP3, strips unsupervised
closure-causal byte-span DAGs via `src.data.cca.stripper`, and measures exact
lossless round-trip + coding cost with and without yanked closures across both
generic `mingram.ccv` and a corpus-fitted 1024-entry inner `CCV1` vocabulary.
"""
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import NamedTuple

from src.data.cca.stripper import fit_ccv1_vocab, strip_auto, verify_partition
from src.data.header import (
    detokenize,
    detokenize_ids,
    encode_ids,
    tokenize,
    tokenize_spans,
    vocab,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FFMPEG = Path("/opt/homebrew/bin/ffmpeg")
STILLS_DIR = Path("/Users/mdot/datasets/ghost_in_the_shell_stills_20260929/frames")
AUDIO_DIR = Path("/Users/mdot/datasets/ghost_chirplet_windows_20260930")
MINGRAM_CCV = REPO_ROOT / "cmux-assets/main/closure-atlas/ccc/mingram.ccv"
MINGRAM_LAST_CCV = REPO_ROOT / "cmux-assets/main/closure-atlas/ccc/mingram-last.ccv"

SPAN_VALUES = 7


class MediaSample(NamedTuple):
    name: str
    expected_fmt: str
    raw: bytes


class EvalRow(NamedTuple):
    name: str
    fmt: str
    raw_bytes: int
    num_spans: int
    max_depth: int
    flat_bytes: int
    closed_bytes: int
    mg_flat_toks: int
    mg_closed_toks: int
    mgl_flat_toks: int
    mgl_closed_toks: int
    fit_flat_toks: int
    fit_closed_toks: int


def _run_ffmpeg(args: list[str]) -> None:
    cmd = [str(FFMPEG), "-y", "-v", "error", *args]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({' '.join(cmd)}): {res.stderr.strip()}")


def _encode_real_media(tmp: Path) -> list[MediaSample]:
    samples: list[MediaSample] = []

    # 1. 8 real HD Ghost in the Shell JPEGs
    for i in range(8):
        src = STILLS_DIR / f"frame_{i:03d}.png"
        dst = tmp / f"still_{i:03d}.jpg"
        _run_ffmpeg(["-i", str(src), "-q:v", "5", str(dst)])
        samples.append(MediaSample(dst.name, "jpeg", dst.read_bytes()))

    # Prepare two stereo PCM clips from real audio_0..7.f32 for muxing
    pcm_a = tmp / "audio_0_3.f32"
    pcm_a.write_bytes(b"".join((AUDIO_DIR / f"audio_{i}.f32").read_bytes() for i in range(4)))
    pcm_b = tmp / "audio_4_7.f32"
    pcm_b.write_bytes(b"".join((AUDIO_DIR / f"audio_{i}.f32").read_bytes() for i in range(4, 8)))

    # 2. Real MPEG-2 Program Streams (mpeg2video + mp2)
    for label, start_f, pcm in (("clip_a", 0, pcm_a), ("clip_b", 8, pcm_b)):
        dst = tmp / f"ghost_{label}.mpg"
        _run_ffmpeg([
            "-framerate", "24", "-start_number", str(start_f),
            "-i", str(STILLS_DIR / "frame_%03d.png"),
            "-f", "f32le", "-ar", "48000", "-ac", "2", "-i", str(pcm),
            "-frames:v", "8",
            "-c:v", "mpeg2video", "-q:v", "6", "-c:a", "mp2", "-b:a", "128k",
            "-f", "mpeg", str(dst),
        ])
        samples.append(MediaSample(dst.name, "mpeg", dst.read_bytes()))

    # 3. Real MP4 containers (libx264 + aac)
    for label, start_f, pcm in (("clip_a", 0, pcm_a), ("clip_b", 8, pcm_b)):
        dst = tmp / f"ghost_{label}.mp4"
        _run_ffmpeg([
            "-framerate", "24", "-start_number", str(start_f),
            "-i", str(STILLS_DIR / "frame_%03d.png"),
            "-f", "f32le", "-ar", "48000", "-ac", "2", "-i", str(pcm),
            "-frames:v", "8",
            "-c:v", "libx264", "-crf", "24", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(dst),
        ])
        samples.append(MediaSample(dst.name, "mp4", dst.read_bytes()))

    # 4. 8 real MP3 audio clips (libmp3lame 128k)
    for i in range(8):
        src = AUDIO_DIR / f"audio_{i}.f32"
        dst = tmp / f"audio_{i}.mp3"
        _run_ffmpeg([
            "-f", "f32le", "-ar", "48000", "-ac", "2", "-i", str(src),
            "-c:a", "libmp3lame", "-b:a", "128k", str(dst),
        ])
        samples.append(MediaSample(dst.name, "mp3", dst.read_bytes()))

    return samples


def _value_leaves(forest) -> list[bytes]:
    wire = forest.wire
    return [wire[s.wire_lo:s.wire_hi] for s in forest.spans
            if s.kind == SPAN_VALUES and s.wire_hi > s.wire_lo]


def _pct(num: int, den: int) -> float:
    return (100.0 * (num - den) / den) if den else 0.0


def main() -> None:
    if not FFMPEG.exists():
        raise FileNotFoundError(f"ffmpeg not found at {FFMPEG}")
    mg_vocab = vocab(MINGRAM_CCV.read_bytes())
    mgl_vocab = vocab(MINGRAM_LAST_CCV.read_bytes())

    with tempfile.TemporaryDirectory(prefix="cca_stripper_eval_") as td:
        samples = _encode_real_media(Path(td))

        # Pass 1: strip closures, encode flat & closed CCA1, verify exact round-trip, collect value leaves
        prepared = []
        corpus_leaves: list[bytes] = []
        for s in samples:
            fmt, spans = strip_auto(s.raw)
            if fmt != s.expected_fmt:
                raise AssertionError(f"{s.name}: detected {fmt!r}, expected {s.expected_fmt!r}")
            max_depth = verify_partition(s.raw, spans)
            wire_flat = tokenize(s.raw)
            wire_closed = tokenize_spans(s.raw, spans)
            if len(spans) > 1 and len(wire_closed) <= len(wire_flat):
                raise AssertionError(
                    f"{s.name}: expected len(wire_closed)={len(wire_closed)} > len(wire_flat)={len(wire_flat)}"
                )
            f_flat = detokenize(wire_flat)
            f_closed = detokenize(wire_closed)
            if not (f_flat.strict_valid and f_closed.strict_valid):
                raise AssertionError(f"{s.name}: strict_valid failed")
            if f_flat.restore_bytes(0) != s.raw:
                raise AssertionError(f"{s.name}: flat CCA1 round-trip mismatch")
            if f_closed.restore_bytes(0) != s.raw:
                raise AssertionError(f"{s.name}: closure-yanked CCA1 round-trip mismatch")
            corpus_leaves.extend(_value_leaves(f_closed))
            prepared.append((s, fmt, len(spans), max_depth, wire_flat, wire_closed, f_flat, f_closed))

        # Fit corpus-adaptive 1024-entry inner CCV1 tropical vocabulary
        fitted_ccv = fit_ccv1_vocab(corpus_leaves, vocab_size=1024, max_len=16, method=2)
        fit_vocab = vocab(fitted_ccv)

        # Pass 2: inner-vocabulary tropical tiling & exact round-trip verification
        rows: list[EvalRow] = []
        for s, fmt, k_spans, max_depth, w_flat, w_closed, f_flat, f_closed in prepared:
            ids_mg_flat = encode_ids(f_flat, mg_vocab)
            ids_mg_closed = encode_ids(f_closed, mg_vocab)
            ids_mgl_flat = encode_ids(f_flat, mgl_vocab)
            ids_mgl_closed = encode_ids(f_closed, mgl_vocab)
            ids_fit_flat = encode_ids(f_flat, fit_vocab)
            ids_fit_closed = encode_ids(f_closed, fit_vocab)

            for label, ids_buf, v in (
                ("mingram/flat", ids_mg_flat, mg_vocab),
                ("mingram/closed", ids_mg_closed, mg_vocab),
                ("mingram-last/flat", ids_mgl_flat, mgl_vocab),
                ("mingram-last/closed", ids_mgl_closed, mgl_vocab),
                ("fitted/flat", ids_fit_flat, fit_vocab),
                ("fitted/closed", ids_fit_closed, fit_vocab),
            ):
                dec = detokenize_ids(ids_buf, v)
                if not dec.strict_valid or dec.restore_bytes(0) != s.raw:
                    raise AssertionError(f"{s.name} ({label}): detokenize_ids round-trip failed")

            rows.append(EvalRow(
                name=s.name,
                fmt=fmt,
                raw_bytes=len(s.raw),
                num_spans=k_spans,
                max_depth=max_depth,
                flat_bytes=len(w_flat),
                closed_bytes=len(w_closed),
                mg_flat_toks=len(ids_mg_flat) // 2,
                mg_closed_toks=len(ids_mg_closed) // 2,
                mgl_flat_toks=len(ids_mgl_flat) // 2,
                mgl_closed_toks=len(ids_mgl_closed) // 2,
                fit_flat_toks=len(ids_fit_flat) // 2,
                fit_closed_toks=len(ids_fit_closed) // 2,
            ))

    print("=== Unsupervised Framing-IR Stripper: Real Compressed Natural Media Eval ===")
    print(f"Vocabs: mingram.ccv (V={mg_vocab.size}, m={mg_vocab.method}) | "
          f"mingram-last.ccv (V={mgl_vocab.size}, m={mgl_vocab.method}) | "
          f"corpus-fitted CCV1 (V={fit_vocab.size}, L={fit_vocab.max_len}, {len(fitted_ccv)} B)")
    hdr = (
        f"{'File':<18} {'Fmt':<4} {'|x|':>9} {'K':>5} {'D':>2} "
        f"{'|E_flat|':>9} {'+oh%':>6} {'|E_cls|':>9} {'+metaB':>7} {'+oh%':>6} | "
        f"{'MG_f':>8} {'MG_c':>8} {'B/t':>5} | {'MGL_c':>8} | {'FIT_f':>8} {'FIT_c':>8} {'B/t':>5} {'CR':>5}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        mg_bt = r.raw_bytes / r.mg_closed_toks
        fit_bt = r.raw_bytes / r.fit_closed_toks
        fit_cr = (r.fit_closed_toks * 2) / r.raw_bytes
        print(
            f"{r.name:<18} {r.fmt:<4} {r.raw_bytes:>9} {r.num_spans:>5} {r.max_depth:>2} "
            f"{r.flat_bytes:>9} {_pct(r.flat_bytes, r.raw_bytes):>+5.2f}% "
            f"{r.closed_bytes:>9} {r.closed_bytes - r.flat_bytes:>+7} "
            f"{_pct(r.closed_bytes, r.raw_bytes):>+5.2f}% | "
            f"{r.mg_flat_toks:>8} {r.mg_closed_toks:>8} {mg_bt:>5.2f} | "
            f"{r.mgl_closed_toks:>8} | "
            f"{r.fit_flat_toks:>8} {r.fit_closed_toks:>8} {fit_bt:>5.2f} {fit_cr:>5.2f}"
        )

    print("\n--- Per-Format Totals ---")
    for fmt in ("jpeg", "mpeg", "mp4", "mp3"):
        sub = [r for r in rows if r.fmt == fmt]
        raw_t = sum(r.raw_bytes for r in sub)
        k_t = sum(r.num_spans for r in sub)
        d_m = max(r.max_depth for r in sub)
        fl_t = sum(r.flat_bytes for r in sub)
        cl_t = sum(r.closed_bytes for r in sub)
        mg_f = sum(r.mg_flat_toks for r in sub)
        mg_c = sum(r.mg_closed_toks for r in sub)
        mgl_c = sum(r.mgl_closed_toks for r in sub)
        ft_f = sum(r.fit_flat_toks for r in sub)
        ft_c = sum(r.fit_closed_toks for r in sub)
        print(
            f"{fmt:<5} n={len(sub):>2} |x|={raw_t:>9} K={k_t:>5} maxD={d_m} | "
            f"flat={fl_t:>9} ({_pct(fl_t, raw_t):+.2f}%) "
            f"closed={cl_t:>9} (+{cl_t - fl_t} B, {_pct(cl_t, raw_t):+.2f}%) | "
            f"MG(f/c)={mg_f}/{mg_c} ({raw_t / mg_c:.2f} B/t) MGL_c={mgl_c} | "
            f"FIT(f/c)={ft_f}/{ft_c} ({raw_t / ft_c:.2f} B/t, tok/B={ft_c / raw_t:.3f})"
        )
    print(f"\nALL {len(rows)} REAL COMPRESSED MEDIA FILES PASSED 100% EXACT LOSSLESS ROUND-TRIP.")


if __name__ == "__main__":
    main()
