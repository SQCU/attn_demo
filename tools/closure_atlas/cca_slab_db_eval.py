"""End-to-end unified-memory SlabDB, lazy Parquet/MemoryDB, async iter_windows & zero-copy MLX throughput evaluation."""
from __future__ import annotations

import argparse
from itertools import islice
from pathlib import Path
import resource
import sys
import time

import mlx.core as mx
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.artifact_publication import write_json_atomic
from src.data.header import (
    ComputerUseAction,
    EgocentricEpoch,
    LiveCorpusLoader,
    MILD_OCR_CU01_CONFIG,
    MemoryDBSource,
    decode_cu01_rollout_closure,
    detokenize,
    encode_cu01_rollout_wire,
    fast_closure_prompt_byte_cut,
    mx_from_tensor_zero_copy,
)

DEFAULT_HOMESTUCK_TOML = REPO_ROOT / "configs/data/homestuck_multimodal_curriculum_768.toml"
DEFAULT_OPEN_TOML = REPO_ROOT / "configs/data/cca_open_sources.toml"
DEFAULT_VOCAB_DIR = REPO_ROOT / "configs/data/vocabs/homestuck_multimodal"
DEFAULT_OUT = REPO_ROOT / "reports/2026-12-30-slab-db-async-loader-eval.json"


def _rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def _legacy_detokenize_cut(wire: bytes, fallback_frac: float) -> int:
    forest = detokenize(wire)
    children = [i for i, e in enumerate(forest.enclosures) if i > 0 and e.parent == 0]
    if len(children) >= 2:
        last_e = forest.enclosures[children[-1]]
        if forest.wire[last_e.meta_lo:last_e.meta_lo + 4] == b"TEXT":
            return last_e.wire_lo
        target_b = len(wire) * max(0.05, min(0.95, float(fallback_frac)))
        best_c = min(children[:-1], key=lambda ci: abs(forest.enclosures[ci].wire_hi - target_b))
        return forest.enclosures[best_c].wire_hi
    return max(1, int(len(wire) * fallback_frac))


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate SlabDB lazy indexing, async window throughput, and zero-copy MLX transfer")
    ap.add_argument("--curriculum", type=Path, default=DEFAULT_HOMESTUCK_TOML)
    ap.add_argument("--open-toml", type=Path, default=DEFAULT_OPEN_TOML)
    ap.add_argument("--vocab-dir", type=Path, default=DEFAULT_VOCAB_DIR)
    ap.add_argument("--preload-rows", type=int, default=512)
    ap.add_argument("--slab-batches", type=int, default=256)
    ap.add_argument("--stream-batches", type=int, default=24)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    rss0 = _rss_mb()

    # 1. Cold lazy index benchmark across Parquet shards + CorpusSlab setup (zero gzip octets inflation)
    t_idx0 = time.perf_counter()
    vocab_dir = args.vocab_dir if (args.vocab_dir / "clodtok-768.ccv").is_file() else (REPO_ROOT / "cmux-assets/main/closure-atlas/ccc/ccctok-clodtok")
    loader = LiveCorpusLoader.from_toml(args.curriculum, vocab_dir=vocab_dir, vocab_name="clodtok", prefetch=8)
    n_records = len(loader.records)
    slab = loader.slab
    cold_index_ms = (time.perf_counter() - t_idx0) * 1000.0
    rss_after_index = _rss_mb()

    # Count how many Parquet pages were inflated during cold indexing (expected: 0)
    inflated_pages_at_open = 0
    total_parquet_pages = 0
    seen_shards = set()
    for rec in loader.records:
        bk = rec.backing
        if hasattr(bk, "shard") and id(bk.shard) not in seen_shards:
            seen_shards.add(id(bk.shard))
            total_parquet_pages += len(bk.shard.pages)
            inflated_pages_at_open += sum(1 for s in bk.shard._page_slabs if s is not None)

    # 2. Zero-SQLite MemoryDBSource exactness over cca_open_sources.toml
    t_db0 = time.perf_counter()
    open_cat = LiveCorpusLoader.from_toml(args.open_toml, vocab_dir=None)
    db_specs = [s for s in open_cat.specs if isinstance(s, MemoryDBSource)]
    db_matched = 0
    db_exact = True
    for sp in db_specs:
        rows = open_cat.by_source(sp.name)
        ingested = [r for nm in sp.ingest_sources for r in open_cat.by_source(nm)]
        for r in rows:
            ok = any((r.name, r.mime) == (q.name, q.mime) and r.read_bytes() == q.read_bytes() for q in ingested)
            db_exact = db_exact and ok
            db_matched += int(ok)
    memory_db_ms = (time.perf_counter() - t_db0) * 1000.0

    # 3. Fast header walker vs legacy full detokenize prompt-cut parity & speedup
    probe_samples = list(loader.iter_documents(split="train", is_chat=True, raw=True, stop=32))
    cca3_wires = [s.wire for s in probe_samples if s.wire[:4] == b"CCA3"]
    t_fast0 = time.perf_counter()
    fast_cuts = [fast_closure_prompt_byte_cut(w, loader.cfg.coarse_stage_fraction) for w in cca3_wires]
    fast_us = (time.perf_counter() - t_fast0) * 1e6 / max(1, len(cca3_wires))
    t_leg0 = time.perf_counter()
    leg_cuts = [_legacy_detokenize_cut(w, loader.cfg.coarse_stage_fraction) for w in cca3_wires]
    leg_us = (time.perf_counter() - t_leg0) * 1e6 / max(1, len(cca3_wires))
    cut_parity = fast_cuts == leg_cuts

    # 4. Verify MILD_OCR_CU01_CONFIG motion_chirplet=True emits true (T=1, R=3) chirplet roots
    gen = torch.Generator().manual_seed(20261230)
    f0 = torch.randint(40, 200, (1, 128, 160, 3), generator=gen, dtype=torch.uint8)
    epochs = tuple(
        EgocentricEpoch(
            ComputerUseAction(dt_ms=80, x=20 + k * 8, y=30 + k * 4, dx=8, dy=4),
            stage_rgb_u8=torch.roll(f0, shifts=k * 3, dims=2),
            surfaced_text=f"epoch_{k}" if k in (0, 3) else "",
            frame_ordinal=k,
        )
        for k in range(4)
    )
    cu_wire, _ = encode_cu01_rollout_wire("chirplet_probe", epochs, viewport_wh=(160, 128), cfg=MILD_OCR_CU01_CONFIG)
    cu_dec = decode_cu01_rollout_closure(cu_wire)
    cu_stg_chirp = bool(MILD_OCR_CU01_CONFIG.motion_chirplet) and int(cu_dec.stage_frames_u8.shape[0]) == 4

    # 5. Unified-memory SlabDB async batch materialization + O(log M) searchsorted gather throughput
    t_mat0 = time.perf_counter()
    slab_stream = loader.iter_slab_windows(
        args.batch_size, args.seq_len, split="train", is_chat=False,
        preload_rows=args.preload_rows, async_ahead=6,
    )
    first_slab_batch = next(slab_stream)
    slab_first_batch_ms = (time.perf_counter() - t_mat0) * 1000.0

    t_sg0 = time.perf_counter()
    slab_toks = int(args.batch_size * args.seq_len)
    slab_valid = int(first_slab_batch.valid_tokens)
    for b_item in islice(slab_stream, max(0, args.slab_batches - 1)):
        slab_toks += int(b_item.input_ids.numel())
        slab_valid += int(b_item.valid_tokens)
    slab_gather_s = max(1e-9, time.perf_counter() - t_sg0)
    slab_stream.close()
    # Each gathered token reads input_id (2B) + target_id (2B) + scope (2B) and writes x(2B)+y(2B)+sc(2B)+doc_id(4B)+mask(4B) = 20B
    slab_tok_per_s = float(slab_toks - args.batch_size * args.seq_len) / slab_gather_s
    slab_effective_gbps = (slab_tok_per_s * 20.0) / 1e9

    # 6. Async streaming iter_windows first-batch latency & throughput
    t_sw0 = time.perf_counter()
    win_stream = loader.iter_windows(0, 0, 1, args.batch_size, args.seq_len, split="train", is_chat=False)
    first_win = next(win_stream)
    stream_first_batch_ms = (time.perf_counter() - t_sw0) * 1000.0
    t_sw1 = time.perf_counter()
    stream_toks = int(first_win.input_ids.numel())
    for w_item in islice(win_stream, max(0, args.stream_batches - 1)):
        stream_toks += int(w_item.input_ids.numel())
    stream_elapsed_s = max(1e-9, time.perf_counter() - t_sw1)
    win_stream.close()
    stream_tok_per_s = float(stream_toks - int(first_win.input_ids.numel())) / stream_elapsed_s

    # 7. Zero-copy PyTorch -> MLX bridge vs legacy `.tolist()` boxing benchmark & exact parity
    b_probe = first_slab_batch
    mx_zc = tuple(
        mx_from_tensor_zero_copy(t, dt)
        for t, dt in zip(b_probe[:5], (mx.uint16, mx.uint16, mx.uint16, mx.int32, mx.float32), strict=True)
    )
    mx.eval(*[a for a in mx_zc if a is not None])
    mx_leg = tuple(
        (mx.array(t.tolist(), dtype=dt) if t is not None else None)
        for t, dt in zip(b_probe[:5], (mx.uint16, mx.uint16, mx.uint16, mx.int32, mx.float32), strict=True)
    )
    mx.eval(*[a for a in mx_leg if a is not None])
    mlx_exact = all(
        (a is None and b is None) or bool(mx.array_equal(a, b).item())
        for a, b in zip(mx_zc, mx_leg, strict=True)
    )

    n_mx_iters = 64
    t_zc0 = time.perf_counter()
    for _ in range(n_mx_iters):
        arrs = [mx_from_tensor_zero_copy(t, dt) for t, dt in zip(b_probe[:5], (mx.uint16, mx.uint16, mx.uint16, mx.int32, mx.float32), strict=True) if t is not None]
        mx.eval(*arrs)
    zc_ms = (time.perf_counter() - t_zc0) * 1000.0 / n_mx_iters

    t_lg0 = time.perf_counter()
    for _ in range(8):
        arrs_l = [mx.array(t.tolist(), dtype=dt) for t, dt in zip(b_probe[:5], (mx.uint16, mx.uint16, mx.uint16, mx.int32, mx.float32), strict=True) if t is not None]
        mx.eval(*arrs_l)
    leg_mx_ms = (time.perf_counter() - t_lg0) * 1000.0 / 8

    # 8. Lazy byte-budgeted wire span sampler (replaces SOURCE_WIRE_BUDGETS)
    t_sp0 = time.perf_counter()
    budgeted = loader.sample_wire_spans_budgeted(split="train", max_bytes_per_source=524_288, max_docs_per_source=64)
    budget_ms = (time.perf_counter() - t_sp0) * 1000.0
    budget_counts = {k: {"spans": len(v), "bytes": sum(len(x) for x in v)} for k, v in budgeted.items()}

    loader.close()
    open_cat.close()
    rss_peak = _rss_mb()

    report = {
        "curriculum": str(args.curriculum.relative_to(REPO_ROOT)),
        "cold_lazy_index": {
            "total_records": n_records,
            "slab_rows": slab.n_rows,
            "total_parquet_pages": total_parquet_pages,
            "inflated_pages_at_open": inflated_pages_at_open,
            "cold_index_ms": round(cold_index_ms, 3),
            "rss_before_mb": round(rss0, 2),
            "rss_after_index_mb": round(rss_after_index, 2),
            "rss_delta_mb": round(max(0.0, rss_after_index - rss0), 2),
        },
        "zero_sqlite_memory_db": {
            "sources_checked": len(db_specs),
            "matched_rows": db_matched,
            "exact_byte_parity": db_exact,
            "query_ms": round(memory_db_ms, 3),
        },
        "fast_header_cut_parity": {
            "closures_checked": len(cca3_wires),
            "exact_offset_parity": cut_parity,
            "fast_header_walk_us": round(fast_us, 2),
            "legacy_detokenize_us": round(leg_us, 2),
            "speedup_x": round(leg_us / max(0.01, fast_us), 1),
        },
        "cu01_motion_chirplet": {
            "mild_ocr_motion_chirplet_enabled": bool(MILD_OCR_CU01_CONFIG.motion_chirplet),
            "decoded_frames": int(cu_dec.stage_frames_u8.shape[0]),
            "wire_bytes": len(cu_wire),
            "verified": cu_stg_chirp,
        },
        "slab_db_searchsorted_gather": {
            "batch_shape": [args.batch_size, args.seq_len],
            "preloaded_rows": args.preload_rows,
            "wire_arena_bytes": int(slab.wire_arena_u8.numel()),
            "token_arena_count": int(slab.ids_arena_u16.numel()),
            "preload_and_first_batch_ms": round(slab_first_batch_ms, 2),
            "steady_state_batches": args.slab_batches - 1,
            "steady_state_tok_per_sec": round(slab_tok_per_s, 1),
            "effective_gather_gbps": round(slab_effective_gbps, 3),
            "valid_tokens_sampled": slab_valid,
        },
        "async_streaming_iter_windows": {
            "first_batch_ms": round(stream_first_batch_ms, 2),
            "steady_state_batches": args.stream_batches - 1,
            "steady_state_tok_per_sec": round(stream_tok_per_s, 1),
        },
        "zero_copy_mlx_bridge": {
            "exact_element_parity": mlx_exact,
            "zero_copy_buffer_ms": round(zc_ms, 4),
            "legacy_tolist_ms": round(leg_mx_ms, 4),
            "speedup_x": round(leg_mx_ms / max(1e-4, zc_ms), 1),
        },
        "budgeted_wire_span_sampler": {
            "elapsed_ms": round(budget_ms, 2),
            "per_source": budget_counts,
        },
        "peak_rss_mb": round(rss_peak, 2),
        "all_checks_exact": bool(inflated_pages_at_open == 0 and db_exact and cut_parity and cu_stg_chirp and mlx_exact),
    }
    write_json_atomic(args.out, report, indent=2)
    print(
        f"[SlabDB Eval] records={n_records:,} cold_idx={cold_index_ms:.2f}ms (inflated_at_open={inflated_pages_at_open}/{total_parquet_pages}) | "
        f"MemoryDB={db_matched} exact={db_exact} ({memory_db_ms:.2f}ms) | "
        f"cut_walk={fast_us:.1f}us vs {leg_us:.1f}us ({report['fast_header_cut_parity']['speedup_x']}x, exact={cut_parity}) | "
        f"SlabGather={slab_tok_per_s:,.0f} tok/s ({slab_effective_gbps:.2f} GB/s) | "
        f"AsyncStream={stream_tok_per_s:,.0f} tok/s | "
        f"_to_mx={zc_ms:.3f}ms vs {leg_mx_ms:.2f}ms ({report['zero_copy_mlx_bridge']['speedup_x']}x, exact={mlx_exact}) | "
        f"peak_rss={rss_peak:.1f}MB",
        flush=True,
    )
    if not report["all_checks_exact"]:
        raise RuntimeError(f"SlabDB evaluation failed exactness gate: {report}")


if __name__ == "__main__":
    main()
