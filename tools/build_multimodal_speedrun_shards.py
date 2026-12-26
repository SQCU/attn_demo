"""Parallel Multimodal Speedrun Binary Shard Builder (CCA3 + mingram / clodgram).

Exports memory-mappable binary shards to data/multimodal_speedrun/<vocab_name>/
following the exact shared contract:
  - meta.json (vocab_name, vocab_path, vocab_size, seed, sources[0..7], modalities, splits)
  - For each split in ["pretrain_train", "pretrain_val", "chat_train", "chat_val"]:
      * <split>.ids.u16        (uint16[N] canonical CCA3 + vocab IDs via src.data.header)
      * <split>.scopes.u16     (uint16[N] strictly pre-action enclosing closure scope hash)
      * <split>.loss_mask.u8   (uint8[N], 0 on prompt / coarse beam prefix, 1 on target)
      * <split>.src_id.u8      (uint8[N], 0..7 matching sources order)
      * <split>.docs.jsonl     (doc_id, source, modality, tok_start, tok_len,
                                raw_bytes, wire_bytes, prompt_tok_len, is_chat)

Zero dataclasses: immutable NamedTuple records only.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import time
from typing import BinaryIO, NamedTuple, TextIO

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
_VENV_LIB = REPO_ROOT / ".venv" / "lib"
if _VENV_LIB.is_dir() and str(_VENV_LIB) not in sys.path:
    sys.path.insert(0, str(_VENV_LIB))

from src.data import header as cca_header
from src.data.cca.joint_vocab_trainer import (
    VocabTrainConfig,
    train_joint_vocabularies,
    unpack_ccv1,
)
from src.data.cca.multimodal_sampler import (
    DEFAULT_CURRICULUM_PATH,
    MODALITY_ORDER,
    MultimodalSpeedrunSampler,
    SOURCE_ORDER,
    SampledDocument,
    load_curriculum_config,
)

SPLIT_SPECS: tuple[tuple[str, str, bool], ...] = (
    ("pretrain_train", "train", False),
    ("pretrain_val", "holdout", False),
    ("chat_train", "train", True),
    ("chat_val", "holdout", True),
)


class LoadedVocab(NamedTuple):
    name: str
    path: Path
    method: int
    vocab_size: int
    native_vocab: object


class EncodedDoc(NamedTuple):
    ids: np.ndarray
    scopes: np.ndarray
    loss_mask: np.ndarray
    src_ids: np.ndarray
    prompt_tok_len: int


class SplitWriters(NamedTuple):
    ids_f: BinaryIO
    scopes_f: BinaryIO
    mask_f: BinaryIO
    src_f: BinaryIO
    docs_f: TextIO


def _load_vocab(name: str, path: Path) -> LoadedVocab:
    raw = path.read_bytes()
    method, _pieces, _scores = unpack_ccv1(raw)
    vobj = cca_header.vocab(raw)
    return LoadedVocab(
        name=name,
        path=path,
        method=method,
        vocab_size=int(vobj.size),
        native_vocab=vobj,
    )


def _as_u16_array(buf: object) -> np.ndarray:
    if isinstance(buf, np.ndarray):
        return np.ascontiguousarray(buf, dtype=np.uint16)
    if isinstance(buf, (bytes, bytearray, memoryview)):
        return np.frombuffer(buf, dtype=np.uint16)
    return np.asarray(buf, dtype=np.uint16)


def encode_document(doc: SampledDocument, lv: LoadedVocab) -> EncodedDoc:
    """Encode one SampledDocument through src.data.header into aligned uint16/uint8 arrays."""
    wire = doc.wire
    res = cca_header.encode_to_ids_with_scopes(wire, lv.native_vocab)
    ids = _as_u16_array(res.ids_u16)
    scopes = _as_u16_array(res.scopes_u16)
    if ids.size != scopes.size:
        raise RuntimeError(f"encode_to_ids_with_scopes length mismatch: {ids.size} vs {scopes.size}")
    prompt_tok_len = (
        len(cca_header.encode_ids(cca_header.detokenize(wire[:doc.prompt_byte_cut]), lv.native_vocab)) // 2
        if doc.prompt_byte_cut > 0 else 0
    )

    n = int(ids.size)
    if doc.is_chat and n > 1:
        prompt_tok_len = max(1, min(n - 1, prompt_tok_len))
        mask = np.ones(n, dtype=np.uint8)
        mask[:prompt_tok_len] = 0
    else:
        prompt_tok_len = 0
        mask = np.ones(n, dtype=np.uint8)
    src_arr = np.full(n, doc.src_id, dtype=np.uint8)
    return EncodedDoc(ids=ids, scopes=scopes, loss_mask=mask, src_ids=src_arr, prompt_tok_len=prompt_tok_len)


def _open_split_writers(out_dir: Path, split_name: str) -> SplitWriters:
    out_dir.mkdir(parents=True, exist_ok=True)
    return SplitWriters(
        ids_f=(out_dir / f"{split_name}.ids.u16").open("wb"),
        scopes_f=(out_dir / f"{split_name}.scopes.u16").open("wb"),
        mask_f=(out_dir / f"{split_name}.loss_mask.u8").open("wb"),
        src_f=(out_dir / f"{split_name}.src_id.u8").open("wb"),
        docs_f=(out_dir / f"{split_name}.docs.jsonl").open("w", encoding="utf-8"),
    )


def _close_split_writers(w: SplitWriters) -> None:
    w.ids_f.close()
    w.scopes_f.close()
    w.mask_f.close()
    w.src_f.close()
    w.docs_f.close()


def build_shards(
    sampler: MultimodalSpeedrunSampler,
    loaded_vocabs: dict[str, LoadedVocab],
    out_root: Path,
    *,
    targets: dict[str, int],
    seed: int,
    workers: int,
    batch_size: int = 32,
) -> dict[str, dict[str, object]]:
    """Stream paired multimodal documents into memory-mappable shards for all requested vocabs."""
    vocab_names = list(loaded_vocabs.keys())
    all_meta: dict[str, dict[str, object]] = {
        vn: {
            "vocab_name": vn,
            "vocab_path": str(loaded_vocabs[vn].path),
            "vocab_method": loaded_vocabs[vn].method,
            "vocab_size": loaded_vocabs[vn].vocab_size,
            "seed": seed,
            "sources": list(SOURCE_ORDER),
            "modalities": list(MODALITY_ORDER),
            "splits": {},
        }
        for vn in vocab_names
    }

    for split_idx, (split_name, base_split, is_chat) in enumerate(SPLIT_SPECS):
        target_tokens = int(targets.get(split_name, 0))
        if target_tokens <= 0:
            continue

        writers = {vn: _open_split_writers(out_root / vn, split_name) for vn in vocab_names}
        tok_counts = {vn: 0 for vn in vocab_names}
        doc_counts = {vn: 0 for vn in vocab_names}
        raw_bytes_sum = {vn: 0 for vn in vocab_names}
        wire_bytes_sum = {vn: 0 for vn in vocab_names}
        src_tok_counts = {vn: {s: 0 for s in SOURCE_ORDER} for vn in vocab_names}
        mod_tok_counts = {vn: {m: 0 for m in MODALITY_ORDER} for vn in vocab_names}

        t0 = time.perf_counter()
        split_seed = seed + 100_003 * (split_idx + 1)
        next_doc_index = 0

        try:
            with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
                while any(tok_counts[vn] < target_tokens for vn in vocab_names):
                    # Sample a parallel batch of heterogeneous documents once and encode across all vocabs
                    futs = [
                        pool.submit(
                            sampler.sample_one,
                            base_split,
                            seed=split_seed,
                            index=next_doc_index + i,
                            is_chat=is_chat,
                        )
                        for i in range(batch_size)
                    ]
                    next_doc_index += batch_size
                    docs = [f.result() for f in futs]

                    for doc in docs:
                        if all(tok_counts[vn] >= target_tokens for vn in vocab_names):
                            break
                        for vn in vocab_names:
                            if tok_counts[vn] >= target_tokens:
                                continue
                            enc = encode_document(doc, loaded_vocabs[vn])
                            n_tok = int(enc.ids.size)
                            if n_tok == 0:
                                continue
                            w = writers[vn]
                            tok_start = tok_counts[vn]
                            w.ids_f.write(enc.ids.tobytes())
                            w.scopes_f.write(enc.scopes.tobytes())
                            w.mask_f.write(enc.loss_mask.tobytes())
                            w.src_f.write(enc.src_ids.tobytes())
                            rec = {
                                "doc_id": doc.doc_id,
                                "source": doc.source,
                                "modality": doc.modality,
                                "tok_start": tok_start,
                                "tok_len": n_tok,
                                "raw_bytes": doc.raw_bytes,
                                "wire_bytes": len(doc.wire),
                                "prompt_tok_len": enc.prompt_tok_len,
                                "is_chat": doc.is_chat,
                            }
                            w.docs_f.write(json.dumps(rec, ensure_ascii=False) + "\n")

                            tok_counts[vn] += n_tok
                            doc_counts[vn] += 1
                            raw_bytes_sum[vn] += doc.raw_bytes
                            wire_bytes_sum[vn] += len(doc.wire)
                            src_tok_counts[vn][doc.source] += n_tok
                            mod_tok_counts[vn][doc.modality] += n_tok

                    elapsed = time.perf_counter() - t0
                    min_tok = min(tok_counts.values())
                    if next_doc_index % (batch_size * 8) == 0 or min_tok >= target_tokens:
                        rate = min_tok / max(1e-6, elapsed)
                        print(
                            f"[{split_name}] docs_drawn={next_doc_index} "
                            + " ".join(f"{vn}={tok_counts[vn]:,}" for vn in vocab_names)
                            + f" / {target_tokens:,} ({rate:,.0f} tok/s)",
                            flush=True,
                        )
        finally:
            for w in writers.values():
                _close_split_writers(w)

        elapsed = time.perf_counter() - t0
        for vn in vocab_names:
            all_meta[vn]["splits"][split_name] = {
                "num_tokens": tok_counts[vn],
                "num_docs": doc_counts[vn],
                "raw_bytes": raw_bytes_sum[vn],
                "wire_bytes": wire_bytes_sum[vn],
                "elapsed_sec": round(elapsed, 3),
                "source_tokens": src_tok_counts[vn],
                "modality_tokens": mod_tok_counts[vn],
                "files": {
                    "ids": f"{split_name}.ids.u16",
                    "scopes": f"{split_name}.scopes.u16",
                    "loss_mask": f"{split_name}.loss_mask.u8",
                    "src_id": f"{split_name}.src_id.u8",
                    "docs": f"{split_name}.docs.jsonl",
                },
            }

    for vn in vocab_names:
        meta_path = out_root / vn / "meta.json"
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(all_meta[vn], indent=2) + "\n", encoding="utf-8")
        print(f"[shard] wrote {meta_path}", flush=True)

    return all_meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build multimodal speedrun binary shards for mingram & clodgram.")
    ap.add_argument("--config", type=Path, default=DEFAULT_CURRICULUM_PATH)
    ap.add_argument("--out-root", type=Path, default=REPO_ROOT / "data" / "multimodal_speedrun")
    ap.add_argument("--vocabs", nargs="+", default=["mingram", "clodgram"], choices=["mingram", "clodgram", "mingram-last"])
    ap.add_argument("--target-train-tokens", type=int, default=12_000_000)
    ap.add_argument("--target-val-tokens", type=int, default=1_000_000)
    ap.add_argument("--target-chat-tokens", type=int, default=2_000_000)
    ap.add_argument("--target-chat-val-tokens", type=int, default=250_000)
    ap.add_argument("--vocab-size", type=int, default=2048)
    ap.add_argument("--clodgram-vocab-size", type=int, default=2048)
    ap.add_argument("--vocab-docs-per-source", type=int, default=256)
    ap.add_argument("--vocab-max-bytes-per-source", type=int, default=1_048_576)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--reuse-vocabs", action="store_true")
    ap.add_argument("--skip-su-fetch", action="store_true")
    args = ap.parse_args(argv)

    cfg = load_curriculum_config(args.config)
    use_seed = cfg.seed if args.seed is None else args.seed
    out_root = args.out_root.expanduser().resolve()
    vocab_dir = out_root / "vocabs"

    sampler = MultimodalSpeedrunSampler(
        cfg,
        repo_root=REPO_ROOT,
        fetch_su_if_missing=not args.skip_su_fetch,
    )

    vocab_files = {
        "mingram": vocab_dir / "mingram.ccv",
        "mingram-last": vocab_dir / "mingram-last.ccv",
        "clodgram": vocab_dir / "clodgram.ccv",
    }
    need_train = (not args.reuse_vocabs) or any(not vocab_files[vn].is_file() for vn in args.vocabs)
    if need_train:
        tcfg = VocabTrainConfig(
            mingram_vocab_size=args.vocab_size,
            clodgram_vocab_size=args.clodgram_vocab_size,
            docs_per_source=args.vocab_docs_per_source,
            max_bytes_per_source=args.vocab_max_bytes_per_source,
        )
        print(f"[vocab] training joint multimodal CCV1 vocabularies in {vocab_dir} ...", flush=True)
        train_joint_vocabularies(sampler, vocab_dir, train_cfg=tcfg, seed=use_seed, workers=args.workers)

    loaded_vocabs = {vn: _load_vocab(vn, vocab_files[vn]) for vn in args.vocabs}
    targets = {
        "pretrain_train": args.target_train_tokens,
        "pretrain_val": args.target_val_tokens,
        "chat_train": args.target_chat_tokens,
        "chat_val": args.target_chat_val_tokens,
    }
    build_shards(
        sampler,
        loaded_vocabs,
        out_root,
        targets=targets,
        seed=use_seed,
        workers=args.workers,
        batch_size=args.batch_size,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
