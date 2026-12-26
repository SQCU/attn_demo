"""Joint Multimodal CCV1 Vocabulary Trainer (mingram, mingram-last, clodgram).

Trains TWO genuine joint multimodal CCV1 vocabularies strictly on sealed
post-pervasion CCA3 SPAN_VALUES byte slices drawn at equal 50/50 Webtext /
Multimodal weight (12.5% each across all 8 sources):

  1. mingram.ccv (CCV1 method=2, V=2048, max_len<=12) + exact-count twin
     mingram-last.ccv (CCV1 method=1, identical pieces & scores):
     - Protects all 256 single-byte atoms 0..255.
     - Incremental-index exact BPE seed to ceil(1.15 * V), followed by 2
       hard-EM Viterbi/DP recount passes via native C++ CCAVocab::tile with
       floor 1e-30, then prune to V.

  2. clodgram.ccv (CCV1 method=3, V=2048 or 4096, max_len<=12):
     - Applies reversible Land UTF-8 markers (0xF5..0xF9 + single-space
       elision, faithful to land_markers.h) ONLY to TEXT/CHAT SPAN_VALUES
       leaves before mining compounds, while mining binary byte compounds
       directly from IMG2/MOT2/AUD1 SPAN_VALUES leaves into the SAME unified
       CCV1 vocabulary (0..255 atoms + joint marked-text & multimodal compounds).

Zero dataclasses: immutable NamedTuple records only.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import heapq
import json
import math
from pathlib import Path
import struct
import sys
import time
from typing import NamedTuple

import numpy as np

from .. import header as cca_header
from .multimodal_sampler import (
    DEFAULT_CURRICULUM_PATH,
    MultimodalSpeedrunSampler,
    REPO_ROOT,
    SampledDocument,
    load_curriculum_config,
)

# CCA3 SpanKind::SPAN_VALUES == 6 (from src/data/ccc_algebra.h)
SPAN_VALUES_KIND = 6

# Reversible Land UTF-8 markers (never appear in valid UTF-8; faithful to land_markers.h)
LAND_BOW = 0xF5     # 245: beginning of word / punctuation run
LAND_EOW = 0xF6     # 246: end of word / punctuation run
LAND_SHIFT = 0xF7   # 247: title-case single-character shift
LAND_CAPS = 0xF8    # 248: all-caps run (>= 4 invertible uppercase letters)
LAND_ESCAPE = 0xF9  # 249: literal escape for octets 0xF5..0xF9

_TEXT_FOURCCS = frozenset((b"TEXT", b"CHAT"))
_CCV1_HDR = struct.Struct("<4sBI")
_CCV1_ENTRY = struct.Struct("<Id")
_ATOMS: tuple[bytes, ...] = tuple(bytes((i,)) for i in range(256))


class VocabTrainConfig(NamedTuple):
    mingram_vocab_size: int = 2048
    mingram_max_piece_len: int = 12
    mingram_overshoot: float = 1.35
    mingram_em_iters: int = 2
    mingram_floor: float = 1e-30
    clodgram_vocab_size: int = 2048
    clodgram_max_piece_len: int = 12
    clodgram_overshoot: float = 1.35
    clodgram_em_iters: int = 2
    clodgram_floor: float = 1e-30
    docs_per_source: int = 256
    max_bytes_per_source: int = 1_048_576
    min_pair_freq: int = 2


class VocabArtifact(NamedTuple):
    name: str
    method: int
    vocab_size: int
    max_piece_len: int
    ccv1_path: Path
    ccv1_bytes: bytes
    pieces: tuple[bytes, ...]
    scores: tuple[float, ...]
    stats: dict[str, object]


class ValueLeaf(NamedTuple):
    source: str
    arm: str
    meta_tag: bytes
    is_text: bool
    payload: bytes


# ---------------------------------------------------------------------------
# 1. Exact Reversible Land UTF-8 Marking (delegated to native C++ header)
# ---------------------------------------------------------------------------

def land_mark(data: bytes, capscode: bool = True) -> bytes:
    """Reversible Land UTF-8 content marking delegated to src.data.header.land_mark."""
    return cca_header.land_mark(data, capscode=capscode)


def land_unmark(data: bytes) -> bytes:
    """Exact inverse of land_mark delegated to src.data.header.land_unmark."""
    return cca_header.land_unmark(data)[0]


# ---------------------------------------------------------------------------
# 2. CCV1 Binary Serialization & Sealed SPAN_VALUES Extraction
# ---------------------------------------------------------------------------

def pack_ccv1(method: int, pieces: tuple[bytes, ...], scores: tuple[float, ...]) -> bytes:
    """Serialize (method, pieces, scores) to exact CCV1 binary format for Vocab::load_ccv1."""
    if method not in (0, 1, 2, 3, 4):
        raise ValueError(f"CCV1 method must be in 0..4, got {method}")
    if len(pieces) != len(scores):
        raise ValueError("pieces and scores length mismatch")
    if len(pieces) < 256 or len(pieces) > 65536:
        raise ValueError(f"CCV1 vocab_size must be in [256, 65536], got {len(pieces)}")
    for i in range(256):
        if pieces[i] != bytes((i,)):
            raise ValueError(f"atom {i} must be bytes([{i}]), got {pieces[i]!r}")
    buf = bytearray()
    buf.extend(_CCV1_HDR.pack(b"CCV1", method, len(pieces)))
    for w, sc in zip(pieces, scores, strict=True):
        if not (1 <= len(w) <= 64):
            raise ValueError(f"CCV1 piece length must be in [1, 64], got {len(w)}")
        buf.extend(_CCV1_ENTRY.pack(len(w), float(sc)))
        buf.extend(w)
    return bytes(buf)


def unpack_ccv1(raw: bytes) -> tuple[int, tuple[bytes, ...], tuple[float, ...]]:
    """Deserialize CCV1 binary bytes into (method, pieces, scores)."""
    if len(raw) < _CCV1_HDR.size:
        raise ValueError("truncated CCV1 header")
    magic, method, count = _CCV1_HDR.unpack_from(raw, 0)
    if magic != b"CCV1" or method not in (0, 1, 2, 3, 4) or not (256 <= count <= 65536):
        raise ValueError(f"invalid CCV1 header: magic={magic!r} method={method} count={count}")
    pos = _CCV1_HDR.size
    pieces: list[bytes] = []
    scores: list[float] = []
    for _ in range(count):
        if pos + _CCV1_ENTRY.size > len(raw):
            raise ValueError("truncated CCV1 entry header")
        wlen, sc = _CCV1_ENTRY.unpack_from(raw, pos)
        pos += _CCV1_ENTRY.size
        if wlen == 0 or wlen > 64 or pos + wlen > len(raw):
            raise ValueError(f"invalid CCV1 entry length {wlen}")
        pieces.append(raw[pos : pos + wlen])
        scores.append(sc)
        pos += wlen
    if pos != len(raw):
        raise ValueError("trailing bytes in CCV1 file")
    return method, tuple(pieces), tuple(scores)


def retie_mingram_last(mingram_ccv1: bytes) -> bytes:
    """Create the exact-count method=1 twin (mingram-last.ccv) with identical pieces & scores."""
    if len(mingram_ccv1) < 9 or mingram_ccv1[:4] != b"CCV1":
        raise ValueError("expected valid CCV1 bytes")
    return b"CCV1\x01" + mingram_ccv1[5:]


def is_text_fourcc(meta_tag: bytes) -> bool:
    return meta_tag[:4] in _TEXT_FOURCCS


def extract_span_value_leaves(
    wire: bytes,
    *,
    source: str = "",
    arm: str = "",
) -> list[ValueLeaf]:
    """Extract ONLY sealed post-pervasion SPAN_VALUES byte slices via src.data.header.detokenize."""
    forest = cca_header.detokenize(wire)
    enclosures = forest.enclosures
    leaves: list[ValueLeaf] = []
    for sp in forest.spans:
        if sp.kind != SPAN_VALUES_KIND:
            continue
        lo, hi = int(sp.wire_lo), int(sp.wire_hi)
        if hi <= lo:
            continue
        meta_tag = b""
        is_text = False
        if sp.owner < len(enclosures):
            enc = enclosures[sp.owner]
            mlo, mhi = int(enc.meta_lo), int(enc.meta_hi)
            if mhi - mlo >= 4:
                meta_tag = wire[mlo : mlo + 4]
            is_text = is_text_fourcc(meta_tag) and ((int(enc.val_spec) & 0x2F) == 4)
        leaves.append(
            ValueLeaf(
                source=source,
                arm=arm,
                meta_tag=meta_tag,
                is_text=is_text,
                payload=wire[lo:hi],
            )
        )
    return leaves


# ---------------------------------------------------------------------------
# 3. Exact Incremental-Index BPE Seed + C++ Hard-EM Viterbi/DP Recount
# ---------------------------------------------------------------------------

def _chunk_payload_for_bpe(data: bytes, is_text: bool, max_chunk: int = 64) -> list[bytes]:
    """Split a value leaf into deduplicable short chunks for fast exact BPE seeding."""
    n = len(data)
    if n <= max_chunk:
        return [data] if n >= 2 else []
    chunks: list[bytes] = []
    if is_text:
        start = 0
        while start < n:
            end = min(n, start + max_chunk)
            if end < n:
                # Prefer breaking at space/newline/LAND_EOW without splitting words
                cut = -1
                for sep in (0x0A, 0x20, LAND_EOW):
                    pos = data.rfind(sep, start + 16, end)
                    if pos > cut:
                        cut = pos + 1
                if cut > start:
                    end = cut
            if end - start >= 2:
                chunks.append(data[start:end])
            start = end
    else:
        for off in range(0, n, max_chunk):
            seg = data[off : off + max_chunk]
            if len(seg) >= 2:
                chunks.append(seg)
    return chunks


def _bpe_seed_pieces(
    weighted_chunks: dict[bytes, int],
    *,
    target_size: int,
    max_piece_len: int,
    min_pair_freq: int = 2,
) -> tuple[tuple[bytes, ...], tuple[float, ...]]:
    """Exact incremental-index BPE merge seeder protecting all 256 byte atoms."""
    pieces: list[bytes] = list(_ATOMS)
    piece_lens: list[int] = [1] * 256
    if target_size <= 256 or not weighted_chunks:
        uni = math.log(1.0 / 256.0)
        return tuple(pieces), (uni,) * 256

    seqs: list[list[int]] = []
    weights: list[int] = []
    pair_counts: dict[tuple[int, int], int] = defaultdict(int)
    pair_chunks: dict[tuple[int, int], set[int]] = defaultdict(set)

    for chunk, w in weighted_chunks.items():
        if w <= 0 or len(chunk) < 2:
            continue
        cid = len(seqs)
        seq = list(chunk)
        seqs.append(seq)
        weights.append(w)
        for j in range(len(seq) - 1):
            p = (seq[j], seq[j + 1])
            pair_counts[p] += w
            pair_chunks[p].add(cid)

    heap: list[tuple[int, int, int]] = []
    for (a, b), cnt in pair_counts.items():
        if cnt >= min_pair_freq and piece_lens[a] + piece_lens[b] <= max_piece_len:
            heap.append((-cnt, a, b))
    heapq.heapify(heap)

    while len(pieces) < target_size and heap:
        neg_cnt, a, b = heapq.heappop(heap)
        cnt = -neg_cnt
        cur_cnt = pair_counts.get((a, b), 0)
        if cur_cnt != cnt or cnt < min_pair_freq:
            continue
        if piece_lens[a] + piece_lens[b] > max_piece_len:
            continue

        new_id = len(pieces)
        new_word = pieces[a] + pieces[b]
        pieces.append(new_word)
        piece_lens.append(len(new_word))

        touched = list(pair_chunks.pop((a, b), ()))
        pair_counts.pop((a, b), None)
        dirty_pairs: set[tuple[int, int]] = set()

        for cid in touched:
            seq = seqs[cid]
            if len(seq) < 2:
                continue
            w = weights[cid]
            # Fast check if (a, b) still occurs in seq
            has_ab = False
            for j in range(len(seq) - 1):
                if seq[j] == a and seq[j + 1] == b:
                    has_ab = True
                    break
            if not has_ab:
                continue

            # Subtract all old adjacent pairs of this short chunk
            for j in range(len(seq) - 1):
                p = (seq[j], seq[j + 1])
                if p != (a, b):
                    nc = pair_counts.get(p, 0) - w
                    if nc <= 0:
                        pair_counts.pop(p, None)
                    else:
                        pair_counts[p] = nc
                    dirty_pairs.add(p)

            # Left-to-right non-overlapping replacement of (a, b) -> new_id
            new_seq: list[int] = []
            j = 0
            slen = len(seq)
            while j < slen:
                if j + 1 < slen and seq[j] == a and seq[j + 1] == b:
                    new_seq.append(new_id)
                    j += 2
                else:
                    new_seq.append(seq[j])
                    j += 1
            seqs[cid] = new_seq

            # Add all new adjacent pairs of this chunk
            for j in range(len(new_seq) - 1):
                p = (new_seq[j], new_seq[j + 1])
                pair_counts[p] = pair_counts.get(p, 0) + w
                pair_chunks[p].add(cid)
                dirty_pairs.add(p)

        for p in dirty_pairs:
            nc = pair_counts.get(p, 0)
            if nc >= min_pair_freq and piece_lens[p[0]] + piece_lens[p[1]] <= max_piece_len:
                heapq.heappush(heap, (-nc, p[0], p[1]))

    # Compute initial weighted token counts from final BPE-segmented chunks
    tok_counts = np.zeros(len(pieces), dtype=np.float64)
    for seq, w in zip(seqs, weights, strict=True):
        for tid in seq:
            tok_counts[tid] += w
    total = float(tok_counts.sum()) or 1.0
    scores = tuple(math.log((c if c > 0.0 else 1e-30) / total) for c in tok_counts)
    return tuple(pieces), scores


def _em_recount_and_prune(
    leaves_by_source: dict[str, list[bytes]],
    seed_pieces: tuple[bytes, ...],
    seed_scores: tuple[float, ...],
    *,
    final_vocab_size: int,
    em_iters: int,
    floor: float,
    tile_method: int = 2,
) -> tuple[tuple[bytes, ...], tuple[float, ...], dict[str, float]]:
    """Run hard-EM Viterbi/DP recount passes via native C++ CCAVocab::tile with equal per-source weight."""
    pieces = seed_pieces
    scores = seed_scores
    active_sources = [s for s, lvs in leaves_by_source.items() if lvs]
    if not active_sources:
        raise ValueError("No SPAN_VALUES leaves provided for EM recount")

    def _run_one_pass(cur_pieces: tuple[bytes, ...], cur_scores: tuple[float, ...]) -> tuple[np.ndarray, dict[str, float]]:
        ccv = pack_ccv1(tile_method, cur_pieces, cur_scores)
        vtab = cca_header.vocab(ccv)
        n_v = len(cur_pieces)
        balanced_counts = np.zeros(n_v, dtype=np.float64)
        tpb_by_src: dict[str, float] = {}
        for src_name in active_sources:
            src_counts = np.zeros(n_v, dtype=np.int64)
            raw_bytes = 0
            for payload in leaves_by_source[src_name]:
                raw_bytes += len(payload)
                tiled = np.frombuffer(vtab.tile(payload), dtype=np.uint16)
                if tiled.size:
                    src_counts += np.bincount(tiled, minlength=n_v)
            src_toks = float(src_counts.sum()) or 1.0
            tpb_by_src[src_name] = src_toks / max(1, raw_bytes)
            # Equal weight per source (4 webtext sources = 50%, 4 multimodal sources = 50%!)
            balanced_counts += src_counts.astype(np.float64) / src_toks
        return balanced_counts, tpb_by_src

    counts = np.zeros(len(pieces), dtype=np.float64)
    tpb_report: dict[str, float] = {}
    for _it in range(max(1, em_iters)):
        counts, tpb_report = _run_one_pass(pieces, scores)
        total = float(counts.sum()) or 1.0
        scores = tuple(math.log((c if c > 0.0 else floor) / total) for c in counts)

    # Prune to exact final_vocab_size while unconditionally protecting all 256 byte atoms 0..255
    if len(pieces) > final_vocab_size:
        n_keep_compounds = final_vocab_size - 256
        survivors = sorted(
            range(256, len(pieces)),
            key=lambda idx: (counts[idx] <= 0, -scores[idx], idx),
        )[:n_keep_compounds]
        keep_indices = (*range(256), *sorted(survivors))
        pieces = tuple(pieces[i] for i in keep_indices)
        scores = tuple(scores[i] for i in keep_indices)
        # One final recount pass to align exact Viterbi probabilities on the pruned vocabulary
        counts, tpb_report = _run_one_pass(pieces, scores)
        total = float(counts.sum()) or 1.0
        scores = tuple(math.log((c if c > 0.0 else floor) / total) for c in counts)

    return pieces, scores, tpb_report


def collect_balanced_value_leaves(
    sampler: MultimodalSpeedrunSampler,
    *,
    docs_per_source: int,
    max_bytes_per_source: int,
    seed: int,
    workers: int = 8,
) -> list[ValueLeaf]:
    """Sample sealed train-split CCA3 SPAN_VALUES leaves at strict 50/50 Webtext/Multimodal balance."""
    all_leaves: list[ValueLeaf] = []
    for src in sampler.cfg.sources:
        docs: list[SampledDocument] = sampler.sample_batch(
            "train",
            docs_per_source,
            seed=seed + 1009 * (src.src_id + 1),
            start_index=0,
            is_chat=False,
            source_name=src.name,
            workers=workers,
        )
        used_bytes = 0
        for doc in docs:
            for leaf in extract_span_value_leaves(doc.wire, source=src.name, arm=src.arm):
                if used_bytes + len(leaf.payload) > max_bytes_per_source and used_bytes > 0:
                    break
                all_leaves.append(leaf)
                used_bytes += len(leaf.payload)
            if used_bytes >= max_bytes_per_source:
                break
    return all_leaves


def _train_single_vocab(
    name: str,
    method: int,
    raw_leaves: list[ValueLeaf],
    *,
    vocab_size: int,
    max_piece_len: int,
    overshoot: float,
    em_iters: int,
    floor: float,
    min_pair_freq: int,
    apply_land_on_text: bool,
    out_path: Path,
) -> VocabArtifact:
    t0 = time.perf_counter()
    leaves_by_source: dict[str, list[bytes]] = defaultdict(list)
    bytes_by_source: dict[str, int] = defaultdict(int)
    bytes_by_arm: dict[str, int] = defaultdict(int)
    src_is_text_map: dict[str, bool] = {}
    text_leaf_count = 0
    binary_leaf_count = 0

    for leaf in raw_leaves:
        if leaf.is_text:
            src_is_text_map[leaf.source] = True
        else:
            src_is_text_map.setdefault(leaf.source, False)
        if apply_land_on_text and leaf.is_text:
            payload = land_mark(leaf.payload, capscode=(method == 4))
            text_leaf_count += 1
        else:
            payload = leaf.payload
            if leaf.is_text:
                text_leaf_count += 1
            else:
                binary_leaf_count += 1
        if payload:
            leaves_by_source[leaf.source].append(payload)
            bytes_by_source[leaf.source] += len(payload)
            bytes_by_arm[leaf.arm] += len(payload)

    # Equalize per-source byte weight for BPE seeding (strictly 12.5% per source -> 50/50 arms!)
    max_src_bytes = max(bytes_by_source.values()) if bytes_by_source else 1
    weighted_chunks: Counter[bytes] = Counter()
    for src_name, payloads in leaves_by_source.items():
        scale = max(1, int(round(max_src_bytes / max(1, bytes_by_source[src_name]))))
        src_is_text = src_is_text_map.get(src_name, False)
        for p in payloads:
            for ch in _chunk_payload_for_bpe(p, is_text=src_is_text):
                weighted_chunks[ch] += scale

    seed_target = max(vocab_size, int(math.ceil(vocab_size * overshoot)))
    seed_pieces, seed_scores = _bpe_seed_pieces(
        weighted_chunks,
        target_size=seed_target,
        max_piece_len=min(64, max_piece_len),
        min_pair_freq=min_pair_freq,
    )
    final_pieces, final_scores, tpb_by_src = _em_recount_and_prune(
        leaves_by_source,
        seed_pieces,
        seed_scores,
        final_vocab_size=vocab_size,
        em_iters=em_iters,
        floor=floor,
        tile_method=method,
    )
    ccv1_bytes = pack_ccv1(method, final_pieces, final_scores)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(ccv1_bytes)

    elapsed = time.perf_counter() - t0
    n_marked_pieces = sum(
        1 for p in final_pieces[256:] if any(LAND_BOW <= b <= LAND_ESCAPE for b in p)
    )
    n_binary_pieces = sum(
        1 for p in final_pieces[256:] if any(b == 0 or b >= 0x80 and not (LAND_BOW <= b <= LAND_ESCAPE) for b in p)
    )
    stats: dict[str, object] = {
        "elapsed_sec": round(elapsed, 3),
        "seed_vocab_size": len(seed_pieces),
        "final_vocab_size": len(final_pieces),
        "max_piece_len": max(len(p) for p in final_pieces),
        "text_leaf_count": text_leaf_count,
        "binary_leaf_count": binary_leaf_count,
        "bytes_by_source": dict(bytes_by_source),
        "bytes_by_arm": dict(bytes_by_arm),
        "tokens_per_byte_by_source": {k: round(v, 4) for k, v in tpb_by_src.items()},
        "land_marked_compounds": n_marked_pieces,
        "non_ascii_binary_compounds": n_binary_pieces,
    }
    return VocabArtifact(
        name=name,
        method=method,
        vocab_size=len(final_pieces),
        max_piece_len=max(len(p) for p in final_pieces),
        ccv1_path=out_path,
        ccv1_bytes=ccv1_bytes,
        pieces=final_pieces,
        scores=final_scores,
        stats=stats,
    )


def train_joint_vocabularies(
    sampler: MultimodalSpeedrunSampler,
    out_dir: str | Path,
    *,
    train_cfg: VocabTrainConfig | None = None,
    seed: int | None = None,
    workers: int = 8,
) -> dict[str, VocabArtifact]:
    """Train mingram.ccv (method=2), mingram-last.ccv (method=1), and clodgram.ccv (method=3)."""
    if train_cfg is None:
        vr = sampler.cfg.vocab_raw
        train_cfg = VocabTrainConfig(
            mingram_vocab_size=int(vr.get("mingram_vocab_size", 2048)),
            mingram_max_piece_len=int(vr.get("mingram_max_piece_len", 12)),
            mingram_overshoot=float(vr.get("mingram_overshoot", 1.35)),
            mingram_em_iters=int(vr.get("mingram_em_iters", 2)),
            mingram_floor=float(vr.get("mingram_floor", 1e-30)),
            clodgram_vocab_size=int(vr.get("clodgram_vocab_size", 2048)),
            clodgram_max_piece_len=int(vr.get("clodgram_max_piece_len", 12)),
            clodgram_overshoot=float(vr.get("clodgram_overshoot", 1.35)),
            clodgram_em_iters=int(vr.get("clodgram_em_iters", 2)),
            clodgram_floor=float(vr.get("clodgram_floor", 1e-30)),
            docs_per_source=int(vr.get("docs_per_source", 256)),
            max_bytes_per_source=int(vr.get("max_bytes_per_source", 1_048_576)),
        )

    out_path = Path(out_dir).expanduser().resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    use_seed = sampler.cfg.seed if seed is None else seed

    leaves = collect_balanced_value_leaves(
        sampler,
        docs_per_source=train_cfg.docs_per_source,
        max_bytes_per_source=train_cfg.max_bytes_per_source,
        seed=use_seed,
        workers=workers,
    )

    mingram = _train_single_vocab(
        "mingram",
        2,
        leaves,
        vocab_size=train_cfg.mingram_vocab_size,
        max_piece_len=train_cfg.mingram_max_piece_len,
        overshoot=train_cfg.mingram_overshoot,
        em_iters=train_cfg.mingram_em_iters,
        floor=train_cfg.mingram_floor,
        min_pair_freq=train_cfg.min_pair_freq,
        apply_land_on_text=False,
        out_path=out_path / "mingram.ccv",
    )

    mingram_last_bytes = retie_mingram_last(mingram.ccv1_bytes)
    mingram_last_path = out_path / "mingram-last.ccv"
    mingram_last_path.write_bytes(mingram_last_bytes)
    mingram_last = VocabArtifact(
        name="mingram-last",
        method=1,
        vocab_size=mingram.vocab_size,
        max_piece_len=mingram.max_piece_len,
        ccv1_path=mingram_last_path,
        ccv1_bytes=mingram_last_bytes,
        pieces=mingram.pieces,
        scores=mingram.scores,
        stats=dict(mingram.stats, retied_from="mingram.ccv"),
    )

    clodgram = _train_single_vocab(
        "clodgram",
        3,
        leaves,
        vocab_size=train_cfg.clodgram_vocab_size,
        max_piece_len=train_cfg.clodgram_max_piece_len,
        overshoot=train_cfg.clodgram_overshoot,
        em_iters=train_cfg.clodgram_em_iters,
        floor=train_cfg.clodgram_floor,
        min_pair_freq=train_cfg.min_pair_freq,
        apply_land_on_text=True,
        out_path=out_path / "clodgram.ccv",
    )

    summary = {
        k: {
            "method": art.method,
            "vocab_size": art.vocab_size,
            "max_piece_len": art.max_piece_len,
            "ccv1_path": str(art.ccv1_path),
            "stats": art.stats,
        }
        for k, art in (("mingram", mingram), ("mingram-last", mingram_last), ("clodgram", clodgram))
    }
    (out_path / "vocab_training_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return {"mingram": mingram, "mingram-last": mingram_last, "clodgram": clodgram}


def _main(argv: list[str] | None = None) -> int:
    # Ensure repo .venv/lib is on sys.path for _enclosure when invoked directly
    venv_lib = str(REPO_ROOT / ".venv" / "lib")
    if venv_lib not in sys.path and Path(venv_lib).is_dir():
        sys.path.insert(0, venv_lib)

    ap = argparse.ArgumentParser(description="Train joint multimodal CCV1 vocabularies (mingram, mingram-last, clodgram).")
    ap.add_argument("--config", type=Path, default=DEFAULT_CURRICULUM_PATH)
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data" / "multimodal_speedrun" / "vocabs")
    ap.add_argument("--mingram-vocab-size", type=int, default=2048)
    ap.add_argument("--clodgram-vocab-size", type=int, default=2048)
    ap.add_argument("--max-piece-len", type=int, default=12)
    ap.add_argument("--docs-per-source", type=int, default=256)
    ap.add_argument("--max-bytes-per-source", type=int, default=1_048_576)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args(argv)

    cfg = load_curriculum_config(args.config)
    sampler = MultimodalSpeedrunSampler(cfg, repo_root=REPO_ROOT, fetch_su_if_missing=True)
    tcfg = VocabTrainConfig(
        mingram_vocab_size=args.mingram_vocab_size,
        mingram_max_piece_len=args.max_piece_len,
        clodgram_vocab_size=args.clodgram_vocab_size,
        clodgram_max_piece_len=args.max_piece_len,
        docs_per_source=args.docs_per_source,
        max_bytes_per_source=args.max_bytes_per_source,
    )
    arts = train_joint_vocabularies(sampler, args.out_dir, train_cfg=tcfg, seed=args.seed, workers=args.workers)
    for name, art in arts.items():
        print(f"[vocab] {name}: method={art.method} V={art.vocab_size} max_len={art.max_piece_len} -> {art.ccv1_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())


__all__ = (
    "LAND_BOW",
    "LAND_CAPS",
    "LAND_EOW",
    "LAND_ESCAPE",
    "LAND_SHIFT",
    "SPAN_VALUES_KIND",
    "ValueLeaf",
    "VocabArtifact",
    "VocabTrainConfig",
    "collect_balanced_value_leaves",
    "extract_span_value_leaves",
    "is_text_fourcc",
    "land_mark",
    "land_unmark",
    "pack_ccv1",
    "retie_mingram_last",
    "train_joint_vocabularies",
    "unpack_ccv1",
)
