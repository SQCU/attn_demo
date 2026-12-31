"""End-to-end bytes->tokens fertility and 24-head Engram scaling evaluator across V in {768, 2048, 4096, 8192, 16384}.

Fits parametric `clodtok-{V}.ccv` dictionaries (method=3) on identical train-split multimodal wire spans across all 7
Homestuck corpus stores (plus Dancestor/UTF-8 typing-quirk probes), then measures on disjoint holdout draws:
  1. Per-datatype `raw_bytes -> CCA3 wire_bytes -> tokens` (values vs header/metadata/support tokens, `wire_B/tok`, `raw_B/tok`).
  2. 24-head (12S / 8E / 4M) Engram statistics across V in {768, 2048, 4096, 8192, 16384}:
     - Active/unused vocabulary IDs, cross-origin effective reuse `N_eff(t) = 2^{H(U|t)}`, batch starvation `Phi_<1`,
     - Pre-hash 64-bit address uniqueness, collision second moment `C_2`, top-M mass, U-step coverage,
     - Post-hash collision/retention `A_post / A_pre` and hash-merge loss `Delta L_hash` at both 65,536 and 262,144 buckets/head,
     - Held-out 5-arm conditional entropy (`Unigram`, `Serial S`, `Enclosure E`, `S+E`, `S+E+M`) in `bits/tok`, `bits/wire_B`, and `bits/raw_B`.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import resource
import struct
import sys
import time
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.artifact_publication import bytes_sha256, write_json_atomic
from src.data import clodtok
from src.data.cca.fused_views import encode_wires_batch_fused, engram_keys_view
from src.data.header import LiveCorpusLoader, ccctok, fast_closure_root_and_children

from tools.closure_atlas.cca_engram_credit_eval import (
    EvaluationSplit,
    HEAD_TAGS,
    _SIGN_BIT,
    compute_frequency_metrics,
    compute_reuse_and_starvation,
    evaluate_family_credit,
    evaluate_five_arm_entropy_and_gain,
    extract_engram_keys,
)
from tools.closure_atlas.cca_fit_homestuck_vocabs import DANCESTOR_PROBES

DEFAULT_CURRICULUM = REPO_ROOT / "configs/data/homestuck_multimodal_curriculum_768.toml"
DEFAULT_VOCAB_OUT_DIR = REPO_ROOT / "configs/data/vocabs/homestuck_multimodal"
DEFAULT_REPORT = REPO_ROOT / "reports/2026-12-30-vocab-scaling-bytes-to-tokens-engram.json"
VOCAB_SIZES_DEFAULT = (768, 2048, 4096, 8192, 16384)

DATATYPE_DESCRIPTIONS: dict[str, str] = {
    "hs_mspa_markup": "TEXT UTF-8 HTML & pesterlog markup (8,128 story pages)",
    "hs_scripts_dialogue": "TEXT Namco High + Openbound XMLs + SWF bytecode dialogue",
    "hs_page_ocr": "PAGE bimodal (PGIM 2D Haar 4x4 typeset canvas + TEXT)",
    "hs_cu01_rollouts": "CU01 computer-use (HID0 + KIN0 1D + STG0 (T=1,R=3) chirplet + AUD0 Opus + TEXT)",
    "hs_still_panels": "IMG1 static raster panels (2D YCoCg Haar CC01)",
    "hs_motion_panels_swfs": "MOT1/MUX1/SWF1 animated GIF (T=1,R=3) motion chirplets + MP4 + SWF",
    "hs_audio_opus": "AUD1 >95% Opus perceptual-reference (T=1,R=1) audio chirplets",
}


def _strip_value_spans(wire: bytes) -> bytes:
    """Excise ONLY `BIT_VALUES` leaf payloads from a CCA3 wire, leaving exact header + metadata + support + close bytes."""
    from src.data.ccctok import (
        BIT_ACCUM, BIT_EXTENT, BIT_LEAF, BIT_META, BIT_SPEC, BIT_SUPPORT, BIT_VALUES,
        CCA3_MAGIC, _WIDTH_FROM_CODE, decode_varint_buf,
    )

    mv = memoryview(wire)
    n = len(mv)
    if n < 6 or mv[:4] != CCA3_MAGIC:
        return wire
    out = bytearray(mv[:4])
    stack: list[list[int]] = [[0xFF, 0, 0, 0]]
    pos = 4
    unpack_from = struct.unpack_from
    while pos < n:
        inh_sp, inh_ext, inh_hext, inh_occ = stack[-1]
        b_mark = mv[pos]
        if b_mark == 0:
            out.append(0)
            pos += 1
            if len(stack) == 1:
                break
            stack.pop()
            continue
        if b_mark & 0x80:
            break
        hdr_lo = pos
        pos += 1
        ext, has_ext = inh_ext, bool(inh_hext)
        vspec, has_spec = (inh_sp if inh_sp != 0xFF else 0), (inh_sp != 0xFF)
        if b_mark & BIT_EXTENT:
            ext, pos = decode_varint_buf(mv, pos)
            if ext < 0:
                break
            has_ext = True
        if b_mark & BIT_SPEC:
            if pos >= n or (mv[pos] & 0xC0):
                break
            vspec = mv[pos]
            pos += 1
            has_spec = True
        if b_mark & BIT_META:
            mlen, pos = decode_varint_buf(mv, pos)
            if mlen < 0 or pos + mlen > n:
                break
            pos += mlen
        if b_mark & BIT_SUPPORT:
            if not has_ext or ext <= 0:
                break
            if ext == 1 and (b_mark & BIT_VALUES):
                occ = 1
            elif ext <= 64:
                nb = (ext + 7) >> 3
                if pos + nb > n:
                    break
                occ = int.from_bytes(mv[pos:pos + nb], "little").bit_count()
                pos += nb
            else:
                hp, cap, rw, p_cur = 1, 64, 1, pos
                while cap < ext:
                    cap <<= 6
                    hp += 1
                for lv in range(hp - 1, -1, -1):
                    end_p = p_cur + (rw << 3)
                    if end_p > n:
                        rw = -1
                        break
                    words = unpack_from(f"<{rw}Q", mv, p_cur)
                    if lv < hp - 1 and 0 in words:
                        rw = -1
                        break
                    p_cur = end_p
                    rw = sum(w.bit_count() for w in words)
                if rw < 0:
                    break
                pos = p_cur
                occ = rw
            if (b_mark & BIT_ACCUM) and occ > 0:
                stack[-1][3] += occ
        else:
            occ = inh_occ
        out.extend(mv[hdr_lo:pos])
        if b_mark & BIT_VALUES:
            if not has_spec:
                break
            bw = _WIDTH_FROM_CODE[vspec & 7]
            vb = (occ * bw + 7) >> 3
            if pos + vb > n:
                break
            pos += vb
        if not (b_mark & BIT_LEAF):
            next_occ = 0 if ((b_mark & BIT_SUPPORT) and occ == 0) else (occ if (b_mark & BIT_SUPPORT) else inh_occ)
            stack.append([vspec if has_spec else inh_sp, ext, int(has_ext), next_occ])
    return bytes(out)


def _draw_per_source_holdout(
    loader: LiveCorpusLoader,
    docs_per_source: int,
) -> dict[str, list[tuple[str, int, bytes, int]]]:
    """Draw deterministic holdout closures `(parent_id, src_id, wire, raw_bytes)` for every source."""
    out: dict[str, list[tuple[str, int, bytes, int]]] = {}
    for src_name in loader.source_names:
        items: list[tuple[str, int, bytes, int]] = []
        for k in range(docs_per_source):
            samp = loader.sample(k, split="holdout", is_chat=False, source=src_name)
            items.append((samp.parent_id, samp.src_id, samp.wire, max(len(samp.wire), int(samp.raw_bytes))))
        out[src_name] = items
    return out


def _build_split_from_wires(
    split_name: str,
    records: list[tuple[int, str, str, str, int, bytes, int]],
    vt: Any,
) -> EvaluationSplit:
    """Batch-encode `(ordinal, source, modality, parent_id, src_id, wire, raw_bytes)` on Metal/ANE into `EvaluationSplit`."""
    from array import array
    from src.data.cca.slab_db import tensor_u16_as_array
    from src.data.header import LiveDocument

    wires = [r[5] for r in records]
    ids_all, sc_all, ib, _ = encode_wires_batch_fused(wires, vt)
    docs = []
    hashes = []
    for (ord_i, src_nm, mod, pid, sid, w_b, raw_b), (st_t, ln_t, _) in zip(records, ib.tolist(), strict=True):
        n_tok = int(ln_t)
        docs.append(LiveDocument(
            ord_i, src_nm, mod, pid,
            tensor_u16_as_array(ids_all[st_t:st_t + n_tok]),
            tensor_u16_as_array(sc_all[st_t:st_t + n_tok]),
            array("B", b"\x01" * n_tok),
            sid, raw_b, 0, False,
        ))
        hashes.append(bytes_sha256(w_b))
    return EvaluationSplit(split_name, tuple(docs), tuple(hashes))


def _summarize_bucket_regime(
    val_keys: Any,
    train_base: torch.Tensor,
    vocab_size: int,
    scale_tok_per_raw_b: float,
    num_buckets: int,
    val_split: EvaluationSplit,
) -> dict[str, Any]:
    """Compute post-hash collision, SNR, signal retention, and hash-merge BPB loss for a given table size."""
    if num_buckets == 65536:
        b_mat = val_keys.head_buckets
    else:
        # Re-bucket 64-bit native cursor keys (unflipping _SIGN_BIT) into `num_buckets` power-of-two mask
        raw_k64 = val_keys.head_keys ^ _SIGN_BIT
        b_mat = raw_k64 & (int(num_buckets) - 1)

    rep_heads = (
        (0, "S2"), (4, "S3"), (8, "S4"),
        (12, "E2"), (14, "E3"), (16, "E4"), (18, "E3prev"),
        (20, "M3"), (21, "M4"), (22, "M4scope"), (23, "M5"),
    )
    by_family: dict[str, dict[str, Any]] = {}
    retentions: list[float] = []
    hash_losses_bpb: list[float] = []
    hash_losses_bpt: list[float] = []

    for h_idx, tag in rep_heads:
        addr = val_keys.head_keys[:, h_idx]
        buck = b_mat[:, h_idx]
        pre_f = compute_frequency_metrics(addr)
        post_f = compute_frequency_metrics(buck)
        cm = evaluate_family_credit(
            addr, buck, val_keys.targets, val_keys.doc_idx,
            vocab_size, scale_tok_per_raw_b, train_base, post_f.c2 - pre_f.c2,
        )
        if cm.signal_retention is not None:
            retentions.append(float(cm.signal_retention))
        hash_losses_bpb.append(float(cm.delta_l_hash_bits_per_raw_byte))
        hash_losses_bpt.append(float(cm.delta_l_hash_bits_per_tok))
        by_family[tag] = {
            "head": h_idx,
            "n_events": pre_f.n_events,
            "unique_64bit_keys": pre_f.n_unique,
            "occupied_buckets": post_f.n_unique,
            "bucket_load_frac": round(post_f.n_unique / float(num_buckets), 5),
            "key_to_bucket_collision_ratio": round(pre_f.n_unique / max(1.0, float(post_f.n_unique)), 4),
            "c2_pre": round(pre_f.c2, 6),
            "c2_post": round(post_f.c2, 6),
            "top_256_mass_pre": round(pre_f.m_mass["256"], 5),
            "top_1024_mass_pre": round(pre_f.m_mass["1024"], 5),
            "top_4096_mass_pre": round(pre_f.m_mass["4096"], 5),
            "u_cov_1000_pre": round(pre_f.u_cov["1000"], 5),
            "u_cov_10000_pre": round(pre_f.u_cov["10000"], 5),
            "snr_per_example_pre": round(cm.snr_per_example_pre, 6),
            "snr_per_example_post": round(cm.snr_per_example_post, 6),
            "signal_retention": round(cm.signal_retention, 5) if cm.signal_retention is not None else None,
            "h_y_given_k_bits": round(cm.h_y_given_k_bits, 5),
            "h_y_given_h_bits": round(cm.h_y_given_h_bits, 5),
            "delta_l_hash_bits_per_tok": round(cm.delta_l_hash_bits_per_tok, 6),
            "delta_l_hash_bpb_raw": round(cm.delta_l_hash_bits_per_raw_byte, 6),
        }

    return {
        "num_buckets_per_head": num_buckets,
        "min_signal_retention": round(min(retentions), 5) if retentions else None,
        "mean_signal_retention": round(sum(retentions) / len(retentions), 5) if retentions else None,
        "max_delta_l_hash_bits_per_tok": round(max(hash_losses_bpt), 6) if hash_losses_bpt else 0.0,
        "max_delta_l_hash_bpb_raw": round(max(hash_losses_bpb), 6) if hash_losses_bpb else 0.0,
        "families": by_family,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Fit & evaluate clodtok + 24-head Engram scaling across 768..16384")
    ap.add_argument("--curriculum", type=Path, default=DEFAULT_CURRICULUM)
    ap.add_argument("--vocab-dir", type=Path, default=DEFAULT_VOCAB_OUT_DIR)
    ap.add_argument("--sizes", type=str, default=",".join(map(str, VOCAB_SIZES_DEFAULT)))
    ap.add_argument("--fit-bytes-per-source", type=int, default=3_145_728)
    ap.add_argument("--fit-docs-per-source", type=int, default=512)
    ap.add_argument("--eval-docs-per-source", type=int, default=80)
    ap.add_argument("--engram-train-docs", type=int, default=1024)
    ap.add_argument("--engram-val-docs", type=int, default=320)
    ap.add_argument("--refit-all", action="store_true", help="Refit even if clodtok-{V}.ccv exists")
    ap.add_argument("--out", type=Path, default=DEFAULT_REPORT)
    args = ap.parse_args()

    t_start = time.perf_counter()
    sizes = tuple(int(x.strip()) for x in args.sizes.split(",") if x.strip())
    args.vocab_dir.mkdir(parents=True, exist_ok=True)

    loader = LiveCorpusLoader(curriculum=args.curriculum, vocab_dir=None, prefetch=8)
    src_weights = loader.weights[False]

    # 1. Gather train-split byte-budgeted wire spans once for fitting any missing/requested vocab sizes
    need_fit = [sz for sz in sizes if args.refit_all or not (args.vocab_dir / f"clodtok-{sz}.ccv").is_file()]
    fit_info: dict[str, Any] = {}
    if need_fit:
        print(f"[1] Sampling train-split wire spans across {len(loader.source_names)} sources for fitting {need_fit}...", flush=True)
        by_src_train = loader.sample_wire_spans_budgeted(
            split="train",
            max_bytes_per_source=args.fit_bytes_per_source,
            max_docs_per_source=args.fit_docs_per_source,
            max_single_wire=262_144,
        )
        groups = [by_src_train[s] for s in loader.source_names]
        weights = [float(src_weights.get(s, 1.0 / len(loader.source_names))) for s in loader.source_names]
        for s_nm, g_w in zip(loader.source_names, groups, strict=True):
            print(f"  train fit group {s_nm:<24} spans={len(g_w):>4} wire_bytes={sum(map(len, g_w)):>9,}", flush=True)
        for sz in need_fit:
            tf0 = time.perf_counter()
            min_pf = 3 if sz >= 8192 else (6 if sz >= 4096 else 10)
            ov = 2.4 if sz >= 16384 else (3.0 if sz >= 8192 else 4.0)
            vcfg = clodtok.VocabTrainConfig(
                vocab_size=sz, max_piece_len=16 if sz >= 4096 else 12,
                overshoot=ov, em_iters=4, floor=1e-30, min_pair_freq=min_pf,
            )
            art = clodtok.fit_joint(groups, weights=weights, config=vcfg, method=3, name=f"clodtok-{sz}")
            out_p = args.vocab_dir / f"clodtok-{sz}.ccv"
            out_p.write_bytes(art.ccv1_bytes)
            dt_f = round(time.perf_counter() - tf0, 3)
            fit_info[str(sz)] = {"fitted": True, "fit_sec": dt_f, "vocab_size": art.vocab_size, "max_piece_len": art.max_piece_len, "sha256": bytes_sha256(art.ccv1_bytes)}
            print(f"  fitted clodtok-{sz:<5}.ccv (actual_size={art.vocab_size}, max_len={art.max_piece_len}) in {dt_f:.2f}s", flush=True)

    # 2. Draw deterministic holdout per-datatype closures + Engram train/val populations ONCE (identical bytes across all V!)
    print("[2] Drawing disjoint holdout per-datatype closures and Engram train/val populations...", flush=True)
    per_dtype_holdout = _draw_per_source_holdout(loader, args.eval_docs_per_source)
    hdr_prefixes_by_dtype: dict[str, list[bytes]] = {
        s_nm: [_strip_value_spans(w) for _, _, w, _ in items]
        for s_nm, items in per_dtype_holdout.items()
    }
    probe_wires = [
        ccctok.encode_closure(ccctok.DeclaredClosure(b"TEXT", b"", (ccctok.ByteRoot(b"TEXT", b"", p.encode("utf-8")),)))[0]
        for p in DANCESTOR_PROBES
    ]
    probe_raw_utf8 = sum(len(p.encode("utf-8")) for p in DANCESTOR_PROBES)
    probe_wire_b = sum(len(w) for w in probe_wires)

    # Also include newly dumped full-3-engine CU01 samples from reports/ or live synthetic probe if available
    engram_train_raw = [
        (i, s.source, s.modality, s.parent_id, s.src_id, s.wire, max(len(s.wire), int(s.raw_bytes)))
        for i, s in enumerate(loader.iter_documents(split="train", is_chat=False, raw=True, stop=args.engram_train_docs))
    ]
    engram_val_raw = [
        (i, s.source, s.modality, s.parent_id, s.src_id, s.wire, max(len(s.wire), int(s.raw_bytes)))
        for i, s in enumerate(loader.iter_documents(split="holdout", is_chat=False, raw=True, stop=args.engram_val_docs))
    ]
    val_tot_wire_b = sum(len(r[5]) for r in engram_val_raw)
    val_tot_raw_b = sum(r[6] for r in engram_val_raw)

    # 3. Sweep all vocabulary sizes V in sizes
    results_by_vocab: dict[str, Any] = {}
    for sz in sizes:
        tv0 = time.perf_counter()
        ccv_path = args.vocab_dir / f"clodtok-{sz}.ccv"
        ccv_bytes = ccv_path.read_bytes()
        vt = clodtok.vocab(ccv_bytes)
        _, words, _ = clodtok.unpack_ccv1(ccv_bytes)
        comp_lens = [len(w) for w in words[256:]]
        mean_piece_len = round(sum(comp_lens) / max(1, len(comp_lens)), 3)

        # 3a. Per-datatype bytes -> wire_bytes -> tokens
        dtype_stats: dict[str, Any] = {}
        agg_raw_b = agg_wire_b = agg_toks = agg_hdr_toks = 0
        for s_nm in loader.source_names:
            items = per_dtype_holdout[s_nm]
            wires = [w for _, _, w, _ in items]
            raw_bs = [rb for _, _, _, rb in items]
            ids_t, _, ib, _ = encode_wires_batch_fused(wires, vt)
            h_wires = [hw for hw in hdr_prefixes_by_dtype[s_nm] if hw]
            h_ids_t, _, _, _ = encode_wires_batch_fused(h_wires, vt) if h_wires else (torch.empty(0, dtype=torch.uint16), None, None, 0.0)

            tot_raw = sum(raw_bs)
            tot_wire = sum(len(w) for w in wires)
            tot_tok = int(ids_t.numel())
            hdr_tok = min(tot_tok, int(h_ids_t.numel()))
            val_tok = max(0, tot_tok - hdr_tok)

            agg_raw_b += tot_raw
            agg_wire_b += tot_wire
            agg_toks += tot_tok
            agg_hdr_toks += hdr_tok

            dtype_stats[s_nm] = {
                "description": DATATYPE_DESCRIPTIONS.get(s_nm, s_nm),
                "docs": len(items),
                "raw_source_bytes": tot_raw,
                "cca3_wire_bytes": tot_wire,
                "tokens": tot_tok,
                "value_tokens": val_tok,
                "hdr_meta_support_tokens": hdr_tok,
                "hdr_token_share": round(hdr_tok / max(1, tot_tok), 4),
                "wire_bytes_per_token": round(tot_wire / max(1, tot_tok), 4),
                "raw_bytes_per_token": round(tot_raw / max(1, tot_tok), 4),
                "tokens_per_kib_wire": round(tot_tok / max(1e-9, tot_wire / 1024.0), 2),
                "tokens_per_kib_raw": round(tot_tok / max(1e-9, tot_raw / 1024.0), 3),
            }

        p_ids_t, _, _, _ = encode_wires_batch_fused(probe_wires, vt)
        probe_toks = int(p_ids_t.numel())
        dtype_stats["dancestor_utf8_quirk_probes"] = {
            "description": "12 Dancestor typing-quirk + 3-byte Japanese + kaomoji TEXT probes",
            "docs": len(probe_wires),
            "raw_source_bytes": probe_raw_utf8,
            "cca3_wire_bytes": probe_wire_b,
            "tokens": probe_toks,
            "wire_bytes_per_token": round(probe_wire_b / max(1, probe_toks), 4),
            "raw_bytes_per_token": round(probe_raw_utf8 / max(1, probe_toks), 4),
            "tokens_per_kib_wire": round(probe_toks / (probe_wire_b / 1024.0), 2),
        }

        # 3b. 24-Head Engram Embedding Statistics (train + disjoint holdout val)
        train_split = _build_split_from_wires("pretrain_train", engram_train_raw, vt)
        val_split = _build_split_from_wires("pretrain_val", engram_val_raw, vt)

        # Extract ALL 24 heads on both train and val so 5-arm entropy + 24-head bucket stats are exact
        val_keys = extract_engram_keys(val_split, num_buckets=65536)
        train_keys = extract_engram_keys(train_split, num_buckets=65536)

        reuse = compute_reuse_and_starvation(train_split, vt.size, batch_tokens=131072)
        train_base = torch.bincount(train_keys.targets, minlength=vt.size).to(torch.float64) + 0.5
        train_base /= train_base.sum()
        scale_raw = val_keys.targets.numel() / max(1.0, float(val_tot_raw_b))
        scale_wire = val_keys.targets.numel() / max(1.0, float(val_tot_wire_b))

        regime_64k = _summarize_bucket_regime(val_keys, train_base, vt.size, scale_raw, 65536, val_split)
        regime_256k = _summarize_bucket_regime(val_keys, train_base, vt.size, scale_raw, 262144, val_split)

        five_arm = evaluate_five_arm_entropy_and_gain(train_keys, val_keys, val_split, vt.size, n_bootstrap=32)
        arms_summary = {}
        for arm_k, arm_v in five_arm["arms"].items():
            bpt = float(arm_v["bits_per_token"])
            arms_summary[arm_k] = {
                "bits_per_token": round(bpt, 5),
                "bits_per_wire_byte": round(bpt * scale_wire, 5),
                "bits_per_raw_byte": round(float(arm_v["bits_per_raw_byte"]), 6),
                "perplexity_equiv": round(2.0 ** min(30.0, bpt), 2),
            }
        s_bpt = arms_summary["serial_S"]["bits_per_token"]
        se_bpt = arms_summary["interp_S_plus_E"]["bits_per_token"]
        sem_bpt = arms_summary["joint_S_plus_E_plus_M"]["bits_per_token"]

        dt_v = round(time.perf_counter() - tv0, 2)
        results_by_vocab[str(sz)] = {
            "vocab_size": vt.size,
            "ccv_file": ccv_path.name,
            "sha256": bytes_sha256(ccv_bytes),
            "max_piece_len": vt.max_len,
            "mean_compound_piece_bytes": mean_piece_len,
            "log2_vocab_bits": round(math.log2(vt.size), 4),
            "eval_elapsed_s": dt_v,
            "aggregate_holdout_fertility": {
                "total_raw_bytes": agg_raw_b,
                "total_wire_bytes": agg_wire_b,
                "total_tokens": agg_toks,
                "hdr_meta_support_tokens": agg_hdr_toks,
                "value_tokens": agg_toks - agg_hdr_toks,
                "wire_bytes_per_token": round(agg_wire_b / max(1, agg_toks), 4),
                "raw_bytes_per_token": round(agg_raw_b / max(1, agg_toks), 4),
            },
            "per_datatype": dtype_stats,
            "engram_embedding_stats": {
                "train_tokens": int(train_keys.targets.numel()),
                "val_tokens": int(val_keys.targets.numel()),
                "zero_trigram_share_val": round(val_keys.zero_trigram_share, 6),
                "vocab_utilization_and_reuse": reuse,
                "table_65536_buckets_per_head": regime_64k,
                "table_262144_buckets_per_head": regime_256k,
                "five_arm_entropy": {
                    "arms": arms_summary,
                    "se_strictly_beats_s_and_e": five_arm["se_strictly_beats_s_and_e"],
                    "delta_e_over_s_bits_per_tok": round(s_bpt - se_bpt, 5),
                    "delta_m_over_se_bits_per_tok": round(se_bpt - sem_bpt, 5),
                    "paired_gain_ci95_bpb": five_arm["paired_gain_ci95_bpb"],
                },
            },
        }
        s3_64 = regime_64k["families"]["S3"]
        e3_64 = regime_64k["families"]["E3"]
        m3_64 = regime_64k["families"]["M3"]
        print(
            f"[V={vt.size:>5}] wire_B/tok={agg_wire_b / max(1, agg_toks):.3f} raw_B/tok={agg_raw_b / max(1, agg_toks):.2f} | "
            f"active={reuse['active_vocab_ids']}/{vt.size} N_eff_med={reuse['n_eff_median']:.1f} | "
            f"64k ret(min={regime_64k['min_signal_retention']}, S3={s3_64['signal_retention']}, E3={e3_64['signal_retention']}, M3={m3_64['signal_retention']}) | "
            f"256k ret(min={regime_256k['min_signal_retention']}) | "
            f"bits/wire_B: uni={arms_summary['unigram']['bits_per_wire_byte']:.3f} -> S={arms_summary['serial_S']['bits_per_wire_byte']:.3f} "
            f"-> S+E={arms_summary['interp_S_plus_E']['bits_per_wire_byte']:.3f} -> S+E+M={arms_summary['joint_S_plus_E_plus_M']['bits_per_wire_byte']:.3f} ({dt_v:.2f}s)",
            flush=True,
        )

    loader.close()
    rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 2)
    report = {
        "curriculum": str(args.curriculum.relative_to(REPO_ROOT)),
        "vocab_sizes": list(sizes),
        "eval_docs_per_source": args.eval_docs_per_source,
        "engram_train_docs": args.engram_train_docs,
        "engram_val_docs": args.engram_val_docs,
        "newly_fitted": fit_info,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "peak_rss_mb": rss_mb,
        "by_vocab_size": results_by_vocab,
    }
    write_json_atomic(args.out, report, indent=2)
    print(f"[DONE] Wrote scaling report -> {args.out} in {report['elapsed_s']}s (RSS={rss_mb} MB)", flush=True)


if __name__ == "__main__":
    main()
