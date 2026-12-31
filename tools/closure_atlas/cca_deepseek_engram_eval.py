"""Live uncut Homestuck bigram & trigram evaluation against the 5-mechanism DeepSeek Engram architecture.

Synthesizes uncut CCA3 multimodal closures (HTML/pesterlog markup, Openbound/NamcoHigh/SWF dialogue,
Dancestor/Damara UTF-8, bimodal PAGE typeset Haar+TEXT, IMG1 still panels, MOT1 animated GIF chirplets,
and AUD1 >95% Opus audio chirplets) directly in memory from `/Users/mdot/Downloads/Asset_Pack` with
ZERO disk dataset materialization.

Evaluates across V in {768, 2048, 4096, 8192, 16384} and both `mingram` (method=2) & `clodtok` (method=3):
  1. Mechanism 1 — Surjective `CompressedTokenizer` (NFKC+NFD+StripAccents+Lowercase+WS-collapse) on
     `mingram` vs `clodtok`: effective V', active/singleton/OOV bigram & trigram rates (`S2, S3, E2, E3`).
  2. Mechanism 2 — Multi-head distinct-prime multiplicative-XOR hashing (`K=8` coprime prime heads,
     iso-parameter & iso-row) vs monolithic power-of-2 single-head (`K=1` PR #360 layout): full-vector
     collision rate, pairwise head overlap, virgin/singleton bucket load, cross-origin retention & `Delta L_hash`.
  3. Mechanisms 3, 4 & 5 — End-to-end Metal GPU differentiable probe comparing:
     (a) `PR #360` monolithic unprojected + sign-pool + blind gate(x0) + `beta1=0, 70x LR, global-event bias`,
     (b) `DeepSeek Layer-0` (`K=8` primes + `W_K, W_V` + signed-sqrt RMSNorm gate on unigram `x0` + `ShortConv` + `5x Adam WD=0`),
     (c) `DeepSeek Contextual (Layer>=1)` (contextual attention query + `K=8` primes + `W_K, W_V` + signed-sqrt gate + `ShortConv` + `5x Adam WD=0`),
     (d) `DeepSeek Contextual + Scion LMO` (replacing Adam on Engram rows with active-row `l1 -> RMS` normalization),
     (e) `DeepSeek Contextual + Enclosure (S2+S3+E2+E3)` (adding `CCA3` scope-stack bigrams & trigrams),
     reporting held-out validation BPB and gate selectivity stratified by holdout trigram training frequency
     (`0` train hits OOV, `1` train hit singleton, `2..10` rare tail, `>10` frequent head).
"""
from __future__ import annotations

import argparse
import io
import math
import os
from pathlib import Path
import re
import resource
import sys
import time
from typing import Any, NamedTuple
import unicodedata

from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.artifact_publication import bytes_sha256, write_json_atomic
from src.data.cca.corpus_stores import load_uhc_story_index, load_uhc_views_and_assets
from src.data.cca.fused_views import encode_closures_fused, encode_wires_batch_fused, tokenize_gif_field_fused
from src.data.cca.source_codecs import opus_reference_transcode_pcm, pcm_to_chirplet_roots
from src.data.header import (
    ByteRoot,
    DEEP_MILD_OCR_PAGE_CONFIG,
    DeclaredClosure,
    FieldRoot,
    beam_page_spatial_band,
    ccctok,
    clodtok,
    encode_closure,
    homestuck_page_closure,
    mix_uint64_scalar,
)
from src.literal_json import literal_json_loads
from tools.closure_atlas.cca_engram_credit_eval import cross_draw_credit
from tools.closure_atlas.cca_fit_homestuck_vocabs import DANCESTOR_PROBES

DEFAULT_PACK_ROOT = Path("/Users/mdot/Downloads/Asset_Pack")
DEFAULT_VOCAB_DIR = REPO_ROOT / "configs/data/vocabs/homestuck_multimodal"
DEFAULT_REPORT = REPO_ROOT / "reports/2026-12-30-deepseek-engram-bigram-trigram-eval.json"
VOCAB_SIZES_DEFAULT = (768, 2048, 4096, 8192, 16384)
_WS_RE = re.compile(r"[ \t\r\n]+")


class LiveClosureDoc(NamedTuple):
    origin_id: str
    modality: str
    wire: bytes
    raw_bytes: int


# ---------------------------------------------------------------------------
# Pure-Python Prime Finder & DeepSeek Surjective Tokenizer Compressor
# ---------------------------------------------------------------------------

def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n in (2, 3):
        return True
    if (n & 1) == 0 or (n % 3) == 0:
        return False
    d = 5
    while d * d <= n:
        if (n % d) == 0 or (n % (d + 2)) == 0:
            return False
        d += 6
    return True


def find_distinct_primes(start: int, count: int, seen: set[int]) -> tuple[int, ...]:
    out: list[int] = []
    cur = max(2, int(start) - 1)
    while len(out) < count:
        cur += 1
        if cur not in seen and _is_prime(cur):
            seen.add(cur)
            out.append(cur)
    return tuple(out)


def _deepseek_normalize_text(text: str) -> str:
    s = unicodedata.normalize("NFKC", text)
    s = unicodedata.normalize("NFD", s)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    s = s.lower()
    s = _WS_RE.sub(" ", s)
    if s == " ":
        return " "
    s = s.strip()
    return s if s else text


def build_surjective_projection(ccv_bytes: bytes) -> tuple[torch.Tensor, int, dict[str, Any]]:
    """Build DeepSeek's surjective `P: V -> V'` lookup table over a CCV1 dictionary (`mingram` or `clodtok`)."""
    method, words, _ = clodtok.unpack_ccv1(ccv_bytes)
    v_size = len(words)
    key2new: dict[tuple[str, str | bytes], int] = {}
    lookup = torch.empty(v_size, dtype=torch.int64)
    text_decoded = 0
    collapsed_examples: list[tuple[int, int, str]] = []

    for tid, raw_w in enumerate(words):
        # Strip Land case/word control markers (0xF5..0xF9) when inspecting lexical surface equivalence
        if method in (3, 4):
            clean_b = bytes(b for b in raw_w if not (0xF5 <= b <= 0xF9))
        else:
            clean_b = raw_w
        key: tuple[str, str | bytes]
        if not clean_b:
            # Pure Land case/boundary control atom (0xF5..0xF8): collapse case-variant markers (0xF7, 0xF8) to word-mark
            if raw_w in (b"\xf7", b"\xf8"):
                key = ("ctrl", b"case_mark")
            elif raw_w in (b"\xf5", b"\xf6"):
                key = ("ctrl", b"word_boundary")
            else:
                key = ("raw", raw_w)
        else:
            try:
                txt = clean_b.decode("utf-8")
                if any(ord(c) < 32 and c not in "\t\r\n" for c in txt):
                    key = ("raw", raw_w)
                else:
                    norm = _deepseek_normalize_text(txt)
                    key = ("txt", norm)
                    text_decoded += 1
            except UnicodeDecodeError:
                key = ("raw", raw_w)
        nid = key2new.get(key)
        if nid is None:
            nid = len(key2new)
            key2new[key] = nid
        elif len(collapsed_examples) < 8 and key[0] == "txt":
            collapsed_examples.append((tid, nid, str(key[1])))
        lookup[tid] = nid

    v_prime = len(key2new)
    return lookup, v_prime, {
        "vocab_size": v_size,
        "compressed_vocab_size": v_prime,
        "reduction_frac": round((v_size - v_prime) / max(1.0, float(v_size)), 5),
        "utf8_lexical_pieces": text_decoded,
        "sample_merges": collapsed_examples[:5],
    }


# ---------------------------------------------------------------------------
# Live In-Memory Homestuck Multimodal Closure Synthesis (Zero Disk Artifacts)
# ---------------------------------------------------------------------------

def _origin_is_val(origin_id: str, mod: int = 5) -> bool:
    h = int.from_bytes(bytes.fromhex(bytes_sha256(origin_id.encode("utf-8"))[:16]), "little")
    return (mix_uint64_scalar(h) % mod) == 0


def synthesize_live_homestuck_population(
    pack_root: Path,
    *,
    markup_pages: int = 2400,
    page_ocr_count: int = 96,
    still_count: int = 96,
    gif_count: int = 24,
    audio_count: int = 24,
) -> tuple[list[LiveClosureDoc], list[LiveClosureDoc], dict[str, Any]]:
    """Synthesize uncut CCA3 closures across all Homestuck modalities directly in RAM."""
    t0 = time.perf_counter()
    pack_root, mspa_path, idx_m, pages = load_uhc_story_index(pack_root)
    views, sorted_assets = load_uhc_views_and_assets(pack_root)

    all_docs: list[LiveClosureDoc] = []
    counts_by_mod: dict[str, int] = {}
    wire_by_mod: dict[str, int] = {}

    def _add(origin_id: str, mod: str, wire: bytes, raw_b: int) -> None:
        if len(wire) < 8:
            return
        all_docs.append(LiveClosureDoc(origin_id, mod, wire, max(len(wire), int(raw_b))))
        counts_by_mod[mod] = counts_by_mod.get(mod, 0) + 1
        wire_by_mod[mod] = wire_by_mod.get(mod, 0) + len(wire)

    # 1. Story HTML + pesterlog markup evenly strided across all 8,128 pages (Acts 1..7 + Dancestors)
    step_p = max(1, len(pages) // max(1, markup_pages))
    sel_pages = pages[::step_p][:markup_pages]
    fd = os.open(mspa_path, os.O_RDONLY)
    try:
        for pid in sel_pages:
            lo, hi = idx_m[pid]
            rec = literal_json_loads(b"{" + os.pread(fd, hi - lo, lo) + b"}")[pid]
            parts = [rec.get(k, "") for k in ("title", "content") if isinstance(rec.get(k), str) and rec.get(k)]
            if parts:
                raw_u8 = "\n".join(parts).encode("utf-8")
                w, _ = encode_closure(DeclaredClosure(b"TEXT", b"", (ByteRoot(b"TEXT", b"", raw_u8),)))
                _add(f"mspa_{pid}", "mspa_markup", w, len(raw_u8))

        # 2. Bimodal typeset PAGE closures (PGIM_4x4 2D Haar + TEXT)
        ocr_step = max(1, len(pages) // max(1, page_ocr_count))
        ocr_pids = pages[::ocr_step][:page_ocr_count]
        cfg = DEEP_MILD_OCR_PAGE_CONFIG
        for b0 in range(0, len(ocr_pids), 24):
            b_pids = ocr_pids[b0:b0 + 24]
            b_cls: list[DeclaredClosure] = []
            b_info: list[tuple[str, int]] = []
            for pid in b_pids:
                lo, hi = idx_m[pid]
                story_one = literal_json_loads(b"{" + os.pread(fd, hi - lo, lo) + b"}")
                order = "visual_first" if (sum(pid.encode("utf-8")) & 1) == 0 else "markup_first"
                cl, rend = homestuck_page_closure(pid, story_one, pack_root=pack_root, cfg=cfg, order=order)
                b_cls.append(cl)
                b_info.append((pid, len(rend.raw_markup) + int(rend.rgb_u8.numel())))
            for (w, _), (pid, r_sz) in zip(encode_closures_fused(b_cls), b_info, strict=True):
                if cfg.drop_finest_levels > 0 or cfg.max_band < 2:
                    w, _ = beam_page_spatial_band(w, drop_finest_levels=cfg.drop_finest_levels, max_band=cfg.max_band)
                _add(f"mspa_{pid}", "page_ocr", w, r_sz)
    finally:
        os.close(fd)

    # 3. Game XMLs (Openbound + Namco High) + SWF extracted AVM/DefineText dialogue + Damara + Dancestor probes
    for gi, g_raw in enumerate(views["game"][:160]):
        w, _ = encode_closure(DeclaredClosure(b"TEXT", b"", (ByteRoot(b"TEXT", b"", g_raw),)))
        _add(f"game_xml_{gi:04d}", "scripts_dialogue", w, len(g_raw))
    for si, s_raw in enumerate(views["swf_text"][:160]):
        w, _ = encode_closure(DeclaredClosure(b"TEXT", b"", (ByteRoot(b"SWFT", b"", s_raw),)))
        _add(f"swf_dlg_{si:04d}", "scripts_dialogue", w, len(s_raw))
    if views["damara"]:
        dam_u8 = "\n".join(x.decode("utf-8", errors="replace") for x in views["damara"]).encode("utf-8")
        w, _ = encode_closure(DeclaredClosure(b"TEXT", b"", (ByteRoot(b"TEXT", b"", dam_u8),)))
        _add("damara_jp", "scripts_dialogue", w, len(dam_u8))
    for pi, p_str in enumerate(DANCESTOR_PROBES):
        pu8 = p_str.encode("utf-8")
        w, _ = encode_closure(DeclaredClosure(b"TEXT", b"", (ByteRoot(b"TEXT", b"", pu8),)))
        _add(f"quirk_probe_{pi:02d}", "scripts_dialogue", w, len(pu8))

    # 4. Uncut Still Panels (IMG1 2D YCoCg Haar), Animated GIFs (MOT1 (T=1,R=3) chirplet), and Audio (AUD1 Opus chirplet)
    png_assets = [r for r in sorted_assets if r.lower().endswith((".png", ".jpg", ".jpeg"))]
    gif_assets = [r for r in sorted_assets if r.lower().endswith(".gif")]
    aud_assets = [r for r in sorted_assets if r.lower().endswith((".mp3", ".ogg", ".wav"))]

    still_cls: list[DeclaredClosure] = []
    still_meta: list[tuple[str, int]] = []
    for rel in png_assets[::max(1, len(png_assets) // max(1, still_count * 2))]:
        if len(still_cls) >= still_count:
            break
        fp = pack_root / rel
        if not fp.is_file():
            continue
        try:
            im = Image.open(io.BytesIO(fp.read_bytes())).convert("RGB")
        except Exception:
            continue
        w_i, h_i = im.size
        if w_i < 16 or h_i < 16:
            continue
        sc = min(1.0, 512.0 / float(max(w_i, h_i)))
        nw, nh = max(16, int(round(w_i * sc)) & ~1), max(16, int(round(h_i * sc)) & ~1)
        if (nw, nh) != (w_i, h_i):
            im = im.resize((nw, nh), Image.Resampling.BILINEAR)
        t_rgb = torch.frombuffer(bytearray(im.tobytes()), dtype=torch.uint8).view(1, nh, nw, 3).clone()
        still_cls.append(DeclaredClosure(b"IMG1", b"", (FieldRoot(b"IMG0", t_rgb, b"", 2, (1, 1), 1, 2, 0, True, False, 0, False),), -1.0))
        still_meta.append((f"panel_{Path(rel).stem}", int(t_rgb.numel())))
    for (w, _), (oid, r_sz) in zip(encode_closures_fused(still_cls), still_meta, strict=True):
        _add(oid, "still_panels", w, r_sz)

    gifs_added = 0
    for rel in gif_assets[::max(1, len(gif_assets) // max(1, gif_count * 3))]:
        if gifs_added >= gif_count:
            break
        fp = pack_root / rel
        if not fp.is_file() or fp.stat().st_size > 4_000_000:
            continue
        raw_gif = fp.read_bytes()
        try:
            im = Image.open(io.BytesIO(raw_gif))
            n_fr = getattr(im, "n_frames", 1)
            if n_fr < 2 or im.size[0] < 16 or im.size[1] < 16 or (im.size[0] * im.size[1] * n_fr) > 4_000_000:
                continue
            w = tokenize_gif_field_fused(raw_gif, arrival_window=16, chirplet=True, chirp_rate_idx=1, quant_shift=1, deadzone=2)
        except Exception:
            continue
        if isinstance(w, bytes) and len(w) > 32:
            _add(f"gif_{Path(rel).stem}", "motion_chirplets", w, im.size[0] * im.size[1] * 3 * n_fr)
            gifs_added += 1

    aud_added = 0
    aud_cls: list[DeclaredClosure] = []
    aud_meta: list[tuple[str, int]] = []
    for rel in aud_assets[::max(1, len(aud_assets) // max(1, audio_count * 2))]:
        if aud_added >= audio_count:
            break
        fp = pack_root / rel
        if not fp.is_file():
            continue
        try:
            pcm, sr = opus_reference_transcode_pcm(fp.read_bytes(), target_sr=16000, opus_kbps=16, max_seconds=24.0)
        except Exception:
            continue
        if pcm.numel() < 4096:
            continue
        roots = pcm_to_chirplet_roots(pcm, sample_rate=sr, quant_shift=1, deadzone=1)
        if roots:
            aud_cls.append(DeclaredClosure(b"AUD1", b"", roots, -1.0))
            aud_meta.append((f"aud_{Path(rel).stem}", int(pcm.numel() * 2)))
            aud_added += 1
    for (w, _), (oid, r_sz) in zip(encode_closures_fused(aud_cls), aud_meta, strict=True):
        _add(oid, "audio_opus_chirplets", w, r_sz)

    train_docs = [d for d in all_docs if not _origin_is_val(d.origin_id, 5)]
    val_docs = [d for d in all_docs if _origin_is_val(d.origin_id, 5)]
    summary = {
        "synthesis_wall_s": round(time.perf_counter() - t0, 3),
        "disk_bytes_materialized": 0,
        "total_closures": len(all_docs),
        "train_closures": len(train_docs),
        "val_closures": len(val_docs),
        "counts_by_modality": counts_by_mod,
        "wire_bytes_by_modality": wire_by_mod,
        "total_wire_bytes": sum(len(d.wire) for d in all_docs),
        "total_raw_bytes": sum(d.raw_bytes for d in all_docs),
    }
    return train_docs, val_docs, summary


# ---------------------------------------------------------------------------
# Bigram & Trigram Address Construction (Serial + Enclosure, Raw vs Surjective P)
# ---------------------------------------------------------------------------

class TokenizedCorpusStream(NamedTuple):
    ids: torch.Tensor          # [N] int64 in [0, V)
    comp_ids: torch.Tensor     # [N] int64 in [0, V') after DeepSeek P: V -> V'
    scopes: torch.Tensor       # [N] int64 scope_u16
    doc_idx: torch.Tensor      # [N] int64 origin index
    doc_starts: torch.Tensor   # [N] bool True at first token of each closure
    wire_bytes: int
    raw_bytes: int


def tokenize_docs_stream(
    docs: list[LiveClosureDoc],
    vt: Any,
    proj_lookup: torch.Tensor,
) -> TokenizedCorpusStream:
    wires = [d.wire for d in docs]
    ids_u16, sc_u16, ib, _ = encode_wires_batch_fused(wires, vt)
    ids = ids_u16.view(torch.int16).to(torch.int64) & 0xFFFF
    sc = sc_u16.view(torch.int16).to(torch.int64) & 0xFFFF
    n_tot = int(ids.numel())
    origins: dict[str, int] = {}
    doc_idx = torch.zeros(n_tot, dtype=torch.int64)
    doc_starts = torch.zeros(n_tot, dtype=torch.bool)
    for d, (st, ln, _) in zip(docs, ib.tolist(), strict=True):
        if ln <= 0:
            continue
        uid = origins.setdefault(d.origin_id, len(origins))
        doc_idx[st:st + ln] = uid
        doc_starts[st] = True
    return TokenizedCorpusStream(
        ids=ids,
        comp_ids=proj_lookup[ids],
        scopes=sc,
        doc_idx=doc_idx,
        doc_starts=doc_starts,
        wire_bytes=sum(len(d.wire) for d in docs),
        raw_bytes=sum(d.raw_bytes for d in docs),
    )


def build_exact_bigram_trigram_keys(
    x: torch.Tensor,
    scopes: torch.Tensor,
    doc_idx: torch.Tensor,
    doc_starts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build exact 64-bit collision-free context keys at prediction sites `t -> target x[t+1]` within same closure.

    Returns `(valid_mask, targets, doc_at_t, s2_key, s3_key, e2_key, e3_key)` over valid prediction positions.
    """
    n = int(x.numel())
    same_next = torch.zeros(n, dtype=torch.bool, device=x.device)
    if n > 1:
        same_next[:-1] = ~doc_starts[1:]
    same_prev1 = ~doc_starts
    same_prev2 = torch.zeros(n, dtype=torch.bool, device=x.device)
    if n > 2:
        same_prev2[2:] = (~doc_starts[2:]) & (~doc_starts[1:-1])

    pad_s = int(x.max().item()) + 3
    x_m1 = torch.full_like(x, pad_s)
    x_m2 = torch.full_like(x, pad_s + 1)
    if n > 1:
        x_m1[1:] = torch.where(same_prev1[1:], x[:-1], pad_s)
    if n > 2:
        x_m2[2:] = torch.where(same_prev2[2:], x[:-2], pad_s + 1)

    # Exact 64-bit tuple packing (each ID <= 65539 fits in 18 bits: 3 * 18 = 54 bits < 63)
    s2_all = (x_m1 << 18) | x
    s3_all = (x_m2 << 36) | (x_m1 << 18) | x

    # Enclosure same-scope predecessors within the SAME document `(doc_idx, scopes)`
    ds_key = (doc_idx << 16) | scopes
    ord_s = torch.argsort(ds_key, stable=True)
    ds_sorted = ds_key[ord_s]
    x_sorted = x[ord_s]
    e1_s = torch.full_like(x_sorted, pad_s + 2)
    e2_s = torch.full_like(x_sorted, pad_s + 3)
    if n > 1:
        m1 = ds_sorted[1:] == ds_sorted[:-1]
        e1_s[1:] = torch.where(m1, x_sorted[:-1], pad_s + 2)
    if n > 2:
        m2 = ds_sorted[2:] == ds_sorted[:-2]
        e2_s[2:] = torch.where(m2, x_sorted[:-2], pad_s + 3)
    e1 = torch.empty_like(x)
    e2 = torch.empty_like(x)
    e1[ord_s] = e1_s
    e2[ord_s] = e2_s
    e2_all = (scopes << 18) | e1
    e3_all = (scopes << 36) | (e2 << 18) | e1

    idx = same_next.nonzero(as_tuple=True)[0]
    targets = x[idx + 1]
    return idx, targets, doc_idx[idx], s2_all[idx], s3_all[idx], e2_all[idx], e3_all[idx]


def summarize_ngram_rarity(train_k: torch.Tensor, val_k: torch.Tensor) -> dict[str, Any]:
    """Exact train key cardinality, singleton/rare share, Top-4096 concentration, and holdout OOV / 1-hit exposure."""
    uniq_tr, cnt_tr = torch.unique(train_k, sorted=True, return_counts=True)
    n_u = int(uniq_tr.numel())
    n_tr = max(1, int(train_k.numel()))
    n_va = max(1, int(val_k.numel()))
    sorted_cnt = torch.sort(cnt_tr, descending=True).values.to(torch.float64)
    top_4096 = float(sorted_cnt[:min(4096, n_u)].sum().item()) / float(n_tr) if n_u else 0.0

    pos = torch.searchsorted(uniq_tr, val_k)
    in_b = pos < n_u
    safe = pos.clamp_max(max(0, n_u - 1))
    matched = in_b & (uniq_tr[safe] == val_k) if n_u else torch.zeros_like(val_k, dtype=torch.bool)
    val_train_hits = torch.where(matched, cnt_tr[safe], torch.zeros_like(val_k))

    return {
        "train_events": int(train_k.numel()),
        "train_unique_keys": n_u,
        "train_singleton_key_frac": round(float((cnt_tr == 1).to(torch.float64).mean().item()), 5) if n_u else 0.0,
        "train_le3_key_frac": round(float((cnt_tr <= 3).to(torch.float64).mean().item()), 5) if n_u else 0.0,
        "train_top4096_event_mass": round(top_4096, 5),
        "val_oov_0hit_event_frac": round(float((val_train_hits == 0).to(torch.float64).mean().item()), 5),
        "val_singleton_1hit_event_frac": round(float((val_train_hits == 1).to(torch.float64).mean().item()), 5),
        "val_rare_2to10_event_frac": round(float(((val_train_hits >= 2) & (val_train_hits <= 10)).to(torch.float64).mean().item()), 5),
        "val_head_gt10_event_frac": round(float((val_train_hits > 10).to(torch.float64).mean().item()), 5),
    }


# ---------------------------------------------------------------------------
# Mechanism 2: DeepSeek K=8 Distinct-Prime Multi-Head vs Monolithic K=1 Hashing
# ---------------------------------------------------------------------------

def deepseek_prime_multihead_hashes(
    t0: torch.Tensor,
    t1: torch.Tensor,
    t2: torch.Tensor | None,
    primes: tuple[int, ...],
    multipliers: tuple[int, int, int],
) -> torch.Tensor:
    """Exact DeepSeek `NgramHashMapping._get_ngram_hashes` multiplicative-XOR modulo distinct primes `[N, K]`."""
    mix = t0 * multipliers[0]
    mix = torch.bitwise_xor(mix, t1 * multipliers[1])
    if t2 is not None:
        mix = torch.bitwise_xor(mix, t2 * multipliers[2])
    # Mask non-negative 63-bit integer before prime modulo
    mix_pos = mix & 0x7FFFFFFFFFFFFFFF
    cols = [mix_pos % int(p) for p in primes]
    return torch.stack(cols, dim=-1)


def evaluate_hash_collision_geometry(
    exact_keys: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
    t2: torch.Tensor | None,
    targets: torch.Tensor,
    doc_idx: torch.Tensor,
    vocab_size: int,
    tok_per_wire_b: float,
    *,
    mono_rows: int = 65536,
    k_heads: int = 8,
) -> dict[str, Any]:
    """Compare K=1 monolithic power-of-2 hashing vs DeepSeek K=8 coprime prime hashing (iso-row & iso-param)."""
    seen_primes: set[int] = set()
    # Iso-row-sum: sum_{k=1}^8 M_k ~= 65,536 (each head ~8,192 rows at full width, OR 8x narrower)
    primes_isorow = find_distinct_primes(mono_rows // k_heads, k_heads, seen_primes)
    # Iso-parameter at D_head = D / 8: each of the 8 heads has ~65,536 prime rows of width D/8 (exact same total floats as 1 x [65536, D]!)
    primes_isoparam = find_distinct_primes(mono_rows, k_heads, seen_primes)
    muls = (1315423911, 2654435761, 3266489917)

    # Deduplicate to distinct corpus n-grams to measure exact key-to-tuple collision rates
    uniq_k, first_idx, key_counts = torch.unique(exact_keys, sorted=True, return_inverse=False, return_counts=True)
    # Map each unique key to one representative position via sort
    ord_k = torch.argsort(exact_keys, stable=True)
    ks = exact_keys[ord_k]
    change = torch.ones(ks.numel(), dtype=torch.bool)
    if ks.numel() > 1:
        change[1:] = ks[1:] != ks[:-1]
    rep_pos = ord_k[change]
    n_distinct = int(rep_pos.numel())

    # 1. Monolithic K=1 power-of-2 hash (PR #360 style)
    mix_all = ((t0 * 36313) ^ (t1 * 27191) ^ ((t2 * 45259) if t2 is not None else 0)) & 0x7FFFFFFFFFFFFFFF
    mono_b_all = mix_all & (mono_rows - 1)
    mono_rep = mono_b_all[rep_pos]
    _, mono_occ_cnt = torch.unique(mono_rep, return_counts=True)
    # Number of distinct n-grams that share their monolithic bucket with at least 1 other distinct n-gram
    mono_colliding_keys = int(mono_occ_cnt[mono_occ_cnt > 1].sum().item())
    _, mono_event_cnt = torch.unique(mono_b_all, return_counts=True)

    # 2. DeepSeek K=8 primes (iso-row-sum ~8192 x 8) and (iso-param ~65536 x 8 at D/8)
    def _eval_multihead(primes: tuple[int, ...], label: str) -> dict[str, Any]:
        h_all = deepseek_prime_multihead_hashes(t0, t1, t2, primes, muls)  # [N, K]
        h_rep = h_all[rep_pos]  # [N_distinct, K]
        # Full-vector collision: two distinct n-grams get the EXACT same K-tuple across all 8 prime heads
        # Hash each K-tuple via splitmix64 fold to check exact tuple uniqueness
        tup_sig = h_rep[:, 0].clone()
        for j in range(1, len(primes)):
            tup_sig = (tup_sig * 6364136223846793005 + h_rep[:, j] + 1442695040888963407) & 0x7FFFFFFFFFFFFFFF
        _, tup_cnt = torch.unique(tup_sig, return_counts=True)
        full_vec_colliding = int(tup_cnt[tup_cnt > 1].sum().item())

        # Mean expected single-head collision probability across random distinct pairs & per-head row density
        head_loads: list[float] = []
        head_singleton_row_fracs: list[float] = []
        head_pair_col_probs: list[float] = []
        for j, p_mod in enumerate(primes):
            hj_rep = h_rep[:, j]
            _, c_rep = torch.unique(hj_rep, return_counts=True)
            head_loads.append(float(c_rep.numel()) / float(p_mod))
            cf = c_rep.to(torch.float64)
            pair_col = float((cf * (cf - 1.0)).sum().item()) / max(1.0, float(n_distinct) * float(n_distinct - 1))
            head_pair_col_probs.append(pair_col)
            _, c_ev = torch.unique(h_all[:, j], return_counts=True)
            head_singleton_row_fracs.append(float((c_ev == 1).to(torch.float64).mean().item()))

        # Cross-origin signal retention on head 0 vs combined 2-head / 8-head signature
        a_pre, _, _, h_pre = cross_draw_credit(exact_keys, targets, doc_idx, vocab_size)
        a_h0, _, _, h_h0 = cross_draw_credit(h_all[:, 0], targets, doc_idx, vocab_size)
        sig_all = h_all[:, 0].clone()
        for j in range(1, len(primes)):
            sig_all = (sig_all * 6364136223846793005 + h_all[:, j] + 1442695040888963407) & 0x7FFFFFFFFFFFFFFF
        a_tuple, _, _, h_tuple = cross_draw_credit(sig_all, targets, doc_idx, vocab_size)

        return {
            "scheme": label,
            "k_heads": len(primes),
            "primes": list(primes),
            "total_rows_across_heads": sum(primes),
            "distinct_ngrams": n_distinct,
            "full_vector_colliding_ngrams": full_vec_colliding,
            "full_vector_collision_frac": round(full_vec_colliding / max(1.0, float(n_distinct)), 7),
            "mean_per_head_occupancy": round(sum(head_loads) / len(head_loads), 5),
            "mean_pairwise_head_overlap_frac": round(sum(head_pair_col_probs) / len(head_pair_col_probs), 6),
            "mean_singleton_1hit_occupied_row_frac": round(sum(head_singleton_row_fracs) / len(head_singleton_row_fracs), 5),
            "single_head_signal_retention": round(a_h0 / a_pre, 5) if a_pre > 1e-12 else 1.0,
            "multihead_tuple_signal_retention": round(a_tuple / a_pre, 6) if a_pre > 1e-12 else 1.0,
            "single_head_delta_l_hash_bpt": round(max(0.0, h_h0 - h_pre), 5),
            "multihead_tuple_delta_l_hash_bpt": round(max(0.0, h_tuple - h_pre), 6),
            "multihead_tuple_delta_l_hash_bpb_wire": round(max(0.0, h_tuple - h_pre) * tok_per_wire_b, 6),
        }

    a_pre, _, _, h_pre = cross_draw_credit(exact_keys, targets, doc_idx, vocab_size)
    a_mono, _, _, h_mono = cross_draw_credit(mono_b_all, targets, doc_idx, vocab_size)
    _, mono_rep_c = torch.unique(mono_rep, return_counts=True)
    cf_m = mono_rep_c.to(torch.float64)
    mono_pair_col = float((cf_m * (cf_m - 1.0)).sum().item()) / max(1.0, float(n_distinct) * float(n_distinct - 1))

    return {
        "monolithic_k1_pow2": {
            "rows": mono_rows,
            "distinct_ngrams": n_distinct,
            "occupied_rows": int(mono_occ_cnt.numel()),
            "occupancy_frac": round(float(mono_occ_cnt.numel()) / float(mono_rows), 5),
            "full_vector_colliding_ngrams": mono_colliding_keys,
            "full_vector_collision_frac": round(mono_colliding_keys / max(1.0, float(n_distinct)), 5),
            "pairwise_collision_prob": round(mono_pair_col, 6),
            "singleton_1hit_occupied_row_frac": round(float((mono_event_cnt == 1).to(torch.float64).mean().item()), 5),
            "signal_retention": round(a_mono / a_pre, 5) if a_pre > 1e-12 else 1.0,
            "delta_l_hash_bpt": round(max(0.0, h_mono - h_pre), 5),
            "delta_l_hash_bpb_wire": round(max(0.0, h_mono - h_pre) * tok_per_wire_b, 6),
        },
        "deepseek_k8_primes_isorow": _eval_multihead(primes_isorow, "K=8 distinct primes (sum(M_k) ~= 65,536)"),
        "deepseek_k8_primes_isoparam": _eval_multihead(primes_isoparam, "K=8 distinct primes (M_k ~= 65,536, D_head = D/8, exact iso-params)"),
    }


# ---------------------------------------------------------------------------
# Mechanisms 3, 4 & 5: End-to-End Differentiable GPU Probe Stratified by Rarity
# ---------------------------------------------------------------------------

class _TinyContextualBackbone(nn.Module):
    """1-layer causal SWA-128 self-attention + RMSNorm backbone providing both Layer-0 x0 and Layer-1 contextual h_t."""

    def __init__(self, vocab_size: int, d_model: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_head = 4
        self.head_dim = d_model // 4
        self.embed = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.embed.weight, std=d_model ** -0.5)
        self.norm0 = nn.RMSNorm(d_model, eps=1e-6)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.zeros_(self.o_proj.weight)
        self.norm_out = nn.RMSNorm(d_model, eps=1e-6)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight  # tied base unigram/contextual representation

    def contextualize(self, ids_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seqlen = ids_2d.shape
        x0 = self.norm0(self.embed(ids_2d))
        qkv = self.qkv(x0).view(bsz, seqlen, 3, self.n_head, self.head_dim)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        h1 = x0 + self.o_proj(attn_out.transpose(1, 2).contiguous().view(bsz, seqlen, self.d_model))
        return x0, h1


class _DeepSeekEngramProbe(nn.Module):
    """Exact DeepSeek Engram module (`engram_demo_v1.py`) vs `PR #360` monolithic blind-gated table."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        mode: str,
        primes_per_order: list[tuple[int, ...]],
        mono_rows: int = 65536,
    ) -> None:
        super().__init__()
        self.mode = mode
        self.d_model = d_model
        self.backbone = _TinyContextualBackbone(vocab_size, d_model)

        if mode == "baseline_no_engram":
            self.table = None
        elif mode == "pr360_monolithic_blind":
            # 2 channels (bigram + trigram) x mono_rows x d_model, zero-init + +-1 sign pool + blind 1D gate(x0)
            self.table = nn.Parameter(torch.zeros(2 * mono_rows, d_model))
            gen = torch.Generator().manual_seed(20261230)
            signs = torch.randint(0, 2, (2048, d_model), generator=gen).to(torch.float32) * 2.0 - 1.0
            self.register_buffer("sign_pool", signs)
            self.blind_gate = nn.Linear(d_model, 1)
            nn.init.zeros_(self.blind_gate.weight)
            nn.init.constant_(self.blind_gate.bias, -1.5)
        else:
            # DeepSeek MultiHeadEmbedding: K=8 distinct prime heads per order, D_head = d_model // 8
            flat_primes = [p for tup in primes_per_order for p in tup]
            d_head = d_model // len(primes_per_order[0])
            offsets = [0]
            for p in flat_primes[:-1]:
                offsets.append(offsets[-1] + p)
            self.register_buffer("offsets", torch.tensor(offsets, dtype=torch.int64))
            self.table = nn.Parameter(torch.randn(sum(flat_primes), d_head) * (d_model ** -0.5))
            engram_dim = len(primes_per_order) * (len(primes_per_order[0]) * d_head)
            self.key_proj = nn.Linear(engram_dim, d_model, bias=False)
            self.val_proj = nn.Linear(engram_dim, d_model, bias=False)
            self.norm_k = nn.RMSNorm(d_model, eps=1e-6)
            self.norm_q = nn.RMSNorm(d_model, eps=1e-6)
            self.conv_norm = nn.RMSNorm(d_model, eps=1e-6)
            self.short_conv = nn.Conv1d(d_model, d_model, kernel_size=4, dilation=3, padding=9, groups=d_model, bias=False)
            # DeepSeek exact zero-init on ShortConv for identity startup
            nn.init.zeros_(self.short_conv.weight)

    def forward(
        self,
        ids_2d: torch.Tensor,
        hash_idx_3d: torch.Tensor,
        sign_idx_3d: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x0, h1 = self.backbone.contextualize(ids_2d)
        bsz, seqlen, d = h1.shape
        if self.mode == "baseline_no_engram":
            logits = self.backbone.lm_head(self.backbone.norm_out(h1))
            return logits, torch.zeros((bsz, seqlen), device=ids_2d.device)

        if self.mode == "pr360_monolithic_blind":
            # hash_idx_3d: [B, T, 2], sign_idx_3d: [B, T, 2]
            b_vec = self.table[hash_idx_3d[:, :, 0]] * self.sign_pool[sign_idx_3d[:, :, 0]]
            t_vec = self.table[hash_idx_3d[:, :, 1]] * self.sign_pool[sign_idx_3d[:, :, 1]]
            x0_bg = b_vec + t_vec
            gate = torch.sigmoid(self.blind_gate(x0))  # blind to x0_bg!
            out = h1 + gate * x0_bg
            logits = self.backbone.lm_head(self.backbone.norm_out(out))
            return logits, gate.squeeze(-1)

        # DeepSeek Engram forward (`engram_demo_v1.py:330-349`)
        shifted = hash_idx_3d + self.offsets
        emb = self.table[shifted].flatten(start_dim=-2)  # [B, T, engram_dim]
        q_src = x0 if self.mode == "deepseek_layer0_query" else h1
        k_norm = self.norm_k(self.key_proj(emb))
        q_norm = self.norm_q(q_src)
        dot = (k_norm * q_norm).sum(dim=-1) / math.sqrt(float(d))
        signed_sqrt = dot.abs().clamp_min(1e-6).sqrt() * dot.sign()
        gate = torch.sigmoid(signed_sqrt).unsqueeze(-1)  # [B, T, 1]
        val = gate * self.val_proj(emb)
        c_in = self.conv_norm(val).transpose(1, 2)
        c_out = F.silu(self.short_conv(c_in)[..., :seqlen]).transpose(1, 2)
        out = h1 + val + c_out
        logits = self.backbone.lm_head(self.backbone.norm_out(out))
        return logits, gate.squeeze(-1)


def run_differentiable_engram_ablation(
    train_st: TokenizedCorpusStream,
    val_st: TokenizedCorpusStream,
    vocab_size: int,
    *,
    d_model: int = 256,
    seq_len: int = 256,
    batch_rows: int = 32,
    steps: int = 220,
    mono_rows: int = 32768,
    k_heads: int = 8,
) -> dict[str, Any]:
    """Train & evaluate the 5 architectural/optimizer arms on Metal MPS, stratified by holdout trigram train hits."""
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    seen_p: set[int] = set()
    # Exact iso-parameter prime sizing: K=8 heads of width D/8 -> each head has ~mono_rows prime rows,
    # so 2 orders * 8 heads * mono_rows * (D/8) == 2 * mono_rows * D parameters!
    p_s2 = find_distinct_primes(mono_rows, k_heads, seen_p)
    p_s3 = find_distinct_primes(mono_rows, k_heads, seen_p)
    p_e2 = find_distinct_primes(mono_rows // 2, k_heads, seen_p)
    p_e3 = find_distinct_primes(mono_rows // 2, k_heads, seen_p)

    def _prep_packed_windows(st: TokenizedCorpusStream, max_windows: int):
        n_tok = int(st.ids.numel()) - 1
        n_win = min(max_windows, n_tok // seq_len)
        usable = n_win * seq_len
        x = st.ids[:usable]
        y = st.ids[1:usable + 1]
        cx = st.comp_ids[:usable]
        sc = st.scopes[:usable]
        ds = st.doc_starts[:usable]
        same_next = ~st.doc_starts[1:usable + 1]

        pad = vocab_size + 5
        cx_m1 = torch.full_like(cx, pad)
        cx_m2 = torch.full_like(cx, pad + 1)
        cx_m1[1:] = torch.where(~ds[1:], cx[:-1], pad)
        cx_m2[2:] = torch.where((~ds[2:]) & (~ds[1:-1]), cx[:-2], pad + 1)

        # Raw un-compressed lags for PR #360 (which hashes raw token IDs without DeepSeek P: V -> V')
        rx_m1 = torch.full_like(x, pad)
        rx_m2 = torch.full_like(x, pad + 1)
        rx_m1[1:] = torch.where(~ds[1:], x[:-1], pad)
        rx_m2[2:] = torch.where((~ds[2:]) & (~ds[1:-1]), x[:-2], pad + 1)

        # Enclosure same-scope predecessors on compressed IDs
        d_sc = (st.doc_idx[:usable] << 16) | sc
        ord_s = torch.argsort(d_sc, stable=True)
        dsc_s, cx_s = d_sc[ord_s], cx[ord_s]
        e1_s = torch.full_like(cx_s, pad + 2)
        e2_s = torch.full_like(cx_s, pad + 3)
        e1_s[1:] = torch.where(dsc_s[1:] == dsc_s[:-1], cx_s[:-1], pad + 2)
        e2_s[2:] = torch.where(dsc_s[2:] == dsc_s[:-2], cx_s[:-2], pad + 3)
        e1, e2 = torch.empty_like(cx), torch.empty_like(cx)
        e1[ord_s], e2[ord_s] = e1_s, e2_s

        # Exact trigram keys for frequency stratification
        s3_exact = (cx_m2 << 36) | (cx_m1 << 18) | cx

        # Monolithic PR #360 hashes + sign hashes
        b_mono = (((rx_m1 * 27191) ^ (x * 36313)) & 0x7FFFFFFFFFFFFFFF) % mono_rows
        t_mono = ((((rx_m2 * 45259) ^ (rx_m1 * 60961) ^ (x * 17351)) & 0x7FFFFFFFFFFFFFFF) % mono_rows) + mono_rows
        b_sign = (((rx_m1 * 30011) ^ (x * 48271)) & 2047)
        t_sign = (((rx_m2 * 26801) ^ (rx_m1 * 39779) ^ (x * 58699)) & 2047)
        mono_idx = torch.stack((b_mono, t_mono), dim=-1).view(n_win, seq_len, 2)
        sign_idx = torch.stack((b_sign, t_sign), dim=-1).view(n_win, seq_len, 2)

        # DeepSeek K=8 prime multi-head hashes: Serial (S2, S3) and Serial+Enclosure (S2, S3, E2, E3)
        h_s2 = deepseek_prime_multihead_hashes(cx, cx_m1, None, p_s2, (1315423911, 2654435761, 1))
        h_s3 = deepseek_prime_multihead_hashes(cx, cx_m1, cx_m2, p_s3, (3266489917, 668265263, 374761393))
        h_e2 = deepseek_prime_multihead_hashes(sc, e1, None, p_e2, (2246822519, 3266489917, 1))
        h_e3 = deepseek_prime_multihead_hashes(sc, e1, e2, p_e3, (1315423911, 374761393, 2654435761))
        ds_serial = torch.cat((h_s2, h_s3), dim=-1).view(n_win, seq_len, -1)
        ds_ser_enc = torch.cat((h_s2, h_s3, h_e2, h_e3), dim=-1).view(n_win, seq_len, -1)

        return (
            x.view(n_win, seq_len),
            y.view(n_win, seq_len),
            same_next.view(n_win, seq_len),
            s3_exact.view(n_win, seq_len),
            mono_idx,
            sign_idx,
            ds_serial,
            ds_ser_enc,
        )

    tr_x, tr_y, tr_m, tr_s3, tr_mono, tr_sign, tr_ds_s, tr_ds_se = _prep_packed_windows(train_st, 2048)
    va_x, va_y, va_m, va_s3, va_mono, va_sign, va_ds_s, va_ds_se = _prep_packed_windows(val_st, 512)

    # Stratify holdout positions by exact training-window trigram occurrence count (`0`, `1`, `2..10`, `>10`)
    tr_s3_valid = tr_s3[tr_m]
    uniq_tr3, cnt_tr3 = torch.unique(tr_s3_valid, sorted=True, return_counts=True)
    va_s3_flat = va_s3.reshape(-1)
    pos3 = torch.searchsorted(uniq_tr3, va_s3_flat)
    in_b = pos3 < uniq_tr3.numel()
    safe3 = pos3.clamp_max(max(0, uniq_tr3.numel() - 1))
    hit3 = torch.where(in_b & (uniq_tr3[safe3] == va_s3_flat), cnt_tr3[safe3], torch.zeros_like(va_s3_flat))
    hit3_2d = hit3.view_as(va_y).to(dev)

    va_x_d, va_y_d, va_m_d = va_x.to(dev), va_y.to(dev), va_m.to(dev)
    tok_per_wire_b = float(val_st.ids.numel()) / max(1.0, float(val_st.wire_bytes))

    arms = (
        ("baseline_no_engram", "baseline_no_engram", [p_s2, p_s3]),
        ("pr360_monolithic_blind_global_bias", "pr360_monolithic_blind", [p_s2, p_s3]),
        ("deepseek_layer0_unigram_gate", "deepseek_layer0_query", [p_s2, p_s3]),
        ("deepseek_contextual_adam_wd0", "deepseek_contextual", [p_s2, p_s3]),
        ("deepseek_contextual_scion_lmo", "deepseek_contextual", [p_s2, p_s3]),
        ("deepseek_contextual_serial_plus_enclosure", "deepseek_contextual", [p_s2, p_s3, p_e2, p_e3]),
    )

    arm_reports: dict[str, Any] = {}
    base_lr = 3e-3

    for arm_name, model_mode, p_list in arms:
        torch.manual_seed(20261230)
        probe = _DeepSeekEngramProbe(vocab_size, d_model, model_mode, p_list, mono_rows=mono_rows).to(dev)
        other_params = [p for n, p in probe.named_parameters() if n != "table"]
        base_opt = torch.optim.AdamW(other_params, lr=base_lr, betas=(0.9, 0.95), weight_decay=0.01)

        # Configure the exact Engram table optimizer per arm
        table_opt: torch.optim.Optimizer | None = None
        pr360_v: torch.Tensor | None = None
        max_first_hit_rms = 0.0
        if arm_name in ("deepseek_layer0_unigram_gate", "deepseek_contextual_adam_wd0", "deepseek_contextual_serial_plus_enclosure"):
            # DeepSeek exact prescription: Adam with 5x LR and ZERO weight decay!
            table_opt = torch.optim.AdamW([probe.table], lr=base_lr * 5.0, betas=(0.9, 0.95), weight_decay=0.0)
        elif arm_name == "pr360_monolithic_blind_global_bias":
            # PR #360 exact prescription: beta1 = 0, 1 scalar v_r per row, lr_mul = 70x (scaled to probe base_lr -> 0.14),
            # cautious WD, and GLOBAL `event` bias correction `sqrt(1 - beta2 ** event)`!
            pr360_v = torch.zeros(probe.table.shape[0], dtype=torch.float32, device=dev)
            pr360_seen = torch.zeros(probe.table.shape[0], dtype=torch.bool, device=dev)

        n_tr_win = tr_x.shape[0]
        gen = torch.Generator().manual_seed(1337)
        t_arm = time.perf_counter()

        for step_i in range(1, steps + 1):
            b_ix = torch.randint(0, n_tr_win, (batch_rows,), generator=gen)
            bx = tr_x[b_ix].to(dev)
            by = tr_y[b_ix].to(dev)
            bm = tr_m[b_ix].to(dev)
            if model_mode == "pr360_monolithic_blind":
                bh = tr_mono[b_ix].to(dev)
                bs = tr_sign[b_ix].to(dev)
            elif len(p_list) == 4:
                bh = tr_ds_se[b_ix].to(dev)
                bs = None
            else:
                bh = tr_ds_s[b_ix].to(dev)
                bs = None

            base_opt.zero_grad(set_to_none=True)
            if table_opt is not None:
                table_opt.zero_grad(set_to_none=True)
            elif probe.table is not None and probe.table.grad is not None:
                probe.table.grad.zero_()

            logits, _ = probe(bx, bh, bs)
            loss = F.cross_entropy(logits[bm], by[bm])
            loss.backward()

            lr_decay = max(0.1, 1.0 - 0.8 * (float(step_i) / float(steps)))
            for pg in base_opt.param_groups:
                pg["lr"] = base_lr * lr_decay
            base_opt.step()

            if table_opt is not None:
                for pg in table_opt.param_groups:
                    pg["lr"] = (base_lr * 5.0) * lr_decay
                table_opt.step()
            elif arm_name == "pr360_monolithic_blind_global_bias" and probe.table is not None and pr360_v is not None:
                with torch.no_grad():
                    g = probe.table.grad
                    row_ms = g.square().mean(dim=-1)
                    active = row_ms > 0
                    if bool(active.any()):
                        beta2 = 0.95
                        lr_ng = (0.14) * lr_decay
                        # Global `step_i` bias correction (`ngram_table.py:277`)
                        step_sz = lr_ng * ((1.0 - (beta2 ** step_i)) ** 0.5)
                        was_virgin = active & (~pr360_seen)
                        pr360_v[active] = pr360_v[active] * beta2 + (1.0 - beta2) * row_ms[active]
                        u = (g[active] / (pr360_v[active].sqrt().unsqueeze(-1) + 1e-10)) * step_sz
                        if bool(was_virgin.any()):
                            # Measure exact RMS jump on late virgin rows (`step_i >= 40`)
                            if step_i >= 40:
                                v_mask_sub = was_virgin[active]
                                u_rms = float(u[v_mask_sub].square().mean(dim=-1).sqrt().max().item())
                                if u_rms > max_first_hit_rms:
                                    max_first_hit_rms = u_rms
                        pr360_seen |= active
                        p_act = probe.table.data[active]
                        cautious = ((u * p_act) > 0).to(u.dtype) * (p_act * (lr_ng * lr_ng * 0.025))
                        probe.table.data[active] = p_act - (u + cautious)
            elif arm_name == "deepseek_contextual_scion_lmo" and probe.table is not None:
                # Non-Adam Scion active-row l1 -> RMS operator-norm steepest descent (zero v_t buffer, zero dead-row decay!)
                with torch.no_grad():
                    g = probe.table.grad
                    g_rms = g.square().mean(dim=-1, keepdim=True).sqrt()
                    act = (g_rms.squeeze(-1) > 0)
                    if bool(act.any()):
                        eta = (base_lr * 4.0) * lr_decay
                        probe.table.data[act] = (1.0 - 0.002 * eta) * probe.table.data[act] - eta * (g[act] / (g_rms[act] + 1e-12))

        # Evaluate on disjoint holdout windows, stratified by trigram training frequency
        probe.eval()
        nll_chunks: list[torch.Tensor] = []
        gate_chunks: list[torch.Tensor] = []
        with torch.no_grad():
            for w0 in range(0, va_x_d.shape[0], 32):
                w1 = min(va_x_d.shape[0], w0 + 32)
                if model_mode == "pr360_monolithic_blind":
                    vh, vs = va_mono[w0:w1].to(dev), va_sign[w0:w1].to(dev)
                elif len(p_list) == 4:
                    vh, vs = va_ds_se[w0:w1].to(dev), None
                else:
                    vh, vs = va_ds_s[w0:w1].to(dev), None
                v_logits, v_gate = probe(va_x_d[w0:w1], vh, vs)
                ce = F.cross_entropy(
                    v_logits.reshape(-1, vocab_size),
                    va_y_d[w0:w1].reshape(-1),
                    reduction="none",
                ).view(w1 - w0, seq_len) / math.log(2.0)
                nll_chunks.append(ce)
                gate_chunks.append(v_gate)

        nll_bits = torch.cat(nll_chunks, dim=0)
        gates_val = torch.cat(gate_chunks, dim=0)

        def _bucket_stat(cond: torch.Tensor) -> dict[str, float]:
            m = va_m_d & cond
            cnt = int(m.sum().item())
            if cnt == 0:
                return {"positions": 0, "bits_per_tok": 0.0, "bits_per_wire_B": 0.0, "mean_gate": 0.0}
            bpt = float(nll_bits[m].mean().item())
            return {
                "positions": cnt,
                "bits_per_tok": round(bpt, 5),
                "bits_per_wire_B": round(bpt * tok_per_wire_b, 5),
                "mean_gate": round(float(gates_val[m].mean().item()), 5),
            }

        overall = _bucket_stat(torch.ones_like(va_m_d))
        arm_reports[arm_name] = {
            "wall_s": round(time.perf_counter() - t_arm, 3),
            "max_late_virgin_row_jump_rms": round(max_first_hit_rms, 5),
            "overall": overall,
            "by_trigram_train_freq": {
                "0_hits_oov_collision_regime": _bucket_stat(hit3_2d == 0),
                "1_hit_singleton_regime": _bucket_stat(hit3_2d == 1),
                "2_to_10_hits_rare_tail": _bucket_stat((hit3_2d >= 2) & (hit3_2d <= 10)),
                "gt_10_hits_head": _bucket_stat(hit3_2d > 10),
            },
        }

    return arm_reports


# ---------------------------------------------------------------------------
# Main Sweep Across V in {768, 2048, 4096, 8192, 16384} & mingram vs clodtok
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Live uncut DeepSeek-Engram bigram & trigram evaluation")
    ap.add_argument("--pack-root", type=Path, default=DEFAULT_PACK_ROOT)
    ap.add_argument("--vocab-dir", type=Path, default=DEFAULT_VOCAB_DIR)
    ap.add_argument("--sizes", type=str, default=",".join(map(str, VOCAB_SIZES_DEFAULT)))
    ap.add_argument("--probe-vocabs", type=str, default="768,4096,16384")
    ap.add_argument("--refit-live", action="store_true", help="Fit missing mingram/clodtok dictionaries on live uncut train closures")
    ap.add_argument("--out", type=Path, default=DEFAULT_REPORT)
    args = ap.parse_args()

    t_start = time.perf_counter()
    sizes = tuple(int(x.strip()) for x in args.sizes.split(",") if x.strip())
    probe_sizes = {int(x.strip()) for x in args.probe_vocabs.split(",") if x.strip()}
    args.vocab_dir.mkdir(parents=True, exist_ok=True)

    print("[1] Synthesizing live uncut Homestuck multimodal closures directly in RAM (0 disk artifacts)...", flush=True)
    train_docs, val_docs, pop_summary = synthesize_live_homestuck_population(args.pack_root)
    print(
        f"  synthesized {pop_summary['total_closures']} uncut closures "
        f"(train={len(train_docs)}, val={len(val_docs)}, wire={pop_summary['total_wire_bytes']:,} B) "
        f"in {pop_summary['synthesis_wall_s']:.2f}s",
        flush=True,
    )

    # Fit any missing mingram-{V}.ccv (method=2) or clodtok-{V}.ccv (method=3) on balanced uncut train closures
    by_mod: dict[str, list[bytes]] = {}
    by_mod_bytes: dict[str, int] = {}
    for d in train_docs:
        cur_b = by_mod_bytes.get(d.modality, 0)
        if cur_b < 131_072 or d.modality not in by_mod:
            by_mod.setdefault(d.modality, []).append(d.wire)
            by_mod_bytes[d.modality] = cur_b + len(d.wire)
    mod_names = sorted(by_mod.keys())
    groups = [by_mod[m] for m in mod_names]
    weights = [1.0 / len(mod_names)] * len(mod_names)

    for method_id, prefix in ((2, "mingram"), (3, "clodtok")):
        for sz in sizes:
            vp = args.vocab_dir / f"{prefix}-{sz}.ccv"
            if args.refit_live or not vp.is_file():
                tf = time.perf_counter()
                vcfg = clodtok.VocabTrainConfig(
                    vocab_size=sz,
                    max_piece_len=12 if (method_id == 2 and sz >= 8192) else (16 if sz >= 4096 else 12),
                    overshoot=1.25 if (method_id == 2 and sz >= 8192) else 2.0,
                    em_iters=2,
                    floor=1e-30,
                    min_pair_freq=4 if sz >= 8192 else 6,
                )
                art = clodtok.fit_joint(groups, weights=weights, config=vcfg, method=method_id, name=f"{prefix}-{sz}")
                vp.write_bytes(art.ccv1_bytes)
                print(f"  fitted {prefix}-{sz}.ccv (actual={art.vocab_size}) in {time.perf_counter() - tf:.2f}s", flush=True)

    print("[2] Measuring Mechanism 1 (Surjective P: V->V') & Mechanism 2 (K=8 Prime Multi-Head vs Monolithic K=1)...", flush=True)
    scaling_results: dict[str, Any] = {}
    gpu_probe_results: dict[str, Any] = {}

    for sz in sizes:
        sz_entry: dict[str, Any] = {}
        for prefix in ("mingram", "clodtok"):
            ccv_b = (args.vocab_dir / f"{prefix}-{sz}.ccv").read_bytes()
            vt = clodtok.vocab(ccv_b)
            proj_lut, v_prime, proj_stats = build_surjective_projection(ccv_b)

            tr_st = tokenize_docs_stream(train_docs, vt, proj_lut)
            va_st = tokenize_docs_stream(val_docs, vt, proj_lut)
            tok_per_wb = float(va_st.ids.numel()) / max(1.0, float(va_st.wire_bytes))

            # Raw token ID bigrams & trigrams (before DeepSeek P: V -> V')
            _, tr_y_raw, _, tr_s2_raw, tr_s3_raw, tr_e2_raw, tr_e3_raw = build_exact_bigram_trigram_keys(
                tr_st.ids, tr_st.scopes, tr_st.doc_idx, tr_st.doc_starts,
            )
            va_idx_raw, va_y_raw, va_doc_raw, va_s2_raw, va_s3_raw, va_e2_raw, va_e3_raw = build_exact_bigram_trigram_keys(
                va_st.ids, va_st.scopes, va_st.doc_idx, va_st.doc_starts,
            )

            # Surjective-compressed bigrams & trigrams (after DeepSeek P: V -> V', predicting true V target!)
            _, _, _, tr_s2_cmp, tr_s3_cmp, tr_e2_cmp, tr_e3_cmp = build_exact_bigram_trigram_keys(
                tr_st.comp_ids, tr_st.scopes, tr_st.doc_idx, tr_st.doc_starts,
            )
            va_idx_cmp, _, _, va_s2_cmp, va_s3_cmp, va_e2_cmp, va_e3_cmp = build_exact_bigram_trigram_keys(
                va_st.comp_ids, va_st.scopes, va_st.doc_idx, va_st.doc_starts,
            )

            # Extract lag operands on holdout for Mechanism 2 multi-head prime hashing test
            cx = va_st.comp_ids
            ds = va_st.doc_starts
            pad = vt.size + 5
            cx_m1 = torch.full_like(cx, pad)
            cx_m2 = torch.full_like(cx, pad + 1)
            cx_m1[1:] = torch.where(~ds[1:], cx[:-1], pad)
            cx_m2[2:] = torch.where((~ds[2:]) & (~ds[1:-1]), cx[:-2], pad + 1)

            hash_s2 = evaluate_hash_collision_geometry(
                va_s2_cmp, cx[va_idx_cmp], cx_m1[va_idx_cmp], None,
                va_y_raw, va_doc_raw, vt.size, tok_per_wb,
            )
            hash_s3 = evaluate_hash_collision_geometry(
                va_s3_cmp, cx[va_idx_cmp], cx_m1[va_idx_cmp], cx_m2[va_idx_cmp],
                va_y_raw, va_doc_raw, vt.size, tok_per_wb,
            )

            sz_entry[prefix] = {
                "actual_vocab_size": vt.size,
                "train_tokens": int(tr_st.ids.numel()),
                "val_tokens": int(va_st.ids.numel()),
                "wire_bytes_per_token": round(1.0 / max(1e-9, tok_per_wb), 4),
                "mechanism1_surjective_compression": proj_stats,
                "bigram_S2_raw_ids": summarize_ngram_rarity(tr_s2_raw, va_s2_raw),
                "bigram_S2_after_deepseek_P": summarize_ngram_rarity(tr_s2_cmp, va_s2_cmp),
                "trigram_S3_raw_ids": summarize_ngram_rarity(tr_s3_raw, va_s3_raw),
                "trigram_S3_after_deepseek_P": summarize_ngram_rarity(tr_s3_cmp, va_s3_cmp),
                "enclosure_bigram_E2_after_P": summarize_ngram_rarity(tr_e2_cmp, va_e2_cmp),
                "enclosure_trigram_E3_after_P": summarize_ngram_rarity(tr_e3_cmp, va_e3_cmp),
                "mechanism2_hash_geometry_bigram_S2": hash_s2,
                "mechanism2_hash_geometry_trigram_S3": hash_s3,
            }
            print(
                f"  V={sz:<5} {prefix:<7} | V'={v_prime:<5} (-{proj_stats['reduction_frac']*100:4.1f}%) "
                f"| S2 OOV raw={sz_entry[prefix]['bigram_S2_raw_ids']['val_oov_0hit_event_frac']*100:5.2f}% -> P={sz_entry[prefix]['bigram_S2_after_deepseek_P']['val_oov_0hit_event_frac']*100:5.2f}% "
                f"| S3 OOV raw={sz_entry[prefix]['trigram_S3_raw_ids']['val_oov_0hit_event_frac']*100:5.2f}% -> P={sz_entry[prefix]['trigram_S3_after_deepseek_P']['val_oov_0hit_event_frac']*100:5.2f}% "
                f"| E2 OOV={sz_entry[prefix]['enclosure_bigram_E2_after_P']['val_oov_0hit_event_frac']*100:5.2f}% "
                f"| S3 full-col K1={hash_s3['monolithic_k1_pow2']['full_vector_collision_frac']*100:5.2f}% vs K8={hash_s3['deepseek_k8_primes_isoparam']['full_vector_collision_frac']*100:6.4f}%",
                flush=True,
            )

            if prefix == "clodtok" and sz in probe_sizes:
                print(f"[3] Running differentiable GPU DeepSeek-Engram vs PR#360 probe at clodtok-{sz}...", flush=True)
                probe_rep = run_differentiable_engram_ablation(tr_st, va_st, vt.size)
                gpu_probe_results[f"clodtok-{sz}"] = probe_rep
                for anm, arep in probe_rep.items():
                    b0 = arep["by_trigram_train_freq"]["0_hits_oov_collision_regime"]
                    b1 = arep["by_trigram_train_freq"]["1_hit_singleton_regime"]
                    bh = arep["by_trigram_train_freq"]["gt_10_hits_head"]
                    print(
                        f"    {anm:<42} | all={arep['overall']['bits_per_wire_B']:.4f} b/wB "
                        f"| 0-hit={b0['bits_per_tok']:.3f} (gate={b0['mean_gate']:.3f}) "
                        f"| 1-hit={b1['bits_per_tok']:.3f} (jump={arep['max_late_virgin_row_jump_rms']:.3f}) "
                        f"| >10-hit={bh['bits_per_tok']:.3f} (gate={bh['mean_gate']:.3f})",
                        flush=True,
                    )

        scaling_results[str(sz)] = sz_entry

    peak_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 2)
    report = {
        "population": pop_summary,
        "vocab_sizes": list(sizes),
        "scaling_bigram_trigram_by_vocab": scaling_results,
        "differentiable_gpu_engram_probes": gpu_probe_results,
        "total_wall_s": round(time.perf_counter() - t_start, 3),
        "peak_rss_mb": peak_rss_mb,
    }
    write_json_atomic(args.out, report)
    print(f"[done] Wrote {args.out} in {report['total_wall_s']:.2f}s (peak RSS {peak_rss_mb:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
