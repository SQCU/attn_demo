"""Fit unbiased 768 & 2048 clodtok / mingram / mingram-last dictionaries over train-split Homestuck multimodal draws.

Intended to run on a remote Apple M5 Ultra / Mac mini node (`CCCTOK_METALLIB=...`)
with zero holdout-split leakage (`split="train"` only). Emits:
  - `clodtok-{size}.ccv` (method=3)
  - `mingram-{size}.ccv` (method=2)
  - `mingram-last-{size}.ccv` (method=1 exact retie `raw[5:] == last[5:]`)
for `size in (768, 2048)` plus a JSON token-fertility & dancestor/quirk report.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.artifact_publication import bytes_sha256, write_json_atomic
from src.data import clodtok
from src.data.header import LiveCorpusLoader, ccctok

DEFAULT_CURRICULUM = REPO_ROOT / "configs/data/homestuck_multimodal_curriculum_768.toml"
DEFAULT_OUT_DIR = REPO_ROOT / "configs/data/vocabs/homestuck_multimodal"

DANCESTOR_PROBES: tuple[str, ...] = (
    "KANKRI: Trigger warning: unpaved narrative privilege, 9bviously 6eing problematic.",
    "MITUNA: 7H15 15 C0MP7373 8U775H17 K4NKR1 H37P M3!",
    "LATULA: h3y m1tun4! th4t w4s t0t4lly r4d1c4l g4m3r g1rl styl3 >:]",
    "PORRIM: Kankri, please sto+p lecturing everyo+ne abo+ut trigger warnings.",
    "MEULIN: (=｀ω´=) OH MOG KURLOZ LOOK AT THIS OTP SHIP!!!",
    "CRONUS: hey baby, my wvizardly nautical magic is humwvuckin unbeatable.",
    "HORUSS: 8=D < Nay, Rufioh, my muscular equestrian spirit is 100% STRONG!",
    "RUFIOH: hey doll, bangarang! horuss and damara were talking in the jam.",
    "DAMARA: 私の名前はダマラです。ルーフィオはひどいです。",
    "KURLOZ: :o) HONK HONK MOTHERFUCKER :o)",
    "ARANEA: Allow me to tell you the story of 8eforus and our session!",
    "MEENAH: glub glub motherfuckers its fish pun Empress time 38D",
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Fit 768 & 2048 Homestuck multimodal CCV1 dictionaries (train split only)")
    ap.add_argument("--curriculum", type=Path, default=DEFAULT_CURRICULUM)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--sizes", type=str, default="768,2048")
    ap.add_argument("--docs-per-source", type=int, default=384)
    ap.add_argument("--max-bytes-per-group", type=int, default=3_145_728)
    ap.add_argument("--report", type=Path, default=None)
    args = ap.parse_args()

    t0 = time.perf_counter()
    loader = LiveCorpusLoader(curriculum=args.curriculum, vocab_dir=None, prefetch=4)
    by_src_docs: dict[str, list[bytes]] = {s: [] for s in loader.source_names}
    for samp in loader.iter_documents(split="train", is_chat=False, raw=True, stop=768):
        by_src_docs[samp.source].append(samp.wire)
    for samp in loader.iter_documents(split="train", is_chat=True, raw=True, stop=256):
        by_src_docs[samp.source].append(samp.wire)
    groups: list[list[bytes]] = []
    weights: list[float] = []
    group_meta: list[dict[str, object]] = []

    src_weights_pre = loader.weights[False]
    for s_idx, src_name in enumerate(loader.source_names):
        src = loader.sources[src_name]
        w_docs: list[bytes] = list(by_src_docs[src_name])
        tot_b = sum(len(w) for w in w_docs)
        for k in range(int(args.docs_per_source)):
            if tot_b >= int(args.max_bytes_per_group):
                break
            is_c = (k % 3 == 2) and ("chat" in src.modalities or src.arm == "multimodal")
            samp = loader.sample(s_idx * 100_000 + k, split="train", is_chat=is_c, source=src_name)
            w_docs.append(samp.wire)
            tot_b += len(samp.wire)
        groups.append(w_docs)
        gw = float(src_weights_pre.get(src_name, 1.0 / len(loader.source_names)))
        weights.append(gw)
        group_meta.append({"source": src_name, "docs": len(w_docs), "wire_bytes": tot_b, "weight": round(gw, 6)})
        print(f"  sampled train group {src_name:<24} docs={len(w_docs):>4} wire_bytes={tot_b:>9,} weight={gw:.4f}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    probe_wires = [
        ccctok.encode_closure(ccctok.DeclaredClosure(b"TEXT", b"", (ccctok.ByteRoot(b"TEXT", b"", p.encode("utf-8")),)))[0]
        for p in DANCESTOR_PROBES
    ]
    probe_utf8_bytes = sum(len(p.encode("utf-8")) for p in DANCESTOR_PROBES)

    sizes = [int(x.strip()) for x in args.sizes.split(",") if x.strip()]
    emitted: dict[str, dict[str, object]] = {}
    for sz in sizes:
        cfg = clodtok.VocabTrainConfig(
            vocab_size=sz, max_piece_len=12, overshoot=4.0, em_iters=4, floor=1e-30, min_pair_freq=12,
        )
        for vname, meth in (("clodtok", 3), ("mingram", 2)):
            tf0 = time.perf_counter()
            art = clodtok.fit_joint(groups, weights=weights, config=cfg, method=meth, name=f"{vname}-{sz}")
            dt_s = time.perf_counter() - tf0
            out_p = args.out_dir / f"{vname}-{sz}.ccv"
            out_p.write_bytes(art.ccv1_bytes)
            vt = clodtok.vocab(art.ccv1_bytes)
            probe_toks = sum(len(clodtok.encode_to_ids_with_scopes(pw, vt)[0]) // 2 for pw in probe_wires)
            emitted[f"{vname}-{sz}"] = {
                "file": out_p.name, "vocab_size": art.vocab_size, "method": art.method,
                "max_piece_len": art.max_piece_len, "sha256": bytes_sha256(art.ccv1_bytes),
                "fit_sec": round(dt_s, 3), "dancestor_probe_tokens": probe_toks,
                "dancestor_bytes_per_token": round(probe_utf8_bytes / max(1, probe_toks), 4),
            }
            print(f"  fitted {out_p.name:<20} in {dt_s:.2f}s | dancestor_probe_toks={probe_toks} ({probe_utf8_bytes / max(1, probe_toks):.3f} B/tok)", flush=True)
            if vname == "mingram":
                retied_b = clodtok.retie_mingram_last(art.ccv1_bytes)
                last_p = args.out_dir / f"mingram-last-{sz}.ccv"
                last_p.write_bytes(retied_b)
                emitted[f"mingram-last-{sz}"] = {
                    "file": last_p.name, "vocab_size": art.vocab_size, "method": 1,
                    "max_piece_len": art.max_piece_len, "sha256": bytes_sha256(retied_b),
                    "exact_tail_parity": (retied_b[5:] == art.ccv1_bytes[5:]),
                }

    summary = {
        "curriculum": str(args.curriculum.relative_to(REPO_ROOT)),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "train_groups": group_meta,
        "dictionaries": emitted,
    }
    rep_p = args.report or (args.out_dir / "fit_manifest.json")
    write_json_atomic(rep_p, summary)
    print(f"[DONE] Fitted {len(emitted)} dictionaries -> {args.out_dir} in {summary['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
