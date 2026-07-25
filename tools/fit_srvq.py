"""fit the shipped srvq block on the real corpus and MEASURE it.

    uv run python tools/fit_srvq.py --steps 20000 --batch 256

This is the instrument behind every srvq number in the handover. It is not the study and it
is not a trainer: the study is two t5 runs with the codec wired in jointly (see srvq.py's
integration notes). This script exists so that "reconstruction error", "utilization" and
"perplexity" are things somebody measured on `pairs_200k_v2.npz` rather than things somebody
asserted, and so they can be re-measured after any change to srvq.py.

What it reports, on the RECORDED val split (npz 'split' == 1, never the training rows):

  * reconstruction bit error, ink precision/recall/F1 -- overall and PER FONT FAMILY.
    bit error alone is close to useless on this corpus: the all-blank page already scores
    ~0.90 bit accuracy because ink is 6.5%-19.7% of pixels. INK RECALL is the number with
    content, and the blank page scores exactly 0 on it.
  * code utilization, perplexity and dead-code counts per round and per slot, computed from
    the val-set code histogram directly -- no EMA window, no threshold, no smoothing.
    THESE ARE RESULTS. srvq.py contains no anti-collapse machinery, so whatever this prints
    is what the design does, and a collapsed codebook is a finding rather than a bug to
    paper over.
  * the same reconstruction metrics at every truncated prefix depth, which is what the
    presence-prefix curriculum is FOR: the code stream is meant to be a nested prefix that a
    decoder can stop early on.
  * the decoder stream length the t5 will actually see, and its bit cost.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import srvq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="/mnt/dash-crystal-fs/attn_demo-data/pairs_200k_v2.npz")
    # the shipped configs MOVED UP into configs/ when SRVQ_MODEL_KEY was installed (see
    # srvq_schema.py's header); the old configs/srvq/ path no longer exists.
    ap.add_argument("--config", default="configs/tinystories-img-srvq-base.json")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--out", default="srvq_fit_report.json")
    # --- ARMS AND CONTROLS.  Every one of these is a MEASUREMENT knob: it overrides the
    # config block from the command line so that two fits differ in exactly one thing and
    # the difference is visible in the report's `arm` field rather than in a diff.
    ap.add_argument("--simvq", default=None, choices=(None,) + srvq.SIMVQ_KINDS,
                    help="override the config's simvq mode. the A/B this tool exists for.")
    ap.add_argument("--seed", type=int, default=0,
                    help="global seed. the SEED-VARIANCE control: run the baseline twice "
                         "and any effect smaller than the spread is not an effect.")
    ap.add_argument("--codebook-init-scale", type=float, default=1.0,
                    help="multiply the codebook init (normal(std=D**-0.5)) by this, AFTER "
                         "construction. the INIT-SCALE control: SimVQ's transform is "
                         "initialized uniform(+-D**-0.5), which shrinks the effective code "
                         "norm to ~0.8 of the frozen basis, so 'it is really just a smaller "
                         "init' has to be ruled out. srvq.py's header swept this UPWARD "
                         "only (1.0/8.0/16.0 in units of ||t||); this reaches downward.")
    args = ap.parse_args()

    dev = torch.device(args.device)
    torch.manual_seed(args.seed)

    d = np.load(args.npz)
    img = d["img_tokens"].astype(np.int64)
    fam = d["font_family"].astype(np.int64)
    fam_names = [str(x) for x in d["font_family_names"]]
    is_val = d["split"].astype(bool)
    # ONE-TIME dataset validation, off the training path -- see srvq.validate_raster_batch.
    srvq.validate_raster_batch(torch.from_numpy(img[:4096]))

    tr, va = np.flatnonzero(~is_val), np.flatnonzero(is_val)
    print(f"train {tr.size}  val {va.size}  families {fam_names}", flush=True)

    # the whole corpus as bits is 200k*30*128 = 768 MB as uint8; it lives on the device so
    # the fit is never input-bound and the numbers are about the codec.
    bits_all = torch.from_numpy(
        np.unpackbits((img[:, :480] - srvq.IMG_TOKEN_OFFSET).astype(np.uint8)
                      .reshape(-1, srvq.PAGE_H, srvq.ROW_BYTES), axis=2))
    tr_bits, va_bits = bits_all[tr].to(dev), bits_all[va].to(dev)
    va_fam = torch.from_numpy(fam[va]).to(dev)
    del bits_all

    block = json.loads(open(args.config).read())["model_config"]["srvq"]
    if args.simvq is not None:
        block = dict(block, simvq=args.simvq)
    codec = srvq.SRVQCodec(block)
    if args.codebook_init_scale != 1.0:
        with torch.no_grad():
            codec.quantizer.codebooks.mul_(args.codebook_init_scale)
    codec = codec.to(dev)
    nparam = sum(p.numel() for p in codec.parameters())
    ntrain = sum(p.numel() for p in codec.parameters() if p.requires_grad)
    arm = {"simvq": codec.simvq, "seed": args.seed, "lr": args.lr,
           "codebook_init_scale": args.codebook_init_scale,
           "params": nparam, "trainable_params": ntrain}
    print(f"ARM {json.dumps(arm)}", flush=True)
    print(f"codec params {nparam/1e6:.2f}M (trainable {ntrain/1e6:.2f}M)  "
          f"code_count={codec.code_count} "
          f"codebook={codec.codebook_size} support={codec.tokens}x{codec.features}",
          flush=True)

    # --- IS THE TRANSFORM ACTUALLY TRAINING?  SimVQ's own paper notes that composing two
    # linear maps is one linear map, so "it works" needs the mechanism shown, not assumed.
    # Snapshot the singular values of W at init; they are compared against the fitted W at
    # the end.  A W that has not moved is a no-op with extra parameters.
    def transform_svals():
        w = codec.quantizer.code_transform_weight
        return None if w is None else torch.linalg.svdvals(w.detach().float()).cpu()
    sv0 = transform_svals()
    w0 = (None if sv0 is None
          else codec.quantizer.code_transform_weight.detach().float().cpu().clone())

    opt = torch.optim.AdamW(codec.parameters(), lr=args.lr, betas=(0.9, 0.95),
                            weight_decay=0.0)
    step_fn = torch.compile(codec) if args.compile else codec
    gen = torch.Generator(device="cpu").manual_seed(1)

    t0 = time.time()
    transform_grad_norms = []
    for step in range(args.steps):
        warm = min(1.0, (step + 1) / args.warmup)
        cos = 0.5 * (1 + math.cos(math.pi * step / args.steps)) * 0.9 + 0.1
        for g in opt.param_groups:
            g["lr"] = args.lr * warm * cos
        idx = torch.randint(0, tr_bits.size(0), (args.batch,), generator=gen).to(dev)
        bits = tr_bits[idx].float()
        # the presence-prefix curriculum, drawn per step exactly as a trainer would.
        active = codec.sample_active_codes(args.batch, device=dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            out = step_fn(bits, active_codes=active)
        # LossBundle's contract, minus the main CE this script has no trunk to produce:
        # every term carries its own weight and nothing is folded into anything.
        loss = sum(w * t for (t, w) in out.loss_terms.values())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        # the gradient the transform actually receives, sampled BEFORE clipping. requirement
        # 4's first half: a transform whose gradient is zero is not doing the thing.
        if codec.quantizer.code_transform_weight is not None and \
                (step % 500 == 0 or step == args.steps - 1):
            g = codec.quantizer.code_transform_weight.grad
            transform_grad_norms.append((step, float(g.norm()) if g is not None else 0.0))
        torch.nn.utils.clip_grad_norm_(codec.parameters(), 1.0)
        opt.step()
        if step % 500 == 0 or step == args.steps - 1:
            tel = {k: float(v.mean()) for k, v in out.telemetry.items() if v.numel() < 4096}
            print(f"step {step:6d} {time.time()-t0:7.1f}s loss {float(loss):.4f} "
                  f"recon {float(out.loss_terms['srvq_recon'][0]):.4f} "
                  f"cb {float(out.loss_terms['srvq_codebook'][0]):.4f} "
                  f"cm {float(out.loss_terms['srvq_commit'][0]):.4f} "
                  f"biterr {tel['srvq/recon_bit_error']:.4f} "
                  f"inkrec {tel['srvq/recon_ink_recall']:.3f} "
                  f"ppl {tel['srvq/perplexity']:.1f} util {tel['srvq/util_frac']:.3f}",
                  flush=True)
    train_secs = time.time() - t0

    codec.eval()
    report = {"config": block, "arm": arm, "npz": args.npz, "steps": args.steps,
              "batch": args.batch,
              "lr": args.lr, "train_seconds": train_secs, "params": nparam,
              "decoder_stream_length": codec.code_count,
              "nominal_bits_per_page": codec.code_count * math.log2(codec.codebook_size)}

    # --- THE NO-OP CHECK.  Reported for every simvq arm whether or not the arm won.
    sv1 = transform_svals()
    if sv1 is not None:
        w1 = codec.quantizer.code_transform_weight.detach().float().cpu()
        report["simvq_transform"] = {
            # singular values, averaged over the transform groups. init is
            # uniform(+-D**-0.5), so these start near a fixed spectrum; if they have not
            # MOVED, the reparameterization is inert and any difference is elsewhere.
            "svals_init_mean": float(sv0.mean()), "svals_final_mean": float(sv1.mean()),
            "svals_init_max": float(sv0.max()), "svals_final_max": float(sv1.max()),
            "svals_init_min": float(sv0.min()), "svals_final_min": float(sv1.min()),
            "svals_mean_abs_shift": float((sv1 - sv0).abs().mean()),
            "svals_condition_init": float((sv0.max(dim=-1).values
                                           / sv0.min(dim=-1).values.clamp_min(1e-12)).mean()),
            "svals_condition_final": float((sv1.max(dim=-1).values
                                            / sv1.min(dim=-1).values.clamp_min(1e-12)).mean()),
            "weight_relative_frobenius_change": float((w1 - w0).norm() / w0.norm()),
            "grad_norm_first": transform_grad_norms[0][1] if transform_grad_norms else None,
            "grad_norm_last": transform_grad_norms[-1][1] if transform_grad_norms else None,
            "grad_norm_median": float(np.median([g for _, g in transform_grad_norms]))
                                if transform_grad_norms else None,
        }
        print("\n=== SIMVQ TRANSFORM (the no-op check) ===")
        print(json.dumps(report["simvq_transform"], indent=2), flush=True)
    # the effective code norm, both arms: SimVQ's init shrinks it, and the file header's
    # refuted hypothesis was about exactly this quantity, so it is reported side by side.
    with torch.no_grad():
        tables = torch.stack([codec.quantizer._effective_table(r)
                              for r in range(codec.rounds)])
        report["effective_code_norm_mean"] = float(tables.float().norm(dim=-1).mean())

    @torch.no_grad()
    def evaluate(depth_rounds):
        """metrics with `depth_rounds` leading rounds declared present."""
        active = torch.full((args.batch,), depth_rounds * codec.slots, dtype=torch.int64,
                            device=dev)
        acc = torch.zeros(len(fam_names), 5, dtype=torch.float64, device=dev)
        counts = torch.zeros(codec.rounds, codec.slots, codec.codebook_size,
                             dtype=torch.float64, device=dev)
        n = va_bits.size(0)
        for i in range(0, n - n % args.batch, args.batch):
            bits = va_bits[i:i + args.batch].float()
            f = va_fam[i:i + args.batch]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                out = codec(bits, active_codes=active)
            # codec.predict_ink, not `> 0`: with ink_pos_weight w the objective's own
            # decision boundary is ln(w). see srvq.SRVQCodec.decision_logit.
            pred, ink = codec.predict_ink(out.reconstruction_logits.float()), bits > 0
            stat = torch.stack([
                (pred & ink).flatten(1).sum(1).double(),      # true positives
                pred.flatten(1).sum(1).double(),              # predicted ink
                ink.flatten(1).sum(1).double(),               # actual ink
                (pred != ink).flatten(1).sum(1).double(),     # wrong bits
                torch.full((bits.size(0),), float(srvq.PAGE_H * srvq.PAGE_W),
                           dtype=torch.float64, device=dev),
            ], dim=1)
            acc.index_add_(0, f, stat)
            c = out.quantized.codes.reshape(-1, codec.rounds * codec.slots).t()
            w = out.quantized.present.reshape(-1, codec.rounds * codec.slots).t().double()
            flat = torch.zeros(codec.rounds * codec.slots, codec.codebook_size,
                               dtype=torch.float64, device=dev)
            flat.scatter_add_(1, c, w)
            counts += flat.reshape(codec.rounds, codec.slots, codec.codebook_size)

        def summarize(tp, pp, ii, wr, npix):
            prec, rec = tp / max(pp, 1.0), tp / max(ii, 1.0)
            return dict(bit_error=wr / npix, ink_fraction=ii / npix, ink_precision=prec,
                        ink_recall=rec,
                        ink_f1=(2 * prec * rec / (prec + rec)) if prec + rec > 0 else 0.0,
                        blank_baseline_bit_error=ii / npix,
                        pages=int(npix / (srvq.PAGE_H * srvq.PAGE_W)))
        per_family = {nm: summarize(*[float(x) for x in acc[j]])
                      for j, nm in enumerate(fam_names)}
        overall = summarize(*[float(x) for x in acc.sum(0)])
        return overall, per_family, counts

    overall, per_family, counts = evaluate(codec.rounds)
    report["full_depth"] = {"overall": overall, "per_family": per_family}

    p = counts / counts.sum(-1, keepdim=True).clamp_min(1e-12)
    ppl = torch.exp(-(p * torch.log(p.clamp_min(1e-300))).sum(-1))
    used = (counts > 0).sum(-1).double()
    report["utilization"] = {
        "codebook_size": codec.codebook_size,
        "per_round_used_mean": [float(x) for x in used.mean(1)],
        "per_round_perplexity_mean": [float(x) for x in ppl.mean(1)],
        "per_slot_used_min": float(used.min()), "per_slot_used_max": float(used.max()),
        "per_slot_ppl_min": float(ppl.min()), "per_slot_ppl_max": float(ppl.max()),
        "overall_used_mean": float(used.mean()), "overall_ppl_mean": float(ppl.mean()),
        "dead_codes_total": float((counts == 0).sum()),
        "dead_codes_frac": float((counts == 0).double().mean()),
        # sum of log2(perplexity) over code positions: the information the code stream
        # ACTUALLY carries, against the nominal code_count*log2(codebook_size).
        "effective_bits_per_page": float(torch.log2(ppl).sum()),
        # THE NUMBER THE STUDY IS BLOCKED ON, computed rather than eyeballed off the
        # depth curve.  A code POSITION counts toward the budget when its own code
        # distribution carries at least `b` bits, i.e. perplexity >= 2**b.  The blocking
        # comparison is against the shipped mtp num_anchors of 160: srvq.py's header put
        # the budget at ~128 (the first 4 rounds), which is below it.
        "effective_code_positions": {
            f"ppl_ge_{2 ** b}": int((ppl >= 2 ** b).sum()) for b in (1, 2, 3)},
        "mtp_num_anchors_reference": 160,
    }
    # per-family utilization: does the tall quarter use a different part of the codebook?
    report["utilization_by_family"] = {}
    for j, nm in enumerate(fam_names):
        m = va_fam == j
        report["utilization_by_family"][nm] = {"pages": int(m.sum())}

    report["depth_curve"] = {}
    for depth in range(1, codec.rounds + 1):
        o, pf, _ = evaluate(depth)
        report["depth_curve"][depth] = {
            "overall": o, "per_family_ink_f1": {k: v["ink_f1"] for k, v in pf.items()}}
        print(f"depth {depth:2d}/{codec.rounds} ({depth*codec.slots:3d} codes)  "
              f"biterr {o['bit_error']:.5f}  inkF1 {o['ink_f1']:.4f}", flush=True)

    print(f"\n=== FULL DEPTH ({codec.code_count} codes) ===")
    print(json.dumps(overall, indent=2))
    for nm, v in per_family.items():
        print(f"  {nm:5s} pages={v['pages']:5d} ink={v['ink_fraction']:.4f} "
              f"biterr={v['bit_error']:.5f} (blank {v['blank_baseline_bit_error']:.4f}) "
              f"inkP={v['ink_precision']:.4f} inkR={v['ink_recall']:.4f} "
              f"F1={v['ink_f1']:.4f}")
    print("\n=== UTILIZATION (a result, not a guard) ===")
    print(json.dumps(report["utilization"], indent=2))

    json.dump(report, open(args.out, "w"), indent=2)
    ckpt = args.out.replace(".json", ".pt")
    torch.save({"model": codec.state_dict(), "config": block}, ckpt)
    print(f"\nwrote {args.out} and {ckpt}")


if __name__ == "__main__":
    main()
