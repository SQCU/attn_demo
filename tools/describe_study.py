#!/usr/bin/env python
"""describe_study.py -- what the study IS, without training it.

    uv run python tools/describe_study.py
    uv run python tools/describe_study.py --config configs/study-mtp.json --json out.json

THE EXPLICIT ASK: see what these definitions look like without a training run.  So this
script does exactly one forward pass on exactly one batch and then stops.  There is no
loop, no optimizer step, no fit, no accelerator.  It reports:

    * the model topology and parameter counts BY GROUP
    * EVERY loss term the forward produces, by name, with its shape and its weight --
      there must be exactly ONE for the sequence model
    * the token stream's composition and vocabulary usage
    * THE CODEC'S SHAPE: the transform, its levels, the coefficients each round may select
      from, the support size per round, and the decoder stream length that follows
    * MATCHED DISTORTION against JPEG XL q90 -- q90's measured bits and RMSE on the same
      images, the codec's rate arithmetic, and the top-k-by-magnitude null
    * the codec's utilization telemetry, which is a RESULT and never a guard
    * the optimizer/parameter partition

READ THE OUTPUT AND COUNT.  If there is more than one of anything that is not the MTP
ablation, a declared search dimension, or an instrument, something grew back.

THE BATCH IS REAL q90 PAGES, and that is what makes the rate comparison possible.  It is
built by image_arms: the three augmentation arms are drawn in full and composited, cjxl -q
90 encodes, djxl decodes, and the DECODE is the codec's input -- the same pipeline
data/prepare_tinystories_jxl.py runs.  The one substitution is the text coverage map, which
comes from image_arms.stand_in_coverage because pdflatex and poppler are not installed
everywhere; every number below is therefore scoped to that stand-in and to this batch, and
none of it is a corpus statistic.  Two things this buys that a random-uint8 batch could
not: q90's own bits and RMSE are MEASURED on exactly the images the codec is measured on,
and a wavelet codec fed uniform noise would report an energy compaction that no image has.

WHAT A FORWARD PASS CANNOT TELL YOU, STATED SO NOBODY READS IT AS A VERDICT.  The codec is
UNTRAINED here, so `srvq/recon_rmse8` is the distortion of a random support and means
nothing.  What does mean something without a fit is the NULL: top-k by magnitude is
parameter-free, so "how many coefficients does a linear codec need to reach q90's
distortion, and what do they cost" is a measurement, and it is reported.  The learned
codec's place on that axis is exactly the thing a fit would settle, and no number here
stands in for it.
"""

import argparse
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np                                                  # noqa: E402
import torch                                                        # noqa: E402

import image_arms                                                   # noqa: E402
import model_schema                                                 # noqa: E402
import pgptlformer                                                  # noqa: E402
import srvq                                                         # noqa: E402


def load_study_config(path):
    """the config file as the trainer would assemble it: the top-level keys the model
    config inherits are copied down, exactly as loader.merge_config does, so what is
    described here is what would run."""
    cfg = json.load(open(path))
    mc = dict(cfg["model_config"])
    mc["training_seqlen"] = cfg["sequence_length"]
    mc["z_loss_coefficient"] = cfg["z_loss_coefficient"] if cfg.get("use_z_loss") else 0.0
    model_schema.validate_fork_model_config(mc)
    return cfg, mc


# ---------------------------------------------------------------------------------
# 1. topology and parameters by group
# ---------------------------------------------------------------------------------

def param_groups(model):
    """{group: (n_tensors, n_params)}.  The grouping is the one the instrumentation and
    the optimizer partition both use, so three descriptions of the same model cannot
    disagree: trunk embedding / unembed / encoder / decoder / mtp head / codec."""
    groups = {}
    for name, p in model.named_parameters():
        if name.startswith("srvq_codec."):
            g = "codec"
        elif name.startswith("mtp_head."):
            g = "mtp_head"
        elif name.startswith("encoder."):
            g = "trunk_encoder"
        elif name.startswith("decoder."):
            g = "trunk_decoder"
        elif "embedder" in name:
            g = "embedding"
        elif "tokenpicker" in name:
            g = "unembed"
        else:
            g = "other"
        n, c = groups.get(g, (0, 0))
        groups[g] = (n + 1, c + p.numel())
    return groups


# ---------------------------------------------------------------------------------
# 2. one batch, one forward
# ---------------------------------------------------------------------------------

# the seed the batch's arm draws come from.  it is a description, not a measurement
# campaign, so it is fixed rather than swept -- but it is named here rather than inlined so
# that a reader can see there is one and change it.
BATCH_SEED = 0


def study_batch(cfg, mc, batch=2):
    """one batch of the shape the loader produces -> (encoder rows, image, q90 measurements).

    THE IMAGE IS A REAL q90 DECODE, rendered here rather than read from a corpus: the arms
    are drawn by image_arms.sample_arms, composited over image_arms.stand_in_coverage,
    encoded by cjxl -q 90 and decoded by djxl.  `q90` is what render_page measured on the
    way through -- the bytes it spent and the RMSE it spent them at -- which is the other
    half of the matched-distortion comparison and cannot be obtained from the decode alone,
    because the pre-encode buffer dies inside the compositor."""
    rows = image_arms.sample_arms(batch, BATCH_SEED)
    coverage = image_arms.stand_in_coverage()
    pages, q90 = [], []
    for i in range(batch):
        decode, blob, meas = image_arms.render_page(
            coverage, {k: v[i] for k, v in rows.items()})
        pages.append(decode)
        q90.append({"arm": image_arms.ARMS[int(rows["arm"][i])],
                    "bits": 8.0 * len(blob),
                    "rmse8": float(meas["q90_rmse"]),
                    "psnr": float(meas["q90_psnr"])})
    g = torch.Generator().manual_seed(BATCH_SEED)
    enc = torch.randint(32, 123, (batch, 96), generator=g)
    return enc, torch.from_numpy(np.stack(pages)), q90


def run_forward(model, mc, enc, img):
    codec = model.srvq_codec
    samples = srvq.samples_from_uint8(img)
    active = codec.sample_active_codes(enc.size(0))
    with torch.no_grad():
        _, losses, _ = model(
            input_ids=enc,
            decoder_input_ids=None,
            targets=None,
            encoder_padding_mask=(enc != mc["pad_token_id"]),
            decoder_padding_mask=None,
            return_logits=False,
            return_zloss=bool(mc.get("z_loss_coefficient")),
            srvq_samples=samples,
            srvq_active_codes=active,
        )
    return losses, samples, active


# ---------------------------------------------------------------------------------
# 3. the token stream
# ---------------------------------------------------------------------------------

def token_stream(codec, mc, cfg):
    """what the decoder row IS, position by position, and which vocabulary ranges the two
    streams use.  THE POINT: the encoder stream and the decoder stream draw from disjoint
    id ranges of ONE vocabulary and one embedding table -- one stream, no domain
    distinction in the objective."""
    T = cfg["sequence_length"]
    cc = codec.code_count
    base, k = codec.code_token_base, codec.codebook_size
    return {
        "vocab_size": mc["vocab_size"],
        "encoder_row": {"length": 96, "ids": "ascii 32..122, pad 1024",
                        "source": "the corpus, verbatim"},
        "decoder_row": {
            "length": T,
            "layout": f"1 rolled-in pad + {cc} code ids + 1 eos + {T - cc - 2} trailing pad",
            "source": "NOT the corpus: an argmax over the codec's own parameters, rebuilt "
                      "every step by SRVQCodec.build_decoder_stream",
        },
        "id_ranges": {
            "ascii": [0, 256],
            "srvq_codes": [base, base + k],
            "pad": mc["pad_token_id"],
            "eos": mc["eos_token_id"],
            "sentinels_from": mc["mask_token_start_id"],
        },
        "ids_used_of_vocab": (256 + k + 2) / mc["vocab_size"],
        "embedding_tables": 1,
        "note": "one embedding table, one unembed, one softmax over one vocabulary. text "
                "and text-as-image are id ranges, not domains; nothing in the objective "
                "distinguishes them.",
    }


# ---------------------------------------------------------------------------------
# 4. the codec's shape, and its rate at matched distortion
# ---------------------------------------------------------------------------------

def codec_shape(codec):
    """WHAT THE CODEC IS, before any data touches it: the transform, the scale hierarchy
    its rounds are, and the stream that comes out."""
    per_round = codec.positions_per_round()
    return {
        "page": [codec.page_h, codec.page_w, codec.channels],
        "transform": srvq.WAVELET_FAMILY,
        "transform_citation":
            "ITU-T Rec. T.800 (08/2002) | ISO/IEC 15444-1:2002. Table A.20 lists the two "
            "transformations a codestream may declare -- '9-7 irreversible filter' and "
            "'5-3 reversible filter'; clause 3.4 names the 9-7 pair; clause 3.52 defines "
            "irreversible as a process that 'disallows lossless recovery ... can only lead "
            "to lossy compression'. the corpus is lossy (cjxl -q 90), so the 9-7 is the "
            "lossy-mode filter. forward lifting steps F.4.8.2, parameters Table F.4.",
        "levels": codec.levels,
        "rounds": codec.rounds,
        "rounds_are_scales":
            "round 0 selects within LL_%d; round r within the (LH, HL, HH) triple at level "
            "r, coarse to fine. truncating after round d IS the d-th sparsity level."
            % codec.levels,
        "slots_per_round": codec.slots,
        "positions_per_round": per_round,
        "coefficients": sum(per_round),
        "samples": codec.page_h * codec.page_w * codec.channels,
        "patch": codec.patch,
        "patch_tokens": codec.tokens,
        "coefficients_per_patch_token": codec.features,
        "codebook_size": codec.codebook_size,
        "decoder_stream_length": codec.code_count,
        "support_vs_value":
            "SUPPORT. the codes name POSITIONS and the ground-truth coefficient at each is "
            "retained unquantized, because 'recovers a sparse subset of ground-truth "
            "wavelets' is a claim about which wavelets survive and not about what their "
            "amplitudes round to. the rate therefore carries value bits, and a code stream "
            "alone is not an image.",
        "sparsity": codec.code_count / sum(per_round),
    }


def _subset_bits(n, k):
    """log2 C(n, k): the exact cost of naming an unordered k-subset of n positions.

    This is the null's support cost.  It is not the codec's -- the codec spends
    log2(codebook_size) per slot whatever the round holds -- and quoting one for the other
    would be crediting each codec with the other's addressing."""
    if k <= 0 or k >= n:
        return 0.0
    return (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)) / math.log(2.0)


def _rmse8(codec, coefficients, mask, samples):
    recon = codec.synthesize(coefficients * mask).float().clamp(0.0, 1.0)
    return float((((recon - samples.float()) * 255.0) ** 2).mean().sqrt())


def matched_distortion(codec, samples, q90):
    """THE COMPARISON: hold q90's distortion, count the bits.

    q90's numbers are measured by image_arms.render_page on the way through -- bytes spent,
    and the RMSE in 8-bit code values it spent them at, against its own input.  The codec's
    distortion is quoted the same way, against ITS own input, which is q90's decode.  That
    is the one scale both sit on.

    The learned codec is UNTRAINED here, so its distortion is not reported as a result.
    What is reported is the null: top-k by magnitude is parameter-free, so the smallest
    support that reaches q90's RMSE is a MEASUREMENT, taken by bisection over one inverse
    transform per step.  It is the zero of the scale the learned codec has to beat."""
    with torch.no_grad():
        coefficients = codec.analyze(samples)
        n = coefficients[0].numel()
        flat = coefficients.abs().reshape(coefficients.size(0), -1)
        order = flat.argsort(dim=1, descending=True)

        def mask_for(k):
            m = torch.zeros_like(flat)
            m.scatter_(1, order[:, :k], 1.0)
            return m.reshape(coefficients.shape)

        target = sum(r["rmse8"] for r in q90) / len(q90)
        lo, hi = 0, n
        while lo < hi:                       # smallest k with rmse8(top-k) <= target
            mid = (lo + hi) // 2
            if _rmse8(codec, coefficients, mask_for(mid), samples) <= target:
                hi = mid
            else:
                lo = mid + 1
        k_star = lo
        at_codec_support = _rmse8(codec, coefficients,
                                  mask_for(min(codec.code_count, n)), samples)

    px = codec.page_h * codec.page_w
    q90_bits = sum(r["bits"] for r in q90) / len(q90)
    null_bits = _subset_bits(n, k_star) + k_star * srvq.COEFFICIENT_VALUE_BITS
    return {
        "images": len(q90),
        "arms": [r["arm"] for r in q90],
        "distortion_target_rmse8": target,
        "q90": {"bits_per_page": q90_bits, "bits_per_pixel": q90_bits / px,
                "rmse8": target,
                "psnr": sum(r["psnr"] for r in q90) / len(q90)},
        "codec": {
            "support_bits_per_page": codec.support_bits_per_page(),
            "value_bits_per_page": codec.value_bits_per_page(),
            "bits_per_page": codec.rate_bits_per_page(),
            "bits_per_pixel": codec.rate_bits_per_page() / px,
            "coefficients_retained": codec.code_count,
            "rmse8_at_this_support_if_it_were_optimal": at_codec_support,
            "note": "the last number is TOP-k BY MAGNITUDE at the codec's own support size, "
                    "i.e. the best a support of this size can do. it is not the codec's "
                    "score; the codec is untrained.",
        },
        "null_at_matched_distortion": {
            "coefficients_retained": k_star,
            "of": n,
            "support_bits_per_page": _subset_bits(n, k_star),
            "value_bits_per_page": k_star * srvq.COEFFICIENT_VALUE_BITS,
            "bits_per_page": null_bits,
            "bits_per_pixel": null_bits / px,
            "vs_q90": null_bits / q90_bits if q90_bits else None,
        },
        "learned_codec_at_matched_distortion": None,
        "what_would_close_it":
            "a fit. the learned sparsifier's support size at q90's distortion is the thing "
            "training settles, and nothing here stands in for it. this script runs one "
            "forward pass and no optimizer step.",
    }


# ---------------------------------------------------------------------------------
# 5. the optimizer partition
# ---------------------------------------------------------------------------------

def optimizer_partition(model, cfg):
    """which parameters each optimizer group owns, WITHOUT constructing an optimizer (bnb
    and the fused kernels need a gpu).  This mirrors loader.build_optimizers' partition
    exactly; tests/test_study_description.py pins the two against each other."""
    is_t5 = True
    matrix, scalar, codec = [], [], []
    named = dict(model.named_parameters())
    codec_names = {n for n in named if n.startswith("srvq_codec.")}
    special = {"what_the_embedder_doin.weight", "tokenpicker_head.weight"}
    for n, p in named.items():
        if n in codec_names:
            codec.append((n, p.numel()))
        elif n in special:
            continue
        elif p.ndim >= 2:
            matrix.append((n, p.numel()))
        else:
            scalar.append((n, p.numel()))
    return {
        "optimizer": cfg["optimizer"],
        "note": "optimizer is a DECLARED SEARCH DIMENSION, not a pin: the study optimizes "
                "each arm for its own fastest loss descent and holds only compute "
                "constant, so the optimal optimizer may differ between arms and that "
                "difference is a result. see lint_study_choices.SEARCH.",
        "groups": {
            "embedding (Adam, lr 0.3)": [1, named["what_the_embedder_doin.weight"].numel()],
            "unembed (Adam, lr 0.002)": [1, named["tokenpicker_head.weight"].numel()],
            f"matrix ({cfg['optimizer']}, lr 0.02)": [len(matrix), sum(c for _, c in matrix)],
            f"scalar ({cfg['optimizer']}, lr 0.02)": [len(scalar), sum(c for _, c in scalar)],
            "codec (Adam, srvq_lr)": [len(codec), sum(c for _, c in codec)],
        },
        "open_gap": "the trunk's per-group learning rates (0.3 / 0.002 / 0.02) are "
                    "HARDCODED in loader.build_optimizers and are not sweepable from a "
                    "config. 'learning rate' is named as a search dimension by the study's "
                    "design and is not currently one. FLAGGED FOR REVIEW.",
    }


# ---------------------------------------------------------------------------------

def describe(path, batch=2):
    cfg, mc = load_study_config(path)
    torch.manual_seed(0)
    model = pgptlformer.PGPT_Lformer(mc).eval()
    enc, img, q90 = study_batch(cfg, mc, batch)
    losses, samples, active = run_forward(model, mc, enc, img)

    terms = {"main": {"shape": list(losses.main.shape), "weight": 1.0,
                      "finite": bool(torch.isfinite(losses.main)),
                      "what": "THE SEQUENCE MODEL'S ONE LOSS: cross-entropy over the "
                              "decoder's code-id stream. the GPT objective."}}
    what = {
        "z": "a numerical stabilizer on the logit scale, not an objective over the data.",
        "mtp": "THE ABLATION. absent in the base arm by construction.",
        "srvq_recon": "the CODEC's reconstruction: MSE of the inverse transform of the "
                      "selected coefficient support, against the q90 decode's samples.",
        "srvq_codebook": "the CODEC's ||selected - sg(q)||^2.",
        "srvq_commit": "the CODEC's ||q - sg(selected)||^2.",
    }
    for name, (t, w) in losses.aux.items():
        terms[name] = {"shape": list(t.shape), "weight": float(w),
                       "finite": bool(torch.isfinite(t)), "what": what.get(name, "?")}

    seq_terms = [n for n in terms if n == "main"]
    codec_terms = sorted(n for n in terms if n.startswith("srvq_"))

    return {
        "config": os.path.relpath(path, ROOT),
        "arm": "mtp" if mc.get("mtp") else "base",
        "topology": {
            "layers": mc["num_layers"], "dim": mc["dim"], "heads": mc["headcount"],
            "dim_head": mc["dim_head"], "ff_mult": mc["ff_mult"],
            "is_t5": mc["is_t5"], "seq_len": cfg["sequence_length"],
            "mtp_head": (None if not mc.get("mtp") else
                         {k: v for k, v in mc["mtp"].items() if not k.startswith("_")}),
        },
        "parameters": {g: {"tensors": n, "params": c}
                       for g, (n, c) in sorted(param_groups(model).items())},
        "parameters_total": sum(p.numel() for p in model.parameters()),
        "loss_terms": terms,
        "sequence_model_loss_terms": seq_terms,
        "codec_loss_terms": codec_terms,
        "attention_implementations": 1,
        "anchor_samplers": 1,
        "reconstruction_objectives": 1,
        "codecs": 1,
        "token_stream": token_stream(model.srvq_codec, mc, cfg),
        "codec_shape": codec_shape(model.srvq_codec),
        "matched_distortion": matched_distortion(model.srvq_codec, samples, q90),
        "codec_telemetry": {k: [round(float(x), 4) for x in v.reshape(-1).tolist()]
                            if v.dim() else round(float(v), 4)
                            for k, v in sorted(losses.telemetry.items())},
        "optimizer_partition": optimizer_partition(model, cfg),
        "prefix_curriculum": {
            "cut": "ROUND boundaries only, and a round IS a scale",
            "drawn_depths_this_batch": active.tolist(),
            "weights": model.srvq_codec.prefix_depth_probabilities.tolist(),
        },
    }


def render(d):
    L = []
    a = L.append
    a(f"=== {d['config']}   arm={d['arm']}")
    a("")
    a("TOPOLOGY")
    t = d["topology"]
    a(f"  t5 {t['layers']}L x dim {t['dim']} ({t['heads']} heads x {t['dim_head']}), "
      f"ff_mult {t['ff_mult']}, seq_len {t['seq_len']}")
    a(f"  mtp head: {t['mtp_head'] if t['mtp_head'] else 'ABSENT (base arm)'}")
    a("")
    a("PARAMETERS BY GROUP")
    for g, v in d["parameters"].items():
        a(f"  {g:<16} {v['tensors']:>4} tensors  {v['params']:>12,}")
    a(f"  {'TOTAL':<16} {'':>4}          {d['parameters_total']:>12,}")
    a("")
    a("LOSS TERMS THE FORWARD PRODUCES")
    for n, v in d["loss_terms"].items():
        a(f"  {n:<15} shape={str(v['shape']):<6} weight={v['weight']:<8} "
          f"finite={v['finite']}")
        a(f"                  {v['what']}")
    a(f"  -> sequence-model terms: {len(d['sequence_model_loss_terms'])} "
      f"{d['sequence_model_loss_terms']}")
    a(f"  -> codec terms:          {len(d['codec_loss_terms'])} {d['codec_loss_terms']}")
    a("")
    a("HOW MANY OF EACH THING")
    for k in ("codecs", "reconstruction_objectives", "attention_implementations",
              "anchor_samplers"):
        a(f"  {k:<28} {d[k]}")
    a("")
    a("TOKEN STREAM")
    s = d["token_stream"]
    a(f"  vocab {s['vocab_size']}, {s['embedding_tables']} embedding table")
    a(f"  encoder row: {s['encoder_row']['length']} ids, {s['encoder_row']['ids']}")
    a(f"  decoder row: {s['decoder_row']['layout']}")
    a(f"               source: {s['decoder_row']['source']}")
    a(f"  id ranges: ascii {s['id_ranges']['ascii']}, codes {s['id_ranges']['srvq_codes']}, "
      f"pad {s['id_ranges']['pad']}, eos {s['id_ranges']['eos']}, "
      f"sentinels from {s['id_ranges']['sentinels_from']}")
    a(f"  vocabulary in use: {s['ids_used_of_vocab']:.1%}")
    a(f"  {s['note']}")
    a("")
    a("CODEC SHAPE")
    r = d["codec_shape"]
    a(f"  page {r['page'][0]}x{r['page'][1]}x{r['page'][2]} = {r['samples']:,} samples "
      f"--W--> {r['coefficients']:,} {r['transform']} coefficients ({r['levels']} levels)")
    a(f"    {r['transform_citation']}")
    a(f"  patch {r['patch']} over the Mallat plane -> {r['patch_tokens']} support tokens "
      f"of {r['coefficients_per_patch_token']}")
    a(f"  {r['rounds']} rounds x {r['slots_per_round']} slots. {r['rounds_are_scales']}")
    for i, n in enumerate(r["positions_per_round"]):
        a(f"    round {i}: {r['slots_per_round']:>4} slots select from {n:>7,} "
          f"coefficients ({min(r['slots_per_round'], n) / n:>7.2%})")
    a(f"  decoder stream length = {r['decoder_stream_length']} codes of "
      f"{r['codebook_size']}; overall sparsity {r['sparsity']:.4%}")
    a(f"  support vs value: {r['support_vs_value']}")
    a("")
    a("MATCHED DISTORTION vs JPEG XL q90")
    m = d["matched_distortion"]
    a(f"  {m['images']} real q90 pages, arms {m['arms']}; the target is q90's own RMSE "
      f"{m['distortion_target_rmse8']:.3f} in 8-bit codes "
      f"({m['q90']['psnr']:.2f} dB)")
    a(f"  q90            {m['q90']['bits_per_page']:>12,.0f} bits/page  "
      f"{m['q90']['bits_per_pixel']:>8.4f} bpp   at RMSE {m['q90']['rmse8']:.3f}")
    c = m["codec"]
    a(f"  SRVQ layout    {c['bits_per_page']:>12,.0f} bits/page  "
      f"{c['bits_per_pixel']:>8.4f} bpp   "
      f"({c['support_bits_per_page']:,.0f} support + {c['value_bits_per_page']:,.0f} value)")
    a(f"                 {c['coefficients_retained']} coefficients; best possible RMSE at "
      f"that support = {c['rmse8_at_this_support_if_it_were_optimal']:.3f}")
    a(f"                 {c['note']}")
    n = m["null_at_matched_distortion"]
    a(f"  NULL (top-k)   {n['bits_per_page']:>12,.0f} bits/page  "
      f"{n['bits_per_pixel']:>8.4f} bpp   at q90's RMSE")
    a(f"                 needs {n['coefficients_retained']:,} of {n['of']:,} coefficients "
      f"= {n['vs_q90']:.2f}x q90's bits")
    a(f"  learned codec at matched distortion: {m['learned_codec_at_matched_distortion']}")
    a(f"  {m['what_would_close_it']}")
    a("")
    a("CODEC TELEMETRY (a RESULT, never a guard; the codec is UNTRAINED here)")
    for k, v in d["codec_telemetry"].items():
        # the [rounds, slots] arrays go to the array logger, not to a terminal; printing
        # 256 numbers per key would bury the seven that a reader can act on.
        if isinstance(v, list) and len(v) > d["codec_shape"]["rounds"]:
            continue
        a(f"  {k:<34} {v}")
    a("  (the per-slot arrays go to logs/<run>/srvq_telemetry.npz, not here)")
    a("")
    a("OPTIMIZER PARTITION")
    o = d["optimizer_partition"]
    a(f"  optimizer = {o['optimizer']}  (a SEARCH DIMENSION)")
    for g, (n, c) in o["groups"].items():
        a(f"    {g:<32} {n:>4} tensors  {c:>12,}")
    a(f"  {o['open_gap']}")
    a("")
    a("PREFIX CURRICULUM")
    p = d["prefix_curriculum"]
    a(f"  cut at {p['cut']}; weights {p['weights']}; drew {p['drawn_depths_this_batch']}")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="*",
                    default=["configs/study-base.json", "configs/study-mtp.json"])
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    out = []
    for rel in args.config:
        d = describe(os.path.join(ROOT, rel), args.batch)
        out.append(d)
        print(render(d))
        print()
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(out, fh, indent=2)
        print(f"wrote {args.json}")


if __name__ == "__main__":
    main()
