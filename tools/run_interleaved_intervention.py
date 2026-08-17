# run_interleaved_intervention.py -- the eval-time causal test of cross-modal MTP tau.
#
#   uv run python tools/run_interleaved_intervention.py \
#       --checkpoint logs/<run>/state_step002000.pt \
#       --config configs/interleaved-mtp.json \
#       --pairs /path/pairs_200k_v2.npz \
#       --out evidence/interleaved_intervention.json
#
# Runs, for BOTH directions (image->text and text->image) and all three arms (intact,
# ablated, mismatched), the SAME rows at the SAME geometry, and reports per-slot MTP
# CE at anchors inside the measured block, paired per row across arms.
#
# The reporting bar (project standing rule): a flat result is a FAILED experiment, not
# a null. So this tool always reports, alongside the effect, the MINIMUM DETECTABLE
# EFFECT of the setup it just ran -- the paired-difference standard error times 1.96,
# i.e. the smallest nats/token shift this many rows at this noise level could have
# resolved. If the effect is inside it, the honest statement is "this setup could not
# have seen an effect smaller than X", not "there is no effect".

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.terminal_host import terminal_host_array  # noqa: E402
import interleaved_format as ilf
import interleaved_eval as ile
from interleaved_eval import ARMS, DIRECTIONS


def load_model(config_path, checkpoint, device):
    from pgptlformer import PGPT_Lformer
    with open(config_path) as f:
        cfg = json.load(f)
    model_cfg = cfg["model_config"]
    model = PGPT_Lformer(model_cfg)
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    sd = ck["model"] if "model" in ck else ck
    # torch.compile wraps the module; the saved keys carry its prefix.
    sd = {k.replace("_orig_mod.", ""): v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        print(f"state_dict: {len(missing)} missing, {len(unexpected)} unexpected")
        if missing:
            print("  missing[:5]:", missing[:5])
    model.to(device).eval()
    return model, cfg


@torch.no_grad()
def score(model, tokens, anchors, device, batch, pad_id, autocast, spec):
    """-> (mtp_ce [R, A, K], main_ce [R, A]) as float64 numpy, averaged over nothing."""
    R, T = tokens.shape
    K = model.mtp_head.depth
    enc_row = torch.from_numpy(ilf.null_encoder_row(spec).astype(np.int64))
    out_mtp = np.zeros((R, anchors.shape[1], K), dtype=np.float64)
    out_main = np.zeros((R, anchors.shape[1]), dtype=np.float64)
    for s in range(0, R, batch):
        e = min(s + batch, R)
        y = torch.from_numpy(tokens[s:e]).to(device)
        x = enc_row[None, :].expand(e - s, -1).contiguous().to(device)
        din = torch.roll(y, shifts=1, dims=1)
        din[:, 0] = pad_id
        enc_pad = (x != pad_id)
        dec_pad = (din != pad_id)
        a = torch.from_numpy(anchors[s:e]).to(device)
        with autocast:
            h, kvs = ile.trunk_forward(model, x, din, enc_pad, dec_pad)
            ce, valid = ile.mtp_anchor_ce(model.mtp_head, h, din, y, dec_pad, kvs,
                                          model.what_the_embedder_doin,
                                          model.tokenpicker_head, a)
            # the trunk's own next-token CE at the same anchors: the k=0 reference the
            # MTP slots are supposed to extend. free -- the hidden states are right here.
            logits = model.tokenpicker_head(h)
            logits = (30 * torch.tanh(logits / 30)).float()
            main = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction='none'
            ).view(y.shape).gather(1, a)
        assert bool(valid.all()), "an anchor's target left the measured block"
        out_mtp[s:e] = terminal_host_array(ce.double())
        out_main[s:e] = terminal_host_array(main.double())
    return out_mtp, out_main


def paired_stats(a, b):
    """a, b: [R] per-row means. returns the paired difference b-a, its 95% CI half
    width, and the minimum detectable effect at 80% power (2.8 * se)."""
    d = np.asarray(b) - np.asarray(a)
    n = d.size
    se = d.std(ddof=1) / np.sqrt(n)
    return {"mean": float(d.mean()), "se": float(se), "n": int(n),
            "ci95": float(1.96 * se), "mde80": float(2.80 * se)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--stream_npz", default="",
                    help="the packed stream the model trained on. optional, but when "
                         "given its recorded StreamSpec is checked against the one "
                         "derived from --pairs.")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", type=int, default=512)
    ap.add_argument("--anchors", type=int, default=48)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--min_chars", type=int, default=72,
                    help="target documents must have a text block this long so the "
                         "measured text block can hold --anchors anchors")
    ap.add_argument("--seed", type=int, default=20260725)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    device = args.device
    model, cfg = load_model(args.config, args.checkpoint, device)
    T = cfg["sequence_length"]
    pad_id = cfg["model_config"]["pad_token_id"]
    K = model.mtp_head.depth
    autocast = torch.amp.autocast(device_type=torch.device(device).type,
                                  dtype=torch.bfloat16,
                                  enabled=(torch.device(device).type == "cuda"))

    src = np.load(args.pairs)
    enc, img = src["enc_tokens"], src["img_tokens"]
    # the stream spec is a property of the CORPUS. read it off the same npz the eval
    # rows are built from, and cross-check it against the packed stream if one was
    # given, rather than assuming any particular image length or id range.
    spec = ilf.derive_spec(enc, img, pad_id, cfg["model_config"]["eos_token_id"])
    if args.stream_npz:
        packed = ilf.StreamSpec.from_json(np.load(args.stream_npz)["stream_spec"])
        assert packed == spec, (
            f"the model was trained on a stream built with {packed}\nbut these pairs "
            f"derive {spec}. the intervention would be off-distribution.")
    print(f"stream spec: {spec.to_json()}")
    # VAL DOCUMENTS ONLY. the model trained on the train half of this same corpus; an
    # intervention measured on documents it memorised would be measuring the memory.
    val = np.nonzero(np.asarray(src["split"]).astype(bool))[0]
    n_chars = (enc[val] != spec.pad_id).sum(1)
    val = val[n_chars >= args.min_chars]
    rng = np.random.default_rng(args.seed)
    val = val[rng.permutation(val.size)]
    R = min(args.rows, val.size // 3)
    targets = val[:R]
    fillers = val[R:R + 2 * R].reshape(R, 2)
    print(f"{R} target documents (val split, >={args.min_chars} chars), 2 fillers each")

    report = {"checkpoint": args.checkpoint, "config": args.config, "rows": int(R),
              "anchors": int(args.anchors), "depth": int(K), "seq_len": int(T),
              "directions": {}}

    # WINDOW 96: the same post-switch span in both directions, which is the only way
    # "order-invariant at matched distance" can be measured when one modality's block
    # is 481 tokens and the other's is ~90. WINDOW 0: the whole measured block, which
    # for the image direction reaches 480 tokens past the switch. Both are reported;
    # the matched one is the claim, the full one says whether it decays.
    for window in (96, 0):
        wk = f"window{window}" if window else "wholeblock"
        report["directions"][wk] = {}
        for direction in DIRECTIONS:
            rows, meta = ile.build_eval_rows(enc, img, targets, fillers, direction, T,
                                             spec, seed=args.seed)
            keep = meta["kept"]
            spans = rows["intact"][1]
            # every arm shares the geometry; assert it rather than assume it, once.
            for arm in ARMS:
                assert np.array_equal(rows[arm][1], spans), f"{arm} moved the measured block"
            anchors = ile.anchor_grid(spans, args.anchors, K, window=window)
            per_arm = {}
            for arm in ARMS:
                mtp, main = score(model, rows[arm][0], anchors, device, args.batch,
                                  pad_id, autocast, spec)
                per_arm[arm] = {"mtp": mtp[keep], "main": main[keep]}
                print(f"  [{wk}] {direction:14s} {arm:11s} main {main[keep].mean():.4f}  "
                      + "  ".join(f"k{k+1} {mtp[keep][:, :, k].mean():.4f}" for k in range(K)))

            d = {"n_rows": int(keep.sum()),
                 "distance_donor_to_measured": 0,
                 "anchor_span": [int(np.median(anchors[keep, 0] - spans[keep, 0])),
                                 int(np.median(anchors[keep, -1] - spans[keep, 0]))],
                 "measured_block_len": int(np.median(spans[keep, 1] - spans[keep, 0])),
                 "absolute": {arm: {"main": float(per_arm[arm]["main"].mean()),
                                    "mtp_per_slot": [float(per_arm[arm]["mtp"][:, :, k].mean())
                                                     for k in range(K)]}
                              for arm in ARMS},
                 "contrasts": {}}
            for arm in ("ablated", "mismatched"):
                c = {"main": paired_stats(per_arm["intact"]["main"].mean(1),
                                          per_arm[arm]["main"].mean(1))}
                for k in range(K):
                    c[f"k{k+1}"] = paired_stats(per_arm["intact"]["mtp"][:, :, k].mean(1),
                                                per_arm[arm]["mtp"][:, :, k].mean(1))
                d["contrasts"][f"{arm}_minus_intact"] = c
            # the arm that separates "saw more tokens" from "saw THIS document's other
            # modality": mismatched vs ablated. if this is zero, real-but-wrong content
            # is worth exactly as much as noise.
            c = {}
            for k in range(K):
                c[f"k{k+1}"] = paired_stats(per_arm["mismatched"]["mtp"][:, :, k].mean(1),
                                            per_arm["ablated"]["mtp"][:, :, k].mean(1))
            c["main"] = paired_stats(per_arm["mismatched"]["main"].mean(1),
                                     per_arm["ablated"]["main"].mean(1))
            d["contrasts"]["ablated_minus_mismatched"] = c
            report["directions"][wk][direction] = d

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"wrote {args.out}")

    print("\n--- effect (nats/token; a POSITIVE ablated/mismatched-minus-intact means "
          "the arm is WORSE than intact, i.e. transfer) ---")
    for wk, block in report["directions"].items():
        for direction, d in block.items():
            print(f"[{wk}] {direction}  (n={d['n_rows']}, anchors at +{d['anchor_span'][0]}"
                  f"..+{d['anchor_span'][1]} past the switch):")
            for name, c in d["contrasts"].items():
                for k in ["main"] + [f"k{i+1}" for i in range(K)]:
                    s = c[k]
                    flag = "*" if abs(s["mean"]) > s["ci95"] else " "
                    print(f"  {name:26s} {k:5s} {s['mean']:+.4f} +/-{s['ci95']:.4f} {flag}"
                          f"   mde80 {s['mde80']:.4f}")


if __name__ == "__main__":
    main()
