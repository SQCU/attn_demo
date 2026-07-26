#!/usr/bin/env python
# measure_tau.py -- run the position-resolved tau measurement over a trained checkpoint.
#
# THE HYPOTHESIS THIS EXISTS TO FALSIFY (DeepSeek-v3/v4 joint multi-token-prediction
# pretraining), stated so that it can lose:
#
#     later tokens within a long rollout have better tau than earlier tokens, because a
#     good policy's rollout gets to look at more and more self-coordination along the
#     sequence causal dimension through the attention projections through the residual
#     stream.
#
# in this codebase tau IS the lookahead offset k: the MTP head predicts t+1..t+K from
# anchor t. so the claim is about how prediction quality at a given k varies with the
# ANCHOR'S POSITION in the sequence.
#
# CONFIRMING SIGNATURE (all three, not any one):
#   (a) CE decreasing / accuracy increasing with anchor position, and
#   (b) the slope STEEPENING with tau -- if the mechanism is accumulated self-coordination
#       in the residual stream, it must help distant predictions MORE than adjacent ones,
#       and
#   (c) the tau-dependence in (b) not reproduced by the trunk's own main-loss slope.
#
# FALSIFYING:
#   * a flat slope; or
#   * a slope that is the SAME at every tau. that is the generic "later positions are
#     easier" effect -- more context helps the very next token too -- and it is not the
#     claim. this is why (b) carries the weight and not (a).
#   * a slope the control explains. the trunk's own per-token CE is measured on the same
#     bins in the same pass (TauProbe.observe_main) and on BOTH arms. if main CE falls
#     with position at the same relative rate, the MTP slope is a property of the data and
#     the trunk, not of the MTP mechanism.
#   * a slope that lives in the tail. anchors near the end of the sequence have targets
#     t+k that fall past it; mtp_head clamps the gather index for static shapes and then
#     kills the cell, so nothing fabricated is ever scored -- but in the last bins the
#     surviving anchor SET differs per slot, so the "common" population (anchors all K of
#     whose targets are valid) is the one a cross-tau comparison may be read off. both are
#     emitted and the report shows both.
#
# WHY THIS IS AN EVAL PASS AND NOT A TRAINING HOOK. the control needs the trunk's
# [B, T, V] logits and its decoder targets. under the SRVQ tokenizer the decoder targets
# do not exist until forward_t5 has run the codec and argmaxed it, and they are never
# returned to the trainer -- a training-loop control would have to widen pgptlformer's
# return arity. an eval pass rebuilds the codec stream itself, measures both arms on
# IDENTICAL batches at identical model states, and costs the training loop exactly zero
# rather than nearly zero. it also gets far more anchors per bin than a sampled training
# step does, which is what the sensitivity statement in analyze_grad_groups --tau needs.
#
# usage:
#   uv run python measure_tau.py --config_file configs/tinystories-img-srvq-mtp.json \
#       --ckpt logs/<run>/state_step002000.pt --out tau_mtp.npz --batches 40
#   uv run python analyze_grad_groups.py --tau tau_base.npz tau_mtp.npz

import argparse
import os
import sys

import torch

import mtp_instrumentation as mi
import pgptlformer


def _strip_compile_prefix(sd):
    """torch.compile wraps the module, so a checkpoint from a compiled run has every key
    prefixed with `_orig_mod.`. loading it into an uncompiled model is otherwise a wall of
    "unexpected key" and an untrained model that looks trained."""
    if not any(k.startswith("_orig_mod.") for k in sd):
        return sd
    return {k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k: v
            for k, v in sd.items()}


def build_model(config_file, ckpt, device):
    from loader import load_config
    args = load_config(["--config_file", config_file])
    cfg = dict(args.model_config)
    # loader injects this before construction; LossBundle.total() reads it off the model.
    cfg["z_loss_coefficient"] = args.z_loss_coefficient if args.use_z_loss else 0.0
    model = pgptlformer.PGPT_Lformer(cfg)
    if ckpt:
        blob = torch.load(ckpt, map_location="cpu", weights_only=False)
        sd = blob["model"] if isinstance(blob, dict) and "model" in blob else blob
        missing, unexpected = model.load_state_dict(_strip_compile_prefix(sd), strict=False)
        # the head's rotary/slot-weight buffers are persistent=False and are rebuilt at
        # construction; anything else missing means the checkpoint does not match the
        # config and the measurement would be of an untrained tensor.
        hard = [k for k in missing
                if not k.endswith(("cos_table", "sin_table", "slot_weights"))]
        assert not hard and not unexpected, \
            f"checkpoint does not match the config.\n  missing: {hard}\n  unexpected: {unexpected}"
        step = blob.get("step") if isinstance(blob, dict) else None
    else:
        step = -1        # an UNTRAINED model. legitimate as a null: the hypothesis is
        # about what a trained policy accumulates, so a random-init run of this same
        # measurement is the floor any claimed slope has to clear.
    return args, cfg, model.to(device).eval(), step


def srvq_stream_labels(codec, seq_len, device):
    """the SRVQ decoder stream's own geometry as two [T] label vectors.

    THIS IS A CONFOUND CONTROL, and for this tokenizer it is not an optional one. the
    decoder row is `rounds x slots` residual-VQ codes laid out ROUND-MAJOR:
    targets[i] = code i = round i//slots, slot i%slots. so "position in the sequence" and
    "which residual round" are the same axis up to a bin edge, and a position slope could
    be nothing but "later rounds are cheaper to predict because they are refinements of
    an already-committed prefix" -- a property of the residual quantizer, not of anything
    accumulating in the residual STREAM.

    binning the same reduction against round (and against slot-within-round, which is
    NON-monotonic in position and therefore cannot carry a position effect at all) says
    which one it is. it is also the first non-default labeling, so it exercises the
    generic label path on real shapes.

    positions past the code region (the eos and the padding) go to the last bin and are
    excluded by the validity mask anyway."""
    pos = torch.arange(seq_len, device=device, dtype=torch.int64)
    code = pos.clamp(max=codec.code_count - 1)      # targets[i] is code i
    return {"srvq_round": (code // codec.slots).clamp(0, codec.rounds - 1),
            "srvq_slot": (code % codec.slots).clamp(0, codec.slots - 1)}


def measure(config_file, ckpt, out_path, batches=40, device="cuda", n_bins=None,
            split="val", batch_size=None, seed=1234, record_every=1, srvq_labels=False):
    args, cfg, model, step = build_model(config_file, ckpt, device)
    T = cfg["training_seqlen"]
    pad = cfg["pad_token_id"]
    eos = cfg["eos_token_id"]
    is_srvq = model.srvq_codec is not None
    B = int(batch_size or args.device_batch_size)
    n_bins = int(n_bins or mi.TAU_DEFAULT_BINS)

    from paired_loader import PairedT5DataLoader
    assert args.data_format == "paired_npz", \
        f"measure_tau speaks the paired/srvq path; this config is {args.data_format}"
    loader = PairedT5DataLoader(args.input_npz, B, T, 0, 1, pad, split=split,
                                raster_mode=is_srvq)

    depth = model.mtp_head.depth if model.mtp_head is not None else 1
    labelings = [mi.TauLabeling(mi.TAU_POSITION, n_bins, "anchor")]
    stream_labels = None
    if srvq_labels:
        assert is_srvq, "--srvq_labels needs an srvq config"
        c = model.srvq_codec
        labelings += [mi.TauLabeling("srvq_round", c.rounds, "anchor"),
                      mi.TauLabeling("srvq_slot", c.slots, "anchor")]
        stream_labels = srvq_stream_labels(c, T, device)
    probe = mi.TauProbe(depth=depth, seq_len=T, device=device, out_path=out_path,
                        labelings=labelings, every=record_every, pad_token_id=pad)
    if model.mtp_head is not None:
        model.mtp_head.tau_probe = probe

    dev = torch.device(device)
    ctx = torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16,
                             enabled=(dev.type == "cuda"))
    torch.manual_seed(seed)          # the anchor subsample is random per batch, on purpose
    with torch.no_grad():
        for i in range(batches):
            enc, img = loader.next_batch()
            enc = enc.to(dev)
            if stream_labels is not None:
                B_ = enc.size(0)
                probe.set_labels({k: v[None, :].expand(B_, T)
                                  for k, v in stream_labels.items()})
            with ctx:
                if is_srvq:
                    import srvq
                    bits = srvq.unpack_image_tokens(img.to(dev))
                    # active_codes=None is FULL DEPTH deliberately. training draws a
                    # presence prefix from a curriculum; a measurement that redrew it
                    # would put a random per-sequence truncation on the position axis,
                    # which is a position-dependent difficulty confound invented by the
                    # instrument. every measured row is the codec's full 320-code stream.
                    out = model.srvq_codec(bits, active_codes=None)
                    targets, dec_in = model.srvq_codec.build_decoder_stream(
                        out.code_tokens, seq_len=T, pad_token_id=pad, eos_token_id=eos,
                        active_codes=None)
                else:
                    targets = torch.nn.functional.pad(
                        img.to(dev), (0, T - img.size(1)), value=pad)[:, :T]
                    dec_in = torch.roll(targets, 1, dims=1)
                    dec_in[:, 0] = pad
                # srvq_bits is deliberately NOT passed: the codec stream was built above
                # so that `targets` is in hand for the control. forward_t5 then takes the
                # plain paired path over exactly those ids.
                logits, _bundle, _ = model.forward_t5(
                    enc, dec_in, targets,
                    encoder_padding_mask=(enc != pad),
                    decoder_padding_mask=(dec_in != pad),
                    return_logits=True)
            probe.observe_main(logits.float(), targets)
            probe.record(i, meta={"ckpt_step": int(step if step is not None else -1)})
    probe.close()
    return probe.out_path


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config_file", required=True)
    p.add_argument("--ckpt", default="", help="state_stepNNNNNN.pt; empty = untrained (the null)")
    p.add_argument("--out", required=True, help="tau npz to write")
    p.add_argument("--batches", type=int, default=40)
    p.add_argument("--batch_size", type=int, default=0)
    p.add_argument("--bins", type=int, default=0, help=f"position bins (default {mi.TAU_DEFAULT_BINS})")
    p.add_argument("--record_every", type=int, default=1,
                   help="batches accumulated per emitted record. 1 = one record per batch, "
                        "which is what the bootstrap over records needs")
    p.add_argument("--split", default="val", choices=("train", "val"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--srvq_labels", action="store_true",
                   help="also bin against the SRVQ stream's own geometry (residual round, "
                        "slot within round). the confound control for this tokenizer: "
                        "position and round are the same axis, and slot is not")
    p.add_argument("--seed", type=int, default=1234)
    a = p.parse_args(argv)
    path = measure(a.config_file, a.ckpt, a.out, batches=a.batches, device=a.device,
                   n_bins=a.bins or None, split=a.split,
                   batch_size=a.batch_size or None, seed=a.seed,
                   record_every=a.record_every, srvq_labels=a.srvq_labels)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
