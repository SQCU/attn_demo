# measure_tau.py -- drive the position/label-resolved tau measurement over a checkpoint.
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
# [B, T, V] logits and its decoder targets. when the decoder targets are built INSIDE
# forward_t5 (any learned tokenizer does this: the target stream is an argmax over the
# model's own codec, recomputed every step) they are never returned to the trainer, so a
# training-loop control would have to widen pgptlformer's return arity. an eval pass is
# handed the targets directly, measures both arms on IDENTICAL batches at identical model
# states, and costs the training loop exactly zero rather than nearly zero. it also gets
# far more anchors per bin than a sampled training step does, which is what the
# sensitivity statement in analyze_grad_groups --tau needs.
#
# ---------------------------------------------------------------------------------
# THIS MODULE IS DELIBERATELY REPRESENTATION-AGNOSTIC AND HAS NO DATA LOADER.
#
# it used to build its own batches: unpack 1-bit raster pages into 480 image tokens at
# ids 256..511, run the codec, and read the residual-VQ round/slot geometry off the
# resulting stream as a confound label. that entire pipeline is retired, and a runner
# that names a token packing is a runner that has to be rewritten every time the data
# specification moves. so the seam is a BATCH ITERATOR the caller supplies, and nothing
# in this file knows what a token means:
#
#     for batch in batches:      # each an iterate_batches()-shaped TauBatch
#         ...
#
# WHAT A NEW PIPELINE MUST SUPPLY (this is the whole contract):
#   enc_ids     [B, S] int64   encoder input ids
#   dec_in      [B, T] int64   decoder input ids -- targets rolled right by one with a
#                              pad rolled in at position 0. mtp_head._select_anchors
#                              DEPENDS on position 0 being the rolled-in pad (it forces
#                              anchors >= 1 so no attention row is fully masked), and
#                              padding must be TRAILING-ONLY.
#   targets     [B, T] int64   the decoder targets. must be the ids the main CE is taken
#                              against -- if a codec builds them, build them here, before
#                              the forward, and pass them in.
#   labels      {name: [B, T] int64} or None
#                              the binning axes beyond position, ALREADY reduced to bin
#                              ids in [0, n_bins). out-of-range (including the -1 that
#                              means "tail / padding / not applicable") is routed to an
#                              overflow cell and never enters a bin -- see TauLabeling.
#                              position is synthesized by the probe and must NOT appear.
#
# T is whatever the config's training_seqlen is; the probe is built from that and from
# the head's depth. no other shape is assumed anywhere in this file.

import json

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
    """(hyperparameters, model_config, model, checkpoint step). representation-agnostic:
    it reads a config and a state dict and nothing about what the tokens are."""
    with open(config_file) as handle:
        settings = json.load(handle)
    cfg = dict(settings.get("model_config", settings))
    if "sequence_length" in settings:
        cfg["training_seqlen"] = int(settings["sequence_length"])
    cfg["z_loss_coefficient"] = (
        float(settings.get("z_loss_coefficient", 0.0))
        if settings.get("use_z_loss", False)
        else 0.0
    )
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
        # measurement is the floor any claimed slope has to clear. note that a zero-init
        # unembed makes every record identical and the analysis reports DEGENERATE rather
        # than a verdict -- which is the correct reading of an untrained arm.
    return settings, cfg, model.to(device).eval(), step


def build_probe(model, cfg, device, out_path, n_bins=None, labelings=None,
                record_every=1):
    """a TauProbe sized for this model, attached to its head if it has one.

    the BASE arm has no head; the probe is still built and still records, because
    observe_main -- the control the position slope needs -- is what the base arm
    contributes and it is driven from outside the model either way."""
    T = cfg["training_seqlen"]
    depth = model.mtp_head.depth if model.mtp_head is not None else 1
    if labelings is None:
        labelings = mi.default_tau_labelings(int(n_bins or mi.TAU_DEFAULT_BINS))
    probe = mi.TauProbe(depth=depth, seq_len=T, device=device, out_path=out_path,
                        labelings=labelings, every=record_every,
                        pad_token_id=cfg["pad_token_id"])
    if model.mtp_head is not None:
        model.mtp_head.tau_probe = probe
    return probe


def run_probe(model, batches, probe, cfg, device="cuda", seed=1234, meta=None):
    """drive `probe` over an iterable of batches. ONE record per batch by default, which
    is what the analysis' per-record error bar and sensitivity statement are built on --
    one batch is one independent draw of sequences.

    each batch is a mapping with keys `enc_ids`, `dec_in`, `targets` and optionally
    `labels` (see the contract at the top of this file). they are moved to `device` here
    so a caller may hand over cpu tensors.

    nothing in the loop reads a tensor value on the host, branches on one, or
    synchronizes: the probe accumulates on device and drains through one pinned transfer
    per record."""
    pad = cfg["pad_token_id"]
    dev = torch.device(device)
    ctx = torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16,
                             enabled=(dev.type == "cuda"))
    # the anchor subsample is redrawn per batch on purpose -- that is what makes the bins
    # fill uniformly -- so the seed is set once and the draw is reproducible per run.
    torch.manual_seed(seed)
    n = 0
    with torch.no_grad():
        for i, batch in enumerate(batches):
            enc = batch["enc_ids"].to(dev)
            dec_in = batch["dec_in"].to(dev)
            targets = batch["targets"].to(dev)
            if batch.get("labels"):
                probe.set_labels({k: v.to(dev) for k, v in batch["labels"].items()})
            with ctx:
                logits, _bundle, _ = model.forward_t5(
                    enc, dec_in, targets,
                    encoder_padding_mask=(enc != pad),
                    decoder_padding_mask=(dec_in != pad),
                    return_logits=True)
            probe.observe_main(logits.float(), targets)
            probe.record(i, meta=meta)
            n += 1
    probe.close()
    return n
