# interleaved_eval.py -- the eval-time intervention that turns the cross-modal MTP
# slope into a causal claim, and the per-anchor scorer it needs.
#
# ==================================================================================
# WHY THERE IS A SCORER HERE AT ALL
# ==================================================================================
# MTPBlockHead.forward() does two things this experiment cannot use:
#   * it CHOOSES its own anchors (a uniform random subsample of `num_anchors` valid
#     positions). The intervention needs anchors in ONE specific block of ~90 tokens
#     out of 1792, at fixed positions, identical across arms -- otherwise the arms
#     differ by their anchor draw as well as by the donor content.
#   * it returns a SCALAR (slot-weighted mean CE). The experiment needs per-anchor,
#     per-slot CE so it can pair rows across arms and report a real effect size and a
#     real noise floor.
# So `mtp_anchor_ce` below runs the head's own submodules -- its projections, its
# rotary tables, its masks, its slot embeddings, its shared unembed -- at anchors the
# caller supplies, and returns [B, A, K] before any reduction. It does NOT reimplement
# the head; it drives it. `tests/test_interleaved_format.py::test_scorer_matches_head`
# pins it against MTPBlockHead.forward with the head's own anchors, so any drift in
# mtp_head.py (which this agent does not own) fails the suite instead of quietly
# changing what the experiment measured.
#
# `trunk_forward` is the same argument one level up: pgptlformer.forward_t5 returns
# losses, not the decoder hidden states and the borrowed K/V that the head consumes.
#
# ==================================================================================
# THE INTERVENTION
# ==================================================================================
# Hold the MEASURED block byte-identical and vary only what its same-document
# other-modality DONOR block contained:
#
#   intact      donor = this document's true other-modality content
#   ablated     donor = i.i.d. uniform ids from the donor modality's range (present,
#               same length, well-formed at the id level, carries nothing)
#   mismatched  donor = ANOTHER document's block of the same modality, cut to exactly
#               the same length (present, well-formed, real, and about something else)
#
# `mismatched` is the arm that matters. It holds constant every explanation that is
# not "this document's other modality": context length, token count, modality
# pattern, block geometry, segment boundaries, id statistics, n-gram statistics.
# Predicted intact > mismatched > ablated. intact ~= mismatched falsifies transfer;
# so does mismatched ~= ablated with intact above both, which would say only "real
# tokens beat noise tokens" -- a modality-agnostic fluency effect.
#
# BOTH DIRECTIONS, MATCHED GEOMETRY:
#   image_to_text  segment order IMAGE_FIRST -> [donor image][measured text]
#   text_to_image  segment order TEXT_FIRST  -> [donor text][measured image]
# In both, the donor block ends at the token immediately before the measured block
# begins: donor->measured distance is 0 in both directions, which is what
# "order-invariant at matched distance" has to mean when the two modalities' blocks
# are not the same length.
#
# The measured segment is the LAST segment of a 3-segment sequence, so in both
# directions the model has ~1200 tokens of preceding context and the residual
# difference in total context between the directions (the 481-vs-~90 donor) is a
# small fraction of it. Within a direction the arms have IDENTICAL context length by
# construction, so the intervention contrast is exact; only the cross-direction
# comparison of absolute CE carries that residual, and it is reported as a difference
# of differences (arm effect per direction), which cancels it.
#
# JUDGEMENT CALL, worth reviewing: the donor is the SAME DOCUMENT's other modality,
# read as "segment A's image helps segment B's text" with A and B being the two
# modality blocks of one document. In this corpus the alternative reading -- a
# DIFFERENT document's segment -- has no mutual information to transfer at all (the
# documents are independent TinyStories snippets), so it can only ever return zero.
# That reading is nonetheless measured, for free, as the `mismatched` arm: mismatched
# IS "a different document's other modality, adjacent, at matched distance". If
# cross-document transfer existed, mismatched would beat ablated by more than noise.

import numpy as np
import torch
import torch.nn as nn

import interleaved_format as ilf
from interleaved_format import MOD_TEXT, MOD_IMAGE, ORDER_TEXT_FIRST, ORDER_IMAGE_FIRST

ARMS = ("intact", "ablated", "mismatched")
DIRECTIONS = ("image_to_text", "text_to_image")


# ==================================================================================
# driving the trunk and the head at chosen anchors
# ==================================================================================

def trunk_forward(model, input_ids, decoder_input_ids, encoder_padding_mask,
                  decoder_padding_mask):
    """the encoder+decoder stack of pgptlformer.forward_t5, stopping at the final
    decoder hidden states and keeping the borrow layers' K/V. Same call sequence, same
    norms, same masks -- forward_t5 simply has no return path for these."""
    from pgptlformer import create_attention_mask
    enc_mask = create_attention_mask(encoder_padding_mask, is_causal=False)
    h = model.what_the_embedder_doin(input_ids)
    h = nn.functional.rms_norm(h, (h.size(-1),))
    for block in model.encoder:
        h = block(h, attention_mask=enc_mask)
    enc_h = nn.functional.rms_norm(h, (h.size(-1),))

    dec_mask = create_attention_mask(decoder_padding_mask, is_causal=True)
    cross_mask = encoder_padding_mask[:, None, :].expand(-1, decoder_input_ids.shape[1], -1)
    d = model.what_the_embedder_doin(decoder_input_ids)
    kvs = []
    borrow = model.mtp_head.borrow_layers if model.mtp_head is not None else ()
    for li, block in enumerate(model.decoder):
        if li in borrow:
            d, kv = block(d, attention_mask=dec_mask, cross_attention_mask=cross_mask,
                          encoder_hidden_states=enc_h, return_kv=True)
            kvs.append(kv)
        else:
            d = block(d, attention_mask=dec_mask, cross_attention_mask=cross_mask,
                      encoder_hidden_states=enc_h)
    d = nn.functional.rms_norm(d, (d.size(-1),))
    return d, kvs


def mtp_anchor_ce(head, decoder_hidden, decoder_input_ids, targets, decoder_padding_mask,
                  borrowed_kvs, embedder, tokenpicker_head, anchors):
    """per-anchor per-slot MTP cross-entropy.

    anchors: int64 [B, A] positions, ascending per row, every one >= 1 and pointing at
    a real (non-pad) target. returns (ce [B, A, K] float32, valid [B, A, K] bool).

    this is MTPBlockHead.forward with (a) the anchor draw hoisted to the caller and
    (b) the reduction removed. it deliberately does NOT call head.tau_probe: the probe
    is the training-time telemetry seam, and an intervention feeding it counterfactual
    sequences would contaminate the run's recorded tau."""
    B, T = decoder_input_ids.shape
    K = head.depth
    A = anchors.shape[1]
    dev = decoder_input_ids.device

    pos = anchors[:, :, None] + torch.arange(1, K + 1, device=dev)
    pos_flat = pos.reshape(B, A * K)
    anchor_per_q = anchors[:, :, None].expand(B, A, K).reshape(B, A * K)

    idx = anchors[:, :, None].expand(-1, -1, head.dim)
    h_anchor = decoder_hidden.gather(1, idx)
    emb_anchor = embedder(decoder_input_ids.gather(1, anchors))
    emb_anchor = nn.functional.rms_norm(emb_anchor, (emb_anchor.size(-1),))
    rows = head.pre_projection(torch.cat([emb_anchor, h_anchor], dim=-1))
    rows = (rows[:, :, None, :] + head.slot_emb[None, None, :, :]).reshape(B, A * K, head.dim)

    cos_q, sin_q = head._rot(pos_flat.clamp(max=head.cos_table.size(0) - 1))
    can_pos = torch.arange(T, device=dev)[None, :].expand(B, T)
    cos_can, sin_can = head._rot(can_pos)
    dec_pad = decoder_padding_mask.bool()
    # the head's own mask construction, at the caller's anchor count. A is free here --
    # the block grid rounds up and flex simply does not read past the real lengths -- so
    # this needs no alignment concession and no second mask.
    kv_pad = head.canonical_kv_pad(T)
    dec_pad_padded = nn.functional.pad(dec_pad, (0, kv_pad)) if kv_pad else dec_pad
    borrow_bm, own_bm = head.block_masks(anchor_per_q, dec_pad_padded, T + kv_pad, A, K)

    x = head.own_layer(rows, cos_q=cos_q, sin_q=sin_q, block_mask=own_bm,
                       canonical=decoder_hidden, cos_can=cos_can, sin_can=sin_can,
                       kv_pad=kv_pad)
    for layer, (bk, bv) in zip(head.borrowed, borrowed_kvs):
        x = layer(x, cos_q=cos_q, sin_q=sin_q, block_mask=borrow_bm,
                  borrowed_k=bk, borrowed_v=bv)

    x = nn.functional.rms_norm(x, (x.size(-1),))
    logits = tokenpicker_head(x)
    logits = 30 * torch.tanh(logits / 30)
    logits = logits.float()

    tgt_idx = pos_flat.clamp(max=T - 1)
    mtp_targets = targets.gather(1, tgt_idx)
    valid = (pos_flat < T) & (mtp_targets != head.pad_token_id)
    ce = nn.functional.cross_entropy(
        logits.reshape(-1, logits.size(-1)), mtp_targets.reshape(-1), reduction='none'
    ).view(B, A, K)
    return ce, valid.view(B, A, K)


# ==================================================================================
# building the eval batches
# ==================================================================================

def _same_length_donor(enc_tokens, img_tokens, modality, want_len, other_doc, spec):
    """another document's block of `modality`, cut to EXACTLY want_len (EOS included).

    every image block is the same length, so the cut is a no-op there. a text donor is
    cut to the target's live length; if the donor is shorter it is TILED, because a
    shorter donor would change the geometry and the geometry is what is being held
    fixed. tiling repeats real text, which is a fair 'well-formed and wrong'."""
    if modality == MOD_IMAGE:
        blk = ilf.image_block(img_tokens[other_doc], spec)
    else:
        blk = ilf.text_block(enc_tokens[other_doc], spec)
    body = blk[:-1]
    need = want_len - 1
    if body.size < need:
        body = np.tile(body, int(np.ceil(need / max(body.size, 1))))
    return np.concatenate([body[:need], np.array([spec.eos_id], dtype=np.int64)])


def build_eval_rows(enc_tokens, img_tokens, target_docs, filler_docs, direction,
                    seq_len, spec, seed=20260725, n_filler=2):
    """one eval row per target document, for every arm, at identical geometry.

    returns dict arm -> (tokens int64 [R, T], measured_span int64 [R, 2]) plus the
    shared `meta`. The measured span is [start, stop) of the measured block in stream
    coordinates and is THE SAME for every arm by construction -- that is the point.

    filler_docs: [R, n_filler] documents for the two leading segments. They are held
    identical across arms and across directions for a given row index, so a paired
    comparison across arms is exact and a paired comparison across directions differs
    only in the target segment's internal order."""
    rng = np.random.default_rng(seed)
    R = len(target_docs)
    if direction == "image_to_text":
        order, donor_mod, measured_mod = ORDER_IMAGE_FIRST, MOD_IMAGE, MOD_TEXT
    elif direction == "text_to_image":
        order, donor_mod, measured_mod = ORDER_TEXT_FIRST, MOD_TEXT, MOD_IMAGE
    else:
        raise ValueError(direction)

    # the mismatched donor pool: a derangement of the target list, so no row is its own
    # mismatch and the pool is exactly the same corpus the intact donors come from.
    other = np.asarray(target_docs)[(np.arange(R) + 1 + rng.integers(0, R - 1)) % R]

    out = {a: (np.full((R, seq_len), spec.pad_id, dtype=np.int64),
               np.zeros((R, 2), dtype=np.int64)) for a in ARMS}
    kept = np.ones(R, dtype=bool)
    for r in range(R):
        d = int(target_docs[r])
        donor_len = (spec.image_block_len if donor_mod == MOD_IMAGE
                     else len(ilf.text_block(enc_tokens[d], spec)))
        donors = {
            "intact": None,
            "ablated": ilf.noise_block(donor_len, donor_mod, rng, spec),
            "mismatched": _same_length_donor(enc_tokens, img_tokens, donor_mod,
                                             donor_len, int(other[r]), spec),
        }
        base = [ilf.SegmentSpec(int(f), int(rng.integers(0, 2))) for f in filler_docs[r]]
        for arm in ARMS:
            ov = None if donors[arm] is None else (donor_mod, donors[arm])
            segs = base + [ilf.SegmentSpec(d, order, override=ov)]
            try:
                toks, _, _, _, spans = ilf.build_sequence(segs, enc_tokens, img_tokens,
                                                          seq_len, spec)
            except ValueError:
                kept[r] = False
                break
            # the measured block is the LAST span: segment n_filler, block 1.
            si, bi, m, start, stop = spans[-1]
            assert si == n_filler and bi == 1 and m == measured_mod
            out[arm][0][r] = toks
            out[arm][1][r] = (start, stop)
    meta = {"direction": direction, "donor_modality": donor_mod,
            "measured_modality": measured_mod, "kept": kept}
    return out, meta


def anchor_grid(spans, n_anchors, depth, window=0):
    """[R, n_anchors] anchors evenly spaced inside each measured block, chosen so that
    ALL depth slots' targets stay inside the block. identical across arms because the
    spans are. rows whose block cannot hold n_anchors+depth get their anchors clamped
    into range (they repeat, which double-counts a few positions rather than changing
    the shape -- static shapes, no data-dependent slicing).

    `window` > 0 restricts the anchors to the first `window` tokens AFTER the modality
    switch. This is what makes the two directions comparable: a text block is ~90
    tokens and an image block is 481, so anchors spread over the whole block sit at
    wildly different distances from the donor in the two directions, and a transfer
    effect that decays with distance would be diluted in one arm and not the other.
    window=96 measures the same post-switch span in both."""
    R = spans.shape[0]
    a = np.zeros((R, n_anchors), dtype=np.int64)
    for r in range(R):
        lo, hi = int(spans[r, 0]), int(spans[r, 1]) - depth
        if window:
            hi = min(hi, int(spans[r, 0]) + window)
        if hi <= lo:
            hi = lo + 1
        a[r] = np.clip(np.round(np.linspace(lo, hi - 1, n_anchors)).astype(np.int64), 1, None)
    return a
