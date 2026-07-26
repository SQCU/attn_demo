# srvq.py -- support-conditioned residual vector quantization, as the CANONICAL tokenizer
# for the tinystories->latex-raster study.
#
# ============================================================================================
# PROVENANCE
# ============================================================================================
# This is a port of `SupportConditionedRVQ` from
#     /Users/mdot/dox/experiments/iji-arm-port/iji_model/model.py  (class at ~line 121)
# with its `ChannelConfig` (iji_model/config.py) and the srvq-v1 channel config
# (iji_model/configs/models/srvq-v1.json).  The design statement quoted from that module's
# docstring, which this port preserves:
#
#     "every round obtains fresh, normalized queries from the complete source support and
#      prior-round codes.  It never represents refinement by repeatedly subtracting
#      low-precision vectors from one latent.
#      Slots in one round are independent and execute together.  Round r may consume only
#      source support and explicitly-present codes from rounds < r.  This is a strict
#      round-causal dependency, not bidirectional attention and not a sentinel encoded in a
#      tensor payload."
#
# It is NOT subtractive residual VQ.  If you find yourself writing `latent = latent -
# selected`, you have reverted the thing this module exists to be.
#
# WHAT WAS KEPT, EXACTLY
#   * round-causal structure: round r cross-attends to the full support and to the code
#     vectors of rounds < r only.  tests/test_srvq.py asserts this by perturbation.
#   * slots within a round are independent and computed in one batched op.
#     code_count == slots * rounds.
#   * per round: slot queries + round embedding -> cross-attend support (masked by
#     source presence) -> cross-attend prior code vectors (masked by code presence) ->
#     norm -> SwiGLU FF -> project to code_dimension -> norm.
#   * selection score `2*q.table - ||table||^2` (nearest neighbour up to a constant that is
#     identical across k for a fixed q, so argmax of this == argmin of ||q - table||^2),
#     with an optional additive `code_bias` for `categorical` selection.
#   * argmax / multinomial / teacher-forced selection.
#   * straight-through: `code_query + (selected - code_query).detach()`.
#   * codebook_loss = ||selected - sg(q)||^2, commitment_loss = ||q - sg(selected)||^2,
#     both masked by presence and normalized by (present count * code_dimension).
#   * the presence prefix: an explicit variable code-depth curriculum drawn from
#     `prefix_depth_probabilities`.  This is the progressive/scalable property.
#   * codebook init normal(std=code_dimension**-0.5); slot/round embeddings normal(std=
#     width**-0.5).
#
# WHAT WAS CHANGED, AND WHY (every deviation is deliberate and config-visible)
#   1. `nn.MultiheadAttention` -> an explicit q/kv projection + F.scaled_dot_product_attention.
#      Mathematically the same thing for bias=False, dropout=0.0, batch_first=True,
#      need_weights=False (in-proj, SDPA, out-proj).  MHA's forward carries python branches
#      on `need_weights`/fastpath that are graph breaks under torch.compile(fullgraph=True),
#      and this repo's performance story is no-recompile static shapes.  See tests.
#   2. Losses are returned UNWEIGHTED.  The reference multiplies commitment_loss by
#      commitment_weight inside the module.  This repo's `pgptlformer.LossBundle` carries
#      `aux={name: (tensor, weight)}` and `total()` takes no arguments precisely so a weight
#      lives next to its term; pre-multiplying here would either double-apply the weight or
#      hide it from `LossBundle.scalars()`.  `SRVQOutput.loss_terms` is already in the
#      `{name: (tensor, weight)}` shape and splices straight into `LossBundle.aux`.
#   3. The presence prefix is quantized to ROUND boundaries.  The reference truncates at
#      any code POSITION; that alternative is DELETED, not defaulted-off.
#      Reason, and it is structural rather than cosmetic: slots within a round are
#      independent and computed jointly, so a mid-round cut declares some slots absent that
#      were produced by the same op as the slots kept.  Round boundaries are exactly the
#      cuts at which the round-causal dependency graph stays self-consistent -- round r' < r
#      never consumed anything from round >= r, so dropping rounds >= r leaves a computation
#      that is bit-identical to the one a shallower model would have run.  The reference
#      channels have code_count = 8 (slots=4, rounds=2), where a mid-round cut is a small
#      perturbation; here slots=32, so a mid-round cut would routinely mean half a round.
#      A mid-round cut is not a variant of this codec, it is an inconsistent one.
#   4. The support encoder is BIDIRECTIONAL, with no option to be otherwise.  The reference
#      `CausalSupportEncoder` is strict-causal because its source is a streamed time series.
#      An image is not streamed: the codec is not autoregressive over patches, and
#      left-to-right causality would forbid a patch from seeing the glyph it is part of.
#      `encoder_causal: true` was a config key and is DELETED.
#      NOTE this does not touch round-causality, which is over CODES and is preserved.
#   5. The reconstruction decoder gains self-attention among target queries and a
#      configurable depth (`decoder_layers`).  The reference decoder is a single
#      cross-attention + FF over independent coordinate queries.  Reference-equivalence is
#      NOT claimed for the decoder; it is a measurement instrument for the codec, and patch
#      queries that cannot see each other cannot express that adjacent patches agree.  The quantizer -- the thing this port is about -- is unchanged by it.
#   6. Repo idioms: `pgptlformer.getnorm` for every norm (so `norm` is a config key drawn
#      from the same NORM_KINDS table as the trunk), `pgptlformer.swiglu` for the FF
#      activation with the same fused single-matmul up/gate projection the trunk uses,
#      and `config_utils` value-reads throughout.
#
# ============================================================================================
# WHAT THE CODEC CONSUMES, AND WHAT IT IS MEASURED AGAINST
# ============================================================================================
# THE IMAGE IS THE JPEG XL q90 DECODE.  data/prepare_tinystories_jxl.py composites a
# continuous-tone RGB page (see image_arms.py: three augmentation arms, linear-light
# compositing, 8-bit sRGB), hands it to cjxl -q 90, and stores the DECODE.  The pre-encode
# float buffer is a local inside the compositor and dies when it returns, so there is no
# lossless raster anywhere in this pipeline and no metric in this file may reference one.
# This codec's input is that decode, in [0, 1], shape [B, page_h, page_w, channels].
#
# THERE IS ONE RECONSTRUCTION OBJECTIVE: mean squared error against those samples.  Its
# telemetry is RMSE in 8-bit code values (`srvq/recon_rmse8`) and the PSNR that follows
# from it -- the same two numbers image_arms.render_page reports for the q90 round trip
# itself (`q90_rmse` / `q90_psnr`), so the codec and the reference codec are quoted on one
# scale and a comparison is arithmetic rather than translation.
#
# WHAT WAS DELETED, 2026-07-25, AND WILL NOT COME BACK.  The previous corpus was a 1-bit
# PBM raster from `pdftoppm -mono`, bit-packed 16 bytes/row x 30 rows into 480 tokens at
# ids 256..511.  That is a LOSSLESS RASTER ENCODING, so everything that hung off it was
# measuring a bit-packing and not an image: `ink_pos_weight`, the BCE-with-logits
# reconstruction term, its ln(pos_weight) decision threshold, `predict_ink`, bit-error
# rate, ink recall, ink precision, ink F1, `unpack_image_tokens`,
# `pack_bits_to_image_tokens`, `validate_raster_batch`, `decode_to_image_tokens`, and the
# 30x1 full-height column tiling those measurements chose.  Deleted, not deprecated.  Every
# codebook-utilization number and every SimVQ arm this header used to report was measured
# on that corpus and is therefore void; it has been removed rather than restated with a
# caveat, because a caveated number is a number somebody will quote.
#
# THE TILING IS THE RENDERER'S PATCH, NOT A CHOICE.  `patch` is a single square edge, and
# image_arms.PATCH fixes it at 16: 16 px is 2 DCT blocks at the corpus's page size, and a
# 256x128 page is 16x8 = 128 patch tokens of 16*16*3 = 768 continuous samples each.  The
# `tile_height`/`tile_width` pair it replaces existed to express non-square tiles, which
# existed to express a glyph-shaped prior on a 1-bit raster.  There is no such prior here.
#
# THE RATE IS code_count * log2(codebook_size) BITS PER PAGE, and matching it to q90 is a
# measurement against the corpus's recorded `jxl_bytes`, not a config default.
# tools/describe_study.py reports the codec's rate and says so.
#
# ============================================================================================
# HOT PATH RULES (this repo's, and they are enforced by tests)
# ============================================================================================
#   * Every shape is static.  The round loop is a python `for` over a construction-time int,
#     so it unrolls at trace time; there is no data-dependent shape anywhere.
#   * No `.item()`, `.cpu()`, `.tolist()`, `torch.cuda.synchronize()`, and no python branch
#     on a tensor value in any forward path.  Every check that could be a hot-path assert
#     lives in `__init__` (shapes, config coherence).
#   * Telemetry returns device tensors.  Nothing is formatted, nothing is synced; the caller
#     hands them to loader.DeferredScalarLog like every other scalar in this repo.
#
# ============================================================================================
# INTEGRATION -- where each seam landed, and the one thing that is subtle
# ============================================================================================
# WIRED.  This section was written before the wiring and is kept as the contract; each seam
# now names the code that satisfies it, and the two places where the plan was wrong are
# marked CORRECTION rather than quietly rewritten.
#
# 0. THE SUBTLE ONE, first, because it changes what a "target" is.
#    Under the analytic tokenizer the decoder targets were a COLUMN OF THE NPZ.  Under SRVQ
#    they are a FUNCTION OF THE MODEL'S OWN PARAMETERS, recomputed every step: the codec
#    encodes the raster and argmaxes, and those ids become `targets` / `decoder_input_ids`.
#    Three consequences the wiring must not paper over:
#      * `targets` are int64 ids from an argmax, so NO gradient flows from the main CE back
#        into the codec through them.  The codec is trained ONLY by its own three terms
#        (`srvq_recon`, `srvq_codebook`, `srvq_commit`).  That is what joint end-to-end
#        means here, and it is not the same as "the CE trains the tokenizer".
#      * the label set therefore DRIFTS while the trunk learns to predict it.  Main CE is
#        comparable between the two arms of this study (both drift identically at a fixed
#        seed) but is NOT comparable to any analytic-tokenizer run.
#      * the codec forward must run under the same autocast region as the trunk, and its
#        parameters must be in the optimizer.
#    WIRED: `SRVQCodec.build_decoder_stream` builds the row (rolled-in pad, codes, eos,
#    trailing pad -- the layout mtp_head's masks assume), `pgptlformer.forward_t5` calls it
#    before anything reads `decoder_input_ids`, and the codec is a SUBMODULE of
#    PGPT_Lformer, so it is inside the same autocast region and the same compiled graph and
#    its parameters are in model.parameters() by construction.  The gradient claim is a
#    test, not a comment: tests/test_srvq.py::
#    test_no_gradient_reaches_the_codec_from_the_main_cross_entropy.
#
#    CORRECTION, not anticipated here: with the presence-prefix curriculum on, the target
#    row must be TRUNCATED to the drawn depth.  Rounds past the draw were computed but
#    declared absent -- the reconstruction decoder never consumed them and neither loss saw
#    them -- so their argmax ids are not the ids a full-depth encode would produce, and
#    training the trunk on them is training it on noise.  `build_decoder_stream` takes
#    `active_codes` for exactly this and puts the eos at the end of the drawn prefix.
#
# 1. loader.py -- Hyperparameters.model_config gains `"srvq": None`, so that
#    tests/test_config_schema.py's schema/dataclass equality still holds once
#    srvq_schema.SRVQ_MODEL_KEY is installed (see srvq_schema.py's header for that half).
#    WIRED, and the configs moved up into configs/ in the same commit.
#
# 2. loader.py -- the batch has to carry the IMAGE.  the corpus npz stores `img`
#    [N, page_h, page_w, 3] uint8 (the q90 decode); `srvq.samples_from_uint8(img)` ->
#    [B, page_h, page_w, 3] float in [0, 1] is static-shape and sync-free, so it can be
#    called on the batch as it arrives.  there is no one-time raster validation any more:
#    the old one checked that every token lay in the 256..511 byte range a bit-packing
#    needed, and uint8 samples have no such convention to violate.
#
# 3. pgptlformer.py -- `forward_t5` builds `aux` (see LossBundle) as:
#        aux = {}
#        if z_loss is not None:   aux["z"]   = (z_loss, self.z_loss_coefficient)
#        if mtp_loss is not None: aux["mtp"] = (mtp_loss, self.mtp_head.alpha)
#    SRVQ adds three entries, already in that exact shape and ALREADY CARRYING THEIR OWN
#    WEIGHTS, so the merge is one line and cannot drop or double-apply a weight:
#        aux.update(srvq_out.loss_terms)
#    The names are `srvq_recon`, `srvq_codebook`, `srvq_commit`.  `main` stays the pure
#    decoder CE over code ids -- nothing here is ever folded into it.
#    WIRED, as exactly that one line.
#
# 4. loader.py -- logging.  `LossBundle.scalars()` will now emit `srvq_recon_loss`,
#    `srvq_recon_weighted`, `srvq_codebook_loss`, ... automatically, so LOG_KEYS just needs
#    the names appended.  The utilization telemetry is separate and is NOT part of the
#    bundle: `SRVQOutput.telemetry` is a dict of detached device tensors keyed `srvq/...`;
#    the scalar-valued ones (`srvq/util_frac`, `srvq/perplexity`, `srvq/dead_codes`,
#    `srvq/batch_perplexity`, `srvq/recon_bit_error`, `srvq/recon_ink_recall`,
#    `srvq/recon_ink_precision`, `srvq/active_code_frac`) go straight into
#    DeferredScalarLog; the per-round and per-slot tensors (`srvq/util_frac_slot`,
#    `srvq/perplexity_slot`, `srvq/dead_codes_slot`, `srvq/batch_perplexity_slot`,
#    `srvq/util_frac_round`) are [rounds, slots] / [rounds] and want the array logger.
#    WIRED.  The split is `SRVQCodec.TELEMETRY_SCALAR_KEYS` / `TELEMETRY_ARRAY_KEYS`, so
#    the trainer routes by name and never inspects a shape per step, and a test asserts the
#    two tuples partition an actual forward's telemetry with the declared ranks.  There was
#    no array logger: `loader.DeferredArrayLog` is one, on the same deferred-pinned-copy
#    discipline as DeferredScalarLog, writing logs/<run>/srvq_telemetry.npz every
#    `srvq_array_log_every` steps (0 = off).  The telemetry crosses the forward boundary in
#    a new `LossBundle.telemetry` field -- the alternative was widening the forward's
#    return arity or stashing tensors on a module across a torch.compile boundary.
#
# The presence-prefix draw is the trainer's call, once per step, outside the compiled
# region: `active = codec.sample_active_codes(batch, device=device)`, passed as
# `active_codes=`.  Omitting it means "every code present", which disables the curriculum.
#    WIRED as the top-level hyperparameter `srvq_prefix_curriculum` (default true).  The
#    handle the trainer draws from is taken BEFORE torch.compile so the multinomial runs
#    eagerly; validation always encodes at full depth, so the val number does not move with
#    a random depth.

from __future__ import annotations

import dataclasses
import math
from typing import Dict, Mapping, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from config_utils import ConfigError, cfg_choice, cfg_get
from pgptlformer import NORM_KINDS, getnorm, swiglu

__all__ = [
    "SELECTION_KINDS", "QuantizedCodes", "SRVQOutput", "SupportConditionedRVQ",
    "SRVQCodec", "samples_from_uint8",
]

SELECTION_KINDS = ("nearest", "categorical")


# ============================================================================================
# corpus npz -> codec input.  LOADER SIDE, not the hot path.
# ============================================================================================

def samples_from_uint8(img: torch.Tensor) -> torch.Tensor:
    """[N, page_h, page_w, channels] uint8 sRGB (the corpus's `img`, i.e. the q90 decode)
    -> the same shape in float32 [0, 1].

    THE WHOLE ADAPTER.  It is a divide.  It is written down as a named function anyway so
    that there is exactly one statement of what "the image" is on the way into the codec,
    and so the [0, 1] convention the MSE term assumes is asserted in one place instead of
    being an unwritten agreement between the loader and the loss.

    Static shape, no host sync, no branch on a tensor value, so it is safe inside a
    compiled step.  It does NOT convert out of gamma sRGB: the codec models the stored
    8-bit sRGB samples, which are what the corpus contains and what q90 was measured on.
    Converting to linear light here would put the reconstruction error on a different
    scale from image_arms' q90_rmse and make the two uncomparable."""
    return img.to(torch.float32) / 255.0


# ============================================================================================
# dataclasses
# ============================================================================================

@dataclasses.dataclass(frozen=True)
class QuantizedCodes:
    """Dense device view accompanied by explicit code-position presence.

    Field-for-field the reference's QuantizedCodes, with `code_vectors` added (the selected
    table rows WITHOUT straight-through, which is what the codes-only decode path needs)."""
    codes: torch.Tensor                     # [B, rounds, slots] int64
    present: torch.Tensor                   # [B, rounds, slots] bool
    logits: torch.Tensor                    # [B, rounds, slots, codebook_size]
    queries: torch.Tensor                   # [B, rounds, slots, code_dimension]
    selected_vectors: torch.Tensor          # [B, rounds, slots, code_dimension]
    straight_through_vectors: torch.Tensor  # [B, rounds, slots, code_dimension]
    codebook_loss: torch.Tensor             # scalar, UNWEIGHTED
    commitment_loss: torch.Tensor           # scalar, UNWEIGHTED


@dataclasses.dataclass(frozen=True)
class SRVQOutput:
    """Everything one codec step produced, with the loss terms already in LossBundle shape.

    `loss_terms` is `{name: (tensor, weight)}` and is spliced directly into
    `pgptlformer.LossBundle.aux`.  It is NOT a total; nothing here is pre-weighted, and
    there is deliberately no field called `loss`.  See LossBundle's docstring for the
    incident that arrangement exists to prevent."""
    quantized: QuantizedCodes
    code_tokens: torch.Tensor                        # [B, code_count] int64 vocab ids
    code_present: torch.Tensor                       # [B, code_count] bool
    reconstruction: torch.Tensor                     # [B, page_h, page_w, channels] samples
    loss_terms: Mapping[str, Tuple[torch.Tensor, float]]
    telemetry: Mapping[str, torch.Tensor]            # detached device tensors


# ============================================================================================
# building blocks
# ============================================================================================

class _SwiGLUFeedForward(nn.Module):
    """The trunk's FF, verbatim in structure: ONE fused up/gate matmul, then swiglu, then
    the down projection.  (pgptlformer.vit22_tformer builds exactly this pair around
    `dense_swiggy`; the reference SRVQ's `SwiGLU` module is the same computation written as
    two named projections.)"""

    def __init__(self, width: int, multiplier: int):
        super().__init__()
        hidden = width * multiplier
        self.fused_denseproj_in = nn.Linear(width, hidden * 2, bias=False)
        self.swiggy = swiglu()
        self.denseproj_out = nn.Linear(hidden, width, bias=False)

    def forward(self, x):
        return self.denseproj_out(self.swiggy(self.fused_denseproj_in(x)))


class _Attention(nn.Module):
    """Multi-head attention as in-proj -> SDPA -> out-proj.

    Deviation 1 from the port notes: this is `nn.MultiheadAttention(bias=False,
    dropout=0.0, batch_first=True, need_weights=False)` written out, so that
    torch.compile(fullgraph=True) captures it without a graph break.

    `key_mask` is [B, S] bool with True = REAL KEY (i.e. the complement of torch's
    `key_padding_mask`), broadcast to SDPA's bool attn_mask convention where True means the
    element takes part.  Callers must guarantee no row is fully masked; SupportConditionedRVQ
    does, structurally -- see the note on `_prefix_presence`.

    The mask is handed to SDPA as [B, 1, 1, S] and BROADCAST, never expanded to
    [B, H, Q, S].  That is not a style preference: see lint_mask_traffic.py.  The decoder's
    cross-attention at B=256, H=8, Q=128, KV=320 would be 83,886,080 bools = 83.9 MB per
    layer per step materialized, against 81.9 KB broadcast -- 1024x -- and it would buy
    nothing, because the mask does not vary along either the head or the query axis."""

    def __init__(self, width: int, heads: int):
        super().__init__()
        if width % heads:
            raise ConfigError(f"srvq width ({width}) must be divisible by heads ({heads})")
        self.width, self.heads, self.head_dim = width, heads, width // heads
        self.q_proj = nn.Linear(width, width, bias=False)
        self.kv_proj = nn.Linear(width, width * 2, bias=False)
        self.out_proj = nn.Linear(width, width, bias=False)

    def forward(self, query, memory, key_mask=None):
        b, q_len, _ = query.shape
        q = self.q_proj(query).reshape(b, q_len, self.heads, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(memory)
        k, v = kv.chunk(2, dim=-1)
        s_len = memory.size(1)
        k = k.reshape(b, s_len, self.heads, self.head_dim).transpose(1, 2)
        v = v.reshape(b, s_len, self.heads, self.head_dim).transpose(1, 2)
        # [B, 1, 1, S], broadcast by SDPA. never .expand()-ed -- see the docstring.
        attn_mask = None if key_mask is None else key_mask[:, None, None, :]
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = out.transpose(1, 2).reshape(b, q_len, self.width)
        return self.out_proj(out)


class _SupportEncoder(nn.Module):
    """Support encoder over patch tokens.  Reference: `CausalSupportEncoder`.

    Deviation 4: BIDIRECTIONAL, with no option to be otherwise.  The reference is
    strict-causal because its source is a streamed time series; an image is not streamed,
    and left-to-right causality over patches would forbid a patch from seeing the glyph it
    is part of.  `encoder_causal` was a config key and is deleted, not defaulted-off.
    Round-causality -- which is over CODES, in the quantizer -- is untouched."""

    def __init__(self, *, tokens, features, width, heads, layers, ff_mult, norm_kind):
        super().__init__()
        self.tokens, self.width = tokens, width
        self.input_projection = nn.Linear(features, width, bias=False)
        self.positions = nn.Parameter(torch.empty(tokens, width))
        self.attn = nn.ModuleList(_Attention(width, heads) for _ in range(layers))
        self.attn_norms = nn.ModuleList(getnorm(norm_kind, shape=width) for _ in range(layers))
        self.ff = nn.ModuleList(_SwiGLUFeedForward(width, ff_mult) for _ in range(layers))
        self.ff_norms = nn.ModuleList(getnorm(norm_kind, shape=width) for _ in range(layers))
        self.final_norm = getnorm(norm_kind, shape=width)
        nn.init.normal_(self.positions, std=width ** -0.5)

    def forward(self, source, source_present):
        # source [B, tokens, features]; source_present [B, tokens] bool, True = real token.
        x = self.input_projection(source) + self.positions.unsqueeze(0)
        # [B, 1, 1, S], broadcast. the mask does not vary along the query axis and there
        # is no longer any arm in which it could; see lint_mask_traffic.py.
        mask = source_present[:, None, None, :]
        for attn, an, ff, fn in zip(self.attn, self.attn_norms, self.ff, self.ff_norms):
            h = an(x)
            x = x + _masked_self_attn(attn, h, mask)
            x = x + ff(fn(x))
        return self.final_norm(x)


def _masked_self_attn(attn: _Attention, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """self-attention with an explicit [B, 1, S, S] boolean mask (True = may attend).

    Split out of `_Attention` because `_Attention.forward` takes a KEY mask, which cannot
    express the causal case; both share the same projections."""
    b, s, _ = h.shape
    q = attn.q_proj(h).reshape(b, s, attn.heads, attn.head_dim).transpose(1, 2)
    k, v = attn.kv_proj(h).chunk(2, dim=-1)
    k = k.reshape(b, s, attn.heads, attn.head_dim).transpose(1, 2)
    v = v.reshape(b, s, attn.heads, attn.head_dim).transpose(1, 2)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    return attn.out_proj(out.transpose(1, 2).reshape(b, s, attn.width))


def _prefix_presence(*, batch, positions, device, active_codes):
    """Explicit nested-prefix presence, [B, positions] bool.

    Reference: `_explicit_prefix_presence`.  `active_codes` is an integer [B] tensor of
    code-position counts; position i is present iff i < active_codes[b].

    INVARIANT relied on downstream: active_codes >= 1 for every row, so round 0 always has
    at least one present slot, so the prior-code attention at rounds >= 1 never sees a fully
    masked key row.  A fully masked softmax row is NaN -- this repo has already paid for
    that lesson once in the flex-prefill path.  `sample_active_codes` guarantees it by
    construction (it returns index+1, and with round granularity a multiple of `slots`),
    and __init__ rejects a prefix distribution that could produce 0."""
    if active_codes is None:
        return torch.ones((batch, positions), dtype=torch.bool, device=device)
    index = torch.arange(positions, device=device).unsqueeze(0)
    return index < active_codes.unsqueeze(1)


# ============================================================================================
# the quantizer
# ============================================================================================

class SupportConditionedRVQ(nn.Module):
    """Round-causal, support-conditioned vector quantizer.

    Port of the reference class of the same name; see the file header for the exact
    kept/changed list.  The serialized result is a terse sequence of categorical ids.  Round
    queries revisit the source support and prior codes; nothing subtracts a rounded vector
    from a latent."""

    # SIMVQ (arXiv:2411.02038) was implemented here as a three-way config choice
    # off/per_position/shared and is DELETED, 2026-07-25.  Two independent reasons, and
    # either alone is sufficient: (a) every number that motivated it and every number that
    # measured it was taken on the 1-bit bit-packed corpus, so the whole six-arm result is
    # void; (b) it was a codebook reparameterization offered as an ALTERNATIVE, and the
    # study has none.  What survives is the diagnosis it was a response to, which is a
    # property of the code and not of the corpus: `codebook_loss` is ||selected - sg(q)||^2
    # and `selected` is a GATHER, so its backward scatters gradient into the argmax
    # winner's row and nowhere else, and an entry that is never selected never moves.
    # There is still NO anti-collapse machinery in this file (no EMA codebook, no dead-code
    # restarts, no rotation trick, no entropy bonus).  If the codebook collapses on the
    # continuous-tone corpus, this is where that is demonstrated, from scratch.

    def __init__(self, *, width, heads, ff_mult, slots, rounds, codebook_size,
                 code_dimension, selection, norm_kind):
        super().__init__()
        if selection not in SELECTION_KINDS:
            raise ConfigError(f"srvq selection must be one of {SELECTION_KINDS}, got {selection!r}")
        self.width, self.heads = width, heads
        self.slots, self.rounds = slots, rounds
        self.codebook_size, self.code_dimension = codebook_size, code_dimension
        self.selection = selection
        self.code_count = slots * rounds

        self.slot_queries = nn.Parameter(torch.empty(slots, width))
        self.round_embeddings = nn.Parameter(torch.empty(rounds, width))
        self.codebooks = nn.Parameter(
            torch.empty(rounds, slots, codebook_size, code_dimension))
        if selection == "categorical":
            self.code_bias = nn.Parameter(torch.zeros(rounds, slots, codebook_size))
        else:
            self.register_parameter("code_bias", None)

        self.code_to_model = nn.Linear(code_dimension, width, bias=False)
        self.query_to_code = nn.Linear(width, code_dimension, bias=False)
        self.support_attention = nn.ModuleList(_Attention(width, heads) for _ in range(rounds))
        # round 0 has no prior codes; the reference builds `rounds` prior-attention modules
        # and leaves index 0 unused.  Building `rounds - 1` instead would renumber every
        # subsequent module and make a checkpoint from the reference unloadable, so the
        # unused slot is kept and never called.
        self.prior_attention = nn.ModuleList(_Attention(width, heads) for _ in range(rounds))
        self.attention_norms = nn.ModuleList(getnorm(norm_kind, shape=width) for _ in range(rounds))
        self.feed_forward_norms = nn.ModuleList(getnorm(norm_kind, shape=width) for _ in range(rounds))
        self.feed_forwards = nn.ModuleList(
            _SwiGLUFeedForward(width, ff_mult) for _ in range(rounds))
        self.query_norm = getnorm(norm_kind, shape=code_dimension)

        nn.init.normal_(self.slot_queries, std=width ** -0.5)
        nn.init.normal_(self.round_embeddings, std=width ** -0.5)
        nn.init.normal_(self.codebooks, std=code_dimension ** -0.5)

    def forward(self, support, *, source_present, active_codes=None, teacher_codes=None,
                sample=False, generator=None):
        """support [B, S, width]; source_present [B, S] bool.

        `active_codes` [B] int (nested prefix length in CODE POSITIONS), `teacher_codes`
        [B, rounds, slots] int, `sample` a python bool.  All three are python-level or
        whole-tensor: no branch here reads a tensor VALUE."""
        batch = support.size(0)
        present = _prefix_presence(batch=batch, positions=self.code_count,
                                   device=support.device, active_codes=active_codes)

        prior_vectors, prior_presence = [], []
        logits_by_round, codes_by_round, queries_by_round = [], [], []
        selected_by_round, straight_through_by_round = [], []
        codebook_losses, commitment_losses = [], []

        base_slots = self.slot_queries.unsqueeze(0).expand(batch, -1, -1)
        for r in range(self.rounds):
            # --- fresh queries from the COMPLETE source support, every round -------------
            query = base_slots + self.round_embeddings[r]
            query = query + self.support_attention[r](query, support, key_mask=source_present)
            if prior_vectors:
                # --- and from explicitly-present codes of rounds < r ONLY ----------------
                prior = torch.cat(prior_vectors, dim=1)
                prior_mask = torch.cat(prior_presence, dim=1)
                query = query + self.prior_attention[r](query, prior, key_mask=prior_mask)
            query = self.attention_norms[r](query)
            query = query + self.feed_forwards[r](self.feed_forward_norms[r](query))
            code_query = self.query_norm(self.query_to_code(query))

            # --- selection: 2 q.t - ||t||^2 is argmin ||q - t||^2 up to a q-only constant -
            table = self.codebooks[r]
            table_norm_squared = table.float().square().sum(dim=-1)
            score = 2.0 * torch.einsum("bsd,skd->bsk", code_query.float(), table.float())
            score = score - table_norm_squared.unsqueeze(0)
            if self.code_bias is not None:
                score = score + self.code_bias[r].unsqueeze(0)

            if teacher_codes is not None:
                codes = teacher_codes[:, r].to(torch.int64)
            elif sample:
                probabilities = score.float().softmax(dim=-1)
                codes = torch.multinomial(
                    probabilities.reshape(-1, self.codebook_size), 1, generator=generator,
                ).reshape(batch, self.slots)
            else:
                codes = score.argmax(dim=-1)

            gather_index = codes[..., None, None].expand(
                batch, self.slots, 1, self.code_dimension)
            selected = table.unsqueeze(0).expand(batch, -1, -1, -1).gather(
                2, gather_index).squeeze(2)
            straight_through = code_query + (selected - code_query).detach()

            begin = r * self.slots
            round_present = present[:, begin:begin + self.slots]
            normalizer = round_present.sum().clamp_min(1).to(torch.float32)
            weight = round_present.unsqueeze(-1).to(torch.float32)
            codebook_losses.append(
                ((selected - code_query.detach()).float().square() * weight).sum()
                / (normalizer * self.code_dimension))
            commitment_losses.append(
                ((code_query - selected.detach()).float().square() * weight).sum()
                / (normalizer * self.code_dimension))

            prior_vectors.append(
                self.code_to_model(straight_through)
                + self.slot_queries.unsqueeze(0)
                + self.round_embeddings[r])
            prior_presence.append(round_present)
            logits_by_round.append(score)
            codes_by_round.append(codes)
            queries_by_round.append(code_query)
            selected_by_round.append(selected)
            straight_through_by_round.append(straight_through)

        return QuantizedCodes(
            codes=torch.stack(codes_by_round, dim=1),
            present=present.reshape(batch, self.rounds, self.slots),
            logits=torch.stack(logits_by_round, dim=1),
            queries=torch.stack(queries_by_round, dim=1),
            selected_vectors=torch.stack(selected_by_round, dim=1),
            straight_through_vectors=torch.stack(straight_through_by_round, dim=1),
            # UNWEIGHTED (deviation 2): the weights ride in SRVQOutput.loss_terms.
            codebook_loss=torch.stack(codebook_losses).mean(),
            commitment_loss=torch.stack(commitment_losses).mean(),
        )

    def lookup(self, codes):
        """[B, rounds, slots] int64 -> [B, rounds, slots, code_dimension] table rows.

        The codes-only path: reconstruct from ids alone, with no encoder and no support."""
        batch = codes.size(0)
        index = codes.to(torch.int64)[..., None, None].expand(
            batch, self.rounds, self.slots, 1, self.code_dimension)
        # THE SAME TABLE THE ENCODER SELECTED FROM.  The reference's `get_codebook_entry`
        # returns `self.embedding(indices)` -- the FROZEN basis, un-transformed -- which is
        # a bug there and would be a much worse one here, because this is the path
        # `decode_from_code_tokens` uses to render a t5's emitted code stream: the decoder
        # would be handed vectors the quantizer never produced.
        full = self.codebooks
        table = full.unsqueeze(0).expand(batch, -1, -1, -1, -1)
        return table.gather(3, index).squeeze(3)


# ============================================================================================
# the reconstruction decoder
# ============================================================================================

class _CodeConditionedDecoder(nn.Module):
    """Tile queries decode the explicit code prefix.  Reference: `CodeConditionedDecoder`,
    plus self-attention among target queries and configurable depth (deviation 5)."""

    def __init__(self, *, rounds, slots, code_dimension, target_tokens, target_features,
                 width, heads, ff_mult, layers, norm_kind):
        super().__init__()
        self.rounds, self.slots = rounds, slots
        self.code_count = rounds * slots
        self.target_tokens, self.target_features = target_tokens, target_features
        self.width = width
        self.code_projection = nn.Linear(code_dimension, width, bias=False)
        self.code_positions = nn.Parameter(torch.empty(rounds, slots, width))
        self.target_queries = nn.Parameter(torch.empty(target_tokens, width))
        self.self_attn = nn.ModuleList(_Attention(width, heads) for _ in range(layers))
        self.self_norms = nn.ModuleList(getnorm(norm_kind, shape=width) for _ in range(layers))
        self.cross_attn = nn.ModuleList(_Attention(width, heads) for _ in range(layers))
        self.cross_norms = nn.ModuleList(getnorm(norm_kind, shape=width) for _ in range(layers))
        self.ff = nn.ModuleList(_SwiGLUFeedForward(width, ff_mult) for _ in range(layers))
        self.ff_norms = nn.ModuleList(getnorm(norm_kind, shape=width) for _ in range(layers))
        self.output_norm = getnorm(norm_kind, shape=width)
        self.output = nn.Linear(width, target_features, bias=True)
        nn.init.normal_(self.code_positions, std=width ** -0.5)
        nn.init.normal_(self.target_queries, std=width ** -0.5)

    def forward(self, code_vectors, present):
        # code_vectors [B, rounds, slots, code_dimension]; present [B, rounds, slots] bool.
        batch = code_vectors.size(0)
        codes = self.code_projection(code_vectors) + self.code_positions.unsqueeze(0)
        codes = codes.reshape(batch, self.code_count, self.width)
        key_mask = present.reshape(batch, self.code_count)
        x = self.target_queries.unsqueeze(0).expand(batch, -1, -1)
        for sa, sn, ca, cn, ff, fn in zip(self.self_attn, self.self_norms, self.cross_attn,
                                          self.cross_norms, self.ff, self.ff_norms):
            h = sn(x)
            x = x + sa(h, h, key_mask=None)
            x = x + ca(cn(x), codes, key_mask=key_mask)
            x = x + ff(fn(x))
        return self.output(self.output_norm(x))


# ============================================================================================
# the codec
# ============================================================================================

class SRVQCodec(nn.Module):
    """THE codec: continuous-tone image samples -> code ids -> continuous-tone samples.

    Config is the nested `srvq` block; see srvq_schema.SRVQ_SCHEMA for every key, its type,
    range, default and doc.  Every value is read here by VALUE through config_utils, at
    construction, once."""

    # THE TELEMETRY CONTRACT, stated once so the trainer routes by NAME rather than by
    # inspecting a shape every step.  The scalar half goes to loader.DeferredScalarLog
    # (one log column each); the array half is [rounds, slots] except util_frac_round,
    # which is [rounds], and goes to loader.DeferredArrayLog.  tests/test_srvq.py asserts
    # these two tuples partition an actual forward's telemetry dict AND that every entry
    # has the declared rank -- a split that drifts from the thing it splits is a log file
    # full of zeros with nothing to say so.
    TELEMETRY_SCALAR_KEYS = (
        "srvq/util_frac", "srvq/perplexity", "srvq/dead_codes", "srvq/batch_perplexity",
        "srvq/recon_rmse8", "srvq/recon_psnr", "srvq/active_code_frac",
    )
    TELEMETRY_ARRAY_KEYS = (
        "srvq/util_frac_slot", "srvq/perplexity_slot", "srvq/dead_codes_slot",
        "srvq/batch_perplexity_slot", "srvq/util_frac_round",
    )

    def __init__(self, config: Mapping):
        super().__init__()
        self.config = dict(config)
        c = self.config

        # THE PAGE IS THE RENDERER'S PAGE AND THE PATCH IS THE RENDERER'S PATCH. these
        # are not choices this file makes; image_arms.PAGE_W/PAGE_H/PATCH/N_CH fix them,
        # and a config that disagrees with the corpus it reads will fail on the first
        # batch's reshape rather than silently model a different image.
        self.page_h = cfg_get(c, "page_height", types=int)
        self.page_w = cfg_get(c, "page_width", types=int)
        self.channels = cfg_get(c, "channels", types=int)
        # ONE square patch edge, not a (height, width) pair. the pair existed to express
        # non-square tiles, which existed to express a glyph-shaped prior on a 1-bit
        # raster; there is no such prior on a continuous-tone RGB page and a rectangular
        # patch would be an unmotivated inductive-bias choice.
        self.patch = cfg_get(c, "patch", types=int)
        if self.page_h % self.patch or self.page_w % self.patch:
            raise ConfigError(
                f"srvq patch {self.patch} does not divide the page "
                f"{self.page_h}x{self.page_w}")
        self.grid_h, self.grid_w = self.page_h // self.patch, self.page_w // self.patch
        self.tokens = self.grid_h * self.grid_w
        self.features = self.patch * self.patch * self.channels

        self.width = cfg_get(c, "width", types=int)
        self.heads = cfg_get(c, "heads", types=int)
        self.ff_mult = cfg_get(c, "ff_mult", 4, types=int)
        self.slots = cfg_get(c, "slots", types=int)
        self.rounds = cfg_get(c, "rounds", types=int)
        self.code_count = self.slots * self.rounds
        self.codebook_size = cfg_get(c, "codebook_size", types=int)
        self.code_dimension = cfg_get(c, "code_dimension", types=int)
        self.code_token_base = cfg_get(c, "code_token_base", 0, types=int)
        norm_kind = cfg_choice(c, "norm", NORM_KINDS, default="rmsnorm")
        selection = cfg_choice(c, "selection", SELECTION_KINDS, default="nearest")

        self.encoder = _SupportEncoder(
            tokens=self.tokens, features=self.features, width=self.width, heads=self.heads,
            layers=cfg_get(c, "encoder_layers", types=int), ff_mult=self.ff_mult,
            norm_kind=norm_kind)
        self.quantizer = SupportConditionedRVQ(
            width=self.width, heads=self.heads, ff_mult=self.ff_mult, slots=self.slots,
            rounds=self.rounds, codebook_size=self.codebook_size,
            code_dimension=self.code_dimension, selection=selection, norm_kind=norm_kind)
        self.decoder = _CodeConditionedDecoder(
            rounds=self.rounds, slots=self.slots, code_dimension=self.code_dimension,
            target_tokens=self.tokens, target_features=self.features, width=self.width,
            heads=self.heads, ff_mult=self.ff_mult,
            layers=cfg_get(c, "decoder_layers", 2, types=int), norm_kind=norm_kind)

        # --- objective weights: they travel with their terms, never folded in -------------
        self.reconstruction_weight = float(cfg_get(c, "reconstruction_weight", 1.0,
                                                   types=(int, float)))
        self.codebook_weight = float(cfg_get(c, "codebook_weight", 1.0, types=(int, float)))
        self.commitment_weight = float(cfg_get(c, "commitment_weight", 0.25,
                                               types=(int, float)))
        # THERE IS NO ink_pos_weight, NO DECISION THRESHOLD AND NO BINARY DECISION.  the
        # reconstruction objective is mean squared error against continuous samples in
        # [0, 1]; there is nothing to threshold, so there is nothing to disagree about.

        # --- presence-prefix curriculum ---------------------------------------------------
        # ROUND granularity, always. see deviation 3 in the file header: slots within a
        # round are computed jointly, so a mid-round cut declares absent some slots
        # produced by the same op as the slots kept. `prefix_depth_granularity` was a
        # config key offering the reference's position granularity and is DELETED.
        probs = cfg_get(c, "prefix_depth_probabilities", types=list)
        if len(probs) != self.rounds:
            raise ConfigError(
                f"srvq prefix_depth_probabilities has {len(probs)} entries; it must have "
                f"one per round ({self.rounds}); entry i weights a prefix of i+1 rounds")
        if any((not isinstance(p, (int, float))) or isinstance(p, bool) or p < 0
               for p in probs):
            raise ConfigError("srvq prefix_depth_probabilities must be non-negative numbers")
        if float(sum(probs)) <= 0.0:
            raise ConfigError(
                "srvq prefix_depth_probabilities sum to 0; every prefix depth would be "
                "impossible and torch.multinomial would raise on the first step")
        self.register_buffer("prefix_depth_probabilities",
                             torch.tensor([float(p) for p in probs], dtype=torch.float32),
                             persistent=False)

        # --- utilization telemetry.  INSTRUMENT, NOT CONTROLLER --------------------------
        # Nothing in any forward path reads this buffer, and no parameter is ever written
        # from it.  See the header: there is no anti-collapse machinery in this file.
        self.utilization_ema_decay = float(cfg_get(c, "utilization_ema_decay", 0.99,
                                                   types=(int, float)))
        if not 0.0 <= self.utilization_ema_decay < 1.0:
            raise ConfigError("srvq utilization_ema_decay must be in [0, 1)")
        self.dead_code_threshold = float(cfg_get(c, "dead_code_threshold", 1e-3,
                                                 types=(int, float)))
        self.register_buffer(
            "code_usage_ema",
            torch.zeros(self.rounds, self.slots, self.codebook_size, dtype=torch.float32),
            persistent=True)

        # every shape assertion this module could ever want lives here, at construction.
        if self.width % self.heads:
            raise ConfigError(f"srvq width {self.width} not divisible by heads {self.heads}")
        if self.code_token_base < 0:
            raise ConfigError("srvq code_token_base must be >= 0")

    # -- shape helpers ---------------------------------------------------------------------

    def telemetry_array_shapes(self):
        """{name: shape} for TELEMETRY_ARRAY_KEYS, so the array sidecar can size its
        pinned buffer at construction rather than from the first batch it happens to
        see."""
        return {k: ((self.rounds,) if k == "srvq/util_frac_round"
                    else (self.rounds, self.slots))
                for k in self.TELEMETRY_ARRAY_KEYS}

    def image_to_support(self, samples):
        """[B, page_h, page_w, channels] -> [B, tokens, features].

        Patch-major (row-major over the patch grid), then row-major within the patch, then
        channel.  The channel axis is INSIDE the feature vector rather than being a batch
        axis: the three channels of a subpixel-antialiased glyph edge are correlated by
        construction (see image_arms arm 2), and a codec that quantizes them independently
        cannot represent that correlation at any rate."""
        b = samples.size(0)
        x = samples.reshape(b, self.grid_h, self.patch, self.grid_w, self.patch,
                            self.channels)
        x = x.permute(0, 1, 3, 2, 4, 5).reshape(b, self.tokens, self.features)
        return x

    def support_to_image(self, patches):
        """[B, tokens, features] -> [B, page_h, page_w, channels].  Inverse of the above."""
        b = patches.size(0)
        x = patches.reshape(b, self.grid_h, self.grid_w, self.patch, self.patch,
                            self.channels)
        x = x.permute(0, 1, 3, 2, 4, 5).reshape(b, self.page_h, self.page_w, self.channels)
        return x

    def rate_bits_per_page(self):
        """the codec's RATE: code_count * log2(codebook_size) bits per page.

        A property of the code layout, so it is arithmetic and needs no data. Matching it
        to JPEG XL q90 is a comparison against the corpus's recorded per-document
        `jxl_bytes`, which is a MEASUREMENT and is not made here or defaulted anywhere."""
        return self.code_count * math.log2(self.codebook_size)

    def sample_active_codes(self, batch, *, device=None, generator=None):
        """Draw explicit nested-prefix lengths from the configured distribution -> [B] int64.

        Reference: `SRVQChannel.sample_active_codes`.  The `+1`, and the `*slots` that
        makes the cut a ROUND boundary, is what guarantees active_codes >= slots >= 1,
        which is what keeps the prior-code attention from ever seeing a fully masked key
        row.  Entry i of the distribution weights a prefix of i+1 rounds.  Called by the
        TRAINER, once per step, outside the compiled region; it allocates a [B] device
        tensor and syncs nothing."""
        p = self.prefix_depth_probabilities
        if device is not None and p.device != device:
            p = p.to(device)
        drawn = torch.multinomial(p, batch, replacement=True, generator=generator)
        return (drawn + 1) * self.slots

    def build_decoder_stream(self, code_tokens, *, seq_len, pad_token_id, eos_token_id,
                             active_codes=None):
        """[B, code_count] code ids -> (targets, decoder_input_ids), both [B, seq_len] int64.

        THIS IS THE SEAM WHERE A TARGET STOPS BEING DATA.  Under the analytic tokenizer the
        decoder targets were a column of the npz; here they are an argmax over this
        module's own parameters, rebuilt every step.  The row is laid out exactly as
        `paired_loader`'s is, so every mask, every convention and every downstream assert
        keeps meaning what it meant:

            targets            [ c_0 ... c_{n-1}  eos  pad ... ]
            decoder_input_ids  [ pad  c_0 ... c_{n-1}  eos  pad ... ]

        i.e. decoder_input_ids is targets rolled right by one with a pad rolled in, which is
        `t5_utils`' convention and the "position 0's decoder input is the rolled-in pad"
        invariant that mtp_head._select_anchors depends on (it forces anchors >= 1 so that
        no attention row is fully masked).  Padding is trailing-only, which is the other
        invariant paired_loader.validate_decoder_pad_convention exists to pin.

        `active_codes` [B] is the presence prefix the curriculum drew.  n = active_codes
        TRUNCATES the target row to the depth the codec was actually run at.  That is not
        cosmetic: with a prefix draw, rounds >= the drawn depth were computed but declared
        absent, the decoder never consumed them and the reconstruction loss never saw them,
        so their argmax ids are not the ids a full-depth encode would have produced.
        Training the trunk to predict them would be training it on noise.  None = every
        code present, the full 'code_count' row.

        Static shapes, tensor-only, no host sync and no python branch on a tensor value.
        The one python comparison is `seq_len` against `code_count`, two construction-time
        ints -- the same kind of check mtp_head.forward makes on len(borrowed_kvs)."""
        if seq_len < self.code_count + 2:
            raise ConfigError(
                f"seq_len {seq_len} cannot hold the decoder row: 1 rolled-in pad + "
                f"code_count {self.code_count} codes + 1 eos = {self.code_count + 2}")
        b, dev = code_tokens.size(0), code_tokens.device
        codes = code_tokens.to(torch.int64)
        body = torch.cat(
            [codes, torch.full((b, seq_len - self.code_count), pad_token_id,
                               dtype=torch.int64, device=dev)], dim=1)
        if active_codes is None:
            n = torch.full((b, 1), self.code_count, dtype=torch.int64, device=dev)
        else:
            n = active_codes.to(device=dev, dtype=torch.int64).reshape(b, 1)
        pos = torch.arange(seq_len, device=dev)[None, :]
        targets = torch.where(pos < n, body,
                              torch.full_like(body, pad_token_id))
        targets = torch.where(pos == n, torch.full_like(body, eos_token_id), targets)
        # roll right by one with a pad rolled in. written as a cat rather than
        # torch.roll + an in-place write to column 0, which is the same row without the
        # mutation -- and without depending on the last column happening to be pad.
        decoder_input_ids = torch.cat(
            [torch.full((b, 1), pad_token_id, dtype=torch.int64, device=dev),
             targets[:, :-1]], dim=1)
        return targets, decoder_input_ids

    # -- telemetry --------------------------------------------------------------------------

    @torch.no_grad()
    def _update_and_report_utilization(self, codes, present):
        """codes/present [B, rounds, slots] -> detached device tensors.  No sync, no format.

        `present` matters: a code position that the presence prefix declared absent was
        still ARGMAXed (slots in a round are computed jointly), and counting it would
        overstate utilization at shallow prefix depths."""
        rs, k = self.rounds * self.slots, self.codebook_size
        flat = codes.reshape(-1, rs).transpose(0, 1).contiguous()          # [R*S, B]
        w = present.reshape(-1, rs).transpose(0, 1).to(torch.float32)      # [R*S, B]
        counts = torch.zeros(rs, k, dtype=torch.float32, device=codes.device)
        counts.scatter_add_(1, flat, w)

        batch_p = counts / counts.sum(dim=1, keepdim=True).clamp_min(1.0)
        batch_perplexity = torch.exp(
            -(batch_p * torch.log(batch_p.clamp_min(1e-12))).sum(dim=1))

        # EVAL BATCHES DO NOT MOVE THE EMA. d = 1.0 leaves the buffer exactly as it was
        # (mul by 1, add with alpha 0) while still reporting the window and this batch's
        # own perplexity, so a validation pass reads the instrument without writing to it.
        # written as a value rather than a branch: same kernels either way, nothing to
        # recompile, and no path where the update is silently skipped in training.
        d = self.utilization_ema_decay if self.training else 1.0
        self.code_usage_ema.mul_(d).add_(counts.reshape(self.rounds, self.slots, k),
                                         alpha=1.0 - d)
        ema = self.code_usage_ema
        ema_p = ema / ema.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        perplexity = torch.exp(-(ema_p * torch.log(ema_p.clamp_min(1e-12))).sum(dim=-1))
        alive = ema > self.dead_code_threshold
        util_slot = alive.to(torch.float32).mean(dim=-1)                   # [R, S]
        dead_slot = (~alive).sum(dim=-1).to(torch.float32)                 # [R, S]
        return {
            "srvq/util_frac_slot": util_slot,
            "srvq/util_frac_round": util_slot.mean(dim=-1),
            "srvq/util_frac": util_slot.mean(),
            "srvq/perplexity_slot": perplexity,
            "srvq/perplexity": perplexity.mean(),
            "srvq/dead_codes_slot": dead_slot,
            "srvq/dead_codes": dead_slot.sum(),
            "srvq/batch_perplexity_slot": batch_perplexity.reshape(self.rounds, self.slots),
            "srvq/batch_perplexity": batch_perplexity.mean(),
        }

    # -- forward ----------------------------------------------------------------------------

    def forward(self, samples, *, active_codes=None, teacher_codes=None, sample=False,
                generator=None, source_present=None):
        """samples [B, page_h, page_w, channels] float in [0, 1] -- the JPEG XL q90 decode,
        via `samples_from_uint8`.  Returns SRVQOutput.

        `source_present` defaults to all-true: the page is a fixed size and every patch
        token is real.  It is kept as an argument for faithfulness to the reference and
        because a future variable-size page would need it."""
        batch = samples.size(0)
        support_in = self.image_to_support(samples)
        if source_present is None:
            source_present = torch.ones((batch, self.tokens), dtype=torch.bool,
                                        device=samples.device)
        support = self.encoder(support_in, source_present)
        q = self.quantizer(support, source_present=source_present,
                           active_codes=active_codes, teacher_codes=teacher_codes,
                           sample=sample, generator=generator)

        recon_patches = self.decoder(q.straight_through_vectors, q.present)
        recon = self.support_to_image(recon_patches)

        # THE ONE RECONSTRUCTION TERM.  mean squared error against continuous samples in
        # [0, 1].  The decoder emits an unbounded value and it is NOT squashed: a sigmoid
        # would make the gradient vanish exactly at the saturated background and the
        # saturated ink, which is most of the page, and clamping would zero the gradient
        # outside [0, 1] and stall a patch that starts on the wrong side. The error at a
        # sample that predicts out of range is real error and the term should feel it.
        recon_loss = F.mse_loss(recon.float(), samples.float())

        loss_terms = {
            "srvq_recon": (recon_loss, self.reconstruction_weight),
            "srvq_codebook": (q.codebook_loss, self.codebook_weight),
            "srvq_commit": (q.commitment_loss, self.commitment_weight),
        }
        telemetry = dict(self._update_and_report_utilization(q.codes, q.present))
        with torch.no_grad():
            # RMSE IN 8-BIT CODE VALUES, and the PSNR that follows from it. this is the
            # SAME definition image_arms.render_page reports for the q90 round trip
            # (`q90_rmse` / `q90_psnr`), so the codec and the reference codec are quoted on
            # one scale. the reconstruction is clamped to the representable range FOR THE
            # METRIC ONLY -- a metric quoted against 8-bit sRGB may not credit or charge a
            # model for predicting a sample that could not be stored -- and never for the
            # objective, which is the tensor above.
            err8 = (recon.float().clamp(0.0, 1.0) - samples.float()) * 255.0
            mse8 = (err8 ** 2).mean()
            telemetry["srvq/recon_rmse8"] = mse8.sqrt()
            telemetry["srvq/recon_psnr"] = \
                10.0 * torch.log10(255.0 ** 2 / mse8.clamp_min(1e-12))
            telemetry["srvq/active_code_frac"] = q.present.to(torch.float32).mean()

        return SRVQOutput(
            quantized=q,
            code_tokens=q.codes.reshape(batch, self.code_count) + self.code_token_base,
            code_present=q.present.reshape(batch, self.code_count),
            reconstruction=recon,
            # {name: (tensor, weight)} -- LossBundle.aux shape, nothing pre-weighted.
            loss_terms=loss_terms,
            telemetry=telemetry,
        )

    # -- the codes-only reconstruction path (sampling / rendering) --------------------------

    def decode_from_code_tokens(self, code_tokens, *, present=None):
        """[B, code_count] vocab ids (as the t5 decoder emits them) ->
        [B, page_h, page_w, channels] reconstructed samples.

        This is what a renderer calls: no encoder, no support, no ground-truth image.
        `present` [B, code_count] bool defaults to all-true; pass a prefix mask to render a
        truncated code stream (the presence-prefix curriculum is exactly what makes that
        meaningful).

        THERE IS NO SECOND DECODE PATH.  `decode_to_image_tokens`, which packed a
        thresholded reconstruction back into the 480-token bit-packing, is deleted with the
        bit-packing.  A caller that wants 8-bit sRGB does `(x.clamp(0, 1) * 255).round()`
        at the point of display, which is a display concern and not the codec's."""
        batch = code_tokens.size(0)
        codes = (code_tokens.to(torch.int64) - self.code_token_base).reshape(
            batch, self.rounds, self.slots)
        if present is None:
            present = torch.ones((batch, self.rounds, self.slots), dtype=torch.bool,
                                 device=code_tokens.device)
        else:
            present = present.reshape(batch, self.rounds, self.slots)
        vectors = self.quantizer.lookup(codes)
        return self.support_to_image(self.decoder(vectors, present))
