# mtp_head.py -- joint-pretraining block-MTP head for PGPT_Lformer (T5 mode)
#
# adapted from Dash-Crystal/SpeculativeDecoding specdec/models/heads/kv_block_mtp.py,
# with the frozen-teacher parts amputated: no candidate-soft TV loss, no route_mass,
# no 2048-centroid unembed (our vocab IS 2048 -- one token per cluster, lol).
# what survives the transplant:
#   * slot embeddings + parallel K-token block prediction (one forward, K futures)
#   * Q-only "borrowed KV" layers that read the trunk decoder's own (post-qknorm,
#     post-rotary) K/V for free context access
#   * one "own" attention layer with a small canonical-history window W and a
#     zero-init output gate so the new branch starts residual-neutral
# the head shares the trunk's embedder + tokenpicker_head (deepseek-v3 style MTP),
# so its CE gradients flow straight into the trunk. that's the experiment.
#
# training semantics: for anchor position t and slot k in 1..K, predict targets[t+k]
# (the trunk's own head already handles targets[t]). hard labels only. per-slot CE is
# normalized per-valid-token and decayed exp(-k/gamma).
#
# ---------------------------------------------------------------------------------
# THERE IS ONE ATTENTION IMPLEMENTATION: flex_attention over BlockMasks built from
# conservative bounds by flex_masks.py. it is not a config key, it is not selectable,
# and `attn_impl` does not exist.
#
# the history, so nobody re-derives it. three implementations were written and measured:
#   * the hand-rolled "decomposed" / "own_decomposed" arms (the SpecDec fast-training
#     trick: flash pieces over mask-free context chunks, merged by fp32 logsumexp) could
#     not have won -- every query computed o_c/lse_c for EVERY full chunk and discarded
#     the non-qualifying rows afterwards, so key-work per query was 3*128 + 128 = 512 ==
#     the dense key count EXACTLY. deleted 2026-07-24.
#   * masked SDPA over a dense bool [B, A*K, T] mask. it lost, twice over. passing an
#     attn_mask to SDPA makes the FLASH backend ineligible, and loader.py disables the
#     math backend, so it ran mem-efficient reading a [B, H, Q, KV] mask out of HBM --
#     a surcharge measured in the trunk at T/(4*dim) of the K/V traffic, 17% at T=512
#     and 58% at T=1792. deleted 2026-07-25 (restored-and-deleted; see below).
#   * flex_attention with BlockMasks built from bounds.
#
# the reason to prefer the second is ARITHMETIC, not a benchmark. a dense mask costs
# B*H*Q*KV bytes that must be written and then read back; a block mask costs one entry
# per tile. at this study's shapes, computed from the construction and not from any run:
# borrow 125.8 MB dense vs 13.5 KB of block tensors (9,102x), own 283.1 MB vs 28.8 KB
# (9,596x). that ratio is derived from the shapes and cannot be argued with.
#
# there IS a microbenchmark agreeing with it -- bench_mtp_arms.py on an H200 at B=32
# T=512 dim=768 L=6 gave 49.09 ms/step and 8678 MiB for flex against 51.16 and 8930 for
# dense -- but it is a synthetic-shape microbenchmark, NOT a training run, and it is
# recorded here as corroboration only. no training run of this study has ever completed,
# so nothing here rests on one. do not promote that number to the justification: the
# consolidation this file reverses was itself carried by a benchmark number that had
# expired, and a benchmark that happens to still agree is the same kind of evidence.
#
# an earlier consolidation deleted the wrong one of those two: it kept dense on the
# strength of a "flex ties dense" measurement taken BEFORE the bounds rewrite. this file
# is the reversal. there is still exactly one mechanism -- the block-mask construction in
# MTPBlockHead.block_masks() below -- and it has two EXECUTION modes, not two
# implementations: on cuda inductor lowers and fuses flex_attention, on cpu (torch 2.5.1
# has no cpu lowering) it runs eagerly, correct and slow. that is adequate for the suite
# and it is not a reason for a second mask.

import math
import warnings

import torch
import torch.nn as nn
from torch.nn.attention.flex_attention import flex_attention

import flex_masks as fm

# reuse trunk idioms -- do not duplicate. pgptlformer imports us lazily inside
# PGPT_Lformer.__init__ so this back-import does not go circular at module load.
from pgptlformer import getnorm, swiglu, apply_rotarizer_emb

NEG_INF = float("-inf")
FLEX_BLOCK = fm.DEFAULT_BLOCK   # flex_attention's tile size on both mask axes


# ---------------------------------------------------------------------------------
# dtype policy
# ---------------------------------------------------------------------------------
# the study's requirement is 16 bits per weight and 16 bits per activation on BOTH
# sides of every comparison. inside this head that means: attention (QK^T, softmax, PV)
# runs at whatever dtype the surrounding autocast produced for the value projection,
# which is bf16 in training and fp32 in the fp32 parity tests. the ONLY deliberate
# widening left in this file is `logits.float()` before cross_entropy -- CE over a 2048
# vocab in bf16 loses ~3 decimal digits of the log-sum-exp and is the standard fp32
# island everywhere else in this repo too (pgptlformer.py does the same for the trunk).
# lint_attention_dtypes.py enforces that list; tests/test_attention_dtype_lint.py fails
# the suite if a new widening site appears. nothing checks dtypes per step.

_DTYPE_WARNED = False


def check_declared_attn_dtype(model, autocast_dtype, device_type="cuda"):
    """ONE-SHOT, construction-time. call from the trainer after the model is built and
    before the loop, only ever once per process. if (and only if) the config declared
    mtp.attn_dtype, verify the arm will actually realize it and warn if not.

    deliberately NOT a per-step assert and NOT inside forward(): a dtype check in the
    hot path costs a graph break, and a `.item()`/`.any()` check costs a device sync.
    the config declares an intent once, so it gets validated once."""
    global _DTYPE_WARNED
    head = getattr(model, "mtp_head", None)
    if head is None or _DTYPE_WARNED:
        return
    declared = head.declared_attn_dtype
    if declared is None:
        return          # no intent declared -> no check, no cost, nothing.
    _DTYPE_WARNED = True
    realized = autocast_dtype if autocast_dtype is not None else next(model.parameters()).dtype
    if realized != declared:
        warnings.warn(
            f"mtp.attn_dtype declares {declared} but the trainer's autocast will realize "
            f"{realized} on {device_type}: the arms are NOT dtype-matched and any speed "
            f"comparison against another arm is confounded. (warned once)",
            RuntimeWarning, stacklevel=2)


_DTYPE_ALIASES = {"bfloat16": torch.bfloat16, "bf16": torch.bfloat16,
                  "float16": torch.float16, "fp16": torch.float16,
                  "float32": torch.float32, "fp32": torch.float32}


class mtp_layer(nn.Module):
    """one head layer in the vit22 parallel idiom: single pre-norm feeds attn + ffn,
    summed with the skip. attn output rides a zero-init gate and denseproj_out is
    zero-init, so at init the whole layer is the identity map. own_kv=True gives the
    layer its own K/V projections (canonical stream + intra-block); own_kv=False is a
    Q-only layer that consumes borrowed trunk K/V."""

    def __init__(self, config, own_kv):
        super().__init__()
        self.dim = config["dim"]
        self.dim_head = config["dim_head"]
        self.heads = config["headcount"]
        self.own_kv = own_kv
        self.scale = self.dim_head**-0.5

        self.layerwisenorm = getnorm(config["layerwisenorm"], shape=self.dim)
        self.projnorm = getnorm(config["qknorm"], shape=[config["headcount"], config["dim_head"]])

        self.queryproj = nn.Linear(self.dim, self.dim, bias=False)
        if own_kv:
            self.keyproj = nn.Linear(self.dim, self.dim, bias=False)
            self.valueproj = nn.Linear(self.dim, self.dim, bias=False)
        self.attnoutproj = nn.Linear(self.dim, self.dim, bias=True)
        self.attn_gate = nn.Parameter(torch.zeros(1))  # residual-neutral at init

        denseproj_inner_dim = self.dim * config["ff_mult"]
        self.fused_denseproj_in = nn.Linear(self.dim, denseproj_inner_dim * 2, bias=True)
        self.dense_swiggy = swiglu()
        self.denseproj_out = nn.Linear(denseproj_inner_dim, self.dim, bias=True)
        self.denseproj_out.weight.data.zero_()  # ungated ffn branch also starts at 0
        self.denseproj_out.bias.data.zero_()

    def _shape(self, x):
        B, N, _ = x.size()
        return x.view(B, N, self.heads, self.dim_head)

    # ---------------- the flex_attention paths (the only ones) ----------------

    def attn_own(self, inner, canonical, cos_q, sin_q, cos_can, sin_can, block_mask, kv_pad):
        # keys = [T+kv_pad canonical history rows ++ A*K block rows]; window, causality
        # and the intra-block diagonal all live in `block_mask`'s mask_mod, evaluated
        # in-kernel inside partial blocks and never read from memory.
        B, Q, C = inner.size()
        q, k, v = self._own_qkv(inner, canonical, cos_q, sin_q, cos_can, sin_can, kv_pad)
        y = flex_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                           block_mask=block_mask, scale=self.scale)
        y = y.transpose(1, 2).contiguous().view(B, Q, C)
        return self.attnoutproj(y)

    def attn_borrowed(self, inner, borrowed_k, borrowed_v, cos_q, sin_q, block_mask):
        # borrowed_k/v: [B, T, H, dh] straight from a trunk decoder block's self_attn,
        # already qknormed + rotarized at positions 0..T-1. we only make queries.
        B, Q, C = inner.size()
        dt = borrowed_v.dtype
        q = self._borrow_q(inner, cos_q, sin_q, dt)
        y = flex_attention(q.transpose(1, 2), borrowed_k.transpose(1, 2).to(dt),
                           borrowed_v.transpose(1, 2),
                           block_mask=block_mask, scale=self.scale)
        y = y.transpose(1, 2).contiguous().view(B, Q, C)
        return self.attnoutproj(y)

    # ---------------- shared projection/rotary -------------

    def _own_qkv(self, inner, canonical, cos_q, sin_q, cos_can, sin_can, kv_pad=0):
        q = self._shape(self.queryproj(inner))
        k_blk = self._shape(self.keyproj(inner))
        v_blk = self._shape(self.valueproj(inner))
        k_can = self._shape(self.keyproj(canonical))
        v_can = self._shape(self.valueproj(canonical))
        q = apply_rotarizer_emb(self.projnorm(q), cos_q, sin_q)
        k_blk = apply_rotarizer_emb(self.projnorm(k_blk), cos_q, sin_q)  # block keys sit at query positions
        k_can = apply_rotarizer_emb(self.projnorm(k_can), cos_can, sin_can)
        if kv_pad:
            # the own layer's key space is a CONCATENATION, and flex_masks.concat_kv_blocks
            # requires every sub-space but the last to end on a tile edge -- otherwise one
            # 128-wide block would hold both canonical keys and block rows and neither
            # operand's occupancy would describe it. so the canonical sub-space is padded
            # up to the tile with keys that dec_pad marks invalid: they are never listed
            # live, never claimed full, and never read. kv_pad is 0 for every shipped
            # config (training_seqlen 384 and 512 are both multiples of 128).
            k_can = nn.functional.pad(k_can, (0, 0, 0, 0, 0, kv_pad))
            v_can = nn.functional.pad(v_can, (0, 0, 0, 0, 0, kv_pad))
        k = torch.cat([k_can, k_blk], dim=1)
        v = torch.cat([v_can, v_blk], dim=1)
        # the qk-norm can hand back fp32 under autocast while the value projection stays
        # at the autocast dtype. flex_attention VALIDATES q/k/v dtypes and throws on a
        # mismatch; an fp32 q/k against a bf16 v would in any case be a 32bpa attention
        # wearing a 16bpa label, so everything lands on v's dtype -- which IS the autocast
        # dtype in training and fp32 in the fp32 tests. no widening anywhere.
        dt = v.dtype
        return q.to(dt), k.to(dt), v

    def _borrow_q(self, inner, cos_q, sin_q, dt):
        q = self._shape(self.queryproj(inner))
        return apply_rotarizer_emb(self.projnorm(q), cos_q, sin_q).to(dt)  # see _own_qkv

    # ---------------- forward ----------------

    def forward(self, x, *, cos_q, sin_q, block_mask=None, canonical=None,
                cos_can=None, sin_can=None, borrowed_k=None, borrowed_v=None, kv_pad=0):
        inner = self.layerwisenorm(x)
        if self.own_kv:
            attn_out = self.attn_own(inner, self.layerwisenorm(canonical),
                                     cos_q, sin_q, cos_can, sin_can, block_mask, kv_pad)
        else:
            attn_out = self.attn_borrowed(inner, borrowed_k, borrowed_v, cos_q, sin_q, block_mask)
        dense_out = self.denseproj_out(self.dense_swiggy(self.fused_denseproj_in(inner)))
        return x + self.attn_gate * attn_out + dense_out


class MTPBlockHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        mcfg = config["mtp"]
        self.dim = config["dim"]
        self.dim_head = config["dim_head"]
        self.depth = mcfg.get("depth", 4)                    # K future slots
        self.alpha = mcfg.get("alpha", 0.2)                  # weight vs main loss
        self.gamma = mcfg.get("slot_decay_gamma", 2.0)       # exp(-k/gamma) slot decay
        self.own_window = mcfg.get("own_window", 64)         # W canonical history
        self.num_anchors = mcfg.get("num_anchors", 160)      # A, static for compile
        # KEYS THAT NO LONGER EXIST, rejected rather than ignored -- a config still
        # carrying one is a config whose author believes something untrue about the run.
        # the single source of the list is model_schema.DEAD_MTP_KEYS; it is imported
        # rather than re-spelled so the two cannot drift.
        from model_schema import DEAD_MTP_KEYS
        for dead in DEAD_MTP_KEYS:
            assert dead not in mcfg, (
                f"mtp.{dead} no longer exists; delete the key. see model_schema.py.")
        declared = mcfg.get("attn_dtype", None)
        assert declared is None or declared in _DTYPE_ALIASES, \
            f"mtp.attn_dtype={declared!r} not one of {sorted(_DTYPE_ALIASES)}"
        self.declared_attn_dtype = _DTYPE_ALIASES[declared] if declared else None
        self.pad_token_id = config["pad_token_id"]

        # --- borrow_layers validation. `zip(self.borrowed, borrowed_kvs)` truncates to
        # the shorter side without a word, so an index >= num_layers used to silently
        # delete a head layer (never executed, never gradient-updated, no error), and an
        # unsorted list silently SWAPPED the K/V between head layers -- the head's order
        # follows this config list, the trunk's capture order follows depth. both are
        # construction-time facts, so both are checked here, once, for free.
        raw_borrow = list(mcfg.get("borrow_layers", [2, 5]))
        num_layers = config["num_layers"]
        assert len(raw_borrow) > 0, "mtp.borrow_layers is empty: the head would have no context layers"
        assert len(set(raw_borrow)) == len(raw_borrow), \
            f"mtp.borrow_layers has duplicates: {raw_borrow}. the trunk captures each layer once."
        for li in raw_borrow:
            assert isinstance(li, int) and 0 <= li < num_layers, (
                f"mtp.borrow_layers contains {li!r}, which is not a valid decoder index for "
                f"num_layers={num_layers}. out-of-range indices used to be dropped silently.")
        # capture order in pgptlformer.forward_t5 is ascending decoder depth; store sorted
        # so head layer i always consumes trunk block borrow_layers[i]'s K/V.
        self.borrow_layers = sorted(raw_borrow)

        # anchor-row inputs: cat[token_emb, final_decoder_hidden] -> dim
        self.pre_projection = nn.Linear(2 * self.dim, self.dim, bias=False)
        self.slot_emb = nn.Parameter(torch.randn(self.depth, self.dim) * 0.02)

        self.own_layer = mtp_layer(config, own_kv=True)
        self.borrowed = nn.ModuleList([mtp_layer(config, own_kv=False) for _ in self.borrow_layers])

        # head-local rotary table for positions 0..T+K-1. the trunk rotarizer caches on
        # seq_len and can only emit positions 0..L-1, so it cannot serve offset queries.
        # bf16 on purpose: the trunk's rotarizer emits bf16 cos/sin, and the borrowed K
        # this head queries against was phased with THOSE tables. matching the trunk's
        # rotary precision is a correctness constraint, not a dtype accident.
        base = config.get("rotary_embedding_base", 1000)
        max_pos = config["training_seqlen"] + self.depth
        inv_freq = (base ** (torch.arange(0, self.dim_head, 2).float() / self.dim_head)) ** -1
        reg_freqs = torch.outer(torch.arange(max_pos).float(), inv_freq)
        self.register_buffer("cos_table", reg_freqs.cos().bfloat16(), persistent=False)
        self.register_buffer("sin_table", reg_freqs.sin().bfloat16(), persistent=False)

        # normalized slot weights, fixed
        w = torch.exp(-torch.arange(1, self.depth + 1).float() / self.gamma)
        self.register_buffer("slot_weights", w / w.sum(), persistent=False)

        # --- the tau probe (mtp_instrumentation.TauProbe), or None.
        # per-slot CE is summed over (batch, anchor) at the bottom of forward() and
        # divided by that slot's valid count, which reduces AWAY the anchor-position axis
        # -- the only axis the DeepSeek joint-MTP hypothesis is about ("later anchors have
        # better tau, because a later anchor's residual stream has accumulated more
        # self-coordination"). the quantity exists one line before it is thrown out. an
        # attached probe keeps it, binned against a caller-supplied label axis.
        # None means one python identity test per forward and nothing else: no tensor, no
        # kernel, no transfer. it is a plain attribute rather than a config key on purpose
        # -- the two shipped arms differ by the `mtp` block and nothing else, and a
        # measurement must not become part of that difference. the BASE arm has no head at
        # all, so the control (TauProbe.observe_main) is driven from outside either way.
        self.tau_probe = None

    def _rot(self, pos):
        # pos [B, N] -> cos/sin [B, N, 1, dh/2] for apply_rotarizer_emb broadcasting
        return self.cos_table[pos][:, :, None, :], self.sin_table[pos][:, :, None, :]

    def _select_anchors(self, targets, T, A):
        """[B, A] anchor positions, ascending, plus a [B, A] keep mask. static shapes
        throughout (no nonzero(), no data-dependent slicing) so nothing recompiles."""
        validity = targets != self.pad_token_id
        # position 0's decoder INPUT is always the rolled-in pad token (t5_utils
        # convention), so an anchor at 0 would have zero attendable history keys ->
        # fully-masked SDPA row -> NaN. anchors >= 1 guarantee at least one real key.
        validity[:, 0] = False
        # THE ONE SAMPLER: a uniform random subsample of the valid positions, without
        # replacement, at a fixed output size -- rand in [0,1) for valid, -1 for invalid,
        # take the top A. invalid positions can only be selected once the valid ones are
        # exhausted, and then they carry score -1, which is exactly the keep test.
        #
        # the legacy `anchor_sampling="topk"` alternative is deleted, not defaulted-off.
        # it was topk over a 0/1 validity vector, which is deterministic and tie-breaks to
        # low indices, so the same A positions were anchored on every step of every epoch
        # and the objective never saw the rest of the sequence. that is a bug, and a bug
        # is not an arm.
        score = torch.rand(validity.shape, device=targets.device, dtype=torch.float32)
        score = score.masked_fill(~validity, -1.0)
        picked = torch.topk(score, A, dim=1)
        keep = picked.values >= 0
        # un-kept anchors route to T-1 (finite full-prefix attention, excluded from loss).
        # then SORT ascending so the anchor layout is monotonic; every downstream gather
        # (pos, rows, targets, valid) derives from the sorted tensor, so the loss is
        # permutation-consistent for free.
        anchors_raw = torch.where(keep, picked.indices, torch.full_like(picked.indices, T - 1))
        anchors, order = torch.sort(anchors_raw, dim=1)
        return anchors, keep.gather(1, order)

    @staticmethod
    def canonical_kv_pad(T, block=FLEX_BLOCK):
        """how many invalid keys the canonical sub-space is padded with so the block-row
        sub-space starts on a tile edge. 0 whenever T is already a multiple of the tile,
        which is every shipped config."""
        return -T % block

    def block_masks(self, anchor_per_q, dec_pad_padded, T_pad, A, K):
        """THE definition of what this head attends to, and the only one.

        borrow layers: a PREFIX mask -- keys 0..anchor, minus padding.
        own layer: a concatenated key space,
            [0, T_pad)          canonical history: a sliding WINDOW (anchor-W, anchor],
                                minus padding.
            [T_pad, T_pad+A*K)  the block rows: BLOCK-DIAGONAL in groups of K, so an
                                anchor's K slots see each other bidirectionally.

        it is stated ONCE, as a mask_mod -- a function of (b, h, q_idx, kv_idx) that flex
        evaluates in-kernel, on registers, inside partial blocks only. the BlockMask
        beside it is not a second statement of the same thing: it is a conservative
        BOUND on where the mask_mod can be true, and flex_masks.py's contract says
        exactly how conservative it is allowed to be (full must be a subset of
        truly-all-allowed, live a superset of any-allowed, and demoting full to partial
        is always safe). a bound that is too loose costs kernel time and cannot change a
        single attention weight, because the mask_mod runs inside every partial block and
        filters exactly.

        the whole construction is O(n_q_blocks * n_kv_blocks) plus one O(B*T) pass over
        dec_pad. nothing here is O(Q*KV) -- lint_mask_traffic.py enforces that, both by
        scanning this file and by auditing every tensor this method allocates.

        anchors are sorted ascending and each q block therefore spans a contiguous run of
        them, so the per-q-block bound range is a strided GATHER, not a reduction."""
        blk = FLEX_BLOCK
        AK = A * K
        # the concat precondition, checked on python ints: free, and it is the invariant
        # canonical_kv_pad() exists to maintain.
        fm.assert_block_aligned(blk, canonical_key_space=T_pad)
        n_kvb_can = T_pad // blk
        n_qb = -(-AK // blk)

        key_any, key_all = fm.key_block_validity(dec_pad_padded, blk)
        lo, hi = fm.qblock_bounds(anchor_per_q, blk, monotonic=True)

        borrow_occ = fm.prefix_blocks(lo, hi, n_kvb_can, blk, key_any, key_all)
        canon_occ = fm.window_blocks(lo, hi, self.own_window, n_kvb_can, blk, key_any)
        diag_occ = fm.group_diagonal_blocks(
            n_q_blocks=n_qb, group_size=K, n_kv_blocks=n_qb, block=blk,
            batch=dec_pad_padded.size(0), kv_offset=0, device=dec_pad_padded.device)
        own_occ = fm.concat_kv_blocks(canon_occ, diag_occ)

        dev = dec_pad_padded.device
        borrow_mod = fm.prefix_mask_mod(anchor_per_q, dec_pad_padded)
        own_mod = fm.concat_kv_mask_mod(
            splits=(T_pad, AK), device=dev,
            mods=(fm.window_mask_mod(anchor_per_q, self.own_window, dec_pad_padded),
                  fm.group_mask_mod(K, kv_offset=T_pad, device=dev)))
        return (fm.build_block_mask(borrow_occ, borrow_mod, blk),
                fm.build_block_mask(own_occ, own_mod, blk))

    def forward(self, decoder_hidden, decoder_input_ids, targets, decoder_padding_mask,
                borrowed_kvs, embedder, tokenpicker_head):
        B, T = decoder_input_ids.shape
        A, K = min(self.num_anchors, T), self.depth
        dev = decoder_input_ids.device
        # construction-time fact, checked here because it is the only place that knows
        # how many K/V the trunk actually handed over. cheap python len() on a list --
        # no tensor read, no device sync, no graph break.
        assert len(borrowed_kvs) == len(self.borrowed), (
            f"trunk captured {len(borrowed_kvs)} K/V pairs but the head has "
            f"{len(self.borrowed)} borrow layers (borrow_layers={self.borrow_layers}). "
            f"zip() would have dropped a head layer silently.")

        anchors, keep = self._select_anchors(targets, T, A)
        pos = anchors[:, :, None] + torch.arange(1, K + 1, device=dev)  # [B, A, K] = t+k
        pos_flat = pos.reshape(B, A * K)
        anchor_per_q = anchors[:, :, None].expand(B, A, K).reshape(B, A * K)

        # ---- block rows: pre_projection(cat[emb(token_t), h_t]) + slot_emb[k]
        idx = anchors[:, :, None].expand(-1, -1, self.dim)
        h_anchor = decoder_hidden.gather(1, idx)             # [B, A, dim]
        emb_anchor = embedder(decoder_input_ids.gather(1, anchors))
        emb_anchor = nn.functional.rms_norm(emb_anchor, (emb_anchor.size(-1),))  # trunk-style emb norm
        rows = self.pre_projection(torch.cat([emb_anchor, h_anchor], dim=-1))
        rows = (rows[:, :, None, :] + self.slot_emb[None, None, :, :]).reshape(B, A * K, self.dim)

        # ---- rotary phases: queries+block-keys at t+k, canonical keys at 0..T-1
        cos_q, sin_q = self._rot(pos_flat.clamp(max=self.cos_table.size(0) - 1))
        can_pos = torch.arange(T, device=dev)[None, :].expand(B, T)
        cos_can, sin_can = self._rot(can_pos)
        dec_pad = decoder_padding_mask.bool()
        # the mask_mods index dec_pad by kv_idx over the TILED key axis, so it is padded
        # to the tile once, with False: those keys are invalid, and every builder and
        # every mod reads the same padded vector. O(B*T), once per step.
        kv_pad = self.canonical_kv_pad(T)
        dec_pad_padded = nn.functional.pad(dec_pad, (0, kv_pad)) if kv_pad else dec_pad

        # BOTH borrow layers share one BlockMask (same anchors, same padding), so it is
        # built once per step, not once per layer.
        borrow_bm, own_bm = self.block_masks(anchor_per_q, dec_pad_padded, T + kv_pad, A, K)

        x = self.own_layer(rows, cos_q=cos_q, sin_q=sin_q, block_mask=own_bm,
                           canonical=decoder_hidden, cos_can=cos_can, sin_can=sin_can,
                           kv_pad=kv_pad)
        for layer, (bk, bv) in zip(self.borrowed, borrowed_kvs):
            x = layer(x, cos_q=cos_q, sin_q=sin_q, block_mask=borrow_bm,
                      borrowed_k=bk, borrowed_v=bv)

        # ---- shared unembed + hard-label CE, per-slot per-valid-token
        x = nn.functional.rms_norm(x, (x.size(-1),))
        logits = tokenpicker_head(x)
        logits = 30 * torch.tanh(logits / 30)  # @Grad62304977, matching the trunk
        # DELIBERATE WIDENING (the only one in this file): cross_entropy's log-sum-exp
        # over 2048 logits in bf16 loses ~3 decimal digits and the gradient with it. the
        # trunk head does exactly the same at pgptlformer.py:610. this is the fp32 island
        # in an otherwise 16bpa path; see lint_attention_dtypes.py's allowlist.
        logits = logits.float()

        tgt_idx = pos_flat.clamp(max=T - 1)
        mtp_targets = targets.gather(1, tgt_idx)             # [B, A*K]
        valid = (pos_flat < T) & keep[:, :, None].expand(B, A, K).reshape(B, A * K) \
            & (mtp_targets != self.pad_token_id)

        ce = nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)), mtp_targets.reshape(-1), reduction='none'
        ).view(B, A, K)
        valid = valid.view(B, A, K)

        # POSITION-RESOLVED TAU, taken here because here is where the data already is.
        # `ce` and `valid` are [B, A, K] for exactly one more line; the reduction below
        # collapses (B, A) and the anchor axis stops existing. see mtp_instrumentation's
        # TAU block for what the probe does with it and why the boundary needs two
        # populations. detached: this is a measurement, not a term.
        if self.tau_probe is not None:
            self.tau_probe.observe_mtp(
                ce=ce.detach(), valid=valid, logits=logits.detach(),
                targets=mtp_targets, anchors=anchors, target_pos=pos_flat, seq_len=T)

        valid = valid.float()
        loss_per_slot = (ce * valid).sum(dim=(0, 1)) / valid.sum(dim=(0, 1)).clamp(min=1)  # [K]
        return (self.slot_weights * loss_per_slot).sum()
