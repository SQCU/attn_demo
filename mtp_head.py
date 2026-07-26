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
# attn_impl: "dense" (masked SDPA) | "flex" (flex_attention + BlockMask). THAT IS ALL.
#
# the hand-rolled "decomposed" / "own_decomposed" arms were deleted 2026-07-24 after
# the post-mortem. they were the SpecDec fast-training trick (flash pieces over
# mask-free context chunks, merged by fp32 logsumexp) and they could not have won:
# every query computed o_c/lse_c for EVERY full chunk and then discarded the
# non-qualifying rows afterwards with torch.where(qual, lse_c, -inf). key-work per
# query was 3*128 (full chunks) + 128 (partial chunk) = 512 == the dense key count
# EXACTLY. the decomposition bought static shapes by throwing away the sparsity it
# existed to exploit, then charged gathers and a merge on top. the null result lives
# in the readme and in bench_mtp_arms.py; it does not need 250 lines of maintained
# gather/einsum/logsumexp machinery to stay true.
#
# the flex arm's BlockMask is built from cheap conservative BOUNDS by flex_masks.py --
# never from a materialized dense mask. see that module's contract: full-blocks must be
# a subset of truly-full, partial-blocks a superset of any-allowed, and demoting full to
# partial is always safe. both historical builders here were over-claims in the unsafe
# direction (a block straddling the pad boundary declared full; a min/max hull over a
# gapped own-window union) -- and under the contract the second of those is not a bug at
# all, just a legal superset that mask_mod cleans up in-kernel.
# tests/test_flex_block_mask_equivalence.py pins the MTP composition; the generic
# primitives are pinned by tests/test_flex_masks.py.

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
FLEX_BLOCK = fm.DEFAULT_BLOCK   # flex_attention's tile size; both mask dims must be a multiple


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
        impl = config["mtp"].get("attn_impl", "dense")
        assert impl in ("dense", "flex"), (
            f"attn_impl={impl!r}: only 'dense' and 'flex' survive. the hand-rolled "
            f"'decomposed'/'own_decomposed' arms were deleted 2026-07-24 (see readme; "
            f"they computed the dense key count anyway).")
        self.attn_impl = impl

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

    # ---------------- dense (masked-SDPA) paths ----------------

    def attn_own(self, inner, canonical, cos_q, sin_q, cos_can, sin_can, mask):
        # keys = [T canonical history rows ++ A*K block rows]; window/causality live in `mask`
        B, Q, C = inner.size()
        q, k, v = self._own_qkv(inner, canonical, cos_q, sin_q, cos_can, sin_can)
        y = nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            attn_mask=mask[:, None, :, :], scale=self.scale)
        y = y.transpose(1, 2).contiguous().view(B, Q, C)
        return self.attnoutproj(y)

    def attn_borrowed(self, inner, borrowed_k, borrowed_v, cos_q, sin_q, mask):
        # borrowed_k/v: [B, T, H, dh] straight from a trunk decoder block's self_attn,
        # already qknormed + rotarized at positions 0..T-1. we only make queries.
        B, Q, C = inner.size()
        q = self._borrow_q(inner, cos_q, sin_q, borrowed_v.dtype)
        y = nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2), borrowed_k.transpose(1, 2), borrowed_v.transpose(1, 2),
            attn_mask=mask[:, None, :, :], scale=self.scale)
        y = y.transpose(1, 2).contiguous().view(B, Q, C)
        return self.attnoutproj(y)

    # ---------------- shared projection/rotary (identical across arms) -------------

    def _own_qkv(self, inner, canonical, cos_q, sin_q, cos_can, sin_can):
        q = self._shape(self.queryproj(inner))
        k_blk = self._shape(self.keyproj(inner))
        v_blk = self._shape(self.valueproj(inner))
        k_can = self._shape(self.keyproj(canonical))
        v_can = self._shape(self.valueproj(canonical))
        q = apply_rotarizer_emb(self.projnorm(q), cos_q, sin_q)
        k_blk = apply_rotarizer_emb(self.projnorm(k_blk), cos_q, sin_q)  # block keys sit at query positions
        k_can = apply_rotarizer_emb(self.projnorm(k_can), cos_can, sin_can)
        k = torch.cat([k_can, k_blk], dim=1)
        v = torch.cat([v_can, v_blk], dim=1)
        # the qk-norm can hand back fp32 under autocast while the value projection stays
        # at the autocast dtype. SDPA reconciles silently; flex_attention validates and
        # throws. either way an fp32 q/k against a bf16 v is a 32bpa attention wearing a
        # 16bpa label, so both arms land on v's dtype -- which IS the autocast dtype in
        # training and fp32 in the fp32 parity tests. no widening anywhere.
        dt = v.dtype
        return q.to(dt), k.to(dt), v

    def _borrow_q(self, inner, cos_q, sin_q, dt):
        q = self._shape(self.queryproj(inner))
        return apply_rotarizer_emb(self.projnorm(q), cos_q, sin_q).to(dt)  # see _own_qkv

    # ---------------- flex_attention paths ----------------

    def attn_own_flex(self, inner, canonical, cos_q, sin_q, cos_can, sin_can, block_mask):
        # identical projections/rotary/dtype to the dense own path; only the mask differs
        B, Q, C = inner.size()
        q, k, v = self._own_qkv(inner, canonical, cos_q, sin_q, cos_can, sin_can)
        y = flex_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                           block_mask=block_mask, scale=self.scale)
        y = y.transpose(1, 2).contiguous().view(B, Q, C)
        return self.attnoutproj(y)

    def attn_borrowed_flex(self, inner, borrowed_k, borrowed_v, cos_q, sin_q, block_mask):
        B, Q, C = inner.size()
        dt = borrowed_v.dtype
        q = self._borrow_q(inner, cos_q, sin_q, dt)
        y = flex_attention(q.transpose(1, 2), borrowed_k.transpose(1, 2).to(dt),
                           borrowed_v.transpose(1, 2),
                           block_mask=block_mask, scale=self.scale)
        y = y.transpose(1, 2).contiguous().view(B, Q, C)
        return self.attnoutproj(y)

    # ---------------- forward ----------------

    def forward(self, x, *, cos_q, sin_q, mask=None, canonical=None, cos_can=None, sin_can=None,
                borrowed_k=None, borrowed_v=None, flex_mask=None):
        inner = self.layerwisenorm(x)
        if self.attn_impl == "flex":
            if self.own_kv:
                attn_out = self.attn_own_flex(inner, self.layerwisenorm(canonical),
                                              cos_q, sin_q, cos_can, sin_can, flex_mask)
            else:
                attn_out = self.attn_borrowed_flex(inner, borrowed_k, borrowed_v,
                                                   cos_q, sin_q, flex_mask)
        else:
            if self.own_kv:
                attn_out = self.attn_own(inner, self.layerwisenorm(canonical),
                                         cos_q, sin_q, cos_can, sin_can, mask)
            else:
                attn_out = self.attn_borrowed(inner, borrowed_k, borrowed_v, cos_q, sin_q, mask)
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
        self.attn_impl = mcfg.get("attn_impl", "dense")      # "dense" | "flex"
        assert self.attn_impl in ("dense", "flex"), \
            f"attn_impl={self.attn_impl!r}: 'decomposed'/'own_decomposed' were deleted, see readme"
        # "random" (default) subsamples the valid positions afresh every step. "topk" is
        # the ORIGINAL behaviour and is a known bug kept only for reproducing old runs:
        # topk over a 0/1 validity vector is deterministic and tie-breaks to low indices,
        # so the same A positions -- the top A/T of the raster -- were anchored on every
        # step of every epoch, and the objective never saw the rest of the sequence.
        self.anchor_sampling = mcfg.get("anchor_sampling", "random")
        assert self.anchor_sampling in ("random", "topk"), self.anchor_sampling
        # NOTE: `flex_mask_build` and `flex_mask_compile` are gone. the block masks are
        # built from conservative bounds by flex_masks.py, entirely inside whatever
        # compiled region the head is already in -- measured on torch 2.5.1, constructing
        # a BlockMask directly produces ZERO dynamo graph breaks, so there is no eager
        # island left to configure. a config carrying the old keys is rejected rather
        # than silently ignored.
        for dead in ("flex_mask_build", "flex_mask_compile"):
            assert dead not in mcfg, (
                f"mtp.{dead} no longer exists: the mask build has no eager island and no "
                f"arithmetic-vs-create_block_mask choice to make. delete the key.")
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

        if self.attn_impl == "flex":
            T = config["training_seqlen"]
            AK = min(self.num_anchors, T) * self.depth
            # construction time, so it is free. the block-diagonal builder handles
            # depth not dividing the tile size on its own (it just lists two kv blocks);
            # what it cannot handle is a q/kv LENGTH that is not a multiple of the tile.
            fm.assert_block_aligned(FLEX_BLOCK, num_anchors_times_depth=AK,
                                    training_seqlen=T, own_kv_len=T + AK)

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
        if self.anchor_sampling == "random":
            # uniform random subsample of the valid positions, without replacement, at a
            # fixed output size: rand in [0,1) for valid, -1 for invalid, take the top A.
            # invalid positions can only be selected once the valid ones are exhausted,
            # and then they carry score -1, which is exactly the keep test.
            score = torch.rand(validity.shape, device=targets.device, dtype=torch.float32)
            score = score.masked_fill(~validity, -1.0)
        else:
            score = validity.float()          # legacy deterministic top-third behaviour
        picked = torch.topk(score, A, dim=1)
        keep = picked.values >= 0 if self.anchor_sampling == "random" else picked.values > 0
        # un-kept anchors route to T-1 (finite full-prefix attention, excluded from loss).
        # then SORT ascending so the anchor layout is monotonic; every downstream gather
        # (pos, rows, targets, valid) derives from the sorted tensor, so the loss is
        # permutation-consistent for free.
        anchors_raw = torch.where(keep, picked.indices, torch.full_like(picked.indices, T - 1))
        anchors, order = torch.sort(anchors_raw, dim=1)
        return anchors, keep.gather(1, order)

    # ---- what this head attends to, stated twice: once as mask_mods (in-kernel, for
    # the flex arm) and once as dense bool tensors (for the dense SDPA arm and for the
    # equivalence test). the flex arm NEVER calls reference_masks -- building a
    # [B, Q, KV] tensor to describe a mask is the exact O(S^2) traffic flex exists to
    # avoid, and at the real shapes it is 136 MB per microbatch against ~133 KB of
    # block tensors. lint_mask_traffic.py enforces that mechanically.

    def mask_mods(self, anchor_per_q, dec_pad, T, A, K):
        """(borrow_mod, own_mod) as flex mask_mods, composed from flex_masks primitives.

        borrow layers: a PREFIX mask -- keys 0..anchor, minus padding.
        own layer: a concatenated key space,
            [ 0, T)      canonical history: a sliding WINDOW (anchor-W, anchor], minus padding
            [ T, T+A*K)  the block rows: BLOCK-DIAGONAL in groups of K (an anchor's slots
                         see each other bidirectionally).
        each closes only over anchor_per_q [B, A*K] and dec_pad [B, T]."""
        borrow_mod = fm.prefix_mask_mod(anchor_per_q, dec_pad)
        own_mod = fm.concat_kv_mask_mod(
            splits=(T, A * K),
            mods=(fm.window_mask_mod(anchor_per_q, self.own_window, dec_pad),
                  fm.group_mask_mod(K, kv_offset=T)))
        return borrow_mod, own_mod

    def block_masks(self, anchors, anchor_per_q, dec_pad, T, A, K):
        """the two BlockMasks, from conservative bounds only. O(n_q_blocks *
        n_kv_blocks) plus one O(B*T) pass over dec_pad; nothing here is O(Q*KV).

        anchors are sorted ascending and each q block spans a contiguous run of them, so
        the per-q-block bound range is a strided GATHER rather than a reduction."""
        blk = FLEX_BLOCK
        n_kvb_can = T // blk
        key_any, key_all = fm.key_block_validity(dec_pad, blk)
        lo, hi = fm.qblock_bounds(anchor_per_q, blk, monotonic=True)

        borrow_occ = fm.prefix_blocks(lo, hi, n_kvb_can, blk, key_any, key_all)
        canon_occ = fm.window_blocks(lo, hi, self.own_window, n_kvb_can, blk, key_any)
        diag_occ = fm.group_diagonal_blocks(
            n_q_blocks=(A * K) // blk, group_size=K, n_kv_blocks=(A * K) // blk,
            block=blk, batch=dec_pad.size(0), kv_offset=0, device=dec_pad.device)
        own_occ = fm.concat_kv_blocks(canon_occ, diag_occ)

        borrow_mod, own_mod = self.mask_mods(anchor_per_q, dec_pad, T, A, K)
        return (fm.build_block_mask(borrow_occ, borrow_mod, blk),
                fm.build_block_mask(own_occ, own_mod, blk))

    def reference_masks(self, anchor_per_q, dec_pad, T, A, K):
        """dense bool masks [True = attend], for the DENSE SDPA arm and the tests.

        the flex arm does not use this and must not: see the note above. it stays the
        single readable definition of the head's masks, and the equivalence test checks
        the block bounds against it at tiny shapes.

        borrow layers: keys 0..anchor, minus padding.
        own layer: [ canonical keys in (anchor-W, anchor] minus padding
                   ++ the A*K block rows, bidirectional within an anchor's K slots ]."""
        B = dec_pad.size(0)
        dev = dec_pad.device
        j = torch.arange(T, device=dev)[None, None, :]       # key positions [1,1,T]
        aq = anchor_per_q[:, :, None]                        # [B, A*K, 1]
        dp = dec_pad[:, None, :]                             # [B, 1, T]
        borrow_mask = (j <= aq) & dp
        canon_ok = borrow_mask & (aq - self.own_window < j)
        qi = torch.arange(A * K, device=dev)
        same_anchor = (qi[:, None] // K) == (qi[None, :] // K)  # intra-block bidirectional
        own_mask = torch.cat([canon_ok, same_anchor[None].expand(B, -1, -1)], dim=-1)
        return borrow_mask, own_mask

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

        # the two arms build DIFFERENT things and only one of them is built per run.
        # BOTH borrow layers share one BlockMask (same anchors, same padding), so it is
        # built once per step, not once per layer.
        borrow_mask = own_mask = None
        own_flex_bm = borrow_flex_bm = None
        if self.attn_impl == "flex":
            borrow_flex_bm, own_flex_bm = self.block_masks(
                anchors, anchor_per_q, dec_pad, T, A, K)
        else:
            borrow_mask, own_mask = self.reference_masks(anchor_per_q, dec_pad, T, A, K)

        x = self.own_layer(rows, cos_q=cos_q, sin_q=sin_q, mask=own_mask,
                           canonical=decoder_hidden, cos_can=cos_can, sin_can=sin_can,
                           flex_mask=own_flex_bm)
        for layer, (bk, bv) in zip(self.borrowed, borrowed_kvs):
            x = layer(x, cos_q=cos_q, sin_q=sin_q, mask=borrow_mask,
                      borrowed_k=bk, borrowed_v=bv, flex_mask=borrow_flex_bm)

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
