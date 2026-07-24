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
# attn_impl == "decomposed": the SpecDec fast-training trick (docs/FAST_TRAINING.md),
# adapted so it stays vectorized at our shapes. instead of one masked SDPA per layer
# (bool mask -> mem-efficient backend, never flash), split the mask's structure into
# mask-free pieces and merge them EXACTLY via fp32 logsumexp:
#   borrow layers: 3 mask-free flash SDPA calls over fully-covered context chunks
#     (non-qualifying query rows neutralized with lse=-inf -- static shapes, no
#     data-dependent slicing) + one vectorized fp32 partial-chunk piece gathered
#     PER ANCHOR (not per query; all K slots share the anchor's chunk).
#   own layer: no SDPA and no merge at all -- exact windowed gather (W keys) concat
#     intra-block keys (K) -> ONE softmax over W+K keys. ~17x FLOP cut vs masking
#     a [Q, T+Q] key space down to 68 live keys per query.
# the DSpark variant of this trick degenerated to O(B*anchors) kernel launches (see
# their FAST_TRAINING.md caveat + the .item()-sync postmortem); everything here is
# O(1) launches in B and A, no python loops over anchors, no host syncs.

import math
import torch
import torch.nn as nn
from torch.nn.attention.flex_attention import flex_attention, create_block_mask, BlockMask

# reuse trunk idioms -- do not duplicate. pgptlformer imports us lazily inside
# PGPT_Lformer.__init__ so this back-import does not go circular at module load.
from pgptlformer import getnorm, swiglu, apply_rotarizer_emb

NEG_INF = float("-inf")


@torch.compiler.disable
def _build_flex_masks(anchor_per_q, dec_pad, W, T, A, K, B, dev):
    """block-mask construction is data-dependent (anchors) so it must run per batch, but
    create_block_mask is not dynamo-traceable in torch 2.5.1 (inspect.signature inside) --
    so it lives in this deliberate eager island. flex_attention itself stays compiled."""
    apq, dp = anchor_per_q, dec_pad

    def borrow_mm(b, h, q_idx, kv_idx):
        return (kv_idx <= apq[b, q_idx]) & dp[b, kv_idx]

    def own_mm(b, h, q_idx, kv_idx):
        a = apq[b, q_idx]
        can = (kv_idx < T) & (kv_idx <= a) & (kv_idx > a - W) \
            & dp[b, kv_idx.clamp(max=T - 1)]
        blk = (kv_idx >= T) & ((kv_idx - T) // K == q_idx // K)
        return can | blk

    borrow_bm = create_block_mask(borrow_mm, B, None, A * K, T, device=dev)
    own_bm = create_block_mask(own_mm, B, None, A * K, T + A * K, device=dev)
    return borrow_bm, own_bm


@torch.compiler.disable
def _build_flex_masks_manual(anchors, anchor_per_q, dec_pad, W, T, A, K, B, dev):
    """same BlockMasks as _build_flex_masks but constructed arithmetically from the SORTED
    anchors instead of evaluating mask_mod over the whole grid -- create_block_mask costs
    ~7ms/microbatch in eager (untraceable in 2.5.1), which eats flex's kernel win. sorted
    anchors mean each 128-row q-block spans a contiguous anchor range, so per-q-block
    [min,max] anchor arithmetic decides block liveness exactly. mask_mods are still attached
    for correctness inside partial blocks. requires A*K %% 128 == 0 (config guard in init)."""
    BS = 128
    n_qb = (A * K) // BS
    apg = anchors.view(B, n_qb, BS // K)          # anchors grouped per q-block [B,n_qb,32]
    amin, amax = apg.amin(-1), apg.amax(-1)       # [B, n_qb]
    apq, dp = anchor_per_q, dec_pad

    def borrow_mm(b, h, q_idx, kv_idx):
        return (kv_idx <= apq[b, q_idx]) & dp[b, kv_idx]

    def own_mm(b, h, q_idx, kv_idx):
        a = apq[b, q_idx]
        can = (kv_idx < T) & (kv_idx <= a) & (kv_idx > a - W) \
            & dp[b, kv_idx.clamp(max=T - 1)]
        blk = (kv_idx >= T) & ((kv_idx - T) // K == q_idx // K)
        return can | blk

    n_kvb = T // BS
    jb = torch.arange(n_kvb, device=dev)                       # kv-block index [n_kvb]
    # dec_pad is trailing-only by construction (roll-by-1 + right-padded targets), so the
    # real-key region is 1..last_real. a FULL block must contain no pad keys -- without this
    # term, blocks past the pad boundary (reachable via un-kept T-1 anchors) get declared
    # full and skip the mask_mod, silently attending padding (caught by the equivalence test).
    last_real = dec_pad.long().sum(-1)                         # [B]
    lr = last_real[:, None, None]
    # borrow: block j has any live key iff amax >= j*BS and the block starts in-real;
    # FULL iff every row attends the whole block AND the block is entirely real
    # (block 0 is never full: key 0 is the rolled-in pad). partial = live & ~full.
    live = (amax[:, :, None] >= jb[None, None, :] * BS) & (jb[None, None, :] * BS <= lr)
    full = (amin[:, :, None] >= jb[None, None, :] * BS + BS - 1) \
        & (jb[None, None, :] > 0) & (jb[None, None, :] * BS + BS - 1 <= lr)
    part = live & ~full

    def pack(m):
        # bool [B,n_qb,n_kvb] -> (num_blocks [B,1,n_qb] int32, indices [B,1,n_qb,n_kvb] int32)
        num = m.sum(-1, dtype=torch.int32)[:, None, :]
        idx = torch.argsort(m.int(), dim=-1, descending=True, stable=True).to(torch.int32)[:, None, :, :]
        return num, idx

    bp_num, bp_idx = pack(part)
    bf_num, bf_idx = pack(full)
    borrow_bm = BlockMask.from_kv_blocks(bp_num, bp_idx, bf_num, bf_idx,
                                         BLOCK_SIZE=BS, mask_mod=borrow_mm)

    # own: canonical windows (a-W, a] do NOT union contiguously within a q-block (anchors
    # spaced wider than W leave gaps, unlike borrow's nested causal prefixes), so min/max
    # arithmetic over-lists gap blocks. exact per-anchor interval test instead -- a kv-block
    # is live iff SOME anchor's window intersects it inside the real-key region.
    # [B, n_qb, anchors_per_block, n_kvb] bools: tiny. always partial (W < BS); plus the
    # block-diagonal own-rows kv-block n_kvb + qb index.
    a4 = apg[:, :, :, None]                                            # [B,n_qb,32,1]
    j4 = jb[None, None, None, :] * BS                                  # block start
    left = torch.maximum(torch.maximum(a4 - W + 1, torch.ones_like(a4)), j4)
    right = torch.minimum(torch.minimum(a4, last_real[:, None, None, None]), j4 + BS - 1)
    can_part = (left <= right).any(dim=2)                              # [B,n_qb,n_kvb]
    diag = torch.zeros(B, n_qb, n_qb, dtype=torch.bool, device=dev)
    qbi = torch.arange(n_qb, device=dev)
    diag[:, qbi, qbi] = True
    own_part = torch.cat([can_part, diag], dim=-1)                     # [B,n_qb,n_kvb+n_qb]
    op_num, op_idx = pack(own_part)
    of_num = torch.zeros_like(op_num)
    of_idx = torch.zeros_like(op_idx)
    own_bm = BlockMask.from_kv_blocks(op_num, op_idx, of_num, of_idx,
                                      BLOCK_SIZE=BS, mask_mod=own_mm)
    return borrow_bm, own_bm


def _chunk_lse(qh, kc, scale):
    """fp32 logsumexp of q@k^T for one context chunk, autocast-proof. kept as a top-level
    function so it can ride torch.utils.checkpoint: recomputing it in backward (a) saves the
    [B,H,Q,Wc] score tensor and (b) dodges a torch 2.5.1 inductor miscompile (illegal memory
    access) in the fused cast+matmul backward kernel at B=32 that eager/checkpointed forms
    don't trigger."""
    with torch.autocast(device_type=qh.device.type, enabled=False):
        return torch.logsumexp(
            torch.matmul(qh.float(), kc.float().transpose(-1, -2)) * scale, dim=-1)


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
        # "dense" | "decomposed" | "own_decomposed" (hybrid: manual own layer, dense borrow --
        # measured on H200: full decomposition loses on the borrow layers, see readme)
        # | "flex": torch flex_attention with a block mask -- the mask's structure expressed
        # directly to one fused kernel. no gathers, no merge, differentiable lse.
        impl = config["mtp"].get("attn_impl", "dense")
        if impl == "own_decomposed":
            self.attn_impl = "decomposed" if own_kv else "dense"
        else:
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
        y = nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            attn_mask=mask[:, None, :, :], scale=self.scale)
        y = y.transpose(1, 2).contiguous().view(B, Q, C)
        return self.attnoutproj(y)

    def attn_borrowed(self, inner, borrowed_k, borrowed_v, cos_q, sin_q, mask):
        # borrowed_k/v: [B, T, H, dh] straight from a trunk decoder block's self_attn,
        # already qknormed + rotarized at positions 0..T-1. we only make queries.
        B, Q, C = inner.size()
        q = self._shape(self.queryproj(inner))
        q = apply_rotarizer_emb(self.projnorm(q), cos_q, sin_q)
        y = nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2), borrowed_k.transpose(1, 2), borrowed_v.transpose(1, 2),
            attn_mask=mask[:, None, :, :], scale=self.scale)
        y = y.transpose(1, 2).contiguous().view(B, Q, C)
        return self.attnoutproj(y)

    # ---------------- decomposed (mask-free) paths ----------------

    def attn_own_decomposed(self, inner, canonical, cos_q, sin_q, cos_can, sin_can,
                            anchors, dec_pad, own_window):
        """window-gather (W keys) ++ intra-block (K keys) -> one softmax over W+K.
        exact vs the dense own_mask by construction: those are precisely the live keys."""
        B, Q, C = inner.size()
        A = anchors.size(1)
        K = Q // A
        W = own_window
        H, dh = self.heads, self.dim_head
        dev = inner.device

        q = self._shape(self.queryproj(inner))
        k_blk = self._shape(self.keyproj(inner))
        v_blk = self._shape(self.valueproj(inner))
        k_can = self._shape(self.keyproj(canonical))
        v_can = self._shape(self.valueproj(canonical))
        q = apply_rotarizer_emb(self.projnorm(q), cos_q, sin_q)
        k_blk = apply_rotarizer_emb(self.projnorm(k_blk), cos_q, sin_q)
        k_can = apply_rotarizer_emb(self.projnorm(k_can), cos_can, sin_can)

        # exact arange-offset window: canonical keys (anchor-W, anchor], clamped
        offs = torch.arange(W, device=dev)
        idx_raw = anchors[:, :, None] - (W - 1) + offs[None, None, :]      # [B,A,W]
        idx = idx_raw.clamp(min=0)
        bidx = torch.arange(B, device=dev)[:, None, None]
        kw = k_can[bidx, idx]                                              # [B,A,W,H,dh]
        vw = v_can[bidx, idx]
        padw = dec_pad[bidx, idx]                                          # [B,A,W]
        win_ok = (idx_raw >= 1) & padw   # position 0 is always the rolled-in pad token

        qa = q.view(B, A, K, H, dh)
        kb = k_blk.view(B, A, K, H, dh)
        vb = v_blk.view(B, A, K, H, dh)
        # exact-math zone: autocast would silently downcast these .float() matmuls back to
        # bf16 (measured: the head then trains ~10x slower -- noisy attention mixtures).
        with torch.autocast(device_type=inner.device.type, enabled=False):
            s_win = torch.einsum('bakhd,bawhd->bhakw', qa.float(), kw.float()) * self.scale
            s_win = s_win.masked_fill(~win_ok[:, None, :, None, :], NEG_INF)
            s_blk = torch.einsum('bakhd,bajhd->bhakj', qa.float(), kb.float()) * self.scale
            s = torch.cat([s_win, s_blk], dim=-1)                          # [B,H,A,K,W+K]
            p = torch.softmax(s, dim=-1)  # never all -inf: intra-block keys are unmasked
            v_cat = torch.cat([vw, vb], dim=2).float()                     # [B,A,W+K,H,dh]
            o = torch.einsum('bhakw,bawhd->bakhd', p, v_cat)
        o = o.reshape(B, Q, C).to(inner.dtype)
        return self.attnoutproj(o)

    def attn_borrowed_decomposed(self, inner, borrowed_k, borrowed_v, cos_q, sin_q,
                                 anchors, dec_pad, chunk=128):
        """3 mask-free flash SDPA calls over fully-covered ctx chunks + one vectorized
        fp32 partial-chunk piece, merged exactly via fp32 logsumexp (eagle3 algebra)."""
        B, Q, C = inner.size()
        A = anchors.size(1)
        K = Q // A
        T = borrowed_k.size(1)
        H, dh = self.heads, self.dim_head
        dev = inner.device
        Wc = chunk
        n_chunks = T // Wc
        assert n_chunks * Wc == T

        q = self._shape(self.queryproj(inner))
        q = apply_rotarizer_emb(self.projnorm(q), cos_q, sin_q)            # [B,Q,H,dh]
        qh = q.transpose(1, 2)                                             # [B,H,Q,dh]
        kh = borrowed_k.transpose(1, 2)                                    # [B,H,T,dh]
        vh = borrowed_v.transpose(1, 2)
        aq = anchors[:, :, None].expand(B, A, K).reshape(B, Q)             # anchor per query row

        outs, lses = [], []
        # ---- full chunks: unrolled python loop, static trip count (last chunk never full)
        for c in range(n_chunks - 1):
            s0 = 1 if c == 0 else 0    # key 0 is the rolled-in pad token; skip it statically
            kc = kh[:, :, c * Wc + s0:(c + 1) * Wc]
            vc = vh[:, :, c * Wc + s0:(c + 1) * Wc]
            o_c = nn.functional.scaled_dot_product_attention(qh, kc, vc, scale=self.scale)
            if torch.is_grad_enabled():
                from torch.utils.checkpoint import checkpoint
                lse_c = checkpoint(_chunk_lse, qh, kc, self.scale, use_reentrant=False)
            else:
                lse_c = _chunk_lse(qh, kc, self.scale)
            qual = (aq >= (c + 1) * Wc)                                    # [B,Q]
            lse_c = torch.where(qual[:, None, :], lse_c, torch.full_like(lse_c, NEG_INF))
            outs.append(o_c.float())
            lses.append(lse_c)

        # ---- partial chunk, gathered PER ANCHOR (all K slots share the anchor's chunk)
        cid = anchors // Wc                                                # [B,A]
        bidx = torch.arange(B, device=dev)[:, None]
        kb4 = borrowed_k.view(B, n_chunks, Wc, H, dh)
        vb4 = borrowed_v.view(B, n_chunks, Wc, H, dh)
        kw = kb4[bidx, cid]                                                # [B,A,Wc,H,dh]
        vw = vb4[bidx, cid]
        padw = dec_pad.view(B, n_chunks, Wc)[bidx, cid]                    # [B,A,Wc]
        jg = cid[:, :, None] * Wc + torch.arange(Wc, device=dev)[None, None, :]
        ok = (jg <= anchors[:, :, None]) & padw
        # INVARIANT (audit 2026-07-23): key-0 exclusion here and in the s0=1 chunk slice matches
        # the dense path only because t5_utils guarantees dec_pad[0]=False (rolled-in pad start).
        # a data path with a live position 0 would silently diverge dense vs decomposed.
        # also: un-kept anchors (routed to T-1) can land this partial row on all-padding; the
        # guard below then attends one pad key -- garbage-but-FINITE activations, excluded from
        # loss by `keep`. loss parity holds; activation parity at unkept rows deliberately not.
        # NaN guard (SpecDec's allow[...,0] |= ~allow.any(-1) in vectorized form):
        # a fully-masked row would softmax to NaN, and 0-weight * NaN is still NaN in the merge.
        first_col = (torch.arange(Wc, device=dev) == 0)
        ok = ok | (first_col[None, None, :] & ~ok.any(dim=-1, keepdim=True))

        qa = q.view(B, A, K, H, dh)
        # exact-math zone (see attn_own_decomposed for why autocast must be off here)
        with torch.autocast(device_type=inner.device.type, enabled=False):
            sB = torch.einsum('bakhd,bawhd->bhakw', qa.float(), kw.float()) * self.scale
            sB = sB.masked_fill(~ok[:, None, :, None, :], NEG_INF)
            lseB = torch.logsumexp(sB, dim=-1)                             # [B,H,A,K]
            pB = torch.softmax(sB, dim=-1)
            oB = torch.einsum('bhakw,bawhd->bhakd', pB, vw.float())        # [B,H,A,K,dh]
            outs.append(oB.reshape(B, H, Q, dh))
            lses.append(lseB.reshape(B, H, Q))

            # ---- exact fp32 merge: out = sum_i o_i * exp(lse_i - m) / sum_i exp(lse_i - m)
            lse_stack = torch.stack(lses)                                  # [P,B,H,Q]
            m = lse_stack.amax(dim=0)
            w = torch.exp(lse_stack - m[None])     # exp(-inf - m) == 0 for dead pieces
            out_stack = torch.stack(outs)                                  # [P,B,H,Q,dh]
            denom = w.sum(0).clamp(min=torch.finfo(torch.float32).tiny)
            o = (out_stack * w[..., None]).sum(0) / denom[..., None]
        o = o.transpose(1, 2).reshape(B, Q, C).to(inner.dtype)
        return self.attnoutproj(o)

    # ---------------- flex_attention paths ----------------

    def attn_own_flex(self, inner, canonical, cos_q, sin_q, cos_can, sin_can, block_mask):
        # identical projections/rotary to the dense own path; the mask lives in block_mask
        B, Q, C = inner.size()
        q = self._shape(self.queryproj(inner))
        k_blk = self._shape(self.keyproj(inner))
        v_blk = self._shape(self.valueproj(inner))
        k_can = self._shape(self.keyproj(canonical))
        v_can = self._shape(self.valueproj(canonical))
        q = apply_rotarizer_emb(self.projnorm(q), cos_q, sin_q)
        k_blk = apply_rotarizer_emb(self.projnorm(k_blk), cos_q, sin_q)
        k_can = apply_rotarizer_emb(self.projnorm(k_can), cos_can, sin_can)
        k = torch.cat([k_can, k_blk], dim=1)
        v = torch.cat([v_can, v_blk], dim=1)
        # flex_attention is NOT autocast-managed in torch 2.5.1: it validates dtypes where
        # SDPA silently casts. norm ops upcast q/k to fp32 under autocast while v stays bf16,
        # so unify on v's dtype (bf16 in training; no-op in full-fp32 runs) = SDPA semantics.
        dt = v.dtype
        y = flex_attention(q.transpose(1, 2).to(dt), k.transpose(1, 2).to(dt), v.transpose(1, 2),
                           block_mask=block_mask, scale=self.scale)
        y = y.transpose(1, 2).contiguous().view(B, Q, C)
        return self.attnoutproj(y)

    def attn_borrowed_flex(self, inner, borrowed_k, borrowed_v, cos_q, sin_q, block_mask):
        B, Q, C = inner.size()
        q = self._shape(self.queryproj(inner))
        q = apply_rotarizer_emb(self.projnorm(q), cos_q, sin_q)
        dt = borrowed_v.dtype  # see attn_own_flex dtype note
        y = flex_attention(q.transpose(1, 2).to(dt), borrowed_k.transpose(1, 2).to(dt),
                           borrowed_v.transpose(1, 2),
                           block_mask=block_mask, scale=self.scale)
        y = y.transpose(1, 2).contiguous().view(B, Q, C)
        return self.attnoutproj(y)

    # ---------------- forward ----------------

    def forward(self, x, *, cos_q, sin_q, mask=None, canonical=None, cos_can=None, sin_can=None,
                borrowed_k=None, borrowed_v=None, anchors=None, dec_pad=None, own_window=None,
                flex_mask=None):
        inner = self.layerwisenorm(x)
        if self.attn_impl == "flex":
            if self.own_kv:
                attn_out = self.attn_own_flex(inner, self.layerwisenorm(canonical),
                                              cos_q, sin_q, cos_can, sin_can, flex_mask)
            else:
                attn_out = self.attn_borrowed_flex(inner, borrowed_k, borrowed_v,
                                                   cos_q, sin_q, flex_mask)
        elif self.attn_impl == "decomposed":
            if self.own_kv:
                attn_out = self.attn_own_decomposed(inner, self.layerwisenorm(canonical),
                                                    cos_q, sin_q, cos_can, sin_can,
                                                    anchors, dec_pad, own_window)
            else:
                attn_out = self.attn_borrowed_decomposed(inner, borrowed_k, borrowed_v,
                                                         cos_q, sin_q, anchors, dec_pad)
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
        self.borrow_layers = list(mcfg.get("borrow_layers", [2, 5]))
        self.num_anchors = mcfg.get("num_anchors", 160)      # A, static for compile
        self.attn_impl = mcfg.get("attn_impl", "dense")      # "dense" | "decomposed" | "own_decomposed" | "flex"
        self.flex_mask_build = mcfg.get("flex_mask_build", "auto")  # "auto" (create_block_mask) | "manual" (arithmetic)
        self.pad_token_id = config["pad_token_id"]

        # anchor-row inputs: cat[token_emb, final_decoder_hidden] -> dim
        self.pre_projection = nn.Linear(2 * self.dim, self.dim, bias=False)
        self.slot_emb = nn.Parameter(torch.randn(self.depth, self.dim) * 0.02)

        self.own_layer = mtp_layer(config, own_kv=True)
        self.borrowed = nn.ModuleList([mtp_layer(config, own_kv=False) for _ in self.borrow_layers])

        # head-local rotary table for positions 0..T+K-1. the trunk rotarizer caches on
        # seq_len and can only emit positions 0..L-1, so it cannot serve offset queries.
        base = config.get("rotary_embedding_base", 1000)
        max_pos = config["training_seqlen"] + self.depth
        inv_freq = (base ** (torch.arange(0, self.dim_head, 2).float() / self.dim_head)) ** -1
        reg_freqs = torch.outer(torch.arange(max_pos).float(), inv_freq)
        self.register_buffer("cos_table", reg_freqs.cos().bfloat16(), persistent=False)
        self.register_buffer("sin_table", reg_freqs.sin().bfloat16(), persistent=False)

        # normalized slot weights, fixed
        w = torch.exp(-torch.arange(1, self.depth + 1).float() / self.gamma)
        self.register_buffer("slot_weights", w / w.sum(), persistent=False)

    def _rot(self, pos):
        # pos [B, N] -> cos/sin [B, N, 1, dh/2] for apply_rotarizer_emb broadcasting
        return self.cos_table[pos][:, :, None, :], self.sin_table[pos][:, :, None, :]

    def forward(self, decoder_hidden, decoder_input_ids, targets, decoder_padding_mask,
                borrowed_kvs, embedder, tokenpicker_head):
        B, T = decoder_input_ids.shape
        A, K = min(self.num_anchors, T), self.depth
        dev = decoder_input_ids.device

        # ---- anchor selection (static shapes; no nonzero() = no dynamic-shape recompiles)
        validity = (targets != self.pad_token_id).int()
        # position 0's decoder INPUT is always the rolled-in pad token (t5_utils convention),
        # so an anchor at 0 would have zero attendable history keys -> fully-masked SDPA row
        # -> NaN. anchors >= 1 guarantee at least one real key.
        validity[:, 0] = 0
        picked = torch.topk(validity, A, dim=1)
        keep = picked.values.bool()                          # [B, A] real anchors
        # un-kept anchors route to T-1 (finite full-prefix attention, excluded from loss).
        # then SORT ascending: keeps the anchor layout monotonic, which the decomposed
        # path's chunk math likes and the dense path doesn't mind. every downstream gather
        # (pos, rows, targets, valid) derives from the sorted tensor, so the loss is
        # permutation-consistent for free.
        anchors_raw = torch.where(keep, picked.indices, torch.full_like(picked.indices, T - 1))
        anchors, order = torch.sort(anchors_raw, dim=1)
        keep = keep.gather(1, order)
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

        # ---- layers. each layer resolved its own impl at init ("own_decomposed" hybrid =
        # manual own layer + dense borrow); only build the dense masks a dense layer will use.
        own_dense = self.own_layer.attn_impl == "dense"
        borrow_dense = any(l.attn_impl == "dense" for l in self.borrowed)
        own_flex_bm = borrow_flex_bm = None
        if self.attn_impl == "flex":
            # the mask STRUCTURE handed straight to flex: one block-sparse fused kernel per
            # layer, masks rebuilt per batch (anchors are data-dependent) in an eager island.
            if self.flex_mask_build == "manual" and (A * K) % 128 == 0 and T % 128 == 0:
                borrow_flex_bm, own_flex_bm = _build_flex_masks_manual(
                    anchors, anchor_per_q, dec_pad, self.own_window, T, A, K, B, dev)
            else:
                borrow_flex_bm, own_flex_bm = _build_flex_masks(
                    anchor_per_q, dec_pad, self.own_window, T, A, K, B, dev)
        causal_ok = own_mask = None
        if own_dense or borrow_dense:
            # dense masks (bool, True = attend), all pure broadcasting
            j = torch.arange(T, device=dev)[None, None, :]       # key positions [1,1,T]
            aq = anchor_per_q[:, :, None]                        # [B, A*K, 1]
            dp = dec_pad[:, None, :]                             # [B, 1, T]
            causal_ok = (j <= aq) & dp                           # borrowed layers: history <= anchor
        if own_dense:
            canon_ok = causal_ok & (aq - self.own_window < j)    # own layer canonical part: windowed
            qi = torch.arange(A * K, device=dev)
            same_anchor = (qi[:, None] // K) == (qi[None, :] // K)  # intra-block bidirectional
            own_mask = torch.cat([canon_ok, same_anchor[None].expand(B, -1, -1)], dim=-1)

        x = self.own_layer(rows, cos_q=cos_q, sin_q=sin_q, mask=own_mask,
                           canonical=decoder_hidden, cos_can=cos_can, sin_can=sin_can,
                           anchors=anchors, dec_pad=dec_pad, own_window=self.own_window,
                           flex_mask=own_flex_bm)
        for layer, (bk, bv) in zip(self.borrowed, borrowed_kvs):
            x = layer(x, cos_q=cos_q, sin_q=sin_q, mask=causal_ok,
                      borrowed_k=bk, borrowed_v=bv, anchors=anchors, dec_pad=dec_pad,
                      flex_mask=borrow_flex_bm)

        # ---- shared unembed + hard-label CE, per-slot per-valid-token
        x = nn.functional.rms_norm(x, (x.size(-1),))
        logits = tokenpicker_head(x)
        logits = 30 * torch.tanh(logits / 30)  # @Grad62304977, matching the trunk
        logits = logits.float()

        tgt_idx = pos_flat.clamp(max=T - 1)
        mtp_targets = targets.gather(1, tgt_idx)             # [B, A*K]
        valid = (pos_flat < T) & keep[:, :, None].expand(B, A, K).reshape(B, A * K) \
            & (mtp_targets != self.pad_token_id)

        ce = nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)), mtp_targets.reshape(-1), reduction='none'
        ).view(B, A, K)
        valid = valid.view(B, A, K).float()
        loss_per_slot = (ce * valid).sum(dim=(0, 1)) / valid.sum(dim=(0, 1)).clamp(min=1)  # [K]
        return (self.slot_weights * loss_per_slot).sum()
