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

import math
import torch
import torch.nn as nn

# reuse trunk idioms -- do not duplicate. pgptlformer imports us lazily inside
# PGPT_Lformer.__init__ so this back-import does not go circular at module load.
from pgptlformer import getnorm, swiglu, apply_rotarizer_emb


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

    def forward(self, x, *, cos_q, sin_q, mask, canonical=None, cos_can=None, sin_can=None,
                borrowed_k=None, borrowed_v=None):
        inner = self.layerwisenorm(x)
        if self.own_kv:
            attn_out = self.attn_own(inner, self.layerwisenorm(canonical), cos_q, sin_q, cos_can, sin_can, mask)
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
        picked = torch.topk(validity, A, dim=1)
        keep = picked.values.bool()                          # [B, A] real anchors
        anchors = picked.indices * keep                      # garbage anchors -> position 0 (always a real
                                                             # decoder token) so no row ends up keyless/NaN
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

        # ---- masks (bool, True = attend), all pure broadcasting
        j = torch.arange(T, device=dev)[None, None, :]       # key positions [1,1,T]
        aq = anchor_per_q[:, :, None]                        # [B, A*K, 1]
        dec_pad = decoder_padding_mask.bool()[:, None, :]    # [B, 1, T]
        causal_ok = (j <= aq) & dec_pad                      # borrowed layers: strictly history <= anchor
        canon_ok = causal_ok & (j > aq - self.own_window)    # own layer canonical part: windowed
        qi = torch.arange(A * K, device=dev)
        same_anchor = (qi[:, None] // K) == (qi[None, :] // K)  # intra-block bidirectional [A*K, A*K]
        own_mask = torch.cat([canon_ok, same_anchor[None].expand(B, -1, -1)], dim=-1)

        # ---- layers: own-window first, then the borrowed-KV stack
        x = self.own_layer(rows, cos_q=cos_q, sin_q=sin_q, mask=own_mask,
                           canonical=decoder_hidden, cos_can=cos_can, sin_can=sin_can)
        for layer, (bk, bv) in zip(self.borrowed, borrowed_kvs):
            x = layer(x, cos_q=cos_q, sin_q=sin_q, mask=causal_ok, borrowed_k=bk, borrowed_v=bv)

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
