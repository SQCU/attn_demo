from dc_attention.layer import DCAttentionConfig, DCAttentionLayer, RMSNorm
from de_fault_transformer.ffn import SwiGLUFFN
from de_fault_transformer.gated_attention import GatedAttention
from de_fault_transformer.layers import PreNormDenseTransformerBlock


def attention(spec):
    # qk_norm + qk_scale=1.0: per-head RMSNorm on Q and K after projection (the
    # Gemma-4 stabilization; the norm absorbs 1/sqrt(d)). Attention logits are then
    # bounded by cosine geometry -- no scale is free to run.
    # rope_kind pinned to "standard" (reviewed): DCA's default is "householder", a
    # LEARNED positional basis -- a mechanism nobody asked for arriving by default.
    # Standard fixed rotary is the established practice this stack claims.
    return DCAttentionLayer(DCAttentionConfig(
        head_dim=spec.width.head,
        num_heads=spec.width.heads,
        hidden_dim=spec.width.model,
        rope_dims=[spec.width.head // 2],
        base=spec.rope.base,
        ctx_len=spec.mask.ctx_len,
        qk_norm=True,
        qk_scale=1.0,
        rope_kind="standard",
        rope_theta=spec.rope.base,
    ))


def block(spec):
    return PreNormDenseTransformerBlock(
        norm1=RMSNorm(spec.width.model, eps=spec.norm.eps),
        attention=GatedAttention(spec.width.model, attention(spec)),
        norm2=RMSNorm(spec.width.model, eps=spec.norm.eps),
        ffn=SwiGLUFFN(spec.width.model, spec.width.ff),
    )


def norm(spec):
    return RMSNorm(spec.width.model, eps=spec.norm.eps)
