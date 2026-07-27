from dc_attention.layer import DCAttentionConfig, DCAttentionLayer, RMSNorm
from de_fault_transformer.ffn import SwiGLUFFN
from de_fault_transformer.gated_attention import GatedAttention
from de_fault_transformer.layers import PreNormDenseTransformerBlock


def attention(spec):
    return DCAttentionLayer(DCAttentionConfig(
        head_dim=spec.width.head,
        num_heads=spec.width.heads,
        hidden_dim=spec.width.model,
        rope_dims=[spec.width.head // 2],
        base=spec.rope.base,
        ctx_len=spec.mask.ctx_len,
    ))


def cross_attention(spec):
    return DCAttentionLayer(DCAttentionConfig(
        head_dim=spec.width.head,
        num_heads=spec.width.heads,
        hidden_dim=spec.width.model,
        kv_hidden_dim=spec.width.model,
        rope_dims=[],
        ctx_len=spec.mask.ctx_len,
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
