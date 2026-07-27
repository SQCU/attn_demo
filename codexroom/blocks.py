import torch

from dc_attention.layer import DCAttentionConfig, DCAttentionLayer, RMSNorm
from de_fault_transformer.ffn import SwiGLUFFN
from de_fault_transformer.gated_attention import GatedAttention
from de_fault_transformer.layers import PreNormDenseTransformerBlock


def _attention_config(spec, *, cross):
    return DCAttentionConfig(
        head_dim=spec.width.head,
        num_heads=spec.width.heads,
        hidden_dim=spec.width.model,
        kv_hidden_dim=spec.width.model if cross else None,
        rope_dims=[] if cross else [spec.width.head // 2],
        mask_types=[] if cross else ["packed_doc", "causal_local"],
        local_window=spec.mask.ctx_len,
        base=spec.rope.base,
        ctx_len=spec.mask.ctx_len,
    )


def transformer_block(spec, *, cross=False):
    attention = DCAttentionLayer(_attention_config(spec, cross=cross))
    return PreNormDenseTransformerBlock(
        norm1=RMSNorm(spec.width.model, eps=spec.norm.eps),
        attention=GatedAttention(spec.width.model, attention),
        norm2=RMSNorm(spec.width.model, eps=spec.norm.eps),
        ffn=SwiGLUFFN(spec.width.model, spec.width.ff),
    )


class CausalStack(torch.nn.Module):
    """A container of imported transformer blocks with caller-supplied masks and positions."""

    def __init__(self, spec, depth):
        super().__init__()
        self.layers = torch.nn.ModuleList(
            [transformer_block(spec) for _ in range(depth)])

    def forward(self, x, masks, positions):
        if len(masks) != len(self.layers):
            raise ValueError(
                f"received {len(masks)} masks for {len(self.layers)} causal layers")
        h = x.unsqueeze(0)
        rope_positions = [positions]
        for layer, block_mask in zip(self.layers, masks):
            attended = layer.attention(
                x=layer.attention_input(h),
                block_mask=block_mask,
                positions=rope_positions,
            )
            h = layer.attention_residual(h, attended)
            h = layer.ffn_residual(h)
        return h.squeeze(0)


class CrossReadout(torch.nn.Module):
    """One imported transformer block whose attention reads a separate key/value stream."""

    def __init__(self, spec):
        super().__init__()
        self.block = transformer_block(spec, cross=True)

    def forward(self, queries, keys, block_mask):
        q = queries.unsqueeze(0)
        kv = keys.unsqueeze(0)
        attended = self.block.attention(
            x=self.block.attention_input(q),
            kv_input=kv,
            block_mask=block_mask,
        )
        q = self.block.attention_residual(q, attended)
        return self.block.ffn_residual(q).squeeze(0)


def norm(spec):
    return RMSNorm(spec.width.model, eps=spec.norm.eps)
