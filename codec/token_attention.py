import torch


class MultiHeadAttention(torch.nn.Module):
    """Small explicit attention used for field/latent cross-attention."""

    def __init__(self, model: int, heads: int):
        super().__init__()
        if model <= 0 or heads <= 0 or model % heads:
            raise ValueError("attention width must divide evenly into positive heads")
        self.model = int(model)
        self.heads = int(heads)
        self.head = self.model // self.heads
        self.query = torch.nn.Linear(model, model, bias=False)
        self.key = torch.nn.Linear(model, model, bias=False)
        self.value = torch.nn.Linear(model, model, bias=False)
        self.output = torch.nn.Linear(model, model, bias=False)

    def _heads(self, values: torch.Tensor) -> torch.Tensor:
        return values.reshape(
            values.shape[0],
            values.shape[1],
            self.heads,
            self.head,
        ).transpose(1, 2)

    def forward(
        self,
        queries: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        query = self._heads(self.query(queries))
        key = self._heads(self.key(context))
        value = self._heads(self.value(context))
        attended = torch.nn.functional.scaled_dot_product_attention(
            query,
            key,
            value,
        )
        return self.output(
            attended.transpose(1, 2).reshape(
                queries.shape[0],
                queries.shape[1],
                self.model,
            )
        )


class CrossAttentionBlock(torch.nn.Module):
    def __init__(self, model: int, heads: int, hidden: int, eps: float):
        super().__init__()
        self.query_norm = torch.nn.LayerNorm(model, eps=eps, bias=False)
        self.context_norm = torch.nn.LayerNorm(model, eps=eps, bias=False)
        self.attention = MultiHeadAttention(model, heads)
        self.ffn_norm = torch.nn.LayerNorm(model, eps=eps, bias=False)
        self.ffn_in = torch.nn.Linear(model, hidden * 2, bias=False)
        self.ffn_out = torch.nn.Linear(hidden, model, bias=False)

    def forward(
        self,
        queries: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        queries = queries + self.attention(
            self.query_norm(queries),
            self.context_norm(context),
        )
        gate, values = self.ffn_in(self.ffn_norm(queries)).chunk(2, dim=-1)
        return queries + self.ffn_out(torch.nn.functional.silu(gate) * values)


class SelfAttentionBlock(torch.nn.Module):
    def __init__(self, model: int, heads: int, hidden: int, eps: float):
        super().__init__()
        self.norm = torch.nn.LayerNorm(model, eps=eps, bias=False)
        self.attention = MultiHeadAttention(model, heads)
        self.ffn_norm = torch.nn.LayerNorm(model, eps=eps, bias=False)
        self.ffn_in = torch.nn.Linear(model, hidden * 2, bias=False)
        self.ffn_out = torch.nn.Linear(hidden, model, bias=False)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        normalized = self.norm(values)
        values = values + self.attention(normalized, normalized)
        gate, hidden = self.ffn_in(self.ffn_norm(values)).chunk(2, dim=-1)
        return values + self.ffn_out(torch.nn.functional.silu(gate) * hidden)
