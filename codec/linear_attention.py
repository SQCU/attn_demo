import torch


class LinearAttentionLayer(torch.nn.Module):
    """Normalized kernel attention with linear sequence complexity."""

    def __init__(self, spec, *, causal: bool):
        super().__init__()
        model = spec.width.model
        heads = spec.width.heads
        if model % heads:
            raise ValueError("model width must be divisible by the attention head count")

        self.model = model
        self.heads = heads
        self.head = model // heads
        self.causal = causal
        self.eps = spec.norm.eps
        self.attention_norm = torch.nn.LayerNorm(
            model,
            eps=spec.norm.eps,
            elementwise_affine=True,
            bias=False,
        )
        self.qkv = torch.nn.Linear(model, model * 3, bias=False)
        self.attention_out = torch.nn.Linear(model, model, bias=False)
        self.ffn_norm = torch.nn.LayerNorm(
            model,
            eps=spec.norm.eps,
            elementwise_affine=True,
            bias=False,
        )
        self.ffn_in = torch.nn.Linear(model, spec.width.ff, bias=False)
        self.ffn_out = torch.nn.Linear(spec.width.ff, model, bias=False)

    def _heads(self, values: torch.Tensor) -> torch.Tensor:
        batch, sequence, _ = values.shape
        return values.reshape(
            batch,
            sequence,
            self.heads,
            self.head,
        ).transpose(1, 2)

    def _merge(self, values: torch.Tensor) -> torch.Tensor:
        batch, _, sequence, _ = values.shape
        return values.transpose(1, 2).reshape(batch, sequence, self.model)

    def _project(
        self, hidden: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # FORCED: the projection has exactly the query, key, and value parts.
        query, key, value = self.qkv(self.attention_norm(hidden)).chunk(3, dim=-1)
        # FORCED: a positive feature map makes the normalizer a positive scalar.
        query = torch.nn.functional.softplus(self._heads(query))
        key = torch.nn.functional.softplus(self._heads(key))
        return query, key, self._heads(value)

    def _finish(
        self,
        hidden: torch.Tensor,
        attended: torch.Tensor,
    ) -> torch.Tensor:
        hidden = hidden + self.attention_out(self._merge(attended))
        return hidden + self.ffn_out(
            torch.nn.functional.silu(self.ffn_in(self.ffn_norm(hidden)))
        )

    def _attend(
        self,
        query: torch.Tensor,
        key_state: torch.Tensor,
        value_state: torch.Tensor,
    ) -> torch.Tensor:
        numerator = torch.matmul(
            query.unsqueeze(-2),
            value_state,
        ).squeeze(-2)
        denominator = (query * key_state).sum(dim=-1, keepdim=True)
        return numerator / denominator.clamp_min(self.eps)

    def _attend_global(
        self,
        query: torch.Tensor,
        key_state: torch.Tensor,
        value_state: torch.Tensor,
    ) -> torch.Tensor:
        """Apply one global KᵀV state without a sequence-broadcasted D² view."""
        numerator = torch.matmul(
            query,
            value_state.squeeze(2),
        )
        denominator = (query * key_state).sum(dim=-1, keepdim=True)
        return numerator / denominator.clamp_min(self.eps)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        query, key, value = self._project(hidden)
        if self.causal:
            # The only sequence operation is a scan of fixed-size summaries.
            products = key.unsqueeze(-1) * value.unsqueeze(-2)
            key_state = key.cumsum(dim=2)
            value_state = products.cumsum(dim=2)
            attended = self._attend(query, key_state, value_state)
        else:
            # Global reversible lifting uses one fixed-size summary for all
            # names.  This is exactly sum_t k_t outer-product v_t, but the
            # literal outer product materialized
            #
            #   [batch, heads, sequence, head, head]
            #
            # before reducing it.  K^T V is the same contraction as one GEMM
            # and never creates that sequence-sized D² tensor.
            key_state = key.sum(dim=2, keepdim=True)
            value_state = torch.matmul(
                key.transpose(-2, -1),
                value,
            ).unsqueeze(2)
            # Calling the causal helper here would broadcast the singleton
            # state over sequence as a 5-D matmul.  Its backward then
            # materializes [B,H,N,D,D], undoing the entire K^T V contraction.
            attended = self._attend_global(
                query,
                key_state,
                value_state,
            )
        return self._finish(
            hidden,
            attended,
        )

    def step(
        self,
        hidden: torch.Tensor,
        cache,
    ):
        if not self.causal:
            raise ValueError("incremental evaluation requires causal linear attention")
        if hidden.ndim != 3 or hidden.shape[1] != 1:
            raise ValueError("an incremental hidden state must have sequence length one")

        query, key, value = self._project(hidden)
        key = key.squeeze(2)
        value = value.squeeze(2)
        product = key.unsqueeze(-1) * value.unsqueeze(-2)
        if cache is None:
            key_state = key
            value_state = product
        else:
            previous_key, previous_value = cache
            key_state = previous_key + key
            value_state = previous_value + product

        attended = self._attend(
            query,
            key_state.unsqueeze(2),
            value_state.unsqueeze(2),
        )
        return self._finish(hidden, attended), (key_state, value_state)
