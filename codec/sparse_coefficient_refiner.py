import math

import torch


class SparseTopKAttention(torch.nn.Module):
    """Causal content attention that materializes only the selected value edges."""

    def __init__(
        self,
        *,
        model: int,
        heads: int,
        top_k: int,
        eps: float,
    ):
        super().__init__()
        if model <= 0 or heads <= 0 or model % heads:
            raise ValueError("attention model width must divide into its heads")
        if top_k <= 0:
            raise ValueError("sparse attention top-k must be positive")
        self.model = model
        self.heads = heads
        self.head = model // heads
        self.top_k = top_k
        self.eps = eps
        self.qkv = torch.nn.Linear(model, 3 * model, bias=False)
        self.out = torch.nn.Linear(model, model, bias=False)

    def _heads(self, values: torch.Tensor) -> torch.Tensor:
        batch, sequence, _ = values.shape
        return values.reshape(
            batch,
            sequence,
            self.heads,
            self.head,
        ).transpose(1, 2)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        batch, sequence, _ = hidden.shape
        query, key, value = self.qkv(hidden).chunk(3, dim=-1)
        query = torch.nn.functional.normalize(
            self._heads(query).float(),
            dim=-1,
            eps=self.eps,
        )
        key = torch.nn.functional.normalize(
            self._heads(key).float(),
            dim=-1,
            eps=self.eps,
        )
        value = self._heads(value)

        scores = torch.matmul(query, key.transpose(-1, -2))
        causal = torch.ones(
            sequence,
            sequence,
            dtype=torch.bool,
            device=hidden.device,
        ).tril()
        scores = scores.masked_fill(
            ~causal.reshape(1, 1, sequence, sequence),
            -torch.inf,
        )
        count = min(self.top_k, sequence)
        selected_scores, selected_indices = scores.topk(count, dim=-1)
        weights = torch.softmax(selected_scores, dim=-1).to(value.dtype)

        # [B,H,Q,K,D] is an expanded view; gather materializes only top-k value
        # edges. QK scoring is tiny at T=32, while value mixing and its graph are
        # sparse in the requested content-dependent causal topology.
        selected_values = value.unsqueeze(2).expand(
            batch,
            self.heads,
            sequence,
            sequence,
            self.head,
        ).gather(
            3,
            selected_indices.unsqueeze(-1).expand(
                batch,
                self.heads,
                sequence,
                count,
                self.head,
            ),
        )
        attended = (weights.unsqueeze(-1) * selected_values).sum(dim=3)
        attended = attended.transpose(1, 2).reshape(batch, sequence, self.model)
        return self.out(attended)


class SparseSwiGLUExpert(torch.nn.Module):
    def __init__(self, model: int, hidden: int):
        super().__init__()
        self.gate = torch.nn.Linear(model, hidden, bias=False)
        self.up = torch.nn.Linear(model, hidden, bias=False)
        self.down = torch.nn.Linear(hidden, model, bias=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.down(
            torch.nn.functional.silu(self.gate(hidden)) * self.up(hidden)
        )


class SparseMoE(torch.nn.Module):
    """Top-k token routing; unselected expert matrices are never evaluated."""

    def __init__(
        self,
        *,
        model: int,
        hidden: int,
        experts: int,
        top_k: int,
    ):
        super().__init__()
        if experts <= 0 or top_k <= 0 or top_k > experts:
            raise ValueError("MoE top-k must lie between one and the expert count")
        self.router = torch.nn.Linear(model, experts, bias=False)
        self.experts = torch.nn.ModuleList(
            [SparseSwiGLUExpert(model, hidden) for _ in range(experts)]
        )
        self.expert_count = experts
        self.top_k = top_k

    def forward(
        self,
        hidden: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        shape = hidden.shape
        flat = hidden.reshape(-1, shape[-1])
        probabilities = torch.softmax(self.router(flat).float(), dim=-1)
        weights, indices = probabilities.topk(self.top_k, dim=-1)
        weights = weights / weights.sum(dim=-1, keepdim=True)

        output = torch.zeros_like(flat)
        for expert_index, expert in enumerate(self.experts):
            assignments = torch.nonzero(
                indices == expert_index,
                as_tuple=False,
            )
            if assignments.numel() == 0:
                continue
            token_indices = assignments[:, 0]
            route_indices = assignments[:, 1]
            selected = flat.index_select(0, token_indices)
            contribution = expert(selected)
            contribution = contribution * weights[
                token_indices,
                route_indices,
            ].to(contribution.dtype).unsqueeze(-1)
            # Autocast may execute the expert GEMMs in BF16 while the residual
            # coefficient stream remains FP32. Accumulate in the stream dtype
            # so the routed update has the same stable residual semantics.
            output = output.index_add(
                0,
                token_indices,
                contribution.to(output.dtype),
            )

        importance = probabilities.mean(dim=0)
        load = torch.nn.functional.one_hot(
            indices,
            num_classes=self.expert_count,
        ).float().mean(dim=(0, 1))
        balance = self.expert_count * (importance * load).sum()
        return output.reshape(shape), balance


class SparseRefinerBlock(torch.nn.Module):
    def __init__(
        self,
        *,
        model: int,
        heads: int,
        attention_top_k: int,
        expert_hidden: int,
        experts: int,
        expert_top_k: int,
        eps: float,
    ):
        super().__init__()
        self.attention_norm = torch.nn.LayerNorm(
            model,
            eps=eps,
            elementwise_affine=True,
            bias=False,
        )
        self.attention = SparseTopKAttention(
            model=model,
            heads=heads,
            top_k=attention_top_k,
            eps=eps,
        )
        self.ffn_norm = torch.nn.LayerNorm(
            model,
            eps=eps,
            elementwise_affine=True,
            bias=False,
        )
        self.ffn = SparseMoE(
            model=model,
            hidden=expert_hidden,
            experts=experts,
            top_k=expert_top_k,
        )
        self.attention_gate = torch.nn.Parameter(torch.tensor(0.1))
        self.ffn_gate = torch.nn.Parameter(torch.tensor(0.1))

    def forward(
        self,
        hidden: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = hidden + torch.tanh(self.attention_gate) * self.attention(
            self.attention_norm(hidden)
        )
        update, balance = self.ffn(self.ffn_norm(hidden))
        hidden = hidden + torch.tanh(self.ffn_gate) * update
        return hidden, balance


class SparseCoefficientRefiner(torch.nn.Module):
    """Causal sparse learned map from quantized groups to synthesis coefficients."""

    def __init__(
        self,
        *,
        code_dimension: int,
        tokens: int,
        model: int,
        heads: int,
        depth: int,
        attention_top_k: int,
        expert_hidden: int,
        experts: int,
        expert_top_k: int,
        eps: float,
    ):
        super().__init__()
        if depth <= 0:
            raise ValueError("a sparse coefficient refiner needs positive depth")
        self.embed = torch.nn.Linear(code_dimension, model, bias=False)
        self.position = torch.nn.Parameter(torch.empty(tokens, model))
        self.layers = torch.nn.ModuleList(
            [
                SparseRefinerBlock(
                    model=model,
                    heads=heads,
                    attention_top_k=attention_top_k,
                    expert_hidden=expert_hidden,
                    experts=experts,
                    expert_top_k=expert_top_k,
                    eps=eps,
                )
                for _ in range(depth)
            ]
        )
        self.norm = torch.nn.LayerNorm(
            model,
            eps=eps,
            elementwise_affine=True,
            bias=False,
        )
        self.to_coefficients = torch.nn.Linear(
            model,
            code_dimension,
            bias=False,
        )
        # The new learned path is exactly the identity at initialization. This
        # preserves the tied analysis/synthesis codec at step zero while still
        # giving the gate a nonzero gradient into a fully parameterized sparse
        # causal correction.
        self.output_gate = torch.nn.Parameter(torch.tensor(0.0))
        self.tokens = tokens
        self.code_dimension = code_dimension
        self.model = model
        self.depth = depth
        self.attention_top_k = attention_top_k
        self.expert_hidden = expert_hidden
        self.expert_count = experts
        self.expert_top_k = expert_top_k
        torch.nn.init.normal_(self.position, std=1.0 / math.sqrt(model))
        torch.nn.init.normal_(
            self.to_coefficients.weight,
            std=0.02 / math.sqrt(model),
        )

    def active_parameter_flops(self, sequence: int) -> int:
        """Forward FLOPs per sample, counting only learned dense maps executed."""
        if sequence <= 0 or sequence > self.tokens:
            raise ValueError("refiner FLOP sequence lies outside its token range")
        embed_and_output = 4 * sequence * self.code_dimension * self.model
        attention = 8 * sequence * self.model * self.model
        router = 2 * sequence * self.model * self.expert_count
        expert = (
            6
            * sequence
            * self.model
            * self.expert_hidden
            * self.expert_top_k
        )
        return embed_and_output + self.depth * (
            attention + router + expert
        )

    def parameter_activity(self) -> dict[str, int | float]:
        """Distinguish stored capacity from the expert capacity each token uses."""
        total = sum(parameter.numel() for parameter in self.parameters())
        expert_total = sum(
            parameter.numel()
            for layer in self.layers
            for parameter in layer.ffn.experts.parameters()
        )
        expert_active = (
            expert_total * self.expert_top_k // self.expert_count
        )
        return {
            "parameters": total,
            "expert_parameters": expert_total,
            "expert_parameters_active_per_token": expert_active,
            "expert_fraction_active_per_token": (
                self.expert_top_k / self.expert_count
            ),
        }

    def forward(
        self,
        groups: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            groups.ndim != 3
            or groups.shape[1] <= 0
            or groups.shape[1] > self.tokens
            or groups.shape[2] != self.code_dimension
        ):
            raise ValueError(
                "refiner groups must have shape "
                f"[batch, 1..{self.tokens}, {self.code_dimension}]"
            )
        sequence = groups.shape[1]
        hidden = self.embed(groups) + self.position[:sequence].unsqueeze(0)
        balances = []
        for layer in self.layers:
            hidden, balance = layer(hidden)
            balances.append(balance)
        delta = self.to_coefficients(self.norm(hidden))
        refined = groups + torch.tanh(self.output_gate) * delta
        return refined, torch.stack(balances).mean()
