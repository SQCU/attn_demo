import dataclasses

import torch
import torch.nn.functional as F


@dataclasses.dataclass(frozen=True)
class SimVQOutput:
    ids: torch.Tensor
    stage_quantized: torch.Tensor
    quantized: torch.Tensor
    chosen: torch.Tensor
    codebook_loss: torch.Tensor
    active: torch.Tensor


class SimVQ(torch.nn.Module):
    """Frozen random codes with one learned linear reparameterisation and residual stages."""

    def __init__(self, entries, dim, stages, seed, init_std, ignore_index=-1):
        super().__init__()
        if entries < 1 or dim < 1 or stages < 1:
            raise ValueError("entries, dim, and stages must be positive")
        self.entries = int(entries)
        self.dim = int(dim)
        self.stages = int(stages)
        self.ignore_index = int(ignore_index)
        generator = torch.Generator().manual_seed(int(seed))
        self.register_buffer(
            "frozen",
            torch.randn(entries, dim, generator=generator) * float(init_std),
        )
        self.reparameterise = torch.nn.Linear(dim, dim, bias=False)

    def table(self):
        return self.reparameterise(self.frozen)

    @staticmethod
    def _nearest(query, table):
        q = query.float()
        t = table.float()
        distance = (
            q.square().sum(dim=-1, keepdim=True)
            + t.square().sum(dim=-1).unsqueeze(0)
            - 2.0 * (q @ t.transpose(0, 1))
        )
        return distance.argmin(dim=-1)

    def synthesis(self, ids):
        return F.embedding(ids, self.table())

    def forward(self, query, stage_counts):
        if query.ndim != 2 or query.shape[-1] != self.dim:
            raise ValueError(f"query must be [N, {self.dim}]")
        if stage_counts.shape != query.shape[:1] or stage_counts.dtype != torch.int64:
            raise ValueError("stage_counts must be int64 [N]")
        if bool((stage_counts < 1).any()) or bool(
                (stage_counts > self.stages).any()):
            raise ValueError(f"stage_counts must lie in [1, {self.stages}]")

        table = self.table()
        residual = query
        ids_by_stage = []
        straight_through = []
        chosen_by_stage = []
        active_by_stage = []
        codebook_loss = query.new_zeros(())

        for stage in range(self.stages):
            active = stage_counts > stage
            ids = self._nearest(residual.detach(), table)
            chosen = F.embedding(ids, table)
            quantized = residual + (chosen - residual).detach()
            active_column = active[:, None]
            quantized = torch.where(
                active_column, quantized, torch.zeros_like(quantized))
            chosen_active = torch.where(
                active_column, chosen, torch.zeros_like(chosen))
            ids = torch.where(
                active,
                ids,
                torch.full_like(ids, self.ignore_index),
            )

            error = (chosen - residual.detach()).square()
            codebook_loss = codebook_loss + torch.where(
                active_column, error, torch.zeros_like(error)).sum()
            residual = residual - quantized.detach()

            ids_by_stage.append(ids[:, None])
            straight_through.append(quantized[:, None, :])
            chosen_by_stage.append(chosen_active[:, None, :])
            active_by_stage.append(active[:, None])

        stage_quantized = torch.cat(straight_through, dim=1)
        return SimVQOutput(
            ids=torch.cat(ids_by_stage, dim=1),
            stage_quantized=stage_quantized,
            quantized=stage_quantized.sum(dim=1),
            chosen=torch.cat(chosen_by_stage, dim=1),
            codebook_loss=codebook_loss,
            active=torch.cat(active_by_stage, dim=1),
        )
