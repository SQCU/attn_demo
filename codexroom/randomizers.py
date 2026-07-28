import dataclasses
import math

import torch


@dataclasses.dataclass(frozen=True)
class TrainingDraws:
    budgets: torch.Tensor
    stages: torch.Tensor
    seed: int

    def __post_init__(self):
        if self.budgets.ndim != 1 or self.stages.shape != self.budgets.shape:
            raise ValueError("budgets and stages must be matching rank-one tensors")
        if self.budgets.dtype != torch.int64 or self.stages.dtype != torch.int64:
            raise TypeError("budgets and stages must use int64")


def _doc_seed(seed, document):
    value = (int(seed) + 0x9E3779B97F4A7C15 * (int(document) + 1))
    value &= (1 << 64) - 1
    value ^= value >> 30
    value = (value * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
    value ^= value >> 27
    value = (value * 0x94D049BB133111EB) & ((1 << 64) - 1)
    value ^= value >> 31
    return value % ((1 << 63) - 1)


def draw_training(num_documents, max_tokens, max_stages, seed, keep_all):
    """Draw per-document log-uniform token budgets and residual-stage prefixes."""
    if num_documents < 1:
        raise ValueError("num_documents must be positive")
    if max_tokens < 1 or max_stages < 1:
        raise ValueError("max_tokens and max_stages must be positive")
    if not 0.0 <= float(keep_all) <= 1.0:
        raise ValueError("keep_all must lie in [0, 1]")

    budgets = []
    stages = []
    for document in range(num_documents):
        generator = torch.Generator().manual_seed(_doc_seed(seed, document))
        u = float(torch.rand((), generator=generator))
        budget = int(round(math.exp(u * math.log(max_tokens))))
        budgets.append(max(1, min(max_tokens, budget)))

        keep = float(torch.rand((), generator=generator)) < float(keep_all)
        if keep:
            stages.append(max_stages)
        else:
            stages.append(int(torch.randint(
                1, max_stages + 1, (), generator=generator)))
    return TrainingDraws(
        budgets=torch.tensor(budgets, dtype=torch.int64),
        stages=torch.tensor(stages, dtype=torch.int64),
        seed=int(seed),
    )


def full_training(num_documents, max_tokens, max_stages, seed=0):
    if num_documents < 1:
        raise ValueError("num_documents must be positive")
    if max_tokens < 1 or max_stages < 1:
        raise ValueError("max_tokens and max_stages must be positive")
    return TrainingDraws(
        budgets=torch.full((num_documents,), max_tokens, dtype=torch.int64),
        stages=torch.full((num_documents,), max_stages, dtype=torch.int64),
        seed=int(seed),
    )
