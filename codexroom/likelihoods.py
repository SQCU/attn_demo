import dataclasses
import math

import torch
import torch.nn.functional as F

from dc_attention.layer import RMSNorm


LOG_TWO = math.log(2.0)
HALF_LOG_TWO_PI = 0.5 * math.log(2.0 * math.pi)


@dataclasses.dataclass(frozen=True)
class GaussianPrediction:
    mean: torch.Tensor
    sigma: torch.Tensor


class GaussianHead(torch.nn.Module):
    """A diagonal Gaussian with a learned mean and positive scale at every position."""

    def __init__(self, model_width, event_width, eps):
        super().__init__()
        self.norm = RMSNorm(model_width, eps=eps)
        self.project = torch.nn.Linear(model_width, event_width * 2, bias=True)
        self.eps = float(eps)

    def forward(self, hidden):
        mean, raw_scale = self.project(self.norm(hidden)).chunk(2, dim=-1)
        sigma = F.softplus(raw_scale.float()) + self.eps
        return GaussianPrediction(mean=mean.float(), sigma=sigma)


def gaussian_bits(prediction, target):
    target = target.float()
    residual = (target - prediction.mean) / prediction.sigma
    nats = (
        0.5 * residual.square()
        + prediction.sigma.log()
        + HALF_LOG_TWO_PI
    )
    return nats / LOG_TWO


def categorical_bits(logits, target):
    return F.cross_entropy(logits.float(), target, reduction="none") / LOG_TWO
