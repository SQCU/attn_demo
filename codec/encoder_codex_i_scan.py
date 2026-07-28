import math

import torch

from .affine_scan import affine_diagonal_scan, affine_state_scan
from .query import OrdinalQuery


class _TemporalAffineLifting(torch.nn.Module):
    """Causal state-space lifting with parallel exact analysis and synthesis."""

    def __init__(self, spec, k: int):
        super().__init__()
        self.feature = spec.width.brick
        self.state = int(spec.experiment.scan_state)
        self.decay_bound = float(spec.experiment.scan_decay_bound)
        self.predict_bound = float(spec.experiment.scan_predict_bound)
        self.drive_bound = float(spec.experiment.scan_drive_bound)
        if self.state <= 0:
            raise ValueError("scan_state must be positive")
        if not 0.0 < self.decay_bound < 1.0:
            raise ValueError("scan_decay_bound must lie strictly between zero and one")
        if self.predict_bound <= 0.0 or self.drive_bound <= 0.0:
            raise ValueError("scan prediction and drive bounds must be positive")
        if (
            self.decay_bound
            + self.predict_bound * self.drive_bound
            >= 1.0
        ):
            raise ValueError(
                "decay_bound + predict_bound * drive_bound must be below one"
            )

        model = spec.width.model
        size = self.feature * self.state
        self.names = OrdinalQuery(spec, k)
        self.to_decay = torch.nn.Linear(model, size, bias=False)
        self.to_predict = torch.nn.Linear(model, size, bias=False)
        self.to_drive = torch.nn.Linear(model, size, bias=False)
        torch.nn.init.zeros_(self.to_decay.weight)
        torch.nn.init.zeros_(self.to_predict.weight)
        torch.nn.init.zeros_(self.to_drive.weight)

        # Distinct stable poles give the identity-initialized predictor several
        # memory scales. Prediction itself starts at zero, so the transform is
        # exactly the identity at step zero while its prediction gradient is live.
        if self.state == 1:
            poles = torch.tensor([0.95])
        else:
            poles = torch.linspace(0.45, 0.95, self.state)
        poles = poles.clamp_max(self.decay_bound * 0.98)
        decay_raw = torch.atanh(poles / self.decay_bound)
        decay_raw = decay_raw[None, :].expand(self.feature, self.state).clone()
        drive_fraction = 0.5
        drive_raw = torch.full(
            (self.feature, self.state),
            math.atanh(drive_fraction),
        )
        self.decay_base = torch.nn.Parameter(decay_raw)
        self.predict_base = torch.nn.Parameter(
            torch.zeros(self.feature, self.state)
        )
        self.drive_base = torch.nn.Parameter(drive_raw)

    def _coefficients(
        self,
        ordinals: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        names = torch.tanh(self.names(ordinals))
        shape = (ordinals.numel(), self.feature, self.state)
        decay = self.decay_bound * torch.tanh(
            self.decay_base.unsqueeze(0)
            + self.to_decay(names).reshape(shape)
        )
        predict = (self.predict_bound / math.sqrt(self.state)) * torch.tanh(
            self.predict_base.unsqueeze(0)
            + self.to_predict(names).reshape(shape)
        )
        drive = (self.drive_bound / math.sqrt(self.state)) * torch.tanh(
            self.drive_base.unsqueeze(0)
            + self.to_drive(names).reshape(shape)
        )
        return decay, predict, drive

    @staticmethod
    def _diagonal(values: torch.Tensor) -> torch.Tensor:
        return torch.diag_embed(values)

    def _scan(
        self,
        transition: torch.Tensor,
        driven: torch.Tensor,
    ) -> torch.Tensor:
        if self.state == 1:
            return affine_diagonal_scan(
                transition[..., 0, 0],
                driven[..., 0],
            ).unsqueeze(-1)
        return affine_state_scan(transition, driven)

    def analysis(
        self,
        values: torch.Tensor,
        ordinals: torch.Tensor,
    ) -> torch.Tensor:
        decay, predict, drive = self._coefficients(ordinals)
        transition = self._diagonal(decay) - (
            drive.unsqueeze(-1) * predict.unsqueeze(-2)
        )
        driven = drive.unsqueeze(0) * values.unsqueeze(-1)
        state = self._scan(transition, driven)
        prediction = (predict.unsqueeze(0) * state).sum(dim=-1)
        return values - prediction

    def synthesis(
        self,
        innovations: torch.Tensor,
        ordinals: torch.Tensor,
    ) -> torch.Tensor:
        decay, predict, drive = self._coefficients(ordinals)
        driven = drive.unsqueeze(0) * innovations.unsqueeze(-1)
        state = self._scan(self._diagonal(decay), driven)
        prediction = (predict.unsqueeze(0) * state).sum(dim=-1)
        return innovations + prediction


class _PointwiseUpdate(torch.nn.Module):
    def __init__(self, feature: int, hidden: int, eps: float):
        super().__init__()
        self.up = torch.nn.Linear(feature, hidden, bias=False)
        self.down = torch.nn.Linear(hidden, feature, bias=False)
        self.gate = torch.nn.Parameter(torch.zeros(()))
        self.eps = eps

    def forward(self, source: torch.Tensor) -> torch.Tensor:
        update = self.down(torch.nn.functional.silu(self.up(source)))
        source_power = source.pow(2).mean(dim=-1, keepdim=True)
        # This scale is exactly zero at the origin and has a finite derivative
        # there, while approaching ordinary RMS away from numerical zero.
        source_scale = source_power / (
            source_power + self.eps * self.eps
        ).sqrt()
        update_scale = (
            update.pow(2).mean(dim=-1, keepdim=True)
            + self.eps * self.eps
        ).sqrt()
        normalized = update * source_scale / update_scale
        return 0.5 * torch.tanh(self.gate) * normalized


class _PointwiseCoupling(torch.nn.Module):
    def __init__(self, feature: int, hidden: int, eps: float):
        super().__init__()
        if feature % 2:
            raise ValueError("pointwise reversible mixing requires an even width")
        half = feature // 2
        self.f = _PointwiseUpdate(half, hidden, eps)
        self.g = _PointwiseUpdate(half, hidden, eps)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        left, right = values.chunk(2, dim=-1)
        lifted_left = left + self.f(right)
        lifted_right = right + self.g(lifted_left)
        return torch.cat((lifted_left, lifted_right), dim=-1)

    def inverse(self, values: torch.Tensor) -> torch.Tensor:
        lifted_left, lifted_right = values.chunk(2, dim=-1)
        right = lifted_right - self.g(lifted_left)
        left = lifted_left - self.f(right)
        return torch.cat((left, right), dim=-1)


class _PointwiseMixer(torch.nn.Module):
    def __init__(self, spec):
        super().__init__()
        depth = int(spec.experiment.scan_mix_depth)
        hidden = int(spec.experiment.scan_mix_hidden)
        if depth <= 0 or hidden <= 0:
            raise ValueError("scan mixer depth and hidden width must be positive")
        self.blocks = torch.nn.ModuleList(
            [
                _PointwiseCoupling(
                    spec.width.brick,
                    hidden,
                    spec.norm.eps,
                )
                for _ in range(depth)
            ]
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        result = values
        for block in self.blocks:
            result = block(result)
        return result

    def inverse(self, values: torch.Tensor) -> torch.Tensor:
        result = values
        for block in reversed(self.blocks):
            result = block.inverse(result)
        return result


class Encoder(torch.nn.Module):
    """Codex I with a logarithmic-depth affine causal scan."""

    def __init__(self, spec, k: int):
        super().__init__()
        self.feature = spec.width.brick
        self.temporal = _TemporalAffineLifting(spec, k)
        self.mixer = _PointwiseMixer(spec)

    def _check(
        self,
        coefficients: torch.Tensor,
        ordinals: torch.Tensor,
    ) -> None:
        if coefficients.ndim != 3:
            raise ValueError("coefficients must have shape [batch, sequence, feature]")
        if coefficients.shape[1] == 0:
            raise ValueError("the causal sequence cannot be empty")
        if coefficients.shape[-1] != self.feature:
            raise ValueError(
                f"expected coefficient width {self.feature}, "
                f"got {coefficients.shape[-1]}"
            )
        if ordinals.ndim != 1 or ordinals.numel() != coefficients.shape[1]:
            raise ValueError("ordinals must be one-dimensional and match the sequence")

    def forward(
        self,
        coefficients: torch.Tensor,
        ordinals: torch.Tensor,
    ) -> torch.Tensor:
        self._check(coefficients, ordinals)
        innovations = self.temporal.analysis(coefficients, ordinals)
        return self.mixer(innovations)
