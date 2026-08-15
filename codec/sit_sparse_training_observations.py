"""Device observation tensor programs shared by sparse SIT trainers."""

from __future__ import annotations

import torch


class CudaPhaseTrace:
    """Accumulate CUDA phase spans and transfer their ownership at reporting."""

    def __init__(self) -> None:
        self._started = None
        self._spans = []

    def begin(self) -> None:
        self._started = torch.cuda.Event(enable_timing=True)
        self._started.record()

    def end(self, name: str) -> None:
        finished = torch.cuda.Event(enable_timing=True)
        finished.record()
        self._spans.append((name, self._started, finished))
        self._started = finished

    def snapshot(self):
        spans = tuple(self._spans)
        self._started = None
        self._spans.clear()
        return spans

    @staticmethod
    def elapsed_seconds(spans) -> dict[str, float]:
        seconds = {}
        for name, started, finished in spans:
            seconds[name] = seconds.get(name, 0.0) + (
                started.elapsed_time(finished) / 1000.0
            )
        return seconds


def counted_finite_statistics(
    values: torch.Tensor,
    logical_row_count: torch.Tensor,
    *,
    valid_counts: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Measure only device-counted operands, excluding stale arena suffixes."""

    rows = torch.arange(
        values.shape[0], dtype=torch.int64, device=values.device
    )
    live_rows = rows < logical_row_count
    coordinate_live = live_rows[:, None]
    if valid_counts is not None:
        coordinates = torch.arange(
            values.shape[1], dtype=torch.int64, device=values.device
        )
        coordinate_live = coordinate_live & (
            coordinates[None, :] < valid_counts[:, None]
        )
    finite_coordinates = torch.logical_not(coordinate_live) | torch.isfinite(
        values
    )
    finite_rows = finite_coordinates.all(dim=1)
    live_count = live_rows.sum().clamp_min(1)
    finite_fraction = (
        finite_rows & live_rows
    ).to(torch.float32).sum() / live_count
    nonfinite_rows = live_rows & torch.logical_not(finite_rows)
    absolute_maximum = torch.where(
        coordinate_live,
        torch.nan_to_num(
            values.float(), nan=0.0, posinf=0.0, neginf=0.0
        ).abs(),
        torch.zeros((), dtype=torch.float32, device=values.device),
    ).amax()
    return finite_fraction, nonfinite_rows, absolute_maximum


def counted_nonfinite_rows_by_scale(
    nonfinite_rows: torch.Tensor,
    scale_ids: torch.Tensor,
    logical_row_count: torch.Tensor,
    scale_count: int,
) -> torch.Tensor:
    rows = torch.arange(
        scale_ids.shape[0], dtype=torch.int64, device=scale_ids.device
    )
    live = rows < logical_row_count
    indices = torch.where(live, scale_ids, torch.zeros_like(scale_ids)).clamp(
        0, scale_count - 1
    )
    result = torch.zeros(
        scale_count, dtype=torch.int64, device=scale_ids.device
    )
    return result.scatter_add_(
        0,
        indices,
        (nonfinite_rows & live).to(torch.int64),
    )


def document_scale_counts(scale_document_offsets: torch.Tensor) -> torch.Tensor:
    return scale_document_offsets.diff(dim=1).transpose(0, 1)


def parameter_finite_statistics(parameters):
    values = tuple(parameter for parameter in parameters if parameter.requires_grad)
    return (
        torch.stack(tuple(
            torch.isfinite(parameter).to(torch.float32).mean()
            for parameter in values
        )),
        torch.stack(tuple(
            torch.logical_not(torch.isfinite(parameter)).sum()
            for parameter in values
        )),
        torch.stack(tuple(
            torch.nan_to_num(
                parameter.float(), nan=0.0, posinf=0.0, neginf=0.0
            ).abs().amax()
            for parameter in values
        )),
    )


def gradient_finite_statistics(gradients):
    values = tuple(gradients)
    return (
        torch.stack(tuple(
            torch.isfinite(gradient).to(torch.float32).mean()
            for gradient in values
        )),
        torch.stack(tuple(
            torch.logical_not(torch.isfinite(gradient)).sum()
            for gradient in values
        )),
        torch.stack(tuple(
            torch.nan_to_num(
                gradient.float(), nan=0.0, posinf=0.0, neginf=0.0
            ).abs().amax()
            for gradient in values
        )),
    )


__all__ = [
    "CudaPhaseTrace",
    "counted_finite_statistics",
    "counted_nonfinite_rows_by_scale",
    "document_scale_counts",
    "gradient_finite_statistics",
    "parameter_finite_statistics",
]
