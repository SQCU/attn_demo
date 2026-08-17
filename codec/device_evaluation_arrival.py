"""Asynchronous publication of completed device evaluation relations."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, NamedTuple

import torch

from de_fault_transformer.arrival import Arrival
from de_fault_transformer.cuda_arrival import (
    CudaDoubleBufferedArrivalPublisher,
)

from codec.device_statistical_program import DeviceStatisticalEvaluation
from codec.named_tensor_arrival import CudaNamedTensorArrivalPublisher
from src.data.sparse_haar_device_view import SparseHaarDeviceView


class DeviceEvaluationArrivals(NamedTuple):
    """Independent compact-column and selected-artifact arrivals."""

    columns: Arrival[dict[str, tuple[float, ...]]]
    images: Arrival[torch.Tensor]


class CudaDeviceEvaluationPublisher:
    """Publish only compact metric columns and selected evidence images."""

    __slots__ = ("_columns", "_images")

    def __init__(
        self,
        *,
        device: torch.device,
        image_shape: Sequence[int],
    ) -> None:
        self._columns = CudaNamedTensorArrivalPublisher(
            device, torch.float32
        )
        self._images = CudaDoubleBufferedArrivalPublisher(
            shape=image_shape,
            dtype=torch.float32,
            device=device,
        )

    def publish(
        self,
        evaluation: DeviceStatisticalEvaluation,
        targets: SparseHaarDeviceView,
        reconstructions: SparseHaarDeviceView,
        *,
        evidence_documents: int,
        evidence_rate_indices: torch.Tensor,
        producer_stream: Any | None = None,
    ) -> DeviceEvaluationArrivals | None:
        stream = (
            producer_stream
            if producer_stream is not None
            else torch.cuda.current_stream(targets.values.device)
        )
        image_write = self._images.try_acquire()
        if image_write is None:
            return None
        selected_reconstructions = reconstructions.values.index_select(
            0, evidence_rate_indices
        )[:, :evidence_documents]
        with torch.cuda.stream(stream):
            image_write.tensor[0].copy_(
                targets.values[0, :evidence_documents],
                non_blocking=True,
            )
            image_write.tensor[1:].copy_(
                selected_reconstructions,
                non_blocking=True,
            )
        metric_values = (
            *tuple(
                (f"image/{name}", evaluation.image.metric_columns[name])
                for name in evaluation.image.metric_columns
            ),
            *tuple(
                (
                    f"geometry/{name}",
                    evaluation.geometry.metric_columns[name],
                )
                for name in evaluation.geometry.metric_columns
            ),
            (
                "image/target_rgb_histograms",
                evaluation.image.target_rgb_histograms,
            ),
            (
                "image/reconstruction_rgb_histograms",
                evaluation.image.reconstruction_rgb_histograms,
            ),
            (
                "image/reconstruction_normalized_covariance",
                evaluation.image.reconstruction_normalized_covariance,
            ),
            (
                "image/absolute_error_normalized_covariance",
                evaluation.image.absolute_error_normalized_covariance,
            ),
        )
        column_arrival = self._columns.publish(
            metric_values,
            producer_stream=stream,
        )
        if column_arrival is None:
            image_write.cancel()
            return None
        return DeviceEvaluationArrivals(
            columns=column_arrival,
            images=image_write.publish(producer_stream=stream),
        )


__all__ = [
    "CudaDeviceEvaluationPublisher",
    "DeviceEvaluationArrivals",
]
