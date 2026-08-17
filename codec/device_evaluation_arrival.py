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

    columns: Arrival[dict[str, tuple[float | int, ...]]]
    coordinates: Arrival[dict[str, tuple[float | int, ...]]]
    images: Arrival[torch.Tensor]


class CudaDeviceEvaluationPublisher:
    """Publish only compact metric columns and selected evidence images."""

    __slots__ = ("_columns", "_coordinates", "_images")

    def __init__(
        self,
        *,
        device: torch.device,
        image_shape: Sequence[int],
    ) -> None:
        self._columns = CudaNamedTensorArrivalPublisher(
            device, torch.float32
        )
        self._coordinates = CudaNamedTensorArrivalPublisher(
            device, torch.int64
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
            rate_count = selected_reconstructions.shape[0]
            image_write.tensor[1 : rate_count + 1].copy_(
                selected_reconstructions,
                non_blocking=True,
            )
            torch.abs(
                selected_reconstructions
                - targets.values[:, :evidence_documents],
                out=image_write.tensor[rate_count + 1 :],
            )
        coordinate_values = (
            ("image/native_sizes", targets.image_sizes),
            ("image/rate_index", evaluation.image.rate_indices),
            ("image/control_index", evaluation.image.control_indices),
            ("image/document_index", evaluation.image.document_indices),
            ("image/scale_depth", evaluation.image.scale_depths),
            (
                "image/retained_embeddings",
                evaluation.image.retained_embeddings,
            ),
            (
                "image/continuous_payload_values",
                evaluation.image.continuous_payload_values,
            ),
            ("geometry/rate_index", evaluation.geometry.rate_indices),
            (
                "geometry/control_index",
                evaluation.geometry.control_indices,
            ),
            (
                "geometry/document_index",
                evaluation.geometry.document_indices,
            ),
            (
                "geometry/descriptor_index",
                evaluation.geometry.descriptor_indices,
            ),
            (
                "geometry/level_index",
                evaluation.geometry.level_indices,
            ),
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
            (
                "geometry/target_hull_support",
                evaluation.geometry.target_hull_support,
            ),
            (
                "geometry/reconstruction_hull_support",
                evaluation.geometry.reconstruction_hull_support,
            ),
        )
        column_arrival = self._columns.publish(
            metric_values,
            producer_stream=stream,
        )
        if column_arrival is None:
            image_write.cancel()
            return None
        coordinate_arrival = self._coordinates.publish(
            coordinate_values,
            producer_stream=stream,
        )
        if coordinate_arrival is None:
            image_write.cancel()
            return None
        return DeviceEvaluationArrivals(
            columns=column_arrival,
            coordinates=coordinate_arrival,
            images=image_write.publish(producer_stream=stream),
        )


__all__ = [
    "CudaDeviceEvaluationPublisher",
    "DeviceEvaluationArrivals",
]
