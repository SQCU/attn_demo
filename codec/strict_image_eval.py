"""Streaming strict image evaluation shared by every codec harness.

The accumulator keeps image statistics and histogram descriptors on the source
accelerator.  Geometry views are downsampled there and retained as a small
device tensor.  Only ``finalize`` performs a host transfer, after all codec
decoding has completed, so CPU SDF/vector work never serializes the accelerator
batch loop.
"""

from __future__ import annotations

import os

import numpy as np
import torch

from codec.color_transport import (
    histogram_conditioning_statistics,
    histogram_descriptors,
)
from codec.device_metrics import transfer_scalars
from codec.image_metrics import image_nulls, image_statistics
from codec.sdf_svg_metrics import (
    evaluate_geometry_batch,
    mean_geometry_statistics,
)


class StrictImageAccumulator:
    """Accumulate paired colour and SDF→SVG evidence over codec batches."""

    def __init__(
        self,
        *,
        rates: int,
        expected_views: int,
        histogram_bins: int = 64,
        geometry_views: int = 64,
        geometry_side: int = 64,
        geometry_workers: int | None = None,
        geometry_directions: int = 16,
    ):
        if rates < 1:
            raise ValueError("strict evaluation needs at least one token rate")
        if expected_views < 2:
            raise ValueError("histogram conditioning needs at least two views")
        if not 2 <= geometry_views <= expected_views:
            raise ValueError("geometry views must lie in [2, expected views]")
        if histogram_bins < 2:
            raise ValueError("a colour histogram needs at least two bins")
        if geometry_side < 16:
            raise ValueError("the geometry longest side must be at least 16")
        if geometry_directions < 2:
            raise ValueError("geometry transport needs at least two directions")

        self.rates = rates
        self.expected_views = expected_views
        self.histogram_bins = histogram_bins
        self.geometry_views = geometry_views
        self.geometry_side = geometry_side
        self.geometry_workers = (
            min(8, os.cpu_count() or 1)
            if geometry_workers is None
            else geometry_workers
        )
        self.geometry_directions = geometry_directions
        if self.geometry_workers < 0:
            raise ValueError("geometry workers cannot be negative")

        self.views = 0
        self.geometry_collected = 0
        self.statistic_sums = [{} for _ in range(rates)]
        self.null_statistic_sums: dict[str, dict[str, torch.Tensor]] = {}
        self.target_histograms = []
        self.reconstruction_histograms = [[] for _ in range(rates)]
        self.geometry_targets = []
        self.geometry_reconstructions = []
        self.geometry_shape: tuple[int, int] | None = None

    @staticmethod
    def _accumulate(
        destination: dict[str, torch.Tensor],
        values: dict[str, torch.Tensor],
        count: int,
    ) -> None:
        for name, value in values.items():
            contribution = value.detach().float() * count
            destination[name] = (
                destination[name] + contribution
                if name in destination
                else contribution
            )

    def add(
        self,
        target: torch.Tensor,
        reconstructions: torch.Tensor,
    ) -> None:
        """Add ``target[B,C,H,W]`` and ``recon[rate,B,C,H,W]``."""
        if target.ndim != 4 or target.shape[1] != 3:
            raise ValueError("targets must have shape [batch,3,height,width]")
        if (
            reconstructions.ndim != 5
            or reconstructions.shape[0] != self.rates
            or reconstructions.shape[1:] != target.shape
        ):
            raise ValueError(
                "reconstructions must have shape [rate,batch,3,height,width]"
            )
        batch = target.shape[0]
        if self.views + batch > self.expected_views:
            raise ValueError("strict evaluator received more views than declared")
        self.views += batch

        self.target_histograms.append(
            histogram_descriptors(target, bins=self.histogram_bins)
        )
        for name, null in image_nulls(target).items():
            destination = self.null_statistic_sums.setdefault(name, {})
            self._accumulate(
                destination,
                image_statistics(null, target),
                batch,
            )
        for rate in range(self.rates):
            reconstruction = reconstructions[rate]
            self.reconstruction_histograms[rate].append(
                histogram_descriptors(
                    reconstruction,
                    bins=self.histogram_bins,
                )
            )
            self._accumulate(
                self.statistic_sums[rate],
                image_statistics(reconstruction, target),
                batch,
            )

        if self.geometry_collected >= self.geometry_views:
            return
        take = min(batch, self.geometry_views - self.geometry_collected)
        stacked = torch.cat(
            (target[:take].unsqueeze(0), reconstructions[:, :take]),
            dim=0,
        ).float()
        height, width = target.shape[-2:]
        longest = max(height, width)
        if longest > self.geometry_side:
            scale = self.geometry_side / longest
            geometry_height = max(1, round(height * scale))
            geometry_width = max(1, round(width * scale))
            flat = torch.nn.functional.interpolate(
                stacked.flatten(0, 1),
                size=(geometry_height, geometry_width),
                mode="area",
            )
            stacked = flat.reshape(
                self.rates + 1,
                take,
                3,
                geometry_height,
                geometry_width,
            )
        shape = tuple(int(value) for value in stacked.shape[-2:])
        if self.geometry_shape is not None and shape != self.geometry_shape:
            raise ValueError(
                "strict geometry aggregation requires a fixed evaluation shape"
            )
        self.geometry_shape = shape
        stacked = stacked.clamp(0.0, 1.0).detach()
        self.geometry_targets.append(stacked[0])
        self.geometry_reconstructions.append(stacked[1:])
        self.geometry_collected += take

    @staticmethod
    def _averaged_metrics(
        values: dict[str, torch.Tensor],
        count: int,
    ) -> dict[str, float]:
        numbers = transfer_scalars(
            {
                name: values[name] / count
                for name in sorted(values)
            }
        )
        return {
            name: round(value, 6)
            for name, value in numbers.items()
        }

    @staticmethod
    def _scalar_metrics(
        values: dict[str, torch.Tensor],
    ) -> dict[str, float]:
        numbers = transfer_scalars(
            {
                name: values[name]
                for name in sorted(values)
            }
        )
        return {
            name: round(value, 6)
            for name, value in numbers.items()
        }

    def finalize(self) -> dict:
        """Finish device work, transfer geometry once, and run CPU transport."""
        if self.views != self.expected_views:
            raise ValueError(
                f"strict evaluator expected {self.expected_views} views, "
                f"received {self.views}"
            )
        if self.geometry_collected != self.geometry_views:
            raise ValueError("strict evaluator did not collect its geometry subset")

        target_histograms = torch.cat(self.target_histograms, dim=0)
        conditioning = []
        controls = []
        for rate in range(self.rates):
            values = histogram_conditioning_statistics(
                torch.cat(self.reconstruction_histograms[rate], dim=0),
                target_histograms,
            )
            conditioning.append(
                self._scalar_metrics(
                    {
                        name: value
                        for name, value in values.items()
                        if name
                        not in (
                            "color_histogram_binned_w1",
                            "color_histogram_mismatched_w1",
                        )
                    }
                )
            )
            controls.append(
                self._scalar_metrics(
                    {
                        name: value
                        for name, value in values.items()
                        if name
                        in (
                            "color_histogram_binned_w1",
                            "color_histogram_mismatched_w1",
                        )
                    }
                )
            )

        # This is the sole host transfer for all SDF/contour metric inputs.
        geometry_device = torch.cat(
            (
                torch.cat(self.geometry_targets, dim=0).unsqueeze(0),
                torch.cat(self.geometry_reconstructions, dim=1),
            ),
            dim=0,
        )
        geometry_cpu = geometry_device.cpu().numpy()
        geometry_targets = geometry_cpu[0]
        geometry_reconstructions = geometry_cpu[1:]
        geometry_values = evaluate_geometry_batch(
            geometry_reconstructions,
            geometry_targets,
            directions=self.geometry_directions,
            workers=self.geometry_workers,
        )
        geometry_rows = mean_geometry_statistics(geometry_values)

        target_tensor = torch.from_numpy(geometry_targets)
        thumbnail = torch.nn.functional.interpolate(
            torch.nn.functional.adaptive_avg_pool2d(
                target_tensor,
                (
                    min(8, target_tensor.shape[-2]),
                    min(8, target_tensor.shape[-1]),
                ),
            ),
            size=target_tensor.shape[-2:],
            mode="bilinear",
            align_corners=True,
        ).numpy()
        geometry_null_names = (
            "wrong_image",
            "per_image_channel_mean",
            "black",
            "oracle_8x8_thumbnail",
        )
        geometry_null_reconstructions = np.stack(
            (
                np.roll(
                    geometry_targets,
                    shift=max(1, self.geometry_views // 2),
                    axis=0,
                ),
                np.broadcast_to(
                    geometry_targets.mean(axis=(-2, -1), keepdims=True),
                    geometry_targets.shape,
                ),
                np.zeros_like(geometry_targets),
                thumbnail,
            ),
            axis=0,
        )
        geometry_null_values = evaluate_geometry_batch(
            geometry_null_reconstructions,
            geometry_targets,
            directions=self.geometry_directions,
            workers=self.geometry_workers,
        )
        geometry_null_rows = {
            name: row
            for name, row in zip(
                geometry_null_names,
                mean_geometry_statistics(geometry_null_values),
            )
        }

        nulls = {
            name: self._averaged_metrics(values, self.views)
            for name, values in sorted(self.null_statistic_sums.items())
        }
        channel_mean_histogram = nulls["per_image_channel_mean"][
            "color_histogram_w1"
        ]
        wrong_geometry = geometry_null_rows["wrong_image"]
        geometry_recovery_metrics = {
            "sdf_svg_transport_distance": "sdf_svg_recovery_fraction",
            "sdf_svg_contour_transport": (
                "sdf_svg_contour_recovery_fraction"
            ),
            "sdf_svg_volume_transport": "sdf_svg_volume_recovery_fraction",
        }
        rows = []
        for rate in range(self.rates):
            row = self._averaged_metrics(
                self.statistic_sums[rate],
                self.views,
            )
            row.update(conditioning[rate])
            row.update(
                {
                    name: round(value, 6)
                    for name, value in geometry_rows[rate].items()
                    if name != "sdf_svg_slice_count"
                }
            )
            row["color_histogram_recovery_fraction"] = round(
                1.0
                - row["color_histogram_w1"]
                / max(channel_mean_histogram, 1e-12),
                6,
            )
            for metric, recovery in geometry_recovery_metrics.items():
                row[recovery] = round(
                    1.0
                    - row[metric] / max(wrong_geometry[metric], 1e-12),
                    6,
                )
            rows.append(dict(sorted(row.items())))

        return {
            "statistics_by_rate": rows,
            "histogram_conditioning_controls_by_rate": controls,
            "image_statistic_nulls": nulls,
            "geometry_nulls": {
                null: {
                    name: round(value, 6)
                    for name, value in values.items()
                    if name != "sdf_svg_slice_count"
                }
                for null, values in geometry_null_rows.items()
            },
            "configuration": {
                "version": 1,
                "mandatory_with_any_raster_error_report": True,
                "colour_views": self.views,
                "histogram_bins": self.histogram_bins,
                "geometry_views": self.geometry_views,
                "geometry_shape": list(self.geometry_shape or ()),
                "geometry_scalar_fields": [
                    "target-border foreground distance",
                    "luminance",
                    "red-green opponent",
                    "blue-yellow opponent",
                ],
                "geometry_level_fractions": [0.25, 0.5, 0.75],
                "geometry_transport_directions": self.geometry_directions,
            },
        }
