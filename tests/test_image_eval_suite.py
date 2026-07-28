from pathlib import Path

import numpy as np
import torch

from codec.color_transport import (
    histogram_conditioning_statistics,
    histogram_descriptors,
)
from codec.sdf_svg_metrics import (
    analyze_image_geometry,
    evaluate_geometry_batch,
    mean_geometry_statistics,
    write_contour_svg,
)
from codec.strict_image_eval import StrictImageAccumulator


def _structured_images() -> torch.Tensor:
    images = torch.zeros(4, 3, 24, 40)
    images[0, 0, 3:18, 4:16] = 1.0
    images[1, 1, 5:22, 12:35] = 0.8
    images[2, 2, 2:12, 20:38] = 0.6
    images[3, :, 8:20, 6:32] = torch.tensor([0.9, 0.4, 0.1])[:, None, None]
    return images


def test_histogram_metrics_detect_identity_and_unconditional_output():
    target = _structured_images()
    target_histograms = histogram_descriptors(target, bins=32)
    identity = histogram_conditioning_statistics(
        target_histograms,
        target_histograms,
    )
    grey = histogram_descriptors(torch.full_like(target, 0.5), bins=32)
    unconditional = histogram_conditioning_statistics(
        grey,
        target_histograms,
    )

    assert float(identity["color_histogram_binned_w1"]) == 0.0
    assert torch.allclose(
        identity["color_histogram_conditioning"],
        torch.tensor(1.0),
        atol=1e-6,
    )
    assert torch.allclose(
        identity["color_histogram_conditioning_cka"],
        torch.tensor(1.0),
        atol=1e-6,
    )
    assert float(unconditional["color_histogram_binned_w1"]) > 0.15
    assert float(unconditional["color_histogram_conditioning_cka"]) < 1e-6
    assert float(unconditional["color_histogram_spread_log_error"]) > 10.0


def test_sdf_svg_transport_is_zero_for_identity_at_rectangular_resolution():
    target = np.moveaxis(_structured_images()[0].numpy(), 0, -1)
    geometry = analyze_image_geometry(target, target)

    assert geometry.height == 24
    assert geometry.width == 40
    assert geometry.slices
    for name, value in geometry.statistics.items():
        if name != "sdf_svg_slice_count":
            assert abs(value) < 1e-12, (name, value)


def test_sdf_svg_transport_rejects_missing_foreground_and_details():
    target = _structured_images()[0].numpy()
    blank = np.zeros_like(target)
    geometry = analyze_image_geometry(blank, target)

    assert geometry.statistics["sdf_svg_transport_distance"] > 0.1
    assert geometry.statistics["sdf_svg_contour_transport"] > 0.1
    assert geometry.statistics["sdf_svg_volume_transport"] > 0.05
    assert geometry.statistics["sdf_svg_sdf_l1"] > 0.05


def test_batched_geometry_keeps_rate_and_image_axes():
    targets = _structured_images()[:2].numpy()
    reconstructions = np.stack(
        (
            targets.copy(),
            np.zeros_like(targets),
        ),
        axis=0,
    )
    values = evaluate_geometry_batch(
        reconstructions,
        targets,
        workers=2,
    )
    means = mean_geometry_statistics(values)

    assert len(means) == 2
    assert means[0]["sdf_svg_transport_distance"] < 1e-12
    assert means[1]["sdf_svg_transport_distance"] > 0.05


def test_sdf_contours_are_written_as_svg_paths(tmp_path: Path):
    target = _structured_images()[0].numpy()
    reconstruction = torch.roll(
        _structured_images()[0],
        shifts=3,
        dims=-1,
    ).numpy()
    geometry = analyze_image_geometry(reconstruction, target)
    destination = tmp_path / "contours.svg"
    write_contour_svg(destination, geometry)
    content = destination.read_text()

    assert "<svg" in content
    assert "<path" in content
    assert "#55ffff" in content
    assert "#ff55ff" in content


def test_streaming_strict_evaluator_pairs_every_error_with_distribution_geometry():
    targets = _structured_images()
    evaluator = StrictImageAccumulator(
        rates=2,
        expected_views=4,
        geometry_views=4,
        geometry_side=24,
        geometry_workers=2,
    )
    for start in (0, 2):
        batch = targets[start : start + 2]
        evaluator.add(
            batch,
            torch.stack((batch, torch.zeros_like(batch)), dim=0),
        )
    result = evaluator.finalize()
    identity, blank = result["statistics_by_rate"]

    assert identity["color_histogram_w1"] == 0.0
    assert abs(identity["sdf_svg_transport_distance"]) < 1e-12
    assert identity["color_histogram_conditioning"] > 0.99
    assert identity["sdf_svg_recovery_fraction"] > 0.99
    assert blank["color_histogram_w1"] > 0.05
    assert blank["sdf_svg_transport_distance"] > 0.05
    assert result["configuration"]["mandatory_with_any_raster_error_report"]
    assert "wrong_image" in result["geometry_nulls"]
