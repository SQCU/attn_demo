"""Terminal visualization of input-specific Morton graph predictions."""

from pathlib import Path

import numpy as np
from PIL import Image
import torch

from codec.morton_successor_graph import (
    MortonSuccessorPrediction,
    spatial_successor_section,
)


def _valid_array(
    prediction: MortonSuccessorPrediction,
    depth: int,
) -> np.ndarray:
    return (
        spatial_successor_section(
            prediction.valid[depth],
            depth,
        )
        .detach()
        .cpu()
        .numpy()
    )


def _crop_to_valid(
    pixels: np.ndarray,
    valid: np.ndarray,
) -> np.ndarray:
    rows = np.flatnonzero(valid.any(axis=1))
    columns = np.flatnonzero(valid.any(axis=0))
    return pixels[
        rows[0] : rows[-1] + 1,
        columns[0] : columns[-1] + 1,
    ]


def _observed_pixels(
    prediction: MortonSuccessorPrediction,
    depth: int,
) -> np.ndarray:
    observed = (
        spatial_successor_section(
            prediction.observed[depth],
            depth,
        )
        .detach()
        .cpu()
        .numpy()
    )
    valid = _valid_array(prediction, depth)
    pixels = np.zeros((*observed.shape, 3), dtype=np.uint8)
    pixels[:] = (12, 14, 19)
    pixels[observed] = (75, 225, 170)
    pixels[~valid] = (48, 44, 56)
    return _crop_to_valid(pixels, valid)


def _probability_pixels(
    prediction: MortonSuccessorPrediction,
    depth: int,
) -> np.ndarray:
    probability = (
        spatial_successor_section(
            prediction.probability[depth],
            depth,
        )
        .detach()
        .float()
        .cpu()
        .numpy()
    )
    finite = np.isfinite(probability)
    values = np.nan_to_num(probability, nan=0.0)
    pixels = np.empty((*values.shape, 3), dtype=np.uint8)
    pixels[..., 0] = np.round(12 + 86 * values).astype(np.uint8)
    pixels[..., 1] = np.round(14 + 201 * values).astype(np.uint8)
    pixels[..., 2] = np.round(19 + 236 * values).astype(np.uint8)
    valid = _valid_array(prediction, depth)
    pixels[~finite] = (48, 44, 56)
    return _crop_to_valid(pixels, valid)


def _error_pixels(
    prediction: MortonSuccessorPrediction,
    depth: int,
) -> np.ndarray:
    error = (
        spatial_successor_section(
            prediction.signed_error[depth],
            depth,
        )
        .detach()
        .float()
        .cpu()
        .numpy()
    )
    finite = np.isfinite(error)
    values = np.nan_to_num(error, nan=0.0)
    positive = np.maximum(values, 0.0)
    negative = np.maximum(-values, 0.0)
    pixels = np.empty((*values.shape, 4), dtype=np.uint8)
    pixels[..., 0] = np.round(
        12 + 243 * positive + 45 * negative
    ).clip(0, 255).astype(np.uint8)
    pixels[..., 1] = np.round(
        14 + 76 * positive + 105 * negative
    ).clip(0, 255).astype(np.uint8)
    pixels[..., 2] = np.round(
        19 + 131 * positive + 236 * negative
    ).clip(0, 255).astype(np.uint8)
    pixels[..., 3] = np.round(
        32 + 223 * np.abs(values)
    ).clip(0, 255).astype(np.uint8)
    valid = _valid_array(prediction, depth)
    pixels[~finite] = (48, 44, 56, 255)
    return _crop_to_valid(pixels, valid)


def _write_pixels(
    pixels: np.ndarray,
    destination: Path,
    *,
    display_side: int,
    continuous: bool,
) -> None:
    image = Image.fromarray(
        pixels,
        mode="RGBA" if pixels.shape[-1] == 4 else "RGB",
    )
    scale = min(
        display_side / image.width,
        display_side / image.height,
    )
    resized = image.resize(
        (
            max(1, round(image.width * scale)),
            max(1, round(image.height * scale)),
        ),
        resample=(
            Image.Resampling.BILINEAR
            if continuous
            else Image.Resampling.NEAREST
        ),
    )
    image = Image.new(
        resized.mode,
        (display_side, display_side),
        (12, 14, 19, 255)
        if resized.mode == "RGBA"
        else (12, 14, 19),
    )
    image.paste(
        resized,
        (
            (display_side - resized.width) // 2,
            (display_side - resized.height) // 2,
        ),
    )
    image.save(destination, format="PNG")


def write_successor_prediction_panels(
    prediction: MortonSuccessorPrediction,
    depth: int,
    destination_directory: Path,
    stem: str,
    *,
    display_side: int,
) -> dict[str, str]:
    """Write observed, predicted, and signed-error graph panels."""

    destination_directory.mkdir(parents=True, exist_ok=True)
    paths = {
        "observed": destination_directory / f"{stem}_observed.png",
        "probability": (
            destination_directory / f"{stem}_probability.png"
        ),
        "signed_error": (
            destination_directory / f"{stem}_signed_error.png"
        ),
    }
    _write_pixels(
        _observed_pixels(prediction, depth),
        paths["observed"],
        display_side=display_side,
        continuous=False,
    )
    _write_pixels(
        _probability_pixels(prediction, depth),
        paths["probability"],
        display_side=display_side,
        continuous=True,
    )
    _write_pixels(
        _error_pixels(prediction, depth),
        paths["signed_error"],
        display_side=display_side,
        continuous=True,
    )
    return {
        name: path.name
        for name, path in paths.items()
    }


__all__ = ["write_successor_prediction_panels"]
