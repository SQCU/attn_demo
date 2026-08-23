"""Transcode persisted full-resolution page renders into Haar documents.

This is an offline corpus boundary, not a training data source. It reads the
original page-render artifact once and writes self-described dense coefficient
sequences. Runtime data preparation subsequently reads only those sequences;
neither the data module nor the trainer decodes or materializes an image grid.

All coefficients are retained. In particular, this program has no magnitude,
energy, occupancy, JPEG-quality, or support threshold that could erase glyph
curves before they become an autoencoding target.
"""

from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.terminal_host import terminal_host_array  # noqa: E402

from src.data.coefficients import (  # noqa: E402
    CoefficientLayout,
    pack_packed_subbands,
)
from src.data.haar import analyze_single_scanlines  # noqa: E402


def _transcode_document(
    image: np.ndarray,
    *,
    levels: int,
    cells_per_brick: int,
    scalar_order: str,
    device: torch.device,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    height, width, channels = (int(value) for value in image.shape)
    source = (
        torch.from_numpy(image)
        .to(device=device, dtype=torch.float32)
        .mul_(1.0 / 255.0)
        .view(height * width, channels)
    )
    bands = analyze_single_scanlines(
        lambda start, stop: source[start:stop],
        shape=(height, width),
        levels=levels,
        maximum_points_per_call=height * width,
    )
    layout = CoefficientLayout(
        height=height,
        width=width,
        channels=channels,
        levels=levels,
        cells_per_brick=cells_per_brick,
        transform="haar",
        scalar_order=scalar_order,
    )
    values = terminal_host_array(
        pack_packed_subbands(bands, (layout,)).flatten(),
        dtype=torch.float16,
    )
    return values, (channels, height, width, levels)


def transcode(
    source_path: Path,
    destination: Path,
    *,
    levels: int,
    cells_per_brick: int,
    scalar_order: str,
    documents_per_part: int,
    device: torch.device,
) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    with np.load(source_path, allow_pickle=False) as source:
        images = source["img"]
        document_count = int(images.shape[0])
        for part, start in enumerate(
            range(0, document_count, documents_per_part)
        ):
            stop = min(document_count, start + documents_per_part)
            values = []
            offsets = [0]
            shapes = []
            for document in range(start, stop):
                coefficient_values, shape = _transcode_document(
                    images[document],
                    levels=levels,
                    cells_per_brick=cells_per_brick,
                    scalar_order=scalar_order,
                    device=device,
                )
                values.append(coefficient_values)
                offsets.append(offsets[-1] + coefficient_values.size)
                shapes.append(shape)
            path = destination / f"part_{part:05d}.npz"
            np.savez(
                path,
                coefficient_value=np.concatenate(values),
                coefficient_offset=np.asarray(offsets, dtype=np.int64),
                story=np.arange(start, stop, dtype=np.int64),
                rendition=np.zeros(stop - start, dtype=np.int32),
                pshape=np.asarray(shapes, dtype=np.int32),
                transform=np.asarray("haar"),
                ordering=np.asarray("scale_major_morton_minor"),
                scalar_order=np.asarray(scalar_order),
                cells_per_brick=np.asarray(cells_per_brick, dtype=np.int32),
                source_artifact=np.asarray(str(source_path)),
                source_rows=np.arange(start, stop, dtype=np.int64),
            )
            print(
                f"{path}: documents={stop - start} "
                f"coefficient_values={offsets[-1]}"
            )


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument(
        "--source",
        type=Path,
        default=ROOT / "data/tinystories_jxl_shard400/pairs.npz",
    )
    parser.add_argument(
        "--destination",
        type=Path,
        default=ROOT / "data/tinystories_fields_haar_reference400/parts",
    )
    parser.add_argument("--levels", type=int, default=5)
    parser.add_argument("--cells-per-brick", type=int, default=16)
    parser.add_argument("--scalar-order", required=True)
    parser.add_argument("--documents-per-part", type=int, default=25)
    parser.add_argument("--device", default="cpu")
    arguments = parser.parse_args()
    transcode(
        arguments.source.expanduser().resolve(),
        arguments.destination.expanduser().resolve(),
        levels=arguments.levels,
        cells_per_brick=arguments.cells_per_brick,
        scalar_order=arguments.scalar_order,
        documents_per_part=arguments.documents_per_part,
        device=torch.device(arguments.device),
    )


if __name__ == "__main__":
    main()
