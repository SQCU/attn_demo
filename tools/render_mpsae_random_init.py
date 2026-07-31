"""Render coefficient-native dragon documents through one random MPSAE.

This is an end-to-end evaluation entrypoint, not a model definition.  The
decoder is called through its strict public boundary: one scalar categorical
ID per token and packed framed-token offsets.  The four leading IDs declare
the content budget and coefficient geometry. Encoder states, continuous
quantized rows, source parameters, reference coefficients, and an external
geometry oracle are not decoder inputs.
"""

from argparse import ArgumentParser
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.mpsae import Codec  # noqa: E402
from codec.mpsae_configuration import mpsae_config_from_mapping  # noqa: E402
from src.data import (  # noqa: E402
    CoefficientBatch,
    frame_coefficient_content_tokens,
    open_source,
    pack_coefficient_morton_prefixes,
    pack_encoder_morton_prefixes,
    prepare_batch,
    prefix_token_schedule,
)
from src.data.export import export_array, write_png  # noqa: E402


DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def _display_image(values: np.ndarray) -> Image.Image:
    pixels = np.round(
        np.clip(np.moveaxis(values, 0, -1), 0.0, 1.0) * 255.0
    ).astype(np.uint8)
    return Image.fromarray(pixels)


def _fit_image(
    image: Image.Image,
    width: int,
    height: int,
    background: tuple[int, int, int],
) -> Image.Image:
    scale = min(width / image.width, height / image.height)
    resized = image.resize(
        (
            max(1, round(image.width * scale)),
            max(1, round(image.height * scale)),
        ),
        resample=Image.Resampling.LANCZOS,
    )
    cell = Image.new("RGB", (width, height), background)
    cell.paste(
        resized,
        (
            (width - resized.width) // 2,
            (height - resized.height) // 2,
        ),
    )
    return cell


def _write_montage(
    rows: list[tuple[Image.Image, Image.Image, str]],
    config: dict[str, object],
    destination: Path,
) -> None:
    cell_width = int(config["cell_width"])
    cell_height = int(config["cell_height"])
    label_height = int(config["label_height"])
    column_gap = int(config["column_gap"])
    row_gap = int(config["row_gap"])
    margin = int(config["margin"])
    background = tuple(int(value) for value in config["background"])
    cell_background = tuple(
        int(value) for value in config["cell_background"]
    )
    text_color = tuple(int(value) for value in config["text_color"])
    row_height = label_height + cell_height
    canvas = Image.new(
        "RGB",
        (
            margin * 2 + cell_width * 2 + column_gap,
            margin * 2 + len(rows) * row_height + (len(rows) - 1) * row_gap,
        ),
        background,
    )
    draw = ImageDraw.Draw(canvas)
    for row_index, (reference, reconstruction, label) in enumerate(rows):
        y = margin + row_index * (row_height + row_gap)
        draw.text((margin, y), f"{label}  ·  reference", fill=text_color)
        draw.text(
            (margin + cell_width + column_gap, y),
            f"{label}  ·  random-init token decode",
            fill=text_color,
        )
        canvas.paste(
            _fit_image(
                reference,
                cell_width,
                cell_height,
                cell_background,
            ),
            (margin, y + label_height),
        )
        canvas.paste(
            _fit_image(
                reconstruction,
                cell_width,
                cell_height,
                cell_background,
            ),
            (
                margin + cell_width + column_gap,
                y + label_height,
            ),
        )
    canvas.save(destination)


def render(
    configuration_path: Path,
    device_name: str,
    output_override: Path | None,
) -> Path:
    configuration = json.loads(configuration_path.read_text())
    data_config = configuration["data"]
    model_config = configuration["model"]
    compiler_config = configuration["compiler"]
    render_config = configuration["render"]
    routed_interaction_fraction = torch.tensor(
        float(render_config["routed_interaction_fraction"]),
        dtype=torch.float32,
        device=device_name,
    )
    output = (
        output_override
        if output_override is not None
        else ROOT / str(render_config["output_directory"])
    )
    output.mkdir(parents=True, exist_ok=True)

    device = torch.device(device_name)
    dtype = DTYPES[str(model_config["dtype"])]
    torch.manual_seed(int(model_config["seed"]))
    source = open_source(
        str(data_config["source"]),
        config=data_config["config"],
        device=device,
    )
    sample_keys = tuple(data_config["sample_keys"])
    references = prepare_batch(source, sample_keys)
    model_inputs = CoefficientBatch(
        bricks=references.bricks.to(dtype=dtype),
        geometry=references.geometry,
        source_parameters=references.source_parameters,
    )
    codec = Codec(
        mpsae_config_from_mapping(
            model_config,
            references.layouts[0].brick_width,
        ),
        device=device,
        dtype=dtype,
    ).eval()
    codec.prepare_compiled_execution_()
    encoder_stream = pack_encoder_morton_prefixes(
        model_inputs,
        codec.config.encoder_context_maximum_blocks,
        codec.config.encoder_context_fraction,
    )
    token_counts = encoder_stream.explored_block_counts
    schedule = prefix_token_schedule(encoder_stream, token_counts)

    def encode_program(coefficient_documents):
        return codec.encode(
            coefficient_documents,
            token_counts,
            routed_interaction_fraction,
        )

    compiled_encode = torch.compile(
        encode_program,
        backend=str(compiler_config["backend"]),
        fullgraph=bool(compiler_config["fullgraph"]),
        dynamic=bool(compiler_config["dynamic"]),
    )
    with torch.no_grad():
        encoding = compiled_encode(model_inputs)
        framed = frame_coefficient_content_tokens(
            codec.frame_header_codec,
            encoding.tokens.ids,
            encoding.encoder.token_offsets,
            model_inputs.geometry,
        )
        token_ids = framed.token_ids.detach().clone()
        token_offsets = framed.document_offsets.detach().clone()
        prepared_decode = codec.prepare_framed_decode(
            token_ids,
            token_offsets,
        )

        def decode_program(content_ids, content_offsets, header_ids):
            return codec.decoder(
                codec.intercode.lookup(content_ids),
                content_offsets,
                header_ids,
                prepared_decode.declared_content_counts,
                prepared_decode.geometry,
                pair_count=prepared_decode.sparse_pair_count,
                routed_interaction_fraction=(
                    routed_interaction_fraction
                ),
            )

        compiled_decode = torch.compile(
            decode_program,
            backend=str(compiler_config["backend"]),
            fullgraph=bool(compiler_config["fullgraph"]),
            dynamic=bool(compiler_config["dynamic"]),
        )
        decoding = compiled_decode(
            prepared_decode.content_token_ids,
            prepared_decode.content_token_offsets,
            prepared_decode.header_token_ids,
        )

    reconstruction_targets = pack_coefficient_morton_prefixes(
        references,
        codec.config.encoder_context_maximum_blocks,
        codec.config.encoder_context_fraction,
    )
    rows = []
    document_records = []
    for index, sample_key in enumerate(sample_keys):
        reference = reconstruction_targets.document(index)
        reconstruction = decoding.coefficients.document(index)
        reference_path = output / f"sample_{index:02d}_reference.png"
        reconstruction_path = (
            output / f"sample_{index:02d}_random_init_decode.png"
        )
        write_png(reference.bricks, reference.layout, reference_path)
        write_png(
            reconstruction.bricks,
            reconstruction.layout,
            reconstruction_path,
        )
        reference_image = _display_image(
            export_array(reference.bricks, reference.layout)
        )
        reconstruction_image = _display_image(
            export_array(
                reconstruction.bricks,
                reconstruction.layout,
            )
        )
        label = (
            f"sample {sample_key}  "
            f"{reference.layout.width}×{reference.layout.height}  "
            f"{encoder_stream.explored_block_counts[index]}/"
            f"{reference.layout.brick_count} coefficient blocks explored  "
            f"{token_counts[index]} tokens"
        )
        rows.append((reference_image, reconstruction_image, label))
        start = int(token_offsets[index].item())
        stop = int(token_offsets[index + 1].item())
        document_records.append(
            {
                "sample_key": sample_key,
                "width": reference.layout.width,
                "height": reference.layout.height,
                "declared_coefficient_blocks": (
                    reference.layout.brick_count
                ),
                "explored_coefficient_blocks": (
                    encoder_stream.explored_block_counts[index]
                ),
                "tokens": token_counts[index],
                "token_ids": token_ids[start:stop].cpu().tolist(),
            }
        )

    montage_path = output / str(render_config["montage_filename"])
    _write_montage(rows, render_config, montage_path)
    route_support = (
        decoding.sparse_writes.selection.edge_offsets.diff().float()
    )
    manifest = {
        "name": configuration["name"],
        "configuration": str(configuration_path),
        "model_seed": int(model_config["seed"]),
        "device": str(device),
        "dtype": str(dtype),
        "encoder_context_maximum_blocks": (
            codec.config.encoder_context_maximum_blocks
        ),
        "declared_coefficient_blocks": references.bricks.shape[0],
        "explored_coefficient_blocks": encoder_stream.bricks.shape[0],
        "decoder_boundary": [
            "self_describing_categorical_token_ids",
            "packed_framed_token_offsets",
        ],
        "document_count": references.document_count,
        "parameter_count": sum(
            parameter.numel() for parameter in codec.parameters()
        ),
        "vocabulary_size": codec.intercode.vocabulary_size,
        "bits_per_token": codec.intercode.bits_per_token,
        "finite_scalar_factors": codec.config.finite_scalar.factors,
        "mean_sparse_write_support": float(route_support.mean().cpu()),
        "routed_interaction_fraction": float(
            routed_interaction_fraction.cpu()
        ),
        "documents": document_records,
        "montage": montage_path.name,
    }
    (output / str(render_config["manifest_filename"])).write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    return montage_path


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs/mpsae_random_init_dragon.json",
    )
    parser.add_argument("--device", default="mps")
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    print(
        render(
            arguments.config,
            arguments.device,
            arguments.output,
        )
    )


if __name__ == "__main__":
    main()
