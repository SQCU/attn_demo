"""Render coefficient-native dragon documents through one random MPSAE.

This is an end-to-end evaluation entrypoint, not a model definition.  The
decoder is called through its strict public boundary: one scalar categorical
ID per token, packed token offsets, and public coefficient geometry.  Encoder
states, continuous quantized rows, source parameters, and reference
coefficients are not decoder inputs.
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
from de_fault_transformer.config import (  # noqa: E402
    FFNConfig,
    LayerAttentionConfig,
    TransformerConfig,
)
from src.data import (  # noqa: E402
    open_source,
    prefix_token_schedule,
    prepare_batch,
)
from src.data.export import export_array, write_png  # noqa: E402
from src.dnn.modules import (  # noqa: E402
    MPSAEConfig,
    MPSAERoutingConfig,
    MPSAEVocabularyConfig,
    MortonFourierConfig,
)


DTYPES = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
}


def _backbone(config: dict[str, object]) -> TransformerConfig:
    attention = config["attention"]
    ffn = config["ffn"]
    layer_count = int(config["num_layers"])
    return TransformerConfig(
        hidden_dim=int(config["hidden_dim"]),
        num_layers=layer_count,
        num_heads=int(config["num_heads"]),
        num_kv_heads=int(config["num_kv_heads"]),
        head_dim=int(config["head_dim"]),
        window_size=int(config["window_size"]),
        ctx_len=int(config["context_length"]),
        ffn=FFNConfig(
            hidden_dim=int(config["hidden_dim"]),
            ffn_dim=int(ffn["intermediate_dim"]),
            activation=str(ffn["activation"]),
            num_experts=int(ffn["num_experts"]),
            top_k=int(ffn["top_k"]),
        ),
        attention=[
            LayerAttentionConfig(
                flex=bool(attention["flex"]),
                linear=bool(attention["linear"]),
                gated=bool(attention["gated"]),
            )
            for _ in range(layer_count)
        ],
        norm_type=str(config["normalization"]),
        norm_eps=float(config["normalization_eps"]),
        gated_attention=bool(attention["gated"]),
        use_output_proj=False,
        activation_checkpointing=str(
            config["activation_checkpointing"]
        ),
        attention_backend=str(config["attention_backend"]),
        rope_kind=str(config["rope_kind"]),
    )


def _model_config(
    config: dict[str, object],
    coefficient_dim: int,
) -> MPSAEConfig:
    coefficient_address = config["coefficient_address"]
    token_address = config["token_address"]
    vocabulary = config["vocabulary"]
    routing = config["routing"]
    return MPSAEConfig(
        coefficient_dim=coefficient_dim,
        code_dim=int(config["code_dim"]),
        coefficient_address=MortonFourierConfig(
            dimension=int(coefficient_address["dimension"]),
            layout_dimensions=int(
                coefficient_address["layout_dimensions"]
            ),
            radix=float(coefficient_address["radix"]),
        ),
        token_address=MortonFourierConfig(
            dimension=int(token_address["dimension"]),
            layout_dimensions=int(token_address["layout_dimensions"]),
            radix=float(token_address["radix"]),
        ),
        encoder_backbone=_backbone(config["encoder_backbone"]),
        decoder_backbone=_backbone(config["decoder_backbone"]),
        vocabulary=MPSAEVocabularyConfig(
            max_components=int(vocabulary["max_components"]),
            amplitudes=tuple(
                float(value) for value in vocabulary["amplitudes"]
            ),
            maximum_amplitude=float(
                vocabulary["maximum_amplitude"]
            ),
            temperature=float(vocabulary["temperature"]),
            router_strength=float(vocabulary["router_strength"]),
            eps=float(vocabulary["eps"]),
        ),
        routing=MPSAERoutingConfig(
            index_heads=int(routing["index_heads"]),
            index_head_dim=int(routing["index_head_dim"]),
            route_capacity=int(routing["route_capacity"]),
            write_hidden_dim=int(routing["write_hidden_dim"]),
            selection_mode=str(routing["selection_mode"]),
            top_p=float(routing["top_p"]),
            temperature=float(routing["temperature"]),
            bias=bool(routing["bias"]),
        ),
        projection_bias=bool(config["projection_bias"]),
        vq_normalization_eps=float(config["vq_normalization_eps"]),
    )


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
    render_config = configuration["render"]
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
    token_count = int(configuration["rate"]["tokens_per_document"])
    schedule = prefix_token_schedule(
        references.geometry,
        (token_count,) * references.document_count,
    )
    codec = Codec(
        _model_config(
            model_config,
            references.layouts[0].brick_width,
        ),
        device=device,
        dtype=dtype,
    ).eval()

    with torch.no_grad():
        encoding = codec.encode(references, schedule)
        token_ids = encoding.tokens.ids.detach().clone()
        token_offsets = encoding.encoder.token_offsets.detach().clone()
        decoding = codec.decode_ids(
            token_ids,
            token_offsets,
            references.geometry,
        )

    rows = []
    document_records = []
    for index, sample_key in enumerate(sample_keys):
        reference = references.document(index)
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
            f"{reference.layout.brick_count} coefficient blocks  "
            f"{token_count} tokens"
        )
        rows.append((reference_image, reconstruction_image, label))
        start = int(token_offsets[index].item())
        stop = int(token_offsets[index + 1].item())
        document_records.append(
            {
                "sample_key": sample_key,
                "width": reference.layout.width,
                "height": reference.layout.height,
                "coefficient_blocks": reference.layout.brick_count,
                "tokens": token_count,
                "token_ids": token_ids[start:stop].cpu().tolist(),
            }
        )

    montage_path = output / str(render_config["montage_filename"])
    _write_montage(rows, render_config, montage_path)
    support = encoding.tokens.active_components.float()
    route_support = decoding.sparse_writes.selection.support_size.float()
    manifest = {
        "name": configuration["name"],
        "configuration": str(configuration_path),
        "model_seed": int(model_config["seed"]),
        "device": str(device),
        "dtype": str(dtype),
        "decoder_boundary": [
            "categorical_token_ids",
            "packed_token_offsets",
            "public_coefficient_geometry",
        ],
        "document_count": references.document_count,
        "parameter_count": sum(
            parameter.numel() for parameter in codec.parameters()
        ),
        "vocabulary_size": codec.intercode.vocabulary_size,
        "bits_per_token": codec.intercode.bits_per_token,
        "mean_active_vq_components": float(support.mean().cpu()),
        "mean_sparse_write_support": float(route_support.mean().cpu()),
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
