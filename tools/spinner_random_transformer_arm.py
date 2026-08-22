"""Real-AE spinner arm: the model's actual modules at random init.

The spinner coefficient documents flow through the repository's REAL
embedding and unembedding modules (see run_realae docstring for the
exact inventory) at random init, full 192-frame schedule, video-typed
output.  No hand-rolled projection matrices exist in this tool: the
former randn "backbone" mode was removed per
docs/scour-manifest-20260821.md (its P4 spectra/cosine findings are
recorded in reports/spinner_replication_20260821.md).
"""

from argparse import ArgumentParser
import json
import math
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.sit_configuration_io import load_configuration
from codec.sit_continuous_experiment import build_codec
from src.dnn.modules.sparse_packed_attention import (
    build_sparse_packed_local_causal_block_mask,
)
from tools.render_spinner_gauged_carrier_probe import (
    apply_passes,
    gauge_passes,
    invert_passes,
)
from tools.render_spinner_ztc_probe import (
    analyze,
    render_board,
    render_board_iso,
    synthesize,
    keep_masks,
    truncate,
    open_encoder_rgb,
    magnitudes_norm,
    descendant_pool,
)

_RENDER_EPSILON = 3e-2  # SEARCHED: mid anchor, matching the base probe.


def morton_order(grid: int) -> torch.Tensor:
    ys, xs = torch.meshgrid(
        torch.arange(grid), torch.arange(grid), indexing="ij"
    )
    code = torch.zeros_like(ys)
    for bit in range(grid.bit_length()):
        code |= ((xs >> bit) & 1) << (2 * bit)
        code |= ((ys >> bit) & 1) << (2 * bit + 1)
    return code.flatten().argsort()


def brickify16(plane: torch.Tensor) -> torch.Tensor:
    """[g, g] -> [nb*nb, 16]: 4x4-cell bricks, Morton cells, Morton bricks."""

    grid = plane.shape[0]
    nb = grid // 4
    cells = (
        plane.view(nb, 4, nb, 4).permute(0, 2, 1, 3).reshape(nb, nb, 16)
    )
    cells = cells[..., morton_order(4)]
    flat = cells.reshape(nb * nb, 16)
    return flat[morton_order(nb)] if nb > 1 else flat


def unbrickify16(rows: torch.Tensor, grid: int) -> torch.Tensor:
    """Invert brickify16 for one plane."""

    nb = grid // 4
    flat = rows
    if nb > 1:
        flat = rows[morton_order(nb).argsort()]
    cells = flat.reshape(nb, nb, 16)[..., morton_order(4).argsort()]
    return (
        cells.reshape(nb, nb, 4, 4).permute(0, 2, 1, 3).reshape(grid, grid)
    )


def run_realae(arguments) -> None:
    """The model's REAL AE modules at random init, video-typed output.

    Exercised modules (exact): encoder.independent_patch_embeddings /
    patch_embeddings bank via ContinuousSITEncoder.project_scale_values;
    encoder.backbone (PackedCausalTransformer); encoder.latent_projection
    (ConfiguredProjection); decoder.latent_embedding
    (ConfiguredLatentEmbedding); decoder.metadata_embedding
    (PackedLiteralPrefixEmbedding, empty literal prefix); decoder.backbone
    via ContinuousSITDecoder.forward_packed_content; decoder
    patch-output bank via project_content_rows.  Bypassed: counted
    kernels, route/field machinery, metadata token content (no metadata
    RVQ ids in a coefficients-only probe) -- every projection that IS
    the AE embedding/unembedding is the real module.
    """

    out = arguments.output_directory
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda"
    torch.manual_seed(arguments.seed)
    configuration = load_configuration(arguments.configuration)
    model_values = configuration["model"]
    dtype = {"bfloat16": torch.bfloat16, "float32": torch.float32}[
        str(model_values["dtype"])
    ]
    model = build_codec(model_values, (48, 144), device=device, dtype=dtype)
    model = model.to(device)
    model.eval()
    encoder = model.encoder
    decoder = model.decoder
    if decoder.dense_backbone_workspace is None:
        decoder.allocate_dense_execution_workspace_(device)

    suffix = "_iso" if arguments.board == "iso" else ""
    if arguments.gauged:
        suffix = suffix + "_gauged"
    sink = open_encoder_rgb(
        out / f"autoencode_realae{suffix}.mp4", arguments.size, 24
    )
    sink_ztc = open_encoder_rgb(
        out / f"autoencode_realae_ztc{suffix}.mp4", arguments.size, 24
    )
    report = {"board": arguments.board, "frames": arguments.frames,
              "gauged": bool(arguments.gauged), "gauge_program": []}
    brightness = []

    with torch.no_grad():
        for frame_index in range(arguments.frames):
            if arguments.board == "iso":
                frame, theta, shear = render_board_iso(
                    frame_index, arguments.frames, arguments.size
                )
                planes = [frame[..., c] for c in range(3)]
            else:
                gray, theta, shear = render_board(
                    frame_index, arguments.frames, arguments.size
                )
                planes = [gray, gray, gray]
            passes = None
            if arguments.gauged:
                # Gauge as data-boundary operand: canonicalize before
                # analysis, invert after synthesis; (theta, shear) rides
                # as header-operand metadata in the receipt, never in
                # any coefficient payload.
                passes = gauge_passes(theta, shear, arguments.size)
                report["gauge_program"].append([theta, shear])
                planes = [apply_passes(plane, passes) for plane in planes]
            docs = [analyze(plane, arguments.levels) for plane in planes]
            level_grids = [lh.shape[0] for lh, _, _ in docs[0][1]]

            approx_row = torch.cat(
                [brickify16(docs[c][0]) for c in range(3)], dim=-1
            )  # [1, 48]
            detail_rows = []
            level_counts = []
            for level in range(len(level_grids) - 1, -1, -1):  # coarse->fine
                parts = []
                for subband in range(3):
                    for c in range(3):
                        plane = docs[c][1][level][subband]
                        parts.append(brickify16(plane))
                rows_level = torch.cat(parts, dim=-1)  # [nb^2, 144]
                detail_rows.append(rows_level)
                level_counts.append(rows_level.shape[0])
            detail_rows = torch.cat(detail_rows, dim=0)

            scale_values = (
                approx_row.to(device=device, dtype=dtype),
                detail_rows.to(device=device, dtype=dtype),
            )
            embedded = encoder.project_scale_values(scale_values)
            states = torch.cat(embedded, dim=0)
            rows = states.shape[0]
            positions = torch.arange(rows, dtype=torch.int64, device=device)
            document_ids = torch.zeros(
                rows, dtype=torch.int64, device=device
            )
            document_offsets = torch.tensor(
                [0, rows], dtype=torch.int64, device=device
            )
            block_mask = build_sparse_packed_local_causal_block_mask(
                document_offsets=document_offsets,
                document_ids=document_ids,
                positions=positions,
                local_window=int(encoder.backbone.config.context_length),
            )
            workspace = encoder.backbone.allocate_execution_workspace(
                row_capacity=rows, device=device
            )
            hidden = encoder.backbone(
                states,
                positions,
                block_mask,
                torch.tensor(rows, dtype=torch.int32, device=device),
                workspace,
            )
            latents = encoder.latent_projection(hidden)
            content_states = decoder.latent_embedding(latents)
            from de_fault_transformer.packed_literal_prefix import (
                PackedLiteralPrefixInput,
            )
            packed = decoder.metadata_embedding(
                PackedLiteralPrefixInput(
                    literal_token_ids=torch.empty(
                        0, dtype=torch.int64, device=device
                    ),
                    literal_document_offsets=torch.zeros(
                        2, dtype=torch.int64, device=device
                    ),
                    continuous_rows=content_states,
                    continuous_document_offsets=document_offsets,
                )
            )
            decoding = decoder.forward_packed_content(
                packed,
                (
                    torch.tensor([0], dtype=torch.int64, device=device),
                    torch.arange(
                        1, rows, dtype=torch.int64, device=device
                    ),
                ),
            )
            approx_out, detail_out = (
                value.float().cpu().double()
                for value in decoding.scale_values
            )

            out_docs = [[None, []] for _ in range(3)]
            for c in range(3):
                out_docs[c][0] = unbrickify16(
                    approx_out[:, c * 16 : (c + 1) * 16],
                    docs[c][0].shape[0],
                )
            offset = 0
            channel_details = [[] for _ in range(3)]
            for position, level in enumerate(
                range(len(level_grids) - 1, -1, -1)
            ):
                count = level_counts[position]
                rows_level = detail_out[offset : offset + count]
                offset += count
                grid = level_grids[level]
                for c in range(3):
                    triple = []
                    for subband in range(3):
                        column = (subband * 3 + c) * 16
                        triple.append(
                            unbrickify16(
                                rows_level[:, column : column + 16], grid
                            )
                        )
                    channel_details[c].append((level, tuple(triple)))
            channel_details = [
                [
                    triple
                    for _, triple in sorted(entries, key=lambda item: item[0])
                ]
                for entries in channel_details
            ]

            channels = [
                synthesize(out_docs[c][0], channel_details[c])
                for c in range(3)
            ]
            if passes is not None:
                channels = [invert_passes(c, passes) for c in channels]
            image = torch.stack(channels, dim=-1)
            brightness.append(float(image.mean()))
            clamped = image.clamp(0.0, 1.0)
            sink.stdin.write(
                (clamped * 255.0).round().to(torch.uint8).numpy().tobytes()
            )
            energy = sum(
                float((out_docs[c][0] ** 2).sum())
                + sum(
                    float((a * a).sum() + (b * b).sum() + (h * h).sum())
                    for a, b, h in channel_details[c]
                )
                for c in range(3)
            )
            count_total = sum(
                out_docs[c][0].numel()
                + sum(
                    a.numel() * 3 for a, _, _ in channel_details[c]
                )
                for c in range(3)
            )
            rms = math.sqrt(energy / count_total)
            maxima = descendant_pool(magnitudes_norm(channel_details))
            masks = keep_masks(maxima, rms, _RENDER_EPSILON)
            truncated_channels = [
                synthesize(
                    out_docs[c][0],
                    truncate(channel_details[c], masks),
                )
                for c in range(3)
            ]
            if passes is not None:
                truncated_channels = [
                    invert_passes(c, passes) for c in truncated_channels
                ]
            truncated = torch.stack(truncated_channels, dim=-1).clamp(0.0, 1.0)
            sink_ztc.stdin.write(
                (truncated * 255.0).round().to(torch.uint8).numpy().tobytes()
            )

    for encoder_sink in (sink, sink_ztc):
        encoder_sink.stdin.close()
        encoder_sink.wait()
    report["brightness_mean"] = sum(brightness) / len(brightness)
    report["video_bytes"] = {
        f"autoencode_realae{suffix}": (
            out / f"autoencode_realae{suffix}.mp4"
        ).stat().st_size,
        f"autoencode_realae_ztc{suffix}": (
            out / f"autoencode_realae_ztc{suffix}.mp4"
        ).stat().st_size,
    }
    (out / f"report_realae{suffix}.json").write_text(
        json.dumps(report, indent=2)
    )
    print(json.dumps(report, indent=2))


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--gauged", action="store_true")
    parser.add_argument("--levels", type=int, default=6)
    parser.add_argument("--frames", type=int, default=192)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--configuration",
        type=Path,
        default=ROOT / "configs" / "sit_sparse_multilod_rvq_overfit_2min.json",
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=ROOT / "figures" / "spinner_replication" / "transformer_arm",
    )
    parser.add_argument("--board", choices=("gray", "iso"), default="gray")
    arguments = parser.parse_args()
    run_realae(arguments)


if __name__ == "__main__":
    main()
