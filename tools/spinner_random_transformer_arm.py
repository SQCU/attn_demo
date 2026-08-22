"""Random-init transformer arm for the spinner replication (P4).

Runs embed -> the current purged model's encoder backbone
(PackedCausalTransformer at random init, RoPE positions, local-causal
band mask) -> unembed over packed checkerboard coefficient documents,
exactly the sanctioned fallback of the campaign directive.  No
training, no field machinery, no additive positional payload: position
enters only through the backbone's rotary basis and the band mask.

Measures per pose: (a) axis-aligned brick-lattice spectral peaks of the
output image versus the surrounding annulus median (P4 predicts no
architecture-keyed axis-aligned peaks); (b) cosine similarity of
backbone output states across row pairs whose INPUT bricks are
identical but sit at different Morton positions (P4 predicts high).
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
from tools.render_spinner_ztc_probe import (
    analyze,
    render_board,
    render_board_iso,
    synthesize,
    document_rms,
    descendant_maxima,
    keep_masks,
    truncate,
    open_encoder,
    open_encoder_rgb,
    write_frame,
    magnitudes_norm,
    descendant_pool,
)

_POSES = (0, 24, 80)  # measurement poses: theta 0 / 45 / 150 degrees.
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


def pack_document(approximation, details):
    """Scale-major coarse->fine Morton-ordered brick vectors."""

    rows = []
    widths = []
    grid = approximation.shape[0]
    bricks = (
        approximation.view(grid // 2, 2, grid // 2, 2)
        .permute(0, 2, 1, 3)
        .reshape((grid // 2) ** 2, 4)
    )
    order = morton_order(grid // 2)
    rows.append(bricks[order])
    widths.append(4)
    for lh, hl, hh in reversed(details):  # coarse -> fine
        grid = lh.shape[0]
        stacked = torch.stack((lh, hl, hh), dim=-1)
        bricks = (
            stacked.view(grid // 2, 2, grid // 2, 2, 3)
            .permute(0, 2, 1, 3, 4)
            .reshape((grid // 2) ** 2, 12)
        )
        order = morton_order(grid // 2)
        rows.append(bricks[order])
        widths.append(12)
    return rows, widths


def unpack_details(row_groups, details_template):
    """Invert pack_document for the detail groups (fine list order)."""

    rebuilt = []
    for group, (lh, hl, hh) in zip(reversed(row_groups), details_template):
        grid = lh.shape[0]
        order = morton_order(grid // 2)
        inverse = order.argsort()
        bricks = group[inverse].reshape(grid // 2, grid // 2, 2, 2, 3)
        stacked = bricks.permute(0, 2, 1, 3, 4).reshape(grid, grid, 3)
        rebuilt.append(
            (stacked[..., 0], stacked[..., 1], stacked[..., 2])
        )
    return rebuilt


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

    from codec.sit_configuration_io import load_configuration as _load_conf
    out = arguments.output_directory
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda"
    torch.manual_seed(arguments.seed)
    configuration = _load_conf(arguments.configuration)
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
    sink = open_encoder_rgb(
        out / f"autoencode_realae{suffix}.mp4", arguments.size, 24
    )
    sink_ztc = open_encoder_rgb(
        out / f"autoencode_realae_ztc{suffix}.mp4", arguments.size, 24
    )
    report = {"board": arguments.board, "frames": arguments.frames}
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
            truncated = torch.stack(
                [
                    synthesize(
                        out_docs[c][0],
                        truncate(channel_details[c], masks),
                    )
                    for c in range(3)
                ],
                dim=-1,
            ).clamp(0.0, 1.0)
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
    parser.add_argument(
        "--mode", choices=("backbone", "realae"), default="backbone"
    )
    parser.add_argument("--board", choices=("gray", "iso"), default="gray")
    arguments = parser.parse_args()
    if arguments.mode == "realae":
        run_realae(arguments)
        return
    out = arguments.output_directory
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda"

    torch.manual_seed(arguments.seed)
    configuration = load_configuration(arguments.configuration)
    model_values = configuration["model"]
    dtype_name = str(model_values["dtype"])
    dtype = {"bfloat16": torch.bfloat16, "float32": torch.float32}[dtype_name]
    model = build_codec(
        model_values, (48, 144), device=device, dtype=dtype
    ).to(device)
    model.eval()
    backbone = model.encoder.backbone
    hidden = backbone.output_norm.weight.shape[0]
    window = int(backbone.config.context_length)

    generator = torch.Generator().manual_seed(arguments.seed + 1)
    embed_detail = torch.randn(12, hidden, generator=generator) / math.sqrt(12)
    embed_approx = torch.randn(4, hidden, generator=generator) / math.sqrt(4)
    unembed_detail = torch.randn(hidden, 12, generator=generator) / math.sqrt(
        hidden
    )
    report = {"poses": [], "hidden": hidden, "window": window,
              "dtype": dtype_name}

    # The input and output of this arm are VIDEOS: the full 192-frame
    # schedule streams through the random backbone and out through the
    # same ffmpeg sinks as every other case (input / autoembed /
    # autoencode); the per-pose spectra and cosines are measured from
    # the same stream at the measurement poses.  Reducing this time
    # series to still frames was the reviewed type error.
    sink = open_encoder(out / "autoencode.mp4", arguments.size, 24)
    sink_ztc = open_encoder(out / "autoencode_ztc.mp4", arguments.size, 24)

    for frame_index in range(arguments.frames):
        frame, theta, shear = render_board(
            frame_index, arguments.frames, arguments.size
        )
        approximation, details = analyze(frame, arguments.levels)
        row_groups, widths = pack_document(approximation, details)
        embedded = []
        for group, width in zip(row_groups, widths):
            matrix = embed_approx if width == 4 else embed_detail
            embedded.append(group.float() @ matrix)
        states = torch.cat(embedded, dim=0).to(device=device, dtype=dtype)
        rows = states.shape[0]
        positions = torch.arange(rows, dtype=torch.int64, device=device)
        document_ids = torch.zeros(rows, dtype=torch.int64, device=device)
        document_offsets = torch.tensor(
            [0, rows], dtype=torch.int64, device=device
        )
        block_mask = build_sparse_packed_local_causal_block_mask(
            document_offsets=document_offsets,
            document_ids=document_ids,
            positions=positions,
            local_window=window,
        )
        workspace = backbone.allocate_execution_workspace(
            row_capacity=rows, device=device
        )
        terminal = torch.tensor(rows, dtype=torch.int32, device=device)
        with torch.no_grad():
            hidden_states = backbone(
                states, positions, block_mask, terminal, workspace
            )
        outputs = hidden_states.float().cpu()

        # Every frame: unembed, synthesize, stream both sinks.
        detail_rows = outputs[row_groups[0].shape[0]:]
        detail_out_flat = detail_rows @ unembed_detail
        detail_out = unpack_details(detail_out_flat, details)
        image = synthesize(approximation.float(), detail_out)
        write_frame(sink, image)
        rms = document_rms(approximation.float(), detail_out)
        maxima = descendant_maxima(detail_out)
        masks = keep_masks(maxima, rms, _RENDER_EPSILON)
        write_frame(
            sink_ztc,
            synthesize(approximation.float(), truncate(detail_out, masks)),
        )
        if frame_index not in _POSES:
            continue

        # (b) cross-position cosine on identical input bricks, finest level.
        finest_start = rows - row_groups[-1].shape[0]
        finest_rows = row_groups[-1]
        finest_out = outputs[finest_start:]
        keys = {}
        for index in range(finest_rows.shape[0]):
            key = tuple(
                (finest_rows[index] * 1e6).round().to(torch.int64).tolist()
            )
            keys.setdefault(key, []).append(index)
        same_cos = []
        rng = torch.Generator().manual_seed(7)
        for indices in keys.values():
            if len(indices) >= 2:
                pick = torch.randperm(
                    len(indices), generator=rng
                )[:8].tolist()
                for a in range(len(pick) - 1):
                    va = finest_out[indices[pick[a]]]
                    vb = finest_out[indices[pick[a + 1]]]
                    same_cos.append(
                        float(
                            torch.dot(va, vb)
                            / (va.norm() * vb.norm() + 1e-12)
                        )
                    )
        random_cos = []
        for _ in range(512):
            a = int(torch.randint(finest_rows.shape[0], (1,), generator=rng))
            b = int(torch.randint(finest_rows.shape[0], (1,), generator=rng))
            va, vb = finest_out[a], finest_out[b]
            random_cos.append(
                float(torch.dot(va, vb) / (va.norm() * vb.norm() + 1e-12))
            )

        # (a) output image spectrum: the SAME image already streamed to
        # the video sink -- one data flow, measured where it flows.
        spectrum = torch.fft.fftshift(
            torch.fft.fft2(image - image.mean())
        ).abs()
        center = arguments.size // 2
        lattice = {}
        for level in range(arguments.levels):
            frequency = arguments.size >> (level + 2)
            if frequency < 2:
                continue
            axis_power = float(
                max(
                    spectrum[center, center + frequency],
                    spectrum[center + frequency, center],
                )
            )
            ys, xs = torch.meshgrid(
                torch.arange(arguments.size) - center,
                torch.arange(arguments.size) - center,
                indexing="ij",
            )
            radius = (ys**2 + xs**2).float().sqrt()
            annulus = spectrum[
                (radius >= frequency - 1.5) & (radius <= frequency + 1.5)
            ]
            lattice[f"period_{1 << (level + 2)}px"] = {
                "axis_peak": axis_power,
                "annulus_median": float(annulus.median()),
                "peak_to_median": axis_power / float(annulus.median()),
            }
        torch.save(image, out / f"output_image_pose{frame_index}.pt")
        report["poses"].append(
            {
                "frame": frame_index,
                "theta_degrees": theta * 180.0 / math.pi,
                "shear": shear,
                "rows": rows,
                "identical_patch_cosine": {
                    "mean": sum(same_cos) / len(same_cos),
                    "count": len(same_cos),
                },
                "random_pair_cosine": {
                    "mean": sum(random_cos) / len(random_cos),
                },
                "lattice_spectrum": lattice,
            }
        )
        print(json.dumps(report["poses"][-1], indent=2))

    for encoder in (sink, sink_ztc):
        encoder.stdin.close()
        encoder.wait()
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(f"report: {out}")


if __name__ == "__main__":
    main()
