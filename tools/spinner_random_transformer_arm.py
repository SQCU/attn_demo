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
    synthesize,
    document_rms,
    descendant_maxima,
    keep_masks,
    truncate,
    open_encoder,
    write_frame,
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
    arguments = parser.parse_args()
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
