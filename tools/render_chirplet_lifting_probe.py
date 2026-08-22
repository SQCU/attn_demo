"""2-D chirplet gauged lifting probe: score the registered predictions.

Runs the construction of ``src.data.gauged_lifting_2d`` on the spinner
schedule and scores reports/chirplet_lifting_20260821.md P-C1..P-C5:
identity exactness, gauge-independent invertibility, oscillatory-band
collapse with honest negatives, matched-budget truncation rendered as
video, and chirp-gauged documents through the real-AE module chain.
"""

from argparse import ArgumentParser
import json
import math
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import src.data.ffmpeg_guard  # noqa: F401  (kills stray ffmpeg spawns)

from src.data.gauged_lifting_2d import (
    checkerboard_program,
    grating_program,
    GaugeProgram2D,
    analyze_gauged,
    apply_passes,
    gauge_passes,
    identity_program,
    invert_passes,
    spinner_program,
    synthesize_gauged,
)
from tools.render_spinner_ztc_probe import (
    _EPSILONS,
    _RENDER_EPSILON,
    analyze,
    descendant_maxima,
    document_rms,
    histogram_w1,
    keep_masks,
    open_encoder,
    render_board,
    synthesize,
    truncate,
    write_frame,
)

_ACTIVE_LEVELS = (4, 5)  # period-4 and period-2 bands of the 64 px board.


def band_energy(details, levels: tuple[int, ...]) -> float:
    total = 0.0
    for level in levels:
        lh, hl, hh = details[level]
        total += float(
            (lh * lh).sum() + (hl * hl).sum() + (hh * hh).sum()
        )
    return total


def budget_masks(maxima, budget: int):
    """Top-``budget`` cells by descendant-pooled maxima (ancestor-closed)."""

    flat = torch.cat([level.reshape(-1) for level in maxima])
    if budget >= flat.numel():
        threshold = -math.inf
    else:
        threshold = float(torch.topk(flat, budget).values[-1].item())
    return [level >= threshold for level in maxima]


def retained(masks) -> int:
    return int(sum(int(mask.sum().item()) for mask in masks))


def pixel_mse(reference: torch.Tensor, candidate: torch.Tensor) -> float:
    return float(((reference - candidate) ** 2).mean().item())


def run_measurements(arguments) -> None:
    out = arguments.output_directory
    out.mkdir(parents=True, exist_ok=True)
    size = arguments.size
    levels = arguments.levels
    frames = arguments.frames

    sinks = {
        name: open_encoder(out / f"{name}.mp4", size, 24)
        for name in (
            "gt",
            "ztc_identity",
            "ztc_gauged",
            "ztc_wronggauge",
        )
    }

    c1_max = 0.0
    c1_synth_max = 0.0
    c2_max = {"oracle": 0.0, "wrong": 0.0, "tone": 0.0}
    c3_energy = {"identity": [], "oracle": [], "wrong": [], "tone": []}
    per_frame = []

    for index in range(frames):
        frame, theta, shear = render_board(index, frames, size)
        passes = gauge_passes(theta, shear, size)
        canonical = apply_passes(frame, passes)

        # P-C1: identity program == base Haar, exactly.
        base_approx, base_details = analyze(canonical, levels)
        ident = identity_program(levels, theta, shear)
        id_approx, id_details = analyze_gauged(canonical, levels, ident)
        c1 = float((id_approx - base_approx).abs().max().item())
        for (a, b, c), (d, e, f) in zip(id_details, base_details):
            c1 = max(
                c1,
                float((a - d).abs().max().item()),
                float((b - e).abs().max().item()),
                float((c - f).abs().max().item()),
            )
        c1_max = max(c1_max, c1)
        c1_synth_max = max(
            c1_synth_max,
            float(
                (
                    synthesize_gauged(id_approx, id_details, ident)
                    - synthesize(base_approx, base_details)
                )
                .abs()
                .max()
                .item()
            ),
        )

        programs = {
            "oracle": spinner_program(size, levels, theta, shear),
            "wrong": spinner_program(
                size, levels, theta, shear, rate_factor=0.7
            ),
            "tone": spinner_program(
                size, levels, theta, shear, family="tone"
            ),
        }
        documents = {}
        for name, program in programs.items():
            approximation, details = analyze_gauged(
                canonical, levels, program
            )
            documents[name] = (approximation, details, program)
            # P-C2: exact round trip under every gauge.
            c2_max[name] = max(
                c2_max[name],
                float(
                    (
                        synthesize_gauged(approximation, details, program)
                        - canonical
                    )
                    .abs()
                    .max()
                    .item()
                ),
            )
            c3_energy[name].append(
                band_energy(details, _ACTIVE_LEVELS)
            )
        c3_energy["identity"].append(
            band_energy(base_details, _ACTIVE_LEVELS)
        )

        # P-C4: matched-budget truncation, rendered.
        oracle_approx, oracle_details, oracle_program = documents["oracle"]
        oracle_rms = document_rms(oracle_approx, oracle_details)
        oracle_maxima = descendant_maxima(oracle_details)
        oracle_masks = keep_masks(
            oracle_maxima, oracle_rms, _RENDER_EPSILON
        )
        budget = retained(oracle_masks)

        identity_maxima = descendant_maxima(base_details)
        identity_masks = budget_masks(identity_maxima, budget)
        wrong_approx, wrong_details, wrong_program = documents["wrong"]
        wrong_maxima = descendant_maxima(wrong_details)
        wrong_masks = budget_masks(wrong_maxima, budget)

        decoded = {}
        decoded["ztc_identity"] = invert_passes(
            synthesize(
                base_approx, truncate(base_details, identity_masks)
            ),
            passes,
        )
        decoded["ztc_gauged"] = invert_passes(
            synthesize_gauged(
                oracle_approx,
                truncate(oracle_details, oracle_masks),
                oracle_program,
            ),
            passes,
        )
        decoded["ztc_wronggauge"] = invert_passes(
            synthesize_gauged(
                wrong_approx,
                truncate(wrong_details, wrong_masks),
                wrong_program,
            ),
            passes,
        )

        write_frame(sinks["gt"], frame)
        for name in ("ztc_identity", "ztc_gauged", "ztc_wronggauge"):
            write_frame(sinks[name], decoded[name])

        per_frame.append(
            {
                "theta": theta,
                "shear": shear,
                "budget": budget,
                "identity_retained": retained(identity_masks),
                "wrong_retained": retained(wrong_masks),
                "identity_mse": pixel_mse(frame, decoded["ztc_identity"]),
                "gauged_mse": pixel_mse(frame, decoded["ztc_gauged"]),
                "wrong_mse": pixel_mse(frame, decoded["ztc_wronggauge"]),
                "identity_w1": histogram_w1(
                    frame[..., None], decoded["ztc_identity"][..., None]
                ),
                "gauged_w1": histogram_w1(
                    frame[..., None], decoded["ztc_gauged"][..., None]
                ),
                "wrong_w1": histogram_w1(
                    frame[..., None], decoded["ztc_wronggauge"][..., None]
                ),
            }
        )

    for sink in sinks.values():
        sink.close()

    def series(key):
        return [record[key] for record in per_frame]

    def mean(values):
        return sum(values) / max(1, len(values))

    def std(values):
        center = mean(values)
        return math.sqrt(
            mean([(value - center) ** 2 for value in values])
        )

    identity_band = mean(c3_energy["identity"])
    oracle_band = mean(c3_energy["oracle"])
    wrong_band = mean(c3_energy["wrong"])
    tone_band = mean(c3_energy["tone"])
    gauged_wins = sum(
        1
        for record in per_frame
        if record["gauged_mse"] < record["identity_mse"]
    )
    report = {
        "frames": frames,
        "active_levels": list(_ACTIVE_LEVELS),
        "p_c1_analysis_max_abs": c1_max,
        "p_c1_synthesis_max_abs": c1_synth_max,
        "p_c2_round_trip_max_abs": c2_max,
        "p_c3_band_energy_mean": {
            "identity": identity_band,
            "oracle": oracle_band,
            "wrong": wrong_band,
            "tone_no_dc_root": tone_band,
        },
        "p_c3_ratios": {
            "identity_over_oracle": identity_band / max(oracle_band, 1e-30),
            "wrong_over_oracle": wrong_band / max(oracle_band, 1e-30),
            "tone_over_identity": tone_band / max(identity_band, 1e-30),
        },
        "p_c4": {
            "budget_mean": mean(series("budget")),
            "budget_std": std(series("budget")),
            "identity_mse_mean": mean(series("identity_mse")),
            "identity_mse_std": std(series("identity_mse")),
            "gauged_mse_mean": mean(series("gauged_mse")),
            "gauged_mse_std": std(series("gauged_mse")),
            "wrong_mse_mean": mean(series("wrong_mse")),
            "wrong_mse_std": std(series("wrong_mse")),
            "identity_w1_mean": mean(series("identity_w1")),
            "gauged_w1_mean": mean(series("gauged_w1")),
            "wrong_w1_mean": mean(series("wrong_w1")),
            "gauged_beats_identity_fraction": gauged_wins / frames,
            "mse_ratio_identity_over_gauged": mean(
                series("identity_mse")
            )
            / max(mean(series("gauged_mse")), 1e-30),
        },
        "per_frame": per_frame,
    }
    (out / "receipt.json").write_text(json.dumps(report, indent=2))
    summary = {k: v for k, v in report.items() if k != "per_frame"}
    print(json.dumps(summary, indent=2))


def run_realae(arguments) -> None:
    """Chirp-gauged documents through the identical real-AE module chain.

    Module inventory (identical to the still-image arm, by construction
    of the call sequence): ContinuousSITEncoder.project_scale_values ->
    encoder.backbone (PackedCausalTransformer) ->
    encoder.latent_projection -> decoder.latent_embedding ->
    decoder.metadata_embedding (empty literal prefix) ->
    decoder.forward_packed_content -> decoder patch-output bank.  Zero
    mechanism changes: only the coefficient values differ (chirp-gauged
    basis), and the gauge program rides as header-operand metadata in
    the receipt.
    """

    from codec.sit_configuration_io import load_configuration
    from codec.sit_continuous_experiment import build_codec
    from src.dnn.modules.sparse_packed_attention import (
        build_sparse_packed_local_causal_block_mask,
    )
    from tools.spinner_random_transformer_arm import (
        brickify16,
        unbrickify16,
    )
    from tools.render_spinner_ztc_probe import open_encoder_rgb
    from de_fault_transformer.packed_literal_prefix import (
        PackedLiteralPrefixInput,
    )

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

    sink = open_encoder_rgb(
        out / "autoencode_realae_chirpgauged.mp4", arguments.size, 24
    )
    gauge_metadata = []

    with torch.no_grad():
        for index in range(arguments.frames):
            gray, theta, shear = render_board(
                index, arguments.frames, arguments.size
            )
            passes = gauge_passes(theta, shear, arguments.size)
            canonical = apply_passes(gray, passes)
            program = spinner_program(
                arguments.size, arguments.levels, theta, shear
            )
            gauge_metadata.append([theta, shear])
            approximation, details = analyze_gauged(
                canonical, arguments.levels, program
            )
            docs = [(approximation, details)] * 3
            level_grids = [lh.shape[0] for lh, _, _ in details]

            approx_row = torch.cat(
                [brickify16(docs[c][0]) for c in range(3)], dim=-1
            )
            detail_rows = []
            level_counts = []
            for level in range(len(level_grids) - 1, -1, -1):
                parts = []
                for subband in range(3):
                    for c in range(3):
                        plane = docs[c][1][level][subband]
                        parts.append(brickify16(plane))
                rows_level = torch.cat(parts, dim=-1)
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
            positions = torch.arange(
                rows, dtype=torch.int64, device=device
            )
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

            # ALL THREE decoded channels are read back and rendered.
            # Discarding channels at readback and replicating one into
            # cosmetic RGB is the banned lying-video move: the random
            # init unembedding produces genuinely distinct channels.
            per_channel_approx = [
                unbrickify16(
                    approx_out[:, c * 16 : (c + 1) * 16],
                    docs[0][0].shape[0],
                )
                for c in range(3)
            ]
            per_channel_details = [[] for _ in range(3)]
            offset = 0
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
                    per_channel_details[c].append((level, tuple(triple)))
            for c in range(3):
                per_channel_details[c] = [
                    triple
                    for _, triple in sorted(
                        per_channel_details[c], key=lambda item: item[0]
                    )
                ]

            channels = []
            for c in range(3):
                channel_image = invert_passes(
                    synthesize_gauged(
                        per_channel_approx[c],
                        per_channel_details[c],
                        program,
                    ),
                    passes,
                )
                channels.append(channel_image.clamp(0.0, 1.0))
            rgb = torch.stack(channels, dim=-1)
            sink.write_frame(rgb)

    sink.close()
    (out / "realae_receipt.json").write_text(
        json.dumps(
            {
                "module_inventory": [
                    "ContinuousSITEncoder.project_scale_values",
                    "encoder.backbone (PackedCausalTransformer)",
                    "encoder.latent_projection",
                    "decoder.latent_embedding",
                    "decoder.metadata_embedding (empty literal prefix)",
                    "decoder.forward_packed_content",
                    "decoder patch-output bank via scale_values",
                ],
                "gauge_program_pose_scalars": gauge_metadata,
                "frames": arguments.frames,
            },
            indent=2,
        )
    )
    print("realae chirp-gauged video and receipt written")


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--levels", type=int, default=6)
    parser.add_argument("--frames", type=int, default=192)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--stage",
        choices=("measure", "realae", "spacetime", "grating", "checker"),
        default="measure"
    )
    parser.add_argument(
        "--configuration",
        type=Path,
        default=ROOT / "configs" / "sit_sparse_multilod_rvq_overfit_2min.json",
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=ROOT / "figures" / "chirplet_lifting",
    )
    arguments = parser.parse_args()
    if arguments.stage == "measure":
        run_measurements(arguments)
    elif arguments.stage == "spacetime":
        run_spacetime(arguments)
    elif arguments.stage == "grating":
        run_grating(arguments)
    elif arguments.stage == "checker":
        run_checker(arguments)
    else:
        run_realae(arguments)




# ---------------------------------------------------------------------------
# Spacetime transport codec (reports/spacetime_transport_20260821.md).
# ---------------------------------------------------------------------------


def _natural_masks(details, threshold: float):
    maxima = descendant_maxima(details)
    return [level > threshold for level in maxima]


def _capped_masks(details, threshold: float, budget: int):
    maxima = descendant_maxima(details)
    natural = [level > threshold for level in maxima]
    count = retained(natural)
    if count <= budget:
        return natural
    flat = torch.cat(
        [
            torch.where(mask, level, torch.zeros_like(level)).reshape(-1)
            for level, mask in zip(maxima, natural)
        ]
    )
    cap_threshold = float(torch.topk(flat, budget).values[-1].item())
    return [
        mask & (level >= cap_threshold)
        for level, mask in zip(maxima, natural)
    ]


def run_spacetime(arguments) -> None:
    out = arguments.output_directory
    out.mkdir(parents=True, exist_ok=True)
    size = arguments.size
    levels = arguments.levels
    frames = arguments.frames
    epsilon = _RENDER_EPSILON

    # Prepass: arm (a) natural retained series -> budget B = its minimum
    # (the registered knee), plus the absolute per-frame thresholds.
    thresholds = []
    natural_series = []
    for index in range(frames):
        frame, theta, shear = render_board(index, frames, size)
        approximation, details = analyze(frame, levels)
        threshold = document_rms(approximation, details) * epsilon
        thresholds.append(threshold)
        natural_series.append(
            retained(_natural_masks(details, threshold))
        )
    budget = min(natural_series)

    sinks = {
        name: open_encoder(out / f"{name}.mp4", size, 24)
        for name in (
            "gt",
            "dense_identity",
            "dense_gauged",
            "spacetime",
            "spacetime_wrong",
        )
    }

    recon_canonical = torch.zeros(size, size, dtype=torch.float64)
    recon_canonical_wrong = torch.zeros(size, size, dtype=torch.float64)
    per_frame = []
    totals = {
        "dense_identity": 0,
        "dense_gauged": 0,
        "spacetime": 0,
        "spacetime_wrong": 0,
        "dense_identity_full": 0,
    }
    mse_series = {
        key: []
        for key in (
            "dense_identity",
            "dense_identity_full",
            "dense_gauged",
            "spacetime",
            "spacetime_wrong",
        )
    }
    w1_series = {key: [] for key in mse_series}

    for index in range(frames):
        frame, theta, shear = render_board(index, frames, size)
        threshold = thresholds[index]
        write_frame(sinks["gt"], frame)
        record = {"theta": theta, "shear": shear, "budget": budget}

        # (a) dense identity, capped; plus uncapped reference.
        approximation, details = analyze(frame, levels)
        for label, masks in (
            (
                "dense_identity",
                _capped_masks(details, threshold, budget),
            ),
            ("dense_identity_full", _natural_masks(details, threshold)),
        ):
            decoded = synthesize(
                approximation, truncate(details, masks)
            )
            count = retained(masks)
            totals[label] += count
            mse_series[label].append(pixel_mse(frame, decoded))
            w1_series[label].append(
                histogram_w1(frame[..., None], decoded[..., None])
            )
            record[f"{label}_retained"] = count
            if label == "dense_identity":
                write_frame(sinks[label], decoded)

        # (b) dense pose-gauged, capped.
        passes = gauge_passes(theta, shear, size)
        canonical = apply_passes(frame, passes)
        approximation, details = analyze(canonical, levels)
        masks = _capped_masks(details, threshold, budget)
        decoded = invert_passes(
            synthesize(approximation, truncate(details, masks)), passes
        )
        totals["dense_gauged"] += retained(masks)
        mse_series["dense_gauged"].append(pixel_mse(frame, decoded))
        w1_series["dense_gauged"].append(
            histogram_w1(frame[..., None], decoded[..., None])
        )
        record["dense_gauged_retained"] = retained(masks)
        write_frame(sinks["dense_gauged"], decoded)

        # (c) combined gauge + temporal innovation, closed loop.
        # (d) wrong gauge + temporal innovation, self-consistent.
        for label, factor, state in (
            ("spacetime", 1.0, "recon_canonical"),
            ("spacetime_wrong", 0.7, "recon_canonical_wrong"),
        ):
            arm_passes = gauge_passes(
                theta * factor, shear * factor, size
            )
            arm_canonical = apply_passes(frame, arm_passes)
            previous = (
                recon_canonical
                if state == "recon_canonical"
                else recon_canonical_wrong
            )
            innovation = arm_canonical - previous
            approximation, details = analyze(innovation, levels)
            masks = _capped_masks(details, threshold, budget)
            coded = synthesize(approximation, truncate(details, masks))
            reconstructed = previous + coded
            if state == "recon_canonical":
                recon_canonical = reconstructed
            else:
                recon_canonical_wrong = reconstructed
            decoded = invert_passes(reconstructed, arm_passes)
            totals[label] += retained(masks)
            mse_series[label].append(pixel_mse(frame, decoded))
            w1_series[label].append(
                histogram_w1(frame[..., None], decoded[..., None])
            )
            record[f"{label}_retained"] = retained(masks)
            write_frame(sinks[label], decoded)
        per_frame.append(record)

    for sink in sinks.values():
        sink.close()

    def mean(values):
        return sum(values) / max(1, len(values))

    report = {
        "budget": budget,
        "natural_series_min": min(natural_series),
        "natural_series_max": max(natural_series),
        "gauge_program_scalars": 2 * frames,
        "totals_retained": totals,
        "p_t1_ratio_a_over_c": totals["dense_identity"]
        / max(totals["spacetime"], 1),
        "p_t1_ratio_b_over_c": totals["dense_gauged"]
        / max(totals["spacetime"], 1),
        "mse_mean": {key: mean(value) for key, value in mse_series.items()},
        "w1_mean": {key: mean(value) for key, value in w1_series.items()},
        "p_t3_c_over_a_full_mse": mean(mse_series["spacetime"])
        / max(mean(mse_series["dense_identity_full"]), 1e-30),
        "per_frame": per_frame,
    }
    (out / "spacetime_receipt.json").write_text(
        json.dumps(report, indent=2)
    )
    print(
        json.dumps(
            {k: v for k, v in report.items() if k != "per_frame"}, indent=2
        )
    )


# ---------------------------------------------------------------------------
# V2: sinusoidal gratings (content the predictor family is FOR).
# ---------------------------------------------------------------------------

_WAVELENGTH_A = 21.2  # px; 5.3 cells of 4 px, incommensurate with 512.
_WAVELENGTH_B = 34.9  # px; second superposed component.
_V2_BAND = (1, 2, 3)  # grids 256/128/64 at size 512.


def render_grating(
    frame_index: int,
    frame_count: int,
    size: int,
    components: tuple[tuple[float, float], ...],
) -> tuple[torch.Tensor, float, float]:
    """Rotated/sheared sinusoidal grating(s) along the board x axis."""

    progress = frame_index / frame_count
    theta = 2.0 * math.pi * progress
    shear = 0.6 * math.sin(2.0 * math.pi * 3.0 * progress)
    supersize = size * 2
    coordinates = torch.linspace(
        -1.0, 1.0, supersize, dtype=torch.float64
    )
    grid_y, grid_x = torch.meshgrid(
        coordinates, coordinates, indexing="ij"
    )
    cos_t = math.cos(-theta)
    sin_t = math.sin(-theta)
    rotated_x = cos_t * grid_x - sin_t * grid_y
    rotated_y = sin_t * grid_x + cos_t * grid_y
    board_x = rotated_x - shear * rotated_y
    value = torch.full_like(board_x, 0.5)
    for wavelength_px, amplitude in components:
        wavelength_units = wavelength_px * 2.0 / size
        value = value + amplitude * torch.sin(
            2.0 * math.pi * board_x / wavelength_units
        )
    pooled = value.view(size, 2, size, 2).mean(dim=(1, 3))
    return pooled, theta, shear


def interior_band_energy(details, levels: tuple[int, ...]) -> float:
    total = 0.0
    for level in levels:
        for plane in details[level]:
            total += float((plane[2:, 2:] ** 2).sum())
    return total


def _knee_budget(frame: torch.Tensor, levels: int) -> int:
    """Registered knee: smallest dyadic budget with identity pixel MSE
    <= 2e-3 on frame 0; the operating budget is half of it."""

    approximation, details = analyze(frame, levels)
    maxima = descendant_maxima(details)
    total = sum(level.numel() for level in maxima)
    budget = 1
    knee = total
    while budget <= total:
        masks = budget_masks(maxima, budget)
        decoded = synthesize(approximation, truncate(details, masks))
        if pixel_mse(frame, decoded) <= 2e-3:
            knee = budget
            break
        budget *= 2
    return max(1, knee // 2)


def run_grating(arguments) -> None:
    out = arguments.output_directory
    out.mkdir(parents=True, exist_ok=True)
    size = arguments.size
    levels = arguments.levels
    frames = arguments.frames

    contents = {
        "a": ((_WAVELENGTH_A, 0.4),),
        "b": ((_WAVELENGTH_A, 0.25), (_WAVELENGTH_B, 0.25)),
    }
    arms = {
        "a": ("ztc_identity_a", "ztc_gauged_a", "ztc_wronggauge_a"),
        "b": ("ztc_cascade1_b", "ztc_cascade2_b"),
    }
    report = {}

    for content, components in contents.items():
        frame0, _, _ = render_grating(0, frames, size, components)
        budget = _knee_budget(frame0, levels)
        sinks = {
            f"gt_{content}": open_encoder(
                out / f"gt_{content}.mp4", size, 24
            )
        }
        for name in arms[content]:
            sinks[name] = open_encoder(out / f"{name}.mp4", size, 24)

        band = {
            key: []
            for key in (
                "identity",
                "oracle",
                "oracle_full",
                "wrong",
                "cascade1",
                "cascade2",
            )
        }
        mse = {name: [] for name in arms[content]}
        w1 = {name: [] for name in arms[content]}

        for index in range(frames):
            frame, theta, shear = render_grating(
                index, frames, size, components
            )
            passes = gauge_passes(theta, shear, size)
            canonical = apply_passes(frame, passes)
            write_frame(sinks[f"gt_{content}"], frame)

            base_approx, base_details = analyze(canonical, levels)
            band["identity"].append(
                interior_band_energy(base_details, _V2_BAND)
            )

            programs = {}
            if content == "a":
                programs["oracle"] = grating_program(
                    size, levels, theta, shear, _WAVELENGTH_A
                )
                programs["wrong"] = grating_program(
                    size,
                    levels,
                    theta,
                    shear,
                    _WAVELENGTH_A,
                    rate_factor=0.7,
                )
            else:
                programs["cascade1"] = grating_program(
                    size, levels, theta, shear, _WAVELENGTH_A
                )
                programs["cascade2"] = grating_program(
                    size,
                    levels,
                    theta,
                    shear,
                    _WAVELENGTH_A,
                    wavelength2_px=_WAVELENGTH_B,
                )

            documents = {}
            for name, program in programs.items():
                approximation, details = analyze_gauged(
                    canonical, levels, program
                )
                documents[name] = (approximation, details, program)
                band[name].append(
                    interior_band_energy(details, _V2_BAND)
                )
                if name == "oracle":
                    band["oracle_full"].append(
                        band_energy(details, _V2_BAND)
                    )

            def emit(sink_name, approximation, details, program):
                maxima = descendant_maxima(details)
                masks = budget_masks(maxima, budget)
                if program is None:
                    decoded = synthesize(
                        approximation, truncate(details, masks)
                    )
                else:
                    decoded = synthesize_gauged(
                        approximation,
                        truncate(details, masks),
                        program,
                    )
                decoded = invert_passes(decoded, passes)
                write_frame(sinks[sink_name], decoded)
                mse[sink_name].append(pixel_mse(frame, decoded))
                w1[sink_name].append(
                    histogram_w1(
                        frame[..., None], decoded[..., None]
                    )
                )

            if content == "a":
                emit("ztc_identity_a", base_approx, base_details, None)
                emit("ztc_gauged_a", *documents["oracle"])
                emit("ztc_wronggauge_a", *documents["wrong"])
            else:
                emit("ztc_cascade1_b", *documents["cascade1"])
                emit("ztc_cascade2_b", *documents["cascade2"])

        for sink in sinks.values():
            sink.stdin.close()
            sink.wait()

        def mean(values):
            return sum(values) / max(1, len(values))

        entry = {
            "budget": budget,
            "band_interior_mean": {
                key: mean(value)
                for key, value in band.items()
                if value
            },
            "mse_mean": {key: mean(value) for key, value in mse.items()},
            "w1_mean": {key: mean(value) for key, value in w1.items()},
        }
        if content == "a":
            identity = entry["band_interior_mean"]["identity"]
            oracle = entry["band_interior_mean"]["oracle"]
            wrong = entry["band_interior_mean"]["wrong"]
            full = entry["band_interior_mean"]["oracle_full"]
            entry["p_c3a_identity_over_oracle_interior"] = identity / max(
                oracle, 1e-30
            )
            entry["p_c3b_wrong_over_oracle_interior"] = wrong / max(
                oracle, 1e-30
            )
            entry["p_c3b_wrong_over_identity_interior"] = wrong / max(
                identity, 1e-30
            )
            entry["boundary_tax_fraction"] = (full - oracle) / max(
                full, 1e-30
            )
            entry["p_c4_mse_identity_over_gauged"] = entry["mse_mean"][
                "ztc_identity_a"
            ] / max(entry["mse_mean"]["ztc_gauged_a"], 1e-30)
            entry["p_c4_beats_fraction"] = mean(
                [
                    1.0 if g < i else 0.0
                    for g, i in zip(
                        mse["ztc_gauged_a"], mse["ztc_identity_a"]
                    )
                ]
            )
        else:
            entry["p_c6_band_cascade1_over_cascade2"] = entry[
                "band_interior_mean"
            ]["cascade1"] / max(
                entry["band_interior_mean"]["cascade2"], 1e-30
            )
            entry["p_c6_mse_cascade1_over_cascade2"] = entry["mse_mean"][
                "ztc_cascade1_b"
            ] / max(entry["mse_mean"]["ztc_cascade2_b"], 1e-30)
        report[content] = entry

    (out / "grating_receipt.json").write_text(
        json.dumps(report, indent=2)
    )
    print(json.dumps(report, indent=2))


# ---------------------------------------------------------------------------
# V3: the original checkerboard at an incommensurate fundamental, with
# harmonic roots (reports/chirplet_lifting_v3_20260821.md).
# ---------------------------------------------------------------------------

_V3_PERIOD = 21.2  # px; 5.3 cells of 4 px, incommensurate with 512.


def render_checker(
    frame_index: int,
    frame_count: int,
    size: int,
    period_px: float,
) -> tuple[torch.Tensor, float, float]:
    """Rotated/sheared 2-D parity checkerboard, incommensurate period."""

    progress = frame_index / frame_count
    theta = 2.0 * math.pi * progress
    shear = 0.6 * math.sin(2.0 * math.pi * 3.0 * progress)
    supersize = size * 2
    coordinates = torch.linspace(
        -1.0, 1.0, supersize, dtype=torch.float64
    )
    grid_y, grid_x = torch.meshgrid(
        coordinates, coordinates, indexing="ij"
    )
    cos_t = math.cos(-theta)
    sin_t = math.sin(-theta)
    rotated_x = cos_t * grid_x - sin_t * grid_y
    rotated_y = sin_t * grid_x + cos_t * grid_y
    board_x = rotated_x - shear * rotated_y
    board_y = rotated_y
    half_units = period_px / size  # half period in [-1, 1] units.
    parity = (
        torch.floor(board_x / half_units) + torch.floor(board_y / half_units)
    ).remainder(2.0)
    pooled = parity.view(size, 2, size, 2).mean(dim=(1, 3))
    return pooled, theta, shear


def interior_band_energy_margin(
    details, levels: tuple[int, ...], margin: int
) -> float:
    total = 0.0
    for level in levels:
        for plane in details[level]:
            total += float((plane[margin:, margin:] ** 2).sum())
    return total


def run_checker(arguments) -> None:
    out = arguments.output_directory
    out.mkdir(parents=True, exist_ok=True)
    size = arguments.size
    levels = arguments.levels
    frames = arguments.frames
    margin = 3  # seven-tap settle: interior index >= 3 (registered).

    frame0, _, _ = render_checker(0, frames, size, _V3_PERIOD)
    budget = _knee_budget(frame0, levels)

    sinks = {
        name: open_encoder(out / f"{name}.mp4", size, 24)
        for name in (
            "gt_c",
            "ztc_identity_c",
            "ztc_single_c",
            "ztc_harmonic_c",
        )
    }
    band = {"identity": [], "single": [], "harmonic": [],
            "harmonic_full": []}
    mse = {name: [] for name in sinks if name != "gt_c"}
    w1 = {name: [] for name in mse}

    for index in range(frames):
        frame, theta, shear = render_checker(
            index, frames, size, _V3_PERIOD
        )
        passes = gauge_passes(theta, shear, size)
        canonical = apply_passes(frame, passes)
        write_frame(sinks["gt_c"], frame)

        base_approx, base_details = analyze(canonical, levels)
        band["identity"].append(
            interior_band_energy_margin(base_details, _V2_BAND, margin)
        )
        programs = {
            "single": checkerboard_program(
                size, levels, theta, shear, _V3_PERIOD, harmonics=(1,)
            ),
            "harmonic": checkerboard_program(
                size, levels, theta, shear, _V3_PERIOD
            ),
        }
        documents = {}
        for name, program in programs.items():
            approximation, details = analyze_gauged(
                canonical, levels, program
            )
            documents[name] = (approximation, details, program)
            band[name].append(
                interior_band_energy_margin(details, _V2_BAND, margin)
            )
            if name == "harmonic":
                band["harmonic_full"].append(
                    band_energy(details, _V2_BAND)
                )

        def emit(sink_name, approximation, details, program):
            maxima = descendant_maxima(details)
            masks = budget_masks(maxima, budget)
            if program is None:
                decoded = synthesize(
                    approximation, truncate(details, masks)
                )
            else:
                decoded = synthesize_gauged(
                    approximation, truncate(details, masks), program
                )
            decoded = invert_passes(decoded, passes)
            write_frame(sinks[sink_name], decoded)
            mse[sink_name].append(pixel_mse(frame, decoded))
            w1[sink_name].append(
                histogram_w1(frame[..., None], decoded[..., None])
            )

        emit("ztc_identity_c", base_approx, base_details, None)
        emit("ztc_single_c", *documents["single"])
        emit("ztc_harmonic_c", *documents["harmonic"])

    for sink in sinks.values():
        sink.close()

    def mean(values):
        return sum(values) / max(1, len(values))

    identity = mean(band["identity"])
    single = mean(band["single"])
    harmonic = mean(band["harmonic"])
    full = mean(band["harmonic_full"])
    report = {
        "budget": budget,
        "band_interior_mean": {
            "identity": identity,
            "single": single,
            "harmonic": harmonic,
            "harmonic_full_band": full,
        },
        "p_v3a_identity_over_harmonic_interior": identity
        / max(harmonic, 1e-30),
        "p_v3a_boundary_tax": (full - harmonic) / max(full, 1e-30),
        "p_v3b_identity_over_single": identity / max(single, 1e-30),
        "p_v3b_single_over_harmonic": single / max(harmonic, 1e-30),
        "mse_mean": {key: mean(value) for key, value in mse.items()},
        "w1_mean": {key: mean(value) for key, value in w1.items()},
        "p_v3c_mse_identity_over_harmonic": mean(
            mse["ztc_identity_c"]
        )
        / max(mean(mse["ztc_harmonic_c"]), 1e-30),
        "p_v3c_beats_fraction": mean(
            [
                1.0 if g < i else 0.0
                for g, i in zip(
                    mse["ztc_harmonic_c"], mse["ztc_identity_c"]
                )
            ]
        ),
    }
    (out / "checker_receipt.json").write_text(
        json.dumps(report, indent=2)
    )
    print(json.dumps(report, indent=2))



if __name__ == "__main__":
    main()
