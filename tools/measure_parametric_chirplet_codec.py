"""Measure natural-image parametric analysis, FSQ, and integrated synthesis.

No sequence model participates. This measures iterative per-document analysis,
not amortized encoder generalization or production SiT autoencoding.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import math
from pathlib import Path
import statistics
import struct
import sys
import time
import tracemalloc

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from codec.repository_paths import repository_revision
from codec.sit_configuration_io import load_configuration
from src.artifact_publication import (
    atomic_path_publication,
    bytes_sha256,
    canonical_json_dumps,
    file_sha256,
    write_bytes_atomic,
    write_json_atomic,
)
from src.literal_json import literal_json_loads
from src.data.header import (
    chirplet_parameter_chart, normalized_chirplet_coordinates,
    fit_parametric_chirplets, evaluate_parametric_chirplets,
    encode_chirplet_description, decode_chirplet_description,
    pack_chirplet_unsigned_codes, unpack_chirplet_unsigned_codes,
)
from src.data.dataset_service import (
    dataset_descriptor_from_mapping, dataset_discovery_config_from_mapping,
    DecodedTensorCache,
)
from src.data.raster_catalog_source import (
    RasterCatalogSourceConfiguration, RasterCatalogQueryDepth,
    open_raster_catalog_source, compile_raster_catalog_schedule,
    materialize_raster_catalog_sampled_fields,
)


def _write_artifact_manifest(runs, figures, revision):
    manifest = [{"path": str(path.relative_to(ROOT)), "sha256": file_sha256(path), "byte_length": path.stat().st_size}
                for directory in (runs, figures) for path in sorted(directory.rglob("*")) if path.is_file()]
    write_json_atomic(runs / "artifact_manifest.json", {"revision": revision, "artifacts": manifest})


def publish_figure(fig, path):
    with atomic_path_publication(path) as temporary:
        fig.savefig(temporary, format=path.suffix.lstrip("."), dpi=140, bbox_inches="tight")
    plt.close(fig)


def synthesis_metrics(target, reconstructed):
    mse = float((target - reconstructed).double().square().mean())
    return {"mse_after_declared_synthesis": mse, "psnr_after_declared_synthesis_db": -10 * math.log10(max(mse, 1e-30))}


def patch_description_and_reconstruction(native, side):
    """Explicit coarse mean-patch comparator, stored and decoded as uint8."""
    h, w, c = native.shape
    means = F.avg_pool2d(native.permute(2, 0, 1)[None], side, side,
                        ceil_mode=True, count_include_pad=False)[0].permute(1, 2, 0)
    codes = (means * 255).round().clamp(0, 255).to(torch.uint8).cpu()
    header = struct.pack("<4sIIHH", b"PCH1", h, w, c, side)
    payload = header + pack_chirplet_unsigned_codes(codes, 8)
    decoded = torch.frombuffer(bytearray(unpack_chirplet_unsigned_codes(payload[len(header):], codes.numel(), 8)),
                               dtype=torch.uint8).to(device=native.device, dtype=torch.float32).reshape(codes.shape) / 255
    reconstructed = decoded.repeat_interleave(side, 0).repeat_interleave(side, 1)[:h, :w]
    return payload, reconstructed, means.shape[0] * means.shape[1]


def fit_configuration_options(analysis):
    return {name: analysis[name] for name in ["steps", "quantized_steps", "quantized_bits",
        "sample_count", "learning_rate", "amplitude_penalty", "initialization_iterations", "initialization_ridge"]}


def measure_codec_costs(configuration, native, low, coordinates, chart, device, revision, runs, figures):
    """Measure serialization and CUDA scaling using one acquired natural frame."""
    costs = configuration["cost_measurement"]
    records = []
    source_codes = ((native.flatten().cpu() * 255).round().to(torch.int64) * 0x01010101) & 0xFFFFFFFF
    for bits in costs["scalar_bits"]:
        mask = (1 << bits) - 1
        for count in costs["scalar_counts"]:
            codes = source_codes[:count] & mask
            packed = pack_chirplet_unsigned_codes(codes, bits)
            unpacked = unpack_chirplet_unsigned_codes(packed, len(codes), bits)
            times = {"pack": [], "unpack": []}
            for _ in range(costs["repeats"]):
                started = time.perf_counter()
                packed = pack_chirplet_unsigned_codes(codes, bits)
                times["pack"].append(time.perf_counter() - started)
                started = time.perf_counter()
                unpacked = unpack_chirplet_unsigned_codes(packed, len(codes), bits)
                times["unpack"].append(time.perf_counter() - started)
            peaks = {}
            for operation in ("pack", "unpack"):
                tracemalloc.start()
                measured = (pack_chirplet_unsigned_codes(codes, bits)
                            if operation == "pack"
                            else unpack_chirplet_unsigned_codes(packed, len(codes), bits))
                peaks[operation] = tracemalloc.get_traced_memory()[1]
                tracemalloc.stop()
                del measured
            unpacked_t = torch.frombuffer(
                bytearray(memoryview(unpacked).cast("B")),
                dtype={8: torch.uint8, 16: torch.uint16}.get(bits, torch.uint32),
            ).to(torch.int64)
            records.append({"phase": "bit_packing", "bits": bits, "scalar_count": len(codes),
                "payload_bytes": len(packed), "payload_sha256": bytes_sha256(packed),
                "roundtrip_integer_difference_count": int((codes != unpacked_t).sum()),
                "pack_median_seconds": float(statistics.median(times["pack"])),
                "unpack_median_seconds": float(statistics.median(times["unpack"])),
                "pack_peak_traced_bytes": peaks["pack"], "unpack_peak_traced_bytes": peaks["unpack"]})
    options = fit_configuration_options(configuration["analysis"])
    options.update(steps=0, quantized_steps=0)
    for atoms in costs["initialization_atom_counts"]:
        times, peaks = [], []
        for repetition in range(costs["repeats"] + 1):
            torch.cuda.reset_peak_memory_stats(device)
            fit = fit_parametric_chirplets(coordinates, low.reshape(-1, chart.channels), chart,
                atoms, seed=configuration["analysis"]["seed"] + atoms, **options)
            if repetition:
                times.append(fit.wall_seconds)
                peaks.append(torch.cuda.max_memory_allocated(device))
            del fit
        records.append({"phase": "initialization", "atoms": atoms,
            "sample_count": options["sample_count"], "median_seconds": float(statistics.median(times)),
            "peak_cuda_allocated_bytes": max(peaks), "repetitions_seconds": times})
        print(canonical_json_dumps(records[-1]), flush=True)
    values = low.reshape(-1, chart.channels)
    for atoms in costs["synthesis_atom_counts"]:
        fixture = ROOT / costs["fixture_directory"] / f"frame_000_atoms_{atoms}_fsq_8.chp"
        decoded = decode_chirplet_description(fixture.read_bytes(), device=device)
        for count in costs["coordinate_counts"]:
            points, target = coordinates[:count], values[:count]
            for backward in (False, True):
                times, peaks = [], []
                for repetition in range(costs["repeats"] + 1):
                    parameters = decoded.parameters.detach().requires_grad_(backward)
                    torch.cuda.synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)
                    started = time.perf_counter()
                    predicted = evaluate_parametric_chirplets(points, parameters, decoded.chart)
                    loss = (predicted - target).square().mean()
                    if backward:
                        loss.backward()
                    torch.cuda.synchronize(device)
                    elapsed = time.perf_counter() - started
                    if repetition:
                        times.append(elapsed)
                        peaks.append(torch.cuda.max_memory_allocated(device))
                    if repetition == costs["repeats"]:
                        natural_frame_mse = float(loss.detach())
                        gradient_l2 = float(parameters.grad.norm()) if backward else None
                    del predicted, loss, parameters
                records.append({"phase": "synthesis_backward" if backward else "synthesis_forward",
                    "atoms": atoms, "coordinate_count": len(points), "median_seconds": float(statistics.median(times)),
                    "peak_cuda_allocated_bytes": max(peaks), "repetitions_seconds": times,
                    "natural_frame_mse": natural_frame_mse, "parameter_gradient_l2": gradient_l2})
    report = {"status": "complete", "revision": revision, "study": "parametric_chirplet_implementation_costs",
        "gpu": torch.cuda.get_device_name(device), "torch_version": torch.__version__,
        "repeats": costs["repeats"], "warmup_repeats": 1,
        "packing_peak_measurement": "tracemalloc_allocations; input and retained prior result excluded",
        "initialization_measurement": "zero-optimizer-step fit including initialization and checkpoint copies",
        "synthesis_measurement": "analytic synthesis plus loss reduction and optional backward; synchronized wall time",
        "measurements": records}
    write_json_atomic(figures / "codec_cost_measurements.json", report)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for bits in costs["scalar_bits"]:
        rows = [r for r in records if r["phase"] == "bit_packing" and r["bits"] == bits]
        for ax, key in zip(axes[:2], ["pack_median_seconds", "unpack_median_seconds"]):
            ax.plot([r["scalar_count"] for r in rows], [r[key] for r in rows], "o-", label=f"{bits} bits")
    rows = [r for r in records if r["phase"] == "initialization"]
    axes[2].plot([r["atoms"] for r in rows], [r["median_seconds"] for r in rows], "o-")
    for ax, label in zip(axes, ["Pack scalar count", "Unpack scalar count", "Initialize atom count"]):
        ax.set(xscale="log", yscale="log", xlabel=label, ylabel="Seconds")
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=7)
    publish_figure(fig, figures / "codec_cost_scaling.png")
    _write_artifact_manifest(runs, figures, revision)
    print(canonical_json_dumps({"status": "complete", "cost_measurements": len(records)}), flush=True)


def make_figures(records, views, fits, first_decoded, first_view, directory):
    fig, axes = plt.subplots(len(views), 4, figsize=(12, 2 * len(views)), squeeze=False)
    for row, item in enumerate(views):
        for ax, key in zip(axes[row], ("source", "chirplet_128", "chirplet_256", "patch_32")):
            ax.imshow(item[key].clamp(0, 1).tolist())
            ax.set_title(f'frame {row:02d}: {key.replace("_", " ")}', fontsize=8)
            ax.axis("off")
    publish_figure(fig, directory / "natural_image_reconstructions.png")
    grouped = defaultdict(list)
    for record in records:
        grouped[(record["codec"], record["budget"])].append(record)
    curves = defaultdict(list)
    for (codec, budget), rows in grouped.items():
        curves[codec].append((statistics.mean(x["description_bytes"] for x in rows),
                              statistics.mean(x["scalar_symbols"] for x in rows),
                              statistics.mean(x["mse_after_declared_synthesis"] for x in rows), budget))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for codec, points in curves.items():
        points.sort()
        for ax, index, label in ((axes[0], 0, "Complete serialized bytes"), (axes[1], 1, "Scalar code symbols")):
            ax.plot([p[index] for p in points], [p[2] for p in points], "o-", label=codec)
            ax.set(xscale="log", yscale="log", xlabel=label,
                   ylabel="Mean native RGB amplitude MSE after declared synthesis")
            ax.grid(alpha=0.25)
    axes[1].legend(fontsize=7)
    publish_figure(fig, directory / "rate_fidelity.png")
    fig, ax = plt.subplots(figsize=(7, 4))
    for atoms, fit in fits.items():
        ax.plot([p["elapsed_seconds"] for p in fit.history], [p["sampled_loss"] for p in fit.history], label=f"{atoms} atoms")
    ax.set(xlabel="Analysis optimizer wall time (seconds)", ylabel="Sampled acquisition loss", yscale="log")
    ax.legend()
    publish_figure(fig, directory / "analysis_learning.png")
    fig, axes = plt.subplots(1, 4, figsize=(13, 3))
    u = torch.linspace(-2, 2, 8193, dtype=torch.float64)
    integrals = []
    for ax, sigma in zip(axes[1:], (0.25, 0.125, 0.0625)):
        rho = (-0.5 * (u / sigma).square()).exp() / (math.sqrt(2 * math.pi) * sigma)
        integral = float(torch.trapezoid(rho, u))
        integrals.append({"sigma": sigma, "integral": integral,
                          "maximum_image_change": float((first_view * (integral - 1)).abs().max())})
        axes[0].plot(u.tolist(), rho.tolist(), label=f"sigma={sigma:g}")
        ax.imshow((first_view * integral).clamp(0, 1).tolist())
        ax.set_title(f"single displayed time; sigma={sigma:g}", fontsize=8)
        ax.axis("off")
    axes[0].set(xlabel="Auxiliary integration time", ylabel="Normalized temporal envelope")
    axes[0].legend(fontsize=7)
    publish_figure(fig, directory / "still_image_time_limit.png")
    write_json_atomic(directory / "still_image_time_limit.json", {"displayed_time": first_decoded.displayed_time, "integrals": integrals})
    centers = first_decoded.parameters[:, :first_decoded.chart.rank].cpu()
    fig, ax = plt.subplots(figsize=(6, 4))
    xs, ys = centers[:, 1].tolist(), centers[:, 0].tolist()
    ax.plot(xs, ys, color="grey", alpha=0.15, linewidth=0.5)
    scatter = ax.scatter(xs, ys, c=list(range(len(xs))), s=8, cmap="viridis")
    fig.colorbar(scatter, ax=ax, label="Stored atom ordinal")
    ax.set(xlabel="Spatial coordinate 1", ylabel="Spatial coordinate 0", title="Learned atom locations in stored order")
    publish_figure(fig, directory / "nonmonotone_atom_order.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("configuration", type=Path)
    parser.add_argument("--dataset-descriptor", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--costs-only", action="store_true")
    args = parser.parse_args()
    configuration = load_configuration(args.configuration).values
    analysis = dict(configuration["analysis"])
    runs, figures = ROOT / configuration["run"]["directory"], ROOT / configuration["presentation"]["output_directory"]
    runs.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    descriptor_mapping = literal_json_loads(args.dataset_descriptor.read_text())
    descriptor = dataset_descriptor_from_mapping(descriptor_mapping)
    source = open_raster_catalog_source(RasterCatalogSourceConfiguration(
        descriptor, dataset_discovery_config_from_mapping(configuration["discovery"]),
        "raster_catalog.json", RasterCatalogQueryDepth(128, 1)), DecodedTensorCache(64 * 1024 * 1024))
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    records, views, first_fits = [], [], {}
    first_decoded = first_view = None
    revision = repository_revision()
    write_json_atomic(runs / "effective_configuration.json", dict(configuration, dataset_descriptor=descriptor_mapping))
    started = time.monotonic()
    for frame in range(configuration["evaluation"]["member_count"]):
        schedule = compile_raster_catalog_schedule(source, torch.tensor([frame], dtype=torch.int64), device)
        field = materialize_raster_catalog_sampled_fields(source, schedule)
        height, width = schedule.native_shapes[0].tolist()
        channels = int(schedule.runtime_scalar_counts[0])
        native = field.values.reshape(height, width, channels)
        low = F.interpolate(native.permute(2, 0, 1)[None], size=(analysis["height"], analysis["width"]), mode="area")[0].permute(1, 2, 0)
        coords = normalized_chirplet_coordinates(low.shape[:2], device=device)
        chart_options = {name: analysis[name] for name in ["minimum_scale", "maximum_scale", "frequency_bound", "chirp_bound", "amplitude_bound"]}
        chart = chirplet_parameter_chart(2, channels, device=device, **chart_options)
        if args.costs_only:
            measure_codec_costs(configuration, native, low, coords, chart, device, revision, runs, figures)
            return
        native_coords = normalized_chirplet_coordinates((height, width), device=device)
        lanes = schedule.rgb_presentation.scalar_lane_positions[0].tolist()
        view = {"source": low[..., lanes].cpu()}
        for side in configuration["evaluation"]["patch_sides"]:
            payload, reconstructed, count = patch_description_and_reconstruction(native, side)
            path = runs / f"frame_{frame:03d}_patch_{side}.pch"
            write_bytes_atomic(path, payload)
            records.append(dict(frame=frame, codec="mean_patch_uint8", budget=side, description_bytes=len(payload),
                scalar_symbols=count * channels, records=count, parameter_fields=channels,
                source_width=width, source_height=height, **synthesis_metrics(native, reconstructed)))
            if side == 32:
                view["patch_32"] = F.interpolate(reconstructed.permute(2, 0, 1)[None], size=low.shape[:2], mode="area")[0].permute(1, 2, 0)[..., lanes].cpu()
        fit_options = fit_configuration_options(analysis)
        for atoms in analysis["atom_counts"]:
            fit = fit_parametric_chirplets(coords, low.reshape(-1, channels), chart, atoms,
                seed=analysis["seed"] + frame * 1000 + atoms, **fit_options)
            checkpoint_path = runs / f"frame_{frame:03d}_atoms_{atoms}_analysis.pt"
            with atomic_path_publication(checkpoint_path) as temporary:
                torch.save({"checkpoints": fit.checkpoints, "chart": chart._replace(lower=chart.lower.cpu(), upper=chart.upper.cpu()),
                            "history": fit.history, "wall_seconds": fit.wall_seconds}, temporary)
            if frame == 0:
                first_fits[atoms] = fit
            for bits, residual_bits in configuration["quantization"]["variants"]:
                codec = f"fsq_{bits}" + (f"_residual_fsq_{residual_bits}" if residual_bits else "")
                payload = encode_chirplet_description(fit.normalized_parameters, chart, (height, width), bits=bits, residual_bits=residual_bits)
                path = runs / f"frame_{frame:03d}_atoms_{atoms}_{codec}.chp"
                write_bytes_atomic(path, payload)
                decoded = decode_chirplet_description(path.read_bytes(), device=device)
                with torch.no_grad():
                    before_synthesis = time.monotonic()
                    reconstructed = evaluate_parametric_chirplets(native_coords, decoded.parameters, decoded.chart).reshape(height, width, channels)
                    metrics = synthesis_metrics(native, reconstructed)
                    synthesis_seconds = time.monotonic() - before_synthesis
                    physical = chart.lower + fit.normalized_parameters * (chart.upper - chart.lower)
                    normalized_error = ((decoded.parameters - physical) / (chart.upper - chart.lower)).double().square().mean()
                    fields = chart.lower.numel()
                    records.append(dict(frame=frame, codec=codec, budget=atoms, description_bytes=len(payload),
                        scalar_symbols=atoms * fields * (1 + bool(residual_bits)), records=atoms, parameter_fields=fields,
                        scalar_levels=1 << bits, residual_scalar_levels=(1 << residual_bits) if residual_bits else 0,
                        normalized_parameter_quantization_mse=float(normalized_error), analysis_seconds=fit.wall_seconds,
                        native_synthesis_seconds=synthesis_seconds, source_width=width, source_height=height,
                        description_path=str(path.relative_to(ROOT)), description_sha256=file_sha256(path), **metrics))
                    if bits == 8 and not residual_bits:
                        small = evaluate_parametric_chirplets(coords, decoded.parameters, decoded.chart).reshape(*low.shape)
                        view[f"chirplet_{atoms}"] = small[..., lanes].cpu()
                        if frame == 0 and atoms == max(analysis["atom_counts"]):
                            first_decoded, first_view = decoded, view[f"chirplet_{atoms}"]
            write_json_atomic(figures / "codec_measurements.json", {
                "status": "running", "revision": revision, "measurement_count": len(records),
                "measurements": records[-len(configuration["quantization"]["variants"]):],
            })
            print(canonical_json_dumps({"frame": frame, "atoms": atoms, "analysis_seconds": fit.wall_seconds,
                              "last_measurement": records[-1]}), flush=True)
        views.append(view)
    make_figures(records, views, first_fits, first_decoded, first_view, figures)
    report = {
        "status": "complete", "revision": revision, "study": "iterative_parametric_chirplet_analysis_codec",
        "dataset_identity": descriptor.identity, "dataset_digest": descriptor.digest,
        "analysis_acquisition": f"whole_native_frame_area_average_{analysis['height']}x{analysis['width']}",
        "synthesis_measurement": "native_unclipped_RGB_amplitude_error_after_normalized_auxiliary_time_integrated_chirplets",
        "code_order": "learned_atom_slots_without_spatial_or_temporal_sort",
        "sequence_accounting": "scalar_symbols_are_codec_digits_not_measured_neural_attention_tokens",
        "no_sequence_model": True, "wall_seconds": time.monotonic() - started,
        "torch_version": torch.__version__, "gpu": torch.cuda.get_device_name(device),
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device), "measurements": records,
    }
    write_json_atomic(figures / "codec_measurements.json", report)
    _write_artifact_manifest(runs, figures, revision)
    print(canonical_json_dumps({"status": "complete", "wall_seconds": report["wall_seconds"], "measurements": len(records)}), flush=True)


if __name__ == "__main__":
    main()
