"""Publish immutable typed chirplet codes for an encoder-free GPT diagnostic."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from codec.sit_configuration_io import load_configuration
from src.artifact_publication import file_sha256, write_json_atomic
from src.data.header import (
    chirplet_parameter_chart, normalized_chirplet_coordinates, fit_parametric_chirplets,
    evaluate_parametric_chirplets, encode_chirplet_description, decode_chirplet_description,
    chirplet_description_tokens, chirplet_tokens_description,
)
from src.data.dataset_service import DatasetBlobDescriptor, make_dataset_descriptor, publish_dataset_descriptor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--windows", type=Path, required=True)
    parser.add_argument("--still-descriptions", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    config = load_configuration(args.config).values
    manifest = json.loads((args.windows / "still_source_manifest.json").read_text())
    out = args.destination
    out.mkdir(parents=True, exist_ok=True)
    analysis = config["analysis"]
    members = []
    with (out / "tokens.bin").open("wb") as tokens_file, (out / "descriptions.bin").open("wb") as descriptions_file:
        for anchor in manifest["members"]:
            ordinal = anchor["ordinal"]
            descriptions = []
            still = (args.still_descriptions / f"frame_{ordinal:03d}_atoms_64_fsq_8.chp").read_bytes()
            descriptions.append(("still", still, 0, 1, {"reused_native_still_description": True}))
            for source in ("audio", "motion"):
                geometry = config[source]
                extents, channels = tuple(geometry["extents"]), geometry["channels"]
                path = args.windows / (f"audio_{ordinal}.f32" if source == "audio" else f"motion_{ordinal}.rgb24")
                raw = np.fromfile(path, dtype="<f4" if source == "audio" else np.uint8)
                windows = raw.reshape(2, *extents, channels) if source == "audio" else raw.reshape(1, *extents, channels)
                for part, window in enumerate(windows):
                    values = torch.tensor(window.reshape(-1, channels), device="cuda", dtype=torch.float32)
                    if source == "motion":
                        values = values / 255
                    # A scalar gain is part of the invertible parameter chart, not a neural encoder.
                    gain = 0.3 / float(values.square().mean().sqrt().clamp_min(1e-6))
                    coordinates = normalized_chirplet_coordinates(extents, device="cuda")
                    chart = chirplet_parameter_chart(len(extents), channels, device="cuda", **{
                        key: analysis[key] for key in ("minimum_scale", "maximum_scale", "frequency_bound", "chirp_bound", "amplitude_bound")})
                    fit = fit_parametric_chirplets(coordinates, values * gain, chart, geometry["atom_count"],
                        **{key: analysis[key] for key in ("steps", "quantized_steps", "quantized_bits", "sample_count", "learning_rate", "amplitude_penalty", "initialization_iterations", "initialization_ridge", "initial_frequency_std")},
                        seed=analysis["seed"] + ordinal * 10 + part)
                    physical_lower, physical_upper = chart.lower.clone(), chart.upper.clone()
                    physical_lower[-2 * channels:] /= gain
                    physical_upper[-2 * channels:] /= gain
                    physical_chart = chart._replace(lower=physical_lower, upper=physical_upper)
                    payload = encode_chirplet_description(fit.normalized_parameters, physical_chart, extents, bits=8)
                    decoded = decode_chirplet_description(payload, device="cuda")
                    rendered = evaluate_parametric_chirplets(coordinates, decoded.parameters, decoded.chart)
                    mse = float((values - rendered).square().mean())
                    metrics = {"analysis_seconds": fit.wall_seconds, "gain": gain,
                        "mse_after_declared_synthesis": mse,
                        "relative_mse_after_declared_synthesis": mse / float(values.square().mean().clamp_min(1e-20)),
                        "source_window_sha256": file_sha256(path), "window_part": part}
                    descriptions.append((source, payload, geometry["temporal_rank"], 0, metrics))
            for source, payload, temporal_rank, law, metrics in descriptions:
                decoded = decode_chirplet_description(payload, device="cuda")
                p, c, r = decoded.parameters, decoded.chart.channels, decoded.chart.rank
                order = (p[:, -2 * c:].square().sum(-1) * (2 * p[:, r:2 * r].sum(-1)).exp()).argsort(descending=True, stable=True)
                normalized = (p - decoded.chart.lower) / (decoded.chart.upper - decoded.chart.lower)
                ordered = encode_chirplet_description(normalized[order], decoded.chart, decoded.extents,
                    bits=8, auxiliary_time_sigma=decoded.auxiliary_time_sigma, displayed_time=decoded.displayed_time)
                tokens = chirplet_description_tokens(ordered, temporal_rank=temporal_rank, presentation_law=law)
                recovered = chirplet_tokens_description(tokens)
                member = {"ordinal": len(members), "source": source, "anchor_ordinal": ordinal,
                    "temporal_rank": temporal_rank, "support_rank": r, "extents": list(decoded.extents),
                    "split": "validation" if anchor["provenance"]["media_name"] in config["heldout_media"] else "train",
                    "provenance": anchor["provenance"], "token_offset": tokens_file.tell(),
                    "token_count": len(tokens), "description_offset": descriptions_file.tell(), "description_bytes": len(ordered),
                    "description_sha256": hashlib.sha256(ordered).hexdigest(),
                    "grammar_roundtrip_byte_equal": recovered.payload == ordered,
                    "ordering": config["ordering"], **metrics}
                tokens_file.write(tokens.astype("<u2").tobytes())
                descriptions_file.write(ordered)
                members.append(member)
                print(json.dumps(member), flush=True)
    write_json_atomic(out / "catalog.json", {"grammar": config["format"], "members": members,
        "analysis_config": config, "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()})
    blobs = tuple(DatasetBlobDescriptor(name, file_sha256(out / name), (out / name).stat().st_size)
                  for name in ("catalog.json", "tokens.bin", "descriptions.bin"))
    publish_dataset_descriptor(out, make_dataset_descriptor("ghost_chirplet_gpt_20260930_v1", blobs))


if __name__ == "__main__":
    main()
