"""Uniform rejection sampling of native, non-monochrome media frames."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from io import BytesIO
from pathlib import Path
import random
import re
import subprocess
import sys

from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.artifact_publication import canonical_json_dumps, file_sha256, write_bytes_atomic, write_json_atomic
from src.literal_json import literal_json_loads


def media_record(path: Path) -> dict:
    output = subprocess.check_output([
        "ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,avg_frame_rate,nb_read_packets,start_time",
        "-of", "json", str(path),
    ])
    stream = literal_json_loads(output)["streams"][0]
    return dict(stream, name=path.name, sha256=file_sha256(path))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--media", type=Path, nargs="+", required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20260929)
    parser.add_argument("--minimum-spatial-std", type=float, default=0.025)
    parser.add_argument("--minimum-mean-chroma", type=float, default=0.02)
    args = parser.parse_args()
    paths = sorted(args.media)
    with ThreadPoolExecutor(max_workers=min(6, len(paths))) as pool:
        media = list(pool.map(media_record, paths))
    counts = [int(record["nb_read_packets"]) for record in media]
    total = sum(counts)
    rng = random.Random(args.seed)
    drawn = set()
    members, attempts = [], []
    destination = args.destination
    destination.mkdir(parents=True, exist_ok=True)
    write_json_atomic(destination / "sampling_progress.json", {"media": media, "counts": counts})
    while len(members) < args.count:
        draw = rng.randrange(total)
        if draw in drawn:
            continue
        drawn.add(draw)
        remaining = draw
        source = 0
        while remaining >= counts[source]:
            remaining -= counts[source]
            source += 1
        record = media[source]
        fps = float(Fraction(record["avg_frame_rate"]))
        timestamp = float(record.get("start_time", 0)) + max(0, remaining - 0.25) / fps
        decoded = subprocess.run([
            "ffmpeg", "-hide_banner", "-loglevel", "info", "-copyts",
            "-ss", f"{timestamp:.12f}", "-i", str(paths[source]),
            "-map", "0:v:0", "-vf", "showinfo", "-frames:v", "1",
            "-pix_fmt", "rgb24", "-c:v", "png", "-f", "image2pipe", "pipe:1",
        ], capture_output=True, check=True)
        with Image.open(BytesIO(decoded.stdout)) as image:
            image.load()
            resized = image.resize((256, 144), Image.Resampling.BOX)
            probe = torch.frombuffer(bytearray(resized.tobytes()), dtype=torch.uint8).reshape(144, 256, 3).to(torch.float32) / 255.0
            spatial_std = float(probe.std(dim=(0, 1), correction=0).mean())
            mean_chroma = float((probe.amax(dim=2) - probe.amin(dim=2)).mean())
            width, height = image.size
        eligible = spatial_std >= args.minimum_spatial_std and mean_chroma >= args.minimum_mean_chroma
        times = re.findall(r"pts_time:([\d.eE+-]+)", decoded.stderr.decode(errors="replace"))
        provenance = {
            "media_name": record["name"], "media_sha256": record["sha256"],
            "requested_frame_ordinal": remaining, "requested_seek_seconds": timestamp,
            "decoded_pts_seconds": float(times[0]) if times else None,
            "spatial_std": spatial_std, "mean_chroma": mean_chroma,
        }
        attempts.append(dict(provenance, eligible=eligible))
        if not eligible:
            continue
        ordinal = len(members)
        relative = f"frames/frame_{ordinal:03d}.png"
        frame_path = destination / relative
        write_bytes_atomic(frame_path, decoded.stdout)
        members.append({
            "ordinal": ordinal, "path": relative, "sha256": file_sha256(frame_path),
            "byte_length": len(decoded.stdout), "height": height, "width": width,
            "encoding": {
                "case": "pillow_interleaved_uint8_v1", "image_format": "PNG",
                "image_mode": "RGB", "runtime_scalar_count": 3,
                "amplitude_law": "interleaved_uint8_divide_255_v1",
            },
            "rgb_presentation": {"case": "scalar_lane_positions_to_rgb_v1", "scalar_lane_positions": [0, 1, 2]},
            "provenance": provenance,
        })
        print(canonical_json_dumps({"accepted": len(members), "attempts": len(attempts), **provenance}), flush=True)
        write_json_atomic(destination / "sampling_progress.json", {
            "media": media, "accepted_count": len(members), "attempt_count": len(attempts),
            "latest_attempt": attempts[-1],
        })
    write_json_atomic(destination / "source_manifest.json", {
        "format": "attn_demo_immutable_raster_source_manifest_v1",
        "title": "Ghost in the Shell uniformly sampled non-monochrome native stills",
        "provenance": {
            "seed": args.seed, "candidate_law": "uniform_without_replacement_over_CFR_video_packet_frame_ordinals",
            "eligibility": {"probe_size": [256, 144], "minimum_spatial_std": args.minimum_spatial_std,
                            "minimum_mean_chroma": args.minimum_mean_chroma},
            "acquisition": "ffmpeg_native_frame_rgb24_png_no_crop_no_resize",
            "media": media, "attempts": attempts,
        },
        "member_count": len(members), "members": members,
    })


if __name__ == "__main__":
    main()
