"""Terminal authored-media decode for normalized audio populations."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Sequence
from pathlib import Path


def extract_normalized_audio_population(
    source_paths: Sequence[str | Path],
    output_directory: str | Path,
    *,
    sample_rate: int,
    channel_count: int,
    stream_index: int,
) -> Path:
    """Decode media into one offset-addressed interleaved float32 corpus."""

    directory = Path(output_directory)
    directory.mkdir(parents=True, exist_ok=True)
    corpus_path = directory / "audio_population.f32le"
    records = []
    sample_offset = 0
    with corpus_path.open("wb") as corpus:
        for artifact_id, source in enumerate(source_paths):
            child = subprocess.Popen(
                [
                    "ffmpeg",
                    "-loglevel",
                    "error",
                    "-i",
                    str(Path(source)),
                    "-map",
                    f"0:a:{stream_index}",
                    "-vn",
                    "-sn",
                    "-dn",
                    "-ac",
                    str(channel_count),
                    "-ar",
                    str(sample_rate),
                    "-f",
                    "f32le",
                    "-",
                ],
                stdout=subprocess.PIPE,
            )
            byte_count = 0
            while chunk := child.stdout.read(8 * 1024 * 1024):
                corpus.write(chunk)
                byte_count += len(chunk)
            child.stdout.close()
            returncode = child.wait()
            if returncode:
                raise RuntimeError(
                    f"audio decode failed for {source} with status {returncode}"
                )
            sample_count = byte_count // (4 * channel_count)
            records.append(
                {
                    "artifact_id": artifact_id,
                    "source_path": str(Path(source).resolve()),
                    "stream_index": stream_index,
                    "corpus_sample_offset": sample_offset,
                    "sample_count": sample_count,
                }
            )
            sample_offset += sample_count
    manifest_path = directory / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "format": "audio_media_population_v1",
                "scalar_format": "float32_le_interleaved",
                "sample_rate": sample_rate,
                "channel_count": channel_count,
                "corpus": corpus_path.name,
                "corpus_sample_count": sample_offset,
                "media": records,
            },
            indent=2,
        )
        + "\n"
    )
    return manifest_path


__all__ = ["extract_normalized_audio_population"]
