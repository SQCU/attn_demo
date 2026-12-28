"""Terminal authored-media decode for normalized audio populations."""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from pathlib import Path

from src.artifact_publication import (
    atomic_binary_publication,
    file_sha256,
    write_json_atomic,
)
from .dataset_service import (
    DatasetBlobDescriptor,
    PublishedDatasetReplica,
    make_dataset_descriptor,
    publish_dataset_descriptor,
)


AUDIO_MEDIA_DESCRIPTOR_FILE = "dataset_descriptor.json"


def extract_normalized_audio_population(
    source_paths: Sequence[str | Path],
    output_directory: str | Path,
    *,
    dataset_identity: str,
    sample_rate: int,
    channel_count: int,
    stream_index: int,
) -> PublishedDatasetReplica:
    """Decode media into one offset-addressed interleaved float32 corpus."""

    directory = Path(output_directory)
    directory.mkdir(parents=True, exist_ok=False)
    corpus_path = directory / "audio_population.f32le"
    records = []
    sample_offset = 0
    with atomic_binary_publication(corpus_path) as corpus:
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
            try:
                while chunk := child.stdout.read(8 * 1024 * 1024):
                    corpus.write(chunk)
                    byte_count += len(chunk)
            except BaseException:
                child.kill()
                raise
            finally:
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
                    "stream_index": stream_index,
                    "corpus_sample_offset": sample_offset,
                    "sample_count": sample_count,
                }
            )
            sample_offset += sample_count
    manifest_path = directory / "manifest.json"
    write_json_atomic(
        manifest_path,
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
    descriptor = make_dataset_descriptor(
        dataset_identity,
        tuple(
            DatasetBlobDescriptor(
                path.name,
                file_sha256(path),
                path.stat().st_size,
            )
            for path in (manifest_path, corpus_path)
        ),
    )
    return publish_dataset_descriptor(
        directory,
        descriptor,
        filename=AUDIO_MEDIA_DESCRIPTOR_FILE,
    )


__all__ = [
    "AUDIO_MEDIA_DESCRIPTOR_FILE",
    "extract_normalized_audio_population",
]
