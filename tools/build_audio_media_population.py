"""Build one normalized audio population through the shared media boundary."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.audio_media_export import extract_normalized_audio_population


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--include", required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--sample-rate", type=int, default=48000)
    parser.add_argument("--channel-count", type=int, default=2)
    parser.add_argument("--stream-index", type=int, default=0)
    arguments = parser.parse_args()
    pattern = re.compile(arguments.include)
    sources = tuple(
        path
        for path in sorted(arguments.source_root.rglob("*"))
        if path.is_file() and pattern.search(path.name)
    )
    manifest = extract_normalized_audio_population(
        sources,
        arguments.output_directory,
        sample_rate=arguments.sample_rate,
        channel_count=arguments.channel_count,
        stream_index=arguments.stream_index,
    )
    print(manifest)


if __name__ == "__main__":
    main()
