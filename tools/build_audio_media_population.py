"""Build one normalized audio population through the shared media boundary."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.audio_media_export import extract_normalized_audio_population
from tools.audio_rate_authority_configuration import (
    extract_build_arguments,
    format_built_population,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--include", required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--dataset-identity", required=True)
    parser.add_argument("--sample-rate", type=int, required=True)
    parser.add_argument("--channel-count", type=int, required=True)
    parser.add_argument("--stream-index", type=int, required=True)
    arguments = parser.parse_args()
    pattern = re.compile(arguments.include)
    sources = tuple(
        path
        for path in sorted(arguments.source_root.rglob("*"))
        if path.is_file() and pattern.search(path.name)
    )
    build_values = extract_build_arguments(
        arguments, "source_root", "include", "output_directory"
    )
    built = extract_normalized_audio_population(
        sources,
        arguments.output_directory,
        **build_values,
    )
    print(format_built_population(built))


if __name__ == "__main__":
    main()
