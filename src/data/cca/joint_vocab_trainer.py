"""Fit the shared CCV1 books from live training releases, before ID spelling."""
from __future__ import annotations

import argparse
from pathlib import Path

if __name__ == "__main__":
    import sys

    root = Path(__file__).resolve().parents[3]
    sys.path[:0] = [str(root), str(root / ".venv/lib")]

from src.data.header import DEFAULT_CURRICULUM_PATH, LiveCorpusLoader, clodtok


def train_joint_vocabularies(loader: LiveCorpusLoader, out_dir: Path):
    config = clodtok.VocabTrainConfig(**loader.cfg.vocab_raw)
    weights = loader.cfg.source_weights(False)
    groups = {}
    for source in weights:
        samples = loader.iter_documents(split="train", source=source, raw=True, stop=config.docs_per_source)
        groups[source] = tuple(sample.wire for sample in samples)
    books = clodtok.fit_joint(groups, weights, config=config, workers=loader.prefetch)
    clodtok.publish(books, out_dir, config=config)
    return books


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--curriculum", type=Path, default=DEFAULT_CURRICULUM_PATH)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    train_joint_vocabularies(LiveCorpusLoader.from_toml(args.curriculum, seed=args.seed, prefetch=args.workers, vocab_dir=None), args.out_dir)
