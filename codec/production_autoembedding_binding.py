"""Dependency-light identities for retained production-autoembedding evidence."""

from pathlib import Path
from typing import NamedTuple


PRODUCTION_AUTOEMBEDDING_MANIFEST_NAME = (
    "production_autoembedding_series.json"
)
PRODUCTION_AUTOEMBEDDING_FIGURE_NAME = (
    "production_autoembedding_series.png"
)
CHECKPOINT_NAMES = ("initial", "middle", "final")


class ProductionAutoembeddingCheckpointBinding(NamedTuple):
    checkpoint: str
    path: Path
    size: int
    sha256: str


class ProductionAutoembeddingEvidenceReference(NamedTuple):
    path: Path
    size: int
    sha256: str


__all__ = [
    "CHECKPOINT_NAMES",
    "PRODUCTION_AUTOEMBEDDING_FIGURE_NAME",
    "PRODUCTION_AUTOEMBEDDING_MANIFEST_NAME",
    "ProductionAutoembeddingCheckpointBinding",
    "ProductionAutoembeddingEvidenceReference",
]
