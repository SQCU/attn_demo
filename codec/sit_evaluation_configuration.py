"""Shared terminal evaluation configuration for every SIT representation."""

from collections.abc import Mapping
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PATH = ROOT / "configs/sit_terminal_evaluation_default.json"


def resolve_evaluation_configuration(
    configured: Mapping[str, object],
    *,
    profile: str | None,
    overrides: Mapping[str, object] | None,
) -> dict[str, object]:
    """Apply representation-neutral defaults, profile, then call overrides."""

    evaluation = json.loads(DEFAULT_PATH.read_text())
    evaluation.update(configured)
    if profile is not None:
        profiles = configured["profiles"]
        evaluation.update(dict(profiles[profile]))
    if overrides is not None:
        evaluation.update(overrides)
    return evaluation
__all__ = ["resolve_evaluation_configuration"]
