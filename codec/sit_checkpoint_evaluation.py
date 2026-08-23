"""Checkpoint-format dispatch for one shared SIT evaluation command."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import torch

from codec.sit_continuous_checkpoint_evaluation import (
    CHECKPOINT_FORMAT as DENSE_CHECKPOINT_FORMAT,
    evaluate_checkpoint_envelope as evaluate_dense_checkpoint,
)
from codec.sit_sparse_multilod_checkpoint_evaluation import (
    CHECKPOINT_FORMAT as SPARSE_CHECKPOINT_FORMAT,
    evaluate_checkpoint_envelope as evaluate_sparse_checkpoint,
)


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    *,
    device_name: str,
    evaluation_profile: str | None = None,
    evaluation_overrides: Mapping[str, object] | None = None,
    output_suffix: str | None = None,
    last_complete_scales: int | None = None,
) -> Path:
    """Select representation mechanics while preserving evaluation semantics."""

    path = Path(checkpoint_path).expanduser().resolve()
    envelope = torch.load(path, map_location="cpu", weights_only=False)
    if str(envelope["format"]) in {
        "sit_continuous_training_v2_literal_metadata",
        "sit_sparse_multilod_training_v7_ground_truth_policy_gate",
    }:
        raise ValueError(
            "checkpoint predates mandatory runtime channel lanes; "
            "fixed-channel projection weights must be retrained"
        )
    implementation = {
        DENSE_CHECKPOINT_FORMAT: evaluate_dense_checkpoint,
        SPARSE_CHECKPOINT_FORMAT: evaluate_sparse_checkpoint,
    }[str(envelope["format"])]
    return implementation(
        path,
        envelope,
        device_name=device_name,
        evaluation_profile=evaluation_profile,
        evaluation_overrides=evaluation_overrides,
        output_suffix=output_suffix,
        last_complete_scales=last_complete_scales,
    )


__all__ = ["evaluate_checkpoint"]
