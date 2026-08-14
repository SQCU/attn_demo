"""Checkpoint publication and evaluator launch for sparse SIT training."""

from __future__ import annotations

from pathlib import Path

from codec.async_inference_checkpoint import (
    AsyncInferenceCheckpointWriter,
    checkpoint_evaluation_callback,
    checkpoint_mirror_callback,
)
from codec.sit_sparse_training_runtime import checkpoint_path


class SparseTrainingEvaluationPublisher:
    """Own intermittent checkpoint publication outside the training loop."""

    __slots__ = (
        "_checkpoint_format",
        "_configuration",
        "_model",
        "_project_root",
        "_state",
        "_writer",
    )

    def __init__(
        self,
        *,
        project_root: Path,
        configuration,
        checkpoint_format: str,
        model,
        state,
        rank: int,
        island_id: int,
        device,
    ) -> None:
        intermittent = configuration["evaluation"]["intermittent"]
        intermittent_island = island_id in tuple(
            int(value) for value in intermittent["island_ids"]
        )
        evaluation_callback = (
            checkpoint_evaluation_callback(
                project_root=project_root,
                device=str(intermittent["device"]),
                cuda_visible_devices=str(intermittent["cuda_visible_devices"]),
                cpu_affinity=tuple(
                    int(value) for value in intermittent["cpu_affinity"]
                ),
                intraop_threads=int(intermittent["intraop_threads"]),
                profile=str(intermittent["profile"]),
                last_complete_scales=int(
                    intermittent["last_complete_scales"]
                ),
                evaluation_entrypoint=(
                    "tools/eval_sit_sparse_multilod_checkpoint.py"
                ),
            )
            if bool(intermittent["enabled"])
            else None
        )
        mirror_destination = configuration["checkpoint"].get(
            "mirror_destination"
        )
        mirror_callback = (
            checkpoint_mirror_callback(str(mirror_destination))
            if mirror_destination
            else None
        )
        callbacks = tuple(
            callback
            for callback in (evaluation_callback, mirror_callback)
            if callback is not None
        )
        self._writer = (
            AsyncInferenceCheckpointWriter(
                model,
                device=device,
                after_save=callbacks,
            )
            if rank == 0 and intermittent_island and callbacks
            else None
        )
        self._project_root = project_root
        self._configuration = configuration
        self._checkpoint_format = checkpoint_format
        self._model = model
        self._state = state

    def enqueue(self, role: str, *, wait: bool = False) -> bool:
        if self._writer is None:
            return False
        return self._writer.enqueue(
            checkpoint_path(
                self._project_root,
                self._configuration,
                f"{role}_step_{int(self._state['steps']):06d}.pt",
            ),
            model=self._model,
            wait=wait,
            envelope={
                "format": self._checkpoint_format,
                "checkpoint_role": role,
                "resume_capable": False,
                "configuration": self._configuration,
                "training_state": dict(self._state),
            },
        )

    def finish(self) -> None:
        if self._writer is not None:
            self._writer.finish()


__all__ = ["SparseTrainingEvaluationPublisher"]
