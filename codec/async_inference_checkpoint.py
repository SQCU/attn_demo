"""Nonblocking inference snapshots for intermittent codec evaluation.

The training stream copies the live model into one stable device shadow. A
separate CUDA stream moves that immutable shadow into pinned host storage and a
background worker serializes it. The one-slot mailbox is deliberately lossy:
when serialization or evaluation has not finished, a later periodic request is
discarded instead of slowing optimization.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from copy import deepcopy
import os
from pathlib import Path
import subprocess
from typing import Callable, Mapping

import torch


class AsyncInferenceCheckpointWriter:
    """Own one stable device/host snapshot lane and a bounded worker."""

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        device: torch.device,
        after_save: Callable[[Path], None] | None,
    ) -> None:
        source = model.state_dict()
        self.device_state = {
            name: torch.empty_like(value, device=device)
            for name, value in source.items()
        }
        self.host_state = {
            name: torch.empty_like(
                value,
                device="cpu",
                pin_memory=value.is_cuda,
            )
            for name, value in source.items()
        }
        self.copy_stream = torch.cuda.Stream(device=device)
        self.executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="sit-intermittent-eval",
        )
        self.future: Future[Path] | None = None
        self.after_save = after_save

    def _write(
        self,
        ready: torch.cuda.Event,
        path: Path,
        envelope: dict[str, object],
    ) -> Path:
        ready.synchronize()
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f"{path.name}.pending-{os.getpid()}")
        envelope["model_state"] = self.host_state
        torch.save(envelope, temporary)
        os.replace(temporary, path)
        if self.after_save is not None:
            self.after_save(path)
        return path

    def enqueue(
        self,
        path: Path,
        *,
        model: torch.nn.Module,
        envelope: Mapping[str, object],
    ) -> bool:
        """Capture one model generation, or decline while the lane is busy."""

        if self.future is not None:
            if not self.future.done():
                return False
            self.future.result()

        source = model.state_dict()
        capture_finished = torch.cuda.Event()
        for name, destination in self.device_state.items():
            destination.copy_(source[name], non_blocking=True)
        capture_finished.record(torch.cuda.current_stream(self.copy_stream.device))

        with torch.cuda.stream(self.copy_stream):
            self.copy_stream.wait_event(capture_finished)
            for name, destination in self.host_state.items():
                destination.copy_(self.device_state[name], non_blocking=True)
            host_copy_finished = torch.cuda.Event()
            host_copy_finished.record(self.copy_stream)

        captured_envelope = deepcopy(dict(envelope))
        self.future = self.executor.submit(
            self._write,
            host_copy_finished,
            path,
            captured_envelope,
        )
        return True

    def finish(self) -> Path | None:
        """Join the one outstanding terminal job during trainer shutdown."""

        result = None if self.future is None else self.future.result()
        self.executor.shutdown(wait=True)
        return result


def checkpoint_evaluation_callback(
    *,
    project_root: Path,
    device: str,
    cuda_visible_devices: str,
    cpu_affinity: tuple[int, ...],
    intraop_threads: int,
    profile: str,
    last_complete_scales: int,
) -> Callable[[Path], None]:
    """Construct the isolated evaluator process invoked after a snapshot."""

    def evaluate(path: Path) -> None:
        environment = os.environ.copy()
        environment.update(
            {
                "CUDA_VISIBLE_DEVICES": cuda_visible_devices,
                "OMP_NUM_THREADS": str(intraop_threads),
                "MKL_NUM_THREADS": str(intraop_threads),
                "OPENBLAS_NUM_THREADS": str(intraop_threads),
                "NUMEXPR_NUM_THREADS": str(intraop_threads),
            }
        )
        subprocess.run(
            (
                "taskset",
                "--cpu-list",
                ",".join(str(value) for value in cpu_affinity),
                "uv",
                "run",
                "python",
                "tools/eval_sit_continuous_checkpoint.py",
                "--checkpoint",
                str(path),
                "--device",
                device,
                "--profile",
                profile,
                "--last-complete-scales",
                str(last_complete_scales),
                "--output-suffix",
                profile,
            ),
            cwd=project_root,
            env=environment,
            check=True,
        )

    return evaluate


__all__ = [
    "AsyncInferenceCheckpointWriter",
    "checkpoint_evaluation_callback",
]
