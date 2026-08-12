"""Nonblocking inference snapshots for intermittent codec evaluation.

The training stream copies the live model into either of two stable device
shadows. A separate CUDA stream moves each immutable shadow into its paired
pinned host slot and one background worker serializes generations in order.
The two-slot mailbox is deliberately bounded: a later periodic request is
discarded when both generations are occupied instead of slowing optimization.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import os
from pathlib import Path
import subprocess
from typing import Callable, Iterable, Mapping

import torch


class AsyncInferenceCheckpointWriter:
    """Own two stable device/host snapshot lanes and one ordered writer."""

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        device: torch.device,
        after_save: Callable[[Path], None] | Iterable[Callable[[Path], None]] | None,
    ) -> None:
        source = model.state_dict()
        self.slots = tuple(
            {
                "device_state": {
                    name: torch.empty_like(value, device=device)
                    for name, value in source.items()
                },
                "host_state": {
                    name: torch.empty_like(
                        value,
                        device="cpu",
                        pin_memory=value.is_cuda,
                    )
                    for name, value in source.items()
                },
                "future": None,
            }
            for _ in range(2)
        )
        self.copy_stream = torch.cuda.Stream(device=device)
        self.executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="sit-checkpoint-writer",
        )
        self.sink_executor = ThreadPoolExecutor(
            max_workers=2,
            thread_name_prefix="sit-checkpoint-sink",
        )
        self.sink_futures = []
        self.last_future = None
        self.after_save = (
            ()
            if after_save is None
            else (after_save,)
            if callable(after_save)
            else tuple(after_save)
        )

    def _write(
        self,
        ready: torch.cuda.Event,
        path: Path,
        envelope: dict[str, object],
        host_state: Mapping[str, torch.Tensor],
    ) -> Path:
        ready.synchronize()
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f"{path.name}.streaming")
        envelope["model_state"] = host_state
        torch.save(envelope, temporary)
        os.replace(temporary, path)
        self.sink_futures.extend(
            self.sink_executor.submit(callback, path)
            for callback in self.after_save
        )
        return path

    def enqueue(
        self,
        path: Path,
        *,
        model: torch.nn.Module,
        envelope: Mapping[str, object],
        wait: bool = False,
    ) -> bool:
        """Capture one model generation, or decline when both lanes are busy."""

        slot = None
        for candidate in self.slots:
            future = candidate["future"]
            if future is not None and future.done():
                future.result()
                candidate["future"] = None
            if candidate["future"] is None and slot is None:
                slot = candidate
        if slot is None and wait:
            slot = next(
                candidate
                for candidate in self.slots
                if candidate["future"] is not None
            )
            slot["future"].result()
            slot["future"] = None
        if slot is None:
            return False

        source = model.state_dict()
        capture_finished = torch.cuda.Event()
        device_state = slot["device_state"]
        host_state = slot["host_state"]
        for name, destination in device_state.items():
            destination.copy_(source[name], non_blocking=True)
        capture_finished.record(torch.cuda.current_stream(self.copy_stream.device))

        with torch.cuda.stream(self.copy_stream):
            self.copy_stream.wait_event(capture_finished)
            for name, destination in host_state.items():
                destination.copy_(device_state[name], non_blocking=True)
            host_copy_finished = torch.cuda.Event()
            host_copy_finished.record(self.copy_stream)

        captured_envelope = deepcopy(dict(envelope))
        slot["future"] = self.executor.submit(
            self._write,
            host_copy_finished,
            path,
            captured_envelope,
            host_state,
        )
        self.last_future = slot["future"]
        return True

    def finish(self) -> Path | None:
        """Join the ordered snapshot queue during trainer shutdown."""

        result = (
            None
            if self.last_future is None
            else self.last_future.result()
        )
        self.executor.shutdown(wait=True)
        for future in self.sink_futures:
            future.result()
        self.sink_executor.shutdown(wait=True)
        return result


def checkpoint_mirror_callback(
    destination: str,
) -> Callable[[Path], None]:
    """Construct an asynchronous completed-generation checkpoint sink."""

    def mirror(path: Path) -> None:
        subprocess.run(
            (
                "rsync",
                "--archive",
                "--partial",
                str(path),
                destination,
            ),
            check=True,
        )

    return mirror


def checkpoint_evaluation_callback(
    *,
    project_root: Path,
    device: str,
    cuda_visible_devices: str,
    cpu_affinity: tuple[int, ...],
    intraop_threads: int,
    profile: str,
    last_complete_scales: int,
    evaluation_entrypoint: str = "tools/eval_sit_continuous_checkpoint.py",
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
                evaluation_entrypoint,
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
    "checkpoint_mirror_callback",
]
