"""Terminal RGB video export for bounded evaluation artifacts."""

from __future__ import annotations

import subprocess
from pathlib import Path

import torch

from src.artifact_publication import atomic_path_publication
from src.data.dataset_service import cpu_tensor_byte_view


class _VideoSink:
    """Write an ordered square RGB relation to H.264."""

    def __init__(self, path: Path, size: int, rate: int = 24) -> None:
        self.size = size
        self._child = subprocess.Popen(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{size}x{size}",
                "-r",
                str(rate),
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "18",
                str(path),
            ],
            stdin=subprocess.PIPE,
        )

    def write_frame(self, frame: torch.Tensor) -> None:
        rgb = frame.reshape(self.size, self.size, 3).clamp(0.0, 1.0)
        pixels = (rgb * 255.0).round().to(torch.uint8).contiguous()
        self._child.stdin.write(cpu_tensor_byte_view(pixels).view)

    def close(self, *, abort: bool = False) -> None:
        try:
            self._child.stdin.close()
        except OSError:
            if not abort:
                raise
        if abort and self._child.poll() is None:
            self._child.terminate()
        returncode = self._child.wait()
        if not abort:
            match returncode:
                case 0:
                    pass
                case _:
                    raise subprocess.CalledProcessError(
                        returncode,
                        self._child.args,
                    )


def write_rgb_video(
    path: str | Path,
    frames: torch.Tensor,
    *,
    rate: int,
) -> None:
    """Write host-resident ``[T,H,W,3]`` selected artifact frames."""

    with atomic_path_publication(path) as pending:
        sink = _VideoSink(pending, int(frames.shape[1]), rate)
        completed = False
        try:
            for frame in frames:
                sink.write_frame(frame)
            completed = True
        finally:
            sink.close(abort=not completed)


__all__ = ["write_rgb_video"]
