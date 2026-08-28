"""Terminal RGB video export for bounded evaluation artifacts."""

from __future__ import annotations

import subprocess
from pathlib import Path

import torch


class VideoSink:
    """Write an ordered square RGB relation to H.264."""

    def __init__(self, path: Path, size: int, rate: int = 24) -> None:
        self.size = size
        self._path = path
        self._pending = path.with_name(f".{path.stem}.pending{path.suffix}")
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
                str(self._pending),
            ],
            stdin=subprocess.PIPE,
        )

    def write_frame(self, frame: torch.Tensor) -> None:
        rgb = frame.reshape(self.size, self.size, 3).clamp(0.0, 1.0)
        self._child.stdin.write(
            (rgb * 255.0).round().to(torch.uint8).numpy().tobytes()
        )

    def close(self) -> None:
        self._child.stdin.close()
        returncode = self._child.wait()
        match returncode:
            case 0:
                self._pending.replace(self._path)
            case _:
                self._pending.unlink(missing_ok=True)
                raise subprocess.CalledProcessError(
                    returncode,
                    self._child.args,
                )


def open_video_sink(path: str | Path, size: int, rate: int = 24) -> VideoSink:
    return VideoSink(Path(path), size, rate)


def write_rgb_video(
    path: str | Path,
    frames: torch.Tensor,
    *,
    rate: int,
) -> None:
    """Write host-resident ``[T,H,W,3]`` selected artifact frames."""

    sink = open_video_sink(path, int(frames.shape[1]), rate)
    for frame in frames:
        sink.write_frame(frame)
    sink.close()


def read_video_frames(path: str | Path, width: int, height: int) -> torch.Tensor:
    """Decode one evidence video as ``[T,H,W,3]`` float RGB."""

    decode = subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-i",
            str(path),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        capture_output=True,
        check=True,
    )
    raw = torch.frombuffer(bytearray(decode.stdout), dtype=torch.uint8).double()
    count = raw.numel() // (width * height * 3)
    return raw[: count * width * height * 3].reshape(
        count,
        height,
        width,
        3,
    ) / 255.0


__all__ = ["VideoSink", "open_video_sink", "read_video_frames", "write_rgb_video"]
