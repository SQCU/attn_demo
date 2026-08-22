"""The one sanctioned video export boundary.

Every ffmpeg video encode in this repository goes through this module.
Spawning ffmpeg anywhere else trips src/data/ffmpeg_guard.py (child cut
off, program-wide warning) and tools/lint_ffmpeg_usage.py (static).

On first use per (argv-config), the module runs a WARMUP SELF-TEST: a
colorful procedural coefficient field (three distinct per-channel
low-frequency sinusoid fields, synthesized from procedural coefficients)
is encoded through the SAME encoder and configuration, decoded back,
and checked for full chroma recovery. Failure means the configured
encoder is a lying export: the module banners a critical warning across
the program log, kills the ffmpeg child, and raises. There is no way to
export video through a chroma-destroying configuration.
"""

from __future__ import annotations

import logging
import math
import subprocess
import tempfile
from pathlib import Path

import torch

_LOGGER = logging.getLogger("video_export")

_BANNER = (
    "LYING EXPORT: the configured video encoder failed chroma recovery "
    "on the warmup coefficient field. All exports through this "
    "configuration are halted. Fix the encoder configuration; do not "
    "route around this module."
)


def _encoder_argv(path: Path, size: int, rate: int) -> list[str]:
    return [
        "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{size}x{size}", "-r", str(rate),
        "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-crf", "18", str(path),
    ]


def _procedural_chroma_field(size: int, frames: int) -> torch.Tensor:
    """Colorful procedural coefficient field: distinct per-channel content."""

    y, x = torch.meshgrid(
        torch.arange(size, dtype=torch.float64),
        torch.arange(size, dtype=torch.float64),
        indexing="ij",
    )
    clips = []
    for t in range(frames):
        phase = 2.0 * math.pi * t / frames
        r = 0.5 + 0.5 * torch.sin(2 * math.pi * x / size * 2 + phase)
        g = 0.5 + 0.5 * torch.sin(2 * math.pi * y / size * 3 - phase)
        b = 0.5 + 0.5 * torch.sin(
            2 * math.pi * (x + y) / size * 1.5 + 2 * phase
        )
        clips.append(torch.stack([r, g, b], dim=-1))
    return torch.stack(clips, dim=0)  # [T, H, W, 3]


def _warmup(argv_template: list[str]) -> None:
    # Runs on EVERY sink creation, uncached: two seconds of launch
    # latency per export is worth it if it stops one more lying render.
    size, frames = 64, 6
    field = _procedural_chroma_field(size, frames)
    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / "warmup.mp4"
        argv = list(argv_template)
        argv[argv.index("-s") + 1] = f"{size}x{size}"
        argv[-1] = str(path)
        child = subprocess.Popen(argv, stdin=subprocess.PIPE)
        try:
            for t in range(frames):
                child.stdin.write(
                    (field[t] * 255.0).round().to(torch.uint8)
                    .numpy().tobytes()
                )
            child.stdin.close()
            child.wait()
            decode = subprocess.run(
                ["ffmpeg", "-loglevel", "error", "-i", str(path),
                 "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                capture_output=True, check=True,
            )
            raw = torch.frombuffer(
                bytearray(decode.stdout), dtype=torch.uint8
            ).double() / 255.0
            count = raw.numel() // (size * size * 3)
            decoded = raw[: count * size * size * 3].reshape(
                count, size, size, 3
            )
            source = field[:count]
            ok = count >= frames - 1
            for c in range(3):
                s = source[..., c] - source[..., c].mean()
                d = decoded[..., c] - decoded[..., c].mean()
                corr = float(
                    (s * d).sum() / (s.norm() * d.norm() + 1e-12)
                )
                ok = ok and corr > 0.90
            chroma_source = float(
                (source[..., 0] - source[..., 1]).abs().mean()
                + (source[..., 1] - source[..., 2]).abs().mean()
            )
            chroma_decoded = float(
                (decoded[..., 0] - decoded[..., 1]).abs().mean()
                + (decoded[..., 1] - decoded[..., 2]).abs().mean()
            )
            ok = ok and chroma_decoded > 0.5 * chroma_source
        except Exception:
            ok = False
        if not ok:
            try:
                child.kill()
            except Exception:
                pass
            _LOGGER.critical(_BANNER)
            print(_BANNER, flush=True)
            raise RuntimeError(_BANNER)


class VideoSink:
    """RGB-only frame sink. Three genuinely distinct channels or declare."""

    def __init__(
        self,
        path: Path,
        size: int,
        rate: int = 24,
        *,
        monochrome_source: bool = False,
    ) -> None:
        argv = _encoder_argv(Path(path), size, rate)
        _warmup(argv)
        self.size = size
        self.monochrome_source = monochrome_source
        if monochrome_source:
            _LOGGER.warning(
                "video_export: %s declared as a monochrome analytic "
                "source; channels will be replicated BY DECLARATION.",
                path,
            )
        self._child = subprocess.Popen(argv, stdin=subprocess.PIPE)

    def write_frame(self, frame: torch.Tensor) -> None:
        if frame.dim() == 2:
            if not self.monochrome_source:
                self._child.kill()
                message = (
                    "LYING EXPORT: single-channel frame written without "
                    "monochrome_source declaration. Channel replication "
                    "forgery is banned; read back and render all "
                    "channels, or declare the analytic source."
                )
                _LOGGER.critical(message)
                print(message, flush=True)
                raise RuntimeError(message)
            frame = frame.unsqueeze(-1).expand(-1, -1, 3)
        if frame.shape[-1] != 3:
            self._child.kill()
            raise RuntimeError(
                f"video_export: frames must be [H, W, 3]; got "
                f"{tuple(frame.shape)}"
            )
        clamped = frame.clamp(0.0, 1.0)
        self._child.stdin.write(
            (clamped * 255.0).round().to(torch.uint8).numpy().tobytes()
        )

    def close(self) -> None:
        self._child.stdin.close()
        self._child.wait()


def read_video_frames(path, width: int, height: int) -> torch.Tensor:
    """Sanctioned decode: [T, H, W, 3] float in [0,1] from a video file."""

    decode = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-i", str(path),
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True, check=True,
    )
    raw = torch.frombuffer(
        bytearray(decode.stdout), dtype=torch.uint8
    ).double() / 255.0
    count = raw.numel() // (width * height * 3)
    return raw[: count * width * height * 3].reshape(
        count, height, width, 3
    )


def open_video_sink(
    path, size: int, rate: int = 24, *, monochrome_source: bool = False
) -> VideoSink:
    return VideoSink(
        Path(path), size, rate, monochrome_source=monochrome_source
    )
