"""Runtime guard: ffmpeg may be spawned only by src/data/video_export.

Import this module early in any entrypoint. Every subprocess creation
whose argv runs ffmpeg is stack-checked; a spawn that does not
originate in src/data/video_export.py is cut off (child killed
immediately) and the whole program is warned in the log. Static
counterpart: tools/lint_ffmpeg_usage.py.
"""

from __future__ import annotations

import logging
import subprocess
import traceback

_LOGGER = logging.getLogger("ffmpeg_guard")
_REAL_POPEN = subprocess.Popen
_ALLOWED = "src/data/video_export.py"

_BANNER = (
    "FFMPEG GUARD: ffmpeg spawned outside the sanctioned video export "
    "module. The child has been cut off. All video encoding goes "
    "through src/data/video_export.py, which warmup-tests chroma "
    "recovery. This spawn site is a lying-export vector."
)


def _is_ffmpeg(argv) -> bool:
    try:
        head = argv[0] if isinstance(argv, (list, tuple)) else str(argv)
        return "ffmpeg" in str(head)
    except Exception:
        return False


def _spawned_by_export() -> bool:
    for frame in traceback.extract_stack():
        if frame.filename.replace("\\", "/").endswith(_ALLOWED):
            return True
    return False


class _GuardedPopen(_REAL_POPEN):
    def __init__(self, args, *positional, **keywords):
        if _is_ffmpeg(args) and not _spawned_by_export():
            super().__init__(args, *positional, **keywords)
            try:
                self.kill()
            finally:
                _LOGGER.critical(_BANNER)
                print(_BANNER, flush=True)
            raise RuntimeError(_BANNER)
        super().__init__(args, *positional, **keywords)


def install() -> None:
    subprocess.Popen = _GuardedPopen


install()
