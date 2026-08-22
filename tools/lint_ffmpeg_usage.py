"""Static lint: ffmpeg appears only in src/data/video_export.py.

Exit nonzero listing every offending file. Run before committing any
tool or module that renders video.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALLOWED = {
    ROOT / "src/data/video_export.py",
    ROOT / "src/data/ffmpeg_guard.py",
    ROOT / "tools/lint_ffmpeg_usage.py",
}
PATTERN = re.compile(r"ffmpeg")

offenders = []
for path in list(ROOT.rglob("src/**/*.py")) + list(ROOT.rglob("tools/*.py")) + list(ROOT.rglob("codec/*.py")):
    if path in ALLOWED or ".venv" in path.parts:
        continue
    try:
        text = path.read_text()
    except Exception:
        continue
    for number, line in enumerate(text.splitlines(), 1):
        if PATTERN.search(line):
            offenders.append(f"{path.relative_to(ROOT)}:{number}: {line.strip()[:90]}")

if offenders:
    print("ffmpeg outside the sanctioned export module:")
    print("\n".join(offenders))
    sys.exit(1)
print("clean: ffmpeg only in src/data/video_export.py")
