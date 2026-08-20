"""Static pipeline + precision plan for one model (worker for fresh rounds).

argv[1] = model name. Prints one JSON record; writes artifacts into the
suite directory. Ledger writes belong to the round driver, not workers.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "tools"))

from run_dynamic_round import DYNAMIC_SAMPLE_STAGES  # noqa: E402
from direct_style import staged  # noqa: E402


def main() -> None:
    record = staged({"model": sys.argv[1]}, *DYNAMIC_SAMPLE_STAGES)
    print(json.dumps(record))


if __name__ == "__main__":
    main()
