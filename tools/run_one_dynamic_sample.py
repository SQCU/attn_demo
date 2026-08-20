"""Static pipeline + precision plan for one model (worker for fresh rounds).

argv[1] = model name; optional argv[2] = record output path. The record
is printed as one JSON line (a log line) and, when argv[2] is given,
written there atomically so the launching driver reads a file instead of
last-line-parsing a stdout shared with timm/torch import noise. Artifacts
land in the suite directory. Ledger writes belong to the round driver,
not workers.
"""

from __future__ import annotations

import json
import sys

from direct_style import staged, write_json_atomic
from run_dynamic_round import DYNAMIC_SAMPLE_STAGES


def main() -> None:
    record = staged({"model": sys.argv[1]}, *DYNAMIC_SAMPLE_STAGES)
    print(json.dumps(record))
    if len(sys.argv) > 2:
        write_json_atomic(sys.argv[2], record)


if __name__ == "__main__":
    main()
