"""Run the trainer under CUDA allocator history and dump the OOM snapshot.

Diagnostic harness: enables torch's allocator history recording, invokes
the ordinary trainer main on the given configuration, and on
OutOfMemoryError (or completion) dumps a pickled allocator snapshot plus
a by-callsite size summary, so per-row machinery cost can be attributed
to exact allocation sites.  No training semantics are altered.
"""

from argparse import ArgumentParser
from pathlib import Path
import pickle
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def summarize(snapshot: dict, limit: int) -> None:
    totals: dict = {}
    for segment in snapshot.get("segments", []):
        for block in segment.get("blocks", []):
            if block.get("state") != "active_allocated":
                continue
            frames = block.get("frames") or []
            key = "<no-stack>"
            for frame in frames:
                name = frame.get("filename", "")
                if "site-packages/torch" in name or not name:
                    continue
                key = f"{name}:{frame.get('line')}:{frame.get('name')}"
                break
            totals[key] = totals.get(key, 0) + block.get("size", 0)
    print("== top active allocations by non-torch callsite ==", flush=True)
    for key, size in sorted(totals.items(), key=lambda kv: -kv[1])[:limit]:
        print(f"{size / (1 << 20):10.1f} MiB  {key}", flush=True)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("configuration")
    parser.add_argument("--snapshot", type=Path, default=Path("/tmp/train_memory_snapshot.pickle"))
    parser.add_argument("--limit", type=int, default=20)
    arguments = parser.parse_args()
    torch.cuda.memory._record_memory_history(max_entries=200000)
    sys.argv = ["train_sit_sparse_multilod.py", arguments.configuration]
    try:
        import tools.train_sit_sparse_multilod as trainer
        trainer.main()
    except torch.OutOfMemoryError as error:
        print(f"OOM: {error}", flush=True)
    finally:
        snapshot = torch.cuda.memory._snapshot()
        arguments.snapshot.write_bytes(pickle.dumps(snapshot))
        summarize(snapshot, arguments.limit)
        print(f"snapshot: {arguments.snapshot}", flush=True)


if __name__ == "__main__":
    main()
