"""Serve verified dataset replicas to every trainer on the data fabric."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset_service import (
    dataset_descriptor_from_mapping,
    open_local_dataset_replica,
    serve_dataset_replicas,
)
from src.literal_json import literal_json_loads


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-descriptor", type=Path, required=True)
    parser.add_argument("--replica-root", type=Path, required=True)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument(
        "--workers",
        dest="worker_count",
        type=int,
        required=True,
    )
    parser.add_argument("--multicast-group", required=True)
    parser.add_argument("--multicast-port", type=int, required=True)
    arguments = parser.parse_args()
    match literal_json_loads(arguments.dataset_descriptor.read_text()):
        case dict() as descriptor_values:
            descriptor = dataset_descriptor_from_mapping(descriptor_values)
        case values:
            raise TypeError(f"unsupported dataset descriptor {values!r}")
    replica = open_local_dataset_replica(descriptor, arguments.replica_root)
    print(
        " ".join(
            (
                f"dataset={descriptor.identity}",
                f"digest={descriptor.digest}",
                "reachable_replicas=1",
                f"listen={arguments.host}:{arguments.port}",
            )
        ),
        flush=True,
    )
    deployment = vars(arguments).copy()
    for name in ("dataset_descriptor", "replica_root"):
        deployment.pop(name)
    serve_dataset_replicas((replica,), **deployment)


match __name__:
    case "__main__":
        main()
    case _:
        pass
