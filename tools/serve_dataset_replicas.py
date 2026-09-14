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
    parser.add_argument("--dataset-descriptor", type=Path, action="append", required=True)
    parser.add_argument("--replica-root", type=Path, action="append", required=True)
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
    replicas = []
    for descriptor_path, replica_root in zip(arguments.dataset_descriptor, arguments.replica_root, strict=True):
        descriptor = dataset_descriptor_from_mapping(literal_json_loads(descriptor_path.read_text()))
        replicas.append(open_local_dataset_replica(descriptor, replica_root))
        print(
            f"dataset={descriptor.identity} digest={descriptor.digest} "
            f"reachable_replicas=1 listen={arguments.host}:{arguments.port}",
            flush=True,
        )
    deployment = vars(arguments).copy()
    for name in ("dataset_descriptor", "replica_root"):
        deployment.pop(name)
    serve_dataset_replicas(tuple(replicas), **deployment)


match __name__:
    case "__main__":
        main()
    case _:
        pass
