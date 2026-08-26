"""Serve verified dataset replicas to every trainer on the data fabric."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset_service import (
    load_dataset_descriptor,
    open_local_dataset_replica,
    serve_dataset_replicas,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--descriptor", type=Path, required=True)
    parser.add_argument("--replica-root", type=Path, required=True)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=49751)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--multicast-group", default="239.77.12.1")
    parser.add_argument("--multicast-port", type=int, default=49750)
    arguments = parser.parse_args()
    descriptor = load_dataset_descriptor(arguments.descriptor)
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
    serve_dataset_replicas(
        (replica,),
        host=arguments.host,
        port=arguments.port,
        worker_count=arguments.workers,
        multicast_group=arguments.multicast_group,
        multicast_port=arguments.multicast_port,
    )


if __name__ == "__main__":
    main()
