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
from codec.sit_configuration_io import load_configuration
from src.data.task_basis_source_case import (
    task_basis_source_member_by_name,
    task_basis_source_members_from_mapping,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--configuration", type=Path, required=True)
    parser.add_argument("--source-member", required=True)
    parser.add_argument("--replica-root", type=Path, required=True)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=49751)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--multicast-group", default="239.77.12.1")
    parser.add_argument("--multicast-port", type=int, default=49750)
    arguments = parser.parse_args()
    configuration = load_configuration(arguments.configuration)
    member = task_basis_source_member_by_name(
        task_basis_source_members_from_mapping(configuration),
        arguments.source_member,
    )
    match member.dataset_configuration:
        case {
            "case": "content_addressed_blobs_v1",
            "descriptor": dict() as descriptor_values,
        }:
            descriptor = dataset_descriptor_from_mapping(descriptor_values)
        case values:
            raise TypeError(f"unsupported served dataset {values!r}")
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


match __name__:
    case "__main__":
        main()
    case _:
        pass
