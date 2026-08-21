#!/usr/bin/env python3
"""Stage only the finite H3 query anchor tree to the admitted Gemma hosts."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from functools import partial
from itertools import groupby
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import time
from typing import Any, Mapping, NamedTuple


ROOT = Path(__file__).resolve().parents[1]
RSYNC_ARGUMENTS = ("--archive", "--partial", "--protect-args")


class HostStage(NamedTuple):
    host: str
    remote_anchor_root: str
    ssh_arguments: tuple[str, ...]


class StageResult(NamedTuple):
    host: str
    remote_anchor_root: str
    started_at: str
    completed_at: str
    mkdir_returncode: int
    mkdir_stdout: str
    mkdir_stderr: str
    rsync_returncode: int
    rsync_stdout: str
    rsync_stderr: str


def _path(value: str | Path, base: Path = ROOT) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else base / path


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _host_key(replica: Mapping[str, Any]) -> str:
    return str(replica["host"])


def _host_stages(receipt: Mapping[str, Any]) -> tuple[HostStage, ...]:
    grouped = groupby(sorted(receipt["replicas"], key=_host_key), key=_host_key)
    return tuple(
        HostStage(
            host=host,
            remote_anchor_root=str(rows[0]["remote_anchor_root"]),
            ssh_arguments=tuple(str(value) for value in rows[0]["ssh_arguments"]),
        )
        for host, replicas in grouped
        for rows in (tuple(replicas),)
    )


def _stage_host(anchor_root: Path, stage: HostStage) -> StageResult:
    started = datetime.now(timezone.utc)
    remote_anchors = str(Path(stage.remote_anchor_root) / "anchors")
    create = subprocess.run(
        (
            "ssh",
            *stage.ssh_arguments,
            stage.host,
            shlex.join(("mkdir", "-p", remote_anchors)),
        ),
        capture_output=True,
        text=True,
    )
    transfer = subprocess.run(
        (
            "rsync",
            *RSYNC_ARGUMENTS,
            "-e",
            shlex.join(("ssh", *stage.ssh_arguments)),
            "--",
            f"{anchor_root}/",
            f"{stage.host}:{remote_anchors}/",
        ),
        capture_output=True,
        text=True,
    )
    completed = datetime.now(timezone.utc)
    return StageResult(
        host=stage.host,
        remote_anchor_root=remote_anchors,
        started_at=started.isoformat(),
        completed_at=completed.isoformat(),
        mkdir_returncode=int(create.returncode),
        mkdir_stdout=create.stdout,
        mkdir_stderr=create.stderr,
        rsync_returncode=int(transfer.returncode),
        rsync_stdout=transfer.stdout,
        rsync_stderr=transfer.stderr,
    )


def _atomic_json(destination: Path, payload: Mapping[str, Any]) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(
        f".{destination.name}.{os.getpid()}.{time.time_ns()}.tmp"
    )
    with temporary.open("xb") as stream:
        stream.write((json.dumps(dict(payload), indent=2) + "\n").encode("utf-8"))
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.link(temporary, destination)
    finally:
        temporary.unlink()


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--configuration", type=Path, required=True)
    arguments = parser.parse_args()
    campaign_path = arguments.configuration.resolve()
    campaign = _read_json(campaign_path)
    receipt_path = _path(str(campaign["labeler"]["pool_receipt"]))
    receipt = _read_json(receipt_path)
    artifact_root = _path(str(campaign["artifact_root"]))
    anchor_root = artifact_root / "anchors"
    stages = _host_stages(receipt)
    with ThreadPoolExecutor(max_workers=len(stages)) as executor:
        results = tuple(executor.map(partial(_stage_host, anchor_root), stages))
    anchor_files = tuple(path for path in anchor_root.rglob("*.jpg") if path.is_file())
    run_id = hashlib.blake2b(
        f"{receipt['receipt_id']}\0{time.time_ns()}".encode("utf-8"),
        digest_size=10,
    ).hexdigest()
    _atomic_json(
        artifact_root / "receipts/anchor-staging" / f"{run_id}.json",
        {
            "format": "minimax_h3_anchor_staging_receipt/v1",
            "run_id": run_id,
            "pool_receipt_id": str(receipt["receipt_id"]),
            "pool_receipt_sha256": hashlib.sha256(
                receipt_path.read_bytes()
            ).hexdigest(),
            "campaign_configuration_sha256": hashlib.sha256(
                campaign_path.read_bytes()
            ).hexdigest(),
            "anchor_file_count": len(anchor_files),
            "anchor_bytes": sum(path.stat().st_size for path in anchor_files),
            "hosts": [result._asdict() for result in results],
        },
    )
    raise SystemExit(
        max(
            max(result.mkdir_returncode, result.rsync_returncode)
            for result in results
        )
    )


if __name__ == "__main__":
    main()
