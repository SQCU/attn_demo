"""Remote experiment launch, synchronization, and evidence retention."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import subprocess
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def _resolve(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else ROOT / value


def _remote_command(
    host: str,
    remote_root: str,
    command: list[str],
) -> list[str]:
    invocation = f"cd {shlex.quote(remote_root)} && {shlex.join(command)}"
    return ["ssh", host, invocation]


def _start_remote(
    *,
    host: str,
    remote_root: str,
    command: list[str],
    log_path: Path,
) -> tuple[subprocess.Popen[bytes], Any]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    stream = log_path.open("ab")
    process = subprocess.Popen(
        _remote_command(host, remote_root, command),
        stdout=stream,
        stderr=subprocess.STDOUT,
    )
    return process, stream


def _sync_island(
    *,
    island_name: str,
    host: str,
    remote_root: str,
    mappings: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    results = []
    for mapping in mappings:
        remote_path = str(Path(remote_root) / mapping["remote"])
        destination = _resolve(
            mapping["controller"].format(island=island_name)
        )
        destination.mkdir(parents=True, exist_ok=True)
        include_patterns = tuple(mapping.get("include", ()))
        command = [
            "rsync",
            "--archive",
            "--partial",
            "--delay-updates",
            "--exclude=.*",
        ]
        for pattern in include_patterns:
            command.extend(("--include", str(pattern)))
        if include_patterns:
            command.extend(("--exclude", "*"))
        command.extend(
            (
                f"{host}:{remote_path}/",
                f"{destination}/",
            )
        )
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
        )
        results.append(
            {
                "remote": remote_path,
                "controller": str(destination),
                "returncode": completed.returncode,
                "stderr": completed.stderr.strip(),
            }
        )
    return results


def _sync_all(
    deployment: dict[str, Any],
    *,
    phase: str,
) -> dict[str, list[dict[str, Any]]]:
    remote_root = str(deployment["remote_project_directory"])
    mappings = [
        mapping
        for mapping in deployment["artifact_collection"]["paths"]
        if phase in mapping.get("phases", (phase,))
    ]
    islands = deployment["islands"]
    with ThreadPoolExecutor(max_workers=len(islands)) as executor:
        futures = {
            island_name: executor.submit(
                _sync_island,
                island_name=island_name,
                host=str(island["host"]),
                remote_root=remote_root,
                mappings=[
                    mapping
                    for mapping in mappings
                    if island_name
                    in mapping.get("islands", tuple(islands))
                ],
            )
            for island_name, island in islands.items()
        }
        return {
            island_name: future.result()
            for island_name, future in futures.items()
        }


def _write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    path.write_text(json.dumps(manifest, indent=2) + "\n")


def _wait_and_retain(
    *,
    processes: dict[str, subprocess.Popen[bytes]],
    deployment: dict[str, Any],
    manifest: dict[str, Any],
    manifest_path: Path,
    phase: str,
) -> dict[str, int]:
    interval = float(
        deployment["artifact_collection"]["interval_seconds"]
    )
    while any(process.poll() is None for process in processes.values()):
        started = time.monotonic()
        sync = _sync_all(deployment, phase=phase)
        manifest["syncs"].append(
            {
                "phase": phase,
                "time": datetime.now(timezone.utc).isoformat(),
                "islands": sync,
            }
        )
        _write_manifest(manifest_path, manifest)
        remaining = interval - (time.monotonic() - started)
        if remaining > 0:
            time.sleep(remaining)
    sync = _sync_all(deployment, phase=phase)
    manifest["syncs"].append(
        {
            "phase": f"{phase}_final",
            "time": datetime.now(timezone.utc).isoformat(),
            "islands": sync,
        }
    )
    _write_manifest(manifest_path, manifest)
    return {
        island_name: int(process.wait())
        for island_name, process in processes.items()
    }


def _completed_phase(
    *,
    phase: str,
    processes: dict[str, subprocess.Popen[bytes]],
    deployment: dict[str, Any],
    manifest: dict[str, Any],
    manifest_path: Path,
) -> None:
    returncodes = _wait_and_retain(
        processes=processes,
        deployment=deployment,
        manifest=manifest,
        manifest_path=manifest_path,
        phase=phase,
    )
    manifest["phases"][phase] = returncodes
    failed = {
        island: returncode
        for island, returncode in returncodes.items()
        if returncode != 0
    }
    if failed:
        raise subprocess.CalledProcessError(
            next(iter(failed.values())),
            f"remote {phase}: {failed}",
        )


__all__ = [
    "_completed_phase",
    "_start_remote",
    "_sync_all",
    "_write_manifest",
]
