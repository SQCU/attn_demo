"""Remote experiment launch, synchronization, and evidence retention."""

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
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
        command = ["rsync", "--archive", "--partial", "--exclude=.*"]
        transfer_mode = str(mapping.get("transfer_mode", "streaming"))
        if transfer_mode == "streaming":
            command.extend(("--append-verify", "--inplace"))
        else:
            command.append("--delay-updates")
        for pattern in include_patterns:
            command.extend(("--include", str(pattern)))
            if not str(pattern).endswith(".streaming"):
                command.extend(("--include", f"{pattern}.streaming"))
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


class ArtifactCollector:
    """Coalesce controller pulls without joining them to remote work."""

    def __init__(
        self,
        *,
        deployment: dict[str, Any],
        manifest: dict[str, Any],
        manifest_path: Path,
    ) -> None:
        self.deployment = deployment
        self.manifest = manifest
        self.manifest_path = manifest_path
        self.executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="artifact-retention",
        )
        self.future: Future[dict[str, list[dict[str, Any]]]] | None = None
        self.active_phase: str | None = None
        self.pending_phases: deque[str] = deque()

    def _start(self, phase: str) -> None:
        self.active_phase = phase
        self.future = self.executor.submit(
            _sync_all,
            self.deployment,
            phase=phase,
        )

    def _record_finished(self) -> None:
        if self.future is None or self.active_phase is None:
            return
        sync = self.future.result()
        self.manifest["syncs"].append(
            {
                "phase": self.active_phase,
                "time": datetime.now(timezone.utc).isoformat(),
                "islands": sync,
            }
        )
        _write_manifest(self.manifest_path, self.manifest)
        self.future = None
        self.active_phase = None

    def poll(self) -> None:
        if self.future is not None and self.future.done():
            self._record_finished()
        if self.future is None and self.pending_phases:
            self._start(self.pending_phases.popleft())

    def request(self, phase: str) -> None:
        self.poll()
        if phase == self.active_phase or phase in self.pending_phases:
            return
        if self.future is None:
            self._start(phase)
        else:
            self.pending_phases.append(phase)

    def finish(self) -> None:
        while self.future is not None or self.pending_phases:
            if self.future is not None:
                self._record_finished()
            if self.pending_phases:
                self._start(self.pending_phases.popleft())
        self.executor.shutdown(wait=True)


def _wait_and_retain(
    *,
    processes: dict[str, subprocess.Popen[bytes]],
    deployment: dict[str, Any],
    manifest: dict[str, Any],
    manifest_path: Path,
    phase: str,
    collector: ArtifactCollector,
    on_island_complete=None,
) -> dict[str, int]:
    interval = float(
        deployment["artifact_collection"]["interval_seconds"]
    )
    completed: dict[str, int] = {}
    next_sync = time.monotonic()
    while len(completed) != len(processes):
        collector.poll()
        now = time.monotonic()
        if now >= next_sync:
            collector.request(phase)
            next_sync = now + interval
        for island_name, process in processes.items():
            if island_name in completed:
                continue
            returncode = process.poll()
            if returncode is None:
                continue
            completed[island_name] = int(returncode)
            if on_island_complete is not None:
                on_island_complete(island_name, int(returncode))
        if len(completed) != len(processes):
            time.sleep(min(0.25, interval))
    collector.request(phase)
    return completed


def _completed_phase(
    *,
    phase: str,
    processes: dict[str, subprocess.Popen[bytes]],
    deployment: dict[str, Any],
    manifest: dict[str, Any],
    manifest_path: Path,
    collector: ArtifactCollector,
    on_island_complete=None,
) -> None:
    returncodes = _wait_and_retain(
        processes=processes,
        deployment=deployment,
        manifest=manifest,
        manifest_path=manifest_path,
        phase=phase,
        collector=collector,
        on_island_complete=on_island_complete,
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
    "ArtifactCollector",
    "_completed_phase",
    "_start_remote",
    "_sync_all",
    "_write_manifest",
]
