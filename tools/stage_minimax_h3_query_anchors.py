#!/usr/bin/env python3
"""Mirror the manifest-admitted H3 anchor population to every Gemma host."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from functools import partial
from itertools import groupby
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess
import sys
import tempfile
import time
from typing import Any, Mapping, NamedTuple, Sequence

import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.minimax_h3_campaign_artifacts import (  # noqa: E402
    admit_campaign_manifest,
)


RSYNC_ARGUMENTS = (
    "--archive",
    "--partial",
    "--protect-args",
    "--checksum",
    "--delete",
    "--delete-delay",
)
HOST_PATTERN = re.compile(r"^[A-Za-z0-9._-]+$")
REMOTE_PREPARE_PROGRAM = """
from pathlib import Path
import sys

target = Path(sys.argv[1])
if not target.is_absolute() or ".." in target.parts or target.name != "anchors":
    raise SystemExit(f"unsafe configured anchor deletion target: {target}")
resolved_parent = target.parent.resolve(strict=True)
if resolved_parent.as_posix() != target.parent.as_posix():
    raise SystemExit(
        f"configured anchor parent resolves elsewhere: {target.parent} -> {resolved_parent}"
    )
target.mkdir(exist_ok=True)
resolved = target.resolve(strict=True)
if (
    target.is_symlink()
    or resolved.as_posix() != target.as_posix()
    or resolved == Path("/")
    or resolved.name != "anchors"
    or len(resolved.parts) < 3
):
    raise SystemExit(f"unsafe resolved anchor deletion target: {resolved}")
print(resolved)
""".strip()
REMOTE_VERIFY_PROGRAM = """
import hashlib
import json
from pathlib import Path, PurePosixPath
import sys

def fail(message, **context):
    print(json.dumps({"error": message, **context}, sort_keys=True))
    raise SystemExit(2)

root = Path(sys.argv[1]).resolve(strict=True)
if root == Path("/") or root.name != "anchors" or len(root.parts) < 3:
    fail("unsafe resolved verification root", root=str(root))
expected = json.load(sys.stdin)
if not isinstance(expected, list):
    fail("anchor inventory is not a list")
expected_paths = []
for ordinal, row in enumerate(expected):
    if not isinstance(row, dict) or set(row) != {"path", "sha256", "bytes"}:
        fail("anchor inventory row has the wrong shape", ordinal=ordinal)
    relative = PurePosixPath(str(row["path"]))
    if relative.is_absolute() or ".." in relative.parts or relative.as_posix() != row["path"]:
        fail("anchor inventory path is unsafe", ordinal=ordinal, path=str(row["path"]))
    expected_paths.append(relative.as_posix())
actual_paths = []
for path in root.rglob("*"):
    if path.is_symlink():
        fail("remote anchor tree contains a symlink", path=str(path))
    if path.is_file():
        actual_paths.append(path.relative_to(root).as_posix())
    elif not path.is_dir():
        fail("remote anchor tree contains a special file", path=str(path))
expected_set = set(expected_paths)
actual_set = set(actual_paths)
if len(expected_set) != len(expected_paths) or actual_set != expected_set:
    fail(
        "remote anchor path population differs",
        expected_count=len(expected_paths),
        actual_count=len(actual_paths),
        missing=sorted(expected_set - actual_set)[:20],
        unexpected=sorted(actual_set - expected_set)[:20],
    )
inventory_digest = hashlib.sha256()
total_bytes = 0
for row in expected:
    relative = str(row["path"])
    path = root / PurePosixPath(relative)
    byte_count = path.stat().st_size
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while content := stream.read(8 << 20):
            digest.update(content)
    observed_sha256 = digest.hexdigest()
    if byte_count != row["bytes"] or observed_sha256 != row["sha256"]:
        fail(
            "remote anchor content differs",
            path=relative,
            expected_bytes=row["bytes"],
            actual_bytes=byte_count,
            expected_sha256=row["sha256"],
            actual_sha256=observed_sha256,
        )
    total_bytes += byte_count
    inventory_digest.update(
        f"{relative}\\0{observed_sha256}\\0{byte_count}\\n".encode("utf-8")
    )
print(json.dumps({
    "file_count": len(expected_paths),
    "bytes": total_bytes,
    "inventory_sha256": inventory_digest.hexdigest(),
}, sort_keys=True, separators=(",", ":")))
""".strip()


class HostStage(NamedTuple):
    host: str
    configured_anchor_root: str
    ssh_arguments: tuple[str, ...]


class AnchorFile(NamedTuple):
    path: str
    sha256: str
    bytes: int


class StageResult(NamedTuple):
    host: str
    configured_anchor_root: str
    resolved_anchor_root: str
    started_at: str
    completed_at: str
    prepare_returncode: int
    prepare_stdout: str
    prepare_stderr: str
    rsync_returncode: int
    rsync_stdout: str
    rsync_stderr: str
    verify_returncode: int
    verify_stdout: str
    verify_stderr: str
    remote_file_count: int | None
    remote_bytes: int | None
    remote_inventory_sha256: str


def _path(value: str | Path, base: Path = ROOT) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else base / path


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise RuntimeError(f"JSON document is not an object: {path}")
    return value


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while content := stream.read(8 << 20):
            digest.update(content)
    return digest.hexdigest()


def _configured_anchor_root(value: object) -> str:
    text = str(value)
    root = PurePosixPath(text)
    target = root / "anchors"
    if (
        not root.is_absolute()
        or ".." in root.parts
        or root.as_posix() != text
        or target == PurePosixPath("/")
        or target.name != "anchors"
        or len(target.parts) < 3
    ):
        raise RuntimeError(f"unsafe configured remote anchor root: {text}")
    return target.as_posix()


def _host_key(replica: Mapping[str, Any]) -> str:
    return str(replica["host"])


def _host_stages(receipt: Mapping[str, Any]) -> tuple[HostStage, ...]:
    if receipt.get("format") != "minimax_h3_gemma4_pool_receipt/v1":
        raise RuntimeError("pool receipt has the wrong format")
    replicas_value = receipt.get("replicas")
    if not isinstance(replicas_value, list) or not replicas_value:
        raise RuntimeError("pool receipt has no replicas")
    if not all(isinstance(value, Mapping) for value in replicas_value):
        raise RuntimeError("pool receipt replica inventory is malformed")
    replicas = tuple(replicas_value)
    names = tuple(str(replica.get("name", "")) for replica in replicas)
    if len(set(names)) != len(names) or any(not name for name in names):
        raise RuntimeError("pool receipt replica names are not unique")
    stages: list[HostStage] = []
    grouped = groupby(sorted(replicas, key=_host_key), key=_host_key)
    for host, values in grouped:
        rows = tuple(values)
        if not HOST_PATTERN.fullmatch(host):
            raise RuntimeError(f"unsafe SSH host in pool receipt: {host}")
        roots = {
            _configured_anchor_root(row.get("remote_anchor_root")) for row in rows
        }
        ssh_programs = {
            tuple(str(value) for value in row.get("ssh_arguments", ()))
            for row in rows
        }
        if len(roots) != 1 or len(ssh_programs) != 1:
            raise RuntimeError(
                f"replicas on {host} disagree about anchor staging"
            )
        if any(row.get("continuous_capable") is not True for row in rows):
            raise RuntimeError(f"host has an unadmitted replica: {host}")
        stages.append(HostStage(host, roots.pop(), ssh_programs.pop()))
    return tuple(stages)


def _anchor_inventory(
    span_paths: Sequence[Path], artifact_root: Path, expected_spans: int
) -> tuple[tuple[AnchorFile, ...], Mapping[str, Any]]:
    anchor_root = artifact_root / "anchors"
    anchors: list[AnchorFile] = []
    seen: set[str] = set()
    span_rows = 0
    for span_path in span_paths:
        parquet = pq.ParquetFile(span_path)
        for batch in parquet.iter_batches(
            batch_size=1024,
            columns=("span_id", "anchor_paths", "anchor_sha256"),
        ):
            for row in batch.to_pylist():
                span_rows += 1
                paths = row.get("anchor_paths")
                hashes = row.get("anchor_sha256")
                if (
                    not isinstance(paths, list)
                    or not isinstance(hashes, list)
                    or len(paths) != 3
                    or len(hashes) != 3
                    or not all(isinstance(value, str) for value in (*paths, *hashes))
                ):
                    raise RuntimeError(
                        f"span has malformed anchor coordinates: {row.get('span_id')}"
                    )
                for path_text, expected_sha256 in zip(paths, hashes, strict=True):
                    relative = PurePosixPath(path_text)
                    if (
                        relative.is_absolute()
                        or ".." in relative.parts
                        or relative.as_posix() != path_text
                        or len(relative.parts) < 4
                        or relative.parts[0] != "anchors"
                        or relative.suffix.casefold() != ".jpg"
                    ):
                        raise RuntimeError(f"unsafe anchor path: {path_text}")
                    remote_relative = PurePosixPath(*relative.parts[1:]).as_posix()
                    if remote_relative in seen:
                        raise RuntimeError(f"duplicate anchor path: {path_text}")
                    seen.add(remote_relative)
                    if (
                        len(expected_sha256) != 64
                        or any(value not in "0123456789abcdef" for value in expected_sha256)
                    ):
                        raise RuntimeError(f"invalid anchor digest: {path_text}")
                    absolute = artifact_root.joinpath(*relative.parts)
                    if not absolute.is_file() or absolute.is_symlink():
                        raise RuntimeError(f"anchor is absent or not regular: {absolute}")
                    byte_count = absolute.stat().st_size
                    observed_sha256 = _sha256_file(absolute)
                    if observed_sha256 != expected_sha256:
                        raise RuntimeError(f"anchor digest mismatch: {absolute}")
                    anchors.append(
                        AnchorFile(remote_relative, observed_sha256, byte_count)
                    )
    expected_count = expected_spans * 3
    if span_rows != expected_spans or len(anchors) != expected_count:
        raise RuntimeError(
            f"anchor population mismatch: spans={span_rows}/{expected_spans}, "
            f"anchors={len(anchors)}/{expected_count}"
        )
    actual: set[str] = set()
    for path in anchor_root.rglob("*"):
        if path.is_symlink():
            raise RuntimeError(f"local anchor tree contains a symlink: {path}")
        if path.is_file():
            actual.add(path.relative_to(anchor_root).as_posix())
        elif not path.is_dir():
            raise RuntimeError(f"local anchor tree contains a special file: {path}")
    if actual != seen:
        raise RuntimeError(
            "local anchor path population differs: "
            f"missing={sorted(seen - actual)[:20]}, "
            f"unexpected={sorted(actual - seen)[:20]}"
        )
    digest = hashlib.sha256()
    for anchor in anchors:
        digest.update(
            f"{anchor.path}\0{anchor.sha256}\0{anchor.bytes}\n".encode("utf-8")
        )
    return tuple(anchors), {
        "file_count": len(anchors),
        "bytes": sum(anchor.bytes for anchor in anchors),
        "inventory_sha256": digest.hexdigest(),
    }


def _link_mirror(
    inventory: Sequence[AnchorFile], anchor_root: Path, mirror: Path
) -> None:
    for anchor in inventory:
        source = anchor_root.joinpath(*PurePosixPath(anchor.path).parts)
        destination = mirror.joinpath(*PurePosixPath(anchor.path).parts)
        destination.parent.mkdir(parents=True, exist_ok=True)
        os.link(source, destination)


def _stage_host(
    mirror: Path,
    inventory_json: str,
    expected_summary: Mapping[str, Any],
    stage: HostStage,
) -> StageResult:
    started = datetime.now(timezone.utc)
    prepare = subprocess.run(
        (
            "ssh",
            *stage.ssh_arguments,
            stage.host,
            shlex.join(
                ("python3", "-c", REMOTE_PREPARE_PROGRAM, stage.configured_anchor_root)
            ),
        ),
        capture_output=True,
        text=True,
    )
    prepare_returncode = int(prepare.returncode)
    resolved = prepare.stdout.strip() if prepare_returncode == 0 else ""
    try:
        resolved_path = PurePosixPath(resolved)
        resolved_safe = (
            resolved_path.is_absolute()
            and resolved_path.name == "anchors"
            and len(resolved_path.parts) >= 3
            and ".." not in resolved_path.parts
            and resolved_path.as_posix() == resolved
            and resolved == stage.configured_anchor_root
        )
    except (TypeError, ValueError):
        resolved_safe = False
    prepare_stderr = prepare.stderr
    if prepare_returncode == 0 and not resolved_safe:
        prepare_returncode = 65
        prepare_stderr += f"unsafe remote resolved anchor root: {resolved!r}\n"
    if prepare_returncode == 0:
        transfer = subprocess.run(
            (
                "rsync",
                *RSYNC_ARGUMENTS,
                "-e",
                shlex.join(("ssh", *stage.ssh_arguments)),
                "--",
                f"{mirror}/",
                f"{stage.host}:{resolved}/",
            ),
            capture_output=True,
            text=True,
        )
        rsync_returncode = int(transfer.returncode)
        rsync_stdout = transfer.stdout
        rsync_stderr = transfer.stderr
    else:
        rsync_returncode = 125
        rsync_stdout = ""
        rsync_stderr = "rsync skipped because remote target admission failed"
    if rsync_returncode == 0:
        verify = subprocess.run(
            (
                "ssh",
                *stage.ssh_arguments,
                stage.host,
                shlex.join(("python3", "-c", REMOTE_VERIFY_PROGRAM, resolved)),
            ),
            input=inventory_json,
            capture_output=True,
            text=True,
        )
        verify_returncode = int(verify.returncode)
        verify_stdout = verify.stdout
        verify_stderr = verify.stderr
    else:
        verify_returncode = 125
        verify_stdout = ""
        verify_stderr = "verification skipped because rsync failed"
    remote_file_count: int | None = None
    remote_bytes: int | None = None
    remote_inventory_sha256 = ""
    if verify_returncode == 0:
        try:
            observed = json.loads(verify_stdout)
            remote_file_count = int(observed["file_count"])
            remote_bytes = int(observed["bytes"])
            remote_inventory_sha256 = str(observed["inventory_sha256"])
            if (
                remote_file_count != expected_summary["file_count"]
                or remote_bytes != expected_summary["bytes"]
                or remote_inventory_sha256 != expected_summary["inventory_sha256"]
            ):
                raise ValueError("remote summary differs from local inventory")
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            verify_returncode = 65
            verify_stderr += f"invalid remote verification summary: {error}\n"
    completed = datetime.now(timezone.utc)
    return StageResult(
        host=stage.host,
        configured_anchor_root=stage.configured_anchor_root,
        resolved_anchor_root=resolved,
        started_at=started.isoformat(),
        completed_at=completed.isoformat(),
        prepare_returncode=prepare_returncode,
        prepare_stdout=prepare.stdout,
        prepare_stderr=prepare_stderr,
        rsync_returncode=rsync_returncode,
        rsync_stdout=rsync_stdout,
        rsync_stderr=rsync_stderr,
        verify_returncode=verify_returncode,
        verify_stdout=verify_stdout,
        verify_stderr=verify_stderr,
        remote_file_count=remote_file_count,
        remote_bytes=remote_bytes,
        remote_inventory_sha256=remote_inventory_sha256,
    )


def _atomic_json(destination: Path, payload: Mapping[str, Any]) -> bool:
    destination.parent.mkdir(parents=True, exist_ok=True)
    content = (json.dumps(dict(payload), indent=2) + "\n").encode("utf-8")
    if destination.exists():
        if destination.read_bytes() != content:
            raise RuntimeError(f"immutable receipt collision: {destination}")
        return False
    temporary = destination.with_name(
        f".{destination.name}.{os.getpid()}.{time.time_ns()}.tmp"
    )
    with temporary.open("xb") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.link(temporary, destination)
    except FileExistsError:
        if destination.read_bytes() != content:
            raise RuntimeError(f"concurrent receipt collision: {destination}")
        return False
    finally:
        temporary.unlink()
    directory = os.open(destination.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    return True


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--configuration", type=Path, required=True)
    arguments = parser.parse_args()
    started_at = datetime.now(timezone.utc)
    campaign_path = arguments.configuration.expanduser().resolve()
    campaign = _read_json(campaign_path)
    artifact_root = _path(str(campaign["artifact_root"]))
    admission = admit_campaign_manifest(
        campaign_path, campaign, artifact_root
    )
    manifest_path = admission.manifest_path
    receipt_path = _path(str(campaign["labeler"]["pool_receipt"]))
    pool_receipt = _read_json(receipt_path)
    stages = _host_stages(pool_receipt)
    inventory, inventory_summary = _anchor_inventory(
        admission.span_paths, artifact_root, admission.span_count
    )
    inventory_json = json.dumps(
        [anchor._asdict() for anchor in inventory],
        separators=(",", ":"),
    )
    anchor_root = artifact_root / "anchors"
    with tempfile.TemporaryDirectory(
        prefix=".h3-anchor-mirror-", dir=artifact_root
    ) as temporary:
        mirror = Path(temporary)
        _link_mirror(inventory, anchor_root, mirror)
        with ThreadPoolExecutor(max_workers=len(stages)) as executor:
            results = tuple(
                executor.map(
                    partial(
                        _stage_host,
                        mirror,
                        inventory_json,
                        inventory_summary,
                    ),
                    stages,
                )
            )
    completed_at = datetime.now(timezone.utc)
    builder_path = ROOT / "tools/build_minimax_h3_anime_query_pool.py"
    admission_path = ROOT / "codec/minimax_h3_campaign_artifacts.py"
    stager_path = Path(__file__).resolve()
    pool_sha256 = _sha256_file(receipt_path)
    identity = {
        "format": "minimax_h3_anchor_staging_identity/v2",
        "campaign_configuration": {
            "path": str(campaign_path),
            "sha256": admission.configuration_sha256,
        },
        "campaign_manifest": {
            "path": str(manifest_path),
            "sha256": admission.manifest_sha256,
            "builder_source_sha256": admission.builder_source_sha256,
            "schedule_identity_sha256": admission.schedule_identity_sha256,
            "schedule_part_inventory": dict(admission.schedule_part_inventory),
        },
        "pool_receipt": {
            "path": str(receipt_path),
            "receipt_id": pool_receipt["receipt_id"],
            "sha256": pool_sha256,
        },
        "source_programs": {
            "campaign_builder": {
                "path": str(builder_path),
                "sha256": admission.builder_source_sha256,
            },
            "current_builder": {
                "path": str(builder_path),
                "sha256": _sha256_file(builder_path),
            },
            "manifest_admission": {
                "path": str(admission_path),
                "sha256": _sha256_file(admission_path),
            },
            "stager": {"path": str(stager_path), "sha256": _sha256_file(stager_path)},
        },
        "anchor_inventory": dict(inventory_summary),
        "hosts": [stage._asdict() for stage in stages],
        "rsync_arguments": RSYNC_ARGUMENTS,
    }
    identity_sha256 = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    status = "PASS" if all(
        max(
            result.prepare_returncode,
            result.rsync_returncode,
            result.verify_returncode,
        ) == 0
        for result in results
    ) else "FAIL"
    evidence = {
        "identity_sha256": identity_sha256,
        "started_at": started_at.isoformat(),
        "completed_at": completed_at.isoformat(),
        "status": status,
        "hosts": [result._asdict() for result in results],
    }
    evidence_sha256 = hashlib.sha256(
        json.dumps(evidence, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    receipt_id = f"h3anchorstage-{identity_sha256[:16]}-{evidence_sha256[:16]}"
    receipt = {
        "format": "minimax_h3_anchor_staging_receipt/v2",
        "receipt_id": receipt_id,
        "status": status,
        "identity": identity,
        "identity_sha256": identity_sha256,
        "evidence": evidence,
        "evidence_sha256": evidence_sha256,
    }
    output = artifact_root / "receipts/anchor-staging" / f"{receipt_id}.json"
    published = _atomic_json(output, receipt)
    print(
        json.dumps(
            {
                "receipt": str(output),
                "receipt_id": receipt_id,
                "status": status,
                "published": published,
                "anchor_file_count": inventory_summary["file_count"],
                "anchor_bytes": inventory_summary["bytes"],
            },
            indent=2,
        )
    )
    raise SystemExit(
        max(
            max(
                result.prepare_returncode,
                result.rsync_returncode,
                result.verify_returncode,
            )
            for result in results
        )
    )


if __name__ == "__main__":
    main()
