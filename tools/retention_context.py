"""Receipt authority consumed at accelerator work-function boundaries."""

from __future__ import annotations

import os
from pathlib import Path
import re
from collections.abc import Mapping
from typing import NamedTuple

from src.literal_json import literal_json_loads


ROOT = Path(__file__).resolve().parents[1]
RETENTION_CONTRACT_SCHEMA = "attn-demo.retention-contract/v2"


class RetentionContract(NamedTuple):
    invocation_sha256: str
    job_directory: Path
    source_revision: str


def _repository_relative_job_directory(reference: str) -> Path:
    path = Path(reference)
    match (
        path.is_absolute(),
        ".." in path.parts,
        path.parts[:2],
        len(path.parts) > 2,
    ):
        case (False, False, ("runs", "remote_experiments"), True):
            return path
        case _:
            raise RuntimeError(
                "retention job directory is not a repository-relative "
                "runs/remote_experiments identity"
            )


def retention_contract_from_mapping(value: object) -> RetentionContract:
    """Parse the sole exact persisted retention-contract schema."""

    match value:
        case {
            "schema": RETENTION_CONTRACT_SCHEMA,
            "invocation_sha256": str() as invocation_sha256,
            "job_directory": str() as job_directory,
            "source_revision": str() as source_revision,
            **remaining,
        } if not remaining:
            pass
        case malformed:
            raise RuntimeError(
                f"accelerator retention contract is malformed: {malformed!r}"
            )
    match re.fullmatch(r"[0-9a-f]{64}", invocation_sha256):
        case re.Match():
            return RetentionContract(
                invocation_sha256,
                _repository_relative_job_directory(job_directory),
                source_revision,
            )
        case malformed:
            raise RuntimeError(
                f"accelerator retention contract is malformed: {malformed!r}"
            )


def retention_contract_mapping(
    contract: RetentionContract,
) -> Mapping[str, object]:
    """Serialize the one persisted retention-contract product."""

    return {
        "schema": RETENTION_CONTRACT_SCHEMA,
        "invocation_sha256": contract.invocation_sha256,
        "job_directory": contract.job_directory.as_posix(),
        "source_revision": contract.source_revision,
    }


def require_retention_invocation() -> RetentionContract:
    match (
        os.environ.get("ATTN_DEMO_RETENTION_INVOCATION"),
        os.environ.get("ATTN_DEMO_RETENTION_JOB_DIRECTORY"),
    ):
        case (str() as invocation_sha256, str() as job_reference):
            pass
        case _:
            raise RuntimeError(
                "accelerator work must be launched through the MacBook "
                "receipt controller"
            )
    match re.fullmatch(r"[0-9a-f]{64}", invocation_sha256):
        case None:
            raise RuntimeError("retention invocation identity is malformed")
        case _:
            pass
    job_directory = _repository_relative_job_directory(job_reference)
    contract_path = ROOT / job_directory / "retention_contract.json"
    match contract_path.is_file():
        case True:
            contract = literal_json_loads(contract_path.read_text())
        case False:
            raise RuntimeError(
                "accelerator work has no controller-issued retention contract"
            )
    retained = retention_contract_from_mapping(contract)
    match (
        retained.invocation_sha256 == invocation_sha256,
        retained.job_directory == job_directory,
    ):
        case (True, True):
            pass
        case binding:
            raise RuntimeError(
                f"accelerator retention contract is not this invocation: {binding!r}"
            )
    return retained


__all__ = [
    "RETENTION_CONTRACT_SCHEMA",
    "RetentionContract",
    "retention_contract_from_mapping",
    "retention_contract_mapping",
    "require_retention_invocation",
]
