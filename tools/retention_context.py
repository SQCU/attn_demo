"""Receipt authority consumed at accelerator work-function boundaries."""

from __future__ import annotations

from pathlib import Path
import re
from collections.abc import Mapping
from typing import NamedTuple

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


__all__ = [
    "RETENTION_CONTRACT_SCHEMA",
    "RetentionContract",
    "retention_contract_from_mapping",
    "retention_contract_mapping",
]
