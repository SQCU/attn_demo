"""Canonical digests for explicit immutable artifact products."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import NamedTuple

import torch

from .dataset_service import cpu_tensor_byte_view, valid_sha256_identity


_IMMUTABLE_TENSOR_DIGEST_CHUNK_BYTES = 8 * 1024 * 1024


def _unique_json_object(
    members: list[tuple[str, object]],
) -> dict[str, object]:
    result: dict[str, object] = {}
    for name, value in members:
        match name in result:
            case True:
                raise ValueError(
                    f"immutable artifact JSON repeats member {name!r}"
                )
            case False:
                result[name] = value
    return result


def _unsupported_json_constant(value: str) -> None:
    raise ValueError(
        f"immutable artifact JSON contains non-JSON constant {value!r}"
    )


def strict_immutable_artifact_json_loads(payload: bytes | str) -> object:
    """Decode strict JSON while refusing duplicate names and non-JSON atoms."""

    return json.loads(
        payload,
        object_pairs_hook=_unique_json_object,
        parse_constant=_unsupported_json_constant,
    )


class FrozenEpsilonZTCModelAuthority(NamedTuple):
    """Exact code, checkpoint, and resolved model identities of one producer."""

    producer_revision: str
    checkpoint_sha256: str
    training_contract_sha256: str
    model_configuration_sha256: str


def frozen_epsilon_ztc_model_authority_from_mapping(
    values: Mapping[str, object],
) -> FrozenEpsilonZTCModelAuthority:
    """Parse the one strict model-authority product shared by frozen artifacts."""

    match values:
        case {
            "producer_revision": str() as producer_revision,
            "checkpoint_sha256": str() as checkpoint_sha256,
            "training_contract_sha256": str() as training_contract_sha256,
            "model_configuration_sha256": str() as model_configuration_sha256,
            **remaining,
        }:
            match tuple(remaining):
                case () if (
                    len(producer_revision) in (40, 64)
                    and all(
                        character in "0123456789abcdef"
                        for character in producer_revision
                    )
                    and valid_sha256_identity(checkpoint_sha256)
                    and valid_sha256_identity(training_contract_sha256)
                    and valid_sha256_identity(model_configuration_sha256)
                ):
                    return FrozenEpsilonZTCModelAuthority(
                        producer_revision,
                        checkpoint_sha256,
                        training_contract_sha256,
                        model_configuration_sha256,
                    )
    raise TypeError(f"unsupported frozen epsilon-ZTC model authority {values!r}")


def canonical_json_sha256(values: object) -> str:
    """Hash one exact JSON product with mapping order removed."""

    payload = json.dumps(
        values,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _immutable_source_member_semantic_authority(value: object) -> object:
    """Remove dataset-service transport from immutable source semantics."""

    match value:
        case Mapping() as values:
            return {
                key: _immutable_source_member_semantic_authority(member)
                for key, member in values.items()
                if key not in ("discovery", "donor_discovery")
            }
        case list() as values:
            return [
                _immutable_source_member_semantic_authority(member)
                for member in values
            ]
        case tuple() as values:
            return tuple(
                _immutable_source_member_semantic_authority(member)
                for member in values
            )
        case literal:
            return literal


def immutable_source_member_authority_sha256(
    values: Mapping[str, object],
) -> str:
    """Hash source semantics without replica-discovery deployment operands."""

    return canonical_json_sha256(
        _immutable_source_member_semantic_authority(values)
    )


def _update_tensor_payload_digest(
    digest,
    tensor: torch.Tensor,
) -> None:
    match tensor.layout, tensor.is_contiguous():
        case torch.strided, True:
            pass
        case _:
            raise ValueError(
                "canonical immutable tensor products require contiguous "
                "strided tensor members"
            )
    byte_values = tensor.detach().reshape(-1).view(torch.uint8)
    byte_count = byte_values.shape[0]
    digest.update(b"bytes\0")
    digest.update(byte_count.to_bytes(8, "big"))
    match byte_values.device.type:
        case "cpu":
            for begin in range(
                0,
                byte_count,
                _IMMUTABLE_TENSOR_DIGEST_CHUNK_BYTES,
            ):
                digest.update(
                    cpu_tensor_byte_view(
                        byte_values[
                            begin : begin
                            + _IMMUTABLE_TENSOR_DIGEST_CHUNK_BYTES
                        ]
                    ).view
                )
        case "cuda":
            destination = torch.empty(
                min(byte_count, _IMMUTABLE_TENSOR_DIGEST_CHUNK_BYTES),
                dtype=torch.uint8,
                device="cpu",
                pin_memory=True,
            )
            stream = torch.cuda.current_stream(byte_values.device)
            for begin in range(
                0,
                byte_count,
                _IMMUTABLE_TENSOR_DIGEST_CHUNK_BYTES,
            ):
                count = min(
                    _IMMUTABLE_TENSOR_DIGEST_CHUNK_BYTES,
                    byte_count - begin,
                )
                retained = destination[:count]
                retained.copy_(
                    byte_values[begin : begin + count],
                    non_blocking=True,
                )
                stream.synchronize()
                digest.update(cpu_tensor_byte_view(retained).view)
        case _:
            for begin in range(
                0,
                byte_count,
                _IMMUTABLE_TENSOR_DIGEST_CHUNK_BYTES,
            ):
                retained = byte_values[
                    begin : begin + _IMMUTABLE_TENSOR_DIGEST_CHUNK_BYTES
                ].to(device="cpu")
                digest.update(cpu_tensor_byte_view(retained).view)


def _update_immutable_product_digest(digest, value: object) -> None:
    match value:
        case torch.Tensor() as tensor:
            digest.update(b"tuple\0")
            _update_immutable_product_digest(digest, "builtins.tuple")
            _update_immutable_product_digest(digest, 4)
            _update_immutable_product_digest(digest, "tensor_v1")
            _update_immutable_product_digest(digest, str(tensor.dtype))
            _update_immutable_product_digest(
                digest,
                tuple(int(dimension) for dimension in tensor.shape),
            )
            _update_tensor_payload_digest(digest, tensor)
        case bytes() as payload:
            digest.update(b"bytes\0")
            digest.update(len(payload).to_bytes(8, "big"))
            digest.update(payload)
        case str() as text:
            payload = text.encode("utf-8")
            digest.update(b"str\0")
            digest.update(len(payload).to_bytes(8, "big"))
            digest.update(payload)
        case bool() as flag:
            digest.update(b"bool\0" + (b"1" if flag else b"0"))
        case int() as integer:
            payload = str(integer).encode("ascii")
            digest.update(b"int\0")
            digest.update(len(payload).to_bytes(8, "big"))
            digest.update(payload)
        case float() as number:
            payload = number.hex().encode("ascii")
            digest.update(b"float_hex\0")
            digest.update(len(payload).to_bytes(8, "big"))
            digest.update(payload)
        case tuple() as product:
            product_type = (
                f"{type(product).__module__}.{type(product).__qualname__}"
            )
            digest.update(b"tuple\0")
            _update_immutable_product_digest(digest, product_type)
            _update_immutable_product_digest(digest, len(product))
            for member in product:
                _update_immutable_product_digest(digest, member)
        case unsupported:
            raise TypeError(
                "canonical immutable products contain only tensors, scalar "
                f"atoms, and tuples, got {unsupported!r}"
            )


def canonical_immutable_tensor_product_sha256(product: tuple) -> str:
    """Hash a NamedTuple/tensor product without inferred serialization."""

    digest = hashlib.sha256()
    _update_immutable_product_digest(digest, product)
    return digest.hexdigest()


__all__ = [
    "FrozenEpsilonZTCModelAuthority",
    "canonical_immutable_tensor_product_sha256",
    "canonical_json_sha256",
    "frozen_epsilon_ztc_model_authority_from_mapping",
    "immutable_source_member_authority_sha256",
    "strict_immutable_artifact_json_loads",
]
