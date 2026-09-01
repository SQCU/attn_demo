"""Source-neutral immutable interval identity and canonical product hashing."""

from __future__ import annotations

import hashlib
from typing import NamedTuple

import torch


class ImmutableSourceIntervalIdentity(NamedTuple):
    """One source interval inside one content-addressed dataset revision."""

    dataset_identity: str
    dataset_digest: str
    source_identity: int
    interval_identity: str


class ImmutableCoefficientDocumentAuthority(NamedTuple):
    """Source intervals bound to one coefficient-document functional."""

    source_intervals: tuple[ImmutableSourceIntervalIdentity, ...]
    basis_functional_configuration_sha256: str
    complete_layout_topology_sha256: str


def _update_canonical_product_digest(digest, value) -> None:
    match value:
        case torch.Tensor() as tensor:
            canonical = tensor.detach().to(device="cpu").contiguous()
            payload = canonical.view(torch.uint8).numpy().tobytes(order="C")
            _update_canonical_product_digest(
                digest,
                (
                    "tensor_v1",
                    str(canonical.dtype),
                    tuple(int(dimension) for dimension in canonical.shape),
                    payload,
                ),
            )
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
            _update_canonical_product_digest(digest, product_type)
            _update_canonical_product_digest(digest, len(product))
            for member in product:
                _update_canonical_product_digest(digest, member)
        case unsupported:
            raise TypeError(
                "canonical immutable products contain only tensors, scalar "
                f"atoms, and tuples, got {unsupported!r}"
            )


def canonical_immutable_tensor_product_sha256(product: tuple) -> str:
    """Hash one explicit immutable tensor product without mapping authority.

    Float atoms use their exact hexadecimal representation. Tensor atoms bind
    dtype, shape, and contiguous value bytes. Named tuples retain their exact
    type identity; plain tuples remain explicit labeled products. Mappings,
    callbacks, mutable containers, and implicit object serialization are not
    admitted.
    """

    digest = hashlib.sha256()
    _update_canonical_product_digest(digest, product)
    return digest.hexdigest()


__all__ = [
    "ImmutableCoefficientDocumentAuthority",
    "ImmutableSourceIntervalIdentity",
    "canonical_immutable_tensor_product_sha256",
]
