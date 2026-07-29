"""Codex III analysis: Morton coefficients -> continuous VQ vectors.

Only the physical coefficient axis has a coarse-to-fine interpretation.  The
code axis is simply the serialization of one learned reversible coordinate
system.  Codex III uses the same vector width on both sides of its VQ:

    coefficients --A_theta--> vectors --one scalar VQ ID per vector.

``A_theta`` is an additive-coupling transform.  Its paired decoder holds the
same object and applies the algebraic inverse, so continuous full-rate
analysis/synthesis is exact for every parameter value—not merely after a loss
manages to make two unrelated networks agree.
"""

from collections import OrderedDict
import weakref

import torch

from .codex_iii_lifting import ReversibleCoefficientTransform


_MORTON_VALIDATION_CACHE_LIMIT = 256
_MORTON_VALIDATION_CACHE = OrderedDict()


def _morton_validation_signature(
    ordinals: torch.Tensor,
    starts: list[int],
    lengths: list[int],
) -> tuple | None:
    # Fake tensors used during compilation have no meaningful data pointer,
    # and inference tensors intentionally omit mutation version counters.
    # They take the graph-safe assertion path below instead of entering an
    # identity cache whose invalidation could not be proved.
    if torch.compiler.is_compiling() or ordinals.is_meta:
        return None
    try:
        version = ordinals._version
    except RuntimeError:
        return None
    return (
        version,
        ordinals.data_ptr(),
        ordinals.storage_offset(),
        tuple(ordinals.shape),
        ordinals.dtype,
        ordinals.device,
        tuple(int(value) for value in starts),
        tuple(int(value) for value in lengths),
    )


def _morton_validation_is_cached(
    ordinals: torch.Tensor,
    signature: tuple,
) -> bool:
    tensor_id = id(ordinals)
    cached = _MORTON_VALIDATION_CACHE.get(tensor_id)
    if (
        cached is None
        or cached[0]() is not ordinals
        or cached[1] != signature
    ):
        return False
    _MORTON_VALIDATION_CACHE.move_to_end(tensor_id)
    return True


def _cache_morton_validation(
    ordinals: torch.Tensor,
    signature: tuple,
) -> None:
    tensor_id = id(ordinals)

    def remove(reference, *, key=tensor_id):
        cached = _MORTON_VALIDATION_CACHE.get(key)
        if cached is not None and cached[0] is reference:
            _MORTON_VALIDATION_CACHE.pop(key, None)

    reference = weakref.ref(ordinals, remove)
    _MORTON_VALIDATION_CACHE[tensor_id] = (reference, signature)
    _MORTON_VALIDATION_CACHE.move_to_end(tensor_id)
    while len(_MORTON_VALIDATION_CACHE) > _MORTON_VALIDATION_CACHE_LIMIT:
        _MORTON_VALIDATION_CACHE.popitem(last=False)


def validate_morton_ordinals(
    ordinals: torch.Tensor,
    starts: list[int],
    lengths: list[int],
) -> None:
    """Require rank 0..N-1 for every Morton-serialized document."""
    if ordinals.ndim != 1:
        raise ValueError("coefficient ordinals must be one-dimensional")
    if torch.is_floating_point(ordinals) or ordinals.dtype == torch.bool:
        raise TypeError("Morton coefficient ranks must use an integer dtype")
    if len(starts) != len(lengths):
        raise ValueError("coefficient starts and lengths must have equal size")
    signature = _morton_validation_signature(ordinals, starts, lengths)
    if (
        signature is not None
        and _morton_validation_is_cached(ordinals, signature)
    ):
        return
    compiling = torch.compiler.is_compiling()
    for start, length in zip(starts, lengths):
        actual = ordinals[start : start + length]
        expected = torch.arange(
            length,
            dtype=actual.dtype,
            device=actual.device,
        )
        if actual.shape != expected.shape:
            raise ValueError(
                "each coefficient document must be supplied in increasing "
                "Morton-walk rank order"
            )
        if compiling:
            torch._assert_async(
                torch.all(actual == expected),
                "each coefficient document must be supplied in increasing "
                "Morton-walk rank order",
            )
        elif not torch.equal(actual, expected):
            raise ValueError(
                "each coefficient document must be supplied in increasing "
                "Morton-walk rank order"
            )
    if signature is not None:
        _cache_morton_validation(ordinals, signature)


class Encoder(torch.nn.Module):
    """Shared reversible analysis followed by ordinary vector serialization."""

    def __init__(self, spec, k: int):
        super().__init__()
        self.spec = spec
        self.feature = int(spec.width.brick)
        self.dimension = int(spec.codebook.dim)
        self.maximum_codes = int(spec.codebook.tokens)
        if self.feature % self.dimension:
            raise ValueError(
                "Codex III codebook.dim must divide the coefficient brick width"
            )
        self.vectors_per_coefficient = self.feature // self.dimension

        # Encoder and decoder depth both buy capacity in the one shared
        # reversible map. Every block participates in analysis and synthesis.
        depth = int(spec.depth.encoder) + int(spec.depth.decoder)
        self.transform = ReversibleCoefficientTransform(
            spec,
            k,
            depth=depth,
            gate_initialization=float(
                getattr(
                    spec.experiment,
                    "reversible_gate_initialization",
                    0.0,
                )
            ),
        )

    @staticmethod
    def _validate_ordinals(
        ordinals: torch.Tensor,
        sequence: int,
    ) -> None:
        validate_morton_ordinals(ordinals, [0], [sequence])

    def _validate_coefficients(
        self,
        coefficients: torch.Tensor,
        ordinals: torch.Tensor,
    ) -> None:
        if coefficients.ndim != 3:
            raise ValueError(
                "coefficient bricks must have shape "
                "[documents, Morton rank, brick]"
            )
        if coefficients.shape[1] == 0:
            raise ValueError("the Morton coefficient sequence cannot be empty")
        if coefficients.shape[-1] != self.feature:
            raise ValueError("coefficient brick width does not match the codec")
        self._validate_ordinals(ordinals, coefficients.shape[1])

    def total_codes(self, coefficient_count: int) -> int:
        if coefficient_count <= 0:
            raise ValueError("coefficient count must be positive")
        return coefficient_count * self.vectors_per_coefficient

    def coefficients(
        self,
        coefficients: torch.Tensor,
        ordinals: torch.Tensor,
    ) -> torch.Tensor:
        """Apply the learned reversible analysis in Morton coefficient space."""
        self._validate_coefficients(coefficients, ordinals)
        return self.transform(coefficients, ordinals)

    def all_vectors(
        self,
        coefficients: torch.Tensor,
        ordinals: torch.Tensor,
    ) -> torch.Tensor:
        """Serialize every continuous analysis coordinate as one VQ vector."""
        analyzed = self.coefficients(coefficients, ordinals)
        return analyzed.reshape(
            analyzed.shape[0],
            self.total_codes(analyzed.shape[1]),
            self.dimension,
        )

    def forward(
        self,
        coefficients: torch.Tensor,
        ordinals: torch.Tensor,
        *,
        code_count: int,
    ) -> torch.Tensor:
        vectors = self.all_vectors(coefficients, ordinals)
        capacity = min(self.maximum_codes, vectors.shape[1])
        if code_count <= 0 or code_count > capacity:
            raise ValueError(
                f"code_count must lie in [1, {capacity}] for this field"
            )
        return vectors[:, :code_count]
