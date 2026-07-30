"""Canonical one-token, variable-support sparse vector vocabulary.

This module knows nothing about image scale, Morton order, or coefficient
serialization.  Those belong to the physical streams on either side of the
code bottleneck:

    Morton coefficients -> encoder vector -> scalar token
    scalar token -> decoder vector -> Morton coefficients'

For a vector width ``d``, an amplitude alphabet ``A``, and ``s`` sparse slots,
one codebook row is the sum of zero to ``s`` learned atoms.  Every slot chooses
either the exact zero atom or one axis/amplitude atom in its learned orthogonal
frame.  Algebraically this is one ordinary, very large VQ matrix

    E = C B,

whose rows have variable support in the blocks of ``C``.  The component
coordinates are only a factorization used to apply E; the public stream is one
signed-int64 categorical ID per encoder vector.

The row-numbering bijection is deliberately kept private.  Entropy coding and
better row indexing are later rate-layer work and do not change the codebook
vectors defined here.
"""

from typing import NamedTuple

import math

import torch

from .straight_through import hard_identity_quantization


class CodexIIITokenization(NamedTuple):
    ids: torch.Tensor
    quantized: torch.Tensor
    passthrough: torch.Tensor
    commitment_residual: torch.Tensor
    codebook_residual: torch.Tensor
    active_components: torch.Tensor
    # The scalar ID names one Cartesian-product row.  These are the private
    # delta-vector slices of that row, not four public tokens.
    quantized_slices: torch.Tensor
    passthrough_slices: torch.Tensor
    # Diagnostics are derived from the same categorical probabilities already
    # used by the established straight-through estimator.  They do not define
    # a second routing or quantization path.
    route_entropy: torch.Tensor
    selected_route_probability: torch.Tensor
    mean_route_probabilities: torch.Tensor
    support_logits: torch.Tensor
    support_probabilities: torch.Tensor
    expected_support: torch.Tensor
    final_residual: torch.Tensor


class CodexIIIVocabulary(torch.nn.Module):
    """A scalar categorical vocabulary applied as a sparse gather-and-sum."""

    def __init__(
        self,
        *,
        dimension: int,
        max_components: int,
        amplitudes: torch.Tensor,
        trainable_amplitudes: bool = True,
        maximum_amplitude: float | None = None,
    ):
        super().__init__()
        levels = torch.as_tensor(amplitudes)
        if levels.ndim != 1 or levels.numel() < 2:
            raise ValueError("Codex III needs at least two scalar amplitude values")
        if not torch.is_floating_point(levels):
            levels = levels.to(torch.get_default_dtype())
        if not torch.isfinite(levels).all():
            raise ValueError("every Codex III amplitude must be finite")
        if torch.any(levels == 0):
            raise ValueError(
                "zero is the reserved inactive row, not an active amplitude"
            )
        if torch.unique(levels).numel() != levels.numel():
            raise ValueError("Codex III amplitude values must be distinct")
        if dimension <= 0 or max_components <= 0:
            raise ValueError("dimension and maximum component count must be positive")

        observed_maximum = float(levels.abs().max())
        if maximum_amplitude is None:
            maximum_amplitude = max(1.0, 2.0 * observed_maximum)
        if (
            not math.isfinite(maximum_amplitude)
            or maximum_amplitude <= 0.0
            or observed_maximum > maximum_amplitude
        ):
            raise ValueError(
                "maximum_amplitude must be finite and contain the initial alphabet"
            )

        atom_entries = dimension * levels.numel()
        # Coordinate zero is the exact zero atom; 1..atom_entries name atoms.
        row_radix = atom_entries + 1
        vocabulary_size = row_radix**max_components
        if vocabulary_size > torch.iinfo(torch.int64).max:
            raise ValueError(
                "Codex III's composite vocabulary exceeds signed-int64 row names"
            )

        if trainable_amplitudes:
            self.amplitude_parameters = torch.nn.Parameter(levels.clone())
        else:
            self.register_buffer("amplitude_parameters", levels.clone())
        self.register_buffer(
            "maximum_amplitude",
            torch.tensor(float(maximum_amplitude), dtype=levels.dtype),
        )

        frames = torch.eye(
            dimension,
            dtype=levels.dtype,
        ).expand(max_components, -1, -1).clone()
        self.frames = torch.nn.Parameter(frames)

        strides = [
            row_radix**power
            for power in reversed(range(max_components))
        ]
        self.register_buffer(
            "_row_strides",
            torch.tensor(strides, dtype=torch.int64),
            persistent=False,
        )
        self.register_buffer(
            "_component_offsets",
            torch.arange(max_components, dtype=torch.int64) * row_radix,
            persistent=False,
        )

        self.dimension = int(dimension)
        self.max_components = int(max_components)
        self.components = int(max_components)
        self.level_count = int(levels.numel())
        self.atom_entries = int(atom_entries)
        self.row_radix = int(row_radix)
        self.component_entries = int(row_radix)
        self.vocabulary_size = int(vocabulary_size)
        self.bits_per_token = math.log2(vocabulary_size)
        # Evaluation repeatedly reads the same trainable factorization without
        # updating it.  Keep only that graph-free table hot; training always
        # rebuilds the table so no autograd graph can leak between steps.
        self._inference_component_table_cache = None
        self._inference_component_norm_cache = None

    def train(self, mode: bool = True):
        if mode:
            self._inference_component_table_cache = None
            self._inference_component_norm_cache = None
        return super().train(mode)

    def amplitudes(self) -> torch.Tensor:
        """The finite shared alphabet, bounded independently of input precision."""
        maximum = self.maximum_amplitude.to(self.amplitude_parameters.dtype)
        return self.amplitude_parameters.clamp(-maximum, maximum)

    def set_amplitudes_(self, amplitudes: torch.Tensor) -> None:
        """Replace the finite alphabet during initialization/calibration."""
        values = torch.as_tensor(
            amplitudes,
            dtype=self.amplitude_parameters.dtype,
            device=self.amplitude_parameters.device,
        )
        if values.shape != self.amplitude_parameters.shape:
            raise ValueError("calibrated amplitudes must preserve the alphabet size")
        if not torch.isfinite(values).all() or torch.any(values == 0):
            raise ValueError("calibrated active amplitudes must be finite and nonzero")
        if torch.any(values.abs() > self.maximum_amplitude):
            raise ValueError(
                "calibrated amplitudes exceed the configured finite alphabet bound"
            )
        with torch.no_grad():
            self.amplitude_parameters.copy_(values)

    def slot_frames(self) -> torch.Tensor:
        """Exactly orthogonal learned atom frames, identity in the legacy subcase."""
        return torch.linalg.qr(
            self.frames.transpose(-1, -2).float(),
            mode="reduced",
        ).Q.transpose(-1, -2).to(self.frames.dtype)

    def _inference_cache_key(self) -> tuple[object, ...]:
        return (
            self.frames.data_ptr(),
            self.frames._version,
            self.frames.dtype,
            self.frames.device,
            self.amplitude_parameters.data_ptr(),
            self.amplitude_parameters._version,
            self.amplitude_parameters.dtype,
            self.maximum_amplitude._version,
        )

    def component_tables(self) -> torch.Tensor:
        """[s, 1 + d*|A|, d], with an exact zero row in every sparse slot."""
        cache_key = None
        if not self.training and not torch.is_grad_enabled():
            cache_key = self._inference_cache_key()
            cached = self._inference_component_table_cache
            if cached is not None and cached[0] == cache_key:
                return cached[1]

        frames = self.slot_frames()
        atoms = (
            frames[:, :, None, :]
            * self.amplitudes()[None, None, :, None]
        ).reshape(
            self.max_components,
            self.atom_entries,
            self.dimension,
        )
        tables = torch.cat(
            (
                atoms.new_zeros(self.max_components, 1, self.dimension),
                atoms,
            ),
            dim=1,
        )
        if cache_key is not None:
            self._inference_component_table_cache = (cache_key, tables)
        return tables

    def component_tables_and_norms(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return component rows and their unit-metric squared norms."""

        tables = self.component_tables()
        cache_key = None
        if not self.training and not torch.is_grad_enabled():
            cache_key = self._inference_cache_key()
            cached = self._inference_component_norm_cache
            if cached is not None and cached[0] == cache_key:
                return tables, cached[1]

        norms = tables.square().sum(dim=-1)
        if cache_key is not None:
            self._inference_component_norm_cache = (cache_key, norms)
        return tables, norms

    def prepare_frozen_serving_factors(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Freeze exact component tables and norms before graph capture."""

        with torch.no_grad():
            tables, norms = self.component_tables_and_norms()
        return tables.detach(), norms.detach()

    def _checked_ids(self, token_ids: torch.Tensor) -> torch.Tensor:
        if torch.is_floating_point(token_ids) or token_ids.dtype == torch.bool:
            raise TypeError("Codex III token IDs must have an integer dtype")
        ids = token_ids.to(torch.int64)
        if torch.any(ids < 0) or torch.any(ids >= self.vocabulary_size):
            raise ValueError("a token ID lies outside the Codex III vocabulary")
        return ids

    def validate_ids(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Validate an external categorical stream before hot-path lookup."""

        return self._checked_ids(token_ids)

    def row_components_from_validated_ids(
        self,
        token_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Decode already-validated int64 row names without a host sync."""

        strides = self._row_strides.to(token_ids.device)
        return (token_ids[..., None] // strides) % self.row_radix

    def row_components(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Private E=CB row coordinates; zero means an inactive sparse slot."""
        return self.row_components_from_validated_ids(
            self._checked_ids(token_ids)
        )

    def row_ids_from_validated_components(
        self,
        components: torch.Tensor,
    ) -> torch.Tensor:
        """Pack internally selected component rows into categorical IDs."""

        return (
            components * self._row_strides.to(components.device)
        ).sum(dim=-1)

    def row_ids(self, components: torch.Tensor) -> torch.Tensor:
        """Name one codebook row with one scalar categorical token."""
        if components.shape[-1] != self.max_components:
            raise ValueError(
                "Codex III row coordinates must end in max_components"
            )
        if torch.is_floating_point(components) or components.dtype == torch.bool:
            raise TypeError("Codex III row coordinates must be integers")
        coordinates = components.to(torch.int64)
        if torch.any(coordinates < 0) or torch.any(
            coordinates >= self.row_radix
        ):
            raise ValueError("a Codex III row coordinate is outside its slot table")
        return self.row_ids_from_validated_components(coordinates)

    def active_components(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.row_components(token_ids).ne(0).sum(dim=-1)

    def embedding_slices(self, token_ids: torch.Tensor) -> torch.Tensor:
        """One scalar ID -> its private [sparse stage, vector] row slices."""
        return self.embedding_slices_from_validated_ids(
            self._checked_ids(token_ids)
        )

    def embedding_slices_from_validated_ids(
        self,
        token_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Gather private slices after one external token-stream validation."""

        return self.embedding_slices_from_validated_ids_and_tables(
            token_ids,
            self.component_tables(),
        )

    def embedding_slices_from_validated_ids_and_tables(
        self,
        token_ids: torch.Tensor,
        tables: torch.Tensor,
    ) -> torch.Tensor:
        """Gather validated rows from caller-prepared component tables."""

        coordinates = self.row_components_from_validated_ids(token_ids)
        # Offset every private slot into a flattened table and perform one
        # gather.  This is algebraically the same set of independent slot
        # embeddings without one Python dispatch and kernel launch per slot.
        flat_coordinates = (
            coordinates
            + self._component_offsets.to(device=coordinates.device)
        )
        return torch.nn.functional.embedding(
            flat_coordinates,
            tables.flatten(0, 1),
        )

    def embedding(self, token_ids: torch.Tensor) -> torch.Tensor:
        """The legacy summed readout of one scalar categorical row."""
        return self.embedding_slices(token_ids).sum(dim=-2)

    def embedding_from_validated_ids(
        self,
        token_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Read validated categorical rows without another host-visible check."""

        return self.embedding_slices_from_validated_ids(token_ids).sum(dim=-2)

    def embedding_from_validated_ids_and_frozen_factors(
        self,
        token_ids: torch.Tensor,
        factors: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """Read validated rows using only explicit frozen tensor operands."""

        return self.embedding_slices_from_validated_ids_and_tables(
            token_ids,
            factors[0],
        ).sum(dim=-2)

    synthesis = embedding

    def dense_matrix(self) -> torch.Tensor:
        if self.vocabulary_size > 1_000_000:
            raise ValueError("refusing to materialize a large Codex III vocabulary")
        ids = torch.arange(
            self.vocabulary_size,
            device=self.frames.device,
        )
        return self.embedding(ids)

    def extra_repr(self) -> str:
        return (
            f"vocabulary_size={self.vocabulary_size}, "
            f"bits_per_token={self.bits_per_token:g}, "
            f"dimension={self.dimension}, "
            f"max_components={self.max_components}, "
            f"slot_rows={self.row_radix}, factorization=sparse_E_equals_C_B"
        )


class CodexIIITokenizer(torch.nn.Module):
    """Learned variable-support row selection with categorical STEs.

    Every sparse slot contains an explicit zero candidate.  The learned router
    can therefore select any support size from zero through ``max_components``;
    there is no top-k support constraint.  Its bounded residual logits modify
    ordinary distance-to-atom scores rather than creating an unpriced numeric
    channel.
    """

    def __init__(
        self,
        vocabulary: CodexIIIVocabulary,
        *,
        temperature: float = 0.25,
        router_strength: float = 0.25,
        eps: float = 1e-6,
    ):
        super().__init__()
        if temperature <= 0.0:
            raise ValueError("Codex III categorical temperature must be positive")
        if router_strength < 0.0:
            raise ValueError("Codex III router strength cannot be negative")
        if eps <= 0.0:
            raise ValueError("Codex III routing epsilon must be positive")
        self.vocabulary = vocabulary
        self.router_weight = torch.nn.Parameter(
            torch.zeros(
                vocabulary.max_components,
                vocabulary.dimension,
                vocabulary.row_radix,
            )
        )
        self.router_bias = torch.nn.Parameter(
            torch.zeros(vocabulary.max_components, vocabulary.row_radix)
        )
        self.temperature = float(temperature)
        self.router_strength = float(router_strength)
        self.eps = float(eps)
        self.beam_width = 1

    @property
    def dimension(self) -> int:
        return self.vocabulary.dimension

    @property
    def vocabulary_size(self) -> int:
        return self.vocabulary.vocabulary_size

    @property
    def bits_per_token(self) -> float:
        return self.vocabulary.bits_per_token

    @property
    def components_per_token(self) -> int:
        return self.vocabulary.max_components

    @property
    def component_entries(self) -> int:
        return self.vocabulary.row_radix

    @property
    def amplitudes(self) -> torch.Tensor:
        return self.vocabulary.amplitudes()

    def synthesis(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.vocabulary.embedding(token_ids)

    def set_amplitudes_(self, amplitudes: torch.Tensor) -> None:
        self.vocabulary.set_amplitudes_(amplitudes)

    def validate_vectors(self, vectors: torch.Tensor) -> torch.Tensor:
        """Validate external encoder vectors before inference selection."""

        if vectors.ndim < 2 or vectors.shape[-1] != self.dimension:
            raise ValueError(
                "Codex III encoder vectors must end in the embedding dimension"
            )
        return vectors

    def inference_ids_from_validated_vectors(
        self,
        vectors: torch.Tensor,
    ) -> torch.Tensor:
        """Select only categorical IDs, omitting every training diagnostic."""

        tables, table_norms = self.vocabulary.component_tables_and_norms()
        return self.inference_ids_from_validated_vectors_and_factors(
            vectors,
            (tables, table_norms),
        )

    def inference_ids_from_validated_vectors_and_factors(
        self,
        vectors: torch.Tensor,
        factors: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """Select IDs from explicit frozen tables without cache decisions."""

        tables, table_norms = factors
        router_weight = self.router_weight.to(
            dtype=vectors.dtype,
            device=vectors.device,
        )
        router_bias = self.router_bias.to(
            dtype=vectors.dtype,
            device=vectors.device,
        )
        residual = vectors
        coordinates = []

        for slot in range(self.components_per_token):
            table = tables[slot]
            distance_score = (
                2.0
                * torch.einsum(
                    "...d,kd->...k",
                    residual,
                    table,
                )
                - table_norms[slot]
            )
            normalized = residual / residual.float().pow(2).mean(
                dim=-1,
                keepdim=True,
            ).add(self.eps).sqrt().to(residual.dtype)
            policy = torch.einsum(
                "...d,dk->...k",
                normalized,
                router_weight[slot],
            )
            policy = policy + router_bias[slot]
            scores = distance_score + self.router_strength * torch.tanh(policy)
            index = scores.argmax(dim=-1)
            hard = torch.nn.functional.embedding(index, table)
            coordinates.append(index)
            residual = residual - hard

        return self.vocabulary.row_ids_from_validated_components(
            torch.stack(coordinates, dim=-1)
        )

    def inference_ids(self, vectors: torch.Tensor) -> torch.Tensor:
        """Validate once, then run the tensor-only categorical selector."""

        return self.inference_ids_from_validated_vectors(
            self.validate_vectors(vectors)
        )

    @staticmethod
    def _metric(
        vectors: torch.Tensor,
        metric: torch.Tensor | None,
    ) -> torch.Tensor:
        if metric is None:
            return torch.ones_like(vectors)
        weights = torch.as_tensor(
            metric,
            dtype=vectors.dtype,
            device=vectors.device,
        )
        try:
            weights = torch.broadcast_to(weights, vectors.shape)
        except RuntimeError as error:
            raise ValueError(
                "Codex III metric must broadcast to the encoder vectors"
            ) from error
        if not torch.isfinite(weights).all() or torch.any(weights <= 0):
            raise ValueError("Codex III metric must be finite and positive")
        return weights

    def forward(
        self,
        vectors: torch.Tensor,
        *,
        metric: torch.Tensor | None = None,
    ) -> CodexIIITokenization:
        vectors = self.validate_vectors(vectors)
        if metric is None:
            # Unit metric is the overwhelmingly common path.  Its candidate
            # norm is shared by every vector, so do not allocate a dense
            # ones-like metric or re-read table.square() once per token.
            tables, table_norms = (
                self.vocabulary.component_tables_and_norms()
            )
            squared_metric = None
            squared_tables = None
        else:
            tables = self.vocabulary.component_tables()
            weights = self._metric(vectors, metric)
            squared_metric = weights.square()
            squared_tables = tables.square()
            table_norms = None
        router_weight = self.router_weight.to(
            dtype=vectors.dtype,
            device=vectors.device,
        )
        router_bias = self.router_bias.to(
            dtype=vectors.dtype,
            device=vectors.device,
        )
        residual = vectors
        coordinates = []
        hard_slices = []
        route_entropy = []
        selected_route_probability = []
        mean_route_probabilities = []
        support_logits = []
        support_probabilities = []
        routed_slices = []

        for slot in range(self.components_per_token):
            table = tables[slot]
            if squared_metric is None:
                distance_score = (
                    2.0
                    * torch.einsum(
                        "...d,kd->...k",
                        residual,
                        table,
                    )
                    - table_norms[slot]
                )
            else:
                distance_score = (
                    2.0
                    * torch.einsum(
                        "...d,kd->...k",
                        residual * squared_metric,
                        table,
                    )
                    - torch.einsum(
                        "...d,kd->...k",
                        squared_metric,
                        squared_tables[slot],
                    )
                )
            normalized = residual / residual.float().pow(2).mean(
                dim=-1,
                keepdim=True,
            ).add(self.eps).sqrt().to(residual.dtype)
            policy = torch.einsum(
                "...d,dk->...k",
                normalized,
                router_weight[slot],
            )
            policy = policy + router_bias[slot]
            scores = distance_score + self.router_strength * torch.tanh(policy)

            index = scores.argmax(dim=-1)
            hard = torch.nn.functional.embedding(index, table)
            if self.training and torch.is_grad_enabled():
                # Preserve the hard identity estimator for encoder vectors
                # while giving the learned route policy its own reconstruction
                # VJP. Detaching the residual-distance geometry and atom table
                # prevents this surrogate from changing the identity encoder
                # derivative or double-training the vocabulary.
                router_policy = torch.einsum(
                    "...d,dk->...k",
                    normalized.detach(),
                    router_weight[slot],
                )
                router_policy = router_policy + router_bias[slot]
                router_scores = (
                    distance_score.detach()
                    + self.router_strength * torch.tanh(router_policy)
                )
                probabilities = torch.nn.functional.softmax(
                    router_scores / self.temperature,
                    dim=-1,
                )
                routed_slices.append(
                    torch.einsum(
                        "...k,kd->...d",
                        probabilities,
                        table.detach(),
                    )
                )
            else:
                probabilities = torch.nn.functional.one_hot(
                    index,
                    num_classes=table.shape[0],
                ).to(scores.dtype)
                routed_slices.append(hard.detach())
            zero_probability = probabilities[..., 0]
            live_probability = 1.0 - zero_probability
            support_probability = torch.stack(
                (zero_probability, live_probability),
                dim=-1,
            )
            support_logit = torch.stack(
                (
                    scores[..., 0],
                    torch.logsumexp(scores[..., 1:], dim=-1),
                ),
                dim=-1,
            )
            coordinates.append(index)
            hard_slices.append(hard)
            route_entropy.append(
                -(
                    probabilities
                    * probabilities.clamp_min(
                        torch.finfo(probabilities.dtype).tiny
                    ).log()
                ).sum(dim=-1)
            )
            selected_route_probability.append(
                probabilities.gather(
                    -1,
                    index.unsqueeze(-1),
                ).squeeze(-1)
            )
            mean_route_probabilities.append(
                probabilities.reshape(
                    -1,
                    probabilities.shape[-1],
                ).mean(dim=0)
            )
            support_logits.append(support_logit)
            support_probabilities.append(support_probability)
            residual = residual - hard

        coordinates = torch.stack(coordinates, dim=-1)
        token_ids = self.vocabulary.row_ids(coordinates)
        # The old path encoded the coordinates as an ID, decoded them again,
        # rebuilt the QR-derived tables, and repeated the same gathers.  These
        # are the identical hard rows already selected above.  Reusing them
        # also keeps the one-token public contract: token_ids remains the only
        # externally serialized value.
        hard_slices = torch.stack(hard_slices, dim=-2)
        bridge = hard_identity_quantization(vectors, hard_slices)
        routed_slices = torch.stack(routed_slices, dim=-2)
        router_correction = routed_slices - routed_slices.detach()
        return CodexIIITokenization(
            ids=token_ids,
            quantized=bridge.hard_vector,
            passthrough=(
                bridge.passthrough_vector
                + router_correction.sum(dim=-2)
            ),
            commitment_residual=(
                vectors - bridge.hard_vector.detach()
            ),
            codebook_residual=(
                vectors.detach() - bridge.hard_vector
            ),
            active_components=coordinates.ne(0).sum(dim=-1),
            quantized_slices=hard_slices,
            passthrough_slices=(
                bridge.passthrough_slices + router_correction
            ),
            route_entropy=torch.stack(route_entropy, dim=-1),
            selected_route_probability=torch.stack(
                selected_route_probability,
                dim=-1,
            ),
            mean_route_probabilities=torch.stack(
                mean_route_probabilities,
                dim=0,
            ),
            support_logits=torch.stack(support_logits, dim=-2),
            support_probabilities=torch.stack(
                support_probabilities,
                dim=-2,
            ),
            expected_support=torch.stack(
                [
                    probability[..., 1]
                    for probability in support_probabilities
                ],
                dim=-1,
            ).sum(dim=-1),
            final_residual=residual,
        )
