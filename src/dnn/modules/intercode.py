"""Learned, invertible vector conditioning and one-token sparse VQ.

The public discrete stream has one scalar categorical ID per input vector.
Internally, that ID names a row in a factorized embedding matrix.  A row has
``slots`` private slices, and each slice independently selects either the exact
zero atom or one learned axis/amplitude atom:

    scalar ID -> [slot, vector] slices -> parallel linear readout -> vector

The private slot axis is an implementation of one embedding row, not an axis
of public tokens.  Identity-initialized slice readouts make this exactly equal
to summing an older tuple of additive tokens, while learned readouts are
strictly more expressive.

Before quantization, :class:`LearnedRadialRMSConditioner` places every vector
in learned shared RMS units and maps pairs of coordinates into a bounded disk.
Its decoder uses the same parameters and is the analytic inverse.  No
per-example magnitude side channel is transmitted.

All expensive candidate work is vectorized over batch and route.  The true
residual dependency uses one short Python loop over the configured sparse
stages; its trip count is static and ``torch.compile`` unrolls it.  Decode is
fully parallel over the private slices, and neither path performs
data-dependent host synchronization.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .routing import (
    LearnedVariableSupportRouter,
    variable_topk_straight_through,
)


def _softplus_inverse(value: float) -> float:
    return math.log(math.expm1(value))


def _work_dtype(dtype: torch.dtype) -> torch.dtype:
    if dtype == torch.float64:
        return torch.float64
    return torch.float32


def _bounded_parameter(
    values: torch.Tensor,
    maximum: torch.Tensor,
) -> torch.Tensor:
    return maximum.to(dtype=values.dtype, device=values.device) * values.tanh()


class IntercodeVContext(NamedTuple):
    """Tensor-only shared coordinate state for one encode/decode graph."""

    rms_scales: torch.Tensor


class LearnedRadialRMSConditioner(nn.Module):
    """Shared learned units plus an analytic bounded radial bijection.

    ``positions=None`` learns one RMS unit per vector coordinate.  Supplying a
    positive position capacity instead learns independent units for each
    position while still accepting any prefix up to that capacity.

    For normalized pair radius ``r``, the map is

    ``u = gain * log1p(r / knee)``
    ``bounded_radius = output_radius * u / (1 + u)``.

    This is monotone, zero preserving, bounded, and analytically invertible.
    The optional projection used for quantized decoder inputs limits decoded
    radii without changing an ordinary continuous round trip.
    """

    def __init__(
        self,
        dimension: int,
        *,
        positions: int | None = None,
        radius_knee: float = 1.0,
        companding_gain: float = 1.0,
        output_radius: float = 1.0,
        maximum_decoded_radius: float = 16.0,
        log_rms_limit: float = 12.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if dimension <= 0 or dimension % 2:
            raise ValueError("radial conditioning needs a positive even dimension")
        if positions is not None and positions <= 0:
            raise ValueError("position capacity must be positive when supplied")
        for name, value in (
            ("radius_knee", radius_knee),
            ("companding_gain", companding_gain),
            ("output_radius", output_radius),
            ("maximum_decoded_radius", maximum_decoded_radius),
            ("log_rms_limit", log_rms_limit),
            ("eps", eps),
        ):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")

        scale_shape = (
            (int(dimension),)
            if positions is None
            else (int(positions), int(dimension))
        )
        self.log_rms_parameters = nn.Parameter(torch.zeros(scale_shape))
        self._radius_knee = nn.Parameter(
            torch.tensor(_softplus_inverse(float(radius_knee)))
        )
        self._companding_gain = nn.Parameter(
            torch.tensor(_softplus_inverse(float(companding_gain)))
        )
        self.register_buffer(
            "output_radius",
            torch.tensor(float(output_radius)),
        )
        self.register_buffer(
            "maximum_decoded_radius",
            torch.tensor(float(maximum_decoded_radius)),
        )
        self.register_buffer(
            "log_rms_limit",
            torch.tensor(float(log_rms_limit)),
        )
        self.dimension = int(dimension)
        self.positions = None if positions is None else int(positions)
        self.eps = float(eps)

    def radius_knee(self) -> torch.Tensor:
        return F.softplus(self._radius_knee) + self.eps

    def companding_gain(self) -> torch.Tensor:
        return F.softplus(self._companding_gain) + self.eps

    def rms_scales(
        self,
        vectors: torch.Tensor,
    ) -> torch.Tensor:
        """Return positive bounded units broadcastable to ``vectors``."""
        if vectors.shape[-1] != self.dimension:
            raise ValueError(
                f"conditioned vectors must end in dimension {self.dimension}"
            )
        parameters = self.log_rms_parameters
        if self.positions is not None:
            if vectors.ndim < 2:
                raise ValueError(
                    "position-conditioned vectors need a position axis"
                )
            count = vectors.shape[-2]
            if count > self.positions:
                raise ValueError(
                    "vector position count exceeds conditioner capacity"
                )
            parameters = parameters[:count]
        limit = self.log_rms_limit.to(
            dtype=parameters.dtype,
            device=parameters.device,
        )
        log_scales = limit * (parameters / limit).tanh()
        return log_scales.exp().to(
            dtype=vectors.dtype,
            device=vectors.device,
        )

    def context(self, vectors: torch.Tensor) -> IntercodeVContext:
        return IntercodeVContext(rms_scales=self.rms_scales(vectors))

    def _context_scales(
        self,
        vectors: torch.Tensor,
        context: IntercodeVContext | None,
    ) -> torch.Tensor:
        if context is None:
            return self.rms_scales(vectors)
        scales = context.rms_scales
        expected = (
            (self.dimension,)
            if self.positions is None
            else (vectors.shape[-2], self.dimension)
        )
        if scales.shape != expected:
            raise ValueError("conditioner context shape does not match vectors")
        if scales.device != vectors.device:
            raise ValueError("conditioner context device does not match vectors")
        return scales.to(dtype=vectors.dtype)

    @torch.no_grad()
    def initialize_rms_(self, vectors: torch.Tensor) -> None:
        """Initialize shared units from coordinate RMS without side data."""
        if vectors.shape[-1] != self.dimension:
            raise ValueError(
                f"calibration vectors must end in dimension {self.dimension}"
            )
        working = vectors.detach().float().square()
        if self.positions is None:
            axes = tuple(range(working.ndim - 1))
        else:
            if vectors.ndim < 2 or vectors.shape[-2] > self.positions:
                raise ValueError("calibration position axis exceeds capacity")
            axes = tuple(range(working.ndim - 2))
        target = working.mean(dim=axes).sqrt().clamp_min(self.eps)
        limit = float(self.log_rms_limit)
        normalized = target.log().clamp(
            -limit + self.eps,
            limit - self.eps,
        ) / limit
        raw = limit * torch.atanh(normalized)
        if self.positions is None:
            self.log_rms_parameters.copy_(
                raw.to(self.log_rms_parameters)
            )
        else:
            count = vectors.shape[-2]
            self.log_rms_parameters[:count].copy_(
                raw.to(self.log_rms_parameters)
            )

    def _pairs(self, vectors: torch.Tensor) -> torch.Tensor:
        if vectors.shape[-1] != self.dimension:
            raise ValueError(
                f"conditioned vectors must end in dimension {self.dimension}"
            )
        return vectors.reshape(
            *vectors.shape[:-1],
            self.dimension // 2,
            2,
        )

    @staticmethod
    def _direction_radius(
        pairs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        working = pairs.to(_work_dtype(pairs.dtype))
        radius = torch.linalg.vector_norm(
            working,
            dim=-1,
            keepdim=True,
        )
        # vector_norm has a zero subgradient at the origin.  The tiny clamp
        # avoids 0/0 without creating an image-scale epsilon dead zone.
        denominator = radius.clamp_min(torch.finfo(working.dtype).tiny)
        direction = torch.where(
            radius > 0.0,
            working / denominator,
            torch.zeros_like(working),
        )
        return direction, radius

    def _bounded_radius(self, radius: torch.Tensor) -> torch.Tensor:
        knee = self.radius_knee().to(radius)
        gain = self.companding_gain().to(radius)
        logarithmic = gain * torch.log1p(radius / knee)
        output_radius = self.output_radius.to(radius)
        return output_radius * logarithmic / (1.0 + logarithmic)

    def _unbounded_radius(self, bounded_radius: torch.Tensor) -> torch.Tensor:
        output_radius = self.output_radius.to(bounded_radius)
        unit = (bounded_radius / output_radius).clamp(
            0.0,
            1.0 - torch.finfo(bounded_radius.dtype).eps,
        )
        logarithmic = unit / (1.0 - unit)
        knee = self.radius_knee().to(bounded_radius)
        gain = self.companding_gain().to(bounded_radius)
        return knee * torch.expm1(logarithmic / gain)

    def encode(
        self,
        vectors: torch.Tensor,
        *,
        context: IntercodeVContext | None = None,
    ) -> torch.Tensor:
        """Map finite decoder-space vectors into paired bounded disks."""
        scales = self._context_scales(
            vectors,
            context,
        ).to(_work_dtype(vectors.dtype))
        normalized = vectors.to(scales.dtype) / scales
        pairs = self._pairs(normalized)
        direction, radius = self._direction_radius(pairs)
        bounded = direction * self._bounded_radius(radius)
        return bounded.reshape_as(normalized).to(vectors.dtype)

    def project(self, vectors: torch.Tensor) -> torch.Tensor:
        """Project arbitrary quantized coordinates to a finite decode radius."""
        pairs = self._pairs(vectors)
        direction, radius = self._direction_radius(pairs)
        maximum = self._bounded_radius(
            self.maximum_decoded_radius.to(radius)
        )
        projected = direction * radius.clamp_max(maximum)
        return projected.reshape_as(vectors).to(vectors.dtype)

    def decode(
        self,
        vectors: torch.Tensor,
        *,
        project: bool = True,
        context: IntercodeVContext | None = None,
    ) -> torch.Tensor:
        """Apply the analytic inverse and restore learned RMS units."""
        bounded = self.project(vectors) if project else vectors
        pairs = self._pairs(bounded)
        direction, bounded_radius = self._direction_radius(pairs)
        decoded = direction * self._unbounded_radius(bounded_radius)
        normalized = decoded.reshape_as(bounded)
        scales = self._context_scales(vectors, context).to(normalized.dtype)
        return (normalized * scales).to(vectors.dtype)

    forward = encode

    def extra_repr(self) -> str:
        return (
            f"dimension={self.dimension}, positions={self.positions}, "
            f"paired_radial=True, output_radius={float(self.output_radius):g}"
        )


class FactorizedSparseVocabulary(nn.Module):
    """A huge ordinary VQ matrix applied through sparse row factors.

    Slot coordinate zero is the exact inactive atom.  Coordinates ``1..K``
    select a bounded amplitude times one learned unit direction.  The Cartesian
    product of all slot coordinates is named by one signed-int64 scalar ID.
    """

    def __init__(
        self,
        dimension: int,
        slots: int,
        amplitudes: torch.Tensor,
        *,
        maximum_amplitude: float | None = None,
        trainable_amplitudes: bool = True,
        direction_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        levels = torch.as_tensor(amplitudes)
        if levels.ndim != 1 or levels.numel() < 2:
            raise ValueError("at least two scalar amplitudes are required")
        if not torch.is_floating_point(levels):
            levels = levels.to(torch.get_default_dtype())
        if not torch.isfinite(levels).all():
            raise ValueError("all scalar amplitudes must be finite")
        if torch.any(levels == 0):
            raise ValueError("zero is reserved for the inactive slot row")
        if torch.unique(levels).numel() != levels.numel():
            raise ValueError("scalar amplitudes must be distinct")
        if dimension <= 0 or slots <= 0:
            raise ValueError("dimension and slot count must be positive")
        if direction_eps <= 0.0:
            raise ValueError("direction epsilon must be positive")

        observed_maximum = float(levels.abs().max())
        if maximum_amplitude is None:
            maximum_amplitude = max(1.0, observed_maximum * 1.25)
        if (
            not math.isfinite(maximum_amplitude)
            or maximum_amplitude < observed_maximum
        ):
            raise ValueError(
                "maximum_amplitude must contain the initial amplitudes"
            )

        atom_entries = int(dimension) * int(levels.numel())
        row_radix = atom_entries + 1
        vocabulary_size = row_radix ** int(slots)
        if vocabulary_size > torch.iinfo(torch.int64).max:
            raise ValueError("factorized vocabulary exceeds signed-int64 IDs")

        maximum = torch.tensor(
            float(maximum_amplitude),
            dtype=levels.dtype,
            device=levels.device,
        )
        normalized = (levels / maximum).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        raw_amplitudes = torch.atanh(normalized)
        if trainable_amplitudes:
            self.amplitude_parameters = nn.Parameter(raw_amplitudes)
        else:
            self.register_buffer("amplitude_parameters", raw_amplitudes)
        self.register_buffer("maximum_amplitude", maximum)

        directions = torch.eye(
            int(dimension),
            dtype=levels.dtype,
            device=levels.device,
        ).expand(int(slots), -1, -1).clone()
        self.atom_directions = nn.Parameter(directions)

        strides = [
            row_radix**power
            for power in reversed(range(int(slots)))
        ]
        self.register_buffer(
            "_row_strides",
            torch.tensor(strides, dtype=torch.int64),
            persistent=False,
        )
        self.register_buffer(
            "_slot_offsets",
            torch.arange(int(slots), dtype=torch.int64) * row_radix,
            persistent=False,
        )
        self.dimension = int(dimension)
        self.slots = int(slots)
        self.level_count = int(levels.numel())
        self.atom_entries = atom_entries
        self.row_radix = row_radix
        self.vocabulary_size = vocabulary_size
        self.bits_per_token = math.log2(vocabulary_size)
        self.direction_eps = float(direction_eps)

    def amplitudes(self) -> torch.Tensor:
        return _bounded_parameter(
            self.amplitude_parameters,
            self.maximum_amplitude,
        )

    def directions(self) -> torch.Tensor:
        return F.normalize(
            self.atom_directions,
            dim=-1,
            eps=self.direction_eps,
        )

    def component_tables(self) -> torch.Tensor:
        """Return ``[slot, inactive+atoms, vector]`` without a dense VQ."""
        atoms = (
            self.directions()[:, :, None, :]
            * self.amplitudes()[None, None, :, None]
        ).reshape(
            self.slots,
            self.atom_entries,
            self.dimension,
        )
        return torch.cat(
            (
                atoms.new_zeros(self.slots, 1, self.dimension),
                atoms,
            ),
            dim=1,
        )

    @staticmethod
    def _integer_ids(token_ids: torch.Tensor) -> torch.Tensor:
        if torch.is_floating_point(token_ids) or token_ids.dtype == torch.bool:
            raise TypeError("token IDs must use an integer dtype")
        return token_ids.to(torch.int64)

    def row_components(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Decode scalar row names to private slot coordinates."""
        ids = self._integer_ids(token_ids)
        strides = self._row_strides.to(device=ids.device)
        return (ids[..., None] // strides) % self.row_radix

    def row_ids(self, components: torch.Tensor) -> torch.Tensor:
        """Name a factorized row with one scalar categorical ID."""
        if components.shape[-1] != self.slots:
            raise ValueError(
                f"row coordinates must end in {self.slots} private slots"
            )
        coordinates = self._integer_ids(components)
        return (
            coordinates * self._row_strides.to(device=coordinates.device)
        ).sum(dim=-1)

    def active_components(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.row_components(token_ids).ne(0).sum(dim=-1)

    def embedding_slices(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Resolve one public ID to its private parallel decoder slices."""
        coordinates = self.row_components(token_ids)
        flat_coordinates = (
            coordinates
            + self._slot_offsets.to(device=coordinates.device)
        )
        return F.embedding(
            flat_coordinates,
            self.component_tables().flatten(0, 1),
        )

    def embedding(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.embedding_slices(token_ids).sum(dim=-2)

    def dense_matrix(self, *, maximum_rows: int = 1_000_000) -> torch.Tensor:
        if self.vocabulary_size > maximum_rows:
            raise ValueError("refusing to materialize a large VQ matrix")
        ids = torch.arange(
            self.vocabulary_size,
            device=self.atom_directions.device,
        )
        return self.embedding(ids)

    def extra_repr(self) -> str:
        return (
            f"vocabulary_size={self.vocabulary_size}, "
            f"bits_per_token={self.bits_per_token:g}, "
            f"dimension={self.dimension}, slots={self.slots}, "
            f"row_radix={self.row_radix}"
        )


class FactorizedSliceReadout(nn.Module):
    """Consume private row slices in parallel, then sum one decoder vector."""

    def __init__(self, dimension: int, slots: int) -> None:
        super().__init__()
        if dimension <= 0 or slots <= 0:
            raise ValueError("readout dimension and slot count must be positive")
        self.maps = nn.Parameter(
            torch.eye(int(dimension)).expand(
                int(slots),
                -1,
                -1,
            ).clone()
        )
        self.dimension = int(dimension)
        self.slots = int(slots)

    def map_slices(self, slices: torch.Tensor) -> torch.Tensor:
        if slices.shape[-2:] != (self.slots, self.dimension):
            raise ValueError(
                "decoder slices must end in [slots, dimension]"
            )
        return torch.einsum(
            "...sd,sde->...se",
            slices,
            self.maps.to(dtype=slices.dtype, device=slices.device),
        )

    def forward(self, slices: torch.Tensor) -> torch.Tensor:
        return self.map_slices(slices).sum(dim=-2)


class IntercodeVAux(NamedTuple):
    """Compact tensor-only routing diagnostics and final delta residual.

    Dense per-example route logits would scale as
    ``[..., stages, atom_entries]`` and duplicate the tokenizer's largest
    activation in its output record.  Entropy, selected confidence, and the
    stagewise mean distribution retain the useful routing statistics without
    that bandwidth cost.
    """

    route_entropy: torch.Tensor
    selected_route_probability: torch.Tensor
    mean_route_probabilities: torch.Tensor
    support_logits: torch.Tensor
    support_probabilities: torch.Tensor
    expected_support: torch.Tensor
    final_residual: torch.Tensor


class FactorizedTokenization(NamedTuple):
    """Internal VQ result; ``ids`` is the entire public token stream."""

    ids: torch.Tensor
    hard_vector: torch.Tensor
    ste_vector: torch.Tensor
    hard_slices: torch.Tensor
    ste_slices: torch.Tensor
    support_count: torch.Tensor
    active_mask: torch.Tensor
    commitment_residual: torch.Tensor
    codebook_residual: torch.Tensor
    aux: IntercodeVAux

    @property
    def quantized(self) -> torch.Tensor:
        return self.hard_vector

    @property
    def passthrough(self) -> torch.Tensor:
        return self.ste_vector

    @property
    def quantized_slices(self) -> torch.Tensor:
        return self.hard_slices

    @property
    def passthrough_slices(self) -> torch.Tensor:
        return self.ste_slices

    @property
    def active_components(self) -> torch.Tensor:
        return self.support_count


class VariableSupportTokenizer(nn.Module):
    """Compile-unrolled residual delta quantization with learned support.

    Each configured stage receives the residual left by the previous stage.
    It composes the shared :class:`LearnedVariableSupportRouter` with
    ``top_k=1``: the route ID selects one active atom and the learned support
    category selects zero or one live delta.  The selected decoder-space delta
    is subtracted before the next stage.  Decoder slices remain parallel.
    """

    def __init__(
        self,
        vocabulary: FactorizedSparseVocabulary,
        *,
        readout: FactorizedSliceReadout | None = None,
        temperature: float = 0.4,
        support_temperature: float = 0.4,
        initial_active_bias: float = 0.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if temperature <= 0.0:
            raise ValueError("categorical temperature must be positive")
        if support_temperature <= 0.0:
            raise ValueError("support temperature must be positive")
        if not math.isfinite(initial_active_bias):
            raise ValueError("initial active bias must be finite")
        if eps <= 0.0:
            raise ValueError("router epsilon must be positive")
        self.vocabulary = vocabulary
        self.readout = (
            FactorizedSliceReadout(vocabulary.dimension, vocabulary.slots)
            if readout is None
            else readout
        )
        if (
            self.readout.dimension != vocabulary.dimension
            or self.readout.slots != vocabulary.slots
        ):
            raise ValueError("readout shape must match the sparse vocabulary")

        self.routers = nn.ModuleList(
            [
                LearnedVariableSupportRouter(
                    vocabulary.dimension,
                    vocabulary.atom_entries,
                    top_k=1,
                    temperature=temperature,
                    support_temperature=support_temperature,
                    bias=True,
                )
                for _ in range(vocabulary.slots)
            ]
        )
        self.eps = float(eps)
        self.initial_active_bias = float(initial_active_bias)
        self.reset_router_from_vocabulary()

    @torch.no_grad()
    def reset_router_from_vocabulary(self) -> None:
        """Start each stage as nearest-atom residual quantization.

        The learned projections are ordinary parameters after initialization;
        this only supplies the strong old tuple/RVQ contract at step zero.
        """
        tables = self.vocabulary.component_tables()[:, 1:]
        decoder_tables = self._decoder_tables(tables)
        for slot, router in enumerate(self.routers):
            table = decoder_tables[slot]
            router.projection.weight.copy_(
                (2.0 * table).to(router.projection.weight)
            )
            router.projection.bias.copy_(
                -table.square().sum(dim=-1).to(router.projection.bias)
            )
            router.support_projection.weight.zero_()
            router.support_projection.bias.zero_()
            router.support_projection.bias[1] = self.initial_active_bias

    @staticmethod
    def _route_residual(
        router: LearnedVariableSupportRouter,
        residual: torch.Tensor,
    ):
        """Compose learned residual logits with zero-inclusive VQ geometry.

        The route projection is initialized to the active-atom reduction in
        squared error, ``2 r·a - ||a||²``.  Exact zero has score zero.  Thus,
        with the learned support residual initialized to zero, support one wins
        exactly when its best atom improves the residual over choosing zero.
        The learned support projection and shared variable-support STE can
        subsequently depart from that initialization.
        """
        route_logits = router.projection(residual)
        learned_support = router.support_projection(residual)
        best_active = route_logits.max(dim=-1).values
        geometric_support = torch.stack(
            (
                torch.zeros_like(best_active),
                best_active,
            ),
            dim=-1,
        )
        return variable_topk_straight_through(
            route_logits,
            learned_support + geometric_support,
            top_k=1,
            temperature=router.temperature,
            support_temperature=router.support_temperature,
        )

    @property
    def dimension(self) -> int:
        return self.vocabulary.dimension

    @property
    def slots(self) -> int:
        return self.vocabulary.slots

    @property
    def vocabulary_size(self) -> int:
        return self.vocabulary.vocabulary_size

    @property
    def bits_per_token(self) -> float:
        return self.vocabulary.bits_per_token

    def _decoder_tables(self, tables: torch.Tensor) -> torch.Tensor:
        return torch.einsum(
            "skd,sde->ske",
            tables,
            self.readout.maps.to(dtype=tables.dtype, device=tables.device),
        )

    def forward(self, vectors: torch.Tensor) -> FactorizedTokenization:
        if vectors.shape[-1] != self.dimension:
            raise ValueError(
                f"tokenizer input must end in dimension {self.dimension}"
            )
        tables = self.vocabulary.component_tables().to(
            dtype=vectors.dtype,
            device=vectors.device,
        )
        residual = vectors
        coordinates = []
        hard_slices = []
        ste_slices = []
        active_masks = []
        route_entropy = []
        selected_route_probability = []
        mean_route_probabilities = []
        support_logits = []
        support_probabilities = []
        expected_support = []

        # The configured stage count is static. torch.compile unrolls this
        # residual dependency while the expensive candidate dimensions remain
        # vectorized in each shared routing primitive.
        for slot, router in enumerate(self.routers):
            routing = self._route_residual(router, residual)
            route_index = routing.indices[..., 0]
            active = routing.active_mask[..., 0]
            active_float = active.to(vectors.dtype)
            ste_gate = routing.selected_weights[..., 0].to(vectors.dtype)
            atom = F.embedding(route_index, tables[slot, 1:])
            hard_slice = atom * active_float.unsqueeze(-1)
            ste_slice = atom * ste_gate.unsqueeze(-1)
            decoder_delta = torch.einsum(
                "...d,de->...e",
                ste_slice,
                self.readout.maps[slot].to(
                    dtype=vectors.dtype,
                    device=vectors.device,
                ),
            )
            residual = residual - decoder_delta

            coordinates.append(
                torch.where(active, route_index + 1, 0)
            )
            hard_slices.append(hard_slice)
            ste_slices.append(ste_slice)
            active_masks.append(active)
            probabilities = routing.probabilities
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
                    route_index.unsqueeze(-1),
                ).squeeze(-1)
            )
            mean_route_probabilities.append(
                probabilities.reshape(
                    -1,
                    probabilities.shape[-1],
                ).mean(dim=0)
            )
            support_logits.append(routing.support_logits)
            support_probabilities.append(routing.support_probabilities)
            expected_support.append(routing.expected_support)

        coordinates = torch.stack(coordinates, dim=-1)
        hard_slices = torch.stack(hard_slices, dim=-2)
        ste_slices = torch.stack(ste_slices, dim=-2)
        active_mask = torch.stack(active_masks, dim=-1)
        hard_vector = self.readout(hard_slices)
        ste_vector = self.readout(ste_slices)
        return FactorizedTokenization(
            ids=self.vocabulary.row_ids(coordinates),
            hard_vector=hard_vector,
            ste_vector=ste_vector,
            hard_slices=hard_slices,
            ste_slices=ste_slices,
            support_count=active_mask.sum(dim=-1),
            active_mask=active_mask,
            commitment_residual=vectors - hard_vector.detach(),
            codebook_residual=vectors.detach() - hard_vector,
            aux=IntercodeVAux(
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
                    expected_support,
                    dim=-1,
                ).sum(dim=-1),
                final_residual=residual,
            ),
        )

    def decode_ids(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.readout(self.vocabulary.embedding_slices(token_ids))


class IntercodeVEncoding(NamedTuple):
    """Tensor-only Intercode V output with one public scalar ID per vector."""

    ids: torch.Tensor
    hard_vector: torch.Tensor
    ste_vector: torch.Tensor
    hard_slices: torch.Tensor
    ste_slices: torch.Tensor
    support_count: torch.Tensor
    active_mask: torch.Tensor
    commitment_residual: torch.Tensor
    codebook_residual: torch.Tensor
    aux: IntercodeVAux
    context: IntercodeVContext


class IntercodeVCore(nn.Module):
    """Shared continuous coordinate map, residual VQ, and parallel decoder."""

    def __init__(
        self,
        dimension: int,
        slots: int,
        amplitudes: torch.Tensor,
        *,
        positions: int | None = None,
        maximum_amplitude: float | None = None,
        temperature: float = 0.4,
        support_temperature: float = 0.4,
        initial_active_bias: float = 0.0,
        radius_knee: float = 1.0,
        companding_gain: float = 1.0,
        output_radius: float = 1.0,
        maximum_decoded_radius: float = 16.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.conditioner = LearnedRadialRMSConditioner(
            dimension,
            positions=positions,
            radius_knee=radius_knee,
            companding_gain=companding_gain,
            output_radius=output_radius,
            maximum_decoded_radius=maximum_decoded_radius,
            eps=eps,
        )
        vocabulary = FactorizedSparseVocabulary(
            dimension,
            slots,
            amplitudes,
            maximum_amplitude=maximum_amplitude,
        )
        self.tokenizer = VariableSupportTokenizer(
            vocabulary,
            temperature=temperature,
            support_temperature=support_temperature,
            initial_active_bias=initial_active_bias,
            eps=eps,
        )
        self.dimension = int(dimension)
        self.slots = int(slots)

    @property
    def vocabulary(self) -> FactorizedSparseVocabulary:
        return self.tokenizer.vocabulary

    @property
    def readout(self) -> FactorizedSliceReadout:
        return self.tokenizer.readout

    @property
    def vocabulary_size(self) -> int:
        return self.tokenizer.vocabulary_size

    @property
    def bits_per_token(self) -> float:
        return self.tokenizer.bits_per_token

    def continuous_encode(
        self,
        vectors: torch.Tensor,
        *,
        context: IntercodeVContext | None = None,
    ) -> torch.Tensor:
        return self.conditioner.encode(vectors, context=context)

    def continuous_decode(
        self,
        vectors: torch.Tensor,
        *,
        context: IntercodeVContext | None = None,
        project: bool = False,
    ) -> torch.Tensor:
        return self.conditioner.decode(
            vectors,
            project=project,
            context=context,
        )

    def encode(self, vectors: torch.Tensor) -> IntercodeVEncoding:
        context = self.conditioner.context(vectors)
        tokenization = self.tokenizer(
            self.continuous_encode(vectors, context=context)
        )
        return IntercodeVEncoding(
            ids=tokenization.ids,
            hard_vector=tokenization.hard_vector,
            ste_vector=tokenization.ste_vector,
            hard_slices=tokenization.hard_slices,
            ste_slices=tokenization.ste_slices,
            support_count=tokenization.support_count,
            active_mask=tokenization.active_mask,
            commitment_residual=tokenization.commitment_residual,
            codebook_residual=tokenization.codebook_residual,
            aux=tokenization.aux,
            context=context,
        )

    def decode_slices(
        self,
        slices: torch.Tensor,
        *,
        project: bool = True,
        context: IntercodeVContext | None = None,
    ) -> torch.Tensor:
        conditioned = self.readout(slices)
        return self.continuous_decode(
            conditioned,
            project=project,
            context=context,
        )

    def decode_ids(
        self,
        token_ids: torch.Tensor,
        *,
        project: bool = True,
        context: IntercodeVContext | None = None,
    ) -> torch.Tensor:
        slices = self.vocabulary.embedding_slices(token_ids)
        return self.decode_slices(
            slices,
            project=project,
            context=context,
        )

    def continuous_round_trip(self, vectors: torch.Tensor) -> torch.Tensor:
        context = self.conditioner.context(vectors)
        return self.continuous_decode(
            self.continuous_encode(vectors, context=context),
            context=context,
        )

    def forward(self, vectors: torch.Tensor) -> IntercodeVEncoding:
        return self.encode(vectors)


# Compatibility name for callers written while the generic module was being
# extracted.  IntercodeVCore is the canonical public definition.
SparseTokenBottleneck = IntercodeVCore
