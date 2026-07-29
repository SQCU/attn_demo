"""Canonical packed radial coordinates used by Intercode IV and successors.

Encoder and decoder vectors are paired as complex-like planes.  Within each
plane, direction is preserved and only radius is reparameterized.  Shared
per-position/per-axis RMS units reproduce the successful Morton codec's
conditioning before this radial map; they are model state, never per-input
side information.  The radial map sends every finite radius into the unit
disk, contains exact zero, and retains magnitude through an analytic inverse.

For a pair radius ``r``:

    raw = r / (r + knee)
    compact = sqrt(log1p(raw / scale) / log1p(1 / scale))

``raw`` is the unbounded-latent analogue of dividing bounded PCM by its known
maximum.  It adds no transmitted scale: all units and compander parameters are
shared by both directions. Quantized points are projected into a finite-radius
decoder disk before inversion so Cartesian rounding cannot create an invalid
or singular magnitude; the unquantized diagnostic still uses the exact map.
"""

import math
from typing import NamedTuple

import torch


class IntercodeIVContext(NamedTuple):
    """One autograd-local analysis frame shared by an AE forward pass."""

    owner: int
    count: int
    frames: torch.Tensor
    scales: torch.Tensor
    frame_version: int
    scale_version: int


def _softplus_inverse(value: float) -> float:
    return math.log(math.expm1(value))


def _logit(value: float) -> float:
    return math.log(value) - math.log1p(-value)


class PackedDeltaReadout(torch.nn.Module):
    """Parallel private-slice readout for one packed categorical token.

    The public token has one scalar ID.  Its factorized embedding yields
    ``components`` delta vectors, which remain separate until this module.
    Identity maps followed by summation exactly reproduce the old four-token
    RVQ decoder; learned maps make that decoder strictly more expressive.
    """

    def __init__(self, dimension: int, components: int):
        super().__init__()
        if dimension <= 0 or components <= 0:
            raise ValueError("packed delta readout dimensions must be positive")
        self.maps = torch.nn.Parameter(
            torch.eye(int(dimension)).expand(
                int(components),
                -1,
                -1,
            ).clone()
        )
        self.dimension = int(dimension)
        self.components = int(components)

    def forward(self, slices: torch.Tensor) -> torch.Tensor:
        if slices.shape[-2:] != (self.components, self.dimension):
            raise ValueError(
                "packed delta slices must end in [components, dimension]"
            )
        mapped = torch.einsum(
            "...sd,sde->...se",
            slices,
            self.maps.to(dtype=slices.dtype, device=slices.device),
        )
        return mapped.sum(dim=-2)

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        maps = prefix + "maps"
        if maps not in state_dict:
            state_dict[maps] = self.maps.detach().clone()
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )


class IntercodeIV(torch.nn.Module):
    """Magnitude-preserving post-normalization around a vector quantizer."""

    def __init__(
        self,
        dimension: int,
        *,
        maximum_tokens: int = 0,
        components: int = 1,
        radius_knee: float = 1.0,
        companding_scale: float = 0.1,
        output_radius: float = 1.0,
        maximum_decoded_radius: float = 8.0,
        eps: float = 1e-6,
    ):
        super().__init__()
        if dimension <= 0 or dimension % 2:
            raise ValueError(
                "Intercode IV requires a positive even vector dimension"
            )
        if maximum_tokens < 0:
            raise ValueError("Intercode IV maximum token count cannot be negative")
        if components <= 0:
            raise ValueError("Intercode IV needs at least one delta-vector slice")
        if radius_knee <= 0.0 or not math.isfinite(radius_knee):
            raise ValueError("Intercode IV radius knee must be finite and positive")
        if not 0.0 < companding_scale < 1.0:
            raise ValueError(
                "Intercode IV companding scale must lie strictly between zero and one"
            )
        if not 0.0 < output_radius <= 1.0:
            raise ValueError("Intercode IV output radius must lie in (0, 1]")
        if maximum_decoded_radius <= 0.0 or not math.isfinite(
            maximum_decoded_radius
        ):
            raise ValueError(
                "Intercode IV decoded-radius limit must be finite and positive"
            )
        if eps <= 0.0:
            raise ValueError("Intercode IV epsilon must be positive")

        self._radius_knee = torch.nn.Parameter(
            torch.tensor(_softplus_inverse(radius_knee))
        )
        self._companding_scale = torch.nn.Parameter(
            torch.tensor(_logit(companding_scale))
        )
        self.register_buffer(
            "output_radius",
            torch.tensor(float(output_radius)),
        )
        self.axis_log_scales = torch.nn.Parameter(
            torch.zeros(int(maximum_tokens), int(dimension))
        )
        self.axis_frame_parameters = torch.nn.Parameter(
            torch.eye(int(dimension)).expand(
                int(maximum_tokens),
                -1,
                -1,
            ).clone()
        )
        self.slice_readouts = torch.nn.Parameter(
            torch.eye(int(dimension)).expand(
                int(components),
                -1,
                -1,
            ).clone()
        )
        self.dimension = int(dimension)
        self.maximum_tokens = int(maximum_tokens)
        self.components = int(components)
        self.maximum_decoded_radius = float(maximum_decoded_radius)
        self.eps = float(eps)
        # Full-rate evaluation calls the same trainable analysis frame from
        # encode and decode without changing parameters.  Cache only detached
        # evaluation results; grad-enabled calls always rebuild QR so graphs
        # are never retained or shared across optimization steps.
        self._inference_axis_frame_cache = None
        self._inference_axis_scale_cache = None

    def train(self, mode: bool = True):
        if mode:
            self._inference_axis_frame_cache = None
            self._inference_axis_scale_cache = None
        return super().train(mode)

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        """Lift the first radial-only Intercode IV checkpoints losslessly."""
        axis_scales = prefix + "axis_log_scales"
        axis_frames = prefix + "axis_frame_parameters"
        slice_readouts = prefix + "slice_readouts"
        if axis_scales not in state_dict:
            state_dict[axis_scales] = self.axis_log_scales.detach().clone()
        if axis_frames not in state_dict:
            state_dict[axis_frames] = (
                self.axis_frame_parameters.detach().clone()
            )
        if slice_readouts not in state_dict:
            state_dict[slice_readouts] = self.slice_readouts.detach().clone()
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def radius_knee(self) -> torch.Tensor:
        return torch.nn.functional.softplus(self._radius_knee) + self.eps

    def companding_scale(self) -> torch.Tensor:
        scale = torch.sigmoid(self._companding_scale)
        return scale.clamp(self.eps, 1.0 - self.eps)

    def axis_scales(
        self,
        count: int,
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        """Per-position/per-axis units, with identity units past the rate cap."""
        if count < 0:
            raise ValueError("Intercode IV token count cannot be negative")
        available = min(count, self.maximum_tokens)
        if not count:
            return torch.empty(
                0,
                self.dimension,
                dtype=dtype,
                device=device,
            )

        cache_key = None
        if not self.training and not torch.is_grad_enabled():
            cache_key = (
                count,
                dtype,
                device,
                self.axis_log_scales.data_ptr(),
                self.axis_log_scales._version,
            )
            cached = self._inference_axis_scale_cache
            if cached is not None and cached[0] == cache_key:
                return cached[1]

        if available:
            scales = (
                self.axis_log_scales[:available]
                .clamp(-12.0, 12.0)
                .exp()
                .to(dtype=dtype, device=device)
            )
            if count > available:
                scales = torch.cat(
                    (
                        scales,
                        torch.ones(
                            count - available,
                            self.dimension,
                            dtype=dtype,
                            device=device,
                        ),
                    ),
                    dim=0,
                )
        else:
            scales = torch.ones(
                count,
                self.dimension,
                dtype=dtype,
                device=device,
            )
        if cache_key is not None:
            self._inference_axis_scale_cache = (cache_key, scales)
        return scales

    def axis_frames(
        self,
        count: int,
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        """Exactly orthogonal per-position analysis frames."""
        if count < 0:
            raise ValueError("Intercode IV token count cannot be negative")
        available = min(count, self.maximum_tokens)
        if not count:
            return torch.empty(
                0,
                self.dimension,
                self.dimension,
                dtype=dtype,
                device=device,
            )

        cache_key = None
        if not self.training and not torch.is_grad_enabled():
            cache_key = (
                count,
                dtype,
                device,
                self.axis_frame_parameters.data_ptr(),
                self.axis_frame_parameters._version,
            )
            cached = self._inference_axis_frame_cache
            if cached is not None and cached[0] == cache_key:
                return cached[1]

        if available:
            parameters = self.axis_frame_parameters[:available]
            frames = torch.linalg.qr(
                parameters.transpose(-1, -2).float(),
                mode="reduced",
            ).Q.transpose(-1, -2)
            frames = frames.to(dtype=dtype, device=device)
            if count > available:
                frames = torch.cat(
                    (
                        frames,
                        torch.eye(
                            self.dimension,
                            dtype=dtype,
                            device=device,
                        ).expand(count - available, -1, -1),
                    ),
                    dim=0,
                )
        else:
            frames = torch.eye(
                self.dimension,
                dtype=dtype,
                device=device,
            ).expand(count, -1, -1)
        if cache_key is not None:
            self._inference_axis_frame_cache = (cache_key, frames)
        return frames

    def context(
        self,
        vectors: torch.Tensor,
    ) -> IntercodeIVContext:
        """Construct one same-graph frame for encode/decode/loss reuse.

        The context is intentionally explicit and versioned.  It may be
        threaded through branches of one forward graph, but it cannot silently
        retain an autograd graph across an optimizer update.
        """
        if vectors.ndim != 3 or vectors.shape[-1] != self.dimension:
            raise ValueError(
                "Intercode IV context requires [batch, tokens, dimension]"
            )
        count = int(vectors.shape[1])
        return IntercodeIVContext(
            owner=id(self),
            count=count,
            # QR already works in fp32 in axis_frames.  Keep that canonical
            # result and cast from the same graph at each consuming branch.
            frames=self.axis_frames(
                count,
                dtype=torch.float32,
                device=vectors.device,
            ),
            # exp is evaluated in the parameter's native dtype before each
            # historical call cast it to its input dtype.
            scales=self.axis_scales(
                count,
                dtype=self.axis_log_scales.dtype,
                device=vectors.device,
            ),
            frame_version=self.axis_frame_parameters._version,
            scale_version=self.axis_log_scales._version,
        )

    def _validate_context(
        self,
        context: IntercodeIVContext,
        vectors: torch.Tensor,
    ) -> None:
        if context.owner != id(self):
            raise ValueError("Intercode IV context belongs to another module")
        if vectors.ndim != 3 or context.count != int(vectors.shape[1]):
            raise ValueError("Intercode IV context token count does not match")
        if (
            context.frames.device != vectors.device
            or context.scales.device != vectors.device
        ):
            raise ValueError("Intercode IV context device does not match")
        if (
            context.frame_version != self.axis_frame_parameters._version
            or context.scale_version != self.axis_log_scales._version
        ):
            raise ValueError(
                "Intercode IV context cannot cross a parameter update"
            )

    def _rotate_axes(
        self,
        vectors: torch.Tensor,
        *,
        context: IntercodeIVContext | None = None,
    ) -> torch.Tensor:
        if vectors.ndim != 3 or not self.maximum_tokens:
            return vectors
        if context is None:
            frames = self.axis_frames(
                int(vectors.shape[1]),
                dtype=vectors.dtype,
                device=vectors.device,
            )
        else:
            self._validate_context(context, vectors)
            frames = context.frames.to(
                dtype=vectors.dtype,
                device=vectors.device,
            )
        return torch.einsum("btr,tdr->btd", vectors, frames)

    def _unrotate_axes(
        self,
        vectors: torch.Tensor,
        *,
        context: IntercodeIVContext | None = None,
    ) -> torch.Tensor:
        if vectors.ndim != 3 or not self.maximum_tokens:
            return vectors
        if context is None:
            frames = self.axis_frames(
                int(vectors.shape[1]),
                dtype=vectors.dtype,
                device=vectors.device,
            )
        else:
            self._validate_context(context, vectors)
            frames = context.frames.to(
                dtype=vectors.dtype,
                device=vectors.device,
            )
        return torch.einsum("btd,tdr->btr", vectors, frames)

    def set_axis_scales_(self, vectors: torch.Tensor) -> None:
        """Calibrate the old codec's paired physical units at each code slot."""
        if vectors.ndim != 3 or vectors.shape[-1] != self.dimension:
            raise ValueError(
                "axis-scale calibration requires [batch, tokens, dimension]"
            )
        count = int(vectors.shape[1])
        if count > self.maximum_tokens:
            raise ValueError(
                "axis-scale calibration exceeds the configured token capacity"
            )
        rotated = self._rotate_axes(vectors.detach())
        targets = (
            rotated
            .float()
            .square()
            .mean(dim=0)
            .sqrt()
            .clamp_min(self.eps)
        )
        with torch.no_grad():
            self.axis_log_scales[:count].copy_(
                targets.log().to(self.axis_log_scales.dtype)
            )

    def _normalize_axes(
        self,
        vectors: torch.Tensor,
        *,
        context: IntercodeIVContext | None = None,
    ) -> torch.Tensor:
        if vectors.ndim != 3 or not self.maximum_tokens:
            return vectors
        rotated = self._rotate_axes(vectors, context=context)
        if context is None:
            scales = self.axis_scales(
                int(vectors.shape[1]),
                dtype=vectors.dtype,
                device=vectors.device,
            )
        else:
            self._validate_context(context, vectors)
            scales = context.scales.to(
                dtype=vectors.dtype,
                device=vectors.device,
            )
        return rotated / scales.unsqueeze(0)

    def _restore_axes(
        self,
        vectors: torch.Tensor,
        *,
        context: IntercodeIVContext | None = None,
    ) -> torch.Tensor:
        if vectors.ndim != 3 or not self.maximum_tokens:
            return vectors
        if context is None:
            scales = self.axis_scales(
                int(vectors.shape[1]),
                dtype=vectors.dtype,
                device=vectors.device,
            )
        else:
            self._validate_context(context, vectors)
            scales = context.scales.to(
                dtype=vectors.dtype,
                device=vectors.device,
            )
        return self._unrotate_axes(
            vectors * scales.unsqueeze(0),
            context=context,
        )

    def sparse_pursuit_loss(
        self,
        vectors: torch.Tensor,
        *,
        active: int,
        context: IntercodeIVContext | None = None,
    ) -> torch.Tensor:
        """Teach each learned frame to expose its energy in few coordinates."""
        if vectors.ndim != 3 or vectors.shape[-1] != self.dimension:
            raise ValueError(
                "sparse pursuit requires [batch, tokens, dimension] vectors"
            )
        if active <= 0 or active > self.dimension:
            raise ValueError("sparse pursuit support must fit the vector width")
        rotated = self._rotate_axes(
            vectors.float(),
            context=context,
        )
        indices = rotated.abs().topk(active, dim=-1).indices
        selected = rotated.gather(-1, indices)
        sparse = torch.zeros_like(rotated).scatter(-1, indices, selected)
        residual = rotated - sparse
        energy = rotated.detach().square().mean(dim=-1).clamp_min(self.eps)
        return (residual.square().mean(dim=-1) / energy).mean()

    def _pairs(self, vectors: torch.Tensor) -> torch.Tensor:
        if vectors.ndim < 2 or vectors.shape[-1] != self.dimension:
            raise ValueError(
                f"Intercode IV vectors must end in dimension {self.dimension}"
            )
        return vectors.reshape(*vectors.shape[:-1], self.dimension // 2, 2)

    def _direction_radius(
        self,
        pairs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Keep numerically sensitive radial algebra in fp32 under mixed
        # precision, but do not silently discard fp64 when checking the exact
        # inverse.
        work_dtype = (
            torch.float64
            if pairs.dtype == torch.float64
            else torch.float32
        )
        working = pairs.to(dtype=work_dtype)
        squared_radius = working.square().sum(dim=-1, keepdim=True)
        # sqrt has an undefined derivative at the exact zero codeword.  The
        # epsilon branch is the continuous finite-gradient extension used only
        # inside that tiny ball; direction is still exactly zero for the zero
        # vector.  Outside it, this is the ordinary Euclidean radius exactly.
        radius = squared_radius.clamp_min(self.eps**2).sqrt()
        direction = working / radius
        return direction, radius

    def encode(
        self,
        vectors: torch.Tensor,
        *,
        context: IntercodeIVContext | None = None,
    ) -> torch.Tensor:
        """Map finite vectors into Cartesian coordinates in paired unit disks."""
        normalized = self._normalize_axes(vectors, context=context)
        pairs = self._pairs(normalized)
        direction, radius = self._direction_radius(pairs)
        knee = self.radius_knee().to(dtype=radius.dtype, device=radius.device)
        scale = self.companding_scale().to(dtype=radius.dtype, device=radius.device)
        raw_radius = radius / (radius + knee)
        log_radius = torch.log1p(raw_radius / scale) / torch.log1p(
            scale.reciprocal()
        )
        bounded_radius = (
            self.output_radius.to(dtype=radius.dtype, device=radius.device)
            * log_radius.clamp_min(0.0).sqrt()
        )
        encoded = direction * bounded_radius
        return encoded.reshape_as(normalized).to(vectors.dtype)

    def project(self, vectors: torch.Tensor) -> torch.Tensor:
        """Project a finite code row into the decoder's nonsingular disk."""
        pairs = self._pairs(vectors)
        direction, radius = self._direction_radius(pairs)
        knee = self.radius_knee().to(dtype=radius.dtype, device=radius.device)
        scale = self.companding_scale().to(
            dtype=radius.dtype,
            device=radius.device,
        )
        raw_limit = self.maximum_decoded_radius / (
            self.maximum_decoded_radius + knee
        )
        log_limit = torch.log1p(raw_limit / scale) / torch.log1p(
            scale.reciprocal()
        )
        maximum = (
            self.output_radius.to(dtype=radius.dtype, device=radius.device)
            * log_limit.sqrt()
        )
        projected_radius = radius.clamp_max(maximum)
        projected = direction * projected_radius
        return projected.reshape_as(vectors).to(vectors.dtype)

    def decode(
        self,
        vectors: torch.Tensor,
        *,
        project: bool = True,
        context: IntercodeIVContext | None = None,
    ) -> torch.Tensor:
        """Invert bounded radial coordinates back into decoder-vector units."""
        bounded = self.project(vectors) if project else vectors
        pairs = self._pairs(bounded)
        direction, bounded_radius = self._direction_radius(pairs)
        output_radius = self.output_radius.to(
            dtype=bounded_radius.dtype,
            device=bounded_radius.device,
        )
        unit_radius = (
            bounded_radius / output_radius
        ).clamp(0.0, 1.0 - self.eps)
        scale = self.companding_scale().to(
            dtype=bounded_radius.dtype,
            device=bounded_radius.device,
        )
        raw_radius = scale * torch.expm1(
            unit_radius.square() * torch.log1p(scale.reciprocal())
        )
        raw_radius = raw_radius.clamp(0.0, 1.0 - self.eps)
        radius = (
            self.radius_knee().to(
                dtype=bounded_radius.dtype,
                device=bounded_radius.device,
            )
            * raw_radius
            / (1.0 - raw_radius)
        )
        decoded = direction * radius
        normalized = decoded.reshape_as(vectors).to(vectors.dtype)
        return self._restore_axes(normalized, context=context)

    def decode_slices(
        self,
        slices: torch.Tensor,
        *,
        project: bool = True,
        context: IntercodeIVContext | None = None,
    ) -> torch.Tensor:
        """Read private delta slices in parallel, then restore decoder units.

        At initialization every slice readout is identity, so this is exactly
        ``decode(slices.sum(-2))``.  Keeping the slice axis until this point
        preserves the four old RVQ-stage meanings while still exposing only
        one scalar categorical token in the public stream.
        """
        if (
            slices.ndim < 3
            or slices.shape[-2] != self.components
            or slices.shape[-1] != self.dimension
        ):
            raise ValueError(
                "Intercode IV slices must end in [components, dimension]"
            )
        readouts = self.slice_readouts.to(
            dtype=slices.dtype,
            device=slices.device,
        )
        parallel = torch.einsum(
            "...sd,sde->...se",
            slices,
            readouts,
        )
        return self.decode(
            parallel.sum(dim=-2),
            project=project,
            context=context,
        )

    forward = encode

    def extra_repr(self) -> str:
        return (
            f"dimension={self.dimension}, paired_radial=True, "
            f"components={self.components}, maximum_tokens={self.maximum_tokens}, "
            f"output_radius={float(self.output_radius):g}, "
            f"maximum_decoded_radius={self.maximum_decoded_radius:g}"
        )
