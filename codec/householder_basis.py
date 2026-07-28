import torch


def principal_householder_vectors(
    samples: torch.Tensor,
    rank: int,
    *,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Householder QR vectors whose leading rows span the sample SVD basis.

    Samples are deliberately not mean-centered. The dominant colour field is
    therefore a legal first coefficient rather than an implicit decoder bias;
    the resulting linear map still fixes the origin.
    """
    if samples.ndim != 2:
        raise ValueError("basis samples must have shape [samples, dimension]")
    maximum_rank = min(samples.shape)
    if rank <= 0 or rank > maximum_rank:
        raise ValueError(
            f"basis rank must lie between 1 and {maximum_rank}"
        )

    # For the calibration regime samples << dimension, so the economical SVD
    # forms only the rows that can be supported by observed variation.
    rows = torch.linalg.svd(
        samples.float(),
        full_matrices=False,
    ).Vh[:rank]
    working = rows.transpose(0, 1).clone()
    dimension = working.shape[0]
    vectors = []
    for index in range(rank):
        column = working[index:, index]
        norm = column.norm()
        if float(norm) <= eps:
            raise ValueError("calibration basis is numerically rank deficient")
        sign = torch.where(
            column[0] >= 0,
            column.new_ones(()),
            -column.new_ones(()),
        )
        vector = column.clone()
        vector[0] = vector[0] + sign * norm
        vector = vector / vector.norm().clamp_min(eps)
        trailing = working[index:, index:]
        working[index:, index:] = trailing - 2.0 * vector[:, None] * (
            vector @ trailing
        )[None, :]
        padded = torch.zeros(
            dimension,
            dtype=vector.dtype,
            device=vector.device,
        )
        padded[index:] = vector
        vectors.append(padded)
    return torch.stack(vectors)


def progressive_coordinates(
    *,
    rank: int,
    group: int,
    groups: int,
    dimension: int,
) -> torch.Tensor:
    """Spread principal coordinates evenly through the causal token prefix."""
    if rank <= 0 or group <= 0 or groups <= 0:
        raise ValueError("rank, group width, and group count must be positive")
    if groups * group > dimension:
        raise ValueError("the requested token prefix exceeds the field")
    if rank > groups * group:
        raise ValueError("the basis rank does not fit in the token prefix")

    lanes = -(-rank // groups)
    if lanes > group:
        raise ValueError("not enough code axes to distribute the basis")
    coordinates = []
    for token_group in range(groups):
        for lane in range(lanes):
            coordinates.append(token_group * group + lane)
            if len(coordinates) == rank:
                break
        if len(coordinates) == rank:
            break
    return torch.tensor(coordinates, dtype=torch.long)


class HouseholderBasis(torch.nn.Module):
    """Trainable orthogonal field basis with an exact algebraic inverse."""

    def __init__(
        self,
        dimension: int,
        vectors: torch.Tensor,
        priority_coordinates: torch.Tensor,
        priority_scales: torch.Tensor | None = None,
        *,
        eps: float = 1e-8,
    ):
        super().__init__()
        vectors = torch.as_tensor(vectors)
        priority_coordinates = torch.as_tensor(
            priority_coordinates,
            dtype=torch.long,
            device=vectors.device,
        )
        if vectors.ndim != 2 or vectors.shape[1] != dimension:
            raise ValueError(
                "Householder vectors must have shape [rank, dimension]"
            )
        rank = vectors.shape[0]
        if priority_coordinates.shape != (rank,):
            raise ValueError("there must be one priority coordinate per vector")
        if (
            torch.any(priority_coordinates < 0)
            or torch.any(priority_coordinates >= dimension)
            or torch.unique(priority_coordinates).numel() != rank
        ):
            raise ValueError("priority coordinates must be unique and in range")
        if torch.any(vectors.norm(dim=1) <= eps):
            raise ValueError("every Householder vector must be nonzero")
        if priority_scales is None:
            priority_scales = torch.ones(
                rank,
                dtype=vectors.dtype,
                device=vectors.device,
            )
        priority_scales = torch.as_tensor(
            priority_scales,
            dtype=vectors.dtype,
            device=vectors.device,
        )
        if priority_scales.shape != (rank,):
            raise ValueError("there must be one scale per priority coordinate")
        if (
            not torch.isfinite(priority_scales).all()
            or torch.any(priority_scales <= eps)
        ):
            raise ValueError("every priority scale must be finite and positive")

        order = torch.full(
            (dimension,),
            -1,
            dtype=torch.long,
            device=vectors.device,
        )
        order[priority_coordinates] = torch.arange(
            rank,
            device=vectors.device,
        )
        remaining_output = torch.nonzero(order < 0, as_tuple=False).flatten()
        order[remaining_output] = torch.arange(
            rank,
            dimension,
            device=vectors.device,
        )
        coefficient_scales = torch.ones(
            dimension,
            dtype=vectors.dtype,
            device=vectors.device,
        )
        coefficient_scales[priority_coordinates] = priority_scales

        self.dimension = dimension
        self.eps = eps
        self.vectors = torch.nn.Parameter(vectors.clone())
        self.register_buffer("analysis_order", order)
        self.register_buffer("synthesis_order", torch.argsort(order))
        self.register_buffer(
            "priority_coordinates",
            priority_coordinates.clone(),
        )
        self.register_buffer("coefficient_scales", coefficient_scales)

    def _reflect(
        self,
        values: torch.Tensor,
        vector: torch.Tensor,
    ) -> torch.Tensor:
        unit = vector / vector.norm().clamp_min(self.eps)
        projection = (values * unit).sum(dim=-1, keepdim=True)
        return values - 2.0 * projection * unit

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        if values.shape[-1] != self.dimension:
            raise ValueError("the field width does not match the learned basis")
        result = values
        for vector in self.vectors:
            result = self._reflect(result, vector)
        result = result.index_select(-1, self.analysis_order)
        return result / self.coefficient_scales

    def inverse(self, coefficients: torch.Tensor) -> torch.Tensor:
        if coefficients.shape[-1] != self.dimension:
            raise ValueError(
                "the coefficient width does not match the learned basis"
            )
        result = coefficients * self.coefficient_scales
        result = result.index_select(-1, self.synthesis_order)
        for vector in reversed(self.vectors.unbind(0)):
            result = self._reflect(result, vector)
        return result
