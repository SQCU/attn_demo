import torch


class TiedCoordinateBasis(torch.nn.Module):
    """Resolution-independent learned analysis and its exact adjoint.

    A coordinate network and ordered learned queries generate spatial rows A
    for the runtime rectangle. Reduced QR makes those rows orthonormal whenever
    the raster contains at least as many samples as basis rows. A learned
    row-orthogonal channel lift P packs several spatial coefficients into each
    token vector:

        analysis(x) = reshape(A x) P
        synthesis(z) = A^T reshape(z P^T)

    Parameter shapes depend on token/vector widths, never H, W, or H*W.
    """

    def __init__(self, spec):
        super().__init__()
        self.tokens = int(spec.codebook.tokens)
        self.dimension = int(spec.codebook.dim)
        self.channels = int(spec.experiment.channels)
        self.heads = int(
            getattr(spec.experiment, "field_basis_heads", 4)
        )
        coordinate_model = int(
            getattr(spec.experiment, "field_basis_model", spec.width.model)
        )
        if self.heads <= 0:
            raise ValueError("field basis head count must be positive")
        packed = self.heads * self.channels
        if packed > self.dimension:
            raise ValueError(
                "basis heads times channels cannot exceed token vector width"
            )

        self.coordinate_embedding = torch.nn.Sequential(
            torch.nn.Linear(4, coordinate_model, bias=True),
            torch.nn.SiLU(),
            torch.nn.Linear(coordinate_model, coordinate_model, bias=True),
            torch.nn.SiLU(),
        )
        self.spatial_queries = torch.nn.Parameter(
            torch.empty(
                self.tokens,
                self.heads,
                coordinate_model,
            ).normal_(std=spec.init.std)
        )
        channel_source = torch.randn(
            self.dimension,
            packed,
            dtype=torch.get_default_dtype(),
        )
        channel_frame = torch.linalg.qr(
            channel_source,
            mode="reduced",
        ).Q.transpose(0, 1)
        self.channel_frame = torch.nn.Parameter(channel_frame.contiguous())
        self.register_buffer(
            "log_scales",
            torch.zeros(self.tokens, self.dimension),
        )
        self.scale_momentum = float(
            getattr(
                spec.experiment,
                "field_coefficient_scale_momentum",
                0.05,
            )
        )
        self.scale_update = str(
            getattr(
                spec.experiment,
                "field_coefficient_scale_update",
                "ema",
            )
        )
        if self.scale_update not in ("ema", "frozen"):
            raise ValueError(
                "field coefficient scale update must be 'ema' or 'frozen'"
            )
        if not 0.0 < self.scale_momentum <= 1.0:
            raise ValueError("field coefficient scale momentum must lie in (0, 1]")
        self.eps = float(spec.norm.eps)

    @property
    def spatial_functions(self) -> int:
        return self.tokens * self.heads

    def channel_basis(self) -> torch.Tensor:
        return torch.linalg.qr(
            self.channel_frame.transpose(0, 1).float(),
            mode="reduced",
        ).Q.transpose(0, 1).to(self.channel_frame.dtype)

    def coefficient_scales(self) -> torch.Tensor:
        return self.log_scales.clamp(-12.0, 12.0).exp()

    def spatial_basis(
        self,
        layout,
        *,
        budget: int,
        dtype: torch.dtype,
        device,
    ) -> torch.Tensor:
        if budget <= 0 or budget > self.tokens:
            raise ValueError(f"budget must be between 1 and {self.tokens}")
        coordinates = layout.coordinates.to(device=device, dtype=dtype)
        features = self.coordinate_embedding(coordinates)
        raw = torch.einsum(
            "thm,nm->thn",
            self.spatial_queries[:budget].to(features.dtype),
            features,
        ).reshape(budget * self.heads, layout.samples)
        if layout.samples >= budget * self.heads:
            basis = torch.linalg.qr(
                raw.transpose(0, 1).float(),
                mode="reduced",
            ).Q.transpose(0, 1)
        else:
            # An overcomplete small-raster frame cannot have orthonormal rows.
            # Unit rows retain a defined adjoint and permit every positive
            # resolution without changing parameter shapes.
            basis = raw.float() / raw.float().norm(
                dim=-1,
                keepdim=True,
            ).clamp_min(self.eps)
        return basis.to(dtype).reshape(
            budget,
            self.heads,
            layout.samples,
        )

    def physical_analysis(
        self,
        field: torch.Tensor,
        layout,
        *,
        budget: int,
    ) -> torch.Tensor:
        if field.ndim != 3 or field.shape[1:] != (
            layout.samples,
            self.channels,
        ):
            raise ValueError("field values do not match the rectangular layout")
        if budget <= 0 or budget > self.tokens:
            raise ValueError(f"budget must be between 1 and {self.tokens}")
        spatial = self.spatial_basis(
            layout,
            budget=budget,
            dtype=field.dtype,
            device=field.device,
        )
        coefficients = torch.einsum(
            "thn,bnc->bthc",
            spatial,
            field - 0.5,
        ).reshape(
            field.shape[0],
            budget,
            self.heads * self.channels,
        )
        return torch.einsum(
            "btp,pd->btd",
            coefficients,
            self.channel_basis(),
        )

    def set_calibration_scales(
        self,
        field: torch.Tensor,
        layout,
        *,
        budget: int,
    ) -> None:
        with torch.no_grad():
            physical = self.physical_analysis(
                field,
                layout,
                budget=budget,
            )
            target = physical.float().pow(2).mean(dim=0).sqrt().clamp_min(
                self.eps
            )
            self.log_scales[:budget].copy_(target.log())

    def analysis(
        self,
        field: torch.Tensor,
        layout,
        *,
        budget: int,
    ) -> torch.Tensor:
        physical = self.physical_analysis(field, layout, budget=budget)
        if self.training and self.scale_update == "ema":
            with torch.no_grad():
                target = physical.float().pow(2).mean(dim=0).sqrt().clamp_min(
                    self.eps
                )
                self.log_scales[:budget].lerp_(
                    target.log(),
                    self.scale_momentum,
                )
        return physical / self.coefficient_scales()[:budget]

    def synthesis(
        self,
        vectors: torch.Tensor,
        layout,
    ) -> torch.Tensor:
        if (
            vectors.ndim != 3
            or vectors.shape[-1] != self.dimension
            or vectors.shape[1] <= 0
            or vectors.shape[1] > self.tokens
        ):
            raise ValueError(
                "basis synthesis requires [batch, token prefix, dimension]"
            )
        budget = vectors.shape[1]
        physical_vectors = (
            vectors * self.coefficient_scales()[:budget]
        )
        coefficients = torch.einsum(
            "btd,pd->btp",
            physical_vectors,
            self.channel_basis(),
        ).reshape(
            vectors.shape[0],
            budget,
            self.heads,
            self.channels,
        )
        spatial = self.spatial_basis(
            layout,
            budget=budget,
            dtype=vectors.dtype,
            device=vectors.device,
        )
        return 0.5 + torch.einsum(
            "thn,bthc->bnc",
            spatial,
            coefficients,
        )

    def projection(
        self,
        field: torch.Tensor,
        layout,
        *,
        budget: int,
    ) -> torch.Tensor:
        return self.synthesis(
            self.analysis(field, layout, budget=budget),
            layout,
        )
