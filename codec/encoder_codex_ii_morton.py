import torch

from .encoder_codex_ii import SparseEncoding, token_quantizer_from_spec


def _orthonormal_rows(
    rows: int,
    columns: int,
    *,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Random Stiefel point with orthonormal rows, without a data-derived basis."""
    if rows > columns:
        raise ValueError("an orthonormal row bank cannot be wider than its field")
    # Reduced QR on the transpose is substantially cheaper than completing a
    # columns x columns orthogonal matrix.
    source = torch.randn(columns, rows, dtype=dtype)
    return torch.linalg.qr(source, mode="reduced").Q.transpose(0, 1).contiguous()


class LearnedMortonBasis(torch.nn.Module):
    """A tied learned analysis/synthesis basis over Morton-named field entries.

    Let U contain `rank` whole-field basis functions and R_t be a learned
    orthogonal coordinate system for token t. Analysis is causal matching
    pursuit in the learned field subspace:

        a = x U^T
        c_t = (R_t residual_t) / s_t
        residual_{t+1} = residual_t - R_t^T (s_t quantize(c_t))

    and synthesis from a token prefix is

        a' = sum_{t in prefix} R_t^T (s_t c'_t)
        x' = a' U.

    U is stored as [rank, Morton brick, brick feature], so synthesis is quite
    literally a Morton-ordered output unembedding.  No SVD, wavelet, raster
    feature, or progressive-coordinate scatter initializes U or the rotations.
    Sparsity comes only from the declared axis vocabulary. Each token gets a
    fresh learned rotation of the residual, so a four-stage token can contribute
    four new coefficients without a handwritten assignment of principal
    coordinates to token lanes.
    """

    def __init__(
        self,
        *,
        sequence: int,
        feature: int,
        tokens: int,
        code_dimension: int,
        rank: int,
        channels: int,
        orthogonality_probes: int,
        eps: float,
    ):
        super().__init__()
        dimension = sequence * feature
        if rank <= 0:
            raise ValueError("learned Morton basis rank must be positive")
        if rank > dimension:
            raise ValueError(
                "learned Morton basis rank exceeds the field dimension"
            )
        if code_dimension > rank:
            raise ValueError(
                "codebook.dim cannot exceed the learned Morton basis rank"
            )
        if channels <= 0 or feature % channels:
            raise ValueError(
                "field feature width must divide into the configured channels"
            )

        dtype = torch.get_default_dtype()
        field = _orthonormal_rows(rank, dimension, dtype=dtype)
        # Q has orthonormal columns [rank, code dimension]; transpose it so
        # each token analyzes one learned orthonormal slice of the larger field
        # subspace. Different tokens may span different slices.
        rotations = torch.linalg.qr(
            torch.randn(tokens, rank, code_dimension, dtype=dtype),
            mode="reduced",
        ).Q.transpose(-1, -2)
        self.field = torch.nn.Parameter(
            field.reshape(rank, sequence, feature)
        )
        self.frame = torch.nn.Parameter(
            rotations.reshape(tokens, code_dimension, rank)
        )
        # Scaling belongs to an analyzed axis, not to a latent coordinate.
        # This placement is essential: division in analysis and multiplication
        # in both the residual update and synthesis cancel exactly.  Scaling
        # latent coordinates before an overlapping rotation instead changes
        # the metric, turning a prefix into an oblique projection that later
        # tokens must cancel.
        self.register_buffer(
            "log_scales",
            torch.zeros(tokens, code_dimension, dtype=dtype),
        )
        self.sequence = sequence
        self.feature = feature
        self.tokens = tokens
        self.code_dimension = code_dimension
        self.rank = rank
        self.channels = channels
        self.cells = feature // channels
        self.orthogonality_probes = orthogonality_probes
        self.eps = eps

    def _check_ordinals(self, ordinals: torch.Tensor) -> None:
        if ordinals.ndim != 1 or ordinals.numel() != self.sequence:
            raise ValueError("ordinals must name every configured Morton brick")
        if (
            torch.any(ordinals < 0)
            or torch.any(ordinals >= self.sequence)
            or torch.unique(ordinals).numel() != self.sequence
        ):
            raise ValueError("Morton brick ordinals must be a permutation")

    def field_functions(self, ordinals: torch.Tensor) -> torch.Tensor:
        """[rank, sequence, feature], normalized and gathered by Morton name."""
        self._check_ordinals(ordinals)
        flat = self.field.flatten(1)
        normalized = flat / flat.norm(dim=1, keepdim=True).clamp_min(self.eps)
        return normalized.reshape_as(self.field).index_select(1, ordinals)

    def token_frame(self) -> torch.Tensor:
        """[tokens, code dimension, rank], exactly row-orthogonal.

        A soft Gram penalty was insufficient once DC and AC objectives both
        became strong: the rotations learned a non-orthogonal scale/shear and
        causal residual subtraction ceased to be an inverse update. Reduced QR
        makes the parameter merely a chart; the coding operator itself always
        lies on the Stiefel manifold.
        """
        return torch.linalg.qr(
            self.frame.transpose(-1, -2).float(),
            mode="reduced",
        ).Q.transpose(-1, -2).to(self.frame.dtype)

    def latent_scales(self) -> torch.Tensor:
        return self.log_scales.clamp(-12.0, 12.0).exp()

    def field_coordinates(
        self,
        bricks: torch.Tensor,
        ordinals: torch.Tensor,
    ) -> torch.Tensor:
        if bricks.ndim != 3 or bricks.shape[1:] != (
            self.sequence,
            self.feature,
        ):
            raise ValueError(
                "field must have shape "
                f"[batch, {self.sequence}, {self.feature}]"
            )
        functions = self.field_functions(ordinals)
        return torch.einsum("bnf,rnf->br", bricks, functions)

    def _scale_targets(
        self,
        latent: torch.Tensor,
        frame: torch.Tensor,
    ) -> torch.Tensor:
        """RMS units of each physical token axis before causal subtraction.

        Measuring the continuously depleted residual makes late scales tend to
        zero when the token frames overlap. A finite quantization error then
        divided by those tiny units produces an unstable cancellation cascade.
        Direct axis statistics remain a well-conditioned diagonal change of
        units; scale still cancels exactly in every analysis/update/synthesis
        triple.
        """
        coefficients = torch.einsum("br,tdr->btd", latent, frame)
        return coefficients.float().pow(2).mean(dim=0).sqrt().clamp_min(
            self.eps
        )

    def set_calibration_scales(
        self,
        bricks: torch.Tensor,
        ordinals: torch.Tensor,
    ) -> None:
        """Initialize axis units, never the learned basis directions."""
        with torch.no_grad():
            functions = self.field_functions(ordinals)
            latent = torch.einsum("bnf,rnf->br", bricks, functions)
            scales = self._scale_targets(latent, self.token_frame())
            self.log_scales.copy_(scales.log())

    def learning_losses(
        self,
        bricks: torch.Tensor,
        ordinals: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Online KLT and coefficient-conditioning objectives.

        The projection term is the differentiable version of fitting the SVD
        subspace used by the Householder control. The scale target is detached:
        it changes coefficient units without rewarding the field basis for
        changing the data variance it captures.
        """
        functions = self.field_functions(ordinals)
        latent = torch.einsum("bnf,rnf->br", bricks.float(), functions.float())
        projection = torch.einsum("br,rnf->bnf", latent, functions.float())
        subspace = projection.sub(bricks.float()).pow(2).mean()
        values = bricks.float().reshape(
            bricks.shape[0],
            self.sequence,
            self.channels,
            self.cells,
        )
        centered_values = values - values.mean(
            dim=(1, 3),
            keepdim=True,
        )
        centered = centered_values.reshape_as(bricks)
        centered_latent = torch.einsum(
            "bnf,rnf->br",
            centered,
            functions.float(),
        )
        centered_projection = torch.einsum(
            "br,rnf->bnf",
            centered_latent,
            functions.float(),
        )
        centered_error = centered_projection.sub(centered).pow(2).mean(
            dim=(1, 2)
        )
        centered_energy = centered.pow(2).mean(dim=(1, 2)).clamp_min(
            self.eps
        )
        dc = (values - centered_values).reshape_as(bricks)
        dc_latent = torch.einsum(
            "bnf,rnf->br",
            dc,
            functions.float(),
        )
        dc_projection = torch.einsum(
            "br,rnf->bnf",
            dc_latent,
            functions.float(),
        )
        dc_error = dc_projection.sub(dc).pow(2).mean(dim=(1, 2))
        dc_energy = dc.pow(2).mean(dim=(1, 2)).clamp_min(self.eps)
        target_scales = self._scale_targets(
            latent,
            self.token_frame().float(),
        )
        scale_calibration = (
            self.log_scales - target_scales.detach().log()
        ).pow(2).mean()
        return {
            "subspace": subspace,
            "centered_subspace": (centered_error / centered_energy).mean(),
            "dc_subspace": (dc_error / dc_energy).mean(),
            "scale_calibration": scale_calibration,
        }

    def synthesis(
        self,
        groups: torch.Tensor,
        ordinals: torch.Tensor,
    ) -> torch.Tensor:
        """Decode one supplied prefix to a Morton-ordered field."""
        if groups.ndim != 3 or groups.shape[-1] != self.code_dimension:
            raise ValueError(
                "coded groups must have shape "
                f"[batch, budget, {self.code_dimension}]"
            )
        budget = groups.shape[1]
        if budget <= 0 or budget > self.tokens:
            raise ValueError(f"budget must be between 1 and {self.tokens}")
        frame = self.token_frame()[:budget]
        physical = groups * self.latent_scales()[:budget]
        latent = torch.einsum("btd,tdr->br", physical, frame)
        return torch.einsum(
            "br,rnf->bnf",
            latent,
            self.field_functions(ordinals),
        )

    def synthesis_prefixes(
        self,
        groups: torch.Tensor,
        ordinals: torch.Tensor,
        budgets: tuple[int, ...],
    ) -> torch.Tensor:
        """[prefix, batch, Morton brick, feature] in one cumulative pass."""
        if groups.ndim != 3 or groups.shape[-1] != self.code_dimension:
            raise ValueError(
                "coded groups must have shape "
                f"[batch, budget, {self.code_dimension}]"
            )
        available = groups.shape[1]
        if not budgets:
            raise ValueError("at least one decode budget is required")
        if any(budget <= 0 or budget > available for budget in budgets):
            raise ValueError("a decode budget lies outside the supplied prefix")

        contributions = torch.einsum(
            "btd,tdr->btr",
            groups * self.latent_scales()[:available],
            self.token_frame()[:available],
        )
        cumulative = contributions.cumsum(dim=1)
        indices = torch.tensor(
            [budget - 1 for budget in budgets],
            dtype=torch.long,
            device=groups.device,
        )
        latent = cumulative.index_select(1, indices)
        fields = torch.einsum(
            "bkr,rnf->kbnf",
            latent,
            self.field_functions(ordinals),
        )
        return fields

    def geometry_losses(self) -> dict[str, torch.Tensor]:
        """Dimensionless deviations from an orthonormal basis and tight frame."""
        functions = self.field.flatten(1)
        functions = functions / functions.norm(
            dim=1,
            keepdim=True,
        ).clamp_min(self.eps)
        if self.orthogonality_probes:
            probes = torch.empty(
                self.orthogonality_probes,
                self.rank,
                dtype=functions.dtype,
                device=functions.device,
            ).bernoulli_(0.5).mul_(2.0).sub_(1.0)
            projected = (probes @ functions) @ functions.transpose(0, 1)
            basis_orthogonality = projected.sub(probes).pow(2).mean()
        else:
            basis_gram = functions @ functions.transpose(0, 1)
            basis_identity = torch.eye(
                self.rank,
                dtype=basis_gram.dtype,
                device=basis_gram.device,
            )
            basis_orthogonality = (
                basis_gram - basis_identity
            ).pow(2).sum() / self.rank

        frame = self.token_frame()
        frame_gram = frame @ frame.transpose(-1, -2)
        frame_identity = torch.eye(
            self.code_dimension,
            dtype=frame_gram.dtype,
            device=frame_gram.device,
        )
        return {
            "basis_orthogonality": (
                basis_orthogonality
            ),
            "frame_tightness": (
                frame_gram - frame_identity.unsqueeze(0)
            ).pow(2).sum() / (self.tokens * self.code_dimension),
        }

    def sparse_pursuit_loss(
        self,
        bricks: torch.Tensor,
        ordinals: torch.Tensor,
        *,
        stages: int,
        budgets: tuple[int, ...],
    ) -> torch.Tensor:
        """Teach token order with an unquantized sparse-coding surrogate.

        The hard vocabulary supplies `stages` axis updates per token, but its
        straight-through gradient says little about which axes an early token
        should expose. This parallel objective runs the same causal residual
        geometry while retaining the largest `stages` exact coefficients. It
        rewards frames whose sparse axes remove latent energy early, without
        naming an image frequency, patch, basis function, or spatial scale.
        """
        if stages <= 0 or stages > self.code_dimension:
            raise ValueError("sparse pursuit stages must fit the token width")
        if not budgets or any(
            budget <= 0 or budget > self.tokens for budget in budgets
        ):
            raise ValueError("sparse pursuit budget lies outside the token range")

        latent = self.field_coordinates(bricks, ordinals).float()
        residual = latent
        frame = self.token_frame().float()
        requested = set(budgets)
        prefix_errors = []
        initial_energy = latent.detach().pow(2).mean(dim=1).clamp_min(self.eps)
        for token in range(self.tokens):
            coefficient = torch.einsum(
                "br,dr->bd",
                residual,
                frame[token],
            )
            indices = coefficient.abs().topk(stages, dim=-1).indices
            selected = coefficient.gather(-1, indices)
            sparse = torch.zeros_like(coefficient).scatter(
                -1,
                indices,
                selected,
            )
            residual = residual - torch.einsum(
                "bd,dr->br",
                sparse,
                frame[token],
            )
            if token + 1 in requested:
                prefix_errors.append(
                    residual.pow(2).mean(dim=1) / initial_energy
                )
        if len(prefix_errors) != len(budgets):
            raise RuntimeError("failed to collect every sparse pursuit prefix")
        return torch.stack(prefix_errors).mean()


class Encoder(torch.nn.Module):
    """Learned global Morton basis plus ordered sparse coefficient tokens."""

    def __init__(
        self,
        spec,
        amplitudes: torch.Tensor,
        *,
        trainable_amplitudes: bool,
    ):
        super().__init__()
        self.feature = spec.width.brick
        self.group = spec.codebook.dim
        self.sequence = spec.field.bricks
        self.tokens = spec.codebook.tokens
        self.budgets = tuple(
            int(value) for value in spec.experiment.train_budgets
        )
        self.scale_momentum = float(
            getattr(spec.experiment, "coefficient_scale_momentum", 0.05)
        )
        rank = int(spec.experiment.morton_basis_rank)
        channels = int(getattr(spec.experiment, "channels", 1))
        orthogonality_probes = int(
            getattr(spec.experiment, "basis_orthogonality_probes", 0)
        )
        if orthogonality_probes < 0:
            raise ValueError("basis orthogonality probe count cannot be negative")
        self.basis = LearnedMortonBasis(
            sequence=self.sequence,
            feature=self.feature,
            tokens=self.tokens,
            code_dimension=self.group,
            rank=rank,
            channels=channels,
            orthogonality_probes=orthogonality_probes,
            eps=spec.norm.eps,
        )
        self.quantizer = token_quantizer_from_spec(
            spec,
            amplitudes,
            trainable_amplitudes=trainable_amplitudes,
        )

    def set_calibration_scales(
        self,
        bricks: torch.Tensor,
        ordinals: torch.Tensor,
    ) -> None:
        """Fit paired units to the residual produced by the sparse prefix.

        Every token is calibrated after applying the preceding hard quantized
        updates. This prevents an overlapping late frame from retaining the
        large gain of a DC direction that earlier tokens already removed.
        """
        with torch.no_grad():
            latent_residual = self.basis.field_coordinates(bricks, ordinals)
            rotations = self.basis.token_frame()
            for token in range(self.tokens):
                physical = torch.einsum(
                    "br,dr->bd",
                    latent_residual,
                    rotations[token],
                )
                target = physical.float().pow(2).mean(dim=0).sqrt().clamp_min(
                    self.basis.eps
                )
                self.basis.log_scales[token].copy_(target.log())
                normalized = physical / target
                tokenization = self.quantizer(
                    normalized.unsqueeze(1),
                    metric=target.reshape(1, 1, -1),
                )
                passthrough = tokenization.passthrough
                latent_residual = latent_residual - torch.einsum(
                    "bd,dr->br",
                    passthrough.squeeze(1) * target,
                    rotations[token],
                )

    def _causal_coefficients(
        self,
        bricks: torch.Tensor,
        ordinals: torch.Tensor,
        budget: int,
        *,
        update_scales: bool,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        latent_residual = self.basis.field_coordinates(bricks, ordinals)
        rotations = self.basis.token_frame()
        ids = []
        quantized = []
        passthrough = []
        coefficient_residuals = []
        codebook_residuals = []
        quantized_slices = []
        passthrough_slices = []
        coefficients = []
        for token in range(budget):
            physical_coefficient = torch.einsum(
                "br,dr->bd",
                latent_residual,
                rotations[token],
            )
            if update_scales:
                with torch.no_grad():
                    target = physical_coefficient.float().pow(2).mean(
                        dim=0
                    ).sqrt().clamp_min(self.basis.eps)
                    self.basis.log_scales[token].lerp_(
                        target.log(),
                        self.scale_momentum,
                    )
            scale = self.basis.latent_scales()[token]
            coefficient = physical_coefficient / scale
            tokenization = self.quantizer(
                coefficient.unsqueeze(1),
                metric=scale.reshape(1, 1, -1),
            )
            token_ids = tokenization.ids
            token_quantized = tokenization.quantized
            token_passthrough = tokenization.passthrough
            token_residual = tokenization.commitment_residual
            token_codebook_residual = tokenization.codebook_residual
            token_quantized_slices = tokenization.quantized_slices
            token_passthrough_slices = tokenization.passthrough_slices
            token_passthrough = token_passthrough.squeeze(1)
            coefficients.append(coefficient)
            ids.append(token_ids.squeeze(1))
            quantized.append(token_quantized.squeeze(1))
            passthrough.append(token_passthrough)
            coefficient_residuals.append(token_residual.squeeze(1))
            codebook_residuals.append(token_codebook_residual.squeeze(1))
            if token_quantized_slices is not None:
                quantized_slices.append(token_quantized_slices.squeeze(1))
                passthrough_slices.append(
                    token_passthrough_slices.squeeze(1)
                )
            latent_residual = latent_residual - torch.einsum(
                "bd,dr->br",
                token_passthrough * scale,
                rotations[token],
            )
        return (
            torch.stack(coefficients, dim=1),
            torch.stack(ids, dim=1),
            torch.stack(quantized, dim=1),
            torch.stack(passthrough, dim=1),
            torch.stack(coefficient_residuals, dim=1),
            torch.stack(codebook_residuals, dim=1),
            (
                torch.stack(quantized_slices, dim=1)
                if quantized_slices
                else None
            ),
            (
                torch.stack(passthrough_slices, dim=1)
                if passthrough_slices
                else None
            ),
        )

    def coefficients(
        self,
        bricks: torch.Tensor,
        ordinals: torch.Tensor,
        *,
        budget: int | None = None,
    ) -> torch.Tensor:
        count = self.tokens if budget is None else int(budget)
        return self._causal_coefficients(
            bricks,
            ordinals,
            count,
            update_scales=False,
        )[0]

    def geometry_losses(self) -> dict[str, torch.Tensor]:
        return self.basis.geometry_losses()

    def learning_losses(
        self,
        bricks: torch.Tensor,
        ordinals: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        losses = self.basis.learning_losses(bricks, ordinals)
        losses["sparse_pursuit"] = self.basis.sparse_pursuit_loss(
            bricks,
            ordinals,
            stages=self.quantizer.components_per_token,
            budgets=self.budgets,
        )
        return losses

    def forward(
        self,
        bricks: torch.Tensor,
        ordinals: torch.Tensor,
        *,
        budget: int,
    ) -> SparseEncoding:
        if budget <= 0 or budget > self.tokens:
            raise ValueError(f"budget must be between 1 and {self.tokens}")
        (
            coefficients,
            ids,
            quantized,
            passthrough,
            residual,
            codebook_residual,
            quantized_slices,
            passthrough_slices,
        ) = self._causal_coefficients(
            bricks,
            ordinals,
            budget,
            update_scales=self.training,
        )
        return SparseEncoding(
            ids=ids,
            quantized=quantized,
            passthrough=passthrough,
            residual=residual,
            codebook_residual=codebook_residual,
            coefficients=coefficients,
            total_groups=self.tokens,
            quantized_slices=quantized_slices,
            passthrough_slices=passthrough_slices,
        )
