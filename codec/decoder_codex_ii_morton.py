import torch

from .encoder_codex_ii_morton import Encoder
from .intercode_iv import PackedDeltaReadout
from .sparse_coefficient_refiner import SparseCoefficientRefiner


class Decoder(torch.nn.Module):
    """Tied adjoint synthesis into Morton-ordered field unembeddings."""

    def __init__(self, analysis: Encoder, spec):
        super().__init__()
        if not isinstance(analysis, Encoder):
            raise TypeError("analysis must be a learned Morton basis encoder")
        # The shared objects are intentional: analysis and synthesis are one
        # learned basis and its adjoint, never two approximately matching copies.
        self.basis = analysis.basis
        self.quantizer = analysis.quantizer
        self.delta_readout = PackedDeltaReadout(
            dimension=int(analysis.group),
            components=int(analysis.quantizer.components_per_token),
        )
        depth = int(
            getattr(spec.experiment, "coefficient_refiner_depth", 0)
        )
        if depth:
            self.refiner = SparseCoefficientRefiner(
                code_dimension=spec.codebook.dim,
                tokens=spec.codebook.tokens,
                model=int(spec.width.model),
                heads=int(spec.width.heads),
                depth=depth,
                attention_top_k=int(
                    spec.experiment.refiner_attention_top_k
                ),
                expert_hidden=int(spec.width.ff),
                experts=int(spec.experiment.refiner_experts),
                expert_top_k=int(spec.experiment.refiner_expert_top_k),
                eps=spec.norm.eps,
            )
        else:
            self.refiner = None
        self._router_balance_loss = torch.zeros(())

    def _refine(self, groups: torch.Tensor) -> torch.Tensor:
        if self.refiner is None:
            self._router_balance_loss = groups.new_zeros(())
            return groups
        refined, balance = self.refiner(groups)
        self._router_balance_loss = balance
        return refined

    def learning_losses(self) -> dict[str, torch.Tensor]:
        return {"router_balance": self._router_balance_loss}

    def active_parameter_flops(self, sequence: int) -> int:
        rank = self.basis.rank
        dimension = self.basis.sequence * self.basis.feature
        code = self.basis.code_dimension
        # One field analysis and synthesis plus token analysis and synthesis.
        tied_basis = (
            4 * dimension * rank
            + 4 * sequence * code * rank
        )
        delta_readout = (
            2
            * sequence
            * self.delta_readout.components
            * code
            * code
        )
        if self.refiner is None:
            return tied_basis + delta_readout
        return (
            tied_basis
            + delta_readout
            + self.refiner.active_parameter_flops(sequence)
        )

    def training_active_parameter_flops(
        self,
        sequence: int,
        prefixes: int,
    ) -> int:
        """Forward learned-map FLOPs used by one all-prefix training sample.

        This deliberately excludes QR, center search, top-k selection, norms,
        losses, and orthogonality probes. It counts only multiplications through
        learned field/frame matrices and active refiner parameters.
        """
        if prefixes <= 0:
            raise ValueError("training FLOP prefix count must be positive")
        rank = self.basis.rank
        dimension = self.basis.sequence * self.basis.feature
        code = self.basis.code_dimension
        # U: encode (2), K-prefix decode (2K), three analysis/projection
        # objectives (12), and sparse-pursuit analysis (2), in units of D*R.
        field = (16 + 2 * prefixes) * dimension * rank
        # R_t: quantized analysis/update (4), decode (2), and sparse pursuit
        # analysis/update (4), in units of T*R*C.
        frame = 10 * sequence * rank * code
        delta_readout = (
            2
            * sequence
            * self.delta_readout.components
            * code
            * code
        )
        refiner = (
            0
            if self.refiner is None
            else self.refiner.active_parameter_flops(sequence)
        )
        return field + frame + delta_readout + refiner

    def from_groups(
        self,
        groups: torch.Tensor,
        ordinals: torch.Tensor,
    ) -> torch.Tensor:
        return self.basis.synthesis(self._refine(groups), ordinals)

    def from_slices(
        self,
        slices: torch.Tensor,
        ordinals: torch.Tensor,
    ) -> torch.Tensor:
        return self.from_groups(self.delta_readout(slices), ordinals)

    def prefixes_from_groups(
        self,
        groups: torch.Tensor,
        ordinals: torch.Tensor,
        budgets: tuple[int, ...],
    ) -> torch.Tensor:
        return self.basis.synthesis_prefixes(
            self._refine(groups),
            ordinals,
            budgets,
        )

    def prefixes_from_slices(
        self,
        slices: torch.Tensor,
        ordinals: torch.Tensor,
        budgets: tuple[int, ...],
    ) -> torch.Tensor:
        return self.prefixes_from_groups(
            self.delta_readout(slices),
            ordinals,
            budgets,
        )

    def forward(
        self,
        ids: torch.Tensor,
        ordinals: torch.Tensor,
    ) -> torch.Tensor:
        vocabulary = getattr(self.quantizer, "vocabulary", None)
        if vocabulary is not None and hasattr(vocabulary, "embedding_slices"):
            return self.from_slices(
                vocabulary.embedding_slices(ids),
                ordinals,
            )
        return self.from_groups(self.quantizer.synthesis(ids), ordinals)
