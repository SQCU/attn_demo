"""One affine projection selected by the repository's precision backend."""

import torch
from torch import nn
from de_fault_transformer.factorized_projection import (
    IndependentInputProjectionBank,
    IndependentProjectionConfig,
)
from de_fault_transformer.human_sand_execution import (
    HumanSandExecutionWorkspace,
)


class ConfiguredProjection(nn.Module):
    """Expose a single projection without leaking projection-bank internals.

    This is the common leaf used for QKV, attention output, and latent transport
    maps.  The same construction supports ordinary BF16 and cached Four-Over-Six
    NVFP4; callers only supply row capacity during execution preparation.
    """

    def __init__(
        self,
        input_dimension: int,
        output_dimension: int,
        config: IndependentProjectionConfig,
        *,
        seed_offset: int,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.operation = IndependentInputProjectionBank(
            (input_dimension,),
            output_dimension,
            IndependentProjectionConfig(
                backend=config.backend,
                bias=config.bias,
                seed=config.seed + seed_offset,
                rht_seed=config.rht_seed + seed_offset,
                regularization_weight=0.0,
                row_plan_growth_factor=config.row_plan_growth_factor,
                adaptive_tile_rows=config.adaptive_tile_rows,
                adaptive_relative_error_threshold=(
                    config.adaptive_relative_error_threshold
                ),
                fixed_tile_rows=config.fixed_tile_rows,
                fixed_cuda_architecture=config.fixed_cuda_architecture,
                fixed_structured_fraction=config.fixed_structured_fraction,
                fixed_layout_seed=config.fixed_layout_seed + seed_offset,
            ),
            device=device,
            dtype=dtype,
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.operation((values,))[0]

    @property
    def weight(self) -> nn.Parameter:
        """Expose the mathematical affine weight, independent of its backend."""

        return self.operation.operations[0].weight

    def preflight(
        self,
        maximum_rows: int,
        *,
        human_sand_workspace: HumanSandExecutionWorkspace | None = None,
    ) -> None:
        self.operation.preflight(
            (maximum_rows,),
            human_sand_workspace=human_sand_workspace,
        )

    def refresh_low_precision_training_state_(self) -> None:
        self.operation.refresh_low_precision_training_state_()


class ConfiguredLatentEmbedding(ConfiguredProjection):
    """Latent-to-hidden projection with an independent compile frame.

    The encoder's hidden-to-latent map consumes width-H rows while this map
    consumes width-L rows.  A distinct forward code object prevents Dynamo
    from discovering the second fixed feature signature as a recompile of the
    first one when both projections are compiled independently.
    """

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.operation((values,))[0]


__all__ = ["ConfiguredLatentEmbedding", "ConfiguredProjection"]
