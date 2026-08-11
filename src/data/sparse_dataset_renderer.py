"""Uniform tensor caller for coefficient-native sparse source renderers."""

from collections.abc import Callable
from dataclasses import dataclass

import torch


_SCHEMA = torch.library.Library("attn_demo_sparse_renderer", "DEF")
_RENDERER_SCHEMA = (
    "(Tensor sample_ids, Tensor document_kind_ids, "
    "Tensor document_integer_values, Tensor document_integer_offsets, "
    "Tensor renderer_float_values, Tensor renderer_integer_values, "
    "int sampling_seed, int dragon_kind, int text_kind, "
    "Tensor(a!) output_parameters) -> ()"
)
for _name in ("dragon", "solid", "checkerboard"):
    _SCHEMA.define(_name + _RENDERER_SCHEMA)


@dataclass(frozen=True, slots=True)
class SparseRendererBinding:
    operation: Callable[..., None]
    float_values: torch.Tensor
    integer_values: torch.Tensor
    sampling_seed: int


def prepare_sparse_dataset_renderers(
    bindings: tuple[SparseRendererBinding, ...],
    sample_ids: torch.Tensor,
    document_kind_ids: torch.Tensor,
    document_integer_values: torch.Tensor,
    document_integer_offsets: torch.Tensor,
    output_parameters: torch.Tensor,
    *,
    dragon_kind: int,
    text_kind: int,
) -> None:
    """Apply every renderer through one identical borrowed-arena ABI."""

    for binding in bindings:
        binding.operation(
            sample_ids,
            document_kind_ids,
            document_integer_values,
            document_integer_offsets,
            binding.float_values,
            binding.integer_values,
            binding.sampling_seed,
            dragon_kind,
            text_kind,
            output_parameters,
        )


__all__ = [
    "SparseRendererBinding",
    "prepare_sparse_dataset_renderers",
]
