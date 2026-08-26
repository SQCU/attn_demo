"""Exact Haar-coordinate publication from source-side coefficient storage."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from .basis_refinement_graph import morton_prefix_codes
from .basis_rows import PackedBasisRows
from .coefficients import CoefficientBatch, unpack_subbands
from .haar_coefficient_types import HaarCoefficientRelation
from .source_sampling import exclusive_prefix_offsets


def _integer_width(maximum: int) -> int:
    return max(maximum, 0).bit_length()


def _document_rows(
    coefficients: CoefficientBatch,
    document: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    source = coefficients.document(document)
    bands = unpack_subbands(source.bricks, source.layout)
    values: list[torch.Tensor] = []
    addresses: list[torch.Tensor] = []

    def append(tensor: torch.Tensor, scale: int, orientation: int) -> None:
        height, width = tensor.shape[-2:]
        rows, columns = torch.meshgrid(
            torch.arange(height, dtype=torch.int64, device=tensor.device),
            torch.arange(width, dtype=torch.int64, device=tensor.device),
            indexing="ij",
        )
        count = height * width
        values.append(
            tensor.movedim(-3, -1).reshape(count, source.layout.channels)
        )
        addresses.append(
            torch.stack(
                (
                    torch.full_like(rows, scale).reshape(-1),
                    rows.reshape(-1),
                    columns.reshape(-1),
                    torch.full_like(rows, orientation).reshape(-1),
                ),
                dim=1,
            )
        )

    append(bands.approx, 0, 0)
    for scale, detail in enumerate(bands.details, 1):
        for orientation, tensor in enumerate(detail, 1):
            append(tensor, scale, orientation)
    return torch.cat(values), torch.cat(addresses)


def coefficient_batch_haar_relation(
    coefficients: CoefficientBatch,
    sample_ids: Sequence[int] | torch.Tensor,
) -> HaarCoefficientRelation:
    """Publish the dense-limit source through the one literal Haar relation.

    This is the current packed-coefficient ingress.  Sparse moment producers
    target the same return relation and therefore do not acquire a second
    policy, graph, or model-facing implementation.
    """

    values_by_document: list[torch.Tensor] = []
    addresses_by_document: list[torch.Tensor] = []
    codes_by_document: list[torch.Tensor] = []
    depths_by_document: list[torch.Tensor] = []
    documents_by_document: list[torch.Tensor] = []
    epsilon_by_document: list[torch.Tensor] = []
    energies: list[torch.Tensor] = []
    rms_values: list[torch.Tensor] = []
    counts: list[int] = []

    for document, layout in enumerate(coefficients.layouts):
        values, addresses = _document_rows(coefficients, document)
        energy = values.to(torch.float32).square().sum()
        rms = torch.sqrt(
            energy / (values.shape[0] * layout.channels)
        ).clamp_min(torch.finfo(torch.float32).tiny)
        coordinate_widths = torch.tensor(
            (
                _integer_width(layout.levels),
                _integer_width(layout.height - 1),
                _integer_width(layout.width - 1),
                2,
            ),
            dtype=torch.int64,
            device=values.device,
        ).expand(values.shape[0], -1)
        codes, depths = morton_prefix_codes(addresses, coordinate_widths)
        order = torch.argsort(codes, stable=True)
        ordered_values = values.index_select(0, order)
        values_by_document.append(ordered_values)
        addresses_by_document.append(addresses.index_select(0, order))
        codes_by_document.append(codes.index_select(0, order))
        depths_by_document.append(depths.index_select(0, order))
        documents_by_document.append(torch.full_like(codes, document))
        epsilon_by_document.append(
            torch.log(
                ordered_values.to(torch.float32).square().sum(1).sqrt()
                / rms
            )
        )
        energies.append(energy)
        rms_values.append(rms)
        counts.append(values.shape[0])

    values = torch.cat(values_by_document)
    addresses = torch.cat(addresses_by_document)
    codes = torch.cat(codes_by_document)
    depths = torch.cat(depths_by_document)
    document_ids = torch.cat(documents_by_document)
    device = values.device
    channel_counts = torch.tensor(
        tuple(layout.channels for layout in coefficients.layouts),
        dtype=torch.int64,
        device=device,
    )
    count_tensor = torch.tensor(counts, dtype=torch.int64, device=device)
    return HaarCoefficientRelation(
        rows=PackedBasisRows(
            values=values,
            addresses=addresses,
            morton_codes=codes,
            morton_depths=depths,
            valid_counts=channel_counts.index_select(0, document_ids),
            document_ids=document_ids,
            document_offsets=exclusive_prefix_offsets(count_tensor),
        ),
        critical_log_epsilon=torch.cat(epsilon_by_document),
        heights=torch.tensor(
            tuple(layout.height for layout in coefficients.layouts),
            dtype=torch.int64,
            device=device,
        ),
        widths=torch.tensor(
            tuple(layout.width for layout in coefficients.layouts),
            dtype=torch.int64,
            device=device,
        ),
        channel_counts=channel_counts,
        channel_capacity=max(layout.channels for layout in coefficients.layouts),
        levels=torch.tensor(
            tuple(layout.levels for layout in coefficients.layouts),
            dtype=torch.int64,
            device=device,
        ),
        coefficient_energy=torch.stack(energies),
        coefficient_rms=torch.stack(rms_values),
        sample_ids=torch.as_tensor(sample_ids, dtype=torch.int64, device=device),
    )


__all__ = ["coefficient_batch_haar_relation"]
