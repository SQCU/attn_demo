"""Exact Haar rows over their semantic spatial refinement forest."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from .basis_refinement_graph import quadtree_path_codes, refinement_graph
from .basis_rows import PackedBasisRows
from .coefficients import CoefficientBatch, unpack_subbands
from .haar_coefficient_types import HaarCoefficientRelation
from .morton import plane_inverse, plane_order
from .source_sampling import exclusive_prefix_offsets


def _parent_positions(
    previous_tree_ids: torch.Tensor,
    previous_codes: torch.Tensor,
    tree_ids: torch.Tensor,
    parent_codes: torch.Tensor,
    previous_offset: int,
) -> torch.Tensor:
    previous = torch.stack((previous_tree_ids, previous_codes), dim=1)
    requested = torch.stack((tree_ids, parent_codes), dim=1)
    combined = torch.cat((previous, requested), dim=0)
    _, groups = torch.unique(
        combined,
        dim=0,
        sorted=True,
        return_inverse=True,
    )
    previous_groups = groups[: previous.shape[0]]
    requested_groups = groups[previous.shape[0] :]
    group_count = int(
        torch.cat((groups, groups.new_zeros(1))).max().to("cpu")
    ) + 1
    positions = torch.full(
        (group_count,),
        -1,
        dtype=torch.int64,
        device=tree_ids.device,
    )
    positions.scatter_(
        0,
        previous_groups,
        torch.arange(previous.shape[0], device=tree_ids.device) + previous_offset,
    )
    return positions.index_select(0, requested_groups)


def _document_rows(
    coefficients: CoefficientBatch,
    document: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    source = coefficients.document(document)
    bands = unpack_subbands(source.bricks, source.layout)
    approximation = bands.approx
    channels = source.layout.channels
    root_height, root_width = approximation.shape[-2:]
    root_count = root_height * root_width
    root_order, root_inverse = plane_order(
        root_height,
        root_width,
        approximation.device,
    )
    root_rows = torch.div(root_order, root_width, rounding_mode="floor")
    root_columns = torch.remainder(root_order, root_width)
    values = [
        approximation.movedim(-3, -1).reshape(root_count, channels).index_select(
            0,
            root_order,
        )
    ]
    addresses = [
        torch.stack(
            (
                torch.zeros_like(root_order),
                root_rows,
                root_columns,
                torch.zeros_like(root_order),
            ),
            dim=1,
        )
    ]
    tree_ids = [
        torch.arange(root_count, dtype=torch.int64, device=root_order.device)
    ]
    codes = [torch.zeros_like(root_order)]
    depths = [torch.zeros_like(root_order)]
    arities = [torch.zeros_like(root_order)]
    mandatory = [torch.ones_like(root_order, dtype=torch.bool)]
    parents = [torch.full_like(root_order, -1)]
    child_slots = [torch.full_like(root_order, -1)]
    previous_tree_ids = root_order.new_empty(0)
    previous_codes = root_order.new_empty(0)
    previous_level_offset = root_count
    current_offset = root_count
    for refinement_depth, detail in enumerate(bands.details):
        level_offset = current_offset
        height, width = detail[0].shape[-2:]
        rows, columns = torch.meshgrid(
            torch.arange(height, dtype=torch.int64, device=approximation.device),
            torch.arange(width, dtype=torch.int64, device=approximation.device),
            indexing="ij",
        )
        flat_rows = rows.reshape(-1)
        flat_columns = columns.reshape(-1)
        root_row = torch.bitwise_right_shift(flat_rows, refinement_depth)
        root_column = torch.bitwise_right_shift(flat_columns, refinement_depth)
        root_plane = root_row * root_width + root_column
        root_rank = root_inverse.index_select(0, root_plane)
        local_mask = (1 << refinement_depth) - 1
        local_rows = torch.bitwise_and(flat_rows, local_mask)
        local_columns = torch.bitwise_and(flat_columns, local_mask)
        row_depths = torch.full_like(flat_rows, refinement_depth)
        path_codes = quadtree_path_codes(
            local_rows,
            local_columns,
            row_depths,
        )
        spatial_ordinal = root_rank * (4 ** refinement_depth) + path_codes
        per_orientation_values = []
        per_orientation_addresses = []
        per_orientation_trees = []
        per_orientation_codes = []
        per_orientation_ordinals = []
        for orientation, tensor in enumerate(detail, 1):
            per_orientation_values.append(
                tensor.movedim(-3, -1).reshape(-1, channels)
            )
            per_orientation_addresses.append(
                torch.stack(
                    (
                        torch.full_like(flat_rows, refinement_depth + 1),
                        flat_rows,
                        flat_columns,
                        torch.full_like(flat_rows, orientation),
                    ),
                    dim=1,
                )
            )
            per_orientation_trees.append(
                root_count + root_rank * 3 + orientation - 1
            )
            per_orientation_codes.append(path_codes)
            per_orientation_ordinals.append(spatial_ordinal * 3 + orientation - 1)
        level_values = torch.cat(per_orientation_values)
        level_addresses = torch.cat(per_orientation_addresses)
        level_tree_ids = torch.cat(per_orientation_trees)
        level_codes = torch.cat(per_orientation_codes)
        level_ordinals = torch.cat(per_orientation_ordinals)
        order = torch.argsort(level_ordinals, stable=True)
        level_values = level_values.index_select(0, order)
        level_addresses = level_addresses.index_select(0, order)
        level_tree_ids = level_tree_ids.index_select(0, order)
        level_codes = level_codes.index_select(0, order)
        count = level_codes.shape[0]
        values.append(level_values)
        addresses.append(level_addresses)
        tree_ids.append(level_tree_ids)
        codes.append(level_codes)
        depths.append(torch.full_like(level_codes, refinement_depth))
        arities.append(
            torch.full_like(
                level_codes,
                4 if refinement_depth + 1 < len(bands.details) else 0,
            )
        )
        mandatory.append(torch.zeros_like(level_codes, dtype=torch.bool))
        match refinement_depth:
            case 0:
                parents.append(torch.full_like(level_codes, -1))
                child_slots.append(torch.full_like(level_codes, -1))
            case _:
                parents.append(
                    _parent_positions(
                        previous_tree_ids,
                        previous_codes,
                        level_tree_ids,
                        torch.div(level_codes, 4, rounding_mode="floor"),
                        previous_level_offset,
                    )
                )
                child_slots.append(torch.remainder(level_codes, 4))
        previous_tree_ids = level_tree_ids
        previous_codes = level_codes
        previous_level_offset = level_offset
        current_offset += count
    return (
        torch.cat(values),
        torch.cat(addresses),
        torch.cat(tree_ids),
        torch.cat(codes),
        torch.cat(depths),
        torch.cat(arities),
        torch.cat(mandatory),
        torch.cat(parents),
        torch.cat(child_slots),
    )


def coefficient_batch_haar_relation(
    coefficients: CoefficientBatch,
    sample_ids: Sequence[int] | torch.Tensor,
) -> HaarCoefficientRelation:
    """Publish explicit orientation rows over valid four-child spatial trees."""

    values_by_document = []
    addresses_by_document = []
    trees_by_document = []
    codes_by_document = []
    depths_by_document = []
    arities_by_document = []
    mandatory_by_document = []
    parents_by_document = []
    slots_by_document = []
    documents_by_document = []
    energies = []
    rms_values = []
    counts = []
    row_offset = 0
    for document, layout in enumerate(coefficients.layouts):
        (
            values,
            addresses,
            trees,
            codes,
            depths,
            arities,
            mandatory,
            parents,
            slots,
        ) = (
            _document_rows(coefficients, document)
        )
        energy = values.to(torch.float32).square().sum()
        rms = torch.sqrt(
            energy / (values.shape[0] * layout.channels)
        ).clamp_min(torch.finfo(torch.float32).tiny)
        values_by_document.append(values)
        addresses_by_document.append(addresses)
        trees_by_document.append(trees)
        codes_by_document.append(codes)
        depths_by_document.append(depths)
        arities_by_document.append(arities)
        mandatory_by_document.append(mandatory)
        parents_by_document.append(
            torch.where(parents >= 0, parents + row_offset, parents)
        )
        slots_by_document.append(slots)
        documents_by_document.append(torch.full_like(codes, document))
        energies.append(energy)
        rms_values.append(rms)
        counts.append(values.shape[0])
        row_offset += values.shape[0]
    values = torch.cat(values_by_document)
    addresses = torch.cat(addresses_by_document)
    tree_ids = torch.cat(trees_by_document)
    codes = torch.cat(codes_by_document)
    depths = torch.cat(depths_by_document)
    arities = torch.cat(arities_by_document)
    mandatory = torch.cat(mandatory_by_document)
    parents = torch.cat(parents_by_document)
    slots = torch.cat(slots_by_document)
    document_ids = torch.cat(documents_by_document)
    device = values.device
    channel_counts = torch.tensor(
        tuple(layout.channels for layout in coefficients.layouts),
        dtype=torch.int64,
        device=device,
    )
    count_tensor = torch.tensor(counts, dtype=torch.int64, device=device)
    rows = PackedBasisRows(
        values=values,
        addresses=addresses,
        tree_ids=tree_ids,
        refinement_codes=codes,
        refinement_depths=depths,
        valid_counts=channel_counts.index_select(0, document_ids),
        document_ids=document_ids,
        document_offsets=exclusive_prefix_offsets(count_tensor),
    )
    own_log_epsilon = torch.log(
        (
            values.to(torch.float32).square().sum(1).sqrt()
            / torch.stack(rms_values).index_select(0, document_ids)
        ).clamp_min(torch.finfo(torch.float32).tiny)
    )
    return HaarCoefficientRelation(
        rows=rows,
        graph=refinement_graph(
            node_tree_ids=tree_ids,
            node_codes=codes,
            node_depths=depths,
            node_arities=arities,
            node_mandatory=mandatory,
            node_document_ids=document_ids,
            parent_positions=parents,
            child_slots=slots,
            own_log_epsilon=own_log_epsilon,
            document_count=len(coefficients.layouts),
        ),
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
