"""Graph-shaped nonzero occupancy over Morton successor sections."""

from dataclasses import dataclass

import torch

from src.data.morton import complete_4x4_tile_inverse


@dataclass(frozen=True)
class MortonSuccessorGraph:
    """One document's occupancy with the same topology as its four-tree.

    Section ``d`` has shape ``[4**d, 4]``.  The first axis is the parent
    node's Morton ordinal and the second axis is the ordered successor slot.
    ``nonzero[d][n, c]`` says whether that complete successor subtree contains
    any nonzero leaf. ``valid`` distinguishes absent boundary successors from
    present all-zero successors.
    """

    nonzero: tuple[torch.Tensor, ...]
    valid: tuple[torch.Tensor, ...]


@dataclass(frozen=True)
class MortonSuccessorMagnitudeGraph:
    """Maximum absolute coefficient below every ordered successor edge."""

    magnitude: tuple[torch.Tensor, ...]
    valid: tuple[torch.Tensor, ...]


def literal_nonzero_bricks(bricks: torch.Tensor) -> torch.Tensor:
    """One exact support bit per coefficient brick."""

    return bricks.ne(0).any(dim=-1)


def brick_maximum_magnitude(bricks: torch.Tensor) -> torch.Tensor:
    """One threshold-sufficient magnitude per coefficient brick."""

    return bricks.abs().amax(dim=-1)


def _full_morton_codes(
    height: int,
    width: int,
    *,
    tree_depth: int,
    device: torch.device,
) -> torch.Tensor:
    plane_indices = torch.arange(
        height * width,
        dtype=torch.int64,
        device=device,
    )
    rows = torch.div(
        plane_indices,
        width,
        rounding_mode="floor",
    )
    columns = plane_indices.remainder(width)
    codes = torch.zeros_like(plane_indices)
    for bit in range(tree_depth):
        codes = codes | (((rows >> bit) & 1) << (2 * bit + 1))
        codes = codes | (((columns >> bit) & 1) << (2 * bit))
    return codes


def rectangular_successor_graph(
    nonzero_serialized_leaves: torch.Tensor,
    *,
    coefficient_height: int,
    coefficient_width: int,
    tree_depth: int,
) -> MortonSuccessorGraph:
    """Reconnect compressed rectangular ranks to the full quadtree."""

    capacity = 4**tree_depth
    nonzero = torch.zeros(
        capacity,
        dtype=torch.bool,
        device=nonzero_serialized_leaves.device,
    )
    valid = torch.zeros_like(nonzero)
    tile_height = coefficient_height // 4
    tile_width = coefficient_width // 4
    row_major_to_serialized = complete_4x4_tile_inverse(
        coefficient_height,
        coefficient_width,
        nonzero_serialized_leaves.device,
    )
    full_codes = _full_morton_codes(
        tile_height,
        tile_width,
        tree_depth=tree_depth,
        device=nonzero_serialized_leaves.device,
    )
    nonzero[full_codes] = nonzero_serialized_leaves.index_select(
        0,
        row_major_to_serialized,
    )
    valid[full_codes] = True
    nonzero_sections = []
    valid_sections = []
    for _ in range(tree_depth):
        successor_nonzero = nonzero.view(-1, 4)
        successor_valid = valid.view(-1, 4)
        nonzero_sections.append(successor_nonzero)
        valid_sections.append(successor_valid)
        nonzero = successor_nonzero.any(dim=-1)
        valid = successor_valid.any(dim=-1)
    return MortonSuccessorGraph(
        nonzero=tuple(reversed(nonzero_sections)),
        valid=tuple(reversed(valid_sections)),
    )


def rectangular_successor_magnitude_graph(
    serialized_leaf_magnitude: torch.Tensor,
    *,
    coefficient_height: int,
    coefficient_width: int,
    tree_depth: int,
) -> MortonSuccessorMagnitudeGraph:
    """Lift leaf magnitudes into threshold-sufficient subtree maxima."""

    capacity = 4**tree_depth
    magnitude = torch.zeros(
        capacity,
        dtype=serialized_leaf_magnitude.dtype,
        device=serialized_leaf_magnitude.device,
    )
    valid = torch.zeros(
        capacity,
        dtype=torch.bool,
        device=serialized_leaf_magnitude.device,
    )
    tile_height = coefficient_height // 4
    tile_width = coefficient_width // 4
    row_major_to_serialized = complete_4x4_tile_inverse(
        coefficient_height,
        coefficient_width,
        serialized_leaf_magnitude.device,
    )
    full_codes = _full_morton_codes(
        tile_height,
        tile_width,
        tree_depth=tree_depth,
        device=serialized_leaf_magnitude.device,
    )
    magnitude[full_codes] = serialized_leaf_magnitude.index_select(
        0,
        row_major_to_serialized,
    )
    valid[full_codes] = True
    magnitude_sections = []
    valid_sections = []
    for _ in range(tree_depth):
        successor_magnitude = magnitude.view(-1, 4)
        successor_valid = valid.view(-1, 4)
        magnitude_sections.append(successor_magnitude)
        valid_sections.append(successor_valid)
        magnitude = successor_magnitude.amax(dim=-1)
        valid = successor_valid.any(dim=-1)
    return MortonSuccessorMagnitudeGraph(
        magnitude=tuple(reversed(magnitude_sections)),
        valid=tuple(reversed(valid_sections)),
    )


def threshold_graph(
    graph: MortonSuccessorMagnitudeGraph,
    epsilon: torch.Tensor,
) -> MortonSuccessorGraph:
    """Evaluate the same graph at one passed absolute epsilon."""

    return MortonSuccessorGraph(
        nonzero=tuple(
            magnitude > epsilon
            for magnitude in graph.magnitude
        ),
        valid=graph.valid,
    )


def successor_codes(section: torch.Tensor) -> torch.Tensor:
    """Ordered successor-presence rows as four-bit categorical codes."""

    weights = torch.tensor(
        (1, 2, 4, 8),
        dtype=torch.int64,
        device=section.device,
    )
    return (
        section.to(torch.int64) * weights[None, :]
    ).sum(dim=-1)


def transition_statistics(
    graph: MortonSuccessorGraph,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unigram and previous-code transition counts for each tree section.

    A transition exists only between consecutive, fully valid parents inside
    the same document and section. The unigram denominator is the identical
    set of current codes used by the conditional model.
    """

    depth = len(graph.nonzero)
    unigrams = torch.zeros(
        depth,
        16,
        dtype=torch.int64,
        device=graph.nonzero[0].device,
    )
    transitions = torch.zeros(
        depth,
        16,
        16,
        dtype=torch.int64,
        device=graph.nonzero[0].device,
    )
    for section_index, (nonzero, valid) in enumerate(
        zip(graph.nonzero, graph.valid)
    ):
        codes = successor_codes(nonzero)
        complete = valid.all(dim=-1)
        complete_codes = codes[complete]
        previous = complete_codes[:-1]
        current = complete_codes[1:]
        unigrams[section_index].scatter_add_(
            0,
            current,
            torch.ones_like(current),
        )
        pair = previous * 16 + current
        transitions[section_index].view(-1).scatter_add_(
            0,
            pair,
            torch.ones_like(pair),
        )
    return unigrams, transitions


def epsilon_transition_statistics(
    graph: MortonSuccessorMagnitudeGraph,
    epsilon_values: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorize successor-code counts over one epsilon field."""

    epsilon_count = int(epsilon_values.numel())
    depth = len(graph.magnitude)
    unigrams = torch.zeros(
        epsilon_count,
        depth,
        16,
        dtype=torch.int64,
        device=graph.magnitude[0].device,
    )
    transitions = torch.zeros(
        epsilon_count,
        depth,
        16,
        16,
        dtype=torch.int64,
        device=graph.magnitude[0].device,
    )
    weights = torch.tensor(
        (1, 2, 4, 8),
        dtype=torch.int64,
        device=graph.magnitude[0].device,
    )
    epsilon_offsets = torch.arange(
        epsilon_count,
        dtype=torch.int64,
        device=graph.magnitude[0].device,
    )
    for section_index, (magnitude, valid) in enumerate(
        zip(graph.magnitude, graph.valid)
    ):
        codes = (
            magnitude.unsqueeze(0)
            .gt(epsilon_values[:, None, None])
            .to(torch.int64)
            .mul(weights[None, None, :])
            .sum(dim=-1)
        )
        complete_codes = codes[:, valid.all(dim=-1)]
        previous = complete_codes[:, :-1]
        current = complete_codes[:, 1:]
        unigram_indices = (
            epsilon_offsets[:, None] * 16 + current
        )
        unigrams[:, section_index].view(-1).scatter_add_(
            0,
            unigram_indices.reshape(-1),
            torch.ones_like(current).reshape(-1),
        )
        transition_indices = (
            epsilon_offsets[:, None] * 256
            + previous * 16
            + current
        )
        transitions[:, section_index].view(-1).scatter_add_(
            0,
            transition_indices.reshape(-1),
            torch.ones_like(current).reshape(-1),
        )
    return unigrams, transitions


__all__ = [
    "MortonSuccessorGraph",
    "MortonSuccessorMagnitudeGraph",
    "brick_maximum_magnitude",
    "epsilon_transition_statistics",
    "literal_nonzero_bricks",
    "rectangular_successor_graph",
    "rectangular_successor_magnitude_graph",
    "successor_codes",
    "threshold_graph",
    "transition_statistics",
]
