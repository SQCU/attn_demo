import torch


def affine_diagonal_scan(
    multipliers: torch.Tensor,
    drives: torch.Tensor,
) -> torch.Tensor:
    """States before each step of an elementwise affine recurrence."""
    if multipliers.ndim != 2:
        raise ValueError("multipliers must have shape [sequence, feature]")
    if drives.ndim != 3:
        raise ValueError("drives must have shape [batch, sequence, feature]")
    sequence, feature = multipliers.shape
    if drives.shape[1:] != (sequence, feature):
        raise ValueError("multiplier and drive shapes do not agree")
    if sequence == 0:
        raise ValueError("an affine scan requires at least one step")

    scales = multipliers
    offsets = drives
    distance = 1
    while distance < sequence:
        right = scales[distance:]
        composed_scales = right * scales[:-distance]
        composed_offsets = offsets[:, distance:] + (
            right.unsqueeze(0) * offsets[:, :-distance]
        )
        scales = torch.cat((scales[:distance], composed_scales), dim=0)
        offsets = torch.cat(
            (offsets[:, :distance], composed_offsets),
            dim=1,
        )
        distance *= 2

    initial = drives.new_zeros(drives.shape[0], 1, feature)
    return torch.cat((initial, offsets[:, :-1]), dim=1)


def affine_state_scan(
    transitions: torch.Tensor,
    drives: torch.Tensor,
) -> torch.Tensor:
    """States before each step of a batched affine recurrence.

    `transitions[t]` is a bank of small state matrices and `drives[:, t]`
    is the corresponding affine term:

        state[t + 1] = transitions[t] @ state[t] + drives[:, t]

    The recurrence is evaluated with a Hillis--Steele associative scan.
    Consequently its Python/GPU launch depth is logarithmic in sequence
    length rather than one launch per causal position.
    """
    if transitions.ndim != 4:
        raise ValueError(
            "transitions must have shape [sequence, feature, state, state]"
        )
    if drives.ndim != 4:
        raise ValueError("drives must have shape [batch, sequence, feature, state]")
    sequence, feature, rows, columns = transitions.shape
    if rows != columns:
        raise ValueError("state transition matrices must be square")
    if drives.shape[1:] != (sequence, feature, rows):
        raise ValueError("transition and drive shapes do not agree")
    if sequence == 0:
        raise ValueError("an affine scan requires at least one step")

    matrices = transitions
    vectors = drives
    offset = 1
    while offset < sequence:
        right = matrices[offset:]
        composed_matrices = torch.matmul(right, matrices[:-offset])
        carried = torch.matmul(
            right.unsqueeze(0),
            vectors[:, :-offset].unsqueeze(-1),
        ).squeeze(-1)
        composed_vectors = vectors[:, offset:] + carried
        matrices = torch.cat(
            (matrices[:offset], composed_matrices),
            dim=0,
        )
        vectors = torch.cat(
            (vectors[:, :offset], composed_vectors),
            dim=1,
        )
        offset *= 2

    initial = drives.new_zeros(
        drives.shape[0],
        1,
        feature,
        rows,
    )
    return torch.cat((initial, vectors[:, :-1]), dim=1)
