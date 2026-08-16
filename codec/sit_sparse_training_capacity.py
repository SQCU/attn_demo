"""Static global carrier buckets for one sparse codec model call."""

from collections.abc import Mapping


def routed_execution_capacities(
    *,
    source_row_capacity: int,
    document_count: int,
    training_configuration: Mapping,
) -> tuple[int, int]:
    """Resolve globally packed post-A and post-B carrier capacities.

    Capacity is one batch-wide M dimension, never a padded per-document
    rectangle.  The optional execution profile changes storage geometry only;
    device logical terminals and the sampled sparse-tree addresses remain the
    task authority.
    """

    profile = training_configuration.get("routed_execution_capacity")
    if profile is None:
        return source_row_capacity, source_row_capacity
    alignment = int(profile["row_alignment"])

    def aligned(rows_per_document: int, maximum: int) -> int:
        requested = max(document_count, document_count * rows_per_document)
        rounded = ((requested + alignment - 1) // alignment) * alignment
        return min(maximum, rounded)

    a_capacity = aligned(
        int(profile["a_rows_per_document"]),
        source_row_capacity,
    )
    b_capacity = aligned(
        int(profile["b_rows_per_document"]),
        a_capacity,
    )
    return a_capacity, b_capacity


__all__ = ["routed_execution_capacities"]
