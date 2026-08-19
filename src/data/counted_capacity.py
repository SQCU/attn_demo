"""Physical capacity selection for counted device relations."""


def reserve_counted_capacity(
    required_capacity: int,
    *,
    alignment: int = 128,
) -> int:
    """Return aligned storage with one eighth headroom above a measured need."""

    required = max(int(required_capacity), 1)
    with_headroom = (required * 9 + 7) // 8
    return (
        (with_headroom + alignment - 1) // alignment
    ) * alignment


__all__ = ["reserve_counted_capacity"]
