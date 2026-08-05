"""Small host-side scalar searches used by data sampling policies."""

from collections.abc import Callable


def bracketed_bisection(
    function: Callable[[float], float],
    *,
    lower: float,
    upper: float,
    iterations: int = 64,
) -> float | None:
    """Find a sign-changing scalar root with deterministic bisection."""

    lower_value = function(lower)
    upper_value = function(upper)
    if lower_value == 0.0:
        return lower
    if upper_value == 0.0:
        return upper
    if lower_value * upper_value > 0.0:
        return None
    for _ in range(iterations):
        middle = 0.5 * (lower + upper)
        middle_value = function(middle)
        if lower_value * middle_value <= 0.0:
            upper = middle
        else:
            lower = middle
            lower_value = middle_value
    return 0.5 * (lower + upper)


__all__ = ["bracketed_bisection"]
