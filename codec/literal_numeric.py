"""Exact JSON numeric reductions without Python's bool-as-int alias."""

from __future__ import annotations


def literal_integer(value: object, scope: str) -> int:
    """Retain one literal integer while refusing boolean aliases."""

    match value:
        case bool():
            pass
        case int() as integer:
            return integer
        case _:
            pass
    raise TypeError(f"{scope} is not a literal integer: {value!r}")


def literal_real(value: object, scope: str) -> float:
    """Retain one JSON real while refusing boolean aliases."""

    match value:
        case bool():
            pass
        case (float() | int()) as number:
            return float(number)
        case _:
            pass
    raise TypeError(f"{scope} is not a literal real: {value!r}")


__all__ = ["literal_integer", "literal_real"]
