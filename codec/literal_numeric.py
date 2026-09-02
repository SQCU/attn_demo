"""Exact reductions from literal JSON values and mappings."""

from __future__ import annotations

from collections.abc import Callable, Mapping


FieldReduction = Callable[[object, str], object]


def literal_mapping(value: object, scope: str) -> Mapping[str, object]:
    match value:
        case Mapping() as mapping:
            return mapping
        case malformed:
            raise TypeError(f"{scope} is not a mapping: {malformed!r}")


def literal_string(value: object, scope: str) -> str:
    match value:
        case str() as text:
            return text
        case malformed:
            raise TypeError(f"{scope} is not a literal string: {malformed!r}")


def optional_string(value: object, scope: str) -> str | None:
    match value:
        case None:
            return None
        case str() as text:
            return text
        case malformed:
            raise TypeError(f"{scope} is not an optional string: {malformed!r}")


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


def literal_boolean(value: object, scope: str) -> bool:
    """Retain one JSON Boolean without truth-value coercion."""

    match value:
        case bool() as flag:
            return flag
        case _:
            raise TypeError(f"{scope} is not a literal Boolean: {value!r}")


def reduce_typed_mapping(
    values: object,
    fields: Mapping[str, FieldReduction],
    scope: str,
    *,
    optional: tuple[str, ...] = (),
    renames: Mapping[str, str] | None = None,
    exact: bool = True,
) -> dict[str, object]:
    """Validate one literal mapping and lower its fields by name once."""

    match values:
        case Mapping() as mapping:
            pass
        case malformed:
            raise TypeError(f"{scope} is not a mapping: {malformed!r}")
    if exact:
        names = tuple(fields)
        missing = tuple(name for name in names if name not in mapping)
        extra = tuple(name for name in mapping if name not in names + optional)
        if missing or extra:
            raise TypeError(
                f"{scope} has missing fields {missing!r} and extra fields {extra!r}"
            )
    result_names = {} if renames is None else renames
    return {
        result_names.get(name, name): reduction(
            mapping[name], f"{scope} {name.replace('_', ' ')}"
        )
        for name, reduction in fields.items()
    }


__all__ = [
    "FieldReduction",
    "literal_boolean",
    "literal_integer",
    "literal_mapping",
    "literal_real",
    "literal_string",
    "optional_string",
    "reduce_typed_mapping",
]
