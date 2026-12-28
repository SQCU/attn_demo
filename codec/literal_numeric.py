"""Exact reductions from literal JSON values and mappings."""

from __future__ import annotations

from collections.abc import Mapping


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


def literal_integer_list(value: object, scope: str) -> tuple[int, ...]:
    match value:
        case list() as values:
            return tuple(literal_integer(item, scope) for item in values)
        case malformed:
            raise TypeError(f"{scope} is not a list: {malformed!r}")


def literal_string_list(value: object, scope: str) -> tuple[str, ...]:
    match value:
        case list() as values:
            return tuple(literal_string(item, scope) for item in values)
        case malformed:
            raise TypeError(f"{scope} is not a list: {malformed!r}")


def literal_fields(
    values: object,
    scope: str,
    *,
    strings: tuple[str, ...] = (),
    optional_strings: tuple[str, ...] = (),
    integers: tuple[str, ...] = (),
    reals: tuple[str, ...] = (),
    booleans: tuple[str, ...] = (),
    integer_lists: tuple[str, ...] = (),
    string_lists: tuple[str, ...] = (),
    lists: tuple[str, ...] = (),
    mappings: tuple[str, ...] = (),
    any_fields: tuple[str, ...] = (),
    optional: tuple[str, ...] = (),
) -> dict[str, object]:
    """Validate one exact schema and lower equal-typed fields in bulk."""

    source = literal_mapping(values, scope)
    required = (
        strings
        + optional_strings
        + integers
        + reals
        + booleans
        + integer_lists
        + string_lists
        + lists
        + mappings
        + any_fields
    )
    missing = tuple(name for name in required if name not in source)
    extra = tuple(name for name in source if name not in required + optional)
    if missing or extra:
        raise TypeError(
            f"{scope} has missing fields {missing!r} and extra fields {extra!r}"
        )

    def label(name: str) -> str:
        return f"{scope} {name.replace('_', ' ')}"

    def require_list(item: object, item_scope: str) -> list[object]:
        match item:
            case list() as items:
                return items
            case malformed:
                raise TypeError(f"{item_scope} is not a list: {malformed!r}")

    return {
        **{name: literal_string(source[name], label(name)) for name in strings},
        **{
            name: optional_string(source[name], label(name))
            for name in optional_strings
        },
        **{name: literal_integer(source[name], label(name)) for name in integers},
        **{name: literal_real(source[name], label(name)) for name in reals},
        **{name: literal_boolean(source[name], label(name)) for name in booleans},
        **{
            name: literal_integer_list(source[name], label(name))
            for name in integer_lists
        },
        **{
            name: literal_string_list(source[name], label(name))
            for name in string_lists
        },
        **{name: require_list(source[name], label(name)) for name in lists},
        **{name: literal_mapping(source[name], label(name)) for name in mappings},
        **{name: source[name] for name in any_fields},
    }


__all__ = [
    "literal_boolean",
    "literal_fields",
    "literal_integer",
    "literal_integer_list",
    "literal_mapping",
    "literal_real",
    "literal_string",
    "literal_string_list",
    "optional_string",
]
