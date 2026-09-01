"""One strict decoder for literal JSON configuration and artifact products."""

from __future__ import annotations

import json


def _unique_object(members: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for name, value in members:
        match name in result:
            case True:
                raise ValueError(f"literal JSON repeats member {name!r}")
            case False:
                result[name] = value
    return result


def _unsupported_constant(value: str) -> None:
    raise ValueError(f"literal JSON contains non-JSON constant {value!r}")


def literal_json_loads(payload: bytes | str) -> object:
    """Decode JSON while refusing duplicate names and non-JSON constants."""

    return json.loads(
        payload,
        object_pairs_hook=_unique_object,
        parse_constant=_unsupported_constant,
    )


__all__ = ["literal_json_loads"]
