"""Literal two-block parsing and result storage ABI for the H3 query campaign.

The API transport owns raw bytes and retry decisions.  This module owns the
pure interpretation of a completed final channel plus the one Arrow schema
shared by every immutable result part.  A malformed envelope remains data: the
parser returns its failure without modifying or discarding the raw final text.
"""

import json
import re
from typing import Any, Callable, Mapping, NamedTuple, Sequence
import xml.etree.ElementTree as element_tree

import pyarrow as pa
import yaml


class ParsedBlocks(NamedTuple):
    descriptive: str
    requesting: str
    descriptive_sentences: tuple[str, ...]
    requesting_sentences: tuple[str, ...]
    response_envelope: str
    wrapper_status: str
    parse_status: str
    block_order: tuple[str, ...]
    block_order_conformant: bool | None
    error: str


class LiteralEnvelope(NamedTuple):
    descriptive: tuple[str, ...]
    requesting: tuple[str, ...]
    envelope: str
    block_order: tuple[str, ...]


DocumentParser = Callable[
    [str], tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]
]


RESULT_SCHEMA = pa.schema(
    (
        pa.field("query_id", pa.string(), nullable=False),
        pa.field("span_id", pa.string(), nullable=False),
        pa.field("collection_id", pa.string(), nullable=False),
        pa.field("media_id", pa.string(), nullable=False),
        pa.field("source_path", pa.string(), nullable=False),
        pa.field("start_seconds", pa.float64(), nullable=False),
        pa.field("middle_seconds", pa.float64(), nullable=False),
        pa.field("end_seconds", pa.float64(), nullable=False),
        pa.field("anchor_paths", pa.list_(pa.string()), nullable=False),
        pa.field("anchor_sha256", pa.list_(pa.string()), nullable=False),
        pa.field("presentation_id", pa.string(), nullable=False),
        pa.field("directive_id", pa.string(), nullable=False),
        pa.field("semantic_relation", pa.string(), nullable=False),
        pa.field("length_pair_ordinal", pa.int16(), nullable=False),
        pa.field("expected_descriptive_sentence_count", pa.int16(), nullable=False),
        pa.field("expected_requesting_sentence_count", pa.int16(), nullable=False),
        pa.field("observed_descriptive_sentence_count", pa.int16(), nullable=False),
        pa.field("observed_requesting_sentence_count", pa.int16(), nullable=False),
        pa.field("descriptive_sentence_count_match", pa.bool_(), nullable=False),
        pa.field("requesting_sentence_count_match", pa.bool_(), nullable=False),
        pa.field("sentence_counts_match", pa.bool_(), nullable=False),
        pa.field("output_format", pa.string(), nullable=False),
        pa.field("parse_status", pa.string(), nullable=False),
        pa.field("block_order", pa.list_(pa.string()), nullable=False),
        pa.field("block_order_conformant", pa.bool_()),
        pa.field("sampling_seed", pa.int64(), nullable=False),
        pa.field("replica", pa.string(), nullable=False),
        pa.field("endpoint", pa.string(), nullable=False),
        pa.field("model", pa.string(), nullable=False),
        pa.field("receipt_admitted_max_in_flight", pa.int16(), nullable=False),
        pa.field("run_max_in_flight", pa.int16(), nullable=False),
        pa.field("deployment_configuration_sha256", pa.string(), nullable=False),
        pa.field("pool_receipt_id", pa.string(), nullable=False),
        pa.field("attempts", pa.int16(), nullable=False),
        pa.field("attempt_history_json", pa.string(), nullable=False),
        pa.field("http_status", pa.int16(), nullable=False),
        pa.field("transport_error_kind", pa.string(), nullable=False),
        pa.field("transport_retryable", pa.bool_(), nullable=False),
        pa.field("transport_retry_exhausted", pa.bool_(), nullable=False),
        pa.field("finish_reason", pa.string(), nullable=False),
        pa.field("truncated", pa.bool_(), nullable=False),
        pa.field("truncation_reason", pa.string(), nullable=False),
        pa.field("prompt_tokens", pa.int64()),
        pa.field("completion_tokens", pa.int64()),
        pa.field("total_tokens", pa.int64()),
        pa.field("reasoning_tokens", pa.int64()),
        pa.field("outcome", pa.string(), nullable=False),
        pa.field("durable_outcome", pa.bool_(), nullable=False),
        pa.field("resume_complete", pa.bool_(), nullable=False),
        pa.field("started_at", pa.timestamp("us", tz="UTC"), nullable=False),
        pa.field("completed_at", pa.timestamp("us", tz="UTC"), nullable=False),
        pa.field("latency_seconds", pa.float64(), nullable=False),
        pa.field("request_policy_json", pa.string(), nullable=False),
        pa.field("request_policy_sha256", pa.string(), nullable=False),
        pa.field("prompt_sha256", pa.string(), nullable=False),
        pa.field("provenance_sha256", pa.string(), nullable=False),
        pa.field("raw_response", pa.string(), nullable=False),
        pa.field("usage_json", pa.string(), nullable=False),
        pa.field("response_final", pa.string(), nullable=False),
        pa.field("response_reasoning", pa.string(), nullable=False),
        pa.field("response_reasoning_content", pa.string(), nullable=False),
        pa.field("reasoning_text", pa.string(), nullable=False),
        pa.field("response_envelope", pa.string(), nullable=False),
        pa.field("wrapper_status", pa.string(), nullable=False),
        pa.field("descriptive_sentences", pa.list_(pa.string()), nullable=False),
        pa.field("requesting_sentences", pa.list_(pa.string()), nullable=False),
        pa.field("descriptive", pa.string(), nullable=False),
        pa.field("requesting", pa.string(), nullable=False),
        pa.field("error", pa.string(), nullable=False),
        pa.field("provenance_json", pa.string(), nullable=False),
    )
)


def result_table(rows: Sequence[Mapping[str, Any]]) -> pa.Table:
    """Materialize rows under the campaign's one explicit storage ABI."""

    return pa.Table.from_pylist([dict(row) for row in rows], schema=RESULT_SCHEMA)


def _mapping_sequence_pair(
    document: Any,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    if not isinstance(document, Mapping):
        raise ValueError("the envelope is not a mapping")
    if len(document) != 2 or set(document) != {"descriptive", "requesting"}:
        raise ValueError("the envelope does not contain exactly the two blocks")
    descriptive = document["descriptive"]
    requesting = document["requesting"]
    if not isinstance(descriptive, list) or not isinstance(requesting, list):
        raise ValueError("both blocks must be lists")
    if any(
        not isinstance(value, str) or not value.strip()
        for value in (*descriptive, *requesting)
    ):
        raise ValueError("every list item must be a nonempty string")
    return (
        tuple(descriptive),
        tuple(requesting),
        tuple(str(key) for key in document),
    )


_FENCED_ENVELOPE = re.compile(
    r"(?ms)^[ \t]*(?P<fence>`{3,}|~{3,})[^\r\n]*\r?\n"
    r"(?P<body>.*?)^[ \t]*(?P=fence)[ \t]*$"
)


def _base_candidates(content: str) -> tuple[str, ...]:
    fenced = tuple(
        match.group("body").strip()
        for match in _FENCED_ENVELOPE.finditer(content)
    )
    return tuple(dict.fromkeys((content.strip(), *fenced)))


def _parse_candidates(
    candidates: Sequence[str], parser: DocumentParser
) -> LiteralEnvelope:
    last_error: Exception = ValueError("no literal envelope candidate was found")
    for candidate in dict.fromkeys(candidates):
        try:
            descriptive, requesting, order = parser(candidate)
            return LiteralEnvelope(descriptive, requesting, candidate.strip(), order)
        except Exception as error:  # noqa: BLE001 - candidate errors are result data
            last_error = error
    raise ValueError(str(last_error)) from last_error


class _UniqueKeySafeLoader(yaml.SafeLoader):
    pass


def _construct_unique_yaml_mapping(
    loader: yaml.SafeLoader, node: yaml.nodes.MappingNode, deep: bool = False
) -> dict[Any, Any]:
    pairs = loader.construct_pairs(node, deep=deep)
    mapping: dict[Any, Any] = {}
    for key, value in pairs:
        if key in mapping:
            raise yaml.constructor.ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                f"duplicate key {key!r}",
                node.start_mark,
            )
        mapping[key] = value
    return mapping


_UniqueKeySafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_yaml_mapping,
)


def _yaml_document(
    candidate: str,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    return _mapping_sequence_pair(yaml.load(candidate, Loader=_UniqueKeySafeLoader))


def _yaml_envelope(content: str) -> LiteralEnvelope:
    key_line = re.compile(
        r"^\s*(?:descriptive|requesting|['\"]descriptive['\"]|"
        r"['\"]requesting['\"])\s*:"
    )
    bases = _base_candidates(content)
    suffixes = tuple(
        "\n".join(lines[index:]).strip()
        for base in bases
        for lines in (base.splitlines(),)
        for index in range(len(lines) - 1, -1, -1)
        if key_line.match(lines[index])
    )
    return _parse_candidates((*bases, *suffixes), _yaml_document)


def _unique_json_object(pairs: Sequence[tuple[str, Any]]) -> dict[str, Any]:
    mapping: dict[str, Any] = {}
    for key, value in pairs:
        if key in mapping:
            raise ValueError(f"duplicate JSON key {key!r}")
        mapping[key] = value
    return mapping


def _raw_json_extent(decoder: json.JSONDecoder, candidate: str) -> int | None:
    try:
        return decoder.raw_decode(candidate)[1]
    except json.JSONDecodeError:
        return None


def _json_document(
    candidate: str,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    return _mapping_sequence_pair(
        json.loads(candidate, object_pairs_hook=_unique_json_object)
    )


def _json_envelope(content: str) -> LiteralEnvelope:
    decoder = json.JSONDecoder()
    bases = _base_candidates(content)
    extracted = tuple(
        base[start : start + extent]
        for base in bases
        for start in reversed(
            tuple(match.start() for match in re.finditer(r"\{", base))
        )
        for extent in (_raw_json_extent(decoder, base[start:]),)
        if extent is not None
    )
    return _parse_candidates((*bases, *extracted), _json_document)


def _xml_document(
    candidate: str,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    root = element_tree.fromstring(candidate)
    if root.tag != "response":
        raise ValueError("the XML root is not response")
    blocks = tuple(root)
    block_names = tuple(block.tag for block in blocks)
    if len(blocks) != 2 or set(block_names) != {"descriptive", "requesting"}:
        raise ValueError("the XML response does not contain exactly the two blocks")
    if root.text and root.text.strip():
        raise ValueError("text outside the XML blocks is not admitted")
    sentences: dict[str, tuple[str, ...]] = {}
    for block in blocks:
        if block.text and block.text.strip():
            raise ValueError("text outside XML sentence elements is not admitted")
        elements = tuple(block)
        if any(sentence.tag != "sentence" for sentence in elements):
            raise ValueError("XML blocks may contain only sentence elements")
        values = tuple(
            "".join(sentence.itertext()).strip() for sentence in elements
        )
        if any(not value for value in values):
            raise ValueError("every XML sentence must contain nonempty text")
        if any(sentence.tail and sentence.tail.strip() for sentence in elements):
            raise ValueError("text between XML sentence elements is not admitted")
        if block.tail and block.tail.strip():
            raise ValueError("text between XML blocks is not admitted")
        sentences[block.tag] = values
    return sentences["descriptive"], sentences["requesting"], block_names


def _xml_envelope(content: str) -> LiteralEnvelope:
    bases = _base_candidates(content)
    closing = "</response>"
    extracted = tuple(
        base[match.start() : end + len(closing)]
        for base in bases
        for match in reversed(tuple(re.finditer(r"<response(?:\s|>)", base)))
        for end in (base.find(closing, match.start()),)
        if end >= 0
    )
    return _parse_candidates((*bases, *extracted), _xml_document)


_MARKDOWN_HEADING = re.compile(
    r"^[ \t]{0,3}##[ \t]+(Descriptive|Requesting)[ \t]*#*[ \t]*$",
    re.IGNORECASE,
)
_MARKDOWN_LIST_ITEM = re.compile(
    r"^[ \t]{0,3}(?:[-*][ \t]+|\d+[.)][ \t]+)(.+)$"
)


def _markdown_document(
    candidate: str,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    lines = tuple(line for line in candidate.strip().splitlines() if line.strip())
    heading_rows = tuple(
        (index, match.group(1).casefold())
        for index, line in enumerate(lines)
        if (match := _MARKDOWN_HEADING.fullmatch(line)) is not None
    )
    if (
        len(heading_rows) != 2
        or {heading for _index, heading in heading_rows}
        != {"descriptive", "requesting"}
    ):
        raise ValueError("the two Markdown headings are missing or repeated")
    if heading_rows[0][0] != 0:
        raise ValueError("text precedes the first Markdown block")
    sections: dict[str, tuple[str, ...]] = {}
    for ordinal, (begin, heading) in enumerate(heading_rows):
        end = (
            heading_rows[ordinal + 1][0]
            if ordinal + 1 < len(heading_rows)
            else len(lines)
        )
        matches = tuple(
            _MARKDOWN_LIST_ITEM.fullmatch(line)
            for line in lines[begin + 1 : end]
        )
        if any(match is None for match in matches):
            raise ValueError("Markdown blocks may contain only list items")
        values = tuple(match.group(1) for match in matches if match is not None)
        if any(not value.strip() for value in values):
            raise ValueError("every Markdown list item must be nonempty")
        sections[heading] = values
    return (
        sections["descriptive"],
        sections["requesting"],
        tuple(heading for _index, heading in heading_rows),
    )


def _markdown_envelope(content: str) -> LiteralEnvelope:
    bases = _base_candidates(content)
    extracted = tuple(
        base[position:].strip()
        for base in bases
        for position in reversed(
            tuple(
                match.start()
                for match in re.finditer(
                    r"(?im)^[ \t]{0,3}##[ \t]+(?:Descriptive|Requesting)"
                    r"[ \t]*#*[ \t]*$",
                    base,
                )
            )
        )
    )
    return _parse_candidates((*bases, *extracted), _markdown_document)


_TAGGED_BLOCK = re.compile(
    r"(?ms)^[ \t]*\[(DESCRIPTIVE|REQUESTING)\][ \t]*$"
    r"(?P<body>.*?)"
    r"^[ \t]*\[/\1\][ \t]*$"
)


def _tagged_document(
    candidate: str,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    matches = tuple(_TAGGED_BLOCK.finditer(candidate))
    names = tuple(match.group(1).casefold() for match in matches)
    if len(matches) != 2 or set(names) != {"descriptive", "requesting"}:
        raise ValueError("the tagged-text blocks are missing or repeated")
    gaps = (
        candidate[: matches[0].start()],
        candidate[matches[0].end() : matches[1].start()],
        candidate[matches[1].end() :],
    )
    if any(gap.strip() for gap in gaps):
        raise ValueError("text outside the tagged-text blocks is not admitted")
    blocks: dict[str, tuple[str, ...]] = {}
    for name, match in zip(names, matches, strict=True):
        item_lines = tuple(
            line.strip()
            for line in match.group("body").splitlines()
            if line.strip()
        )
        if any(
            not line.startswith("- ") or not line[2:].strip()
            for line in item_lines
        ):
            raise ValueError(
                "every tagged-text sentence must be a nonempty '- ' item"
            )
        blocks[name] = tuple(line[2:].strip() for line in item_lines)
    return blocks["descriptive"], blocks["requesting"], names


def _tagged_envelope(content: str) -> LiteralEnvelope:
    bases = _base_candidates(content)
    matches = tuple(_TAGGED_BLOCK.finditer(content))
    extracted = (
        (content[matches[-2].start() : matches[-1].end()].strip(),)
        if len(matches) >= 2
        else ()
    )
    return _parse_candidates((*bases, *extracted), _tagged_document)


_FORMAT_PARSERS: Mapping[str, Callable[[str], LiteralEnvelope]] = {
    "yaml": _yaml_envelope,
    "xml": _xml_envelope,
    "markdown": _markdown_envelope,
    "json": _json_envelope,
    "tagged_text": _tagged_envelope,
}


def parse_blocks(content: str, output_format: str) -> ParsedBlocks:
    parser = _FORMAT_PARSERS.get(output_format)
    if parser is None:
        return ParsedBlocks(
            "",
            "",
            (),
            (),
            "",
            "unavailable",
            "unknown_format",
            (),
            None,
            output_format,
        )
    try:
        parsed = parser(content)
    except Exception as error:  # noqa: BLE001 - parse failure is result data
        return ParsedBlocks(
            "",
            "",
            (),
            (),
            "",
            "unavailable",
            f"invalid_{output_format}",
            (),
            None,
            f"{type(error).__name__}: {error}",
        )
    return ParsedBlocks(
        " ".join(parsed.descriptive),
        " ".join(parsed.requesting),
        parsed.descriptive,
        parsed.requesting,
        parsed.envelope,
        "whole_final" if parsed.envelope.strip() == content.strip() else "extracted",
        "parsed",
        parsed.block_order,
        parsed.block_order == ("descriptive", "requesting"),
        "",
    )
