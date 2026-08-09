"""Pure build/runtime identity semantics for native TinyStories fields."""

import re


TINYSTORIES_CORPUS_INDEX_FORMAT = "attn_demo_tinystories_corpus_index_v4"


def sanitize_tinystories_text(text: str) -> str:
    """Canonicalize exactly the codepoints accepted by the native renderer."""

    text = (
        text.replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u2014", "-")
        .replace("\u2013", "-")
    )
    printable = "".join(
        character if 32 <= ord(character) < 127 else " "
        for character in text
    )
    return re.sub(r"\s+", " ", printable).strip()


__all__ = [
    "TINYSTORIES_CORPUS_INDEX_FORMAT",
    "sanitize_tinystories_text",
]
