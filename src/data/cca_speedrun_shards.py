"""Shared speedrun shard layout and document boundaries. No ML or array-library dependency."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import NamedTuple

from .clodtok import SPELLING, VOCAB_METHODS

SPLIT_SPECS = (
    ("pretrain_train", "train", False),
    ("pretrain_val", "holdout", False),
    ("chat_train", "train", True),
    ("chat_val", "holdout", True),
)
SPLITS = tuple(name for name, _, _ in SPLIT_SPECS)


class DocMeta(NamedTuple):
    doc_index: int
    doc_id: str
    external_doc_id: str
    src_id: int
    tok_lo: int
    tok_hi: int
    raw_bytes: int
    wire_bytes: int
    acquired_bytes: int
    modality: str
    prompt_tok_len: int
    is_chat: bool

    @property
    def origin(self) -> tuple[int, str]:
        return self.src_id, self.external_doc_id


def split_files(split: str) -> dict[str, str]:
    return {key: f"{split}.{suffix}" for key, suffix in (
        ("ids", "ids.u16"), ("scopes", "scopes.u16"), ("loss_mask", "loss_mask.u8"),
        ("src_id", "src_id.u8"), ("docs", "docs.jsonl"),
    )}


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_documents(directory: Path, split: str, meta: dict, ids, scopes, src_ids, mask) -> tuple[DocMeta, ...]:
    """Interpret the same uint16/uint8 buffers for MLX packing and credit measurements."""
    if meta.get("spelling") != SPELLING:
        raise ValueError("Rebuild this shard with the full ccctok/clodtok vocabulary")
    part = meta["splits"][split]
    files = split_files(split)
    n = part["num_tokens"]
    if part["files"] != files or n <= 0 or any(len(a) != n for a in (ids, scopes, src_ids, mask)):
        raise ValueError(f"{split}: manifest and sidecar lengths disagree")
    actual = {files[key]: hashlib.sha256(data).hexdigest()
              for key, data in (("ids", ids), ("scopes", scopes), ("loss_mask", mask), ("src_id", src_ids))}
    actual[files["docs"]] = file_sha256(directory / files["docs"])
    if actual != part.get("sha256"):
        raise ValueError(f"{split}: sidecar contents differ from manifest")
    if (ids.max() if hasattr(ids, "max") else max(ids)) >= meta["vocab_size"]:
        raise ValueError(f"{split}: ID outside declared vocabulary")
    sources = {name: i for i, name in enumerate(meta["sources"])}
    chat = split.startswith("chat_")
    docs = []
    cursor = 0
    source_counts, modality_counts, target_counts = Counter(), Counter(), Counter()
    src_bytes, mask_bytes = memoryview(src_ids), memoryview(mask)
    with (directory / files["docs"]).open(encoding="utf-8") as stream:
        for index, line in enumerate(stream):
            rec = json.loads(line)
            source = rec["source"]
            lo = rec["tok_start"]
            hi = lo + rec["tok_len"]
            prompt = rec["prompt_tok_len"]
            sid = sources[source]
            modality = rec["modality"]
            arm = meta["source_arms"][source]
            allowed = ("chat" if chat else "text",) if arm == "webtext" else ("image", "motion", "audio")
            if (lo != cursor or not lo + 1 < hi <= n or rec["raw_bytes"] <= 0 or rec["wire_bytes"] <= 0
                    or not rec["doc_id"] or not rec.get("external_doc_id") or rec["is_chat"] is not chat
                    or arm not in ("webtext", "multimodal") or modality not in allowed
                    or modality not in meta["modalities"]
                    or rec["acquired_bytes"] != rec["raw_bytes"] * (2 if modality == "motion" else 1)
                    or not (0 < prompt < hi - lo if chat else prompt == 0)
                    or src_bytes[lo:hi] != bytes([sid]) * (hi - lo)
                    or mask_bytes[lo:hi] != bytes(prompt) + b"\x01" * (hi - lo - prompt)):
                raise ValueError(f"{split}: inconsistent identity, split, range or mask at row {index + 1}")
            docs.append(DocMeta(index, rec["doc_id"], rec["external_doc_id"], sid, lo, hi,
                                rec["raw_bytes"], rec["wire_bytes"], rec["acquired_bytes"], modality, prompt, chat))
            cursor = hi
            source_counts[source] += hi - lo
            modality_counts[modality] += hi - lo
            target_counts[source] += hi - lo - max(1, prompt)
    if (cursor != n or len(docs) != part["num_docs"]
            or sum(d.raw_bytes for d in docs) != part["raw_bytes"]
            or sum(d.wire_bytes for d in docs) != part["wire_bytes"]
            or source_counts != Counter(part["source_tokens"])
            or modality_counts != Counter(part["modality_tokens"])
            or target_counts != Counter(part["source_prediction_positions"])):
        raise ValueError(f"{split}: manifest totals disagree with document rows")
    return tuple(docs)
