"""Stateless ordinal draws and rank-strided CCA3 batches. Record APIs enumerate finite sources only."""
from __future__ import annotations

from array import array
from bisect import bisect_right
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import cached_property
from itertools import accumulate, count, islice
from pathlib import Path
import sys
from threading import RLock
from typing import NamedTuple

import torch

from src.artifact_publication import bytes_sha256, canonical_json_dumps

from ..header import clodtok
from . import source_codecs as codecs
from .source_codecs import REPO_ROOT, OctetRecord, SampledDocument, choose, splitmix64

DEFAULT_CURRICULUM_PATH = REPO_ROOT / "configs/data/multimodal_speedrun_curriculum.toml"
DEFAULT_VOCAB_DIR = REPO_ROOT / "cmux-assets/main/closure-atlas/ccc/ccctok-clodtok"
MODALITY_ORDER: tuple[str, ...] = ("text", "chat", "image", "motion", "audio")


def _u16_array(raw: bytes) -> array:
    arr = array("H")
    arr.frombytes(raw)
    if sys.byteorder != "little":
        arr.byteswap()
    return arr


class LiveDocument(NamedTuple):
    ordinal: int
    source: str
    modality: str
    parent_id: str
    ids_u16: array
    scopes_u16: array
    loss_mask_u8: array
    src_id: int
    raw_bytes: int
    prompt_tok_len: int
    is_chat: bool


class PackedBatch(NamedTuple):
    input_ids: torch.Tensor
    target_ids: torch.Tensor
    scopes: torch.Tensor
    doc_ids: torch.Tensor | None
    loss_mask: torch.Tensor
    valid_tokens: int
    raw_bytes: float


class LiveCorpusLoader:
    def __init__(self, curriculum=DEFAULT_CURRICULUM_PATH, *, seed=None, prefetch=8,
                 vocab_dir=DEFAULT_VOCAB_DIR, vocab_name="clodtok", toml_text=None, base_dir=None, extra_sources=()):
        self.curriculum = None if toml_text is not None or curriculum is None else REPO_ROOT / Path(curriculum).expanduser()
        cfg = codecs.load_corpus_config(self.curriculum or toml_text or "", is_text=self.curriculum is None, base_dir=base_dir)
        self.cfg = codecs.extend_config(cfg, extra_sources)
        self.specs, self.title = self.cfg.sources, cfg.title
        self.seed, self.prefetch = cfg.seed if seed is None else seed, prefetch
        self.sources = {src.name: src for src in self.specs}
        self.source_names = tuple(self.sources)
        self.weights = {chat: self.cfg.source_weights(chat) for chat in (False, True)}
        self.vocab_name = vocab_name
        filename = f"{vocab_name}-{cfg.vocab_raw['vocab_size']}.ccv"
        self.book = REPO_ROOT / Path(vocab_dir).expanduser() / filename if vocab_dir else None
        self._state = {"lock": RLock()}

    @classmethod
    def from_toml(cls, path, **kwargs) -> "LiveCorpusLoader":
        return cls(Path(path).expanduser().resolve(), **kwargs)

    @classmethod
    def from_toml_text(cls, text: str, base_dir: Path | None = None, **kwargs) -> "LiveCorpusLoader":
        return cls(toml_text=text, base_dir=base_dir, **kwargs)

    @cached_property
    def records(self) -> tuple[OctetRecord, ...]:
        with self._state["lock"]:
            return codecs.collect_source_records(self.specs, self.cfg.base_dir, state_cache=self._state)

    def by_source(self, name: str) -> tuple[OctetRecord, ...]:
        with self._state["lock"]:
            return codecs.source_records(self.specs, self.cfg.base_dir, name, self._state) if name in self.sources else ()

    def get(self, item_id: str) -> OctetRecord:
        name, _, index = item_id.rpartition(":")
        rows = self.by_source(name)
        if len(index) <= 19 and index.isdecimal() and (i := int(index)) < len(rows) and rows[i].item_id == item_id:
            return rows[i]
        raise KeyError(item_id)

    def sample_record(self, ordinal: int, *, source: str | None = None) -> OctetRecord:
        counter = splitmix64(self.seed) ^ ordinal
        if source is None:
            return self.records[choose(counter, len(self.records))]
        return codecs.source_record(self.cfg, self.sources[source], counter, self._state)

    def extract_media_clip(self, source: str, *, n_frames: int = 8, height: int = 54, width: int = 96,
                           aud_frames: int = 8, aud_samples: int = 512, seek_s: float = 30.0,
                           video_index: int = 0) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        return codecs.extract_media_clip(self.cfg, self.sources[source], n_frames=n_frames, height=height, width=width,
                                         aud_frames=aud_frames, aud_samples=aud_samples, seek_s=seek_s, video_index=video_index)

    @cached_property
    def _book_bytes(self):
        if self.book is None:
            raise ValueError("ID encoding requires a vocabulary directory")
        return self.book.read_bytes()

    @cached_property
    def vocab(self):
        book = clodtok.vocab(self._book_bytes)
        if book.method != clodtok.VOCAB_METHODS[self.vocab_name] or book.size != self.cfg.vocab_raw["vocab_size"]:
            raise ValueError(f"Incorrect dictionary method or size in {self.book}")
        return book

    def provenance(self) -> dict:
        return {"vocab_name": self.vocab_name, "seed": self.seed, "curriculum_sha256": self.cfg.input_sha256,
                "vocab_sha256": bytes_sha256(self._book_bytes) if self.book else None}

    def input_digest(self) -> bytes:
        return bytes.fromhex(bytes_sha256(canonical_json_dumps(self.provenance()).encode()))

    def _selection(self, ordinal: int, *, split: str = "train", is_chat: bool = False,
                   source: str | None = None, modality: str | None = None):
        if split not in ("train", "holdout") or ordinal < 0:
            raise ValueError((split, ordinal))
        is_chat = is_chat or modality == "chat"
        domain = 2 * int(is_chat) + int(split == "holdout")
        counter = splitmix64(splitmix64(splitmix64(self.seed) ^ domain) ^ ordinal)
        weights = self.weights[is_chat]
        names = [n for n in weights if (source is None or n == source)
                 and (modality is None or modality in self.sources[n].modalities)]
        while names:
            ends = list(accumulate(round(weights[n] * (1 << 53)) for n in names))
            src = self.sources[names[bisect_right(ends, choose(counter, ends[-1]))]]
            if codecs.has_split(self.cfg, src, split, self._state, modality):
                draw = splitmix64(counter + 1 + src.src_id)
                return self.cfg, src, split, draw, is_chat, modality, self._state
            names.remove(src.name)
            counter = splitmix64(counter)
        raise ValueError(f"No {split} source for {source=}, {modality=}")

    def sample(self, ordinal: int, **selection) -> SampledDocument:
        return codecs.sample_source_document(*self._selection(ordinal, **selection))

    def encode(self, ordinal: int, sample: SampledDocument) -> LiveDocument:
        ids, scopes, prompt = clodtok.encode_to_ids_with_scopes(
            sample.wire, self.vocab, release_byte=sample.prompt_byte_cut if sample.is_chat else 0)
        return self._live(ordinal, sample.source, sample.modality, sample.parent_id, ids, scopes,
                          sample.src_id, sample.raw_bytes, prompt, sample.is_chat)

    @staticmethod
    def _live(ordinal, source, modality, parent, ids, scopes, src_id, size, prompt, is_chat):
        n_tok = len(ids) // 2
        mask = array("B", b"\x01" * n_tok)
        if prompt:
            mask[:prompt] = array("B", b"\x00" * min(prompt, n_tok))
        return LiveDocument(ordinal, source, modality, parent, _u16_array(ids),
                            _u16_array(scopes), mask, src_id, size, prompt, is_chat)

    def draw(self, ordinal: int, **selection) -> LiveDocument:
        return self._document(ordinal, False, selection)

    def _document(self, ordinal, window, selection):
        request = self._selection(ordinal, **selection)
        src = request[1]
        if src.kind == "gif_fields" or (
            src.kind in ("action_tapes", "field_tapes")
            and codecs.field_source(self.cfg, src, self._state).dictionary == self._book_bytes
        ):
            if window:
                return codecs.field_draw(*request, window=True, vocab=self.vocab)
            path, field, size, prompt, ids, scopes = codecs.field_draw(*request, actions=True, vocab=self.vocab)
            return self._live(ordinal, src.name, field, path, ids, scopes, src.src_id, size, prompt, request[4])
        sample = codecs.sample_source_document(*request)
        if window:
            return clodtok.action_window(sample.wire, self.vocab, sample.raw_bytes,
                                         sample.prompt_byte_cut if sample.is_chat else 0)
        return self.encode(ordinal, sample)

    def iter_documents(self, start_ordinal=0, rank=0, world_size=1, *, stop=None, raw=False, **selection):
        return self._iter(start_ordinal, rank, world_size, stop, raw, False, selection)

    def _iter(self, start_ordinal, rank, world_size, stop, raw, window, selection):
        if not 0 <= rank < world_size or self.prefetch < 1:
            raise ValueError((rank, world_size, self.prefetch))
        start = start_ordinal + rank
        indices = count(start, world_size) if stop is None else iter(range(start, stop, world_size))
        read = lambda i: self.sample(i, **selection) if raw else self._document(i, window, selection)
        pool = ThreadPoolExecutor(max_workers=self.prefetch)
        try:
            pending = deque(pool.submit(read, i) for i in islice(indices, self.prefetch))
            while pending:
                item = pending.popleft().result()
                if (i := next(indices, None)) is not None:
                    pending.append(pool.submit(read, i))
                yield item
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    def iter_windows(self, start_ordinal, rank, world_size, batch_size, seq_len, **selection):
        """Only adjacent pairs within a document contribute. Carry the last target across cuts."""
        if min(batch_size, seq_len) < 1:
            raise ValueError((batch_size, seq_len))
        docs = self._iter(start_ordinal, rank, world_size, None, False, True, selection)
        shape, capacity = (batch_size, seq_len), batch_size * seq_len
        doc, lo = next(docs, None), 0
        while doc is not None:
            x, y, scopes = (array("H", [0]) * capacity for _ in range(3))
            domains, mask = array("i", [0]) * capacity, array("f", [0.0]) * capacity
            xm, ym, sm, mm = map(memoryview, (x, y, scopes, mask))
            pos = slot = 0
            packed, raw_bytes = False, 0.0
            while pos < capacity and doc is not None:
                pairs = doc.pairs
                take = min(capacity - pos, pairs - lo)
                dst = slice(pos, pos + take)
                domains[dst] = array("i", [slot]) * take
                doc.copy_into(xm[dst], ym[dst], sm[dst], mm[dst])
                packed |= pos % seq_len != 0
                raw_bytes += doc.raw_bytes * take / pairs
                pos, lo, slot = pos + take, lo + take, slot + 1
                if lo == pairs:
                    doc, lo = next(docs, None), 0
            mask_t = torch.frombuffer(mask, dtype=torch.float32).view(shape)
            yield PackedBatch(
                torch.frombuffer(x, dtype=torch.uint16).view(shape),
                torch.frombuffer(y, dtype=torch.uint16).view(shape),
                torch.frombuffer(scopes, dtype=torch.uint16).view(shape),
                torch.frombuffer(domains, dtype=torch.int32).view(shape) if packed else None,
                mask_t,
                len(mask) - mask.count(0.0),
                raw_bytes,
            )
