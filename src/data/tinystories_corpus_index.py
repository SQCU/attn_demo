"""Strict mmap span index for the two authoritative TinyStories corpora."""

from dataclasses import dataclass
import json
from pathlib import Path
import re

import torch


TINYSTORIES_CORPUS_INDEX_FORMAT = "attn_demo_tinystories_corpus_index_v3"


def sanitize_tinystories_text(text: str) -> str:
    """Canonical text normalization shared by indexing and rendering."""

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


@dataclass(frozen=True, slots=True)
class TinyStoriesByteSpanBatch:
    """Family-major descriptors; document_ids restore request order."""

    document_ids: torch.Tensor
    family_ids: torch.Tensor
    family_indices: torch.Tensor
    starts: torch.Tensor
    stops: torch.Tensor
    rewrite_variants: torch.Tensor
    rewrite_depths: torch.Tensor
    content_identities: torch.Tensor

    def dlpack_tensors(self) -> tuple[torch.Tensor, ...]:
        return (
            self.document_ids,
            self.family_ids,
            self.family_indices,
            self.starts,
            self.stops,
            self.rewrite_variants,
            self.rewrite_depths,
            self.content_identities,
        )


@dataclass(frozen=True, slots=True)
class PackedTinyStoriesRecordBatch:
    """One view of the reader-owned persistent pinned byte arena."""

    values: torch.Tensor
    offsets: torch.Tensor
    spans: TinyStoriesByteSpanBatch

    def dlpack_tensors(self) -> tuple[torch.Tensor, ...]:
        return (self.values, self.offsets, *self.spans.dlpack_tensors())


class TinyStoriesCorpusIndex:
    """Required index reader with no build, scan, parse, or payload fallback.

    Descriptors are stable-sorted by family so each read performs exactly one
    vectorized gather from each authoritative corpus into disjoint ranges of
    one final pinned ragged byte arena. Returned tensors borrow reader-owned
    storage and remain valid until a subsequent call reuses that storage.
    """

    _FAMILY_NAMES = ("mirror", "rewrite")

    def __init__(
        self,
        manifest_path: Path,
        *,
        mirror_path: Path,
        rewrite_path: Path,
    ) -> None:
        manifest_path = manifest_path.expanduser().resolve()
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"required TinyStories corpus index is absent: {manifest_path}"
            )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("format") != TINYSTORIES_CORPUS_INDEX_FORMAT:
            raise ValueError("TinyStories corpus index format is unsupported")
        root = manifest_path.parent
        paths = (
            mirror_path.expanduser().resolve(),
            rewrite_path.expanduser().resolve(),
        )
        self._source_bytes: tuple[torch.Tensor, ...] = ()
        self._families: tuple[
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], ...
        ] = ()
        source_bytes = []
        families = []
        for name, path in zip(self._FAMILY_NAMES, paths, strict=True):
            values = manifest.get(name)
            if not isinstance(values, dict):
                raise ValueError(f"TinyStories index omits {name} descriptors")
            byte_size = int(values["source_byte_size"])
            if not path.is_file() or path.stat().st_size != byte_size:
                raise RuntimeError(f"TinyStories {name} index is stale")
            source_bytes.append(
                torch.from_file(
                    str(path), shared=False, size=byte_size, dtype=torch.uint8
                )
            )
            count = int(values["entry_count"])
            if count <= 0:
                raise RuntimeError("TinyStories index requires both families")
            families.append(
                (
                    self._mapped(
                        root / str(values["spans_file"]),
                        count * 2,
                        torch.int64,
                    ).view(count, 2),
                    self._mapped(
                        root / str(values["identities_file"]),
                        count * 32,
                        torch.uint8,
                    ).view(count, 32),
                    self._mapped(
                        root / str(values["variants_file"]),
                        count,
                        torch.int32,
                    ),
                    self._mapped(
                        root / str(values["depths_file"]),
                        count,
                        torch.int32,
                    ),
                )
            )
        self._source_bytes = tuple(source_bytes)
        self._families = tuple(families)
        self._descriptor_capacity = 0
        self._descriptor_storage: tuple[torch.Tensor, ...] = ()
        self._offset_storage = torch.empty(
            0, dtype=torch.int64, pin_memory=True
        )
        self._byte_arena = torch.empty(0, dtype=torch.uint8, pin_memory=True)

    @staticmethod
    def _mapped(path: Path, size: int, dtype: torch.dtype) -> torch.Tensor:
        element_size = torch.empty((), dtype=dtype).element_size()
        expected_bytes = size * element_size
        if not path.is_file() or path.stat().st_size != expected_bytes:
            raise RuntimeError(f"TinyStories index tensor has wrong size: {path}")
        return torch.from_file(str(path), shared=False, size=size, dtype=dtype)

    def _reserve_descriptors(self, count: int) -> None:
        if count <= self._descriptor_capacity:
            return
        self._descriptor_capacity = count
        self._descriptor_storage = (
            *(
                torch.empty(count, dtype=torch.int64, pin_memory=True)
                for _ in range(5)
            ),
            *(
                torch.empty(count, dtype=torch.int32, pin_memory=True)
                for _ in range(2)
            ),
            torch.empty(count, 32, dtype=torch.uint8, pin_memory=True),
        )
        self._offset_storage = torch.empty(
            count + 1, dtype=torch.int64, pin_memory=True
        )

    @property
    def family_counts(self) -> tuple[int, int]:
        return tuple(family[0].shape[0] for family in self._families)

    def describe(
        self,
        family_ids: torch.Tensor,
        selections: torch.Tensor,
    ) -> TinyStoriesByteSpanBatch:
        if (
            family_ids.device.type != "cpu"
            or selections.device.type != "cpu"
            or family_ids.dtype != torch.int64
            or selections.dtype != torch.int64
            or family_ids.shape != selections.shape
            or family_ids.ndim != 1
        ):
            raise ValueError("TinyStories descriptors require paired CPU int64 rows")
        if family_ids.numel() and not bool(
            family_ids.ge(0).logical_and(family_ids.lt(2)).all()
        ):
            raise ValueError("TinyStories family ids must be zero or one")
        count = family_ids.shape[0]
        if count == 0:
            raise ValueError("TinyStories batches must contain at least one document")
        self._reserve_descriptors(count)
        order = torch.argsort(family_ids, stable=True)
        ordered_family = family_ids.index_select(0, order)
        ordered_selections = selections.index_select(0, order)
        fields = tuple(value[:count] for value in self._descriptor_storage)
        documents, families, indices, starts, stops, variants, depths, identities = (
            fields
        )
        documents.copy_(order)
        families.copy_(ordered_family)
        variants.fill_(-1)
        depths.fill_(-1)
        family_zero_count = int(ordered_family.eq(0).sum())
        boundaries = (0, family_zero_count, count)
        for family, (source_spans, source_ids, source_variants, source_depths) in (
            enumerate(self._families)
        ):
            begin, end = boundaries[family : family + 2]
            family_count = end - begin
            if family_count == 0:
                continue
            target = slice(begin, end)
            selected_indices = ordered_selections[target].remainder(
                source_spans.shape[0]
            )
            indices[target].copy_(selected_indices)
            torch.index_select(
                source_spans[:, 0], 0, selected_indices, out=starts[target]
            )
            torch.index_select(
                source_spans[:, 1], 0, selected_indices, out=stops[target]
            )
            torch.index_select(
                source_ids, 0, selected_indices, out=identities[target]
            )
            torch.index_select(
                source_variants, 0, selected_indices, out=variants[target]
            )
            torch.index_select(
                source_depths, 0, selected_indices, out=depths[target]
            )
        return TinyStoriesByteSpanBatch(
            document_ids=documents,
            family_ids=families,
            family_indices=indices,
            starts=starts,
            stops=stops,
            rewrite_variants=variants,
            rewrite_depths=depths,
            content_identities=identities,
        )

    def read(self, spans: TinyStoriesByteSpanBatch) -> PackedTinyStoriesRecordBatch:
        count = spans.starts.shape[0]
        if count > self._descriptor_capacity:
            raise ValueError("span descriptors are not owned by this reader")
        lengths = spans.stops - spans.starts
        offsets = self._offset_storage[: count + 1]
        offsets[0] = 0
        torch.cumsum(lengths, 0, out=offsets[1:])
        total = int(offsets[-1])
        if self._byte_arena.shape[0] < total:
            self._byte_arena = torch.empty(total, dtype=torch.uint8, pin_memory=True)
        family_zero_count = int(spans.family_ids.eq(0).sum())
        boundaries = (0, family_zero_count, count)
        for family, source in enumerate(self._source_bytes):
            begin, end = boundaries[family : family + 2]
            family_count = end - begin
            if family_count == 0:
                continue
            family_lengths = lengths[begin:end]
            relative_document = torch.repeat_interleave(
                torch.arange(family_count, dtype=torch.int64), family_lengths
            )
            family_offsets = torch.empty(
                family_count + 1, dtype=torch.int64
            )
            family_offsets[0] = 0
            torch.cumsum(family_lengths, 0, out=family_offsets[1:])
            local = torch.arange(relative_document.shape[0], dtype=torch.int64)
            local.sub_(
                family_offsets[:-1].index_select(0, relative_document)
            )
            source_indices = spans.starts[begin:end].index_select(
                0, relative_document
            )
            source_indices.add_(local)
            output_begin = int(offsets[begin])
            target = self._byte_arena.narrow(
                0, output_begin, source_indices.shape[0]
            )
            torch.index_select(source, 0, source_indices, out=target)
        return PackedTinyStoriesRecordBatch(
            values=self._byte_arena[:total], offsets=offsets, spans=spans
        )


__all__ = [
    "PackedTinyStoriesRecordBatch",
    "TINYSTORIES_CORPUS_INDEX_FORMAT",
    "TinyStoriesByteSpanBatch",
    "TinyStoriesCorpusIndex",
    "sanitize_tinystories_text",
]
