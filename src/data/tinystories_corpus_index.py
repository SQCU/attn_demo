"""Identity-verified mmap index and persistent pinned TinyStories gather ABI."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re

import torch

from src.data.tinystories_layout_aot import (
    load_tinystories_layout_artifact,
    select_and_gather_tinystories,
)


TINYSTORIES_CORPUS_INDEX_FORMAT = "attn_demo_tinystories_corpus_index_v4"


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


def _stream_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as stream:
        while block := stream.read(1 << 24):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class TinyStoriesSelectionBatch:
    """Tensor-only selection result in the original document order."""

    family_ids: torch.Tensor
    family_indices: torch.Tensor
    rewrite_variants: torch.Tensor
    rewrite_depths: torch.Tensor
    content_identities: torch.Tensor

    def dlpack_tensors(self) -> tuple[torch.Tensor, ...]:
        return (
            self.family_ids,
            self.family_indices,
            self.rewrite_variants,
            self.rewrite_depths,
            self.content_identities,
        )


@dataclass(frozen=True, slots=True)
class PackedTinyStoriesRecordBatch:
    """Borrowed view of one reader-owned persistent pinned ragged arena."""

    values: torch.Tensor
    offsets: torch.Tensor
    selections: TinyStoriesSelectionBatch

    def dlpack_tensors(self) -> tuple[torch.Tensor, ...]:
        return (self.values, self.offsets, *self.selections.dlpack_tensors())


class TinyStoriesCorpusIndex:
    """One native selection/gather over exact local corpus bytes.

    Source and index files are memory mapped. The native operation selects a
    corpus family and record from each sample id, computes all ragged offsets,
    and copies independent records in parallel into one persistent pinned byte
    arena. The arena is resized only at this outer source boundary and returned
    whole; offsets carry the logical payload length without a Python scalar or
    payload-sized indexing tensor in the steady-state data path.
    """

    _FAMILY_NAMES = ("mirror", "rewrite")
    _INDEX_FIELDS = (
        ("spans", torch.int64, 2),
        ("identities", torch.uint8, 32),
        ("variants", torch.int32, 1),
        ("depths", torch.int32, 1),
    )

    def __init__(
        self,
        manifest_path: Path,
        *,
        mirror_path: Path,
        rewrite_path: Path,
        initial_byte_capacity: int = 0,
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
        source_bytes = []
        families = []
        for name, path in zip(self._FAMILY_NAMES, paths, strict=True):
            values = manifest.get(name)
            if not isinstance(values, dict):
                raise ValueError(f"TinyStories index omits {name} descriptors")
            byte_size = int(values["source_byte_size"])
            if not path.is_file() or path.stat().st_size != byte_size:
                raise RuntimeError(f"TinyStories {name} index is stale")
            if _stream_sha256(path) != str(values["source_sha256"]):
                raise RuntimeError(f"TinyStories {name} source identity disagrees")
            source_bytes.append(
                torch.from_file(
                    str(path), shared=False, size=byte_size, dtype=torch.uint8
                )
            )
            count = int(values["entry_count"])
            if count <= 0:
                raise RuntimeError("TinyStories index requires both families")
            fields = []
            for field, dtype, width in self._INDEX_FIELDS:
                indexed_path = root / str(values[f"{field}_file"])
                element_count = count * width
                mapped = self._mapped_verified(
                    indexed_path,
                    element_count,
                    dtype,
                    int(values[f"{field}_byte_size"]),
                    str(values[f"{field}_sha256"]),
                )
                fields.append(mapped.view(count, width) if width != 1 else mapped)
            families.append(tuple(fields))
        self._source_bytes = tuple(source_bytes)
        self._families = tuple(families)
        self._descriptor_capacity = 0
        self._descriptor_storage: tuple[torch.Tensor, ...] = ()
        self._offset_storage = torch.empty(0, dtype=torch.int64, pin_memory=True)
        self._byte_arena = torch.empty(
            initial_byte_capacity, dtype=torch.uint8, pin_memory=True
        )
        self._required_bytes = torch.empty(1, dtype=torch.int64, pin_memory=True)
        self._capacity_overflow = torch.empty(1, dtype=torch.bool, pin_memory=True)
        load_tinystories_layout_artifact()

    @staticmethod
    def _mapped_verified(
        path: Path,
        size: int,
        dtype: torch.dtype,
        byte_size: int,
        sha256: str,
    ) -> torch.Tensor:
        expected_bytes = size * torch.empty((), dtype=dtype).element_size()
        if (
            not path.is_file()
            or byte_size != expected_bytes
            or path.stat().st_size != expected_bytes
        ):
            raise RuntimeError(f"TinyStories index tensor has wrong size: {path}")
        if _stream_sha256(path) != sha256:
            raise RuntimeError(f"TinyStories index tensor identity disagrees: {path}")
        return torch.from_file(str(path), shared=False, size=size, dtype=dtype)

    def _reserve_descriptors(self, count: int) -> None:
        if count <= self._descriptor_capacity:
            return
        capacity = max(count, self._descriptor_capacity * 2)
        self._descriptor_capacity = capacity
        self._descriptor_storage = (
            torch.empty(capacity, dtype=torch.int64, pin_memory=True),
            torch.empty(capacity, dtype=torch.int64, pin_memory=True),
            torch.empty(capacity, dtype=torch.int32, pin_memory=True),
            torch.empty(capacity, dtype=torch.int32, pin_memory=True),
            torch.empty(capacity, 32, dtype=torch.uint8, pin_memory=True),
        )
        self._offset_storage = torch.empty(
            capacity + 1, dtype=torch.int64, pin_memory=True
        )

    @property
    def family_counts(self) -> tuple[int, int]:
        return tuple(family[0].shape[0] for family in self._families)

    def read(
        self,
        sample_ids: torch.Tensor,
        *,
        sampling_seed: int,
    ) -> PackedTinyStoriesRecordBatch:
        """Select and gather one ragged batch without payload-sized indices."""

        count = sample_ids.shape[0]
        self._reserve_descriptors(count)
        families, indices, variants, depths, identities = (
            value[:count] for value in self._descriptor_storage
        )
        offsets = self._offset_storage[: count + 1]
        mirror, rewrite = self._families
        operands = (
            self._source_bytes[0],
            self._source_bytes[1],
            mirror[0],
            rewrite[0],
            mirror[1],
            rewrite[1],
            rewrite[2],
            rewrite[3],
            sample_ids,
            sampling_seed,
            self._byte_arena,
            offsets,
            families,
            indices,
            variants,
            depths,
            identities,
            self._required_bytes,
            self._capacity_overflow,
        )
        select_and_gather_tinystories(*operands)
        if bool(self._capacity_overflow[0]):
            required = int(self._required_bytes[0])
            capacity = max(required, self._byte_arena.shape[0] * 2)
            self._byte_arena = torch.empty(
                capacity, dtype=torch.uint8, pin_memory=True
            )
            select_and_gather_tinystories(
                *operands[:10], self._byte_arena, *operands[11:]
            )
        return PackedTinyStoriesRecordBatch(
            values=self._byte_arena,
            offsets=offsets,
            selections=TinyStoriesSelectionBatch(
                family_ids=families,
                family_indices=indices,
                rewrite_variants=variants,
                rewrite_depths=depths,
                content_identities=identities,
            ),
        )


__all__ = [
    "PackedTinyStoriesRecordBatch",
    "TINYSTORIES_CORPUS_INDEX_FORMAT",
    "TinyStoriesCorpusIndex",
    "TinyStoriesSelectionBatch",
    "sanitize_tinystories_text",
]
