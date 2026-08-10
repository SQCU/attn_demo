"""Identity-verified mmap index and persistent pinned TinyStories gather ABI."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import torch

from src.tinystories_text_semantics import (
    TINYSTORIES_CORPUS_INDEX_FORMAT,
    sanitize_tinystories_text,
)

from src.data.tinystories_layout_aot import (
    load_tinystories_layout_artifact,
    select_and_gather_tinystories,
)


def _stream_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as stream:
        while block := stream.read(1 << 24):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class PackedTinyStoriesRecordBatch:
    """Borrowed view of one reader-owned persistent pinned ragged arena."""

    values: torch.Tensor
    offsets: torch.Tensor
    family_ids: torch.Tensor
    family_indices: torch.Tensor
    rewrite_variants: torch.Tensor
    rewrite_depths: torch.Tensor
    content_identities: torch.Tensor
    required_byte_capacity: torch.Tensor
    capacity_overflow: torch.Tensor

@dataclass(frozen=True, slots=True)
class TinyStoriesCorpusArtifact:
    """Identity-verified mmap tensors shared by every staging slot."""

    source_bytes: tuple[torch.Tensor, torch.Tensor]
    families: tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]

    @property
    def family_counts(self) -> tuple[int, int]:
        return tuple(family[0].shape[0] for family in self.families)


class TinyStoriesCorpusSlot:
    """One native selection/gather over a shared exact corpus artifact.

    Source and index files are memory mapped. The native operation selects a
    corpus family and record from each sample id, computes all ragged offsets,
    and copies independent records in parallel into one persistent pinned byte
    arena. The arena is resized only at this outer source boundary and returned
    whole; offsets carry the logical payload length without a Python scalar or
    payload-sized indexing tensor in the steady-state data path.
    """

    def __init__(
        self,
        artifact: TinyStoriesCorpusArtifact,
        initial_byte_capacity: int = 0,
    ) -> None:
        self._artifact = artifact
        self._descriptor_capacity = 0
        self._descriptor_storage: tuple[torch.Tensor, ...] = ()
        self._offset_storage = torch.empty(0, dtype=torch.int64, pin_memory=True)
        self._byte_arena = torch.empty(
            initial_byte_capacity, dtype=torch.uint8, pin_memory=True
        )
        self._required_bytes = torch.empty(1, dtype=torch.int64, pin_memory=True)
        self._capacity_overflow = torch.empty(1, dtype=torch.bool, pin_memory=True)
        self._publication: PackedTinyStoriesRecordBatch | None = None
        self._publication_count = 0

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
        self._publication = None

    def read(
        self,
        sample_ids: torch.Tensor,
        kind_ids: torch.Tensor,
        *,
        text_kind: int,
        sampling_seed: int,
    ) -> PackedTinyStoriesRecordBatch:
        """Select and gather one ragged batch without payload-sized indices."""

        count = sample_ids.shape[0]
        self._reserve_descriptors(count)
        publication = self._publication
        if publication is None or self._publication_count != count:
            publication = PackedTinyStoriesRecordBatch(
                values=self._byte_arena,
                offsets=self._offset_storage[: count + 1],
                family_ids=self._descriptor_storage[0][:count],
                family_indices=self._descriptor_storage[1][:count],
                rewrite_variants=self._descriptor_storage[2][:count],
                rewrite_depths=self._descriptor_storage[3][:count],
                content_identities=self._descriptor_storage[4][:count],
                required_byte_capacity=self._required_bytes,
                capacity_overflow=self._capacity_overflow,
            )
            self._publication = publication
            self._publication_count = count
        mirror, rewrite = self._artifact.families
        select_and_gather_tinystories(
            self._artifact.source_bytes[0],
            self._artifact.source_bytes[1],
            mirror[0],
            rewrite[0],
            mirror[1],
            rewrite[1],
            rewrite[2],
            rewrite[3],
            sample_ids,
            kind_ids,
            text_kind,
            sampling_seed,
            publication.values,
            publication.offsets,
            publication.family_ids,
            publication.family_indices,
            publication.rewrite_variants,
            publication.rewrite_depths,
            publication.content_identities,
            publication.required_byte_capacity,
            publication.capacity_overflow,
        )
        return publication

    def grow_byte_arena(self, required_capacity: int) -> None:
        """Grow only after outer asynchronous capacity retirement."""

        capacity = max(required_capacity, self._byte_arena.shape[0] * 2)
        self._byte_arena = torch.empty(
            capacity, dtype=torch.uint8, pin_memory=True
        )
        self._publication = None


_FAMILY_NAMES = ("mirror", "rewrite")
_INDEX_FIELDS = (
    ("spans", torch.int64, 2),
    ("identities", torch.uint8, 32),
    ("variants", torch.int32, 1),
    ("depths", torch.int32, 1),
)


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


def open_tinystories_corpus_artifact(
    manifest_path: Path,
    *,
    mirror_path: Path,
    rewrite_path: Path,
) -> TinyStoriesCorpusArtifact:
    """Verify and map the immutable corpus once for all staging arenas."""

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
    for name, path in zip(_FAMILY_NAMES, paths, strict=True):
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
        for field, dtype, width in _INDEX_FIELDS:
            indexed_path = root / str(values[f"{field}_file"])
            element_count = count * width
            mapped = _mapped_verified(
                indexed_path,
                element_count,
                dtype,
                int(values[f"{field}_byte_size"]),
                str(values[f"{field}_sha256"]),
            )
            fields.append(
                mapped.view(count, width) if width != 1 else mapped
            )
        families.append(tuple(fields))
    load_tinystories_layout_artifact()
    return TinyStoriesCorpusArtifact(
        source_bytes=tuple(source_bytes),
        families=tuple(families),
    )


__all__ = [
    "PackedTinyStoriesRecordBatch",
    "TINYSTORIES_CORPUS_INDEX_FORMAT",
    "TinyStoriesCorpusArtifact",
    "TinyStoriesCorpusSlot",
    "open_tinystories_corpus_artifact",
    "sanitize_tinystories_text",
]
