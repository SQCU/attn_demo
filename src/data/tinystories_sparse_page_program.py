"""Persistent pinned runtime for exact sparse TinyStories page programs."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import torch

from .tinystories_corpus_index import (
    TinyStoriesCorpusSlot,
    open_tinystories_corpus_artifact,
)
from .tinystories_glyph_coverage import (
    PackedGlyphCoverageSlabs,
    open_glyph_coverage_artifact,
)
from .tinystories_layout_aot import layout_sparse_tinystories_pages


@dataclass(frozen=True, slots=True)
class PackedTinyStoriesSparsePages:
    """Borrowed arenas; required capacity and offsets define the live prefix."""

    integer_values: torch.Tensor
    integer_offsets: torch.Tensor
    artifact_ids: torch.Tensor
    source_parameter_bytes: torch.Tensor
    source_parameter_offsets: torch.Tensor
    required_record_byte_capacity: torch.Tensor
    record_capacity_overflow: torch.Tensor
    required_integer_capacity: torch.Tensor
    integer_capacity_overflow: torch.Tensor

@dataclass(slots=True)
class _SparsePageSlot:
    corpus: TinyStoriesCorpusSlot
    integer_values: torch.Tensor
    integer_offsets: torch.Tensor
    artifact_ids: torch.Tensor
    source_parameter_offsets: torch.Tensor
    required_integer_capacity: torch.Tensor
    capacity_overflow: torch.Tensor
    document_capacity: int = 0
    publication: PackedTinyStoriesSparsePages | None = None
    publication_count: int = 0

    def reserve_documents(self, count: int) -> None:
        if count <= self.document_capacity:
            return
        capacity = max(count, self.document_capacity * 2)
        self.document_capacity = capacity
        self.integer_offsets = torch.empty(
            capacity + 1, dtype=torch.int64, pin_memory=True
        )
        self.artifact_ids = torch.empty(
            capacity, dtype=torch.int64, pin_memory=True
        )
        self.source_parameter_offsets = torch.arange(
            capacity + 1, dtype=torch.int64, pin_memory=True
        ).mul_(32)
        self.publication = None


@dataclass(slots=True)
class TinyStoriesSparsePageSource:
    """Two independent staging slots over shared mmap-backed artifacts."""

    slots: tuple[_SparsePageSlot, _SparsePageSlot]
    glyphs: PackedGlyphCoverageSlabs
    text_block_counts: torch.Tensor
    background_styles: torch.Tensor
    solid_background_rgb: torch.Tensor
    checkerboard_rgb: torch.Tensor
    checkerboard_cycles: torch.Tensor
    foreground_rgb: torch.Tensor
    chromatic_delay_pixels: torch.Tensor
    chromatic_contrast: float
    sampling_seed: int
    line_spacing_ratio: float
    margin_fraction: float
    minimum_margin: int

    def prepare(
        self,
        slot_index: int,
        sample_ids: torch.Tensor,
        kind_ids: torch.Tensor,
        image_sizes: torch.Tensor,
        float_parameters: torch.Tensor,
        *,
        text_kind: int,
    ) -> PackedTinyStoriesSparsePages:
        """Run gather, exact shaping, and sparse coverage in one pinned slot."""

        slot = self.slots[slot_index]
        count = sample_ids.shape[0]
        slot.reserve_documents(count)
        records = slot.corpus.read(
            sample_ids,
            kind_ids,
            text_kind=text_kind,
            sampling_seed=self.sampling_seed,
        )
        publication = slot.publication
        if publication is None or slot.publication_count != count:
            publication = PackedTinyStoriesSparsePages(
                integer_values=slot.integer_values,
                integer_offsets=slot.integer_offsets[: count + 1],
                artifact_ids=slot.artifact_ids[:count],
                source_parameter_bytes=(
                    records.content_identities.view(-1)
                ),
                source_parameter_offsets=(
                    slot.source_parameter_offsets[: count + 1]
                ),
                required_record_byte_capacity=(
                    records.required_byte_capacity
                ),
                record_capacity_overflow=records.capacity_overflow,
                required_integer_capacity=slot.required_integer_capacity,
                integer_capacity_overflow=slot.capacity_overflow,
            )
            slot.publication = publication
            slot.publication_count = count
        layout_sparse_tinystories_pages(
            records.values,
            records.offsets,
            records.family_ids,
            sample_ids,
            kind_ids,
            text_kind,
            image_sizes,
            self.glyphs.font_sizes,
            self.glyphs.glyph_advances_q6,
            self.glyphs.pair_advances_q6,
            self.glyphs.glyph_layout_boxes,
            self.glyphs.glyph_phase_boxes,
            self.glyphs.glyph_phase_coverage_offsets,
            self.glyphs.coverage_y,
            self.glyphs.coverage_x,
            self.glyphs.coverage_alpha,
            self.text_block_counts,
            self.background_styles,
            self.solid_background_rgb,
            self.checkerboard_rgb,
            self.checkerboard_cycles,
            self.foreground_rgb,
            self.chromatic_delay_pixels,
            self.chromatic_contrast,
            self.sampling_seed,
            self.line_spacing_ratio,
            self.margin_fraction,
            self.minimum_margin,
            records.capacity_overflow,
            float_parameters,
            publication.integer_values,
            publication.integer_offsets,
            publication.artifact_ids,
            publication.required_integer_capacity,
            publication.integer_capacity_overflow,
        )
        return publication

    def grow_slot(
        self,
        slot_index: int,
        *,
        required_record_bytes: int,
        required_integer_values: int,
    ) -> None:
        """Apply one retired high-water increase before exact replay."""

        slot = self.slots[slot_index]
        if required_record_bytes > 0:
            slot.corpus.grow_byte_arena(required_record_bytes)
            slot.publication = None
        if required_integer_values > 0:
            capacity = max(
                required_integer_values, slot.integer_values.shape[0] * 2
            )
            slot.integer_values = torch.empty(
                capacity, dtype=torch.int64, pin_memory=True
            )
            slot.publication = None


def open_tinystories_sparse_page_source(
    config: object,
) -> TinyStoriesSparsePageSource:
    """Open explicit corpus and glyph artifacts without runtime font probing."""

    values = config if isinstance(config, Mapping) else vars(config)

    corpus_artifact = open_tinystories_corpus_artifact(
        Path(str(values["corpus_index_path"])),
        mirror_path=Path(str(values["corpus_path"])),
        rewrite_path=Path(str(values["rewrite_path"])),
    )

    def slot() -> _SparsePageSlot:
        return _SparsePageSlot(
            corpus=TinyStoriesCorpusSlot(
                corpus_artifact,
                initial_byte_capacity=int(
                    values["initial_record_byte_capacity"]
                ),
            ),
            integer_values=torch.empty(
                int(values["initial_page_integer_capacity"]),
                dtype=torch.int64,
                pin_memory=True,
            ),
            integer_offsets=torch.empty(
                0, dtype=torch.int64, pin_memory=True
            ),
            artifact_ids=torch.empty(
                0, dtype=torch.int64, pin_memory=True
            ),
            source_parameter_offsets=torch.empty(
                0, dtype=torch.int64, pin_memory=True
            ),
            required_integer_capacity=torch.empty(
                1, dtype=torch.int64, pin_memory=True
            ),
            capacity_overflow=torch.empty(
                1, dtype=torch.bool, pin_memory=True
            ),
        )

    return TinyStoriesSparsePageSource(
        slots=(slot(), slot()),
        glyphs=open_glyph_coverage_artifact(
            Path(str(values["glyph_coverage_manifest"]))
        ),
        text_block_counts=torch.tensor(
            values["text_block_counts"], dtype=torch.int64, pin_memory=True
        ),
        background_styles=torch.tensor(
            tuple(
                {"solid": 0, "checkerboard": 1, "dragon_sdf": 2}[str(style)]
                for style in values["background_styles"]
            ),
            dtype=torch.int64,
            pin_memory=True,
        ),
        solid_background_rgb=torch.tensor(
            values["solid_background_rgb"], dtype=torch.uint8, pin_memory=True
        ),
        checkerboard_rgb=torch.tensor(
            values["checkerboard_rgb"], dtype=torch.uint8, pin_memory=True
        ),
        checkerboard_cycles=torch.tensor(
            values["checkerboard_cycles"], dtype=torch.float32, pin_memory=True
        ),
        foreground_rgb=torch.tensor(
            values["foreground_rgb"], dtype=torch.uint8, pin_memory=True
        ),
        chromatic_delay_pixels=torch.tensor(
            values["chromatic_delay_pixels"],
            dtype=torch.float32,
            pin_memory=True,
        ),
        chromatic_contrast=float(values["chromatic_contrast"]),
        sampling_seed=int(values["sampling_seed"]),
        line_spacing_ratio=float(values["line_spacing_ratio"]),
        margin_fraction=float(values["margin_fraction"]),
        minimum_margin=int(values["minimum_margin_px"]),
    )


__all__ = [
    "PackedTinyStoriesSparsePages",
    "TinyStoriesSparsePageSource",
    "open_tinystories_sparse_page_source",
]
