"""Persistent pinned runtime for exact sparse TinyStories page programs."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import torch

from .tinystories_corpus_index import (
    TinyStoriesCorpusSlot,
    open_tinystories_corpus_artifact,
)
from .tinystories_glyph_coverage import PackedGlyphCoverageSlabs, open_glyph_coverage_artifact


@dataclass(frozen=True, slots=True)
class PackedTinyStoriesSparsePages:
    """Borrowed sanitized corpus records for the device text renderer."""

    record_values: torch.Tensor
    record_offsets: torch.Tensor
    family_ids: torch.Tensor
    source_parameter_bytes: torch.Tensor
    source_parameter_offsets: torch.Tensor
    required_record_byte_capacity: torch.Tensor
    record_capacity_overflow: torch.Tensor

@dataclass(slots=True)
class _SparsePageSlot:
    corpus: TinyStoriesCorpusSlot
    source_parameter_offsets: torch.Tensor
    document_capacity: int = 0
    publication: PackedTinyStoriesSparsePages | None = None
    publication_count: int = 0

    def reserve_documents(self, count: int) -> None:
        if count <= self.document_capacity:
            return
        capacity = max(count, self.document_capacity * 2)
        self.document_capacity = capacity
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
    foreground_rgb: torch.Tensor
    chromatic_delay_pixels: torch.Tensor
    chromatic_contrast: float
    sampling_seed: int
    line_spacing_ratio: float
    margin_fraction: float
    minimum_margin: int
    layout_arm_thresholds: tuple[float, float] = (1.0, 1.0)
    ink_fraction_range: tuple[float, float] = (0.05, 0.35)
    chromatic_probability: float = 1.0
    background_style_weighted: bool = False
    background_style_thresholds: torch.Tensor | None = None

    def prepare(
        self,
        slot_index: int,
        sample_ids: torch.Tensor,
        kind_ids: torch.Tensor,
        image_sizes: torch.Tensor,
        *,
        text_kind: int,
    ) -> PackedTinyStoriesSparsePages:
        """Gather sanitized text records into one persistent pinned slot."""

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
                record_values=records.values,
                record_offsets=records.offsets,
                family_ids=records.family_ids,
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
            )
            slot.publication = publication
            slot.publication_count = count
        return publication

    def grow_slot(
        self,
        slot_index: int,
        *,
        required_record_bytes: int,
    ) -> None:
        """Apply one retired high-water increase before exact replay."""

        slot = self.slots[slot_index]
        if required_record_bytes > 0:
            slot.corpus.grow_byte_arena(required_record_bytes)
            slot.publication = None


def open_tinystories_sparse_page_source(
    config: object,
) -> TinyStoriesSparsePageSource:
    """Open explicit corpus and glyph artifacts without runtime font probing."""

    values = config if isinstance(config, Mapping) else vars(config)

    layout_arm_names = ("canon_column", "negative_space", "full_text")
    if "layout_arm_masses" in values:
        configured_arms = values["layout_arm_masses"]
        arm_mapping = (
            configured_arms
            if isinstance(configured_arms, Mapping)
            else vars(configured_arms)
        )
        for name in arm_mapping:
            if str(name) not in layout_arm_names:
                raise KeyError(
                    f"layout_arm_masses names unknown layout arm {name!r}; "
                    f"known arms are {layout_arm_names}"
                )
        arm_masses = tuple(
            float(arm_mapping.get(name, 0.0)) for name in layout_arm_names
        )
        if min(arm_masses) < 0.0:
            raise ValueError("layout_arm_masses must be non-negative")
        arm_total = sum(arm_masses)
        if arm_total <= 0.0:
            raise ValueError("layout_arm_masses must carry positive total mass")
        layout_arm_thresholds = (
            arm_masses[0] / arm_total,
            (arm_masses[0] + arm_masses[1]) / arm_total,
        )
    else:
        layout_arm_thresholds = (1.0, 1.0)

    if "ink_fraction_range" in values:
        ink_bounds = tuple(float(bound) for bound in values["ink_fraction_range"])
        if len(ink_bounds) != 2:
            raise ValueError("ink_fraction_range must hold exactly [low, high]")
        if not 0.0 < ink_bounds[0] <= ink_bounds[1] <= 1.0:
            raise ValueError(
                "ink_fraction_range must satisfy 0 < low <= high <= 1"
            )
        ink_fraction_range = ink_bounds
    else:
        ink_fraction_range = (0.05, 0.35)

    if "chromatic_probability" in values:
        if "chromatic_delay_pixels" not in values:
            raise KeyError(
                "chromatic_probability references chromatic split machinery "
                "but chromatic_delay_pixels is absent"
            )
        chromatic_probability = float(values["chromatic_probability"])
        if not 0.0 <= chromatic_probability <= 1.0:
            raise ValueError("chromatic_probability must lie in [0, 1]")
    else:
        chromatic_probability = 1.0

    style_count = len(values["background_styles"])
    if "background_style_masses" in values:
        style_masses = tuple(
            float(mass) for mass in values["background_style_masses"]
        )
        if len(style_masses) != style_count:
            raise ValueError(
                "background_style_masses must parallel background_styles"
            )
        if min(style_masses) < 0.0:
            raise ValueError("background_style_masses must be non-negative")
        style_total = sum(style_masses)
        if style_total <= 0.0:
            raise ValueError(
                "background_style_masses must carry positive total mass"
            )
        background_style_weighted = True
        cumulative_masses = []
        running_mass = 0.0
        for mass in style_masses:
            running_mass += mass
            cumulative_masses.append(running_mass / style_total)
    else:
        background_style_weighted = False
        cumulative_masses = [
            (index + 1) / style_count for index in range(style_count)
        ]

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
            source_parameter_offsets=torch.empty(
                0, dtype=torch.int64, pin_memory=True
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
        foreground_rgb=torch.tensor(
            values["foreground_rgb"], dtype=torch.uint8, pin_memory=True
        ),
        chromatic_delay_pixels=torch.tensor(
            tuple(values["chromatic_delay_pixels"])
            if "chromatic_delay_pixels" in values
            else (),
            dtype=torch.float32,
            pin_memory=True,
        ),
        chromatic_contrast=float(values["chromatic_contrast"])
        if "chromatic_contrast" in values
        else 1.0,
        sampling_seed=int(values["sampling_seed"]),
        line_spacing_ratio=float(values["line_spacing_ratio"]),
        margin_fraction=float(values["margin_fraction"]),
        minimum_margin=int(values["minimum_margin_px"]),
        layout_arm_thresholds=layout_arm_thresholds,
        ink_fraction_range=ink_fraction_range,
        chromatic_probability=chromatic_probability,
        background_style_weighted=background_style_weighted,
        background_style_thresholds=torch.tensor(
            cumulative_masses, dtype=torch.float32, pin_memory=True
        ),
    )


__all__ = [
    "PackedTinyStoriesSparsePages",
    "TinyStoriesSparsePageSource",
    "open_tinystories_sparse_page_source",
]
