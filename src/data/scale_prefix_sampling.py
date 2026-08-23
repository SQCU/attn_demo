"""Data-owned sampling of physically truncated completed scale prefixes."""

from collections.abc import Mapping, Sequence
import hashlib

import torch

from .spectral_patches import PackedSpectralPatches, SpectralPatchFraming


def sample_completed_scale_counts(
    sample_keys: Sequence[object],
    *,
    scale_count: int,
    configuration: Mapping[str, object],
    maximum_completed_scale_count: int | None = None,
    available_scale_counts: Sequence[int] | None = None,
) -> tuple[int, ...]:
    """Draw one independent completed-scale count from every sample identity."""

    probabilities = tuple(
        float(value) for value in configuration["probabilities"]
    )
    global_admitted_scale_count = (
        scale_count
        if maximum_completed_scale_count is None
        else min(scale_count, maximum_completed_scale_count)
    )
    seed = int(configuration["seed"])
    counts = []
    for document, sample_key in enumerate(sample_keys):
        admitted_scale_count = min(
            global_admitted_scale_count,
            (
                scale_count
                if available_scale_counts is None
                else int(available_scale_counts[document])
            ),
        )
        cumulative = torch.tensor(
            probabilities[:admitted_scale_count],
            dtype=torch.float64,
        ).cumsum(0)
        cumulative = cumulative / cumulative[-1]
        digest = hashlib.blake2b(
            f"{seed}:{sample_key!r}".encode("utf-8"),
            digest_size=8,
        ).digest()
        uniform = int.from_bytes(digest, "little") / float(2**64)
        counts.append(
            int(
                torch.searchsorted(
                    cumulative,
                    torch.tensor(uniform, dtype=cumulative.dtype),
                    right=False,
                )
            )
            + 1
        )
    return tuple(counts)


def truncate_completed_scale_prefixes(
    patches: PackedSpectralPatches,
    completed_scale_counts: Sequence[int],
) -> PackedSpectralPatches:
    """Remove every row after each document's sampled complete scale."""

    framing = patches.framing
    documents = len(completed_scale_counts)
    scale_count = len(patches.scale_values)
    counts_by_document = []
    for document in range(documents):
        counts_by_document.append(
            tuple(
                (
                    int(framing.scale_document_offsets[scale][document + 1])
                    - int(framing.scale_document_offsets[scale][document])
                )
                if scale < completed_scale_counts[document]
                else 0
                for scale in range(scale_count)
            )
        )

    document_offsets_values = [0]
    for counts in counts_by_document:
        document_offsets_values.append(
            document_offsets_values[-1] + sum(counts)
        )

    scale_values = []
    scale_valid_counts = []
    scale_sequence_indices = []
    scale_document_offsets = []
    for scale in range(scale_count):
        value_parts = []
        valid_count_parts = []
        sequence_parts = []
        scale_offsets = [0]
        for document, counts in enumerate(counts_by_document):
            count = counts[scale]
            source_start = int(
                framing.scale_document_offsets[scale][document]
            )
            source_stop = source_start + count
            if count:
                value_parts.append(
                    patches.scale_values[scale][source_start:source_stop]
                )
                valid_count_parts.append(
                    framing.scale_valid_counts[scale][
                        source_start:source_stop
                    ]
                )
                local_start = sum(counts[:scale])
                sequence_parts.append(
                    torch.arange(
                        document_offsets_values[document] + local_start,
                        document_offsets_values[document] + local_start + count,
                        dtype=torch.int64,
                        device=patches.scale_values[scale].device,
                    )
                )
            scale_offsets.append(scale_offsets[-1] + count)
        scale_values.append(
            torch.cat(tuple(value_parts))
            if value_parts
            else patches.scale_values[scale][:0]
        )
        scale_valid_counts.append(
            torch.cat(tuple(valid_count_parts))
            if valid_count_parts
            else framing.scale_valid_counts[scale][:0]
        )
        scale_sequence_indices.append(
            torch.cat(tuple(sequence_parts))
            if sequence_parts
            else torch.empty(
                0,
                dtype=torch.int64,
                device=patches.scale_values[scale].device,
            )
        )
        scale_document_offsets.append(
            torch.tensor(
                scale_offsets,
                dtype=torch.int32,
                device=patches.scale_values[scale].device,
            )
        )

    document_offsets = torch.tensor(
        document_offsets_values,
        dtype=torch.int32,
        device=patches.scale_values[0].device,
    )
    positions = torch.cat(
        tuple(
            torch.arange(
                document_offsets_values[document + 1]
                - document_offsets_values[document],
                dtype=torch.int64,
                device=patches.scale_values[0].device,
            )
            for document in range(documents)
        )
    )
    packed_scale_offsets = tuple(scale_document_offsets)
    source_scale_offsets = torch.tensor(
        [
            0,
            *(
                sum(values.shape[0] for values in scale_values[: scale + 1])
                for scale in range(scale_count)
            ),
        ],
        dtype=torch.int64,
        device=patches.scale_values[0].device,
    )
    return PackedSpectralPatches(
        scale_values=tuple(scale_values),
        framing=SpectralPatchFraming(
            document_offsets=document_offsets,
            positions=positions,
            scale_sequence_indices=tuple(scale_sequence_indices),
            scale_patch_grids=framing.scale_patch_grids,
            layouts=framing.layouts,
            source_parameters=framing.source_parameters,
            tokens_per_scale=framing.tokens_per_scale,
            scale_document_offsets=packed_scale_offsets,
            scale_valid_counts=tuple(scale_valid_counts),
            scale_storage_widths=tuple(
                values.shape[-1] for values in scale_values
            ),
            scale_document_ids=tuple(
                torch.repeat_interleave(
                    torch.arange(
                        documents,
                        dtype=torch.int64,
                        device=offsets.device,
                    ),
                    offsets.diff().to(torch.int64),
                )
                for offsets in packed_scale_offsets
            ),
            scale_ids=tuple(
                torch.full(
                    (values.shape[0],),
                    scale,
                    dtype=torch.int64,
                    device=values.device,
                )
                for scale, values in enumerate(scale_values)
            ),
            coefficient_layout_geometry=framing.coefficient_layout_geometry,
            source_to_sequence=torch.cat(tuple(scale_sequence_indices)),
            scale_offsets=source_scale_offsets,
            logical_row_count=source_scale_offsets[-1],
            physical_row_width=max(
                values.shape[-1] for values in scale_values
            ),
            cells_per_patch=framing.cells_per_patch,
            patchification=framing.patchification,
        ),
    )


__all__ = [
    "sample_completed_scale_counts",
    "truncate_completed_scale_prefixes",
]
