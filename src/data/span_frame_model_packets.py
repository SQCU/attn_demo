"""Model-facing packetization of span-frame packs.

Flattens a ``SpanPack`` into the counted flat-tensor shape the sparse
autoencoder convention consumes: per-table-class concatenated row
tensors with aligned int64 address operands (document, span-frame,
scale, cell ordinal), per-class frame offset tables, and one stacked
integer metadata stream.  Mirrors the ragged packed-coefficient ABI:
flat capacity-style carriers, document/scale offset tables, no
rectangular document axis, no padding, and no per-row host loops (one
bounded host loop per span-frame assembles views; a single cat
materializes each stream).

Approximation bands are packetized with scale id -1 (FORCED sentinel:
the approximation band is not a detail scale).
"""

import importlib.util as _ilu
import sys as _sys
from pathlib import Path as _Path
from typing import NamedTuple

import torch


def _shared(name):
    if name in _sys.modules:
        return _sys.modules[name]
    spec = _ilu.spec_from_file_location(
        name,
        _Path(__file__).resolve().parent / (name + ".py"),
    )
    module = _ilu.module_from_spec(spec)
    _sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


span_frame_types = _shared("span_frame_types")
span_pack_tables = _shared("span_pack_tables")

# FORCED sentinel: approximation bands are not detail scales.
APPROXIMATION_SCALE_ID = -1


class ClassPackets(NamedTuple):
    """One embedding-table class's flat carrier and address operands."""

    rows: torch.Tensor
    document_ids: torch.Tensor
    frame_ids: torch.Tensor
    scale_ids: torch.Tensor
    ordinals: torch.Tensor
    frame_offsets: torch.Tensor


class SpanFramePackets(NamedTuple):
    """The complete model-facing packetization of one span pack."""

    header_words: torch.Tensor
    frame_document_ids: torch.Tensor
    content: dict


def _frame_document_ids(pack) -> torch.Tensor:
    frame_count = len(pack.span_frames)
    positions = torch.arange(frame_count, dtype=torch.int64)
    return (
        torch.searchsorted(
            pack.document_offsets[1:],
            positions,
            right=True,
        )
    )


def packetize(pack, routed) -> SpanFramePackets:
    """Build flat per-class carriers from a pack and its routed tables.

    ``routed`` is the ``span_pack_tables.route_tables`` result; its
    frame maps supply (span_frame_index, start, count) per class, so row
    payloads are reused by reference and only address operands are
    constructed here.
    """

    document_ids = _frame_document_ids(pack)
    header_words = routed[span_frame_types.TABLE_METADATA]
    content: dict = {}
    for class_id in span_pack_tables.CONTENT_TABLE_CLASSES:
        routed_table = routed[class_id]
        frame_map = routed_table.frame_map
        per_frame_documents = []
        per_frame_frames = []
        per_frame_scales = []
        per_frame_ordinals = []
        offsets = [0]
        for entry_index in range(frame_map.shape[0]):
            frame_index = int(frame_map[entry_index, 0].item())
            count = int(frame_map[entry_index, 2].item())
            frame = pack.span_frames[frame_index]
            if class_id in span_pack_tables.APPROXIMATION_CLASS_WIDTHS:
                cells = frame.approximation.shape[0]
                scales = torch.full(
                    (cells,),
                    APPROXIMATION_SCALE_ID,
                    dtype=torch.int64,
                )
                ordinals = torch.arange(cells, dtype=torch.int64)
            else:
                scales = torch.cat(
                    [
                        torch.full(
                            (support.shape[0],),
                            scale_index,
                            dtype=torch.int64,
                        )
                        for scale_index, support in enumerate(frame.support)
                    ]
                    or [torch.empty(0, dtype=torch.int64)]
                )
                ordinals = (
                    torch.cat(list(frame.support))
                    if frame.support
                    else torch.empty(0, dtype=torch.int64)
                )
                count = scales.shape[0]
            per_frame_documents.append(
                torch.full(
                    (count,),
                    int(document_ids[frame_index].item()),
                    dtype=torch.int64,
                )
            )
            per_frame_frames.append(
                torch.full((count,), frame_index, dtype=torch.int64)
            )
            per_frame_scales.append(scales)
            per_frame_ordinals.append(ordinals)
            offsets.append(offsets[-1] + count)
        empty = torch.empty(0, dtype=torch.int64)
        content[class_id] = ClassPackets(
            rows=routed_table.rows,
            document_ids=(
                torch.cat(per_frame_documents) if per_frame_documents else empty
            ),
            frame_ids=(
                torch.cat(per_frame_frames) if per_frame_frames else empty
            ),
            scale_ids=(
                torch.cat(per_frame_scales) if per_frame_scales else empty
            ),
            ordinals=(
                torch.cat(per_frame_ordinals) if per_frame_ordinals else empty
            ),
            frame_offsets=torch.tensor(offsets, dtype=torch.int64),
        )
    return SpanFramePackets(
        header_words=header_words,
        frame_document_ids=document_ids,
        content=content,
    )


def reassemble_pack(pack, routed, replaced_rows: dict):
    """Rebuild span-frames with per-class replaced row payloads.

    ``replaced_rows`` maps class id to a tensor shaped like the routed
    class rows (detail classes) or the concatenated approximation cells
    (approximation classes).  Frames not present in a class keep their
    original tensors.  Returns a new tuple of span-frames.
    """

    frames = list(pack.span_frames)
    for class_id, rows in replaced_rows.items():
        frame_map = routed[class_id].frame_map
        approximate = class_id in span_pack_tables.APPROXIMATION_CLASS_WIDTHS
        for entry_index in range(frame_map.shape[0]):
            frame_index = int(frame_map[entry_index, 0].item())
            start = int(frame_map[entry_index, 1].item())
            count = int(frame_map[entry_index, 2].item())
            block = rows[start : start + count]
            frame = frames[frame_index]
            if approximate:
                frames[frame_index] = frame._replace(approximation=block)
            else:
                frames[frame_index] = frame._replace(rows=block)
    return tuple(frames)
