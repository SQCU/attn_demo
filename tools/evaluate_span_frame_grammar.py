"""Measurement tool: pilot receipt for the causal span-frame grammar.

This is a measurement tool (argparse; NOT a test).  It exercises the
five span-frame data-preparation modules end to end on the pilot
sources: the still spinner board, the 24 fps spinner clip, and one
second of synthetic chirp audio.  It composes the thumbnail-with-audio
and video documents, packs them, verifies canonical order, routes the
pack to embedding-table classes, audits the rent, exports both
documents through the terminal inverses, and measures max-abs
round-trip error per modality.  It then repeats video production at
the mid-anchor epsilon and reports retained rows per temporal scale,
including a held (identical-frame) control block.

Conventions recorded from the shared contract
(`docs/causal-span-frame-grammar.md` and
`src/data/span_frame_types.py`):

- ``SpanFrame.support`` and ``.rows`` are serialized COARSEST scale
  first.  Analysis helpers return details FINEST first;
  ``sparse_rows_from_details`` already reverses.
- ``header[HEADER_TEMPORAL_SCALE]``: 0 = temporal approximation or not
  applicable; 1 = coarsest temporal detail scale; larger = finer.
  ``header[HEADER_TEMPORAL_ORDINAL]`` indexes cells within a temporal
  scale, ascending time.
- ``header[HEADER_TABLE_CLASS]`` describes the DATA ROWS.  The
  ``.approximation`` band's table class is implied by modality
  (spatial vs audio approximation).
- Canonical document order: sort span-frames by (pts_microseconds,
  modality, temporal_scale, temporal_ordinal), stable.

Source/export side only; nothing here touches the model graph.
"""

from argparse import ArgumentParser
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]


import importlib.util


def _load(name: str, relative: str):
    """Path-load ``relative`` under ``name``, registered in sys.modules.

    Registration before execution lets the sibling modules' own
    ``_shared`` loaders find and reuse the very same module objects, so
    NamedTuple identity (SpanFrame, Document, SpanPack) is shared across
    every module loaded here.
    """

    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# span_frame_types FIRST so every sibling shares its NamedTuple classes.
span_frame_types = _load("span_frame_types", "src/data/span_frame_types.py")
_sources = _load("audio_synthetic_sources", "src/data/audio_synthetic_sources.py")
span_frame_composer = _load("span_frame_composer", "src/data/span_frame_composer.py")
audio_span_producer = _load("audio_span_producer", "src/data/audio_span_producer.py")
video_span_producer = _load("video_span_producer", "src/data/video_span_producer.py")
span_pack_tables = _load("span_pack_tables", "src/data/span_pack_tables.py")
span_frame_export = _load("span_frame_export", "src/data/span_frame_export.py")
_probe = _load("render_spinner_ztc_probe", "tools/render_spinner_ztc_probe.py")

render_board = _probe.render_board


def compose_still_image_frame(
    board: torch.Tensor,
    levels: int,
    epsilon: float,
) -> "span_frame_types.SpanFrame":
    """One MODALITY_IMAGE span-frame from a [H, W] float64 field.

    Analysis via ``haar2_analyze``; retention gates on the
    descendant-closed maxima against rms * epsilon, so epsilon 0.0
    keeps exactly the support of nonzero cells.  Serialization follows
    the contract: support/rows coarsest scale first (the shared helper
    reverses the finest-first analysis order).
    """

    height, width = board.shape
    approximation, details = span_frame_types.haar2_analyze(board, levels)
    # REFERENCE: Parseval document rms over the raster samples.
    rms = float(board.square().mean().sqrt())
    maxima = span_frame_types.descendant_maxima_2d(details)
    masks = span_frame_types.keep_masks_2d(maxima, rms, epsilon)
    support, rows = span_frame_types.sparse_rows_from_details(details, masks)
    header = span_frame_types.make_header(
        modality=span_frame_types.MODALITY_IMAGE,
        pts_microseconds=0,  # FORCED: the thumbnail sits at stream start.
        duration_microseconds=0,  # FORCED: a still has no temporal extent.
        extent_0=height,
        extent_1=width,
        depth=levels,
        rate=0,  # FORCED: rate word not applicable to a still image.
        temporal_scale=0,  # FORCED: not applicable for a still image.
        temporal_ordinal=0,  # FORCED: single still cell.
        table_class=span_frame_types.TABLE_SPATIAL_DETAIL,
    )
    return span_frame_types.SpanFrame(
        header=header,
        support=support,
        rows=rows,
        approximation=approximation.reshape(-1, 1),
    )


def rows_per_temporal_scale(span_frames: list) -> dict:
    """Sum retained data rows per header temporal scale, JSON-keyed."""

    counts: dict[int, int] = {}
    for frame in span_frames:
        scale = int(frame.header[span_frame_types.HEADER_TEMPORAL_SCALE])
        counts[scale] = counts.get(scale, 0) + int(frame.rows.shape[0])
    return {str(scale): counts[scale] for scale in sorted(counts)}


def max_abs(difference: torch.Tensor) -> float:
    return float(difference.abs().max()) if difference.numel() else 0.0


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    # FORCED: pilot geometry fixed by the grammar's spinner instance.
    parser.add_argument("--size", type=int, default=256)
    # FORCED: still-frame phase directive, frame 0 of a 192-frame cycle.
    parser.add_argument("--still-frame-count", type=int, default=192)
    parser.add_argument("--video-frames", type=int, default=72)
    parser.add_argument("--fps", type=int, default=24)
    # SEARCHED: six spatial Haar levels, the spinner-probe depth.
    parser.add_argument("--levels", type=int, default=6)
    # REFERENCE: studio audio rate.
    parser.add_argument("--sample-rate", type=int, default=48000)
    # FORCED: 49152 = 3 * 2^14 samples, three exact 16384-sample root
    # spans at 48 kHz (~1.0 s), no dropped tail.
    parser.add_argument("--audio-samples", type=int, default=49152)
    parser.add_argument("--audio-family", type=str, default="chirp")
    parser.add_argument("--seed", type=int, default=0)
    # SEARCHED: eight audio Haar scales, 64 approximation cells per span.
    parser.add_argument("--audio-scale-count", type=int, default=8)
    # FORCED: lossless anchor; support of nonzero cells.
    parser.add_argument("--epsilon-lossless", type=float, default=0.0)
    # SEARCHED: mid anchor of the nine historical epsilon anchors.
    parser.add_argument("--epsilon-mid", type=float, default=3e-2)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT
        / "figures"
        / "training_evidence"
        / "span_frame_grammar_pilot"
        / "receipt.json",
    )
    arguments = parser.parse_args()

    # --- Sources -----------------------------------------------------
    still_board = render_board(0, arguments.still_frame_count, arguments.size)[0]
    video_boards = [
        render_board(index, arguments.video_frames, arguments.size)[0]
        for index in range(arguments.video_frames)
    ]
    generator = torch.Generator().manual_seed(arguments.seed)
    audio_document = _sources.synthesize_family(
        arguments.audio_family,
        arguments.audio_samples,
        generator,
    )
    audio_signal = audio_document.samples

    # --- Span-frame production at the lossless anchor ----------------
    image_frame = compose_still_image_frame(
        still_board,
        arguments.levels,
        arguments.epsilon_lossless,
    )
    audio_frames = audio_span_producer.produce_audio_spans(
        audio_signal,
        arguments.sample_rate,
        0,  # FORCED: audio stream starts at PTS zero.
        arguments.epsilon_lossless,
        arguments.audio_scale_count,
    )
    video_frames = video_span_producer.produce_video_spans(
        video_boards,
        arguments.fps,
        0,  # FORCED: video stream starts at PTS zero.
        arguments.epsilon_lossless,
        arguments.levels,
    )

    # --- Documents, pack, canonical verification, rent audit ---------
    thumbnail_audio = span_frame_composer.compose_document(
        [image_frame] + list(audio_frames)
    )
    video_document = span_frame_composer.compose_document(list(video_frames))
    pack = span_frame_composer.pack_documents([thumbnail_audio, video_document])
    thumbnail_audio_canonical = span_frame_composer.verify_canonical(thumbnail_audio)
    video_canonical = span_frame_composer.verify_canonical(video_document)
    routed = span_pack_tables.route_tables(pack)
    rent = span_pack_tables.table_accounting(routed)

    # --- Terminal export and per-modality round-trip -----------------
    exported_thumbnail_audio = span_frame_export.export_document(
        thumbnail_audio,
        arguments.audio_scale_count,
    )
    exported_video = span_frame_export.export_document(
        video_document,
        arguments.audio_scale_count,
    )

    image_round_trip = max_abs(
        exported_thumbnail_audio["images"][0][1] - still_board
    )
    exported_audio = torch.cat(
        [
            samples
            for _, samples in sorted(
                exported_thumbnail_audio["audio"],
                key=lambda entry: entry[0],
            )
        ]
    )
    audio_round_trip = max_abs(
        exported_audio - audio_signal[: exported_audio.shape[0]]
    )
    exported_boards: list[torch.Tensor] = []
    for _, block_boards in sorted(
        exported_video["video"],
        key=lambda entry: entry[0],
    ):
        exported_boards.extend(block_boards)
    video_round_trip = max(
        max_abs(reconstructed - original)
        for reconstructed, original in zip(exported_boards, video_boards)
    )

    # --- Mid-anchor video retention and holds control -----------------
    video_frames_mid = video_span_producer.produce_video_spans(
        video_boards,
        arguments.fps,
        0,  # FORCED: video stream starts at PTS zero.
        arguments.epsilon_mid,
        arguments.levels,
    )
    # FORCED: 8 frames = one dyadic temporal block at 24 fps.
    holds_block = 8
    holds_boards = [
        render_board(0, arguments.video_frames, arguments.size)[0]
    ] * holds_block
    holds_frames = video_span_producer.produce_video_spans(
        holds_boards,
        arguments.fps,
        0,  # FORCED: control block starts at PTS zero.
        arguments.epsilon_mid,
        arguments.levels,
    )
    holds_detail_rows = sum(
        int(frame.rows.shape[0])
        for frame in holds_frames
        if int(frame.header[span_frame_types.HEADER_TEMPORAL_SCALE]) > 0
    )

    summary = {
        "still_image": {
            "size": arguments.size,
            "levels": arguments.levels,
            "epsilon": arguments.epsilon_lossless,
            "data_rows": int(image_frame.rows.shape[0]),
            "approximation_cells": int(image_frame.approximation.numel()),
            "round_trip_max_abs": image_round_trip,
        },
        "audio": {
            "family": arguments.audio_family,
            "seed": arguments.seed,
            "sample_rate": arguments.sample_rate,
            "samples": arguments.audio_samples,
            "scale_count": arguments.audio_scale_count,
            "epsilon": arguments.epsilon_lossless,
            "span_count": len(audio_frames),
            "exported_samples": int(exported_audio.shape[0]),
            "round_trip_max_abs": audio_round_trip,
        },
        "video": {
            "fps": arguments.fps,
            "frames": arguments.video_frames,
            "levels": arguments.levels,
            "epsilon": arguments.epsilon_lossless,
            "span_frame_count": len(video_frames),
            "exported_frames": len(exported_boards),
            "round_trip_max_abs": video_round_trip,
        },
        "documents": {
            "thumbnail_audio": {
                "canonical": thumbnail_audio_canonical,
                "accounting": span_frame_composer.accounting(thumbnail_audio)[
                    "totals"
                ],
            },
            "video": {
                "canonical": video_canonical,
                "accounting": span_frame_composer.accounting(video_document)[
                    "totals"
                ],
            },
        },
        "pack": {
            "document_offsets": pack.document_offsets.tolist(),
            "table_accounting": rent,
        },
        "video_mid_anchor": {
            "epsilon": arguments.epsilon_mid,
            "span_frame_count": len(video_frames_mid),
            "retained_rows_per_temporal_scale": rows_per_temporal_scale(
                video_frames_mid
            ),
            "total_rows": sum(
                int(frame.rows.shape[0]) for frame in video_frames_mid
            ),
        },
        "holds_control": {
            "epsilon": arguments.epsilon_mid,
            "block_frames": holds_block,
            "span_frame_count": len(holds_frames),
            "retained_rows_per_temporal_scale": rows_per_temporal_scale(
                holds_frames
            ),
            "temporal_detail_rows": holds_detail_rows,
        },
    }

    print(json.dumps(summary, indent=2))
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(summary, indent=2))
    print(f"receipt: {arguments.output}")


if __name__ == "__main__":
    main()
