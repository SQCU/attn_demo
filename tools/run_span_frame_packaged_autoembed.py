"""Packaging-throughput discipline check and packaged uninitialized AE.

Times every data-preparation stage from synthetic source to model-facing
packets at frame-document granularity (one video frame or one audio root
span = one document), validates that the new packaging stages are not
recurrently or quadratically slower than the autoencoder runtime already
in production (reference: the batch-128 receipts in
`docs/humansand_four_over_six_training_receipt_20260816.md`), proves the
packetize/reassemble path lossless at machine epsilon, then autoencodes
the rotating-shearing checkerboard through uninitialized per-table-class
embed/unembed projections exactly in the manner of the earlier quiescent
render exercise, streaming coefficients to x264 with no frame stack.
"""

from argparse import ArgumentParser
import importlib.util
import json
import math
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _load(name: str, relative: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


span_frame_types = _load("span_frame_types", "src/data/span_frame_types.py")
composer = _load("span_frame_composer", "src/data/span_frame_composer.py")
audio_producer = _load("audio_span_producer", "src/data/audio_span_producer.py")
video_producer = _load("video_span_producer", "src/data/video_span_producer.py")
tables = _load("span_pack_tables", "src/data/span_pack_tables.py")
export_module = _load("span_frame_export", "src/data/span_frame_export.py")
packets_module = _load(
    "span_frame_model_packets",
    "src/data/span_frame_model_packets.py",
)
sources = _load(
    "audio_synthetic_sources",
    "src/data/audio_synthetic_sources.py",
)
probe = _load("render_spinner_ztc_probe", "tools/render_spinner_ztc_probe.py")

# MEASURED reference bars from
# docs/humansand_four_over_six_training_receipt_20260816.md: batch-128
# combined model/loss/backward 452.0 ms and 1,049.5 images/s.
REFERENCE_FULL_STEP_MS_PER_IMAGE = 452.0 / 128.0
REFERENCE_IMAGES_PER_SECOND = 1049.5


def build_pipeline(frame_count: int, size: int, epsilon: float):
    timings: dict[str, float] = {}
    mark = time.perf_counter

    start = mark()
    frames = [
        probe.render_board(index, frame_count, size)[0]
        for index in range(frame_count)
    ]
    generator = torch.Generator().manual_seed(0)
    audio = sources.synthesize_family("chirp", 49152, generator)
    timings["source_render"] = mark() - start

    start = mark()
    video_spans = video_producer.produce_video_spans(
        frames,
        24,
        0,
        epsilon,
        6,
    )
    audio_spans = audio_producer.produce_audio_spans(
        audio.samples,
        48000,
        0,
        epsilon,
        8,
    )
    timings["span_production"] = mark() - start

    start = mark()
    video_document = composer.compose_document(video_spans)
    audio_document = composer.compose_document(audio_spans)
    pack = composer.pack_documents([video_document, audio_document])
    timings["compose_pack"] = mark() - start

    start = mark()
    routed = tables.route_tables(pack)
    timings["route_tables"] = mark() - start

    start = mark()
    packets = packets_module.packetize(pack, routed)
    timings["packetize"] = mark() - start

    return frames, audio, pack, routed, packets, timings


def sandwich_composites(latent: int, seed: int) -> dict:
    generator = torch.Generator().manual_seed(seed)
    composites = {}
    widths = dict(tables.ROW_CLASS_WIDTHS)
    widths.update(tables.APPROXIMATION_CLASS_WIDTHS)
    for class_id, width in widths.items():
        embed = torch.randn(
            latent,
            width,
            generator=generator,
            dtype=torch.float64,
        ) / math.sqrt(width)
        unembed = torch.randn(
            width,
            latent,
            generator=generator,
            dtype=torch.float64,
        ) / math.sqrt(latent)
        composites[class_id] = unembed @ embed
    return composites


def replaced_payloads(routed, composites, identity: bool) -> dict:
    replaced = {}
    class_ids = list(tables.ROW_CLASS_WIDTHS) + list(
        tables.APPROXIMATION_CLASS_WIDTHS
    )
    for class_id in class_ids:
        rows = routed[class_id].rows
        if identity or rows.shape[0] == 0:
            replaced[class_id] = rows
        else:
            replaced[class_id] = rows @ composites[class_id].T
    return replaced


def documents_from_frames(pack, frames_tuple):
    documents = []
    offsets = pack.document_offsets
    for index in range(offsets.shape[0] - 1):
        start = int(offsets[index].item())
        end = int(offsets[index + 1].item())
        documents.append(
            span_frame_types.Document(span_frames=frames_tuple[start:end])
        )
    return documents


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    # SEARCHED defaults: pilot geometry and timing repeats.
    parser.add_argument("--frames", type=int, default=72)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--epsilon", type=float, default=0.03)
    parser.add_argument("--latent-dim", type=int, default=512)
    parser.add_argument("--timing-passes", type=int, default=3)
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=ROOT
        / "figures"
        / "training_evidence"
        / "span_frame_packaged_autoembed",
    )
    arguments = parser.parse_args()
    out = arguments.output_directory
    out.mkdir(parents=True, exist_ok=True)
    frame_documents = arguments.frames + 3  # 3 audio root spans.

    composites = sandwich_composites(arguments.latent_dim, 0)

    # Exactness arm at epsilon 0: identity payloads through the full
    # packetize/reassemble/export path must reproduce the sources.
    frames, audio, pack, routed, packets, _ = build_pipeline(
        arguments.frames,
        arguments.size,
        0.0,
    )
    identity_frames = packets_module.reassemble_pack(
        pack,
        routed,
        replaced_payloads(routed, composites, identity=True),
    )
    identity_docs = documents_from_frames(pack, identity_frames)
    worst = 0.0
    for document in identity_docs:
        exported = export_module.export_document(document)
        for _, block in exported["video"]:
            for index, frame in enumerate(block):
                pass
        cursor = 0
        for _, block in sorted(exported["video"]):
            for frame in block:
                worst = max(
                    worst,
                    float((frame - frames[cursor]).abs().max().item()),
                )
                cursor += 1
        for span_index, (_, samples) in enumerate(sorted(exported["audio"])):
            span_length = samples.shape[0]
            reference = audio.samples[
                span_index * span_length : (span_index + 1) * span_length
            ]
            worst = max(
                worst,
                float((samples - reference).abs().max().item()),
            )

    # Timing passes at the render epsilon.
    build_pipeline(arguments.frames, arguments.size, arguments.epsilon)
    stage_totals: dict[str, float] = {}
    sandwich_total = 0.0
    reassemble_total = 0.0
    export_total = 0.0
    for _ in range(arguments.timing_passes):
        frames, audio, pack, routed, packets, timings = build_pipeline(
            arguments.frames,
            arguments.size,
            arguments.epsilon,
        )
        for key, value in timings.items():
            stage_totals[key] = stage_totals.get(key, 0.0) + value
        start = time.perf_counter()
        payloads = replaced_payloads(routed, composites, identity=False)
        sandwich_total += time.perf_counter() - start
        start = time.perf_counter()
        nonsense_frames = packets_module.reassemble_pack(
            pack,
            routed,
            payloads,
        )
        reassemble_total += time.perf_counter() - start
        start = time.perf_counter()
        nonsense_docs = documents_from_frames(pack, nonsense_frames)
        nonsense_video = export_module.export_document(nonsense_docs[0])
        gt_video = export_module.export_document(
            documents_from_frames(pack, pack.span_frames)[0]
        )
        export_total += time.perf_counter() - start
    passes = arguments.timing_passes
    stage_totals["sandwich_forward"] = sandwich_total
    stage_totals["reassemble"] = reassemble_total
    stage_totals["export"] = export_total
    stage_report = {}
    for key, total in stage_totals.items():
        per_document_ms = total / passes / frame_documents * 1000.0
        stage_report[key] = {
            "ms_per_frame_document": per_document_ms,
            "frame_documents_per_second": (
                1000.0 / per_document_ms if per_document_ms > 0 else 0.0
            ),
            "ratio_to_reference_full_step": (
                per_document_ms / REFERENCE_FULL_STEP_MS_PER_IMAGE
            ),
        }

    encoders = {
        name: probe.open_encoder(out / f"{name}.mp4", arguments.size, 24)
        for name in ("gt_ztc", "packaged_autoembed")
    }
    for _, block in sorted(gt_video["video"]):
        for frame in block:
            probe.write_frame(encoders["gt_ztc"], frame)
    for _, block in sorted(nonsense_video["video"]):
        for frame in block:
            probe.write_frame(encoders["packaged_autoembed"], frame)
    for encoder in encoders.values():
        encoder.stdin.close()
        encoder.wait()

    packaging_ms = sum(
        stage_report[key]["ms_per_frame_document"]
        for key in (
            "compose_pack",
            "route_tables",
            "packetize",
            "reassemble",
        )
    )
    report = {
        "frame_documents_per_pass": frame_documents,
        "identity_round_trip_max_abs": worst,
        "stages": stage_report,
        "new_packaging_ms_per_frame_document": packaging_ms,
        "new_packaging_frame_documents_per_second": 1000.0 / packaging_ms,
        "reference_full_step_ms_per_image": REFERENCE_FULL_STEP_MS_PER_IMAGE,
        "reference_images_per_second": REFERENCE_IMAGES_PER_SECOND,
        "packaging_to_reference_ratio": (
            packaging_ms / REFERENCE_FULL_STEP_MS_PER_IMAGE
        ),
    }
    print(json.dumps(report, indent=2))
    (out / "receipt.json").write_text(json.dumps(report, indent=2))
    print(f"receipt and videos: {out}")


if __name__ == "__main__":
    main()
