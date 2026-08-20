"""Measure per-(table-class, scale) coefficient statistics for
EDM-style preconditioning, and demonstrate the cross-class spread
collapse.

Statistics are measured over retained rows of a declared pilot corpus
(spinner video, all synthetic audio families, still boards at several
poses) at the mid-anchor route, because retained rows are what the
embedding slot actually consumes.  Kurtosis is recorded alongside sigma
so the heavy-tailed structure of detail coefficients stays on the
record for later finite-code design; preconditioning matches second
moments only, exactly as EDM's does.

The emitted sigma table is a MEASURED artifact scoped to this synthetic
pilot corpus; production tables must be re-measured on the declared
production corpus by this same script and retire with it.
"""

from argparse import ArgumentParser
import importlib.util
import json
import math
from pathlib import Path
import sys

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
packets_module = _load(
    "span_frame_model_packets",
    "src/data/span_frame_model_packets.py",
)
preconditioning = _load(
    "span_class_preconditioning",
    "src/data/span_class_preconditioning.py",
)
sources = _load(
    "audio_synthetic_sources",
    "src/data/audio_synthetic_sources.py",
)
probe = _load("render_spinner_ztc_probe", "tools/render_spinner_ztc_probe.py")
runner = _load(
    "run_span_frame_packaged_autoembed",
    "tools/run_span_frame_packaged_autoembed.py",
)


def still_span(board: torch.Tensor, epsilon: float):
    approximation, details = span_frame_types.haar2_analyze(board, 6)
    energy = float((approximation * approximation).sum().item())
    for lh, hl, hh in details:
        energy += float(
            (lh * lh).sum().item()
            + (hl * hl).sum().item()
            + (hh * hh).sum().item()
        )
    rms = math.sqrt(energy / board.numel())
    maxima = span_frame_types.descendant_maxima_2d(details)
    masks = span_frame_types.keep_masks_2d(maxima, rms, epsilon)
    support, rows = span_frame_types.sparse_rows_from_details(details, masks)
    header = span_frame_types.make_header(
        span_frame_types.MODALITY_IMAGE,
        0,
        0,
        board.shape[0],
        board.shape[1],
        6,
        0,
        0,
        0,
        span_frame_types.TABLE_SPATIAL_DETAIL,
    )
    return span_frame_types.SpanFrame(
        header=header,
        support=support,
        rows=rows,
        approximation=approximation.reshape(-1, 1),
    )


def build_corpus(epsilon: float):
    documents = []
    frames = [probe.render_board(i, 72, 256)[0] for i in range(72)]
    documents.append(
        composer.compose_document(
            video_producer.produce_video_spans(frames, 24, 0, epsilon, 6)
        )
    )
    generator = torch.Generator().manual_seed(0)
    for family in sources.FAMILY_NAMES:
        for _ in range(2):
            document = sources.synthesize_family(family, 49152, generator)
            spans = audio_producer.produce_audio_spans(
                document.samples,
                48000,
                0,
                epsilon,
                8,
            )
            if spans:
                documents.append(composer.compose_document(spans))
    for pose in range(4):
        board = probe.render_board(pose * 17, 192, 256)[0]
        documents.append(
            composer.compose_document([still_span(board, epsilon)])
        )
    return composer.pack_documents(documents)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    # SEARCHED: mid-anchor route for the operational statistic.
    parser.add_argument("--epsilon", type=float, default=0.03)
    parser.add_argument("--latent-dim", type=int, default=512)
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=ROOT
        / "figures"
        / "training_evidence"
        / "span_class_statistics",
    )
    arguments = parser.parse_args()
    out = arguments.output_directory
    out.mkdir(parents=True, exist_ok=True)

    pack = build_corpus(arguments.epsilon)
    routed = tables.route_tables(pack)
    packets = packets_module.packetize(pack, routed)

    statistics: dict = {}
    sigma_table: dict = {}
    for class_id, class_packets in packets.content.items():
        rows = class_packets.rows
        if rows.shape[0] == 0:
            continue
        per_scale: dict = {}
        sigma_table[class_id] = {}
        for scale in class_packets.scale_ids.unique().tolist():
            selected = rows[class_packets.scale_ids == scale].reshape(-1)
            std = float(selected.std().item())
            centered = selected - selected.mean()
            variance = float((centered * centered).mean().item())
            kurtosis = (
                float((centered**4).mean().item()) / (variance * variance)
                if variance > 0
                else 0.0
            )
            per_scale[str(int(scale))] = {
                "count": int(selected.numel()),
                "std": std,
                "kurtosis": kurtosis,
            }
            sigma_table[class_id][int(scale)] = std if std > 0 else 1.0
        statistics[str(class_id)] = per_scale

    composites = runner.sandwich_composites(arguments.latent_dim, 0)
    raw_mse = {}
    normalized_mse = {}
    for class_id, class_packets in packets.content.items():
        rows = class_packets.rows
        if rows.shape[0] == 0:
            continue
        nonsense = rows @ composites[class_id].T
        raw_mse[str(class_id)] = float(((nonsense - rows) ** 2).mean().item())
        normalized_rows = preconditioning.normalize_rows(
            sigma_table,
            class_id,
            class_packets.scale_ids,
            rows,
        )
        normalized_nonsense = normalized_rows @ composites[class_id].T
        normalized_mse[str(class_id)] = float(
            ((normalized_nonsense - normalized_rows) ** 2).mean().item()
        )
        round_trip = preconditioning.denormalize_rows(
            sigma_table,
            class_id,
            class_packets.scale_ids,
            normalized_rows,
        )
        worst = float((round_trip - rows).abs().max().item())
        statistics[str(class_id)]["precondition_round_trip_max_abs"] = worst

    def spread(values: dict) -> float:
        numbers = list(values.values())
        return max(numbers) / min(numbers) if numbers else 0.0

    report = {
        "epsilon": arguments.epsilon,
        "statistics": statistics,
        "sigma_table": {
            str(class_id): {
                str(scale): value for scale, value in scales.items()
            }
            for class_id, scales in sigma_table.items()
        },
        "sandwich_raw_mse_per_class": raw_mse,
        "sandwich_normalized_mse_per_class": normalized_mse,
        "raw_cross_class_spread": spread(raw_mse),
        "normalized_cross_class_spread": spread(normalized_mse),
    }
    print(json.dumps(report, indent=2))
    (out / "receipt.json").write_text(json.dumps(report, indent=2))
    print(f"receipt: {out}")


if __name__ == "__main__":
    main()
