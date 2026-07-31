"""Strict evaluation of the Morton coefficient-patch BPE baseline."""

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from codec.coefficient_evaluation import coefficient_reconstruction_report
from codec.morton_bpe import (
    BPEMergeTable,
    block_patches_to_coefficients,
    coefficient_block_patches,
    decode_bpe_documents,
    encode_bpe_documents,
    nearest_centroid_ids,
)
from codec.terminal_codec_evaluation import evaluate_terminal_reconstructions
from src.data import (
    FRAME_HEADER_DIGIT_BITS,
    FRAME_HEADER_TOKEN_COUNT,
    open_source,
    prepare_batch,
    prepare_morton_prefix_autoencoding,
)
from src.data.export import export_array


ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_FORMAT = "morton_coefficient_bpe_v1"
REPORT_FORMAT = "morton_coefficient_bpe_strict_evaluation_v1"
DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


def _resolve(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    *,
    device_name: str,
) -> Path:
    """Decode only fused IDs, shared merge rules, and public framing."""

    path = Path(checkpoint_path).expanduser().resolve()
    envelope = torch.load(path, map_location="cpu", weights_only=False)
    if envelope["format"] != CHECKPOINT_FORMAT:
        raise ValueError(f"unsupported checkpoint {path}")
    configuration = envelope["configuration"]
    evaluation = configuration["evaluation"]
    data = configuration["data"]
    task = configuration["task"]
    codec = configuration["codec"]
    device = torch.device(device_name)
    source = open_source(
        str(data["source"]),
        config=data["config"],
        device=device,
    )
    sample_keys = tuple(int(value) for value in evaluation["sample_keys"])
    _, references = prepare_morton_prefix_autoencoding(
        prepare_batch(source, sample_keys),
        maximum_blocks=int(task["encoder_context_maximum_blocks"]),
        context_fraction=float(task["encoder_context_fraction"]),
    )
    assignment_dtype = DTYPES[str(codec["assignment_matmul_dtype"])]
    assignment_batch_size = int(codec["assignment_batch_size"])
    targets = tuple(
        export_array(
            references.document(view).bricks,
            references.layouts[view],
        )
        for view in range(references.document_count)
    )

    reconstructions_by_rate = {}
    coefficient_by_rate = {}
    statistics_by_granularity = {}
    rate_to_granularity = {}
    with torch.inference_mode():
        for granularity_text, state in sorted(
            envelope["granularities"].items(),
            key=lambda item: int(item[0]),
        ):
            granularity = int(granularity_text)
            centroids = state["centroids"].to(device=device)
            merges: BPEMergeTable = state["merges"]
            patches = coefficient_block_patches(references, granularity)
            ids, heldout_distortion = nearest_centroid_ids(
                patches.values,
                centroids,
                batch_size=assignment_batch_size,
                matmul_dtype=assignment_dtype,
            )
            fused = encode_bpe_documents(
                ids,
                patches.document_offsets,
                merges,
            )
            decoded_ids = decode_bpe_documents(
                fused,
                merges,
                device=device,
            )
            decoded_values = F.embedding(decoded_ids, centroids).to(
                dtype=patches.values.dtype
            )
            reconstruction = block_patches_to_coefficients(
                decoded_values,
                patches,
                granularity,
            )
            payload_bytes = [
                math.ceil(
                    (
                        len(sequence) * merges.bits_per_token
                        + FRAME_HEADER_TOKEN_COUNT * FRAME_HEADER_DIGIT_BITS
                    )
                    / 8
                )
                for sequence in fused
            ]
            base_payload_bytes = [
                math.ceil(
                    (
                        int(
                            patches.document_offsets[document + 1]
                            - patches.document_offsets[document]
                        )
                        * math.ceil(
                            math.log2(merges.base_vocabulary_size)
                        )
                        + FRAME_HEADER_TOKEN_COUNT * FRAME_HEADER_DIGIT_BITS
                    )
                    / 8
                )
                for document in range(references.document_count)
            ]
            mean_bytes = math.ceil(
                sum(payload_bytes) / len(payload_bytes)
            )
            reconstructions_by_rate[mean_bytes] = tuple(
                export_array(
                    reconstruction.document(view).bricks,
                    references.layouts[view],
                )
                for view in range(references.document_count)
            )
            coefficient_by_rate[str(mean_bytes)] = (
                coefficient_reconstruction_report(
                    reconstruction,
                    references,
                    configuration["loss"],
                )
            )
            base_token_count = ids.numel()
            fused_token_count = sum(map(len, fused))
            statistics_by_granularity[str(granularity)] = {
                "blocks_per_base_token": granularity,
                "base_vocabulary_size": merges.base_vocabulary_size,
                "bpe_merge_count": len(merges.left),
                "fused_vocabulary_size": merges.vocabulary_size,
                "bits_per_fused_token": merges.bits_per_token,
                "base_token_count": base_token_count,
                "fused_token_count": fused_token_count,
                "token_reduction_fraction": (
                    1.0 - fused_token_count / base_token_count
                ),
                "mean_payload_bytes": mean_bytes,
                "payload_bytes_by_document": payload_bytes,
                "mean_base_payload_bytes": math.ceil(
                    sum(base_payload_bytes) / len(base_payload_bytes)
                ),
                "base_payload_bytes_by_document": base_payload_bytes,
                "heldout_mean_coordinate_distortion": float(
                    heldout_distortion.item()
                ),
                "bpe_expansion_id_mismatches": int(
                    (decoded_ids != ids).sum().item()
                ),
            }
            rate_to_granularity[str(mean_bytes)] = granularity

    output = _resolve(evaluation["output_directory"]) / path.stem
    output.mkdir(parents=True, exist_ok=True)
    training_state = envelope["training_state"]
    terminal = evaluate_terminal_reconstructions(
        targets=targets,
        reconstructions_by_rate=reconstructions_by_rate,
        sample_keys=sample_keys,
        evaluation_configuration=evaluation,
        output=output,
        checkpoint_name=path.name,
        checkpoint_step=int(training_state["steps"]),
        rate_unit="mean_payload_bytes",
    )
    report = {
        "format": REPORT_FORMAT,
        "checkpoint": str(path),
        "checkpoint_format": envelope["format"],
        "configuration": configuration,
        "codec_name": configuration["name"],
        "steps": int(training_state["steps"]),
        "images_seen": int(training_state["images_seen"]),
        "training_seconds": float(training_state["training_seconds"]),
        "training_state": training_state,
        "sample_keys": list(sample_keys),
        "evaluation_shape": terminal["evaluation_shape"],
        "evaluation_shapes": terminal["native_shapes"],
        "granularities": statistics_by_granularity,
        "granularity_by_payload_bytes": rate_to_granularity,
        "coefficient_reconstruction_by_payload_bytes": coefficient_by_rate,
        "image_statistics_by_payload_bytes": terminal[
            "statistics_by_rate"
        ],
        "color_histogram_conditioning_controls_by_payload_bytes": terminal[
            "histogram_conditioning_controls_by_rate"
        ],
        "image_statistic_nulls": terminal["image_statistic_nulls"],
        "covariance_reference": terminal["covariance_reference"],
        "strict_image_evaluation": terminal["strict_image_evaluation"],
        "decoder_boundary": [
            "fused_scalar_bpe_token_ids",
            "ordered_shared_bpe_merge_vocabulary",
            "tied_centroid_unembedding",
            "public_coefficient_frame_geometry",
        ],
    }
    report_path = output / "eval.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    return report_path


__all__ = ["evaluate_checkpoint"]
