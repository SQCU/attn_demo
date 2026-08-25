"""Module-true spinner: the full sparse model at random init on real documents.

Documents come from the spinner_boards sparse source (the shared
ground-truth ZTC chain); the model forward is the evaluator's own
``_execute_public_codec``; rendering decodes rows through
``sparse_haar_prefix_device_view_from_rows`` into the sanctioned video
export boundary. Module hooks record the executed inventory.
"""

from argparse import ArgumentParser
from pathlib import Path
import json
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import src.data.ffmpeg_guard  # noqa: F401  (runtime export guard)
from src.data.video_export import open_video_sink
from src.data import (
    allocate_sparse_coefficient_token_workspace,
)
from src.data.sparse_haar_device_view import (
    sparse_haar_prefix_device_view,
    sparse_haar_prefix_device_view_from_rows,
)
from src.data.sparse_multilod_autoencoding import (
    acquire_sparse_coefficient_program,
    open_sparse_multilod_autoencoding_data_module,
    prepare_sparse_multilod_ground_truth_batch,
    release_sparse_coefficient_program,
    retire_sparse_coefficient_program,
    sparse_metadata_token_capacity_per_document,
    stage_sparse_coefficient_program,
)
from src.dnn.modules.counted_coefficient_operands_triton import (
    allocate_counted_coefficient_projection_workspace,
)
from src.dnn.modules.counted_coefficient_outputs_triton import (
    allocate_counted_coefficient_output_workspace,
)
from codec.sit_configuration_io import load_configuration
from codec.sit_continuous_experiment import (
    build_codec,
    complete_checkpoint_model_configuration,
)
from codec.sit_sparse_multilod_checkpoint_evaluation import (
    _execute_public_codec,
)

_WATCH_PREFIXES = (
    "encoder.metadata_rvq",
    "route_token_embedding",
    "a_epsilon_ztc_estimator",
    "b_epsilon_ztc_estimator",
    "encoder.backbone",
    "decoder",
)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--configuration",
        type=Path,
        default=ROOT / "configs" / "sit_sparse_multilod_rvq_overfit_2min.json",
    )
    parser.add_argument("--board", choices=("gray", "iso"), default="gray")
    parser.add_argument(
        "--route-mode",
        choices=("ground_truth", "public", "autoembed"),
        default="ground_truth",
    )
    parser.add_argument("--frames", type=int, default=192)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=ROOT / "figures" / "modeltrue_spinner",
    )
    arguments = parser.parse_args()
    out = arguments.output_directory
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.set_device(device)
    torch.manual_seed(arguments.seed)

    configuration = dict(load_configuration(arguments.configuration))
    model_values = complete_checkpoint_model_configuration(configuration)
    data_configuration = {
        "configuration": str(
            ROOT / "configs" / "data" / f"spinner_boards_{arguments.board}.json"
        )
    }
    data_module = open_sparse_multilod_autoencoding_data_module(
        model_configuration=model_values,
        data_configuration=data_configuration,
        device=device,
        policy_document_capacity=arguments.batch,
    )
    scale_count = 7  # 256px, 6 levels: approximation + 6 detail scales
    dtype = {"bfloat16": torch.bfloat16, "float32": torch.float32}[
        str(model_values["dtype"])
    ]
    model = build_codec(model_values, device=device, dtype=dtype)
    model = model.to(device)
    model.eval()

    fired: set[str] = set()
    inventory: set[str] = set()

    def hook(name, module):
        def record(*_args, **_keywords):
            fired.add(name)
            inventory.add(
                f"{name} :: {type(module).__module__}."
                f"{type(module).__name__}"
            )
        return record

    for name, module in model.named_modules():
        if any(name.startswith(prefix) for prefix in _WATCH_PREFIXES):
            module.register_forward_hook(hook(name, module))

    tag = f"{arguments.board}_{arguments.route_mode}"
    sink_decode = open_video_sink(
        out / f"modeltrue_{arguments.route_mode}_{arguments.board}.mp4",
        256,
        24,
    )
    if arguments.route_mode == "autoembed":
        print(
            "autoembed mode: projection pair only; header/estimator "
            "machinery absent BY TYPE",
            flush=True,
        )
    sink_input = open_video_sink(
        out / f"modeltrue_input_{arguments.board}.mp4", 256, 24
    )
    channel_report = []
    rate_tensor = torch.tensor(
        (scale_count,), dtype=torch.int64, device=device
    )
    with torch.no_grad():
        for begin in range(0, arguments.frames, arguments.batch):
            keys = list(range(begin, min(begin + arguments.batch, arguments.frames)))
            data_module, staged = acquire_sparse_coefficient_program(
                data_module, len(keys)
            )
            staged.sample_ids.copy_(torch.tensor(keys, dtype=torch.int64))
            data_module, staged = stage_sparse_coefficient_program(
                data_module, staged, scale_count
            )
            data_module, references = retire_sparse_coefficient_program(
                data_module, staged
            )
            document_count = references.document_scale_counts.shape[0]
            row_count = references.values.shape[0]
            metadata_width = int(model_values["metadata_rvq"]["descriptor_width"])
            token_workspace = allocate_sparse_coefficient_token_workspace(
                references.values,
                row_capacity=row_count,
                document_capacity=document_count,
                scale_capacity=scale_count,
                metadata_descriptor_width=metadata_width,
            )
            prepared = prepare_sparse_multilod_ground_truth_batch(
                data_module, references, token_workspace
            )
            input_view = sparse_haar_prefix_device_view(
                references,
                rate_tensor,
                maximum_edge=256,
            )
            input_frames = input_view.values[0].clamp(0.0, 1.0)
            # E3: document-level channel distinctness, pre-model.
            distinct = (
                (input_frames[:, 0] - input_frames[:, 1]).abs().mean()
                + (input_frames[:, 1] - input_frames[:, 2]).abs().mean()
            ).item()
            channel_report.append(distinct)

            if arguments.route_mode == "autoembed":
                # Projection pair only: counted channel lanes contract each
                # compact cell-major C-lane row before decoder expansion.
                # Backbones, latent bottlenecks, and estimators remain absent.
                source_to_sequence = torch.arange(
                    row_count, dtype=torch.int64, device=device
                )
                lane_capacity = model.channel_lane_capacity_for_reference(
                    references.values,
                    row_count,
                )
                embedding_workspace = (
                    allocate_counted_coefficient_projection_workspace(
                        references.values,
                        row_capacity=row_count,
                        channel_lane_capacity=lane_capacity,
                        coarse_width=model.config.patch_dimensions[0],
                        detail_width=model.config.patch_dimensions[1],
                        projected_width=model.config.hidden_dim,
                        dtype=model.encoder.coefficient_projection_dtype,
                    )
                )
                states = model.encoder.project_counted_sparse_rows(
                    embedding_workspace,
                    values=references.values,
                    valid_counts=references.valid_counts,
                    document_ids=references.document_ids,
                    scale_ids=references.scale_ids,
                    coefficient_layout_geometry=(
                        references.coefficient_layout_geometry
                    ),
                    document_scale_input_scales=None,
                    source_to_sequence=source_to_sequence,
                    scale_offsets=references.scale_offsets,
                    logical_row_count=references.logical_row_count,
                )
                output_workspace = allocate_counted_coefficient_output_workspace(
                    states,
                    row_capacity=row_count,
                    channel_lane_capacity=lane_capacity,
                    hidden_dim=model.config.hidden_dim,
                    coarse_width=model.config.patch_dimensions[0],
                    detail_width=model.config.patch_dimensions[1],
                    output_width=references.values.shape[1],
                    dtype=model.decoder.coefficient_projection_dtype,
                )
                decoded_values = model.decoder.project_counted_sparse_rows(
                    output_workspace,
                    states,
                    source_to_sequence=source_to_sequence,
                    scale_offsets=references.scale_offsets,
                    logical_row_count=references.logical_row_count,
                    document_ids=references.document_ids,
                    coefficient_layout_geometry=(
                        references.coefficient_layout_geometry
                    ),
                )
                decode_view = sparse_haar_prefix_device_view_from_rows(
                    values=decoded_values,
                    valid_counts=references.valid_counts,
                    ordinals=references.ordinals,
                    logical_row_count=references.logical_row_count,
                    scale_document_offsets=(
                        references.scale_document_offsets
                    ),
                    document_scale_counts=references.document_scale_counts,
                    coefficient_layout_geometry=(
                        references.coefficient_layout_geometry
                    ),
                    requested_scale_counts=rate_tensor,
                    channel_capacity=references.channel_capacity,
                    cells_per_brick=references.cells_per_brick,
                    maximum_edge=256,
                )
                decoding = references
            else:
                forward, decoding = _execute_public_codec(
                    model,
                    prepared,
                    row_capacity=row_count,
                    document_count=document_count,
                    scale_count=scale_count,
                    metadata_token_capacity_per_document=(
                        sparse_metadata_token_capacity_per_document(
                            data_module,
                            model.encoder.maximum_single_row_metadata_token_count
                        )
                    ),
                    route_mode=arguments.route_mode,
                    sampling_temperature=0.125,
                    rng_counter=begin,
                    rng_seed=arguments.seed,
                )
                decode_view = sparse_haar_prefix_device_view_from_rows(
                    values=decoding.values,
                    valid_counts=decoding.valid_counts,
                    ordinals=decoding.ordinals,
                    logical_row_count=decoding.logical_row_count,
                    scale_document_offsets=decoding.scale_document_offsets,
                    document_scale_counts=references.document_scale_counts,
                    coefficient_layout_geometry=(
                        references.coefficient_layout_geometry
                    ),
                    requested_scale_counts=rate_tensor,
                    channel_capacity=references.channel_capacity,
                    cells_per_brick=references.cells_per_brick,
                    maximum_edge=256,
                )
            decode_frames = decode_view.values[0].clamp(0.0, 1.0)
            for document in range(document_count):
                sink_input.write_frame(
                    input_frames[document].permute(1, 2, 0).float().cpu()
                )
                sink_decode.write_frame(
                    decode_frames[document].permute(1, 2, 0).float().cpu()
                )
            data_module = release_sparse_coefficient_program(
                data_module, staged, torch.cuda.current_stream(device)
            )
            print(
                f"batch {begin}: rows={int(references.logical_row_count)} "
                f"decoded_rows={int(decoding.logical_row_count)} "
                f"channel_distinctness={distinct:.6f}",
                flush=True,
            )
    sink_decode.close()
    sink_input.close()
    (out / f"inventory_{tag}.json").write_text(
        json.dumps(
            {
                "fired_modules": sorted(inventory),
                "fired_count": len(fired),
                "channel_distinctness_mean": (
                    sum(channel_report) / len(channel_report)
                ),
                "route_mode": arguments.route_mode,
                "board": arguments.board,
            },
            indent=1,
        )
    )
    print(f"inventory: {len(fired)} watched modules fired", flush=True)


if __name__ == "__main__":
    main()
