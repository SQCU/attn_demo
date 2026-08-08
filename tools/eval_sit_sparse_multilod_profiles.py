"""Fixed-key, source-stratified evaluation for sparse multi-LOD SIT."""

from argparse import ArgumentParser
import json
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.sit_continuous_experiment import (  # noqa: E402
    DTYPES,
    build_codec,
    load_configuration,
)
from src.data import (  # noqa: E402
    SparseFrontierSamplingConfig,
    open_sparse_multilod_autoencoding_data_module,
)
from src.losses import (  # noqa: E402
    sparse_frontier_losses,
    sparse_multilod_losses,
    sparse_reconstruction_tree_statistics,
)
from src.data.sparse_haar_tiles import (  # noqa: E402
    write_sparse_haar_comparison_page,
    write_sparse_haar_tile_pyramid,
)


def _document_sparse_scales(
    values,
    ordinals,
    offsets,
    document: int,
    scale_count: int,
):
    """Slice one document without forming a dense document/scale operand."""

    result_values = []
    result_ordinals = []
    for scale in range(scale_count):
        begin = int(offsets[scale][document])
        end = int(offsets[scale][document + 1])
        result_values.append(values[scale][begin:end])
        result_ordinals.append(ordinals[scale][begin:end])
    return tuple(result_values), tuple(result_ordinals)


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("configuration", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()

    configuration = load_configuration(arguments.configuration)
    device = torch.device(arguments.device)
    model_values = configuration["model"]
    model = build_codec(
        model_values,
        (48, 144),
        device=device,
        dtype=DTYPES[str(model_values["dtype"])],
    ).to(device)
    checkpoint = torch.load(
        arguments.checkpoint,
        map_location="cpu",
        weights_only=False,
        mmap=True,
    )
    model.load_state_dict(checkpoint["model_state"], strict=True)
    evaluation = configuration["evaluation"]
    output = arguments.output or (
        ROOT / str(evaluation["output_directory"]) / "eval.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    maximum_scale_count = int(evaluation["maximum_scale_count"])
    profiles = evaluation["profiles"]
    maximum_rows = int(
        configuration["training"]["target_encoder_frontier_rows"]
    )
    model.prepare_compiled_execution_(
        maximum_documents=max(
            len(profile["sample_keys"]) for profile in profiles.values()
        ),
        maximum_content_rows=maximum_rows,
    ).eval()

    results = {}
    for name, profile in profiles.items():
        data_module = open_sparse_multilod_autoencoding_data_module(
            model_configuration=model_values,
            data_configuration={
                "configuration": profile["data_configuration"]
            },
            device=torch.device("cpu"),
        )
        category_count = int(
            configuration["training"]["frontier_sampling"][
                "category_count"
            ]
        )
        sampled = data_module.prepare_sampled_frontiers(
            tuple(profile["sample_keys"]),
            model.predict_frontier_successors,
            SparseFrontierSamplingConfig(
                maximum_scale_count=maximum_scale_count,
                sampling_temperature=0.0,
                category_count=category_count,
            ),
            estimator_perplexity=(category_count,) * maximum_scale_count,
            device=device,
        )
        with torch.no_grad():
            encoded = model.encode_with_auxiliary(
                sampled.prepared,
                model.prepare_encoder_execution_layout(sampled.prepared),
                route_estimator_probability=None,
                route_sampling_temperature=0.0,
            )
            decoded = model.decode(encoded.encoding)
            losses = sparse_multilod_losses(
                encoded,
                decoded,
                sampled.prepared,
                configuration=configuration["loss"],
                route_weight=float(
                    configuration["training"]["route_loss_weight"]
                ),
                metadata_rvq_weight=(
                    model.config.metadata_rvq_fit_loss_weight
                ),
            )
            frontier = sparse_frontier_losses(sampled.frontier_traces)
            tree = sparse_reconstruction_tree_statistics(
                decoded,
                sampled.prepared,
                encoded.on_policy_targets,
            )
        figures = []
        visual_document_count = min(
            int(evaluation.get("visual_documents_per_profile", 2)),
            sampled.prepared.coefficients.document_count,
        )
        tile_size = int(evaluation.get("visual_tile_size", 128))
        maximum_tiles = int(evaluation.get("visual_maximum_tiles", 256))
        for document in range(visual_document_count):
            scale_count = sampled.prepared.coefficients.document_scale_counts[
                document
            ]
            input_values, input_ordinals = _document_sparse_scales(
                tuple(scale.values for scale in sampled.prepared.coefficients.scales),
                tuple(scale.ordinals for scale in sampled.prepared.coefficients.scales),
                tuple(scale.document_offsets for scale in sampled.prepared.coefficients.scales),
                document,
                scale_count,
            )
            reconstruction_values, reconstruction_ordinals = (
                _document_sparse_scales(
                    decoded.scale_values,
                    decoded.scale_ordinals,
                    decoded.scale_document_offsets,
                    document,
                    scale_count,
                )
            )
            figure_root = (
                output.parent
                / name
                / f"sample_{profile['sample_keys'][document]}"
            )
            input_pyramid = write_sparse_haar_tile_pyramid(
                figure_root / "input",
                name="input",
                layout=sampled.prepared.coefficients.layouts[document],
                scale_values=input_values,
                scale_ordinals=input_ordinals,
                available_scale_count=scale_count,
                tile_size=tile_size,
                maximum_tiles=maximum_tiles,
            )
            reconstruction_pyramid = write_sparse_haar_tile_pyramid(
                figure_root / "reconstruction",
                name="reconstruction",
                layout=sampled.prepared.coefficients.layouts[document],
                scale_values=reconstruction_values,
                scale_ordinals=reconstruction_ordinals,
                available_scale_count=scale_count,
                tile_size=tile_size,
                maximum_tiles=maximum_tiles,
            )
            page = write_sparse_haar_comparison_page(
                figure_root,
                title=(
                    f"{name} sample {profile['sample_keys'][document]}"
                ),
                input_pyramid=input_pyramid,
                reconstruction_pyramid=reconstruction_pyramid,
            )
            figures.append(str(page.relative_to(output.parent)))
        results[name] = {
            "sample_keys": list(profile["sample_keys"]),
            "document_count": sampled.prepared.coefficients.document_count,
            "coefficient_loss": float(losses.coefficient),
            "support_prefix_loss": float(losses.support_prefix),
            "support_band_relative_loss": float(
                losses.support_band_relative
            ),
            "support_inactive_leakage_loss": float(
                losses.support_inactive_leakage
            ),
            "frontier_nll": float(frontier.nll),
            "frontier_accuracy": float(frontier.accuracy),
            "a_field_route_nll": float(
                losses.counterfactual_codec_route_nll
            ),
            "b_field_route_nll": float(
                losses.visited_public_policy_route_nll
            ),
            "epsilon_ztc_field_rvq_fit_loss": float(losses.route_rvq_fit),
            "target_rows": int(tree.target_scale_row_counts.sum()),
            "decoded_rows": int(tree.reconstructed_scale_row_counts.sum()),
            "decoded_to_target_row_ratio": float(
                tree.reconstructed_to_target_row_ratio
            ),
            "public_metadata_tokens": int(
                encoded.encoding.metadata_token_ids.numel()
            ),
            "public_route_tokens": int(
                encoded.encoding.tree_route_code.token_ids.numel()
            ),
            "public_content_tokens": int(
                encoded.encoding.content_latents.shape[0]
            ),
            "a_route_entropy_bits_per_document": float(
                encoded.encoding.a_route_entropy_bits_per_document
            ),
            "b_route_entropy_bits_per_document": float(
                encoded.encoding.b_route_entropy_bits_per_document
            ),
            "a_route_stage_perplexity": (
                encoded.encoding.a_route_stage_perplexity.tolist()
            ),
            "b_route_stage_perplexity": (
                encoded.encoding.b_route_stage_perplexity.tolist()
            ),
            "a_route_stage_codebook_utilization": (
                encoded.encoding.a_route_stage_codebook_utilization.tolist()
            ),
            "b_route_stage_codebook_utilization": (
                encoded.encoding.b_route_stage_codebook_utilization.tolist()
            ),
            "figures": figures,
        }

    payload = {
        "format": "sit_sparse_multilod_fixed_profiles_v1",
        "configuration": str(arguments.configuration),
        "checkpoint": str(arguments.checkpoint),
        "optimizer_updates": checkpoint["training_state"][
            "optimizer_updates"
        ],
        "profiles": results,
    }
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(output)


if __name__ == "__main__":
    main()
