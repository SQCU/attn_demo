"""Report encoder/decoder resource shapes for one sparse 16K field."""

import argparse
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
from src.data.coefficients import CoefficientLayout  # noqa: E402
from src.data.image_serialization import (  # noqa: E402
    ImageCoefficientSerialization,
)
from src.data.sparse_multilod import (  # noqa: E402
    SparseCoefficientRows,
    SparseMultiLODDocument,
    SparseTreeRoute,
    expand_sparse_tree_route,
    sparse_scale_statistics,
)
from src.data.sparse_multilod_autoencoding import (  # noqa: E402
    prepare_sparse_multilod_documents,
)
from src.losses.sparse_multilod import sparse_multilod_losses  # noqa: E402


SCALE_ROW_COUNTS = (16, 16, 64, 256, 512, 512, 256, 128, 64, 32, 16)
SCALE_ADDRESS_CAPACITIES = (
    16,
    16,
    64,
    256,
    1024,
    4096,
    16384,
    65536,
    262144,
    1048576,
    4194304,
)


def _successor_masks(device: torch.device) -> tuple[torch.Tensor, ...]:
    masks = []
    for scale, count in enumerate(SCALE_ROW_COUNTS):
        values = torch.zeros(count, dtype=torch.uint8, device=device)
        if scale + 1 < len(SCALE_ROW_COUNTS):
            child_count = SCALE_ROW_COUNTS[scale + 1]
            if scale == 0:
                values[:child_count] = 1
            else:
                live = torch.arange(count * 4, device=device) < child_count
                bits = 1 << torch.arange(4, dtype=torch.uint8, device=device)
                values = (
                    live.reshape(count, 4).to(torch.uint8) * bits
                ).sum(dim=-1).to(torch.uint8)
        masks.append(values)
    return tuple(masks)


def _document(device: torch.device) -> SparseMultiLODDocument:
    masks = _successor_masks(device)
    offsets = tuple(
        torch.tensor((0, count), dtype=torch.int64, device=device)
        for count in SCALE_ROW_COUNTS
    )
    ordinals = expand_sparse_tree_route(
        SparseTreeRoute(
            masks,
            offsets,
            torch.tensor((16,), dtype=torch.int64, device=device),
        )
    )
    scales = []
    for scale, (count, capacity) in enumerate(
        zip(SCALE_ROW_COUNTS, SCALE_ADDRESS_CAPACITIES, strict=True)
    ):
        width = 48 if scale == 0 else 144
        scales.append(
            SparseCoefficientRows(
                values=torch.randn(
                    count,
                    width,
                    dtype=torch.float32,
                    device=device,
                )
                * 0.01,
                ordinals=ordinals[scale],
                valid_counts=torch.full(
                    (count,),
                    width,
                    dtype=torch.int16,
                    device=device,
                ),
                significant=masks[scale].eq(0),
                successor_masks=masks[scale],
                capacity=capacity,
            )
        )
    packed_scales = tuple(scales)
    squared_sums, valid_counts = sparse_scale_statistics(packed_scales)
    return SparseMultiLODDocument(
        layout=CoefficientLayout(
            height=16384,
            width=16384,
            channels=3,
            levels=10,
            cells_per_brick=16,
            transform="haar",
        ),
        scales=packed_scales,
        ground_truth_scale_squared_sums=squared_sums,
        ground_truth_scale_valid_counts=valid_counts,
        document_rms=torch.tensor(0.01, device=device),
        relative_epsilon=0.001,
        source_parameters={"kind": "synthetic_16k_sparse_geometry"},
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--configuration",
        type=Path,
        default=Path("configs/sit_continuous_sparse_multilod_16k.json"),
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--backward", action="store_true")
    arguments = parser.parse_args()

    torch.manual_seed(20260806)
    device = torch.device(arguments.device)
    configuration = load_configuration(arguments.configuration)
    model_values = configuration["model"]
    serialization = ImageCoefficientSerialization.from_mapping(
        model_values["coefficient_serialization"]
    )
    document = _document(device)
    prepared = prepare_sparse_multilod_documents(
        (document,),
        serialization=serialization,
        metadata_descriptor_width=int(
            model_values["metadata_rvq"]["descriptor_width"]
        ),
        scale_normalization_fractional_bits=int(
            model_values["sparse_multilod"][
                "scale_normalization_fractional_bits"
            ]
        ),
    )
    model = build_codec(
        model_values,
        (48, 144),
        device=device,
        dtype=DTYPES[str(model_values["dtype"])],
    ).to(device)
    model.initialize_metadata_rvq_from_rows_(prepared.metadata_rvq_rows.values)
    mask_counts = torch.bincount(
        prepared.coefficient_tokens.sequence_successor_masks.to(torch.int64),
        minlength=16,
    )
    model.initialize_frontier_estimator_from_mask_counts_(
        mask_counts,
        prepared.log_relative_epsilon,
    )
    model.prepare_compiled_execution_(
        maximum_documents=1,
        maximum_content_rows=prepared.coefficient_tokens.row_count,
    ).train(arguments.backward)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with torch.set_grad_enabled(arguments.backward):
        encoded = model.encode_with_auxiliary(
            prepared,
            model.prepare_encoder_execution_layout(prepared),
        )
        decoded = model.decode(encoded.encoding)
        losses = sparse_multilod_losses(
            encoded,
            decoded,
            prepared,
            configuration=configuration["loss"],
            route_weight=1.0,
            metadata_rvq_weight=0.01,
        )
        if arguments.backward:
            losses.total.backward()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    field_head_gradient_norms = None
    field_rvq_gradient_norms = None
    if arguments.backward:
        field_head_gradient_norms = [
            float(torch.sqrt(sum(
                parameter.grad.float().square().sum()
                for parameter in estimator.head.parameters()
                if parameter.grad is not None
            )))
            for estimator in model.epsilon_ztc_estimators
        ]
        field_rvq_gradient_norms = [
            float(torch.sqrt(sum(
                parameter.grad.float().square().sum()
                for parameter in estimator.rvq.parameters()
                if parameter.grad is not None
            )))
            for estimator in model.epsilon_ztc_estimators
        ]
    public_content_tokens = int(encoded.encoding.content_latents.shape[0])
    public_metadata_tokens = int(
        encoded.encoding.metadata_token_ids.shape[0]
    )
    public_route_tokens = int(
        encoded.encoding.tree_route_code.token_ids.shape[0]
    )
    public_geometry_words = encoded.encoding.geometry_word_count
    print(json.dumps({
        "image_pixels": document.layout.coefficient_count,
        "coefficient_address_capacity": sum(SCALE_ADDRESS_CAPACITIES),
        "sampled_target_content_rows": (
            prepared.coefficient_tokens.row_count
        ),
        "public_content_tokens": public_content_tokens,
        "public_metadata_tokens": public_metadata_tokens,
        "public_route_tokens": public_route_tokens,
        "public_geometry_words": public_geometry_words,
        "encoder_attention_sequence_rows": (
            public_content_tokens + public_metadata_tokens
        ),
        "public_learned_symbol_total": (
            public_content_tokens
            + public_metadata_tokens
            + public_route_tokens
        ),
        "public_transport_unit_total": (
            public_content_tokens
            + public_metadata_tokens
            + public_route_tokens
            + public_geometry_words
        ),
        "counterfactual_codec_route_accuracy": float(
            losses.counterfactual_codec_route_accuracy.detach()
        ),
        "visited_public_policy_route_accuracy": float(
            losses.visited_public_policy_route_accuracy.detach()
        ),
        "counterfactual_codec_route_nll": float(
            losses.counterfactual_codec_route_nll.detach()
        ),
        "visited_public_policy_route_nll": float(
            losses.visited_public_policy_route_nll.detach()
        ),
        "counterfactual_codec_energy_weighted_missed_support_nll": float(
            losses.counterfactual_codec_energy_weighted_missed_support_nll.detach()
        ),
        "visited_public_policy_energy_weighted_missed_support_nll": float(
            losses.visited_public_policy_energy_weighted_missed_support_nll.detach()
        ),
        "decoded_scale_rows": [
            values.shape[0] for values in decoded.scale_values
        ],
        "largest_materialized_coefficient_axis": max(
            values.shape[0] for values in decoded.scale_values
        ),
        "coefficient_loss": float(losses.coefficient.detach()),
        "backward": arguments.backward,
        "epsilon_ztc_field_head_gradient_norms": field_head_gradient_norms,
        "epsilon_ztc_field_rvq_gradient_norms": field_rvq_gradient_norms,
        "peak_cuda_bytes": (
            torch.cuda.max_memory_allocated(device)
            if device.type == "cuda"
            else None
        ),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
