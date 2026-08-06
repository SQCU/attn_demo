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
)
from src.data.sparse_multilod_autoencoding import (  # noqa: E402
    SparseMultiLODDataModule,
)
from src.losses.sparse_multilod import sparse_multilod_losses  # noqa: E402


SCALE_EVENT_COUNTS = (16, 16, 64, 256, 512, 512, 256, 128, 64, 32, 16)
SCALE_DENSE_CAPACITIES = (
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
    for scale, count in enumerate(SCALE_EVENT_COUNTS):
        values = torch.zeros(count, dtype=torch.uint8, device=device)
        if scale + 1 < len(SCALE_EVENT_COUNTS):
            child_count = SCALE_EVENT_COUNTS[scale + 1]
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
        for count in SCALE_EVENT_COUNTS
    )
    ordinals = expand_sparse_tree_route(
        SparseTreeRoute(masks, offsets, (16,))
    )
    scales = []
    for scale, (count, capacity) in enumerate(
        zip(SCALE_EVENT_COUNTS, SCALE_DENSE_CAPACITIES, strict=True)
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
    return SparseMultiLODDocument(
        layout=CoefficientLayout(
            height=16384,
            width=16384,
            channels=3,
            levels=10,
            cells_per_brick=16,
            transform="haar",
        ),
        scales=tuple(scales),
        document_rms=torch.tensor(0.01, device=device),
        relative_epsilon=0.003,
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
    data_module = SparseMultiLODDataModule(
        source=lambda _keys: (document,),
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
    prepared = data_module.prepare((0,))
    model = build_codec(
        model_values,
        (48, 144),
        device=device,
        dtype=DTYPES[str(model_values["dtype"])],
    ).to(device)
    model.initialize_metadata_rvq_from_rows_(prepared.metadata_rvq_rows.values)
    model.train(arguments.backward)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with torch.set_grad_enabled(arguments.backward):
        encoded = model.encode_with_auxiliary(prepared)
        decoded = model.decode(encoded.encoding)
        losses = sparse_multilod_losses(
            encoded,
            decoded,
            prepared,
            route_weight=1.0,
            metadata_rvq_weight=0.01,
        )
        if arguments.backward:
            losses.total.backward()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    content_events = prepared.event_tokens.event_count
    semantic_metadata_tokens = int(
        encoded.encoding.metadata_token_ids.shape[0]
    )
    route_code_tokens = int(
        encoded.encoding.tree_route_code.token_ids.shape[0]
    )
    print(json.dumps({
        "image_pixels": document.layout.coefficient_count,
        "dense_physical_brick_addresses": sum(SCALE_DENSE_CAPACITIES),
        "content_events": content_events,
        "semantic_metadata_tokens": semantic_metadata_tokens,
        "route_code_tokens": route_code_tokens,
        "attention_sequence_rows": (
            content_events + semantic_metadata_tokens
        ),
        "pinnacle_public_tokens_excluding_exceptions": (
            content_events
            + semantic_metadata_tokens
            + route_code_tokens
        ),
        "route_exceptions": int(encoded.encoding.route_exception_count),
        "route_accuracy": float(losses.route_accuracy.detach()),
        "decoded_scale_rows": [
            values.shape[0] for values in decoded.scale_values
        ],
        "largest_materialized_coefficient_axis": max(
            values.shape[0] for values in decoded.scale_values
        ),
        "coefficient_loss": float(losses.coefficient.detach()),
        "backward": arguments.backward,
        "peak_cuda_bytes": (
            torch.cuda.max_memory_allocated(device)
            if device.type == "cuda"
            else None
        ),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
