"""Pass an exabyte-scale implied image through the public sparse codec NFE."""

from argparse import ArgumentParser
import faulthandler
import json
from pathlib import Path
import signal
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
    ImageCoefficientSerialization,
    allocate_sparse_coefficient_token_workspace,
    prepare_sparse_multilod_batch,
    sparse_ztc_chain_image,
)


def _phase(name: str) -> None:
    print(json.dumps({"phase": name}), file=sys.stderr, flush=True)


def run(configuration_path: Path, edge_power: int) -> dict[str, object]:
    _phase("load_configuration")
    configuration = load_configuration(configuration_path)
    model_values = configuration["model"]
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    dtype = DTYPES[str(model_values["dtype"])]
    model = build_codec(
        model_values,
        (48, 144),
        device=device,
        dtype=dtype,
    ).to(device).eval()
    _phase("model_constructed")

    serialization = ImageCoefficientSerialization.from_mapping(
        model_values["coefficient_serialization"]
    )
    before_input = torch.cuda.memory_allocated(device)
    coefficients = sparse_ztc_chain_image(
        torch.empty(0, dtype=torch.float32, device=device),
        edge_power=edge_power,
        channels=int(model_values["coefficient_channels"]),
        cells_per_brick=serialization.cells_per_brick,
    )
    _phase("coefficient_document_constructed")
    after_input = torch.cuda.memory_allocated(device)
    row_capacity = coefficients.values.shape[0]
    document_capacity = coefficients.field_geometry.shape[0]
    scale_capacity = coefficients.ground_truth_scale_squared_sums.shape[1]
    descriptor_width = int(model_values["metadata_rvq"]["descriptor_width"])
    token_workspace = allocate_sparse_coefficient_token_workspace(
        coefficients.values,
        row_capacity=row_capacity,
        document_capacity=document_capacity,
        scale_capacity=scale_capacity,
        metadata_descriptor_width=descriptor_width,
    )
    prepared = prepare_sparse_multilod_batch(
        coefficients,
        token_workspace,
        serialization=serialization,
        metadata_descriptor_width=descriptor_width,
        scale_normalization_fractional_bits=int(
            model_values["sparse_multilod"][
                "scale_normalization_fractional_bits"
            ]
        ),
        ground_truth_coefficients=coefficients,
    )
    _phase("data_engine_prepared")
    workspace = model.allocate_execution_workspace(
        coefficients.values,
        row_capacity=row_capacity,
        document_capacity=document_capacity,
        scale_capacity=scale_capacity,
    )
    _phase("model_workspace_allocated")
    use_ground_truth = torch.zeros(
        document_capacity, dtype=torch.bool, device=device
    )
    with torch.no_grad():
        _phase("nfe_begin")
        result = model(
            prepared,
            workspace=workspace,
            a_estimator_selections=use_ground_truth,
            b_estimator_selections=use_ground_truth,
        )
    torch.cuda.synchronize(device)
    _phase("nfe_complete")

    edge = 1 << edge_power
    dense_pixels = edge * edge
    dense_rgb_f32_bytes = dense_pixels * 3 * 4
    scale_capacities = coefficients.scale_capacities[0].cpu().tolist()
    scale_rows = coefficients.scale_document_offsets.diff(dim=1)[
        :, 0
    ].cpu().tolist()
    return {
        "edge": [edge, edge],
        "dense_pixels": dense_pixels,
        "dense_rgb_float32_bytes": dense_rgb_f32_bytes,
        "dense_rgb_float32_exabytes": dense_rgb_f32_bytes / 1.0e18,
        "scale_count": scale_capacity,
        "dense_coefficient_brick_capacity": sum(scale_capacities),
        "stored_rows_by_scale": scale_rows,
        "stored_coefficient_rows": int(
            coefficients.logical_row_count.cpu()
        ),
        "input_tensor_storage_bytes": after_input - before_input,
        "encoder_latent_shape": list(result.encoding.content_latents.shape),
        "decoder_value_arena_shape": list(result.decoding.values.shape),
        "decoded_logical_rows": int(result.decoding.logical_row_count.cpu()),
        "a_route_logical_rows": int(result.a_route.logical_row_count.cpu()),
        "b_route_logical_rows": int(result.b_route.logical_row_count.cpu()),
        "a_route_status": int(result.a_route.status.cpu()),
        "b_route_status": int(result.b_route.status.cpu()),
    }


def main() -> None:
    faulthandler.register(signal.SIGUSR1)
    parser = ArgumentParser()
    parser.add_argument(
        "--configuration",
        type=Path,
        default=ROOT
        / "configs"
        / "sit_continuous_sparse_multilod_diloco_10min.json",
    )
    parser.add_argument("--edge-power", type=int, default=30)
    arguments = parser.parse_args()
    print(json.dumps(run(arguments.configuration, arguments.edge_power), indent=2))


if __name__ == "__main__":
    main()
