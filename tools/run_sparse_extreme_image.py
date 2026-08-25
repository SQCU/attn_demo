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
    acquire_sparse_coefficient_program,
    allocate_sparse_coefficient_token_workspace,
    allocate_sparse_policy_operand_arena,
    open_sparse_multilod_autoencoding_data_module,
    prepare_sparse_multilod_ground_truth_batch,
    retire_sparse_coefficient_program,
    sparse_metadata_token_capacity_per_document,
    stage_sparse_coefficient_program,
    stage_sparse_policy_operand_arena,
)
from src.terminal_host import (  # noqa: E402
    terminal_host_scalar,
    terminal_host_values,
)


def _phase(name: str) -> None:
    print(json.dumps({"phase": name}), file=sys.stderr, flush=True)


def _unique_tensor_storage_bytes(value: object) -> int:
    """Count each tensor arena storage once through a nested workspace."""

    seen: set[tuple[str, int]] = set()

    def visit(item: object) -> int:
        if isinstance(item, torch.Tensor):
            storage = item.untyped_storage()
            key = (str(item.device), storage.data_ptr())
            if key in seen:
                return 0
            seen.add(key)
            return storage.nbytes()
        if isinstance(item, dict):
            return sum(visit(entry) for entry in item.values())
        if isinstance(item, (tuple, list)):
            return sum(visit(entry) for entry in item)
        return 0

    return visit(value)


def run(configuration_path: Path) -> dict[str, object]:
    _phase("load_configuration")
    configuration = load_configuration(configuration_path)
    model_values = configuration["model"]
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    dtype = DTYPES[str(model_values["dtype"])]
    model = build_codec(
        model_values,
        device=device,
        dtype=dtype,
    ).to(device).eval()
    _phase("model_constructed")

    document_count = int(configuration["training"]["physical_microbatch"])
    data_module = open_sparse_multilod_autoencoding_data_module(
        model_configuration=model_values,
        data_configuration=configuration["data"],
        device=device,
        policy_document_capacity=document_count,
    )
    scale_capacity = int(
        configuration["training"]["resolution_curriculum"][
            "initial_completed_scale_count"
        ]
    )
    before_input = torch.cuda.memory_allocated(device)
    data_module, staged = acquire_sparse_coefficient_program(
        data_module, document_count
    )
    torch.arange(document_count, out=staged.sample_ids)
    data_module, staged = stage_sparse_coefficient_program(
        data_module, staged, scale_capacity
    )
    data_module, coefficients = retire_sparse_coefficient_program(
        data_module, staged
    )
    _phase("coefficient_document_constructed")
    after_input = torch.cuda.memory_allocated(device)
    row_capacity = coefficients.values.shape[0]
    document_capacity = coefficients.field_geometry.shape[0]
    descriptor_width = int(model_values["metadata_rvq"]["descriptor_width"])
    token_workspace = allocate_sparse_coefficient_token_workspace(
        coefficients.values,
        row_capacity=row_capacity,
        document_capacity=document_capacity,
        scale_capacity=scale_capacity,
        metadata_descriptor_width=descriptor_width,
    )
    prepared = prepare_sparse_multilod_ground_truth_batch(
        data_module, coefficients, token_workspace
    )
    _phase("data_engine_prepared")
    before_workspace = torch.cuda.memory_allocated(device)
    workspace = model.allocate_execution_workspace(
        coefficients.values,
        row_capacity=row_capacity,
        document_capacity=document_capacity,
        scale_capacity=scale_capacity,
        metadata_token_capacity_per_document=(
            sparse_metadata_token_capacity_per_document(
                data_module,
                model.encoder.maximum_single_row_metadata_token_count
            )
        ),
        channel_lane_capacity=model.channel_lane_capacity_for_reference(
            coefficients.values,
            row_capacity,
        ),
    )
    after_workspace = torch.cuda.memory_allocated(device)
    workspace_tensor_storage_bytes = _unique_tensor_storage_bytes(workspace)
    route_join_tensor_storage_bytes = _unique_tensor_storage_bytes(
        workspace.joins
    )
    _phase("model_workspace_allocated")
    policy_arena = allocate_sparse_policy_operand_arena(
        coefficients.values.device, document_capacity=document_capacity
    )
    stage_sparse_policy_operand_arena(
        policy_arena,
        document_count=document_capacity,
        a_estimator_probability=0.0,
        b_estimator_probability=0.0,
        rvq_sampling_temperature=0.0,
        rvq_prefix_dropout_probability=0.0,
        minimum_rvq_prefix_tokens=(
            model.config.epsilon_ztc_field.rvq_stage_count
        ),
        maximum_rvq_prefix_tokens=(
            model.config.epsilon_ztc_field.rvq_stage_count
        ),
        active_scale_count=scale_capacity,
        minimum_threshold_scale=(
            prepared.rejection_minimum_threshold_scale
        ),
        budget_minimum_scale=prepared.rejection_budget_minimum_scale,
        rng_counter=0,
        seed=0,
    )
    with torch.no_grad():
        _phase("nfe_begin")
        result = model(
            prepared,
            workspace=workspace,
            sparsity_operands=policy_arena.operands,
        )
    torch.cuda.synchronize(device)
    _phase("nfe_complete")

    edge = int(terminal_host_scalar(coefficients.field_geometry[0, 0]))
    dense_pixels = edge * edge
    dense_rgb_f32_bytes = dense_pixels * 3 * 4
    scale_capacities = terminal_host_values(coefficients.scale_capacities[0])
    scale_rows = terminal_host_values(
        coefficients.scale_document_offsets.diff(dim=1)[:, 0]
    )
    return {
        "edge": [edge, edge],
        "dense_pixels": dense_pixels,
        "dense_rgb_float32_bytes": dense_rgb_f32_bytes,
        "dense_rgb_float32_exabytes": dense_rgb_f32_bytes / 1.0e18,
        "scale_count": scale_capacity,
        "dense_coefficient_brick_capacity": sum(scale_capacities),
        "stored_rows_by_scale": scale_rows,
        "stored_coefficient_rows": int(
            terminal_host_scalar(coefficients.logical_row_count)
        ),
        "input_tensor_storage_bytes": after_input - before_input,
        "model_workspace_allocation_bytes": (
            after_workspace - before_workspace
        ),
        "model_workspace_tensor_storage_bytes": (
            workspace_tensor_storage_bytes
        ),
        "route_join_tensor_storage_bytes": route_join_tensor_storage_bytes,
        "encoder_latent_shape": list(result.encoding.content_latents.shape),
        "decoder_value_arena_shape": list(result.decoding.values.shape),
        "decoded_logical_rows": int(
            terminal_host_scalar(result.decoding.logical_row_count)
        ),
        "a_route_logical_rows": int(
            terminal_host_scalar(result.a_route.logical_row_count)
        ),
        "b_route_logical_rows": int(
            terminal_host_scalar(result.b_route.logical_row_count)
        ),
        "a_route_status": int(terminal_host_scalar(result.a_route.status)),
        "b_route_status": int(terminal_host_scalar(result.b_route.status)),
        "a_route_required_row_capacity": int(
            terminal_host_scalar(result.a_route.required_row_capacity)
        ),
        "b_route_required_row_capacity": int(
            terminal_host_scalar(result.b_route.required_row_capacity)
        ),
    }


def main() -> None:
    faulthandler.register(signal.SIGUSR1)
    parser = ArgumentParser()
    parser.add_argument(
        "--configuration",
        type=Path,
        default=ROOT
        / "configs"
        / "sit_sparse_extreme_train_eval.json",
    )
    arguments = parser.parse_args()
    print(json.dumps(run(arguments.configuration), indent=2))


if __name__ == "__main__":
    main()
