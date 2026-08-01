"""Locate the first nonfinite gradient in the deployed capacity training path."""

from argparse import ArgumentParser
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.mpsae_checkpoint_evaluation import (  # noqa: E402
    load_checkpoint_envelope,
    strict_load_codec,
)
from codec.routed_interaction_schedule import (  # noqa: E402
    routed_interaction_fraction,
)
from src.data import (  # noqa: E402
    LogUniformTokenRate,
    open_source,
    prepare_batch,
)
from src.dnn.modules import MPSAETrainingProgram  # noqa: E402
from tools.train_mpsae_sm120 import (  # noqa: E402
    DTYPES,
    _compile_codec_training_scopes,
    _fixed_execution_inputs,
    _model_batch,
    _sample_keys,
    _training_objective_by_prefix,
)


def _gradient_record(
    codec: torch.nn.Module,
) -> tuple[list[dict[str, object]], int]:
    records = []
    nonfinite_total = 0
    for name, parameter in codec.named_parameters():
        gradient = parameter.grad
        if gradient is None:
            continue
        finite = torch.isfinite(gradient)
        nonfinite = int((~finite).sum().item())
        nonfinite_total += nonfinite
        finite_values = gradient.detach().float()[finite]
        records.append(
            {
                "name": name,
                "shape": list(parameter.shape),
                "dtype": str(parameter.dtype),
                "coordinates": gradient.numel(),
                "finite_coordinates": int(finite.sum().item()),
                "nan_coordinates": int(torch.isnan(gradient).sum().item()),
                "infinite_coordinates": int(torch.isinf(gradient).sum().item()),
                "maximum_finite_absolute_gradient": (
                    float(finite_values.abs().max().item())
                    if finite_values.numel()
                    else None
                ),
            }
        )
    return records, nonfinite_total


def _render(records: list[dict[str, object]], destination: Path) -> None:
    names = [str(record["name"]) for record in records]
    fractions = [
        (
            int(record["nan_coordinates"])
            + int(record["infinite_coordinates"])
        )
        / int(record["coordinates"])
        for record in records
    ]
    figure, axis = plt.subplots(
        figsize=(14, max(5, len(names) * 0.18)),
        constrained_layout=True,
    )
    axis.barh(range(len(names)), fractions)
    axis.set_yticks(range(len(names)), names, fontsize=5)
    axis.set_xlabel("nonfinite gradient-coordinate fraction")
    axis.set_title("MPSAE fixed-capacity backward: first nonfinite state")
    figure.savefig(destination, dpi=180)
    plt.close(figure)


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--microbatch-start", type=int, default=0)
    parser.add_argument("--microbatches", type=int, default=32)
    parser.add_argument(
        "--reset-gradients-each-microbatch",
        action="store_true",
    )
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()

    checkpoint = arguments.checkpoint.expanduser().resolve()
    envelope = load_checkpoint_envelope(checkpoint)
    configuration = envelope["configuration"]
    codec_configuration = configuration["codec"]
    training = configuration["training"]
    device = torch.device(arguments.device)
    data_configuration = codec_configuration["data"]
    source = open_source(
        str(data_configuration["source"]),
        config=data_configuration["config"],
        device=device,
    )
    physical_microbatch = int(training["physical_microbatch_per_rank"])
    sample_key_start = int(training["sample_key_start"])
    first_keys = _sample_keys(
        sample_key_start=sample_key_start,
        images_seen=0,
        microbatch_index=0,
        physical_microbatch=physical_microbatch,
        rank=0,
        world_size=2,
        island_id=0,
        island_count=2,
    )
    model_dtype = DTYPES[str(codec_configuration["model"]["dtype"])]
    first = _model_batch(prepare_batch(source, first_keys), model_dtype)
    codec, _, _ = strict_load_codec(
        envelope,
        coefficient_dim=first.layouts[0].brick_width,
        device=device,
    )
    codec.train()
    codec.prepare_compiled_execution_()

    rate_values = training["token_rate_sampling"]
    token_rate = LogUniformTokenRate(
        minimum_tokens_per_document=int(
            rate_values["minimum_tokens_per_document"]
        ),
        maximum_payload_bytes_per_document=float(
            rate_values["maximum_payload_bytes_per_document"]
        ),
        seed=int(rate_values["seed"]),
    )
    maximum_tokens = token_rate.maximum_tokens(
        float(codec.intercode.bits_per_token)
    )
    token_capacity = physical_microbatch * maximum_tokens
    sparse_pair_capacity = (
        token_capacity * codec.config.encoder_context_maximum_blocks
    )
    program = MPSAETrainingProgram(
        codec,
        token_capacity=token_capacity,
        sparse_pair_capacity=sparse_pair_capacity,
    )
    _compile_codec_training_scopes(codec, configuration["compiler"])

    prefix_count = len(training["prefix_objective"]["numerators"])
    codec.zero_grad(set_to_none=True)
    microbatch_records = []
    first_nonfinite = None
    for microbatch_index in range(
        arguments.microbatch_start,
        arguments.microbatch_start + arguments.microbatches,
    ):
        keys = _sample_keys(
            sample_key_start=sample_key_start,
            images_seen=0,
            microbatch_index=microbatch_index,
            physical_microbatch=physical_microbatch,
            rank=0,
            world_size=2,
            island_id=0,
            island_count=2,
        )
        complete = _model_batch(prepare_batch(source, keys), model_dtype)
        token_counts = token_rate.sample(
            maximum_tokens,
            optimizer_step=0,
            microbatch_index=microbatch_index,
            data_rank=0,
            documents=complete.document_count,
            device=device,
        )
        coefficients, stream, token_counts, capacity = (
            _fixed_execution_inputs(
                complete,
                token_counts,
                encoder_context_maximum_blocks=(
                    codec.config.encoder_context_maximum_blocks
                ),
                encoder_context_fraction=codec.config.encoder_context_fraction,
            )
        )
        fraction_value = routed_interaction_fraction(
            training.get("routed_interaction_relaxation"),
            examples_seen=microbatch_index * physical_microbatch * 2,
            microbatch_index=microbatch_index,
            jitter=True,
        )
        fraction = (
            None
            if fraction_value is None
            else torch.tensor(
                fraction_value,
                dtype=torch.float32,
                device=device,
            )
        )
        output = program(
            coefficients,
            stream,
            token_counts,
            capacity,
            fraction,
        )
        _, _, _, losses = _training_objective_by_prefix(
            output,
            configuration,
            prefix_count,
        )
        (losses.mean() / arguments.microbatches).backward()
        parameter_records, nonfinite_total = _gradient_record(codec)
        record = {
            "microbatch": microbatch_index,
            "sample_keys": list(keys),
            "token_counts": token_counts.tolist(),
            "routed_interaction_fraction": fraction_value,
            "loss": float(losses.mean().detach().item()),
            "nonfinite_gradient_coordinates": nonfinite_total,
        }
        microbatch_records.append(record)
        if nonfinite_total:
            first_nonfinite = {
                **record,
                "parameters": parameter_records,
            }
            break
        if arguments.reset_gradients_each_microbatch:
            codec.zero_grad(set_to_none=True)

    output_directory = arguments.output.expanduser().resolve()
    output_directory.mkdir(parents=True, exist_ok=True)
    report = {
        "format": "mpsae_capacity_gradient_finiteness_v1",
        "checkpoint": str(checkpoint),
        "microbatch_start": arguments.microbatch_start,
        "reset_gradients_each_microbatch": (
            arguments.reset_gradients_each_microbatch
        ),
        "microbatches_requested": arguments.microbatches,
        "microbatches_executed": len(microbatch_records),
        "microbatches": microbatch_records,
        "first_nonfinite": first_nonfinite,
    }
    report_path = output_directory / "capacity_gradient_finiteness.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    if first_nonfinite is not None:
        _render(
            first_nonfinite["parameters"],
            output_directory / "capacity_gradient_finiteness.png",
        )
    print(report_path)


if __name__ == "__main__":
    main()
