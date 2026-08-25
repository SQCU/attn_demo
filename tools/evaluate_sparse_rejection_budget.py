"""Evaluate one sparse task/rate PDF without constructing a neural network."""

from __future__ import annotations

from argparse import ArgumentParser
from collections.abc import Mapping
from pathlib import Path
import json
import sys
from typing import cast

import torch
from de_fault_transformer.counted_terminal import counted_scatter_rows


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.device_evaluation_arrival import (  # noqa: E402
    CudaDeviceEvaluationPublisher,
    DeviceEvaluationArrivals,
)
from codec.device_evaluation_report import consume_device_evaluation  # noqa: E402
from codec.device_statistical_program import (  # noqa: E402
    evaluate_device_statistical_relation,
)
from codec.sit_configuration_io import load_configuration  # noqa: E402
from codec.sit_continuous_configuration import (  # noqa: E402
    sparse_multilod_sit_config_from_mapping,
)
from codec.sit_evaluation_configuration import (  # noqa: E402
    resolve_evaluation_configuration,
)
from src.data import (  # noqa: E402
    acquire_sparse_coefficient_program,
    allocate_sparse_coefficient_token_workspace,
    allocate_sparse_policy_operand_arena,
    open_sparse_multilod_autoencoding_data_module,
    prepare_sparse_multilod_ground_truth_batch,
    retire_sparse_coefficient_program,
    stage_sparse_coefficient_program,
    stage_sparse_policy_operand_arena,
)
from src.data.source_sampling_aot import (  # noqa: E402
    assign_source_identities_out,
    draw_open_dyadic_geometry_by_kind_out,
)
from src.data.sparse_haar_device_view import (  # noqa: E402
    sparse_haar_prefix_device_view,
    sparse_haar_prefix_device_view_from_rows,
)
from src.data.sparse_task_distribution import (  # noqa: E402
    SparseTaskDistribution,
)
from src.dnn.modules.counted_epsilon_ztc_route_workspace import (  # noqa: E402
    allocate_counted_epsilon_ztc_route_workspace,
)
from src.dnn.modules.epsilon_ztc_field_types import (  # noqa: E402
    ContinuousEpsilonZTCField,
)
from src.dnn.modules.epsilon_ztc_route import (  # noqa: E402
    sample_counted_epsilon_ztc_carrier,
)
from src.dnn.modules.epsilon_ztc_sample_weighting import (  # noqa: E402
    EpsilonZTCSampleWeighting,
)
from src.terminal_host import (  # noqa: E402
    terminal_host_scalar,
    terminal_host_values,
)


def _configured_program(
    configuration: Mapping[str, object],
    device: torch.device,
) -> tuple[EpsilonZTCSampleWeighting, SparseTaskDistribution]:
    model = cast(Mapping[str, object], configuration["model"])
    sparse = sparse_multilod_sit_config_from_mapping(model)
    weighting = EpsilonZTCSampleWeighting(
        sparse.sample_weighting_function,
        sparse.sample_weighting_count_bounds,
        device=device,
    )
    training = cast(Mapping[str, object], configuration["training"])
    distribution = SparseTaskDistribution.from_configuration(
        cast(Mapping[str, object], training["task_data_distribution"])
    )
    if sparse.sample_weighting_count_bounds is None:
        raise ValueError("rejection-budget evaluation requires count bounds")
    if sparse.sample_weighting_count_bounds[1] >= 768:
        raise ValueError("configured retained-row maximum is not below 768")
    if distribution.minimum_estimator_sampling_probability < 0.10:
        raise ValueError("the estimator sampling floor is below ten percent")
    return weighting, distribution


def _sample_source_and_task_distribution(
    data_module,
    weighting: EpsilonZTCSampleWeighting,
    distribution: SparseTaskDistribution,
    *,
    sample_count: int,
    chunk_size: int,
    scale_count: int,
    seed: int,
    device: torch.device,
) -> dict[str, object]:
    """Run exact source identity, geometry, task, and rate samplers."""

    source = data_module.source
    sample_ids = torch.empty(
        chunk_size, dtype=torch.int64, device="cpu", pin_memory=True
    )
    source_kinds = torch.empty_like(sample_ids)
    source_local_ids = torch.empty_like(sample_ids)
    source_sizes = torch.empty(
        chunk_size, 2, dtype=torch.int64, device="cpu", pin_memory=True
    )
    source_levels = torch.empty_like(sample_ids)
    kind_counts = torch.zeros(3, dtype=torch.int64)
    level_counts = torch.zeros(scale_count + 1, dtype=torch.int64)

    policy = allocate_sparse_policy_operand_arena(
        device, document_capacity=chunk_size
    )
    all_documents = torch.ones(
        chunk_size, dtype=torch.uint8, device=device
    )
    root_capacities = torch.zeros(
        chunk_size, dtype=torch.int64, device=device
    )
    supplied_budgets = torch.full(
        (chunk_size,), -1, dtype=torch.int64, device=device
    )
    published_budgets = torch.empty_like(supplied_budgets)
    active_documents = torch.empty(1, dtype=torch.int64, device=device)
    minimum_scale = torch.ones(1, dtype=torch.int64, device=device)
    budget_histogram = torch.zeros(768, dtype=torch.int64, device=device)
    a_selected = torch.zeros((), dtype=torch.int64, device=device)
    b_selected = torch.zeros((), dtype=torch.int64, device=device)
    probabilities = distribution.values(
        0.0,
        a_quality=0.0,
        b_quality=0.0,
    )

    for begin in range(0, sample_count, chunk_size):
        count = min(chunk_size, sample_count - begin)
        torch.arange(begin, begin + count, out=sample_ids[:count])
        assign_source_identities_out(
            sample_ids[:count],
            source.member_kind_ids,
            source.member_weights,
            source_kinds[:count],
            source_local_ids[:count],
            assignment_seed=source.assignment_seed,
            mixture=source.mixture,
        )
        draw_open_dyadic_geometry_by_kind_out(
            source_local_ids[:count],
            source_kinds[:count],
            source.geometry_integer_parameters,
            source.geometry_float_parameters,
            source_sizes[:count],
            source_levels[:count],
            maximum_scale_count=scale_count,
        )
        kind_counts.add_(torch.bincount(source_kinds[:count], minlength=3))
        level_counts.add_(
            torch.bincount(
                source_levels[:count].clamp_max(scale_count),
                minlength=scale_count + 1,
            )
        )

        stage_sparse_policy_operand_arena(
            policy,
            document_count=count,
            a_estimator_probability=probabilities["a_probability"],
            b_estimator_probability=probabilities["b_probability"],
            rvq_sampling_temperature=probabilities["rvq_temperature"],
            rvq_prefix_dropout_probability=(
                probabilities["rvq_prefix_dropout_probability"]
            ),
            minimum_rvq_prefix_tokens=distribution.minimum_rvq_prefix_tokens,
            maximum_rvq_prefix_tokens=distribution.minimum_rvq_prefix_tokens,
            active_scale_count=scale_count,
            minimum_threshold_scale=1,
            budget_minimum_scale=1,
            rng_counter=begin,
            seed=seed,
        )
        active_documents.fill_(count)
        rng_state = policy.operands.a_rvq_rng_state
        weighting.publish_document_budgets(
            active_documents=all_documents[:count],
            supplied_budgets=supplied_budgets[:count],
            minimum_scale=minimum_scale,
            root_capacities=root_capacities[:count],
            document_count=active_documents,
            rng_state=rng_state,
            output_budgets=published_budgets[:count],
        )
        budget_histogram.add_(
            torch.bincount(
                published_budgets[:count], minlength=768
            )[:768]
        )
        a_selected.add_(
            policy.operands.a_estimator_selections[:count].sum()
        )
        b_selected.add_(
            policy.operands.b_estimator_selections[:count].sum()
        )

    histogram = terminal_host_values(budget_histogram)
    occupied = [index for index, count in enumerate(histogram) if count]
    return {
        "samples": sample_count,
        "source_kind_counts": terminal_host_values(kind_counts),
        "source_level_counts": terminal_host_values(level_counts),
        "a_estimator_selected": int(terminal_host_scalar(a_selected)),
        "b_estimator_selected": int(terminal_host_scalar(b_selected)),
        "a_estimator_fraction": (
            float(terminal_host_scalar(a_selected)) / sample_count
        ),
        "b_estimator_fraction": (
            float(terminal_host_scalar(b_selected)) / sample_count
        ),
        "retained_count_minimum": min(occupied),
        "retained_count_maximum": max(occupied),
        "retained_count_histogram": histogram,
        "every_count_below_768": max(occupied) < 768,
        "nfe_count": 0,
    }


def _sample_representative_route(
    configuration: Mapping[str, object],
    data_module,
    weighting: EpsilonZTCSampleWeighting,
    distribution: SparseTaskDistribution,
    *,
    document_count: int,
    scale_count: int,
    metric_side: int,
    maximum_retained: int,
    seed: int,
    output: Path,
    device: torch.device,
) -> dict[str, object]:
    """Apply the shared carrier sampler and measure its image relation."""

    model = cast(Mapping[str, object], configuration["model"])
    field_config = cast(Mapping[str, object], model["epsilon_ztc_field"])
    metadata = cast(Mapping[str, object], model["metadata_rvq"])
    serialization = cast(
        Mapping[str, object], model["coefficient_serialization"]
    )
    sample_keys = tuple(6_000_000 + index for index in range(document_count))
    data_module, staged = acquire_sparse_coefficient_program(
        data_module, document_count
    )
    staged.sample_ids.copy_(torch.tensor(sample_keys, dtype=torch.int64))
    data_module, staged = stage_sparse_coefficient_program(
        data_module, staged, scale_count
    )
    data_module, coefficients = retire_sparse_coefficient_program(
        data_module, staged
    )
    token_workspace = allocate_sparse_coefficient_token_workspace(
        coefficients.values,
        row_capacity=coefficients.values.shape[0],
        document_capacity=document_count,
        scale_capacity=scale_count,
        metadata_descriptor_width=int(metadata["descriptor_width"]),
    )
    prepared = prepare_sparse_multilod_ground_truth_batch(
        data_module, coefficients, token_workspace
    )
    output_capacity = document_count * maximum_retained
    route_workspace = allocate_counted_epsilon_ztc_route_workspace(
        coefficients.values,
        row_capacity=output_capacity,
        source_row_capacity=coefficients.values.shape[0],
        document_capacity=document_count,
        scale_capacity=scale_count,
        stage_count=int(field_config["rvq_stage_count"]),
        feature_dtype=torch.float32,
    )
    policy = allocate_sparse_policy_operand_arena(
        coefficients.values.device, document_capacity=document_count
    )
    probabilities = distribution.values(
        0.0,
        a_quality=0.0,
        b_quality=0.0,
    )
    stage_sparse_policy_operand_arena(
        policy,
        document_count=document_count,
        a_estimator_probability=probabilities["a_probability"],
        b_estimator_probability=probabilities["b_probability"],
        rvq_sampling_temperature=probabilities["rvq_temperature"],
        rvq_prefix_dropout_probability=(
            probabilities["rvq_prefix_dropout_probability"]
        ),
        minimum_rvq_prefix_tokens=distribution.minimum_rvq_prefix_tokens,
        maximum_rvq_prefix_tokens=distribution.minimum_rvq_prefix_tokens,
        active_scale_count=scale_count,
        minimum_threshold_scale=prepared.rejection_minimum_threshold_scale,
        budget_minimum_scale=prepared.rejection_budget_minimum_scale,
        rng_counter=0,
        seed=seed,
    )
    source_execution = prepared.source_execution
    field_locations = counted_scatter_rows(
        coefficients.log_critical_epsilon,
        source_execution.source_to_sequence,
        source_execution.logical_row_count,
        output_rows=coefficients.values.shape[0],
    )
    oracle_field = ContinuousEpsilonZTCField(
        log_critical_epsilon=field_locations,
        precision=torch.full_like(field_locations, 64.0),
    )
    route = sample_counted_epsilon_ztc_carrier(
        sample_weighting=weighting,
        workspace=route_workspace,
        supervision_field=oracle_field,
        log_relative_epsilon=prepared.log_relative_epsilon,
        target_route=prepared.ground_truth_tree_route,
        target_execution=source_execution,
        target_log_critical_epsilon=coefficients.log_critical_epsilon,
        estimator_selections=policy.operands.a_estimator_selections,
        rejection_w_own=prepared.rejection_w_own,
        rejection_w_sibling_deviation=(
            prepared.rejection_w_sibling_deviation
        ),
        rejection_w_concentration=prepared.rejection_w_concentration,
        rejection_budget=prepared.rejection_budget,
        rejection_rng_state=policy.operands.a_rvq_rng_state,
        active_scale_count=policy.operands.active_scale_count,
        minimum_threshold_scale=policy.operands.minimum_threshold_scale,
        budget_minimum_scale=policy.operands.budget_minimum_scale,
        scale_count=scale_count,
    )
    retained_counts = route.execution.content_document_offsets.diff()
    retained_maximum = int(terminal_host_scalar(retained_counts.max()))
    survive = route_workspace.publication_survive_flags[
        : coefficients.values.shape[0]
    ].to(coefficients.values.dtype)
    truncated_values = coefficients.values * survive[:, None]
    requested_scales = torch.tensor(
        (scale_count,), dtype=torch.int64, device=device
    )
    targets = sparse_haar_prefix_device_view(
        coefficients,
        requested_scales,
        maximum_edge=metric_side,
    )
    truncations = sparse_haar_prefix_device_view_from_rows(
        values=truncated_values,
        valid_counts=coefficients.valid_counts,
        ordinals=coefficients.ordinals,
        logical_row_count=coefficients.logical_row_count,
        scale_document_offsets=coefficients.scale_document_offsets,
        document_scale_counts=coefficients.document_scale_counts,
        coefficient_layout_geometry=(
            coefficients.coefficient_layout_geometry
        ),
        requested_scale_counts=requested_scales,
        channel_capacity=coefficients.channel_capacity,
        cells_per_brick=coefficients.cells_per_brick,
        maximum_edge=metric_side,
    )
    evaluation = resolve_evaluation_configuration(
        cast(Mapping[str, object], configuration["evaluation"]),
        profile="live",
        overrides={
            "device_metric_side": metric_side,
            "evidence_views": min(8, document_count),
        },
    )
    relation = evaluate_device_statistical_relation(
        targets,
        truncations,
        sample_keys=torch.tensor(sample_keys, dtype=torch.int64, device=device),
        retained_embeddings=retained_counts.reshape(1, -1),
        continuous_payload_values=(
            retained_counts.reshape(1, -1) * coefficients.values.shape[1]
        ),
        configuration=evaluation,
    )
    evidence_documents = min(int(evaluation["evidence_views"]), document_count)
    publisher = CudaDeviceEvaluationPublisher(
        device=device,
        image_shape=(
            3,
            evidence_documents,
            coefficients.channel_capacity,
            metric_side,
            metric_side,
        ),
    )
    arrivals = cast(
        DeviceEvaluationArrivals,
        publisher.publish(
            relation,
            targets,
            truncations,
            evidence_documents=evidence_documents,
            evidence_rate_indices=torch.tensor(
                (0,), dtype=torch.int64, device=device
            ),
        ),
    )
    device_report = consume_device_evaluation(
        arrivals,
        relation,
        sample_keys=sample_keys,
        rates=(maximum_retained,),
        rate_name="maximum_retained_embeddings",
        evidence_rate_indices=(0,),
        evidence_documents=evidence_documents,
        metric_side=metric_side,
        histogram_bins=int(evaluation["histogram_bins"]),
        covariance_lag_radius=int(evaluation["covariance_lag_radius"]),
        evidence_descriptor_index=int(
            evaluation["geometry_evidence_descriptor_index"]
        ),
        evidence_level_index=int(
            evaluation["geometry_evidence_level_index"]
        ),
        evidence_side=int(evaluation["evidence_side"]),
        output=output,
        checkpoint_step=0,
    )
    return {
        "sample_keys": sample_keys,
        "source_logical_rows": int(
            terminal_host_scalar(coefficients.logical_row_count)
        ),
        "retained_rows_by_document": terminal_host_values(retained_counts),
        "retained_row_minimum": int(
            terminal_host_scalar(retained_counts.min())
        ),
        "retained_row_maximum": retained_maximum,
        "every_document_below_768": retained_maximum < 768,
        "a_estimator_selected_fraction": float(
            terminal_host_scalar(
                policy.operands.a_estimator_selections.float().mean()
            )
        ),
        "field_nll_sum": float(terminal_host_scalar(route.nll_sum)),
        "field_supervised_count": int(
            terminal_host_scalar(route.supervised_count)
        ),
        "statistics_by_maximum_retained_embeddings": {
            str(maximum_retained): device_report.report[
                "statistics_by_rate"
            ][0]
        },
        "distributions_by_maximum_retained_embeddings": {
            str(maximum_retained): device_report.report[
                "measurement_relation"
            ]["distributions_by_rate"][0]
        },
        "geometry_distributions_by_maximum_retained_embeddings": {
            str(maximum_retained): device_report.report[
                "geometry_distributions_by_rate"
            ][0]
        },
        "image_controls": device_report.report["image_statistic_nulls"],
        "geometry_controls": device_report.report[
            "geometry_statistic_nulls"
        ],
        "measurement_relation": device_report.report[
            "measurement_relation"
        ],
        "evidence": device_report.evidence,
        "nfe_count": 0,
    }


def evaluate(
    configuration_path: Path,
    *,
    samples: int,
    chunk_size: int,
    representative_documents: int,
    scale_count: int,
    metric_side: int,
    device: torch.device,
) -> Path:
    configuration = load_configuration(configuration_path)
    weighting, distribution = _configured_program(configuration, device)
    sparse = sparse_multilod_sit_config_from_mapping(
        cast(Mapping[str, object], configuration["model"])
    )
    maximum_retained = cast(
        tuple[int, int], sparse.sample_weighting_count_bounds
    )[1]
    data_module = open_sparse_multilod_autoencoding_data_module(
        model_configuration=cast(
            Mapping[str, object], configuration["model"]
        ),
        data_configuration=cast(
            Mapping[str, object], configuration["data"]
        ),
        device=device,
        policy_document_capacity=max(chunk_size, representative_documents),
    )
    output = ROOT / str(
        cast(Mapping[str, object], configuration["evaluation"])[
            "output_directory"
        ]
    ) / "source_rejection_budget"
    output.mkdir(parents=True, exist_ok=True)
    distribution_report = _sample_source_and_task_distribution(
        data_module,
        weighting,
        distribution,
        sample_count=samples,
        chunk_size=chunk_size,
        scale_count=scale_count,
        seed=20260817,
        device=device,
    )
    route_report = _sample_representative_route(
        configuration,
        data_module,
        weighting,
        distribution,
        document_count=representative_documents,
        scale_count=scale_count,
        metric_side=metric_side,
        maximum_retained=maximum_retained,
        seed=20260817,
        output=output,
        device=device,
    )
    report = {
        "format": "sparse_rejection_budget_evaluation_v1",
        "configuration": str(configuration_path),
        "distribution": distribution_report,
        "pre_post_truncation": route_report,
    }
    destination = output / "report.json"
    destination.write_text(json.dumps(report, indent=2))
    return destination


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument(
        "--configuration",
        type=Path,
        default=ROOT
        / "configs"
        / "sit_sparse_multilod_humansand_budget_64_767_estimator10_10min.json",
    )
    parser.add_argument("--samples", type=int, default=10_000_000)
    parser.add_argument("--chunk-size", type=int, default=1_000_000)
    parser.add_argument("--representative-documents", type=int, default=128)
    parser.add_argument("--scale-count", type=int, default=7)
    parser.add_argument("--metric-side", type=int, default=128)
    parser.add_argument("--device", default="cuda:0")
    arguments = parser.parse_args()
    print(
        evaluate(
            arguments.configuration,
            samples=arguments.samples,
            chunk_size=arguments.chunk_size,
            representative_documents=arguments.representative_documents,
            scale_count=arguments.scale_count,
            metric_side=arguments.metric_side,
            device=torch.device(arguments.device),
        )
    )


if __name__ == "__main__":
    main()
