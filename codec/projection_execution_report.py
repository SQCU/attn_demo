"""Static execution accounting for SIT embedding and unembedding projections."""

from collections.abc import Mapping, Sequence


PAIR_SPARSE_BACKEND = "selfopt_nvfp4_paired_4of8"


def _operation(
    *,
    name: str,
    backend: str,
    rows: int,
    input_dimension: int,
    output_dimension: int,
) -> dict[str, object]:
    nominal_macs = rows * input_dimension * output_dimension
    pair_sparse = backend == PAIR_SPARSE_BACKEND
    return {
        "name": name,
        "backend": backend,
        "rows": rows,
        "input_dimension": input_dimension,
        "output_dimension": output_dimension,
        "nominal_macs": nominal_macs,
        "hardware_pair_sparse_2of4": pair_sparse,
        "support_adjusted_macs": (
            nominal_macs // 2 if pair_sparse else nominal_macs
        ),
    }


def projection_execution_report(
    model_configuration: Mapping[str, object],
    patch_dimensions: Sequence[int],
    lane_rows_by_projection: Sequence[int],
) -> dict[str, object]:
    """Count shared lane-projection arithmetic eligible for SM120 2:4 speedup.

    NVIDIA's sparse NVFP4 path retains two adjacent pairs from every four
    pairs.  It is scalar-equivalent to 2:4 support while using the hardware's
    pair-granular 4:8 encoding.  Dense, Four-Over-Six, and merely regularized
    scalar-2:4 operators are not reported as accelerated.
    """

    hidden_dimension = int(model_configuration["hidden_dim"])
    factorization = model_configuration["projection_factorization"]
    independent = model_configuration["independent_projection"]
    tied = model_configuration["tied_projection"]
    operations = []
    if factorization is None:
        backend = (
            "torch_linear"
            if independent is None and tied is None
            else str((independent if tied is None else tied)["backend"])
        )
        group_indices = (
            tuple(range(len(patch_dimensions)))
            if tied is None
            else tuple(int(value) for value in tied["group_indices"])
        )
        for group in range(max(group_indices) + 1):
            members = tuple(
                index
                for index, assigned in enumerate(group_indices)
                if assigned == group
            )
            dimension = int(patch_dimensions[members[0]])
            rows = sum(int(lane_rows_by_projection[index]) for index in members)
            operations.append(_operation(
                name=f"encoder.coefficient_group_{group}.projection",
                backend=backend,
                rows=rows,
                input_dimension=dimension,
                output_dimension=hidden_dimension,
            ))
            operations.append(_operation(
                name=f"decoder.coefficient_group_{group}.projection",
                backend=backend,
                rows=rows,
                input_dimension=hidden_dimension,
                output_dimension=dimension,
            ))
    else:
        rank = int(factorization["rank"])
        strip_backend = str(factorization["strip_backend"])
        basis_backend = str(factorization["basis_backend"])
        group_indices = tuple(
            int(value) for value in factorization["group_indices"]
        )
        for projection, (dimension, rows) in enumerate(
            zip(patch_dimensions, lane_rows_by_projection, strict=True)
        ):
            operations.append(_operation(
                name=f"encoder.coefficient_type_{projection}.strip",
                backend=strip_backend,
                rows=int(rows),
                input_dimension=int(dimension),
                output_dimension=rank,
            ))
            operations.append(_operation(
                name=f"decoder.coefficient_type_{projection}.strip",
                backend=strip_backend,
                rows=int(rows),
                input_dimension=rank,
                output_dimension=int(dimension),
            ))
        for group in range(max(group_indices) + 1):
            rows = sum(
                int(rows)
                for rows, assigned in zip(
                    lane_rows_by_projection,
                    group_indices,
                    strict=True,
                )
                if assigned == group
            )
            operations.append(_operation(
                name=f"encoder.group_{group}.basis",
                backend=basis_backend,
                rows=rows,
                input_dimension=rank,
                output_dimension=hidden_dimension,
            ))
            operations.append(_operation(
                name=f"decoder.group_{group}.basis",
                backend=basis_backend,
                rows=rows,
                input_dimension=hidden_dimension,
                output_dimension=rank,
            ))

    accelerated = tuple(
        operation
        for operation in operations
        if bool(operation["hardware_pair_sparse_2of4"])
    )
    nominal_macs = sum(int(value["nominal_macs"]) for value in operations)
    accelerated_macs = sum(
        int(value["nominal_macs"]) for value in accelerated
    )
    return {
        "projection_matmul_launches": len(operations),
        "hardware_pair_sparse_2of4_launches": len(accelerated),
        "hardware_pair_sparse_2of4_launch_fraction": (
            len(accelerated) / len(operations) if operations else 0.0
        ),
        "nominal_macs": nominal_macs,
        "hardware_pair_sparse_2of4_nominal_macs": accelerated_macs,
        "hardware_pair_sparse_2of4_nominal_mac_fraction": (
            accelerated_macs / nominal_macs if nominal_macs else 0.0
        ),
        "support_adjusted_macs": sum(
            int(value["support_adjusted_macs"]) for value in operations
        ),
        "operations": operations,
    }


__all__ = ["projection_execution_report"]
