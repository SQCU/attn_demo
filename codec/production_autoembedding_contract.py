"""Content-addressed authority for one production-autoembedding observation."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
from pathlib import PurePosixPath
from typing import NamedTuple

from codec.literal_numeric import literal_integer
from codec.sit_configuration_io import merge_configuration
from codec.task_basis_presentation import task_basis_policy_for_step
from src.data import production_autoembedding_schema as auto_schema
from src.data.task_basis_cover_schedule import (
    task_basis_source_identity_for_visit,
)
from src.data.task_basis_source_case import (
    task_basis_source_case_name,
    task_basis_source_members_from_mapping,
)


PRODUCTION_AUTOEMBEDDING_SOURCE_CASES = frozenset(
    {
        "complete_complex_audio_chirplet_frame_v1",
        "orthonormal_haar_2d_v1",
        "finite_product_motion_chirplet_r3_t1_v1",
        "finite_product_pulse_echo_chirplet_v1",
    }
)

_COEFFICIENT_DOCUMENT_METRICS = (
    "complete_coefficient_rows",
    "retained_coefficient_rows",
    "reconstruction_coefficient_rows",
    "matched_coefficient_rows",
    "missed_coefficient_rows",
    "invented_coefficient_rows",
    "support_recall",
    "support_precision",
    "matched_coefficient_mse",
    "policy_rejection_coefficient_mse",
    "conditioning_reconstruction_coefficient_mse_per_retained_scalar",
    "conditioning_reconstruction_coefficient_mse",
    "total_coefficient_mse",
    "population_normalized_total_coefficient_mse",
    "policy_conditioning_reconstruction_error_cross_term",
)

_COEFFICIENT_UNION_METRICS = (
    "target_present",
    "reconstruction_present",
    "squared_error",
)

_FINITE_PRODUCT_TIME_METRICS = (
    "autoencoding_coefficient_mse",
    "support_recall",
    "support_precision",
    "coefficient_histogram_kl",
)


class SerializedMetricTableEvidenceSchema(NamedTuple):
    """Exact serialized identity of one source-owned metric table."""

    name: str
    axes: tuple[str, ...]
    metric_names: tuple[str, ...]
    population_retained: bool


class SerializedMetricRelationEvidenceSchema(NamedTuple):
    """Exact retained shape of one source-owned metric relation."""

    basis: str
    retained_tables: tuple[str, ...]
    tables: tuple[SerializedMetricTableEvidenceSchema, ...]


class ProductionAutoembeddingSourceEvidenceSchema(NamedTuple):
    """Literal evidence identities selected by one configured source case."""

    artifact_case: str
    task_relation: SerializedMetricRelationEvidenceSchema
    secondary_relation: SerializedMetricRelationEvidenceSchema
    secondary_headlines: tuple[
        tuple[str, str, str],
        tuple[str, str, str],
    ]


def production_autoembedding_member_name(value: object) -> str:
    """Retain one portable artifact-directory component as a member name."""

    match value:
        case str() as name:
            path = PurePosixPath(name)
        case malformed:
            raise TypeError(
                "production-autoembedding member name is not text: "
                f"{malformed!r}"
            )
    match path.is_absolute(), path.parts:
        case False, (component,):
            match component:
                case "." | "..":
                    pass
                case _:
                    match component == name:
                        case True:
                            return name
                        case False:
                            pass
        case _:
            pass
    raise ValueError(
        "production-autoembedding member name is not one literal portable "
        f"path component: {name!r}"
    )


def _metric_table_schema(
    name: str,
    axes: tuple[str, ...],
    metric_names: tuple[str, ...],
    population_retained: bool,
) -> SerializedMetricTableEvidenceSchema:
    return SerializedMetricTableEvidenceSchema(
        name,
        axes,
        metric_names,
        population_retained,
    )


def _upper_triangle_metric_names(
    prefix: str,
    coordinate_names: tuple[str, ...],
) -> tuple[str, ...]:
    return tuple(
        f"{prefix}_{coordinate_names[left]}_{coordinate_names[right]}"
        for left in range(len(coordinate_names))
        for right in range(left, len(coordinate_names))
    )


def _finite_product_task_relation_schema(
    basis: str,
    address_names: tuple[str, ...],
    temporal_axis_names: tuple[str, ...],
) -> SerializedMetricRelationEvidenceSchema:
    return SerializedMetricRelationEvidenceSchema(
        basis=basis,
        retained_tables=(
            "document",
            "coefficient_time",
            "coefficient_error_covariance",
            "coefficient_component_histogram",
        ),
        tables=(
            _metric_table_schema(
                "document",
                ("source_identity",),
                _COEFFICIENT_DOCUMENT_METRICS,
                True,
            ),
            _metric_table_schema(
                "coefficient_error_covariance",
                ("source_identity",),
                _upper_triangle_metric_names(
                    "coefficient_error_covariance",
                    address_names,
                ),
                True,
            ),
            _metric_table_schema(
                "coefficient_component_histogram",
                ("source_identity", "scalar_lane"),
                ("coefficient_histogram_kl",),
                True,
            ),
            _metric_table_schema(
                "coefficient_union",
                (
                    "source_identity",
                    "causal_root_span_position",
                )
                + address_names,
                _COEFFICIENT_UNION_METRICS,
                False,
            ),
            _metric_table_schema(
                "coefficient_time",
                ("source_identity",) + temporal_axis_names,
                _FINITE_PRODUCT_TIME_METRICS,
                True,
            ),
        ),
    )


def _field_secondary_relation_schema(
    basis: str,
    temporal_axis_names: tuple[str, ...],
    support_axis_names: tuple[str, ...],
) -> SerializedMetricRelationEvidenceSchema:
    amplitude_metric = f"error_after_{basis}_mse"
    color_metric = f"channel_histogram_kl_after_{basis}"
    retained_tables = (
        "secondary_document",
        "secondary_field_time",
        "secondary_channel_histogram_time",
    )
    return SerializedMetricRelationEvidenceSchema(
        basis=basis,
        retained_tables=retained_tables,
        tables=(
            _metric_table_schema(
                "secondary_document",
                ("source_identity",),
                (amplitude_metric,),
                True,
            ),
            _metric_table_schema(
                "secondary_field_time",
                ("source_identity",) + temporal_axis_names,
                (amplitude_metric, color_metric)
                + _upper_triangle_metric_names(
                    "spatial_error_covariance",
                    support_axis_names,
                ),
                True,
            ),
            _metric_table_schema(
                "secondary_channel_histogram_time",
                ("source_identity",)
                + temporal_axis_names
                + ("channel",),
                (color_metric,),
                True,
            ),
        ),
    )


def production_autoembedding_source_evidence_schema(
    source_case: str,
) -> ProductionAutoembeddingSourceEvidenceSchema:
    """Return reporting identities without inspecting rows or artifact fields."""

    match source_case:
        case "complete_complex_audio_chirplet_frame_v1":
            return ProductionAutoembeddingSourceEvidenceSchema(
                artifact_case="audio_chirplet_source_form_artifacts_v1",
                task_relation=SerializedMetricRelationEvidenceSchema(
                    basis=source_case,
                    retained_tables=(
                        "document",
                        "codec_donor_rate",
                        "epsilon_rate_observation",
                        "coefficient_time",
                        "coefficient_component_histogram",
                        "coefficient_error_covariance",
                    ),
                    tables=(
                        _metric_table_schema(
                            "document",
                            (
                                "source_identity",
                                "duration_index",
                                "artifact_id",
                                "media_start_sample",
                            ),
                            _COEFFICIENT_DOCUMENT_METRICS
                            + (
                                "conditioning_reconstruction_relative_squared_error",
                                "conditioning_coefficient_rows_per_second",
                                "conditioning_coefficient_scalars_per_second",
                            ),
                            True,
                        ),
                        _metric_table_schema(
                            "codec_donor_rate",
                            ("source_identity",),
                            (
                                "policy_coefficient_row_budget",
                                "achieved_conditioning_coefficient_rows",
                                "mandatory_coefficient_row_floor",
                                "donor_comparator_coefficient_rows",
                                "opus_encoded_bytes",
                                "opus_configured_bits_per_second",
                                "opus_actual_bits_per_second",
                                "zero_reconstruction_coefficient_distortion",
                                "opus_coefficient_distortion",
                                "opus_positive_coefficient_distortion_reduction",
                            ),
                            True,
                        ),
                        _metric_table_schema(
                            "epsilon_rate_observation",
                            ("source_identity",),
                            (
                                "observed_log_critical_epsilon",
                                "achieved_intrinsic_coefficient_rows",
                            ),
                            True,
                        ),
                        _metric_table_schema(
                            "coefficient_time",
                            ("source_identity", "time_bin_24hz"),
                            (
                                "autoencoding_coefficient_mse",
                                "coefficient_histogram_kl",
                                "coefficient_error_energy",
                                "support_recall",
                                "support_precision",
                                "target_rows",
                                "reconstruction_rows",
                            ),
                            True,
                        ),
                        _metric_table_schema(
                            "coefficient_component_histogram",
                            ("source_identity", "channel", "complex_part"),
                            ("coefficient_histogram_kl",),
                            True,
                        ),
                        _metric_table_schema(
                            "coefficient_error_covariance",
                            ("source_identity",),
                            _upper_triangle_metric_names(
                                "coefficient_error_covariance",
                                (
                                    "window_family",
                                    "time",
                                    "signed_frequency",
                                    "chirp_rate",
                                ),
                            ),
                            True,
                        ),
                        _metric_table_schema(
                            "coefficient_union",
                            (
                                "source_identity",
                                "causal_root_span_position",
                                "window_family",
                                "window_ordinal",
                                "signed_frequency",
                                "chirp_rate_index",
                            ),
                            _COEFFICIENT_UNION_METRICS,
                            False,
                        ),
                    ),
                ),
                secondary_relation=SerializedMetricRelationEvidenceSchema(
                    basis="canonical_dual_audio_chirplet_synthesis",
                    retained_tables=(
                        "secondary_document",
                        "secondary_mel_time",
                    ),
                    tables=(
                        _metric_table_schema(
                            "secondary_document",
                            ("source_identity",),
                            (
                                "error_after_complete_chirplet_canonical_dual_mse",
                                "complete_chirplet_canonical_dual_target_amplitude_power",
                                "error_after_complete_chirplet_canonical_dual_normalized_mse",
                                "error_after_complete_chirplet_canonical_dual_snr_db",
                                "log_mel_spectrogram_mse",
                                "mel_spectral_convergence",
                                "mel_energy_symmetric_kl",
                            ),
                            True,
                        ),
                        _metric_table_schema(
                            "secondary_mel_time",
                            (
                                "source_identity",
                                "mel_frame_center_nanoseconds",
                            ),
                            (
                                "log_mel_spectrogram_mse",
                                "mel_energy_symmetric_kl",
                            ),
                            True,
                        ),
                    ),
                ),
                secondary_headlines=(
                    (
                        "synthesis normalized MSE",
                        "secondary_document",
                        "error_after_complete_chirplet_canonical_dual_normalized_mse",
                    ),
                    (
                        "mel energy symmetric KL",
                        "secondary_document",
                        "mel_energy_symmetric_kl",
                    ),
                ),
            )
        case "orthonormal_haar_2d_v1":
            return ProductionAutoembeddingSourceEvidenceSchema(
                artifact_case="haar_task_basis_source_form_artifacts_v1",
                task_relation=SerializedMetricRelationEvidenceSchema(
                    basis=source_case,
                    retained_tables=(
                        "document",
                        "coefficient_error_covariance",
                        "coefficient_component_histogram",
                    ),
                    tables=(
                        _metric_table_schema(
                            "document",
                            ("source_identity",),
                            _COEFFICIENT_DOCUMENT_METRICS,
                            True,
                        ),
                        _metric_table_schema(
                            "coefficient_error_covariance",
                            ("source_identity",),
                            _upper_triangle_metric_names(
                                "coefficient_error_covariance",
                                (
                                    "basis_round",
                                    "row",
                                    "column",
                                    "orientation",
                                ),
                            ),
                            True,
                        ),
                        _metric_table_schema(
                            "coefficient_component_histogram",
                            ("source_identity", "channel"),
                            ("coefficient_histogram_kl",),
                            True,
                        ),
                        _metric_table_schema(
                            "coefficient_union",
                            (
                                "source_identity",
                                "basis_round",
                                "row_ordinal",
                                "column_ordinal",
                                "orientation",
                            ),
                            _COEFFICIENT_UNION_METRICS,
                            False,
                        ),
                    ),
                ),
                secondary_relation=_field_secondary_relation_schema(
                    "orthonormal_haar_2d_inverse_synthesis_raster_amplitude",
                    (),
                    ("vertical", "horizontal"),
                ),
                secondary_headlines=(
                    (
                        "synthesis field MSE",
                        "secondary_document",
                        "error_after_orthonormal_haar_2d_inverse_synthesis_"
                        "raster_amplitude_mse",
                    ),
                    (
                        "channel histogram KL",
                        "secondary_field_time",
                        "channel_histogram_kl_after_orthonormal_haar_2d_"
                        "inverse_synthesis_raster_amplitude",
                    ),
                ),
            )
        case "finite_product_motion_chirplet_r3_t1_v1":
            return ProductionAutoembeddingSourceEvidenceSchema(
                artifact_case="motion_chirplet_source_form_artifacts_v1",
                task_relation=_finite_product_task_relation_schema(
                    source_case,
                    (
                        "block_ordinal",
                        "time_frequency",
                        "vertical_frequency",
                        "horizontal_frequency",
                        "time_chirp_rate_q16",
                        "vertical_chirp_rate_q16",
                        "horizontal_chirp_rate_q16",
                    ),
                    ("time_frame",),
                ),
                secondary_relation=_field_secondary_relation_schema(
                    "finite_product_motion_chirplet_exact_dual_chromatic_field",
                    ("time_frame",),
                    ("vertical", "horizontal"),
                ),
                secondary_headlines=(
                    (
                        "synthesis field MSE",
                        "secondary_document",
                        "error_after_finite_product_motion_chirplet_exact_dual_"
                        "chromatic_field_mse",
                    ),
                    (
                        "channel histogram KL",
                        "secondary_field_time",
                        "channel_histogram_kl_after_finite_product_motion_"
                        "chirplet_exact_dual_chromatic_field",
                    ),
                ),
            )
        case "finite_product_pulse_echo_chirplet_v1":
            return ProductionAutoembeddingSourceEvidenceSchema(
                artifact_case="pulse_echo_chirplet_source_form_artifacts_v1",
                task_relation=_finite_product_task_relation_schema(
                    source_case,
                    (
                        "block_ordinal",
                        "slow_frequency",
                        "fast_frequency",
                        "elevation_frequency",
                        "azimuth_frequency",
                        "slow_chirp_rate_q16",
                        "fast_chirp_rate_q16",
                        "elevation_chirp_rate_q16",
                        "azimuth_chirp_rate_q16",
                    ),
                    ("slow_time_sample", "fast_time_sample"),
                ),
                secondary_relation=_field_secondary_relation_schema(
                    "finite_product_pulse_echo_chirplet_exact_dual_receiver_field",
                    ("slow_time_sample", "fast_time_sample"),
                    ("elevation", "azimuth"),
                ),
                secondary_headlines=(
                    (
                        "synthesis field MSE",
                        "secondary_document",
                        "error_after_finite_product_pulse_echo_chirplet_exact_"
                        "dual_receiver_field_mse",
                    ),
                    (
                        "channel histogram KL",
                        "secondary_field_time",
                        "channel_histogram_kl_after_finite_product_pulse_echo_"
                        "chirplet_exact_dual_receiver_field",
                    ),
                ),
            )
        case unsupported:
            raise TypeError(
                "unsupported production-autoembedding source case "
                f"{unsupported!r}"
            )


def _dataset_service_member_overlay(value: object) -> dict[str, object]:
    match value:
        case {
            "source": {
                "discovery": {
                    "seed_endpoints": list() as source_endpoints,
                    **discovery_extra,
                },
                "rate_authority": {
                    "donor_discovery": {
                        "seed_endpoints": list() as donor_endpoints,
                        **donor_extra,
                    },
                    **rate_extra,
                },
                **source_extra,
            },
            **member_extra,
        }:
            extras = (
                tuple(discovery_extra),
                tuple(donor_extra),
                tuple(rate_extra),
                tuple(source_extra),
                tuple(member_extra),
            )
        case malformed:
            raise TypeError(
                "dataset-service deployment member is malformed: "
                f"{malformed!r}"
            )
    endpoint_types = tuple(
        type(endpoint) is str
        for endpoint in (*source_endpoints, *donor_endpoints)
    )
    match extras, all(endpoint_types):
        case ((), (), (), (), ()), True:
            return {
                "source": {
                    "discovery": {
                        "seed_endpoints": list(source_endpoints),
                    },
                    "rate_authority": {
                        "donor_discovery": {
                            "seed_endpoints": list(donor_endpoints),
                        }
                    },
                }
            }
        case malformed:
            raise ValueError(
                "dataset-service deployment may alter only endpoint leaves: "
                f"{malformed!r}"
            )


def dataset_service_runtime_configuration(
    configuration: Mapping[str, object],
    deployment: Mapping[str, object],
) -> dict[str, object]:
    """Apply only source and donor discovery endpoints to a training contract."""

    match deployment:
        case {
            "task_basis_source_members": Mapping() as members,
            **extra,
        }:
            pass
        case malformed:
            raise TypeError(
                f"dataset-service deployment is malformed: {malformed!r}"
            )
    match tuple(extra):
        case ():
            pass
        case malformed:
            raise ValueError(
                "dataset-service deployment has non-service authority: "
                f"{malformed!r}"
            )
    configured_members = configuration["task_basis_source_members"]
    runtime = dict(configuration)
    for member_name, member_overlay in members.items():
        match member_name in configured_members:
            case True:
                runtime = merge_configuration(
                    runtime,
                    {
                        "task_basis_source_members": {
                            member_name: _dataset_service_member_overlay(
                                member_overlay
                            )
                        }
                    },
                )
            case False:
                raise KeyError(
                    "dataset-service deployment names an absent member: "
                    f"{member_name!r}"
                )
    return runtime


def production_autoembedding_contract(
    configuration: Mapping[str, object],
    deployment_reference: str,
    deployment: Mapping[str, object],
) -> dict[str, object]:
    """Bind one orderless representative per configured source case."""

    match configuration:
        case {
            "production_autoembedding": {
                "runtime_deployment": str() as retained_deployment,
                "input_relation": "training_policy_selected_coefficient_rows",
                "policy_step": policy_step_value,
                "representative_visit_ordinal": visit_ordinal_value,
                "density": {
                    "name": auto_schema.PRODUCTION_AUTOEMBEDDING_DENSITY_NAME,
                },
            },
            "training": Mapping() as training,
            "population": {"training": Mapping() as population},
        }:
            pass
        case malformed:
            raise TypeError(
                "production-autoembedding configuration is malformed: "
                f"{malformed!r}"
            )
    policy_step = literal_integer(
        policy_step_value,
        "production-autoembedding policy step",
    )
    visit_ordinal = literal_integer(
        visit_ordinal_value,
        "production-autoembedding representative visit ordinal",
    )
    match retained_deployment == deployment_reference:
        case True:
            pass
        case False:
            raise ValueError(
                "production-autoembedding deployment reference shifted: "
                f"{retained_deployment!r} != {deployment_reference!r}"
            )
    dataset_service_runtime_configuration(configuration, deployment)
    members = task_basis_source_members_from_mapping(configuration)
    source_cases = tuple(
        task_basis_source_case_name(member.source_case)
        for member in members
    )
    match (
        len(members),
        len(frozenset(source_cases)),
        frozenset(source_cases) == PRODUCTION_AUTOEMBEDDING_SOURCE_CASES,
    ):
        case 4, 4, True:
            pass
        case malformed:
            raise ValueError(
                "production autoembedding requires exactly one member from "
                "each source case: "
                f"{malformed!r}"
            )
    retained_members = {
        production_autoembedding_member_name(member.name): {
            "source_case": task_basis_source_case_name(member.source_case),
            "source_identity": task_basis_source_identity_for_visit(
                population,
                member.name,
                visit_ordinal,
            )
        }
        for member in members
    }
    policy = task_basis_policy_for_step(training, policy_step)
    return {
        "input_relation": "training_policy_selected_coefficient_rows",
        "policy_step": policy_step,
        "representative_visit_ordinal": visit_ordinal,
        "representatives": retained_members,
        "policy": {
            "name": policy.name,
            "critical_epsilon": policy.critical_epsilon,
            "child_logit_tail_mass": policy.child_logit_tail_mass,
        },
        "density": {
            "name": auto_schema.PRODUCTION_AUTOEMBEDDING_DENSITY_NAME,
            "coefficient_normalization": (
                auto_schema.PRODUCTION_AUTOEMBEDDING_NORMALIZATION_LAW
            ),
            "bin_count": auto_schema.PRODUCTION_AUTOEMBEDDING_DENSITY_BIN_COUNT,
            "minimum": auto_schema.PRODUCTION_AUTOEMBEDDING_DENSITY_MINIMUM,
            "maximum": auto_schema.PRODUCTION_AUTOEMBEDDING_DENSITY_MAXIMUM,
        },
        "runtime_deployment": {
            "reference": deployment_reference,
            "configuration": dict(deployment),
        },
    }


def production_autoembedding_contract_sha256(
    contract: Mapping[str, object],
) -> str:
    payload = json.dumps(
        contract,
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return hashlib.sha256(payload).hexdigest()


__all__ = [
    "PRODUCTION_AUTOEMBEDDING_SOURCE_CASES",
    "ProductionAutoembeddingSourceEvidenceSchema",
    "SerializedMetricRelationEvidenceSchema",
    "SerializedMetricTableEvidenceSchema",
    "dataset_service_runtime_configuration",
    "production_autoembedding_contract",
    "production_autoembedding_contract_sha256",
    "production_autoembedding_member_name",
    "production_autoembedding_source_evidence_schema",
]
