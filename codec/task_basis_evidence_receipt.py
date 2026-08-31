"""Finite reference closure for one retained task-basis evaluation series."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from pathlib import Path
from typing import Literal, NamedTuple

import codec.task_basis_formats as task_basis_formats
from codec.literal_numeric import literal_integer, literal_real
from codec.task_basis_formats import (
    TASK_BASIS_EVALUATION_FORMAT,
    TASK_BASIS_EVALUATION_SERIES_FORMAT,
    TASK_BASIS_TRAINING_TELEMETRY_RELATION_FORMAT,
    TASK_BASIS_TRAINING_TRAJECTORY_FORMAT,
)
from codec.task_basis_selection_serialization import (
    coefficient_row_budget_from_mapping,
    coefficient_row_budget_mapping,
)
from src.data.task_basis_types import (
    UniformIntegerCoefficientRowBudgetDistribution,
)


CHECKPOINT_NAMES = ("initial", "middle", "final")


class AggregateEvidence(NamedTuple):
    references: tuple[Path, ...]
    member_names: tuple[str, ...]
    member_reports: tuple[Path, ...]


class TaskBasisArtifactReceipt(NamedTuple):
    """Literal source case, selection coordinate, and retained artifact paths."""

    source_case: str
    artifact_case: str
    publication_case: Literal["model_reconstruction"]
    selection_name: str
    coefficient_row_budget: (
        int | UniformIntegerCoefficientRowBudgetDistribution
    )
    selection_replay_seed: int
    source_identities: tuple[int, ...]
    paths: tuple[Path, ...]


class _RepresentativeArtifactReceipt(NamedTuple):
    source_identity: int
    paths: tuple[Path, ...]


def _four_times_difference_magnification(
    value: object,
    scope: str,
) -> None:
    match literal_real(value, scope):
        case 4.0:
            return
        case unsupported:
            raise ValueError(
                f"{scope} must be the declared 4x difference, not "
                f"{unsupported!r}"
            )


def quality_metric_case(
    name: str,
) -> Literal["mse", "channel_histogram_kl"]:
    match name, tuple(name.split("_")):
        case "total_coefficient_mse", _:
            return "mse"
        case _, ("error", "after", *_, "mse"):
            return "mse"
        case "coefficient_histogram_kl", _:
            return "channel_histogram_kl"
        case _, ("channel", "histogram", "kl", "after", *_):
            return "channel_histogram_kl"
        case unsupported:
            raise ValueError(
                "ordinary evaluation retained a disallowed quality metric: "
                f"{unsupported!r}"
            )


def _quality_relation_receipt(
    relation: object,
    *,
    optional: bool,
    scope: str,
) -> None:
    match relation, optional:
        case None, True:
            return
        case {
            "basis": str(),
            "retained_population_tables": list() as retained_tables,
            "tables": list() as tables,
        }, _:
            pass
        case malformed, _:
            raise TypeError(f"{scope} is malformed: {malformed!r}")
    retained_names = []
    retained_metric_cases = []
    for table in tables:
        match table:
            case {
                "name": str() as table_name,
                "axes": list(),
                "population_retained": bool() as population_retained,
                "population_row_count": population_row_count_value,
                "coordinates": list() as coordinates,
                "columns": Mapping() as columns,
                "distributions": Mapping() as distributions,
            }:
                literal_integer(
                    population_row_count_value,
                    f"{scope} table population row count",
                )
            case malformed:
                raise TypeError(
                    f"{scope} contains a malformed table: {malformed!r}"
                )
        distribution_names = tuple(str(name) for name in distributions)
        match distribution_names:
            case (_first, *_remaining):
                retained_metric_cases.extend(
                    quality_metric_case(name) for name in distribution_names
                )
            case ():
                raise ValueError(
                    f"{scope} table {table_name!r} has no quality metrics"
                )
        match (
            population_retained,
            tuple(str(name) for name in columns) == distribution_names,
            tuple(str(name) for name in columns),
            coordinates,
        ):
            case True, True, _retained_columns, _coordinates:
                retained_names.append(table_name)
            case False, False, (), []:
                pass
            case malformed:
                raise ValueError(
                    f"{scope} table {table_name!r} population materialization "
                    f"is inconsistent with its distributions: {malformed!r}"
                )
    match (
        tuple(str(name) for name in retained_tables) == tuple(retained_names),
        tuple(retained_metric_cases),
    ):
        case True, (_first, *_remaining):
            return
        case binding:
            raise ValueError(
                f"{scope} retained-table or metric closure is malformed: "
                f"{binding!r}"
            )


def _repository_reference(reference: object) -> Path:
    match reference:
        case (str() | Path()) as value:
            path = Path(value)
        case malformed:
            raise TypeError(f"evidence reference is not text: {malformed!r}")
    match (path.is_absolute(), ".." in path.parts, path.parts):
        case (False, False, (_first, *_remaining)):
            return path
        case _:
            raise ValueError(
                f"evidence reference is not repository-relative: {path}"
            )


def _presentation_reference(reference: object, root: Path) -> Path:
    path = _repository_reference(reference)
    match path.is_relative_to(root):
        case True:
            return path
        case False:
            raise ValueError(
                f"evaluation artifact {path} is outside presentation root {root}"
            )


def _mapping_paths(
    values: Mapping[str, object],
    names: Sequence[str],
) -> tuple[Path, ...]:
    match tuple(values) == tuple(names):
        case True:
            return tuple(_repository_reference(values[name]) for name in names)
        case False:
            raise ValueError(
                f"evaluation mapping keys are not {tuple(names)!r}: "
                f"{tuple(values)!r}"
            )


def _representative_artifact_receipt(
    artifact_case: str,
    representative: object,
    presentation_root: Path,
) -> _RepresentativeArtifactReceipt:
    match artifact_case, representative:
        case (
            task_basis_formats.TASK_BASIS_SOURCE_FORM_ARTIFACT_FORMAT,
            {
                "case": "source_form_representative_v1",
                "representative": str(),
                "source_identity": source_identity_value,
                "document_index": document_index_value,
                "source_form_images": Mapping() as images,
            },
        ):
            references = _mapping_paths(
                images,
                ("target", "reconstruction", "difference"),
            )
            literal_integer_fields = (
                (document_index_value, "image representative document index"),
            )
            literal_real_fields = ()
        case (
            task_basis_formats.TASK_BASIS_SOURCE_FORM_ARTIFACT_FORMAT,
            {
                "case": "source_form_representative_v1",
                "representative": str(),
                "source_identity": source_identity_value,
                "document_index": document_index_value,
                "source_form_videos": Mapping() as videos,
                "frame_count": frame_count_value,
                "frame_rate": frame_rate_value,
                "amplitude_denominator": amplitude_denominator_value,
            },
        ):
            references = _mapping_paths(
                videos,
                ("target", "reconstruction", "difference"),
            )
            literal_integer_fields = (
                (document_index_value, "video representative document index"),
                (frame_count_value, "video representative frame count"),
                (frame_rate_value, "video representative frame rate"),
            )
            literal_real_fields = (
                (
                    amplitude_denominator_value,
                    "video source-form amplitude denominator",
                ),
            )
        case (
            task_basis_formats.TASK_BASIS_SOURCE_FORM_ARTIFACT_FORMAT,
            {
                "case": "source_form_representative_v1",
                "representative": str(),
                "source_identity": source_identity_value,
                "document_index": document_index_value,
                "target_audio": str() as target_audio,
                "reconstruction_audio": str() as reconstruction_audio,
                "difference_video": str() as difference_video,
                "target_sample_rate": target_sample_rate_value,
                "reconstruction_sample_rate": reconstruction_sample_rate_value,
                "target_sample_count": target_sample_count_value,
                "reconstruction_sample_count": reconstruction_sample_count_value,
                "target_channel_count": target_channel_count_value,
                "reconstruction_channel_count": reconstruction_channel_count_value,
                "difference_video_frame_count": difference_frame_count_value,
                "difference_video_frame_rate": difference_frame_rate_value,
                "amplitude_denominator": amplitude_denominator_value,
            },
        ):
            references = (
                _repository_reference(target_audio),
                _repository_reference(reconstruction_audio),
                _repository_reference(difference_video),
            )
            literal_integer_fields = (
                (document_index_value, "audio representative document index"),
                (target_sample_rate_value, "audio target sample rate"),
                (
                    reconstruction_sample_rate_value,
                    "audio reconstruction sample rate",
                ),
                (target_sample_count_value, "audio target sample count"),
                (
                    reconstruction_sample_count_value,
                    "audio reconstruction sample count",
                ),
                (target_channel_count_value, "audio target channel count"),
                (
                    reconstruction_channel_count_value,
                    "audio reconstruction channel count",
                ),
                (
                    difference_frame_count_value,
                    "audio difference video frame count",
                ),
                (
                    difference_frame_rate_value,
                    "audio difference video frame rate",
                ),
            )
            literal_real_fields = (
                (
                    amplitude_denominator_value,
                    "audio source-form amplitude denominator",
                ),
            )
        case malformed:
            raise TypeError(
                f"unsupported representative artifact receipt: {malformed!r}"
            )
    tuple(
        literal_integer(value, scope)
        for value, scope in literal_integer_fields
    )
    tuple(
        literal_real(value, scope)
        for value, scope in literal_real_fields
    )
    return _RepresentativeArtifactReceipt(
        source_identity=literal_integer(
            source_identity_value,
            "representative source identity",
        ),
        paths=tuple(
            _presentation_reference(reference, presentation_root)
            for reference in references
        ),
    )


def task_basis_artifact_receipt(
    artifact: object,
    presentation_root: Path,
) -> TaskBasisArtifactReceipt:
    """Interpret one source-owned artifact receipt through explicit cases."""

    match artifact:
        case {
            "case": (
                task_basis_formats.TASK_BASIS_SOURCE_FORM_ARTIFACT_FORMAT
                as artifact_case
            ),
            "publication_case": "model_reconstruction" as publication_case,
            "complete_coefficient_pdf": str() as selection_name,
            "selection_replay_seed": selection_replay_seed,
            "source_form_functional": str() as source_form_functional,
            "presentation_functional": str() as presentation_functional,
            "difference_magnification": difference_magnification_value,
            "difference_law": (
                "four_times_target_minus_reconstruction_"
                "positive_red_absolute_green_negative_blue_v1"
            ),
            "representatives": list() as representatives,
            **remaining,
        }:
            coefficient_row_budget = coefficient_row_budget_from_mapping(
                remaining,
                "artifact",
            )
            if dict(remaining) != coefficient_row_budget_mapping(
                coefficient_row_budget
            ):
                raise TypeError(
                    "source-selected artifact v2 has undeclared fields: "
                    f"{remaining!r}"
                )
            _four_times_difference_magnification(
                difference_magnification_value,
                "source-form difference magnification",
            )
            match source_form_functional, presentation_functional:
                case (
                    (
                        "orthonormal_haar_2d_inverse_synthesis_"
                        "raster_amplitude"
                    ),
                    (
                        "raster_amplitude_after_orthonormal_haar_2d_"
                        "inverse_synthesis"
                    ),
                ):
                    source_case = "orthonormal_haar_2d_v1"
                case (
                    "source_assigned_canonical_dual_audio_chirplet_synthesis_v2",
                    (
                        "sampled_waveform_amplitude_after_source_assigned_"
                        "chirplet_canonical_dual"
                    ),
                ):
                    source_case = (
                        "source_assigned_complex_audio_chirplet_frame_v2"
                    )
                case (
                    (
                        "finite_product_motion_chirplet_exact_dual_"
                        "chromatic_field"
                    ),
                    "chromatic_motion_field",
                ):
                    source_case = "finite_product_motion_chirplet_r3_t1_v1"
                case (
                    (
                        "finite_product_pulse_echo_chirplet_exact_dual_"
                        "receiver_field"
                    ),
                    (
                        "slow_time_range_beam_maximum_projection_"
                        "phase_false_color"
                    ),
                ):
                    source_case = "finite_product_pulse_echo_chirplet_v1"
                case unsupported:
                    raise TypeError(
                        "unsupported source-selected functional/presentation: "
                        f"{unsupported!r}"
                    )
        case malformed:
            raise TypeError(
                f"evaluation artifact receipt is malformed: {malformed!r}"
            )
    match representatives:
        case [_first, *_remaining]:
            retained_representatives = tuple(
                _representative_artifact_receipt(
                    artifact_case,
                    representative,
                    presentation_root,
                )
                for representative in representatives
            )
            paths = tuple(
                retained_path
                for representative in retained_representatives
                for retained_path in representative.paths
            )
        case []:
            raise ValueError("evaluation artifact receipt is empty")
    return TaskBasisArtifactReceipt(
        source_case=source_case,
        artifact_case=artifact_case,
        publication_case=publication_case,
        selection_name=selection_name,
        coefficient_row_budget=coefficient_row_budget,
        selection_replay_seed=literal_integer(
            selection_replay_seed,
            "artifact selection replay seed",
        ),
        source_identities=tuple(
            representative.source_identity
            for representative in retained_representatives
        ),
        paths=paths,
    )


def _complete_representative_artifact_publication(
    publication: object,
) -> tuple[int, ...]:
    match publication:
        case {
            "status": "complete",
            "requested_source_identities": list() as requested_values,
            "published_source_identities": list() as published_values,
            "source_form_artifact_cases": [
                "model_reconstruction",
            ],
        }:
            requested = tuple(
                literal_integer(
                    value,
                    "requested representative source identity",
                )
                for value in requested_values
            )
            published = tuple(
                literal_integer(
                    value,
                    "published representative source identity",
                )
                for value in published_values
            )
        case malformed:
            raise TypeError(
                "representative artifact publication is not complete: "
                f"{malformed!r}"
            )
    match (
        requested,
        len(requested) == len(set(requested)),
        tuple(sorted(published)) == tuple(sorted(requested)),
    ):
        case (_, True, True):
            return requested
        case binding:
            raise ValueError(
                "representative artifact publication does not name one "
                f"complete identity population: {binding!r}"
            )


def _member_report_paths(
    report_path: Path,
    member_name: str,
    checkpoint: Path,
    presentation_root: Path,
    repository_root: Path,
) -> tuple[Path, ...]:
    report = json.loads((repository_root / report_path).read_text())
    match report:
        case {
            "format": str() as report_format,
            "checkpoint": str() as report_checkpoint,
            "source_member": str() as retained_member,
            "basis": str() as retained_basis,
            "outputs": list() as outputs,
        }:
            pass
        case malformed:
            raise TypeError(f"member evaluation report is malformed: {malformed!r}")
    match report_format == TASK_BASIS_EVALUATION_FORMAT:
        case True:
            pass
        case False:
            raise ValueError(
                f"unsupported member evaluation format {report_format!r}"
            )
    match (
        _repository_reference(report_checkpoint) == checkpoint,
        retained_member == member_name,
    ):
        case (True, True):
            pass
        case binding:
            raise ValueError(
                f"member evaluation report is not checkpoint/member bound: {binding!r}"
            )
    retained = [report_path]
    artifact_receipt_count = 0
    for output in outputs:
        match output:
            case {
                "complete_coefficient_pdf": str() as complete_pdf,
                "selection_replay_seed": selection_replay_seed_value,
                "task_relation": task_relation,
                "secondary_synthesis_relation": secondary_relation,
                "representative_artifact_publication": publication,
                "artifacts": list() as artifacts,
            } as retained_output:
                coefficient_row_budget = coefficient_row_budget_from_mapping(
                    retained_output,
                    "evaluation",
                )
                selection_replay_seed = literal_integer(
                    selection_replay_seed_value,
                    "evaluation selection replay seed",
                )
                requested_source_identities = (
                    _complete_representative_artifact_publication(
                        publication
                    )
                )
                _quality_relation_receipt(
                    task_relation,
                    optional=False,
                    scope="ordinary checkpoint task relation",
                )
                _quality_relation_receipt(
                    secondary_relation,
                    optional=True,
                    scope="ordinary checkpoint secondary synthesis relation",
                )
                match (
                    "coefficient_autoembedding_relation" in retained_output,
                    "coefficient_autoembedding_density" in retained_output,
                ):
                    case False, False:
                        pass
                    case forbidden:
                        raise ValueError(
                            "ordinary checkpoint output retained standalone "
                            f"autoembedding fields: {forbidden!r}"
                        )
            case malformed:
                raise TypeError(
                    f"member evaluation output is malformed: {malformed!r}"
                )
        artifact_publications = []
        for artifact in artifacts:
            receipt = task_basis_artifact_receipt(
                artifact,
                presentation_root,
            )
            match (
                receipt.selection_name == complete_pdf,
                receipt.coefficient_row_budget == coefficient_row_budget,
                receipt.selection_replay_seed == selection_replay_seed,
                receipt.source_case == retained_basis,
                receipt.source_identities,
                receipt.paths,
            ):
                case (
                    True,
                    True,
                    True,
                    True,
                    (source_identity,),
                    (_first, *_remaining),
                ):
                    artifact_receipt_count += 1
                    artifact_publications.append(
                        (
                            source_identity,
                            receipt.publication_case,
                        )
                    )
                case binding:
                    raise ValueError(
                        "representative artifact receipt is not singular, is "
                        f"empty, or is not selection bound: {binding!r}"
                    )
            retained.extend(receipt.paths)
        required_artifact_publications = tuple(
            (source_identity, artifact_case)
            for source_identity in requested_source_identities
            for artifact_case in ("model_reconstruction",)
        )
        match tuple(sorted(artifact_publications)) == tuple(
            sorted(required_artifact_publications)
        ):
            case True:
                pass
            case False:
                raise ValueError(
                    "member evaluation output does not close every requested "
                    "model-reconstruction publication: "
                    f"retained {artifact_publications!r}, required "
                    f"{required_artifact_publications!r}"
                )
    match artifact_receipt_count > 0:
        case True:
            return tuple(retained)
        case False:
            raise ValueError(
                f"member report {report_path} contains no representative artifacts"
            )


def _aggregate_report_paths(
    aggregate_path: Path,
    checkpoint: Path,
    presentation_root: Path,
    repository_root: Path,
) -> AggregateEvidence:
    aggregate = json.loads((repository_root / aggregate_path).read_text())
    match aggregate:
        case {
            "format": str() as report_format,
            "checkpoint": str() as report_checkpoint,
            "source_member_names": list() as member_names,
            "member_reports": Mapping() as member_reports,
        }:
            pass
        case malformed:
            raise TypeError(f"aggregate evaluation report is malformed: {malformed!r}")
    match report_format == TASK_BASIS_EVALUATION_FORMAT:
        case True:
            pass
        case False:
            raise ValueError(
                f"unsupported aggregate evaluation format {report_format!r}"
            )
    names = tuple(str(name) for name in member_names)
    match (
        _repository_reference(report_checkpoint) == checkpoint,
        tuple(str(name) for name in member_reports) == names,
        names,
    ):
        case (True, True, (_first, *_remaining)):
            pass
        case binding:
            raise ValueError(
                f"aggregate report is not checkpoint/member bound: {binding!r}"
            )
    retained = [aggregate_path]
    retained_member_reports = []
    for member_name in names:
        member_report = _presentation_reference(
            member_reports[member_name],
            presentation_root,
        )
        retained_member_reports.append(member_report)
        retained.extend(
            _member_report_paths(
                member_report,
                member_name,
                checkpoint,
                presentation_root,
                repository_root,
            )
        )
    return AggregateEvidence(
        tuple(retained),
        names,
        tuple(retained_member_reports),
    )


def _trajectory_quality_series(
    series_values: list[object],
    metric_case: Literal["mse", "channel_histogram_kl"],
    member_names: tuple[str, ...],
) -> None:
    retained_relations = []
    for series in series_values:
        match series:
            case {
                "relation": str() as relation,
                "table": str(),
                "complete_coefficient_pdf": str(),
                "selection_replay_seed": selection_replay_seed_value,
                "metric": str() as metric,
                "training_seconds": list() as training_seconds,
                "mean": list() as means,
                "variance": list() as variances,
            } as retained_series:
                coefficient_row_budget_from_mapping(
                    retained_series,
                    "trajectory",
                )
                literal_integer(
                    selection_replay_seed_value,
                    "trajectory selection replay seed",
                )
            case malformed:
                raise TypeError(
                    f"training {metric_case} series is malformed: {malformed!r}"
                )
        match (
            quality_metric_case(metric) == metric_case,
            len(training_seconds) == len(means) == len(variances),
        ):
            case True, True:
                retained_relations.append(relation)
            case malformed:
                raise ValueError(
                    f"training {metric_case} series has the wrong metric or "
                    f"coordinate extent: {malformed!r}"
                )
    covered_members = frozenset(
        relation.partition(".")[0] for relation in retained_relations
    )
    expected_members = frozenset(member_names)
    match covered_members == expected_members:
        case True:
            return
        case False:
            raise ValueError(
                f"training {metric_case} series do not cover every member: "
                f"{covered_members!r} versus {expected_members!r}"
            )


def _training_overview_series(series_values: list[object]) -> None:
    retained_names = []
    for series in series_values:
        match series:
            case {
                "name": str() as name,
                "training_seconds": list() as training_seconds,
                "mean": list() as means,
                "variance": None,
            }:
                pass
            case malformed:
                raise TypeError(
                    f"training overview series is malformed: {malformed!r}"
                )
        match len(training_seconds) == len(means):
            case True:
                retained_names.append(name)
            case False:
                raise ValueError(
                    f"training overview series {name!r} has unequal coordinate "
                    "and value extents"
                )
    expected_names = (
        "documents_per_second",
        "loss",
        "d_loss_d_second",
    )
    match tuple(retained_names) == expected_names:
        case True:
            return
        case False:
            raise ValueError(
                f"training overview columns are not {expected_names!r}: "
                f"{tuple(retained_names)!r}"
            )


def _trajectory_paths(
    trajectory_path: Path,
    report_paths: tuple[Path, ...],
    member_names: tuple[str, ...],
    presentation_root: Path,
    telemetry_path: Path,
    repository_root: Path,
) -> tuple[Path, ...]:
    trajectory = json.loads((repository_root / trajectory_path).read_text())
    match trajectory:
        case {
            "format": str() as trajectory_format,
            "reports": list() as retained_reports,
            "mse_series": list() as mse_series,
            "channel_histogram_kl_series": list() as histogram_series,
            "figures": [
                str() as mse_figure,
                str() as histogram_figure,
            ] as figures,
            "training_telemetry_relation": str() as telemetry_relation,
        }:
            pass
        case malformed:
            raise TypeError(f"training trajectory is malformed: {malformed!r}")
    match trajectory_format == TASK_BASIS_TRAINING_TRAJECTORY_FORMAT:
        case True:
            pass
        case False:
            raise ValueError(
                f"unsupported training trajectory format {trajectory_format!r}"
            )
    _trajectory_quality_series(
        mse_series,
        "mse",
        member_names,
    )
    _trajectory_quality_series(
        histogram_series,
        "channel_histogram_kl",
        member_names,
    )
    match (
        tuple(_repository_reference(path) for path in retained_reports)
        == report_paths,
        Path(mse_figure).name == "mse_over_training.png",
        Path(histogram_figure).name
        == "channel_histogram_kl_generalization_over_training.png",
    ):
        case True, True, True:
            pass
        case binding:
            raise ValueError(
                f"training trajectory references are not closed: {binding!r}"
            )
    relation_path = _presentation_reference(
        telemetry_relation,
        presentation_root,
    )
    relation = json.loads((repository_root / relation_path).read_text())
    match relation:
        case {
            "format": str() as relation_format,
            "status": "complete",
            "telemetry": str() as retained_telemetry,
            "series": list() as overview_series,
            "figures": [str() as overview_figure],
            "overview_figure": str() as retained_overview,
        }:
            pass
        case malformed:
            raise TypeError(
                f"complete training telemetry relation is malformed: {malformed!r}"
            )
    match relation_format == TASK_BASIS_TRAINING_TELEMETRY_RELATION_FORMAT:
        case True:
            pass
        case False:
            raise ValueError(
                "unsupported training telemetry relation format "
                f"{relation_format!r}"
            )
    _training_overview_series(overview_series)
    match (
        _repository_reference(retained_telemetry) == telemetry_path,
        overview_figure == retained_overview,
    ):
        case (True, True):
            pass
        case binding:
            raise ValueError(
                f"training telemetry relation is not closed: {binding!r}"
            )
    return (
        trajectory_path,
        *(
            _presentation_reference(reference, presentation_root)
            for reference in figures
        ),
        relation_path,
        _presentation_reference(overview_figure, presentation_root),
    )


def task_basis_evidence_references(
    evaluation_series_path: str | Path,
    presentation_root: str | Path,
    checkpoint_directory: str | Path,
    telemetry_path: str | Path,
    repository_root: str | Path,
) -> tuple[Path, ...]:
    """Return the exact current-run files named by the evaluation schema."""

    root = Path(repository_root)
    presentation = _repository_reference(presentation_root)
    checkpoints_root = _repository_reference(checkpoint_directory)
    telemetry = _repository_reference(telemetry_path)
    series_path = _presentation_reference(evaluation_series_path, presentation)
    series = json.loads((root / series_path).read_text())
    match series:
        case {
            "format": str() as format_name,
            "status": "complete",
            "checkpoints": Mapping() as checkpoint_mapping,
            "reports": Mapping() as report_mapping,
            "training_trajectory": str() as trajectory_reference,
        }:
            pass
        case malformed:
            raise TypeError(f"evaluation series is malformed: {malformed!r}")
    match format_name == TASK_BASIS_EVALUATION_SERIES_FORMAT:
        case True:
            pass
        case False:
            raise ValueError(f"unsupported evaluation series format {format_name!r}")
    checkpoints = _mapping_paths(checkpoint_mapping, CHECKPOINT_NAMES)
    expected_checkpoints = tuple(
        checkpoints_root / f"{name}.pt" for name in CHECKPOINT_NAMES
    )
    match checkpoints == expected_checkpoints:
        case True:
            pass
        case False:
            raise ValueError(
                f"evaluation checkpoints do not equal {expected_checkpoints!r}"
            )
    reports = tuple(
        _presentation_reference(path, presentation)
        for path in _mapping_paths(report_mapping, CHECKPOINT_NAMES)
    )
    retained = [series_path, telemetry, *checkpoints]
    aggregate_evidence = []
    for aggregate, checkpoint in zip(reports, checkpoints, strict=True):
        aggregate_evidence.append(
            _aggregate_report_paths(
                aggregate,
                checkpoint,
                presentation,
                root,
            )
        )
    match tuple(evidence.member_names for evidence in aggregate_evidence):
        case (first_members, *remaining_members):
            match all(members == first_members for members in remaining_members):
                case True:
                    member_names = first_members
                case False:
                    raise ValueError(
                        "initial/middle/final aggregate member sets differ"
                    )
        case ():
            raise ValueError("evaluation series contains no aggregate reports")
    for evidence in aggregate_evidence:
        retained.extend(evidence.references)
    trajectory = _presentation_reference(trajectory_reference, presentation)
    retained.extend(
        _trajectory_paths(
            trajectory,
            reports,
            member_names,
            presentation,
            telemetry,
            root,
        )
    )
    return tuple(dict.fromkeys(retained))


__all__ = [
    "TaskBasisArtifactReceipt",
    "task_basis_artifact_receipt",
    "task_basis_evidence_references",
]
