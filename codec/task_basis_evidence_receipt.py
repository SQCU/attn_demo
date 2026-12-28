"""Finite reference closure for one retained task-basis evaluation series."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal, NamedTuple

import codec.task_basis_formats as task_basis_formats
from codec.literal_numeric import (
    literal_fields,
    literal_integer,
    literal_mapping,
    literal_real,
)
from codec.repository_paths import repository_reference
from codec.task_basis_evaluation_reports import (
    EVALUATION_SERIES_CHECKPOINT_NAMES,
    EvaluationAggregateReport,
    QualityMetricCase,
    QualityRelationReport,
    RepresentativeArtifactPublicationReport,
    load_evaluation_aggregate_report,
    load_evaluation_member_report,
    quality_metric_case,
)
from codec.task_basis_formats import (
    DifferenceColor,
    IMAGE_DIFFERENCE_COLOR,
    TASK_BASIS_EVALUATION_SERIES_FORMAT,
    TASK_BASIS_TRAINING_TELEMETRY_RELATION_FORMAT,
    TASK_BASIS_TRAINING_TRAJECTORY_FORMAT,
    TEMPORAL_DIFFERENCE_COLOR,
)
from codec.task_basis_selection_serialization import (
    budget_from_value,
    pdf_from_value,
)
from codec.text_terminal_evaluation import (
    TextTerminalMetricsReceipt,
    text_terminal_metrics_receipt,
)
from src.data.task_basis_types import (
    Budget,
    PDF,
    Selection,
)
from src.literal_json import literal_json_loads


class _QualityColumn(NamedTuple):
    table: str
    metric: str
    metric_case: QualityMetricCase


class _TrajectoryMetricIdentity(NamedTuple):
    relation: str
    table: str
    selection: Selection[PDF, Budget]
    selection_replay_seed: int
    metric: str
    metric_case: QualityMetricCase


class AggregateEvidence(NamedTuple):
    references: tuple[Path, ...]
    member_names: tuple[str, ...]
    trajectory_metrics: tuple[_TrajectoryMetricIdentity, ...]


class _MemberReportEvidence(NamedTuple):
    references: tuple[Path, ...]
    trajectory_metrics: tuple[_TrajectoryMetricIdentity, ...]


class TaskBasisArtifactReceipt(NamedTuple):
    """Literal source case, selection coordinate, and retained artifact paths."""

    source_case: str
    publication_case: Literal["model_reconstruction"]
    selection: Selection[PDF, Budget]
    selection_replay_seed: int
    difference_color: DifferenceColor
    source_identities: tuple[int, ...]
    paths: tuple[Path, ...]
    terminal_text_metrics: TextTerminalMetricsReceipt | None


class _RepresentativeArtifactReceipt(NamedTuple):
    source_identity: int
    paths: tuple[Path, ...]


_REPRESENTATIVE_COMMON_STRINGS = ("case", "representative")
_REPRESENTATIVE_COMMON_INTEGERS = ("source_identity", "document_index")
_REPRESENTATIVE_COMMON_REALS = ("difference_denominator",)
_REPRESENTATIVE_SCHEMAS = (
    (
        IMAGE_DIFFERENCE_COLOR,
        True,
        _REPRESENTATIVE_COMMON_STRINGS + ("rgb_histogram_figure",),
        _REPRESENTATIVE_COMMON_INTEGERS,
        _REPRESENTATIVE_COMMON_REALS,
        ("source_form_images",),
        ("native_shape", "display_shape"),
    ),
    (
        TEMPORAL_DIFFERENCE_COLOR,
        False,
        _REPRESENTATIVE_COMMON_STRINGS,
        _REPRESENTATIVE_COMMON_INTEGERS + ("frame_count", "frame_rate"),
        _REPRESENTATIVE_COMMON_REALS,
        ("source_form_videos",),
        (),
    ),
    (
        TEMPORAL_DIFFERENCE_COLOR,
        False,
        _REPRESENTATIVE_COMMON_STRINGS
        + ("target_audio", "reconstruction_audio", "difference_video"),
        _REPRESENTATIVE_COMMON_INTEGERS
        + (
            "target_sample_rate",
            "reconstruction_sample_rate",
            "target_sample_count",
            "reconstruction_sample_count",
            "target_channel_count",
            "reconstruction_channel_count",
            "difference_video_frame_count",
            "difference_video_frame_rate",
        ),
        _REPRESENTATIVE_COMMON_REALS,
        (),
        (),
    ),
)
_SERIES_FIELDS = (
    ("mse", "mse_series"),
    ("channel_histogram_kl", "channel_histogram_kl_series"),
    ("spatial", "spatial_series"),
    ("color_distribution", "color_distribution_series"),
)


def _relative_reference(reference: object) -> Path:
    return Path(repository_reference(reference, require_relative=True))


def _presentation_reference(reference: object, root: Path) -> Path:
    path = _relative_reference(reference)
    if not path.is_relative_to(root):
        raise ValueError(
            f"evaluation artifact {path} is outside presentation root {root}"
        )
    return path


def _mapping_paths(
    values: Mapping[str, object],
    names: Sequence[str],
) -> tuple[Path, ...]:
    if tuple(values) != tuple(names):
        raise ValueError(
            f"evaluation mapping keys are not {tuple(names)!r}: {tuple(values)!r}"
        )
    return tuple(_relative_reference(values[name]) for name in names)


def _require_positive_shape(value: object, scope: str) -> None:
    match value:
        case [height_value, width_value]:
            height = literal_integer(height_value, f"{scope} height")
            width = literal_integer(width_value, f"{scope} width")
        case malformed:
            raise TypeError(f"{scope} is not a two-axis shape: {malformed!r}")
    if height <= 0 or width <= 0:
        raise ValueError(f"{scope} is not positive: {(height, width)!r}")


def _quality_relation_receipt(
    relation: QualityRelationReport | None,
    *,
    scope: str,
) -> tuple[_QualityColumn, ...]:
    if relation is None:
        return ()
    retained_names = []
    retained_columns = []
    for table in relation.tables:
        distribution_names = tuple(d.name for d in table.distributions)
        if not distribution_names:
            raise ValueError(f"{scope} table {table.name!r} has no quality metrics")
        retained_columns.extend(
            _QualityColumn(table.name, name, quality_metric_case(name))
            for name in distribution_names
        )
        match (
            table.population_retained,
            table.column_names == distribution_names,
            table.column_names,
            table.coordinates,
        ):
            case True, True, _, _:
                retained_names.append(table.name)
            case False, False, (), ():
                pass
            case malformed:
                raise ValueError(
                    f"{scope} table {table.name!r} population materialization "
                    f"is inconsistent with its distributions: {malformed!r}"
                )
    if relation.retained_population_tables != tuple(retained_names) or not retained_columns:
        raise ValueError(
            f"{scope} retained-table or metric closure is malformed: "
            f"{(relation.retained_population_tables == tuple(retained_names), tuple(retained_columns))!r}"
        )
    return tuple(retained_columns)


def _representative_artifact_receipt(
    artifact_case: str,
    representative: object,
    presentation_root: Path,
    difference_color: DifferenceColor,
) -> _RepresentativeArtifactReceipt:
    if artifact_case != task_basis_formats.TASK_BASIS_SOURCE_FORM_ARTIFACT_FORMAT:
        raise TypeError(f"unsupported representative artifact receipt: {(artifact_case, representative)!r}")
    mapping = literal_mapping(representative, "representative artifact receipt")
    if mapping.get("case") != "source_form_representative_v1":
        raise TypeError(f"unsupported representative artifact receipt: {(artifact_case, representative)!r}")
    keys = set(mapping)
    for (
        expected_color,
        unit_denominator,
        strings,
        integers,
        reals,
        mappings,
        any_fields,
    ) in _REPRESENTATIVE_SCHEMAS:
        if keys == set(strings + integers + reals + mappings + any_fields):
            fields = literal_fields(
                mapping,
                "representative artifact receipt",
                strings=strings,
                integers=integers,
                reals=reals,
                mappings=mappings,
                any_fields=any_fields,
            )
            break
    else:
        raise TypeError(f"unsupported representative artifact receipt: {(artifact_case, representative)!r}")
    if "source_form_images" in fields:
        references = (
            *_mapping_paths(fields["source_form_images"], ("target", "reconstruction", "difference")),
            _relative_reference(fields["rgb_histogram_figure"]),
        )
        _require_positive_shape(fields["native_shape"], "native image shape")
        _require_positive_shape(fields["display_shape"], "display image shape")
    elif "source_form_videos" in fields:
        references = _mapping_paths(
            fields["source_form_videos"], ("target", "reconstruction", "difference")
        )
    else:
        references = tuple(
            _relative_reference(fields[name])
            for name in ("target_audio", "reconstruction_audio", "difference_video")
        )
    if difference_color != expected_color:
        raise ValueError(
            "difference color does not match the representative medium: "
            f"{difference_color!r}"
        )
    denominator = fields["difference_denominator"]
    if (unit_denominator and denominator != 1.0) or (not unit_denominator and denominator <= 0.0):
        raise ValueError(
            "difference denominator must be unit for images and positive "
            f"for temporal media, not {(denominator,)!r}"
        )
    return _RepresentativeArtifactReceipt(
        source_identity=fields["source_identity"],
        paths=tuple(_presentation_reference(reference, presentation_root) for reference in references),
    )


def task_basis_artifact_receipt(
    artifact: object,
    presentation_root: Path,
) -> TaskBasisArtifactReceipt:
    """Interpret one source-owned artifact receipt through explicit cases."""

    fields = literal_fields(
        artifact,
        "evaluation artifact receipt",
        strings=(
            "case",
            "source_case",
            "publication_case",
            "source_form_functional",
            "presentation_functional",
        ),
        integers=("selection_replay_seed",),
        lists=("representatives",),
        mappings=("difference_color",),
        any_fields=("pdf", "budget"),
        optional=("terminal_text_metrics",),
    )
    if (
        fields["case"] != task_basis_formats.TASK_BASIS_SOURCE_FORM_ARTIFACT_FORMAT
        or fields["publication_case"] != "model_reconstruction"
    ):
        raise TypeError(f"evaluation artifact receipt is malformed: {artifact!r}")
    color_fields = literal_fields(
        fields["difference_color"],
        "source-form difference color",
        strings=("lane_reduction", "denominator_law"),
        reals=("gain",),
        any_fields=("signed_rgb", "clamp"),
    )
    match color_fields["signed_rgb"], color_fields["clamp"]:
        case [str() as red, str() as green, str() as blue], [lower, upper]:
            difference_color = DifferenceColor(
                gain=color_fields["gain"],
                lane_reduction=color_fields["lane_reduction"],
                signed_rgb=(red, green, blue),
                clamp=(
                    literal_real(lower, "source-form difference clamp lower"),
                    literal_real(upper, "source-form difference clamp upper"),
                ),
                denominator_law=color_fields["denominator_law"],
            )
        case malformed:
            raise TypeError(
                f"source-form difference color has malformed RGB or clamp: {malformed!r}"
            )
    if difference_color not in (IMAGE_DIFFERENCE_COLOR, TEMPORAL_DIFFERENCE_COLOR):
        raise ValueError(
            f"source-form difference color is not an exact declared law: {difference_color!r}"
        )
    representatives = fields["representatives"]
    if not representatives:
        raise ValueError("evaluation artifact receipt is empty")
    retained_representatives = tuple(
        _representative_artifact_receipt(
            fields["case"], representative, presentation_root, difference_color
        )
        for representative in representatives
    )
    source_identities = tuple(r.source_identity for r in retained_representatives)
    raw = literal_mapping(artifact, "evaluation artifact receipt")
    terminal_text_metrics = (
        text_terminal_metrics_receipt(raw["terminal_text_metrics"], source_identities)
        if "terminal_text_metrics" in raw
        else None
    )
    return TaskBasisArtifactReceipt(
        source_case=fields["source_case"],
        publication_case="model_reconstruction",
        selection=Selection(
            pdf_from_value(fields["pdf"], "artifact"),
            budget_from_value(fields["budget"], "artifact"),
        ),
        selection_replay_seed=fields["selection_replay_seed"],
        difference_color=difference_color,
        source_identities=source_identities,
        paths=tuple(p for r in retained_representatives for p in r.paths),
        terminal_text_metrics=terminal_text_metrics,
    )


def _complete_representative_artifact_publication(
    publication: RepresentativeArtifactPublicationReport,
) -> tuple[int, ...]:
    match publication:
        case RepresentativeArtifactPublicationReport(
            "complete", requested, published, ("model_reconstruction",)
        ):
            pass
        case malformed:
            raise TypeError(
                f"representative artifact publication is not complete: {malformed!r}"
            )
    if len(requested) != len(set(requested)) or tuple(sorted(published)) != tuple(sorted(requested)):
        raise ValueError(
            "representative artifact publication does not name one complete identity population: "
            f"{(requested, len(requested) == len(set(requested)), tuple(sorted(published)) == tuple(sorted(requested)))!r}"
        )
    return requested


def _member_report_paths(
    report_path: Path,
    aggregate: EvaluationAggregateReport,
    member_name: str,
    presentation_root: Path,
    repository_root: Path,
) -> _MemberReportEvidence:
    report = load_evaluation_member_report(repository_root / report_path, aggregate, member_name)
    retained = [report_path]
    trajectory_metrics = []
    artifact_receipt_count = 0
    for output in report.outputs:
        requested_source_identities = _complete_representative_artifact_publication(
            output.representative_artifact_publication
        )
        for relation_name, relation, scope in (
            ("task_autoencoder", output.task_relation, "ordinary checkpoint task relation"),
            (
                "secondary_synthesis",
                output.secondary_synthesis_relation,
                "ordinary checkpoint secondary synthesis relation",
            ),
        ):
            trajectory_metrics.extend(
                _TrajectoryMetricIdentity(
                    relation=f"{member_name}.{relation_name}",
                    table=column.table,
                    selection=output.selection,
                    selection_replay_seed=output.selection_replay_seed,
                    metric=column.metric,
                    metric_case=column.metric_case,
                )
                for column in _quality_relation_receipt(relation, scope=scope)
            )
        artifact_publications = []
        for artifact in output.artifacts:
            receipt = task_basis_artifact_receipt(artifact, presentation_root)
            if (
                receipt.selection != output.selection
                or receipt.selection_replay_seed != output.selection_replay_seed
                or receipt.source_case != report.basis
                or not receipt.source_identities
                or not receipt.paths
            ):
                raise ValueError(
                    "representative artifact receipt is empty or is not selection bound: "
                    f"{(receipt.selection == output.selection, receipt.selection_replay_seed == output.selection_replay_seed, receipt.source_case == report.basis, receipt.source_identities, receipt.paths)!r}"
                )
            artifact_receipt_count += 1
            artifact_publications.extend(
                (source_identity, receipt.publication_case)
                for source_identity in receipt.source_identities
            )
            retained.extend(receipt.paths)
        required_artifact_publications = tuple(
            (source_identity, "model_reconstruction")
            for source_identity in requested_source_identities
        )
        if tuple(sorted(artifact_publications)) != tuple(sorted(required_artifact_publications)):
            raise ValueError(
                "member evaluation output does not close every requested model-reconstruction publication: "
                f"retained {artifact_publications!r}, required {required_artifact_publications!r}"
            )
    if artifact_receipt_count == 0:
        raise ValueError(f"member report {report_path} contains no representative artifacts")
    return _MemberReportEvidence(tuple(retained), tuple(trajectory_metrics))


def _aggregate_report_paths(
    aggregate_path: Path,
    checkpoint: Path,
    presentation_root: Path,
    repository_root: Path,
) -> AggregateEvidence:
    aggregate = load_evaluation_aggregate_report(repository_root / aggregate_path)
    names = aggregate.member_names
    member_reports = dict(aggregate.member_reports)
    if (
        _relative_reference(aggregate.checkpoint_binding.checkpoint) != checkpoint
        or tuple(member_reports) != names
        or not names
    ):
        raise ValueError(
            "aggregate report is not checkpoint/member bound: "
            f"{(_relative_reference(aggregate.checkpoint_binding.checkpoint) == checkpoint, tuple(member_reports) == names, names)!r}"
        )
    retained = [aggregate_path]
    trajectory_metrics = []
    for member_name in names:
        member_report = _presentation_reference(member_reports[member_name], presentation_root)
        evidence = _member_report_paths(
            member_report, aggregate, member_name, presentation_root, repository_root
        )
        retained.extend(evidence.references)
        trajectory_metrics.extend(evidence.trajectory_metrics)
    return AggregateEvidence(tuple(retained), names, tuple(trajectory_metrics))


def _trajectory_quality_series(
    series_values: list[object],
    metric_case: QualityMetricCase,
) -> tuple[_TrajectoryMetricIdentity, ...]:
    retained = []
    for series in series_values:
        fields = literal_fields(
            series,
            f"training {metric_case} series",
            strings=("relation", "table", "metric"),
            integers=("selection_replay_seed",),
            lists=("training_seconds", "mean", "variance"),
            any_fields=("pdf", "budget"),
        )
        selection = Selection(
            pdf_from_value(fields["pdf"], "trajectory"),
            budget_from_value(fields["budget"], "trajectory"),
        )
        if (
            quality_metric_case(fields["metric"]) != metric_case
            or not (len(fields["training_seconds"]) == len(fields["mean"]) == len(fields["variance"]))
        ):
            raise ValueError(
                f"training {metric_case} series has the wrong metric or coordinate extent"
            )
        retained.append(
            _TrajectoryMetricIdentity(
                fields["relation"],
                fields["table"],
                selection,
                fields["selection_replay_seed"],
                fields["metric"],
                metric_case,
            )
        )
    return tuple(retained)


def _require_trajectory_metric_population(
    actual: tuple[_TrajectoryMetricIdentity, ...],
    expected: tuple[_TrajectoryMetricIdentity, ...],
    metric_case: QualityMetricCase,
) -> None:
    unmatched = list(expected)
    extra = []
    for identity in actual:
        if identity in unmatched:
            unmatched.remove(identity)
        else:
            extra.append(identity)
    if unmatched or extra:
        raise ValueError(
            f"training {metric_case} series do not equal their retained "
            f"report schema; missing {unmatched!r}, extra {extra!r}"
        )


def _training_overview_series(series_values: list[object]) -> None:
    retained_names = []
    for series in series_values:
        fields = literal_fields(
            series,
            "training overview series",
            strings=("name",),
            lists=("training_seconds", "mean"),
            any_fields=("variance",),
        )
        if fields["variance"] is not None:
            raise TypeError(f"training overview series is malformed: {series!r}")
        if len(fields["training_seconds"]) != len(fields["mean"]):
            raise ValueError(
                f"training overview series {fields['name']!r} has unequal coordinate and value extents"
            )
        retained_names.append(fields["name"])
    expected_names = ("documents_per_second", "loss", "d_loss_d_second")
    if tuple(retained_names) != expected_names:
        raise ValueError(
            f"training overview columns are not {expected_names!r}: {tuple(retained_names)!r}"
        )


def _trajectory_paths(
    trajectory_path: Path,
    report_paths: tuple[Path, ...],
    metric_schema: tuple[_TrajectoryMetricIdentity, ...],
    presentation_root: Path,
    telemetry_path: Path,
    repository_root: Path,
) -> tuple[Path, ...]:
    fields = literal_fields(
        literal_json_loads((repository_root / trajectory_path).read_text()),
        "training trajectory",
        strings=("format", "training_telemetry_relation"),
        lists=("reports", "figures") + tuple(key for _, key in _SERIES_FIELDS),
    )
    if fields["format"] != TASK_BASIS_TRAINING_TRAJECTORY_FORMAT:
        raise ValueError(f"unsupported training trajectory format {fields['format']!r}")
    parsed_series = tuple(
        (metric_case, _trajectory_quality_series(fields[key], metric_case))
        for metric_case, key in _SERIES_FIELDS
    )
    coordinates = list(
        dict.fromkeys(
            (identity.selection, identity.selection_replay_seed)
            for _, identities in parsed_series
            for identity in identities
        )
    )
    match tuple(coordinates):
        case ((selection, selection_replay_seed),):
            pass
        case malformed:
            raise ValueError(
                f"training trajectory does not have exactly one selection coordinate: {malformed!r}"
            )
    for metric_case, actual in parsed_series:
        expected = tuple(
            identity
            for identity in metric_schema
            if identity.selection == selection
            and identity.selection_replay_seed == selection_replay_seed
            and identity.metric_case == metric_case
        )
        _require_trajectory_metric_population(actual, expected, metric_case)
    expected_figure_names = [
        "mse_over_training.png",
        "channel_histogram_kl_generalization_over_training.png",
    ]
    for key, name in (
        ("spatial_series", "spatial_source_form_quality_over_training.png"),
        ("color_distribution_series", "color_source_form_quality_over_training.png"),
    ):
        if fields[key]:
            expected_figure_names.append(name)
    if (
        tuple(_relative_reference(path) for path in fields["reports"]) != report_paths
        or tuple(Path(str(path)).name for path in fields["figures"]) != tuple(expected_figure_names)
    ):
        raise ValueError("training trajectory references are not closed")
    relation_path = _presentation_reference(fields["training_telemetry_relation"], presentation_root)
    relation_fields = literal_fields(
        literal_json_loads((repository_root / relation_path).read_text()),
        "complete training telemetry relation",
        strings=("format", "status", "telemetry", "overview_figure"),
        lists=("series", "figures"),
    )
    if relation_fields["status"] != "complete":
        raise TypeError(f"complete training telemetry relation is malformed: {relation_fields!r}")
    if relation_fields["format"] != TASK_BASIS_TRAINING_TELEMETRY_RELATION_FORMAT:
        raise ValueError(
            f"unsupported training telemetry relation format {relation_fields['format']!r}"
        )
    _training_overview_series(relation_fields["series"])
    match relation_fields["figures"]:
        case [str() as overview_figure] if (
            _relative_reference(relation_fields["telemetry"]) == telemetry_path
            and overview_figure == relation_fields["overview_figure"]
        ):
            pass
        case binding:
            raise ValueError(f"training telemetry relation is not closed: {binding!r}")
    return (
        trajectory_path,
        *(_presentation_reference(ref, presentation_root) for ref in fields["figures"]),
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
    presentation = _relative_reference(presentation_root)
    checkpoints_root = _relative_reference(checkpoint_directory)
    telemetry = _relative_reference(telemetry_path)
    series_path = _presentation_reference(evaluation_series_path, presentation)
    fields = literal_fields(
        literal_json_loads((root / series_path).read_text()),
        "evaluation series",
        strings=("format", "status", "training_trajectory"),
        mappings=("checkpoints", "reports"),
    )
    if fields["status"] != "complete":
        raise TypeError(f"evaluation series is malformed: {fields!r}")
    if fields["format"] != TASK_BASIS_EVALUATION_SERIES_FORMAT:
        raise ValueError(f"unsupported evaluation series format {fields['format']!r}")
    checkpoints = _mapping_paths(fields["checkpoints"], EVALUATION_SERIES_CHECKPOINT_NAMES)
    expected_checkpoints = tuple(
        checkpoints_root / f"{name}.pt" for name in EVALUATION_SERIES_CHECKPOINT_NAMES
    )
    if checkpoints != expected_checkpoints:
        raise ValueError(f"evaluation checkpoints do not equal {expected_checkpoints!r}")
    reports = tuple(
        _presentation_reference(path, presentation)
        for path in _mapping_paths(fields["reports"], EVALUATION_SERIES_CHECKPOINT_NAMES)
    )
    retained = [series_path, telemetry, *checkpoints]
    aggregate_evidence = [
        _aggregate_report_paths(aggregate, checkpoint, presentation, root)
        for aggregate, checkpoint in zip(reports, checkpoints, strict=True)
    ]
    if not aggregate_evidence:
        raise ValueError("evaluation series contains no aggregate reports")
    first_members = aggregate_evidence[0].member_names
    if any(evidence.member_names != first_members for evidence in aggregate_evidence[1:]):
        raise ValueError("initial/middle/final aggregate member sets differ")
    trajectory_metric_schema = aggregate_evidence[0].trajectory_metrics
    if any(evidence.trajectory_metrics != trajectory_metric_schema for evidence in aggregate_evidence[1:]):
        raise ValueError("initial/middle/final trajectory metric schemas differ")
    for evidence in aggregate_evidence:
        retained.extend(evidence.references)
    trajectory = _presentation_reference(fields["training_trajectory"], presentation)
    retained.extend(
        _trajectory_paths(trajectory, reports, trajectory_metric_schema, presentation, telemetry, root)
    )
    return tuple(dict.fromkeys(retained))


__all__ = [
    "TaskBasisArtifactReceipt",
    "task_basis_artifact_receipt",
    "task_basis_evidence_references",
]
