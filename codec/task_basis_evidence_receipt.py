"""Finite reference closure for one retained task-basis evaluation series."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal, NamedTuple

import codec.task_basis_formats as task_basis_formats
from codec.document_presentation import (
    DifferenceColor,
    IMAGE_DIFFERENCE_COLOR,
    TEMPORAL_DIFFERENCE_COLOR,
)
from codec.task_basis_evaluation_reports import (
    EVALUATION_SERIES_CHECKPOINT_NAMES,
    EvaluationAggregateReport,
    QualityRelationReport,
    RepresentativeArtifactPublicationReport,
    load_evaluation_aggregate_report,
    load_evaluation_member_report,
)
from codec.literal_numeric import literal_integer, literal_real
from codec.task_basis_formats import (
    TASK_BASIS_EVALUATION_SERIES_FORMAT,
    TASK_BASIS_TRAINING_TELEMETRY_RELATION_FORMAT,
    TASK_BASIS_TRAINING_TRAJECTORY_FORMAT,
)
from codec.task_basis_selection_serialization import (
    budget_from_value,
    pdf_from_value,
)
from codec.task_basis_quality import QualityMetricCase, quality_metric_case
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


def _quality_relation_receipt(
    relation: QualityRelationReport | None,
    *,
    scope: str,
) -> tuple[_QualityColumn, ...]:
    match relation:
        case None:
            return ()
        case QualityRelationReport() as parsed:
            pass
    retained_names = []
    retained_columns = []
    for table in parsed.tables:
        distribution_names = tuple(
            distribution.name for distribution in table.distributions
        )
        column_names = table.column_names
        match distribution_names:
            case (_first, *_remaining):
                retained_columns.extend(
                    _QualityColumn(
                        table.name,
                        name,
                        quality_metric_case(name),
                    )
                    for name in distribution_names
                )
            case ():
                raise ValueError(
                    f"{scope} table {table.name!r} has no quality metrics"
                )
        match (
            table.population_retained,
            column_names == distribution_names,
            column_names,
            table.coordinates,
        ):
            case True, True, _retained_columns, _coordinates:
                retained_names.append(table.name)
            case False, False, (), ():
                pass
            case malformed:
                raise ValueError(
                    f"{scope} table {table.name!r} population materialization "
                    f"is inconsistent with its distributions: {malformed!r}"
                )
    match (
        parsed.retained_population_tables == tuple(retained_names),
        tuple(retained_columns),
    ):
        case True, (_first, *_remaining):
            return tuple(retained_columns)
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


def _image_shape(value: object, scope: str) -> tuple[int, int]:
    match value:
        case [height_value, width_value]:
            height = literal_integer(height_value, f"{scope} height")
            width = literal_integer(width_value, f"{scope} width")
        case malformed:
            raise TypeError(f"{scope} is not a two-axis shape: {malformed!r}")
    match height > 0 and width > 0:
        case True:
            return height, width
        case False:
            raise ValueError(f"{scope} is not positive: {(height, width)!r}")


def _representative_artifact_receipt(
    artifact_case: str,
    representative: object,
    presentation_root: Path,
    difference_color: DifferenceColor,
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
                "native_shape": native_shape_value,
                "display_shape": display_shape_value,
                "difference_denominator": difference_denominator_value,
                "rgb_histogram_figure": str() as histogram_figure,
                **remaining,
            },
        ) if not remaining:
            references = (
                *_mapping_paths(
                    images,
                    ("target", "reconstruction", "difference"),
                ),
                _repository_reference(histogram_figure),
            )
            _image_shape(native_shape_value, "native image shape")
            _image_shape(display_shape_value, "display image shape")
            literal_integer_fields = (
                (document_index_value, "image representative document index"),
            )
            literal_real_fields = (
                (
                    difference_denominator_value,
                    "image difference denominator",
                ),
            )
            unit_difference_denominator = True
            expected_difference_color = IMAGE_DIFFERENCE_COLOR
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
                "difference_denominator": difference_denominator_value,
                **remaining,
            },
        ) if not remaining:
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
                    difference_denominator_value,
                    "video difference denominator",
                ),
            )
            unit_difference_denominator = False
            expected_difference_color = TEMPORAL_DIFFERENCE_COLOR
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
                "difference_denominator": difference_denominator_value,
                **remaining,
            },
        ) if not remaining:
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
                    difference_denominator_value,
                    "audio difference denominator",
                ),
            )
            unit_difference_denominator = False
            expected_difference_color = TEMPORAL_DIFFERENCE_COLOR
        case malformed:
            raise TypeError(
                f"unsupported representative artifact receipt: {malformed!r}"
            )
    tuple(
        literal_integer(value, scope)
        for value, scope in literal_integer_fields
    )
    literal_reals = tuple(
        literal_real(value, scope)
        for value, scope in literal_real_fields
    )
    if difference_color != expected_difference_color:
        raise ValueError(
            "difference color does not match the representative medium: "
            f"{difference_color!r}"
        )
    match literal_reals, unit_difference_denominator:
        case (1.0,), True:
            pass
        case (positive,), False if positive > 0.0:
            pass
        case unsupported:
            raise ValueError(
                "difference denominator must be unit for images and positive "
                f"for temporal media, not {unsupported!r}"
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
            "source_case": str() as source_case,
            "publication_case": "model_reconstruction" as publication_case,
            "pdf": pdf_value,
            "selection_replay_seed": selection_replay_seed,
            "source_form_functional": str(),
            "presentation_functional": str(),
            "difference_color": {
                "gain": difference_gain_value,
                "lane_reduction": str() as difference_lane_reduction_value,
                "signed_rgb": difference_signed_rgb_value,
                "clamp": difference_clamp_value,
                "denominator_law": str() as difference_denominator_law_value,
                **difference_remaining,
            },
            "representatives": list() as representatives,
            **remaining,
        }:
            pass
        case malformed:
            raise TypeError(
                f"evaluation artifact receipt is malformed: {malformed!r}"
            )
    match remaining:
        case {
            "terminal_text_metrics": terminal_text_metric_value,
            **budget_values,
        }:
            has_terminal_text_metrics = True
        case {"budget": _}:
            terminal_text_metric_value = None
            has_terminal_text_metrics = False
            budget_values = remaining
        case malformed:
            raise TypeError(
                "source-selected artifact has neither an exact budget nor "
                f"OCR-plus-budget product: {malformed!r}"
            )
    match budget_values:
        case {"budget": budget_value, **budget_remaining} if not budget_remaining:
            budget = budget_from_value(budget_value, "artifact")
        case malformed:
            raise TypeError(
                "source-selected artifact must carry exactly one budget: "
                f"{malformed!r}"
            )
    pdf = pdf_from_value(pdf_value, "artifact")
    selection = Selection(pdf, budget)
    match difference_signed_rgb_value, difference_clamp_value:
        case [str() as red, str() as green, str() as blue], [lower, upper]:
            difference_color = DifferenceColor(
                gain=literal_real(
                    difference_gain_value,
                    "source-form difference gain",
                ),
                lane_reduction=difference_lane_reduction_value,
                signed_rgb=(red, green, blue),
                clamp=(
                    literal_real(lower, "source-form difference clamp lower"),
                    literal_real(upper, "source-form difference clamp upper"),
                ),
                denominator_law=difference_denominator_law_value,
            )
        case malformed:
            raise TypeError(
                "source-form difference color has malformed RGB or clamp: "
                f"{malformed!r}"
            )
    match difference_remaining, difference_color:
        case remaining, color if not remaining and color in (
            IMAGE_DIFFERENCE_COLOR,
            TEMPORAL_DIFFERENCE_COLOR,
        ):
            pass
        case unsupported:
            raise ValueError(
                "source-form difference color is not an exact declared law: "
                f"{unsupported!r}"
            )
    match representatives:
        case [_first, *_remaining]:
            retained_representatives = tuple(
                _representative_artifact_receipt(
                    artifact_case,
                    representative,
                    presentation_root,
                    difference_color,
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
    source_identities = tuple(
        representative.source_identity
        for representative in retained_representatives
    )
    match has_terminal_text_metrics, terminal_text_metric_value:
        case False, _:
            terminal_text_metrics = None
        case True, metric_value:
            terminal_text_metrics = text_terminal_metrics_receipt(
                metric_value,
                source_identities,
            )
    return TaskBasisArtifactReceipt(
        source_case=source_case,
        publication_case=publication_case,
        selection=selection,
        selection_replay_seed=literal_integer(
            selection_replay_seed,
            "artifact selection replay seed",
        ),
        difference_color=difference_color,
        source_identities=source_identities,
        paths=paths,
        terminal_text_metrics=terminal_text_metrics,
    )


def _complete_representative_artifact_publication(
    publication: RepresentativeArtifactPublicationReport,
) -> tuple[int, ...]:
    match publication:
        case RepresentativeArtifactPublicationReport(
            "complete",
            requested,
            published,
            ("model_reconstruction",),
        ):
            pass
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
    aggregate: EvaluationAggregateReport,
    member_name: str,
    presentation_root: Path,
    repository_root: Path,
) -> _MemberReportEvidence:
    report = load_evaluation_member_report(
        repository_root / report_path,
        aggregate,
        member_name,
    )
    retained = [report_path]
    trajectory_metrics = []
    artifact_receipt_count = 0
    for output in report.outputs:
        selection = output.selection
        selection_replay_seed = output.selection_replay_seed
        artifacts = output.artifacts
        requested_source_identities = (
            _complete_representative_artifact_publication(
                output.representative_artifact_publication
            )
        )
        for relation_name, relation, scope in (
            (
                "task_autoencoder",
                output.task_relation,
                "ordinary checkpoint task relation",
            ),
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
                    selection=selection,
                    selection_replay_seed=selection_replay_seed,
                    metric=column.metric,
                    metric_case=column.metric_case,
                )
                for column in _quality_relation_receipt(
                    relation,
                    scope=scope,
                )
            )
        artifact_publications = []
        for artifact in artifacts:
            receipt = task_basis_artifact_receipt(
                artifact,
                presentation_root,
            )
            match (
                receipt.selection == selection,
                receipt.selection_replay_seed == selection_replay_seed,
                receipt.source_case == report.basis,
                receipt.source_identities,
                receipt.paths,
            ):
                case (
                    True,
                    True,
                    True,
                    (int() as first_source_identity, *remaining_source_identities),
                    (_first, *_remaining),
                ):
                    artifact_receipt_count += 1
                    artifact_publications.extend(
                        (source_identity, receipt.publication_case)
                        for source_identity in (
                            first_source_identity,
                            *remaining_source_identities,
                        )
                    )
                case binding:
                    raise ValueError(
                        "representative artifact receipt is empty or is not "
                        f"selection bound: {binding!r}"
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
            return _MemberReportEvidence(
                references=tuple(retained),
                trajectory_metrics=tuple(trajectory_metrics),
            )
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
    aggregate = load_evaluation_aggregate_report(repository_root / aggregate_path)
    names = aggregate.member_names
    member_reports = dict(aggregate.member_reports)
    match (
        _repository_reference(aggregate.checkpoint_binding.checkpoint)
        == checkpoint,
        tuple(member_reports) == names,
        names,
    ):
        case (True, True, (_first, *_remaining)):
            pass
        case binding:
            raise ValueError(
                f"aggregate report is not checkpoint/member bound: {binding!r}"
            )
    retained = [aggregate_path]
    trajectory_metrics = []
    for member_name in names:
        member_report = _presentation_reference(
            member_reports[member_name],
            presentation_root,
        )
        evidence = _member_report_paths(
            member_report,
            aggregate,
            member_name,
            presentation_root,
            repository_root,
        )
        retained.extend(evidence.references)
        trajectory_metrics.extend(evidence.trajectory_metrics)
    return AggregateEvidence(
        tuple(retained),
        names,
        tuple(trajectory_metrics),
    )


def _trajectory_quality_series(
    series_values: list[object],
    metric_case: QualityMetricCase,
) -> tuple[_TrajectoryMetricIdentity, ...]:
    retained = []
    for series in series_values:
        match series:
            case {
                "relation": str() as relation,
                "table": str() as table,
                "pdf": pdf_value,
                "budget": budget_value,
                "selection_replay_seed": selection_replay_seed_value,
                "metric": str() as metric,
                "training_seconds": list() as training_seconds,
                "mean": list() as means,
                "variance": list() as variances,
                **remaining,
            } if not remaining:
                selection = Selection(
                    pdf_from_value(pdf_value, "trajectory"),
                    budget_from_value(budget_value, "trajectory"),
                )
                selection_replay_seed = literal_integer(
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
                retained.append(
                    _TrajectoryMetricIdentity(
                        relation,
                        table,
                        selection,
                        selection_replay_seed,
                        metric,
                        metric_case,
                    )
                )
            case malformed:
                raise ValueError(
                    f"training {metric_case} series has the wrong metric or "
                    f"coordinate extent: {malformed!r}"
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
        match identity in unmatched:
            case True:
                unmatched.remove(identity)
            case False:
                extra.append(identity)
    match unmatched, extra:
        case [], []:
            return
        case missing, surplus:
            raise ValueError(
                f"training {metric_case} series do not equal their retained "
                f"report schema; missing {missing!r}, extra {surplus!r}"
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
    metric_schema: tuple[_TrajectoryMetricIdentity, ...],
    presentation_root: Path,
    telemetry_path: Path,
    repository_root: Path,
) -> tuple[Path, ...]:
    trajectory = literal_json_loads(
        (repository_root / trajectory_path).read_text()
    )
    match trajectory:
        case {
            "format": str() as trajectory_format,
            "reports": list() as retained_reports,
            "mse_series": list() as mse_series,
            "channel_histogram_kl_series": list() as histogram_series,
            "spatial_series": list() as spatial_series,
            "color_distribution_series": list() as color_distribution_series,
            "figures": list() as figures,
            "training_telemetry_relation": str() as telemetry_relation,
            **remaining,
        } if not remaining:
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
    parsed_series = tuple(
        (
            metric_case,
            _trajectory_quality_series(series, metric_case),
        )
        for metric_case, series in (
            ("mse", mse_series),
            ("channel_histogram_kl", histogram_series),
            ("spatial", spatial_series),
            ("color_distribution", color_distribution_series),
        )
    )
    coordinates = []
    for _metric_case, identities in parsed_series:
        for identity in identities:
            coordinate = (
                identity.selection,
                identity.selection_replay_seed,
            )
            if coordinate not in coordinates:
                coordinates.append(coordinate)
    match tuple(coordinates):
        case ((selection, selection_replay_seed),):
            pass
        case malformed:
            raise ValueError(
                "training trajectory does not have exactly one selection "
                f"coordinate: {malformed!r}"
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
    for series, name in (
        (spatial_series, "spatial_source_form_quality_over_training.png"),
        (
            color_distribution_series,
            "color_source_form_quality_over_training.png",
        ),
    ):
        match series:
            case []:
                pass
            case _:
                expected_figure_names.append(name)
    match (
        tuple(_repository_reference(path) for path in retained_reports)
        == report_paths,
        tuple(Path(str(path)).name for path in figures)
        == tuple(expected_figure_names),
    ):
        case True, True:
            pass
        case binding:
            raise ValueError(
                f"training trajectory references are not closed: {binding!r}"
            )
    relation_path = _presentation_reference(
        telemetry_relation,
        presentation_root,
    )
    relation = literal_json_loads((repository_root / relation_path).read_text())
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
    series = literal_json_loads((root / series_path).read_text())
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
    checkpoints = _mapping_paths(
        checkpoint_mapping,
        EVALUATION_SERIES_CHECKPOINT_NAMES,
    )
    expected_checkpoints = tuple(
        checkpoints_root / f"{name}.pt"
        for name in EVALUATION_SERIES_CHECKPOINT_NAMES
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
        for path in _mapping_paths(
            report_mapping,
            EVALUATION_SERIES_CHECKPOINT_NAMES,
        )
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
                    pass
                case False:
                    raise ValueError(
                        "initial/middle/final aggregate member sets differ"
                    )
        case ():
            raise ValueError("evaluation series contains no aggregate reports")
    match tuple(evidence.trajectory_metrics for evidence in aggregate_evidence):
        case (first_schema, *remaining_schemas) if all(
            schema == first_schema for schema in remaining_schemas
        ):
            trajectory_metric_schema = first_schema
        case (_first, *_remaining):
            raise ValueError(
                "initial/middle/final trajectory metric schemas differ"
            )
        case ():
            raise ValueError("evaluation series contains no trajectory schema")
    for evidence in aggregate_evidence:
        retained.extend(evidence.references)
    trajectory = _presentation_reference(trajectory_reference, presentation)
    retained.extend(
        _trajectory_paths(
            trajectory,
            reports,
            trajectory_metric_schema,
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
