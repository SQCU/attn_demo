"""Finite reference closure for one retained task-basis evaluation series."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from pathlib import Path
from typing import NamedTuple

from codec.task_basis_formats import TASK_BASIS_EVALUATION_SERIES_FORMAT


CHECKPOINT_NAMES = ("initial", "middle", "final")


class AggregateEvidence(NamedTuple):
    references: tuple[Path, ...]
    member_names: tuple[str, ...]
    member_reports: tuple[Path, ...]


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


def _representative_paths(
    representative: object,
    presentation_root: Path,
) -> tuple[Path, ...]:
    match representative:
        case {
            "representative": str(),
            "document_index": int(),
            "coefficient_planes": {
                "target": str() as target,
                "reconstruction": str() as reconstruction,
                "difference": str() as difference,
            },
        }:
            references = (target, reconstruction, difference)
        case {
            "representative": str(),
            "document_index": int(),
            "target_audio": str() as target_audio,
            "reconstruction_audio": str() as reconstruction_audio,
            "target_sample_count": int(),
            "reconstruction_sample_count": int(),
            "task_metric_time_relation": Mapping() as task_metrics,
            "secondary_metric_time_relation": Mapping() as secondary_metrics,
            "metric_time_figure": str() as metric_figure,
            "coefficient_atlas_comparison_video": str() as atlas_video,
            "coefficient_atlas_panel_order": Mapping(),
        }:
            metric_figures = tuple(
                metric["figure"]
                for relation in (task_metrics, secondary_metrics)
                for metric in relation.values()
            )
            match (
                metric_figures,
                all(figure == metric_figure for figure in metric_figures),
            ):
                case ((_first, *_remaining), True):
                    references = (
                        target_audio,
                        reconstruction_audio,
                        metric_figure,
                        atlas_video,
                    )
                case _:
                    raise ValueError(
                        "audio metric receipts do not name their shared figure"
                    )
        case {
            "representative": str(),
            "document_index": int(),
            "motion_reconstruction_video": str() as reconstruction_video,
            "video_layout": str(),
            "coefficient_difference_false_color": str() as coefficient_difference,
            "coefficient_difference_layout": str(),
            "coefficient_metric_trajectory": str() as coefficient_trajectory,
            "named_synthesis_metric_trajectory": str() as synthesis_trajectory,
        }:
            references = (
                reconstruction_video,
                coefficient_difference,
                coefficient_trajectory,
                synthesis_trajectory,
            )
        case {
            "representative": str(),
            "document_index": int(),
            "slow_time_reconstruction_video": str() as reconstruction_video,
            "slow_time_video_layout": str(),
            "coefficient_difference_false_color": str() as coefficient_difference,
            "coefficient_difference_layout": str(),
            "coefficient_metric_trajectory": str() as coefficient_trajectory,
            "coefficient_metric_trajectory_reduction": str(),
            "named_synthesis_metric_trajectory": str() as synthesis_trajectory,
            "named_synthesis_metric_trajectory_reduction": str(),
        }:
            references = (
                reconstruction_video,
                coefficient_difference,
                coefficient_trajectory,
                synthesis_trajectory,
            )
        case malformed:
            raise TypeError(
                f"unsupported representative artifact receipt: {malformed!r}"
            )
    return tuple(
        _presentation_reference(reference, presentation_root)
        for reference in references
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
            "checkpoint": str() as report_checkpoint,
            "source_member": str() as retained_member,
            "outputs": list() as outputs,
        }:
            pass
        case malformed:
            raise TypeError(f"member evaluation report is malformed: {malformed!r}")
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
                "policy": str() as policy,
                "critical_epsilon": float() | int() as critical_epsilon,
                "child_logit_tail_mass": float() | int() as tail_mass,
                "artifacts": list() as artifacts,
            }:
                pass
            case malformed:
                raise TypeError(
                    f"member evaluation output is malformed: {malformed!r}"
                )
        for artifact in artifacts:
            match artifact:
                case {
                    "policy": str() as artifact_policy,
                    "critical_epsilon": float() | int() as artifact_epsilon,
                    "child_logit_tail_mass": float() | int() as artifact_tail,
                    "representatives": list() as representatives,
                }:
                    pass
                case malformed:
                    raise TypeError(
                        f"evaluation artifact receipt is malformed: {malformed!r}"
                    )
            match (
                artifact_policy == policy,
                float(artifact_epsilon) == float(critical_epsilon),
                float(artifact_tail) == float(tail_mass),
                tuple(representatives),
            ):
                case (True, True, True, (_first, *_remaining)):
                    artifact_receipt_count += 1
                case binding:
                    raise ValueError(
                        "representative artifact receipt is empty or not policy "
                        f"bound: {binding!r}"
                    )
            retained.extend(
                path
                for representative in representatives
                for path in _representative_paths(
                    representative,
                    presentation_root,
                )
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
            "checkpoint": str() as report_checkpoint,
            "source_member_names": list() as member_names,
            "member_reports": Mapping() as member_reports,
        }:
            pass
        case malformed:
            raise TypeError(f"aggregate evaluation report is malformed: {malformed!r}")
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
            "reports": list() as retained_reports,
            "complete_metric_family_figures": Mapping() as family_figures,
            "model_free_basis_baselines": Mapping() as baselines,
            "figures": list() as figures,
            "rate_quality_figures": list() as rate_figures,
            "training_telemetry_relation": str() as telemetry_relation,
        }:
            pass
        case malformed:
            raise TypeError(f"training trajectory is malformed: {malformed!r}")
    baseline_figures = tuple(
        baseline["figure"] for baseline in baselines.values()
    )
    expected_figures = (
        *family_figures.values(),
        *rate_figures,
        *baseline_figures,
    )
    match (
        tuple(_repository_reference(path) for path in retained_reports)
        == report_paths,
        tuple(str(name) for name in family_figures) == member_names,
        tuple(str(name) for name in baselines) == member_names,
        len(rate_figures) == len(member_names),
        tuple(figures) == expected_figures,
    ):
        case (True, True, True, True, True):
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
            "status": "complete",
            "telemetry": str() as retained_telemetry,
            "figures": [str() as overview_figure],
            "overview_figure": str() as retained_overview,
        }:
            pass
        case malformed:
            raise TypeError(
                f"complete training telemetry relation is malformed: {malformed!r}"
            )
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


def _matched_wallclock_paths(
    relation_reference: object,
    final_aggregate: Path,
    member_report_paths: tuple[Path, ...],
    member_names: tuple[str, ...],
    presentation_root: Path,
    repository_root: Path,
) -> tuple[Path, ...]:
    match relation_reference:
        case None:
            return ()
        case str() as reference:
            relation_path = _presentation_reference(reference, presentation_root)
        case malformed:
            raise TypeError(
                f"matched-wallclock relation reference is malformed: {malformed!r}"
            )
    relation = json.loads((repository_root / relation_path).read_text())
    match relation:
        case {
            "status": "complete",
            "joint_final_aggregate_report": str() as joint_final,
            "figures": list() as figures,
            "members": Mapping() as members,
        }:
            pass
        case malformed:
            raise TypeError(f"matched-wallclock relation is malformed: {malformed!r}")
    member_figures = tuple(member["figure"] for member in members.values())
    joint_reports = tuple(
        _repository_reference(reference)
        for member in members.values()
        for reference in member["joint_reports"]
    )
    match (
        _repository_reference(joint_final) == final_aggregate,
        tuple(str(name) for name in members) == member_names,
        tuple(figures) == member_figures,
        all(path in member_report_paths for path in joint_reports),
    ):
        case (True, True, True, True):
            pass
        case binding:
            raise ValueError(
                f"matched-wallclock current-run references are not closed: {binding!r}"
            )
    return (
        relation_path,
        *(
            _presentation_reference(reference, presentation_root)
            for reference in figures
        ),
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
            "matched_wallclock_relation": matched_wallclock_reference,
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
    member_reports = tuple(
        path
        for evidence in aggregate_evidence
        for path in evidence.member_reports
    )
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
    retained.extend(
        _matched_wallclock_paths(
            matched_wallclock_reference,
            reports[-1],
            member_reports,
            member_names,
            presentation,
            root,
        )
    )
    return tuple(dict.fromkeys(retained))


__all__ = ["task_basis_evidence_references"]
