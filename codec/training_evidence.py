"""Transactional strict-evaluation evidence for codec training entry points.

The public telemetry path is a commit point, not a live scratch file.  A
coordinator runs the actual trainer as a worker, keeps its JSONL private, then
evaluates every retained trajectory checkpoint after the worker has released
the accelerator.  Telemetry is atomically published only after the rendered
colour-distribution and SDF/SVG evidence has been verified on disk.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys

import torch


_WORKER_ENV = "ATTN_DEMO_CODEC_TRAINING_WORKER"
_TELEMETRY_ENV = "ATTN_DEMO_CODEC_TELEMETRY_PENDING"
_EVIDENCE_RUN_ENV = "ATTN_DEMO_CODEC_EVIDENCE_RUN"
_TRAJECTORY_ENV = "ATTN_DEMO_CODEC_TRAJECTORY_RUN"


@dataclass(frozen=True)
class StrictEvidenceOptions:
    """Non-optional strict evaluator workload attached to a training run."""

    views: int
    batch: int
    renders: int
    definition_points: int
    seed: int
    sheet_pool_size: int
    histogram_bins: int
    geometry_views: int
    geometry_side: int
    geometry_directions: int
    geometry_workers: int

    @classmethod
    def from_namespace(cls, args: argparse.Namespace) -> "StrictEvidenceOptions":
        options = cls(
            views=int(args.evidence_views),
            batch=int(args.evidence_batch),
            renders=int(args.evidence_renders),
            definition_points=int(args.evidence_definition_points),
            seed=int(args.evidence_seed),
            sheet_pool_size=int(args.evidence_sheet_pool_size),
            histogram_bins=int(args.evidence_histogram_bins),
            geometry_views=int(args.evidence_geometry_views),
            geometry_side=int(args.evidence_geometry_side),
            geometry_directions=int(args.evidence_geometry_directions),
            geometry_workers=int(args.evidence_geometry_workers),
        )
        options.validate()
        return options

    def validate(self) -> None:
        if self.views < 2:
            raise ValueError("strict evidence requires at least two views")
        if self.batch <= 0:
            raise ValueError("strict evidence batch must be positive")
        if self.renders < 1:
            raise ValueError(
                "training evidence requires rendered colour/SDF/SVG figures"
            )
        if self.definition_points <= 0:
            raise ValueError("strict evidence definition points must be positive")
        if self.sheet_pool_size <= 0:
            raise ValueError("strict evidence sheet pool must be positive")
        if self.histogram_bins < 2:
            raise ValueError("strict evidence histogram bins must be at least two")
        if not 2 <= self.geometry_views <= self.views:
            raise ValueError(
                "strict evidence geometry views must lie in [2, views]"
            )
        if self.geometry_side < 16:
            raise ValueError("strict evidence geometry side must be at least 16")
        if self.geometry_directions < 2:
            raise ValueError(
                "strict evidence geometry directions must be at least two"
            )
        if self.geometry_workers < 0:
            raise ValueError("strict evidence geometry workers cannot be negative")


def add_training_evidence_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the shared, mandatory evaluator controls to a training parser."""

    parser.add_argument(
        "--evidence-dir",
        default="",
        help=(
            "gitignored figures root for this run; a unique attempt directory "
            "is created beneath it"
        ),
    )
    parser.add_argument("--evidence-views", type=int, default=64)
    parser.add_argument("--evidence-batch", type=int, default=16)
    parser.add_argument("--evidence-renders", type=int, default=2)
    parser.add_argument("--evidence-definition-points", type=int, default=4096)
    parser.add_argument("--evidence-seed", type=int, default=900)
    parser.add_argument("--evidence-sheet-pool-size", type=int, default=6)
    parser.add_argument("--evidence-histogram-bins", type=int, default=64)
    parser.add_argument("--evidence-geometry-views", type=int, default=16)
    parser.add_argument("--evidence-geometry-side", type=int, default=64)
    parser.add_argument("--evidence-geometry-directions", type=int, default=16)
    parser.add_argument(
        "--evidence-geometry-workers",
        type=int,
        default=min(8, os.cpu_count() or 1),
    )


def is_training_worker() -> bool:
    """Return whether this process is the isolated optimization worker."""

    return os.environ.get(_WORKER_ENV) == "1"


def telemetry_path(requested: str | os.PathLike[str]) -> Path:
    """Resolve the worker's private JSONL destination."""

    pending = os.environ.get(_TELEMETRY_ENV)
    return Path(pending if pending else requested)


def trajectory_path(checkpoint: str | os.PathLike[str]) -> Path:
    """Resolve the isolated trajectory directory for the current attempt."""

    isolated = os.environ.get(_TRAJECTORY_ENV)
    return Path(isolated if isolated else str(checkpoint) + ".trajectory")


def training_evidence_protocol(
    args: argparse.Namespace,
    *,
    repository: Path,
) -> dict:
    """Checkpoint the evidence obligation alongside the training protocol."""

    options = StrictEvidenceOptions.from_namespace(args)
    run_directory = os.environ.get(_EVIDENCE_RUN_ENV)
    if run_directory is None:
        root = _evidence_root(
            requested=args.evidence_dir,
            telemetry=Path(args.out).resolve(),
            repository=repository,
        )
        run_directory = str(root / "uncoordinated")
    return {
        "contract": "transactional_strict_codec_evidence_v1",
        "telemetry_publication": (
            "atomic_after_all_trajectory_checkpoints_have_verified_"
            "renders_histograms_and_sdf_svg_transport"
        ),
        "figures_directory": run_directory,
        "gitignored_figures_required": True,
        "checkpoint_coverage": "every_retained_trajectory_checkpoint",
        "required_metrics": [
            "color_histogram_w1",
            "color_histogram_conditioning",
            "sdf_svg_transport_distance",
            "sdf_svg_contour_transport",
            "sdf_svg_volume_transport",
        ],
        "evaluation": asdict(options),
    }


def _preparse(
    argv: list[str],
    *,
    fixed_scheme: str | None,
) -> argparse.Namespace | None:
    if "-h" in argv or "--help" in argv:
        return None
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config")
    parser.add_argument("--out")
    parser.add_argument("--ckpt")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--side", type=int, default=0)
    if fixed_scheme is None:
        parser.add_argument("--scheme")
    add_training_evidence_arguments(parser)
    args, _ = parser.parse_known_args(argv)
    if not args.config or not args.out or not args.ckpt:
        return None
    if fixed_scheme is None and not args.scheme:
        return None
    args.scheme = fixed_scheme if fixed_scheme is not None else args.scheme
    StrictEvidenceOptions.from_namespace(args)
    return args


def _evidence_root(
    *,
    requested: str,
    telemetry: Path,
    repository: Path,
) -> Path:
    if requested:
        return Path(requested).resolve()
    try:
        relative = telemetry.relative_to(repository)
    except ValueError:
        digest = hashlib.sha256(str(telemetry).encode()).hexdigest()[:12]
        relative = Path("external") / digest / telemetry.name
    if relative.suffix:
        relative = relative.with_suffix("")
    return repository / "figures" / "training_evidence" / relative


def _require_gitignored_figures(
    directory: Path,
    *,
    repository: Path,
) -> None:
    figures = (repository / "figures").resolve()
    resolved = directory.resolve()
    try:
        relative = resolved.relative_to(figures)
    except ValueError as error:
        raise ValueError(
            f"training evidence must live beneath {figures}, got {resolved}"
        ) from error
    if not relative.parts:
        raise ValueError("the figures root itself is not a run evidence directory")
    probe = resolved / ".training-evidence-ignore-probe"
    result = subprocess.run(
        [
            "git",
            "check-ignore",
            "--quiet",
            "--",
            str(probe.relative_to(repository)),
        ],
        cwd=repository,
        check=False,
    )
    if result.returncode != 0:
        raise ValueError(
            f"training evidence directory is not gitignored: {resolved}"
        )


def _write_manifest(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".pending")
    temporary.write_text(json.dumps(payload, indent=1) + "\n")
    os.replace(temporary, path)


def _nonempty_file(path: Path, description: str) -> None:
    if not path.is_file() or path.stat().st_size <= 0:
        raise RuntimeError(f"missing {description}: {path}")


def _inside(path: Path, root: Path) -> Path:
    resolved = path.resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError as error:
        raise RuntimeError(
            f"evidence artifact escaped its run directory: {resolved}"
        ) from error
    return resolved


def _verify_trajectory(
    directory: Path,
    *,
    expected_checkpoints: int,
    expected_final_step: int,
) -> dict:
    trajectory_path_value = directory / "trajectory.json"
    _nonempty_file(trajectory_path_value, "trajectory report")
    trajectory = json.loads(trajectory_path_value.read_text())
    records = trajectory.get("checkpoints", [])
    if len(records) != expected_checkpoints:
        raise RuntimeError(
            "strict evaluation covered "
            f"{len(records)} checkpoints, expected {expected_checkpoints}"
        )

    primary = trajectory.get("primary_figures", {})
    required_figures = (
        "metric_trajectory_png",
        "metric_trajectory_svg",
        "rendered_trajectory",
    )
    verified_figures = {}
    for name in required_figures:
        artifact = _inside(directory / str(primary.get(name, "")), directory)
        _nonempty_file(artifact, name)
        verified_figures[name] = str(artifact)

    metric_names = {
        "color_histogram_w1",
        "color_histogram_conditioning",
        "sdf_svg_transport_distance",
        "sdf_svg_contour_transport",
        "sdf_svg_volume_transport",
    }
    for record in records:
        report_path = _inside(Path(record["report"]), directory)
        _nonempty_file(report_path, "checkpoint strict-eval report")
        report = json.loads(report_path.read_text())
        if int(report.get("renders", 0)) < 1:
            raise RuntimeError(f"checkpoint has no renders: {report_path}")
        evidence = report.get("strict_image_evaluation", {}).get("evidence", [])
        if not evidence:
            raise RuntimeError(
                f"checkpoint has no rendered strict evidence: {report_path}"
            )
        for item in evidence:
            for key in ("evidence_png", "contours_svg"):
                artifact = _inside(report_path.parent / item[key], directory)
                _nonempty_file(artifact, f"checkpoint {key}")
            if "color_histogram_w1" not in item:
                raise RuntimeError(
                    f"rendered evidence lacks colour histogram distance: {report_path}"
                )
            if "sdf_svg_transport_distance" not in item:
                raise RuntimeError(
                    f"rendered evidence lacks SDF/SVG transport: {report_path}"
                )
        full_budget = str(int(record["full_budget"]))
        statistics = report.get("image_statistics_by_budget", {}).get(full_budget)
        if statistics is None or not metric_names.issubset(statistics):
            raise RuntimeError(
                f"checkpoint lacks required strict image metrics: {report_path}"
            )
    final_record = max(
        records,
        key=lambda row: (int(row["steps"]), float(row["training_seconds"])),
    )
    initial_step = min(int(row["steps"]) for row in records)
    if initial_step != 0:
        raise RuntimeError(
            f"trajectory does not include initialization: first step is {initial_step}"
        )
    if int(final_record["steps"]) != expected_final_step:
        raise RuntimeError(
            "trajectory final step does not match the final checkpoint: "
            f"{final_record['steps']} != {expected_final_step}"
        )
    final_metrics = final_record["metrics"]
    if not metric_names.issubset(final_metrics):
        raise RuntimeError("trajectory summary lacks required final strict metrics")
    return {
        "checkpoint_count": len(records),
        "initial_step": initial_step,
        "final_step": int(final_record["steps"]),
        "full_budget": int(final_record["full_budget"]),
        "final_metrics": {
            name: final_metrics[name]
            for name in sorted(metric_names)
        },
        "figures": verified_figures,
    }


def _attach_evidence_to_final_row(path: Path, evidence: dict) -> None:
    """Make the terminal training row carry its verified strict evidence."""

    lines = path.read_text().splitlines()
    if not lines:
        raise RuntimeError("training worker produced an empty telemetry stream")
    final = json.loads(lines[-1])
    if final.get("phase") != "final":
        raise RuntimeError(
            "training telemetry does not terminate in a final statistics row"
        )
    final["strict_evidence"] = evidence
    lines[-1] = json.dumps(final, separators=(",", ":"))
    temporary = path.with_suffix(path.suffix + ".evidence")
    with temporary.open("w") as handle:
        handle.write("\n".join(lines) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def coordinate_training(
    *,
    entry_script: Path,
    repository: Path,
    fixed_scheme: str | None,
    argv: list[str] | None = None,
) -> int | None:
    """Run training and strict evidence as one telemetry-publication transaction.

    ``None`` means this is the worker process (or a help/error invocation) and
    the caller should continue into its ordinary argument parser.
    """

    if is_training_worker():
        return None
    arguments = list(sys.argv[1:] if argv is None else argv)
    parsed = _preparse(arguments, fixed_scheme=fixed_scheme)
    if parsed is None:
        return None

    repository = repository.resolve()
    requested_telemetry = Path(parsed.out).resolve()
    if requested_telemetry.exists():
        raise FileExistsError(
            "refusing to replace published training statistics; choose a fresh "
            f"--out path: {requested_telemetry}"
        )
    requested_checkpoint = Path(parsed.ckpt).resolve()
    config = Path(parsed.config).resolve()
    options = StrictEvidenceOptions.from_namespace(parsed)
    evidence_root = _evidence_root(
        requested=parsed.evidence_dir,
        telemetry=requested_telemetry,
        repository=repository,
    )
    _require_gitignored_figures(evidence_root, repository=repository)

    run_id = (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + f"_{os.getpid()}_{secrets.token_hex(3)}"
    )
    run_directory = evidence_root / run_id
    run_directory.mkdir(parents=True, exist_ok=False)
    requested_telemetry.parent.mkdir(parents=True, exist_ok=True)
    pending_telemetry = requested_telemetry.with_name(
        f".{requested_telemetry.name}.{run_id}.pending.jsonl"
    )
    trajectory_directory = Path(
        str(requested_checkpoint) + ".trajectory"
    ) / run_id
    if pending_telemetry.exists() or trajectory_directory.exists():
        raise FileExistsError("fresh training transaction paths unexpectedly exist")

    manifest_path = run_directory / "manifest.json"
    manifest = {
        "contract": "transactional_strict_codec_evidence_v1",
        "state": "training",
        "run_id": run_id,
        "scheme": parsed.scheme,
        "entry_script": str(entry_script.resolve()),
        "requested_telemetry": str(requested_telemetry),
        "pending_telemetry": str(pending_telemetry),
        "checkpoint": str(requested_checkpoint),
        "trajectory_checkpoints": str(trajectory_directory),
        "figures_directory": str(run_directory),
        "strict_evaluation": asdict(options),
    }
    _write_manifest(manifest_path, manifest)

    worker_environment = os.environ.copy()
    worker_environment.update(
        {
            _WORKER_ENV: "1",
            _TELEMETRY_ENV: str(pending_telemetry),
            _EVIDENCE_RUN_ENV: str(run_directory),
            _TRAJECTORY_ENV: str(trajectory_directory),
        }
    )
    worker_log = run_directory / "training.stdout"
    with worker_log.open("w") as handle:
        worker = subprocess.run(
            [sys.executable, str(entry_script.resolve()), *arguments],
            cwd=Path.cwd(),
            env=worker_environment,
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=False,
        )
    manifest["training_returncode"] = worker.returncode
    manifest["state"] = "strict_evaluation"
    _write_manifest(manifest_path, manifest)

    snapshots = sorted(trajectory_directory.glob("snapshot_*.pt"))
    if len(snapshots) < 3 or not pending_telemetry.is_file():
        manifest["state"] = "training_failed_before_evidence"
        manifest["snapshot_count"] = len(snapshots)
        _write_manifest(manifest_path, manifest)
        print(
            "training telemetry was not published because the worker did not "
            f"produce an evaluable trajectory; inspect {worker_log}",
            file=sys.stderr,
        )
        return worker.returncode if worker.returncode else 1

    final_checkpoint = torch.load(
        snapshots[-1],
        map_location="cpu",
        weights_only=True,
    )
    expected_snapshots = int(
        final_checkpoint["trajectory_checkpoints"]["count"]
    )
    if len(snapshots) != expected_snapshots:
        manifest["state"] = "incomplete_training_trajectory"
        manifest["snapshot_count"] = len(snapshots)
        manifest["expected_snapshot_count"] = expected_snapshots
        _write_manifest(manifest_path, manifest)
        print(
            "training telemetry was not published because its isolated "
            f"trajectory has {len(snapshots)} of {expected_snapshots} checkpoints",
            file=sys.stderr,
        )
        return 1
    scheme = str(final_checkpoint["scheme"])
    side = int(final_checkpoint["side"])
    trajectory_output = run_directory / "trajectory"
    evaluator_log = run_directory / "trajectory.stdout"
    evaluator = repository / "tools" / "eval_codec_trajectory.py"
    command = [
        sys.executable,
        str(evaluator),
        "--checkpoint-glob",
        str(trajectory_directory / "snapshot_*.pt"),
        "--config",
        str(config),
        "--scheme",
        scheme,
        "--out",
        str(trajectory_output),
        "--device",
        parsed.device,
        "--views",
        str(options.views),
        "--batch",
        str(options.batch),
        "--side",
        str(side),
        "--renders",
        str(options.renders),
        "--defpoints",
        str(options.definition_points),
        "--seed",
        str(options.seed),
        "--sheet-pool-size",
        str(options.sheet_pool_size),
        "--histogram-bins",
        str(options.histogram_bins),
        "--geometry-views",
        str(options.geometry_views),
        "--geometry-side",
        str(options.geometry_side),
        "--geometry-directions",
        str(options.geometry_directions),
        "--geometry-workers",
        str(options.geometry_workers),
    ]
    with evaluator_log.open("w") as handle:
        evaluated = subprocess.run(
            command,
            cwd=repository,
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if evaluated.returncode != 0:
        manifest["state"] = "strict_evaluation_failed"
        manifest["evaluation_returncode"] = evaluated.returncode
        _write_manifest(manifest_path, manifest)
        print(
            "training telemetry was not published because strict evaluation "
            f"failed; inspect {evaluator_log}",
            file=sys.stderr,
        )
        return 1

    try:
        evidence = _verify_trajectory(
            trajectory_output,
            expected_checkpoints=expected_snapshots,
            expected_final_step=int(final_checkpoint["steps"]),
        )
    except Exception as error:
        manifest["state"] = "strict_evidence_verification_failed"
        manifest["verification_error"] = str(error)
        _write_manifest(manifest_path, manifest)
        print(
            "training telemetry was not published because strict evidence "
            f"verification failed: {error}",
            file=sys.stderr,
        )
        return 1

    evidence["directory"] = str(run_directory)
    evidence["trajectory_report"] = str(
        trajectory_output / "trajectory.json"
    )
    try:
        _attach_evidence_to_final_row(pending_telemetry, evidence)
    except Exception as error:
        manifest["state"] = "telemetry_evidence_attachment_failed"
        manifest["verification_error"] = str(error)
        _write_manifest(manifest_path, manifest)
        print(
            "training telemetry was not published because verified evidence "
            f"could not be attached to its final row: {error}",
            file=sys.stderr,
        )
        return 1
    os.replace(pending_telemetry, requested_telemetry)
    manifest["state"] = "complete"
    manifest["published_telemetry"] = str(requested_telemetry)
    manifest["evidence"] = evidence
    _write_manifest(manifest_path, manifest)
    _write_manifest(
        evidence_root / "latest.json",
        {
            "run_id": run_id,
            "manifest": str(manifest_path),
            "published_telemetry": str(requested_telemetry),
        },
    )
    print(
        json.dumps(
            {
                "scheme": scheme,
                "training_returncode": worker.returncode,
                "telemetry": str(requested_telemetry),
                "strict_evidence": evidence,
            },
            indent=1,
        )
    )
    return worker.returncode if worker.returncode >= 0 else 1
