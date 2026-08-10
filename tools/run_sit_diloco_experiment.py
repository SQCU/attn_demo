"""Run SIT DiLoCo islands while continuously retaining training evidence."""

from argparse import ArgumentParser
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.sit_continuous_experiment import load_configuration  # noqa: E402
from tools.remote_experiment import (  # noqa: E402
    _completed_phase,
    _start_remote,
    _sync_all,
    _write_manifest,
)


def _training_command(deployment: str, island: str, initialize: bool):
    command = [
        "uv",
        "run",
        "python",
        "tools/launch_sit_diloco.py",
        "--deployment",
        deployment,
        "--island",
        island,
    ]
    if initialize:
        command.append("--prepare-initial-checkpoint")
    return command


def _evaluation_command(settings: dict[str, object]):
    command = [
        "uv",
        "run",
        "python",
        "tools/eval_sit_training_series.py",
        "--checkpoint-directory",
        str(settings["checkpoint_directory"]),
        "--device",
        str(settings["device"]),
        "--manifest",
        str(settings["manifest"]),
    ]
    for profile in settings.get("profiles", []):
        command.extend(("--profile", str(profile)))
    return command


def _launch_phase(
    *,
    phase: str,
    deployment: dict[str, object],
    deployment_relative: str,
    manifest: dict[str, object],
    manifest_path: Path,
    streams: list,
    command,
) -> None:
    processes = {}
    remote_root = str(deployment["remote_project_directory"])
    for island_name, island in deployment["islands"].items():
        process, stream = _start_remote(
            host=str(island["host"]),
            remote_root=remote_root,
            command=command(island_name),
            log_path=manifest_path.parent / island_name / f"{phase}.log",
        )
        processes[island_name] = process
        streams.append(stream)
    _completed_phase(
        phase=phase,
        processes=processes,
        deployment=deployment,
        manifest=manifest,
        manifest_path=manifest_path,
    )


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument(
        "--deployment",
        type=Path,
        default=ROOT
        / "configs/sit_continuous_tinystories_compile_isolated_diloco_ws12.json",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT
        / "runs/remote_experiments/sit_factorized_compile_isolated/experiment.json",
    )
    parser.add_argument("--reuse-initial-evidence", action="store_true")
    arguments = parser.parse_args()
    deployment_path = arguments.deployment.resolve()
    deployment = json.loads(deployment_path.read_text())
    deployment_relative = str(deployment_path.relative_to(ROOT))
    manifest_path = arguments.manifest.resolve()
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "format": "sit_remote_experiment_v1",
        "deployment": str(deployment_path),
        "started_at": datetime.now(timezone.utc).isoformat(),
        "syncs": [],
        "phases": {},
    }
    streams = []
    try:
        training_configuration = load_configuration(
            ROOT / str(deployment["training_configuration"])
        )
        supports_initial_evaluation = (
            str(training_configuration["model"]["codec_module"])
            != "continuous_sit_sparse_multilod"
        )
        if not arguments.reuse_initial_evidence and supports_initial_evaluation:
            _launch_phase(
                phase="initialization",
                deployment=deployment,
                deployment_relative=deployment_relative,
                manifest=manifest,
                manifest_path=manifest_path,
                streams=streams,
                command=lambda island: _training_command(
                    deployment_relative,
                    island,
                    True,
                ),
            )
            _launch_phase(
                phase="initial_evaluation",
                deployment=deployment,
                deployment_relative=deployment_relative,
                manifest=manifest,
                manifest_path=manifest_path,
                streams=streams,
                command=lambda _island: _evaluation_command(
                    deployment["post_training_evaluation"]
                ),
            )
        _launch_phase(
            phase="training",
            deployment=deployment,
            deployment_relative=deployment_relative,
            manifest=manifest,
            manifest_path=manifest_path,
            streams=streams,
            command=lambda island: _training_command(
                deployment_relative,
                island,
                False,
            ),
        )
        if bool(deployment["post_training_evaluation"]["enabled"]):
            _launch_phase(
                phase="evaluation",
                deployment=deployment,
                deployment_relative=deployment_relative,
                manifest=manifest,
                manifest_path=manifest_path,
                streams=streams,
                command=lambda _island: _evaluation_command(
                    deployment["post_training_evaluation"]
                ),
            )
    except subprocess.CalledProcessError:
        raise
    finally:
        manifest["final_sync"] = _sync_all(deployment, phase="final")
        manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
        _write_manifest(manifest_path, manifest)
        for stream in streams:
            stream.close()


if __name__ == "__main__":
    main()
