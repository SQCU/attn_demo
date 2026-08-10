"""Launch one local SIT learner island from an explicit DiLoCo deployment."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.sit_continuous_experiment import load_configuration  # noqa: E402


def _resolve(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else ROOT / value


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--deployment", type=Path, required=True)
    parser.add_argument("--island", required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--prepare-initial-checkpoint", action="store_true")
    arguments = parser.parse_args()

    deployment_path = arguments.deployment.expanduser().resolve()
    deployment = json.loads(deployment_path.read_text())
    island = deployment["islands"][arguments.island]
    configuration_path = _resolve(deployment["training_configuration"])
    configuration = load_configuration(configuration_path)
    open_depth = (
        str(configuration["model"]["codec_module"])
        == "continuous_sit_sparse_multilod"
    )
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--nnodes=1",
        f"--nproc-per-node={int(island['local_processes'])}",
        f"--master-addr={island['local_rendezvous_address']}",
        f"--master-port={int(island['local_rendezvous_port'])}",
    ]
    if not open_depth:
        command.extend((
            str(ROOT / "tools/train_sit_continuous.py"),
            "--config",
            str(configuration_path),
            "--diloco-deployment",
            str(deployment_path),
            "--island",
            arguments.island,
        ))
    else:
        command.extend((
            str(ROOT / "tools/train_sit_sparse_multilod.py"),
            str(configuration_path),
            "--diloco-deployment",
            str(deployment_path),
            "--island-name",
            arguments.island,
        ))
    if arguments.resume is not None:
        command.extend(("--resume", str(arguments.resume.resolve())))
    if arguments.prepare_initial_checkpoint:
        if open_depth:
            raise ValueError(
                "sparse multi-LOD training initializes from its first exact "
                "coefficient-tree batch and has no separate initial-checkpoint "
                "phase"
            )
        command.append("--prepare-initial-checkpoint")
    os.execv(sys.executable, command)


if __name__ == "__main__":
    main()
