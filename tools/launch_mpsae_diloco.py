"""Launch one explicitly configured MPSAE DiLoCo worker island.

Controller-side experiments use ``run_mpsae_diloco_experiment.py`` so learned
checkpoints and rendered evidence survive disposal of this worker.
"""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]


def _resolve(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else ROOT / value


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument(
        "--deployment",
        type=Path,
        default=ROOT / "configs/mpsae_sm120_diloco_ws12.json",
    )
    parser.add_argument("--island", required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--prepare-initial-checkpoint",
        action="store_true",
    )
    arguments = parser.parse_args()

    deployment_path = arguments.deployment.resolve()
    deployment = json.loads(deployment_path.read_text())
    island = deployment["islands"][arguments.island]
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--nnodes=1",
        f"--nproc-per-node={int(island['local_processes'])}",
        f"--master-addr={island['local_rendezvous_address']}",
        f"--master-port={int(island['local_rendezvous_port'])}",
        str(ROOT / "tools/train_mpsae_sm120.py"),
        "--config",
        str(_resolve(deployment["training_configuration"])),
        "--diloco-deployment",
        str(deployment_path),
        "--island",
        arguments.island,
    ]
    if arguments.resume is not None:
        command.extend(("--resume", str(arguments.resume.resolve())))
    if arguments.prepare_initial_checkpoint:
        command.append("--prepare-initial-checkpoint")
    os.execv(sys.executable, command)


if __name__ == "__main__":
    main()
